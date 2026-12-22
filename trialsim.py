"""trialsim: 抗ウイルス薬の第2相試験のシミュレータ（第1回 疾患モデリング・チャレンジ）。

numpy と scipy だけで動きます。参加者が使う関数は3つです。

    import trialsim as ts

    design = ts.Design(drug="A", dose=300, interval_h=12,
                       window=3.0, vl_min=2.0, endpoint=2, x=2)

    ts.sample_size(design, prf=4.0)                         # ① 1群あたりに必要な人数
    ts.simulate_viral_load(design, prf=4.0, n_treat=20, n_control=20)   # ② ウイルス量の推移
    ts.run_trial(design, prf=4.0, n_per_arm=21)             # ③ 試験を1回まわす
    ts.benefit(design, prf=4.0)                             # 利益の計算に使う、薬の本当の効果

モデルの式とパラメータはすべて公開しています（下の定数）。伏せてあるのは PRF
（ヒトの IC50 ÷ 培養細胞の IC50）の真の値だけです。PRF は 1〜100 の実数で、
log10(PRF)/2 が Beta(1,2) に従います（中央値 約3.9倍、小さい値ほど出やすい）。

関数ごとの説明は help(ts.sample_size) のように表示できます。docs/api.md にも同じ内容があります。
"""
import json
from dataclasses import dataclass, asdict
import numpy as np
from scipy import stats

__all__ = ["Design", "load_design", "save_design",
           "sample_size", "simulate_viral_load", "run_trial", "benefit",
           "concentration", "effect", "prf_prior_sample",
           "DRUGS", "SCENARIOS", "ALPHA", "DOSE_MAX", "LOD_LOG10", "TREAT_MAX_DAY"]

# ============================================================
# 真のモデルのパラメータ（すべて公開。単位は日）
# ============================================================
# ウイルス動態（標的細胞制限モデル）
#   dT/dt = -beta T V,  dI/dt = beta T V - delta I,  dV/dt = p I - c V
R0_MEDIAN = 5.825
POP = dict(p=47.85, delta=1.893, c=10.0, T0=1e6, V0=1.0)
POP["beta"] = R0_MEDIAN * POP["c"] * POP["delta"] / (POP["p"] * POP["T0"])
CV = dict(beta=0.163, p=0.383, delta=0.741)      # 個人差（独立の対数正規）

INCUB_MEDIAN, INCUB_SIGMA_LN = 2.579, 0.255      # 感染→発症（潜伏期間）
VISIT_MEDIAN, VISIT_SIGMA_LN, VISIT_MAX = 2.0, 0.93, 10.0   # 発症→来院

SIGMA_OBS = 1.428                                 # 観測誤差（log10 の SD）
LOD_LOG10 = 2.0                                   # 検出限界 100 copies/mL

# 薬（培養細胞の PD は4つとも同じ。違いは作用機序と半減期だけ）
IC50_INVITRO, EMAX, HILL = 100.0, 0.99, 1.5       # ng/mL
V_F, KA = 50.0, 24.0                              # 分布容積 L、吸収速度 /日
DOSE_MAX = 300.0                                  # mg（第1相で確かめた上限）
DRUGS = {
    "A": dict(target="p", t_half_h=8.0),
    "B": dict(target="p", t_half_h=2.0),
    "C": dict(target="beta", t_half_h=2.0),
    "D": dict(target="beta", t_half_h=8.0),
}

TREAT_MAX_DAY = 14.0                              # 投薬と観察の上限（組入れから）
ALPHA = 0.05                                      # 有意水準（両側）。検定は全チーム共通でこの値
DT = 0.005                                        # 数値積分の刻み（日）
OUT_STEP = 0.1                                    # 出力するウイルス量の刻み（日）
VL_DISPLAY_MIN = 0.0          # simulate_viral_load で見せる真の値の下限（log10）。計算には使わない

# 流行シナリオ（半年に1回の波、ガウス SD 20日、3年で6波）
WAVE_PEAK_SMALL = 3.0                             # 小さい波のピーク（発症者数／日）
WAVE_SIZE = {"小": 1.0, "中": 3.0, "大": 9.0}
WAVE_PERIOD, WAVE_SD, TRIAL_MAX_DAYS = 182.5, 20.0, 1095
SCENARIOS = {
    1: ("流行初期", ["小", "中", "大", "大", "大", "大"]),
    2: ("流行中", ["大"] * 6),
    3: ("流行縮小期", ["大", "中", "小", "小", "小", "小"]),
    4: ("エンデミック期", ["中"] * 6),
}


# ============================================================
# 設計（参加者が決めるもの）
# ============================================================
@dataclass
class Design:
    """試験デザイン。参加者が決める項目をひとまとめにした箱です。

    作った時点で値を確かめ、範囲の外ならその場で ValueError を出します。
    書かなかった項目には既定値が入ります。drug だけは必ず指定します。

    項目
    ----
    drug : str
        試験する薬。"A" / "B" / "C" / "D" のどれか1つ。
    dose : float, 既定 300
        1回あたりの投与量（mg）。0 より大きく DOSE_MAX（300 mg）以下。
    interval_h : float, 既定 12
        投与の間隔（時間）。12 なら1日2回、8 なら1日3回。
        投与は組入れの日（0日目）に1回目を行い、評価項目が得られる日まで続けます（最長14日）。
    window : float, 既定 3.0
        組入れの基準1：発症から何日以内に来院した人を組み入れるか（日）。
    vl_min : float, 既定 2.0
        組入れの基準2：来院時のウイルス量の下限（log10 copies/mL）。
        検出限界 LOD_LOG10（2.0）以上。来院時に1回だけ測った値（ベースライン）で判定します。
    endpoint : int, 既定 2
        主要評価項目の番号。
        1 = x日目から y日おきに測り、z回続けて陰性になった最初の測定日（14日までに満たさなければ打ち切り）
        2 = x日目のウイルス量の、ベースラインからの変化（log10）
        3 = ベースラインと、x日目から y日おきに z回測った値から求めた傾き（log10 / 日）
    x : int, 既定 2
        組入れから何日目に最初の測定をするか（1以上）。
    y : int, 既定 1
        評価項目1・3 で何日おきに測るか（1以上）。評価項目2 では使いません。
    z : int, 既定 3
        評価項目1 では「何回続けて陰性なら陰性化とするか」、評価項目3 では「何回測るか」（1以上）。
        評価項目2 では使いません。

    最後の測定日が14日を超える組み合わせはエラーになります。
    """
    drug: str
    dose: float = 300.0
    interval_h: float = 12.0
    window: float = 3.0
    vl_min: float = LOD_LOG10
    endpoint: int = 2
    x: int = 2
    y: int = 1
    z: int = 3

    def __post_init__(self):
        if self.drug not in DRUGS:
            raise ValueError(f"drug は A〜D のどれか: {self.drug}")
        if not 0 < self.dose <= DOSE_MAX:
            raise ValueError(f"dose は 0 より大きく {DOSE_MAX:g} mg 以下")
        if self.interval_h <= 0:
            raise ValueError("interval_h は正の数")
        if self.window <= 0:
            raise ValueError("window は正の数")
        if self.vl_min < LOD_LOG10:
            raise ValueError(f"vl_min は検出限界 {LOD_LOG10} 以上")
        if self.endpoint not in (1, 2, 3):
            raise ValueError("endpoint は 1 / 2 / 3")
        for k in ("x", "y", "z"):
            v = getattr(self, k)
            if int(v) != v or v < 1:
                raise ValueError(f"{k} は1以上の整数")
        if self.measure_days()[-1] > TREAT_MAX_DAY:
            raise ValueError(f"測定が {TREAT_MAX_DAY:g} 日を超える（x・y・z を小さく）")

    def measure_days(self):
        """ベースラインのあとに測る日（組入れからの日数）を numpy 配列で返す。

        評価項目1：x, x+y, x+2y, … と14日までの全部（陰性化した人はそこで測定をやめる）
        評価項目2：[x]
        評価項目3：x, x+y, …, x+y(z−1) の z 個
        """
        if self.endpoint == 1:
            n = int(np.floor((TREAT_MAX_DAY - self.x) / self.y)) + 1
            return np.array([self.x + self.y * i for i in range(max(n, self.z))], float)
        if self.endpoint == 2:
            return np.array([float(self.x)])
        return np.array([self.x + self.y * i for i in range(self.z)], float)


def load_design(path):
    """提出用の JSON ファイルを読み、(Design, n_per_arm) を返す。

    引数
    ----
    path : str
        design.json のパス。中身は Design の項目と n_per_arm（1群あたりの人数）。
        team と memo は読み飛ばします（メモ用）。

    返り値
    ------
    (design, n_per_arm) : (Design, int)
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    n = int(raw.pop("n_per_arm"))
    for k in ("team", "memo"):
        raw.pop(k, None)
    return Design(**raw), n


def save_design(path, design, n_per_arm, team="", memo=""):
    """Design と1群あたりの人数を、提出用の JSON ファイルに書き出す。

    引数
    ----
    path : str        書き出す先（例 "design.json"）
    design : Design   提出する試験デザイン
    n_per_arm : int   1群あたりの人数（対照群も同じ人数）
    team : str        チーム名
    memo : str        判断の理由など（採点には使いません）
    """
    out = dict(team=team, **asdict(design), n_per_arm=int(n_per_arm), memo=memo)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


# ============================================================
# PK / PD
# ============================================================
def concentration(design, t):
    """血中濃度（ng/mL）を返す。1コンパートメント・1次吸収の経口モデル。

    引数
    ----
    design : Design
        使うのは drug（半減期）、dose、interval_h だけ。
    t : float または配列
        組入れ（1回目の投与）からの時間（日）。

    返り値
    ------
    t と同じ形の配列（ng/mL）。投与は 0日目から interval_h ごとに14日目まで続くものとして計算します。
    （評価項目が得られて投与をやめた人は、その後の測定もしないので、結果に影響しません。）
    """
    d = DRUGS[design.drug]
    ke = np.log(2) / (d["t_half_h"] / 24.0)
    tau = design.interval_h / 24.0
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    n_dose = int(np.floor(TREAT_MAX_DAY / tau)) + 1
    for k in range(n_dose):
        s = t - k * tau
        on = s >= 0
        out += np.where(on, design.dose / V_F * KA / (KA - ke)
                        * (np.exp(-ke * np.maximum(s, 0)) - np.exp(-KA * np.maximum(s, 0))), 0.0)
    return out * 1000.0


def effect(conc, prf=1.0):
    """抗ウイルス効果 ε（0〜EMAX）を返す。ε = EMAX·C^n / (C^n + (PRF·IC50)^n)。

    引数
    ----
    conc : float または配列
        血中濃度（ng/mL）。concentration() の返り値をそのまま渡せます。
    prf : float, 既定 1
        PRF（ヒトの IC50 ÷ 培養細胞の IC50）。1 なら培養細胞と同じ効き方、
        10 ならヒトでは10倍の濃度が要る。

    返り値
    ------
    conc と同じ形の配列。ε = 0.9 なら、作用する過程（薬A・B はウイルス産生 p、
    薬C・D は新しい感染 β）が 90% 抑えられる。
    """
    ic = IC50_INVITRO * prf
    c = np.asarray(conc, float)
    return EMAX * c**HILL / (c**HILL + ic**HILL)


def prf_prior_sample(rng=None, size=None):
    """PRF の事前分布から乱数を引く。真の PRF もこの分布から当日に1回だけ引きます。

    分布：u = log10(PRF)/2 が Beta(1,2)。PRF は 1〜100 の実数で、中央値 約3.9倍。
    小さい値ほど出やすい（P(PRF ≤ 10) = 0.75）。

    引数
    ----
    rng : numpy.random.Generator, 省略可
        乱数生成器。省略すると毎回ちがう値になる。
    size : int または tuple, 省略可
        引く個数。省略すると float を1つ返す。

    返り値
    ------
    float または配列。
    """
    rng = np.random.default_rng() if rng is None else rng
    u = 1.0 - np.sqrt(rng.random(size))
    return 10.0 ** (2.0 * u)


# ============================================================
# 仮想患者
# ============================================================
def _lognormal(rng, median, cv, n):
    return median * np.exp(rng.normal(0, np.sqrt(np.log(1 + cv**2)), n))


def _patients(n, rng):
    pars = {k: np.full(n, v, float) for k, v in POP.items()}
    for k, cv in CV.items():
        pars[k] = _lognormal(rng, POP[k], cv, n)
    while True:                                    # R0 <= 1 は感染が成立しないので引き直す
        r0 = pars["beta"] * pars["p"] * pars["T0"] / (pars["c"] * pars["delta"])
        bad = r0 <= 1.0
        if not bad.any():
            break
        for k, cv in CV.items():
            pars[k][bad] = _lognormal(rng, POP[k], cv, int(bad.sum()))
    onset = INCUB_MEDIAN * np.exp(rng.normal(0, INCUB_SIGMA_LN, n))
    delay = np.full(n, np.inf)
    while np.isinf(delay).any():                   # 来院までの日数は10日で打ち切り
        bad = np.isinf(delay)
        d = VISIT_MEDIAN * np.exp(rng.normal(0, VISIT_SIGMA_LN, int(bad.sum())))
        delay[bad] = np.where(d <= VISIT_MAX, d, np.inf)
    return pars, onset, delay


def _state_at_visit(pars, visit_time):
    """感染から来院まで無治療で解き、来院時の (T, I, V) を返す。"""
    n = len(visit_time)
    T, I, V = pars["T0"].copy(), np.zeros(n), pars["V0"].copy()
    b, p, dl, c = pars["beta"], pars["p"], pars["delta"], pars["c"]
    out = np.empty((3, n)); done = np.zeros(n, bool)
    steps = int(np.ceil(visit_time.max() / DT))
    for s in range(steps + 1):
        t = s * DT
        hit = (~done) & (visit_time <= t + 1e-12)
        if hit.any():
            out[0, hit], out[1, hit], out[2, hit] = T[hit], I[hit], V[hit]
            done |= hit
        if done.all():
            break
        k1 = _rhs(T, I, V, b, p, dl, c, 0.0, None)
        k2 = _rhs(T + DT/2*k1[0], I + DT/2*k1[1], V + DT/2*k1[2], b, p, dl, c, 0.0, None)
        k3 = _rhs(T + DT/2*k2[0], I + DT/2*k2[1], V + DT/2*k2[2], b, p, dl, c, 0.0, None)
        k4 = _rhs(T + DT*k3[0], I + DT*k3[1], V + DT*k3[2], b, p, dl, c, 0.0, None)
        T = T + DT/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        I = I + DT/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        V = np.maximum(V + DT/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2]), 0.0)
    return out


def _rhs(T, I, V, b, p, dl, c, eps, target):
    bb = b * (1 - eps) if target == "beta" else b
    pp = p * (1 - eps) if target == "p" else p
    inf = bb * T * V
    return -inf, inf - dl * I, pp * I - c * V


def _solve_after_visit(pars, state, design=None, prf=1.0, until=TREAT_MAX_DAY):
    """来院の時刻を0として until 日まで解き、OUT_STEP 刻みの log10 V を返す（人数 × 時点）。"""
    T, I, V = state[0].copy(), state[1].copy(), state[2].copy()
    b, p, dl, c = pars["beta"], pars["p"], pars["delta"], pars["c"]
    target = DRUGS[design.drug]["target"] if design is not None else None
    steps = int(round(until / DT))
    every = int(round(OUT_STEP / DT))
    out = np.empty((len(V), steps // every + 1))
    out[:, 0] = np.log10(np.maximum(V, 1e-10))
    j = 1

    def eps_at(t):
        return 0.0 if design is None else effect(concentration(design, t), prf)

    for s in range(steps):
        t = s * DT
        e0, eh, e1 = eps_at(t), eps_at(t + DT/2), eps_at(t + DT)
        k1 = _rhs(T, I, V, b, p, dl, c, e0, target)
        k2 = _rhs(T + DT/2*k1[0], I + DT/2*k1[1], V + DT/2*k1[2], b, p, dl, c, eh, target)
        k3 = _rhs(T + DT/2*k2[0], I + DT/2*k2[1], V + DT/2*k2[2], b, p, dl, c, eh, target)
        k4 = _rhs(T + DT*k3[0], I + DT*k3[1], V + DT*k3[2], b, p, dl, c, e1, target)
        T = T + DT/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        I = I + DT/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        V = np.maximum(V + DT/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2]), 0.0)
        if (s + 1) % every == 0:
            out[:, j] = np.log10(np.maximum(V, 1e-10)); j += 1
    return out


# ============================================================
# コホート（組入れまで）
# ============================================================
def _cohort(design, n, rng):
    """組入れの基準を満たす患者を n 人そろえる。
    返り値：pars・state（来院時の T,I,V）・baseline（1回の測定値）・screened（スクリーニングした延べ人数）"""
    keep = {k: [] for k in POP}
    st = [[], [], []]; base = []
    got, screened = 0, 0
    while got < n:
        m = max(int((n - got) * 3), 200)
        pars, onset, delay = _patients(m, rng)
        ok = delay <= design.window
        if not ok.any():
            screened += m
            continue
        ok_idx = np.flatnonzero(ok)
        pars = {k: v[ok] for k, v in pars.items()}
        state = _state_at_visit(pars, onset[ok] + delay[ok])
        b = np.log10(np.maximum(state[2], 1e-10)) + rng.normal(0, SIGMA_OBS, int(ok.sum()))
        pos = b >= design.vl_min
        if not pos.any():
            screened += m
            continue
        take = min(int(pos.sum()), n - got)
        idx = np.flatnonzero(pos)[:take]
        # 必要な人数がそろったら、そこまでに来院した人だけをスクリーニングに数える
        screened += (ok_idx[idx[-1]] + 1) if got + take >= n else m
        for k in POP:
            keep[k].append(pars[k][idx])
        for i in range(3):
            st[i].append(state[i][idx])
        base.append(b[idx]); got += take
    pars = {k: np.concatenate(v) for k, v in keep.items()}
    return pars, np.array([np.concatenate(v) for v in st]), np.concatenate(base), screened


def _observe(true_log10, rng):
    y = true_log10 + rng.normal(0, SIGMA_OBS, np.shape(true_log10))
    neg = y < LOD_LOG10
    return np.where(neg, LOD_LOG10, y), neg


# ============================================================
# 評価項目
# ============================================================
def _endpoint(design, baseline, obs, neg, days):
    """評価項目の値を返す。
    1 → (時刻, 起きたか)、2・3 → 値の配列。days は測定の日（組入れから）。"""
    if design.endpoint == 1:
        z, n = design.z, len(baseline)
        run = np.ones((n, len(days) - z + 1), bool)
        for k in range(z):
            run &= neg[:, k:len(days) - z + 1 + k]
        ev = run.any(axis=1)
        t = np.where(ev, days[np.argmax(run, axis=1)], days[-1])
        return t.astype(float), ev
    if design.endpoint == 2:
        return obs[:, 0] - baseline
    tt = np.concatenate([[0.0], days])
    yy = np.column_stack([baseline, obs])
    tc = tt - tt.mean()
    return (yy - yy.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)


def _days_to_endpoint(design, days, ep):
    """人ごとに、評価項目が得られるまでの日数（投薬と検査を止める日）。"""
    if design.endpoint == 1:
        t, ev = ep
        return np.where(ev, t + design.y * (design.z - 1), days[-1])
    return np.full(len(ep), days[-1])


def _n_measurements(design, days, stop_day):
    """人ごとの検査の回数（ベースラインはスクリーニングに数えるので含めない）。"""
    return np.array([(days <= s + 1e-9).sum() for s in stop_day])


def _n_doses(design, stop_day):
    tau = design.interval_h / 24.0
    return np.floor(np.minimum(stop_day, TREAT_MAX_DAY) / tau).astype(int) + 1


# ============================================================
# 1. サンプルサイズを決めるシミュレータ
# ============================================================
def _pilot(design, prf, n_pilot, rng):
    """人数の見積もりに使うパイロット。評価項目の値を検定の形のまま返す。

    同じ患者・同じ測定誤差で「薬あり」と「薬なし」を両方解く（共通の乱数）。こうすると、
    治療群と対照群の差の見積もりがぶれにくい。_power_at は2群から別々に引き直すので、
    各群のばらつきは正しく残る。"""
    days = design.measure_days()
    idx = np.arange(0, int(round(TREAT_MAX_DAY / OUT_STEP)) + 1) * OUT_STEP
    pars, state, base, _ = _cohort(design, n_pilot, rng)
    noise = rng.normal(0, SIGMA_OBS, (n_pilot, len(days)))
    out = {}
    for arm, dsg in (("treat", design), ("control", None)):
        lv = _solve_after_visit(pars, state, dsg, prf)
        tv = np.column_stack([np.interp(days, idx, lv[i]) for i in range(n_pilot)]).T
        y = tv + noise
        neg = y < LOD_LOG10
        obs = np.where(neg, LOD_LOG10, y)
        out[arm] = _endpoint(design, base, obs, neg, days)
    return out


def _test(design, a, b):
    """1回ぶんの検定。返り値 (p値, 効果が良い向きか)。"""
    if design.endpoint == 1:
        (ta, ea), (tb, eb) = a, b
        o_e, var = _logrank(ta, ea, tb, eb, stats_only=True)
        p = 1.0 if var <= 0 else float(2 * (1 - stats.norm.cdf(abs(o_e) / np.sqrt(var))))
        return p, o_e > 0          # 治療群で陰性化が期待より多い＝良い向き
    p = float(stats.ttest_ind(a, b, equal_var=True).pvalue)
    return p, (a.mean() - b.mean()) < 0


def _power_at(design, pilot, n, rng, reps):
    """パイロットから n 人ずつ引き直して、有意になる割合（検出力）を見積もる。"""
    hit = 0
    for _ in range(reps):
        if design.endpoint == 1:
            ta, ea = pilot["treat"]; tb, eb = pilot["control"]
            ia = rng.integers(0, len(ta), n); ib = rng.integers(0, len(tb), n)
            p, good = _test(design, (ta[ia], ea[ia]), (tb[ib], eb[ib]))
        else:
            a, b = pilot["treat"], pilot["control"]
            ia = rng.integers(0, len(a), n); ib = rng.integers(0, len(b), n)
            p, good = _test(design, a[ia], b[ib])
        hit += (p < ALPHA) and good
    return hit / reps


def sample_size(design, prf, power=0.80, n_pilot=4000, seed=0, reps=400, n_max=20000, verbose=False):
    """① 1群あたりに必要な人数を返す（両側 ALPHA = 0.05 の検定で、検出力が power 以上になる最小の人数）。

    引数
    ----
    design : Design
        試験デザイン。
    prf : float
        仮定する PRF（1〜100）。真の値は分からないので、いくつかの値で試すことになります。
    power : float, 既定 0.80
        目標の検出力（効果が本当にあるとき、有意になる確率）。
    n_pilot : int, 既定 4000
        見積もりに使う仮想患者の数（1群あたり）。大きいほど正確で遅い。
    seed : int, 既定 0
        乱数の種。同じ seed なら同じ答えが返ります。
    reps : int, 既定 400
        1つの人数につき試験を何回まねて検出力を数えるか。
    n_max : int, 既定 20000
        探す人数の上限。
    verbose : bool, 既定 False
        True なら結果を1行表示する。

    返り値
    ------
    int（1群あたりの人数。対照群も同じ人数なので、全体はこの2倍）。
    n_max 人でも検出力が届かないときは numpy.inf（float）を返します。
    inf は run_trial に渡せないので、薬や設計を変えてください。

    やり方
    ------
    仮想患者を n_pilot 人作り、同じ患者で「薬あり」と「薬なし」を両方解きます。そこから
    治療群と対照群を n 人ずつ別々に引き直して、有意になる割合を数えます。n を二分探索して、割合が power を超える最小の n を返します。
    検定は評価項目1 がログランク検定、2・3 が t 検定（2群の分散は等しいと仮定）です。
    見積もりなので、seed を変えると答えが1割ほど揺れます（PRF 4、seed 0〜4 で
    薬A・評価項目2 は 25〜28人、薬D・評価項目2 は 149〜184人）。
    この人数ちょうどで試験をすると、実際の検出力は power の前後になります（75〜82% で確かめた）。
    seed を変えて何回か出す、少し多めに取る、などは各チームの判断です。1回およそ3秒かかります。
    """
    rng = np.random.default_rng(seed)
    pilot = _pilot(design, prf, n_pilot, rng)
    if _power_at(design, pilot, n_max, rng, max(reps // 4, 20)) < power:
        if verbose:
            print(f"薬{design.drug} PRF {prf:g} → 1群 {n_max} 人でも届かない")
        return np.inf
    lo, hi = 2, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if _power_at(design, pilot, mid, rng, reps) >= power:
            hi = mid
        else:
            lo = mid + 1
    if verbose:
        print(f"薬{design.drug} PRF {prf:g} 評価項目{design.endpoint} → 1群 {lo} 人")
    return int(lo)


# ============================================================
# 2. ウイルス量の変化を見るシミュレータ
# ============================================================
def simulate_viral_load(design, prf, n_treat=20, n_control=20, seed=0, observed=False):
    """② 組み入れた患者全員の、0.1日ごとのウイルス量（log10 copies/mL）を返す。

    組入れの基準（window, vl_min）を満たした人だけが並びます。0日目＝組入れ（来院）の日です。
    治療群は design の薬を飲み、対照群はプラセボ（効果なし）です。

    引数
    ----
    design : Design
        試験デザイン。使うのは drug, dose, interval_h, window, vl_min。
    prf : float
        仮定する PRF。
    n_treat, n_control : int, 既定 20
        治療群・対照群の人数。0 にするとその群は空になる。
    seed : int, 既定 0
        乱数の種。同じ seed なら同じ患者が出ます。別の患者を見たいときは変えてください。
    observed : bool, 既定 False
        True なら、測定誤差と検出限界を入れた「測ったらこう見える値」も付ける。

    返り値（dict）
    --------------
    days : 配列 (141,)
        0.0, 0.1, …, 14.0（組入れからの日数）。
    treat, control : 配列 (人数, 141)
        真のウイルス量。見やすさのため log10 で 0 未満は 0 にしてあります。
        （sample_size と run_trial は切る前の値で計算します。）
    treat_baseline, control_baseline : 配列 (人数,)
        来院時に1回だけ測った値（誤差あり）。組入れの判定と評価項目2・3 に使う値。
    treat_observed, control_observed : 配列 (人数, 141)  ※ observed=True のときだけ
        もし毎時点測ったらこう見える値。検出限界未満は 2.0 に置き換え。
        0日目の値は baseline と同じです（0日目の測定はベースラインの1回だけなので）。
    """
    rng = np.random.default_rng(seed)
    days = np.arange(0, int(round(TREAT_MAX_DAY / OUT_STEP)) + 1) * OUT_STEP
    res = {"days": days}
    for arm, n, dsg in (("treat", n_treat, design), ("control", n_control, None)):
        if n <= 0:
            res[arm] = np.empty((0, len(days))); continue
        pars, state, base, _ = _cohort(design, n, rng)
        lv = _solve_after_visit(pars, state, dsg, prf)
        res[arm] = np.maximum(lv, VL_DISPLAY_MIN)
        res[arm + "_baseline"] = base
        if observed:
            o, _ = _observe(lv, rng)          # 誤差は切る前の真の値に足す
            o[:, 0] = base                    # 0日目の測定はベースラインの1回だけ
            res[arm + "_observed"] = o
    return res


# ============================================================
# 3. 臨床試験を模倣するシミュレータ
# ============================================================
def _wave(sizes):
    t = np.arange(0, TRIAL_MAX_DAYS + 1, 1.0)
    y = np.zeros_like(t)
    for i, s in enumerate(sizes):
        y += WAVE_PEAK_SMALL * WAVE_SIZE[s] * np.exp(-0.5 * ((t - WAVE_PERIOD * (i + 0.5)) / WAVE_SD) ** 2)
    return t, y


def _visit_pdf():
    edges = np.arange(0, VISIT_MAX + 1.0, 1.0)
    cdf = stats.lognorm.cdf(np.maximum(edges, 1e-9), VISIT_SIGMA_LN, scale=VISIT_MEDIAN)
    p = np.diff(cdf)
    return p / cdf[-1]


def run_trial(design, prf, n_per_arm, seed=0):
    """③ 試験を1回まわし、検定の結果と、費用のもとになる回数・日数を返す。

    当日の採点は、この関数に提出された設計と真の PRF を入れて1回だけまわします。

    引数
    ----
    design : Design
        試験デザイン。
    prf : float
        PRF。練習では仮定した値を入れます。
    n_per_arm : int
        1群あたりの人数（2以上）。治療群・対照群（プラセボ）を同じ人数ずつ組み入れます。
    seed : int, 既定 0
        乱数の種。同じ seed なら同じ結果になります。運の良し悪しを見るには seed を変えて何回かまわします。

    返り値（dict）
    --------------
    p_value : float
        検定の p 値（両側）。評価項目1 はログランク検定、2・3 は t 検定。
    favorable : bool
        効果が良い向きに出たか。評価項目1 は治療群が早く陰性化、2・3 は治療群のほうがよく下がった。
    success : bool
        p_value < ALPHA（0.05）かつ favorable。試験の成功。
    effect_observed : float
        観測された差。向きは評価項目で違うので注意。
        評価項目1：陰性化までの日数の中央値の差（対照群 − 治療群、日）。正なら治療群が早い。
                    14日までに陰性化しなかった人は14日として数えた中央値です。
        評価項目2・3：平均の差（治療群 − 対照群、log10 または log10/日）。負なら治療群がよく下がった。
    n_per_arm, n_total : int
        1群あたりの人数と、両群を合わせた人数（2 × n_per_arm）。
    n_doses : int
        投与回数の合計（両群。対照群のプラセボも数える）。終わる日の投与も数えます。
    n_measurements : int
        検査回数の合計（両群）。来院時のベースラインはスクリーニングに数えるので含めない。
    days_total : float
        評価項目が得られるまでの日数の、全員の合計。
    days_mean : float
        同じく1人あたりの平均。
    scenarios : dict
        流行シナリオ 1〜4 ごとの dict。キーは次のとおり。
        name : str          シナリオの名前
        enroll_days : float  n_total 人を集め終わるまでの日数（集まらなければ None）
        screened : float     その間の来院数（スクリーニング数）。期待値なので小数
        duration_days : float 実施期間＝enroll_days ＋ 最後の人が評価項目を得るまでの日数（集まらなければ None）
        feasible : bool      3年以内に n_total 人が集まったか
        within_3y : bool     実施期間が3年（1095日）以内か。False なら試験は失敗

    組入れの速さは、作った仮想患者のうち基準を満たした割合から決めます。人数が少ないと、
    この割合が seed によって揺れます。
    """
    if not np.isfinite(n_per_arm) or int(n_per_arm) != n_per_arm or n_per_arm < 2:
        raise ValueError("n_per_arm は2以上の整数（sample_size が inf のときは設計を変える）")
    n_per_arm = int(n_per_arm)
    rng = np.random.default_rng(seed)
    days = design.measure_days()
    n_total = 2 * n_per_arm
    idx = np.arange(0, int(round(TREAT_MAX_DAY / OUT_STEP)) + 1) * OUT_STEP

    # --- 治療群と対照群を別々に作る
    arms = {}
    screened_sim = 0
    for arm, dsg in (("treat", design), ("control", None)):
        pars, state, base, scr = _cohort(design, n_per_arm, rng)
        screened_sim += scr
        lv = _solve_after_visit(pars, state, dsg, prf)
        tv = np.column_stack([np.interp(days, idx, lv[i]) for i in range(n_per_arm)]).T
        obs, neg = _observe(tv, rng)
        ep = _endpoint(design, base, obs, neg, days)
        stop = _days_to_endpoint(design, days, ep)
        arms[arm] = dict(ep=ep, stop=stop,
                         n_meas=_n_measurements(design, days, stop), n_dose=_n_doses(design, stop))

    # --- 検定（1回だけ）
    pval, good = _test(design, arms["treat"]["ep"], arms["control"]["ep"])
    if design.endpoint == 1:
        (ta, ea), (tb, eb) = arms["treat"]["ep"], arms["control"]["ep"]
        eff_obs = float(np.median(tb) - np.median(ta))
    else:
        a, b = arms["treat"]["ep"], arms["control"]["ep"]
        eff_obs = float(a.mean() - b.mean())
    good = bool(good)
    success = bool(pval < ALPHA) and good

    # --- 組入れにかかる期間（流行シナリオごと）
    pv = _visit_pdf()
    # 発症した人は全員いつか来院するので、来院の総数＝発症者数。
    # そのうち組入れに至る割合（窓の中に来院し、かつ来院時に陽性）は、コホートを作ったときの実測を使う
    p_enroll = n_total / max(screened_sim, 1)
    scen = {}
    for k, (name, sizes) in SCENARIOS.items():
        t, onset = _wave(sizes)
        visits = np.zeros_like(onset)
        for d, p in enumerate(pv):
            visits[d:] += p * onset[:len(onset) - d]
        enrolled = np.cumsum(visits * p_enroll)
        done = np.argmax(enrolled >= n_total) if (enrolled >= n_total).any() else None
        if done is None:
            scen[k] = dict(name=name, enroll_days=None, screened=float(np.cumsum(visits)[-1]),
                           feasible=False)
        else:
            scen[k] = dict(name=name, enroll_days=float(t[done]),
                           screened=float(np.cumsum(visits)[done]), feasible=True)

    stop_all = np.concatenate([arms["treat"]["stop"], arms["control"]["stop"]])
    res = dict(
        p_value=float(pval), favorable=good, success=success, effect_observed=eff_obs,
        n_per_arm=n_per_arm, n_total=n_total,
        n_doses=int(np.concatenate([arms["treat"]["n_dose"], arms["control"]["n_dose"]]).sum()),
        n_measurements=int(np.concatenate([arms["treat"]["n_meas"], arms["control"]["n_meas"]]).sum()),
        days_total=float(stop_all.sum()),
        days_mean=float(stop_all.mean()),
        scenarios=scen,
    )
    for k, v in scen.items():
        if v["feasible"]:
            v["duration_days"] = v["enroll_days"] + float(stop_all.max())
            v["within_3y"] = v["duration_days"] <= TRIAL_MAX_DAYS
        else:
            v["duration_days"] = None; v["within_3y"] = False
    return res


def benefit(design, prf, n=10000, seed=0):
    """利益の計算に使う「薬の本当の効果」を返す。試験が成功したときだけ、これが利益になる。

    指標：毎日（1〜14日目）ウイルス量を測ったとき、3回続けて陰性になった最初の測定日。
    14日までに3回続けて陰性にならなかった人は14日として数える。この日数の平均を
    治療群と対照群で比べ、対照群 − 治療群（治療群が何日早く陰性化するか）を返す。

    design の評価項目（endpoint, x, y, z）は使いません。使うのは drug, dose, interval_h,
    window, vl_min だけです。主要評価項目に何を選んでも、利益はこの共通の指標で決まります。

    引数
    ----
    design : Design
        試験デザイン。
    prf : float
        PRF。練習では仮定した値を入れます。採点では真の値を入れます。
    n : int, 既定 10000
        仮想患者の数。同じ患者で「薬あり」と「薬なし」を両方計算するので、差の誤差が小さい。
    seed : int, 既定 0
        乱数の種。

    返り値（dict）
    --------------
    benefit : float
        対照群の平均 − 治療群の平均（日）。正なら治療群が早く陰性化する。
    treat_mean, control_mean : float
        治療群・対照群の、3回続けて陰性になった最初の測定日の平均（日。陰性化しなければ14）。
    treat_cleared, control_cleared : float
        14日までに3回続けて陰性になった人の割合。
    n : int
        計算に使った人数。

    1万人で約2秒かかります。
    """
    if not np.isfinite(n) or int(n) != n or n < 2:
        raise ValueError("n は2以上の整数")
    n = int(n)
    rng = np.random.default_rng(seed)
    days = np.arange(1.0, TREAT_MAX_DAY + 1.0)          # 1, 2, ..., 14日目
    idx = np.arange(0, int(round(TREAT_MAX_DAY / OUT_STEP)) + 1) * OUT_STEP
    daily = Design(drug=design.drug, dose=design.dose, interval_h=design.interval_h,
                   window=design.window, vl_min=design.vl_min, endpoint=1, x=1, y=1, z=3)
    pars, state, base, _ = _cohort(daily, n, rng)
    noise = rng.normal(0, SIGMA_OBS, (n, len(days)))
    res = {}
    for arm, dsg in (("treat", daily), ("control", None)):
        lv = _solve_after_visit(pars, state, dsg, prf)
        tv = np.column_stack([np.interp(days, idx, lv[i]) for i in range(n)]).T
        neg = (tv + noise) < LOD_LOG10
        t, ev = _endpoint(daily, base, None, neg, days)
        t = np.where(ev, t, TREAT_MAX_DAY)
        res[arm] = (float(t.mean()), float(ev.mean()))
    return dict(benefit=res["control"][0] - res["treat"][0],
                treat_mean=res["treat"][0], control_mean=res["control"][0],
                treat_cleared=res["treat"][1], control_cleared=res["control"][1], n=n)


def _logrank(ta, ea, tb, eb, stats_only=False):
    """ログランク検定。stats_only なら (O−E, 分散) を返す（log ハザード比の1段階推定に使う）。"""
    t = np.concatenate([ta, tb]); e = np.concatenate([ea, eb])
    g = np.concatenate([np.ones(len(ta)), np.zeros(len(tb))])
    o_minus_e, var = 0.0, 0.0
    for u in np.unique(t[e]):
        at_risk = t >= u
        n1, n = at_risk[g == 1].sum(), at_risk.sum()
        d1, d = (at_risk & e & (t == u) & (g == 1)).sum(), (at_risk & e & (t == u)).sum()
        if n < 2 or d == 0:
            continue
        o_minus_e += d1 - d * n1 / n
        var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if stats_only:
        return o_minus_e, var
    if var <= 0:
        return 1.0
    return float(2 * (1 - stats.norm.cdf(abs(o_minus_e) / np.sqrt(var))))


if __name__ == "__main__":
    import time
    print("薬A・評価項目2（組入れ2日後の変化）・PRF 4 の例")
    d = Design(drug="A", dose=300, interval_h=12, window=3.0, vl_min=2.0, endpoint=2, x=2)
    t0 = time.perf_counter()
    n = sample_size(d, prf=4.0)
    print(f"  1群あたり {n} 人（{time.perf_counter()-t0:.1f}秒）")

    vl = simulate_viral_load(d, prf=4.0, n_treat=5, n_control=5, observed=True)
    print(f"  ウイルス量：治療群 {vl['treat'].shape}、対照群 {vl['control'].shape}"
          f"（0〜{TREAT_MAX_DAY:g}日を {OUT_STEP} 日刻み）")
    print(f"  5日目の中央値：治療 {np.median(vl['treat'][:, 50]):.2f}、対照 {np.median(vl['control'][:, 50]):.2f}")

    b = benefit(d, prf=4.0)
    print(f"  本当の効果：治療群が {b['benefit']:.2f} 日早く陰性化（1群 {b['n']} 人）")

    r = run_trial(d, prf=4.0, n_per_arm=n)
    print(f"  試験1回：p値 {r['p_value']:.4f}、成功 {r['success']}、"
          f"投与 {r['n_doses']}回、検査 {r['n_measurements']}回、合計 {r['days_total']:.0f}日")
    for k, v in r["scenarios"].items():
        print(f"    シナリオ{k} {v['name']}：組入れ {v['enroll_days']:.0f}日、"
              f"スクリーニング {v['screened']:.0f}人、実施 {v['duration_days']:.0f}日、"
              f"3年以内 {v['within_3y']}")
