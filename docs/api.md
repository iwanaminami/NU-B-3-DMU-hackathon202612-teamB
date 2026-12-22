# trialsim.py の使い方

trialsim.py は、抗ウイルス薬の第2相試験をシミュレーションする Python のモジュールです。
numpy と scipy だけで動きます。同じ説明は Python の中で `help(ts.sample_size)` のように表示できます。

```python
import trialsim as ts
```

## 全体の流れ

1. `ts.Design(...)` で試験デザインを作る
2. `ts.sample_size(design, prf)` で、1群あたりに必要な人数を出す
3. `ts.simulate_viral_load(design, prf, ...)` で、患者のウイルス量の推移を見る
4. `ts.run_trial(design, prf, n_per_arm)` で、試験を1回まわして費用のもとを見る
5. `ts.benefit(design, prf)` で、成功したときの利益のもとになる「薬の本当の効果」を見る
6. 決めた設計を `ts.save_design("design.json", design, n_per_arm)` で書き出して提出する

PRF（ヒトの IC50 ÷ 培養細胞の IC50）の真の値は分かりません。2〜4 では、自分たちが仮定した PRF を入れて試します。
当日の採点では、主催者が真の PRF を入れて 4 を1回だけまわし、成功したら 5 で利益を計算します。

| 関数・クラス | 何をするか | 返すもの | 時間の目安 |
|---|---|---|---|
| `Design` | 試験デザインをまとめる | Design | すぐ |
| `sample_size` | 必要な人数を出す | int（届かなければ inf） | 約3秒 |
| `simulate_viral_load` | ウイルス量の推移を作る | dict（配列） | 各群20人で1秒未満 |
| `run_trial` | 試験を1回まわす | dict（検定・回数・日数・期間） | 1群30人で約1秒 |
| `benefit` | 薬の本当の効果（利益のもと）を出す | dict | 約2秒 |
| `concentration` | 血中濃度を計算する | 配列 | すぐ |
| `effect` | 濃度から抗ウイルス効果を計算する | 配列 | すぐ |
| `prf_prior_sample` | PRF の事前分布から乱数を引く | float か配列 | すぐ |
| `save_design` / `load_design` | 提出ファイルを書く／読む | なし／(Design, int) | すぐ |

時間は、薬A・各群の人数が少ない設計を手元の Mac で測った値です。人数が多いほど長くかかります。

---

## Design：試験デザイン

```python
design = ts.Design(drug="A", dose=300, interval_h=12,
                   window=3.0, vl_min=2.0, endpoint=2, x=2, y=1, z=3)
```

参加者が決める項目をひとまとめにしたものです。作った時点で値を確かめ、範囲の外なら `ValueError` を出します。
書かなかった項目には既定値が入ります。`drug` だけは必ず指定します。

| 項目 | 型 | 既定値 | 意味 | 範囲 |
|---|---|---|---|---|
| `drug` | str | なし | 試験する薬 | `"A"` `"B"` `"C"` `"D"` |
| `dose` | float | 300 | 1回あたりの投与量（mg） | 0 より大きく 300 以下 |
| `interval_h` | float | 12 | 投与の間隔（時間）。12 なら1日2回、8 なら1日3回 | 正の数 |
| `window` | float | 3.0 | 組入れの基準1：発症から何日以内に来院した人を組み入れるか（日） | 正の数 |
| `vl_min` | float | 2.0 | 組入れの基準2：来院時のウイルス量の下限（log10 copies/mL） | 2.0（検出限界）以上 |
| `endpoint` | int | 2 | 主要評価項目の番号（下の表） | 1, 2, 3 |
| `x` | int | 2 | 組入れから何日目に最初の測定をするか | 1以上の整数 |
| `y` | int | 1 | 何日おきに測るか（評価項目1・3 だけで使う） | 1以上の整数 |
| `z` | int | 3 | 評価項目1：何回続けて陰性なら陰性化とするか／評価項目3：何回測るか | 1以上の整数 |

決まっていて変えられないこと：

- 投与は組入れの日（0日目）に1回目を行い、評価項目が得られる日まで続ける（最長14日）
- 対照群は治療群と同じ人数で、プラセボ（効果なし）を同じ回数飲む
- 来院時にウイルス量を1回だけ測る（ベースライン）。組入れの判定と評価項目2・3 に使う
- 観察は14日目まで
- 有意水準は両側 0.05（`ts.ALPHA`）。検定の方法は評価項目ごとに決まっている

### 評価項目

| endpoint | 何を比べるか | 測る日 | 評価項目が得られる日（投与と検査をやめる日） | 検定 |
|---|---|---|---|---|
| 1 | z回続けて陰性になった、その最初の測定日 | x, x+y, x+2y, …（14日まで） | z回目の陰性の日。14日までに満たさなければ14日（打ち切り） | ログランク検定 |
| 2 | x日目のウイルス量 − ベースライン（log10） | x | x日目 | t 検定 |
| 3 | ベースラインと z回の測定から求めた直線の傾き（log10 / 日） | x, x+y, …, x+y(z−1) | x+y(z−1) 日目 | t 検定 |

「陰性」は、測った値が検出限界（log10 で 2.0）未満のことです。評価項目2・3 では、検出限界未満の値を 2.0 として計算します。

最後の測定日が14日を超える組み合わせ（例：endpoint=3, x=3, y=4, z=4 → 最後の測定が15日目）はエラーになります。

### design.measure_days()

ベースラインのあとに測る日を返します。

```python
ts.Design(drug="A", endpoint=3, x=1, y=2, z=3).measure_days()
# array([1., 3., 5.])
```

評価項目1 では14日までの全部の日を返します。陰性化した人は途中で測定をやめるので、実際の回数はこれより少なくなります。

---

## sample_size：必要な人数を出す

```python
n = ts.sample_size(design, prf=4.0)
```

両側 0.05 の検定で、検出力が `power` 以上になる最小の1群あたりの人数を返します。

| 引数 | 型 | 既定値 | 意味 |
|---|---|---|---|
| `design` | Design | なし | 試験デザイン |
| `prf` | float | なし | 仮定する PRF（1〜100） |
| `power` | float | 0.80 | 目標の検出力（効果が本当にあるとき、有意になる確率） |
| `n_pilot` | int | 4000 | 見積もりに使う仮想患者の数（1群あたり）。大きいほど正確で遅い |
| `seed` | int | 0 | 乱数の種。同じ seed なら同じ答え |
| `reps` | int | 400 | 1つの人数につき、試験を何回まねて検出力を数えるか |
| `n_max` | int | 20000 | 探す人数の上限 |
| `verbose` | bool | False | True なら結果を1行表示する |

**返り値**：int（1群あたりの人数）。全体の人数はこの2倍です。
`n_max` 人でも検出力が届かないときは `numpy.inf`（float）を返します。inf は `run_trial` に渡せないので、薬や設計を変えてください。

**計算のしかた**：仮想患者を `n_pilot` 人だけ作り、同じ患者で「薬あり」と「薬なし」を両方計算します。そこから治療群と対照群を n 人ずつ別々に選び直して検定し、有意になった割合を検出力とします。
n を二分探索して、検出力が `power` を超える最小の n を返します。

**注意**：見積もりなので、seed を変えると答えが1割ほど変わります。

| 設計（PRF 4） | seed 0〜4 で出た人数 | seed 0 の人数で150回試験をしたときの成功の割合 |
|---|---|---|
| 薬A・評価項目2・x=2 | 25〜28人 | 80%（28人） |
| 薬A・評価項目1・x=1, y=1, z=3 | 28〜34人 | 75%（32人） |
| 薬A・評価項目3・x=1, y=1, z=3 | 36〜38人 | 76%（38人） |
| 薬D・評価項目2・x=2 | 149〜184人 | 82%（167人） |

この人数ちょうどで試験をすると、実際の検出力は 0.80 の前後で、少し下回ることもあります。seed を変えて何回か出すか、少し多めに取るかは、チームで決めてください。

```python
for prf in [1, 4, 10, 30]:
    print(prf, ts.sample_size(design, prf=prf))
```

---

## simulate_viral_load：ウイルス量の推移を見る

```python
vl = ts.simulate_viral_load(design, prf=4.0, n_treat=20, n_control=20, seed=0, observed=True)
```

組入れの基準（`window`, `vl_min`）を満たした患者全員の、0.1日ごとのウイルス量を返します。0日目は組入れ（来院）の日です。

| 引数 | 型 | 既定値 | 意味 |
|---|---|---|---|
| `design` | Design | なし | 試験デザイン。使うのは drug, dose, interval_h, window, vl_min |
| `prf` | float | なし | 仮定する PRF |
| `n_treat` | int | 20 | 治療群の人数。0 にすると空になる |
| `n_control` | int | 20 | 対照群の人数。0 にすると空になる |
| `seed` | int | 0 | 乱数の種。同じ seed なら同じ患者が出る。別の患者を見たいときは変える |
| `observed` | bool | False | True なら、測定誤差と検出限界を入れた値も付ける |

**返り値**：dict

| キー | 形 | 中身 |
|---|---|---|
| `days` | (141,) | 0.0, 0.1, …, 14.0（組入れからの日数） |
| `treat` | (n_treat, 141) | 治療群の真のウイルス量（log10 copies/mL） |
| `control` | (n_control, 141) | 対照群の真のウイルス量 |
| `treat_baseline` | (n_treat,) | 治療群が来院時に1回だけ測った値（誤差あり） |
| `control_baseline` | (n_control,) | 対照群の同じ値 |
| `treat_observed` | (n_treat, 141) | `observed=True` のときだけ。毎時点測ったらこう見える値 |
| `control_observed` | (n_control, 141) | 同上 |

- `treat`・`control` は、見やすくするため log10 で 0 未満を 0 にしてあります。`sample_size` と `run_trial` は切る前の値で計算します
- `*_observed` は検出限界未満を 2.0 に置き換えた値です。0日目の値は `*_baseline` と同じです（0日目の測定はベースラインの1回だけなので）
- 0日目に検出限界より低く見える人がいるのは、真の値が低くても、測定の誤差でベースラインが `vl_min` 以上に出て組み入れられたためです

```python
import matplotlib.pyplot as plt
for row in vl["control"]:
    plt.plot(vl["days"], row, color="gray", alpha=0.4)
for row in vl["treat"]:
    plt.plot(vl["days"], row, color="tab:blue", alpha=0.6)
plt.axhline(ts.LOD_LOG10, ls="--", color="k")
plt.xlabel("組入れからの日数")
plt.ylabel("log10 ウイルス量")
```

---

## run_trial：試験を1回まわす

```python
r = ts.run_trial(design, prf=4.0, n_per_arm=30, seed=0)
```

治療群と対照群を `n_per_arm` 人ずつ組み入れて試験を1回まわし、検定の結果と、費用のもとになる回数・日数を返します。

| 引数 | 型 | 既定値 | 意味 |
|---|---|---|---|
| `design` | Design | なし | 試験デザイン |
| `prf` | float | なし | PRF。練習では仮定した値を入れる |
| `n_per_arm` | int | なし | 1群あたりの人数（2以上の整数） |
| `seed` | int | 0 | 乱数の種。同じ seed なら同じ結果。運の良し悪しを見るには seed を変えて何回かまわす |

**返り値**：dict

| キー | 型 | 中身 |
|---|---|---|
| `p_value` | float | 検定の p 値（両側） |
| `favorable` | bool | 効果が良い向きに出たか。評価項目1 は治療群が早く陰性化、2・3 は治療群のほうがよく下がった |
| `success` | bool | `p_value < 0.05` かつ `favorable`。試験の成功 |
| `effect_observed` | float | 観測された差（向きに注意。下の説明） |
| `n_per_arm` | int | 1群あたりの人数 |
| `n_total` | int | 両群を合わせた人数（2 × n_per_arm） |
| `n_doses` | int | 投与回数の合計（両群。対照群のプラセボも数える。終わる日の投与も数える） |
| `n_measurements` | int | 検査回数の合計（両群。ベースラインはスクリーニングに数えるので含めない） |
| `days_total` | float | 評価項目が得られるまでの日数の、全員の合計 |
| `days_mean` | float | 同じく1人あたりの平均 |
| `scenarios` | dict | 流行シナリオ 1〜4 ごとの結果（下の表） |

`effect_observed` の向き：

- 評価項目1：陰性化までの日数の中央値の差（対照群 − 治療群、日）。正なら治療群が早い。14日までに陰性化しなかった人は14日として中央値を取っています
- 評価項目2：x日目の変化の平均の差（治療群 − 対照群、log10）。負なら治療群がよく下がった
- 評価項目3：傾きの平均の差（治療群 − 対照群、log10 / 日）。負なら治療群が速く下がった

`scenarios[k]`（k = 1, 2, 3, 4）の中身：

| キー | 型 | 中身 |
|---|---|---|
| `name` | str | シナリオの名前（流行初期・流行中・流行縮小期・エンデミック期） |
| `enroll_days` | float か None | `n_total` 人を集め終わるまでの日数。3年で集まらなければ None |
| `screened` | float | その間の来院数（スクリーニング数）。期待値なので小数 |
| `duration_days` | float か None | 実施期間＝`enroll_days` ＋ 最後の人が評価項目を得るまでの日数 |
| `feasible` | bool | 3年以内に `n_total` 人が集まったか |
| `within_3y` | bool | 実施期間が3年（1095日）以内か。False なら試験は失敗 |

組入れの速さは、作った仮想患者のうち基準を満たした割合（組入れ率）から決めます。人数が少ないと、この割合が seed によって揺れます。

```python
r = ts.run_trial(design, prf=4.0, n_per_arm=30)
print(r["success"], r["p_value"], r["n_doses"], r["n_measurements"])
for k, s in r["scenarios"].items():
    print(k, s["name"], s["enroll_days"], s["duration_days"], s["within_3y"])
```

運の良し悪しを見るには、seed を変えて成功の割合を数えます。

```python
wins = [ts.run_trial(design, prf=4.0, n_per_arm=30, seed=s)["success"] for s in range(20)]
print(sum(wins) / len(wins))
```

---

## benefit：薬の本当の効果（利益のもと）

```python
b = ts.benefit(design, prf=4.0)
print(b["benefit"])     # 治療群が何日早く陰性化するか
```

試験が成功したときの利益は、この値から計算します（換算の係数は当日に発表）。試験で観測された差（`effect_observed`）ではありません。

**指標**：毎日（1〜14日目）ウイルス量を測ったとき、3回続けて陰性になった最初の測定日。14日までに3回続けて陰性にならなかった人は14日として数えます。この日数の平均を治療群と対照群で比べます。

- 主要評価項目（`endpoint`, `x`, `y`, `z`）に何を選んでも、利益はこの共通の指標で決まります
- 組入れの基準（`window`, `vl_min`）、投与量（`dose`）、投与の間隔（`interval_h`）は design のものを使います。早く組み入れたり、投与の回数を増やしたりした効果は利益に入ります
- 同じ患者で「薬あり」と「薬なし」を両方計算するので、差の誤差は小さい（薬A・PRF 4 で seed を変えても 3.00 と 2.96）

| 引数 | 型 | 既定値 | 意味 |
|---|---|---|---|
| `design` | Design | なし | 試験デザイン。使うのは drug, dose, interval_h, window, vl_min |
| `prf` | float | なし | PRF。練習では仮定した値。採点では真の値 |
| `n` | int | 10000 | 仮想患者の数 |
| `seed` | int | 0 | 乱数の種 |

**返り値**：dict

| キー | 型 | 中身 |
|---|---|---|
| `benefit` | float | 対照群の平均 − 治療群の平均（日）。正なら治療群が早く陰性化する |
| `treat_mean` | float | 治療群の、3回続けて陰性になった最初の測定日の平均（日） |
| `control_mean` | float | 対照群の同じ値 |
| `treat_cleared` | float | 治療群で、14日までに3回続けて陰性になった人の割合 |
| `control_cleared` | float | 対照群の同じ割合 |
| `n` | int | 計算に使った人数 |

`benefit` は負になることもあります。効き目の弱い薬は、ウイルスが減るのを遅らせて、陰性化までの期間をかえって延ばすことがあるためです。

```python
for prf in [1, 4, 10, 30]:
    print(prf, round(ts.benefit(design, prf=prf)["benefit"], 2))
```

---

## concentration：血中濃度

```python
import numpy as np
t = np.linspace(0, 3, 301)          # 組入れから3日間
c = ts.concentration(design, t)     # ng/mL
```

| 引数 | 型 | 意味 |
|---|---|---|
| `design` | Design | 使うのは drug（半減期）、dose、interval_h |
| `t` | float か配列 | 組入れ（1回目の投与）からの時間（日） |

**返り値**：t と同じ形の配列（ng/mL）。0日目から `interval_h` ごとに14日目まで投与を続けるものとして計算します。

## effect：抗ウイルス効果

```python
eps = ts.effect(c, prf=4.0)
```

ε = Emax·C^n / (C^n + (PRF·IC50)^n) を返します（Emax 0.99、IC50 100 ng/mL、n 1.5）。

| 引数 | 型 | 既定値 | 意味 |
|---|---|---|---|
| `conc` | float か配列 | なし | 血中濃度（ng/mL） |
| `prf` | float | 1 | PRF。1 なら培養細胞と同じ効き方、10 ならヒトでは10倍の濃度が要る |

**返り値**：conc と同じ形の配列（0〜0.99）。ε = 0.9 なら、薬が作用する過程が 90% 抑えられます（薬A・B はウイルスの産生、薬C・D は新しい感染）。

## prf_prior_sample：PRF の事前分布

```python
rng = np.random.default_rng(1)
prfs = ts.prf_prior_sample(rng, size=1000)
```

PRF の事前分布から乱数を引きます。真の PRF も、当日この分布から1回だけ引きます。分布の形は [model.md](model.md) にあります。

| 引数 | 型 | 既定値 | 意味 |
|---|---|---|---|
| `rng` | numpy.random.Generator | 省略可 | 乱数生成器。省略すると毎回ちがう値になる |
| `size` | int か tuple | 省略可 | 引く個数。省略すると float を1つ返す |

---

## save_design / load_design：提出ファイル

```python
ts.save_design("design.json", design, n_per_arm=30, team="チーム名", memo="薬Aを選んだ理由など")
design, n_per_arm = ts.load_design("design.json")
```

| 引数（save_design） | 型 | 意味 |
|---|---|---|
| `path` | str | 書き出す先 |
| `design` | Design | 提出する試験デザイン |
| `n_per_arm` | int | 1群あたりの人数 |
| `team` | str | チーム名 |
| `memo` | str | 判断の理由など（採点には使わない） |

`load_design(path)` は `(Design, n_per_arm)` を返します。ファイルの中身は [rules.md](rules.md) の見本を見てください。

---

## 定数（よく使うもの）

| 名前 | 値 | 意味 |
|---|---|---|
| `ts.DRUGS` | dict | 薬ごとの作用する過程（`target`）と半減期（`t_half_h`、時間） |
| `ts.DOSE_MAX` | 300.0 | 1回の投与量の上限（mg） |
| `ts.LOD_LOG10` | 2.0 | 検出限界（log10 copies/mL） |
| `ts.TREAT_MAX_DAY` | 14.0 | 投与と観察の上限（組入れからの日数） |
| `ts.ALPHA` | 0.05 | 有意水準（両側） |
| `ts.SCENARIOS` | dict | 流行シナリオ 1〜4 の名前と波の並び |

モデルのパラメータ（`ts.POP`, `ts.CV`, `ts.SIGMA_OBS` など）の意味は [model.md](model.md) にあります。

## よくあるエラー

| エラー | 原因 | 直し方 |
|---|---|---|
| `dose は 0 より大きく 300 mg 以下` | dose が 300 を超えた | 300 以下にする。足りなければ interval_h を短くする |
| `測定が 14 日を超える` | x + y(z−1) が14を超えた | x・y・z を小さくする |
| `vl_min は検出限界 2.0 以上` | vl_min が 2.0 未満 | 2.0 以上にする |
| `n_per_arm は2以上の整数` | `sample_size` が inf を返し、それを渡した | 薬や設計を変える |
