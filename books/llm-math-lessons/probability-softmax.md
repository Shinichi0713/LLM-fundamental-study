---
title: "確率とソフトマックス ― 次の単語を決める仕組み"
---

## 1. なぜ確率が必要か

第4章までで、LLM はトークンをベクトルとして表現し、内積によって「意味的な近さ」を測ることを学びました。しかし、モデルの最終的な出力は「次のトークンは猫です」という断定ではなく、**「次のトークンが猫である確率は 0.15、犬である確率は 0.08、...」** という**確率分布**です。

これには2つの理由があります。

1. **言語の本質的な非決定性**：「私は東京に」の次は「行く」も「住む」も文法的に正しい
2. **学習の数学的合理性**：確率分布として出力することで、損失関数（クロスエントロピー）を微分可能にし、勾配降下法による学習が可能になる

本章では、確率論の基礎からソフトマックス関数の数学的構造、そして LLM における役割までを一貫して構築します。

## 2. 確率論の数学的基礎

### 2.1 確率空間

確率論は**測度論**に基づいて厳密に定式化されます。確率空間は3つ組 $(\Omega, \mathcal{F}, P)$ で定義されます。

- **標本空間** $\Omega$：起こりうるすべての結果の集合
- **事象族** $\mathcal{F}$：$\Omega$ の部分集合の集合（シグマ代数）
- **確率測度** $P: \mathcal{F} \to [0, 1]$：各事象に確率を対応させる関数

確率測度 $P$ は以下の**コルモゴロフの公理**を満たします。

**(P1) 非負性**：任意の $A \in \mathcal{F}$ に対して $P(A) \geq 0$

**(P2) 正規化**：$P(\Omega) = 1$

**(P3) 可算加法性**：互いに排反な事象列 $A_1, A_2, \ldots$（$i \neq j$ のとき $A_i \cap A_j = \emptyset$）に対して

$$
P\left(\bigcup_{i=1}^{\infty} A_i\right) = \sum_{i=1}^{\infty} P(A_i)
$$

> **核心ポイント**
> LLM の出力は、語彙 $V$ を標本空間とする**離散確率分布**です。$P(w)$ は「文脈が与えられたときに次のトークンが $w$ である確率」を表します。

### 2.2 離散確率分布

語彙 $V = \{w_1, w_2, \ldots, w_N\}$（$N = |V|$）上の離散確率分布は、以下を満たす関数 $p: V \to [0, 1]$ です。

$$
\sum_{i=1}^{N} p(w_i) = 1, \quad p(w_i) \geq 0 \text{ for all } i
$$

LLM の出力層は、この条件を満たす $p$ を生成する必要があります。

### 2.3 条件付き確率

2つの事象 $A, B$ に対して、$P(B) > 0$ のとき**条件付き確率**を

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

と定義します。$B$ が起こったという情報のもとで $A$ が起こる確率です。

**乗法定理（積の確率）**は、条件付き確率の定義を変形したものです。

$$
P(A \cap B) = P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)
$$

これを $n$ 個の事象に拡張すると、

$$
P(A_1 \cap A_2 \cap \cdots \cap A_n) = P(A_1) \cdot P(A_2 \mid A_1) \cdot P(A_3 \mid A_1 \cap A_2) \cdots P(A_n \mid A_1 \cap \cdots \cap A_{n-1})
$$

### 2.4 LLM と自己回帰モデル

LLM は**自己回帰モデル（autoregressive model）** です。トークン列 $w_1, w_2, \ldots, w_T$ の同時確率を、条件付き確率の積として分解します。

$$
P(w_1, w_2, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, \ldots, w_{t-1})
$$

これは**確率の連鎖律（Chain Rule of Probability）** です。LLM は各 $P(w_t \mid w_1, \ldots, w_{t-1})$ をニューラルネットワークで近似しています。

**具体例**：「猫が走る」という文の確率

$$
P(\text{猫}, \text{が}, \text{走る}) = P(\text{猫}) \cdot P(\text{が} \mid \text{猫}) \cdot P(\text{走る} \mid \text{猫}, \text{が})
$$

### 2.5 ベイズの定理

乗法定理より

$$
P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)
$$

したがって $P(B) > 0$ のとき、

$$
P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}
$$

これが**ベイズの定理（Bayes' Theorem）**です。各項には名前が付いています。

| 項              | 名前                  | 意味                                  |
| --------------- | --------------------- | ------------------------------------- |
| $P(A)$        | 事前確率（prior）     | 観測前の$A$ の確率                  |
| $P(B \mid A)$ | 尤度（likelihood）    | $A$ のもとでの $B$ の起こりやすさ |
| $P(A \mid B)$ | 事後確率（posterior） | $B$ を観測した後の $A$ の確率     |
| $P(B)$        | 証拠（evidence）      | $B$ が起こる総確率                  |

**具体例**：ベイズの定理の数値例

- $P(\text{雨}) = 0.2$（事前確率：雨の日の割合）
- $P(\text{曇} \mid \text{雨}) = 0.9$（尤度：雨の日に曇っている割合）
- $P(\text{曇}) = 0.45$（証拠：曇りの日の総割合）

$$
P(\text{雨} \mid \text{曇}) = \frac{0.9 \times 0.2}{0.45} = \frac{0.18}{0.45} = 0.4
$$

曇っていると観測したときの雨の確率は 40% です。

**全確率の公式**：

互いに排反で全体を覆う事象 $A_1, \ldots, A_n$（$\bigcup_i A_i = \Omega$）に対して

$$
P(B) = \sum_{i=1}^{n} P(B \mid A_i) \cdot P(A_i)
$$

これを用いると、ベイズの定理の分母を展開できます。

## 3. 情報理論の基礎

### 3.1 自己情報量

事象 $A$ が起こったときの「驚き」の大きさを**自己情報量（self-information）** といいます。

$$
I(A) = -\log_2 P(A)
$$

- $P(A) = 1$（確実）なら $I(A) = 0$（驚きなし）
- $P(A) = 0.5$ なら $I(A) = 1$ bit
- $P(A) \to 0$ なら $I(A) \to \infty$（非常に驚き）

### 3.2 シャノン・エントロピー

確率分布 $p$ の**シャノン・エントロピー（Shannon Entropy）** は、自己情報量の期待値です。

$$
H(p) = -\sum_{i=1}^{N} p_i \log_2 p_i = \sum_{i=1}^{N} p_i \log_2 \frac{1}{p_i}
$$

エントロピーは「分布の不確実性の大きさ」を表します。

- 一様分布 $p_i = \frac{1}{N}$ のとき、$H(p) = \log_2 N$（最大）
- 一点分布 $p_k = 1, p_{i \neq k} = 0$ のとき、$H(p) = 0$（最小）

**具体例**：$N = 4$ のとき

| 分布                          | $H(p)$                                                                       |
| ----------------------------- | ------------------------------------------------------------------------------ |
| $[0.25, 0.25, 0.25, 0.25]$  | $\log_2 4 = 2$ bits                                                          |
| $[0.5, 0.25, 0.125, 0.125]$ | $0.5 \times 1 + 0.25 \times 2 + 0.125 \times 3 + 0.125 \times 3 = 1.75$ bits |
| $[1, 0, 0, 0]$              | $0$ bits                                                                     |

### 3.3 KLダイバージェンス

2つの確率分布 $p$ と $q$ の違いを測る**KLダイバージェンス（Kullback-Leibler divergence）** は

$$
D_{KL}(p \,\|\, q) = \sum_{i=1}^{N} p_i \log \frac{p_i}{q_i}
$$

と定義されます。$D_{KL}(p \,\|\, q) \geq 0$ で、等号成立は $p = q$ のときのみです（ギブスの不等式）。

**KLダイバージェンスとエントロピーの関係**：

$$
D_{KL}(p \,\|\, q) = \underbrace{-\sum_i p_i \log q_i}_{\text{クロスエントロピ } H(p, q)} - \underbrace{\left(-\sum_i p_i \log p_i\right)}_{\text{エントロピー } H(p)}
$$

すなわち

$$
H(p, q) = H(p) + D_{KL}(p \,\|\, q)
$$

LLM の学習では、モデルの予測分布 $q$ を真の分布 $p$（one-hot ラベル）に近づけることで、クロスエントロピー $H(p, q)$ を最小化します。これは $D_{KL}(p \,\|\, q)$ を最小化することと等価です。

### 3.4 温度とエントロピーの関係

温度 $T$ を導入したソフトマックス分布

$$
p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

のエントロピー $H(p(T))$ は $T$ の増加関数です。

- $T \to 0$：$p$ は一点分布に近づき、$H(p) \to 0$（最小エントロピー）
- $T \to \infty$：$p$ は一様分布に近づき、$H(p) \to \log N$（最大エントロピー）

したがって、温度は**出力分布のエントロピーを制御するパラメータ**として解釈できます。

## 4. ソフトマックス関数の数学的構造

### 4.1 定義と基本性質

$\mathbf{z} = (z_1, z_2, \ldots, z_N) \in \mathbb{R}^N$ に対するソフトマックス関数は

$$
\mathrm{softmax}(z_i) = \frac{\exp(z_i)}{\sum_{j=1}^{N} \exp(z_j)}
$$

と定義されます。

**性質1：確率分布としての整合性**

$$
\sum_{i=1}^{N} \mathrm{softmax}(z_i) = \frac{\sum_i \exp(z_i)}{\sum_j \exp(z_j)} = 1, \quad \mathrm{softmax}(z_i) > 0
$$

**性質2：不変性（translation invariance）**

任意の定数 $c \in \mathbb{R}$ に対して

$$
\mathrm{softmax}(z_i + c) = \frac{\exp(z_i + c)}{\sum_j \exp(z_j + c)} = \frac{\exp(z_i) \exp(c)}{\exp(c) \sum_j \exp(z_j)} = \mathrm{softmax}(z_i)
$$

これが数値安定化（最大値を引くトリック）の理論的根拠になります。

**性質3：単調性**

$z_i > z_j$ ならば $\mathrm{softmax}(z_i) > \mathrm{softmax}(z_j)$ です。ロジットの大小関係は確率の大小関係を保ちます。

### 4.2 ソフトマックスとボルツマン分布

ソフトマックス分布は**ボルツマン分布（Boltzmann distribution）** または**ギブス分布（Gibbs distribution）** と呼ばれる統計力学の分布と同型です。

エネルギー $E_i$ を持つ状態 $i$ の確率は

$$
p_i = \frac{\exp(-E_i / k_B T)}{\sum_j \exp(-E_j / k_B T)}
$$

ここで $k_B$ はボルツマン定数、$T$ は温度です。ソフトマックスでは $E_i = -z_i$ と対応させると、

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

となります。つまり、**ロジットは「負のエネルギー」**、**温度は統計力学の温度**と対応しています。

- エネルギーが低い（ロジットが大きい）状態ほど確率が高い
- 温度が低いほど低エネルギー状態に集中（鋭い分布）
- 温度が高いほど各状態に分散（平坦な分布）

### 4.3 ソフトマックスの微分

ソフトマックスは**微分可能**であり、その勾配は簡潔な形を持ちます。

$$
\frac{\partial \, \mathrm{softmax}(z_i)}{\partial z_j} = \mathrm{softmax}(z_i) \left( \delta_{ij} - \mathrm{softmax}(z_j) \right)
$$

ここで $\delta_{ij}$ はクロネッカーのデルタです。

**証明：**

$p_i = \frac{e^{z_i}}{\sum_k e^{z_k}}$ とおく。

$i = j$ のとき、

$$
\frac{\partial p_i}{\partial z_i} = \frac{e^{z_i} \sum_k e^{z_k} - e^{z_i} \cdot e^{z_i}}{(\sum_k e^{z_k})^2} = p_i (1 - p_i)
$$

$i \neq j$ のとき、

$$
\frac{\partial p_i}{\partial z_j} = \frac{0 \cdot \sum_k e^{z_k} - e^{z_i} \cdot e^{z_j}}{(\sum_k e^{z_k})^2} = -p_i p_j
$$

まとめると

$$
\frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j)
$$

$\square$

この勾配の形は、$i = j$ のとき正、$i \neq j$ のとき負になります。これは「正解クラスのロジットを上げ、他クラスのロジットを下げる」学習の方向性を数学的に保証します。

### 4.4 ソフトマックスと凸性

ソフトマックスの対数は**凹関数（concave function）** です。これは最適化の収束性に重要です。

負の対数確率 $-\log p_i$ は**凸関数（convex function）** であり、クロスエントロピー損失の凸性の基礎になります。


## 5. 数値安定性と log-sum-exp trick

### 5.1 オーバーフロー問題

$z_i$ が大きい（例：$z_i = 1000$）とき、$\exp(1000)$ は浮動小数点ではオーバーフローします。一方、$z_i$ が小さい（例：$z_i = -1000$）とき、$\exp(-1000)$ はアンダーフローして 0 になります。

### 5.2 数値安定化の原理

性質2（不変性）より、$m = \max_j z_j$ を引いてもソフトマックスの値は変わりません。

$$
\mathrm{softmax}(z_i) = \frac{\exp(z_i - m)}{\sum_j \exp(z_j - m)}
$$

このとき、最大の項の指数は $\exp(0) = 1$ になり、他の項は $\exp(\text{負の値}) \leq 1$ です。したがって分子も分母もオーバーフローしません。

### 5.3 log-sum-exp trick

対数確率 $\log \mathrm{softmax}(z_i)$ を計算するときも同様のトリックが使えます。

$$
\log \mathrm{softmax}(z_i) = z_i - m - \log \sum_j \exp(z_j - m)
$$

ここで $\log \sum_j \exp(z_j - m)$ は**log-sum-exp（LSE）**と呼ばれます。$z_j - m \leq 0$ なので、指数は 1 以下になり安定します。

**具体例**：$\mathbf{z} = [1000, 1002, 998]$

$m = 1002$ とすると

$$
\mathrm{softmax}(z_1) = \frac{\exp(-2)}{\exp(-2) + \exp(0) + \exp(-4)} = \frac{0.135}{0.135 + 1 + 0.018} \approx 0.117
$$

オーバーフローなしで計算できます。


## 6. 温度パラメータの詳細な解析

### 6.1 温度の定義と効果

温度 $T > 0$ を導入したソフトマックスは

$$
p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

と書けます。

**$T \to 0^+$ の極限（鋭い分布）**：

$z_{\max} = \max_j z_j$ とすると、$z_{\max}$ を与えるインデックスを $i^*$ とします。

$$
\lim_{T \to 0^+} p_i(T) = \begin{cases} 1 & (i = i^*) \\ 0 & (i \neq i^*) \end{cases}
$$

これは**argmax**操作に収束します。生成文が決定的になります。

**$T \to \infty$ の極限（平坦な分布）**：

$$
\lim_{T \to \infty} p_i(T) = \frac{1}{N}
$$

一様分布に収束します。生成文が完全にランダムになります。

### 6.2 温度とエントロピーの関係（詳細）

$p_i(T)$ のエントロピーは

$$
H(T) = -\sum_{i=1}^{N} p_i(T) \log p_i(T)
$$

$\frac{dH}{dT} > 0$（エントロピーは $T$ の増加関数）を証明します。

$p_i(T) = \frac{e^{z_i/T}}{Z(T)}$（$Z(T) = \sum_j e^{z_j/T}$ は分配関数）とおくと、

$$
\frac{\partial p_i}{\partial T} = p_i \cdot \frac{\langle z \rangle - z_i}{T^2}
$$

ここで $\langle z \rangle = \sum_j p_j z_j$ はロジットの期待値です。

エントロピーの $T$ 微分は

$$
\frac{dH}{dT} = -\sum_i \frac{\partial p_i}{\partial T} (\log p_i + 1) = \frac{1}{T^2} \sum_i p_i (z_i - \langle z \rangle) \log p_i
$$

$\sum_i p_i (z_i - \langle z \rangle) = 0$ より、$\frac{dH}{dT}$ の符号は $z_i$ と $\log p_i$ の共分散の符号に依存します。$z_i$ が大きいほど $p_i$ も大きいので、$\log p_i$ も大きくなり、共分散は正です。したがって $\frac{dH}{dT} > 0$。$\square$

### 6.3 実用上の温度設定

| 温度                 | 効果                       | 使用場面                   |
| -------------------- | -------------------------- | -------------------------- |
| $T = 0.1$〜$0.5$ | 鋭い分布、高品質・低多様性 | コード生成、正確性重視     |
| $T = 0.7$〜$1.0$ | バランス                   | 一般的な対話、文章生成     |
| $T = 1.2$〜$1.5$ | やや平坦、創造性増加       | 創作、ブレインストーミング |
| $T > 2.0$          | ほぼ一様、無秩序           | 通常は使用しない           |


## 7. LLM におけるソフトマックスの役割

### 7.1 出力層

第3章で見た Weight Tying による logits $\mathbf{z} = E\mathbf{u} \in \mathbb{R}^N$ にソフトマックスを適用して、次のトークンの確率分布を得ます。

$$
P(w_i \mid \text{context}) = \mathrm{softmax}(z_i) = \frac{\exp(z_i)}{\sum_j \exp(z_j)}
$$

### 7.2 Attention 重み

第4章で見た Scaled Dot-Product Attention のスコア行列 $\tilde{S} = \frac{QK^\top}{\sqrt{d_k}}$ に対して、各行にソフトマックスを適用します。

$$
A_{ij} = \mathrm{softmax}(\tilde{S}_{i,:})_j = \frac{\exp(\tilde{S}_{ij})}{\sum_{j'} \exp(\tilde{S}_{ij'})}
$$

各行 $i$ は「トークン $i$ が各トークン $j$ にどれだけ注意を向けるか」の確率分布です。

### 7.3 損失関数との接続

学習時、正解トークンの ID を $y$ とすると、クロスエントロピー損失は

$$
\mathcal{L} = -\log P(y \mid \text{context}) = -\log \mathrm{softmax}(z_y) = -z_y + \log \sum_j \exp(z_j)
$$

これは $z_y$ を大きくし、他の $z_j$ を小さくする方向に勾配を与えます（第7章で詳述）。


## 8. コードによる検証

### 8.1 ソフトマックスの基本

```python
import numpy as np

# 手計算例: z = [2.0, 1.0, 0.1]
z = np.array([2.0, 1.0, 0.1])
exp_z = np.exp(z)
p = exp_z / exp_z.sum()
print(f"ソフトマックス: {p}")  # [0.659 0.242 0.099]
assert np.isclose(p.sum(), 1.0)
assert np.all(p > 0)

# 大小関係の保持
assert np.argmax(p) == np.argmax(z)  # 最大ロジットが最大確率
```

### 8.2 数値安定化の検証

```python
# 大きな値でのオーバーフロー対策
z_large = np.array([1000.0, 1002.0, 998.0])

# 安定化なし（オーバーフローする可能性あり）
try:
    exp_z = np.exp(z_large)
    p_unstable = exp_z / exp_z.sum()
    print(f"安定化なし: {p_unstable}")
except Exception as e:
    print(f"安定化なしでエラー: {e}")

# 安定化あり
m = z_large.max()
exp_z_stable = np.exp(z_large - m)
p_stable = exp_z_stable / exp_z_stable.sum()
print(f"安定化あり: {p_stable}")  # [0.119 1.0 0.018]（正規化前）
# 正規化後: [0.105 0.881 0.014]
```

### 8.3 温度の効果

```python
import matplotlib.pyplot as plt

z = np.array([2.0, 1.0, 0.5, 0.1])
T_list = [0.1, 0.5, 1.0, 2.0, 5.0]

fig, axes = plt.subplots(1, len(T_list), figsize=(15, 3))
for idx, T in enumerate(T_list):
    exp_z = np.exp(z / T)
    p = exp_z / exp_z.sum()
    axes[idx].bar(range(len(z)), p)
    axes[idx].set_title(f"T = {T}")
    axes[idx].set_ylim(0, 1)
    axes[idx].set_xticks(range(len(z)))

plt.tight_layout()
plt.savefig("temperature_effect.png", dpi=150)
plt.show()

# エントロピーの計算
for T in T_list:
    exp_z = np.exp(z / T)
    p = exp_z / exp_z.sum()
    entropy = -np.sum(p * np.log2(p + 1e-12))
    print(f"T = {T}: エントロピー = {entropy:.4f} bits")
```

### 8.4 勾配の検証

```python
# ソフトマックスの勾配を数値微分で検証
z = np.array([1.0, 0.5, -0.5])

def softmax(z):
    exp_z = np.exp(z - z.max())
    return exp_z / exp_z.sum()

p = softmax(z)
N = len(z)

# 解析的勾配
analytical = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        analytical[i, j] = p[i] * ((i == j) - p[j])

# 数値微分
eps = 1e-5
numerical = np.zeros((N, N))
for j in range(N):
    z_plus = z.copy()
    z_plus[j] += eps
    p_plus = softmax(z_plus)
    numerical[:, j] = (p_plus - p) / eps

assert np.allclose(analytical, numerical, atol=1e-4)
print("ソフトマックス勾配の検証: OK")
print(f"解析的勾配:\n{analytical}")
```

### 8.5 クロスエントロピー損失

```python
# クロスエントロピー損失の計算
z = np.array([2.0, 1.0, 0.1])  # logits
y_true = 0  # 正解は ID 0

# ソフトマックス
exp_z = np.exp(z - z.max())
p = exp_z / exp_z.sum()

# クロスエントロピー = -log(p[y_true])
loss = -np.log(p[y_true])
print(f"正解確率: {p[y_true]:.4f}")
print(f"クロスエントロピー損失: {loss:.4f}")

# 手計算で確認
# loss = -z[y_true] + log(sum(exp(z)))
loss_manual = -z[y_true] + np.log(np.sum(np.exp(z)))
assert np.isclose(loss, loss_manual)
```


## 9. まとめ

本章では、確率論の基礎からソフトマックスの数学的構造、そして LLM における役割までを構築しました。

| 概念               | 数学的内容                                               | LLMでの役割                        |
| ------------------ | -------------------------------------------------------- | ---------------------------------- |
| 確率空間           | $(\Omega, \mathcal{F}, P)$                             | 語彙上の離散確率分布の基礎         |
| 条件付き確率       | $P(A \mid B) = P(A \cap B) / P(B)$                     | 文脈に応じた次トークンの確率       |
| 連鎖律             | $P(w_1, \ldots, w_T) = \prod_t P(w_t \mid w_{<t})$     | 自己回帰モデルの確率分解           |
| ベイズの定理       | $P(A \mid B) = P(B \mid A)P(A) / P(B)$                 | 事前知識と観測の統合               |
| エントロピー       | $H(p) = -\sum p_i \log p_i$                            | 分布の不確実性の定量化             |
| KLダイバージェンス | $D_{KL}(p \\| q) = \sum p_i \log(p_i/q_i)$             | モデル予測と真の分布の差           |
| ソフトマックス     | $\exp(z_i) / \sum \exp(z_j)$                           | logits から確率分布への変換        |
| ボルツマン分布     | $\exp(-E_i/T) / Z$                                     | ソフトマックスの統計力学的解釈     |
| 温度               | $T$                                                    | エントロピー制御、生成の多様性調整 |
| 数値安定化         | $\exp(z_i - m) / \sum \exp(z_j - m)$                   | オーバーフロー防止                 |
| 勾配               | $\partial p_i / \partial z_j = p_i(\delta_{ij} - p_j)$ | 学習方向の数学的保証               |

次章では、モデルがこの確率分布を改善していくための「学習の数学」、すなわち**微分と勾配**に進みます。ソフトマックスの勾配が、損失関数の最小化にどう寄与するかを学びます。


## 演習問題

以下の問題を**手計算 → コード検証**の順で解いてください。

### 問1（手計算）：ソフトマックス

$\mathbf{z} = [1, 0, 0]$ のソフトマックスを求めよ（$e^1 \approx 2.718$、$e^0 = 1$ を使用）。また、$\sum_i p_i = 1$ を確認せよ。

### 問2（手計算）：温度の効果

問1の logits に温度 $T = 0.5$ と $T = 2.0$ を適用した分布をそれぞれ求めよ。各分布のエントロピーを計算し、温度がエントロピーに与える影響を論じよ。

### 問3（理論）：ベイズの定理

ある病気の罹患率は 1% です。検査の精度は「罹患者の 99% が陽性」「非罹患者の 95% が陰性」です。検査で陽性だったとき、実際に罹患している確率をベイズの定理で求めよ。この結果が示す「ベイズの定理の驚き」を説明せよ。

### 問4（理論）：連鎖律

文 "A B C" の確率を $P(A, B, C) = P(A)P(B \mid A)P(C \mid A, B)$ と分解せよ。$P(A) = 0.3$、$P(B \mid A) = 0.5$、$P(C \mid A, B) = 0.4$ のとき、$P(A, B, C)$ を求めよ。

### 問5（手計算）：ソフトマックスの勾配

$\mathbf{z} = [1, 0]$ のソフトマックスを $\mathbf{p} = [p_1, p_2]$ とするとき、$\frac{\partial p_1}{\partial z_1}$、$\frac{\partial p_1}{\partial z_2}$、$\frac{\partial p_2}{\partial z_1}$、$\frac{\partial p_2}{\partial z_2}$ を計算せよ。

### 問6（コード）：数値安定化の比較

$\mathbf{z} = [1000, 1001, 999]$ に対して、安定化なしと安定化ありのソフトマックスを計算し、結果を比較せよ。numpy の `np.exp` の振る舞いを観察せよ。

### 問7（コード）：エントロピーと KL ダイバージェンス

以下の2つの分布を用いて、エントロピーと KL ダイバージェンスを計算せよ。

```python
p = np.array([0.5, 0.25, 0.125, 0.125])
q = np.array([0.4, 0.3, 0.2, 0.1])
```

$H(p)$、$H(p, q)$、$D_{KL}(p \\| q)$ を計算し、$H(p, q) = H(p) + D_{KL}(p \\| q)$ を検証せよ。

### 問8（コード）：温度とエントロピーの関係

$\mathbf{z} = [2.0, 1.0, 0.5, 0.1, -0.3]$ に対して、$T = 0.1, 0.2, \ldots, 5.0$ の範囲でエントロピーを計算し、$T$ と $H$ の関係をプロットせよ。$\frac{dH}{dT} > 0$ を数値的に確認せよ。

### 問9（応用）：クロスエントロピー損失の勾配

$\mathbf{z} = [2.0, 1.0, 0.1]$、正解ラベル $y = 0$ のとき、損失 $\mathcal{L} = -\log p_y$ の $\mathbf{z}$ に対する勾配 $\nabla_{\mathbf{z}} \mathcal{L}$ を計算せよ。ソフトマックスの勾配の式を用いて手計算し、数値微分で検証せよ。

<details>
<summary>解答を表示</summary>

### 問1

分母は $e^1 + e^0 + e^0 = 2.718 + 1 + 1 = 4.718$。

$$
p_1 = \frac{2.718}{4.718} \approx 0.576, \quad
p_2 = p_3 = \frac{1}{4.718} \approx 0.212
$$

和: $0.576 + 0.212 + 0.212 = 1.000$。

```python
import numpy as np
z = np.array([1.0, 0.0, 0.0])
exp_z = np.exp(z)
p = exp_z / exp_z.sum()
print(p)  # [0.576 0.212 0.212]
assert np.isclose(p.sum(), 1.0)
```

### 問2

$T = 0.5$：$\mathbf{z}/T = [2, 0, 0]$、分母 $= e^2 + 1 + 1 = 7.389 + 2 = 9.389$

$$
p = \left[\frac{7.389}{9.389}, \frac{1}{9.389}, \frac{1}{9.389}\right] \approx [0.787, 0.107, 0.107]
$$

エントロピー: $H = -(0.787 \log_2 0.787 + 2 \times 0.107 \log_2 0.107) \approx 0.74$ bits

$T = 2.0$：$\mathbf{z}/T = [0.5, 0, 0]$、分母 $= e^{0.5} + 1 + 1 = 1.649 + 2 = 3.649$

$$
p = \left[\frac{1.649}{3.649}, \frac{1}{3.649}, \frac{1}{3.649}\right] \approx [0.452, 0.274, 0.274]
$$

エントロピー: $H \approx 1.51$ bits

$T$ が大きいほどエントロピーが大きくなり、分布が平坦になる。

```python
import numpy as np

def softmax_with_temp(z, T):
    exp_z = np.exp(z / T)
    return exp_z / exp_z.sum()

def entropy(p):
    return -np.sum(p * np.log2(p + 1e-12))

z = np.array([1.0, 0.0, 0.0])
for T in [0.5, 1.0, 2.0]:
    p = softmax_with_temp(z, T)
    print(f"T={T}: p={p}, H={entropy(p):.4f} bits")
```

### 問3

- $P(\text{罹患}) = 0.01$（事前確率）
- $P(\text{陽性} \mid \text{罹患}) = 0.99$（感度）
- $P(\text{陰性} \mid \text{非罹患}) = 0.95$、したがって $P(\text{陽性} \mid \text{非罹患}) = 0.05$

全確率の公式より

$$
P(\text{陽性}) = P(\text{陽性} \mid \text{罹患})P(\text{罹患}) + P(\text{陽性} \mid \text{非罹患})P(\text{非罹患})
$$

$$
= 0.99 \times 0.01 + 0.05 \times 0.99 = 0.0099 + 0.0495 = 0.0594
$$

ベイズの定理より

$$
P(\text{罹患} \mid \text{陽性}) = \frac{0.99 \times 0.01}{0.0594} = \frac{0.0099}{0.0594} \approx 0.167
$$

検査で陽性でも、実際の罹患確率は約 **16.7%** しかありません。病気の罹患率が低い（1%）ため、偽陽性の数が真陽性を上回るからです。

### 問4

$$
P(A, B, C) = P(A) \cdot P(B \mid A) \cdot P(C \mid A, B) = 0.3 \times 0.5 \times 0.4 = 0.06
$$

### 問5

$p_1 = \frac{e^1}{e^1 + e^0} = \frac{e}{e + 1} \approx 0.731$、$p_2 = \frac{1}{e + 1} \approx 0.269$

$$
\frac{\partial p_1}{\partial z_1} = p_1(1 - p_1) = 0.731 \times 0.269 \approx 0.197
$$

$$
\frac{\partial p_1}{\partial z_2} = -p_1 p_2 = -0.731 \times 0.269 \approx -0.197
$$

$$
\frac{\partial p_2}{\partial z_1} = -p_2 p_1 = -0.197
$$

$$
\frac{\partial p_2}{\partial z_2} = p_2(1 - p_2) = 0.269 \times 0.731 \approx 0.197
$$

### 問6

```python
import numpy as np

z = np.array([1000.0, 1001.0, 999.0])

# 安定化なし
exp_z = np.exp(z)
print(f"exp(z) = {exp_z}")  # [inf inf inf]（オーバーフロー）

# 安定化あり
m = z.max()
exp_z_stable = np.exp(z - m)
p = exp_z_stable / exp_z_stable.sum()
print(f"安定化後の確率: {p}")  # [0.119 0.881 0.014]
```

### 問7

```python
import numpy as np

p = np.array([0.5, 0.25, 0.125, 0.125])
q = np.array([0.4, 0.3, 0.2, 0.1])

# エントロピー H(p)
H_p = -np.sum(p * np.log2(p))
print(f"H(p) = {H_p:.4f} bits")

# クロスエントロピー H(p, q)
H_pq = -np.sum(p * np.log2(q))
print(f"H(p, q) = {H_pq:.4f} bits")

# KLダイバージェンス
KL = np.sum(p * np.log2(p / q))
print(f"D_KL(p || q) = {KL:.4f} bits")

# 検証
assert np.isclose(H_pq, H_p + KL, atol=1e-10)
print("H(p, q) = H(p) + D_KL(p || q): OK")
```

結果の例: $H(p) \approx 1.75$ bits、$H(p, q) \approx 1.90$ bits、$D_{KL}(p \\| q) \approx 0.15$ bits

### 問8

```python
import numpy as np
import matplotlib.pyplot as plt

z = np.array([2.0, 1.0, 0.5, 0.1, -0.3])
T_vals = np.linspace(0.1, 5.0, 100)
entropies = []

for T in T_vals:
    exp_z = np.exp(z / T)
    p = exp_z / exp_z.sum()
    H = -np.sum(p * np.log2(p + 1e-12))
    entropies.append(H)

# dH/dT > 0 を確認
dH = np.diff(entropies)
assert np.all(dH >= -1e-10), "エントロピーが減少している箇所あり"

plt.figure(figsize=(8, 5))
plt.plot(T_vals, entropies, linewidth=2)
plt.xlabel("Temperature T")
plt.ylabel("Entropy H (bits)")
plt.title("Temperature vs Entropy")
plt.grid(True, alpha=0.3)
plt.axhline(y=np.log2(len(z)), color="r", linestyle="--", label=f"Max entropy = {np.log2(len(z)):.2f}")
plt.legend()
plt.tight_layout()
plt.savefig("temp_entropy.png", dpi=150)
plt.show()
```

### 問9

損失: $\mathcal{L} = -\log p_y = -z_y + \log \sum_j \exp(z_j)$

$\frac{\partial \mathcal{L}}{\partial z_i}$ を計算する。

$i = y$（正解クラス）のとき、

$$
\frac{\partial \mathcal{L}}{\partial z_y} = -1 + \frac{\exp(z_y)}{\sum_j \exp(z_j)} = -1 + p_y
$$

$i \neq y$ のとき、

$$
\frac{\partial \mathcal{L}}{\partial z_i} = \frac{\exp(z_i)}{\sum_j \exp(z_j)} = p_i
$$

まとめると

$$
\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbf{1}[i = y]
$$

```python
import numpy as np

z = np.array([2.0, 1.0, 0.1])
y = 0

# ソフトマックス
exp_z = np.exp(z - z.max())
p = exp_z / exp_z.sum()

# 解析的勾配
grad = p.copy()
grad[y] -= 1
print(f"解析的勾配: {grad}")  # [p_0 - 1, p_1, p_2]

# 数値微分で検証
eps = 1e-5
def loss(z):
    exp_z = np.exp(z - z.max())
    p = exp_z / exp_z.sum()
    return -np.log(p[y])

grad_num = np.zeros_like(z)
for i in range(len(z)):
    z_plus = z.copy()
    z_plus[i] += eps
    grad_num[i] = (loss(z_plus) - loss(z)) / eps

assert np.allclose(grad, grad_num, atol=1e-4)
print("勾配の検証: OK")
```

</details>
