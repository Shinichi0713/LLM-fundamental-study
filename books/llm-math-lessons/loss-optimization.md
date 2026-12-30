---
title: "損失関数と最適化 ― モデルを賢くする"
---

> LLMを支える数学入門 第7章
> 前提知識：第5章「確率とソフトマックス」、第6章「微分と勾配」

## 1. 損失関数の数学的定義

### 1.1 損失関数とは

教師あり学習では、データセット $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$（$\mathbf{x}_i \in \mathcal{X}$ は入力、$y_i \in \mathcal{Y}$ は正解）とモデル $f_{\boldsymbol{\theta}}: \mathcal{X} \to \mathcal{Y}$ が与えられます。損失関数（loss function）$\ell: \mathcal{Y} \times \mathcal{Y} \to \mathbb{R}_{\geq 0}$ は、予測 $f_{\boldsymbol{\theta}}(\mathbf{x}_i)$ と正解 $y_i$ の「ずれ」を定量化します。

経験損失（empirical loss）は

$$
L(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^{N} \ell(f_{\boldsymbol{\theta}}(\mathbf{x}_i), y_i)
$$

学習の目標は

$$
\boldsymbol{\theta}^* = \arg\min_{\boldsymbol{\theta}} L(\boldsymbol{\theta})
$$

を求めることです。

### 1.2 損失関数が満たすべき性質

良い損失関数は以下を満たすことが望ましいです。

1. **非負性**：$\ell(\hat{y}, y) \geq 0$
2. **一致性**：$\ell(y, y) = 0$（予予測が正解なら損失は 0）
3. **識別性**：$\ell(\hat{y}, y) = 0 \Rightarrow \hat{y} = y$
4. **微分可能性**：勾配に基づく最適化のため、$\boldsymbol{\theta}$ で偏微分可能であること

### 1.3 凸性（Convexity）

関数 $L: \mathbb{R}^d \to \mathbb{R}$ が**凸（convex）**であるとは、任意の $\boldsymbol{\theta}_1, \boldsymbol{\theta}_2 \in \mathbb{R}^d$ と $\lambda \in [0, 1]$ に対して

$$
L(\lambda \boldsymbol{\theta}_1 + (1-\lambda) \boldsymbol{\theta}_2) \leq \lambda L(\boldsymbol{\theta}_1) + (1-\lambda) L(\boldsymbol{\theta}_2)
$$

が成り立つことをいいます。

凸関数の重要性：
- 局所最小値が大域最小値と一致（最適解に到達しやすい）
- 勾配降下法の収束が保証される

**定理**：$L$ が凸で微分可能なら、$\nabla L(\boldsymbol{\theta}^*) = \mathbf{0}$ は大域最小値の必要十分条件です。

残念ながら、ニューラルネットワークの損失関数は一般に非凸です。しかし、高次元空間ではサドル点の方が局所最小値より多く、実務上は勾配降下法が実用的な解を見つけることが知られています。

---

## 2. 交差エントロピー損失の情報理論的基礎

### 2.1 KLダイバージェンスとの関係

正解分布を $q$（通常は one-hot：$q(y) = 1$、他は $0$）、モデルの予測分布を $p_{\boldsymbol{\theta}}$ とします。KLダイバージェンスは

$$
D_{\mathrm{KL}}(q \| p_{\boldsymbol{\theta}}) = \sum_{k} q(k) \log \frac{q(k)}{p_{\boldsymbol{\theta}}(k)} = \underbrace{-\sum_{k} q(k) \log p_{\boldsymbol{\theta}}(k)}_{\text{交差エントロピー } H(q, p_{\boldsymbol{\theta}})}} - \underbrace{\left(-\sum_{k} q(k) \log q(k)\right)}_{\text{エントロピー } H(q)}
$$

$q$ が one-hot（$q(y) = 1$）のとき $H(q) = 0$ なので

$$
D_{\mathrm{KL}}(q \| p_{\boldsymbol{\theta}}) = -\log p_{\boldsymbol{\theta}}(y) = H(q, p_{\boldsymbol{\theta}})
$$

したがって、交差エントロピー損失は「モデルの分布 $p_{\boldsymbol{\theta}}$ が真の分布 $q$ からどれだけ離れているか」を測っています。

### 2.2 なぜ対数を使うのか

確率の積は小さな値が連続するとアンダーフローします。$P(w_1, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_{<t})$ に対数を取ると

$$
\log P = \sum_{t=1}^{T} \log P(w_t \mid w_{<t})
$$

和に変換されるため、数値的に安定します。また、対数関数 $\log x$ は $x > 0$ で単調増加なので、$\log P$ を最大化することと $P$ を最大化することは同値です。

### 2.3 交差エントロピーの性質

**性質 1**：$p(y) \to 0$ のとき $-\log p(y) \to +\infty$。正解に極めて低い確率を割り当てると強く罰せられます。

**性質 2**：$p(y) = 1$ のとき $-\log p(y) = 0$。完全な予測では損失は 0 です。

**性質 3**：ソフトマックスと組み合わせると、勾配が $\mathbf{p} - \mathbf{y}$ という単純な形になります（第6章で導出済み）。

| 正解トークンへの確率 $p(y)$ | 損失 $-\log p(y)$ |
|---:|---:|
| 0.99 | 0.010 |
| 0.9 | 0.105 |
| 0.5 | 0.693 |
| 0.1 | 2.303 |
| 0.01 | 4.605 |
| 0.001 | 6.908 |

$p(y) = 0.01$（1% の確信）の損失は $p(y) = 0.5$（50% の確信）の約 6.6 倍です。対数の急増性により、自信を持って間違えると強く罰せられます。

### 2.4 系列全体の損失

LLM では系列長 $T$ の各位置で次トークンを予測します。系列全体の平均負の対数尤度は

$$
L = -\frac{1}{T} \sum_{t=1}^{T} \log P_{\boldsymbol{\theta}}(w_t \mid w_{<t})
$$

これは**パープレキシティ（perplexity）**の対数版です。

$$
\mathrm{PPL} = \exp(L) = \exp\left(-\frac{1}{T} \sum_{t=1}^{T} \log P_{\boldsymbol{\theta}}(w_t \mid w_{<t})\right)
$$

パープレキシティは「モデルが次のトークンを選ぶときの選択肢の平均数」を表し、値が小さいほど良いモデルです。

---

## 3. MSE vs 交差エントロピー：なぜ分類で交差エントロピーか

### 3.1 平均二乗誤差（MSE）

回帰問題で標準的な損失です。

$$
\ell_{\mathrm{MSE}}(\hat{y}, y) = (\hat{y} - y)^2
$$

### 3.2 分類問題での比較

次トークン予測は $K$ クラス（語彙数 $|V|$）の分類問題です。MSE を使う場合、one-hot ベクトル $\mathbf{y}$ とソフトマックス出力 $\mathbf{\hat{y}}$ の間で

$$
\ell_{\mathrm{MSE}} = \|\mathbf{\hat{y}} - \mathbf{y}\|^2 = \sum_{k=1}^{K} (\hat{y}_k - y_k)^2
$$

正解クラス $y$ のみ $y_y = 1$、他は 0 なので

$$
\ell_{\mathrm{MSE}} = (\hat{y}_y - 1)^2 + \sum_{k \neq y} \hat{y}_k^2
$$

**勾配の比較**：

交差エントロピー：$\frac{\partial L}{\partial z_i} = \hat{y}_i - y_i$（$z_i$ はロジット）

MSE + ソフトマックス：$\frac{\partial L}{\partial z_i} = 2(\hat{y}_i - y_i) \hat{y}_i (1 - \hat{y}_i)$（連鎖律より）

MSE の勾配は $\hat{y}_i(1 - \hat{y}_i)$ の項を含みます。$\hat{y}_i$ が 0 または 1 に近いとき、この項はほぼ 0 になり、勾配が消失します。特に正解クラスの確率が低い初期学習段階では、更新がほとんど起こりません。

交差エントロピーは $\hat{y}_i(1 - \hat{y}_i)$ の項を含まないため、$\hat{y}_y$ が小さくても大きな勾配が流れます。

### 3.3 確率的解釈

交差エントロピー損失は**最尤推定（Maximum Likelihood Estimation, MLE）**に対応します。データ $\mathcal{D}$ が与えられたとき、パラメータ $\boldsymbol{\theta}$ の尤度は

$$
P(\mathcal{D} \mid \boldsymbol{\theta}) = \prod_{i=1}^{N} P(y_i \mid \mathbf{x}_i; \boldsymbol{\theta})
$$

対数尤度を最大化することは、交差エントロピー損失を最小化することと同値です。

$$
\arg\max_{\boldsymbol{\theta}} \log P(\mathcal{D} \mid \boldsymbol{\theta}) = \arg\min_{\boldsymbol{\theta}} \left(-\sum_{i=1}^{N} \log P(y_i \mid \mathbf{x}_i; \boldsymbol{\theta})\right)
$$

---

## 4. 最適化の数学的基礎

### 4.1 最適化問題の定式化

損失関数 $L: \mathbb{R}^d \to \mathbb{R}$ に対して、大域最小値 $\boldsymbol{\theta}^*$ を求めます。

**定義（Lipschitz連続）**：$L$ が $L_0$-Lipschitz 連続とは、任意の $\boldsymbol{\theta}_1, \boldsymbol{\theta}_2$ に対して

$$
|L(\boldsymbol{\theta}_1) - L(\boldsymbol{\theta}_2)| \leq L_0 \|\boldsymbol{\theta}_1 - \boldsymbol{\theta}_2\|
$$

が成り立つことです。

**定義（平滑性）**：$L$ が $\beta$-平滑（smooth、勾配が $\beta$-Lipschitz）とは、任意の $\boldsymbol{\theta}_1, \boldsymbol{\theta}_2$ に対して

$$
\|\nabla L(\boldsymbol{\theta}_1) - \nabla L(\boldsymbol{\theta}_2)\| \leq \beta \|\boldsymbol{\theta}_1 - \boldsymbol{\theta}_2\|
$$

が成り立つことです。

### 4.2 凸関数における勾配降下法の収束

$L$ が凸で $\beta$-平滑なとき、学習率 $\eta = 1/\beta$ とすると、$T$ ステップ後の収束率は

$$
L(\boldsymbol{\theta}_T) - L(\boldsymbol{\theta}^*) \leq \frac{\beta \|\boldsymbol{\theta}_0 - \boldsymbol{\theta}^*\|^2}{2T}
$$

これは $O(1/T)$ の収束です。$\epsilon$ 精度で最適解に近づくには $T = O(1/\epsilon)$ ステップ必要です。

**証明の要点**：$\beta$-平滑性より

$$
L(\boldsymbol{\theta}_{t+1}) \leq L(\boldsymbol{\theta}_t) + \nabla L(\boldsymbol{\theta}_t)^\top (\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t) + \frac{\beta}{2} \|\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t\|^2
$$

$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla L(\boldsymbol{\theta}_t)$ を代入すると

$$
L(\boldsymbol{\theta}_{t+1}) \leq L(\boldsymbol{\theta}_t) - \eta \left(1 - \frac{\beta\eta}{2}\right) \|\nabla L(\boldsymbol{\theta}_t)\|^2
$$

$\eta = 1/\beta$ とすると $1 - \beta\eta/2 = 1/2$ なので

$$
L(\boldsymbol{\theta}_{t+1}) \leq L(\boldsymbol{\theta}_t) - \frac{1}{2\beta} \|\nabla L(\boldsymbol{\theta}_t)\|^2
$$

凸性より $L(\boldsymbol{\theta}_t) - L(\boldsymbol{\theta}^*) \leq \nabla L(\boldsymbol{\theta}_t)^\top (\boldsymbol{\theta}_t - \boldsymbol{\theta}^*)$ です。テレスコープ和を取ると $O(1/T)$ の収束が得られます。$\square$

### 4.3 強凸関数の場合

$L$ が $\alpha$-強凸（$\alpha > 0$）のとき、$O(\rho^T)$（指数関数的）な収束が得られます。ここで $\rho = 1 - \alpha/\beta$（$\beta$ は平滑パラメータ）です。

ニューラルネットワークの損失関数は一般に強凸ではないため、この保証は適用されません。

---

## 5. 確率的勾配降下法（SGD）

### 5.1 ミニバッチ勾配の統計的性質

全データの勾配を $\mathbf{g} = \nabla L(\boldsymbol{\theta})$、ミニバッチ $B$（サイズ $m$）の勾配を $\mathbf{g}_B = \frac{1}{m} \sum_{i \in B} \nabla \ell_i(\boldsymbol{\theta})$ とします。

$\mathbf{g}_B$ は $\mathbf{g}$ の**不偏推定量**です。

$$
E_B[\mathbf{g}_B] = \mathbf{g}
$$

**分散の削減**：個々の勾配の分散を $\sigma^2 = \mathrm{Var}(\nabla \ell_i(\boldsymbol{\theta}))$ とすると、ミニバッチ勾配の分散は

$$
\mathrm{Var}(\mathbf{g}_B) = \frac{\sigma^2}{m}
$$

ミニバッチサイズ $m$ を大きくすると、勾配推定の分散が $1/m$ に比例して減少します。

### 5.2 SGD の収束

$L$ が凸で $\beta$-平滑、$E[\|\mathbf{g}_B\|^2] \leq G^2$ とすると、学習率 $\eta_t = \eta_0 / \sqrt{t}$ で

$$
E[L(\bar{\boldsymbol{\theta}}_T)] - L(\boldsymbol{\theta}^*) \leq \frac{\|\boldsymbol{\theta}_0 - \boldsymbol{\theta}^*\|^2}{2\eta_0\sqrt{T}} + \frac{\eta_0 G^2 \sqrt{T}}{2T} = O\left(\frac{1}{\sqrt{T}}\right)
$$

ここで $\bar{\boldsymbol{\theta}}_T = \frac{1}{T} \sum_{t=1}^{T} \boldsymbol{\theta}_t$ は平均軌跡です。全勾配降下法の $O(1/T)$ に対して SGD は $O(1/\sqrt{T})$ と遅いですが、1ステップあたりの計算コストが $1/N$ なので、トータルでは効率的です。

---

## 6. Momentum と Nesterov Accelerated Gradient

### 6.1 Momentum の定式化

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla L(\boldsymbol{\theta}_t)
$$

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{v}_{t+1}
$$

$\beta \in [0, 1)$ はモーメンタム係数です。$\beta = 0.9$ が一般的です。

**直感的解釈**：更新方向 $\mathbf{v}_t$ に「慣性」が働きます。谷に沿った方向では加速し、振動方向では打ち消し合います。

### 6.2 Momentum の収束改善

凸関数で $\beta = \frac{t-1}{t+2}$（ポリャックのモーメンタム）とすると、収束率が $O(1/T^2)$ に改善します。これは全勾配降下法の $O(1/T)$ を上回ります。

### 6.3 Nesterov Accelerated Gradient (NAG)

Momentum の先読み版です。

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla L(\boldsymbol{\theta}_t - \eta \beta \mathbf{v}_t)
$$

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{v}_{t+1}
$$

「現在の位置ではなく、慣性で移動した先の位置での勾配」を使います。これにより、谷の手前で減速を始められます。

---

## 7. Adam と AdamW

### 7.1 Adam のアルゴリズム

Adam（Adaptive Moment Estimation）は、勾配の1次モーメント（平均）と2次モーメント（分散）の推定値を使います。

**ハイパーパラメータ**：$\beta_1$（1次モーメントの減衰率、通常 0.9）、$\beta_2$（2次モーメントの減衰率、通常 0.999）、$\epsilon$（数値安定化、通常 $10^{-8}$）

各ステップ $t$：

1. ミニバッチ勾配：$\mathbf{g}_t = \nabla L_B(\boldsymbol{\theta}_t)$
2. 1次モーメントの更新：$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t$
3. 2次モーメントの更新：$\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$（要素ごとの積）
4. バイアス補正：$\hat{\mathbf{m}}_t = \mathbf{m}_t / (1 - \beta_1^t)$、$\hat{\mathbf{v}}_t = \mathbf{v}_t / (1 - \beta_2^t)$
5. パラメータ更新：$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \cdot \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$

### 7.2 バイアス補正の数学

$\mathbf{m}_t$ の期待値を計算すると

$$
E[\mathbf{m}_t] = E\left[\sum_{i=1}^{t} (1-\beta_1)\beta_1^{t-i} \mathbf{g}_i\right] = (1-\beta_1^t) E[\mathbf{g}_t]
$$

初期ステップでは $\beta_1^t$ が 1 に近く、$\mathbf{m}_t$ が 0 に偏ります。$\hat{\mathbf{m}}_t = \mathbf{m}_t / (1 - \beta_1^t)$ とすることで、このバイアスを補正します。

### 7.3 AdamW

従来の Adam に L2 正則化を加える場合、勾配に $\lambda \boldsymbol{\theta}$ を加えてから Adam の適応的学習率を適用します。しかし、これは「勾配の大きさに応じて重み減衰の効果が変化する」という問題があります。

AdamW は重み減衰を**更新ステップの後に直接適用**します。

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda \boldsymbol{\theta}_t\right)
$$

これにより、重み減衰の効果が勾配のスケールに依存しなくなり、正則化がより安定します。LLM の学習では AdamW が標準です。

---

## 8. 学習率スケジュール

### 8.1 ステップ減衰（Step Decay）

一定のエポックごとに学習率を $\gamma$ 倍（通常 $\gamma = 0.1$）に減衰させます。

$$
\eta_t = \eta_0 \cdot \gamma^{\lfloor t / T_0 \rfloor}
$$

### 8.2 指数減衰（Exponential Decay）

$$
\eta_t = \eta_0 \cdot e^{-\lambda t}
$$

### 8.3 コサイン減衰（Cosine Annealing）

$$
\eta_t = \eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot \frac{1 + \cos(\frac{t}{T_{\max}}\pi)}{2}
$$

$\eta_{\min}$ は通常 0、$\eta_{\max}$ は初期学習率です。学習後半で滑らかに減衰します。

### 8.4 ウォームアップ（Warmup）

学習初期の $T_w$ ステップで学習率を線形に増加させます。

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_w} \quad (t \leq T_w)
$$

Transformer では $T_w = 4000$ などが使われました。これにより、初期の大きな勾配によるパラメータの暴走を防ぎます。

**なぜウォームアップが必要か**：学習初期はパラメータがランダムに近く、勾配のノルムが大きくなりがちです。特に Adam の2次モーメント $\mathbf{v}_t$ は初期値 0 から始まり、最初の数ステップで推定値が不安定です。ウォームアップにより、大きな更新を避けつつ $\mathbf{v}_t$ の推定を安定化させます。

### 8.5 ウォームアップ + コサイン減衰の組み合わせ

LLM の学習で一般的なスケジュールです。

$$
\eta_t = \begin{cases}
\eta_{\max} \cdot \frac{t}{T_w} & (t \leq T_w) \\
\eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot \frac{1 + \cos(\frac{t - T_w}{T_{\max} - T_w}\pi)}{2} & (t > T_w)
\end{cases}
$$

---

## 9. ミニバッチ学習の統計的基礎

### 9.1 ミニバッチ勾配の分散

個々の勾配 $\nabla \ell_i(\boldsymbol{\theta})$ の分散を $\sigma^2$、ミニバッチサイズを $m$ とすると、ミニバッチ勾配の分散は

$$
\mathrm{Var}\left(\frac{1}{m} \sum_{i \in B} \nabla \ell_i(\boldsymbol{\theta})\right) = \frac{\sigma^2}{m}
$$

$m$ を 4 倍にすると、分散は $1/4$ に減少します。しかし、1ステップあたりの計算コストも 4 倍になります。

### 9.2 バッチサイズと学習率の関係

大きなバッチサイズ $m$ に対しては、学習率を $\sqrt{m}$ 倍または $m$ 倍にスケールすると効率的です（Linear Scaling Rule）。

$$
\eta_{\mathrm{new}} = \eta_{\mathrm{base}} \cdot \frac{m_{\mathrm{new}}}{m_{\mathrm{base}}}
$$

これは、バッチサイズを大きくしたときに勾配の分散が減少するため、より大きな学習率でも安定して学習できることに基づいています。

### 9.3 エポックとイテレーション

- **エポック（epoch）**：データセット全体を1周すること。$1 \text{ epoch} = N / m$ イテレーション。
- **イテレーション（iteration）**：1回のミニバッチ更新。

---

## 10. コードによる検証

### 10.1 交差エントロピー損失の性質

```python
import math
import torch
import torch.nn.functional as F

# 損失の急増性の検証
probs = [0.99, 0.9, 0.5, 0.1, 0.01, 0.001]
for p in probs:
    loss = -math.log(p)
    print(f"p={p:6.3f}: loss={loss:.3f}")

# ソフトマックス + 交差エントロピーの勾配の簡潔さ
logits = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
target = torch.tensor([0])
loss = F.cross_entropy(logits.unsqueeze(0), target)
loss.backward()

# 勾配 = p - y（one-hot）
p = F.softmax(logits.detach(), dim=0)
expected = p.clone()
expected[target] -= 1
assert torch.allclose(logits.grad, expected, atol=1e-5)
print(f"勾配: {logits.grad}")
```

### 10.2 MSE vs 交差エントロピーの勾配比較

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([1.0, 0.5, 0.1], requires_grad=True)
target = torch.tensor([0])

# 交差エントロピー
loss_ce = F.cross_entropy(logits.unsqueeze(0), target)
loss_ce.backward()
grad_ce = logits.grad.clone()

logits.grad = None

# MSE + Softmax
p = F.softmax(logits, dim=0)
y = torch.tensor([1.0, 0.0, 0.0])
loss_mse = F.mse_loss(p, y)
loss_mse.backward()
grad_mse = logits.grad.clone()

print(f"CE 勾配: {grad_ce}")
print(f"MSE 勾配: {grad_mse}")
print(f"CE 勾配ノルム: {grad_ce.norm():.4f}")
print(f"MSE 勾配ノルム: {grad_mse.norm():.4f}")
# CE の方が勾配が大きく、学習が進みやすい
```

### 10.3 勾配降下法の収束

```python
import numpy as np
import matplotlib.pyplot as plt

# f(x) = x^2 の最小化
def f(x):
    return x**2

def df(x):
    return 2*x

x = 5.0
eta = 0.1
steps = 30
trajectory = [x]

for _ in range(steps):
    x = x - eta * df(x)
    trajectory.append(x)

plt.figure(figsize=(8, 4))
plt.plot(trajectory, 'bo-')
plt.xlabel('Step')
plt.ylabel('x')
plt.title('Gradient Descent on f(x) = x^2')
plt.grid(True, alpha=0.3)
plt.savefig('gd_convergence.png', dpi=150)
plt.show()

print(f"最終値: {trajectory[-1]:.10f}")
```

### 10.4 Adam の実装

```python
import torch

# 単純な2次関数の最小化
def loss_fn(theta):
    return (theta - 3.0)**2 + (theta - 2.0)**2

def grad_fn(theta):
    return 2*(theta - 3.0) + 2*(theta - 2.0)

theta = torch.tensor(0.0, requires_grad=True)
optimizer = torch.optim.Adam([theta], lr=0.1)

for step in range(100):
    optimizer.zero_grad()
    loss = loss_fn(theta)
    loss.backward()
    optimizer.step()

print(f"最適解: {theta.item():.6f}")
print(f"理論値: 2.5")
# 理論値は (3+2)/2 = 2.5
```

### 10.5 学習率スケジュールの可視化

```python
import numpy as np
import matplotlib.pyplot as plt

T_w = 1000
T_max = 10000
eta_max = 0.001
eta_min = 0.0

schedule = []
for t in range(T_max):
    if t < T_w:
        eta = eta_max * (t / T_w)
    else:
        eta = eta_min + (eta_max - eta_min) * (1 + np.cos((t - T_w) / (T_max - T_w) * np.pi)) / 2
    schedule.append(eta)

plt.figure(figsize=(10, 4))
plt.plot(schedule, linewidth=2)
plt.axvline(T_w, color='red', linestyle='--', label='Warmup end')
plt.xlabel('Step')
plt.ylabel('Learning rate')
plt.title('Warmup + Cosine Annealing Schedule')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lr_schedule.png', dpi=150)
plt.show()
```

### 10.6 ミニバッチ勾配の分散

```python
import torch
import numpy as np

# 真の勾配
true_grad = torch.tensor([2.0, -1.0])

# シミュレーション：個々の勾配にノイズを加える
n_samples = 1000
noise_std = 0.5

batch_sizes = [1, 4, 16, 64, 256]
variances = []

for m in batch_sizes:
    grads = []
    for _ in range(n_samples):
        noise = torch.randn(2) * noise_std / (m ** 0.5)
        grads.append(true_grad + noise)
    grads = torch.stack(grads)
    var = grads.var(dim=0).mean().item()
    variances.append(var)

for m, var in zip(batch_sizes, variances):
    print(f"Batch size {m:3d}: variance = {var:.4f}")
# 分散が 1/m に比例して減少することを確認
```

---

## 11. まとめ

| 概念 | 数学的内容 | 役割 |
|---|---|---|
| 損失関数 | $L(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^{N} \ell(f_{\boldsymbol{\theta}}(\mathbf{x}_i), y_i)$ | 予予測の悪さを定量化 |
| 交差エントロピー | $-\log p_{\boldsymbol{\theta}}(y)$ | 分類問題の標準損失 |
| KLダイバージェンス | $D_{\mathrm{KL}}(q \| p) = H(q, p) - H(q)$ | モデルと真の分布の距離 |
| パープレキシティ | $\exp(L)$ | モデルの性能指標 |
| 凸性 | $L(\lambda \boldsymbol{\theta}_1 + (1-\lambda)\boldsymbol{\theta}_2) \leq \lambda L(\boldsymbol{\theta}_1) + (1-\lambda)L(\boldsymbol{\theta}_2)$ | 最適化の収束保証 |
| SGD | $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{g}_B$ | 大規模学習の効率化 |
| Momentum | $\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla L$ | 慣性による加速 |
| Adam | 適応的学習率で1次・2次モーメントを利用 | パラメータごとの調整 |
| AdamW | 重み減衰を勾配から分離 | 安定した正則化 |
| 学習率スケジュール | ウォームアップ + コサイン減衰 | 学習の段階的制御 |
| ミニバッチ | 分散が $1/m$ に減少 | 計算効率と推定精度のトレードオフ |

---

## 演習問題

### 問1（手計算）：交差エントロピー損失

正解トークンの確率が $p(y) = 0.25$ のときの損失 $-\log p(y)$ を求めよ。また、$p(y) = 0.01$ のときはいくつか。$p(y) = 0.25$ の損失は $p(y) = 0.01$ の損失の何倍か。

### 問2（手計算）：系列全体の損失

3トークンの文章の各予測確率が $0.5$、$0.5$、$0.25$ だとする。文全体の確率と、平均負の対数尤度を求めよ。また、パープレキシティを計算せよ。

### 問3（手計算）：KLダイバージェンス

真の分布 $q = [0.8, 0.2]$、モデルの分布 $p = [0.6, 0.4]$ のとき、$D_{\mathrm{KL}}(q \| p)$ を計算せよ。$H(q)$、$H(q, p)$ も求めよ。

### 問4（手計算）：勾配降下法の収束

$f(x) = (x - 3)^2$ を勾配降下法で最小化する。$x_0 = 0$、$\eta = 0.1$ として5回更新したときの $x$ と $f(x)$ を求めよ。また、収束条件 $|1 - 2\eta| < 1$ を確認せよ。

### 問5（手計算）：Adam のバイアス補正

$\beta_1 = 0.9$、$\beta_2 = 0.999$ のとき、ステップ $t = 1, 10, 100$ での補正係数 $1/(1 - \beta_1^t)$ と $1/(1 - \beta_2^t)$ を計算せよ。なぜ初期ステップでバイアス補正が重要か説明せよ。

### 問6（手計算）：ミニバッチの分散

個々の勾配の分散が $\sigma^2 = 4$ のとき、ミニバッチサイズ $m = 1, 16, 256$ でのミニバッチ勾配の分散を求めよ。$m = 256$ の分散は $m = 1$ の何分の 1 か。

### 問7（コード）：MSE vs 交差エントロピー

3クラス分類でロジットが $[1.0, 0.5, 0.1]$、正解がクラス 0 のとき、MSE + ソフトマックスと交差エントロピーの勾配をそれぞれ計算し、ノルムを比較せよ。PyTorch で検証せよ。

### 問8（コード）：最適化アルゴリズムの比較

$f(x, y) = x^2 + 2y^2$ に対して、SGD（$\eta = 0.1$）、Momentum（$\eta = 0.1$、$\beta = 0.9$）、Adam（$\eta = 0.1$）の収束を比較せよ。各 50 ステップの軌跡をプロットし、Momentum が最も速く収束する理由を論じよ。

### 問9（コード）：学習率スケジュールの影響

$f(x) = x^2$ に対して、固定学習率 $\eta = 0.1$、ステップ減衰（$\gamma = 0.9$、10 ステップごと）、コサイン減衰の 3 パターンで 100 ステップの収束を比較せよ。プロットして議論せよ。

### 問10（理論）：凸関数の勾配降下法の収束証明

$\beta$-平滑な凸関数 $L$ に対して、$\eta = 1/\beta$ の勾配降下法で

$$
L(\boldsymbol{\theta}_T) - L(\boldsymbol{\theta}^*) \leq \frac{\beta \|\boldsymbol{\theta}_0 - \boldsymbol{\theta}^*\|^2}{2T}
$$

を導出せよ。$\beta$-平滑性の不等式と凸性の不等式を組み合わせること。

## 解答

### 問1

$-\log 0.25 = \log 4 \approx 1.386$

$-\log 0.01 = \log 100 \approx 4.605$

比率：$1.386 / 4.605 \approx 0.301$（$p=0.25$ の損失は $p=0.01$ の約 30%）

```python
import math
print(-math.log(0.25))   # 1.386
print(-math.log(0.01))   # 4.605
print(-math.log(0.25) / -math.log(0.01))  # 0.301
```

### 問2

文全体の確率：$P = 0.5 \times 0.5 \times 0.25 = 0.0625$

平均負の対数尤度：

$$
L = -\frac{1}{3}(\log 0.5 + \log 0.5 + \log 0.25) = -\frac{1}{3}(-0.693 - 0.693 - 1.386) = \frac{2.772}{3} \approx 0.924
$$

パープレキシティ：$\mathrm{PPL} = e^{0.924} \approx 2.519$

```python
import math
P = 0.5 * 0.5 * 0.25
L = -(math.log(0.5) + math.log(0.5) + math.log(0.25)) / 3
print(f"P = {P}")           # 0.0625
print(f"L = {L:.4f}")       # 0.9242
print(f"PPL = {math.exp(L):.4f}")  # 2.5198
```

### 問3

$H(q) = -0.8 \log 0.8 - 0.2 \log 0.2 = 0.5004$

$H(q, p) = -0.8 \log 0.6 - 0.2 \log 0.4 = 0.6733$

$D_{\mathrm{KL}}(q \| p) = H(q, p) - H(q) = 0.6733 - 0.5004 = 0.1729$

```python
import math
q = [0.8, 0.2]
p = [0.6, 0.4]
H_q = -sum(qi * math.log(qi) for qi in q)
H_qp = -sum(qi * math.log(pi) for qi, pi in zip(q, p))
D_KL = H_qp - H_q
print(f"H(q) = {H_q:.4f}")
print(f"H(q,p) = {H_qp:.4f}")
print(f"D_KL = {D_KL:.4f}")
```

### 問4

$f'(x) = 2(x - 3)$ なので更新式は $x_{t+1} = x_t - 0.2(x_t - 3) = 0.8x_t + 0.6$

| ステップ | $x$ | $f(x)$ |
|---:|---:|---:|
| 0 | 0.000 | 9.000 |
| 1 | 0.600 | 5.760 |
| 2 | 1.080 | 3.686 |
| 3 | 1.464 | 2.359 |
| 4 | 1.771 | 1.510 |
| 5 | 2.017 | 0.966 |

収束条件：$|1 - 2\eta| = |1 - 0.2| = 0.8 < 1$ を満たす。

### 問5

$1/(1 - \beta_1^t)$：

- $t=1$：$1/(1 - 0.9) = 10.0$
- $t=10$：$1/(1 - 0.9^{10}) = 1/(1 - 0.3487) = 1.535$
- $t=100$：$1/(1 - 0.9^{100}) = 1/(1 - 0.0000266) \approx 1.000$

$1/(1 - \beta_2^t)$：

- $t=1$：$1/(1 - 0.999) = 1000.0$
- $t=10$：$1/(1 - 0.999^{10}) = 1/(1 - 0.9900) = 100.5$
- $t=100$：$1/(1 - 0.999^{100}) = 1/(1 - 0.9048) = 10.51$

初期ステップでは $\mathbf{m}_t$ と $\mathbf{v}_t$ が 0 に近いため、補正なしでは更新が極端に小さくなります。特に $\mathbf{v}_t$ は $\beta_2 = 0.999$ で非常に遅く更新されるため、長期間バイアス補正が必要です。

### 問6

- $m=1$：$\mathrm{Var} = 4/1 = 4$
- $m=16$：$\mathrm{Var} = 4/16 = 0.25$
- $m=256$：$\mathrm{Var} = 4/256 = 0.015625$

$m=256$ の分散は $m=1$ の $1/256$ です。

### 問7

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([1.0, 0.5, 0.1], requires_grad=True)
target = torch.tensor([0])

# CE
loss_ce = F.cross_entropy(logits.unsqueeze(0), target)
loss_ce.backward()
grad_ce = logits.grad.clone()

logits.grad = None

# MSE + Softmax
p = F.softmax(logits, dim=0)
y = torch.tensor([1.0, 0.0, 0.0])
loss_mse = F.mse_loss(p, y)
loss_mse.backward()
grad_mse = logits.grad.clone()

print(f"CE 勾配: {grad_ce}")
print(f"MSE 勾配: {grad_mse}")
print(f"CE ノルム: {grad_ce.norm():.4f}")
print(f"MSE ノルム: {grad_mse.norm():.4f}")
```

### 問8

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x, y):
    return x**2 + 2*y**2

def grad_f(x, y):
    return np.array([2*x, 4*y])

# SGD
eta = 0.1
x, y = 2.0, 1.0
traj_sgd = [(x, y)]
for _ in range(50):
    g = grad_f(x, y)
    x, y = x - eta * g[0], y - eta * g[1]
    traj_sgd.append((x, y))

# Momentum
beta = 0.9
vx, vy = 0.0, 0.0
x, y = 2.0, 1.0
traj_mom = [(x, y)]
for _ in range(50):
    g = grad_f(x, y)
    vx = beta * vx + g[0]
    vy = beta * vy + g[1]
    x, y = x - eta * vx, y - eta * vy
    traj_mom.append((x, y))

# Adam
m_x, m_y = 0.0, 0.0
v_x, v_y = 0.0, 0.0
beta1, beta2 = 0.9, 0.999
eps = 1e-8
x, y = 2.0, 1.0
traj_adam = [(x, y)]
for t in range(1, 51):
    g = grad_f(x, y)
    m_x = beta1 * m_x + (1 - beta1) * g[0]
    m_y = beta1 * m_y + (1 - beta1) * g[1]
    v_x = beta2 * v_x + (1 - beta2) * g[0]**2
    v_y = beta2 * v_y + (1 - beta2) * g[1]**2
    m_hat_x = m_x / (1 - beta1**t)
    m_hat_y = m_y / (1 - beta1**t)
    v_hat_x = v_x / (1 - beta2**t)
    v_hat_y = v_y / (1 - beta2**t)
    x = x - eta * m_hat_x / (np.sqrt(v_hat_x) + eps)
    y = y - eta * m_hat_y / (np.sqrt(v_hat_y) + eps)
    traj_adam.append((x, y))

traj_sgd = np.array(traj_sgd)
traj_mom = np.array(traj_mom)
traj_adam = np.array(traj_adam)

plt.figure(figsize=(10, 6))
plt.plot(traj_sgd[:, 0], traj_sgd[:, 1], 'o-', label='SGD', alpha=0.7)
plt.plot(traj_mom[:, 0], traj_mom[:, 1], 's-', label='Momentum', alpha=0.7)
plt.plot(traj_adam[:, 0], traj_adam[:, 1], '^-', label='Adam', alpha=0.7)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Optimization Trajectories on f(x,y) = x^2 + 2y^2')
plt.legend()
plt.grid(True, alpha=0.3)
plt.gca().set_aspect('equal')
plt.savefig('optimization_comparison.png', dpi=150)
plt.show()
```

Momentum が速い理由：$y$ 方向の勾配（$4y$）が $x$ 方向（$2x$）より大きいため、SGD では $y$ 方向に振動しやすい。Momentum は慣性により振動を抑制し、谷の底に沿って加速する。

### 問9

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return x**2

def df(x):
    return 2*x

# 固定学習率
x = 5.0
eta = 0.1
traj_fixed = [x]
for _ in range(100):
    x = x - eta * df(x)
    traj_fixed.append(x)

# ステップ減衰
x = 5.0
eta = 0.1
gamma = 0.9
T0 = 10
traj_step = [x]
for t in range(100):
    eta_t = eta * (gamma ** (t // T0))
    x = x - eta_t * df(x)
    traj_step.append(x)

# コサイン減衰
x = 5.0
eta_max = 0.1
eta_min = 0.0
T_max = 100
traj_cos = [x]
for t in range(100):
    eta_t = eta_min + (eta_max - eta_min) * (1 + np.cos(t / T_max * np.pi)) / 2
    x = x - eta_t * df(x)
    traj_cos.append(x)

plt.figure(figsize=(10, 6))
plt.semilogy([f(x) for x in traj_fixed], label='Fixed LR')
plt.semilogy([f(x) for x in traj_step], label='Step Decay')
plt.semilogy([f(x) for x in traj_cos], label='Cosine Annealing')
plt.xlabel('Step')
plt.ylabel('Loss (log scale)')
plt.title('Learning Rate Schedule Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lr_schedule_comparison.png', dpi=150)
plt.show()
```

### 問10

$\beta$-平滑性より

$$
L(\boldsymbol{\theta}_{t+1}) \leq L(\boldsymbol{\theta}_t) + \nabla L(\boldsymbol{\theta}_t)^\top (\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t) + \frac{\beta}{2} \|\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t\|^2
$$

$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla L(\boldsymbol{\theta}_t)$ を代入して

$$
L(\boldsymbol{\theta}_{t+1}) \leq L(\boldsymbol{\theta}_t) - \eta \left(1 - \frac{\beta\eta}{2}\right) \|\nabla L(\boldsymbol{\theta}_t)\|^2
$$

$\eta = 1/\beta$ とすると

$$
L(\boldsymbol{\theta}_{t+1}) \leq L(\boldsymbol{\theta}_t) - \frac{1}{2\beta} \|\nabla L(\boldsymbol{\theta}_t)\|^2
$$

凸性より $L(\boldsymbol{\theta}_t) - L(\boldsymbol{\theta}^*) \leq \nabla L(\boldsymbol{\theta}_t)^\top (\boldsymbol{\theta}_t - \boldsymbol{\theta}^*)$ です。

$\delta_t = L(\boldsymbol{\theta}_t) - L(\boldsymbol{\theta}^*)$ とおくと

$$
\delta_{t+1} \leq \delta_t - \frac{1}{2\beta} \|\nabla L(\boldsymbol{\theta}_t)\|^2
$$

また、$\|\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}^*\|^2 = \|\boldsymbol{\theta}_t - \boldsymbol{\theta}^*\|^2 - 2\eta \nabla L(\boldsymbol{\theta}_t)^\top (\boldsymbol{\theta}_t - \boldsymbol{\theta}^*) + \eta^2 \|\nabla L(\boldsymbol{\theta}_t)\|^2$ です。

凸性より $\nabla L(\boldsymbol{\theta}_t)^\top (\boldsymbol{\theta}_t - \boldsymbol{\theta}^*) \geq \delta_t$ なので

$$
\|\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}^*\|^2 \leq \|\boldsymbol{\theta}_t - \boldsymbol{\theta}^*\|^2 - 2\eta \delta_t + \eta^2 \|\nabla L(\boldsymbol{\theta}_t)\|^2
$$

$\eta = 1/\beta$ を代入してテレスコープ和を取ると

$$
\sum_{t=0}^{T-1} \delta_t \leq \frac{\beta}{2} \|\boldsymbol{\theta}_0 - \boldsymbol{\theta}^*\|^2
$$

$\delta_t$ が単調非増加なので $T \delta_T \leq \sum_{t=0}^{T-1} \delta_t$ より

$$
\delta_T \leq \frac{\beta \|\boldsymbol{\theta}_0 - \boldsymbol{\theta}^*\|^2}{2T}
$$

$\square$

