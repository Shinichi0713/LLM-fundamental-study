---
title: "FFNと活性化関数 ― 線形変換に「折り目」をつける"
---

> LLMを支える数学入門 第8章（拡張版）
> 前提知識：第2章「ベクトルと行列」、第6章「微分と勾配」、第7章「損失関数と最適化」

## 1. FFN の役割と直感的理解

### 1.1 Transformer ブロックの構成

Transformer のエンコーダ/デコーダ層は主に2つのサブレイヤーで構成されます。

1. **Self-Attention 層**：「どのトークンを見るか」を決定（情報の集約）
2. **FFN（Feed-Forward Network）層**：「見た情報をどう変換するか」を決定（情報の変換）

1つの Transformer ブロックは以下のように表されます（Pre-LN 形式）。

$$
\mathbf{x}' = \mathbf{x} + \mathrm{Attention}(\mathrm{LayerNorm}(\mathbf{x}))
$$

$$
\mathbf{x}'' = \mathbf{x}' + \mathrm{FFN}(\mathrm{LayerNorm}(\mathbf{x}'))
$$

Attention はトークン間の関係をモデル化しますが、FFN は**各トークン independently（独立に）** 処理します。つまり、FFN は「トークンごとの知識を加工する」役割を担います。

### 1.2 FFN の定式化

標準的な FFN は2層の線形変換に活性化関数を挟んだ形です。

$$
\mathrm{FFN}(\mathbf{x}) = W_2 \, \sigma(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
$$

shape の変化は以下の通りです（$d = d_{model}$、$d_{ff} = 4d$ が標準）。

$$
\underbrace{\mathbf{x}}_{d}
\xrightarrow{\ W_1 \in \mathbb{R}^{d_{ff} \times d}\ }
\underbrace{\mathbf{h}}_{d_{ff}}
\xrightarrow{\ \sigma\ }
\underbrace{\sigma(\mathbf{h})}_{d_{ff}}
\xrightarrow{\ W_2 \in \mathbb{R}^{d \times d_{ff}}\ }
\underbrace{\mathbf{y}}_{d}
$$

バッチ・系列分はまとめて $(B, n, d) \to (B, n, d_{ff}) \to (B, n, d)$ と変換されます。

### 1.3 なぜ次元を広げるのか

$d_{ff} = 4d$ など、中間層を入力より広くする理由は**表現力の増大**です。低次元空間では表現しにくい複雑な関係を、高次元空間では線形分離可能になります（カーネル法や SVM と同じ発想）。

また、$W_1$ は入力を高次元に射影し、$W_2$ はそれを元の次元に圧縮します。この「広げて絞る」操作が知識の抽出を促します。

### 1.4 パラメータ数の計算

重み行列（バイアス除く）のパラメータ数は

$$
|W_1| + |W_2| = d_{ff} \cdot d + d \cdot d_{ff} = 2 d \cdot d_{ff}
$$

$d_{ff} = 4d$ のとき

$$
2 d \cdot 4d = 8d^2
$$

Attention 層のパラメータ数（$W_Q, W_K, W_V, W_O$ 各 $d \times d$）は $4d^2$ です。したがって、**1ブロックあたりのパラメータの約 2/3 は FFN に集中**しています。

| コンポーネント | パラメータ数（バイアス除く） | $d=4096$ の場合 |
|---|---|---|
| Attention（Q, K, V, O） | $4d^2$ | 約 6700万 |
| FFN（$d_{ff}=4d$） | $8d^2$ | 約 1.34億 |


## 2. なぜ非線形活性化関数が必要か

### 2.1 線形変換の限界

活性化関数 $\sigma$ を外して、FFN が純粋な線形変換だけだったとします。

$$
\mathrm{FFN}_{\text{linear}}(\mathbf{x}) = W_2 (W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2 W_1) \mathbf{x} + (W_2 \mathbf{b}_1 + \mathbf{b}_2)
$$

$W_2 W_1$ は新しい行列 $W'$、$W_2 \mathbf{b}_1 + \mathbf{b}_2$ は新しいベクトル $\mathbf{b}'$ とおけます。

$$
\mathrm{FFN}_{\text{linear}}(\mathbf{x}) = W' \mathbf{x} + \mathbf{b}'
$$

つまり、**2層の線形変換は結局1層の線形変換と同じ**です。層を重ねても表現できる関数は線形のままです。

### 2.2 非線形性の必要性

**定理**：$L$ 層の純粋な線形ネットワークは、1層の線形変換と等価です。

**証明**：帰納法により明らか。$l$ 層目の出力が $\mathbf{h}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$ なら、$\mathbf{h}^{(L)} = W^{(L)} \cdots W^{(1)} \mathbf{x} + \sum_{l} W^{(L)} \cdots W^{(l+1)} \mathbf{b}^{(l)}$ となり、これは $\mathbf{x}$ の線形関数です。$\square$

非線形な $\sigma$ を挟むことで、ネットワークは**任意の連続関数を近似**できます（ユニバーサル近似定理）。

### 2.3 ユニバーサル近似定理（簡易版）

**定理（Cybenko, 1989; Hornik, 1991）**：
コンパクト集合上の任意の連続関数 $f: \mathbb{R}^d \to \mathbb{R}$ と任意の $\epsilon > 0$ に対して、十分大きな $d_{ff}$ を持つ

$$
\hat{f}(\mathbf{x}) = \sum_{j=1}^{d_{ff}} w_{2,j} \, \sigma(\mathbf{w}_{1,j}^\top \mathbf{x} + b_{1,j}) + b_2
$$

という形の関数が存在して、$\sup_{\mathbf{x}} |f(\mathbf{x}) - \hat{f}(\mathbf{x})| < \epsilon$ となります。ただし $\sigma$ は非定数で有界連続な活性化関数です。

この定理は「1つの隠れ層を持つ非線形ネットワークが、原理的に任意の関数を近似できる」ことを保証します。ただし、これは存在定理であり、実際に学習できるかは別問題です。

### 2.4 非線形性が生む「折り目」

活性化関数は入力空間を「領域」に分割します。ReLU の場合、各ニューロンは

$$
\sigma(\mathbf{w}^\top \mathbf{x} + b) = \max(0, \mathbf{w}^\top \mathbf{x} + b)
$$

これは超平面 $\mathbf{w}^\top \mathbf{x} + b = 0$ で空間を2つに分け、一方の領域では値を 0 にします。$d_{ff}$ 個のニューロンが作る超平面の組み合わせにより、入力空間は多くの小領域に分割され、各領域で異なる線形関数が適用されます。これが**区分線形関数（piecewise linear function）** であり、複雑な形状を近似できます。



## 3. 活性化関数の詳細

### 3.1 ReLU（Rectified Linear Unit）

$$
\mathrm{ReLU}(t) = \max(0, t) = \begin{cases} t & (t > 0) \\ 0 & (t \leq 0) \end{cases}
$$

**微分**：

$$
\frac{d}{dt} \mathrm{ReLU}(t) = \begin{cases} 1 & (t > 0) \\ 0 & (t < 0) \end{cases}
$$

$t = 0$ では微分不可能ですが、実装では通常 0 または 1 とします。

**利点**：
- 計算が極めて単純（比較と max 演算のみ）
- 正の領域で勾配が 1（勾配消失を起こしにくい）
- スパース性を促進（負の入力を 0 にする）

**欠点（Dead ReLU 問題）**：
入力が常に負になるニューロンでは、勾配が常に 0 になり、学習が停止します。これを**Dead ReLU**といいます。重みの初期化が不適切だと、学習初期に多くのニューロンが「死ぬ」ことがあります。

**対策**：
- He 初期化：$W_{ij} \sim \mathcal{N}(0, 2/d_{in})$（ReLU に適した初期化）
- Leaky ReLU：負の領域でも小さな勾配を流す

### 3.2 Leaky ReLU と PReLU

Leaky ReLU は負の領域に小さな傾き $\alpha$ を持たせます。

$$
\mathrm{LeakyReLU}(t) = \begin{cases} t & (t > 0) \\ \alpha t & (t \leq 0) \end{cases}
$$

通常 $\alpha = 0.01$ です。PReLU（Parametric ReLU）は $\alpha$ を学習可能なパラメータにします。

### 3.3 GELU（Gaussian Error Linear Unit）

GELU は GPT 系で広く使われています。

$$
\mathrm{GELU}(t) = t \cdot \Phi(t) = t \cdot \frac{1}{2}\left[1 + \mathrm{erf}\left(\frac{t}{\sqrt{2}}\right)\right]
$$

ここで $\Phi(t)$ は標準正規分布の累積分布関数、$\mathrm{erf}$ は誤差関数です。

**近似式**（実装でよく使われる）：

$$
\mathrm{GELU}(t) \approx 0.5t\left(1 + \tanh\left[\sqrt{\frac{2}{\pi}}\left(t + 0.044715t^3\right)\right]\right)
$$

**性質**：
- $t \to +\infty$ のとき $\mathrm{GELU}(t) \to t$（ReLU に近づく）
- $t \to -\infty$ のとき $\mathrm{GELU}(t) \to 0$（滑らかに減衰）
- $t = 0$ のとき $\mathrm{GELU}(0) = 0$
- 負の領域でも滑らかに非ゼロ（Dead ReLU 問題を回避）

**微分**：

$$
\frac{d}{dt} \mathrm{GELU}(t) = \Phi(t) + t \cdot \phi(t)
$$

ここで $\phi(t) = \frac{1}{\sqrt{2\pi}} e^{-t^2/2}$ は標準正規分布の確率密度関数です。

| $t$ | $\mathrm{GELU}(t)$ | $\frac{d}{dt}\mathrm{GELU}(t)$ |
|---:|---:|---:|
| $-3$ | $-0.003$ | 0.004 |
| $-1$ | $-0.159$ | 0.242 |
| 0 | 0 | 0.5 |
| 1 | 0.841 | 0.921 |
| 3 | 2.955 | 0.999 |

### 3.4 SiLU（Swish）

SiLU（Sigmoid Linear Unit）は Swish とも呼ばれます。

$$
\mathrm{SiLU}(t) = t \cdot \sigma(t) = \frac{t}{1 + e^{-t}}
$$

**性質**：
- $t \to +\infty$ のとき $\mathrm{SiLU}(t) \to t$
- $t \to -\infty$ のとき $\mathrm{SiLU}(t) \to 0$
- $t = 0$ のとき $\mathrm{SiLU}(0) = 0$
- 負の領域で小さな負の値を持つ（$t \approx -1.28$ で最小値 $\approx -0.278$）

**微分**：

$$
\frac{d}{dt} \mathrm{SiLU}(t) = \sigma(t) + t \cdot \sigma(t)(1 - \sigma(t)) = \sigma(t)(1 + t(1 - \sigma(t)))
$$

### 3.5 GELU vs SiLU の比較

両者は似た形状を持ちますが、以下の違いがあります。

| 特性 | GELU | SiLU |
|---|---|---|
| 定義 | $t \cdot \Phi(t)$ | $t \cdot \sigma(t)$ |
| 負の領域 | 滑らかに 0 へ | 小さな負の値を持つ |
| $t = 0$ の微分 | 0.5 | 0.5 |
| 計算コスト | やや高い（erf または tanh 近似） | やや低い（sigmoid） |
| 使用例 | BERT, GPT-2, GPT-3 | Swish, 一部の現代モデル |

### 3.6 シグモイド関数と tanh（歴史的文脈）

**シグモイド**：

$$
\sigma(t) = \frac{1}{1 + e^{-t}}
$$

微分は $\sigma'(t) = \sigma(t)(1 - \sigma(t))$ で、最大値は 0.25（$t = 0$ のとき）。深いネットワークでは勾配消失の原因になります。

**tanh**：

$$
\tanh(t) = \frac{e^t - e^{-t}}{e^t + e^{-t}}
$$

微分は $1 - \tanh^2(t)$ で、最大値は 1（$t = 0$ のとき）。シグモイドより勾配消失は緩和されますが、それでも深い層では問題になります。


## 4. SwiGLU：現代の LLM での FFN

### 4.1 ゲート付き FFN

LLaMA 系などの最新 LLM では、SwiGLU と呼ばれるゲート付き FFN が使われます。

$$
\mathrm{FFN}_{\text{SwiGLU}}(\mathbf{x}) = W_2 \big(\mathrm{SiLU}(W_1 \mathbf{x}) \odot W_3 \mathbf{x}\big)
$$

$\odot$ は要素ごとの積（Hadamard 積）です。

### 4.2 ゲート機構の解釈

$W_3 \mathbf{x}$ は「コンテンツ」、$\mathrm{SiLU}(W_1 \mathbf{x})$ は「ゲート」を提供します。ゲートの値が 0 に近い要素はコンテンツを遮断し、1 に近い要素はコンテンツを通過させます。

$$
\text{gate}_j = \mathrm{SiLU}((W_1 \mathbf{x})_j) \in (0, 1)
$$

これは LSTM や GRU のゲート機構と似た発想ですが、FFN に適用されています。

### 4.3 パラメータ数の調整

SwiGLU では $W_1, W_2, W_3$ の3つの行列が必要です。パラメータ数を標準 FFN と揃えるため、$d_{ff}$ を $8d/3$ 程度に調整します（実際には $2/3 \cdot d_{ff}$ などの実装が多い）。

標準 FFN：$2 \cdot d \cdot d_{ff}$ パラメータ

SwiGLU：$3 \cdot d \cdot d_{ff}'$ パラメータ（$d_{ff}'$ は SwiGLU の中間次元）

$2 \cdot d \cdot d_{ff} = 3 \cdot d \cdot d_{ff}'$ より $d_{ff}' = \frac{2}{3} d_{ff}$。$d_{ff} = 4d$ のとき $d_{ff}' = \frac{8d}{3} \approx 2.67d$。


## 5. FFN の数学的性質

### 5.1 FFN はキー・バリュー記憶として機能する

最近の研究（Geva et al., 2021）では、FFN の各ニューロンが「知識のキー・バリュー対」として機能することが示唆されています。

$W_1 \mathbf{x}$ の第 $j$ 成分は「入力 $\mathbf{x}$ とキー $\mathbf{w}_{1,j}$ の類似度」を測ります。

$$
(W_1 \mathbf{x})_j = \mathbf{w}_{1,j}^\top \mathbf{x}
$$

活性化後、$W_2$ の第 $j$ 列 $\mathbf{w}_{2,j}$（バリュー）が重み付けされて加算されます。

$$
\mathrm{FFN}(\mathbf{x}) = \sum_{j=1}^{d_{ff}} \sigma(\mathbf{w}_{1,j}^\top \mathbf{x}) \, \mathbf{w}_{2,j}
$$

これは「入力に関連する知識を検索して加算する」操作と解釈できます。

### 5.2 FFN のランクと表現力

$W_2 W_1$（活性化なしの場合）のランクは $\min(\mathrm{rank}(W_2), \mathrm{rank}(W_1)) \leq \min(d, d_{ff})$ です。活性化関数がある場合、非線形性により実質的なランクはさらに増大します。

### 5.3 FFN のリプシッツ定数

FFN のリプシッツ定数はパラメータのノルムでバウンドされます。$\sigma$ が $\lambda_\sigma$-リプシッツ（ReLU は $\lambda = 1$、GELU は $\lambda \approx 1$）のとき

$$
\|\mathrm{FFN}(\mathbf{x}) - \mathrm{FFN}(\mathbf{x}')\| \leq \|W_2\|_{op} \cdot \lambda_\sigma \cdot \|W_1\|_{op} \cdot \|\mathbf{x} - \mathbf{x}'\|
$$

$\|W\|_{op}$ は作用素ノルム（最大特異値）です。LayerNorm により入力のノルムが制御されるため、FFN の出力も安定します。


## 6. 活性化関数の勾配と学習ダイナミクス

### 6.1 勾配消失・爆発のメカニズム

$\sigma$ の微分を $\sigma'$ とすると、FFN を通過する際の勾配は

$$
\frac{\partial \mathrm{FFN}}{\partial \mathbf{x}} = W_2^\top \, \mathrm{diag}(\sigma'(W_1 \mathbf{x})) \, W_1
$$

行列のノルムは

$$
\left\|\frac{\partial \mathrm{FFN}}{\partial \mathbf{x}}\right\|_{op} \leq \|W_2\|_{op} \cdot \max_j |\sigma'((W_1 \mathbf{x})_j)| \cdot \|W_1\|_{op}
$$

ReLU の場合 $\sigma' \in \{0, 1\}$ なので、$\max_j |\sigma'| = 1$ です。GELU の場合も $|\sigma'| \leq 1$ 程度に抑えられます。

### 6.2 重みの初期化

適切な初期化により、勾配のノルムを 1 近傍に保ちます。

**Xavier（Glorot）初期化**（シグモイド/tanh 用）：

$$
W_{ij} \sim \mathcal{U}\left[-\frac{\sqrt{6}}{\sqrt{d_{in} + d_{out}}}, \frac{\sqrt{6}}{\sqrt{d_{in} + d_{out}}}\right]
$$

**He 初期化**（ReLU 用）：

$$
W_{ij} \sim \mathcal{N}\left(0, \frac{2}{d_{in}}\right)
$$

ReLU は負の半分を 0 にするため、分散を 2 倍に補正します。

### 6.3 活性化関数の選択基準

| 基準 | 評価 |
|---|---|
| 勾配消失の回避 | GELU, SiLU > ReLU > シグモイド |
| 計算効率 | ReLU > SiLU > GELU |
| 表現力 | GELU, SiLU（滑らかな非線形性） |
| スパース性 | ReLU（明示的な 0） |

現代の LLM では、表現力と勾配の健康さを重視して GELU または SiLU/SwiGLU が選ばれます。


## 7. コードによる検証

### 7.1 線形 vs 非線形の比較

```python
import torch
import torch.nn.functional as F

# 手計算の例
W1 = torch.tensor([[1.0, 0.0],
                   [0.0, 1.0],
                   [1.0, 1.0],
                   [-1.0, 1.0]])  # (4, 2)
W2 = torch.tensor([[1.0, 1.0, 1.0, 0.0],
                   [0.0, 1.0, 0.0, 1.0]])  # (2, 4)
x = torch.tensor([1.0, -1.0])  # (2,)

# 中間計算
h = W1 @ x
print(f"W1 @ x = {h}")  # [1, -1, 0, -2]

# ReLU あり
y_relu = W2 @ F.relu(h)
print(f"ReLU あり: {y_relu}")  # [1, 0]

# ReLU なし（線形）
y_linear = W2 @ h
print(f"ReLU なし: {y_linear}")  # [0, -3]

assert torch.allclose(y_relu, torch.tensor([1.0, 0.0]))
assert torch.allclose(y_linear, torch.tensor([0.0, -3.0]))
```

### 7.2 活性化関数の形状比較

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

t = torch.linspace(-5, 5, 1000)

activations = {
    'ReLU': F.relu(t),
    'GELU': F.gelu(t),
    'SiLU': F.silu(t),
    'Sigmoid': torch.sigmoid(t),
    'Tanh': torch.tanh(t),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 関数値
for name, y in activations.items():
    axes[0].plot(t.numpy(), y.numpy(), label=name)
axes[0].set_xlabel('t')
axes[0].set_ylabel('sigma(t)')
axes[0].set_title('Activation Functions')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(-1.5, 5)

# 微分（数値微分）
for name, y in activations.items():
    dy = torch.gradient(y, spacing=(t,))[0]
    axes[1].plot(t.numpy(), dy.numpy(), label=name)
axes[1].set_xlabel('t')
axes[1].set_ylabel("sigma'(t)")
axes[1].set_title('Derivatives')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(-0.5, 1.5)

plt.tight_layout()
plt.savefig('activation_functions.png', dpi=150)
plt.show()
```

### 7.3 FFN の実装

```python
import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, activation='gelu'):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.activation = getattr(F, activation)

    def forward(self, x):
        return self.w2(self.activation(self.w1(x)))

# テスト
d_model = 512
d_ff = 2048
ffn = FeedForward(d_model, d_ff)

x = torch.randn(2, 10, d_model)  # (B, n, d)
out = ffn(x)
assert out.shape == x.shape

# パラメータ数
params = sum(p.numel() for p in ffn.parameters())
print(f"パラメータ数: {params:,}")
print(f"理論値: {2 * d_model * d_ff + d_ff + d_model:,}")
```

### 7.4 SwiGLU の実装

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

# テスト
d_model = 512
d_ff = 1365  # 約 8d/3 for d=512
swiglu = SwiGLU(d_model, d_ff)

x = torch.randn(2, 10, d_model)
out = swiglu(x)
assert out.shape == x.shape

# パラメータ数
params = sum(p.numel() for p in swiglu.parameters())
standard_ffn_params = 2 * d_model * (4 * d_model)
print(f"SwiGLU パラメータ数: {params:,}")
print(f"標準 FFN (d_ff=4d) パラメータ数: {standard_ffn_params:,}")
```

### 7.5 Dead ReLU の実証

```python
import torch
import torch.nn as nn

# 極端な初期化で Dead ReLU を再現
torch.manual_seed(0)

class SimpleNet(nn.Module):
    def __init__(self, init_bias=-5.0):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        # バイアスを大きく負にして、ReLU が常に 0 になるようにする
        nn.init.constant_(self.linear.bias, init_bias)

    def forward(self, x):
        return F.relu(self.linear(x))

net = SimpleNet(init_bias=-5.0)
x = torch.randn(100, 10)

out = net(x)
print(f"出力が 0 の割合: {(out == 0).float().mean():.2%}")

# 勾配も 0 になる
loss = out.sum()
loss.backward()
print(f"linear.weight.grad が 0 の割合: {(net.linear.weight.grad == 0).float().mean():.2%}")
```

### 7.6 ユニバーサル近似の実証（1次元）

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 目標関数: f(x) = sin(2*pi*x) + 0.5*cos(4*pi*x)
def target_fn(x):
    return torch.sin(2 * np.pi * x) + 0.5 * torch.cos(4 * np.pi * x)

# 1隠れ層のネットワーク（ReLU）
class UniversalApproximator(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)

# 学習
for hidden_dim in [5, 20, 100]:
    model = UniversalApproximator(hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    x_train = torch.rand(1000, 1) * 2 - 1  # [-1, 1]
    y_train = target_fn(x_train)

    for epoch in range(2000):
        optimizer.zero_grad()
        y_pred = model(x_train)
        loss = F.mse_loss(y_pred, y_train)
        loss.backward()
        optimizer.step()

    # 評価
    x_test = torch.linspace(-1, 1, 200).unsqueeze(1)
    with torch.no_grad():
        y_test = model(x_test).numpy()

    plt.figure(figsize=(8, 4))
    plt.plot(x_test.numpy(), target_fn(x_test).numpy(), 'b-', label='Target')
    plt.plot(x_test.numpy(), y_test, 'r--', label=f'Approximation (h={hidden_dim})')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.title(f'Universal Approximation (hidden_dim={hidden_dim})')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'universal_approx_h{hidden_dim}.png', dpi=150)
    plt.show()
```

---

## 8. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| FFN の役割 | トークンごとの非線形変換 | Attention で集約した情報を加工 |
| 非線形性の必要性 | 線形変換の合成は線形のまま | 複雑な関数近似のため必須 |
| ユニバーサル近似定理 | 1隠れ層の非線形ネットワークは任意の連続関数を近似 | ニューラルネットの理論的根拠 |
| ReLU | $\max(0, t)$、計算効率が高い | 最も基本的な活性化関数 |
| Dead ReLU | 負の領域で勾配が 0 になり学習停止 | He 初期化や Leaky ReLU で対策 |
| GELU | $t \cdot \Phi(t)$、滑らかな非線形性 | GPT 系の標準 |
| SiLU | $t \cdot \sigma(t)$、GELU に類似 | Swish、現代モデルで使用 |
| SwiGLU | ゲート付き FFN | LLaMA 系の標準、表現力向上 |
| FFN の知識記憶解釈 | キー・バリュー記憶として機能 | 解釈可能性の研究 |
| パラメータ集中 | FFN がブロックの約 2/3 | モデル圧縮の標的 |


## 演習問題

### 問1（手計算）：ReLU と線形変換の違い

$$
W_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ -1 & 1 \end{bmatrix}, \quad
W_2 = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix}, \quad
\mathbf{x} = \begin{bmatrix} 2 \\ -1 \end{bmatrix}
$$

のとき、$\mathrm{FFN}(\mathbf{x}) = W_2 \, \mathrm{ReLU}(W_1 \mathbf{x})$ と、線形変換 $W_2 W_1 \mathbf{x}$ をそれぞれ計算せよ。

### 問2（手計算）：活性化関数の値

$t = -2, -1, 0, 1, 2$ に対して、ReLU、GELU、SiLU の値を計算せよ（GELU と SiLU は近似値でよい）。

### 問3（手計算）：GELU の微分

$\mathrm{GELU}(t) = t \cdot \Phi(t)$ の微分が $\Phi(t) + t \cdot \phi(t)$ となることを導出せよ。ここで $\Phi(t)$ は標準正規分布の CDF、$\phi(t)$ は PDF です。$t = 0$ と $t = 1$ での微分値を計算せよ。

### 問4（手計算）：SiLU の微分

$\mathrm{SiLU}(t) = t \cdot \sigma(t)$ の微分を導出せよ。$\sigma'(t) = \sigma(t)(1 - \sigma(t))$ を用いよ。$t = 0$ と $t = 1$ での微分値を計算せよ。

### 問5（手計算）：FFN のパラメータ数

$d_{model} = 4096$、$d_{ff} = 16384$ の標準 FFN と、SwiGLU（$d_{ff}' = 8d/3$）のパラメータ数をそれぞれ計算せよ。バイアスを含む場合と含まない場合の両方を求めよ。

### 問6（コード）：活性化関数の比較プロット

$t \in [-5, 5]$ の範囲で ReLU、GELU、SiLU、シグモイド、tanh をプロットせよ。さらに各関数の微分もプロットせよ。どの関数が負の領域で滑らかに減衰するか論じよ。

### 問7（コード）：Dead ReLU の検証

`SimpleNet` クラスを用いて、バイアスの初期値を $-5, -2, 0, 2, 5$ で変化させたときの Dead ReLU の割合を測定せよ。バイアスが負のときに Dead ReLU が増加することを示せ。

### 問8（コード）：ユニバーサル近似の実証

目標関数 $f(x) = \sin(2\pi x) + 0.5\cos(4\pi x)$ を、隠れ層次元 $h = 5, 20, 100$ の ReLU ネットワークで近似せよ。各 $h$ での MSE を比較し、$h$ が増加すると近似精度が向上することを示せ。

### 問9（理論）：線形ネットワークの等価性

$L$ 層の純粋な線形ネットワーク $\mathbf{h}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$（$\mathbf{h}^{(0)} = \mathbf{x}$）が、1層の線形変換 $\mathbf{y} = W' \mathbf{x} + \mathbf{b}'$ と等価であることを数学的帰納法で証明せよ。$W'$ と $\mathbf{b}'$ を $W^{(l)}$ と $\mathbf{b}^{(l)}$ で表せ。

### 問10（応用）：SwiGLU のゲート機構

SwiGLU の式 $\mathrm{FFN}(\mathbf{x}) = W_2 (\mathrm{SiLU}(W_1 \mathbf{x}) \odot W_3 \mathbf{x})$ において、$\mathrm{SiLU}(W_1 \mathbf{x})$ がゲートとして機能するメカニズムを説明せよ。具体的に、$(W_1 \mathbf{x})_j = 3$ と $(W_1 \mathbf{x})_j = -3$ のとき、ゲート値がどうなるか計算し、それぞれの場合でコンテンツ $(W_3 \mathbf{x})_j$ がどの程度通過するか論じよ。

## 解答

### 問1

$W_1 \mathbf{x} = \begin{bmatrix} 2 \\ -1 \\ 1 \\ -3 \end{bmatrix}$

ReLU あり：$\mathrm{ReLU}(W_1 \mathbf{x}) = \begin{bmatrix} 2 \\ 0 \\ 1 \\ 0 \end{bmatrix}$

$W_2 \, \mathrm{ReLU}(W_1 \mathbf{x}) = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \\ 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 3 \\ 0 \end{bmatrix}$

ReLU なし：$W_2 W_1 \mathbf{x} = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix} \begin{bmatrix} 2 \\ -1 \\ 1 \\ -3 \end{bmatrix} = \begin{bmatrix} 2 \\ -4 \end{bmatrix}$

```python
import torch
import torch.nn.functional as F

W1 = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]])
W2 = torch.tensor([[1., 1., 1., 0.], [0., 1., 0., 1.]])
x = torch.tensor([2., -1.])

h = W1 @ x
y_relu = W2 @ F.relu(h)
y_linear = W2 @ h

assert torch.allclose(y_relu, torch.tensor([3., 0.]))
assert torch.allclose(y_linear, torch.tensor([2., -4.]))
print(f"ReLU あり: {y_relu}")    # [3, 0]
print(f"ReLU なし: {y_linear}")  # [2, -4]
```

### 問2

| $t$ | ReLU | GELU | SiLU |
|---:|---:|---:|---:|
| -2 | 0 | -0.045 | -0.238 |
| -1 | 0 | -0.159 | -0.269 |
| 0 | 0 | 0 | 0 |
| 1 | 1 | 0.841 | 0.731 |
| 2 | 2 | 1.955 | 1.762 |

```python
import torch
import torch.nn.functional as F

t = torch.tensor([-2., -1., 0., 1., 2.])
print(f"ReLU: {F.relu(t)}")
print(f"GELU: {F.gelu(t)}")
print(f"SiLU: {F.silu(t)}")
```

### 問3

$\mathrm{GELU}(t) = t \cdot \Phi(t)$

微分：

$$
\frac{d}{dt}\mathrm{GELU}(t) = \Phi(t) + t \cdot \Phi'(t) = \Phi(t) + t \cdot \phi(t)
$$

$\phi(t) = \frac{1}{\sqrt{2\pi}} e^{-t^2/2}$ です。

$t = 0$：$\Phi(0) = 0.5$、$\phi(0) = \frac{1}{\sqrt{2\pi}} \approx 0.399$ なので

$$
\frac{d}{dt}\mathrm{GELU}(0) = 0.5 + 0 = 0.5
$$

$t = 1$：$\Phi(1) \approx 0.841$、$\phi(1) = \frac{1}{\sqrt{2\pi}} e^{-0.5} \approx 0.242$ なので

$$
\frac{d}{dt}\mathrm{GELU}(1) = 0.841 + 1 \cdot 0.242 = 1.083
$$

```python
import torch

t = torch.tensor([0., 1.], requires_grad=True)
gelu = torch.nn.functional.gelu(t)
gelu.sum().backward()
print(f"GELU'(0) = {t.grad[0]:.4f}")  # 0.5
print(f"GELU'(1) = {t.grad[1]:.4f}")  # 1.083
```

### 問4

$\mathrm{SiLU}(t) = t \cdot \sigma(t)$

微分：

$$
\frac{d}{dt}\mathrm{SiLU}(t) = \sigma(t) + t \cdot \sigma'(t) = \sigma(t) + t \cdot \sigma(t)(1 - \sigma(t)) = \sigma(t)[1 + t(1 - \sigma(t))]
$$

$t = 0$：$\sigma(0) = 0.5$ なので

$$
\frac{d}{dt}\mathrm{SiLU}(0) = 0.5[1 + 0] = 0.5
$$

$t = 1$：$\sigma(1) = \frac{1}{1 + e^{-1}} \approx 0.731$ なので

$$
\frac{d}{dt}\mathrm{SiLU}(1) = 0.731[1 + 1(1 - 0.731)] = 0.731 \cdot 1.269 \approx 0.928
$$

```python
import torch
import torch.nn.functional as F

t = torch.tensor([0., 1.], requires_grad=True)
silu = F.silu(t)
silu.sum().backward()
print(f"SiLU'(0) = {t.grad[0]:.4f}")  # 0.5
print(f"SiLU'(1) = {t.grad[1]:.4f}")  # 0.928
```

### 問5

**標準 FFN**（$d_{ff} = 16384$）：

- 重みのみ：$d \cdot d_{ff} + d_{ff} \cdot d = 2 \cdot 4096 \cdot 16384 = 134{,}217{,}728$
- バイアス込み：$+ d_{ff} + d = 134{,}217{,}728 + 16384 + 4096 = 134{,}238{,}208$

**SwiGLU**（$d_{ff}' = 8d/3 = 10923$、切り上げ）：

- 重みのみ：$3 \cdot d \cdot d_{ff}' = 3 \cdot 4096 \cdot 10923 \approx 134{,}201{,}664$
- バイアス込み（バイアスなし実装の場合は同じ）：バイアスなし実装が一般的

```python
d_model = 4096
d_ff = 4 * d_model
d_ff_swiglu = (8 * d_model) // 3

standard = 2 * d_model * d_ff
swiglu = 3 * d_model * d_ff_swiglu

print(f"標準 FFN: {standard:,}")
print(f"SwiGLU: {swiglu:,}")
```

### 問6

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

t = torch.linspace(-5, 5, 1000)

activations = {
    'ReLU': F.relu(t),
    'GELU': F.gelu(t),
    'SiLU': F.silu(t),
    'Sigmoid': torch.sigmoid(t),
    'Tanh': torch.tanh(t),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for name, y in activations.items():
    axes[0].plot(t.numpy(), y.numpy(), label=name)
axes[0].set_xlabel('t')
axes[0].set_ylabel('sigma(t)')
axes[0].set_title('Activation Functions')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(-1.5, 5)

for name, y in activations.items():
    dy = torch.gradient(y, spacing=(t,))[0]
    axes[1].plot(t.numpy(), dy.numpy(), label=name)
axes[1].set_xlabel('t')
axes[1].set_ylabel("sigma'(t)")
axes[1].set_title('Derivatives')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(-0.5, 1.5)

plt.tight_layout()
plt.savefig('activation_functions.png', dpi=150)
plt.show()
```

GELU と SiLU は負の領域で滑らかに減衰します。ReLU は不連続に 0 になり、シグモイドと tanh は正の領域で飽和します。

### 問7

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNet(nn.Module):
    def __init__(self, init_bias):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        nn.init.constant_(self.linear.bias, init_bias)
        nn.init.normal_(self.linear.weight, std=0.1)

    def forward(self, x):
        return F.relu(self.linear(x))

x = torch.randn(1000, 10)

for bias in [-5, -2, 0, 2, 5]:
    net = SimpleNet(bias)
    out = net(x)
    dead_ratio = (out == 0).float().mean()
    print(f"バイアス={bias:2d}: Dead ReLU 割合 = {dead_ratio:.2%}")
```

### 問8

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

def target_fn(x):
    return torch.sin(2 * np.pi * x) + 0.5 * torch.cos(4 * np.pi * x)

class UniversalApproximator(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)

results = {}
for hidden_dim in [5, 20, 100]:
    model = UniversalApproximator(hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    x_train = torch.rand(1000, 1) * 2 - 1
    y_train = target_fn(x_train)

    for epoch in range(5000):
        optimizer.zero_grad()
        y_pred = model(x_train)
        loss = F.mse_loss(y_pred, y_train)
        loss.backward()
        optimizer.step()

    x_test = torch.linspace(-1, 1, 200).unsqueeze(1)
    with torch.no_grad():
        y_test = model(x_test)
        mse = F.mse_loss(y_test, target_fn(x_test))

    results[hidden_dim] = {'mse': mse.item(), 'y': y_test.numpy()}
    print(f"h={hidden_dim:3d}: MSE = {mse:.6f}")

# プロット
plt.figure(figsize=(10, 6))
x_test_np = x_test.numpy()
plt.plot(x_test_np, target_fn(x_test).numpy(), 'k-', label='Target', linewidth=2)
for h, data in results.items():
    plt.plot(x_test_np, data['y'], '--', label=f'h={h} (MSE={data["mse"]:.4f})')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.title('Universal Approximation')
plt.grid(True, alpha=0.3)
plt.savefig('universal_approx_comparison.png', dpi=150)
plt.show()
```

### 問9

**証明**：

$l = 1$ のとき：$\mathbf{h}^{(1)} = W^{(1)} \mathbf{x} + \mathbf{b}^{(1)}$ は線形変換。

$l = k$ まで成り立つと仮定する。$\mathbf{h}^{(k)} = W^{(k:1)} \mathbf{x} + \mathbf{b}^{(k:1)}$ とおくと

$$
\mathbf{h}^{(k+1)} = W^{(k+1)} \mathbf{h}^{(k)} + \mathbf{b}^{(k+1)} = W^{(k+1)}(W^{(k:1)} \mathbf{x} + \mathbf{b}^{(k:1)}) + \mathbf{b}^{(k+1)}
$$

$$
= W^{(k+1)} W^{(k:1)} \mathbf{x} + (W^{(k+1)} \mathbf{b}^{(k:1)} + \mathbf{b}^{(k+1)})
$$

したがって $W^{(k+1:1)} = W^{(k+1)} W^{(k:1)}$、$\mathbf{b}^{(k+1:1)} = W^{(k+1)} \mathbf{b}^{(k:1)} + \mathbf{b}^{(k+1)}$ とおけば、$\mathbf{h}^{(k+1)} = W^{(k+1:1)} \mathbf{x} + \mathbf{b}^{(k+1:1)}$ となり、線形変換の形を保つ。

$l = L$ のとき、$\mathbf{y} = W^{(L:1)} \mathbf{x} + \mathbf{b}^{(L:1)}$ であり、1層の線形変換と等価。$\square$

### 問10

$\mathrm{SiLU}(t) = t \cdot \sigma(t) = \frac{t}{1 + e^{-t}}$

$(W_1 \mathbf{x})_j = 3$ のとき：

$$
\mathrm{SiLU}(3) = \frac{3}{1 + e^{-3}} = \frac{3}{1.0498} \approx 2.858
$$

ゲート値は約 0.953（$\sigma(3) \approx 0.953$）であり、コンテンツの約 95% が通過します。

$(W_1 \mathbf{x})_j = -3$ のとき：

$$
\mathrm{SiLU}(-3) = \frac{-3}{1 + e^{3}} = \frac{-3}{21.085} \approx -0.142
$$

ゲート値は約 0.047（$\sigma(-3) \approx 0.047$）であり、コンテンツの約 5% が通過します（負の値で小さく遮断）。

```python
import torch
import torch.nn.functional as F

for v in [3, -3]:
    gate = F.silu(torch.tensor(float(v)))
    sig = torch.sigmoid(torch.tensor(float(v)))
    print(f"(W1x)_j = {v:2d}: SiLU = {gate:.4f}, sigmoid = {sig:.4f}")
```


