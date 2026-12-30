---
title: "微分と勾配 ― 学習の方向を決める"
---

## 学習とは何をしているのか

LLM の学習は、予測と正解のずれ（損失）を小さくするようにパラメータを調整する作業です。

パラメータを $w$、損失を $L(w)$ とすると、目標は次のように書けます。

$$
\min_{w} L(w)
$$

このとき「$w$ をどちらに少し動かせば $L$ が減るか」を教えてくれるのが **微分** です。


## 1. 学習の数学的定式化

LLM の学習は、パラメータ $\boldsymbol{\theta}$（重み行列・バイアスなどをまとめたベクトル）に対して、損失関数 $L(\boldsymbol{\theta})$ を最小化する問題です。

$$
\boldsymbol{\theta}^* = \arg\min_{\boldsymbol{\theta}} L(\boldsymbol{\theta})
$$

ここで $L(\boldsymbol{\theta})$ は、モデルの予測と正解データの「ずれ」を定量化する関数です。たとえば、クロスエントロピー損失は

$$
L(\boldsymbol{\theta}) = -\frac{1}{N} \sum_{i=1}^{N} \log P(y_i \mid \mathbf{x}_i; \boldsymbol{\theta})
$$

です（$N$ はサンプル数、$y_i$ は正解ラベル、$\mathbf{x}_i$ は入力）。

この最小化問題を解くために、微分と勾配の理論が必要になります。

## 2. 微分の数学的基礎

### 2.1 導関数の定義

関数 $f: \mathbb{R} \to \mathbb{R}$ が点 $x$ で**微分可能（differentiable）**であるとは、以下の極限が存在することです。

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

この $f'(x)$ を $f$ の $x$ における**導関数（derivative）**といいます。幾何学的には、$f$ のグラフ上の点 $(x, f(x))$ における**接線の傾き**です。

**具体例**：$f(x) = x^2$ のとき

$$
\frac{(x+h)^2 - x^2}{h} = \frac{x^2 + 2xh + h^2 - x^2}{h} = 2x + h \xrightarrow{h \to 0} 2x
$$

したがって $f'(x) = 2x$ です。

### 2.2 微分の線形性

微分は**線形演算子**です。

$$
\frac{d}{dx}(af(x) + bg(x)) = af'(x) + bg'(x)
$$

### 2.3 基本的な微分公式

| 関数 $f(x)$ | 導関数 $f'(x)$ | 導出の要点 |
|---|---|---|
| $x^n$ | $nx^{n-1}$ | 二項定理より $(x+h)^n - x^n = nx^{n-1}h + O(h^2)$ |
| $e^x$ | $e^x$ | $\frac{e^{x+h} - e^x}{h} = e^x \frac{e^h - 1}{h} \to e^x$ |
| $\ln x$ | $\frac{1}{x}$ | $y = \ln x$ なら $x = e^y$、両辺を $x$ で微分 |
| $\sin x$ | $\cos x$ | 加法定理と $\lim_{h \to 0} \frac{\sin h}{h} = 1$ |
| $\cos x$ | $-\sin x$ | 同上 |

**$e^x$ の微分の証明**：

$\frac{e^{x+h} - e^x}{h} = e^x \cdot \frac{e^h - 1}{h}$ です。$e^h = 1 + h + \frac{h^2}{2!} + \cdots$ より

$$
\frac{e^h - 1}{h} = 1 + \frac{h}{2!} + \frac{h^2}{3!} + \cdots \xrightarrow{h \to 0} 1
$$

したがって $f'(x) = e^x \cdot 1 = e^x$。$\square$

### 2.4 積の微分と商の微分

**積の微分（Product Rule）**：

$$
\frac{d}{dx}(f(x)g(x)) = f'(x)g(x) + f(x)g'(x)
$$

**証明**：

$$
\frac{f(x+h)g(x+h) - f(x)g(x)}{h} = \frac{(f(x+h) - f(x))g(x+h) + f(x)(g(x+h) - g(x))}{h}
$$

$h \to 0$ とすると $g(x+h) \to g(x)$ なので、

$$
\to f'(x)g(x) + f(x)g'(x)
$$

$\square$

**商の微分（Quotient Rule）**：

$$
\frac{d}{dx}\left(\frac{f(x)}{g(x)}\right) = \frac{f'(x)g(x) - f(x)g'(x)}{g(x)^2}
$$

### 2.5 連鎖律（1変数）

合成関数 $f(g(x))$ の微分は

$$
\frac{d}{dx} f(g(x)) = f'(g(x)) \cdot g'(x)
$$

**証明**：

$g(x+h) = g(x) + g'(x)h + o(h)$ と書けます。

$$
f(g(x+h)) - f(g(x)) = f(g(x) + g'(x)h + o(h)) - f(g(x))
$$

$f$ が微分可能なので $f(y + k) - f(y) = f'(y)k + o(k)$ です。$k = g'(x)h + o(h)$ とおくと

$$
= f'(g(x))(g'(x)h + o(h)) + o(h) = f'(g(x))g'(x)h + o(h)
$$

したがって

$$
\frac{f(g(x+h)) - f(g(x))}{h} \to f'(g(x))g'(x)
$$

$\square$


## 3. 偏微分と勾配

### 3.1 偏微分の定義

多変数関数 $f: \mathbb{R}^n \to \mathbb{R}$ に対して、$x_i$ だけを変化させたときの微分を**偏微分（partial derivative）**といいます。

$$
\frac{\partial f}{\partial x_i}(\mathbf{x}) = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(\mathbf{x})}{h}
$$

これは「他の変数をすべて固定して、$x_i$ だけを変えたときの変化率」です。

### 3.2 勾配の定義

すべての偏微分を並べたベクトルを**勾配（gradient）**といいます。

$$
\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n
$$

勾配は**$f$ が最も急に増加する方向**を指します。これを**勾配上昇（gradient ascent）**の方向といいます。損失を減らすには、その逆方向へ進みます。

### 3.3 方向微分と勾配の関係

方向 $\mathbf{v}$（$\| \mathbf{v} \| = 1$）への**方向微分（directional derivative）**は

$$
D_{\mathbf{v}} f(\mathbf{x}) = \lim_{h \to 0} \frac{f(\mathbf{x} + h\mathbf{v}) - f(\mathbf{x})}{h} = \nabla f(\mathbf{x}) \cdot \mathbf{v}
$$

コーシー・シュワルツの不等式より

$$
|D_{\mathbf{v}} f(\mathbf{x})| = |\nabla f(\mathbf{x}) \cdot \mathbf{v}| \leq \| \nabla f(\mathbf{x}) \| \cdot \| \mathbf{v} \| = \| \nabla f(\mathbf{x}) \|
$$

等号成立は $\mathbf{v} = \frac{\nabla f(\mathbf{x})}{\| \nabla f(\mathbf{x}) \|}$ のときです。したがって、**勾配方向が最急上昇方向**であることが証明されます。

### 3.4 ヘッセ行列（2次微分）

2階の偏微分を並べた行列を**ヘッセ行列（Hessian matrix）**といいます。

$$
H(f)(\mathbf{x}) = \begin{bmatrix}
\frac{\partial^2 f}{\partial x_1^2} & \frac{\partial^2 f}{\partial x_1 \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\
\frac{\partial^2 f}{\partial x_2 \partial x_1} & \frac{\partial^2 f}{\partial x_2^2} & \cdots & \frac{\partial^2 f}{\partial x_2 \partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial^2 f}{\partial x_n \partial x_1} & \frac{\partial^2 f}{\partial x_n \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_n^2}
\end{bmatrix}
$$

ヘッセ行列は損失関数の「曲面の曲がり方」を表し、最適化の収束性に影響します。$H$ が正定値な点は極小値、負定値な点は極大値です。


## 4. 勾配降下法

### 4.1 アルゴリズム

損失関数 $L(\boldsymbol{\theta})$ を最小化するための**勾配降下法（Gradient Descent, GD）** は、以下の反復式です。

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla L(\boldsymbol{\theta}_t)
$$

ここで $\eta > 0$ は**学習率（learning rate）** です。

**なぜこれで損失が減るのか？**

テイラーの定理より

$$
L(\boldsymbol{\theta} - \eta \nabla L) \approx L(\boldsymbol{\theta}) - \eta \| \nabla L \|^2 + O(\eta^2)
$$

$\eta$ が十分小さいとき、$-\eta \| \nabla L \|^2 < 0$ なので $L$ は減少します。

### 4.2 学習率の影響

| 学習率 | 挙動 | 結果 |
|---|---|---|
| 小さすぎる | 更新が小さく、収束が遅い | 学習に時間がかかる |
| 適切 | 安定して収束 | 最適解に到達 |
| 大きすぎる | 更新が大きく、振動・発散 | 損失が増大 |

**具体例**：$f(x) = x^2$ を最小化する。$f'(x) = 2x$ なので更新式は $x_{t+1} = x_t - \eta \cdot 2x_t = (1 - 2\eta)x_t$。

収束条件は $|1 - 2\eta| < 1$、すなわち $0 < \eta < 1$ です。$\eta = 0.1$ なら $x_{t+1} = 0.8x_t$ で収束しますが、$\eta = 1.5$ なら $x_{t+1} = -2x_t$ で発散します。

### 4.3 確率的勾配降下法（SGD）

全データ $N$ 個の損失 $L(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^{N} L_i(\boldsymbol{\theta})$ に対して、毎回全データの勾配を計算するのは非効率です。**確率的勾配降下法（Stochastic Gradient Descent, SGD）**では、ミニバッチ $B \subset \{1, \ldots, N\}$ をランダムに選んで

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \cdot \frac{1}{|B|} \sum_{i \in B} \nabla L_i(\boldsymbol{\theta}_t)
$$

と更新します。これは全勾配の**不偏推定量**です。

$$
E_B\left[\frac{1}{|B|} \sum_{i \in B} \nabla L_i(\boldsymbol{\theta})\right] = \nabla L(\boldsymbol{\theta})
$$

### 4.4 モーメンタム

SGD に**モーメンタム（momentum）**を加えると、更新方向に慣性が働きます。

$$
\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla L(\boldsymbol{\theta}_t), \quad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{v}_{t+1}
$$

$\beta \in [0, 1)$ はモーメンタム係数です。$\beta = 0.9$ が一般的です。谷に沿った方向への加速と、局所的なノイズの平滑化の効果があります。


## 5. 連鎖律（多変数版）

### 5.1 多変数の連鎖律

$\mathbf{x} \in \mathbb{R}^n$、$\mathbf{g}: \mathbb{R}^n \to \mathbb{R}^m$、$f: \mathbb{R}^m \to \mathbb{R}$ とします。$h(\mathbf{x}) = f(\mathbf{g}(\mathbf{x}))$ のとき

$$
\frac{\partial h}{\partial x_i} = \sum_{j=1}^{m} \frac{\partial f}{\partial g_j} \cdot \frac{\partial g_j}{\partial x_i}
$$

これをベクトル形で書くと

$$
\nabla_{\mathbf{x}} h = J_{\mathbf{g}}(\mathbf{x})^\top \nabla_{\mathbf{g}} f
$$

ここで $J_{\mathbf{g}}$ は $\mathbf{g}$ の**ヤコビ行列（Jacobian matrix）**です。

$$
J_{\mathbf{g}} = \begin{bmatrix}
\frac{\partial g_1}{\partial x_1} & \cdots & \frac{\partial g_1}{\partial x_n} \\
\vdots & \ddots & \vdots \\
\frac{\partial g_m}{\partial x_1} & \cdots & \frac{\partial g_m}{\partial x_n}
\end{bmatrix} \in \mathbb{R}^{m \times n}
$$

### 5.2 ニューラルネットワークにおける連鎖律

ニューラルネットワークは関数の合成です。

$$
\mathbf{x} \xrightarrow{f_1} \mathbf{h}_1 \xrightarrow{f_2} \mathbf{h}_2 \xrightarrow{\cdots} \mathbf{h}_{L-1} \xrightarrow{f_L} \hat{\mathbf{y}} \xrightarrow{\ell} L
$$

損失 $L$ に対する各層の入力の勾配は

$$
\frac{\partial L}{\partial \mathbf{h}_{l-1}} = \left(\frac{\partial \mathbf{h}_l}{\partial \mathbf{h}_{l-1}}\right)^\top \frac{\partial L}{\partial \mathbf{h}_l}
$$

これを出力層から入力層へ向かって計算していくのが**誤差逆伝播（Backpropagation）** です。

### 5.3 誤差逆伝播のアルゴリズム

1. **順伝播（Forward Pass）**：入力から出力まで各層の値を計算
2. **損失計算**：$L = \ell(\hat{\mathbf{y}}, \mathbf{y})$
3. **逆伝播（Backward Pass）**：出力層から入力層へ勾配を伝播
   - 出力層の勾配：$\frac{\partial L}{\partial \hat{\mathbf{y}}}$
   - 各層の勾配：$\frac{\partial L}{\partial \mathbf{h}_{l-1}} = \left(\frac{\partial \mathbf{h}_l}{\partial \mathbf{h}_{l-1}}\right)^\top \frac{\partial L}{\partial \mathbf{h}_l}$
   - パラメータの勾配：$\frac{\partial L}{\partial W_l} = \frac{\partial L}{\partial \mathbf{h}_l} \cdot \frac{\partial \mathbf{h}_l}{\partial W_l}$
4. **パラメータ更新**：$W_l \leftarrow W_l - \eta \frac{\partial L}{\partial W_l}$


## 6. 行列の微分

### 6.1 行列値関数の微分

行列 $W \in \mathbb{R}^{m \times n}$ を変数とする関数 $L(W)$ の微分は、$\frac{\partial L}{\partial W} \in \mathbb{R}^{m \times n}$ であり、**$W$ と同じ shape** です。

$$
\left(\frac{\partial L}{\partial W}\right)_{ij} = \frac{\partial L}{\partial W_{ij}}
$$

### 6.2 線形変換の勾配

$\mathbf{y} = W\mathbf{x}$、$L = L(\mathbf{y})$ のとき

$$
\frac{\partial L}{\partial W} = \frac{\partial L}{\partial \mathbf{y}} \cdot \mathbf{x}^\top
$$

**証明**：

$L$ を $W_{ij}$ で微分すると

$$
\frac{\partial L}{\partial W_{ij}} = \sum_k \frac{\partial L}{\partial y_k} \frac{\partial y_k}{\partial W_{ij}}
$$

$y_k = \sum_j W_{kj} x_j$ より $\frac{\partial y_k}{\partial W_{ij}} = \delta_{ik} x_j$ です。

$$
\frac{\partial L}{\partial W_{ij}} = \sum_k \frac{\partial L}{\partial y_k} \delta_{ik} x_j = \frac{\partial L}{\partial y_i} x_j
$$

したがって

$$
\frac{\partial L}{\partial W} = \frac{\partial L}{\partial \mathbf{y}} \mathbf{x}^\top
$$

$\square$

### 6.3 具体的な例

$\mathbf{y} = W\mathbf{x}$、$L = \| \mathbf{y} - \mathbf{t} \|^2$ のとき

$$
\frac{\partial L}{\partial \mathbf{y}} = 2(\mathbf{y} - \mathbf{t})
$$

したがって

$$
\frac{\partial L}{\partial W} = 2(\mathbf{y} - \mathbf{t}) \mathbf{x}^\top
$$


## 7. 活性化関数の微分

### 7.1 ReLU

$$
\mathrm{ReLU}(x) = \max(0, x) = \begin{cases} x & (x > 0) \\ 0 & (x \leq 0) \end{cases}
$$

微分は

$$
\frac{d}{dx} \mathrm{ReLU}(x) = \begin{cases} 1 & (x > 0) \\ 0 & (x < 0) \end{cases}
$$

$x = 0$ では微分不可能ですが、実装では通常 $0$ または $1$ とします。

### 7.2 シグモイド関数

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

微分は

$$
\sigma'(x) = \sigma(x)(1 - \sigma(x))
$$

**証明**：

$$
\sigma'(x) = \frac{e^{-x}}{(1 + e^{-x})^2} = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}} = \sigma(x)(1 - \sigma(x))
$$

$\square$

### 7.3 tanh

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

微分は

$$
\frac{d}{dx} \tanh(x) = 1 - \tanh^2(x)
$$

### 7.4 勾配消失問題

シグモイドの微分は最大値が $0.25$（$x = 0$ のとき）です。層が深くなると、連鎖律で微分が掛け合わされるため、勾配は $(0.25)^L$ 程度に指数関数的に小さくなります。これが**勾配消失（vanishing gradient）** です。

ReLU は正の領域で微分が 1 なので、勾配消失が起きにくいという利点があります。

## 8. ソフトマックス + クロスエントロピーの勾配

### 8.1 問題設定

ロジット $\mathbf{z} \in \mathbb{R}^K$、正解ラベル $y \in \{1, \ldots, K\}$ とします。ソフトマックス確率を $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ とすると、クロスエントロピー損失は

$$
L = -\log p_y = -z_y + \log \sum_{j=1}^{K} e^{z_j}
$$

### 8.2 勾配の導出

$i = y$（正解クラス）のとき

$$
\frac{\partial L}{\partial z_y} = -1 + \frac{e^{z_y}}{\sum_j e^{z_j}} = -1 + p_y = p_y - 1
$$

$i \neq y$ のとき

$$
\frac{\partial L}{\partial z_i} = \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i
$$

まとめると

$$
\frac{\partial L}{\partial z_i} = p_i - \mathbf{1}[i = y]
$$

これは非常に美しい形です。正解クラスのロジットは下げ、他のクラスのロジットは上げる方向に勾配が働きます。


## 9. コードによる検証

### 9.1 基本的な微分

```python
import numpy as np

# f(x) = x^2 の数値微分
def f(x):
    return x**2

def numerical_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

x = 3.0
assert abs(numerical_derivative(f, x) - 2*x) < 1e-4
print(f"f'(3) = {numerical_derivative(f, 3):.6f}")  # 6.0
```

### 9.2 勾配降下法

```python
# f(x) = x^2 の最小化
def gradient_descent(f_prime, x0, eta, steps):
    x = x0
    trajectory = [x]
    for _ in range(steps):
        x = x - eta * f_prime(x)
        trajectory.append(x)
    return x, trajectory

f_prime = lambda x: 2*x
x_opt, traj = gradient_descent(f_prime, x0=5.0, eta=0.1, steps=20)
print(f"最適解: {x_opt:.6f}")  # ≈ 0
print(f"最終損失: {traj[-1]**2:.10f}")
```

### 9.3 PyTorch の自動微分

```python
import torch

# y = w * x の例
w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)
target = torch.tensor(10.0)

pred = w * x
loss = (pred - target) ** 2
loss.backward()

# 手計算: dL/dw = 2(pred - target) * x = 2*(6-10)*3 = -24
assert abs(w.grad.item() - (-24.0)) < 1e-6
print(f"dL/dw = {w.grad.item()}")
```

### 9.4 行列の勾配

```python
# L = ||Wx - t||^2 の勾配
W = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
x = torch.tensor([1.0, 1.0])
t = torch.tensor([1.0, 0.0])

y = W @ x
loss = ((y - t) ** 2).sum()
loss.backward()

# 手計算: dL/dW = 2(y - t) x^T
y_val = y.detach()
manual_grad = 2 * torch.outer(y_val - t, x)
assert torch.allclose(W.grad, manual_grad, atol=1e-5)
print(f"自動微分の勾配:\n{W.grad}")
print(f"手計算の勾配:\n{manual_grad}")
```

### 9.5 ソフトマックス + クロスエントロピーの勾配

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
y_true = 0  # 正解はクラス0

# ソフトマックス + クロスエントロピー
loss = F.cross_entropy(z.unsqueeze(0), torch.tensor([y_true]))
loss.backward()

# 手計算: p_i - 1[i = y]
p = F.softmax(z.detach(), dim=0)
expected_grad = p.clone()
expected_grad[y_true] -= 1

assert torch.allclose(z.grad, expected_grad, atol=1e-5)
print(f"勾配: {z.grad}")
print(f"期待値: {expected_grad}")
```


## 10. まとめ

| 概念 | 数学的内容 | LLMでの役割 |
|---|---|---|
| 導関数 | $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ | 損失関数の変化率 |
| 偏微分 | $\frac{\partial f}{\partial x_i}$ | 多変数損失の各パラメータへの感度 |
| 勾配 | $\nabla f = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})$ | 最急上昇方向、学習の方向決定 |
| 勾配降下法 | $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla L$ | パラメータの更新 |
| 連鎖律 | $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \frac{\partial y}{\partial x}$ | 深いネットワークの勾配計算 |
| 誤差逆伝播 | 出力層から入力層への勾配伝播 | 効率的な勾配計算 |
| 行列の勾配 | $\frac{\partial L}{\partial W} = \frac{\partial L}{\partial \mathbf{y}} \mathbf{x}^\top$ | 重み行列の更新 |
| 勾配消失 | 活性化関数の微分が小さい | 深い層での学習困難 |
| ソフトマックス + CE の勾配 | $\frac{\partial L}{\partial z_i} = p_i - \mathbf{1}[i = y]$ | 出力層の美しい勾配の形 |

## 演習問題

### 問1（手計算）：基本的な微分

以下の関数を微分せよ。

1. $f(x) = 3x^3 - 2x^2 + 5x - 1$
2. $f(x) = e^{2x}$
3. $f(x) = \ln(x^2 + 1)$
4. $f(x) = \frac{x}{x^2 + 1}$

### 問2（手計算）：偏微分と勾配

$f(x, y) = x^2 y + \sin(xy)$ の偏微分 $\frac{\partial f}{\partial x}$、$\frac{\partial f}{\partial y}$ を求めよ。また、点 $(1, \pi)$ における勾配を求めよ。

### 問3（手計算）：勾配降下法

$f(x) = (x - 3)^2$ を勾配降下法で最小化する。$x_0 = 0$、$\eta = 0.1$ として5回更新したときの $x$ と $f(x)$ を求めよ。

### 問4（手計算）：連鎖律

$L = (2x^2 + 3x - 1)^3$ の $\frac{dL}{dx}$ を連鎖律で求めよ。また、$x = 1$ での値を計算せよ。

### 問5（手計算）：行列の勾配

$\mathbf{y} = W\mathbf{x}$、$L = \| \mathbf{y} - \mathbf{t} \|^2$ で $W = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$、$\mathbf{x} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$、$\mathbf{t} = \begin{bmatrix} 2 \\ 6 \end{bmatrix}$ のとき、$\frac{\partial L}{\partial W}$ を求めよ。

### 問6（コード）：数値微分の精度

$f(x) = \sin(x)$ の $x = \pi/4$ における微分を、前進差分 $\frac{f(x+h) - f(x)}{h}$ と中心差分 $\frac{f(x+h) - f(x-h)}{2h}$ で計算せよ。$h = 10^{-1}, 10^{-2}, \ldots, 10^{-10}$ で誤差をプロットし、どちらが精度が高いかを論じよ。

### 問7（コード）：勾配降下法の収束

$f(x, y) = x^2 + 2y^2$ を勾配降下法で最小化せよ。初期値 $(x_0, y_0) = (2, 1)$、$\eta = 0.1$、50回更新。更新軌跡をプロットせよ。なぜ $y$ 方向の収束が速いか説明せよ。

### 問8（コード）：誤差逆伝播の手動実装

以下の単純な2層ネットワークを手動で実装せよ。

```
h = ReLU(W1 @ x + b1)
y = W2 @ h + b2
L = ||y - t||^2
```

$W_1 \in \mathbb{R}^{3 \times 2}$、$W_2 \in \mathbb{R}^{2 \times 3}$、$\mathbf{x} \in \mathbb{R}^2$、$\mathbf{t} \in \mathbb{R}^2$ とし、すべてのパラメータの勾配を手計算で導出し、PyTorch の自動微分と一致することを確認せよ。

### 問9（理論）：ソフトマックス + クロスエントロピーの勾配

$\mathbf{z} = [z_1, z_2, z_3]$、正解ラベル $y = 2$ のとき、$\frac{\partial L}{\partial z_1}$、$\frac{\partial L}{\partial z_2}$、$\frac{\partial L}{\partial z_3}$ を導出せよ。$z_1 = 1, z_2 = 2, z_3 = 0$ のときの値を計算せよ。

### 問10（応用）：勾配消失の定量化

シグモイド関数 $\sigma(x)$ の微分の最大値は $0.25$ であることを示せ。$L$ 層のネットワークで各層の入力が $x = 0$ のとき、勾配はどのように減少するか。$L = 10, 20, 50$ での減少率を計算せよ。


<details>
<summary>解答を表示</summary>

### 問1

1. $f'(x) = 9x^2 - 4x + 5$
2. $f'(x) = 2e^{2x}$（連鎖律）
3. $f'(x) = \frac{2x}{x^2 + 1}$（連鎖律）
4. $f'(x) = \frac{(x^2 + 1) - x(2x)}{(x^2 + 1)^2} = \frac{1 - x^2}{(x^2 + 1)^2}$（商の微分）

### 問2

$$
\frac{\partial f}{\partial x} = 2xy + y\cos(xy)
$$

$$
\frac{\partial f}{\partial y} = x^2 + x\cos(xy)
$$

点 $(1, \pi)$ において

$$
\frac{\partial f}{\partial x}(1, \pi) = 2\pi + \pi\cos(\pi) = 2\pi - \pi = \pi
$$

$$
\frac{\partial f}{\partial y}(1, \pi) = 1 + \cos(\pi) = 1 - 1 = 0
$$

勾配: $(\pi, 0)$

### 問3

$f'(x) = 2(x - 3)$ なので更新式は $x_{t+1} = x_t - 0.1 \cdot 2(x_t - 3) = 0.8x_t + 0.6$。

| ステップ | $x$ | $f(x)$ |
|---:|---:|---:|
| 0 | 0.00 | 9.00 |
| 1 | 0.60 | 5.76 |
| 2 | 1.08 | 3.69 |
| 3 | 1.46 | 2.37 |
| 4 | 1.77 | 1.52 |
| 5 | 2.02 | 0.97 |

```python
def f(x): return (x - 3)**2
x = 0
for i in range(6):
    print(f"Step {i}: x={x:.4f}, f(x)={f(x):.4f}")
    x = 0.8*x + 0.6
```

### 問4

$u = 2x^2 + 3x - 1$ とおくと $L = u^3$。

$$
\frac{dL}{dx} = 3u^2 \cdot \frac{du}{dx} = 3(2x^2 + 3x - 1)^2(4x + 3)
$$

$x = 1$ のとき $u = 2 + 3 - 1 = 4$、$\frac{du}{dx} = 7$ なので

$$
\frac{dL}{dx}\bigg|_{x=1} = 3 \cdot 16 \cdot 7 = 336
$$

### 問5

$\mathbf{y} = W\mathbf{x} = \begin{bmatrix} 3 \\ 7 \end{bmatrix}$、$\mathbf{y} - \mathbf{t} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$。

$$
\frac{\partial L}{\partial W} = 2(\mathbf{y} - \mathbf{t})\mathbf{x}^\top = 2 \begin{bmatrix} 1 \\ 1 \end{bmatrix} \begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix}
$$

```python
import torch
W = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
x = torch.tensor([1., 1.])
t = torch.tensor([2., 6.])
loss = ((W @ x - t)**2).sum()
loss.backward()
print(W.grad)
# [[2, 2], [2, 2]]
```

### 問6

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x): return np.sin(x)
def f_prime(x): return np.cos(x)

x = np.pi / 4
h_vals = 10.0 ** np.arange(-1, -11, -1)

forward_errors = []
central_errors = []

for h in h_vals:
    # 前進差分
    df_forward = (f(x + h) - f(x)) / h
    forward_errors.append(abs(df_forward - f_prime(x)))

    # 中心差分
    df_central = (f(x + h) - f(x - h)) / (2 * h)
    central_errors.append(abs(df_central - f_prime(x)))

plt.figure(figsize=(8, 5))
plt.loglog(h_vals, forward_errors, 'o-', label='Forward difference')
plt.loglog(h_vals, central_errors, 's-', label='Central difference')
plt.xlabel('h')
plt.ylabel('Absolute error')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('Numerical Differentiation Error')
plt.savefig('numerical_diff.png', dpi=150)
plt.show()

# 前進差分は O(h)、中心差分は O(h^2) の精度
```

中心差分の方が精度が高い（誤差が $O(h^2)$）。

### 問7

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x, y): return x**2 + 2*y**2
def grad_f(x, y): return np.array([2*x, 4*y])

eta = 0.1
point = np.array([2.0, 1.0])
trajectory = [point.copy()]

for _ in range(50):
    point = point - eta * grad_f(point[0], point[1])
    trajectory.append(point.copy())

trajectory = np.array(trajectory)

plt.figure(figsize=(8, 6))
plt.plot(trajectory[:, 0], trajectory[:, 1], 'bo-')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Gradient Descent on f(x,y) = x^2 + 2y^2')
plt.axhline(0, color='gray', linewidth=0.5)
plt.axvline(0, color='gray', linewidth=0.5)
plt.gca().set_aspect('equal')
plt.grid(True, alpha=0.3)
plt.savefig('gd_trajectory.png', dpi=150)
plt.show()

# y方向の勾配 (4y) が x方向 (2x) より大きいため、y方向の収束が速い
```

### 問8

```python
import torch

# パラメータ
W1 = torch.randn(3, 2, requires_grad=True)
b1 = torch.randn(3, requires_grad=True)
W2 = torch.randn(2, 3, requires_grad=True)
b2 = torch.randn(2, requires_grad=True)

x = torch.randn(2)
t = torch.randn(2)

# 順伝播
h = torch.relu(W1 @ x + b1)
y = W2 @ h + b2
loss = ((y - t)**2).sum()

# 自動微分
loss.backward()

# 手計算での勾配検証
with torch.no_grad():
    h_val = torch.relu(W1 @ x + b1)
    y_val = W2 @ h_val + b2

    # dL/dy = 2(y - t)
    dy = 2 * (y_val - t)

    # dL/dW2 = dy @ h^T
    dW2_manual = torch.outer(dy, h_val)
    assert torch.allclose(W2.grad, dW2_manual, atol=1e-5)

    # dL/db2 = dy
    db2_manual = dy
    assert torch.allclose(b2.grad, db2_manual, atol=1e-5)

    # dL/dh = W2^T @ dy
    dh = W2.T @ dy
    # ReLUの微分
    dh[h_val <= 0] = 0

    # dL/dW1 = dh @ x^T
    dW1_manual = torch.outer(dh, x)
    assert torch.allclose(W1.grad, dW1_manual, atol=1e-5)

    # dL/db1 = dh
    db1_manual = dh
    assert torch.allclose(b1.grad, db1_manual, atol=1e-5)

print("すべての勾配が一致: OK")
```

### 問9

$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ とすると

$$
\frac{\partial L}{\partial z_i} = p_i - \mathbf{1}[i = y]
$$

$z_1 = 1, z_2 = 2, z_3 = 0$ のとき

$\sum_j e^{z_j} = e^1 + e^2 + e^0 = 2.718 + 7.389 + 1 = 11.107$

$p_1 = 0.245$、$p_2 = 0.665$、$p_3 = 0.090$

正解 $y = 2$ なので

$$
\frac{\partial L}{\partial z_1} = 0.245, \quad
\frac{\partial L}{\partial z_2} = 0.665 - 1 = -0.335, \quad
\frac{\partial L}{\partial z_3} = 0.090
$$

### 問10

シグモイドの微分：$\sigma'(x) = \sigma(x)(1 - \sigma(x))$。

$g(s) = s(1-s) = s - s^2$ とおくと $g'(s) = 1 - 2s = 0$ より $s = 0.5$ で最大。

$\sigma(0) = 0.5$ なので、$\sigma'(0) = 0.5 \times 0.5 = 0.25$ が最大値。

$L$ 層のネットワークで各層の入力が $x = 0$ のとき、各層の勾配は最大 $0.25$ 倍されます。

| $L$ | 勾配の減少率 $(0.25)^L$ |
|---:|---:|
| 10 | $9.5 \times 10^{-7}$ |
| 20 | $9.1 \times 10^{-13}$ |
| 50 | $8.9 \times 10^{-31}$ |

```python
for L in [10, 20, 50]:
    print(f"L={L}: (0.25)^{L} = {0.25**L:.2e}")
```

</details>
