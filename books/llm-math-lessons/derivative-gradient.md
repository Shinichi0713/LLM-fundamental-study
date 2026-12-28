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

## 微分の直感

1変数関数 $f(x)$ の微分は、点 $x$ における傾きです。

$$
\frac{df}{dx} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
$$

- 傾きが正: $x$ を増やすと $f$ は増える
- 傾きが負: $x$ を増やすと $f$ は減る
- 傾きが 0: その点は平坦（極値の候補）

### 例

$$
f(x) = x^2,\quad \frac{df}{dx} = 2x
$$

$x=3$ なら傾きは $6$。右に進むと値が増えるので、損失を減らしたければ逆方向（左）へ動かします。

## 偏微分と勾配

LLM のパラメータは1つではなく、数百万〜数十億個あります。  
複数変数の関数 $L(w_1, w_2, \ldots, w_n)$ では、各変数ごとの微分を考えます。これが **偏微分** です。

$$
\frac{\partial L}{\partial w_i}
$$

これらを並べたベクトルが **勾配（gradient）** です。

$$
\nabla L = \left(
\frac{\partial L}{\partial w_1},
\frac{\partial L}{\partial w_2},
\ldots,
\frac{\partial L}{\partial w_n}
\right)
$$

勾配は **パラメータと同じ shape を持ちます**。重み $W \in \mathbb{R}^{m \times d}$ に対して勾配も $\nabla_W L \in \mathbb{R}^{m \times d}$ です。実装で `w.grad.shape == w.shape` が常に成り立つのはこのためで、勾配の shape を見れば「どのパラメータに何の微分が入ったか」を確かめられます。

勾配は「最も急に増える方向」を指します。  
したがって損失を減らすには、その逆方向へ進みます。

## 勾配降下法

最も基本的な更新式が勾配降下法です。

$$
w \leftarrow w - \eta \nabla L(w)
$$

- $\eta$（イータ）は学習率（learning rate）
- 大きすぎると行き過ぎて発散しやすい
- 小さすぎると学習が遅い

山を下るイメージでは、勾配は「上り坂の向き」、学習は「少しだけ下る」動きです。

## 連鎖律（チェーンルール）

ニューラルネットワークは関数の合成です。

$$
x \xrightarrow{f} h \xrightarrow{g} y \xrightarrow{\ell} L
$$

このとき $x$ が $L$ に与える影響は、途中の微分を掛け合わせて計算します。

$$
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\cdot
\frac{\partial y}{\partial h}
\cdot
\frac{\partial h}{\partial x}
$$

これが **連鎖律** です。  
深いモデルでも、各層の微分をつなげれば入力側まで勾配を届けられます。

## 誤差逆伝播（Backpropagation）

LLM の学習は次の繰り返しです。

1. **順伝播**: 入力から予測を計算する
2. **損失計算**: 予測と正解のずれを測る
3. **逆伝播**: 連鎖律で各パラメータの勾配を求める
4. **更新**: 勾配降下法でパラメータを更新する

```python
import torch

# y = w * x を単純な例として考える
w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)
target = torch.tensor(10.0)

pred = w * x                  # 順伝播: 6
loss = (pred - target) ** 2   # 損失: 16
loss.backward()               # 逆伝播（勾配計算）

# 手計算: dL/dw = 2(pred - target) * x = 2 * (6 - 10) * 3 = -24
assert w.grad.item() == -24.0
assert w.grad.shape == w.shape   # 勾配はパラメータと同じ shape
print(w.grad)  # tensor(-24.)
```

`loss.backward()` の裏側で連鎖律が自動的に適用されています。

## 行列の微分 ― 実装で勾配を読むための基礎

LLM のパラメータはベクトルではなく**行列**がほとんどです。この章の冒頭で「勾配はパラメータと同じ shape」と述べたのはこのためで、行列の微分もベクトルの場合と同じ考え方で書けます。

### 例: $L = \|\mathbf{y} - \mathbf{t}\|^2$、$\mathbf{y} = W\mathbf{x}$

$W \in \mathbb{R}^{m \times n}$、$\mathbf{x} \in \mathbb{R}^n$、$\mathbf{y}, \mathbf{t} \in \mathbb{R}^m$ とします。成分で微分すると、

$$
\frac{\partial L}{\partial y_i} = 2(y_i - t_i),\qquad
\frac{\partial y_i}{\partial W_{ij}} = x_j
$$

連鎖律を掛けると

$$
\frac{\partial L}{\partial W_{ij}} = 2(y_i - t_i)\, x_j
$$

右辺は $(i, j)$ に依存する形が「$(y_i - t_i)$ と $x_j$ の掛け算」だけなので、行列全体でまとめると

$$
\nabla_W L = 2\,(\mathbf{y} - \mathbf{t})\,\mathbf{x}^\top
$$

$(\mathbf{y} - \mathbf{t})$ は $m$ 次元、$\mathbf{x}^\top$ は $n$ 次元なので、**外積**になり shape は $m \times n$。パラメータ $W$ と同じ形になります。

```python
import torch

torch.manual_seed(0)
W = torch.randn(3, 2, requires_grad=True)      # (3, 2)
x = torch.tensor([0.5, -1.0])                 # (2,)
t = torch.tensor([1.0, 0.0, -1.0])            # (3,)

y = W @ x                                      # (3,)
loss = ((y - t) ** 2).sum()
loss.backward()

# 手計算: 2 (y - t) x^T  -> (3,) x (2,) = (3, 2)
manual = 2 * torch.outer(y - t, x)
assert W.grad.shape == W.shape
assert torch.allclose(W.grad, manual, atol=1e-5)
```

実装では `loss.backward()` がこの計算をやってくれますが、**shape と値を1つ手計算で突き合わせられる**と、勾配が 0 になる・値が違うといった事故を切り分けられます。深層部の微分も、突き合わせるのはこの1本の式です。

## LLM でのスケール感

Transformer 1層だけでも、行列 $W_Q, W_K, W_V, W_O$ や FFN の重みなど多数のパラメータがあります。  
LLM 全体では勾配ベクトルの次元は数十億級になりますが、やっている原理は同じです。

> 各パラメータについて「少し動かしたら損失は増える？減る？」を測り、減る方向へ少し動かす

この単純な原理を巨大スケールで実行しているのが LLM 学習です。

## まとめ

- 微分は「小さな変化が出力に与える影響」を表す
- 勾配は多変数関数における最も急な上り方向
- 学習は $w \leftarrow w - \eta \nabla L(w)$ で損失を下げる
- 連鎖律により、深いネットワークでも勾配を計算できる

次章では、学習で何を「減らす」のかを定義する損失関数と最適化を見ていきます。

## 演習

**問1（手計算）** $f(w) = 3w^2 - 2w$ の微分を求め、$w = 4$ での値を計算せよ。

**問2（手計算）** $f(x) = x^2$ を勾配降下法で最小化する。$x_0 = 5$、$\eta = 0.1$ として更新を3回行ったときの $x$ を求めよ。

**問3（手計算）** 連鎖律で $\frac{dL}{dx}$ を求めよ。$L = (2x - 4)^2$、$x = 1$

**問4（コード）** 問3を PyTorch で計算し、手計算の答えと一致することを `assert` で確かめよ。

**問5（手計算＋コード）** $\mathbf{y} = W\mathbf{x}$、$L = \|\mathbf{y}\|^2$ で $W = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$、$\mathbf{x} = [1, 1]^\top$ のとき、$\nabla_W L$ を求めよ。PyTorch の勾配と一致することも確認せよ。

:::details 解答

**問1**

$f'(w) = 6w - 2$。$w = 4$ なら $f'(4) = 24 - 2 = 22$。

**問2**

更新式は $x \leftarrow x - 0.1 \cdot 2x = 0.8x$ です。

| ステップ | $x$ |
| ---: | ---: |
| 0 | 5.0 |
| 1 | 4.0 |
| 2 | 3.2 |
| 3 | 2.56 |

**問3**

$y = 2x = 2$、$\frac{\partial L}{\partial y} = 2(y - 4) = -4$、$\frac{dy}{dx} = 2$ より、

$$
\frac{dL}{dx} = -4 \times 2 = -8
$$

**問4**

```python
import torch

x = torch.tensor(1.0, requires_grad=True)
y = 2 * x
L = (y - 4) ** 2
L.backward()

assert x.grad.item() == -8.0
print(x.grad)   # tensor(-8.)
```

**問5**

$\mathbf{y} = W\mathbf{x} = [3,\ 7]^\top$。$L = y_1^2 + y_2^2$ より $\nabla_{\mathbf{y}} L = [2y_1,\ 2y_2] = [6,\ 14]$、$\nabla_W L = (\nabla_{\mathbf{y}} L)\,\mathbf{x}^\top$ で

$$
\nabla_W L = \begin{bmatrix} 6 \\ 14 \end{bmatrix}
\begin{bmatrix} 1 & 1 \end{bmatrix}
= \begin{bmatrix} 6 & 6 \\ 14 & 14 \end{bmatrix}
$$

```python
import torch

W = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
x = torch.tensor([1.0, 1.0])
loss = ((W @ x) ** 2).sum()
loss.backward()
assert torch.allclose(W.grad, torch.tensor([[6.0, 6.0], [14.0, 14.0]]))
```

:::
