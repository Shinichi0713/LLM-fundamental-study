---
title: "内積と類似度 ― 意味の近さを測る"
---

## 類似度はなぜ必要か

LLM は「次の単語」を選ぶとき、文脈に合う情報を探します。  
そのためには、2つのベクトルがどれくらい似ているかを数値で測る必要があります。

この役割を担うのが **内積** です。

## 内積の定義

2つのベクトル $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ の内積は次の式です。

$$
\mathbf{x} \cdot \mathbf{y} = \sum_{i=1}^{d} x_i y_i = x_1 y_1 + x_2 y_2 + \cdots + x_d y_d
$$

### 具体例

$$
\mathbf{x} = [1, 2, 0],\quad \mathbf{y} = [3, 1, 4]
$$

$$
\mathbf{x}\cdot\mathbf{y} = 1\cdot3 + 2\cdot1 + 0\cdot4 = 5
$$

計算自体は単純ですが、意味はとても重要です。

## 内積の幾何的な意味

内積は次の形でも書けます。

$$
\mathbf{x}\cdot\mathbf{y} = \|\mathbf{x}\|\,\|\mathbf{y}\|\cos\theta
$$

ここで $\theta$ は2つのベクトルのなす角です。

| 関係 | $\cos\theta$ | 内積の傾向 |
| --- | --- | --- |
| 同じ向き | $1$ に近い | 大きく正 |
| 直交（無関係っぽい） | $0$ | 0 に近い |
| 逆向き | $-1$ に近い | 負 |

つまり内積は、**向きの近さ** を含んだ類似度になっています。

## コサイン類似度

内積はベクトルの長さ（ノルム）にも影響されます。  
長さの影響を消して「向き」だけを比較したいときは、コサイン類似度を使います。

$$
\cos(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\,\|\mathbf{y}\|}
$$

値は $-1$ から $1$ の範囲になります。

### 例

$$
\mathbf{a}=[1,2],\quad \mathbf{b}=[2,4],\quad \mathbf{c}=[-2,1]
$$

- $\mathbf{a}$ と $\mathbf{b}$ は同じ向き（$\mathbf{b}=2\mathbf{a}$）なのでコサイン類似度は $1$
- $\mathbf{a}$ と $\mathbf{c}$ は内積が $0$ なので直交（類似度 $0$）

長さが違っても意味の方向が同じなら、コサイン類似度は高くなります。

## Attention での内積

Attention のスコア計算は、まさに内積です。

$$
S = QK^\top
$$

shape を書くと $Q \in \mathbb{R}^{n \times d_k}$、$K \in \mathbb{R}^{m \times d_k}$ なので $S \in \mathbb{R}^{n \times m}$ です。$S$ の $(i,j)$ 成分は

$$
S_{ij} = \sum_{t=1}^{d_k} Q_{it} K_{jt}
$$

で、**$Q$ の $i$ 行と $K$ の $j$ 行の内積そのもの**になります。

$S_{ij}$ は「$i$ 番目の Query」と「$j$ 番目の Key」の内積になります。  
つまり、**今注目しているトークンが、どのトークンをどれだけ参照すべきか** を内積で測っているのです。

```python
import torch

# 手計算した例: x·y = 5
x = torch.tensor([1.0, 2.0, 0.0])
y = torch.tensor([3.0, 1.0, 4.0])
assert torch.dot(x, y) == 5

# コサイン類似度: a と b は同じ向き -> 1、a と c は直交 -> 0
a = torch.tensor([1.0, 2.0])
b = torch.tensor([2.0, 4.0])
c = torch.tensor([-2.0, 1.0])
cos = torch.nn.functional.cosine_similarity
assert torch.allclose(cos(a, b, dim=0), torch.tensor(1.0), atol=1e-6)
assert torch.allclose(cos(a, c, dim=0), torch.tensor(0.0), atol=1e-6)

# Attention のスコア行列: (3,4) @ (4,3) -> (3,3)
Q = torch.tensor([[1.0, 0.5, 0.0, 0.2],
                  [0.0, 1.0, 0.1, 0.0],
                  [0.2, 0.1, 1.0, 0.3]])
K = Q.clone()
scores = Q @ K.T
assert scores.shape == (3, 3)
# 対角成分は「自分自身の内積」= ノルムの2乗
assert torch.allclose(scores[0, 0], Q[0].dot(Q[0]))
print(scores)
```

対角成分が大きくなりやすいのは、同じベクトル同士の内積が大きくなりやすいためです（内容に依存します）。

## なぜ「似ている」が計算できるのか

学習が進むと、似た文脈で使われる単語は似た方向のベクトルに配置されやすくなります。  
その結果、内積やコサイン類似度が「意味の近さ」の目安として機能します。

これは人間が意味をルールで与えたというより、**大量のデータから学習した結果としてそう配置された** と考えるのが自然です。

## まとめ

- 内積は類似度計算の基本
- $\mathbf{x}\cdot\mathbf{y}=\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ により、向きの近さを測れる
- Attention は $QK^\top$ でトークン間の関連度を計算している

次章では、このスコアを「確率」に変換するソフトマックスを扱います。

## 演習

**問1（手計算）** $\mathbf{x} = [1, 2, 3]$、$\mathbf{y} = [4, -2, 1]$ の内積とコサイン類似度を求めよ（$\sqrt{294} \approx 17.15$ を使ってよい）。

**問2（shape）** $Q \in \mathbb{R}^{128 \times 64}$、$K \in \mathbb{R}^{4096 \times 64}$ から作る $S = QK^\top$ の shape は？ この行列が表す意味を説明せよ。

**問3（コード）** 問1の内積とコサイン類似度を `assert` で確かめるコードを書き、実行せよ。

:::details 解答

**問1**

内積は $1\cdot4 + 2\cdot(-2) + 3\cdot1 = 4 - 4 + 3 = 3$。

ノルムは $\|\mathbf{x}\| = \sqrt{14} \approx 3.742$、$\|\mathbf{y}\| = \sqrt{21} \approx 4.583$ なので、

$$
\cos(\mathbf{x}, \mathbf{y}) = \frac{3}{\sqrt{14}\sqrt{21}} = \frac{3}{\sqrt{294}} \approx 0.175
$$

**問2**

$S \in \mathbb{R}^{128 \times 4096}$。系列長 4096 のうち、128 位置分の Query が全 4096 個の Key とどれだけ似ているかを1つの行列にまとめたものです。

**問3**

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, -2.0, 1.0])
assert torch.dot(x, y) == 3

cos = torch.nn.functional.cosine_similarity(x, y, dim=0)
assert torch.allclose(cos, torch.tensor(0.175), atol=1e-3)
print(cos)   # tensor([0.1750])
```

:::
