---
title: "Attentionの数式 ― Q・K・Vの計算を読み解く"
---

## Attention がやること

Attention は、各トークンが文脈中のどのトークンをどれだけ参照するかを計算する仕組みです。  
数学的には **類似度に基づく重み付き和** です。

## Scaled Dot-Product Attention

基本形は次の式です。

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

一見難しく見えますが、4ステップに分解できます。

### ステップ1: スコア行列を作る

$$
S = QK^\top
$$

$Q \in \mathbb{R}^{n \times d_k}$、$K \in \mathbb{R}^{n \times d_k}$ なので、$S$ は $n \times n$ 行列になります。

$S_{ij}$ は「$i$ 番目のトークン（Query）」が「$j$ 番目のトークン（Key）」に向ける類似度です。

### ステップ2: スケーリングする

$$
S' = \frac{QK^\top}{\sqrt{d_k}}
$$

なぜ $\sqrt{d_k}$ で割るのでしょうか。

$Q$ と $K$ の各成分が平均0・分散1程度だと仮定すると、内積は $d_k$ 個の項の和になります。  
その結果、分散はおおよそ $d_k$ に比例して大きくなります。

分散が大きすぎると、ソフトマックスの入力が極端になり、

- ほぼ one-hot な分布になる
- 勾配が小さくなり学習しにくくなる

という問題が起きます。$\sqrt{d_k}$ で割ると分散を抑え、安定した計算になります。

### ステップ3: ソフトマックスで重みにする

$$
A = \mathrm{softmax}(S')
$$

各行が確率分布になります。

$$
\sum_{j=1}^{n} A_{ij} = 1
$$

$A_{ij}$ は「トークン $i$ がトークン $j$ に払う注意の重み」です。

### ステップ4: Value の重み付き和を取る

$$
O = AV
$$

shape は $A \in \mathbb{R}^{n \times n}$、$V \in \mathbb{R}^{n \times d_v}$ なので $O \in \mathbb{R}^{n \times d_v}$ です。

各トークンの出力は、Value ベクトルの重み付き平均になります。

$$
\mathbf{o}_i = \sum_{j=1}^{n} A_{ij}\mathbf{v}_j
$$

関連するトークンの情報が多く混ざり、関係の薄いトークンの情報は少なくなります。

## 小さな数値例

3トークン、2次元でイメージを見てみます（説明用の簡略例）。

$$
Q = \begin{bmatrix}
1 & 0\\
0 & 1\\
1 & 1
\end{bmatrix},\quad
K = Q,\quad
V = \begin{bmatrix}
1 & 0\\
0 & 1\\
1 & 1
\end{bmatrix}
$$

$QK^\top$ を計算すると、

$$
QK^\top =
\begin{bmatrix}
1 & 0 & 1\\
0 & 1 & 1\\
1 & 1 & 2
\end{bmatrix}
$$

3行目は $[1,1,2]$ で、自分自身（3番目）と最も類似度が高くなっています。  
これをスケーリングしてソフトマックスに通すと、3番目のトークンは自分自身に強く注意しつつ他も参照する重みになります。

```python
import torch

Q = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
# 手計算したスコア行列と一致することを確認
assert torch.equal(Q @ Q.T, torch.tensor([[1.0, 0.0, 1.0],
                                          [0.0, 1.0, 1.0],
                                          [1.0, 1.0, 2.0]]))
```

## Multi-Head Attention

1つの Attention だけだと、1種類の関係しか見づらいことがあります。  
そこで複数の「ヘッド」に分けて並列に Attention を計算します。

$$
\mathrm{head}_h = \mathrm{Attention}(QW_Q^{(h)},\; KW_K^{(h)},\; VW_V^{(h)})
$$

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_H)W_O
$$

利点は次の通りです。

- 異なるヘッドが異なる関係（構文、照応、位置関係など）を担当できる
- 表現の多様性が増える

$d_{model}=512, H=8$ なら、各ヘッドは $d_k = 64$ 次元を担当します。

## 因果マスク（Causal Mask）

GPT系のデコーダは、次トークン予測を行うため **未来のトークンを見てはいけません**。  
そこでスコア行列にマスクを入れます。

$$
S'_{ij} =
\begin{cases}
\frac{q_i \cdot k_j}{\sqrt{d_k}} & (j \le i) \\
-\infty & (j > i)
\end{cases}
$$

$-\infty$ はソフトマックス後に 0 になるため、未来への注意が遮断されます。

## 計算量のポイント

$S=QK^\top$ は $n \times n$ 行列を作るため、計算量・メモリはおおよそ $O(n^2)$ です。  
系列長 $n$ が長くなると急激に重くなります。これが長文処理の大きな課題であり、FlashAttention や Sparse Attention などの改良につながっています。

## PyTorch での最小実装

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q, K, V: (batch, heads, seq_len, d_k)
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (B, H, n, n)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)  # 注意重み
    output = weights @ V                  # 重み付き和
    return output, weights

# --- shape と性質の検証 ---
B, H, n, d_k, d_v = 2, 4, 6, 8, 8
Q = torch.randn(B, H, n, d_k)
K = torch.randn(B, H, n, d_k)
V = torch.randn(B, H, n, d_v)

out, w = scaled_dot_product_attention(Q, K, V)
assert out.shape == (B, H, n, d_v)   # (B,H,n,n) @ (B,H,n,d_v)
assert w.shape == (B, H, n, n)
assert torch.allclose(w.sum(-1), torch.ones(B, H, n), atol=1e-6)  # 行の合計は1

# 因果マスク: 未来方向の重みが必ず0になる
causal = torch.tril(torch.ones(n, n)).bool()
_, w_masked = scaled_dot_product_attention(Q, K, V, mask=causal)
assert torch.all(w_masked.triu(diagonal=1) == 0)
```

この短い関数の中に、内積・スケーリング・ソフトマックス・重み付き和がすべて入っています。

## まとめ

- Attention は $QK^\top$ で類似度を測り、ソフトマックスで重みに変える
- $\sqrt{d_k}$ によるスケーリングで学習を安定させる
- 出力は Value の重み付き和（文脈情報の集約）
- Multi-Head により複数の関係を同時に捉えられる

次章では、Attention だけでは分からない「順序」を与える位置エンコーディングと RoPE を見ていきます。

## 演習

**問1（手計算）** 2トークン・$d_k = 2$ で考える。

$$
Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix},\quad
K = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}
$$

$S = QK^\top$ を求め、$\sqrt{d_k} = \sqrt{2} \approx 1.414$ で割ってから各行のソフトマックスを取りよ。

**問2（shape）** $d_{model} = 4096$、ヘッド数 $H = 32$ の Multi-Head Attention で、バッチ $B$・系列長 $n$ のときの $Q, K, V$ とスコア行列の shape を答えよ。

**問3（コード）** 注意重みの行の合計が1になること、因果マスクで未来の重みが0になることを `assert` で確かめよ。

**問4（思考）** スコアに $\sqrt{d_k}$ で割る理由を、「内積の分散」と「ソフトマックスの飽和」の言葉で説明せよ。

:::details 解答

**問1**

$$
S = QK^\top = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}
$$

$\sqrt{2}$ で割ると $\begin{bmatrix} 0.707 & 0.707 \\ 0 & 0.707 \end{bmatrix}$。

- 1行目: 2つが等しいので $[0.500,\ 0.500]$
- 2行目: $\dfrac{1}{1 + e^{0.707}} \approx 0.330$、$\dfrac{e^{0.707}}{1 + e^{0.707}} \approx 0.670$

$$
A \approx \begin{bmatrix} 0.500 & 0.500 \\ 0.330 & 0.670 \end{bmatrix}
$$

**問2**

- $Q, K, V \in \mathbb{R}^{B \times 32 \times n \times 128}$（$d_k = 4096 / 32 = 128$）
- スコア $S \in \mathbb{R}^{B \times 32 \times n \times n}$

**問3**

```python
import torch
import torch.nn.functional as F
import math

B, H, n, d_k = 1, 2, 4, 8
Q = torch.randn(B, H, n, d_k)
K = torch.randn(B, H, n, d_k)
V = torch.randn(B, H, n, d_k)

scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
scores = scores.masked_fill(torch.tril(torch.ones(n, n)) == 0, float("-inf"))
A = F.softmax(scores, dim=-1)

assert torch.allclose(A.sum(-1), torch.ones(B, H, n), atol=1e-6)  # 行の合計は1
assert torch.all(A.triu(diagonal=1) == 0)                         # 未来への重みは0
```

**問4**

成分が平均0・分散1程度なら、$d_k$ 個の積の和である内積の分散はおよそ $d_k$ に比例します。$\sqrt{d_k}$ で割れば分散は1程度に収まります。放っておくとソフトマックスの入力が極端な値になり、分布はほぼ one-hot に飽和して勾配が0に近づき、学習が進まなくなります。

:::
