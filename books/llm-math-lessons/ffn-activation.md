---
title: "FFNと活性化関数 ― 線形変換に「折り目」をつける"
---

## Transformer のもう一つの主役

Attention が「どのトークンを見るか」を決めるのに対し、**FFN（Feed-Forward Network）** は「見た情報を1トークンずつ処理する」部品です。1つのブロックあたりのパラメータは、FFN のほうが多くなります。

$$
\mathrm{FFN}(\mathbf{x}) = W_2\,\sigma(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
$$

shape を書くと（$d = d_{model}$、$d_{ff} = 4d$ が標準）、

$$
\underbrace{\mathbf{x}}_{d}
\xrightarrow{\ W_1 \in \mathbb{R}^{4d \times d}\ }
\underbrace{\cdot}_{4d}
\xrightarrow{\ \sigma\ }
\underbrace{\cdot}_{4d}
\xrightarrow{\ W_2 \in \mathbb{R}^{d \times 4d}\ }
\underbrace{\mathbf{y}}_{d}
$$

**一度だけ広げて、元の次元に戻す** という形が基本です。バッチ・系列分はまとめて $(B, n, d) \to (B, n, 4d) \to (B, n, d)$ と変換されます。

## なぜ非線形な活性化関数が要るのか

$W_1, W_2$ だけの合成は結局 $W_2 W_1 \mathbf{x}$、つまり **別の1つの線形変換** です。どれだけ層を重ねても表現できる関数は線形のままです。

非線形な関数 $\sigma$ を挟むことで、「閾値を超える」「特定の方向だけ通す」ような**折り目**が生まれ、複雑な対応関数を表現できます。

### 手計算で違いを確認する

$$
W_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ -1 & 1 \end{bmatrix},\quad
W_2 = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix},\quad
\mathbf{x} = \begin{bmatrix} 1 \\ -1 \end{bmatrix}
$$

$W_1\mathbf{x} = [1,\ -1,\ 0,\ -2]^\top$。ReLU（$\sigma(t) = \max(0, t)$）を通すと $[1,\ 0,\ 0,\ 0]^\top$、$W_2$ を掛けると

$$
\mathbf{y} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}
$$

一方、ReLU を外して $W_2 W_1 \mathbf{x}$ を直接計算すると $[0,\ -3]^\top$ になり、結果が大きく異なります。

## よく使われる活性化関数

### ReLU

$$
\mathrm{ReLU}(t) = \max(0, t)
$$

シンプルで計算が速い。ただし入力が負の領域で勾配が完全に0になり、ユニットが「死ぬ」ことがある。

### GELU

$$
\mathrm{GELU}(t) = t \cdot \Phi(t)
$$

$\Phi$ は標準正規分布の累積分布関数です。負の領域でも滑らかに減衰し、GPT 系で広く使われます。

- $\mathrm{GELU}(1) = 1 \times 0.8413 = 0.8413$
- $\mathrm{GELU}(-1) = -1 \times 0.1587 = -0.1587$

### SiLU（Swish）

$$
\mathrm{SiLU}(t) = t \cdot \sigma(t),\quad \sigma(t) = \frac{1}{1 + e^{-t}}
$$

GELU に似た滑らかな形状で、計算が軽い。

- $\mathrm{SiLU}(1) = 1 \times 0.7311 = 0.7311$
- $\mathrm{SiLU}(-1) = -1 \times 0.2689 = -0.2689$

### SwiGLU（現代の LLM で主流）

LLaMA 系などで使われる形です。ゲートを1本足します。

$$
\mathrm{FFN}(\mathbf{x}) = W_2\big(\mathrm{SiLU}(W_1\mathbf{x}) \odot W_3\mathbf{x}\big)
$$

$\odot$ は要素ごとの積（Hadamard 積）です。「何を通すか」を内容に応じて絞り込むゲートとして働き、性能向上が報告されています。その分 $W_3$ が増えるため、$d_{ff}$ を $8d/3$ 程度に減らしてパラメータ量を揃える実装が一般的です。

## 手計算をコードで検証する

```python
import torch
import torch.nn.functional as F

# 手計算した例: ReLU を挟んだ FFN
W1 = torch.tensor([[1.0, 0.0],
                   [0.0, 1.0],
                   [1.0, 1.0],
                   [-1.0, 1.0]])      # (4, 2)
W2 = torch.tensor([[1.0, 1.0, 1.0, 0.0],
                   [0.0, 1.0, 0.0, 1.0]])  # (2, 4)
x = torch.tensor([1.0, -1.0])         # (2,)

h = W1 @ x                            # (4,)
assert torch.allclose(h, torch.tensor([1.0, -1.0, 0.0, -2.0]))
y = W2 @ F.relu(h)
assert torch.allclose(y, torch.tensor([1.0, 0.0]))   # 手計算と一致

# ReLU を外すと別の線形変換になる（[0, -3]）
assert torch.allclose(W2 @ (W1 @ x), torch.tensor([0.0, -3.0]))

# 活性化関数の手計算値
t = torch.tensor([1.0, -1.0])
assert torch.allclose(F.gelu(t), torch.tensor([0.8413, -0.1587]), atol=1e-3)
assert torch.allclose(F.silu(t), torch.tensor([0.7311, -0.2689]), atol=1e-3)
```

## 実装での形状

```python
class FeedForward(torch.nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = torch.nn.Linear(d_model, d_ff)
        self.w2 = torch.nn.Linear(d_ff, d_model)

    def forward(self, x):          # x: (B, n, d_model)
        return self.w2(F.gelu(self.w1(x)))   # (B, n, d_ff) -> (B, n, d_model)


ffn = FeedForward(d_model=8, d_ff=32)
x = torch.randn(2, 5, 8)          # (B, n, d)
out = ffn(x)
assert out.shape == x.shape       # 元の shape に戻る
```

パラメータ数は $2 \times d \times d_{ff}$（バイアス除く）。$d_{ff} = 4d$ なら $8d^2$ で、Attention の $4d^2$ の倍あります。**ブロックのパラメータの約 2/3 は FFN** だと言ってよいでしょう。

## まとめ

- FFN は $d \to 4d \to d$ に一度広げて戻す線形＋非線形の変換
- 線形だけでは層を重ねても合成は線形のまま。$\sigma$ が「折り目」を作る
- GELU / SiLU が主流で、SwiGLU はゲート付きの発展形
- パラメータの大半は FFN にあり、$O(n^2)$ の Attention とは計算特性が違う

次章では、Attention そのものの数式を Q・K・V から分解して読みます。

## 演習

**問1（手計算）** $\mathrm{ReLU}([-2,\ 3,\ -0.5])$ と $\mathrm{SiLU}(0)$ を求めよ。

**問2（shape）** $d_{model} = 4096$、$d_{ff} = 16384$ の FFN で、入力 $(B, n, 4096)$ が通る shape の変化と、重み2つのパラメータ数（バイアス除く）を求めよ。

**問3（コード）** 本編の ReLU 付き FFN の例を実行し、手計算の答え $[1, 0]$ と $[0, -3]$ を `assert` で確かめよ。

**問4（思考）** ReLU をすべて恒等関数（$\sigma(t) = t$）に置き換えた場合、深さ $L$ 層のネットワーク全体が表す関数はどのようになるか説明せよ。

:::details 解答

**問1**

- $\mathrm{ReLU}([-2, 3, -0.5]) = [0,\ 3,\ 0]$
- $\mathrm{SiLU}(0) = 0 \cdot \sigma(0) = 0$

**問2**

- shape: $(B, n, 4096) \to (B, n, 16384) \to (B, n, 4096)$
- パラメータ数: $4096 \times 16384 + 16384 \times 4096 = 134{,}217{,}728$（約 1.34 億）

**問3**

```python
import torch
import torch.nn.functional as F

W1 = torch.tensor([[1.0, 0.0], [0.0, 1.0],
                   [1.0, 1.0], [-1.0, 1.0]])
W2 = torch.tensor([[1.0, 1.0, 1.0, 0.0],
                   [0.0, 1.0, 0.0, 1.0]])
x = torch.tensor([1.0, -1.0])

assert torch.allclose(W2 @ F.relu(W1 @ x), torch.tensor([1.0, 0.0]))
assert torch.allclose(W2 @ (W1 @ x), torch.tensor([0.0, -3.0]))
```

**問4**

$\sigma$ が恒等関数なら、$L$ 層の合成は $W_L \cdots W_2 W_1 \mathbf{x} + \mathbf{b}$、結局 **1つの線形変換** にまとめられます。層を深くしても表現力は増えず、線形回帰と本质上同じ関数しか作れません。

:::
