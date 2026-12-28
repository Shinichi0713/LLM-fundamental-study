---
title: "ベクトルと行列 ― 埋め込みと線形変換の土台"
---

## なぜベクトルが必要なのか

コンピュータは「猫」や「犬」という言葉をそのまま計算できません。  
そこで LLM は、トークン（単語や部分文字列）を **数の並び** で表します。この数の並びがベクトルです。

たとえば 4 次元の埋め込み（embedding）は次のように書けます。

$$
\mathbf{x} = \begin{bmatrix}
0.12 \\
-0.53 \\
0.88 \\
0.04
\end{bmatrix}
$$

このように意味を数値空間上の点として表すことで、「近い意味」「遠い意味」を計算できるようになります。

## ベクトルの基本

$d$ 次元ベクトルは $d$ 個の実数の集まりです。

$$
\mathbf{x} = (x_1, x_2, \ldots, x_d)
$$

LLM では、埋め込み次元 $d$ は数百〜数千になることがあります（例: 768, 4096）。

### よく使う操作

**和**（同じ次元どうし）

$$
\mathbf{x} + \mathbf{y} = (x_1 + y_1,\; x_2 + y_2,\; \ldots,\; x_d + y_d)
$$

**スカラー倍**

$$
a\mathbf{x} = (a x_1,\; a x_2,\; \ldots,\; a x_d)
$$

**ノルム（長さ）**

$$
\|\mathbf{x}\| = \sqrt{x_1^2 + x_2^2 + \cdots + x_d^2}
$$

ノルムは「ベクトルの大きさ」を表します。正規化（後の章で扱います）では、この長さを揃える操作が重要になります。

## 行列は「変換」を表す

行列は、ベクトルを別のベクトルに変換する装置だと考えると分かりやすいです。

$$
\mathbf{y} = W\mathbf{x}
$$

$W \in \mathbb{R}^{m \times d}$、$\mathbf{x} \in \mathbb{R}^{d}$ とすると、結果は $\mathbf{y} \in \mathbb{R}^{m}$ になります。

$$
\underbrace{W}_{m \times d}\;
\underbrace{\mathbf{x}}_{d \times 1}
=
\underbrace{\mathbf{y}}_{m \times 1}
$$

shape の対応は「**左の行列の列数 = 右の行列の行数**」で決まります。また $\mathbf{y}$ の各成分は、$W$ の各行と $\mathbf{x}$ の内積になっています（内積は第4章で扱います）。

### 具体例

$$
W = \begin{bmatrix}
1 & 2 \\
0 & -1 \\
3 & 1
\end{bmatrix},\quad
\mathbf{x} = \begin{bmatrix}
2 \\
1
\end{bmatrix}
$$

$$
\mathbf{y} = W\mathbf{x} = \begin{bmatrix}
1\cdot2 + 2\cdot1 \\
0\cdot2 + (-1)\cdot1 \\
3\cdot2 + 1\cdot1
\end{bmatrix}
=
\begin{bmatrix}
4 \\
-1 \\
7
\end{bmatrix}
$$

2 次元が 3 次元に変換されました。行列は「次元を変える」「向きを回す」「重要な方向を強調する」といった働きをします。

## LLM の中での線形変換

Transformer では、同じ入力ベクトル $\mathbf{x}$ から複数の表現を作ります。

$$
\mathbf{q} = W_Q \mathbf{x},\quad
\mathbf{k} = W_K \mathbf{x},\quad
\mathbf{v} = W_V \mathbf{x}
$$

これは第9章で扱う Attention の Q, K, V です。  
ポイントは、**同じ入力から、目的の違う表現を行列で作り分ける** ところにあります。

## バッチと行列積

実際の実装では、1 トークンずつではなく複数トークンをまとめて処理します。  
$n$ 個のトークンを並べた行列を $X \in \mathbb{R}^{n \times d}$ とすると、

$$
Y = XW^\top
$$

のように一度の行列積でまとめて変換できます（実装では転置の置き方はライブラリの定義に依存します）。

この「まとめて計算できる」性質が、GPU による高速な並列計算と相性抜群です。

## 形（shape）を意識する

LLM のコードを読むときは、数式以上に **shape** が手がかりになります。

| 記号 | 意味 | 例 |
| --- | --- | --- |
| $B$ | バッチサイズ | 32 |
| $n$ | トークン数 | 128 |
| $d_{model}$ | 埋め込み次元 | 768 |
| $d_k$ | Attention の1ヘッド次元 | 64 |

たとえば入力テンソルは $(B, n, d_{model})$ の形を持ちます。  
計算でエラーが出たとき、多くは「意味」ではなく「形の不一致」が原因です。

## 手計算をコードで検証する

```python
import numpy as np

# 具体例の手計算結果: y = Wx = [4, -1, 7]
W = np.array([[1, 2],
              [0, -1],
              [3, 1]])          # (3, 2)
x = np.array([2, 1])            # (2,)

y = W @ x
assert y.shape == (3,)                    # (3,2) @ (2,) -> (3,)
assert np.array_equal(y, [4, -1, 7])     # 手計算と一致

# バッチ版: トークン2個をまとめて変換
X = np.array([[2, 1],
              [0, 3]])          # (2, 2) = (n, d)
Y = X @ W.T                    # (2,2) @ (2,3) -> (2, 3)
assert Y.shape == (2, 3)
assert np.array_equal(Y[0], y)  # 1行目は手計算と同一
print(Y)
# [[ 4 -1  7]
#  [ 6 -3  3]]
```

数式の shape とコードの shape を毎回突き合わせる習慣は、「式は合っているのに実装が動かない」という状況を防ぐ最短ルートです。

## まとめ

- トークンの意味はベクトルとして表現される
- 行列はベクトルを別の表現へ変換する線形変換
- LLM の重要部品（Q/K/V、FFN、出力層）は線形変換の組み合わせでできている

次章では、このベクトルを「数のID」から作る仕組みであるトークナイザと埋め込みを見ていきます。

## 演習

「手計算 → コードで検証」の順で解いてみましょう。

**問1（手計算）** 次の行列とベクトルの積を求めよ。

$$
W = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix},\quad
\mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
$$

**問2（shape）** $X \in \mathbb{R}^{32 \times 768}$ に $W \in \mathbb{R}^{3072 \times 768}$ を掛けるとします（LLM の FFN 第1層）。$Y = XW^\top$ の shape は？また $Y$ の要素数と、float32（1要素4バイト）で必要なメモリは？

**問3（コード）** 問1の答えを `assert` で確かめる Python コードを書き、実行せよ。

:::details 解答

**問1**

$$
W\mathbf{x} =
\begin{bmatrix} 2\cdot1 + (-1)\cdot2 \\ 0\cdot1 + 3\cdot2 \end{bmatrix}
= \begin{bmatrix} 0 \\ 6 \end{bmatrix}
$$

**問2**

$Y \in \mathbb{R}^{32 \times 3072}$。要素数は $32 \times 3072 = 98{,}304$、float32 なら $98{,}304 \times 4 = 393{,}216$ バイト（約 0.38 MB）です。

**問3**

```python
import numpy as np

W = np.array([[2, -1],
              [0, 3]])
x = np.array([1, 2])
assert np.array_equal(W @ x, [0, 6])
print(W @ x)   # [0 6]
```

:::
