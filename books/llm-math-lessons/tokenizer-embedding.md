---
title: "トークナイザと埋め込み ― 離散記号をベクトルにする"
---

## 言葉は最初「数のID」になる

モデルは文字列をそのまま計算できません。まず文章を **トークン** に分割し、各トークンに整数の ID を割り当てます。

```text
"LLMは楽しい" → ["LL", "M", "は", "楽", "しい"] → [15496, 38, 210, 20805, 6611]
```

この変換を行うのが **トークナイザ** です。ID はそのまま計算に使えません（ID の大小は意味の大小と無関係）。ID をベクトルに変換するのが **埋め込み（embedding）** です。第2章で見た「行列による線形変換」が、モデルの最初の関門として登場します。

## BPE トークナイザの考え方

Byte Pair Encoding（BPE）は「頻出する文字の組み合わせを1つのトークンに合体させる」方式です。

1. 文章を文字（またはバイト）単位に分割する
2. 隣り合う組み合わせの出現回数を数え、最頻出の組を新しいトークンに統合する
3. 語彙数が目標に達するまで繰り返す

頻出語は1トークンに収まり、未知語や固有名詞は複数トークンの組み合わせで表現されます。

- 語彙数 $|V|$ は通常 32k〜256k 程度
- **同じ文章でもトークナイザが違えばトークン列が違う**（第15章のパープレキシティ比較で効いてきます）

## one-hot 表現とその限界

ID $i$ を one-hot ベクトル $\mathbf{e}_i \in \mathbb{R}^{|V|}$ で表すと、$i$ 番目だけが 1 で他は 0 です。

$$
\mathbf{e}_2 = (0,\; 0,\; 1,\; 0) \quad (|V| = 4 の例)
$$

この形は2つの問題を抱えています。

1. **次元が巨大**: $|V| = 50{,}000$ なら1トークンが5万次元
2. **内積が使えない**: 異なるトークンの one-hot は必ず直交し、意味の近さが0になってしまう（第4章の内積が機能しない）

そこで実際には、one-hot を行列で「圧縮」します。

## 埋め込み行列

語彙数 $|V|$・埋め込み次元 $d_{model}$ の **埋め込み行列** $E \in \mathbb{R}^{|V| \times d_{model}}$ を考えます。

$$
\mathbf{h} = E^\top \mathbf{e}_i \in \mathbb{R}^{d_{model}}
$$

one-hot を掛けると **$E$ の $i$ 行を取り出す** だけになります（one-hot は1の位置だけ残すからです）。実装ではこれが `E[i]` のインデックス参照として高速に実現されています。

### 具体例

$$
E = \begin{bmatrix}
0.1 & 0.2 \\
0.3 & -0.1 \\
0.5 & 0.7 \\
-0.2 & 0.4
\end{bmatrix}
\quad (|V| = 4,\ d_{model} = 2)
$$

トークン ID 2 の埋め込みは $\mathbf{h} = [0.5,\ 0.7]$ です。

### スケール感

GPT-2 small なら $|V| = 50{,}257$、$d_{model} = 768$ で、埋め込み行列だけでも

$$
50{,}257 \times 768 \approx 3{,}860万
$$

パラメータがあります。LLM のパラメータのうち、埋め込みは無視できない大きな割合を占めます。

## 出力層との重み共有（weight tying）

モデルの最後は、隠れ状態 $\mathbf{h} \in \mathbb{R}^{d_{model}}$ から各トークンのロジットを作る必要があります。

$$
\mathbf{z} = E\mathbf{h} \in \mathbb{R}^{|V|}
$$

ここで使う $E$ が **入力の埋め込み行列と同一** な構成がよく使われます（weight tying）。意味のある表現に近い単語ほど出力のロジットも高くなる、という整合性が得られ、パラメータも1つ分節約できます。

$$
\underbrace{E \in \mathbb{R}^{|V| \times d_{model}}}_{埋め込み}
\quad\xrightarrow{\ \mathbf{h}\ }\quad
\underbrace{E^\top \mathbf{h} \in \mathbb{R}^{|V|}}_{ロジット}
$$

## 数式をコードで検証する

```python
import numpy as np

V, d = 4, 2
E = np.array([[0.1, 0.2],
              [0.3, -0.1],
              [0.5, 0.7],
              [-0.2, 0.4]])          # (4, 2) = (|V|, d)

# one-hot を掛ける == 行を取り出す
e2 = np.array([0, 0, 1, 0])          # ID 2 の one-hot
h = e2 @ E
assert h.shape == (2,)
assert np.allclose(h, E[2])          # 手計算: [0.5, 0.7]

# 出力層: 隠れ状態からロジットへ
h = np.array([0.5, 0.7])
logits = E @ h                       # (4,2) @ (2,) -> (4,)
assert logits.shape == (V,)
print(logits)
```

```python
import torch
import torch.nn.functional as F

# バッチ・系列分の ID を一括で埋め込む
ids = torch.tensor([[2, 0], [3, 1]])          # (2, 2) = (B, n)
E = torch.randn(V, d)
emb = F.embedding(ids, E)                     # (2, 2, d)
assert emb.shape == (2, 2, d)
assert torch.allclose(emb[1, 0], E[3])        # ID 3 の行が取り出せる

# weight tying: logits = h @ E^T  -> (B, n, |V|)
logits = emb @ E.T
assert logits.shape == (2, 2, V)
```

shape を追うと、「埋め込みは $(B, n) \to (B, n, d_{model})$」「出力層は $(B, n, d_{model}) \to (B, n, |V|)$」という2つの変換で、本全体を貫く基本形が見えます。

## まとめ

- 文章はトークナイザで ID 列に、ID は埋め込みでベクトルになる
- 埋め込み行列 $E \in \mathbb{R}^{|V| \times d_{model}}$ は「one-hot を掛けると行を取り出す」行列
- 出力層は同じ $E$ を使ってロジット $\in \mathbb{R}^{|V|}$ を作る（weight tying）
- 「$(B, n) \to (B, n, d_{model}) \to (B, n, |V|)$」が forward の基本の shape フロー

次章では、この埋め込みベクトル同士の「近さ」を測る内積とコサイン類似度を見ていきます。

## 演習

**問1（手計算）** 上の例で $E$ と one-hot $\mathbf{e}_1 = [0, 1, 0, 0]$ の積を求めよ。

**問2（shape）** $E \in \mathbb{R}^{50257 \times 768}$、ID のテンソルが $(B, n) = (4, 128)$ のとき、埋め込み出力と、weight tying した出力層の logits の shape はそれぞれ？

**問3（コード）** 問1の答えを `assert` で確かめ、one-hot を掛ける操作が「行の取り出し」と一致することを確認せよ。

**問4（思考）** weight tying をしない場合に増えるパラメータ数を計算し、その利点を2つ挙げよ。

:::details 解答

**問1**

one-hot は1の位置の行だけを残すので、

$$
\mathbf{e}_1 E = [0.3,\ -0.1]
$$

**問2**

- 埋め込み出力: $(4, 128, 768)$
- logits: $(4, 128, 50257)$（$E^\top \in \mathbb{R}^{768 \times 50257}$ を掛けるため）

**問3**

```python
import numpy as np

E = np.array([[0.1, 0.2],
              [0.3, -0.1],
              [0.5, 0.7],
              [-0.2, 0.4]])
e1 = np.array([0, 1, 0, 0])
assert np.allclose(e1 @ E, [0.3, -0.1])
assert np.allclose(e1 @ E, E[1])   # 行の取り出しと一致
```

**問4**

- 追加分は $|V| \times d_{model} = 50{,}257 \times 768 \approx 3{,}860$ 万パラメータ
- 利点: (1) パラメータ数の節約、(2) 「意味的な表現の近さ」と「出力のしやすさ」が同じ行列で管理され、表現と出力が整合する

:::
