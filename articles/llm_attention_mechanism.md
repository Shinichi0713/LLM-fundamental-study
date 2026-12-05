---
title: "LLMのAttention機構をやさしく理解する：仕組みと実装"
emoji: "🔍"
type: "tech" # tech: 技術記事 / idea: アイデア記事
topics: ["llm", "transformer", "attention", "pytorch", "deep-learning"]
published: true
---

ChatGPTのようなLLM（大規模言語モデル）の中核にあるのが **Attention（注意機構）** です。  
「Attentionは文脈を読む仕組み」と言われますが、実際には何を計算しているのでしょうか。

この記事では、次の2点を目標に解説します。

- **仕組み**: Attentionが何をしているのかを数式と直感の両方で理解する
- **実装法**: PyTorchで最小構成のAttention / Multi-Head Attentionを実装する

## 1. Attentionは何を解決するのか

文章中のある単語の意味は、周囲の単語に依存します。

> 例: 「彼は**銀行**に行ってお金を下ろした」  
> 例: 「川の**銀行**（bank）に座った」

同じ「銀行」でも、文脈によって意味が変わります。  
RNNのような逐次モデルでも文脈は扱えますが、離れた単語同士の関係を扱うのが苦手で、長い系列では情報が薄れやすい問題がありました。

Attentionはこの問題に対して、**各トークンが他のトークンを直接参照し、重要度に応じて情報を集める** という方法を取ります。

直感的には次のようなイメージです。

- いま注目している単語（Query）が
- 文中の各単語（Key）と「どれくらい関係があるか」を計算し
- 関係が強い単語（Value）の情報を多めに取り込む

## 2. 全体像：Q, K, V

Attentionの入力は、トークン列をベクトル化した行列 $X \in \mathbb{R}^{n \times d_{model}}$ です。  
$n$ はトークン数、$d_{model}$ は埋め込み次元です。

ここから3種類のベクトルを線形変換で作ります。

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
$$

- $W_Q, W_K, W_V \in \mathbb{R}^{d_{model} \times d_k}$（$V$ は $d_v$ の場合もある）
- $Q$（Query）: 何を探したいか
- $K$（Key）: 何を持っているか（検索用の見出し）
- $V$（Value）: 実際に渡す中身

検索エンジンにたとえると、

- Query = 検索クエリ
- Key = 文書のインデックス
- Value = 文書の本文

に近い関係です。

## 3. Scaled Dot-Product Attention

Attentionの最も基本的な計算は **Scaled Dot-Product Attention** です。

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

一見すると難しそうですが、手順は4ステップです。

### ステップ1: 類似度スコアを計算する

$$
S = QK^\top
$$

$QK^\top$ の各要素は「あるQueryトークン」と「あるKeyトークン」の内積です。  
内積が大きいほど、2つのベクトルの向きが近く、関連が強いとみなせます。

$S$ の形は $(n, n)$ になり、「トークン i がトークン j をどれだけ見るか」の表になります。

### ステップ2: スケーリングする

$$
S_{scaled} = \frac{QK^\top}{\sqrt{d_k}}
$$

なぜ $\sqrt{d_k}$ で割るのでしょうか。

$d_k$ が大きいと内積の分散も大きくなり、スコアの絶対値が大きくなりがちです。  
するとsoftmaxの出力が極端（ほぼone-hot）になり、勾配が小さくなって学習が不安定になります。  
$\sqrt{d_k}$ で割ることでスコアのスケールを整えます。

### ステップ3: softmaxで重みにする

$$
A = \mathrm{softmax}(S_{scaled})
$$

各行が確率分布（合計1、各要素0以上）になります。  
これが「どのトークンをどれくらい参照するか」という **Attention重み** です。

### ステップ4: Valueの重み付き和を取る

$$
O = A V
$$

重み $A$ を使って $V$ を混ぜ合わせます。  
結果として、各トークンは文脈情報を取り込んだ新しい表現になります。

### ミニ例（直感）

3トークンの文で、2番目のトークンが自分自身と1番目を強く参照したとします。

- 重み: `[0.45, 0.50, 0.05]`
- 出力: `0.45*V1 + 0.50*V2 + 0.05*V3`

これが「文脈を混ぜる」というAttentionの正体です。

## 4. LLMで重要なCausal Mask（因果マスク）

GPT系のLLMは「次のトークンを予測する」モデルです。  
そのため、位置 $t$ のトークンが **未来のトークン ($t+1$ 以降)** を見てはいけません。

これを実現するのが **Causal Mask** です。

$$
\mathrm{mask}_{i,j} =
\begin{cases}
0 & (j \le i) \\
-\infty & (j > i)
\end{cases}
$$

スコアにこのマスクを足してからsoftmaxを取ります。

$$
A = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)
$$

$-\infty$ はsoftmax後に0になるため、未来トークンへのAttentionが遮断されます。

イメージ（4トークン）:

```text
参照先 →   t1   t2   t3   t4
t1        OK   NG   NG   NG
t2        OK   OK   NG   NG
t3        OK   OK   OK   NG
t4        OK   OK   OK   OK
```

この「見てよい範囲を制限したSelf-Attention」を、特に **Masked Self-Attention** と呼びます。

## 5. Multi-Head Attention

1つのAttentionだけだと、1種類の関係性しか捉えにくいことがあります。  
そこで、Attentionを複数並列に実行するのが **Multi-Head Attention** です。

$$
\mathrm{head}_i = \mathrm{Attention}(QW_Q^{(i)}, KW_K^{(i)}, VW_V^{(i)})
$$

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, ..., \mathrm{head}_h)W_O
$$

- $h$: ヘッド数
- 各ヘッドは次元 $d_k = d_{model} / h$ を担当
- 最後に連結して $W_O$ で射影する

利点は、複数の「見方」を同時に学習できることです。

- あるヘッドは構文的な依存関係を見る
- 別のヘッドは近接語を見る
- 別のヘッドは同じエンティティの参照を見る

といった役割分担が学習されることがあります。

## 6. PyTorchで最小実装する

ここからは、実際に動く最小実装を示します。  
ポイントを分かりやすくするため、まずは単一ヘッドのAttentionから書きます。

### 6.1 Scaled Dot-Product Attention（単一ヘッド）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        """
        q, k, v: (batch, seq_len, d_k)
        mask:    (batch, 1, seq_len, seq_len) または broadcast可能な形
                 True/1 を「マスクする位置」として扱う例
        """
        d_k = q.size(-1)

        # (batch, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            # mask=True の位置を -inf にして softmax 後に 0 にする
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (batch, seq_len, d_k)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights
```

### 6.2 Causal Maskを作る

```python
def make_causal_mask(seq_len: int, device=None):
    """
    上三角（未来位置）を True にするマスクを返す。
    shape: (1, 1, seq_len, seq_len)
    """
    # diagonal=1 で「未来側」が True
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)
```

### 6.3 Multi-Head Attention（自作版）

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q, K, V をまとめて射影（実装を簡潔にするため）
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x):
        """
        (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        """
        b, t, _ = x.size()
        x = x.view(b, t, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def _combine_heads(self, x):
        """
        (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        """
        b, h, t, d_k = x.size()
        x = x.transpose(1, 2).contiguous().view(b, t, h * d_k)
        return x

    def forward(self, x, mask=None):
        """
        x: (batch, seq_len, d_model)
        mask: (batch, 1, seq_len, seq_len) など
        """
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        # mask はヘッド次元にbroadcastされる
        context, attn_weights = self.attn(q, k, v, mask=mask)

        context = self._combine_heads(context)
        out = self.w_o(context)
        return out, attn_weights
```

### 6.4 動作確認（ダミー入力）

```python
torch.manual_seed(0)

batch_size = 2
seq_len = 5
d_model = 16
num_heads = 4

x = torch.randn(batch_size, seq_len, d_model)
causal_mask = make_causal_mask(seq_len)

mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0)
out, attn = mha(x, mask=causal_mask)

print("input:", x.shape)        # (2, 5, 16)
print("output:", out.shape)      # (2, 5, 16)
print("attn:", attn.shape)       # (2, 4, 5, 5) = (batch, heads, query_pos, key_pos)

# 因果マスクが効いているか確認（未来側の重みがほぼ0）
print("future weights (should be ~0):")
print(attn[0, 0, 2, 3:].detach())  # 位置2が位置3以降を見る重み
```

この例では `attn` の最後の2次元が「どのトークンがどのトークンを見たか」を表します。  
`causal_mask` を入れることで、未来方向の重みが0になることを確認できます。

## 7. 実装時に押さえるポイント

### 7.1 なぜSelf-Attentionなのか
LLMのDecoderでは、Q/K/Vを同じ入力系列 $X$ から作ることが多く、これを **Self-Attention** と呼びます。  
「自分自身の系列の中で、どこを参照すべきか」を学習します。

### 7.2 計算量
Self-Attentionはトークン数 $n$ に対してスコア行列が $n \times n$ になるため、計算量・メモリはおおむね $O(n^2)$ です。  
そのため、長文コンテキストではコストが大きくなります。

実務では次のような工夫が使われます。

- **KVキャッシュ**: 生成時に過去トークンのK,Vを再利用して高速化
- **FlashAttention**: メモリアクセスを最適化して高速・省メモリ化
- **Sparse/Linear Attention**: 長系列向けに計算量を削減する近似手法

### 7.3 位置情報は別途必要
Attention自体は集合演算に近く、単体ではトークンの順序を知りません。  
そのためTransformerでは位置情報を与える必要があります。

- **絶対位置埋め込み**（初期Transformer）
- **RoPE（Rotary Positional Embedding）**（最近のLLMで広く利用）

RoPEはQ/Kに回転変換を入れて相対位置関係を表現しやすくする手法です。LLM実装では頻出なので、Attentionの次に学ぶと理解がつながります。

## 8. まとめ

Attention機構の本質はシンプルで、次の1行に集約できます。

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

- **Q,K,V** で「探す側・見出し・中身」を分離する
- **内積** で関連度を測る
- **softmax** で参照比率に変換する
- **重み付き和** で文脈を取り込む
- LLMでは **Causal Mask** により未来情報を遮断する
- **Multi-Head** により複数の関係性を並列に学習する

実装も、行列演算の流れを押さえればそれほど複雑ではありません。  
まずは本記事の最小実装を動かし、`attn_weights` を可視化して「どのトークンがどこを見ているか」を観察すると、理解が一気に深まります。

## 参考（学習の次ステップ）

- Transformer原論文: *Attention Is All You Need* (Vaswani et al., 2017)
- PyTorch公式実装: `torch.nn.MultiheadAttention`, `torch.nn.functional.scaled_dot_product_attention`
- 次に学ぶと良いテーマ: RoPE、KVキャッシュ、FlashAttention、Transformerブロック（LayerNorm/FFN/Residual）
