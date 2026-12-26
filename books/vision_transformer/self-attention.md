---
title: "Self-Attentionを画像で理解する"
---

# Self-Attentionを画像で理解する

## この章のゴール

- Self-Attentionがパッチ同士の関係を計算する仕組みを理解する
- Multi-Head Self-Attention（MHSA）の処理の流れを追える
- PyTorchでMHSAを実装し、shapeを確認できる

## 画像におけるSelf-Attentionの直感

ここまでで、画像は `(B, N+1, D)` のトークン列になりました（CLS + パッチトークン）。

Self-Attentionは、このトークン同士が **互いにどれくらい関係するか** を計算します。

たとえば犬の画像では、

- 「耳」のパッチが「顔」のパッチを参照する
- 「背景の芝生」パッチ同士が強く関係する
- `[CLS]` トークンが分類に役立つパッチを集める

といった関係が学習されることがあります。

CNNが局所的なフィルタで段階的に広げるのに対し、Self-Attentionは **最初から全トークン同士を見られる** のが特徴です。

## Self-Attentionの計算手順

### 処理フロー（1ヘッド分のイメージ）

![Self-Attentionの処理フロー](images/attention-flow.svg)

### 1. Q, K, Vを作る

入力トークン列 $X$（shape: `(B, N, D)`）から、線形変換で3つのベクトルを作ります。

- $Q = XW_Q$
- $K = XW_K$
- $V = XW_V$

実装では3つをまとめて1回の線形層で作ることが多いです。

```python
qkv = self.qkv(x)  # (B, N, 3D)
```

### 2. 類似度（Attentionスコア）を計算する

各Queryが、各Keyとどれくらい似ているかを内積で計算します。

$$
\mathrm{score} = QK^\top
$$

結果は `(B, N, N)` の行列になります。  
「N個のトークンが、N個のトークンそれぞれをどれくらい見るか」を表す表です。

### 3. スケーリングとsoftmax

内積の値は次元が大きいと大きくなりすぎることがあるため、$\sqrt{d_k}$ で割ってスケールを整えます。

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

`softmax` によって、各トークンの参照先の重みが合計1になります。

### 4. Valueの重み付き和を取る

Attention重みを使ってValueを混ぜ合わせると、関係性を反映した新しいトークン表現が得られます。

## Multi-Head Attention

1つのAttentionだけだと1種類の関係しか見られません。そこで、Attentionを複数の **ヘッド** に分けます。

- 埋め込み次元 $D$ を `num_heads` 個に分割
- 各ヘッドは `head_dim = D / num_heads` 次元でAttentionを計算
- 最後に結合して元の $D$ 次元に戻す

### shapeの流れ

`B=1, N=197, D=768, heads=12, head_dim=64` の例です。

```text
入力:            (B, N, D)            = (1, 197, 768)
QKV線形変換:     (B, N, 3D)           = (1, 197, 2304)
分割・並べ替え:  (3, B, h, N, d_head) = (3, 1, 12, 197, 64)
Attention後:     (B, h, N, d_head)    = (1, 12, 197, 64)
結合:            (B, N, D)            = (1, 197, 768)
出力射影:        (B, N, D)            = (1, 197, 768)
```

## 実装

本書の実装は `code/ch06_self_attention.py` です。

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)

        out = attn @ v                                  # (B, heads, N, head_dim)
        out = out.transpose(1, 2).reshape(b, n, d)      # (B, N, D)
        out = self.proj(out)
        return out
```

### コードの読みどころ

- `qkv` を1本のLinearで作るのは実装を簡潔にするため
- `transpose(-2, -1)` は $K^\top$ に対応
- 最後に `proj` を通して、ヘッドを混ぜた出力にする

## 動作確認

```bash
python code/ch06_self_attention.py
```

期待する出力例:

```text
input: torch.Size([1, 197, 768])
output: torch.Size([1, 197, 768])
```

入力と出力のshapeが同じなのは重要です。これにより、Encoderブロックを何段も積み重ねやすくなります。

## よくあるつまずき

- **`embed_dim` が `num_heads` で割り切れない**
- **transpose/reshapeの順番ミス**（ヘッド次元が崩れる）
- **スケーリングを忘れる**（学習が不安定になりやすい）

## まとめ

- Self-Attentionは、各トークンが他のトークンをどれだけ参照するかを計算する
- Multi-Headにすることで、複数の関係パターンを同時に捉えられる
- ViTではこの仕組みで画像パッチ同士の関係を学習する

次章では、MHSAを含むTransformer Encoderブロック（LayerNorm/MLP/残差接続）を組み立てます。
