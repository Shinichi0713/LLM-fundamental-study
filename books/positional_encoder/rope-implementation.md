---
title: "第8章 RoPEをPythonで実装する"
---

## この章で学ぶこと

- RoPEの実装手順を順番に理解する
- cos/sinテーブルと `rotate_half` の役割を説明できる
- Q/KにRoPEを適用し、Attentionに組み込める
- ノルム保存と相対位置の性質をコードで確認できる

前章でRoPEの数学を学びました。この章では、実際にPyTorchで実装します。実装は次の4ステップです。

1. 位置ごとの cos/sin テーブルを作る
2. ベクトルを2つの半分に分けて回転させる `rotate_half` を用意する
3. QueryとKeyに回転を適用する
4. Attentionのスコア計算に組み込む

## 1. cos/sinテーブルを作る

位置 $m$ と周波数 $\theta_i$ から、回転に使う $\cos(m\theta_i)$ と $\sin(m\theta_i)$ を事前に計算しておきます。

```python
import math
import torch

def build_rope_cache(seq_len, dim, base=10000.0, device=None):
    # 周波数: 1 / 10000^(2i/dim)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, device=device).float() / dim)
    )
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)  # (seq_len, dim/2)

    # 前半と後半に同じ周波数を並べる
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
    return emb.cos(), emb.sin()

cos, sin = build_rope_cache(seq_len=16, dim=64)
print("cos shape:", cos.shape)
print("sin shape:", sin.shape)
```

`cos` と `sin` の形状はどちらも `(seq_len, dim)` です。位置ごとに、各次元を回転させる角度の cos/sin が入っています。

> **実装の流儀**: RoPEには「隣り合う次元をペアにする」流儀と「前半と後半をペアにする」流儀があります。本実装では、後半の `rotate_half` と整合するように、前半と後半をペアにする方式（GPT-NeoXなどで使われる形）を採用します。

## 2. rotate_half を実装する

ベクトルを前半と後半に分け、回転に必要な形に並べ替える関数です。

```python
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)
```

例えば $d=4$ で $\mathbf{x} = [x_1, x_2, x_3, x_4]$ のとき、`rotate_half(x)` は $[-x_3, -x_4, x_1, x_2]$ になります。

これを使って、ペア $(x_1, x_3)$ と $(x_2, x_4)$ を回転させます。

## 3. QとKにRoPEを適用する

`apply_rope` は、QueryとKeyのテンソルに対して回転を適用します。

```python
def apply_rope(q, k, cos, sin):
    # q, k: (batch, heads, seq_len, head_dim)
    # cos, sin: (seq_len, head_dim)
    cos = cos.to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin.to(q.dtype).unsqueeze(0).unsqueeze(0)

    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot
```

計算の意味を確認します。前半の次元では、

$$
x_1' = x_1 \cos(m\theta) - x_2 \sin(m\theta)
$$

後半の次元では、

$$
x_2' = x_2 \cos(m\theta) + x_1 \sin(m\theta)
$$

となり、これは2次元ベクトル $(x_1, x_2)$ を角度 $m\theta$ だけ回転させたものです。

## 4. Attentionに組み込む

Query・Key・Valueを線形変換で作り、Q/KにだけRoPEを適用します。

```python
import torch.nn as nn

class RoPESelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len=2048, base=10000.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_modelはnum_headsで割り切れる必要があります"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        cos, sin = build_rope_cache(max_len, self.head_dim, base)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, x, causal=True):
        # x: (batch, seq_len, d_model)
        B, T, D = x.shape

        # 線形変換してヘッドに分割
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # RoPEはQとKにだけ適用する
        q, k = apply_rope(q, k, self.cos_cached[:T], self.sin_cached[:T])

        # スケーリング付き内積
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        if causal:
            mask = torch.triu(
                torch.ones(T, T, device=x.device), diagonal=1
            ).bool()
            scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out = attn @ v

        # ヘッドを結合
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), attn

torch.manual_seed(0)
model = RoPESelfAttention(d_model=32, num_heads=4, max_len=64)
x = torch.randn(2, 8, 32)
out, attn = model(x)

print("出力 shape:", out.shape)  # (2, 8, 32)
print("Attention shape:", attn.shape)  # (2, 4, 8, 8)
print("重みの合計:", attn.sum(dim=-1)[0, 0])  # すべて1
```

## 5. 性質を確認する

### ノルムが保存されること

```python
q = torch.randn(1, 1, 1, 64)
cos, sin = build_rope_cache(10, 64)
q_rot, _ = apply_rope(q, q, cos[:1], sin[:1])

print("元のノルム:", q.norm().item())
print("回転後のノルム:", q_rot.norm().item())
print("一致する？:", torch.allclose(q.norm(), q_rot.norm(), atol=1e-5))
```

### 内積が位置差だけで決まること

```python
def dot_at(q, k, m, n):
    max_pos = max(m, n)
    cos, sin = build_rope_cache(max_pos + 1, q.shape[-1])
    qm, _ = apply_rope(q, q, cos[m : m + 1], sin[m : m + 1])
    _, kn = apply_rope(k, k, cos[n : n + 1], sin[n : n + 1])
    return torch.dot(qm.flatten(), kn.flatten()).item()

q = torch.randn(1, 1, 1, 64)
k = torch.randn(1, 1, 1, 64)

print("差が3の組:")
print(dot_at(q, k, 2, 5), dot_at(q, k, 10, 13), dot_at(q, k, 30, 33))
```

同じ差であれば、ほぼ同じ内積になることが確認できます。

## 6. 実装のポイント

### 形状を意識する

RoPEを適用するときのテンソル形状は、次の通りです。

```text
q, k: (batch, heads, seq_len, head_dim)
cos, sin: (seq_len, head_dim)
```

`cos` と `sin` は `(1, 1, seq_len, head_dim)` にブロードキャストします。

### Q/Kにだけ適用する

ValueにRoPEを適用すると、内容ベクトルまで回転してしまいます。スコア計算にだけ位置を反映させたいので、Q/Kに限定します。

### baseとmax_len

- `base=10000` が標準的
- 長文脈では `base` を大きくする（NTK-awareなど）
- `max_len` を超える系列を扱うときは、キャッシュを作り直す

### dtypeとdevice

`cos`/`sin` をモデルと同じ dtype・device に合わせます。`register_buffer` を使えば、モデルと一緒に移動できます。

## 7. 演習

1. `base` を 10000 から 500000 に変えて、内積の変化を比較しましょう。
2. `apply_rope` を通してもノルムが変わらないことを、ランダムなテンソルで確認しましょう。
3. `num_heads` を変えて、Attentionの重みの形状を確認しましょう。
4. `causal=False` にしたとき、未来のトークンも参照できることを確かめましょう。

## 8. まとめ

- RoPEは「cos/sinテーブル作成 → rotate_half → Q/Kへ適用」の3ステップ
- `rotate_half` は前半と後半を入れ替えて回転用の形を作る
- Q/Kにだけ適用し、Valueには適用しない
- ノルムを保存し、内積に相対位置を反映できる
- 形状・dtype・device・max_lenの管理が実装のポイント

次章では、RoPEを学習時より長い系列に拡張する **Position Interpolation / NTK-aware / YaRN** を扱います。

> 本章のコードは `code/ch08_rope_implementation.py` にまとめています。
