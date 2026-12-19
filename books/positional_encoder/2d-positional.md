---
title: "第11章 2D位置エンコーディング ── 画像への応用"
---

## この章で学ぶこと

- 画像では位置が2次元になる理由を説明できる
- 2D Sinusoidal の作り方を理解する
- 2D RoPE（Axial RoPE）の仕組みと相対性を理解する
- Vision Transformer（ViT）での位置の扱いと解像度変更の課題を知る
- Pythonで2D位置表現を作り、性質を確認できる

ここまでは、テキストのように一列に並んだトークンを扱ってきました。しかし画像は縦と横の2方向を持っています。この章では、画像や動画など**2次元・多次元のデータ**に位置エンコーディングを拡張する方法を学びます。

## 1. 画像は2次元の格子

テキストは「1番目、2番目、…」という1次元の並びです。一方、画像は縦 $H$ ピクセル、横 $W$ ピクセルの**格子**です。

Vision Transformer（ViT）では、画像を $P \times P$ の**パッチ**に分割し、各パッチを1つのトークンとして扱います。

```text
画像 (H × W)
  └─ P×P のパッチに分割
       └─ パッチ数 = (H/P) × (W/P) 個のトークン
```

例えば $224 \times 224$ の画像を $16 \times 16$ のパッチに分けると、$14 \times 14 = 196$ 個のトークンになります。

各パッチの位置は、1つの番号ではなく **（行, 列）** の2つの座標で表されます。

| 用語 | 意味 |
| --- | --- |
| パッチ | 画像を小さく分割した正方形の領域 |
| 格子（グリッド） | パッチが並んだ2次元の網目 |
| 行（row） | 縦方向の位置 |
| 列（column） | 横方向の位置 |

## 2. 1次元の通し番号では何が困るのか

パッチに左上から順に $0, 1, 2, \dots$ と通し番号を振る方法もあります。これは**flatten（平坦化）**と呼ばれます。

しかし通し番号には弱点があります。

- 行の端と次の行の先頭が、番号上では隣同士になる
- 「上下に隣接している」と「左右に隣接している」を区別しにくい
- 画像を回転・反転したときの関係が分かりにくい

例えば $4 \times 4$ の格子で、通し番号3（1行目の右端）と番号4（2行目の左端）は、番号では隣ですが、画像上では遠く離れています。

2D位置エンコーディングでは、行と列を別々に扱うことで、この問題を避けます。

## 3. 2D Sinusoidal

最も素直な拡張は、**次元を前半と後半に分け、それぞれに行と列のSinusoidalを入れる**方法です。

埋め込み次元を $d$ とし、$d$ は4の倍数とします。行 $r$、列 $c$ のパッチの位置エンコーディングは、次のように定義します。

$$
\mathrm{PE}_{2D}(r, c)
=
\left[
\mathrm{PE}_{1D}(r;\, d/2),\;
\mathrm{PE}_{1D}(c;\, d/2)
\right]
$$

ここで $\mathrm{PE}_{1D}(x; d/2)$ は、第3章で作った1次元Sinusoidalを、位置 $x$ に対して計算したものです。

- 前半 $d/2$ 次元: 行 $r$ をエンコード
- 後半 $d/2$ 次元: 列 $c$ をエンコード

行と列で独立に位置を作るため、実装は1次元の関数を2回呼ぶだけです。

### 2D Sinusoidalの性質

- 学習パラメータが不要
- 任意の解像度で計算できる
- 行と列の構造を保てる
- ただし、行と列の**相互作用**は明示的には入らない（モデルが学習する）

## 4. 2D RoPE（Axial RoPE）

RoPEを2次元に拡張する方法も考えられます。代表的なのは **Axial RoPE（軸方向RoPE）** です。

ヘッド次元を前半と後半に分け、前半は行方向、後半は列方向の回転に使います。

$$
\mathbf{q}_{(r,c)}
=
R_{\text{row}}(r)\,R_{\text{col}}(c)\,\mathbf{q}
$$

- 前半の次元: 行 $r$ に応じて回転
- 後半の次元: 列 $c$ に応じて回転

2つのパッチ $(r_1, c_1)$ と $(r_2, c_2)$ の内積を取ると、行方向と列方向の**位置差**だけが残ります。

$$
\mathbf{q}_{(r_1,c_1)} \cdot \mathbf{k}_{(r_2,c_2)}
=
f(\Delta r,\, \Delta c),
\quad
\Delta r = r_2 - r_1,\;
\Delta c = c_2 - c_1
$$

つまり「何行離れているか」「何列離れているか」だけでスコアが決まります。これは2D版の相対位置性です。

> **実装の流れ**: 行と列で分割する場所は実装ごとに異なります。「前半＝行、後半＝列」は分かりやすい一例です。実モデルでは次元を交互に割り当てることもあります。

### どこで使われているか

- 画像生成モデル（DiT系など）で、パッチの2D構造を扱う
- Vision-Language Model（VLM）で、画像トークンの位置を表現する
- 動画では（時間, 行, 列）の3Dに拡張する

## 5. ViTでの位置の扱い

原論文のViTは、パッチの通し番号に対する**学習型の1D絶対位置埋め込み**を使っています。シンプルですが、解像度を変えると位置埋め込みの数が合わなくなります。

実務では、次のような選択肢があります。

| 方法 | 解像度変更 | 特徴 |
| --- | --- | --- |
| 学習型1D絶対位置 | 補間が必要 | 原論文のViT。実装が簡単 |
| 学習型2D絶対位置 | 補間が必要 | 行・列を分けて学習 |
| 2D Sinusoidal | そのまま計算可能 | パラメータ不要 |
| 2D RoPE | そのまま計算可能 | 相対性を保てる |

### 解像度変更と補間

学習時が $14 \times 14$ で、推論時が $16 \times 16$ になったとします。学習型の位置埋め込みは $14 \times 14$ 個しかないため、そのままでは足りません。

このとき、位置埋め込みを画像のように扱い、**双一次補間（bilinear interpolation）**などで引き伸ばす手法がよく使われます。PyTorchでは `F.interpolate` で簡単に試せます。

## 6. Pythonで試す

### 2D Sinusoidalを作る

```python
import math
import torch

def sinusoidal_pe_1d(coords, dim, base=10000.0):
    """coords: (N,) の座標 -> (N, dim) のSinusoidal"""
    pe = torch.zeros(len(coords), dim)
    i = torch.arange(0, dim, 2, dtype=torch.float)
    div = torch.exp(-math.log(base) * i / dim)
    angles = coords.float().unsqueeze(1) * div.unsqueeze(0)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe

def sinusoidal_pe_2d(h, w, dim, base=10000.0):
    assert dim % 4 == 0, "dimは4の倍数にしてください"
    rows = torch.arange(h).repeat_interleave(w)  # (h*w,)
    cols = torch.arange(w).repeat(h)             # (h*w,)
    row_pe = sinusoidal_pe_1d(rows, dim // 2, base)
    col_pe = sinusoidal_pe_1d(cols, dim // 2, base)
    return torch.cat([row_pe, col_pe], dim=-1)

pe = sinusoidal_pe_2d(h=8, w=8, dim=32)
print("shape:", pe.shape)  # (64, 32)
print("パッチ(0,0) 行成分:", pe[0][:4])
print("パッチ(0,1) 行成分:", pe[1][:4])    # 行は同じなので同じ値
print("パッチ(0,1) 列成分:", pe[1][16:20])  # 列が違うので値が変わる
```

`pe` の形状は `(h*w, dim)` です。パッチの並びは「行優先（row-major）」で、左上から右へ、行が終わったら次の行へ進みます。

前半の行成分は同じ行なら共通で、後半の列成分が列に応じて変化します。これが2D Sinusoidalの基本的な構造です。

### 行と列の成分を可視化する

```python
import matplotlib.pyplot as plt

grid = pe.view(8, 8, 32)
row_component = grid[:, :, 0].tolist()   # 行方向の成分
col_component = grid[:, :, 16].tolist()  # 列方向の成分

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, data, title in zip(
    axes,
    [row_component, col_component],
    ["行方向の成分（次元0）", "列方向の成分（次元16）"],
):
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("列")
    ax.set_ylabel("行")
    fig.colorbar(im, ax=ax)
plt.show()
```

行方向の成分は縦に変化し、列方向の成分は横に変化することが確認できます。

### 2D RoPEを実装する

```python
def build_rope_cache_1d(coords, dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    freqs = coords.float().unsqueeze(1) * inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope_2d(x, rows, cols, base=10000.0):
    """x: (N, dim), rows/cols: (N,)"""
    dim = x.shape[-1]
    dim_row = dim // 2
    dim_col = dim - dim_row

    x_row, x_col = x[..., :dim_row], x[..., dim_row:]
    cos_r, sin_r = build_rope_cache_1d(rows, dim_row, base)
    cos_c, sin_c = build_rope_cache_1d(cols, dim_col, base)

    out_row = x_row * cos_r + rotate_half(x_row) * sin_r
    out_col = x_col * cos_c + rotate_half(x_col) * sin_c
    return torch.cat([out_row, out_col], dim=-1)
```

### 相対性を確認する

```python
torch.manual_seed(0)
q = torch.randn(64)
k = torch.randn(64)

def dot_2d(r1, c1, r2, c2):
    x = torch.stack([q, k])
    rows = torch.tensor([r1, r2])
    cols = torch.tensor([c1, c2])
    out = apply_rope_2d(x, rows, cols)
    return torch.dot(out[0], out[1]).item()

print("Δr=1, Δc=2 の組:")
print(dot_2d(0, 0, 1, 2))
print(dot_2d(2, 3, 3, 5))
print(dot_2d(5, 4, 6, 6))
```

同じ位置差 $(\Delta r, \Delta c)$ であれば、出発点が違っても内積がほぼ同じ値になります。

### 解像度変更と補間

学習型の位置埋め込みを、別の解像度に引き伸ばす例です。

```python
import torch.nn.functional as F

# 学習時 8×8、次元64 の位置埋め込みを用意
table = torch.randn(1, 64, 8, 8)  # (batch, dim, h, w)

# 推論時 16×16 に補間
resized = F.interpolate(table, size=(16, 16), mode="bicubic", align_corners=False)
print("元:", table.shape)
print("補間後:", resized.shape)
```

2D Sinusoidalや2D RoPEなら、補間せずに新しい座標で直接計算できます。これが解像度変更に対する強みです。

## 7. 長所と限界

### 2D Sinusoidal

**長所**

- パラメータ不要
- 任意の解像度で計算できる
- 実装が簡単

**限界**

- 行と列が独立で、相互作用は学習に任せる
- 画像特有の変換（回転・拡大）に対する保証はない

### 2D RoPE

**長所**

- 相対位置性を保てる
- 解像度変更に強い
- 画像生成やVLMで実績がある

**限界**

- 次元の分割方法が実装依存
- 動画など3D以上にすると設計が複雑になる
- テキストと画像で位置の尺度が異なるため、マルチモーダルでは調整が必要

## 8. 演習

1. $h=8, w=8$ の2D Sinusoidalを作り、行方向と列方向の成分をヒートマップで確認しましょう。
2. $h=4, w=16$ のように縦横比を変えて、位置のパターンがどう変わるか観察しましょう。
3. 2D RoPEで $(\Delta r, \Delta c)$ を固定し、出発点を変えても内積が同じになることを確かめましょう。
4. 学習型の位置埋め込みを $8 \times 8$ から $16 \times 16$ に補間し、境界の値がなめらかにつながるか確認しましょう。
5. 1Dの通し番号と2Dの（行, 列）で、隣接パッチの距離の定義がどう違うか説明してみましょう。

## 9. まとめ

- 画像は（行, 列）の2次元の格子であり、パッチは2つの座標を持つ
- 2D Sinusoidalは、次元を前半と後半に分けて行と列を別々にエンコードする
- 2D RoPE（Axial RoPE）は、行方向と列方向で別々に回転させる
- 2D RoPEの内積は、行と列の位置差だけで決まる
- ViTでは学習型の位置埋め込みが使われることが多く、解像度変更時は補間する
- SinusoidalやRoPEは、補間なしで新しい解像度に対応できる

次章では、RoPE以外の新しい位置表現（CoPE、NoPE、状態空間モデルなど）を見ていきます。

> 本章のコードは `code/ch11_2d_positional.py` にまとめています。
