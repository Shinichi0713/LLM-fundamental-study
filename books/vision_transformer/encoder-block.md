---
title: "Transformer Encoderブロックを組み立てる"
---

# Transformer Encoderブロックを組み立てる

## この章のゴール

- Transformer Encoderブロックの構成要素を説明できる
- Pre-Norm構成と残差接続の役割を理解する
- Encoderブロックを実装し、複数段に積み上げられる

## Encoderブロックの全体像

6章で作ったMulti-Head Self-Attention（MHSA）は、Encoderブロックの一部です。  
ViTのEncoderブロックは、だいたい次の順で処理します。

```text
入力 x
  ↓
LayerNorm
  ↓
MHSA
  ↓
+ x（残差接続）
  ↓
LayerNorm
  ↓
MLP
  ↓
+ x（残差接続）
  ↓
出力
```

式で書くとこうです。

$$
x = x + \mathrm{MHSA}(\mathrm{LN}(x))
$$
$$
x = x + \mathrm{MLP}(\mathrm{LN}(x))
$$

## なぜこの構成なのか

### Attention: トークン同士の情報交換

MHSAは「どのパッチがどのパッチを見るか」を計算します。  
つまり、トークン間の情報を混ぜる役割です。

### MLP: トークンごとの変換

MLPは各トークンに対して同じ変換を独立に適用します。  
Attentionで集めた情報を、非線形変換で整理・表現し直すイメージです。

### 残差接続: 元の情報を残す

残差接続がないと、層を深くしたときに学習が難しくなりやすくなります。  
`x + サブ層(x)` の形にすると、元の情報がそのまま通る道ができ、学習が安定しやすくなります。

### LayerNorm: 値のスケールを整える

LayerNormはトークン表現のスケールを整え、学習を安定させます。

## Pre-Normとは

LayerNormを置く位置には主に2つの流派があります。

- **Post-Norm**: サブ層の後にNorm（Transformer初期の構成）
- **Pre-Norm**: サブ層の前にNorm（ViTなどでよく使われる）

本書ではViTで一般的な **Pre-Norm** を採用します。

```text
Pre-Norm: x + SubLayer(LN(x))
```

## MLPの中身

ViTのMLPはシンプルな2層ネットワークです。

```text
Linear(D -> hidden_dim) -> GELU -> Dropout -> Linear(hidden_dim -> D) -> Dropout
```

`hidden_dim` は通常 `D * mlp_ratio` です。たとえば `D=768`, `mlp_ratio=4` なら `3072` になります。

GELUはTransformer系モデルでよく使われる活性化関数です（ReLUに近いですが滑らか）。

## EncoderをL回積み重ねる

Encoderブロック1回だけでもトークン間の関係は計算できますが、1回では十分でないことが多いです。  
そこで同じ構造のブロックを複数段（`depth = L`）積み重ねます。

```text
入力トークン列
  -> Block 1
  -> Block 2
  -> ...
  -> Block L
  -> 出力トークン列
```

層を重ねることで、浅い層では局所的な関係、深い層ではより抽象的な関係を扱いやすくなります（実際の学習結果によります）。

## 実装

本書の実装は `code/ch07_encoder_block.py` です。

### MLP

```python
class MLP(nn.Module):
    def __init__(self, embed_dim=768, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x
```

### EncoderBlock

```python
class EncoderBlock(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))  # Attention + 残差
        x = x + self.mlp(self.norm2(x))    # MLP + 残差
        return x
```

### 複数ブロックの積み重ね

```python
self.blocks = nn.ModuleList([
    EncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
    for _ in range(depth)
])
```

`nn.ModuleList` を使うと、各ブロックが正しくパラメータ登録されます。

## 動作確認

```bash
python code/ch07_encoder_block.py
```

期待する出力例:

```text
input: torch.Size([1, 197, 768])
output: torch.Size([1, 197, 768])
```

Encoderを通してもshapeが変わらないことを確認できます。

## まとめ

- Encoderブロックは「LN → MHSA → 残差」「LN → MLP → 残差」の2段構成
- Pre-Norm構成はViTでよく使われる
- 同じブロックを複数段積み重ねることで表現を深める

次章では、ここまでの部品を1つの `VisionTransformer` クラスにまとめます。
