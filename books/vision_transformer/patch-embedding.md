---
title: "画像をパッチに分割する"
---

# 画像をパッチに分割する（Patch Embedding）

## この章のゴール

- ViTが画像をどのようにトークン列へ変換するか説明できる
- Patch Embeddingの入出力shapeを追える
- PyTorchでPatch Embeddingを実装できる

## なぜ画像をパッチに分けるのか

Transformerはトークン列を入力にします。でも画像は、縦×横に並んだピクセルの集まりです。

そこでViTは、画像を小さな正方形の領域（**パッチ**）に分割します。  
たとえば16×16ピクセルを1つのパッチとして扱うと、画像を「パッチの並び」として見ることができます。

この発想には2つのメリットがあります。

1. **系列長を減らせる**  
   224×224ピクセルを1ピクセルずつトークンにすると 50,176 個になりますが、16×16パッチにすると 196 個で済みます。
2. **画像をTransformerに入力できる形にできる**  
   パッチを1つずつベクトルにすれば、NLPのトークン列と同じように扱えます。

## Patch Embeddingの考え方

Patch Embeddingは次の2ステップをまとめた処理です。

1. 画像を $P \times P$ のパッチに分ける
2. 各パッチを $D$ 次元のベクトル（埋め込み）に変換する

### 例: 224×224画像を16×16パッチに分ける

- 画像サイズ: $H = 224, W = 224$
- パッチサイズ: $P = 16$
- 縦方向のパッチ数: $224 / 16 = 14$
- 横方向のパッチ数: $224 / 16 = 14$
- パッチ数: $N = 14 \times 14 = 196$

つまり、1枚の画像は **196個のトークン列** に変換されます。

### パッチ分割のイメージ

![Patch Embeddingのイメージ](images/patch-embedding.svg)

## shapeの変化を追う

入力画像を `(B, C, H, W)` とすると、Patch Embedding後は `(B, N, D)` になります。

```text
入力画像:      (B, C, H, W)
                (B, 3, 224, 224)

パッチ分割後（イメージ）:
                (B, N, P*P*C)
                (B, 196, 16*16*3) = (B, 196, 768)  ※線形射影の考え方

線形射影後:
                (B, N, D)
                (B, 196, 768)
```

> 注意: 実装方法には何通りかあります。ここでは分かりやすさのため「パッチ化→ベクトル化→線形射影」という考え方で説明しますが、実際のPyTorch実装では `Conv2d` を使って同等の処理を効率よく書くことが多いです。

## Conv2dで実装する理由

`nn.Conv2d` に `kernel_size=patch_size`, `stride=patch_size` を指定すると、

- パッチサイズ分の領域を切り出しながら
- そのまま `embed_dim` チャンネルへ射影

を一度に行えます。

```python
self.proj = nn.Conv2d(
    in_channels=3,
    out_channels=embed_dim,
    kernel_size=patch_size,
    stride=patch_size,
)
```

このとき出力は `(B, D, H/P, W/P)` になります。  
Transformerに入れるために、最後に `(B, N, D)` へ並べ替えます。

## 実装

本書の実装は `code/ch04_patch_embedding.py` にあります。

```python
import torch
from torch import nn


class PatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        # パッチ分割 + 線形射影
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.proj(x)          # (B, D, H/P, W/P)
        x = x.flatten(2)          # (B, D, N)
        x = x.transpose(1, 2)     # (B, N, D)
        return x
```

### コードの読みどころ

- `self.proj(...)` でパッチごとの埋め込みを作る
- `flatten(2)` で高さ方向・幅方向のパッチ格子を1列に並べる
- `transpose(1, 2)` で Transformer が扱いやすい `(B, N, D)` にする

## 動作確認

ダミー画像を入れてshapeを確認します。

```bash
python code/ch04_patch_embedding.py
```

期待する出力例:

```text
input: torch.Size([1, 3, 224, 224])
num_patches: 196
output: torch.Size([1, 196, 768])
```

この出力が確認できれば、「画像1枚が196個のトークン列になった」ことが分かります。

## よくあるつまずき

- **画像サイズがパッチサイズで割り切れない**  
  224を16で割るのはOKですが、225は割り切れません。実装ではチェックしておくと安全です。
- **shapeの並べ替えミス**  
  `flatten` と `transpose` の順番を間違えると、トークンの並びや次元の意味が崩れます。
- **`N` と `D` を混同する**  
  `N` はパッチ数（列の長さ）、`D` は各トークンのベクトル次元です。

## まとめ

- Patch Embeddingは、画像をTransformerに入力できるトークン列へ変換する入口
- 224×224画像・16×16パッチなら、196個のトークンができる
- PyTorchでは `Conv2d` を使うと簡潔に実装できる

次章では、このトークン列に `[CLS]` トークンと位置埋め込みを追加して、ViTの入力を完成させます。
