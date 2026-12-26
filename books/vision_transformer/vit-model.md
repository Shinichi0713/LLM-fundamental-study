---
title: "ViTモデルを完成させる"
---

# ViTモデルを完成させる

## この章のゴール

- ViTの全パーツを1つのモデルに組み立てられる
- 入力画像からクラス予測までのforwardの流れを説明できる
- ダミー入力でshapeとパラメータ数を確認できる

## これまでの部品を振り返る

ここまでに作った部品は次のとおりです。

- **4章**: Patch Embedding（画像 → トークン列）
- **5章**: CLSトークン + 位置埋め込み
- **6章**: Multi-Head Self-Attention
- **7章**: Encoder Block（MHSA + MLP + 残差 + LN）

8章ではこれらを接続して、`VisionTransformer` クラスを完成させます。

## 全体の組み立て

```text
入力画像 (B, 3, 224, 224)
  ↓ PatchEmbedding
(B, 196, 768)
  ↓ CLS追加
(B, 197, 768)
  ↓ 位置埋め込み加算
(B, 197, 768)
  ↓ Encoder（L回）
(B, 197, 768)
  ↓ CLSトークンを取り出し
(B, 768)
  ↓ 分類ヘッド（Linear）
(B, num_classes)
```

## 分類ヘッド

Encoderの出力はトークン列 `(B, N+1, D)` です。  
画像分類では、先頭のCLSトークンだけを取り出して分類に使います。

```python
cls_out = x[:, 0]      # (B, D)
logits = self.head(cls_out)  # (B, num_classes)
```

シンプルですが、CLSトークンはAttentionを通じて他パッチの情報を集めているため、画像全体の表現として使えます。

## ViTクラスの主な引数

| 引数 | 意味 | 例 |
|---|---|---|
| `img_size` | 入力画像サイズ | 224 |
| `patch_size` | パッチサイズ | 16 |
| `in_channels` | 入力チャネル数 | 3 |
| `num_classes` | 分類クラス数 | 1000 |
| `embed_dim` | トークンの次元 $D$ | 768 |
| `depth` | Encoderブロック数 $L$ | 12 |
| `num_heads` | Attentionヘッド数 | 12 |
| `mlp_ratio` | MLP隠れ層の倍率 | 4.0 |
| `dropout` | Dropout率 | 0.0 |

この設定はViT-Base（ViT-B/16）の代表的な構成です。

## 実装

本書の実装は `code/ch08_vit_model.py`（参照用の完成版は `code/vit.py`）です。

```python
class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            EncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        b = x.size(0)
        x = self.patch_embed(x)                       # (B, N, D)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)         # (B, N+1, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        cls_out = x[:, 0]                             # (B, D)
        logits = self.head(cls_out)                   # (B, num_classes)
        return logits
```

## 動作確認

```bash
python code/ch08_vit_model.py
```

期待する出力例（パラメータ数は設定により変わります）:

```text
input: torch.Size([2, 3, 224, 224])
logits: torch.Size([2, 1000])
parameters: 86567656
```

ここで確認したいことは2つです。

- **shapeが期待どおりか**（入力2枚 → 出力2件の予測）
- **モデルが最後までつながっているか**（forwardが通る）

## 小さい設定で試す

ViT-Baseはパラメータが多めです。仕組みの確認だけなら小さくしても構いません。

```python
model = VisionTransformer(
    img_size=32,
    patch_size=4,
    in_channels=3,
    num_classes=10,
    embed_dim=128,
    depth=4,
    num_heads=4,
)
```

これはMNIST/CIFAR-10のような小さい画像を想定したミニViTです。構造は同じなので学習用の理解にも使えます。

## まとめ

- ViTは「Patch Embedding → CLS/位置埋め込み → Encoder → 分類ヘッド」の一本道モデル
- 各章で作った部品をつなげるだけで、最小ViTが完成する
- 次章では、実際の学習は行わず、学習済みViTを使って推論を体験する
