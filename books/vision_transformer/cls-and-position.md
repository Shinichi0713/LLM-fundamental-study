---
title: "[CLS]トークンと位置埋め込み"
---

# [CLS]トークンと位置埋め込み

## この章のゴール

- `[CLS]` トークンが何のためにあるか説明できる
- 位置埋め込みがないとViTが困る理由を説明できる
- CLSトークンと位置埋め込みをPyTorchで実装できる

## 前章からのつながり

4章で、画像はパッチトークン列 `(B, N, D)` に変換できました。  
しかし、このままTransformer Encoderに入れるにはまだ2つ足りません。

1. **画像全体の代表** をどこに持たせるか（`[CLS]` トークン）
2. **パッチの位置情報** をどう与えるか（位置埋め込み）

## [CLS]トークンとは

`[CLS]`（classification token）は、分類のために追加する特別なトークンです。

画像パッチから作ったトークンは196個ありますが、「この画像は犬か猫か」を決めるとき、どのトークンを最終判断に使うでしょうか？

ViTではシンプルに、先頭に1個の特別なトークンを追加し、Encoder通過後のそのトークンを画像全体の表現として使います。

```text
パッチトークン: [p1, p2, p3, ..., p196]
CLS追加後:      [CLS, p1, p2, p3, ..., p196]
```

### なぜCLSを使うのか

画像全体の特徴を作る方法は他にもあります（全パッチの平均を取るなど）。  
ただCLSトークンは実装が分かりやすく、元のViTでも使われている基本的な方法です。

直感的には、CLSトークンがAttentionを通して各パッチから必要な情報を集め、「画像全体の要約」を育てていくイメージです。

## 位置埋め込みとは

次の問題は「位置」です。

Self-Attentionはトークン同士の関係を計算できますが、そのままでは **トークンが元の画像のどこにあったか** を知りません。  
つまり、パッチの並び順を入れ替えても、モデルは区別しにくくなってしまいます。

でも画像では位置は重要です。目のパッチが左上にあるのか右下にあるのかで意味が変わります。

そこでViTでは、各トークンに **位置埋め込み（positional embedding）** を足します。

```text
入力トークン = パッチ埋め込み + 位置埋め込み
```

### ViTでの位置埋め込み

元のViTでは、**学習可能な1次元位置埋め込み**を使います。

- 各位置（CLSを含む `N+1` 個）に対して、長さ `D` のベクトルを用意する
- そのベクトルは学習で更新される

これは「位置0はこのベクトル、位置1はこのベクトル…」というテーブルをモデルに持たせるイメージです。

## shapeの変化を追う

4章の出力から、CLSと位置埋め込みを加えるとこうなります。

```text
パッチトークン:           (B, N, D)      例: (B, 196, 768)
CLSトークン:              (1, 1, D)      例: (1, 1, 768)
CLSをバッチ分に展開:      (B, 1, D)
CLSを先頭に結合:          (B, N+1, D)    例: (B, 197, 768)
位置埋め込み:             (1, N+1, D)    例: (1, 197, 768)
位置埋め込みを加算:       (B, N+1, D)    例: (B, 197, 768)
```

位置埋め込みは「加算」なので、shapeは変わりません。

## 実装

本書の実装は `code/ch05_cls_position.py` です。

```python
import torch
from torch import nn


class ViTInputEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 学習可能なCLSトークン
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 学習可能な位置埋め込み（CLS分も含めて N+1）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

    def forward(self, x):
        b = x.size(0)
        x = self.patch_embed(x)                  # (B, N, D)

        cls_tokens = self.cls_token.expand(b, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)    # (B, N+1, D)
        x = x + self.pos_embed                   # (B, N+1, D)
        return x
```

### コードの読みどころ

- `nn.Parameter` は「学習されるパラメータ」を表します
- `cls_token` は1個だけ定義して `expand` でバッチ分に広げます（データコピーを最小にできる）
- `pos_embed` は `(1, N+1, D)` なので、バッチ全体に同じ位置情報が加算されます

## 動作確認

```bash
python code/ch05_cls_position.py
```

???????????:

```text
input: torch.Size([1, 3, 224, 224])
output: torch.Size([1, 197, 768])
```

196個のパッチにCLSが1個加わって、トークン数が197になっていればOKです。

## よくあるつまずき

- **CLSを足し忘れる**  
  位置埋め込みの長さは `N` ではなく `N+1` です。
- **`expand` と `repeat` の違い**  
  この用途では `expand` で十分です（バッチ次元を仮想的に広げる）。
- **位置埋め込みをconcatしてしまう**  
  位置埋め込みは結合ではなく **加算** します。

## まとめ

- `[CLS]` トークンは、画像全体の表現を集約するための特別なトークン
- 位置埋め込みは、パッチの場所情報をモデルに与えるために必要
- これでTransformer Encoderに入力するトークン列 `(B, N+1, D)` が完成した

次章では、このトークン列に対してSelf-Attentionがどう働くかを実装します。
