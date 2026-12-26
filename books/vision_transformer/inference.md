---
title: "学習済みViTで推論する"
---

# 学習済みViTで推論する

## この章のゴール

- 学習済みViTを使って画像分類の推論ができる
- 推論時の前処理（リサイズ・正規化・テンソル化）の意味を理解する
- モデル出力（logits）から予測ラベルを読み取れる

> 本書では**実際の学習は行いません**。ここでは学習済みモデルを使って「ViTがどう使われるか」を確認します。

## なぜ学習済みモデルを使うのか

ViTは強力ですが、ゼロから十分に学習するにはデータ量や計算資源が必要になることが多いです。  
一方で、仕組みを理解する目的なら、**学習済みモデルで推論する**だけでも多くのことが分かります。

- 入力画像がどのように前処理されるか
- ViTに入力すると何が出力されるか
- 出力をどうやってクラス名に変換するか

## 推論の流れ

推論は次の流れで行います。

```text
画像を読み込む
  ↓
前処理（リサイズ / 正規化 / テンソル化）
  ↓
モデルに入力（forward）
  ↓
logits（各クラスのスコア）を取得
  ↓
softmaxで確率に変換
  ↓
上位クラスを表示
```

## 学習済みモデルを用意する

`torchvision` には学習済みのViTが用意されています。ここでは `vit_b_16`（ViT-Base, patch size 16）を例にします。

```python
from torchvision.models import vit_b_16, ViT_B_16_Weights

weights = ViT_B_16_Weights.DEFAULT
model = vit_b_16(weights=weights)
model.eval()
```

- `weights=ViT_B_16_Weights.DEFAULT` で学習済み重みを読み込みます
- `model.eval()` で推論モードに切り替えます（Dropoutなどを無効化）

初回実行時は重みのダウンロードが発生する場合があります。

## 画像の前処理

モデルは、学習時と同じ形式の入力を期待します。そのため前処理が必要です。

`torchvision` の重みオブジェクトから、対応する前処理を取得できます。

```python
preprocess = weights.transforms()
x = preprocess(img).unsqueeze(0)  # (1, 3, 224, 224)
```

### 前処理で何が起きるか

代表的には次の処理が入ります。

- **リサイズ / クロップ**: モデルが期待する画像サイズ（例: 224×224）に合わせる
- **テンソル化**: PIL画像をPyTorchテンソルに変換する
- **正規化**: 学習時と同じ平均・標準偏差で画素値を整える

`unsqueeze(0)` はバッチ次元を追加するための操作です。モデルは `(B, C, H, W)` を受け取るので、1枚でも `(1, 3, 224, 224)` にします。

## 推論を実行する

```python
import torch

with torch.no_grad():
    logits = model(x)
    probs = logits.softmax(dim=-1)

top_probs, top_indices = probs.topk(5, dim=-1)
```

- `torch.no_grad()` は勾配計算を無効にして、推論を軽く・安全にします
- `logits` は各クラスのスコア（そのままでは確率ではない）
- `softmax` で確率っぽい値に変換します
- `topk` で上位候補を取り出します

## 実装

本書の実装は `code/ch09_inference.py` です。

```python
from torchvision.models import ViT_B_16_Weights, vit_b_16
from PIL import Image
import torch

weights = ViT_B_16_Weights.DEFAULT
preprocess = weights.transforms()
categories = weights.meta["categories"]

model = vit_b_16(weights=weights)
model.eval()

img = Image.open("sample.jpg").convert("RGB")
x = preprocess(img).unsqueeze(0)

with torch.no_grad():
    logits = model(x)
    probs = logits.softmax(dim=-1)

top_probs, top_indices = probs.topk(5, dim=-1)
for prob, idx in zip(top_probs[0], top_indices[0]):
    print(categories[idx], prob.item())
```

## 実行方法

```bash
python code/ch09_inference.py
```

`sample.jpg` を同じ場所に置くと、上位5クラスの予測結果が表示されます。  
画像がない場合は、スクリプトが案内メッセージを出して終了します。

出力例（画像により変わります）:

```text
input shape: (1, 3, 224, 224)
logits shape: (1, 1000)
top-5 predictions:
  golden retriever: 0.83
  Labrador retriever: 0.10
  ...
```

## 自作ViTとの関係

8章で作った `VisionTransformer` は、構造の本質は同じです。

| 観点 | 8章の自作ViT | torchvisionのViT |
|---|---|---|
| 構造 | PatchEmbed + Encoder + Head | 同じ基本構造 |
| 重み | 初期値（未学習） | 学習済み重みあり |
| 目的 | 仕組み理解 | 実用的な推論 |

「構造を理解したあとに学習済み重みを使う」と、ViTが実際にどう動くかを確認できます。

## まとめ

- ViTの推論は「前処理 → forward → logits → 確率解釈」の流れ
- 学習済みモデルを使えば、学習なしでもViTの利用イメージを掴める
- 次章では、ViTを使った応用として「画像を見て説明文を生成する」タスクへ広げて考える
