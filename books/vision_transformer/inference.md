---
title: "学習済みViTで推論する"
---

# 学習済みViTで推論する

## この章のゴール

- 学習済みViTを使って画像分類の推論ができる
- 推論時の前処理（リサイズ・正規化・テンソル化）の意味を理解する
- モデル出力（logits）から予測ラベルを読み取れる

> 本書では**実際の学習は行いません**。ここでは学習済みモデルを使って「ViTがどう使われるか」を確認します。

## 推論の流れ

```text
画像を読み込む
  -> 前処理（リサイズ/正規化/テンソル化）
  -> モデルに入力
  -> logits を取得
  -> softmax で確率にする
  -> 上位クラスを表示
```

## 学習済みモデルを用意する

<!-- TODO: torchvision.models の学習済みViT（例: vit_b_16）を読み込む -->

```python
# 例（イメージ）
from torchvision.models import vit_b_16, ViT_B_16_Weights
```

## 画像の前処理

<!-- TODO: 学習時と同じ前処理が必要な理由を説明。weights.transforms() を使う方法を紹介 -->

### なぜ前処理が必要？

- 画像サイズをモデルの期待サイズに合わせる
- 画素値のスケール・正規化を揃える
- PyTorchが扱う形 `(C, H, W)` にする

## 実装

### コード

<!-- TODO: code/ch09_inference.py の主要部分を掲載 -->

```python
# code/ch09_inference.py を参照
```

## 推論結果を読む

<!-- TODO: logits -> softmax -> top-k の読み方を説明 -->

```text
期待する出力例:
top-1: golden retriever (0.83)
top-2: Labrador retriever (0.10)
top-3: cocker spaniel (0.02)
```

## 自作ViTとの関係

<!-- TODO: 8章で作ったViTは同じ構造。違いは「重みが学習済みかどうか」 -->

## まとめ

- ViTの推論は「前処理 → forward → 確率解釈」の流れ
- 学習済み重みを使えば、学習なしでもViTの動作を確認できる
- 次章では、ViTが画像分類だけでなく「画像の内容を説明する」タスクにどう広がるかを見ていく
