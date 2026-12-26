---
title: "ViTモデルを完成させる"
---

# ViTモデルを完成させる

## この章のゴール

- ViTの全パーツを1つのモデルに組み立てられる
- 入力画像からクラス予測までのforwardの流れを説明できる
- ダミー入力でshapeを確認できる

## 全体の組み立て

<!-- TODO: 4〜7章で作った部品をViTクラスにまとめる -->

```text
PatchEmbedding -> [CLS]付与 -> 位置埋め込み加算 -> Encoder -> CLS出力を取り出す -> 分類ヘッド
```

## 分類ヘッド

<!-- TODO: Encoder出力のCLSトークンをLayerNorm + Linearでクラス数に変換する -->

## ViTクラスの設計

<!-- TODO: 引数（image_size, patch_size, num_classes, embed_dim, depth, num_heads, mlp_ratio）を説明 -->

## 実装

### コード

<!-- TODO: code/ch08_vit_model.py の主要部分を掲載 -->

```python
# code/ch08_vit_model.py を参照
```

## 動作確認（forward）

<!-- TODO: ダミー画像を入れてlogitsのshapeを確認。学習はしない -->

```text
期待する出力例:
input:  torch.Size([2, 3, 224, 224])
logits: torch.Size([2, 1000])
```

## パラメータ数を確認する

<!-- TODO: sum(p.numel() for p in model.parameters()) で確認。モデルサイズの感覚を持つ -->

## まとめ

- ViTはこれまでの部品を順番につなげたシンプルな構成
- forwardのshapeを追えれば、モデルの中身を迷わず理解できる
- 次章では、学習済みViTを使って実際に推論してみる
