---
title: "Transformerの最小復習"
---

# Transformerの最小復習

## この章のゴール

- ViTを理解するために必要なTransformerの部品を説明できる
- Self-Attentionが「トークン同士の関係を見る」仕組みだと直感的に理解する
- 画像にTransformerを使うときの課題を言葉にできる

## なぜViTの前にTransformerを復習するのか

<!-- TODO: ViTはTransformer Encoderを画像に応用したモデルであることを説明 -->

## トークンとは何か

<!-- TODO: NLPのトークン列のイメージと、ViTではパッチがトークンになる予告 -->

## Self-Attentionの直感

<!-- TODO: Query / Key / Value を日常的なたとえで説明。数式は最小限 -->

### Q・K・Vの役割

<!-- TODO: Q=探したいもの、K=名札、V=中身、のような直感 -->

### Attention重みは何を表す？

<!-- TODO: どのトークンをどれくらい参照するか -->

## Transformer Encoderの構成要素

### Multi-Head Attention

<!-- TODO: 1つの見方だけでなく複数の見方を持つ理由 -->

### Feed Forward Network（MLP）

<!-- TODO: トークンごとの変換を担う役割 -->

### 残差接続（Residual Connection）

<!-- TODO: 学習を安定させる直感 -->

### Layer Normalization

<!-- TODO: 値のスケールを整える役割。Pre-Norm/Post-Normの違いは後で触れる -->

## 画像にTransformerを使うときの課題

<!-- TODO: 画像はピクセルの格子であり、単語列ではない。長い系列になる問題、位置情報が必要な問題 -->

## まとめ

- ViTはTransformer Encoderをほぼそのまま画像に使う
- そのために必要なのが「画像をトークン列に変える工夫」
- 次章でViT全体の地図を見てから、各部品を実装していく
