---
title: "Transformer Encoderブロックを組み立てる"
---

# Transformer Encoderブロックを組み立てる

## この章のゴール

- Transformer Encoderブロックの構成要素を説明できる
- Pre-Norm構成と残差接続の役割を理解する
- Encoderブロックを実装し、複数段に積み上げられる

## Encoderブロックの構成

<!-- TODO: LN -> MHSA -> 残差 -> LN -> MLP -> 残差 の流れを図で示す -->

```text
x -> LayerNorm -> MHSA -> (+x) -> LayerNorm -> MLP -> (+x)
```

## Pre-Normとは

<!-- TODO: Attention/MLPの前にLayerNormを置く構成。ViTでよく使われる理由に軽く触れる -->

## MLP（Feed Forward Network）

<!-- TODO: 2層の線形変換 + GELU活性化。トークンごとに独立して変換する -->

```text
Linear(D -> D*mlp_ratio) -> GELU -> Linear(D*mlp_ratio -> D)
```

## 残差接続

<!-- TODO: 元の情報を通す道を残すことで学習を安定させる -->

## EncoderをL回積み重ねる

<!-- TODO: 1ブロックで捉えた関係を、複数段で段階的に洗練するイメージ -->

## 実装

### EncoderBlock

<!-- TODO: code/ch07_encoder_block.py のEncoderBlockを掲載 -->

### Encoder（複数ブロック）

<!-- TODO: nn.ModuleList / nn.Sequential で積み重ねる -->

```python
# code/ch07_encoder_block.py を参照
```

## 動作確認

<!-- TODO: 入力と出力のshapeが同じことを確認 -->

```text
期待する出力例:
input:  torch.Size([1, 197, 768])
output: torch.Size([1, 197, 768])
```

## まとめ

- Encoderブロックは「Attentionで関係を集め、MLPで変換する」を残差付きで繰り返す
- ViTではこのブロックを複数段積み重ねる
- 次章で、これまでの部品をつなげてViTモデルを完成させる
