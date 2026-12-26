# Vision Transformer入門 コード

このディレクトリは、Zenn本「Vision Transformer入門」の各章に対応するサンプルコードを置く場所です。

## 方針

- **フレームワーク**: PyTorch
- **学習は実行しない方針**: 本書ではモデルの仕組みと実装理解を優先します。学習ループは解説用コードとして掲載しますが、実際の学習実行は必須ではありません。
- **推論は学習済みモデルを利用**: 推論章では `torchvision` などの学習済みViTを使って動作を確認します。

## 章とコードの対応

| 章 | ファイル | 内容 | 実行 |
|---|---|---|---|
| 4章 | `ch04_patch_embedding.py` | 画像をパッチに分割し、埋め込みベクトルに変換する | 任意 |
| 5章 | `ch05_cls_position.py` | `[CLS]` トークンと位置埋め込みを追加する | 任意 |
| 6章 | `ch06_self_attention.py` | Multi-Head Self-Attention を実装する | 任意 |
| 7章 | `ch07_encoder_block.py` | Transformer Encoder ブロックを組み立てる | 任意 |
| 8章 | `ch08_vit_model.py` | ViTモデルを完成させ、forwardのshapeを確認する | 任意 |
| 9章 | `ch09_inference.py` | 学習済みViTで画像分類の推論を行う | 推奨 |
| 10章 | `ch10_captioning_demo.py` | 画像説明（キャプション生成）の処理フローを確認する | 任意 |
| 11章 | `ch11_visualize_attention.py` | Attentionを可視化してモデルの振る舞いを観察する | 任意 |
| 12章 | `ch12_training_loop.py` | 学習ループの構成を読むためのサンプル（実行不要） | 不要 |
| 参考 | `vit.py` | 本書で作るViTの完成版参照実装 | 任意 |

## 想定環境

- Python 3.10+（目安）
- PyTorch
- torchvision
- Pillow
- matplotlib（可視化用）

```bash
pip install torch torchvision pillow matplotlib
```

## メモ

- 章ごとのコードは「shapeを確認しながら理解する」ことを重視しています。
- GPUは必須ではありません（小さな確認はCPUで可能です）。
- 学習済みモデルを使うコードは、初回実行時に重みのダウンロードが発生する場合があります。
