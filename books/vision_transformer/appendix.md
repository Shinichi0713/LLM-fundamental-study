---
title: "付録：環境・デバッグ・次の学習"
---

# 付録：環境・デバッグ・次の学習

## この章の内容

- 実行環境の準備
- shapeデバッグのコツ
- 用語集
- 次に学ぶためのロードマップ
- 参考文献

## 実行環境

### 推奨ライブラリ

本書のコードはPyTorch中心です。可視化や推論デモ用に以下を使います。

```bash
pip install torch torchvision pillow matplotlib
```

画像キャプションのデモ（10章）を学習済みモデルで試す場合は、環境により追加で必要です。

```bash
pip install transformers
```

### 実行メモ

- Pythonは 3.10+ を目安にしてください
- GPUは必須ではありません（shape確認や小規模推論はCPUでも可能）
- `torchvision` の学習済みモデルを使うコードは、初回実行時に重みダウンロードが発生する場合があります
- 本書方針として、**大規模な学習実行は不要**です

## shapeデバッグ早見表

ViT実装で詰まったら、まずshapeをprintします。  
代表設定（`img_size=224, patch_size=16, embed_dim=768, num_classes=1000`）の目安は以下です。

| 箇所 | 期待shape | チェックポイント |
|---|---:|---|
| 入力画像 | `(B, 3, 224, 224)` | チャネル順が `(B,C,H,W)` か |
| Patch Embedding後 | `(B, 196, 768)` | 196 = 14×14 か |
| CLS追加後 | `(B, 197, 768)` | +1 されているか |
| 位置埋め込み加算後 | `(B, 197, 768)` | shapeは変わらない（加算） |
| Encoder出力 | `(B, 197, 768)` | ブロックを通っても維持されるか |
| CLS取り出し | `(B, 768)` | `x[:, 0]` を使っているか |
| logits | `(B, num_classes)` | 分類ヘッドの出力次元が合うか |

### よくあるエラーと対処

- **`img_size` が `patch_size` で割り切れない**  
  → 224/16 のように割り切れる組み合わせにする
- **`embed_dim` が `num_heads` で割り切れない**  
  → 768/12 のように割り切れる設定にする
- **Attention後のreshapeでエラー**  
  → `permute` と `reshape` の順番、`head_dim` の計算を確認
- **CLS追加後に位置埋め込みサイズが合わない**  
  → `pos_embed` は `N+1` トークン分必要
- **推論結果が不自然**  
  → 学習済みモデルと同じ前処理を使っているか確認（リサイズ・正規化）

## 用語集

- **ViT (Vision Transformer)**: Transformerを画像認識に応用したモデル
- **Patch（パッチ）**: 画像を小さく分割した領域
- **Patch Embedding**: パッチをベクトル（トークン）に変換する処理
- **Token（トークン）**: モデルが処理する1要素（ViTではパッチ由来のベクトル）
- **Embedding（埋め込み）**: 入力を扱いやすいベクトル表現に変換すること
- **CLSトークン**: 分類などのために使う特別なトークン
- **Position Embedding（位置埋め込み）**: トークンの位置情報を与える仕組み
- **Self-Attention**: トークン同士の関係の強さを計算する仕組み
- **MHSA（Multi-Head Self-Attention）**: 複数ヘッドでAttentionを行う仕組み
- **Encoder**: 入力表現を段階的に変換する層のまとまり
- **Logits**: 分類モデルが出す、softmax前のスコア
- **Captioning（画像キャプション）**: 画像の内容を文章で説明するタスク
- **VQA（Visual Question Answering）**: 画像に関する質問に答えるタスク
- **Multimodal（マルチモーダル）**: 画像・テキストなど複数種類の情報を扱うこと

## 次に学ぶロードマップ

本書の内容を土台にすると、次の順で広げやすいです。

### 1. ViTの基礎を固める（本書）
- パッチ化、CLS/位置埋め込み、Self-Attention、Encoderの流れを説明できる
- 自作ViTのforwardとshapeを追える

### 2. 学習済みモデルを使いこなす
- `torchvision` の学習済みViTで推論
- 小規模データでのfine-tuning（必要になったら）
- データ前処理・評価指標の理解

### 3. 画像タスクを広げる
- **物体検出**: 画像の「どこに何があるか」
- **セグメンテーション**: ピクセル単位の理解
- ViTをバックボーンとして使う発想を学ぶ

### 4. 画像説明・マルチモーダルへ進む
- **画像キャプション**: 画像 -> 文章
- **VQA**: 画像 + 質問 -> 回答
- **マルチモーダルLLM**: ViT系画像エンコーダ + LLM の構成理解

### 5. 発展モデルを追う
- **DeiT**: データ効率を改善したViT系学習手法
- **Swin Transformer**: 階層的・ウィンドウベースのVision Transformer
- **MAE**: 自己教師あり事前学習
- **CLIP**: 画像と言語の対応学習
- **LLaVA / BLIP系**: 画像理解と言語生成の統合

## 参考文献・リンク

### 論文
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021  
  https://arxiv.org/abs/2010.11929
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017  
  https://arxiv.org/abs/1706.03762

### 実装・ドキュメント
- PyTorch: https://pytorch.org/
- torchvision models (Vision Transformer): https://pytorch.org/vision/stable/models/vision_transformer.html

### 画像説明・マルチモーダル（次の学習用）
- BLIP: *Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*  
  https://arxiv.org/abs/2201.12086
- LLaVA: *Visual Instruction Tuning*  
  https://arxiv.org/abs/2304.08485

※ 発展モデルは本書の範囲外ですが、10章で学んだ「ViT（画像エンコーダ）+ 言語モデル」の構図で理解しやすくなります。
