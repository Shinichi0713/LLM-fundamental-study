# Modality Alignment VLM (PyTorch)

このディレクトリは、**画像モダリティとテキストモダリティのアラインメント**を明示的に組み込んだ、学習用の Vision-Language Model (VLM) 実装です。

## 構成

- `config.py`  
  - モデル全体の設定（ViT / Text Encoder / Decoder / Alignment 設定）
- `vision_encoder.py`  
  - ViT 風の画像エンコーダ
  - パッチトークン（局所特徴）と CLS トークン（大域特徴）を出力
- `text_encoder.py`  
  - Transformer ベースのテキストエンコーダ
  - 対照学習用の文ベクトルと、クロスモーダル整合用のトークン表現を出力
- `alignment.py`  
  - モダリティアラインメントの中核
  - `ModalityProjector`: 視覚特徴を LLM/Decoder の埋め込み空間へ射影（LLaVA 系の発想）
  - `ContrastiveAlignmentLoss`: 画像-テキストの対照学習（CLIP 系 InfoNCE）で大域アラインメント
  - `CrossModalAligner`: Cross-Attention によりテキスト表現を視覚トークンへ整合
- `vlm.py`  
  - 全体モデル `ModalityAlignedVLM`
  - 画像エンコード → 射影 →（必要に応じてクロスアテンション整合）→ 画像 prefix 条件付きでテキスト生成

## モダリティアラインメントの考え方

1. **Projection alignment (token-level)**  
   画像パッチ特徴をデコーダのトークン空間へ写像し、視覚トークンとして言語モデルに入力できるようにします。

2. **Contrastive alignment (global)**  
   画像全体とテキスト全体の埋め込みを InfoNCE で近づけ、共通意味空間を学習します。

3. **Cross-attention alignment (token-level grounding)**  
   テキストトークンを Query、視覚トークンを Key/Value として Cross-Attention を行い、テキスト表現を画像根拠に紐づけます。

## 簡単な使い方

```python
import torch
from config import VLMConfig
from vlm import ModalityAlignedVLM

config = VLMConfig(
    vocab_size=3200,
    image_size=224,
    vision_patch_size=16,
    vision_width=256,
    vision_layers=4,
    vision_heads=8,
    text_width=256,
    text_layers=4,
    text_heads=8,
    decoder_width=256,
    decoder_layers=4,
    decoder_heads=8,
)

model = ModalityAlignedVLM(config)

images = torch.randn(2, 3, 224, 224)
input_ids = torch.randint(0, config.vocab_size, (2, 16))
attention_mask = torch.ones_like(input_ids)
labels = input_ids.clone()

# 1) 対照学習によるモダリティアラインメント
contrastive_out = model.forward_contrastive(images, input_ids, attention_mask)
contrastive_loss = contrastive_out["loss"]

# 2) 画像条件付き言語モデリング
lm_out = model(images, input_ids, attention_mask=attention_mask, labels=labels)
lm_loss = lm_out["loss"]

# 3) 推論（簡易 greedy generation）
prompt = torch.full((2, 1), config.bos_token_id, dtype=torch.long)
generated = model.generate(images, prompt, max_new_tokens=16)
print(generated.shape)
```

## 注意

- この実装は学習・理解用の最小構成です。
- 実運用では、事前学習済み Vision Encoder / LLM、より大規模なデータ、KV cache、精密なマスク処理、混合精度学習などが必要です。
