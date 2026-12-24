# MLP Adapter VLM (PyTorch)

このディレクトリは、**MLP Adapter** を使って画像モダリティと言語モダリティを接続する、LLaVA 系の最小構成 Vision-Language Model (VLM) 実装です。

## 構成

- `config.py`  
  - Vision Encoder / MLP Adapter / Language Model の設定
- `vision_encoder.py`  
  - ViT 風の画像エンコーダ
  - 画像をパッチトークン列に変換
- `mlp_adapter.py`  
  - 本実装の中核
  - 視覚トークンを LM の埋め込み次元へ写像する 2 層 MLP
- `language_model.py`  
  - 視覚プレフィックスを受け取れる因果 Transformer LM
  - prefix-causal mask により、テキストは視覚トークンと過去テキストを参照
- `vlm.py`  
  - 全体モデル `MLPAdapterVLM`
  - 画像エンコード -> MLP Adapter -> 画像条件付きテキスト生成
- `demo.py`  
  - ダミー入力での動作確認スクリプト

## MLP Adapter の役割

1. Vision Encoder が画像パッチから視覚特徴 ` [B, N, D_vision] ` を出力する
2. MLP Adapter が各トークンを ` [B, N, D_lm] ` に線形写像する
3. 変換された視覚トークンをテキスト埋め込みの前に連結し、LM が画像条件付きで次トークン予測を行う

これにより、視覚特徴を「LM が扱えるトークン」として同じ埋め込み空間に揃えます。

## 使い方

```python
import torch
from config import VLMConfig
from vlm import MLPAdapterVLM

config = VLMConfig(
    image_size=224,
    patch_size=16,
    vision_width=256,
    vision_layers=4,
    vision_heads=8,
    vocab_size=3200,
    max_text_length=64,
    lm_width=256,
    lm_layers=4,
    lm_heads=8,
    adapter_hidden_dim=1024,
)

model = MLPAdapterVLM(config)

images = torch.randn(2, 3, 224, 224)
input_ids = torch.randint(0, config.vocab_size, (2, 16))
attention_mask = torch.ones_like(input_ids)

# prompt 部分を loss 計算から除外し、answer 部分のみ学習する例
labels = input_ids.clone()
labels[:, :8] = config.ignore_index

out = model(images=images, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
loss = out["loss"]
logits = out["logits"]

# 生成
prompt = torch.full((2, 1), config.bos_token_id, dtype=torch.long)
generated = model.generate(images=images, input_ids=prompt, max_new_tokens=16)
print(logits.shape, generated.shape)
```

## 実行

```bash
python demo.py
```

## 注意

- この実装は学習・理解用の最小構成です。
- 実運用では、事前学習済み Vision Encoder / LLM、KV cache、混合精度、より厳密なパディング処理、学習済みトークナイザなどが必要です。
