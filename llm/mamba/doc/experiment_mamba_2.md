これまでの検討内容を、**目的別に整理**してまとめます。

---

## 1. 全体の結論

| 項目 | 結論 |
|------|------|
| Mamba-2をColabで学習・推論は可能か | **可能**。ただしT4（16GB）ではスクラッチ事前学習は非現実的 |
| 現実的なアプローチ | **LoRAファインチューニング**（既存重みをベースに、ごく一部のパラメータだけ更新） |
| 推奨モデルサイズ | **370M**（130Mは軽すぎ、1.3B以上はT4では厳しい） |
| 推定学習時間 | 数万サンプルのデータセットで **1〜5時間**（スクラッチの十数時間と比べて大幅短縮） |

---

## 2. 環境構築（Google Colab / T4）

### ライブラリのインストール
```python
# PyTorchはColab標準のCUDAバージョンに合わせる（互換性に注意）
!pip install causal-conv1d --no-build-isolation
!pip install mamba-ssm --no-build-isolation
!pip install accelerate datasets transformers peft trl
```

### 重要な注意点
- `mamba-ssm` と `causal-conv1d` が正しく入らないと、**「Slow Path」**が使われて**数倍〜十数倍遅くなる**
- T4は **bf16非対応** なので `fp16=True` を使う
- インストール後に `selective_scan_cuda` がimportできるか確認する

---

## 3. 使える既存モデル（重み）

| モデルID | サイズ | T4での可否 | 備考 |
|---------|--------|-----------|------|
| `state-spaces/mamba2-130m` | 130M | 余裕あり | フルファインチューニングも可能 |
| `state-spaces/mamba2-370m` | 370M | **LoRAで推奨** | 性能と速度のバランスが最良 |
| `AntonV/mamba2-130m-hf` | 130M | 余裕あり | HuggingFace Transformers互換の変換版 |
| `AntonV/mamba2-370m-hf` | 370M | **LoRAで推奨** | `AutoModelForCausalLM` でそのまま読み込める |
| `mistralai/Mamba-Codestral-7B-v0.1` | 7B | QLoRA必須 | T4では4bit量子化が必要で厳しい |

**推奨**: `AntonV/mamba2-370m-hf`（Transformers互換で扱いやすい）

---

## 4. ファインチューニングで獲得できる能力とデータセット

Mamba-2のベースモデルはThe Pile（英語の大規模コーパス）で事前学習済みです。ファインチューニングにより以下の能力を付加できます。

| タスク | ファインチューニング後の能力 | 推奨データセット |
|--------|---------------------------|---------------|
| **指示追従** | 命令に従って回答する | `xP3`（多言語指示データ）、`Alpaca`、`Dolly` |
| **対話・チャット** | 会話形式で応答する | `LIMA`、`OpenAssistant` |
| **数学推論** | 数学問題を解く | `Orca-Math-dataset`（200K例の合成数学問題） |
| **コード生成** | Python等のコードを書く | `Vezora/CodeTester`（143K Python Q&A） |
| **関数呼び出し** | API呼び出し形式を学習 | `Liadmagen/glaive-function-calling-v2-messages` |
| **日本語適応** | 日本語の文脈理解・生成を改善 | `wiki40b-ja`、`llm-jp-corpus` |
| **ドメイン特化** | 医学・法律等の専門分野 | 各分野の専門コーパス |

---

## 5. T4向けLoRAファインチューニングの設定

### Mamba-2特有のLoRAターゲット
Transformerとは異なり、以下のモジュールをターゲットにする必要があります。

```python
target_modules=["x_proj", "in_proj", "out_proj", "embeddings"]
```

### 推奨ハイパーパラメータ

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, TaskType
from trl import SFTTrainer, SFTConfig

# モデル読み込み
model_id = "AntonV/mamba2-370m-hf"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# パディング設定（必須）
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

# LoRA設定
lora_config = LoraConfig(
    r=8,                          # T4では8が安全。余裕があれば16
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["x_proj", "in_proj", "out_proj", "embeddings"],
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

# 学習設定
training_args = SFTConfig(
    output_dir="./mamba2-370m-lora",
    dataset_text_field="quote",      # データセットのテキスト列名に合わせる
    num_train_epochs=3,
    per_device_train_batch_size=2,   # T4では2が限界
    gradient_accumulation_steps=8,   # 実効バッチサイズ16
    learning_rate=2e-4,
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,                       # T4はbf16非対応
    gradient_checkpointing=True,     # メモリ節約必須
    max_seq_length=512,            # T4では512推奨
)

# 学習実行
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,
    tokenizer=tokenizer,
)
trainer.train()
trainer.save_model("./mamba2-370m-lora-adapter")
```

---

## 6. 学習時間短縮の工夫（優先度順）

| 優先度 | 工夫 | 効果 |
|--------|------|------|
| **1** | **ファインチューニングに切り替える**（LoRA） | 学習パラメータ1%以下。時間を1/10以下に |
| **2** | **Fast Pathを確実に使う**（mamba-ssm / causal-conv1d） | 数倍〜十数倍速くなる |
| **3** | **torch.compile(model, mode="reduce-overhead")** | 約20%高速化 |
| **4** | **fp16混合精度**（T4ではbf16不可） | 2〜3倍速く、メモリも節約 |
| **5** | **バッチサイズ最大化、勾配累積最小化** | GPU利用率向上 |
| **6** | **データ前処理の並列化・キャッシュ** | データボトルネック解消 |
| **7** | **学習データ・ステップ数を絞る** | トータル時間の短縮 |

---

## 7. T4でのVRAM目安

| 構成 | 推定VRAM |
|------|---------|
| 370M + LoRA(r=8) + fp16 + seq=512 | 8〜10GB |
| 370M + LoRA(r=16) + fp16 + seq=512 | 10〜12GB |
| 370M + LoRA(r=8) + fp16 + seq=1024 | 12〜14GB（ギリギリ） |

---

## 8. 学習後の推論

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

# ベースモデル + LoRAアダプタ読み込み
base_model = AutoModelForCausalLM.from_pretrained(
    "AntonV/mamba2-370m-hf",
    torch_dtype=torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, "./mamba2-370m-lora-adapter")
tokenizer = AutoTokenizer.from_pretrained("AntonV/mamba2-370m-hf")

# 生成
model.eval()
prompt = "人工知能の未来について"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.8,
        top_k=50,
        do_sample=True,
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

---

## 9. 現実的な進め方（推奨フロー）

```
1. ColabでT4ランタイムを起動
   ↓
2. mamba-ssm / causal-conv1d をインストール（Fast Path確認）
   ↓
3. AntonV/mamba2-370m-hf を読み込み
   ↓
4. 用途に応じたデータセットを選ぶ（数万〜十万サンプル程度）
   ↓
5. LoRA(r=8) + fp16 + gradient_checkpointing でファインチューニング
   ↓
6. 1〜5時間で学習完了 → LoRAアダプタ保存
   ↓
7. 推論テスト → 必要に応じてr=16やデータ追加で再学習
```

