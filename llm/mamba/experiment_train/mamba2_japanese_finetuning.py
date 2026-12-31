
# ============================================================
# Mamba-2 日本語ファインチューニング - Google Colab (T4) 用
# ============================================================
# 英語事前学習済みMamba-2を日本語wikiでLoRAファインチューニングし、
# 日本語生成能力を獲得できることを確認する

# --------------------------------------------------------
# セル1: 環境構築・ライブラリインストール
# --------------------------------------------------------
!pip install -q causal-conv1d --no-build-isolation
!pip install -q mamba-ssm --no-build-isolation
!pip install -q accelerate datasets transformers peft trl
!pip install -q fugashi ipadic  # 日本語トークナイザー用（必要に応じて）

# --------------------------------------------------------
# セル2: インポート
# --------------------------------------------------------
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import load_dataset
import json

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# --------------------------------------------------------
# セル3: Fast Path（CUDAカーネル）の確認
# --------------------------------------------------------
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_cuda
    from causal_conv1d import causal_conv1d_fn
    print("✓ Fast Path使用可能: mamba-ssm + causal-conv1d が正しくインストールされています")
except ImportError as e:
    print(f"⚠ Fast Path不可: {e}")
    print("  → Slow Pathが使われます（数倍遅くなります）")

# --------------------------------------------------------
# セル4: モデル・トークナイザーのロード
# --------------------------------------------------------
# AntonV/mamba2-370m-hf: HuggingFace Transformers互換の変換版（推奨）
MODEL_ID = "AntonV/mamba2-370m-hf"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Mamba-2にはpad_tokenがない場合があるので設定
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,  # T4はbf16非対応なのでfp16
    device_map="auto",
)

# モデルconfigにもpad_token_idを設定
model.config.pad_token_id = tokenizer.pad_token_id

# パラメータ数の確認
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"総パラメータ数: {total_params:,} ({total_params/1e6:.1f}M)")
print(f"学習可能パラメータ数: {trainable_params:,} ({trainable_params/1e6:.1f}M)")

# --------------------------------------------------------
# セル5: ファインチューニング前の日本語生成テスト（ベースライン）
# --------------------------------------------------------
model.eval()

test_prompts = [
    "人工知能とは",
    "日本の首都は",
    "東京は",
    "寿司は",
]

print("=== ファインチューニング前の日本語生成 ===")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.8,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n入力: {prompt}")
    print(f"出力: {generated}")

# --------------------------------------------------------
# セル6: LoRA設定
# --------------------------------------------------------
# Mamba-2特有のターゲットモジュール
lora_config = LoraConfig(
    r=8,                          # T4では8が安全
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["x_proj", "in_proj", "out_proj", "embeddings"],
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# --------------------------------------------------------
# セル7: 日本語データセットの準備
# --------------------------------------------------------
# wiki40b-ja: 日本語Wikipedia（比較的整備されている）
print("\n日本語データセットを読み込み中...")
dataset = load_dataset("range3/wiki40b-ja", split="train", streaming=True)

# ストリーミングなので、最初のN件を取得
def take_n_examples(dataset, n=5000):
    examples = []
    for i, example in enumerate(dataset):
        if i >= n:
            break
        examples.append(example)
    return examples

raw_examples = take_n_examples(dataset, n=5000)
print(f"取得したサンプル数: {len(raw_examples)}")
print(f"例: {raw_examples[0]['text'][:200]}...")

# データセットをHuggingFace Dataset形式に変換
from datasets import Dataset

texts = [ex["text"] for ex in raw_examples]
hf_dataset = Dataset.from_dict({"text": texts})

# --------------------------------------------------------
# セル8: トークン化
# --------------------------------------------------------
def tokenize_function(examples):
    # テキストをトークン化（因果言語モデリング用）
    result = tokenizer(
        examples["text"],
        truncation=True,
        max_length=256,  # T4では256〜512が安全
        padding="max_length",
    )
    # 因果LM用にinput_idsをlabelsとしても使う
    result["labels"] = result["input_ids"].copy()
    return result

print("\nトークン化中...")
tokenized_dataset = hf_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    num_proc=2,
)
print(f"トークン化後のサンプル数: {len(tokenized_dataset)}")

# --------------------------------------------------------
# セル9: 学習設定
# --------------------------------------------------------
training_args = TrainingArguments(
    output_dir="./mamba2-japanese-lora",
    overwrite_output_dir=True,
    num_train_epochs=1,               # まず1epochで試す
    per_device_train_batch_size=2,    # T4では2が限界
    gradient_accumulation_steps=8,    # 実効バッチサイズ16
    learning_rate=2e-4,
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,                        # T4はbf16非対応
    gradient_checkpointing=True,      # メモリ節約必須
    report_to="none",                 # wandb等を使わない場合
    dataloader_num_workers=2,
    remove_unused_columns=False,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # 因果言語モデリング
)

# --------------------------------------------------------
# セル10: 学習実行
# --------------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

print("\n=== 学習開始 ===")
trainer.train()

# --------------------------------------------------------
# セル11: モデルの保存
# --------------------------------------------------------
# LoRAアダプタのみ保存（軽量）
adapter_path = "./mamba2-japanese-lora-adapter"
trainer.save_model(adapter_path)
print(f"\nLoRAアダプタを保存しました: {adapter_path}")

# --------------------------------------------------------
# セル12: ファインチューニング後の日本語生成テスト
# --------------------------------------------------------
model.eval()

print("\n=== ファインチューニング後の日本語生成 ===")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.8,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n入力: {prompt}")
    print(f"出力: {generated}")

# --------------------------------------------------------
# セル13: 追加テスト（日本語の知識・文脈理解）
# --------------------------------------------------------
additional_prompts = [
    "富士山は",
    "桜の花は",
    "日本の伝統的な食文化には",
    "夏祭りでは",
]

print("\n=== 追加テスト ===")
for prompt in additional_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=40,
            temperature=0.8,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n入力: {prompt}")
    print(f"出力: {generated}")

print("\n✓ 完了!")
