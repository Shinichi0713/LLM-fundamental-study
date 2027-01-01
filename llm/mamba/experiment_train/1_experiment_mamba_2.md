昨年、Transformerに代わるアーキテクチャとして案出されたMambaについて情報をまとめました。
ですが、実際にMambaを未だ使ってません。

また、どの程度のポテンシャルがあるか未知です。

そこで[Mamba](https://yoshishinnze.hatenablog.com/entry/2026/01/25/182406)の系列である[Mamba-2](https://yoshishinnze.hatenablog.com/entry/2026/03/12/000000)を取り上げて、実験を行っていきます。
今回はまずは実験の企画を行います。

## そもそもMamaba-2とは

Mamba-2は、**Transformerの「Attention」と、制御理論で使われる「状態空間モデル（SSM）」という2つの世界を、1つの数学的フレームワークでつなぎ合わせた**のが最大の特徴です。

### コア概念

Mamba-2は、**「過去の情報を『要約メモ（状態）』として圧縮して持ち歩き、新しい入力が来るたびにメモを更新する」** 仕組みのモデルです。Transformerが「過去のすべての単語同士の関係を毎回全部計算する」のに対し、Mamba-2は「状態」という小さな記憶領域だけを更新することで、同じ予測をはるかに少ない計算量で行います。

### 直感的な比喩：会議の議事録 vs. 要約メモ

|                      | Transformer（GPT等）                                                 | Mamba-2                                                                  |
| -------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| **比喩**       | 会議のたびに、**過去のすべての発言の議事録を毎回全部読み直す** | **今までの要約メモだけを見て、新しい発言を聞いたらメモを更新する** |
| **計算量**     | 文章が長くなると計算量が**2乗**に増える                        | 文章が長くなっても計算量が**比例**でしか増えない                   |
| **記憶の仕方** | すべての過去の単語をそのまま参照できる                               | 過去を「状態」という固定サイズのベクトルに圧縮して記憶する               |

この比喩の限界として、Mamba-2の「メモ」は**圧縮**なので、Transformerのように「1000文字前のこの単語を正確に引用する」という作業は、設計上やや苦手です。しかし、その代わりに**圧倒的に速く、長い文章を処理できます**。

### Mamba-2の仕組み

#### ステップ1：状態空間モデル（SSM）の基本

Mamba-2の土台にある「状態空間モデル」は、制御工学やロボット工学で使われてきた考え方です。

連続時間では、次のような微分方程式で表されます。

```
x'(t) = A · x(t) + B · u(t)   ← 「状態x」を時間変化させるルール
y(t)  = C · x(t)              ← 「状態x」から出力yを作る
```

- `u(t)`：入力（今の単語の意味ベクトル）
- `x(t)`：**状態**（過去の文脈を圧縮した「要約メモ」）
- `y(t)`：出力（次に予測すべき情報）
- `A, B, C`：変換のルール（モデルが学習するパラメータ）

これをコンピュータで扱うために**離散化**し、以下のように書き換えます。

```
x_t = Ᾱ · x_{t-1} + B̄ · u_t   ← 前の状態と今の入力から、新しい状態を作る
y_t = C · x_t                   ← 今の状態から出力を作る
```

つまり、**「前のメモ + 今の入力 → 新しいメモ → 出力」** という再帰的な流れです。

#### ステップ2：Mambaの「選択性」

初代Mambaの大きな改良点は、**B, C, Δ（時間ステップ）を「入力に応じて変える」** ことでした。

従来のSSM（S4など）では、`A, B, C` は入力に関係なく固定されていました。これは「どんな話題でも同じルールでメモを更新する」ようなものです。

Mambaでは、**「今の入力が重要ならメモを大きく書き換え、無視してもいいならほとんど変えない」** という**選択的な更新**ができるようになりました。これが「Selective SSM」と呼ばれる所以です。

```
Δ_t = f(入力_t)   ← この入力にどれだけ注意を払うか
B_t = g(入力_t)   ← この入力のどの情報をメモに記録するか
C_t = h(入力_t)   ← 状態のどの部分を出力に使うか
```

#### ステップ3：Mamba-2の「状態空間双対性（SSD）」

Mamba-2の本質的な進化は、**「SSMの計算とAttentionの計算は、実は同じ行列計算の2つの見方に過ぎない」** ということを数学的に証明した点です。

論文では、この関係を**半可分行列（semiseparable matrix）** という行列の性質を使って示しています。

具体的には、系列全体の入出力関係を1つの大きな行列で表したとき：

- **Attentionの見方**：この行列を「すべての要素同士を直接計算する」二次形式で扱う
- **SSMの見方**：この行列を「低次元の状態を再帰的に更新する」線形形式で扱う

Mamba-2は、この**同じ行列を「ブロック分解」して計算する新しいアルゴリズム（SSDアルゴリズム）** を開発しました。これにより：

- **短い部分系列**はAttention風に並列計算（GPUを効率的に使う）
- **長い系列全体**はSSM風に再帰計算（メモリを節約）

という**両方の良いとこ取り**が可能になりました。

#### ステップ4：アーキテクチャの改良

Mamba-2では、理論的なつながりを活かして、Transformerで確立された技術をSSMに移植しています。

- **Multi-Head構造の導入**：Transformerの「複数のAttention Head」と同様に、Mamba-2も複数の「SSM Head」を持つようになり、表現力が向上しました。
- **テンソル並列性（Tensor Parallelism）**：複数GPUにモデルを分割して学習する際、Mamba-2はより効率的に分割できます。
- **並列投影**：入力に対するすべての変換をブロックの先頭で一括して行い、計算の無駄を減らしています。

### Transformerとの違いと、どちらが得意なのか

|                              | Transformer                          | Mamba-2                                              |
| ---------------------------- | ------------------------------------ | ---------------------------------------------------- |
| **計算量（学習時）**   | 系列長の2乗 O(L²)                   | **系列長に比例 O(L)**                          |
| **計算量（推論時）**   | 過去のKVキャッシュを線形に保持       | **固定サイズの状態のみ O(1)**                  |
| **長文処理**           | 長くなると遅く・重くなる             | **長くても速く・軽い**                         |
| **正確な参照**         | 過去の任意のトークンを直接参照できる | 状態圧縮なので、**細かい参照は設計上やや苦手** |
| **ハードウェア最適化** | FlashAttention等で成熟               | SSDカーネルで追いつきつつある                        |

Mamba-2は、**「長い文章を速く処理したい」「推論時のメモリを極限まで減らしたい」** 場面で特に強みを発揮します。一方、短い文章（数百トークン以内）では、最適化されたTransformer（FlashAttention等）と互角か、やや劣る場合もあります。

![1798761735201](image/experiment_mamba_2/1798761735201.png)

## 全体の方向性検討

今回もGoogle Colabで実験を行います。
実験を行う上での検討内容について整理すると以下のようになります。
まあ、すぐに終わるわけではありませんね(笑)

| 項目                               | 結論                                                                                   |
| ---------------------------------- | -------------------------------------------------------------------------------------- |
| Mamba-2をColabで学習・推論は可能か | **可能**。ただしT4（16GB）ではスクラッチ事前学習は非現実的                       |
| 現実的なアプローチ                 | **LoRAファインチューニング**（既存重みをベースに、ごく一部のパラメータだけ更新） |
| 推奨モデルサイズ                   | **370M**（130Mは軽すぎ、1.3B以上はT4では厳しい）                                 |
| 推定学習時間                       | 数万サンプルのデータセットで**1〜5時間**（スクラッチの十数時間と比べて大幅短縮） |

## 環境構築（Google Colab / T4）

今回実験を行う環境について検討しました。
まず、Google ColabのT4の環境で学習させるということにフォーカスを絞っています。

### ライブラリのインストール

今回の環境構築で使うパッケージと、それぞれの**使う意図**をまとめます。

| パッケージ        | 主な役割                | 今回の目的                                 |
| ----------------- | ----------------------- | ------------------------------------------ |
| `mamba-ssm`     | Mamba-2専用CUDAカーネル | **学習を速くする**（Fast Path）      |
| `causal-conv1d` | 因果畳み込みの高速化    | **Fast Pathを有効化する**            |
| `transformers`  | モデル読み込み・Trainer | **Mamba-2を標準APIで扱う**           |
| `peft`          | LoRAアダプタ            | **T4のVRAM内で学習する**             |
| `trl`           | SFTTrainer              | **ファインチューニングを簡潔に書く** |
| `datasets`      | データセット読み込み    | **日本語Wikipediaを取得する**        |
| `accelerate`    | GPU管理・混合精度       | **VRAMを効率的に使う**               |
| `torch`         | 計算基盤                | **モデルを動かす土台**               |

#### パッケージ一覧と意図

##### 1. `mamba-ssm`

**意図：Mamba-2の「Fast Path（高速CUDAカーネル）」を使うため**

Mamba-2の計算を高速化するCUDAカーネル（`selective_scan_cuda` 等）が含まれています。これがないとPyTorchのみの「Slow Path」が使われて**数倍〜十数倍遅くなります**。今回の学習時間短縮に不可欠です。

##### 2. `causal-conv1d`

**意図：Mamba-2ブロック内の因果畳み込み層を高速化するため**

Mamba-2の各ブロックに含まれる「1次元因果畳み込み」を効率的に実行するライブラリです。`mamba-ssm` とセットで使い、Fast Pathを有効化するために必要です。

##### 3. `transformers`（Hugging Face）

**意図：Mamba-2モデルを標準的なAPIで読み込み・学習・推論するため**

`AutoModelForCausalLM.from_pretrained()` で `AntonV/mamba2-370m-hf` を読み込み、`Trainer` で学習ループを回します。Mamba-2固有の複雑なコードを自前で書かずに、Transformerと同じ使い方ができます。

##### 4. `peft`

**意図：LoRAで「ごく一部のパラメータだけ学習」するため**

T4の16GB VRAMに収めつつ、370Mモデルをファインチューニングするために**LoRAアダプタ**を追加します。`LoraConfig` と `get_peft_model` で、学習対象を全体の約1%以下に絞ります。

##### 5. `trl`（Transformers Reinforcement Learning）

**意図：SFTTrainerで簡潔に教師ありファインチューニングするため**

`SFTTrainer`（Supervised Fine-Tuning Trainer）を使うことで、データセットのテキスト列を指定するだけで、因果言語モデリング用の学習を簡潔に実行できます。自前で損失関数やデータ整形を書く手間を省けます。

##### 6. `datasets`（Hugging Face）

**意図：日本語Wikipedia（`wiki40b-ja`）を簡単に読み込むため**

`load_dataset("range3/wiki40b-ja")` でストリーミング読み込みし、必要な件数だけ取得・前処理します。大規模データセットをローカルにダウンロードしなくても扱えます。

##### 7. `accelerate`

**意図：GPUメモリの効率的な管理と分散学習の補助のため**

`transformers` の `Trainer` と連携し、自動的にGPUへのモデル配置や勾配累積、混合精度（fp16）の管理を行います。特にT4の限られたVRAMを効率よく使うために役立ちます。

##### 8. `torch`（PyTorch）

**意図：深層学習の基盤フレームワークとして動作させるため**

モデルのテンソル演算、GPUへの転送、`torch.compile` による高速化、推論時の `generate()` など、すべての計算の土台です。T4に合わせてCUDA 12.1対応のバージョンを使います。

### 使える既存モデル

公開されている重みは以下の通りです。

| モデルID                              | サイズ | T4での可否           | 備考                                          |
| ------------------------------------- | ------ | -------------------- | --------------------------------------------- |
| `state-spaces/mamba2-130m`          | 130M   | 余裕あり             | フルファインチューニングも可能                |
| `state-spaces/mamba2-370m`          | 370M   | **LoRAで推奨** | 性能と速度のバランスが最良                    |
| `AntonV/mamba2-130m-hf`             | 130M   | 余裕あり             | HuggingFace Transformers互換の変換版          |
| `AntonV/mamba2-370m-hf`             | 370M   | **LoRAで推奨** | `AutoModelForCausalLM` でそのまま読み込める |
| `mistralai/Mamba-Codestral-7B-v0.1` | 7B     | QLoRA必須            | T4では4bit量子化が必要で厳しい                |

### T4でのVRAM目安

学習させるとなると1Bクラスは難しいでしょう。
このため、 `AntonV/mamba2-370m-hf`（Transformers互換で扱いやすい）をチョイスします。

| 構成                               | 推定VRAM             |
| ---------------------------------- | -------------------- |
| 370M + LoRA(r=8) + fp16 + seq=512  | 8〜10GB              |
| 370M + LoRA(r=16) + fp16 + seq=512 | 10〜12GB             |
| 370M + LoRA(r=8) + fp16 + seq=1024 | 12〜14GB（ギリギリ） |

## ファインチューニングで獲得できる能力とデータセット

チョイスしたMamba-2のベースモデル(重み)はThe Pile（英語の大規模コーパス）で事前学習済みです。ファインチューニングにより以下のような能力を付加できます。

| タスク                   | ファインチューニング後の能力 | 推奨データセット                                   |
| ------------------------ | ---------------------------- | -------------------------------------------------- |
| **指示追従**       | 命令に従って回答する         | `xP3`（多言語指示データ）、`Alpaca`、`Dolly` |
| **対話・チャット** | 会話形式で応答する           | `LIMA`、`OpenAssistant`                        |
| **数学推論**       | 数学問題を解く               | `Orca-Math-dataset`（200K例の合成数学問題）      |
| **コード生成**     | Python等のコードを書く       | `Vezora/CodeTester`（143K Python Q&A）           |
| **関数呼び出し**   | API呼び出し形式を学習        | `Liadmagen/glaive-function-calling-v2-messages`  |
| **日本語適応**     | 日本語の文脈理解・生成を改善 | `wiki40b-ja`、`llm-jp-corpus`                  |
| **ドメイン特化**   | 医学・法律等の専門分野       | 各分野の専門コーパス                               |

この中でも明らかな違いを体感できるという面では日本語適応が良いかしらと考えています。

## T4向けLoRAファインチューニングの設定

実際に学習させるイメージを描いてみます。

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

### 学習時間短縮の工夫

| 優先度      | 工夫                                                         | 効果                                   |
| ----------- | ------------------------------------------------------------ | -------------------------------------- |
| **1** | **ファインチューニングに切り替える**（LoRA）           | 学習パラメータ1%以下。時間を1/10以下に |
| **2** | **Fast Pathを確実に使う**（mamba-ssm / causal-conv1d） | 数倍〜十数倍速くなる                   |
| **3** | **torch.compile(model, mode="reduce-overhead")**       | 約20%高速化                            |
| **4** | **fp16混合精度**（T4ではbf16不可）                     | 2〜3倍速く、メモリも節約               |
| **5** | **バッチサイズ最大化、勾配累積最小化**                 | GPU利用率向上                          |
| **6** | **データ前処理の並列化・キャッシュ**                   | データボトルネック解消                 |
| **7** | **学習データ・ステップ数を絞る**                       | トータル時間の短縮                     |

### 学習後の推論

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

## 検討した進め方

以下の流れで進めていこうと思います。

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

## 総括

今回検討した実験について整理します。

### 方針

英語コーパス（The Pile）で事前学習された **Mamba-2（370M）** に対し、**日本語WikipediaでLoRAファインチューニング**を行い、日本語生成能力を獲得できることを検証する。

### 環境

- **Google Colab / NVIDIA T4 GPU**（VRAM 16GB）
- T4の制約を考慮し、`fp16` 混合精度・`gradient_checkpointing`・LoRA（r=8）でメモリと学習時間を最適化

### 使用モデル

- **`AntonV/mamba2-370m-hf`**（HuggingFace Transformers互換のMamba-2 370M）
- 英語しか理解できない状態から出発し、日本語適応後の変化をBefore/Afterで比較

### データセット

- **`range3/wiki40b-ja`**（日本語Wikipedia）
- ストリーミングで約5,000件を使用し、1epoch・数時間で完了させる規模に絞る

### 検証方法

1. **学習前**：日本語プロンプト（「人工知能とは」「東京は」等）で生成テスト → 英語や無関係な出力が出ることを確認
2. **学習後**：同じプロンプトで生成テスト → 日本語文脈に沿った出力が出ることを確認

### 技術的な工夫

- `mamba-ssm` + `causal-conv1d` でFast Pathを有効化（Slow Pathの数倍遅化を回避）
- LoRAターゲットをMamba-2特有の `["x_proj", "in_proj", "out_proj", "embeddings"]` に設定
- `torch.compile`・データ前処理の並列化・サンプル数の絞り込みで、T4上で現実的な時間内に完了

一言でまとめると、**「T4の限られたリソースで、英語Mamba-2をLoRAファインチューニングにより日本語化し、その適応効果をBefore/Afterで実証する実験」** です。
