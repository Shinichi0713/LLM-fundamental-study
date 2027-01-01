---
title: "LoRAとは？仕組みから学習・推論までをPythonで理解する"
emoji: "🧠"
type: "tech" # tech: 技術記事 / idea: アイデア記事
topics: ["llm", "transformer", "attention", "lora"]
published: true
---

## はじめに

最近、大規模言語モデル（LLM）を自分の用途に合わせてカスタマイズする方法として、**LoRA（Low-Rank Adaptation）** という技術をよく見かけるようになりました。

LoRAを使うと、数十億〜数百億ものパラメータを持つ大規模言語モデルに対して、モデル全体を再学習することなく、比較的少ない計算リソースで追加学習を行うことができます。

例えば、次のような用途が考えられます。

- 一般的なLLMに、特定の業界の専門知識を学習させたい
- 社内文書に合わせた回答ができるようにしたい
- 特定の文章形式や回答スタイルを覚えさせたい
- 独自のデータセットを使ってモデルをカスタマイズしたい

しかし、初めてLoRAに触れると、次のような疑問が出てくるのではないでしょうか。

- LoRAとは、そもそも何をしている技術なのか？
- なぜモデル全体を学習しなくてもよいのか？
- 追加学習した情報は、どこに保存されるのか？
- 学習したLoRAを使うときには、どうやって元のモデルと組み合わせるのか？

この記事では、LoRAを初めて扱う人を対象に、基本的な仕組みからPythonでの学習・推論方法までを順番に説明します。

なお、この記事ではLLMを対象としたLoRAを扱います。



## 1. そもそもLoRAとは？

LoRAとは、**Low-Rank Adaptation（低ランク適応）** の略称で、学習済みのニューラルネットワークを効率よく追加学習するための手法です。

簡単にいうと、

**学習済みモデルの大部分は変更せず、追加した小さなパラメータだけを学習する技術**

です。

通常、学習済みのLLMを特定の用途に合わせて追加学習する場合、モデルが持つ大量のパラメータを更新します。

例えば、10億個のパラメータを持つモデルであれば、その10億個のパラメータを学習によって更新することになります。

この方法をフルファインチューニング（Full Fine-Tuning）と呼びます。

しかし、モデルが大きくなるほど、次のような問題が発生します。

- 大量のGPUメモリが必要になる
- 学習に時間がかかる
- 学習済みモデルを用途ごとに保存するとストレージを圧迫する
- 複数の用途に対応するモデルを管理しにくい

そこで登場するのがLoRAです。

LoRAでは、元のモデルのパラメータを固定し、追加した小さなパラメータだけを学習します。

そのため、モデル全体を再学習する場合と比較して、学習対象のパラメータ数を大幅に削減できます。

### フルファインチューニングとLoRAの違い

イメージとしては次のようになります。

**フルファインチューニング**

```text
学習済みモデル
      |
      v
  全パラメータ
      |
      v
   全体を学習
      |
      v
ファインチューニング済みモデル
```

**LoRA**

```text
              学習済みモデル
                    |
             パラメータを固定
                    |
                    +
                    |
              LoRAパラメータ
                    |
                ここだけ学習
                    |
                    v
              学習済みLoRA
```

LoRAでは、元のモデルを変更せずに、追加したLoRAパラメータだけを学習します。

そのため、元のモデルを共通化しながら、用途ごとに異なるLoRAを用意することができます。

例えば、次のような構成です。

```text
                 共通のLLM
                    |
          +++
          |         |         |
        LoRA-A    LoRA-B    LoRA-C
          |         |         |
        技術文書    契約書     問い合わせ
        対応       対応       対応
```

このように、用途ごとにLoRAを切り替えることで、同じベースモデルを異なる目的に適応させることができます。



## 2. LoRAの仕組みを理解する

ここからは、LoRAがどのような仕組みで動作しているのかを説明します。

少し数式が登場しますが、難しく考える必要はありません。

### 2.1 ニューラルネットワークの重みとは？

まず、ニューラルネットワークでは、入力されたデータに対して重み（Weight）を使った計算を行います。

例えば、ある層で次のような計算を行うとします。

$$
y = Wx
$$

- $x$：入力データ
- $W$：重み行列
- $y$：出力データ

ここで、$W$ がモデルの学習によって調整されるパラメータです。

LLMでは、このような重み行列が大量に存在しています。

フルファインチューニングでは、この重み行列 $W$ そのものを更新します。

一方、LoRAでは、元の重み行列 $W$ は変更せず、追加の更新量 $\Delta W$ を学習します。

つまり、計算式は次のようになります。

$$
y = (W + \Delta W)x
$$

ここがLoRAの基本的な考え方です。

### 2.2 更新量を小さな行列に分解する

では、追加の更新量である $\Delta W$ は、どのように学習するのでしょうか？

ここで登場するのが「低ランク分解」です。

通常、大きな重み行列をそのまま学習すると、多くのパラメータが必要になります。

そこでLoRAでは、更新量 $\Delta W$ を2つの小さな行列の積で表現します。

$$
\Delta W = BA
$$

それぞれの行列は次のような形になります。

$$
W \in \mathbb{R}^{d \times k}
$$

$$
A \in \mathbb{R}^{r \times k}
$$

$$
B \in \mathbb{R}^{d \times r}
$$

したがって、

$$
BA \in \mathbb{R}^{d \times k}
$$

となり、元の重み行列 $W$ と同じ形になります。

ここで重要なのが、$r$ という値です。

これを**rank（ランク）**と呼びます。

LoRAでは、通常、次のような関係になります。

$$
r \ll k,\quad r \ll d
$$

つまり、元の重み行列のサイズに対して、非常に小さなランクを設定します。

その結果、学習するパラメータ数を大幅に減らせるのです。

### 2.3 数字で考えてみる

具体的な数字で比較してみましょう。

例えば、元の重み行列が次のサイズだったとします。

$$
W \in \mathbb{R}^{4096 \times 4096}
$$

この場合、元の重み行列のパラメータ数は、

$$
4096 \times 4096 = 16{,}777{,}216
$$

となります。

一方、LoRAでランク $r = 8$ を設定すると、次の2つの行列を学習します。

$$
A \in \mathbb{R}^{8 \times 4096}
$$

$$
B \in \mathbb{R}^{4096 \times 8}
$$

学習対象のパラメータ数は、

$$
\begin{aligned}
8 \times 4096 + 4096 \times 8 &= 32{,}768 + 32{,}768 \\
&= 65{,}536
\end{aligned}
$$

となります。

比較すると次のようになります。

| 項目        | パラメータ数     |
|  | - |
| 元の重み行列    | 16,777,216 |
| LoRAの追加行列 | 65,536     |

**約256分の1のパラメータ数**で、元の重み行列に対する更新量を表現できます。

これがLoRAによって学習対象のパラメータを削減できる理由です。

もちろん、これは1つの重み行列にLoRAを適用した場合の例です。実際のLLMでは、複数の層や複数の重み行列にLoRAを適用します。

### 2.4 LoRAの計算イメージ

LoRAの計算は、次のようになります。

```text
             入力 x
                |
         +++
         |             |
         v             v
     元の重み W      LoRAのA
         |             |
         |             v
         |           LoRAのB
         |             |
         v             v
       Wx            BAx
         |             |
         +++
                |
                v
             Wx + BAx
                |
                v
               出力
```

実際には、LoRAの更新量にスケーリング係数を適用します。

一般的なLoRAでは、次の式になります。

$$
y = Wx + \frac{\alpha}{r}BAx
$$

- $W$：学習済みモデルの重み
- $A$、$B$：LoRAで学習する行列
- $r$：LoRAのランク
- $\alpha$：LoRAのスケーリング係数

このように、元のモデルの出力に対してLoRAによる追加の出力を加算することで、モデルの振る舞いを変化させています。

なお、一般的な初期化では、$A$ をランダムに初期化し、$B$ をゼロで初期化することで、学習開始時点では追加の更新量がゼロになるようにしています。

そのため、最初は元のモデルと同じ動作から学習を開始できます。



## 3. LoRAはLLMのどこに適用されるのか？

LoRAの基本的な仕組みは理解できたと思います。

では、LLMのどの部分にLoRAを適用するのでしょうか？

一般的には、TransformerのAttention（アテンション）層に適用します。

TransformerのAttentionでは、入力された情報から次の3つの情報を計算します。

- Query（Q）
- Key（K）
- Value（V）

それぞれに対して重み行列が存在します。

例えば、次のような計算です。

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

LoRAでは、これらの重み行列に対して追加の更新量を加えることができます。

例えば、QueryとValueにLoRAを適用する場合は、次のようになります。

$$
Q = X(W_Q + \Delta W_Q)
$$

$$
V = X(W_V + \Delta W_V)
$$

Keyについては元の重みをそのまま使用します。

もちろん、Query、Key、Valueのすべてに適用することもできますし、Attention以外の層に適用することも可能です。

どの層にLoRAを適用するかは、モデルの構造や学習目的によって決めます。

Hugging FaceのPEFTでは、`target_modules` という設定で適用対象を指定します。



## 4. LoRAの学習から推論までの流れ

ここからは、実際にLoRAを使用する場合の流れを説明します。

LoRAを使う場合、大きく分けて次の3つの工程があります。

1. ベースモデルを準備する
2. LoRAを追加して学習する
3. 学習したLoRAをベースモデルに適用して推論する

全体の流れは次のとおりです。

```text
       ベースモデル
             |
             |
       学習データ
             |
             v
       LoRAを追加
             |
             v
        LoRA学習
             |
             v
       LoRA重みを保存
             |
             |
       +--+--+
       |           |
       v           v
    ベースモデル  LoRA重み
       |           |
       +--+--+
             |
             v
       LoRAを適用
             |
             v
          推論
```

重要なのは、**学習後に保存するのは、基本的にLoRAの追加パラメータだけ**ということです。

そのため、推論時には学習に使用したベースモデルとLoRAの両方が必要になります。



## 5. PythonでLoRAを動かしてみる

それでは、実際にPythonを使ってLoRAを動かしてみましょう。

今回は、Hugging FaceのTransformersとPEFTを使用します。

### 5.1 必要なライブラリをインストールする

まず、必要なライブラリをインストールします。

```bash
pip install torch transformers peft datasets accelerate
```

それぞれの役割は次のとおりです。

| ライブラリ        | 用途             |
|  | -- |
| PyTorch      | ニューラルネットワークの計算 |
| Transformers | LLMの読み込み・推論    |
| PEFT         | LoRAの追加・管理     |
| Datasets     | 学習データの読み込み     |
| Accelerate   | 学習時のデバイス管理     |

GPUを使用する場合は、利用するCUDA環境に対応したPyTorchをインストールしてください。

### 5.2 ベースモデルを読み込む

今回は例として、Hugging Face上の因果言語モデルを使用します。

モデルは用途や利用可能なGPUメモリに応じて変更してください。

```python
import torch

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)
```

ここでは、学習済みのLLMを読み込んでいます。

この段階では、まだLoRAは適用されていません。

### 5.3 LoRAをモデルに追加する

次に、PEFTを使ってLoRAを追加します。

```python
from peft import LoraConfig
from peft import get_peft_model

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "v_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(
    model,
    lora_config
)
```

ここで設定しているパラメータを説明します。

| パラメータ          | 意味                        |
| -- | - |
| r              | LoRAのランク。小さいほど学習パラメータが少ない |
| lora_alpha     | LoRAのスケーリング係数             |
| target_modules | LoRAを適用する層                |
| lora_dropout   | LoRA部分に適用するDropout率       |
| bias           | バイアスを学習対象にするか             |
| task_type      | 対象タスクの種類                  |

今回は `q_proj` と `v_proj` にLoRAを適用しています。

これはQueryとValueに相当する重み行列です。

なお、`target_modules` はモデルによって名称が異なります。必ず使用するモデルの構造を確認してください。

### 5.4 学習対象のパラメータを確認する

LoRAを追加したら、実際にどの程度のパラメータが学習対象になっているかを確認してみましょう。

```python
model.print_trainable_parameters()
```

実行すると、学習可能なパラメータ数とモデル全体のパラメータ数が表示されます。

例えば、次のような情報を確認できます。

```text
trainable params: ...
all params: ...
trainable%: ...
```

ここで学習可能なパラメータが全体の一部になっていることが確認できます。

これがLoRAの特徴です。

### 5.5 学習データを準備する

次に学習データを準備します。

今回は、簡単な文章生成タスクを想定します。

例えば、次のようなデータです。

```json
{"text": "質問：LoRAとは何ですか？\n回答：LoRAは、学習済みモデルの一部に小さな追加パラメータを導入して効率よく追加学習する手法です。"}
{"text": "質問：ファインチューニングとは何ですか？\n回答：事前学習済みモデルを特定のタスクやデータに合わせて追加学習することです。"}
{"text": "質問：Transformerとは何ですか？\n回答：Attention機構を利用して系列データを処理するニューラルネットワークのアーキテクチャです。"}
```

これを `train.jsonl` というファイル名で保存します。

今回は説明を簡単にするため、質問と回答を連結した文章を学習させます。

実際の業務で使用する場合は、目的に応じて学習データの形式や品質を検討する必要があります。

### 5.6 データセットを読み込む

```python
from datasets import load_dataset

dataset = load_dataset(
    "json",
    data_files="train.jsonl"
)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=512
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)
```

これで学習に使用するデータセットが準備できました。

### 5.7 LoRAを学習する

次に、Trainerを使って学習を行います。

```python
from transformers import Trainer
from transformers import TrainingArguments
from transformers import DataCollatorForLanguageModeling

training_args = TrainingArguments(
    output_dir="./lora_output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    fp16=False
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    data_collator=data_collator
)

trainer.train()
```

学習が実行されると、元のモデルの重みは固定されたまま、LoRAとして追加したパラメータが更新されます。

ここでの学習率やバッチサイズなどは、あくまで動作を理解するための例です。

実際には、データセットの規模やモデルの大きさ、GPUメモリなどに応じて調整します。

なお、このコードは学習の基本動作を説明するための最小構成です。実運用では、検証用データによる評価、適切なプロンプト形式、回答部分に限定した損失計算なども検討してください。

### 5.8 学習したLoRAを保存する

学習が終了したら、LoRAのパラメータを保存します。

```python
model.save_pretrained(
    "./my_lora"
)

tokenizer.save_pretrained(
    "./my_lora"
)
```

これで `my_lora` フォルダにLoRAの学習結果が保存されます。

通常、ここにはベースモデル全体ではなく、LoRAの追加パラメータと設定情報が保存されます。

そのため、フルファインチューニングしたモデルと比較して、保存サイズを小さくできます。



## 6. 学習したLoRAを使って推論する

次に、保存したLoRAを使って文章を生成してみましょう。

ここが初めてLoRAを触る人にとって、少し分かりにくい部分です。

学習したLoRAだけでは、通常、LLMとして動作しません。

**ベースモデルを読み込んだ後に、学習したLoRAを適用する必要があります。**

### 6.1 ベースモデルを読み込む

まず、学習時と同じベースモデルを読み込みます。

```python
import torch

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)
```

### 6.2 LoRAを適用する

次に、PEFTの `PeftModel` を使用します。

```python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,
    "./my_lora"
)

model.eval()
```

これで、ベースモデルに学習済みLoRAが適用されました。

内部的には、元の重みとLoRAの追加パラメータを組み合わせて計算しています。

### 6.3 実際に文章を生成する

最後に、文章を生成してみましょう。

```python
prompt = "質問：LoRAとは何ですか？\n回答："

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7
    )

result = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print(result)
```

これで、学習したLoRAを適用したモデルによる文章生成ができます。

もちろん、実際の回答品質は学習データや学習条件に大きく依存します。



## 7. LoRAとベースモデルを結合することもできる

ここまでの例では、ベースモデルとLoRAを別々に読み込んで使用しました。

実は、LoRAのパラメータをベースモデルに統合することもできます。

これを**Merge（マージ）** と呼びます。

前述した数式を思い出してください。

$$
W' = W + \frac{\alpha}{r}BA
$$

この計算を事前に行って、元の重み行列にLoRAの更新量を反映させます。

PEFTでは、次のように実行できます。

```python
merged_model = model.merge_and_unload()

merged_model.save_pretrained(
    "./merged_model"
)

tokenizer.save_pretrained(
    "./merged_model"
)
```

マージすることで、LoRAを別途適用する必要がなくなり、通常のモデルとして扱えるようになります。

ただし、一度マージしたモデルからLoRAだけを簡単に取り外すことはできません。

用途に応じて、LoRAを分離して管理する方法と、マージして配布する方法を使い分けるとよいでしょう。



## 8. LoRAを使うメリットと注意点

ここまでの内容を踏まえて、LoRAのメリットと注意点を整理します。

### メリット

**① 学習対象のパラメータが少ない**

モデル全体を学習する必要がないため、学習対象のパラメータを大幅に削減できます。

**② GPUメモリの使用量を抑えられる**

学習対象のパラメータや勾配、オプティマイザの状態を削減できるため、フルファインチューニングよりも少ないメモリで学習できます。

ただし、ベースモデル自体を読み込むためのメモリは必要です。

**③ 用途ごとにLoRAを管理できる**

ベースモデルを共通化し、用途ごとに異なるLoRAを保存できます。

**④ LoRAの切り替えが容易**

ベースモデルを共通化しておけば、用途に応じて適用するLoRAを変更できます。

### 注意点

**① ベースモデルが必要**

通常のLoRAは、追加パラメータだけでは動作しません。

学習時と互換性のあるベースモデルが必要になります。

**② ランクの設定によって性能が変わる**

ランクを大きくすると表現能力を高められる可能性がありますが、その分、学習パラメータ数やメモリ使用量も増加します。

小さければ必ずよいというわけではありません。

**③ 学習データの品質が重要**

LoRAを使えば、少ないデータで必ず高性能になるわけではありません。

学習データに誤りが含まれていたり、目的と異なるデータが多かったりすると、期待した性能が得られないことがあります。

**④ すべての知識を確実に覚えられるわけではない**

LoRAはモデルの振る舞いを調整する技術であり、データベースのように情報を正確に保存・検索する仕組みではありません。

社内文書など、正確な情報を参照させたい場合には、RAG（Retrieval-Augmented Generation）との使い分けも重要です。



## 9. LoRAで重要なパラメータ

最後に、LoRAを実際に使うときに重要になるパラメータを整理します。

| パラメータ            | 内容       | 調整の考え方                |
| - | -- |  |
| r                | ランク      | 大きくすると学習能力とパラメータ数が増える |
| lora_alpha       | スケーリング係数 | LoRAの更新量の強さに関係する      |
| lora_dropout     | Dropout率 | 過学習を抑制するために使用する       |
| target_modules   | 適用対象の層   | どの重みを追加学習するか決める       |
| learning_rate    | 学習率      | LoRAパラメータの更新幅を決める     |
| num_train_epochs | 学習エポック数  | データセットを何周学習するか決める     |

最初は次のような値から試してみるとよいでしょう。

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM"
)
```

ただし、これらは万能な設定ではありません。

モデルの構造や学習データ、タスクによって適切な設定は異なります。



## 10. まとめ

今回は、LoRAの基本的な仕組みからPythonでの学習・推論までを説明しました。

最後に重要なポイントを整理します。

- LoRAは、学習済みモデルを効率よく追加学習するための手法
- 元のモデルのパラメータは基本的に固定する
- 追加の更新量を2つの小さな行列に分解して学習する
- 学習するパラメータが少ないため、GPUメモリやストレージの使用量を抑えられる
- 学習したLoRAは、ベースモデルに適用することで利用できる
- LoRAとベースモデルをマージして、1つのモデルとして使用することもできる

LoRAの仕組みを理解するうえで、最も重要なのは次の点です。

**LoRAは、巨大なモデルを一から学習し直すのではなく、既存モデルに対する小さな変更量だけを学習することで、効率よくモデルをカスタマイズする技術です。**

LLMを自分の用途に合わせてカスタマイズしたい場合、LoRAは非常に有力な選択肢になります。

まずは小さなモデルと少量のデータで実際に学習・推論を試し、LoRAによってモデルの出力がどのように変化するかを確認してみると、理解が深まると思います。



## 参考資料

- [LoRA: Low-Rank Adaptation of Large Language Models（原著論文）](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT - LoRA](https://huggingface.co/docs/peft/main/conceptual_guides/lora)
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft/index)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/index)
