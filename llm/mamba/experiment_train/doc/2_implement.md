
[前回行ったMamba-2の日本語能力獲得戦について検討](https://yoshishinnze.hatenablog.com/entry/2026/02/21/043000)を進めていきます。

今回の実施内容は実装と、実際の学習です。

## 実装のキーポイント

文章生成できるモデルをGoogle Colabで学習するのはフルパラメータで通常通り進めたら、不可能です。
ということで今回の実装で特に重要なキーポイントをまとめました。

### 学習における課題

学習上のbottleneckをまとめました。

| キーポイント | 失敗すると |
|-------------|-----------|
| Fast Path確認 | 学習が十数倍遅くなる |
| LoRAターゲット指定 | LoRAが学習対象を外し、何も変わらない |
| pad_token設定 | 学習・推論でエラー |
| VRAM最適化 | OOMで学習不能 |
| データ絞り | 学習時間が数十時間に膨れ上がる |
| Before/After比較 | 効果の有無が示せない |
| Transformers互換モデル | 読み込み・学習コードが複雑化する |

これら7点への対応を押さえることで、T4上で**現実的な時間内に、Mamba-2の日本語適応効果を確実に実証できる**実装が完成します。
ということで対応策を考えていきます。

### 1. Fast Pathの有効化確認（最重要）

`mamba-ssm` と `causal-conv1d` が正しく入っているか、**必ずimportテストで確認**します。

```python
from mamba_ssm.ops.selective_scan_interface import selective_scan_cuda
from causal_conv1d import causal_conv1d_fn
```

これが失敗していると「Slow Path」が使われて**数倍〜十数倍遅くなり**、T4上での学習が現実的な時間内に終わりません。ColabのPyTorch/CUDAバージョンとの互換性に注意が必要です。

### 2. Mamba-2特有のLoRAターゲット指定

Transformerの `q_proj` や `v_proj` はMamba-2には存在しません。以下を指定しないと**LoRAが実質何も学習しません**。

```python
target_modules=["x_proj", "in_proj", "out_proj", "embeddings"]
```

Mamba-2の層構造（SSMブロック）に合わせたターゲット指定が、学習成否を分けます。

### 3. パディングトークンの明示的設定

Mamba-2のトークナイザーには `pad_token` がないため、**明示的に設定しないと学習・推論でエラー**になります。

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
```

`Trainer` の内部処理や `generate()` でパディングが発生する箇所で必ず必要です。

### 4. T4 VRAMに収める3つの設定

T4（16GB）で370Mモデルを学習するには、以下の組み合わせが必須です。

| 設定 | 値 | 理由 |
|------|-----|------|
| `torch_dtype` | `float16` | T4はbf16非対応 |
| `fp16=True` | 有効 | 混合精度でVRAM節約 |
| `gradient_checkpointing=True` | 有効 | 活性化メモリを大幅削減 |
| `per_device_train_batch_size` | 2 | 2以上はOOMリスク |
| `max_seq_length` | 256〜512 | 1024はVRAMギリギリ |

この5点がそろっていないと、学習開始直後にCUDA Out of Memoryになります。

### 5. データセットのストリーミング＋件数絞り

`wiki40b-ja` は全件で非常に大きいため、**ストリーミング読み込みで最初の約5,000件だけ取得**します。

```python
dataset = load_dataset("range3/wiki40b-ja", split="train", streaming=True)
# 先頭5,000件を取得してDataset化
```

これにより、ダウンロード時間と前処理時間を抑え、T4上で**1epoch・数時間**という現実的な時間で完了させます。

### 6. Before/After比較の設計

「日本語適応の効果」を示すため、**学習前と学習後で同じプロンプトを使い、出力を比較**します。

```python
test_prompts = ["人工知能とは", "日本の首都は", "東京は", "寿司は"]
```

学習前は英語や無関係な文字列が出ることを確認し、学習後に日本語文脈に沿った出力が出ることを示すことで、**LoRAファインチューニングの効果を定性的に実証**します。

### 7. Transformers互換モデルの選定

`state-spaces/mamba2-370m` はそのままではHuggingFace Transformersの `AutoModelForCausalLM` で読み込めません。今回選んだ **`AntonV/mamba2-370m-hf`** は変換済みの互換版であり、**`from_pretrained()` でそのまま読み込め、`Trainer` や `SFTTrainer` とそのまま連携**できます。これにより、Mamba-2固有の複雑な学習ループを自前で書く必要がなくなります。

最終的なコードは以下に保管しました。

https://github.com/Shinichi0713/LLM-fundamental-study/tree/main/llm/mamba



## LoRAのポイント

LoRAで調整することになるパラメータ、少し分かりづらいので意図を説明させて頂きます。
今回のLoRAで調整するのは、**Mamba-2ブロック内の「入力変換」「状態制御」「出力変換」、および「埋め込み層」** です。具体的には以下の4つです。

```python
target_modules=["x_proj", "in_proj", "out_proj", "embeddings"]
```

それぞれがMamba-2のブロック内で担う役割を、図のように整理して説明します。

### 各モジュールの詳細

まずMamba-2のブロックは以下の構造となっています。

![1798764517497](image/2_implement/1798764517497.png)

このうち調整対象に選定したのは以下の4カ所です。

#### 1. `in_proj`（Input Projection）

**役割**: 入力ベクトルを一度に複数の成分（z, x, B, C, Δ）に線形変換して分岐させる。

**なぜ調整するか**: モデルが「どの情報をSSMに送るか」「ゲートと主入力をどう分けるか」を学習する入口です。日本語の文字種や文法構造に合わせて、入力の分岐パターンを最適化する必要があります。

#### 2. `x_proj`（SSM Parameter Projection）

**役割**: `in_proj` から来た主入力 `x` をもとに、**SSMの動的パラメータ（B, C, Δ）を生成する**。

```
x ──→ x_proj ──→ (B, C, Δ)
```

- **B**: 「この入力のどの情報を状態に記録するか」
- **C**: 「状態のどの部分を出力に使うか」
- **Δ**: 「この入力をどれだけ重視して状態を更新するか」

**なぜ調整するか**: これがMamba-2の **「選択性」の核心**です。英語の事前学習では「英語らしい情報の取捨選択」に最適化されていますが、日本語では文字種・助詞・語順が異なるため、**B, C, Δの生成ロジックを日本語に適応させる**必要があります。

#### 3. `out_proj`（Output Projection）

**役割**: SSMスキャン後の出力を元のモデル次元に戻し、ゲート `z` と掛け合わせる。

**なぜ調整するか**: SSMが生成した「状態ベースの特徴量」を、次の層や最終的な語的な語彙予測に繋げる出口です。日本語特有の表現パターンに合わせて、出力の再構成方法を調整します。

#### 4. `embeddings`（Token Embeddings）

**役割**: トークンIDをベクトルに変換する、モデルの最も入口に近い層。

**なぜ調整するか**: 今回使う `gpt2` トークナイザー（あるいは他の英語ベースのトークナイザー）は、日本語を**バラバラのサブワードに分解**します。埋め込み層を調整することで、**「日本語として意味のあるトークン集合」へのベクトル表現**を学習させ、後続のSSM処理に繋げやすくします。

### なぜこの4つを選ぶのか

#### 調整しない層（固定される層）

| 層 | 固定理由 |
|---|---|
| **SSMの核心行列 A** | 構造的な性質（状態遷移のパターン）を担い、ファインチューニングで変えると不安定になりやすい |
| **畳み込み層 (conv1d)** | 局所的な文脈捕捉の役割で、言語間で共通性が高い |
| **RMS Norm** | スケーリング調整のみで、言語適応の影響は小さい |
| **lm_head**（最終出力層） | LoRAでは通常固定。必要なら別途調整 |

#### 調整する層の役割分担

```
embeddings ──→ 「日本語トークンを正しくベクトル化する」
    │
    ▼
in_proj ────→ 「入力を適切に分岐させる」
    │
    ▼
x_proj ─────→ 「日本語文脈に応じて B, C, Δ を生成する」（最も重要）
    │
    ▼
out_proj ───→ 「SSMの出力を日本語予測に使える形に整える」
```

## 学習時のエラーと対応法

いざ作ったコードを学習させるとエラーが出ました。
他の読者様の助けとなるかと思いましたので、エラーとその原因・対処法をまとめます。

### エラーと対処法の一覧

今回悩まされたエラー達です。

| エラー | 原因 | 対処法 |
|--------|------|--------|
| `mamba-ssm` のビルド失敗 | ColabのPyTorch/CUDAバージョンとプリビルドwheelが一致しない | PyTorchを元のバージョンに戻し、CUDA 13.0対応のwheelを使う |
| `torchvision==2.10.0` が見つからない | torchvisionのバージョン番号はtorchと一致しない。torch 2.10.0に対応するのは `torchvision==0.25.0` | ダウングレード不要。元の `torch 2.14.1+cu130` を維持し、cu130用のmamba-ssm wheelを使う |
| `ValueError: 'out_proj' is incompatible` | PEFT v5以降で、Mamba系モデルの `out_proj` と `conv1d` へのLoRA適用が禁止された（Fast Pathが `out_proj.forward()` をバイパスするため） | `target_modules` から `out_proj` を削除。`["x_proj", "in_proj", "embeddings"]` を使用 |
| `TypeError: overwrite_output_dir` | `transformers` v5.0で `TrainingArguments` から `overwrite_output_dir` が削除された | 引数を削除。必要なら `shutil.rmtree()` で事前にディレクトリを削除 |
| `TypeError: tokenizer` | `transformers` v5.0で `Trainer` の `tokenizer` 引数が `processing_class` に変更された | `tokenizer=tokenizer` → `processing_class=tokenizer` に書き換える |
| `FutureWarning: gradient_checkpointing` | `transformers` v5.0で `gradient_checkpointing` が `activation_checkpointing` に変更された | `gradient_checkpointing=True` → `activation_checkpointing=True` に書き換える |

### 根底にある共通原因

今回のエラーの多くは、**`transformers` v5.0（2026年1月リリース）以降でのAPI変更**に起因しています。Colabの最新環境では v5.x がインストールされるため、v4系向けの古いコード例ではエラーが発生します。主な変更点は以下の3つです。

- `Trainer(tokenizer=...)` → `Trainer(processing_class=...)`
- `TrainingArguments(gradient_checkpointing=...)` → `TrainingArguments(activation_checkpointing=...)`
- `TrainingArguments(overwrite_output_dir=...)` → 削除

また、`mamba-ssm` のインストール問題は**PyTorch/CUDA/Pythonのバージョン組み合わせとプリビルドwheelの互換性**が原因です。Colabの環境を活かし、CUDA 13.0対応のwheelを使うのが最も確実です。

## 実験

### 初期状態

まずは重みをロード、学習前の状態で推論してみます。
最終的に解かせる予定の問題です。

初期状態の回答一覧は以下でした。
思ったほど悪くないですね。
3つ目は何なんでしょうか。。。

```
=== ファインチューニング前の日本語生成 ===
[transformers] Ignoring clean_up_tokenization_spaces=True for BPE tokenizer GPTNeoXTokenizer. The clean_up_tokenization post-processing step is designed for WordPiece tokenizers and is destructive for BPE (it strips spaces before punctuation). Set clean_up_tokenization_spaces=False to suppress this warning, or set clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True to force cleanup anyway.

入力: 人工知能とは
出力: 人工知能とは？

今年、人工知能（AI）の概要を掲載しました。そこで、

入力: 日本の首都は
出力: 日本の首都は、この瞬間で
その首がこうだった。Russian:Чтобы увид

入力: 東京は
出力: 東京は2017年12月12日、西日本驚愕の「映画『アルカモーニング

入力: 寿司は
出力: 寿司は、ネットに送信したり、半年前にお店を訪れたりしている人が多く
```

### 学習

ロスの推移は以下のようになりました。
最終的な35%の損失減少は、370MモデルにLoRAを適用した小規模学習としては十分な改善幅と考えられます。

![1798770497648](image/2_implement/1798770497648.png)

学習後の結果です。
うーん。。。
見違えるほど良くなっているとは言いづらいですね(笑)
学習データを絞った分、内部の十分な知識表現を取得できなかったのかもしれません。

初期状態にあった、途中からロシア語を囀り始めたfailは無くなりました。

```
=== ファインチューニング後の日本語生成 ===

入力: 人工知能とは
出力: 人工知能とは、人の脳の活動を楽しく、自然に適応していくシステムである

入力: 日本の首都は
出力: 日本の首都は現在、マイツ・ドンナと共に開発されている。ハーヴィンは、最初

入力: 東京は
出力: 東京は、2015年8月26日に東京ニュース部への出産を発表した。東

入力: 寿司は
出力: 寿司は全長約5m、大きさは1mのシルフの束ねで造られている。寿�
```

## 考察
今回結果を受けて、次試すべきことを考えてみます。

### 1. epochを増やす

損失はStep 310でまだ下がり続けており、1epochでは「天井」に到達していない可能性があります。

| 設定 | 変更内容 | 期待効果 |
|------|---------|---------|
| `num_train_epochs=1` → `3` | epochを3倍 | 損失を2.0以下に。事実の再現性が向上 |
| `learning_rate=2e-4` → `5e-5` | 学習率を1/4に | 幻覚を減らし、事実をより正確に記憶 |

### 2. データを「事実密度の高い記事」に絞る

Wiki40b全体ではなく、**日本・地理・歴史・文化に関する記事**だけを抽出します。

```python
# 「日本」「東京」「年」「月」などのキーワードを含む記事のみを使用
keywords = ["日本", "東京", "都", "県", "市", "時代", "年", "月", "日"]
```

**効果**: 無関係な記事（生物・映画等）のノイズを減らし、「寿司は全長約5m」のようなドメイン混同を防ぎます。

### 3. LoRAのrankを上げる

今回パラメータのチューニングを行った分は小さすぎた可能性があります。
T4限界まで広げるとどうでしょうか？

| 設定 | 変更内容 | 期待効果 |
|------|---------|---------|
| `r=8` → `16` | rankを2倍 | より細かい事実関係を記憶可能に |

T4のVRAM制限内で現実的な上限です。

### 4. 埋め込み層を完全学習に加える

```python
modules_to_save=["embeddings"]  # LoRA＋埋め込み層の完全学習
```

**効果**: gpt2トークナイザーによる日本語のバラバラ分解を、モデル側で補正しやすくなります。

### 5. データセットをQA形式に変更（次の段階）

Wiki40bの生テキストではなく、**「質問＋回答」形式のデータセット**（例：`llm-book/aio`）を使うと、事実の引き出し精度が飛躍的に向上します。

### 改善の見込み

| 方策 | 実装難易度 | 幻覚低減 | 事実正確性向上 |
|------|-----------|---------|-------------|
| epoch=3 + lr下げ | 低 | △→○ | 中程度 |
| データ絞り込み | 低 | ○ | 中程度 |
| rank=16 | 低 | △ | やや向上 |
| modules_to_save | 低 | △ | やや向上 |
| QAデータセット | 中 | ◎ | 大幅向上 |

個人的にepochよりはデータ絞りこみの上、表現力向上のためrankを挙げるでしょうか。
epochだけなら、いつでもできること。
そうでないことを検証する方が有意義ですしね。

**結論**: まず「データ絞り込み + rank=16」の3つを同時に適用することで、**T4でも数時間で「幻覚半減・事実正確性向上」が期待できます**。370Mモデルの限界を超える本格的な改善には、780M以上のモデルサイズアップが最終的に必要です。
