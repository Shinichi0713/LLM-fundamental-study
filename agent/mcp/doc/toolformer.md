
AI Agentが自律的に仕事を遂行できる理由の一つとして、実際に存在するファイルを読み込んだり、データを加工したりということが出来る動作が存在することが要因として挙げられると思います。

本日はそんな AI Agentについての論文の紹介です。

## Toolformer
今回紹介する論文は `Toolformer: Language Models Can Teach Themselves to Use Tools` という論文です。
以下に論文の明細に当たる情報を掲載します。

### 基本情報

| 項目 | 内容 |
|------|------|
| **タイトル** | Toolformer: Language Models Can Teach Themselves to Use Tools |
| **著者** | Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Eric Hambro, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom |
| **所属** | FAIR, Meta（Roberto DessìはUniversitat Pompeu Fabra） |
| **発表会議** | NeurIPS 2023（37th Conference on Neural Information Processing Systems）[NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html) |
| **発表形式** | **Oral（口頭発表）** |
| **開催日** | 2023年12月10日〜16日 |
| **開催地** | New Orleans, Louisiana, USA |
| **ページ** | 68539-68551（13ページ） |
| **DOI** | [10.52202/075280-2997](https://doi.org/10.52202/075280-2997) |


### 論文の要旨

LLMは大規模になるほど新しいタスクを少数例やテキスト指示だけで解決する能力が高まりますが、一方で算術計算や事実検索といった基本的な機能では、はるかに小さな専用モデルに劣るという矛盾があります。

Toolformerは、**LLMが外部ツールをAPI経由で自己教師あり学習により使いこなす**ことを実現しました。具体的には、以下をモデル自身が学習します。

- どのAPIを呼ぶか
- いつ呼ぶか
- どの引数を渡すか
- 結果をどう将来のトークン予測に組み込むか

**組み込まれたツールの例**:
- 計算機（Calculator）
- Q&Aシステム
- 検索エンジン（Search Engine）
- 翻訳システム（Translation System）
- カレンダー（Calendar）


### 主要な成果

- 多様な下流タスクでゼロショット性能が大幅に向上
- はるかに大きなモデルと同等の性能を達成
- 言語モデリングの本来の能力を損なわない


### 関連リンク

- **論文PDF**: [NeurIPS Proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/d842425e4bf79ba039352da0f658a906-Paper-Conference.pdf)
- **Meta AI紹介ページ**: [AI at Meta](https://ai.meta.com/research/publications/toolformer-language-models-can-teach-themselves-to-use-tools/)
- **NeurIPS Oralセッション**: [NeurIPS 2023 Oral](https://neurips.cc/virtual/2023/oral/73843)
- **ACM DL**: [ACM Digital Library](https://dl.acm.org/doi/10.5555/3666122.3669119)

## 研究背景

Toolformerの研究背景は、**大規模言語モデル（LLM）が持つ「能力の矛盾」** から始まります。


### 背景1: LLMの強みと弱みの逆転現象

LLMはスケールが大きくなるほど、少数例やテキスト指示だけで新しいタスクを解決する能力が劇的に向上します。しかし一方で、以下のような**基本的な機能**では、はるかに小さな専用モデルに劣るという矛盾があります。

| タスク | LLMの問題 | 専用ツール |
|--------|----------|-----------|
| 算術計算 | 桁数が増えると誤りやすい | 計算機（100%正確） |
| 事実検索 | 学習データが古い・幻覚を起こす | 検索エンジン（最新情報） |
| 翻訳 | 低頻度言語で品質が低下 | 翻訳API（専用最適化） |
| 日付参照 | 現在日時を知らない | カレンダーAPI |

[NeurIPS 2023 Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html) の要旨にも以下のように記載されています。

> 「LMs exhibit remarkable abilities to solve new tasks from just a few examples or textual instructions, especially at scale. They also, paradoxically, struggle with basic functionality, such as arithmetic or factual lookup, where much simpler and smaller specialized models excel.」

つまり、**「大規模で万能に見えるLLMが、実は電卓や検索エンジンといった単純なツールには勝てない」** という現実が背景にあります。


### 背景2: 既存アプローチの限界

Toolformer以前にも、LLMにツールを使わせる研究は存在していました。しかし、それらには以下の課題がありました。

**課題A: 人間の注釈コスト**

既存手法では、人間が「どこでどのツールを使うべきか」を大量にラベル付けする必要がありました。これはスケールしません。

```
人間のラベル例（必要な量が膨大）:
  「1000ドルの15%は → [Calculator(1000*0.15)] 150ドル」
  「ノーベル賞受賞者は → [QA(誰が受賞?)] アン・ルイリエ」
  ...（数万〜数十万例）
```

**課題B: モデルサイズの限界**

パラメータを増やすだけでは、算術の正確性や最新情報の取得は根本的に解決しません。GPT-3（175B）でも2桁以上の掛け算で誤りが出ます。これはモデルのアーキテクチャ的な限界ではなく、**「テキスト予測」という訓練目的と「正確な計算」という要求のミスマッチ**です。


### 背景3: ツール使用の重要性

人間が電卓や検索エンジンを使うように、LLMも外部ツールを使えば弱みを補完できます。しかし、それには以下が必要でした。

- いつツールを使うべきかを**自律的に判断**できること
- ツールの呼び出しを**テキスト生成の流れの中に自然に統合**すること
- **人間の大量のラベル付けなし**で学習できること


### 背景4: 自己教師あり学習の可能性

LLMは大量の未標注テキストから学習する自己教師あり学習で成功しています。Toolformerの着想は、**「ツール使用も自己教師ありで学習できないか」** という点にあります。

```
【既存】  人間のラベル付きデータ → 教師あり学習 → ツール使用モデル
            ↓（コストが高い・スケールしない）

【Toolformer】 未標注テキスト + 少数例 + API実行 → 自己教師あり → ツール使用モデル
                 ↓（人間のラベルがほぼ不要）
```

### 研究背景のまとめ

| 問題 | 内容 |
|------|------|
| **矛盾** | LLMは高度なタスクはできるが、計算・検索など基本機能で小モデルに劣る |
| **限界** | モデルを大きくするだけでは算術精度や最新情報取得は解決しない |
| **コスト** | 既存のツール使用学習には人間の大量ラベル付けが必要 |
| **目標** | 人間のラベルなしで、LLMが自律的に「いつ・どのツールを使うか」を学習する |

Toolformerはこの背景に対して、**「API呼び出しの有用性を損失関数で自己判定し、有用な呼び出しのみを学習データに加える」** という自己教師ありアプローチを提案しました。

## 提案内容

Toolformerで提案されている内容は、**「大規模言語モデルが、人間による大量のラベル付けなしに、テキスト生成の流れの中で外部ツールのAPIを自律的に呼び出し、その結果を活用して次のトークンを予測する」** という枠組みです。

以下に主要な提案内容を整理します。

### 1. 提案の核心: テキスト中へのAPI呼び出しの埋め込み

Toolformerの最大の特徴は、**API呼び出しを特殊なテキストトークン列として表現**し、通常の言語モデリングと同じ枠組みで学習・推論できるようにした点です。

```
【API呼び出しのテキスト表現】

通常の文章: 「1000ドルの15%は150ドルです」

Toolformer形式: 「1000ドルの15%は
  [Calculator(1000 * 0.15) → 150]
  150ドルです」

通常の文章: 「2023年ノーベル物理学賞はアン・ルイリエらに授与された」

Toolformer形式: 「2023年ノーベル物理学賞は
  [QA(2023年ノーベル物理学賞の受賞者は?) → アン・ルイリエ、フェレンツ・クラウス、ピエール・アゴスティニ]
  アン・ルイリエらに授与された」
```

`[API名(引数) → 結果]` という形式をテキストの一部として扱うことで、既存のデコーダ型言語モデルの枠組みをそのまま利用できます。


### 2. 自己教師ありフィルタリングによる学習データ構築

提案の技術的核心は、**「API呼び出しが本当に役立つ場所」をモデル自身が選別する**メカニズムです。

**手順:**

```
ステップ1: 少数例プロンプトでAPI呼び出し候補を生成
  人間が各ツールについて1〜2例だけ用意
  → LLMが大量の未標注テキストに対してAPI呼び出しタグを挿入候補として生成

ステップ2: APIを実際に実行
  候補のAPI呼び出しを実際に実行し、結果を得る

ステップ3: 損失ベースの有用性判定
  • APIなしの損失: 元のテキストの次トークン予測損失
  • APIありの損失: API結果を挿入した後の次トークン予測損失

  APIありの損失 < APIなしの損失 → 有用と判定、保持
  APIありの損失 >= APIなしの損失 → 不要と判定、破棄

ステップ4: フィルタ済みデータでファインチューニング
  有用と判定されたAPI呼び出しを含むテキストでGPT-Jを学習
```

これにより、人間が「ここで検索を使うべき」といったラベルを付ける必要がなくなります。


### 3. 統合されたツール群

論文では以下の5種類のツールを統合しています。

| ツール | API名 | 役割 |
|--------|-------|------|
| 計算機 | Calculator | 算術計算の正確な実行 |
| Q&Aシステム | QA | 事実に基づく質問応答 |
| 検索エンジン | Wikipedia Search | 最新・詳細な情報の取得 |
| 翻訳システム | Translation | 多言語間の翻訳 |
| カレンダー | Calendar | 現在の日付の取得 |

これらはすべて**テキスト入出力のAPI**として統一的に扱われます。


### 4. 学習後モデルの推論動作

学習後のToolformerは、テキスト生成中に以下のように自律的に動作します。

```
【推論時の動作】

入力: 「ポール・ディアックが生まれた年は」
       ↓
モデルが次トークンを予測
       ↓
[QA(ポール・ディアックの生年は?) → 1902] を生成
       ↓
APIを実際に実行（推論時も実行される）
       ↓
結果をテキストに挿入: 「ポール・ディアックが生まれた年は[QA(...) → 1902]1902年です」
       ↓
続きを生成: 「1902年です」
```

重要な点は、**推論時も実際にAPIが実行される**ことです。モデルはAPI結果を「見てから」次のトークンを生成します。


### 5. 実験結果の要点

論文で報告された主な成果は以下の通りです。

- **算術タスク**: ベースモデル（GPT-J）を大幅に上回り、大規模モデル（GPT-3 175B）に匹敵する性能
- **事実検索**: QAタスクで幻覚を抑制し、正確な回答率が向上
- **言語モデリング能力の保持**: ツール使用を学習しても、通常のテキスト生成能力は低下しない
- **ゼロショット汎化**: 学習時に見たことのないタスクでも、適切なツールを選択して使用

## 実験

本論文では複数の下流タスクで大規模な実験が行われています。以下に実験の概要を整理します。

### 実験の全体構成

実験はすべて**ゼロショット設定**で行われています。つまり、評価タスクに対してインコンテキスト例を与えず、モデルが自律的にツールを使ってタスクを解く能力を測定しています。

比較対象モデル:
- **GPT-J (6.7B)**: ベースモデル（ファインチューニングなし）
- **GPT-J + CC**: 未標注テキストで追加事前学習したGPT-J
- **Toolformer (disabled)**: ToolformerだがAPI呼び出しを無効化（ツール不使用時の性能）
- **Toolformer**: 提案手法（API呼び出し有効）
- **OPT (66B)**: 大規模モデル（比較用）
- **GPT-3 (175B)**: 大規模モデル（比較用）

### 実験1: 事実補完タスク（LAMA）

事実知識の正確性を測定するタスクです。

| モデル | SQuAD | Google-RE | T-REx |
|--------|-------|-----------|-------|
| GPT-J (6.7B) | 17.8 | 4.9 | 31.9 |
| GPT-J + CC | 19.2 | 5.6 | 33.2 |
| Toolformer (disabled) | 22.1 | 6.3 | 34.9 |
| **Toolformer (6.7B)** | **33.8** | **11.5** | **53.5** |
| OPT (66B) | 21.6 | 2.9 | 30.1 |
| GPT-3 (175B) | 26.8 | 7.0 | 39.8 |

Toolformerは**GPT-J 6.7Bでありながら、175BのGPT-3を大幅に上回っています**。モデルが98.1%のケースでQAツールを自律的に呼び出していることが確認されています。[arXiv Toolformer](https://arxiv.org/html/2302.04761)

### 実験2: 算術タスク

算術計算の正確性を測定するタスクです。

| モデル | ASDiv | SVAMP | MAWPS |
|--------|-------|-------|-------|
| GPT-J (6.7B) | 7.5 | 5.2 | 9.9 |
| GPT-J + CC | 9.6 | 5.0 | 9.3 |
| Toolformer (disabled) | 14.8 | 6.3 | 15.0 |
| **Toolformer (6.7B)** | **40.4** | **29.4** | **44.0** |
| OPT (66B) | 6.0 | 4.9 | 7.9 |
| GPT-3 (175B) | 14.0 | 10.0 | 19.8 |

算術タスクでは特に劇的な改善が見られます。Toolformerは**GPT-Jベースラインの5倍以上**、**GPT-3 175Bの約2〜3倍**の性能を達成しています。モデルが計算機ツールを適切に使用していることが確認されています。[Toolformer Annotated](https://that-mathevs.github.io/ai-primer/papers/toolformer.html)

### 実験3: 質問応答タスク

Web Questions、Natural Questions、TriviaQAで評価。ただし、ToolformerのQAツールはNatural Questionsでファインチューニングされているため、評価時はQAツールを無効化し、Wikipedia検索ツールの使用を測定しています。

| モデル | WebQS | NQ | TriviaQA |
|--------|-------|-----|----------|
| GPT-J (6.7B) | 18.5 | 12.8 | 43.9 |
| GPT-J + CC | 18.4 | 12.2 | 45.6 |
| Toolformer (disabled) | 18.9 | 12.6 | 46.7 |
| **Toolformer (6.7B)** | **26.3** | **17.7** | **48.8** |

Wikipedia検索APIを99.3%のケースで使用し、ベースラインを上回る結果を示しています。[arXiv Toolformer](https://arxiv.org/html/2302.04761)

### 実験4: 言語モデリング能力の保持

ツール使用を学習しても、モデルの本来の言語モデリング能力が損なわれないかを確認する実験です。

| モデル | CC-100 (en) | CC-100 (de) | CC-100 (fr) | CC-100 (zh) | CC-100 (sw) |
|--------|-------------|-------------|-------------|-------------|-------------|
| GPT-J + CC | 19.2 | 5.6 | 33.2 | 9.6 | 5.0 |
| Toolformer (disabled) | 22.1 | 6.3 | 34.9 | 14.8 | 6.3 |
| **Toolformer** | **20.6** | **13.5** | **41.4** | **10.6** | **16.8** |

（表はperplexityの逆数に相当する指標、高いほど良い）

ツール使用の学習によって**言語モデリング能力が低下することはなく**、多言語タスクではむしろ改善が見られます。[NeurIPS Proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/d842425e4bf79ba039352da0f658a906-Paper-Conference.pdf)

### 実験5: ツール使用頻度の分析

モデルが実際にどのツールをどれだけ使っているかも定量的に分析されています。

| タスク | 主要使用ツール | 使用率 |
|--------|-------------|--------|
| 事実補完 (LAMA) | QAツール | 98.1% |
| 質問応答 | Wikipedia検索 | 99.3% |
| 算術 | Calculator | 高頻度 |
| 多言語QA | Translation | 適切に選択 |

モデルが**適切なツールを適切な場面で自律的に選択**していることが確認されています。[InfoQ Toolformer記事](https://www.infoq.com/news/2023/04/meta-toolformer/)

### 実験のまとめ

| 検証項目 | 結果 |
|----------|------|
| 事実知識 | GPT-3 175Bを上回る性能 |
| 算術計算 | ベースラインの5倍以上、GPT-3の2〜3倍 |
| 質問応答 | 検索ツールを99%以上使用し大幅改善 |
| 言語モデリング | 能力低下なし、多言語で改善 |
| ツール選択 | 適切なツールを自律的に選択できる |

![1796443634660](image/toolformer/1796443634660.png)

## 総括

Toolformerは現在のAIエージェントの設計思想に対して、**学術的・実用的の両面で深い影響を与えています**。以下に客観的な情報に基づいて整理します。

### 1. ツール使用の学術的基盤を確立

Toolformer以前にもツール使用の研究はありましたが、Toolformerは **「LLMが自律的にツールを使う能力を、自己教師ありで学習できる」** ということを学術的に実証した最初の主要論文の一つです。

> 「Toolformer was quickly extended by later work. Gorilla pushed the problem toward large-scale API documentation retrieval and calling; ToolLLM/ToolBench built multi-tool, multi-step instruction data and benchmarks.」[awesome-papers GitHub](https://github.com/zhaoyang97/awesome-papers/blob/main/docs_en/era5_genai_explosion/2023_toolformer.md)

> 「The idea that a model picks its own tools sits underneath how agents are designed today.」[jongkwan.dev](https://jongkwan.dev/en/posts/toolformer)

### 2. 後続研究への直接的な影響

Toolformerは**1000以上の論文**に引用されており、以下の主要な後続研究の基盤となっています。

| 後続研究 | 発表時期 | Toolformerからの発展 |
|----------|---------|---------------------|
| **Gorilla** | 2023年 | 大規模APIドキュメントの検索・呼び出しへ拡張 |
| **ToolLLM / ToolBench** | 2023年 | 16,000以上の実世界APIを含むマルチツール・マルチステップの指示データとベンチマークを構築 |
| **HuggingGPT** | 2023年 | 複数のAIモデルをツールとして統合的に使用 |
| **Voyager** | 2023年 | スキルライブラリ（コードツール）の蓄積と再利用 |
| **AutoGPT** | 2023年 | 自律的なタスク分解とツール連鎖 |
| **LangChain / LlamaIndex** | 2023年〜 | ツール連鎖・エラー処理・マルチツール構成のオーケストレーションフレームワーク |

> 「Toolformer, Gorilla, ToolkenGPT: every new API means another training... OpenAI function calling, MCP: a schema at runtime instead of fine-tune per API」[Stanford CS329Z講義資料](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf)

### 3. 商用製品への影響

Toolformerの考え方は、主要なLLMプロバイダーの製品に直接反映されています。

| 製品/機能 | 内容 | Toolformerとの関係 |
|-----------|------|-------------------|
| **OpenAI Function Calling** | GPT-4がJSONスキーマで関数を呼び出す | 「モデルが自律的にツールを選択・呼び出す」という概念の実用化 |
| **ChatGPT Plugins** | 外部APIをChatGPTに統合 | ツール使用のエコシステム構築 |
| **Claude Tool Use** | Anthropic Claudeのツール使用機能 | 同様のアーキテクチャ |
| **Gemini Function Calling** | Google Geminiの関数呼び出し | 同様の設計思想 |
| **MCP (Model Context Protocol)** | ツール記述・発見・呼び出しの標準化 | ツール使用のインターフェース標準化 |

> 「Inline API calls as a generation pattern influenced how modern models represent tool use... Directly influenced the design of OpenAI Function Calling, MCP, and provider tool-use APIs」[AgentWiki](https://agentwiki.org/toolformer)

> 「The current developer guide... is explicit that the model does not execute the function itself: the calling application must run the named function with the supplied arguments」[Model Field Guide](https://modelfieldguide.com/record/toolformer-and-function-calling-2023/)

### 4. エージェントアーキテクチャの標準化

ToolformerとReActの組み合わせが、現在のエージェント設計の標準パターンを形成しました。

> 「Planner + tools + memory became the standard agent pattern」[PaperMap](https://papermap.vercel.app/paper/Toolformer.html)

> 「Between them [Toolformer and ReAct], the two papers fix the vocabulary that everyone building on this will use. A model emits a structured call, something executes it, the result comes back as text, and the model continues.」[Montana Research Foundation](https://montanaresearch.org/blog/toolformer-and-react-taught-models-to-call-functions/)

```
【ToolformerとReActが確立した標準パターン】

Toolformerの貢献: 「いつツールを呼ぶか」の学習信号
        ↓
ReActの貢献: 「呼び出し結果が次の行動を変える」ループ構造
        ↓
現在のエージェント: 計画 → ツール呼び出し → 実行 → 結果反映 → 次の計画
```

### 5. 引用実績

ToolformerはNeurIPS 2023 Oralとして発表され、**1000以上の論文**に引用されています。中にはGPT-4 Technical Report（OpenAI, 2023）も含まれています。

> 「Who cites Toolformer: 1,079 citing papers」[Elamur Research](https://research.elamur.ai/free/en/papers/schick-2023-toolformer-language-models-can-teach/cited-by/)


### 6. Toolformerの限界と後続研究が埋めたギャップ

Toolformer自身にも限界があり、それを補う形で後続研究が発展しました。

| Toolformerの限界 | 後続研究による解決 |
|-------------------|-------------------|
| ツールセットが小さい（5種類） | Gorilla, ToolLLM: 数千〜数万のAPIに拡張 |
| 各呼び出しが独立（連鎖なし） | ReAct, AutoGPT: マルチステップの連鎖的ツール使用 |
| 安全性の考慮なし | 現在のエージェントフレームワーク: 権限・サンドボックス・検証 |
| 実行環境の制約なし | MCP: ツール記述・発見・呼び出しの標準インターフェース |

> 「It has no safety boundary, so it cannot handle permissions and risks in a real execution environment. Later agent systems look more complex, but much of that complexity fills precisely these gaps.」[awesome-papers GitHub](https://github.com/zhaoyang97/awesome-papers/blob/main/docs_en/era5_genai_explosion/2023_toolformer.md)


### まとめ

Toolformerが現在のAIエージェントに与えた影響は以下の通りです。

1. **学術的基盤**: LLMの自律的ツール使用を自己教師あり学習で実現した最初の主要論文
2. **後続研究の触媒**: Gorilla, ToolLLM, HuggingGPT, Voyager, AutoGPTなど多数の研究の基盤
3. **商用製品への反映**: OpenAI Function Calling, ChatGPT Plugins, Claude Tool Use, Gemini Function Calling, MCPの設計思想に影響
4. **エージェントパターンの標準化**: 「Planner + tools + memory」という現在の標準エージェントアーキテクチャの確立に貢献
5. **1000以上の論文引用**: 学術的影響力の高さを示す指標

Toolformerは「LLMがツールを使える」という可能性を学術的に実証した論文であり、それが現在の自律的AIエージェントの爆発的な発展の土台となりました。


