
先日[LLMが思考力を獲得した](https://yoshishinnze.hatenablog.com/entry/2027/02/10/043000)ことについて言及しました。
この中でRLVRという手法が、このプロセスで中心的な手法として活用されています。

本日はこのRLVRについて説明していきます。

## RLVRとは
RLVR（Reinforcement Learning with Verifiable Rewards、検証可能報酬を用いた強化学習）における「検証可能報酬」とは、**人間の評価や学習した報酬モデルを介さず、客観的かつ自動的に正誤を判定できる報酬**のことを指します。

### 検証可能報酬の具体的な種類

検証可能報酬は、主に以下の領域で活用されています。

| 領域 | 報酬の内容 | 具体例 |
|------|-----------|--------|
| **数学** | 最終回答の正確性 | 導出結果が正解（ground-truth）と一致するか |
| **プログラミング** | コードの正確性 | ユニットテストやコンパイラによる検証に通過するか |
| **形式・構造** | 出力形式の遵守 | 回答を `\boxed{}` 内に記述するなどの形式要件を満たすか |

DeepSeek-R1の論文では、この報酬体系を **「ルールベースの報酬（rule-based rewards）」** と呼び、主に以下の2種類に分類しています。[DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443585/)

1. **正確性報酬（Accuracy rewards）**: 回答が正しいかどうかを評価
2. **形式報酬（Format rewards）**: 指定された出力形式に従っているかを評価

### 従来のRLHFとの違い

従来のLLM調整で広く使われてきたRLHF（Reinforcement Learning from Human Feedback）は、人間の偏好に基づいて学習した報酬モデル（Reward Model）を使用します。これに対し、RLVRでは**決定論的な検証器（deterministic verifier）** が二値の報酬（正解なら1、不正解なら0）を直接返します。[A Survey of Reinforcement Learning for Large Reasoning Models](https://arxiv.org/html/2509.08827v3)

このため、RLVRには以下の利点があります。

- **人間によるラベル付けが不要**: 正解が既知の問題やテストケースがあれば自動で報酬を計算できる
- **スケーラビリティ**: 大規模な強化学習を人間のコストなしに実施可能
- **客観性**: 人間の主観的評価ではなく、明確な正誤判定に基づく

### 理論的な議論

RLVRの効果については、現在活発な議論があります。

一方で、Microsoft Research Asiaなどの研究チームは、RLVRが**暗黙的に正しい推論を促進する**と主張しています。つまり、最終回答の正誤だけを報酬としても、学習の過程で中間的な推論ステップ（Chain-of-Thought）の質が向上するとのことです。[REINFORCEMENT LEARNING WITH VERIFIABLE REWARDS IMPLICITLY INCENTIVIZES CORRECT REASONING IN BASE LLMS](https://proceedings.iclr.cc/paper_files/paper/2026/file/517f9b9c227b9dd51dba4560f37165ed-Paper-Conference.pdf)

他方、清華大学などの研究チームは、現在のRLVRはベースモデルに既に存在する推論パターンの**サンプリング効率を向上させるだけ**であり、根本的に新しい推論能力を生み出しているわけではないとする批判的な見解も示しています。[Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)

## 正解のない問題

正解が定義できない問題に対しては、RLVRはそのままでは成立しません。
RLVRの定義上、「検証可能な報酬（verifiable rewards）」が不可欠であり、これは数学の正解やコードのテスト通過のように、客観的に正誤を判定できる仕組みを前提としているためです。

ただし、最近の研究ではこの限界を克服しようとする様々なアプローチが提案されており、**「主観的な評価を構造化して検証可能な形に変換する」**　ことで、オープンエンドな問題にもRLVRの枠組みを拡張しようとする動きが活発です。

### RLVRの限界：なぜそのままでは成立しないのか

RLVRは、報酬が「決定論的な検証器（deterministic verifier）」によって二値（正解/不正解）で与えられることを前提としています。[A Survey of Reinforcement Learning for Large Reasoning Models](https://arxiv.org/html/2509.08827v3)

創作・対話・倫理的判断などの問題では、以下の理由でこの前提が崩れます。

- **正解が存在しない**: 「良い小説」「適切な返答」などは主観的で、唯一の正解がない
- **品質評価が多次元的**: 正確性だけでなく、創造性、感情表現、文体、一貫性など複数の要素が絡む
- **報酬ハッキングのリスク**: スカラー報酬モデル（scalar reward model）を使うと、モデルが報酬を騙そうとする（例：過剰な説明、長さ偏重など）ことが知られている

### 限界を超えるための最近の研究アプローチ

#### 1. ルーブリック（評価基準）に基づく報酬
**Rubric Anchors（Rubicon）** という研究では、人間やLLMによって設計された**構造化された評価基準（ルーブリック）** を報酬として使用し、オープンエンドなタスクにRLVRを拡張しています。10,000以上のルーブリックを構築し、人文学系の主観的タスクで+5.2%の改善を達成しています。[Reinforcement Learning with Rubric Anchors](https://arxiv.org/abs/2508.12790)

>__ルーブリック__  
>ルーブリック（rubric）とは、**主観的な評価を構造化した「採点基準表」**のことです。単一の「正解」ではなく、複数の評価軸を定義し、各軸について「どの程度達成しているか」を段階的に数値化することで、AIや人間が一貫して品質を判定できるようにしたデータです。
>__ルーブリックの具体例__  
>__例1：創作ライティングの評価ルーブリック__  
>創作小説の品質を評価する際、以下のような複数の観点からスコアをつけるルーブリックが使われています。[A Confederacy of Models: a Comprehensive Evaluation of LLMs on Creative Writing](https://aclanthology.org/2023.findings-emnlp.966.pdf)
>| 評価軸 | 評価内容（10点満点） |
>|--------|-------------------|
>| **全体的な統一感** | 物語全体が一貫性を持ち、まとまっているか |
>| **構造的要素** | スペル、文法、句読点、段落分け、書式が適切か |
>| **プロットの論理性** | 導入、衝突、危機、展開、結末（フレイターグのピラミッド）が整っているか |
>| **創造性・独創性** | 陳腐な表現や既存の定型を避け、新しい知見や信憑性があるか |
>| **指定スタイルの再現** | 特定の作家（例：ジョン・ケネディ・トゥール）の文体を正確に反映しているか |
>| **指定要素の包含** | 特定の登場人物（例：イグナティウス・J・ライリーとプテラノドン）が適切に描かれているか |
>| **トーンの一貫性** | 暗いユーモアのトーンが全体を通して維持されているか |
>各軸は1〜10点で採点され、「未熟（1-4点）」「熟達（5-8点）」「洗練（9-10点）」の3段階で基準が定められています。
>__例2：Creative Writing v3 の22次元評価基準__  
>より詳細なルーブリックとして、0〜20点スケールで22の評価軸を持つものもあります。[Creative Writing v3 | princeton-pli/RLMT | DeepWiki](https://deepwiki.com/princeton-pli/RLMT/5.3-creative-writing-v3)
>**ポジティブ基準（高い方が良い）:**
>| 評価軸 | 説明 |
>|--------|------|
>| **指示への従順性** | プロンプトの要件（長さ、スタイル、視点、書式）を遵守しているか |
>| **信憑性のある登場人物の行動** | 設定された性格と一致した行動をしているか |
>| **繊細なキャラクター描写** | 深みと複雑さがあり、ステレオタイプを避けているか |
>| **一貫した声・トーン** | 全体を通して適切なトーンを維持しているか |
>| **イメージと描写の質** | 鮮やかな感覚的詳細、情景設定があるか |
>| **優雅な散文** | 文レベルの質、語彙選択が優れているか |
>| **感情的な共感を呼ぶ** | 読者の関心と没入感を引き出しているか |
>| **感情の複雑さ** | 多層的な感情的ダイナミクスがあるか |
>| **一貫性** | 論理的なプロット展開、明確な因果関係があるか |
>| **全体の読者エンゲージメント** | 全体的な読書体験として優れているか |
>**ネガティブ基準（低い方が良い）:**
>| 評価軸 | 説明 |
>|--------|------|
>| **漫然としている** | 目的のない展開、焦点の欠如 |
>| **弱い対話** | 不自然な話し言葉、キャラクターの声の区別がつかない |
>| **説明しすぎ（Tell-Don't-Show）** | 描写ではなく説明に頼りすぎている |
>| **予想通り・創造性がない** | 予測可能で、模倣的 |
>| **素人っぽい** | 技術的な執筆上の欠陥がある |
>| **派手すぎる散文（Purple Prose）** | 過度に装飾的で気取った言葉遣い |
>| **行き過ぎた感情表現** | 過剰なドラマや感情 |

#### 2. 書き手の原則に基づく生成報酬モデル
**Writing-Zero**では、創作・執筆などの非検証可能タスクに対し、**書き手の原則に基づくpairwise生成報酬モデル（GenRM）** を導入しています。2つの回答を比較し、自己批判（self-principled critique）によって主観的評価を検証可能な報酬に変換する仕組みです。[Writing-Zero: Bridge the Gap Between Non-verifiable Tasks and Verifiable Rewards](https://arxiv.org/abs/2506.00103)

#### 3. 検証可能な参照ベースの報酬（RLVRR）
**RLVRR**では、高品質なリファレンスから「報酬チェーン」を抽出し、報酬を**内容（核心概念の一致）** と**スタイル（文体特性の遵守）** の2次元に分解することで、構造化された推論タスクとオープンエンドな生成の統一を目指しています。[CHAIN: Reinforcement Learning with Verifiable Reference-based Rewards](https://proceedings.iclr.cc/paper_files/paper/2026/file/1be5bc25d50895ee656b8c2d9eb89d6a-Paper-Conference.pdf)

#### 4. 多肢選択問題への変換（VMR-RLVR）
**VMR-RLVR**は、オープンエンドな問題を**検証可能な多肢選択形式に再構成**することで、明示的な正解がない問題でもRLVRを適用できるようにするアプローチです。[Extending RLVR to Open-Ended Tasks via Verifiable Multiple-Choice Reformulation](https://arxiv.org/html/2511.02463v3)

#### 5. オープンエンド環境でのRLからの転移（GRLO）
**GRLO**は、検証可能な報酬ではなく、オープンエンドな環境での対話を通じてRLを学習し、その能力を推論・コード生成などの下流タスクに転移させるアプローチです。少量のデータ（5Kプロンプト）で、ドメイン特化のRLVRに匹敵する性能を達成しています。[GRLO: Towards Generalizable Reinforcement Learning in Open-Ended Environments from Zero](https://arxiv.org/abs/2605.15464)

## ルーブリック不要な方法

近年、**「外部から与えられたルーブリックも正解も報酬モデルも一切不要」** という方向性の研究が急速に進んでいます。大きく分けて以下の4つのアプローチがあります。

### 1. モデルの「自己確信」を報酬にする（RLIF / INTUITOR）

**INTUITOR** という手法では、外部の正解やルーブリック、報酬モデルを一切使わず、**モデル自身の「確信度（self-certainty）」** を報酬信号として使用します。

具体的には、モデルが生成した回答に対して、自分自身がどれだけ確信しているかをスコア化し、それを[GRPO（Group Relative Policy Optimization）](https://yoshishinnze.hatenablog.com/entry/2026/10/12/043000)の報酬の代わりに使います。数学ベンチマークで、外部報酬を使うGRPOと同等の性能を達成しつつ、ドメイン外のコード生成タスクでもより良い汎化性能を示しています。[LEARNING TO REASON WITHOUT EXTERNAL REWARDS](https://proceedings.iclr.cc/paper_files/paper/2026/file/052e2404709e8df9dc38fbc7bfec5b80-Paper-Conference.pdf)

### 2. エントロピー最小化を報酬にする（RENT）

**RENT（Reinforcement Learning via Entropy Minimization）** は、外部報酬も正解も必要としない完全教師なしのRL手法です。

モデルが生成したChain-of-Thoughtを通じて導き出した回答に対する**モデルのエントロピー（分布の不確実性）** を報酬とします。エントロピーが低い（＝モデルが自信を持っている）推論経路を強化することで、GSM8KやMATH500などの推論ベンチマークで性能向上を達成しています。[Maximizing Confidence Alone Improves Reasoning](https://arxiv.org/html/2505.22660)

### 3. 自己対戦（Self-Play）でルーブリックを動的に生成する（SCOPE / SERPO）

厳密にはルーブリックを使いますが、**外部から与えられた固定的なルーブリックではなく、モデル自身が動的に生成・進化させる**アプローチもあります。

**SCOPE** では、モデルの初期状態の凍結コピーを「自己審査員（self-judge）」として使い、ソース文書からタスク固有のルーブリックを書き出して回答を採点します。つまり、ルーブリックは訓練のたびにモデル自身が作り出すため、人間による事前設計は不要です。[SCOPE: Self-Play via Co-Evolving Policies for Open-Ended Tasks](https://arxiv.org/html/2605.31433)

**SERPO** も同様に、モデルの出力から「良い・普通・悪い」の回答アーカイブを自己進化させ、それを区別するルーブリックをモデル自身が抽出・進化させる閉ループを構成します。[SERPO: Self-Evolving Rubric Policy Optimization](https://arxiv.org/abs/2607.26873)

### 4. 選好ペアのみで報酬モデルを使わない（DPO / SimPO）

**DPO（Direct Preference Optimization）** およびその派生である **SimPO** は、報酬モデルを明示的に学習せず、**「回答Aは回答Bより良い」という選好ペア**のみからポリシーを直接最適化します。

ルーブリックによる詳細な採点は行わず、比較判断だけで学習が進むため、ルーブリック設計のコストを大幅に削減できます。[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) / [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)

### 5. 内発的動機付け・好奇心による探索（Curiosity-Driven Exploration）

**CDE（Curiosity-Driven Exploration）** は、モデルの「好奇心」を探索ボーナスとしてRLVRに統合します。アクター側では生成回答のperplexityを、クリティック側では価値推定の分散を内発的報酬として用い、正解の有無に関わらず多様な推論経路を探索させます。[CURIOSITY-DRIVEN EXPLORATION FOR EFFICIENT REINFORCEMENT LEARNING IN LARGE LANGUAGE MODELS](https://proceedings.iclr.cc/paper_files/paper/2026/file/60cefc59610f8f59ea10099f99a36726-Paper-Conference.pdf)

### ルーブリック不要の手法比較

| 手法 | 外部正解 | 外部ルーブリック | 報酬モデル | 必要なもの |
|------|---------|---------------|-----------|-----------|
| **RLVR（従来）** | 必要 | 不要 | 不要 | 正解 or テストケース |
| **Rubicon（ルーブリック型）** | 不要 | **必要** | 不要 | 事前設計されたルーブリック |
| **INTUITOR / RLIF** | 不要 | 不要 | 不要 | **モデルの自己確信のみ** |
| **RENT** | 不要 | 不要 | 不要 | **モデルのエントロピーのみ** |
| **SCOPE / SERPO** | 不要 | 自己生成 | 不要 | **モデル自身が作る動的ルーブリック** |
| **DPO / SimPO** | 不要 | 不要 | 不要 | **選好ペア（A > B）** |
| **CDE** | 不要 | 不要 | 不要 | **内発的な好奇心信号** |

**結論として、ルーブリックすら必要としない方法は複数存在し、特に「モデルの自己確信」や「エントロピー」といった内発的信号を報酬にするアプローチは、外部の正解・ルーブリック・人間の選好データのいずれも不要なため、最もミニマルな枠組みと言えます。** ただし、これらの手法はまだ発展途上であり、ルーブリックベースの手法と比較して安定性や解釈性の面で課題も残っています。

## 近年の傾向

結論から申し上げますと、**2025〜2026年の実態として、推論能力向上の文脈では「GRPO + 検証可能報酬（RLVR）」が圧倒的な主流**となっており、ルーブリック不要の内発的手法（自己確信・エントロピー等）はまだ研究段階です。一方、**アライメント（人間の好みへの調整）の文脈ではDPO/SimPO系が依然として広く使われています。**

### 1. 推論（Reasoning）の文脈：GRPO + RLVRが標準

DeepSeek-R1の成功以降、[GRPO](https://yoshishinnze.hatenablog.com/entry/2026/10/12/043000) は業界標準となりました。

- **DeepSeek-R1**は、ニューラル報酬モデルを一切使わず、**「正解一致報酬＋形式報酬」** というルールベースの検証可能報酬のみでGRPOを実行しています。[DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning | Nature](https://www.nature.com/articles/s41586-025-09422-z)
- この流れは**Qwen3、MiMo、GLM-4.5、Magistral、Nemotron、MAI-Thinking-1**など、主要なオープンウェイトモデルほぼ全てが追従しています。[How Frontier Labs Train Large Language Models | Jiaxin Zhang](https://jxzhangjhu.github.io/blog/2026/how-frontier-labs-train-llms/)

研究者の間では **「アルゴリズム自体は商品化（commodity）され、安定化の技術が真の差別化要因」** という認識が共有されています。つまり、GRPOそのものよりも「報酬の設計がハックされないか」「訓練が崩壊しないか」といった安定化技術が競争の核心となっています。[The State of Post-Training Systems](https://georgianailab.substack.com/p/the-state-of-post-training-systems)

### 2. アライメント（Alignment）の文脈：DPO/SimPOが依然として支配的

推論とは別に、モデルを「人間の好みに合わせる」アライメントの文脈では、**DPO（Direct Preference Optimization）やSimPO**が依然として広く使われています。

- DPOは報酬モデルを明示的に学習せず、選好ペアから直接ポリシーを最適化できるため、**実装が簡単で計算コストが低い**という利点があります。
- 大規模な比較実験では、IPO、DPO、Reinforce、GRPO、Best-of-Nが一貫して上位に入る結果が報告されています。[RLHF Algorithms Ranked: An Extensive Evaluation Across Diverse Tasks, Rewards, and Hyperparameters](https://aclanthology.org/2025.emnlp-industry.35.pdf)

### 3. ルーブリックベース：オープンエンドタスクで成長中だが、まだニッチ

ルーブリックベースのRL（Rubicon、RaR、RLR3など）は、**数学・コード以外の主観的タスク**で急速に研究が進んでいますが、まだ主流とは言えません。

- 推論モデルの訓練では、正解が明確な数学・コード問題が圧倒的に多いため、**ルーブリックよりも「正解一致」のバイナリ報酬が圧倒的に効率的**です。
- ただし、医療・創作・科学レビューなどのオープンエンド領域では、ルーブリックベースがRLVRを拡張する有力な手段として注目されています。[A Survey of Reinforcement Learning for Large Reasoning Models](https://arxiv.org/html/2509.08827v3)

### 4. ルーブリック不要の内発的手法：研究の最前線

INTUITOR（自己確信）、RENT（エントロピー）、CDE（好奇心）など、**外部信号を一切使わない手法**は2025〜2026年に集中して登場しましたが、現時点では以下の位置づけです。

- **概念実証は成功**：数学ベンチマークでGRPOに匹敵する性能を示しています。
- **しかし実運用では未成熟**：訓練の安定性やスケール時の振る舞いについて、GRPOほどの実績が蓄積されていません。
- **探索ボーナスとしての活用**：CDEのように、既存のRLVRに「好奇心」を付加する形での採用は進んでいます。

### トレンド：2025〜2026年の実態

| 用途 | 主流の手法 | 補足 |
|------|----------|------|
| **数学・コードの推論向上** | **GRPO + RLVR（検証可能報酬）** | 業界標準。DeepSeek-R1以降、ほぼ全モデルが採用 |
| **人間の好みへの調整（アライメント）** | **DPO / SimPO / IPO** | 実装が簡単で広く使われ続けている |
| **オープンエンド・主観タスク** | **ルーブリックベースRL** | 急速に成長中だが、まだニッチ |
| **完全教師なし・内発的信号** | **INTUITOR / RENT / CDE** | 研究の最前線。実運用での採用は限定的 |

**一言でまとめると：「推論はGRPO+RLVR、アライメントはDPO系が支配的。ルーブリックは主観タスクの拡張として成長中。ルーブリック不要の内発的手法は将来性あり」** という状況です。

![1798409286409](image/3_rlvr/1798409286409.png)
