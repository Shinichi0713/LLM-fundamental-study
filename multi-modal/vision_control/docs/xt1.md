
今AI研究で実用化の期待がかかるフィジカルAIですが、研究自体は古くからされているものです。
そんな中で従来研究との違いをはっきり示した研究としてRT-1と呼ばれる研究があります。

本日はGoogle Deepmindが発表したRT-1の論文について読んでいきます。

## 概要
**RT-1 (Robotics Transformer 1)** は、Google DeepMind（当時は Google Research）が発表した、大規模な実世界ロボット制御のための Transformer ベースのモデルです。以下に論文の明細と概要をまとめます。

### 論文明細

| 項目 | 内容 |
|------|------|
| **タイトル** | RT-1: Robotics Transformer for Real-World Control at Scale |
| **著者** | Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Karol Hausman, Alex Herzog, Jasmine Hsu, Julian Ibarz, Brian Ichter, Alex Irpan, Tomas Jackson, Sally Jesmonth, Nikhil J Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Isabel Leal, Kuang-Huei Lee, Sergey Levine, Yao Lu, Utsav Malla, Deeksha Manjunath, Igor Mordatch, **Ofir Nachum**, Carolina Parada, Jodilyn Peralta, Emily Perez, Karl Pertsch, Jornell Quiambao, Kanishka Rao, Michael Ryoo, Grecia Salazar, Pannag Sanketi, Kevin Sayed, Jaspiar Singh, Sumedh Sontakke, Austin Stone, Clayton Tan, Huong Tran, Vincent Vanhoucke, Steve Vega, Quan Vuong, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Tianhe Yu, Brianna Zitkovich（計50名超、* = Google Research, † = Everyday Robots, ‡ = Google Brain） |
| **発表会場** | RSS 2023 (Robotics: Science and Systems XIX), Daegu, Korea |
| **arXiv** | [arXiv:2212.06817](https://arxiv.org/abs/2212.06817) (2022年12月13日投稿) |
| **プロジェクトページ** | [robotics-transformer1.github.io](https://robotics-transformer1.github.io/) |
| **GitHub** | [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer) |
| **DOI** | 10.15607/rss.2023.xix.025 |

### 研究背景と目的

コンピュータビジョンや自然言語処理では、大規模で多様なデータセットから学習したモデルが、特定の下流タスクをゼロショットまたは少量データで高い性能を示すことが実証されています。しかしロボット工学では、実世界データの収集が困難であるため、このようなスケーラビリティが未だ十分に示されていませんでした。

RT-1 は、**「オープンエンドでタスク非依存の学習」と「高容量なアーキテクチャ」の組み合わせ**が、ロボットモデルの一般化能力の鍵であることを示すことを目的としています。[arXiv Abstract](https://arxiv.org/abs/2212.06817)

### アーキテクチャの概要

RT-1 の入力と出力は以下の通りです。

| 入力 | 内容 |
|------|------|
| **自然言語命令** | 例: 「青いコップを引き出しから取り出して」 |
| **画像（現在＋過去6フレーム）** | ロボットのカメラ映像、計7フレーム |
| **画像履歴** | 過去6ステップの画像も入力に含める |

| 出力 | 内容 |
|------|------|
| **ロボットアクション（discrete tokens）** | カメラパン・チルト、エンドエフェクタのXYZ移動、回転、グリッパ開閉、終了フラグ |

#### モデル構造の特徴

1. **FiLM-conditioned EfficientNet**: 入力画像をトークン化するための画像エンコーダ。自然言語命令を条件として画像特徴を調整します。
2. **TokenLearner**: 画像トークンを圧縮し、1枚あたり8トークンに削減。7フレーム分で計48トークンを Transformer に入力します。
3. **Transformer（Decoder-only）**: TokenLearner で得られたトークン列を処理し、次のアクションをトークンとして予測します。
4. **Action Tokenization**: アクション（連続値のモーター指令）を離散トークンに変換し、言語モデルと同様の次トークン予測として学習します。

### データセット

RT-1 の学習には、以下の大規模データセットが使用されました。

| 項目 | 内容 |
|------|------|
| **エピソード数** | 130,000+ |
| **タスク数** | 700+ |
| **収集期間** | 17ヶ月 |
| **ロボット台数** | 13台（Everyday Robots社製モバイルマニピュレータ） |
| **タスク例** | ピック＆プレース、引き出しの開閉、細長い物体の直立配置、瓶の開封、ナプキンの引き抜きなど |


### 実験結果

RT-1 は、先行研究である **BC-Z** と **Gato** と比較して、大幅な性能向上を示しました。

| 評価カテゴリ | RT-1 | BC-Z | Gato |
|-------------|------|------|------|
| **Seen Tasks（学習済みタスク）** | **97%** | 72% | 65% |
| **Unseen Tasks（未学習タスク）** | **76%** | 52% | 19% |
| **Distractors（妨害物あり）** | **83%** | 47% | 43% |
| **Backgrounds（背景変化あり）** | **59%** | 41% | 35% |

- **Seen Tasks**: 200以上の命令のうち97%を成功。BC-Zより25%高、Gatoより32%高い。
- **Unseen Tasks**: 以前に見たことのない命令に対して76%を成功。次点のBC-Zより24%高い。
- **妨害物・背景変化**: RT-1は妨害物や背景変化に対しても高い頑健性を示しました。[RSS 2023 Proceedings PDF](https://www.roboticsproceedings.org/rss19/p025.pdf)

### 主要な貢献

1. **スケーラビリティの実証**: モデルサイズとデータサイズを増やすほど性能が向上するスケーリング則をロボット分野で示しました。
2. **一般化能力**: 未学習の命令や新しい物体の組み合わせに対しても高い成功率を達成。
3. **頑健性**: 妨害物の追加や背景の変更に対しても性能低下が少ない。
4. **オープンソース**: モデルチェックポイントとコードが公開されており、後続研究（RT-2、RT-Xなど）の基盤となりました。

### 後続研究との関係

RT-1 はその後のロボット基盤モデル研究の出発点となりました。

| モデル | 特徴 |
|--------|------|
| **RT-1** (2022) | 実世界ロボットデータで学習した Transformer |
| **RT-2** (2023) | VLM（Vision-Language Model）を直接ロボット制御に転移 |
| **RT-X** (2024) | 複数機構・複数研究所のデータを統合した大規模モデル（Open X-Embodiment） |


## 研究

RT-1 の研究背景は、大きく分けて **「他のAI分野での大規模モデルの成功」と「ロボット工学特有の課題」** のギャップを埋めることにあります。

### 1. CV・NLPにおける大規模モデルの成功

コンピュータビジョンや自然言語処理では、大規模で多様なデータセットから学習したモデル（GPT、BERT、CLIP など）が、特定の下流タスクをゼロショットまたは少量データで高い性能を示すことが実証されていました。しかし、ロボット工学ではこのようなスケーラビリティがまだ十分に示されていませんでした。

> 「By transferring knowledge from large, diverse, task-agnostic datasets, modern machine learning models can solve specific downstream tasks either zero-shot or with small task-specific datasets to a high level of performance. While this capability has been demonstrated in other fields such as computer vision, natural language processing or speech recognition, it remains to be shown in robotics...」 [arXiv Abstract](https://arxiv.org/abs/2212.06817)

### 2. ロボットデータ収集の困難さ

ロボット工学では、実世界での操作データの収集が非常に困難です。理由は以下の通りです。

- **物理的コスト**: 実機を動かす必要があり、時間・電力・メンテナンスがかかる
- **安全性**: 実世界での失敗は物体破損や危険につながる
- **多様性不足**: 1つのタスクに特化したデータしか集まらず、他タスクへの一般化が難しい

このため、CV・NLPのように「インターネット規模のデータ」を簡単に集めることができず、**限られたデータから最大限の一般化能力を引き出す**必要がありました。

### 3. タスク特化モデルの限界

従来のロボット学習では、1つのタスク（例: 「コップを取る」）に特化したモデルを個別に学習するアプローチが主流でした。しかし、これでは以下の問題がありました。

- 新しいタスクや新しい物体に対応するたびに再学習が必要
- 複数のタスクを切り替えるための複雑なシステム設計が必要
- タスク間で得た知識を共有できない

RT-1 は、**「1つのモデルで多様なタスクを自然言語命令で切り替えられる汎用ロボットポリシー」** を目指しました。

### 4. 先行研究の限界

RT-1 以前にもロボット学習の研究はありましたが、以下の点で限界がありました。

| 先行研究 | 限界 |
|---------|------|
| **BC-Z** (Jang et al., 2021) | 自然言語条件付き模倣学習の先駆だが、スケールと一般化が不十分 |
| **Gato** (Reed et al., 2022) | 多言語・多モーダルで汎用的だが、ロボットタスクでの性能が低い |
| **タスク特化モデル** | 新しい命令や物体の組み合わせに対応できない |

RT-1 は、これらの先行研究と同じデータセットで比較し、**アーキテクチャの差が性能にどう影響するか**を検証しました。

### 5. 自然言語によるロボット制御の可能性

人間は自然言語でロボットに指示を出します。例えば、「青いコップを引き出しから取り出してテーブルに置いて」という命令は、複数の概念（色・物体・場所・動作）を組み合わせたものです。RT-1 は、このような**複合的な自然言語命令を理解し、視覚入力から直接モーター指令を生成する**モデルを目指しました。

> 「While such generalization to novel instructions is made possible due to natural language conditioning of the policy, as the policy is able to understand new combinations of previously seen concepts...」 [RSS 2023 Proceedings PDF](https://www.roboticsproceedings.org/rss19/p025.pdf)


## 提案手法

RT-1 では、**「Robotics Transformer（RT-1）」という Transformer ベースのモデルクラス**が提案されています。以下にその手法の詳細をまとめます。

### 1. 手法の全体像

RT-1 は、**自然言語命令とカメラ画像（履歴含む）を入力とし、ロボットの離散アクショントークンを出力する Transformer ベースのエンドツーエンドポリシー**です。

> 「We propose a model class, dubbed Robotics Transformer, that exhibits promising scalable model properties.」 [arXiv Abstract](https://arxiv.org/abs/2212.06817)

![1797640297680](image/xt1/1797640297680.png)


### 2. 入力の構成

RT-1 は以下の3つの入力を受け取ります。

| 入力 | 内容 |
|------|------|
| **自然言語命令** | タスク内容を記述したテキスト（例: 「青いコップを引き出しから取り出して」） |
| **現在のカメラ画像** | ロボット視点のRGB画像 |
| **過去6ステップの画像履歴** | 合計7フレームの時系列画像 |

画像履歴を含めることで、**動的な環境変化や動作の文脈**を捉えられるようになっています。

> 「These 8 tokens per-image are then concatenated with the other images in the history, forming 48 total tokens (with added position encoding) to be fed into the Transformer backbone of RT-1.」 [arXiv HTML版](https://arxiv.org/html/2212.06817)


### 3. アーキテクチャの詳細

RT-1 のアーキテクチャは、以下の4つの主要コンポーネントで構成されています。

#### 3-1. FiLM-conditioned EfficientNet（画像エンコーダ）

入力画像を特徴量に変換するためのエンコーダです。

- **EfficientNet-B3** をベースに使用
- **FiLM（Feature-wise Linear Modulation）** を用いて、自然言語命令の条件付けを画像特徴に適用
- これにより、同じ画像でも命令の内容に応じて異なる特徴が抽出されます

#### 3-2. TokenLearner（トークン圧縮）

画像エンコーダの出力を Transformer に入力可能なトークン列に圧縮します。

- 1枚の画像から **8個のトークン** を生成
- 7フレーム分で **計48トークン** を Transformer に入力
- これにより、Transformer の計算量を大幅に削減し、長いコンテキストを扱えるようにしています

> 「This allows us to soft-select image tokens based on their information, passing only the important token combinations to the subsequent Transformer layers.」 [arXiv HTML版](https://arxiv.org/html/2212.06817)

#### 3-3. Transformer（Decoder-only）

TokenLearner から得られた48トークンを処理する Transformer です。

- **Decoder-only アーキテクチャ**（GPT 系と同様）
- 自己回帰的に次のアクショントークンを予測
- 位置エンコーディングを付与して時系列情報を保持

#### 3-4. Action Tokenization（アクションの離散化）

ロボットの連続的なモーター指令を離散トークンに変換します。

- アクション次元（カメラパン・チルト、XYZ移動、回転、グリッパ開閉、終了フラグ）をそれぞれ **256段階の離散値** に量子化
- これにより、言語モデルと同じ「次トークン予測」問題として扱えるようになります

### 4. 学習方法

RT-1 は **模倣学習（Behavioral Cloning）** で学習されます。

- 人間のデモンストレーション（言語命令 + 画像 + 実行されたアクション）を教師データとして使用
- 損失関数は、正解アクショントークンと予測アクショントークンの **クロスエントロピー損失**
- 130,000+ エピソード、700+ タスク、13台のロボットで17ヶ月かけて収集されたデータで学習

### 5. スケーラビリティの工夫

RT-1 では、モデルサイズとデータサイズを増やすほど性能が向上する**スケーリング則**を実現するため、以下の工夫がされています。

- **高容量アーキテクチャ**: EfficientNet + TokenLearner + Transformer の組み合わせで、多様なデータを吸収できる設計
- **タスク非依存の学習**: 特定のタスクに特化せず、700以上の多様なタスクを同時に学習
- **データ多様性**: 異なる物体、背景、照明条件、ロボット個体のばらつきを含む大規模データセット

> 「We argue that one of the keys to the success of such general robotic models lies with open-ended task-agnostic training, combined with high-capacity architectures that can absorb all of the diverse, robotic data.」 [arXiv Abstract](https://arxiv.org/abs/2212.06817)

### 6. 先行研究との違い

| 手法 | 特徴 | RT-1との違い |
|------|------|-------------|
| **BC-Z** | 自然言語条件付き模倣学習 | RT-1はTransformer + TokenLearnerで高容量化 |
| **Gato** | 多言語・多モーダル汎用モデル | RT-1はロボット特化のエンコーダとアクション離散化 |
| **タスク特化モデル** | 1タスク1モデル | RT-1は1モデルで700+タスクを実行 |

## 実験

RT-1 の実験は、大規模な実世界ロボット評価（3,000試行以上）と、モデル・データセットの構成要素に関するアブレーションスタディで構成されています。以下にまとめます。

### 1. 実験の目的

RT-1 の実験では、以下の3つの問いに答えることを目指しています。

1. **性能**: RT-1 は学習済みタスクをどれだけ高い成功率で実行できるか
2. **一般化**: 未学習のタスク・物体・環境に対してどれだけ一般化できるか
3. **頑健性**: 妨害物や背景変化に対してどれだけ頑健か
4. **スケーラビリティ**: モデルサイズ・データサイズ・データ多様性が性能にどう影響するか

> 「Our experiments not only demonstrate that RT-1 can exhibit significantly improved generalization and robustness compared to prior techniques, but also evaluate and ablate many design choices in both the model and in the composition of the training set.」 [RSS 2023 Proceedings PDF](https://www.roboticsproceedings.org/rss19/p025.pdf)

### 2. 実験設定

#### ロボットプラットフォーム
- **Everyday Robots社製モバイルマニピュレータ**: 輪移動ベース + 7自由度アーム + 2指グリッパ
- **入力**: カメラ画像（RGB）+ 自然言語命令
- **出力**: ベース移動・アーム・グリッパの離散アクショントークン
- **制御周波数**: 3 Hz（RT-1 は 35M パラメータでありながらリアルタイム制御が可能）

#### データセット
- **130,000+ エピソード**、**700+ タスク**、**13台のロボット**で **17ヶ月** かけて収集
- タスク例: ピック＆プレース、引き出し開閉、瓶開封、ナプキン引き抜き、細長い物体の直立配置など

#### 評価指標
- **成功率（Success Rate）**: 各タスク・カテゴリにおける成功割合

### 3. ベースラインとの比較

RT-1 は、同じデータセットで以下の先行モデルと比較されました。

| モデル | 特徴 |
|--------|------|
| **BC-Z** (Jang et al., 2021) | 自然言語条件付き模倣学習の先駆 |
| **BC-Z XL** | BC-Z の大規模版 |
| **Gato** (Reed et al., 2022) | 多言語・多モーダル汎用 Transformer |

#### 結果: 総合性能

| 評価カテゴリ | RT-1 | BC-Z | BC-Z XL | Gato |
|-------------|------|------|---------|------|
| **Seen Tasks（学習済みタスク）** | **97%** | 72% | 56% | 65% |
| **Unseen Tasks（未学習タスク）** | **76%** | 52% | 43% | 19% |
| **Distractors（妨害物あり）** | **83%** | 47% | 23% | 43% |
| **Backgrounds（背景変化あり）** | **59%** | 41% | 35% | 35% |

> 「On seen tasks, RT-1 is able to perform 97% of the more than 200 instructions successfully, which is 25% more than BC-Z and 32% more than Gato. On unseen tasks, RT-1 shows it is capable of generalizing to novel instructions, performing 76% of the never-before-seen instructions, 24% more than the next best baseline.」 [RSS 2023 Proceedings PDF](https://www.roboticsproceedings.org/rss19/p025.pdf)

![1797640360041](image/xt1/1797640360041.png)

### 4. 各評価カテゴリの詳細

#### 4-1. Seen Tasks（学習済みタスク）
- 200以上の命令を含む学習時に見たタスク群
- RT-1 は **97%** の成功率を達成
- BC-Z（72%）より **25%** 高く、Gato（65%）より **32%** 高い

#### 4-2. Unseen Tasks（未学習タスク）
- 学習時に見たことのない**命令の組み合わせ**（例: 新しい物体＋新しい場所＋新しい動作の組み合わせ）
- RT-1 は **76%** の成功率
- 次点の BC-Z（52%）より **24%** 高い
- 自然言語条件付けにより、既知の概念の新しい組み合わせを理解できることが示された

#### 4-3. Distractors（妨害物への頑健性）
- 作業領域に**学習時にない物体を追加**した環境で評価
- RT-1 は **83%** の成功率
- BC-Z（47%）より **36%** 高い
- TokenLearner による重要トークンの選択が、無関係な視覚情報を無視するのに寄与

#### 4-4. Backgrounds（背景変化への頑健性）
- 学習時と**異なる背景**（新しいキッチン、新しい照明、新しいテクスチャ）で評価
- RT-1 は **59%** の成功率
- BC-Z（41%）より **18%** 高い


### 5. アブレーションスタディ

#### 5-1. モデル構成要素のアブレーション

| 構成 | Seen Tasks | Unseen Tasks |
|------|-----------|--------------|
| **RT-1（フル）** | **97%** | **76%** |
| TokenLearner なし | 低下 | 低下 |
| FiLM なし | 低下 | 低下 |
| 画像履歴なし（現在フレームのみ） | 低下 | 低下 |

TokenLearner、FiLM、画像履歴のすべてが一般化に貢献することが確認されました。

#### 5-2. データセット構成のアブレーション

| データ構成 | 効果 |
|-----------|------|
| **タスク数を増やす** | 一般化性能が向上 |
| **物体の多様性を増やす** | 未学習物体への一般化が向上 |
| **環境の多様性を増やす** | 背景変化への頑健性が向上 |
| **シミュレーションデータを追加** | 元のタスク性能を維持しつつ新シナリオで改善 |
| **他ロボットデータを追加** | 元のタスク性能を維持しつつ一般化が向上 |

> 「We further show that RT-1 can incorporate data from simulation or even other robot types, retaining performance on the original tasks and improving generalization to new scenarios.」 [RSS 2023 Proceedings PDF](https://www.roboticsproceedings.org/rss19/p025.pdf)

### 6. SayCan フレームワークでの長期タスク実行

RT-1 は **SayCan**（Ahn et al., 2022）という長期タスク計画フレームワークの下位ポリシーとして使用されました。

- **50ステージ** に及ぶ非常に長いホライズンのタスクを実行可能
- 例: 「コップを取って、引き出しを開けて、中に入れて、閉める」などの複数ステップタスク
- SayCan w/ RT-1 の成功率: 長期タスクで高い実行可能性を示した

> 「This level of performance allows us to execute very long horizon tasks in the SayCan framework, with as many as 50 stages.」 [RSS 2023 Proceedings PDF](https://www.roboticsproceedings.org/rss19/p025.pdf)

### 7. スケーリング則の実証

RT-1 では、以下のスケーリング則が実証されました。

- **モデルサイズを大きくする** → 性能が向上
- **データサイズを大きくする** → 性能が向上
- **データの多様性を高める** → 一般化性能が向上

これは、CV・NLP で観測されたスケーリング則がロボット分野でも成立することを示す重要な結果です。

## 総括

**RT-1**は、Googleが開発した実世界ロボット制御のためのTransformerベースの汎用ポリシーです。

- **背景**: CVやNLPでは大規模モデルが成功していたが、ロボット分野では実世界データ収集の困難さから同様のスケーラビリティが示されていませんでした。
- **手法**: 自然言語命令とカメラ画像（現在＋過去6フレーム）を入力とし、FiLM-conditioned EfficientNetで画像特徴を抽出、TokenLearnerでトークンを圧縮し、Transformerで離散化されたロボットアクションを自己回帰的に予測します。
- **データ**: 13台のロボットで17ヶ月かけて収集した130,000+エピソード、700+タスクで学習。
- **結果**: 学習済みタスクで**97%**、未学習タスクで**76%**、妨害物環境で**83%**、背景変化で**59%**の成功率を達成し、先行研究（BC-Z、Gato）を大幅に上回りました。
- **意義**: ロボット分野においても「データとモデルをスケールさせれば性能が向上する」というスケーリング則を実証し、後続のRT-2やRT-Xの基盤となりました。
