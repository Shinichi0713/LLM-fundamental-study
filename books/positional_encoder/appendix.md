---
title: "付録 ── 用語集・数式・参考文献"
---

## この付録の使い方

本文を読み進める中で分からない言葉が出てきたら、ここに戻ってください。

- **用語集**: 本書に出てくる言葉の意味
- **数式チートシート**: 各章の主要な式を1か所に集約
- **コード索引**: 章ごとの実行可能なスクリプト
- **参考文献**: 原論文と、次に読むとよい資料
- **学習ロードマップ**: 復習や再学習の順番

## 1. 用語集

### モデルと attention

**Attention（注意）**  
トークン同士の関連度を計算し、関連の強いトークンの情報を集める仕組み。

**Self-Attention（自己注意）**  
同じ系列内のトークン同士でAttentionを計算すること。

**Query / Key / Value（Q / K / V）**  
Attentionの3つの役割。Queryは「何を探すか」、Keyは「何を持っているか」、Valueは「実際に渡す内容」を表す。

**ヘッド（head）**  
Attentionを並列に複数持つときの1つ分。各ヘッドは異なる部分空間を見る。

**d_model**  
モデルの埋め込み次元数。Transformerブロックを通して保持される次元。

**head_dim**  
1つのヘッドあたりの次元数。通常は `d_model // num_heads`。

**因果マスク（causal mask）**  
未来のトークンを見えないようにするマスク。デコーダ型の言語モデルで使う。

**双方向Attention**  
未来も過去も参照できるAttention。BERT型のエンコーダで使う。

**logit**  
softmaxに入れる前のスコア。AttentionではQueryとKeyの内積などで計算する。

### 位置と系列

**トークン**  
テキストを分割した単位。単語やサブワードなど。

**パッチ**  
画像を分割した小さな領域。ViTではパッチをトークンとして扱う。

**位置エンコーディング（Positional Encoding）**  
トークンの順番や位置をベクトルとしてモデルに伝える仕組み。

**絶対位置**  
「何番目か」を表す位置。例: 3番目のトークン。

**相対位置**  
「相手からどれくらい離れているか」を表す位置。例: 2つ前のトークン。

**順列不変性（permutation invariance）**  
入力の並びを変えても出力が変わらない性質。位置情報のない双方向Attentionはこれに近い。

**外挿（extrapolation）**  
学習時より長い系列や、学習時に見ていない範囲を扱うこと。

**内挿（interpolation）**  
学習時に見た範囲の内側で補間すること。位置の圧縮も広義には内挿に近い。

**補間（interpolation）**  
離散的な値をなめらかにつなぐこと。画像の位置埋め込みを別解像度に引き伸ばすときなどに使う。

**コンテキスト長（context length）**  
モデルが一度に扱える系列長。

**KVキャッシュ**  
推論時に過去のKeyとValueを保持しておくメモリ。系列長に比例して増える。

**バケット（bucket）**  
距離をいくつかの区間にまとめたもの。T5の相対位置で使う。

**バイアス（bias）**  
スコアに加える項。相対位置バイアスやALiBiなど。

**周波数（frequency）**  
三角関数が1単位で何ラジアン進むか。RoPEやSinusoidalの設計に使う。

**波長（wavelength）**  
1周期分の長さ。$2\pi / \text{周波数}$。

**位相（phase）**  
回転角や三角関数の角度。RoPEでは位置に比例して進む。

**ノルム（norm）**  
ベクトルの長さ。RoPEの回転では保存される。

### 手法

**Sinusoidal位置エンコーディング**  
sinとcosで位置を表す固定の手法。原論文のTransformerで採用。

**学習型絶対位置埋め込み**  
位置IDごとのベクトルを学習する手法。BERTやGPT-2で使われた。

**相対位置バイアス**  
距離に応じたバイアスをAttentionスコアに加える手法。T5が代表的。

**ALiBi**  
距離に比例した線形ペナルティを加える手法。学習パラメータを持たない。

**RoPE（Rotary Position Embedding）**  
QueryとKeyを位置に応じて回転させる手法。内積に相対位置が現れる。

**Axial RoPE**  
行と列で別々に回転させる2D版のRoPE。

**PI（Position Interpolation）**  
位置を圧縮して学習範囲に収める長文脈拡張。

**NTK-aware Scaling**  
周波数ごとに圧縮の度合いを変える長文脈拡張。

**YaRN**  
NTK-by-partsと温度調整を組み合わせた長文脈拡張。

**NoPE（No Positional Encoding）**  
位置エンコーディングを使わない立場。因果マスクの構造が暗黙の位置情報になる。

**CoPE（Contextual Position Encoding）**  
内容に応じて「数える単位」を変える位置表現。

**SSM（State Space Model）**  
状態を再帰的に更新して系列を処理するモデル。Mambaが代表例。

**ViT（Vision Transformer）**  
画像をパッチに分け、Transformerで処理するモデル。

**DiT（Diffusion Transformer）**  
拡散モデルのバックボーンにTransformerを使うモデル。画像生成で2D位置を扱う。

## 2. 数式チートシート

### Attention

$$
\mathrm{Attention}(Q, K, V)
=
\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + B\right)V
$$

$B$ は位置バイアスやマスクを表す項です。

### Sinusoidal

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

固定オフセット $k$ に対して、線形変換 $M_k$ が存在します。

$$
PE_{pos+k} = M_k\, PE_{pos}
$$

### 相対位置バイアス

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} + b(i-j)
$$

T5では $b$ をバケットごとに学習します。

### ALiBi

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} - m_h |i-j|
$$

$$
m_h = 2^{-8h/H}, \quad h = 1, \dots, H
$$

### RoPE（2次元の回転）

$$
R(\phi) =
\begin{bmatrix}
\cos\phi & -\sin\phi \\
\sin\phi & \cos\phi
\end{bmatrix}
$$

$$
\mathbf{q}_m = R(m\theta)\mathbf{q}, \quad
\mathbf{k}_n = R(n\theta)\mathbf{k}
$$

$$
\mathbf{q}_m \cdot \mathbf{k}_n
= \mathbf{q}^\top R((n-m)\theta)\mathbf{k}
$$

### RoPE（高次元）

$$
\theta_i = 10000^{-2i/d}, \quad i = 0, 1, \dots, d/2-1
$$

$$
\mathbf{q}_m \cdot \mathbf{k}_n
=
\sum_i \mathbf{q}^{(i)\top} R((n-m)\theta_i)\mathbf{k}^{(i)}
$$

### 長文脈拡張

Position Interpolation:

$$
m' = m \times \frac{L_{train}}{L_{target}}
$$

NTK-aware:

$$
base' = base \times s^{\frac{d}{d-2}}, \quad s = \frac{L_{target}}{L_{train}}
$$

### 2D Sinusoidal

$$
\mathrm{PE}_{2D}(r, c)
=
\left[
\mathrm{PE}_{1D}(r;\, d/2),\;
\mathrm{PE}_{1D}(c;\, d/2)
\right]
$$

### 2D RoPE

$$
\mathbf{q}_{(r,c)}
=
R_{\text{row}}(r)\,R_{\text{col}}(c)\,\mathbf{q}
$$

内積は行と列の位置差 $(\Delta r, \Delta c)$ だけで決まります。

### CoPE

$$
p_{ij} = \sum_{k=j+1}^{i} g_k
$$

$g_k$ は「そのトークンを数えるか」を表すゲートです。

### SSM

$$
h_t = A h_{t-1} + B x_t
$$

$$
y_t = C h_t
$$

### メモリ

KVキャッシュ（層数 $N$、次元 $d$、系列長 $T$、バッチ $B$、1要素 $b$ バイト）:

$$
\text{KV} = 2 \times N \times d \times T \times B \times b
$$

Attentionスコア行列（ヘッド数 $H$）:

$$
\text{scores} = H \times T^2 \times B \times b
$$

## 3. コード索引

各章のコードは `code/` 以下にあり、単体で実行できます。

| 章 | ファイル | 内容 |
| --- | --- | --- |
| 第1章 | `ch01_position_basics.py` | 位置の基本とSinusoidalの観察 |
| 第2章 | `ch02_attention_permutation.py` | Attentionの順列不変性 |
| 第3章 | `ch03_sinusoidal.py` | Sinusoidalの実装と相対性 |
| 第4章 | `ch04_learned_absolute.py` | 学習型絶対位置と最大長 |
| 第5章 | `ch05_relative_bias.py` | T5型の相対位置バイアス |
| 第6章 | `ch06_alibi.py` | ALiBiの距離減衰 |
| 第7章 | `ch07_rope_theory.py` | RoPEの数学と相対性 |
| 第8章 | `ch08_rope_implementation.py` | RoPEの実装とAttentionへの組み込み |
| 第9章 | `ch09_rope_long_context.py` | PI / NTK-awareの比較 |
| 第10章 | `ch10_mini_bert_experiment.py` | mini BERTでの位置エンコーダ比較 |
| 第11章 | `ch11_2d_positional.py` | 2D Sinusoidalと2D RoPE |
| 第12章 | `ch12_beyond_rope.py` | CoPE・NoPE・SSMの体験 |
| 第13章 | `ch13_comparison.py` | パラメータ数とメモリの見積もり |

実行例:

```bash
python code/ch08_rope_implementation.py
```

画像を保存するスクリプトは `code/output/` にPNGを書き出します。

## 4. 参考文献

### 位置エンコーディング全般

- Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
- Shaw et al., "Self-Attention with Relative Position Representations", NAACL 2018.
- Dai et al., "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", ACL 2019.
- Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", JMLR 2020.（T5）
- Press et al., "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation", ICLR 2022.（ALiBi）

### RoPEと長文脈

- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", Neurocomputing 2024.
- Chen et al., "Extending Context Window of Large Language Models via Positional Interpolation", 2023.
- Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models", ICLR 2024.
- RoPEの性質や長文脈での振る舞いを分析した論文は、2023年以降に複数発表されています。

### 位置表現の新しい方向

- Haviv et al., "Transformer Language Models without Positional Encodings Still Learn Positional Information", EMNLP 2022.（NoPE）
- Golovneva et al., "Contextual Position Encoding: Learning to Count What's Important", 2024.（CoPE）
- Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2024.
- He et al., "DeBERTa: Decoding-enhanced BERT with Disentangled Attention", ICLR 2021.

### 画像・マルチモーダル

- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021.（ViT）
- Peebles & Xie, "Scalable Diffusion Models with Transformers", ICCV 2023.（DiT）
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021.（CLIP）

> 参考文献の年・会議名は版によって異なることがあります。論文を探すときは、タイトルで検索するのが確実です。

## 5. 学習ロードマップ

復習や、誰かに教えるときの順番です。

### ステップ1: 基礎（第0〜2章）

- 位置エンコーディングが何のためにあるか
- Attentionが順番を扱えない理由
- 順列不変性の意味

### ステップ2: 古典手法（第3〜6章）

- Sinusoidalの式と性質
- 学習型絶対位置の限界
- 相対位置バイアスとALiBi

### ステップ3: RoPE（第7〜9章）

- 回転行列と相対性
- PyTorchでの実装
- PI / NTK-aware / YaRN

### ステップ4: 実験と応用（第10〜11章）

- mini BERTでの比較実験
- 2D位置エンコーディング

### ステップ5: 最新動向と選択（第12〜13章）

- NoPE・CoPE・SSM
- タスク別の選び方とコスト見積もり

## 6. よくある質問

**Q. 位置エンコーディングは必須ですか？**  
A. 双方向Attentionで順序を扱うなら、実質必須です。因果マスク付きの言語モデルではNoPEでも位置を学べるという研究がありますが、実務ではRoPEが広く使われています。

**Q. RoPEとSinusoidalの一番の違いは？**  
A. Sinusoidalは入力に足すのに対し、RoPEはQ/Kを回転します。RoPEは射影後の内積で相対性が保たれ、ノルムも保存されます。

**Q. なぜRoPEはQとKだけに適用するのですか？**  
A. 位置は「どのトークンに注目するか」に影響すべきで、Valueの内容まで回転させる必要がないからです。

**Q. 学習型絶対位置はなぜ外挿できないのですか？**  
A. 位置IDごとに独立したベクトルを持つため、学習していない位置のベクトルが存在しないからです。

**Q. baseを大きくすると何が起きますか？**  
A. RoPEの周波数が全体的に小さくなり、遠距離の位相の巻き戻りを抑えやすくなります。近距離の分解能とのバランスが重要です。

**Q. 2Dで次元が割り切れないときは？**  
A. 行用と列用で次元を分けるため、Sinusoidalなら4の倍数、RoPEなら偶数に調整します。端数が出る場合はパディングするか、分割方法を変えます。

**Q. `IndexError: index out of range` が出ました。**  
A. 学習型位置埋め込みの最大長を超えています。最大長を増やす、補間する、RoPEに変える、のいずれかが必要です。

**Q. 未来のトークンが見えてしまいます。**  
A. マスクの向きと適用順を確認してください。バイアスを足した後にマスクし、softmaxの前に `-inf` を入れます。

**Q. 長文脈で `NaN` が出ます。**  
A. `-inf` マスク、dtypeの不一致、スコアの発散が原因です。fp32で試し、マスクの値を確認してください。

## 7. 次のステップ

- 実際のモデル実装を読む（LLaMA、Qwen、Mistralなど）
- Hugging Face Transformersの `rope_scaling` を試す
- 長文脈ベンチマーク（Needle-in-a-Haystack、LongBenchなど）で評価する
- 自分のタスクで、Sinusoidal・RoPE・ALiBiを比較実験する
- 余裕があれば、CoPEやMambaの論文を読む

位置エンコーディングは、地味に見えてモデルの性能を大きく左右する部品です。本書で得た「なぜそうなるのか」という理解が、新しい手法を読むときの土台になれば幸いです。
