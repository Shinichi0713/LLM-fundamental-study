---
title: "KVキャッシュとは？LLMの推論が高速化する仕組みを数学とPythonで徹底解説"
emoji: "🧠"
type: "tech"
topics: ["LLM", "Transformer", "Attention", "KV Cache", "PyTorch", "Python"]
published: true
---

## はじめに

ChatGPTのような大規模言語モデル（LLM）は、私たちが入力した文章を理解し、それに続く文章を生成します。

例えば、次のような質問を入力したとします。

「人工知能の歴史について教えてください」

LLMは、この文章を一度に完成された回答へ変換しているわけではありません。

内部では、文章をトークンという単位に分割し、次に出力するトークンを1つずつ予測しています。

このような生成方式を**自己回帰生成（Autoregressive Generation）**と呼びます。

自己回帰生成では、文章が長くなるほど過去の情報を何度も参照する必要があります。

ここで問題になるのが、過去の情報を処理するために必要な計算です。

例えば、10個のトークンを生成するとき、毎回それまでの文章全体を再計算していたら、同じ計算を何度も繰り返すことになります。

この無駄を減らすために利用される技術が、**KVキャッシュ（Key-Value Cache）**です。

KVキャッシュは、過去のトークンについて計算済みのKeyとValueをメモリに保存し、次のトークンを生成するときに再利用する仕組みです。

現在のLLM推論エンジンでは、非常に重要な高速化技術となっています。

本記事では、KVキャッシュを初めて学ぶ人を対象に、次の順番で解説します。

1. LLMが文章を生成する仕組み
2. TransformerとAttentionの基本
3. Q・K・Vの数学的な意味
4. KVキャッシュが必要になる理由
5. KVキャッシュの数学的な仕組み
6. 計算量とメモリ使用量
7. Python・PyTorchによる実装
8. Hugging Face Transformersでの利用方法
9. KVキャッシュを発展させる技術

最終的には、単にKVキャッシュを利用できるだけでなく、**なぜ高速化するのか、どこにメモリを消費するのか、自分で実装するとどうなるのか**まで理解することを目指します。

---

# 1. まずはLLMが文章を生成する仕組みを理解する

KVキャッシュを理解するには、最初にLLMの文章生成方法を理解する必要があります。

## 1-1. LLMは文章をトークン単位で生成する

LLMは、文章をトークンという単位に分割して処理します。

トークンは、必ずしも日本語の1文字や英語の1単語と一致するわけではありません。

例えば、次の文章があるとします。

「私は猫が好きです」

これを説明のために、次のようなトークンに分けてみます。

```text
[私は] [猫] [が] [好き] [です]
```

実際のトークナイザーでは、異なる分割になる場合があります。

LLMは、このトークン列を入力として受け取り、次に来るトークンの確率を計算します。

例えば、次のような処理です。

```text
入力：「私は猫が」

予測候補：
  好き       0.75
  嫌い       0.10
  かわいい   0.08
  その他     0.07
```

最終的には、確率に基づいて次のトークンを決定します。

例えば「好き」が選択された場合、入力文章は次のようになります。

```text
「私は猫が好き」
```

続いて、もう一度モデルに入力し、次のトークンを予測します。

```text
「私は猫が好き」→「です」
```

この処理を繰り返すことで、文章が生成されます。

## 1-2. 自己回帰生成とは？

このように、直前までに生成したトークンを利用して次のトークンを予測する仕組みを自己回帰生成と呼びます。

数式で表現すると、文章全体の確率は次のようになります。

\[
P(x_1,x_2,\ldots,x_T)
=
\prod_{t=1}^{T}
P(x_t|x_1,\ldots,x_{t-1})
\]

ここで、

- \(x_t\)：t番目のトークン
- \(T\)：文章全体のトークン数
- \(P(x_t|x_1,\ldots,x_{t-1})\)：過去のトークンを条件とした、次のトークンの確率

を表します。

つまり、次のトークンを予測するときには、それより前に出現したすべてのトークンが重要になります。

この性質がKVキャッシュと深く関係しています。

---

# 2. TransformerのAttentionとは何か？

現在の多くのLLMは、Transformerというニューラルネットワークの構造を採用しています。

Transformerの重要な機能の1つがAttentionです。

Attentionは、入力文章の中で、どの単語やトークンに注目すべきかを計算する仕組みです。

## 2-1. なぜAttentionが必要なのか？

例えば、次の文章を考えてみます。

「太郎は昨日、新しいパソコンを購入した。彼はその性能に満足している。」

最後の「彼」は誰を指しているでしょうか？

文章の前半にある「太郎」を参照すれば、誰を指しているのか理解できます。

人間は自然にこのような関係を理解しますが、コンピューターは数値として文章を処理する必要があります。

Attentionは、文章中のトークン同士の関連性を計算することで、このような情報の参照を実現します。

## 2-2. Attentionを構成するQ・K・V

Attentionでは、入力された各トークンから3種類のベクトルを生成します。

- Q（Query）：問い合わせ
- K（Key）：検索キー
- V（Value）：取り出す情報

イメージとしては、図書館で本を探す場面に似ています。

| 要素 | 図書館で例えると | 役割 |
|---|---|---|
| Q | 調べたい内容 | 何を探すか |
| K | 本のタイトルや索引 | どの情報が関連するか |
| V | 本の内容 | 実際に取得する情報 |

例えば、「彼」というトークンが、過去に登場した人物を探しているとします。

Qによって検索条件を作り、過去のトークンが持つKと比較します。

関連性が高いKを持つトークンほど、対応するVから多くの情報を取得します。

この処理がAttentionです。

## 2-3. Q・K・Vはどのように作られるのか？

ここから少し数学的な説明に入ります。

Transformerに入力されるトークンは、最初にEmbeddingという処理によって数値ベクトルに変換されます。

例えば、各トークンを768次元のベクトルで表現するとします。

入力を行列 \(X\) とすると、次のように表現できます。

\[
X \in \mathbb{R}^{T \times d_{model}}
\]

ここで、

- \(T\)：トークン数
- \(d_{model}\)：モデルの内部表現の次元数

です。

この入力行列に対して、3つの異なる重み行列を適用します。

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

それぞれの重み行列は学習によって獲得されたパラメータです。

例えば、モデルの次元数を768とすると、説明を簡単にするために次のような形を考えます。

\[
X \in \mathbb{R}^{T \times 768}
\]

\[
W_Q,W_K,W_V
\in \mathbb{R}^{768 \times 768}
\]

すると、

\[
Q,K,V \in \mathbb{R}^{T \times 768}
\]

となります。

つまり、同じ入力データから、異なる重み行列を使って3種類の情報を作っているのです。

## 2-4. Attentionの数学的な計算

Attentionの計算式は、次のようになります。

\[
Attention(Q,K,V)
=
softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
\]

この式を順番に理解していきます。

### Step 1：QとKの内積を計算する

\[
S=QK^T
\]

QとKの内積を計算することで、トークン同士の関連性を数値化します。

例えば、Qが「彼」に対応するベクトルで、Kが「太郎」に対応するベクトルなら、両者の内積が大きいほど関連性が高いと判断できます。

内積は次のように計算されます。

\[
q \cdot k
=
\sum_{i=1}^{d_k}q_i k_i
\]

ベクトルの各要素を掛け合わせ、その合計を求めます。

### Step 2：スケーリングする

\[
S'=\frac{QK^T}{\sqrt{d_k}}
\]

なぜ \(\sqrt{d_k}\) で割るのでしょうか？

ベクトルの次元数が大きくなるほど、内積の値も大きくなりやすくなります。

そのままSoftmaxに入力すると、確率分布が極端に偏る可能性があります。

例えば、

```text
Softmax([1, 2, 3])
```

と、

```text
Softmax([10, 20, 30])
```

では、後者の方が最大値に確率が集中します。

このような状態では、学習時の勾配が小さくなるなど、最適化が難しくなる可能性があります。

そこで、内積の値を次元数に応じて調整します。

一般的な仮定の下では、各要素の分散が一定になるようにスケーリングする役割があります。

### Step 3：Softmaxで確率に変換する

\[
A=softmax(S')
\]

Softmaxは、入力された数値を合計が1になる確率分布に変換する関数です。

例えば、

```text
入力：
[2.0, 1.0, 0.5]

Softmax：
[0.59, 0.24, 0.17]
```

この場合、最初の要素に最も注目していることになります。

### Step 4：Vに確率を掛ける

\[
O=AV
\]

最後に、Attentionで求めた確率をVに掛け合わせます。

これによって、関連性の高いトークンが持つ情報を強く反映した出力が得られます。

つまりAttentionは、

1. どこに注目するかを決める
2. 注目度に応じて情報を取り出す

という2段階の処理で構成されています。

## 2-5. 実際のLLMではCausal Maskを使う

LLMが文章を生成するときには、未来のトークンを参照してはいけません。

例えば、次の文章を考えます。

```text
私は 猫 が 好き
```

「猫」を処理している段階では、「好き」という未来の情報を参照できないようにする必要があります。

そこで使われるのがCausal Maskです。

Attentionのスコア行列に対して、未来の位置を \(-\infty\) に設定します。

\[
S_{ij}=
\begin{cases}
S_{ij} & j \leq i\\
-\infty & j > i
\end{cases}
\]

Softmaxを適用すると、\(-\infty\) の位置は確率0になります。

この仕組みによって、各トークンは自分より前のトークンだけを参照できます。

これが自己回帰生成を実現するための重要な仕組みです。

---

# 3. なぜKVキャッシュが必要なのか？

ここまでの説明で、LLMがAttentionを利用して過去のトークンを参照していることが分かりました。

それでは、KVキャッシュがない場合に何が起きるのかを考えてみましょう。

## 3-1. KVキャッシュがない場合

次の文章を生成するとします。

```text
私は 猫 が 好き
```

1トークンずつ生成する場合、入力は次のように増えていきます。

| ステップ | 入力されるトークン | 新しく計算するK・V |
|---|---|---|
| 1 | 私は | 私は |
| 2 | 私は、猫 | 私は、猫 |
| 3 | 私は、猫、が | 私は、猫、が |
| 4 | 私は、猫、が、好き | 私は、猫、が、好き |

ここで問題になるのは、過去のトークンのK・Vも毎回再計算していることです。

例えば、2ステップ目では「私は」のK・Vをもう一度計算しています。

3ステップ目では「私は」「猫」のK・Vを再計算しています。

文章が長くなるほど、同じ計算を繰り返すことになります。

## 3-2. KVキャッシュを利用した場合

KVキャッシュでは、一度計算したK・Vを保存します。

```text
Step 1:
[私は]
K・Vを計算して保存

Step 2:
[猫] + 過去のKVキャッシュ
猫のK・Vだけを計算して追加

Step 3:
[が] + 過去のKVキャッシュ
がのK・Vだけを計算して追加

Step 4:
[好き] + 過去のKVキャッシュ
好きのK・Vだけを計算して追加
```

このように、過去のトークンのK・Vを再計算する必要がなくなります。

これがKVキャッシュの基本的な考え方です。

## 3-3. なぜKとVだけを保存するのか？

ここがKVキャッシュの最も重要なポイントです。

AttentionではQ・K・Vを使いますが、なぜQは保存しないのでしょうか？

理由は、それぞれの役割が異なるためです。

- Q：現在処理しているトークンの問い合わせ情報
- K：過去のトークンを検索するための情報
- V：過去のトークンから取り出す情報

新しいトークンを処理するときには、新しいQが必要です。

一方、過去のトークンについては、その内容とモデルの計算条件が変わらなければ、K・Vを再計算する必要はありません。

例えば、3番目のトークンを処理する場合を考えます。

```text
過去：
[私は] [猫]

現在：
[が]
```

このとき、

```text
Q：が から新しく計算

K：私は、猫、が
V：私は、猫、が
```

という状態になります。

過去の「私は」「猫」のK・Vは保存してあるため、新しく計算するのは「が」の分だけです。

なお、Qをキャッシュしない理由は、将来のAttention計算では過去のQが不要だからです。

生成時に必要なのは、現在のQと、過去を含めたK・Vです。

---

# 4. KVキャッシュを数学的に理解する

ここからは、KVキャッシュを数式で整理します。

## 4-1. キャッシュなしの場合

時刻 \(t\) で新しいトークンを処理するとします。

入力は次のようになります。

\[
X_t=[x_1,x_2,\ldots,x_t]
\]

KVキャッシュがない場合、各トークンについてQ・K・Vを計算します。

\[
Q_t=X_tW_Q
\]

\[
K_t=X_tW_K
\]

\[
V_t=X_tW_V
\]

その後、Attentionを計算します。

\[
O_t=
softmax\left(
\frac{Q_tK_t^T}{\sqrt{d_k}}+M
\right)V_t
\]

ここで \(M\) はCausal Maskです。

この計算では、過去のトークンに対してもQ・K・Vの射影計算をやり直しています。

## 4-2. キャッシュありの場合

KVキャッシュがある場合は、過去のK・Vを保存しておきます。

時刻 \(t-1\) までのキャッシュを次のように定義します。

\[
K_{cache}=K_{1:t-1}
\]

\[
V_{cache}=V_{1:t-1}
\]

新しいトークン \(x_t\) に対してだけQ・K・Vを計算します。

\[
q_t=x_tW_Q
\]

\[
k_t=x_tW_K
\]

\[
v_t=x_tW_V
\]

次に、過去のキャッシュと新しいK・Vを結合します。

\[
K_{new}=[K_{cache};k_t]
\]

\[
V_{new}=[V_{cache};v_t]
\]

そして、現在のQからAttentionを計算します。

\[
o_t=
softmax\left(
\frac{q_tK_{new}^T}{\sqrt{d_k}}
\right)V_{new}
\]

ここで重要なのは、Qは1トークン分ですが、K・Vは過去の全トークン分を含んでいることです。

つまり、

**K・Vの再計算は不要になりますが、現在のQが過去の全K・Vを参照する計算は必要です。**

この違いを理解することが、KVキャッシュの数学的な理解につながります。

## 4-3. なぜ過去のK・Vは変わらないのか？

ここにはTransformerのCausal Maskが関係しています。

Transformerの各層では、各トークンの表現をAttentionによって更新します。

通常の因果的なTransformerでは、位置 \(t\) の表現は位置 \(1\) から \(t\) までの情報だけを参照します。

つまり、位置 \(t\) の表現は未来のトークンに依存しません。

例えば、

```text
入力A：
私は

入力B：
私は猫
```

この2つを比較すると、最初のトークン「私」の表現は、未来の「猫」に影響されません。

そのため、入力Aで計算した「私」のK・Vは、入力Bになっても同じになります。

この性質によって、過去のK・Vを保存して再利用できます。

ただし、次の条件が必要です。

- モデルの重みが同じ
- 過去の入力トークンが同じ
- 位置情報の扱いが同じ
- Attentionのマスク条件が同じ
- 過去の計算結果に影響する追加条件が変わらない

例えば、モデルの重みを変更したり、過去の入力を変更したりした場合、以前のキャッシュをそのまま使うことはできません。

また、実際のTransformerでは、各層のK・Vを個別に保存する必要があります。

---

# 5. KVキャッシュによって計算量はどれくらい変わるのか？

KVキャッシュの効果を理解するには、計算量を比較するのが分かりやすいです。

## 5-1. キャッシュなしの計算量

文章の長さを \(T\) とします。

1トークン目では1トークン分を処理します。

2トークン目では2トークン分を処理します。

3トークン目では3トークン分を処理します。

このように、生成するたびに全体を再計算します。

Attentionの計算量は、系列長 \(t\) に対して概ね次のようになります。

\[
O(t^2d)
\]

ここで \(d\) はAttentionの特徴次元です。

全トークンを生成するまでの計算量を合計すると、

\[
\sum_{t=1}^{T}O(t^2d)
\]

となります。

したがって、

\[
O\left(d\sum_{t=1}^{T}t^2\right)
\]

等差数列の平方和は、

\[
\sum_{t=1}^{T}t^2
=
\frac{T(T+1)(2T+1)}{6}
\]

です。

そのため、全体の計算量は、

\[
O(T^3d)
\]

となります。

## 5-2. キャッシュありの計算量

KVキャッシュを利用すると、各ステップで新しいトークンのQ・K・Vだけを計算します。

ただし、現在のQは過去のK・Vすべてを参照します。

そのため、Attentionの計算量は時刻 \(t\) で、

\[
O(td)
\]

となります。

全体では、

\[
\sum_{t=1}^{T}O(td)
\]

なので、

\[
O\left(d\sum_{t=1}^{T}t\right)
\]

\[
=
O\left(d\frac{T(T+1)}{2}\right)
\]

したがって、

\[
O(T^2d)
\]

となります。

## 5-3. 計算量の比較

| 項目 | KVキャッシュなし | KVキャッシュあり |
|---|---|---|
| 過去のK・Vの再計算 | あり | なし |
| 新しいQの計算 | あり | あり |
| 過去K・VとのAttention | あり | あり |
| 全体のAttention計算量 | \(O(T^3d)\) | \(O(T^2d)\) |
| キャッシュメモリ | 不要 | 必要 |

これは、プロンプトを最初から順番に再入力して毎回フル計算する方式と、キャッシュを使って逐次生成する方式を比較した場合の理論的な説明です。

実際のLLMでは、プロンプトをまとめて処理するPrefillという工程があるため、さらに正確には次のように考えます。

プロンプト長を \(P\)、生成トークン数を \(G\) とすると、KVキャッシュを使ったAttention計算量は概ね、

\[
O(P^2d)+O((PG+G^2)d)
\]

です。

最初の項はPrefill、後半の項はDecodeを表しています。

一方、毎回全系列を再計算する場合は、生成ステップごとに系列全体を処理するため、概ね、

\[
O\left(d\sum_{t=P}^{P+G}t^2\right)
\]

となります。

この差が、KVキャッシュを利用する大きな理由です。

なお、ここでの計算量はAttention部分に注目したものです。実際のTransformerには、MLPや正規化などの計算も存在します。

---

# 6. KVキャッシュはどれくらいメモリを使用するのか？

KVキャッシュは計算量を削減できますが、その代わりにGPUメモリを使用します。

このメモリ使用量は、モデルの構造と入力系列長によって決まります。

## 6-1. メモリ使用量の計算式

KVキャッシュに必要なメモリ量は、概ね次の式で計算できます。

\[
M=
2 \times L \times B \times T
\times H_{kv} \times D_h \times S
\]

それぞれの意味は次のとおりです。

| 記号 | 意味 |
|---|---|
| \(2\) | KeyとValueの2種類 |
| \(L\) | Transformerの層数 |
| \(B\) | バッチサイズ |
| \(T\) | トークン数 |
| \(H_{kv}\) | KVヘッド数 |
| \(D_h\) | 1ヘッドあたりの次元数 |
| \(S\) | 1要素あたりのバイト数 |

例えば、次のモデルを考えます。

```python
num_layers = 32
batch_size = 1
seq_length = 8192
num_kv_heads = 8
head_dim = 128
bytes_per_element = 2  # FP16
```

この場合、

\[
M=
2\times32\times1\times8192
\times8\times128\times2
\]

となります。

計算結果は、

\[
M=1,073,741,824\ bytes
\]

つまり、約1GiBです。

1つのユーザーの会話だけでも、条件によっては1GB程度のKVキャッシュが必要になることが分かります。

## 6-2. Pythonでメモリ使用量を計算する

実際にPythonで計算してみましょう。

```python
def estimate_kv_cache_memory(
    num_layers,
    batch_size,
    seq_length,
    num_kv_heads,
    head_dim,
    bytes_per_element=2
):
    memory = (
        2
        * num_layers
        * batch_size
        * seq_length
        * num_kv_heads
        * head_dim
        * bytes_per_element
    )

    return {
        "bytes": memory,
        "MB": memory / (1024 ** 2),
        "GB": memory / (1024 ** 3),
        "GiB": memory / (1024 ** 3),
    }


result = estimate_kv_cache_memory(
    num_layers=32,
    batch_size=1,
    seq_length=8192,
    num_kv_heads=8,
    head_dim=128,
    bytes_per_element=2
)

print(result)
```

出力例：

```text
{
    'bytes': 1073741824,
    'MB': 1024.0,
    'GB': 1.0,
    'GiB': 1.0
}
```

ここで重要なのは、KVキャッシュのメモリ使用量がトークン数に比例することです。

つまり、会話が長くなるほど、必要なGPUメモリも増加します。

## 6-3. バッチサイズによる影響

バッチサイズを増やすと、KVキャッシュのメモリ使用量も比例して増えます。

例えば、

```python
batch_size = 1
```

から、

```python
batch_size = 8
```

に変更すると、理論上のKVキャッシュ容量は8倍になります。

そのため、大量のユーザーから同時にリクエストを受け付けるLLMサーバーでは、KVキャッシュの管理が非常に重要になります。

---

# 7. Python・PyTorchでKVキャッシュをゼロから実装する

ここからは実際にPythonを使ってKVキャッシュを構築してみます。

まずは、TransformerのAttentionを簡略化した構造を実装します。

今回の目的は、KVキャッシュの仕組みを理解することです。

そのため、次の要素に絞ります。

- 1つのAttentionヘッド
- Q・K・Vの線形変換
- Causal Mask
- KVキャッシュ
- キャッシュあり・なしの出力比較

実際のLLMでは複数のAttentionヘッドや複数のTransformer層を利用しますが、基本的な仕組みは同じです。

## 7-1. 必要なライブラリ

```bash
pip install torch
```

## 7-2. Attentionを実装する

まず、KVキャッシュを使わない通常のAttentionを実装します。

```python
import torch
import torch.nn as nn
import math


class CausalSelfAttention(nn.Module):

    def __init__(self, d_model):

        super().__init__()

        self.d_model = d_model

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        self.Wo = nn.Linear(d_model, d_model)

    def forward(self, x):

        # x: [batch, seq_len, d_model]

        batch_size, seq_len, _ = x.shape

        # Q, K, Vを計算
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        # Attention Score
        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) / math.sqrt(self.d_model)

        # Causal Mask
        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        # Attention Weight
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Weighted Sum
        output = torch.matmul(
            attention_weights,
            v
        )

        output = self.Wo(output)

        return output
```

ここでは、入力を次の形で扱っています。

```text
x.shape = [batch_size, seq_len, d_model]
```

例えば、

```python
x.shape = [1, 4, 64]
```

の場合、

- バッチサイズ：1
- トークン数：4
- 特徴次元数：64

となります。

Q・K・Vを作成した後、QとKの内積を計算します。

```python
scores = torch.matmul(
    q,
    k.transpose(-2, -1)
)
```

この結果は、

```text
[1, 4, 4]
```

となります。

各トークンが、ほかのトークンにどの程度注目するかを表す行列です。

## 7-3. KVキャッシュを利用するAttentionを実装する

次に、KVキャッシュを利用する処理を追加します。

ポイントは、過去のK・Vを引数として受け取り、新しいトークンのK・Vを追加することです。

```python
class CausalSelfAttentionWithCache(nn.Module):

    def __init__(self, d_model):

        super().__init__()

        self.d_model = d_model

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        self.Wo = nn.Linear(d_model, d_model)

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) / math.sqrt(self.d_model)

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        output = torch.matmul(
            attention_weights,
            v
        )

        output = self.Wo(output)

        # 初回は全トークンのK,Vをキャッシュとして返す
        kv_cache = {
            "key": k,
            "value": v
        }

        return output, kv_cache

    def decode_step(self, x, kv_cache=None):

        # x: [batch, 1, d_model]

        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        # 過去のK,Vと結合
        if kv_cache is not None:

            k = torch.cat(
                [kv_cache["key"], k],
                dim=1
            )

            v = torch.cat(
                [kv_cache["value"], v],
                dim=1
            )

        # 現在のQから全K,Vを参照
        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) / math.sqrt(self.d_model)

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        output = torch.matmul(
            attention_weights,
            v
        )

        output = self.Wo(output)

        # キャッシュを更新
        new_cache = {
            "key": k,
            "value": v
        }

        return output, new_cache
```

この実装では、次の部分が特に重要です。

```python
q = self.Wq(x)
k = self.Wk(x)
v = self.Wv(x)
```

入力された新しいトークンだけからQ・K・Vを作成しています。

次に、

```python
k = torch.cat(
    [kv_cache["key"], k],
    dim=1
)
```

によって、過去のKと新しいKを結合しています。

同様にVも結合します。

これによって、過去のトークンのK・Vを再計算せずに利用できます。

なお、このコードは理解を優先した実装です。実際の高速なLLM実装では、毎回torch.catでキャッシュ全体をコピーすることを避け、事前確保したバッファやブロック単位のメモリ管理を利用します。

## 7-4. キャッシュあり・なしで出力が一致するか検証する

KVキャッシュは高速化のための仕組みですが、出力結果が変わってしまっては意味がありません。

そこで、キャッシュなしで計算した結果と、キャッシュありで計算した結果を比較します。

```python
import torch

torch.manual_seed(42)

d_model = 64
seq_len = 8

# モデル作成
attention = CausalSelfAttentionWithCache(
    d_model=d_model
)

attention.eval()

# 入力データ
x = torch.randn(
    1,
    seq_len,
    d_model
)

with torch.no_grad():

    # キャッシュなし
    output_full, _ = attention(x)

    # キャッシュあり
    cache = None
    outputs = []

    for t in range(seq_len):

        x_t = x[:, t:t+1, :]

        output_t, cache = attention.decode_step(
            x_t,
            cache
        )

        outputs.append(output_t)

    output_cached = torch.cat(
        outputs,
        dim=1
    )

# 差分を確認
diff = torch.abs(
    output_full - output_cached
)

print("最大誤差:", diff.max().item())
print("平均誤差:", diff.mean().item())

print(
    "一致:",
    torch.allclose(
        output_full,
        output_cached,
        atol=1e-5,
        rtol=1e-5
    )
)
```

期待される結果は、次のようになります。

```text
最大誤差: 非常に小さい値
平均誤差: 非常に小さい値
一致: True
```

GPUや演算順序によって浮動小数点の誤差が発生する可能性はありますが、基本的には同じ結果になります。

ここで理解してほしいことは、KVキャッシュはAttentionの計算結果を近似する技術ではないということです。

通常の条件下では、過去の計算結果を保存して再利用することで、同じ計算を省略しています。

## 7-5. 実装上の重要な注意点

上記の実装は、KVキャッシュの基本原理を理解するためのものです。

実際のLLMとは、次の点が異なります。

| 項目 | 今回の実装 | 実際のLLM |
|---|---|---|
| Attentionヘッド | 1 | 複数 |
| Transformer層 | 1 | 数十層以上の場合もある |
| 位置情報 | 省略 | RoPEなどを使用 |
| KVキャッシュ | 単純な辞書 | レイヤー・ヘッドごとに管理 |
| メモリ管理 | torch.cat | 事前確保・ブロック管理など |
| Attention計算 | 通常の行列演算 | FlashAttentionなども利用 |

ただし、KVキャッシュの基本的な考え方は同じです。

---

# 8. 実際のLLMでKVキャッシュを利用する

ここまでは、PyTorchでAttentionとKVキャッシュを自作しました。

次に、実際のLLMを使う場合を考えてみましょう。

Hugging Face Transformersを利用すると、比較的簡単にKVキャッシュを利用できます。

## 8-1. ライブラリのインストール

```bash
pip install torch transformers
```

モデルを読み込むためのコードを作成します。

```python
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

model_name = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16
)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = model.to(device)
model.eval()
```

※この例ではCUDAが利用できるGPU環境を想定しています。CPUで実行する場合は、CPU対応のdtypeに変更してください。

## 8-2. KVキャッシュを有効にして文章を生成する

最も簡単な方法は、generateにuse_cache=Trueを指定することです。

```python
prompt = "人工知能の歴史について説明してください。"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(device)

with torch.inference_mode():

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        use_cache=True
    )

text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print(text)
```

これだけで、対応モデルではKVキャッシュを利用した生成が行われます。

通常、モデルの設定でKVキャッシュが有効になっている場合は、明示的に指定しなくても利用されます。

## 8-3. PrefillとDecodeを分けて実行する

もう少し内部の動作を理解するために、モデルのforwardを直接呼び出してみます。

LLMの推論は、主に2つの段階に分けられます。

### Prefill

最初に入力されたプロンプト全体を処理します。

この段階では、複数のトークンをまとめて処理し、各層のK・Vを計算します。

```python
with torch.inference_mode():

    outputs = model(
        **inputs,
        use_cache=True
    )

    past_key_values = outputs.past_key_values

    print(
        "キャッシュの型:",
        type(past_key_values)
    )
```

この時点で、プロンプトに対応するKVキャッシュが生成されています。

### Decode

次に、新しいトークンを1つ入力して、過去のKVキャッシュを再利用します。

```python
with torch.inference_mode():

    # 最初の生成トークンを取得
    next_token = outputs.logits[:, -1, :].argmax(
        dim=-1,
        keepdim=True
    )

    # キャッシュの長さ
    past_length = inputs["input_ids"].shape[1]

    # 新しいトークンを処理
    step_outputs = model(
        input_ids=next_token,
        past_key_values=past_key_values,
        use_cache=True,
        attention_mask=torch.cat(
            [
                inputs["attention_mask"],
                torch.ones_like(next_token)
            ],
            dim=1
        ),
        cache_position=torch.tensor(
            [past_length],
            device=device
        )
    )

    print(
        "次のトークン:",
        tokenizer.decode(next_token[0])
    )

    past_key_values = step_outputs.past_key_values
```

このコードでは、最初のプロンプトを再入力せず、生成した新しいトークンだけをモデルに渡しています。

その代わりに、過去のK・Vをpast_key_valuesとして渡しています。

これが実際のLLMにおけるKVキャッシュの利用方法です。

なお、Transformersのバージョンやモデルによって、Cacheの型、cache_positionの扱い、attention_maskの仕様などが異なる場合があります。特定のモデルで実行する際には、そのモデルのドキュメントに合わせてください。

---

# 9. KVキャッシュを高速化・省メモリ化する発展技術

KVキャッシュは非常に有効ですが、会話が長くなるほどメモリ使用量が増加します。

特に、大規模なLLMを複数ユーザーに提供する場合、GPUメモリが大きな制約になります。

そこで、KVキャッシュを効率よく扱うためのさまざまな技術が開発されています。

## 9-1. MQA（Multi-Query Attention）

通常のMulti-Head Attentionでは、各AttentionヘッドがそれぞれK・Vを持ちます。

例えば、Attentionヘッドが32個ある場合、K・Vも32組になります。

MQAでは、複数のQueryヘッドでK・Vを共有します。

つまり、Qのヘッド数は維持しながら、K・Vのヘッド数を1つにします。

```text
通常のMHA

Q1 -> K1, V1
Q2 -> K2, V2
Q3 -> K3, V3
Q4 -> K4, V4


MQA

Q1 \
Q2  \
Q3   ---> K1, V1
Q4  /
```

これによって、KVキャッシュのメモリ使用量を大幅に削減できます。

## 9-2. GQA（Grouped Query Attention）

GQAは、MHAとMQAの中間的な構造です。

複数のQueryヘッドをグループに分け、グループ内でK・Vを共有します。

例えば、

```text
Q1, Q2 -> K1, V1
Q3, Q4 -> K2, V2
Q5, Q6 -> K3, V3
Q7, Q8 -> K4, V4
```

という構造です。

これによって、Attentionの表現力とKVキャッシュのメモリ効率のバランスを取ることができます。

現在の多くのLLMで採用されている重要な技術です。

## 9-3. KVキャッシュの量子化

通常のKVキャッシュはFP16やBF16などで保存されます。

しかし、キャッシュを低ビットで保存すれば、メモリ使用量を削減できます。

例えば、

| データ形式 | 1要素あたりの容量 |
|---|---:|
| FP32 | 4バイト |
| FP16 | 2バイト |
| INT8 | 1バイト |
| INT4 | 0.5バイト |

FP16からINT8に変更すると、理論上はキャッシュのデータ容量を半分にできます。

ただし、量子化によって情報が失われるため、推論結果に影響が出る可能性があります。

そのため、スケーリングや量子化誤差の補正などが重要になります。

## 9-4. PagedAttention

複数ユーザーが同時にLLMを利用する場合、それぞれのKVキャッシュを効率よく管理する必要があります。

しかし、ユーザーごとに必要なキャッシュサイズは異なります。

従来のように連続したメモリ領域を確保しようとすると、メモリの断片化や無駄な確保が発生する可能性があります。

そこで登場したのがPagedAttentionです。

PagedAttentionでは、KVキャッシュを固定サイズのブロックに分割して管理します。

OSの仮想メモリに似た考え方で、論理的なトークン位置と物理的なメモリブロックを対応付けます。

これによって、複数のリクエストに対してKVキャッシュを効率よく管理できます。

vLLMなどのLLM推論エンジンで重要な技術です。

---

# 10. KVキャッシュを理解するときによくある疑問

## Q1. KVキャッシュはAttentionの計算をすべて省略するのか？

いいえ。

過去トークンのK・Vを作成する計算を省略しますが、現在のQと過去のK・Vを使ったAttention計算は必要です。

例えば、100トークン目を生成する場合、現在のQは過去100トークン分のK・Vを参照します。

## Q2. なぜQは保存しないのか？

過去のQは、次のトークンを生成するときのAttention計算には必要ありません。

現在のトークンのQと、過去のK・Vがあれば計算できます。

そのため、K・Vだけを保存します。

## Q3. KVキャッシュはモデルの学習時にも使うのか？

一般的には、KVキャッシュは推論時の自己回帰生成を高速化するために利用されます。

学習時は複数トークンをまとめて処理するため、通常の推論時とは計算の性質が異なります。

そのため、一般的な学習処理では推論時と同じKVキャッシュを逐次更新する方式は使いません。

## Q4. KVキャッシュを使うとモデルの精度が上がるのか？

基本的には、精度を上げるための技術ではありません。

過去の計算結果を再利用することで、同じ計算を省略する高速化技術です。

ただし、量子化などを組み合わせる場合には、数値誤差によって出力が変わる可能性があります。

## Q5. 会話が長くなるとKVキャッシュも大きくなるのか？

はい。

KVキャッシュのメモリ使用量は、基本的にトークン数に比例します。

そのため、長い会話や大きなバッチサイズでは、GPUメモリの使用量が増加します。

## Q6. KVキャッシュを使えば、LLMの生成速度は常に大幅に速くなるのか？

必ずしもそうではありません。

モデルの規模、系列長、GPU性能、バッチサイズ、メモリ帯域、実装方式などによって効果が変わります。

短い文章ではキャッシュ管理のオーバーヘッドが相対的に大きくなることもあります。

---

# 11. まとめ

KVキャッシュは、LLMの自己回帰生成で発生する過去の計算を再利用するための仕組みです。

TransformerのAttentionでは、Q・K・Vという3種類のベクトルを使って、トークン同士の関連性を計算しています。

その中で、過去のトークンのK・Vは、未来のトークンが追加されても基本的には変わりません。

この性質を利用して、過去のK・Vをメモリに保存し、次のトークン生成時に再利用します。

今回の内容を整理すると、次のようになります。

| 項目 | 理解しておきたいこと |
|---|---|
| 自己回帰生成 | 1トークンずつ順番に文章を生成する |
| Attention | トークン同士の関連性を計算する |
| Q | 現在のトークンが何を探すか |
| K | 過去のトークンを検索するための情報 |
| V | 過去のトークンから取り出す情報 |
| KVキャッシュ | 過去のK・Vを保存して再利用する |
| 計算量 | Attentionの生成時の累積計算を概ね3次から2次へ削減 |
| メモリ | 系列長、層数、KVヘッド数などに比例して増加 |
| 実装 | PyTorchでK・Vを保存し、新しいトークン分を追加する |

一言でまとめると、

**KVキャッシュとは、LLMが文章を生成するときに、過去のトークンについて計算したKeyとValueを保存し、次のトークンの生成時に再利用することで、推論を効率化する技術です。**

LLMの高速化を考えるうえでは、KVキャッシュの理解は欠かせません。

さらに、GQAやMQA、KVキャッシュ量子化、PagedAttentionなどを学ぶことで、GPUメモリを効率的に利用する大規模LLM推論システムの設計にもつながります。

---

# さらに理解を深めるための学習順序

KVキャッシュを本当に理解するためには、次の順番で学習すると効果的です。

1. Transformerの基本構造
2. Self-Attentionの数学的な仕組み
3. Multi-Head Attention
4. Causal Mask
5. RoPEによる位置情報の付与
6. KVキャッシュの実装
7. GQAとMQA
8. FlashAttention
9. PagedAttention
10. vLLMなどを利用したLLM推論の高速化

特に、**RoPEとKVキャッシュの関係**は重要です。

RoPEは位置情報をQueryとKeyに反映する仕組みであり、実際のLLMでは位置情報を考慮したKをキャッシュします。

この仕組みを理解すると、単純なKVキャッシュの実装から、実際のLLM内部で動作するKVキャッシュの実装へと理解を進めることができます。