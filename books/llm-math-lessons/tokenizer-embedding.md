# トークナイザと埋め込み ― 離散記号をベクトルにする（拡張版）

> LLMを支える数学入門 第3章（拡張版）
> 前提知識：第2章「ベクトルと行列」の内容

---

## 1. なぜトークナイゼーションが必要か

自然言語は**離散的な記号の列**です。「猫」「犬」「走る」といった語や文字は、コンピュータにとっては単なる文字列（string）に過ぎません。しかし、第2章で見たように、LLM の計算の土台は**連続的なベクトル空間** $\mathbb{R}^d$ です。

この**離散空間**から**連続空間**への橋渡しが、トークナイゼーションと埋め込みの役割です。

```
文章（文字列） → トークナイザ → ID列（離散） → 埋め込み → ベクトル列（連続）
```

この変換を理解するためには、以下の3つのレイヤーを区別する必要があります。

| レイヤー | 表現 | 例 | 性質 |
|---|---|---|---|
| 文字列層 | "LLMは楽しい" | 人間が読む形 | 離散、可変長 |
| ID層 | [15496, 38, 210, 20805, 6611] | 整数の列 | 離散、語彙サイズ $|V|$ に制限 |
| ベクトル層 | $\mathbf{h}_1, \mathbf{h}_2, \ldots \in \mathbb{R}^d$ | 実ベクトルの列 | 連続、幾何学的構造あり |

> **核心ポイント**
> トークナイザは**離散空間内の写像**（文字列 → ID）、埋め込みは**離散空間から連続空間への写像**（ID → ベクトル）です。両者を混同しないことが重要です。

---

## 2. トークナイゼーションの数学的基盤

### 2.1 問題設定：語彙と分割

語彙（vocabulary）$V$ を有限集合とします。$|V| = N$ とおきます。トークナイゼーションとは、入力文字列 $s \in \Sigma^*$（$\Sigma$ は文字集合）に対して、語彙要素の列 $(t_1, t_2, \ldots, t_L) \in V^L$ を対応させる写像

$$
\text{Tokenize}: \Sigma^* \to V^*
$$

を構成することです。ただし、$V^* = \bigcup_{L=0}^{\infty} V^L$ です。

この写像が満たすべき基本的な条件は、**復元可能性**です。

$$
\text{Detokenize}(\text{Tokenize}(s)) = s
$$

つまり、トークン列から元の文字列を完全に復元できる必要があります（損失のない符号化）。

### 2.2 BPE（Byte Pair Encoding）の詳細なアルゴリズム

BPE はデータ圧縮アルゴリズムを自然言語処理に応用したものです。以下に厳密な手順を示します。

**【準備】** 訓練コーパス $C = \{s_1, s_2, \ldots, s_M\}$ を文字単位に分割します。各文字を初期トークンとします。

**【ステップ1】** コーパス内のすべての隣接トークンペア $(t_i, t_{i+1})$ の出現頻度をカウントします。

$$
\text{count}(a, b) = \sum_{s \in C} \sum_{i=1}^{|s|-1} \mathbf{1}[t_i = a, t_{i+1} = b]
$$

**【ステップ2】** 最も頻度の高いペア $(a^*, b^*) = \arg\max_{(a,b)} \text{count}(a, b)$ を新しいトークン $ab^*$ に統合します。

**【ステップ3】** 語彙サイズが目標値 $N$ に達するまで、ステップ1〜2を繰り返します。

**【結果】** 語彙 $V = \{\text{初期文字}\} \cup \{\text{統合されたすべてのペア}\}$ が得られます。

### 2.3 BPE の情報理論的解釈

BPE は暗に**コーパスのエントロピー**を最小化する方向で語彙を構築しています。トークン $t$ の出現確率を $p(t)$ とすると、コーパスの平均符号長は

$$
H = -\sum_{t \in V} p(t) \log_2 p(t)
$$

で近似されます（シャノン・エントロピー）。BPE は高頻度のペアを統合することで、頻出パターンに短い符号を割り当てる効果があり、$H$ を減少させる方向に働きます。

> **直感的理解**
> BPE は「よく使われる文字の組み合わせに短いIDを割り当てる」ことで、コーパス全体の表現効率を高めます。これはモールス信号が「e」や「t」に短い符号を割り当てるのと同じ原理です。

### 2.4 トークン化の具体例と問題点

**具体例：英語のトークン化**

```
Input:  "unhappiness"
Character: ["u", "n", "h", "a", "p", "p", "i", "n", "e", "s", "s"]
BPE後:   ["un", "happiness"] または ["unhappiness"]（語彙に含まれる場合）
```

**具体例：日本語のトークン化**

```
Input:  "自然言語処理は面白い"
文字単位: ["自", "然", "言", "語", "処", "理", "は", "面", "白", "い"]
BPE後:   ["自然", "言語", "処理", "は", "面白", "い"]（語彙に含まれる場合）
```

**問題1：部分語問題（Subword Problem）**

```
"tokenizer" -> ["token", "izer"]（GPT-2の場合）
"tokenization" -> ["token", "ization"]
```

同じ語根 "token" が共通して現れますが、"izer" と "ization" の関係性はトークン化の時点で失われます。これは語彙の構造的情報の損失です。

**問題2：語彙外（OOV）と未知語**

語彙に含まれない文字列は、既存トークンの組み合わせで表現されます。

```
"ChatGPT" -> ["Chat", "G", "PT"]（語彙依存）
```

**問題3：先頭空白の扱い**

多くのトークナイザは「単語の先頭」に空白を付加した形を別トークンとして扱います。

```
" book" != "book"
```

これにより、文頭の語と文中の語を区別できますが、トークン数が増加します。

### 2.5 トークン化の長さのばらつき

同じ意味を持つ文章でも、言語によってトークン数が大きく異なります。

| 言語 | 文例 | 概算トークン数（GPT系） |
|---|---|---|
| 英語 | "The cat sat on the mat." | 7 |
| 日本語 | "猫がマットの上に座った。" | 12〜15 |
| 中国語 | "猫坐在垫子上。" | 8〜10 |

日本語は1文字が1トークン以上になることが多く、同じ情報量でトークン数が増えます。これはAttentionの計算量 $O(n^2)$ に直接影響します。

---

## 3. one-hot 表現の数学的構造

### 3.1 標準直交基底としての one-hot ベクトル

語彙サイズを $N = |V|$ とします。ID $i \in \{1, 2, \ldots, N\}$ に対する one-hot ベクトルは、

$$
\mathbf{e}_i = (0, \ldots, 0, \underbrace{1}_{i\text{番目}}, 0, \ldots, 0) \in \mathbb{R}^N
$$

で定義されます。集合 $\{\mathbf{e}_1, \mathbf{e}_2, \ldots, \mathbf{e}_N\}$ は $\mathbb{R}^N$ の**標準直交基底（standard orthonormal basis）**を形成します。

### 3.2 one-hot ベクトルの内積構造

標準内積のもとで、one-hot ベクトル同士の内積は

$$
\langle \mathbf{e}_i, \mathbf{e}_j \rangle = \delta_{ij} =
\begin{cases}
1 & (i = j) \\
0 & (i \neq j)
\end{cases}
$$

となります。ここで $\delta_{ij}$ は**クロネッカーのデルタ**です。

これは「異なるトークンは完全に直交し、同じトークンだけが重なる」ことを意味します。しかし、この構造には深刻な問題があります。

> **one-hot 表現の限界**
> 1. **次元の呪い**: $N = 50{,}257$（GPT-2）なら、1トークンが 50,257 次元のまばらなベクトル
> 2. **意味情報の欠如**: $\langle \mathbf{e}_{\text{猫}}, \mathbf{e}_{\text{犬}} \rangle = 0$ だが、「猫」と「犬」は意味的に近いはず
> 3. **距離の均一性**: 任意の異なるトークン間のユークリッド距離は $\| \mathbf{e}_i - \mathbf{e}_j \| = \sqrt{2}$ で一定

つまり、one-hot 表現は「どのトークンか」を識別するには十分ですが、「どのような意味か」を表現するには全く不十分です。

### 3.3 one-hot から埋め込みへの写像

第2章で学んだ線形写像の視点から見ると、埋め込みは one-hot 空間 $\mathbb{R}^N$ から低次元空間 $\mathbb{R}^d$ への**線形写像**です。

$$
\phi: \mathbb{R}^N \to \mathbb{R}^d, \quad \phi(\mathbf{e}_i) = E^\top \mathbf{e}_i
$$

ここで $E \in \mathbb{R}^{N \times d}$ は**埋め込み行列（embedding matrix）**です。

one-hot ベクトル $\mathbf{e}_i$ に $E^\top$ を掛けると、$E^\top$ の第 $i$ 列、すなわち $E$ の第 $i$ 行が取り出されます。

$$
E^\top \mathbf{e}_i = E_{i,:} = \begin{bmatrix} e_{i1} & e_{i2} & \cdots & e_{id} \end{bmatrix}^\top
$$

**証明:**

$E^\top \in \mathbb{R}^{d \times N}$ の第 $j$ 行第 $i$ 列要素は $(E^\top)_{ji} = E_{ij}$ です。$\mathbf{e}_i$ の第 $k$ 成分は $\delta_{ik}$ なので、

$$
(E^\top \mathbf{e}_i)_j = \sum_{k=1}^{N} (E^\top)_{jk} (\mathbf{e}_i)_k = \sum_{k=1}^{N} E_{kj} \delta_{ik} = E_{ij}
$$

したがって $E^\top \mathbf{e}_i = E_{i,:}$ です。$\square$

この性質により、実装では「行列積を計算する」のではなく「インデックスで行を取り出す（`E[i]`）」だけで済み、計算量は $O(d)$ です。

---

## 4. 埋め込み行列の数学的構造

### 4.1 埋め込み行列の定義とパラメータ数

埋め込み行列 $E \in \mathbb{R}^{N \times d}$ は、各トークン $i$ に対して $d$ 次元の実ベクトルを割り当てる行列です。

$$
E = \begin{bmatrix}
\leftarrow & \mathbf{h}_1^\top & \rightarrow \\
\leftarrow & \mathbf{h}_2^\top & \rightarrow \\
& \vdots & \\
\leftarrow & \mathbf{h}_N^\top & \rightarrow
\end{bmatrix}
$$

ここで $\mathbf{h}_i = E_{i,:}^\top \in \mathbb{R}^d$ はトークン $i$ の埋め込みベクトルです。

**パラメータ数の規模:**

| モデル | $|V|$ | $d$ | 埋め込みパラメータ数 |
|---|---|---|---|
| GPT-2 small | 50,257 | 768 | $50{,}257 \times 768 \approx 3{,}860$ 万 |
| BERT-base | 30,522 | 768 | $30{,}522 \times 768 \approx 2{,}340$ 万 |
| LLaMA-7B | 32,000 | 4,096 | $32{,}000 \times 4{,}096 \approx 1{,}310$ 万 |

GPT-2 small（総パラメータ約 1.24 億）の場合、埋め込みだけで約 31% を占めます。

### 4.2 埋め込み空間の幾何学的性質

埋め込み行列 $E$ の行ベクトル $\{\mathbf{h}_1, \mathbf{h}_2, \ldots, \mathbf{h}_N\}$ は $\mathbb{R}^d$ 上の $N$ 個の点を形成します。$N \gg d$ なので（例：$50{,}257 \gg 768$）、これらの点は $d$ 次元空間内に「密に」分布します。

**平均ベクトルと中心化:**

埋め込みの平均ベクトルを

$$
\bar{\mathbf{h}} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{h}_i \in \mathbb{R}^d
$$

とします。中心化された埋め込みは $\tilde{\mathbf{h}}_i = \mathbf{h}_i - \bar{\mathbf{h}}$ です。

**共分散行列:**

中心化された埋め込みの共分散行列は

$$
\Sigma = \frac{1}{N} \sum_{i=1}^{N} \tilde{\mathbf{h}}_i \tilde{\mathbf{h}}_i^\top = \frac{1}{N} \tilde{H}^\top \tilde{H} \in \mathbb{R}^{d \times d}
$$

ここで $\tilde{H} \in \mathbb{R}^{N \times d}$ は中心化された埋め込み行列です。

共分散行列 $\Sigma$ は、埋め込み空間内の「情報がどの方向に広がっているか」を表します。$\Sigma$ の固有値分解

$$
\Sigma = U \Lambda U^\top
$$

を行うと、大きな固有値に対応する固有ベクトルが「埋め込み空間の主成分方向」となります。これが**主成分分析（PCA）**です。

> **直感的理解**
> 学習された埋め込み空間では、意味的に近いトークン（「猫」と「犬」、「走る」と「歩く」）が近くに配置されます。共分散行列の主成分は、「品詞」「感情極性」「抽象度」などの意味的な次元に対応することが経験的に知られています。

### 4.3 埋め込みのノルムと頻度の関係

興味深い現象として、**頻出トークンは埋め込みノルムが大きくなる**傾向があります。これは学習過程で頻出トークンが勾配更新を多く受けるためです。

$$
\| \mathbf{h}_{\text{the}} \| \gg \| \mathbf{h}_{\text{aardvark}} \|
$$

この非一様性は、正規化（第11章）の重要性を後押しします。

---

## 5. 出力層と weight tying の数学

### 5.1 出力層の役割

Transformer の最終層から出力される隠れ状態を $\mathbf{u} \in \mathbb{R}^d$ とします。次のトークンの確率分布を得るには、各語彙要素の「スコア」（logit）を計算する必要があります。

$$
z_j = \langle \mathbf{w}_j, \mathbf{u} \rangle + b_j = \mathbf{w}_j^\top \mathbf{u} + b_j, \quad j = 1, \ldots, N
$$

これを行列形で書くと、

$$
\mathbf{z} = W_{out} \mathbf{u} + \mathbf{b}_{out} \in \mathbb{R}^N
$$

ここで $W_{out} \in \mathbb{R}^{N \times d}$ は出力重み行列です。

### 5.2 Weight Tying の数学的正当性

**Weight Tying** では、出力重み行列を入力の埋め込み行列と同一にします。

$$
W_{out} = E
$$

すなわち、

$$
\mathbf{z} = E \mathbf{u} = \begin{bmatrix}
\mathbf{h}_1^\top \mathbf{u} \\
\mathbf{h}_2^\top \mathbf{u} \\
\vdots \\
\mathbf{h}_N^\top \mathbf{u}
\end{bmatrix}
$$

各トークン $j$ の logit は、隠れ状態 $\mathbf{u}$ とそのトークンの埋め込み $\mathbf{h}_j$ の**内積**になります。

$$
z_j = \langle \mathbf{h}_j, \mathbf{u} \rangle
$$

**なぜこれが合理的か？**

直感的には、隠れ状態 $\mathbf{u}$ は「次に来るべきトークンの意味的な予測」を表すベクトルです。その予測ベクトルと、各語彙トークンの埋め込みベクトルの**内積が大きい**ほど、そのトークンが次に来る確率が高いと解釈できます。

**数学的な正当性:**

仮に隠れ状態 $\mathbf{u}$ が「理想的な次トークンの埋め込み」に一致すれば、

$$
\langle \mathbf{h}_j, \mathbf{u} \rangle = \langle \mathbf{h}_j, \mathbf{h}_{target} \rangle
$$

となり、意味的に近いトークンほど高いスコアを得ます。これは「同じ空間で意味と予測を比較する」整合性を保証します。

**パラメータ削減効果:**

Weight tying を使わない場合、追加のパラメータ数は

$$
N \times d = 50{,}257 \times 768 \approx 3{,}860\text{万}
$$

GPT-2 small の総パラメータが約 1.24 億なので、これは約 31% の削減に相当します。

### 5.3 バイアス項の扱い

Weight tying では出力バイアス $\mathbf{b}_{out} \in \mathbb{R}^N$ は通常保持されます。これは各トークンの**先験的な出現頻度**を調整する役割を持ちます。

$$
z_j = \langle \mathbf{h}_j, \mathbf{u} \rangle + b_j
$$

頻出トークン（"the", "a" など）は $b_j$ が大きくなる傾向があり、これが文法的に自然な文を生成する上で重要です。

---

## 6. 系列の埋め込み：行列からテンソルへ

### 6.1 1トークンの埋め込み

トークン ID $i$ の埋め込みは、

$$
\mathbf{h}_i = E_{i,:}^\top \in \mathbb{R}^d
$$

です。

### 6.2 トークン列の埋め込み

長さ $L$ のトークン列 $(i_1, i_2, \ldots, i_L)$ の埋め込みは、$L$ 個のベクトルを並べた行列 $H \in \mathbb{R}^{L \times d}$ として表されます。

$$
H = \begin{bmatrix}
\mathbf{h}_{i_1}^\top \\
\mathbf{h}_{i_2}^\top \\
\vdots \\
\mathbf{h}_{i_L}^\top
\end{bmatrix}
$$

### 6.3 バッチ処理

バッチサイズ $B$ の場合、入力は $(B, L)$ 形状のID行列となり、埋め込み出力は3次元テンソル $H \in \mathbb{R}^{B \times L \times d}$ です。

$$
H_{b, \ell, :} = E_{i_{b\ell}, :}^\top \in \mathbb{R}^d
$$

実装では、この操作を「インデックス参照（lookup）」として $O(B \cdot L \cdot d)$ で実行できます。行列積は行われません。

---

## 7. コードによる検証

### 7.1 one-hot と埋め込みの対応

```python
import numpy as np

# 語彙サイズ N=4, 埋め込み次元 d=2
N, d = 4, 2
E = np.array([
    [0.1,  0.2],   # ID 0: "hello"
    [0.3, -0.1],   # ID 1: "world"
    [0.5,  0.7],   # ID 2: "猫"
    [-0.2, 0.4]    # ID 3: "犬"
])  # shape: (4, 2)

# ID 2 の one-hot ベクトル
e2 = np.array([0, 0, 1, 0])  # shape: (4,)

# one-hot を掛ける = E の第2行を取り出す
h = e2 @ E
assert h.shape == (2,)
assert np.allclose(h, E[2])   # [0.5, 0.7]
print(f"ID 2 の埋め込み: {h}")  # [0.5 0.7]

# 全 one-hot ベクトルの直交性を確認
for i in range(N):
    for j in range(i+1, N):
        ei = np.eye(N)[i]
        ej = np.eye(N)[j]
        dot = np.dot(ei, ej)
        assert dot == 0, f"e_{i} と e_{j} が直交しない"
print("すべての one-hot ベクトルは互いに直交: OK")
```

### 7.2 Weight Tying の検証

```python
# 隠れ状態（例：Transformer の最終出力）
u = np.array([0.5, 0.7])  # shape: (2,)

# Weight tying: 出力 logits = E @ u
logits = E @ u  # shape: (4,)
assert logits.shape == (N,)
print(f"各トークンの logit: {logits}")
# logits[j] = <h_j, u> = E[j] と u の内積

# 手計算で確認
for j in range(N):
    expected = np.dot(E[j], u)
    assert np.isclose(logits[j], expected)
print("Weight tying の内積計算: OK")
```

### 7.3 バッチ埋め込み

```python
import torch
import torch.nn.functional as F

# バッチサイズ B=2, 系列長 L=3
B, L = 2, 3
ids = torch.tensor([
    [2, 0, 3],   # 文1: "猫 hello 犬"
    [1, 2, 0]    # 文2: "world 猫 hello"
])  # shape: (2, 3)

E_torch = torch.tensor(E, dtype=torch.float32)  # (4, 2)

# embedding lookup
emb = F.embedding(ids, E_torch)  # shape: (2, 3, 2)
assert emb.shape == (B, L, d)

# 各位置の埋め込みが正しい行を参照しているか確認
assert torch.allclose(emb[0, 0], E_torch[2])  # 文1, 位置0 = ID 2
assert torch.allclose(emb[1, 2], E_torch[0])  # 文2, 位置2 = ID 0
print("バッチ埋め込みの shape と値: OK")
print(f"emb shape: {emb.shape}")
print(emb)
```

### 7.4 共分散行列と PCA

```python
# 埋め込みの共分散行列を計算
H_centered = E - E.mean(axis=0)  # 中心化
cov = (H_centered.T @ H_centered) / N  # (2, 2)
print(f"共分散行列:\n{cov}")

# 固有値分解（PCA）
eigvals, eigvecs = np.linalg.eigh(cov)
print(f"固有値（主成分の分散）: {eigvals}")
print(f"固有ベクトル（主成分方向）:\n{eigvecs}")

# 累積寄与率
cumsum = np.cumsum(eigvals[::-1]) / np.sum(eigvals)
print(f"累積寄与率: {cumsum}")
```

---

## 8. まとめ

本章では、離散記号から連続ベクトルへの変換を数学的に構築しました。

| 概念 | 数学的内容 | LLMでの役割 |
|---|---|---|
| トークナイゼーション | $\text{Tokenize}: \Sigma^* \to V^*$ | 文字列を離散ID列に変換 |
| BPE アルゴリズム | 頻出ペアの貪欲統合 | 効率的な語彙構築 |
| one-hot 表現 | 標準直交基底 $\mathbf{e}_i \in \mathbb{R}^N$ | 離散トークンの形式表現 |
| 埋め込み写像 | $\phi(\mathbf{e}_i) = E^\top \mathbf{e}_i = E_{i,:}$ | 離散 → 連続空間への線形写像 |
| 埋め込み行列 | $E \in \mathbb{R}^{N \times d}$ | 語彙全体の連続表現 |
| 共分散行列 | $\Sigma = \frac{1}{N} \tilde{H}^\top \tilde{H}$ | 埋め込み空間の幾何学的構造 |
| Weight Tying | $W_{out} = E$ | 入力・出力の表現空間の統合 |
| バッチ埋め込み | $H \in \mathbb{R}^{B \times L \times d}$ | 効率的な系列処理 |

次章では、この埋め込みベクトル同士の「近さ」を測る**内積とコサイン類似度**を詳しく見ていきます。埋め込み空間の幾何学的構造が、意味的類似性の定量化にどう使われるかを学びます。

---

## 演習問題

以下の問題を**手計算 → コード検証**の順で解いてください。

### 問1（手計算）：one-hot と埋め込み

語彙サイズ $N = 3$、埋め込み次元 $d = 2$ の埋め込み行列を

$$
E = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}
$$

とする。ID 0, 1, 2 の one-hot ベクトルをそれぞれ $\mathbf{e}_0, \mathbf{e}_1, \mathbf{e}_2$ とするとき、$E^\top \mathbf{e}_0$、$E^\top \mathbf{e}_1$、$E^\top \mathbf{e}_2$ を求めよ。また、$\langle \mathbf{e}_0, \mathbf{e}_1 \rangle$ と $\langle E_{0,:}, E_{1,:} \rangle$ を比較し、one-hot 空間と埋め込み空間での「近さ」の違いを論じよ。

### 問2（手計算）：Weight Tying の logits

問1の埋め込み行列を用いて、隠れ状態 $\mathbf{u} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$ のときの出力 logits $\mathbf{z} = E\mathbf{u}$ を計算せよ。また、ソフトマックス（第5章）

$$
p_j = \frac{\exp(z_j)}{\sum_{k} \exp(z_k)}
$$

を適用したときの確率分布を求めよ（$\exp(0) = 1$、$\exp(1) = e$、$\exp(2) = e^2$、$\exp(3) = e^3$ を用いて記号のまま表現してよい）。

### 問3（理論）：one-hot の直交性と意味情報

one-hot 表現では「猫」と「犬」の内積が 0 になることを示せ。一方、埋め込み行列 $E$ の行ベクトルが $\| E_{2,:} - E_{3,:} \| < \| E_{2,:} - E_{0,:} \|$ を満たすとき、「猫」（ID 2）が「犬」（ID 3）より「hello」（ID 0）に意味的に近いことを説明せよ。

### 問4（shape計算）：バッチ埋め込みのメモリ

$N = 50{,}257$、$d = 768$、バッチサイズ $B = 16$、系列長 $L = 512$ のとき、

1. 埋め込み行列 $E$ の float32 でのメモリ量（MB）
2. バッチ入力 IDs $(B, L)$ のメモリ量（MB）
3. 埋め込み出力 $(B, L, d)$ のメモリ量（MB）
4. Weight tying した出力 logits $(B, L, N)$ のメモリ量（MB）

をそれぞれ計算せよ。

### 問5（コード）：BPE の簡易実装

以下のコーパスに対して、BPE を2ステップ実行せよ。各ステップで最頻出ペアを特定し、語彙を更新せよ。

```
コーパス: ["hug", "pug", "pun", "bun", "hugs"]
```

初期状態は文字単位とする（"hug" → ["h", "u", "g"] など）。

### 問6（コード）：埋め込み空間の幾何学的解析

以下の埋め込み行列を用いて、

```python
E = np.array([
    [1.0,  0.0],   # ID 0: "king"
    [0.9,  0.1],   # ID 1: "queen"
    [0.1,  0.9],   # ID 2: "man"
    [0.0,  1.0],   # ID 3: "woman"
    [-0.5, 0.5],   # ID 4: "apple"
])
```

1. すべてのペア間のユークリッド距離を計算せよ
2. 「king」と最も近いトークンを特定せよ
3. 共分散行列を求め、固有値分解により主成分方向を求めよ
4. 各トークンを主成分1と主成分2の座標系に投影し、埋め込み空間の構造を可視化せよ（matplotlib 使用）

### 問7（応用）：トークン化の計算量

系列長 $L$ の文章をトークン化した結果、トークン数が $n$ になったとする。Self-Attention の計算量が $O(n^2 \cdot d)$ であることを考慮し、$L = 100$ の英語文と日本語文で、トークン数がそれぞれ $n_{en} = 20$、$n_{ja} = 35$ だった場合の、Attention 計算量の比を求めよ。

---

<details>
<summary>解答を表示</summary>

### 問1

$$
E^\top \mathbf{e}_0 = E_{0,:} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad
E^\top \mathbf{e}_1 = E_{1,:} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \quad
E^\top \mathbf{e}_2 = E_{2,:} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
$$

one-hot 空間では $\langle \mathbf{e}_0, \mathbf{e}_1 \rangle = 0$（直交）。埋め込み空間では $\langle E_{0,:}, E_{1,:} \rangle = 1 \cdot 0 + 0 \cdot 1 = 0$。この例では偶然一致するが、一般には埋め込み空間では $\langle E_{i,:}, E_{j,:} \rangle \neq 0$ になりうる。これが意味的類似度の表現に不可欠。

```python
import numpy as np
E = np.array([[1, 0], [0, 1], [1, 1]])
for i in range(3):
    ei = np.eye(3)[i]
    assert np.allclose(ei @ E, E[i])
print("one-hot による行取り出し: OK")
```

### 問2

$$
\mathbf{z} = E\mathbf{u} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}
$$

ソフトマックス:

$$
p_0 = \frac{e^1}{e^1 + e^2 + e^3}, \quad
p_1 = \frac{e^2}{e^1 + e^2 + e^3}, \quad
p_2 = \frac{e^3}{e^1 + e^2 + e^3}
$$

分母 $= e + e^2 + e^3 = e(1 + e + e^2)$。数値的には $p_0 \approx 0.090, p_1 \approx 0.245, p_2 \approx 0.665$。

```python
import numpy as np
E = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
u = np.array([1.0, 2.0])
z = E @ u
exp_z = np.exp(z)
p = exp_z / exp_z.sum()
print(f"logits: {z}")      # [1. 2. 3.]
print(f"確率: {p}")         # [0.090 0.245 0.665]
```

### 問3

$\mathbf{e}_2 = (0, 0, 1)$、$\mathbf{e}_3 = (0, 0, 0, 1)$（$N \geq 4$ の場合）なので、$\langle \mathbf{e}_2, \mathbf{e}_3 \rangle = 0$。埋め込み空間では、

$$
\| E_{2,:} - E_{3,:} \| < \| E_{2,:} - E_{0,:} \|
$$

が成り立つとき、ID 2 と ID 3 の埋め込みベクトルが近いことを意味する。ユークリッド距離は内積空間の幾何学的構造を反映するため、one-hot では測れなかった「意味的な近さ」が埋め込み空間では定量化できる。

### 問4

1. $E$: $50{,}257 \times 768 \times 4 = 154{,}390{,}464$ bytes $\approx$ **147.3 MB**
2. IDs: $16 \times 512 \times 4 = 32{,}768$ bytes $\approx$ **0.03 MB**（int64 なら 0.06 MB）
3. 埋め込み出力: $16 \times 512 \times 768 \times 4 = 25{,}165{,}824$ bytes $\approx$ **24.0 MB**
4. logits: $16 \times 512 \times 50{,}257 \times 4 = 1{,}578{,}031{,}488$ bytes $\approx$ **1504.5 MB**（約 1.47 GB）

> logits のメモリが圧倒的に大きいことに注意。これが推論時のボトルネックの一つ。

### 問5

**初期状態:**
- "hug" -> ["h", "u", "g"]
- "pug" -> ["p", "u", "g"]
- "pun" -> ["p", "u", "n"]
- "bun" -> ["b", "u", "n"]
- "hugs" -> ["h", "u", "g", "s"]

**ステップ1:** ペア頻度をカウント
- ("u", "g"): "hug", "pug" -> 2回
- ("g", "s"): "hugs" -> 1回
- その他多数 -> 1回以下

最頻出は ("u", "g") -> 新トークン "ug" を追加。

**更新後:**
- "hug" -> ["h", "ug"]
- "pug" -> ["p", "ug"]
- "pun" -> ["p", "u", "n"]
- "bun" -> ["b", "u", "n"]
- "hugs" -> ["h", "ug", "s"]

**ステップ2:** 再カウント
- ("p", "u"): "pun" -> 1回
- ("u", "n"): "pun", "bun" -> 2回

最頻出は ("u", "n") -> 新トークン "un" を追加。

**最終語彙:** {h, u, g, p, n, b, s, ug, un}

```python
from collections import Counter

def get_pairs(words):
    pairs = Counter()
    for word in words:
        for i in range(len(word) - 1):
            pairs[(word[i], word[i+1])] += 1
    return pairs

def merge_pair(pair, words):
    new_token = "".join(pair)
    new_words = []
    for word in words:
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                new_word.append(new_token)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_words.append(new_word)
    return new_words

words = [list("hug"), list("pug"), list("pun"), list("bun"), list("hugs")]
vocab = set(ch for word in words for ch in word)

for step in range(2):
    pairs = get_pairs(words)
    best = pairs.most_common(1)[0][0]
    print(f"ステップ{step+1}: 最頻出ペア = {best}, 頻度 = {pairs[best]}")
    words = merge_pair(best, words)
    vocab.add("".join(best))
    print(f"  更新後の分割: {words}")

print(f"最終語彙: {vocab}")
```

### 問6

```python
import numpy as np
import matplotlib.pyplot as plt

E = np.array([
    [1.0,  0.0],   # king
    [0.9,  0.1],   # queen
    [0.1,  0.9],   # man
    [0.0,  1.0],   # woman
    [-0.5, 0.5],   # apple
])
labels = ["king", "queen", "man", "woman", "apple"]
N = len(E)

# 1. すべてのペア間のユークリッド距離
from itertools import combinations
distances = {}
for i, j in combinations(range(N), 2):
    dist = np.linalg.norm(E[i] - E[j])
    distances[(labels[i], labels[j])] = dist
    print(f"d({labels[i]}, {labels[j]}) = {dist:.4f}")

# 2. king と最も近いトークン
king_dists = [(labels[j], np.linalg.norm(E[0] - E[j])) for j in range(1, N)]
king_dists.sort(key=lambda x: x[1])
print(f"\nking と最も近いトークン: {king_dists[0][0]} (距離={king_dists[0][1]:.4f})")

# 3. 共分散行列と固有値分解
H_centered = E - E.mean(axis=0)
cov = (H_centered.T @ H_centered) / N
eigvals, eigvecs = np.linalg.eigh(cov)
print(f"\n共分散行列:\n{cov}")
print(f"固有値: {eigvals}")
print(f"固有ベクトル:\n{eigvecs}")

# 4. PCA 投影と可視化
proj = H_centered @ eigvecs  # 主成分座標系に投影
plt.figure(figsize=(8, 6))
for i, label in enumerate(labels):
    plt.scatter(proj[i, 1], proj[i, 0], s=200)  # PC2をx軸、PC1をy軸
    plt.annotate(label, (proj[i, 1], proj[i, 0]), fontsize=12, ha="center", va="bottom")
plt.axhline(0, color="gray", linewidth=0.5)
plt.axvline(0, color="gray", linewidth=0.5)
plt.xlabel("PC2")
plt.ylabel("PC1")
plt.title("埋め込み空間の PCA 可視化")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("embedding_pca.png", dpi=150)
plt.show()
```

**結果の解釈:**
- king と queen の距離は約 0.141（最も近いペアの一つ）
- king と apple の距離は約 1.581（最も遠い）
- 主成分1は「王族 vs 一般人」の方向、主成分2は「男性 vs 女性」の方向を近似

### 問7

Attention 計算量は $O(n^2 \cdot d)$ なので、

$$
\frac{\text{Cost}_{ja}}{\text{Cost}_{en}} = \frac{n_{ja}^2}{n_{en}^2} = \frac{35^2}{20^2} = \frac{1225}{400} = 3.0625
$$

日本語の Attention 計算は英語の約 **3.06 倍**の計算量が必要。トークン化の違いがモデルの計算効率に直接的に影響する。

</details>
