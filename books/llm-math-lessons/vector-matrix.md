---
title: "ベクトルと行列 ― 埋め込みと線形変換の土台"
---

## 1. なぜベクトルが必要なのか

コンピュータは「猫」や「犬」という言葉をそのまま計算できません。文字列は記号の列に過ぎず、足し算や比較の数学的構造を持っていません。そこで LLM は、トークン（単語や部分文字列）を**数の並び**で表します。この数の並びが**ベクトル**です。

### 具体例：4次元の埋め込みベクトル

「猫」というトークンを4次元の実ベクトルで表現すると、次のようになります。

$$
\mathbf{x}_{\text{猫}} = \begin{bmatrix} 0.12 \\ -0.53 \\ 0.88 \\ 0.04 \end{bmatrix} \in \mathbb{R}^4
$$

各成分は「生物らしさ」「小ささ」「愛らしさ」「四足歩行性」などの概念的な意味軸を数値化したものと解釈できます。実際のモデルでは、こうした意味は学習によって自動的に獲得されます。

ベクトル空間に配置することで、以下の操作が数学的に可能になります。

- **距離の測定**：2つのベクトルの「近さ」を計算し、意味的な類似度を定量化
- **線形変換**：行列を使ってベクトルを別の空間へ写像し、特徴を抽出
- **加重和**：複数のベクトルを重み付けで合成し、文脈表現を構築

> **核心ポイント**
> LLM におけるベクトルは「意味を幾何学的な点として表現する」ものです。これにより、言語処理が**解析幾何学**と**線形代数学**の問題に帰着されます。

---

## 2. ベクトル空間の厳密な定義

「数の並び」としての直感を、数学的に厳密な構造へと昇華させます。ベクトル空間とは、加法とスカラー倍という2つの演算が定義され、以下の8つの公理を満たす集合のことです。

### 2.1 実ベクトル空間 $\mathbb{R}^d$ の公理

$\mathbb{R}^d$ 上で、任意のベクトル $\mathbf{x}, \mathbf{y}, \mathbf{z} \in \mathbb{R}^d$ とスカラー $a, b \in \mathbb{R}$ に対して、以下が成り立ちます。

**(V1) 加法の結合律**：$(\mathbf{x} + \mathbf{y}) + \mathbf{z} = \mathbf{x} + (\mathbf{y} + \mathbf{z})$

**(V2) 加法の交換律**：$\mathbf{x} + \mathbf{y} = \mathbf{y} + \mathbf{x}$

**(V3) 零ベクトルの存在**：$\mathbf{0} = (0, 0, \ldots, 0)$ が存在し、$\mathbf{x} + \mathbf{0} = \mathbf{x}$

**(V4) 逆ベクトルの存在**：$-\mathbf{x} = (-x_1, -x_2, \ldots, -x_d)$ が存在し、$\mathbf{x} + (-\mathbf{x}) = \mathbf{0}$

**(V5) スカラー倍の結合律**：$a(b\mathbf{x}) = (ab)\mathbf{x}$

**(V6) スカラー倍の単位元**：$1 \cdot \mathbf{x} = \mathbf{x}$

**(V7) 分配律（スカラー和）**：$(a + b)\mathbf{x} = a\mathbf{x} + b\mathbf{x}$

**(V8) 分配律（ベクトル和）**：$a(\mathbf{x} + \mathbf{y}) = a\mathbf{x} + a\mathbf{y}$

これらの公理は自明に見えますが、機械学習で「任意の次元 $d$ で同じ性質が保証される」ことを論理的に支えています。たとえば、$d = 768$ のBERT埋め込みも、$d = 4096$ のLLMの隠れ層も、同じベクトル空間の構造を持ちます。

### 2.2 標準内積とノルム

ベクトル空間に「長さ」と「角度」の概念を導入するのが**内積**です。$\mathbb{R}^d$ 上の標準内積は次のように定義されます。

$$
\langle \mathbf{x}, \mathbf{y} \rangle = \mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{d} x_i y_i = x_1 y_1 + x_2 y_2 + \cdots + x_d y_d
$$

内積から**ユークリッドノルム（L2ノルム）**が導出されます。

$$
\| \mathbf{x} \| = \sqrt{\langle \mathbf{x}, \mathbf{x} \rangle} = \sqrt{x_1^2 + x_2^2 + \cdots + x_d^2}
$$

**具体例：ノルムの計算**

$\mathbf{x} = \begin{bmatrix} 3 \\ 4 \end{bmatrix}$ のとき、

$$
\| \mathbf{x} \| = \sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = 5
$$

これは幾何学的に、原点から点 $(3, 4)$ までの距離が 5 であることを意味します。

### 2.3 ノルムの性質と正規化

ノルムは以下の3つの重要な性質を満たします。

**(N1) 正定値性**：$\| \mathbf{x} \| \geq 0$ かつ $\| \mathbf{x} \| = 0 \Leftrightarrow \mathbf{x} = \mathbf{0}$

**(N2) 斉一次性**：$\| a\mathbf{x} \| = |a| \cdot \| \mathbf{x} \|$

**(N3) 三角不等式**：$\| \mathbf{x} + \mathbf{y} \| \leq \| \mathbf{x} \| + \| \mathbf{y} \|$

LLM で重要な操作として**正規化（normalization）**があります。ベクトルをそのノルムで割ることで、長さを 1 に揃えた**単位ベクトル**を得ます。

$$
\hat{\mathbf{x}} = \frac{\mathbf{x}}{\| \mathbf{x} \|}
$$

これにより、ベクトルの「向き」の情報だけを残し、「大きさ」の影響を除去できます。Attention メカニズムでのスケーリング（第9章）や、類似度計算でのコサイン類似度（第4章）に直接的に関係します。

---

## 3. 行列は線形写像である

### 3.1 行列の定義と基本演算

$m \times n$ 行列 $A$ は、$m$ 行 $n$ 列の実数の長方配列です。

$$
A = \begin{bmatrix}
a_{11} & a_{12} & \cdots & a_{1n} \\
a_{21} & a_{22} & \cdots & a_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
a_{m1} & a_{m2} & \cdots & a_{mn}
\end{bmatrix} \in \mathbb{R}^{m \times n}
$$

行列 $A$ とベクトル $\mathbf{x} \in \mathbb{R}^n$ の積 $\mathbf{y} = A\mathbf{x}$ は、$\mathbf{y} \in \mathbb{R}^m$ を生成します。$\mathbf{y}$ の第 $i$ 成分は、

$$
y_i = \sum_{j=1}^{n} a_{ij} x_j = a_{i1}x_1 + a_{i2}x_2 + \cdots + a_{in}x_n
$$

すなわち「$A$ の第 $i$ 行と $\mathbf{x}$ の内積」です。

### 3.2 線形写像の定義

写像 $T: \mathbb{R}^n \to \mathbb{R}^m$ が**線形写像**であるとは、任意の $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$ と $a \in \mathbb{R}$ に対して、

$$
T(\mathbf{x} + \mathbf{y}) = T(\mathbf{x}) + T(\mathbf{y}), \qquad T(a\mathbf{x}) = aT(\mathbf{x})
$$

が成り立つことをいいます。行列による写像 $\mathbf{y} = A\mathbf{x}$ は自動的にこの条件を満たし、逆に任意の線形写像は適切な行列で表現できます。これが**線形代数の基本定理**の一つです。

> **核心ポイント**
> LLM の各層が行う「入力ベクトルを出力ベクトルに変換する」操作の多くは、まず**線形写像**（行列積）として表現され、その後に非線形な活性化関数が適用されます。

### 3.3 具体例：次元変換と情報抽出

**具体例：2次元 → 3次元への線形変換**

$$
A = \begin{bmatrix} 1 & 2 \\ 0 & -1 \\ 3 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}, \quad
\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix} \in \mathbb{R}^2
$$

行列積を計算すると、

$$
\mathbf{y} = A\mathbf{x} = \begin{bmatrix}
1 \cdot 2 + 2 \cdot 1 \\
0 \cdot 2 + (-1) \cdot 1 \\
3 \cdot 2 + 1 \cdot 1
\end{bmatrix} = \begin{bmatrix} 4 \\ -1 \\ 7 \end{bmatrix} \in \mathbb{R}^3
$$

2次元ベクトルが3次元へと写像されました。この操作は「元の2次元情報を3つの異なる視点（行ベクトル）から線形結合して再解釈する」ことに相当します。

### 3.4 行列積の結合律と転置

行列積には以下の重要な性質があります。

- **結合律**：$(AB)C = A(BC)$（次元が整合していれば）
- **転置の反転性**：$(AB)^\top = B^\top A^\top$
- **分配律**：$A(B + C) = AB + AC$

特に転置の反転性は、バッチ処理の実装で頻出します。$X \in \mathbb{R}^{n \times d}$ に対して $Y = XW^\top$ と書く形は、この性質を利用した表現です。

### 3.5 逆行列と線形方程式

正方行列 $A \in \mathbb{R}^{n \times n}$ が**正則（invertible）**であるとは、$AB = BA = I_n$ を満たす行列 $B$ が存在することです。この $B$ を $A^{-1}$ と書きます。

$$
A\mathbf{x} = \mathbf{b} \quad \Longleftrightarrow \quad \mathbf{x} = A^{-1}\mathbf{b}
$$

ただし、LLM での学習においては、巨大な行列（数百万次元）の逆行列を直接計算することは数値的に不安定で非効率です。実際には**勾配降下法**（第6章〜第7章）や**近似的手法**が用いられます。逆行列の概念は、理論的な解析（たとえば正則化の効果の理解）では重要です。

**具体例：2×2行列の逆行列**

$$
A = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix}, \quad
\det(A) = 2 \cdot 3 - (-1) \cdot 0 = 6
$$

行列式が非ゼロなので逆行列が存在し、

$$
A^{-1} = \frac{1}{6} \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 0.5 & 0.166\ldots \\ 0 & 0.333\ldots \end{bmatrix}
$$

実際に $AA^{-1} = I$ となることを確認できます。

---

## 4. 行列のランクと線形独立性

### 4.1 線形独立性

ベクトル集合 $\{\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_k\}$ が**線形独立**であるとは、

$$
c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k = \mathbf{0} \quad \Longrightarrow \quad c_1 = c_2 = \cdots = c_k = 0
$$

が成り立つことをいいます。つまり、「零ベクトルを作る唯一の方法が、すべての係数をゼロにすること」である状態です。これが成り立たない場合、ベクトル集合は**線形従属**です。

LLM の文脈では、埋め込み行列の列ベクトルが線形独立であれば、各次元が異なる情報を担っていると解釈できます。線形従属である場合、冗長な次元（他の次元の線形結合で表現できる次元）が存在することを意味します。

### 4.2 行列のランク

行列 $A$ の**ランク（階数）**$\mathrm{rank}(A)$ は、$A$ の列ベクトルのうち線形独立なものの最大個数（または行ベクトルの最大個数、両者は等しい）です。

$$
\mathrm{rank}(A) \leq \min(m, n)
$$

$\mathrm{rank}(A) = \min(m, n)$ のとき、$A$ は**フルランク**といいます。フルランクの正方行列は正則です。

> **なぜランクが重要か**
> LLM の重み行列がフルランクに近い状態を保つことは、モデルの「表現能力」を維持する上で重要です。ランクが低下すると、異なる入力に対して同じ出力が生成される「表現の崩壊」が起こり得ます。これは低ランク適応（LoRA）などの技術の理論的基盤とも関わります。

### 4.3 行列の空間分解

行列 $A \in \mathbb{R}^{m \times n}$ に対して、以下の4つの基本部分空間が定義されます。

| 部分空間 | 定義 | 次元 |
|---|---|---|
| 列空間 $\mathrm{Col}(A)$ | $\{ A\mathbf{x} \mid \mathbf{x} \in \mathbb{R}^n \}$ | $\mathrm{rank}(A)$ |
| 零空間 $\mathrm{Null}(A)$ | $\{ \mathbf{x} \mid A\mathbf{x} = \mathbf{0} \}$ | $n - \mathrm{rank}(A)$ |
| 行空間 $\mathrm{Row}(A)$ | $\mathrm{Col}(A^\top)$ | $\mathrm{rank}(A)$ |
| 左零空間 | $\mathrm{Null}(A^\top)$ | $m - \mathrm{rank}(A)$ |

これらの分解は、行列が「どの情報を保持し、どの情報を失うか」を理解する上で本質的です。

---

## 5. 固有値・固有ベクトルの基礎

行列 $A \in \mathbb{R}^{n \times n}$ に対して、

$$
A\mathbf{v} = \lambda \mathbf{v}, \qquad \mathbf{v} \neq \mathbf{0}
$$

を満たすスカラー $\lambda$ を**固有値**、ベクトル $\mathbf{v}$ を**固有ベクトル**といいます。固有ベクトルは「行列 $A$ による変換で、向きが変わらない（スカラー倍だけされる）ベクトル」です。

### 5.1 固有値の求め方

固有値は**特性方程式**から求めます。

$$
\det(A - \lambda I) = 0
$$

**具体例：2×2行列の固有値・固有ベクトル**

$$
A = \begin{bmatrix} 4 & 2 \\ 1 & 3 \end{bmatrix}
$$

特性方程式は、

$$
\det(A - \lambda I) = \det\begin{bmatrix} 4-\lambda & 2 \\ 1 & 3-\lambda \end{bmatrix} = (4-\lambda)(3-\lambda) - 2 = \lambda^2 - 7\lambda + 10 = 0
$$

したがって $(\lambda - 5)(\lambda - 2) = 0$ より、$\lambda_1 = 5, \lambda_2 = 2$ です。

$\lambda_1 = 5$ に対する固有ベクトルは $(A - 5I)\mathbf{v} = \mathbf{0}$ より、

$$
\begin{bmatrix} -1 & 2 \\ 1 & -2 \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \end{bmatrix} = \mathbf{0}
\Rightarrow \mathbf{v}_1 = \begin{bmatrix} 2 \\ 1 \end{bmatrix}
$$

$\lambda_2 = 2$ に対しては $\mathbf{v}_2 = \begin{bmatrix} 1 \\ -1 \end{bmatrix}$ となります。

### 5.2 LLMにおける固有値の意味

固有値分解は、行列の「作用の強さの方向」を明らかにします。LLM の文脈では以下のような応用があります。

- **ヘッセ行列の解析**：損失関数の曲面の曲率を表し、最適化の収束性に関係（第7章）
- **共分散行列のPCA**：埋め込み空間の主成分方向を特定し、次元削減の理論的根拠を与える
- **Attention行列のスペクトル解析**：どの成分が情報伝達に大きく寄与しているかを理解

> **直感的理解**
> 固有値の絶対値が大きい方向は、行列による変換で「強調される」方向です。LLM の学習では、勾配の大きな方向（損失関数の急な下り方向）がこの性質と関連し、学習率の調整に影響します。

---

## 6. 特異値分解（SVD）の概念

固有値分解は正方行列に限定されますが、**特異値分解（Singular Value Decomposition, SVD）**は任意の $m \times n$ 行列に適用できます。

$$
A = U \Sigma V^\top
$$

ここで、$U \in \mathbb{R}^{m \times m}$ と $V \in \mathbb{R}^{n \times n}$ は直交行列（$U^\top U = I, V^\top V = I$）、$\Sigma \in \mathbb{R}^{m \times n}$ は非負の特異値 $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r \geq 0$（$r = \mathrm{rank}(A)$）を対角に持つ行列です。

### 6.1 SVDの意味

SVD は行列 $A$ の作用を3つの幾何変換に分解します。

1. $V^\top$ ：入力空間での回転（直交変換）
2. $\Sigma$ ：各軸方向へのスケーリング（特異値による伸縮）
3. $U$ ：出力空間での回転（直交変換）

つまり、任意の線形変換は「回転 → スケーリング → 回転」に分解できます。

### 6.2 低ランク近似とLLM

SVD を用いると、行列 $A$ の最良のランク $k$ 近似（$k < r$）が次のように得られます。

$$
A_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

これは**Eckart-Young-Mirsky の定理**により、フロベニウスノルムの意味で最適な近似であることが保証されています。

> **LLMへの応用：LoRAの直感**
> 大規模な重み行列 $W \in \mathbb{R}^{d \times d}$ を直接学習する代わりに、低ランク行列 $W \approx BA$（$B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times d}, r \ll d$）で近似する**LoRA（Low-Rank Adaptation）**は、この低ランク近似の原理を活用しています。微調整（fine-tuning）のパラメータ数を大幅に削減できます。

---

## 7. LLM における行列の具体的役割

### 7.1 Attention の Q, K, V 変換

Transformer の核心である Self-Attention では、入力ベクトル $\mathbf{x}$ から3つの異なる表現を行列で生成します。

$$
\mathbf{q} = W_Q \mathbf{x}, \quad \mathbf{k} = W_K \mathbf{x}, \quad \mathbf{v} = W_V \mathbf{x}
$$

$W_Q, W_K, W_V \in \mathbb{R}^{d_k \times d_{model}}$ は学習可能なパラメータ行列です。同じ入力 $\mathbf{x}$ から、**「問い合わせ」**、**「鍵」**、**「値」**という3つの異なる役割を持つ表現を作り分けるのが行列の役割です。

```
x ∈ R^{d_model}  →  W_Q, W_K, W_V  →  q, k, v ∈ R^{d_k}
```

### 7.2 FFN（Feed-Forward Network）の行列

Transformer ブロック内の FFN は、通常次の形をとります。

$$
\mathrm{FFN}(\mathbf{x}) = W_2 \cdot \mathrm{ReLU}(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
$$

$W_1 \in \mathbb{R}^{d_{ff} \times d_{model}}$ は次元を拡張し（例：768 → 3072）、$W_2 \in \mathbb{R}^{d_{model} \times d_{ff}}$ は元の次元に戻します。この「膨張 → 非線形変換 → 収縮」の構造が、モデルの表現能力を高めます。

### 7.3 出力層の行列：logits の生成

最終的に、隠れ状態 $\mathbf{h} \in \mathbb{R}^{d_{model}}$ から語彙集合 $V$ 上のスコア（logits）を生成するのも行列積です。

$$
\mathbf{z} = W_{out} \mathbf{h} \in \mathbb{R}^{|V|}
$$

$W_{out} \in \mathbb{R}^{|V| \times d_{model}}$ は語彙サイズ（数万〜数十万）行を持つ巨大な行列です。この行列積が「次のトークンが何であるか」の生のスコアを決定します。

---

## 8. バッチ処理とテンソル演算

### 8.1 バッチ行列積

実際の LLM 実装では、1つのトークンではなく複数のトークン、さらに複数のサンプル（バッチ）を同時に処理します。$B$ をバッチサイズ、$n$ をトークン数とすると、入力は3次元テンソル $X \in \mathbb{R}^{B \times n \times d_{model}}$ となります。

行列積はバッチ次元に対してブロードキャストされて適用されます。

$$
Y_{b,i,:} = X_{b,i,:} W^\top \quad \text{for } b = 1,\ldots,B, \; i = 1,\ldots,n
$$

これは実装上、$X$ を $(B \cdot n) \times d_{model}$ と解釈して一括計算するか、専用のバッチ行列積ルーチン（BLAS）を使用します。

### 8.2 Shape の一貫性

行列計算で最も多いエラーは「shape の不一致」です。以下の対応関係を常に確認します。

| テンソル | Shape | 意味 |
|---|---|---|
| 入力埋め込み $X$ | $(B, n, d_{model})$ | バッチ × トークン × 埋め込み次元 |
| Q/K/V 変換後 | $(B, n, d_k)$ | Attention ヘッド内の次元 |
| Attention 重み | $(B, n, n)$ | トークン間の関連度行列 |
| FFN 中間層 | $(B, n, d_{ff})$ | 拡張された中間表現 |
| 出力 logits | $(B, n, |V|)$ | 語彙上のスコア分布 |

> **実装の鉄則**
> 「数式が合っているのに実装が動かない」場合の90%は、転置の有無やバッチ次元の順序のミスです。数式の shape とコードの shape を毎回突き合わせる習慣が、デバッグ時間を最短化します。

---

## 9. コードによる検証

### 9.1 基本の行列積

```python
import numpy as np

# 具体例の検証：y = Ax = [4, -1, 7]
A = np.array([[1, 2],
              [0, -1],
              [3, 1]])        # (3, 2)
x = np.array([2, 1])          # (2,)

y = A @ x
assert y.shape == (3,)
assert np.array_equal(y, [4, -1, 7])
print(f"A @ x = {y}")         # [ 4 -1  7]
```

### 9.2 バッチ処理

```python
# バッチ版：トークン2個をまとめて変換
X = np.array([[2, 1],
              [0, 3]])        # (2, 2) = (n, d)
Y = X @ A.T                   # (2,2) @ (2,3) -> (2, 3)
assert Y.shape == (2, 3)
assert np.array_equal(Y[0], y)  # 1行目は手計算と同一
print(Y)
# [[ 4 -1  7]
#  [ 6 -3  3]]
```

### 9.3 ノルムと正規化

```python
# ノルムと正規化の検証
x = np.array([3.0, 4.0])
norm_x = np.linalg.norm(x)
assert norm_x == 5.0

x_hat = x / norm_x
assert np.isclose(np.linalg.norm(x_hat), 1.0)
print(f"正規化後: {x_hat}, ノルム: {np.linalg.norm(x_hat):.6f}")
# 正規化後: [0.6 0.8], ノルム: 1.000000
```

### 9.4 固有値・固有ベクトル

```python
# 固有値分解の検証
A = np.array([[4, 2],
              [1, 3]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"固有値: {eigenvalues}")       # [5. 2.]
print(f"固有ベクトル:\n{eigenvectors}")

# A @ v = lambda * v を検証
for i in range(2):
    v = eigenvectors[:, i]
    lhs = A @ v
    rhs = eigenvalues[i] * v
    assert np.allclose(lhs, rhs)
print("固有値方程式の検証に成功")
```

### 9.5 SVD と低ランク近似

```python
# SVD と低ランク近似
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])
U, s, Vt = np.linalg.svd(A)
print(f"特異値: {s}")  # 大きい順に並ぶ

# ランク2近似
k = 2
A_approx = (U[:, :k] * s[:k]) @ Vt[:k, :]
reconstruction_error = np.linalg.norm(A - A_approx, 'fro')
print(f"フロベニウスノルムの再構成誤差: {reconstruction_error:.6f}")
```

---

## 10. まとめ

本章では、LLM を支えるベクトルと行列の理論を基礎から構築しました。重要なポイントを整理します。

| 概念 | 数学的内容 | LLMでの役割 |
|---|---|---|
| ベクトル空間 | $\mathbb{R}^d$ 上の加法・スカラー倍の8公理 | トークンの意味を幾何学的点として表現 |
| 内積・ノルム | $\langle \mathbf{x}, \mathbf{y} \rangle$, $\| \mathbf{x} \|$ | 類似度計算、正規化、スケーリング |
| 線形写像 | $\mathbf{y} = A\mathbf{x}$ | 次元変換、特徴抽出 |
| ランク | 線形独立な列ベクトルの最大数 | モデルの表現能力の指標 |
| 固有値分解 | $A\mathbf{v} = \lambda \mathbf{v}$ | 曲率解析、主成分分析の基礎 |
| SVD | $A = U\Sigma V^\top$ | 低ランク近似（LoRA等）の理論的根拠 |
| バッチ行列積 | テンソル演算の shape 管理 | GPU並列計算の効率化 |

次章では、このベクトルを「数のID」から作る仕組みである**トークナイザと埋め込み**を見ていきます。ベクトル空間の理論が、どのように自然言語の離散的な記号と結びつくかを学びます。

---

## 演習問題

以下の問題を**手計算 → コード検証**の順で解いてください。

### 問1（手計算）：行列積

次の行列とベクトルの積を求めよ。

$$
W = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix}, \quad
\mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
$$

### 問2（手計算）：逆行列と連立方程式

問1の行列 $W$ を用いて、$W\mathbf{x} = \begin{bmatrix} 0 \\ 6 \end{bmatrix}$ を満たす $\mathbf{x}$ を $W^{-1}$ を使って求めよ。

### 問3（理論）：線形独立性

以下のベクトル集合は線形独立か。理由を述べよ。

$$
\mathbf{v}_1 = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \quad
\mathbf{v}_2 = \begin{bmatrix} 2 \\ 4 \end{bmatrix}
$$

### 問4（shape計算）：メモリ見積もり

$X \in \mathbb{R}^{32 \times 128 \times 768}$ に $W \in \mathbb{R}^{3072 \times 768}$ を適用して $Y = XW^\top$ を得るとき、$Y$ の shape と、float32 で必要なメモリ量（MB単位）を求めよ。

### 問5（コード）：固有値分解の検証

行列 $A = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}$ の固有値と固有ベクトルを手計算で求め、NumPy で検証せよ。また、固有ベクトルが互いに直交することを確認せよ。

### 問6（応用）：SVDによる低ランク近似

行列 $A = \begin{bmatrix} 3 & 1 & 1 \\ -1 & 3 & 1 \end{bmatrix}$ のSVDをNumPyで計算し、ランク1近似 $A_1$ を求めよ。フロベニウスノルムでの再構成誤差を報告せよ。

---

<details>
<summary>解答を表示</summary>

### 問1

$$
W\mathbf{x} = \begin{bmatrix} 2 \cdot 1 + (-1) \cdot 2 \\ 0 \cdot 1 + 3 \cdot 2 \end{bmatrix} = \begin{bmatrix} 0 \\ 6 \end{bmatrix}
$$

### 問2

$\det(W) = 2 \cdot 3 - (-1) \cdot 0 = 6$ より、

$$
W^{-1} = \frac{1}{6} \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix}
$$

したがって、

$$
\mathbf{x} = W^{-1} \begin{bmatrix} 0 \\ 6 \end{bmatrix} = \frac{1}{6} \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 6 \end{bmatrix} = \frac{1}{6} \begin{bmatrix} 6 \\ 12 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
$$

### 問3

線形従属。$\mathbf{v}_2 = 2\mathbf{v}_1$ より、$2\mathbf{v}_1 - \mathbf{v}_2 = \mathbf{0}$ となる非ゼロ係数 $(2, -1)$ が存在するため。

### 問4

$Y$ の shape は $(32, 128, 3072)$。要素数は $32 \times 128 \times 3072 = 12,582,912$。float32（4バイト）で約 **48.0 MB**。

### 問5

特性方程式：$\det(A - \lambda I) = (3-\lambda)^2 - 1 = \lambda^2 - 6\lambda + 8 = 0$ より $\lambda_1 = 4, \lambda_2 = 2$。

$\lambda_1 = 4$：$\mathbf{v}_1 = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ 1 \end{bmatrix}$

$\lambda_2 = 2$：$\mathbf{v}_2 = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ -1 \end{bmatrix}$

直交性：$\mathbf{v}_1^\top \mathbf{v}_2 = \frac{1}{2}(1 - 1) = 0$。

```python
import numpy as np
A = np.array([[3, 1], [1, 3]])
eigvals, eigvecs = np.linalg.eig(A)
print(eigvals)    # [4. 2.]
print(eigvecs)
# 列ごとに固有ベクトル。直交性確認：
print(eigvecs[:, 0] @ eigvecs[:, 1])  # ~0
```

### 問6

```python
import numpy as np
A = np.array([[3, 1, 1], [-1, 3, 1]], dtype=float)
U, s, Vt = np.linalg.svd(A, full_matrices=False)
# ランク1近似
A1 = (U[:, :1] * s[0]) @ Vt[:1, :]
error = np.linalg.norm(A - A1, 'fro')
print(f"特異値: {s}")
print(f"再構成誤差: {error:.6f}")
# 特異値: [3.46410162 2.        ]
# 再構成誤差: 2.000000（ランク1では2番目の特異値分の情報が失われる）
```


