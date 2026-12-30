# 内積と類似度 ― 意味の近さを測る（拡張版）

> LLMを支える数学入門 第4章（拡張版）
> 前提知識：第2章「ベクトルと行列」、第3章「トークナイザと埋め込み」

---

## 1. なぜ類似度が必要か

第3章で、トークンは埋め込み行列 $E \in \mathbb{R}^{N \times d}$ によって $d$ 次元の実ベクトル $\mathbf{h}_i \in \mathbb{R}^d$ に変換されることを学びました。しかし、ベクトルとして表現できたとしても、「どのベクトルがどのベクトルに近いか」を定量化する必要があります。

LLM において類似度は以下の場面で中心的な役割を果たします。

| 場面 | 類似度の役割 |
|---|---|
| Attention | Query と Key の類似度が「どのトークンを参照すべきか」を決定 |
| 出力層 | 隠れ状態と埋め込みの類似度が「次のトークンの確率」を決定（Weight Tying） |
| 検索・RAG | クエリと文書ベクトルの類似度が関連文書のランキングを決定 |
| クラスタリング | 埋め込みベクトルの類似度に基づいて意味的なグループを形成 |

類似度を数学的に定義するための基盤が**内積**です。

---

## 2. 内積の数学的構造

### 2.1 内積の定義

実ベクトル空間 $\mathbb{R}^d$ 上の**内積（inner product）**は、2つのベクトルを実数に対応させる写像

$$
\langle \cdot, \cdot \rangle: \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}
$$

であって、以下の3つの公理を満たすものです。

**(IP1) 対称性**：$\langle \mathbf{x}, \mathbf{y} \rangle = \langle \mathbf{y}, \mathbf{x} \rangle$

**(IP2) 線形性**：$\langle a\mathbf{x} + b\mathbf{y}, \mathbf{z} \rangle = a\langle \mathbf{x}, \mathbf{z} \rangle + b\langle \mathbf{y}, \mathbf{z} \rangle$

**(IP3) 正定値性**：$\langle \mathbf{x}, \mathbf{x} \rangle \geq 0$ かつ $\langle \mathbf{x}, \mathbf{x} \rangle = 0 \Leftrightarrow \mathbf{x} = \mathbf{0}$

これらの公理を満たす限り、具体的な計算式は複数あり得ます。$\mathbb{R}^d$ で最も標準的なのが**標準内積（Euclidean inner product）**です。

$$
\langle \mathbf{x}, \mathbf{y} \rangle = \mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{d} x_i y_i
$$

### 2.2 内積空間とノルムの関係

内積からノルムが誘導されます。

$$
\| \mathbf{x} \| = \sqrt{\langle \mathbf{x}, \mathbf{x} \rangle}
$$

このノルムは第2章で示した3つの性質（正定値性、斉一次性、三角不等式）を満たします。内積とノルムがこのように結びついた空間を**内積空間**または**プリ・ヒルベルト空間**といいます。

### 2.3 コーシー・シュワルツの不等式

内積の最も重要な性質の一つが**コーシー・シュワルツの不等式（Cauchy-Schwarz inequality）**です。

$$
|\langle \mathbf{x}, \mathbf{y} \rangle| \leq \| \mathbf{x} \| \cdot \| \mathbf{y} \|
$$

等号成立は $\mathbf{x}$ と $\mathbf{y}$ が線形従属（すなわち $\mathbf{y} = c\mathbf{x}$ となるスカラー $c$ が存在）のとき、かつそのときに限ります。

**証明：**

$\mathbf{x} = \mathbf{0}$ または $\mathbf{y} = \mathbf{0}$ のときは明らか。そうでないとき、任意の実数 $t$ に対して

$$
0 \leq \langle \mathbf{x} + t\mathbf{y}, \mathbf{x} + t\mathbf{y} \rangle = \| \mathbf{x} \|^2 + 2t\langle \mathbf{x}, \mathbf{y} \rangle + t^2 \| \mathbf{y} \|^2
$$

これは $t$ に関する2次関数で、常に非負なので判別式 $D \leq 0$ です。

$$
D = (2\langle \mathbf{x}, \mathbf{y} \rangle)^2 - 4\| \mathbf{y} \|^2 \| \mathbf{x} \|^2 \leq 0
$$

したがって

$$
4\langle \mathbf{x}, \mathbf{y} \rangle^2 \leq 4\| \mathbf{x} \|^2 \| \mathbf{y} \|^2
$$

両辺を正の数で割って平方根を取ると

$$
|\langle \mathbf{x}, \mathbf{y} \rangle| \leq \| \mathbf{x} \| \cdot \| \mathbf{y} \|
$$

$\square$

> **なぜ重要か**
> コーシー・シュワルツの不等式があってこそ、$\frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \| \| \mathbf{y} \|}$ の値が $[-1, 1]$ に収まることが保証されます。これがコサイン類似度の値域の正当化になります。

---

## 3. コサイン類似度の幾何学的解釈

### 3.1 角度としての類似度

コーシー・シュワルツの不等式より

$$
-1 \leq \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \| \| \mathbf{y} \|} \leq 1
$$

が成り立ちます。したがって、以下のように**角度** $\theta \in [0, \pi]$ を定義できます。

$$
\cos \theta = \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \| \| \mathbf{y} \|}
$$

これが**コサイン類似度**です。幾何学的には、2つのベクトルがなす「角度」の余弦を類似度としています。

| 角度 $\theta$ | $\cos \theta$ | 幾何学的意味 |
|---|---|---|
| $0$ | $1$ | 完全に同じ向き |
| $(0, \pi/2)$ | $(0, 1)$ | 鋭角、正の相関 |
| $\pi/2$ | $0$ | 直交、無相関 |
| $(\pi/2, \pi)$ | $(-1, 0)$ | 鈍角、負の相関 |
| $\pi$ | $-1$ | 完全に逆向き |

### 3.2 コサイン類似度とユークリッド距離の関係

2つの単位ベクトル（$\| \mathbf{x} \| = \| \mathbf{y} \| = 1$）の間のユークリッド距離は、コサイン類似度と直接的に関係します。

$$
\| \mathbf{x} - \mathbf{y} \|^2 = \langle \mathbf{x} - \mathbf{y}, \mathbf{x} - \mathbf{y} \rangle = \| \mathbf{x} \|^2 + \| \mathbf{y} \|^2 - 2\langle \mathbf{x}, \mathbf{y} \rangle = 2 - 2\cos\theta
$$

したがって

$$
\| \mathbf{x} - \mathbf{y} \| = \sqrt{2(1 - \cos\theta)}
$$

コサイン類似度が高い（$\cos\theta \approx 1$）ほど、ユークリッド距離は小さくなります。正規化されたベクトル空間では、コサイン類似度とユークリッド距離は**情報量的に等価**です。

### 3.3 内積とコサイン類似度の違い

| 類似度 | 式 | 長さの影響 | 使用場面 |
|---|---|---|---|
| 内積 | $\langle \mathbf{x}, \mathbf{y} \rangle$ | 影響を受ける | Attention スコア（スケーリングで補正） |
| コサイン類似度 | $\frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \| \| \mathbf{y} \|}$ | 影響を受けない | 文書検索、意味的類似度 |

内積は「向きが同じで長いベクトルほど大きくなる」ため、頻出トークンの影響を強く受けます。コサイン類似度は長さで正規化するため、純粋に「方向の近さ」を測ります。

---

## 4. 直交射影と成分分解

### 4.1 射影の定義

ベクトル $\mathbf{y}$ を $\mathbf{x}$ 方向に**直交射影（orthogonal projection）**したベクトルは

$$
\text{proj}_{\mathbf{x}}(\mathbf{y}) = \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\langle \mathbf{x}, \mathbf{x} \rangle} \mathbf{x} = \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \|^2} \mathbf{x}
$$

です。係数 $\frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \|^2}$ は「$\mathbf{y}$ が $\mathbf{x}$ 方向に持つ成分の大きさ」を表します。

特に $\| \mathbf{x} \| = 1$（単位ベクトル）のとき、

$$
\text{proj}_{\mathbf{x}}(\mathbf{y}) = \langle \mathbf{x}, \mathbf{y} \rangle \mathbf{x}
$$

となり、内積そのものが射影係数になります。

### 4.2 直交分解

任意のベクトル $\mathbf{y}$ は、$\mathbf{x}$ 方向とその直交補空間方向に分解できます。

$$
\mathbf{y} = \text{proj}_{\mathbf{x}}(\mathbf{y}) + \mathbf{y}_{\perp}
$$

ここで $\langle \mathbf{x}, \mathbf{y}_{\perp} \rangle = 0$ です。ピタゴラスの定理より

$$
\| \mathbf{y} \|^2 = \| \text{proj}_{\mathbf{x}}(\mathbf{y}) \|^2 + \| \mathbf{y}_{\perp} \|^2
$$

すなわち

$$
\| \mathbf{y} \|^2 = \frac{\langle \mathbf{x}, \mathbf{y} \rangle^2}{\| \mathbf{x} \|^2} + \| \mathbf{y}_{\perp} \|^2
$$

これを変形すると

$$
\langle \mathbf{x}, \mathbf{y} \rangle^2 = \| \mathbf{x} \|^2 \| \mathbf{y} \|^2 - \| \mathbf{x} \|^2 \| \mathbf{y}_{\perp} \|^2 = \| \mathbf{x} \|^2 \| \mathbf{y} \|^2 \cos^2\theta
$$

コーシー・シュワルツの不等式の等号成立条件（$\mathbf{y}_{\perp} = \mathbf{0}$、すなわち $\mathbf{y}$ が $\mathbf{x}$ のスカラー倍）が明確になります。

### 4.3 LLM における射影の意味

Attention の文脈では、Query ベクトル $\mathbf{q}$ を各 Key ベクトル $\mathbf{k}_j$ 方向に射影することで、「$\mathbf{q}$ が $\mathbf{k}_j$ に含まれる成分の大きさ」を測っています。

$$
\text{score}_j = \langle \mathbf{q}, \mathbf{k}_j \rangle = \| \mathbf{q} \| \| \mathbf{k}_j \| \cos\theta_j
$$

これは「Query がどの Key の方向にどれだけ寄っているか」を定量化しています。

---

## 5. Attention における内積の役割

### 5.1 Scaled Dot-Product Attention

Transformer の Attention は**スケーリング付き内積注意（Scaled Dot-Product Attention）**と呼ばれます。

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

ここで $Q \in \mathbb{R}^{n \times d_k}$、$K \in \mathbb{R}^{m \times d_k}$、$V \in \mathbb{R}^{m \times d_v}$ です。スコア行列 $S = QK^\top \in \mathbb{R}^{n \times m}$ の $(i,j)$ 成分は

$$
S_{ij} = \langle \mathbf{q}_i, \mathbf{k}_j \rangle = \sum_{t=1}^{d_k} Q_{it} K_{jt}
$$

すなわち「$i$ 番目の Query と $j$ 番目の Key の内積」です。

### 5.2 なぜ $\frac{1}{\sqrt{d_k}}$ でスケーリングするのか

これは内積の**分散**に関する統計的な理由です。

仮定：$Q$ と $K$ の各要素が独立同分布に従い、平均 $0$、分散 $1$ とします。

$\mathbf{q}_i$ と $\mathbf{k}_j$ の内積は

$$
S_{ij} = \sum_{t=1}^{d_k} Q_{it} K_{jt}
$$

各項 $Q_{it} K_{jt}$ の期待値は $E[Q_{it}] E[K_{jt}] = 0$、分散は

$$
\text{Var}(Q_{it} K_{jt}) = E[(Q_{it} K_{jt})^2] - E[Q_{it} K_{jt}]^2 = E[Q_{it}^2] E[K_{jt}^2] = 1 \cdot 1 = 1
$$

独立な確率変数の和の分散は分散の和なので

$$
\text{Var}(S_{ij}) = \sum_{t=1}^{d_k} \text{Var}(Q_{it} K_{jt}) = d_k
$$

したがって $S_{ij}$ の標準偏差は $\sqrt{d_k}$ です。$d_k$ が大きいほどスコアのばらつきが大きくなり、ソフトマックスの勾配が極端に小さくなる（**勾配消失**）問題が生じます。

スケーリング後

$$
\tilde{S}_{ij} = \frac{S_{ij}}{\sqrt{d_k}}
$$

の分散は

$$
\text{Var}\left(\tilde{S}_{ij}\right) = \frac{1}{d_k} \cdot d_k = 1
$$

となり、$d_k$ に依存しない安定した分散を保つことができます。

> **核心ポイント**
> $\frac{1}{\sqrt{d_k}}$ のスケーリングは、次元が増えるにつれて内積の分散が線形に増大するという統計的性質を補償するためのものです。これがないと、大きな $d_k$ で学習が不安定になります。

### 5.3 Attention 重みの解釈

ソフトマックスを適用した後の Attention 重み $\alpha_{ij}$ は

$$
\alpha_{ij} = \frac{\exp(\tilde{S}_{ij})}{\sum_{j'} \exp(\tilde{S}_{ij'})}
$$

で、$\sum_j \alpha_{ij} = 1$、$\alpha_{ij} \geq 0$ です。これは「$i$ 番目のトークンが $j$ 番目のトークンにどれだけ注意を向けるか」の確率分布として解釈できます。

内積が大きい（類似度が高い）Key ほど大きな重みを受け、出力ベクトル $\mathbf{v}_i^{out} = \sum_j \alpha_{ij} \mathbf{v}_j$ に強く寄与します。

---

## 6. 類似度の種類と比較

### 6.1 主要な類似度・距離指標

| 指標 | 式 | 値域 | 特徴 |
|---|---|---|---|
| **内積** | $\langle \mathbf{x}, \mathbf{y} \rangle$ | $(-\infty, \infty)$ | 向きと長さの両方を反映 |
| **コサイン類似度** | $\frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \| \| \mathbf{y} \|}$ | $[-1, 1]$ | 向きのみ、長さに不変 |
| **ユークリッド距離** | $\| \mathbf{x} - \mathbf{y} \|$ | $[0, \infty)$ | 空間的な近さ |
| **ユークリッド類似度** | $\frac{1}{1 + \| \mathbf{x} - \mathbf{y} \|}$ | $(0, 1]$ | 距離の逆数 |
| **マハラノビス距離** | $\sqrt{(\mathbf{x}-\mathbf{y})^\top \Sigma^{-1} (\mathbf{x}-\mathbf{y})}$ | $[0, \infty)$ | 共分散でスケーリング |
| **ドット積類似度（正規化後）** | $\left\langle \frac{\mathbf{x}}{\| \mathbf{x} \|}, \frac{\mathbf{y}}{\| \mathbf{y} \|} \right\rangle$ | $[-1, 1]$ | コサイン類似度と等価 |

### 6.2 マハラノビス距離の理論

**マハラノビス距離（Mahalanobis distance）**は、共分散行列 $\Sigma$ でスケーリングした距離です。

$$
D_M(\mathbf{x}, \mathbf{y}) = \sqrt{(\mathbf{x} - \mathbf{y})^\top \Sigma^{-1} (\mathbf{x} - \mathbf{y})}
$$

$\Sigma = I$ のとき、これはユークリッド距離に一致します。$\Sigma$ を固有値分解 $\Sigma = U \Lambda U^\top$ とすると、

$$
\Sigma^{-1} = U \Lambda^{-1} U^\top = \sum_{i=1}^{d} \frac{1}{\lambda_i} \mathbf{u}_i \mathbf{u}_i^\top
$$

したがって

$$
D_M^2(\mathbf{x}, \mathbf{y}) = \sum_{i=1}^{d} \frac{1}{\lambda_i} \langle \mathbf{u}_i, \mathbf{x} - \mathbf{y} \rangle^2
$$

これは「分散が小さい方向（情報が凝縮している方向）での差を大きく評価し、分散が大きい方向（ノイズが多い方向）での差を小さく評価する」距離です。主成分分析（PCA）の文脈で自然に現れる距離概念です。

### 6.3 LLM における類似度の選択

| 場面 | 使用する類似度 | 理由 |
|---|---|---|
| Attention スコア | 内積（スケーリング付き） | 学習可能な長さの情報も活用 |
| 文書検索・RAG | コサイン類似度 | 文書長に依存しない比較 |
| 埋め込み空間の解析 | ユークリッド距離 | 幾何学的な近さの直感的理解 |
| 異なる分布間の比較 | マハラノビス距離 | 分散構造を考慮 |

---

## 7. 埋め込み空間における類似度の意味

### 7.1 学習による意味的構造の形成

埋め込み行列 $E$ は初期化時はランダムですが、学習を通じて以下の構造が形成されます。

- **文脈の類似性**：同じ文脈で使われるトークンは近くに配置される（分布仮説）
- **構文的類似性**：同じ品詞・役割を持つトークンは近くに配置される
- **意味的類似性**：同義語・類義語は近くに配置される

これは**分布仮説（Distributional Hypothesis）**の数学的帰結です。

> 「同じ文脈で使われる語は、同じ意味を持つ」（Firth, 1957）

### 7.2 アナロジー関係の線形性

埋め込み空間では、意味的なアナロジーがベクトル演算として現れます。

$$
\mathbf{h}_{\text{king}} - \mathbf{h}_{\text{man}} + \mathbf{h}_{\text{woman}} \approx \mathbf{h}_{\text{queen}}
$$

これは「性別の差分」がベクトル空間内でほぼ線形に表現されていることを意味します。なぜこのような線形構造が形成されるかは完全には解明されていませんが、内積空間の幾何学的構造が意味的関係を線形に符号化しやすいことが一因と考えられます。

### 7.3 類似度の非対称性

注意すべき点として、自然言語の「意味的類似度」は**非対称**な場合があります。

- 「犬」は「動物」の一種だが、「動物」は「犬」に限らない
- 「プログラミング」は「Python」を含むが、「Python」は「プログラミング」の一部

しかし、コサイン類似度は定義から対称（$\cos(\mathbf{x}, \mathbf{y}) = \cos(\mathbf{y}, \mathbf{x})$）です。この非対称性を表現するには、より複雑なモデル（たとえば非対称な埋め込み空間や知識グラフ）が必要になります。

---

## 8. コードによる検証

### 8.1 内積とコサイン類似度の基本

```python
import numpy as np
import torch
import torch.nn.functional as F

# 内積の計算
x = np.array([1.0, 2.0, 0.0])
y = np.array([3.0, 1.0, 4.0])
dot_xy = np.dot(x, y)
assert dot_xy == 1*3 + 2*1 + 0*4  # = 5
print(f"<x, y> = {dot_xy}")  # 5.0

# ノルムとコサイン類似度
norm_x = np.linalg.norm(x)   # sqrt(1 + 4 + 0) = sqrt(5)
norm_y = np.linalg.norm(y)   # sqrt(9 + 1 + 16) = sqrt(26)
cos_xy = dot_xy / (norm_x * norm_y)
print(f"cos(x, y) = {cos_xy:.6f}")
# cos(x, y) = 5 / sqrt(130) ≈ 0.438529

# 角度（ラジアン）
theta = np.arccos(cos_xy)
print(f"角度 = {theta:.4f} rad = {np.degrees(theta):.2f}度")
```

### 8.2 コーシー・シュワルツの検証

```python
# コーシー・シュワルツの不等式を検証
x = np.random.randn(100)
y = np.random.randn(100)
dot = np.dot(x, y)
norm_x = np.linalg.norm(x)
norm_y = np.linalg.norm(y)

lhs = abs(dot)
rhs = norm_x * norm_y
assert lhs <= rhs + 1e-10, f"CS不等式違反: {lhs} > {rhs}"
print(f"|<x,y>| = {lhs:.4f}")
print(f"||x|| ||y|| = {rhs:.4f}")
print(f"比率 = {lhs/rhs:.6f} (<= 1)")

# 等号成立条件：線形従属のとき
y_dep = 2.5 * x
dot_dep = np.dot(x, y_dep)
norm_y_dep = np.linalg.norm(y_dep)
ratio_dep = abs(dot_dep) / (norm_x * norm_y_dep)
print(f"線形従属時の比率 = {ratio_dep:.10f} (≈ 1)")
```

### 8.3 直交射影の検証

```python
# 直交射影の計算
x = np.array([3.0, 4.0])      # 射影先
y = np.array([5.0, 1.0])      # 射影するベクトル

# proj_x(y) = (<x, y> / ||x||^2) * x
dot = np.dot(x, y)
norm_x_sq = np.dot(x, x)       # = 25
proj_coeff = dot / norm_x_sq  # = 19/25 = 0.76
proj_vec = proj_coeff * x      # = [2.28, 3.04]

# 直交成分
y_perp = y - proj_vec
assert abs(np.dot(x, y_perp)) < 1e-10, "直交成分が直交していない"
print(f"射影係数: {proj_coeff:.4f}")
print(f"射影ベクトル: {proj_vec}")
print(f"直交成分: {y_perp}")
print(f"ピタゴラスの確認: {norm_x_sq * proj_coeff**2:.4f} + {np.dot(y_perp, y_perp):.4f} = {np.dot(y, y):.4f}")
```

### 8.4 Scaled Dot-Product Attention の検証

```python
import torch
import torch.nn.functional as F

# パラメータ設定
n, m, d_k, d_v = 4, 6, 8, 10

# ランダムな Q, K, V
Q = torch.randn(n, d_k)
K = torch.randn(m, d_k)
V = torch.randn(m, d_v)

# スコア行列 S = QK^T
S = Q @ K.T
assert S.shape == (n, m)
print(f"スコア行列 S の shape: {S.shape}")
print(f"S の平均: {S.mean():.4f}, 標準偏差: {S.std():.4f}")

# スケーリング後
S_scaled = S / np.sqrt(d_k)
print(f"スケーリング後 S の標準偏差: {S_scaled.std():.4f} (≈ 1)")

# softmax で Attention 重み
A = F.softmax(S_scaled, dim=-1)
assert A.shape == (n, m)
assert torch.allclose(A.sum(dim=-1), torch.ones(n)), "行和が 1 でない"
print(f"Attention 重みの行和: {A.sum(dim=-1)}")

# 出力
output = A @ V
assert output.shape == (n, d_v)
print(f"Attention 出力の shape: {output.shape}")
```

### 8.5 類似度指標の比較

```python
# 類似度指標の比較
a = np.array([1.0, 0.0])
b = np.array([0.9, 0.1])
c = np.array([0.0, 1.0])

def cosine_sim(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

def euclidean_dist(x, y):
    return np.linalg.norm(x - y)

for name, other in [("b", b), ("c", c)]:
    print(f"\na と {name}:")
    print(f"  内積: {np.dot(a, other):.4f}")
    print(f"  コサイン類似度: {cosine_sim(a, other):.4f}")
    print(f"  ユークリッド距離: {euclidean_dist(a, other):.4f}")

# 長さの影響を確認
a_long = a * 10  # 長さだけ10倍
print(f"\na と a_long のコサイン類似度: {cosine_sim(a, a_long):.4f} (= 1)")
print(f"a と a_long の内積: {np.dot(a, a_long):.4f} (長さの影響を受ける)")
```

---

## 9. まとめ

本章では、LLM における類似度計算の数学的基盤を構築しました。

| 概念 | 数学的内容 | LLMでの役割 |
|---|---|---|
| 内積の公理 | 対称性・線形性・正定値性 | 類似度計算の理論的基盤 |
| コーシー・シュワルツの不等式 | $|\langle \mathbf{x}, \mathbf{y} \rangle| \leq \| \mathbf{x} \| \| \mathbf{y} \|$ | コサイン類似度の値域 $[-1, 1]$ の保証 |
| 角度とコサイン類似度 | $\cos\theta = \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \| \| \mathbf{y} \|}$ | 向きの近さの定量化 |
| 直交射影 | $\text{proj}_{\mathbf{x}}(\mathbf{y}) = \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \|^2} \mathbf{x}$ | Query が Key に含まれる成分の分解 |
| スケーリング | $\frac{QK^\top}{\sqrt{d_k}}$ | 次元による分散増大の補償 |
| マハラノビス距離 | $\sqrt{(\mathbf{x}-\mathbf{y})^\top \Sigma^{-1} (\mathbf{x}-\mathbf{y})}$ | 共分散構造を考慮した距離 |

次章では、このスコアを「確率」に変換する**ソフトマックス**と、確率論の基礎を扱います。内積で測った類似度が、どのように「次のトークンの出現確率」へと橋渡しされるかを学びます。

---

## 演習問題

以下の問題を**手計算 → コード検証**の順で解いてください。

### 問1（手計算）：内積とコサイン類似度

$\mathbf{x} = [1, 2, 3]$、$\mathbf{y} = [4, -2, 1]$ の内積、ノルム、コサイン類似度を求めよ。また、2つのベクトルがなす角度 $\theta$ を求めよ（$\arccos$ を使用）。

### 問2（手計算）：直交射影

$\mathbf{x} = [1, 0]$、$\mathbf{y} = [3, 4]$ とする。$\mathbf{y}$ を $\mathbf{x}$ 方向に直交射影したベクトルを求めよ。また、射影成分と直交成分に分解し、ピタゴラスの定理が成り立つことを確認せよ。

### 問3（理論）：コーシー・シュワルツの等号成立条件

$\mathbf{x} = [1, 2]$、$\mathbf{y} = [2, 4]$ のとき、コーシー・シュワルツの不等式の等号が成立することを確認せよ。また、$\mathbf{y} = c\mathbf{x}$ となる $c$ を求めよ。

### 問4（shape計算）：Attention のスコア行列

$Q \in \mathbb{R}^{128 \times 64}$、$K \in \mathbb{R}^{256 \times 64}$、$V \in \mathbb{R}^{256 \times 512}$ のとき、

1. スコア行列 $S = QK^\top$ の shape
2. スケーリング後 $\tilde{S} = S / \sqrt{64}$ の shape
3. Attention 重み $A = \text{softmax}(\tilde{S})$ の shape
4. 出力 $O = AV$ の shape

をそれぞれ求めよ。また、float32 での $S$ と $A$ のメモリ量（MB）を計算せよ。

### 問5（コード）：コサイン類似度とユークリッド距離の関係

単位ベクトル $\mathbf{x}, \mathbf{y}$ に対して、$\| \mathbf{x} - \mathbf{y} \|^2 = 2(1 - \cos\theta)$ が成り立つことを、ランダムな100次元単位ベクトルで100回検証せよ。

### 問6（コード）：Attention 重みの解釈

以下の Query と Key を用いて、スコア行列と Attention 重みを計算せよ。どの Key が最も強く注意を受けているかを特定せよ。

```python
Q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])  # Query: 1個, d_k=4
K = torch.tensor([
    [1.0, 0.0, 0.0, 0.0],   # Key 0: Query と同じ方向
    [0.5, 0.5, 0.0, 0.0],   # Key 1: Query と 45度
    [0.0, 1.0, 0.0, 0.0],   # Key 2: Query と直交
    [-1.0, 0.0, 0.0, 0.0],  # Key 3: Query と逆向き
])  # Key: 4個
```

### 問7（応用）：スケーリングの効果

$d_k = 8, 64, 512$ の3ケースで、$Q, K$ の各要素を標準正規分布から生成し、スコア行列 $S = QK^\top$ の標準偏差を計算せよ。スケーリング後 $\tilde{S} = S / \sqrt{d_k}$ の標準偏差がどう変化するかをプロットせよ。

### 問8（応用）：マハラノビス距離

以下の共分散行列とベクトルを用いて、ユークリッド距離とマハラノビス距離を計算し、比較せよ。

```python
Sigma = np.array([[4, 2], [2, 3]])  # 共分散行列
x = np.array([1.0, 1.0])
y = np.array([3.0, 2.0])
```

なぜマハラノビス距離の方が小さくなるのか、共分散行列の固有値分解を用いて説明せよ。

---

<details>
<summary>解答を表示</summary>

### 問1

内積:

$$
\langle \mathbf{x}, \mathbf{y} \rangle = 1 \cdot 4 + 2 \cdot (-2) + 3 \cdot 1 = 4 - 4 + 3 = 3
$$

ノルム:

$$
\| \mathbf{x} \| = \sqrt{1 + 4 + 9} = \sqrt{14} \approx 3.742, \quad
\| \mathbf{y} \| = \sqrt{16 + 4 + 1} = \sqrt{21} \approx 4.583
$$

コサイン類似度:

$$
\cos\theta = \frac{3}{\sqrt{14} \cdot \sqrt{21}} = \frac{3}{\sqrt{294}} \approx 0.175
$$

角度:

$$
\theta = \arccos(0.175) \approx 1.39 \text{ rad} \approx 79.9°
$$

```python
import numpy as np
x = np.array([1.0, 2.0, 3.0])
y = np.array([4.0, -2.0, 1.0])
dot = np.dot(x, y)
norm_x = np.linalg.norm(x)
norm_y = np.linalg.norm(y)
cos = dot / (norm_x * norm_y)
theta = np.arccos(cos)
print(f"内積: {dot}")           # 3.0
print(f"cos: {cos:.6f}")       # 0.174963
print(f"角度: {np.degrees(theta):.2f}度")  # 79.92度
```

### 問2

射影係数:

$$
c = \frac{\langle \mathbf{x}, \mathbf{y} \rangle}{\| \mathbf{x} \|^2} = \frac{3}{1} = 3
$$

射影ベクトル:

$$
\text{proj}_{\mathbf{x}}(\mathbf{y}) = 3 \cdot [1, 0] = [3, 0]
$$

直交成分:

$$
\mathbf{y}_{\perp} = [3, 4] - [3, 0] = [0, 4]
$$

ピタゴラスの確認:

$$
\| \text{proj} \|^2 + \| \mathbf{y}_{\perp} \|^2 = 9 + 16 = 25 = \| \mathbf{y} \|^2
$$

```python
import numpy as np
x = np.array([1.0, 0.0])
y = np.array([3.0, 4.0])
c = np.dot(x, y) / np.dot(x, x)
proj = c * x
y_perp = y - proj
print(f"射影係数: {c}")        # 3.0
print(f"射影ベクトル: {proj}")  # [3. 0.]
print(f"直交成分: {y_perp}")   # [0. 4.]
print(f"ピタゴラス: {np.dot(proj,proj):.0f} + {np.dot(y_perp,y_perp):.0f} = {np.dot(y,y):.0f}")
```

### 問3

$\mathbf{y} = [2, 4] = 2 \cdot [1, 2] = 2\mathbf{x}$ なので線形従属。

$$
\langle \mathbf{x}, \mathbf{y} \rangle = 1 \cdot 2 + 2 \cdot 4 = 10
$$

$$
\| \mathbf{x} \| = \sqrt{5}, \quad \| \mathbf{y} \| = \sqrt{20} = 2\sqrt{5}
$$

$$
\| \mathbf{x} \| \| \mathbf{y} \| = \sqrt{5} \cdot 2\sqrt{5} = 10 = |\langle \mathbf{x}, \mathbf{y} \rangle|
$$

等号成立。$c = 2$。

### 問4

1. $S = QK^\top$: $(128, 256)$
2. $\tilde{S}$: $(128, 256)$（shape は変わらない）
3. $A = \text{softmax}(\tilde{S})$: $(128, 256)$
4. $O = AV$: $(128, 512)$

メモリ量（float32 = 4 bytes）:

- $S$: $128 \times 256 \times 4 = 131{,}072$ bytes $\approx$ **0.125 MB**
- $A$: $128 \times 256 \times 4 = 131{,}072$ bytes $\approx$ **0.125 MB**

### 問5

```python
import numpy as np

for _ in range(100):
    x = np.random.randn(100)
    y = np.random.randn(100)
    # 単位ベクトル化
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    cos = np.dot(x, y)
    dist_sq = np.sum((x - y)**2)
    assert abs(dist_sq - 2 * (1 - cos)) < 1e-10
print("100回の検証に成功")
```

### 問6

```python
import torch
import torch.nn.functional as F

Q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
K = torch.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.5, 0.5, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
])
d_k = 4

S = Q @ K.T / np.sqrt(d_k)
print(f"スコア: {S}")  # [0.5, 0.3536, 0, -0.5]

A = F.softmax(S, dim=-1)
print(f"Attention 重み: {A}")
# Key 0（同じ方向）が最大の重みを受ける
print(f"最大重みの Key: {torch.argmax(A)}")  # 0
```

### 問7

```python
import numpy as np
import matplotlib.pyplot as plt

d_k_list = [8, 64, 512]
std_before = []
std_after = []

for d_k in d_k_list:
    Q = np.random.randn(100, d_k)
    K = np.random.randn(100, d_k)
    S = Q @ K.T
    std_before.append(S.std())
    std_after.append((S / np.sqrt(d_k)).std())

plt.figure(figsize=(8, 5))
x_pos = np.arange(len(d_k_list))
plt.bar(x_pos - 0.2, std_before, 0.4, label="Before scaling", color="coral")
plt.bar(x_pos + 0.2, std_after, 0.4, label="After scaling", color="skyblue")
plt.xticks(x_pos, [f"d_k={d}" for d in d_k_list])
plt.ylabel("Standard deviation")
plt.legend()
plt.title("Effect of 1/sqrt(d_k) scaling")
plt.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("scaling_effect.png", dpi=150)
plt.show()

print(f"スケーリング前の標準偏差: {std_before}")
print(f"スケーリング後の標準偏差: {std_after}")
# スケーリング後はすべて ≈ 1
```

### 問8

```python
import numpy as np

Sigma = np.array([[4, 2], [2, 3]])
x = np.array([1.0, 1.0])
y = np.array([3.0, 2.0])

# ユークリッド距離
euclid = np.linalg.norm(x - y)
print(f"ユークリッド距離: {euclid:.4f}")

# マハラノビス距離
Sigma_inv = np.linalg.inv(Sigma)
diff = x - y
mahal = np.sqrt(diff @ Sigma_inv @ diff)
print(f"マハラノビス距離: {mahal:.4f}")

# 固有値分解
eigvals, eigvecs = np.linalg.eigh(Sigma)
print(f"\\n固有値: {eigvals}")  # [1.438, 5.562]
print(f"固有ベクトル:\\n{eigvecs}")

# 解釈: 固有値が大きい方向（分散大）では距離を小さく評価
# 固有値が小さい方向（分散小）では距離を大きく評価
```

**解釈:**

共分散行列の固有値は $\lambda_1 \approx 1.44$、$\lambda_2 \approx 5.56$ です。$\mathbf{x} - \mathbf{y} = [-2, -1]$ は、分散が小さい方向（$\lambda_1$ に対応する固有ベクトル方向）に強く成分を持ちます。マハラノビス距離はこの方向の差を大きく評価しますが、全体としては分散の大きい方向の「許容範囲」を考慮するため、ユークリッド距離より小さくなることがあります。

</details>
