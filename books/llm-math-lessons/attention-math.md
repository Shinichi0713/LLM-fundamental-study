---
title: "Attentionの数式 ― Q・K・Vの計算を読み解く"
---

> LLMを支える数学入門 第9章（拡張版）
> 前提知識：第2章「ベクトルと行列」、第4章「内積と類似度」、第5章「確率とソフトマックス」、第6章「微分と勾配」

## 1. Attention の直感的理解

### 1.1 情報検索のアナロジー

Attention メカニズムは**情報検索**に着想を得ています。

- **Query（クエリ）**：「知りたいこと」の表現。今のトークンが「何を探しているか」
- **Key（キー）**：各トークンの「索引」。「私はどんな情報を持っているか」
- **Value（バリュー）**：各トークンの「実際の内容」。「私が持っている情報そのもの」

検索エンジンで「Query: 微分の定義」を検索すると、Key が「微分」「数学」「定義」を含む文書が高スコアになり、それらの Value（文書内容）が返されます。Attention はこれを微分可能な形で実現しています。

### 1.2 数学的な定式化

系列長 $n$、ヘッド次元 $d_k$ のとき、Query 行列 $Q \in \mathbb{R}^{n \times d_k}$、Key 行列 $K \in \mathbb{R}^{n \times d_k}$、Value 行列 $V \in \mathbb{R}^{n \times d_v}$ に対して、Scaled Dot-Product Attention は

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \in \mathbb{R}^{n \times d_v}
$$

と定義されます。

### 1.3 なぜ内積か

$Q$ の第 $i$ 行 $\mathbf{q}_i$ と $K$ の第 $j$ 行 $\mathbf{k}_j$ の内積は

$$
S_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j = \|\mathbf{q}_i\| \|\mathbf{k}_j\| \cos\theta_{ij}
$$

コサイン類似度に比例し、**方向の近さ**を測ります。ベクトルが同じ方向を向いていれば内積は大きく、直交していれば 0、逆方向なら負になります。

内積を選ぶ理由：
1. **微分可能**：ソフトマックスと合わせて端到端で学習可能
2. **計算効率**：行列積で一括計算できる（$O(n^2 d_k)$）
3. **線形性**：ベクトル空間の幾何を反映


## 2. Scaled Dot-Product Attention の詳細

### 2.1 ステップ1：スコア行列の計算

$$
S = QK^\top \in \mathbb{R}^{n \times n}
$$

$S_{ij}$ は「トークン $i$（Query）がトークン $j$（Key）に対して持つ類似度」です。

**shape の確認**：$Q \in \mathbb{R}^{n \times d_k}$、$K^\top \in \mathbb{R}^{d_k \times n}$ なので $S \in \mathbb{R}^{n \times n}$。

### 2.2 ステップ2：スケーリング

$$
S' = \frac{S}{\sqrt{d_k}}
$$

**なぜ $\sqrt{d_k}$ で割るのか**（厳密な導出）：

$Q$ と $K$ の各成分が独立に平均 0・分散 1 の確率変数だと仮定します（LayerNorm 後の典型的な状態）。

$S_{ij} = \sum_{l=1}^{d_k} q_{il} k_{jl}$ は $d_k$ 個の独立な積の和です。

$q_{il} k_{jl}$ の分散：$E[q_{il}^2 k_{jl}^2] = E[q_{il}^2] E[k_{jl}^2] = 1 \cdot 1 = 1$（平均 0 より共分散は 0）。

したがって

$$
\mathrm{Var}[S_{ij}] = \sum_{l=1}^{d_k} \mathrm{Var}[q_{il} k_{jl}] = d_k \cdot 1 = d_k
$$

$S_{ij}$ の標準偏差は $\sqrt{d_k}$ です。$d_k = 64$ なら標準偏差は 8、$d_k = 128$ なら 11.3 です。

スケーリングなしでソフトマックスに入力すると、値が $\pm 3\sigma = \pm 3\sqrt{d_k}$ 程度に広がります。$d_k = 64$ なら $\pm 24$ 程度になり、ソフトマックスはほぼ one-hot に飽和します。

ソフトマックスが飽和すると、$\frac{\partial L}{\partial S_{ij}} \approx 0$ となり、勾配が流れにくくなります（**勾配消失**）。

$\sqrt{d_k}$ で割ると $S'_{ij}$ の分散は

$$
\mathrm{Var}[S'_{ij}] = \mathrm{Var}\left[\frac{S_{ij}}{\sqrt{d_k}}\right] = \frac{d_k}{d_k} = 1
$$

となり、ソフトマックスの入力が適度なスケールに保たれます。

### 2.3 ステップ3：ソフトマックス

$$
A = \mathrm{softmax}(S') \in \mathbb{R}^{n \times n}
$$

$A_{ij}$ は「トークン $i$ がトークン $j$ に払う注意の重み」です。

**性質**：
- $A_{ij} \geq 0$（非負）
- $\sum_{j=1}^{n} A_{ij} = 1$（各行が確率分布）
- $A_{ij} > A_{ik} \Leftrightarrow S'_{ij} > S'_{ik}$（順序保存）

### 2.4 ステップ4：Value の重み付き和

$$
O = AV \in \mathbb{R}^{n \times d_v}
$$

出力の第 $i$ トークンは

$$
\mathbf{o}_i = \sum_{j=1}^{n} A_{ij} \mathbf{v}_j
$$

これは「トークン $i$ が文脈中の各トークン $j$ の情報 $\mathbf{v}_j$ を、注意重み $A_{ij}$ で重み付けして集約した結果」です。

**shape の確認**：$A \in \mathbb{R}^{n \times n}$、$V \in \mathbb{R}^{n \times d_v}$ なので $O \in \mathbb{R}^{n \times d_v}$。


## 3. 完全な数値例

### 3.1 3トークン・2次元の例

$$
Q = K = V = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}
$$

$d_k = 2$、$\sqrt{d_k} = \sqrt{2} \approx 1.414$。

**ステップ1**：スコア行列

$$
S = QK^\top = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix}
$$

**ステップ2**：スケーリング

$$
S' = \frac{S}{\sqrt{2}} = \begin{bmatrix} 0.707 & 0 & 0.707 \\ 0 & 0.707 & 0.707 \\ 0.707 & 0.707 & 1.414 \end{bmatrix}
$$

**ステップ3**：ソフトマックス（行ごと）

1行目：$\mathrm{softmax}([0.707, 0, 0.707])$

$e^{0.707} = 2.028$、$e^0 = 1$、和 $= 2.028 + 1 + 2.028 = 5.056$

$A_{1,:} = [2.028/5.056, 1/5.056, 2.028/5.056] = [0.401, 0.198, 0.401]$

同様に計算すると

$$
A \approx \begin{bmatrix} 0.401 & 0.198 & 0.401 \\ 0.198 & 0.401 & 0.401 \\ 0.250 & 0.250 & 0.500 \end{bmatrix}
$$

各行の和は 1 です。

**ステップ4**：Value の重み付き和

$$
\mathbf{o}_1 = 0.401 \begin{bmatrix} 1 \\ 0 \end{bmatrix} + 0.198 \begin{bmatrix} 0 \\ 1 \end{bmatrix} + 0.401 \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0.802 \\ 0.599 \end{bmatrix}
$$

同様に

$$
O \approx \begin{bmatrix} 0.802 & 0.599 \\ 0.599 & 0.802 \\ 0.750 & 0.750 \end{bmatrix}
$$

トークン 3（$[1, 1]$）は自分自身に最も強く注意し（$A_{33} = 0.5$）、トークン 1 と 2 も等しく参照しています。

```python
import torch
import torch.nn.functional as F
import math

Q = K = V = torch.tensor([[1.0, 0.0],
                            [0.0, 1.0],
                            [1.0, 1.0]])
d_k = Q.size(-1)

# 手計算と一致することを確認
S = Q @ K.T
expected_S = torch.tensor([[1., 0., 1.],
                           [0., 1., 1.],
                           [1., 1., 2.]])
assert torch.allclose(S, expected_S)

S_scaled = S / math.sqrt(d_k)
A = F.softmax(S_scaled, dim=-1)

# 各行の和が1
assert torch.allclose(A.sum(dim=-1), torch.ones(3))

O = A @ V
print(f"Attention 出力:\n{O}")
```


## 4. Multi-Head Attention

### 4.1 動機

1つの Attention は「1種類の類似度」を測ります。しかし、トークン間の関係は多様です。

- 構文的関係：「主語 → 動詞」の依存
- 照応関係：「彼 → 太郎」の共参照
- 意味的関係：「犬 → 動物」の包含
- 位置的関係：「隣接トークン」の近接

Multi-Head Attention は、複数の「注意ヘッド」に分けて並列に Attention を計算し、異なる種類の関係を同時に捉えます。

### 4.2 定式化

$d_{model}$ 次元の入力に対して、$H$ 個のヘッドを使います。各ヘッドは $d_k = d_{model} / H$、$d_v = d_{model} / H$ 次元を担当します。

各ヘッド $h = 1, \ldots, H$ に対して

$$
Q_h = X W_Q^{(h)}, \quad K_h = X W_K^{(h)}, \quad V_h = X W_V^{(h)}
$$

ここで $W_Q^{(h)} \in \mathbb{R}^{d_{model} \times d_k}$、$W_K^{(h)} \in \mathbb{R}^{d_{model} \times d_k}$、$W_V^{(h)} \in \mathbb{R}^{d_{model} \times d_v}$ です。

各ヘッドの出力

$$
\mathrm{head}_h = \mathrm{Attention}(Q_h, K_h, V_h) = \mathrm{softmax}\left(\frac{Q_h K_h^\top}{\sqrt{d_k}}\right) V_h \in \mathbb{R}^{n \times d_v}
$$

ヘッド出力を連結して、再度線形変換します。

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_H) W_O
$$

$W_O \in \mathbb{R}^{H d_v \times d_{model}}$ は出力変換行列です。

### 4.3 パラメータ数

| 行列 | shape | パラメータ数 |
|---|---|---|
| $W_Q^{(1..H)}$ | $H \times d_{model} \times d_k$ | $H \cdot d_{model} \cdot d_k = d_{model}^2$（$d_k = d_{model}/H$） |
| $W_K^{(1..H)}$ | $H \times d_{model} \times d_k$ | $d_{model}^2$ |
| $W_V^{(1..H)}$ | $H \times d_{model} \times d_v$ | $d_{model}^2$（$d_v = d_{model}/H$） |
| $W_O$ | $H d_v \times d_{model}$ | $d_{model}^2$ |
| **合計** | | **$4 d_{model}^2$** |

$d_{model} = 512$ なら $4 \times 512^2 = 1{,}048{,}576$ パラメータです。

### 4.4 ヘッドごとの役割の多様性

学習後の分析（Clark et al., 2019 など）により、異なるヘッドが異なる言語現象を捉えることが示されています。

- **構文ヘッド**：近接トークン（隣）に強い注意
- **代名詞ヘッド**：先行詞（「彼」→「太郎」）に注意
- **区切りヘッド**：句読点やセパレータに注意
- **稀ヘッド**：特定の依存関係に特化


## 5. 自己注意と交叉注意

### 5.1 自己注意（Self-Attention）

Query、Key、Value がすべて同じ入力 $X$ から生成されます。

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
$$

「同じ系列内のトークン同士が互いに参照し合う」メカニズムです。BERT のエンコーダや GPT のデコーダで使用されます。

### 5.2 交叉注意（Cross-Attention）

Query はデコーダの入力 $X_{dec}$ から、Key と Value はエンコーダの出力 $X_{enc}$ から生成されます。

$$
Q = X_{dec} W_Q, \quad K = X_{enc} W_K, \quad V = X_{enc} W_V
$$

「デコーダがエンコーダの情報を検索する」メカニズムです。機械翻訳の元の Transformer（Encoder-Decoder）で使用されます。

### 5.3 違いのまとめ

| | 自己注意 | 交叉注意 |
|---|---|---|
| Query の来源 | 入力系列自身 | 別系列（デコーダ） |
| Key/Value の来源 | 入力系列自身 | 別系列（エンコーダ） |
| 目的 | 系列内の関係を捉える | 系列間の対応を捉える |
| 使用例 | BERT, GPT | 機械翻訳の Transformer |

## 6. 因果マスク（Causal Mask）

### 6.1 デコーダでの制約

GPT などのデコーダは、次トークン予測を行います。トークン $i$ は未来のトークン $j > i$ を見てはいけません。

### 6.2 マスクの数学的定義

スコア行列に対して、未来方向を $-\infty$ に設定します。

$$
S'_{ij} = \begin{cases} \dfrac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} & (j \leq i) \\ -\infty & (j > i) \end{cases}
$$

ソフトマックスは $e^{-\infty} = 0$ なので

$$
A_{ij} = 0 \quad \text{for } j > i
$$

これは**下三角行列**の形になります。

### 6.3 数値例

3トークンの場合、マスク後の注意重みは

$$
A = \begin{bmatrix} A_{11} & 0 & 0 \\ A_{21} & A_{22} & 0 \\ A_{31} & A_{32} & A_{33} \end{bmatrix}
$$

各行の和は依然として 1 です。

```python
import torch
import torch.nn.functional as F
import math

n = 4
d_k = 8
Q = torch.randn(1, 1, n, d_k)
K = torch.randn(1, 1, n, d_k)
V = torch.randn(1, 1, n, d_k)

# 因果マスク（下三角）
causal_mask = torch.tril(torch.ones(n, n)).bool()

scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
scores_masked = scores.masked_fill(~causal_mask, float('-inf'))
A = F.softmax(scores_masked, dim=-1)

# 未来への重みが0
assert torch.all(A[0, 0].triu(diagonal=1) == 0)
# 各行の和が1
assert torch.allclose(A.sum(dim=-1), torch.ones(1, 1, n))

print("注意重み:\n", A[0, 0])
```


## 7. Attention の数学的性質

### 7.1 置換同変性（Permutation Equivariance）

入力トークンの順序を並べ替える行列を $P \in \{0, 1\}^{n \times n}$（直交行列、$P^\top P = I$）とします。

自己注意の出力は

$$
\mathrm{Attention}(PQ, PK, PV) = P \cdot \mathrm{Attention}(Q, K, V)
$$

**証明**：

$(PQ)(PK)^\top = PQ K^\top P^\top$ です。ソフトマックスは行ごとに適用されるので、$P$ による行の並べ替えは出力の行を同じ順序で並べ替えます。$PV$ も同様。したがって出力は $P$ で並べ替えられます。$\square$

この性質は「Attention はトークンの順序情報を持たない」ことを示しています。順序情報は位置エンコーディング（次章）で補います。

### 7.2 注意重みの解釈

$A_{ij}$ は「トークン $i$ の表現におけるトークン $j$ の寄与率」と解釈できます。

出力の第 $i$ トークンは

$$
\mathbf{o}_i = \sum_{j=1}^{n} A_{ij} \mathbf{v}_j = \sum_{j=1}^{n} A_{ij} (X W_V)_j
$$

$A_{ij}$ が大きいほど、トークン $j$ の情報が $\mathbf{o}_i$ に強く反映されます。

### 7.3 Attention の勾配

損失 $L$ に対する Attention の入力の勾配を考えます。

$O = \mathrm{softmax}(S') V$、$S' = QK^\top / \sqrt{d_k}$ とします。

$\frac{\partial L}{\partial V} = A^\top \frac{\partial L}{\partial O}$ は単純です。

$\frac{\partial L}{\partial Q}$ はより複雑です。$S'_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j / \sqrt{d_k}$ に対して

$$
\frac{\partial L}{\partial \mathbf{q}_i} = \frac{1}{\sqrt{d_k}} \sum_{j=1}^{n} \frac{\partial L}{\partial S'_{ij}} \mathbf{k}_j
$$

$\frac{\partial L}{\partial S'_{ij}}$ はソフトマックスの勾配（$A_{ij}(\frac{\partial L}{\partial \mathbf{o}_i} \cdot \mathbf{v}_j - \sum_k A_{ik} \frac{\partial L}{\partial \mathbf{o}_i} \cdot \mathbf{v}_k)$）です。


## 8. 計算量とメモリ

### 8.1 計算量の内訳

| 操作 | 計算量 | 説明 |
|---|---|---|
| $Q, K, V$ の生成 | $O(3 n \cdot d_{model}^2)$ | 線形変換 |
| $QK^\top$ | $O(n^2 d_k)$ | 行列積（各ヘッド） |
| ソフトマックス | $O(n^2)$ | 行ごと |
| $AV$ | $O(n^2 d_v)$ | 行列積（各ヘッド） |
| $H$ ヘッド分 | $O(H n^2 d_k) = O(n^2 d_{model})$ | $H d_k = d_{model}$ |
| 出力変換 $W_O$ | $O(n \cdot d_{model}^2)$ | 線形変換 |

**ボトルネック**：系列長 $n$ に対して $O(n^2)$ のスコア行列計算が支配的です。$n = 2048$ なら $n^2 \approx 400$ 万、$n = 32768$ なら $n^2 \approx 10$ 億です。

### 8.2 メモリ量

スコア行列 $S \in \mathbb{R}^{n \times n}$ は、$n = 2048$、float32 で $2048^2 \times 4 \approx 16$ MB、$n = 8192$ で $256$ MB です。バッチサイズ $B$ とヘッド数 $H$ を掛けるとさらに増大します。

### 8.3 効率化 Attention（概説）

$O(n^2)$ の計算量を改善する研究が多数あります。

**Sparse Attention**：遠距離トークンへの注意を間引く（Longformer、BigBird など）。

**Linear Attention**：ソフトマックスを核関数で近似し、$O(n^2)$ を $O(n)$ に削減（Katharopoulos et al., 2020）。

$$
\mathrm{sim}(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})
$$

とすると

$$
\mathrm{Attention}(Q, K, V)_i = \frac{\phi(\mathbf{q}_i)^\top \sum_j \phi(\mathbf{k}_j) \mathbf{v}_j^\top}{\phi(\mathbf{q}_i)^\top \sum_j \phi(\mathbf{k}_j)}
$$

分子の $\sum_j$ はすべての $i$ で共通なので、一度計算すれば $O(n)$ です。

**FlashAttention**：GPU の SRAM と HBM の間のメモリ移動を最小化することで、実効速度を向上（Dao et al., 2022）。アルゴリズムの漸近的計算量は変わりませんが、IO コストを劇的に削減します。


## 9. コードによる検証

### 9.1 スケーリング因子の効果

```python
import torch
import torch.nn.functional as F
import math

def compute_attention(Q, K, V, scale=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1)
    if scale:
        scores = scores / scale
    A = F.softmax(scores, dim=-1)
    return A, A @ V

# 大きな d_k でスケーリングの効果を確認
d_k = 128
n = 32
Q = torch.randn(1, 1, n, d_k)
K = torch.randn(1, 1, n, d_k)
V = torch.randn(1, 1, n, d_k)

# スケーリングなし
A_no_scale, _ = compute_attention(Q, K, V, scale=None)
max_prob_no_scale = A_no_scale.max(dim=-1)[0].mean()

# スケーリングあり
A_scaled, _ = compute_attention(Q, K, V, scale=math.sqrt(d_k))
max_prob_scaled = A_scaled.max(dim=-1)[0].mean()

print(f"スケーリングなし: 最大確率の平均 = {max_prob_no_scale:.4f}")
print(f"スケーリングあり: 最大確率の平均 = {max_prob_scaled:.4f}")
# スケーリングなしの方が one-hot に近い（飽和）
```

### 9.2 Multi-Head Attention の実装

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # 線形変換 + ヘッド分割
        # (B, n, d_model) -> (B, n, H, d_k) -> (B, H, n, d_k)
        Q = self.W_Q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        A = F.softmax(scores, dim=-1)
        out = A @ V  # (B, H, n, d_k)

        # ヘッド連結
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_O(out), A

# テスト
mha = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(2, 10, 512)  # (B, n, d_model)
out, attn = mha(x, x, x)
assert out.shape == x.shape
assert attn.shape == (2, 8, 10, 10)

# パラメータ数
params = sum(p.numel() for p in mha.parameters())
print(f"パラメータ数: {params:,}")
print(f"理論値: {4 * 512 * 512 + 4 * 512:,}")  # 重み + バイアス
```

### 9.3 注意重みの可視化

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math

# 簡単な文："The cat sat on the mat"
# 各単語をランダムな埋め込みで代替（実際は学習済み埋め込み）
torch.manual_seed(0)
n = 6
d_model = 64
X = torch.randn(1, n, d_model)

# 簡易的な Attention
W_Q = nn.Linear(d_model, d_model)
W_K = nn.Linear(d_model, d_model)
W_V = nn.Linear(d_model, d_model)

Q = W_Q(X)
K = W_K(X)
V = W_V(X)

d_k = d_model
scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
A = F.softmax(scores, dim=-1)[0]  # (n, n)

words = ['The', 'cat', 'sat', 'on', 'the', 'mat']

plt.figure(figsize=(8, 6))
plt.imshow(A.detach().numpy(), cmap='hot', interpolation='nearest')
plt.xticks(range(n), words, rotation=45)
plt.yticks(range(n), words)
plt.colorbar(label='Attention weight')
plt.title('Attention Weights (Random Initialization)')
plt.tight_layout()
plt.savefig('attention_heatmap.png', dpi=150)
plt.show()
```

### 9.4 自己注意 vs 交叉注意

```python
import torch
import torch.nn as nn

# 自己注意：Q, K, V が同じ入力から
self_attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
x = torch.randn(2, 5, 64)  # (B, n, d)
out_self, _ = self_attn(x, x, x)
assert out_self.shape == x.shape

# 交叉注意：Q がデコーダ入力、K, V がエンコーダ出力
cross_attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
x_dec = torch.randn(2, 3, 64)   # デコーダ系列
x_enc = torch.randn(2, 5, 64)   # エンコーダ系列
out_cross, _ = cross_attn(x_dec, x_enc, x_enc)
assert out_cross.shape == x_dec.shape

print(f"自己注意出力 shape: {out_self.shape}")
print(f"交叉注意出力 shape: {out_cross.shape}")
```

## 10. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| Query | 「知りたいこと」の表現 | 検索の問い合わせ |
| Key | 「持っている情報の索引」 | 検索の索引 |
| Value | 「実際の情報内容」 | 検索の結果 |
| 内積 $QK^\top$ | 類似度の測定 | 方向の近さを反映 |
| $\sqrt{d_k}$ スケーリング | 分散の正規化 | ソフトマックス飽和の防止 |
| ソフトマックス | 類似度 → 確率分布 | 重みの正規化 |
| $AV$ | 重み付き和 | 情報の集約 |
| Multi-Head | 複数の関係を並列に捉える | 表現の多様性 |
| 因果マスク | 未来情報の遮断 | デコーダの制約 |
| 自己注意 | 系列内の関係 | BERT, GPT |
| 交叉注意 | 系列間の対応 | 機械翻訳 |
| $O(n^2)$ 計算量 | 系列長の2乗 | 長文処理の課題 |


## 演習問題

### 問1（手計算）：Attention の完全計算

$$
Q = K = V = \begin{bmatrix} 2 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}
$$

$d_k = 2$ とする。$S = QK^\top$、$S' = S / \sqrt{d_k}$、$A = \mathrm{softmax}(S')$、$O = AV$ を順に計算せよ。$e^{0.707} \approx 2.028$、$e^{1.414} \approx 4.113$、$e^{2.121} \approx 8.340$ を使用してよい。

### 問2（手計算）：スケーリングの効果

$d_k = 64$ とする。$Q$ と $K$ の各成分が独立に $\mathcal{N}(0, 1)$ から生成されたとき、$S_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j$ の分散はいくつか。$S'_{ij} = S_{ij} / \sqrt{d_k}$ の分散はいくつか。$S_{ij} = 15$ のとき、スケーリングなし/ありのソフトマックス確率を比較せよ（1つの $j$ について、他は $-\infty$ と仮定）。

### 問3（手計算）：Multi-Head Attention の shape

$d_{model} = 768$、$H = 12$、系列長 $n = 128$、バッチサイズ $B = 4$ のとき、以下の shape を答えよ。

1. $W_Q^{(h)}$ の shape
2. $Q_h$ の shape
3. スコア行列 $S_h$ の shape
4. 注意重み $A_h$ の shape
5. $\mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_H)$ の shape
6. 最終出力の shape

### 問4（手計算）：因果マスク

系列長 $n = 4$ の因果マスク行列 $M$（$M_{ij} = 1$ if $j \leq i$ else 0）を書け。スコア行列 $S' \in \mathbb{R}^{4 \times 4}$ に適用した後のソフトマックスの出力の形を説明せよ。

### 問5（コード）：スケーリングの効果の実証

$d_k \in \{8, 32, 128, 512\}$、系列長 $n = 64$ でランダムな $Q, K$ を生成し、スケーリングなし/ありの注意重みの最大値の平均を比較せよ。$d_k$ が増加するにつれてスケーリングなしの最大値が 1 に近づくことを示せ。

### 問6（コード）：Multi-Head Attention の実装

`MultiHeadAttention` クラスを実装し、$d_{model} = 256$、$H = 8$、$n = 32$、$B = 2$ でテストせよ。パラメータ数が $4 d_{model}^2 + 4 d_{model}$（バイアス込み）であることを確認せよ。

### 問7（コード）：注意重みの可視化

6トークンの系列で、トークン 0 がトークン 3 に強く注意するように人工的な $Q, K$ を設計せよ（$\mathbf{q}_0 \cdot \mathbf{k}_3 \gg \mathbf{q}_0 \cdot \mathbf{k}_j$ for $j \neq 3$）。注意重みのヒートマップを描き、$A_{0,3} \approx 1$ となることを確認せよ。

### 問8（理論）：置換同変性の証明

並べ替え行列 $P \in \{0, 1\}^{n \times n}$（$P^\top P = I$）に対して、$\mathrm{Attention}(PQ, PK, PV) = P \cdot \mathrm{Attention}(Q, K, V)$ を証明せよ。ソフトマックスの行ごとの適用に注目せよ。

### 問9（理論）：Attention の勾配

$O = AV$、$A = \mathrm{softmax}(S')$、$S' = QK^\top / \sqrt{d_k}$ のとき、$\frac{\partial L}{\partial Q}$ を $A$、$\frac{\partial L}{\partial O}$、$K$ で表せ。ヒント：ソフトマックスの勾配は $\frac{\partial L}{\partial S'_{ij}} = A_{ij}(\frac{\partial L}{\partial \mathbf{o}_i} \cdot \mathbf{v}_j - \sum_k A_{ik} \frac{\partial L}{\partial \mathbf{o}_i} \cdot \mathbf{v}_k)$ です。

### 問10（応用）：計算量の比較

系列長 $n \in \{512, 1024, 2048, 4096, 8192\}$、$d_{model} = 1024$、$H = 16$、バッチサイズ $B = 8$ のとき、Attention のスコア行列計算（$QK^\top$）の FLOPs とメモリ使用量（float32）を計算せよ。$O(n^2)$ の増加を表で示せ。

## 解答

### 問1

$QK^\top = \begin{bmatrix} 4 & 0 & 2 \\ 0 & 1 & 1 \\ 2 & 1 & 2 \end{bmatrix}$

$S' = \frac{1}{\sqrt{2}} \begin{bmatrix} 4 & 0 & 2 \\ 0 & 1 & 1 \\ 2 & 1 & 2 \end{bmatrix} = \begin{bmatrix} 2.828 & 0 & 1.414 \\ 0 & 0.707 & 0.707 \\ 1.414 & 0.707 & 1.414 \end{bmatrix}$

1行目：$e^{2.828} \approx 16.92$、$e^0 = 1$、$e^{1.414} \approx 4.113$、和 $= 22.033$

$A_{1,:} = [16.92/22.033, 1/22.033, 4.113/22.033] = [0.768, 0.045, 0.187]$

同様に

$A_{2,:} = [0, 0.5, 0.5]$（$e^0 = e^0$ なので等分）

3行目：$e^{1.414} = 4.113$、$e^{0.707} = 2.028$、和 $= 10.254$

$A_{3,:} = [4.113/10.254, 2.028/10.254, 4.113/10.254] = [0.401, 0.198, 0.401]$

$$
A \approx \begin{bmatrix} 0.768 & 0.045 & 0.187 \\ 0 & 0.5 & 0.5 \\ 0.401 & 0.198 & 0.401 \end{bmatrix}
$$

$O = AV$：

$\mathbf{o}_1 = 0.768[2,0] + 0.045[0,1] + 0.187[1,1] = [1.723, 0.232]$

$\mathbf{o}_2 = 0[2,0] + 0.5[0,1] + 0.5[1,1] = [0.5, 1.0]$

$\mathbf{o}_3 = 0.401[2,0] + 0.198[0,1] + 0.401[1,1] = [1.203, 0.599]$

```python
import torch
import torch.nn.functional as F
import math

Q = K = V = torch.tensor([[2., 0.], [0., 1.], [1., 1.]])
d_k = 2
S = Q @ K.T
S_scaled = S / math.sqrt(d_k)
A = F.softmax(S_scaled, dim=-1)
O = A @ V
print(f"A =\n{A}")
print(f"O =\n{O}")
```

### 問2

$\mathrm{Var}[S_{ij}] = d_k = 64$。$\mathrm{Var}[S'_{ij}] = 64 / 64 = 1$。

スケーリングなし：$S_{ij} = 15$、他 $-\infty$ なら $A_{ij} = 1$（完全飽和）。

スケーリングあり：$S'_{ij} = 15 / 8 = 1.875$、他 $-\infty$ なら $A_{ij} = 1$（やはり飽和）。

ただし、実際には「他の $j$ も有限の値」を持つため、スケーリングなしでは $S_{ij} = 15$ が他の $S_{ik} \approx 0$ と比べて極端に大きく、$A_{ij} \approx 1$。スケーリングありでは $S'_{ij} = 1.875$、他の $S'_{ik} \approx 0$ なので $A_{ij} = e^{1.875} / (e^{1.875} + (n-1)e^0) \approx 0.87$（$n=64$ のとき）。

```python
import torch
import torch.nn.functional as F
import math

d_k = 64
n = 64
scores = torch.zeros(1, n)
scores[0, 0] = 15.0

# スケーリングなし
A_no = F.softmax(scores, dim=-1)

# スケーリングあり
scores_scaled = scores.clone()
scores_scaled[0, 0] = 15.0 / math.sqrt(d_k)
A_yes = F.softmax(scores_scaled, dim=-1)

print(f"スケーリングなし: A[0,0] = {A_no[0,0]:.4f}")
print(f"スケーリングあり: A[0,0] = {A_yes[0,0]:.4f}")
```

### 問3

1. $W_Q^{(h)} \in \mathbb{R}^{768 \times 64}$（$d_k = 768/12 = 64$）
2. $Q_h \in \mathbb{R}^{4 \times 128 \times 64}$（$B=4$、$n=128$）
3. $S_h \in \mathbb{R}^{4 \times 12 \times 128 \times 128$（バッチ・ヘッドを含む）
4. $A_h \in \mathbb{R}^{4 \times 12 \times 128 \times 128$}
5. $\mathrm{Concat} \in \mathbb{R}^{4 \times 128 \times 768$}
6. 最終出力 $\in \mathbb{R}^{4 \times 128 \times 768$}

### 問4

因果マスク：

$$
M = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 \end{bmatrix}
$$

適用後の注意重みは下三角行列：

$$
A = \begin{bmatrix} A_{11} & 0 & 0 & 0 \\ A_{21} & A_{22} & 0 & 0 \\ A_{31} & A_{32} & A_{33} & 0 \\ A_{41} & A_{42} & A_{43} & A_{44} \end{bmatrix}
$$

各行の和は 1。

### 問5

```python
import torch
import torch.nn.functional as F
import math

d_k_values = [8, 32, 128, 512]
n = 64

for d_k in d_k_values:
    Q = torch.randn(100, n, d_k)
    K = torch.randn(100, n, d_k)

    # スケーリングなし
    scores = Q @ K.transpose(-2, -1)
    A_no = F.softmax(scores, dim=-1)
    max_no = A_no.max(dim=-1)[0].mean()

    # スケーリングあり
    scores_scaled = scores / math.sqrt(d_k)
    A_yes = F.softmax(scores_scaled, dim=-1)
    max_yes = A_yes.max(dim=-1)[0].mean()

    print(f"d_k={d_k:3d}: スケーリングなし={max_no:.4f}, あり={max_yes:.4f}")
```

### 問6

```python
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        Q = self.W_Q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        A = F.softmax(scores, dim=-1)
        out = A @ V
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_O(out)

mha = MultiHeadAttention(d_model=256, num_heads=8)
x = torch.randn(2, 32, 256)
out = mha(x, x, x)
assert out.shape == (2, 32, 256)

params = sum(p.numel() for p in mha.parameters())
expected = 4 * 256 * 256 + 4 * 256  # 重み + バイアス
print(f"パラメータ数: {params:,}")
print(f"期待値: {expected:,}")
assert params == expected
```

### 問7

```python
import torch
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt

n = 6
d_k = 16

# q_0 と k_3 を強く一致させる
Q = torch.zeros(1, n, d_k)
K = torch.zeros(1, n, d_k)

Q[0, 0, 0] = 5.0   # q_0 の第0成分
K[0, 3, 0] = 5.0   # k_3 の第0成分

# 他の成分は小さなランダム値
Q[0, :, 1:] = torch.randn(n, d_k - 1) * 0.1
K[0, :, 1:] = torch.randn(n, d_k - 1) * 0.1

scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
A = F.softmax(scores, dim=-1)[0]

print(f"A[0] = {A[0]}")
assert A[0, 3] > 0.9

plt.figure(figsize=(8, 2))
plt.imshow(A[0].unsqueeze(0).numpy(), cmap='hot', aspect='auto')
plt.colorbar(label='Attention weight')
plt.xticks(range(n), [f'tok{i}' for i in range(n)])
plt.yticks([])
plt.title('Token 0 Attention Distribution')
plt.tight_layout()
plt.savefig('token0_attention.png', dpi=150)
plt.show()
```

### 問8

$(PQ)(PK)^\top = PQ K^\top P^\top$ です。

ソフトマックスは行ごとに適用されるので、$P$ による行の並べ替えは、ソフトマックスの入力の行を同じ順序で並べ替えます。ソフトマックスの出力の各行は独立に計算されるので、出力の行も $P$ で並べ替えられます。

$PV$ も行が $P$ で並べ替えられます。

$A(PQ, PK) = P \cdot A(Q, K)$（$A$ はソフトマックス後の重み行列）とすると

$\mathrm{Attention}(PQ, PK, PV) = A(PQ, PK) \cdot PV = P \cdot A(Q, K) \cdot P^\top \cdot P \cdot V = P \cdot A(Q, K) \cdot V = P \cdot \mathrm{Attention}(Q, K, V)$

$\square$

### 問9

$\frac{\partial L}{\partial S'_{ij}} = A_{ij}(\mathbf{g}_i \cdot \mathbf{v}_j - \sum_k A_{ik} \mathbf{g}_i \cdot \mathbf{v}_k)$ ここで $\mathbf{g}_i = \frac{\partial L}{\partial \mathbf{o}_i}$ です。

$\mathbf{q}_i$ に対する勾配は

$$
\frac{\partial L}{\partial \mathbf{q}_i} = \frac{1}{\sqrt{d_k}} \sum_j \frac{\partial L}{\partial S'_{ij}} \mathbf{k}_j = \frac{1}{\sqrt{d_k}} \sum_j A_{ij}(\mathbf{g}_i \cdot \mathbf{v}_j - \sum_k A_{ik} \mathbf{g}_i \cdot \mathbf{v}_k) \mathbf{k}_j
$$

$\sum_j A_{ij} = 1$ より $\sum_j A_{ij} c = c$（$c$ は $j$ に依存しない定数）なので

$$
\frac{\partial L}{\partial \mathbf{q}_i} = \frac{1}{\sqrt{d_k}} \left[\sum_j A_{ij}(\mathbf{g}_i \cdot \mathbf{v}_j)\mathbf{k}_j - (\sum_k A_{ik} \mathbf{g}_i \cdot \mathbf{v}_k)(\sum_j A_{ij} \mathbf{k}_j)\right]
$$

### 問10

スコア行列 $S \in \mathbb{R}^{B \times H \times n \times n}$ の計算：$Q \in \mathbb{R}^{B \times H \times n \times d_k}$、$K^\top \in \mathbb{R}^{B \times H \times d_k \times n}$ なので、行列積の FLOPs は $B \cdot H \cdot n \cdot n \cdot d_k = B \cdot n^2 \cdot d_{model}$（$H d_k = d_{model}$）。

メモリ：$B \cdot H \cdot n \cdot n \times 4$ bytes（float32）。

| $n$ | FLOPs | メモリ（float32） |
|---:|---:|---:|
| 512 | $4 \times 512^2 \times 1024 = 1.07 \times 10^9$ | $4 \times 16 \times 512^2 \times 4 = 67.1$ MB |
| 1024 | $4.29 \times 10^9$ | 268.4 MB |
| 2048 | $1.72 \times 10^{10}$ | 1.07 GB |
| 4096 | $6.87 \times 10^{10}$ | 4.29 GB |
| 8192 | $2.75 \times 10^{11}$ | 17.2 GB |

```python
import math

B, H, d_model = 8, 16, 1024
d_k = d_model // H

print(f"{'n':>6} | {'FLOPs (B)':>12} | {'Memory (GB)':>12}")
print("-" * 40)
for n in [512, 1024, 2048, 4096, 8192]:
    flops = B * H * n * n * d_k / 1e9
    memory = B * H * n * n * 4 / (1024**3)
    print(f"{n:>6} | {flops:>12.2f} | {memory:>12.2f}")
```


