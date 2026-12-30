---
title: "位置エンコーディングとRoPE ― 回転で位置を表す"
---

> LLMを支える数学入門 第11章（拡張版）
> 前提知識：第2章「ベクトルと行列」、第4章「内積と類似度」、第9章「Attentionの数式」

## 1. なぜ位置情報が必要か

### 1.1 Attention の順序不変性

Attention メカニズムは**置換同変（Permutation Equivariant）**です。入力トークンの順序を並べ替えても、出力も同じ順序で並べ替えられるだけです。

**具体例**：「犬が人を噛んだ」と「人が犬を噛んだ」

トークン集合は同じです。Attention はトークン間の関係を計算しますが、トークンの「順序」を直接知る手段がありません。

**形式的証明**：

並べ替え行列 $P \in \{0, 1\}^{n \times n}$（$P^\top P = I$）に対して、自己注意は

$$
\mathrm{Attention}(PXW_Q, PXW_K, PXW_V) = P \cdot \mathrm{Attention}(XW_Q, XW_K, XW_V)
$$

となります（第9章で証明済み）。つまり、トークンの順序が入れ替わっても、出力の順序だけが入れ替わり、各トークンの表現自体は変化しません。

このため、トークンの位置を明示的にエンコードする必要があります。

### 1.2 位置情報の役割

位置エンコーディング $\mathrm{PE}(pos)$ は、トークンの位置 $pos$ をベクトルとして表現し、トークン埋め込みに加算または結合します。

**加算型**：$\mathbf{x}'_{pos} = \mathbf{x}_{pos} + \mathrm{PE}(pos)$（Sinusoidal、RoPE）

**結合型**：$\mathbf{x}'_{pos} = [\mathbf{x}_{pos}; \mathrm{PE}(pos)]$（一部のモデル）

位置情報が加わることで、Attention のスコア $S_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j$ に「位置 $i$ と位置 $j$ の関係」が反映されます。


## 2. 学習可能な位置埋め込み（Learnable Positional Embedding）

### 2.1 定式化

最大系列長 $L$ に対して、各位置 $pos = 0, 1, \ldots, L-1$ に独立したベクトル $\mathbf{p}_{pos} \in \mathbb{R}^{d_{model}}$ を学習します。

$$
\mathbf{x}'_{pos} = \mathbf{x}_{pos} + \mathbf{p}_{pos}
$$

$\mathbf{p}_{pos}$ は学習可能なパラメータで、$L \times d_{model}$ 行列として実装されます。

### 2.2 利点と欠点

**利点**：
- シンプルな実装
- データから最適な位置表現を学習できる

**欠点**：
- 学習時の最大長 $L$ を超える系列に対して汎化しない（外挿が困難）
- パラメータ数が $L \cdot d_{model}$ で、$L$ が大きいと増大

**具体例**：$L = 2048$、$d_{model} = 4096$ のとき

$$
L \cdot d_{model} = 2048 \times 4096 = 8{,}388{,}608 \text{ パラメータ}
$$

これはモデルの総パラメータの 0.1% 程度ですが、外挿の制約が大きな問題です。


## 3. Sinusoidal 位置エンコーディング

### 3.1 定式化

Sinusoidal 位置エンコーディング（Vaswani et al., 2017）は、位置 $pos$ と次元 $i$ に対して

$$
\mathrm{PE}(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
\mathrm{PE}(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

と定義されます。ここで $i = 0, 1, \ldots, d_{model}/2 - 1$ です。

### 3.2 波長の計算

各次元ペア $(2i, 2i+1)$ の波長は

$$
\lambda_i = 2\pi \cdot 10000^{2i/d_{model}}
$$

$i = 0$ のとき

$$
\lambda_0 = 2\pi \cdot 10000^0 = 2\pi \approx 6.28
$$

$i = d_{model}/2 - 1$ のとき

$$
\lambda_{d_{model}/2 - 1} = 2\pi \cdot 10000^{(d_{model}-2)/d_{model}} \approx 2\pi \cdot 10000 = 62831.9
$$

**具体例**：$d_{model} = 512$ のとき

| $i$ | $2i/d_{model}$ | $10000^{2i/d_{model}}$ | 波長 $\lambda_i$ |
|---:|---:|---:|---:|
| 0 | 0 | 1 | 6.28 |
| 64 | 0.25 | 10 | 62.8 |
| 128 | 0.5 | 100 | 628.3 |
| 192 | 0.75 | 1000 | 6283.2 |
| 255 | 0.996 | 9120 | 57299.6 |

低い次元は短い波長（位置の細かい変化に敏感）、高い次元は長い波長（位置の大きな変化を表現）です。

### 3.3 線形補間性質

Sinusoidal エンコーディングには重要な性質があります。

**性質**：位置 $pos + k$ のエンコーディングは、位置 $pos$ のエンコーディングの線形変換で表せる。

**証明（2次元の場合）**：

位置 $pos$ のエンコーディング：$[\sin(\omega pos), \cos(\omega pos)]$

位置 $pos + k$ のエンコーディング：$[\sin(\omega(pos+k)), \cos(\omega(pos+k))]$

加法定理より

$$
\sin(\omega(pos+k)) = \sin(\omega pos)\cos(\omega k) + \cos(\omega pos)\sin(\omega k)
$$

$$
\cos(\omega(pos+k)) = \cos(\omega pos)\cos(\omega k) - \sin(\omega pos)\sin(\omega k)
$$

行列形式で書くと

$$
\begin{bmatrix} \sin(\omega(pos+k)) \\ \cos(\omega(pos+k)) \end{bmatrix} = \begin{bmatrix} \cos(\omega k) & \sin(\omega k) \\ -\sin(\omega k) & \cos(\omega k) \end{bmatrix} \begin{bmatrix} \sin(\omega pos) \\ \cos(\omega pos) \end{bmatrix}
$$

これは**回転行列**です。したがって、位置 $pos + k$ のエンコーディングは位置 $pos$ のエンコーディングを角度 $\omega k$ 回転させたものです。$\square$

この性質により、モデルは「相対位置 $k$」を学習しやすくなります。

### 3.4 Sinusoidal vs 学習可能埋め込み

| 特性 | Sinusoidal | 学習可能埋め込み |
|---|---|---|
| パラメータ数 | 0（固定） | $L \cdot d_{model}$ |
| 外挿性 | ある程度可能 | 困難（$L$ を超えると性能低下） |
| 相対位置の学習 | 線形補間性質で容易 | データ依存 |
| 表現力 | 制限あり（固定パターン） | 高い（データから学習） |

## 4. RoPE（Rotary Positional Embedding）の基礎

### 4.1 動機

Sinusoidal エンコーディングはトークン埋め込みに加算されますが、Attention の内積 $S_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j$ において、位置情報がどのように影響するかが間接的です。

RoPE（Su et al., 2021）は、Query と Key ベクトルを**回転**させることで、内積に**相対位置**を直接組み込みます。

### 4.2 2次元での定式化

2次元ベクトル $\mathbf{x} = [x_1, x_2]$ を角度 $\theta$ 回転させる行列は

$$
R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
$$

位置 $m$ の Query と位置 $n$ の Key に対して

$$
\mathbf{q}_m = R(m\theta) \mathbf{q}, \quad \mathbf{k}_n = R(n\theta) \mathbf{k}
$$

### 4.3 回転行列の性質

**性質1：直交行列**

$$
R(\theta)^\top R(\theta) = I
$$

**証明**：

$$
R(\theta)^\top R(\theta) = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} = \begin{bmatrix} \cos^2\theta + \sin^2\theta & 0 \\ 0 & \cos^2\theta + \sin^2\theta \end{bmatrix} = I
$$

$\square$

この性質により、回転はベクトルのノルムを保存します。

**性質2：回転の合成**

$$
R(\alpha) R(\beta) = R(\alpha + \beta)
$$

**証明**：行列積を計算すると

$$
\begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix} \begin{bmatrix} \cos\beta & -\sin\beta \\ \sin\beta & \cos\beta \end{bmatrix} = \begin{bmatrix} \cos\alpha\cos\beta - \sin\alpha\sin\beta & -\cos\alpha\sin\beta - \sin\alpha\cos\beta \\ \sin\alpha\cos\beta + \cos\alpha\sin\beta & -\sin\alpha\sin\beta + \cos\alpha\cos\beta \end{bmatrix}
$$

加法定理より

$$
= \begin{bmatrix} \cos(\alpha+\beta) & -\sin(\alpha+\beta) \\ \sin(\alpha+\beta) & \cos(\alpha+\beta) \end{bmatrix} = R(\alpha + \beta)
$$

$\square$

**性質3：相対位置の表現**

$$
R(m\theta)^\top R(n\theta) = R((n-m)\theta)
$$

**証明**：

$R(m\theta)^\top R(n\theta) = R(-m\theta) R(n\theta) = R((n-m)\theta)$

$\square$

### 4.4 なぜ相対位置が現れるか（厳密導出）

RoPE を適用した Attention のスコアは

$$
S_{mn} = \mathbf{q}_m^\top \mathbf{k}_n = (R(m\theta)\mathbf{q})^\top (R(n\theta)\mathbf{k})
$$

$$
= \mathbf{q}^\top R(m\theta)^\top R(n\theta)\mathbf{k} = \mathbf{q}^\top R((n-m)\theta)\mathbf{k}
$$

2次元の場合、$\mathbf{q} = [q_1, q_2]$、$\mathbf{k} = [k_1, k_2]$ とすると

$$
S_{mn} = \begin{bmatrix} q_1 & q_2 \end{bmatrix} \begin{bmatrix} \cos((n-m)\theta) & -\sin((n-m)\theta) \\ \sin((n-m)\theta) & \cos((n-m)\theta) \end{bmatrix} \begin{bmatrix} k_1 \\ k_2 \end{bmatrix}
$$

$$
= q_1(k_1\cos((n-m)\theta) - k_2\sin((n-m)\theta)) + q_2(k_1\sin((n-m)\theta) + k_2\cos((n-m)\theta))
$$

$$
= (q_1 k_1 + q_2 k_2)\cos((n-m)\theta) + (q_2 k_1 - q_1 k_2)\sin((n-m)\theta)
$$

この式は**絶対位置 $m, n$ ではなく、相対位置 $n - m$ のみ**に依存します。

**具体例**：$\mathbf{q} = [1, 0]$、$\mathbf{k} = [1, 0]$、$\theta = 0.5$ のとき

| $n - m$ | $S_{mn}$ |
|---:|---:|
| 0 | $1 \cdot \cos(0) + 0 = 1$ |
| 1 | $1 \cdot \cos(0.5) + 0 = 0.878$ |
| 2 | $1 \cdot \cos(1.0) + 0 = 0.540$ |
| 3 | $1 \cdot \cos(1.5) + 0 = 0.071$ |

距離が増えるとスコアが減衰します。

## 5. 多次元への拡張

### 5.1 2次元ペアへの分割

$d_{model}$ 次元ベクトルを2次元ずつのペアに分割します。

$$
\mathbf{x} = [x_1, x_2, x_3, x_4, \ldots, x_{d_{model}-1}, x_{d_{model}}]
$$

各ペア $(x_{2i-1}, x_{2i})$ に異なる周波数 $\theta_i$ を割り当てます。

$$
\theta_i = 10000^{-2i/d_{model}} \quad (i = 0, 1, \ldots, d_{model}/2 - 1)
$$

### 5.2 ブロック対角行列としての表現

RoPE の回転行列は、$d_{model} \times d_{model}$ のブロック対角行列として書けます。

$$
R(\boldsymbol{\Theta}) = \begin{bmatrix} R(\theta_0) & & & \\ & R(\theta_1) & & \\ & & \ddots & \\ & & & R(\theta_{d_{model}/2-1}) \end{bmatrix}
$$

各 $R(\theta_i)$ は $2 \times 2$ の回転行列です。

### 5.3 多次元での相対位置の表現

位置 $m$ の Query と位置 $n$ の Key に対して

$$
S_{mn} = \mathbf{q}^\top R(\boldsymbol{\Theta})^{m\top} R(\boldsymbol{\Theta})^n \mathbf{k} = \mathbf{q}^\top R(\boldsymbol{\Theta})^{n-m} \mathbf{k}
$$

各ブロック $i$ について、相対位置 $n - m$ に対する寄与は

$$
S_{mn}^{(i)} = (q_{2i-1} k_{2i-1} + q_{2i} k_{2i})\cos((n-m)\theta_i) + (q_{2i} k_{2i-1} - q_{2i-1} k_{2i})\sin((n-m)\theta_i)
$$

全体のスコアは

$$
S_{mn} = \sum_{i=0}^{d_{model}/2 - 1} S_{mn}^{(i)}
$$

各次元ペアが異なる周波数 $\theta_i$ で相対位置をエンコードするため、多スケールな位置表現が得られます。

### 5.4 周波数の設計理由

$\theta_i = 10000^{-2i/d_{model}}$ は、Sinusoidal エンコーディングと同じ設計思想です。

- **低い $i$（低周波数）**：$\theta_i$ が大きく、短い距離の変化に敏感
- **高い $i$（高周波数）**：$\theta_i$ が小さく、長い距離の関係を表現

**具体例**：$d_{model} = 512$ のとき

| $i$ | $\theta_i$ | 意味 |
|---:|---:|---|
| 0 | 1.0000 | 位置1ずつの変化に敏感 |
| 64 | 0.1 | 位置10程度の変化に敏感 |
| 128 | 0.01 | 位置100程度の変化に敏感 |
| 192 | 0.001 | 位置1000程度の変化に敏感 |

## 6. RoPE の実装

### 6.1 効率的な実装

回転行列を明示的に構築するのは非効率です。実装では、要素ごとの積を使います。

ペア $(x_{2i-1}, x_{2i})$ に対して、角度 $\theta_i$ の回転は

$$
x'_{2i-1} = x_{2i-1}\cos(m\theta_i) - x_{2i}\sin(m\theta_i)
$$

$$
x'_{2i} = x_{2i}\cos(m\theta_i) + x_{2i-1}\sin(m\theta_i)
$$

これを「回転されていない部分」と「90度回転した部分」の和として書くと

$$
\begin{bmatrix} x'_{2i-1} \\ x'_{2i} \end{bmatrix} = \begin{bmatrix} x_{2i-1} \\ x_{2i} \end{bmatrix} \odot \begin{bmatrix} \cos(m\theta_i) \\ \cos(m\theta_i) \end{bmatrix} + \begin{bmatrix} -x_{2i} \\ x_{2i-1} \end{bmatrix} \odot \begin{bmatrix} \sin(m\theta_i) \\ \sin(m\theta_i) \end{bmatrix}
$$

### 6.2 コードによる実装

```python
import torch
import math

def precompute_rope_frequencies(d_model, max_len=2048, theta_base=10000.0):
    """RoPE の周波数を事前計算"""
    # dim // 2 個の周波数
    dim = d_model // 2
    freqs = 1.0 / (theta_base ** (torch.arange(0, dim).float() / dim))
    # 位置 x 周波数
    pos = torch.arange(max_len).float()
    freqs = torch.outer(pos, freqs)  # (max_len, dim)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(x, cos, sin):
    """
    x: (..., seq_len, d_model)
    cos, sin: (seq_len, d_model // 2)
    """
    # 偶数インデックスと奇数インデックスに分割
    x1 = x[..., ::2]   # (..., seq_len, dim//2)
    x2 = x[..., 1::2]  # (..., seq_len, dim//2)

    # 回転
    x_out1 = x1 * cos - x2 * sin
    x_out2 = x2 * cos + x1 * sin

    # 交互に結合
    return torch.stack([x_out1, x_out2], dim=-1).flatten(-2)

# テスト
d_model = 512
max_len = 2048
seq_len = 10

x = torch.randn(2, seq_len, d_model)  # (B, seq_len, d_model)
cos, sin = precompute_rope_frequencies(d_model, max_len)

# 位置 0〜seq_len-1 の周波数を使用
cos_slice = cos[:seq_len]  # (seq_len, dim)
sin_slice = sin[:seq_len]  # (seq_len, dim)

x_rotated = apply_rope(x, cos_slice, sin_slice)
assert x_rotated.shape == x.shape
```

### 6.3 回転の性質の検証

```python
import torch
import math

def rotation_matrix(theta):
    """2次元回転行列"""
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]])

# 性質1: 直交行列（ノルム保存）
theta = 0.7
R = rotation_matrix(theta)
x = torch.tensor([1.0, 0.0])
Rx = R @ x

assert torch.allclose(Rx.norm(), x.norm(), atol=1e-5)
print(f"回転前ノルム: {x.norm():.6f}")
print(f"回転後ノルム: {Rx.norm():.6f}")

# 性質2: 回転の合成
alpha, beta = 1.3, 2.1
R_alpha = rotation_matrix(alpha)
R_beta = rotation_matrix(beta)
R_sum = rotation_matrix(alpha + beta)

assert torch.allclose(R_alpha @ R_beta, R_sum, atol=1e-5)
print("R(alpha)R(beta) = R(alpha+beta): OK")

# 性質3: 相対位置の表現
m, n = 3, 7
theta = 0.5
R_m = rotation_matrix(m * theta)
R_n = rotation_matrix(n * theta)
R_nm = rotation_matrix((n - m) * theta)

assert torch.allclose(R_m.T @ R_n, R_nm, atol=1e-5)
print("R(m)^T R(n) = R(n-m): OK")
```

## 7. RoPE の相対位置の詳細解析

### 7.1 スコアの減衰特性

2次元の場合、$S_{mn} = \mathbf{q}^\top R((n-m)\theta)\mathbf{k}$ は、$\mathbf{q} = \mathbf{k} = [1, 0]$ のとき

$$
S_{mn} = \cos((n-m)\theta)
$$

相対距離 $|n - m|$ が増えると、$\cos$ は振動しますが、多次元で異なる周波数が重ね合わされることで、遠距離のスコアは平均的に小さくなります。

**具体例**：$d_{model} = 512$、$\mathbf{q}$ と $\mathbf{k}$ がランダム単位ベクトルのとき

```python
import torch
import math

def compute_rope_score(q, k, distance, theta_base=10000.0):
    """相対距離 distance における RoPE スコア"""
    d_model = q.shape[-1]
    dim = d_model // 2
    scores = 0
    for i in range(dim):
        theta_i = theta_base ** (-2 * i / d_model)
        angle = distance * theta_i
        q_2i = q[2*i]
        q_2i1 = q[2*i + 1]
        k_2i = k[2*i]
        k_2i1 = k[2*i + 1]
        score_i = (q_2i * k_2i + q_2i1 * k_2i1) * math.cos(angle) + \
                  (q_2i1 * k_2i - q_2i * k_2i1) * math.sin(angle)
        scores += score_i
    return scores

# ランダムな単位ベクトル
d_model = 512
torch.manual_seed(0)
q = torch.randn(d_model)
k = torch.randn(d_model)
q = q / q.norm()
k = k / k.norm()

for dist in [0, 1, 5, 10, 50, 100, 500]:
    score = compute_rope_score(q, k, dist)
    print(f"距離 {dist:4d}: スコア = {score:.4f}")
```

### 7.2 長距離依存の減衰

RoPE では、相対距離が増えると各周波数成分が異なる位相で振動するため、合計スコアは減衰します。これは「遠くのトークンへの注意が自然に弱まる」という性質を持ちます。

しかし、学習時の最大距離を超えると、減衰が過剰になり、長距離依存が捉えにくくなることがあります。これが RoPE スケーリングの動機です。

## 8. RoPE スケーリング（長文対応）

### 8.1 問題：学習時の長さを超えると性能が低下

学習時の最大長を $L_{train}$、推論時の長さを $L_{test} > L_{train}$ とします。

RoPE では、位置 $pos$ に対する回転角度は $pos \cdot \theta_i$ です。$pos > L_{train}$ のとき、角度 $pos \cdot \theta_i$ は学習時に経験した範囲を超えます。

特に高周波数成分（小さい $\theta_i$）では、角度が $2\pi$ を超えて複数回転し、学習時とは全く異なるパターンになります。

### 8.2 Position Interpolation

Position Interpolation（Chen et al., 2023）は、位置インデックスをスケーリングして学習範囲に収めます。

$$
pos' = pos \cdot \frac{L_{train}}{L_{test}}
$$

推論時の位置 $pos \in [0, L_{test})$ を $pos' \in [0, L_{train})$ に縮小します。

**例**：$L_{train} = 2048$、$L_{test} = 8192$ のとき

$$
pos' = pos \cdot \frac{2048}{8192} = pos \cdot 0.25
$$

位置 8192 は位置 2048 に相当、位置 4000 は位置 1000 に相当します。

### 8.3 NTK-aware スケーリング

NTK-aware スケーリング（bloc97, 2023）は、周波数のスケールを調整します。

基本アイデア：波長 $\lambda_i = 2\pi / \theta_i$ をスケーリング係数 $s$ で割ります。

$$
\theta'_i = \frac{\theta_i}{s}
$$

これにより、高周波数成分（短い波長）の影響を抑えつつ、低周波数成分（長い波長）は維持します。

**NTK-by-parts**：周波数帯域ごとに異なるスケーリングを適用します。

$$
\theta'_i = \begin{cases} \theta_i & (\lambda_i < \lambda_{threshold}) \\ \theta_i / s & (\lambda_i \geq \lambda_{threshold}) \end{cases}
$$

### 8.4 YaRN

YaRN（Peng et al., 2023）は、NTK-aware スケーリングに加えて、Attention の温度パラメータを調整します。

$$
S'_{mn} = \frac{S_{mn}}{\tau}
$$

$\tau > 1$ とすることで、ソフトマックスの分布を滑らかにし、長距離依存を維持します。

$$
\tau = \sqrt{\frac{1}{s} + \frac{L_{test} - L_{train}}{L_{train}}}
$$

### 8.5 スケーリング手法の比較

| 手法 | 原理 | 効果 |
|---|---|---|
| Position Interpolation | 位置インデックスを縮小 | シンプルだが高周波が劣化しやすい |
| NTK-aware | 周波数スケールを調整 | 高周波の劣化を緩和 |
| YaRN | 周波数スケール + 温度調整 | 長距離依存を維持しやすい |

## 9. 他の位置エンコーディング手法

### 9.1 ALiBi（Attention with Linear Biases）

ALiBi（Press et al., 2022）は、位置エンコーディングを加算せず、Attention のスコアに**距離に応じたペナルティ**を直接加えます。

$$
S'_{mn} = S_{mn} - c \cdot |m - n|
$$

$c$ は学習可能または固定の係数です。

**利点**：
- 外挿が自然（学習時の長さを超えても線形に減衰）
- 計算が単純（RoPE より軽い）

**欠点**：
- 相対位置の細かい表現が RoPE より制限される

### 9.2 絶対位置 vs 相対位置エンコーディング

| 方式 | 代表的手法 | 特徴 |
|---|---|---|
| 絶対位置加算 | Sinusoidal、学習可能埋め込み | 実装が簡単、相対位置は間接的 |
| 相対位置バイアス | ALiBi | スコアに直接距離ペナルティを加える |
| 回転型相対位置 | RoPE | 内積に相対位置を直接組み込む |

## 10. コードによる検証

### 10.1 Sinusoidal 位置エンコーディングの実装

```python
import torch
import math

def sinusoidal_pe(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * \
                         (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# テスト
pe = sinusoidal_pe(100, 512)
print(f"Shape: {pe.shape}")  # (100, 512)

# 位置0と位置1の相関
corr = torch.corrcoef(torch.stack([pe[0], pe[1], pe[10]]))[:3, :3]
print(f"位置0-1の相関: {corr[0,1]:.4f}")
print(f"位置0-10の相関: {corr[0,2]:.4f}")
```

### 10.2 RoPE の相対位置依存性の検証

```python
import torch
import math

def apply_rope_simple(x, pos, theta_base=10000.0):
    """簡易版 RoPE（バッチなし）"""
    d_model = x.shape[-1]
    dim = d_model // 2
    x_out = x.clone()
    for i in range(dim):
        theta_i = theta_base ** (-2 * i / d_model)
        angle = pos * theta_i
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x_2i = x[2*i]
        x_2i1 = x[2*i + 1]
        x_out[2*i] = x_2i * cos_a - x_2i1 * sin_a
        x_out[2*i + 1] = x_2i1 * cos_a + x_2i * sin_a
    return x_out

# 相対位置依存性の検証
d_model = 512
torch.manual_seed(0)
q = torch.randn(d_model)
k = torch.randn(d_model)

# 絶対位置 m=5, n=10 と m=0, n=5 は相対位置が同じ（5）
m1, n1 = 5, 10
m2, n2 = 0, 5

q_rot1 = apply_rope_simple(q, m1)
k_rot1 = apply_rope_simple(k, n1)
score1 = torch.dot(q_rot1, k_rot1)

q_rot2 = apply_rope_simple(q, m2)
k_rot2 = apply_rope_simple(k, n2)
score2 = torch.dot(q_rot2, k_rot2)

print(f"m={m1}, n={n1} のスコア: {score1:.4f}")
print(f"m={m2}, n={n2} のスコア: {score2:.4f}")
assert abs(score1 - score2) < 1e-3
print("相対位置依存性: OK")
```

### 10.3 Position Interpolation の効果

```python
import torch
import math
import matplotlib.pyplot as plt

def apply_rope_with_scale(x, pos, scale=1.0, theta_base=10000.0):
    """スケーリング付き RoPE"""
    d_model = x.shape[-1]
    dim = d_model // 2
    x_out = x.clone()
    for i in range(dim):
        theta_i = theta_base ** (-2 * i / d_model)
        angle = pos * theta_i / scale  # スケーリング
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x_2i = x[2*i]
        x_2i1 = x[2*i + 1]
        x_out[2*i] = x_2i * cos_a - x_2i1 * sin_a
        x_out[2*i + 1] = x_2i1 * cos_a + x_2i * sin_a
    return x_out

d_model = 512
torch.manual_seed(0)
q = torch.randn(d_model)
k = torch.randn(d_model)

L_train = 2048
L_test = 8192
scale = L_test / L_train  # 4

positions = list(range(0, L_test, 100))
scores_no_interp = []
scores_interp = []

for pos in positions:
    q_rot = apply_rope_with_scale(q, 0)
    k_rot_no = apply_rope_with_scale(k, pos)
    k_rot_interp = apply_rope_with_scale(k, pos, scale=scale)
    scores_no_interp.append(torch.dot(q_rot, k_rot_no).item())
    scores_interp.append(torch.dot(q_rot, k_rot_interp).item())

plt.figure(figsize=(10, 4))
plt.plot(positions, scores_no_interp, label='No Interpolation', alpha=0.7)
plt.plot(positions, scores_interp, label='Position Interpolation', alpha=0.7)
plt.axvline(L_train, color='red', linestyle='--', label=f'Training length ({L_train})')
plt.xlabel('Position')
plt.ylabel('Attention Score')
plt.legend()
plt.title('Position Interpolation Effect')
plt.grid(True, alpha=0.3)
plt.savefig('position_interpolation.png', dpi=150)
plt.show()
```

### 10.4 周波数ごとの波長の可視化

```python
import torch
import math
import matplotlib.pyplot as plt

d_model = 512
theta_base = 10000.0

# 各次元ペアの波長
i_vals = torch.arange(0, d_model // 2)
thetas = theta_base ** (-2 * i_vals / d_model)
wavelengths = 2 * math.pi / thetas

plt.figure(figsize=(10, 4))
plt.semilogy(i_vals.numpy(), wavelengths.numpy())
plt.xlabel('Dimension Pair Index $i$')
plt.ylabel('Wavelength (log scale)')
plt.title('RoPE Wavelengths per Dimension Pair')
plt.grid(True, alpha=0.3)
plt.savefig('rope_wavelengths.png', dpi=150)
plt.show()
```

---

## 11. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| Attention の順序不変性 | トークン順序を入れ替えても出力は入れ替えのみ | 位置情報が必要な理由 |
| 学習可能埋め込み | 位置ごとのベクトルを学習 | シンプルだが外挿が困難 |
| Sinusoidal | sin/cos で位置を符号化 | 線形補間性質で相対位置を学習しやすい |
| RoPE | Query/Key を回転させる | 内積に相対位置を直接組み込む |
| 回転行列の性質 | 直交行列、合成、相対位置表現 | RoPE の数学的基礎 |
| 多次元拡張 | 2次元ペアに異なる周波数 | 多スケールな位置表現 |
| RoPE スケーリング | 長文対応のための補正 | 長コンテキスト LLM に必須 |
| ALiBi | 距離に応じたスコアペナルティ | 外挿が自然 |

## 演習問題

### 問1（手計算）：回転行列の基本

ベクトル $\mathbf{x} = [1, 0]$ を角度 $\theta = \pi/4$（45度）回転させた結果を求めよ。また、回転後のノルムを計算せよ。

### 問2（手計算）：回転の合成

$R(\pi/6)$ と $R(\pi/3)$ の行列積を計算し、$R(\pi/2)$ と一致することを示せ。

### 問3（手計算）：RoPE の相対位置依存性

$\mathbf{q} = [1, 0]$、$\mathbf{k} = [0, 1]$、$\theta = 0.5$ のとき、相対距離 $d = n - m \in \{0, 1, 2, 3\}$ に対するスコア $S_{mn} = \mathbf{q}^\top R(d\theta)\mathbf{k}$ を計算せよ。

### 問4（手計算）：Sinusoidal の波長

$d_{model} = 512$、$\theta_{base} = 10000$ のとき、$i = 0, 128, 255$ に対する波長 $\lambda_i$ を計算せよ。

### 問5（手計算）：線形補間性質

$\mathrm{PE}(pos) = [\sin(\omega \cdot pos), \cos(\omega \cdot pos)]$ のとき、$\mathrm{PE}(pos + k)$ を $\mathrm{PE}(pos)$ と三角関数の線形結合で表せ。行列形式で書け。

### 問6（コード）：回転行列の性質検証

$R(\theta)^\top R(\theta) = I$、$R(\alpha)R(\beta) = R(\alpha+\beta)$、$R(m\theta)^\top R(n\theta) = R((n-m)\theta)$ を $\theta = 0.7$、$\alpha = 1.3$、$\beta = 2.1$、$m = 3$、$n = 7$ で assert により検証せよ。

### 問7（コード）：Sinusoidal 位置エンコーディングの実装

sinusoidal_pe 関数を実装し、位置 0, 1, 2, ..., 99 のエンコーディングを計算せよ。位置 pos と pos+1 の内積が pos に依存せずほぼ一定であることを確認せよ（cosine similarity の性質）。

### 問8（コード）：RoPE の距離減衰

ランダムな単位ベクトル $\mathbf{q}$、$\mathbf{k}$ に対して、相対距離 $d \in \{0, 1, 2, \ldots, 100\}$ での RoPE スコアを計算し、プロットせよ。距離が増加するとスコアが減衰することを確認せよ。

### 問9（理論）：RoPE の多次元での相対位置依存性

$d_{model}$ 次元の場合、$S_{mn} = \mathbf{q}^\top R(\boldsymbol{\Theta})^{n-m}\mathbf{k}$ が相対位置 $n-m$ のみに依存することを、ブロック対角行列の性質を使って証明せよ。

### 問10（応用）：Position Interpolation の数学的根拠

Position Interpolation で $pos' = pos \cdot L_{train} / L_{test}$ とする理由を、RoPE の回転角度 $pos \cdot \theta_i$ が学習範囲 $[0, L_{train} \cdot \theta_i]$ を超えないようにする、という観点から説明せよ。$L_{train} = 2048$、$L_{test} = 8192$、$\theta_i = 1$ のとき、補間前後の角度を比較せよ。

## 解答

### 問1

$$
R(\pi/4) = \begin{bmatrix} \cos(\pi/4) & -\sin(\pi/4) \\ \sin(\pi/4) & \cos(\pi/4) \end{bmatrix} = \begin{bmatrix} \frac{\sqrt{2}}{2} & -\frac{\sqrt{2}}{2} \\ \frac{\sqrt{2}}{2} & \frac{\sqrt{2}}{2} \end{bmatrix} \approx \begin{bmatrix} 0.707 & -0.707 \\ 0.707 & 0.707 \end{bmatrix}
$$

$$
R(\pi/4)\mathbf{x} = \begin{bmatrix} 0.707 & -0.707 \\ 0.707 & 0.707 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.707 \\ 0.707 \end{bmatrix}
$$

ノルム：$\sqrt{0.707^2 + 0.707^2} = \sqrt{0.5 + 0.5} = 1$（元のノルムと同じ）。

```python
import torch
import math

theta = math.pi / 4
R = torch.tensor([[math.cos(theta), -math.sin(theta)],
                  [math.sin(theta), math.cos(theta)]])
x = torch.tensor([1.0, 0.0])
Rx = R @ x
print(f"回転後: {Rx}")
print(f"ノルム: {Rx.norm():.6f}")
```

### 問2

$$
R(\pi/6) = \begin{bmatrix} \sqrt{3}/2 & -1/2 \\ 1/2 & \sqrt{3}/2 \end{bmatrix}, \quad R(\pi/3) = \begin{bmatrix} 1/2 & -\sqrt{3}/2 \\ \sqrt{3}/2 & 1/2 \end{bmatrix}
$$

$$
R(\pi/6)R(\pi/3) = \begin{bmatrix} \sqrt{3}/2 \cdot 1/2 - 1/2 \cdot \sqrt{3}/2 & \sqrt{3}/2 \cdot (-\sqrt{3}/2) - 1/2 \cdot 1/2 \\ 1/2 \cdot 1/2 + \sqrt{3}/2 \cdot \sqrt{3}/2 & 1/2 \cdot (-\sqrt{3}/2) + \sqrt{3}/2 \cdot 1/2 \end{bmatrix}
$$

$$
= \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} \cos(\pi/2) & -\sin(\pi/2) \\ \sin(\pi/2) & \cos(\pi/2) \end{bmatrix} = R(\pi/2)
$$

```python
import torch
import math

R_pi_6 = torch.tensor([[math.cos(math.pi/6), -math.sin(math.pi/6)],
                       [math.sin(math.pi/6), math.cos(math.pi/6)]])
R_pi_3 = torch.tensor([[math.cos(math.pi/3), -math.sin(math.pi/3)],
                       [math.sin(math.pi/3), math.cos(math.pi/3)]])
R_pi_2 = torch.tensor([[math.cos(math.pi/2), -math.sin(math.pi/2)],
                       [math.sin(math.pi/2), math.cos(math.pi/2)]])

assert torch.allclose(R_pi_6 @ R_pi_3, R_pi_2, atol=1e-5)
print("R(pi/6)R(pi/3) = R(pi/2): OK")
```

### 問3

$\mathbf{q} = [1, 0]$、$\mathbf{k} = [0, 1]$、$\theta = 0.5$

$$
S_{mn} = \mathbf{q}^\top R(d\theta)\mathbf{k} = \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} \cos(0.5d) & -\sin(0.5d) \\ \sin(0.5d) & \cos(0.5d) \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix}
$$

$$
= \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} -\sin(0.5d) \\ \cos(0.5d) \end{bmatrix} = -\sin(0.5d)
$$

| $d$ | $S_{mn}$ |
|---:|---:|
| 0 | 0 |
| 1 | $-\sin(0.5) = -0.479$ |
| 2 | $-\sin(1.0) = -0.841$ |
| 3 | $-\sin(1.5) = -0.997$ |

```python
import torch
import math

q = torch.tensor([1.0, 0.0])
k = torch.tensor([0.0, 1.0])
theta = 0.5

for d in range(4):
    R_d = torch.tensor([[math.cos(d*theta), -math.sin(d*theta)],
                        [math.sin(d*theta), math.cos(d*theta)]])
    score = q @ R_d @ k
    print(f"d={d}: スコア = {score:.4f}")
```

### 問4

波長 $\lambda_i = 2\pi \cdot 10000^{2i/d_{model}}$

$i = 0$：$\lambda_0 = 2\pi \cdot 10000^0 = 2\pi \approx 6.28$

$i = 128$：$\lambda_{128} = 2\pi \cdot 10000^{256/512} = 2\pi \cdot 10000^{0.5} = 2\pi \cdot 100 \approx 628.3$

$i = 255$：$\lambda_{255} = 2\pi \cdot 10000^{510/512} \approx 2\pi \cdot 10000^{0.996} \approx 2\pi \cdot 9120 \approx 57299.6$

```python
import torch
import math

d_model = 512
for i in [0, 128, 255]:
    wavelength = 2 * math.pi * (10000 ** (2 * i / d_model))
    print(f"i={i}: 波長 = {wavelength:.2f}")
```

### 問5

$\mathrm{PE}(pos) = [\sin(\omega \cdot pos), \cos(\omega \cdot pos)]$

加法定理より

$$
\sin(\omega(pos+k)) = \sin(\omega pos)\cos(\omega k) + \cos(\omega pos)\sin(\omega k)
$$

$$
\cos(\omega(pos+k)) = \cos(\omega pos)\cos(\omega k) - \sin(\omega pos)\sin(\omega k)
$$

行列形式

$$
\begin{bmatrix} \sin(\omega(pos+k)) \\ \cos(\omega(pos+k)) \end{bmatrix} = \begin{bmatrix} \cos(\omega k) & \sin(\omega k) \\ -\sin(\omega k) & \cos(\omega k) \end{bmatrix} \begin{bmatrix} \sin(\omega pos) \\ \cos(\omega pos) \end{bmatrix}
$$

これは回転行列 $R(\omega k)$ による回転です。

```python
import torch
import math

omega = 0.5
pos = 3
k = 2

pe_pos = torch.tensor([math.sin(omega * pos), math.cos(omega * pos)])
R_k = torch.tensor([[math.cos(omega * k), math.sin(omega * k)],
                    [-math.sin(omega * k), math.cos(omega * k)]])
pe_pos_k = R_k @ pe_pos
pe_direct = torch.tensor([math.sin(omega * (pos + k)), math.cos(omega * (pos + k))])

assert torch.allclose(pe_pos_k, pe_direct, atol=1e-5)
print("線形補間性質: OK")
```

### 問6

```python
import torch
import math

def rotation_matrix(theta):
    return torch.tensor([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])

theta = 0.7
alpha, beta = 1.3, 2.1
m, n = 3, 7

R = rotation_matrix(theta)
assert torch.allclose(R.T @ R, torch.eye(2), atol=1e-5)

R_alpha = rotation_matrix(alpha)
R_beta = rotation_matrix(beta)
assert torch.allclose(R_alpha @ R_beta, rotation_matrix(alpha + beta), atol=1e-5)

R_m = rotation_matrix(m * theta)
R_n = rotation_matrix(n * theta)
assert torch.allclose(R_m.T @ R_n, rotation_matrix((n - m) * theta), atol=1e-5)

print("すべての性質: OK")
```

### 問7

```python
import torch
import math

def sinusoidal_pe(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * \
                         (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

pe = sinusoidal_pe(100, 512)

# 位置 pos と pos+1 の cosine similarity
sims = []
for pos in range(99):
    sim = torch.nn.functional.cosine_similarity(pe[pos].unsqueeze(0),
                                                  pe[pos+1].unsqueeze(0))
    sims.append(sim.item())

print(f"平均 cosine similarity: {sum(sims)/len(sims):.4f}")
print(f"標準偏差: {torch.tensor(sims).std():.6f}")
```

### 問8

```python
import torch
import math
import matplotlib.pyplot as plt

def apply_rope_simple(x, pos, theta_base=10000.0):
    d_model = x.shape[-1]
    dim = d_model // 2
    x_out = x.clone()
    for i in range(dim):
        theta_i = theta_base ** (-2 * i / d_model)
        angle = pos * theta_i
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x_2i = x[2*i]
        x_2i1 = x[2*i + 1]
        x_out[2*i] = x_2i * cos_a - x_2i1 * sin_a
        x_out[2*i + 1] = x_2i1 * cos_a + x_2i * sin_a
    return x_out

d_model = 512
torch.manual_seed(0)
q = torch.randn(d_model)
k = torch.randn(d_model)
q = q / q.norm()
k = k / k.norm()

distances = list(range(0, 101))
scores = []
for d in distances:
    q_rot = apply_rope_simple(q, 0)
    k_rot = apply_rope_simple(k, d)
    scores.append(torch.dot(q_rot, k_rot).item())

plt.figure(figsize=(10, 4))
plt.plot(distances, scores)
plt.xlabel('Relative Distance')
plt.ylabel('Attention Score')
plt.title('RoPE Score Decay with Distance')
plt.grid(True, alpha=0.3)
plt.savefig('rope_decay.png', dpi=150)
plt.show()
```

### 問9

$R(\boldsymbol{\Theta})$ はブロック対角行列で、各ブロックは $R(\theta_i)$ です。

$R(\boldsymbol{\Theta})^m$ は各ブロックを $m$ 回適用したもので、$R(\theta_i)^m = R(m\theta_i)$ です。

したがって

$$
R(\boldsymbol{\Theta})^{m\top} R(\boldsymbol{\Theta})^n = R(-m\boldsymbol{\Theta}) R(n\boldsymbol{\Theta}) = R((n-m)\boldsymbol{\Theta})
$$

各ブロックが $R((n-m)\theta_i)$ なので、全体として $R(\boldsymbol{\Theta})^{n-m}$ です。

$$
S_{mn} = \mathbf{q}^\top R(\boldsymbol{\Theta})^{m\top} R(\boldsymbol{\Theta})^n \mathbf{k} = \mathbf{q}^\top R(\boldsymbol{\Theta})^{n-m} \mathbf{k}
$$

これは $n - m$ のみに依存します。$\square$

### 問10

RoPE の回転角度は $pos \cdot \theta_i$ です。$pos = L_{test}$ のとき、角度は $L_{test} \cdot \theta_i$ となり、学習範囲 $L_{train} \cdot \theta_i$ を超えます。

Position Interpolation で $pos' = pos \cdot L_{train} / L_{test}$ とすると

$$
pos' \cdot \theta_i = pos \cdot \frac{L_{train}}{L_{test}} \cdot \theta_i \leq L_{test} \cdot \frac{L_{train}}{L_{test}} \cdot \theta_i = L_{train} \cdot \theta_i
$$

したがって、回転角度は学習範囲内に収まります。

**具体例**：$L_{train} = 2048$、$L_{test} = 8192$、$\theta_i = 1$ のとき

補間前：位置 8192 の角度 $= 8192 \cdot 1 = 8192$（rad）$\approx 1303$ 回転

補間後：位置 $8192 \cdot 2048/8192 = 2048$ の角度 $= 2048 \cdot 1 = 2048$（rad）$\approx 326$ 回転

学習範囲は $2048 \cdot 1 = 2048$（rad）なので、補間後はちょうど学習範囲の上限に収まります。

```python
import math

L_train = 2048
L_test = 8192
theta_i = 1.0

pos = L_test
# 補間前
angle_before = pos * theta_i
# 補間後
pos_interp = pos * L_train / L_test
angle_after = pos_interp * theta_i
# 学習範囲
angle_train_max = L_train * theta_i

print(f"補間前の角度: {angle_before:.1f} rad ({angle_before/(2*math.pi):.1f} 回転)")
print(f"補間後の角度: {angle_after:.1f} rad ({angle_after/(2*math.pi):.1f} 回転)")
print(f"学習範囲: {angle_train_max:.1f} rad ({angle_train_max/(2*math.pi):.1f} 回転)")
```

