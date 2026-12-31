---
title: "付録 ― 学習ロードマップと次の一歩"
---

> LLMを支える数学入門 付録（拡張版）
> 本書全体のまとめと、さらなる学習のためのロードマップ

## 1. ここまでの全体振り返り

### 1.1 各章の核心を数学で整理

本書では、LLM を構成する数学的概念を部品ごとに見てきました。以下に、各章の核心となる数式とその役割を整理します。

| 章 | テーマ | 核心数式 | LLM での役割 |
|---:|---|---|---|
| 2 | ベクトル・行列 | $\mathbf{y} = W\mathbf{x}$ | 埋め込みと線形変換 |
| 3 | 埋め込み | $\mathbf{h} = E^\top \mathbf{e}_i$ | ID をベクトルに変換 |
| 4 | 内積と類似度 | $\mathbf{x} \cdot \mathbf{y} = \|\mathbf{x}\| \|\mathbf{y}\| \cos\theta$ | 類似度計算の基礎 |
| 5 | ソフトマックス | $\mathrm{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | 確率分布の生成 |
| 6 | 微分・勾配 | $w \leftarrow w - \eta \nabla L(w)$ | 学習の更新則 |
| 7 | 損失関数 | $L = -\log p(y)$ | 次トークン予ークン予測の損失 |
| 8 | FFN・活性化 | $W_2 \sigma(W_1 \mathbf{x})$ | 非線形な特徴変換 |
| 9 | Attention | $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$ | 文脈の参照と集約 |
| 10 | 位置エンコーディング | RoPE: 回転行列 $R(\theta)$ | 相対位置の表現 |
| 11 | 正規化 | $\frac{x - \mu}{\sigma}$ | 学習の安定化 |
| 12 | Transformerブロック | $\mathbf{y} = \mathbf{x} + f(\mathbf{x})$ | 勾配の直通道路 |
| 13 | 学習ループ | mask 付き CE・勾配クリップ | 実際のパラメータ更新 |
| 14 | 生成 | サンプリング・KVキャッシュ | 自回帰的な出力 |
| 15 | 評価 | $\mathrm{PPL} = \exp(\mathrm{CE})$ | モデルの性能測定 |

### 1.2 4つの大きな流れ

本書の数式は、以下の4つの流れに集約できます。

**流れ1：表現する（ベクトル化）**

$$
\text{トークン ID} \xrightarrow{E} \text{ベクトル} \xrightarrow{W} \text{変換されたベクトル}
$$

**流れ2：比較する（類似度と確率化）**

$$
\text{ベクトル} \xrightarrow{\text{内積}} \text{スコア} \xrightarrow{\text{softmax}} \text{確率}
$$

**流れ3：集約する（Attention）**

$$
\text{クエリ} + \text{キー} \xrightarrow{\text{類似度}} \text{重み} \xrightarrow{\text{値}} \text{集約表現}
$$

**流れ4：更新する（学習）**

$$
\text{損失} \xrightarrow{\text{微分}} \text{勾配} \xrightarrow{\text{降下法}} \text{パラメータ更新}
$$

## 2. 数学の基礎を固める

### 2.1 線形代数の核心

**行列とベクトルの乗法**：

$W \in \mathbb{R}^{m \times n}$、$\mathbf{x} \in \mathbb{R}^n$ のとき

$$
\mathbf{y} = W\mathbf{x}, \quad y_i = \sum_{j=1}^{n} W_{ij} x_j
$$

**具体例**：

$$
W = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \quad \mathbf{x} = \begin{bmatrix} 5 \\ 6 \end{bmatrix}
$$

$$
\mathbf{y} = \begin{bmatrix} 1 \times 5 + 2 \times 6 \\ 3 \times 5 + 4 \times 6 \end{bmatrix} = \begin{bmatrix} 17 \\ 39 \end{bmatrix}
$$

```python
import torch

W = torch.tensor([[1., 2.], [3., 4.]])
x = torch.tensor([5., 6.])
y = W @ x
print(f"W @ x = {y}")  # [17, 39]
```

**内積と類似度**：

$$
\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i = \|\mathbf{a}\| \|\mathbf{b}\| \cos\theta
$$

**具体例**：$\mathbf{a} = [1, 0]$、$\mathbf{b} = [\cos 60^\circ, \sin 60^\circ] = [0.5, 0.866]$

$$
\mathbf{a} \cdot \mathbf{b} = 1 \times 0.5 + 0 \times 0.866 = 0.5
$$

$$\|\mathbf{a}\| = 1, \quad \|\mathbf{b}\| = 1, \quad \cos\theta = 0.5 \quad \Rightarrow \quad \theta = 60^\circ$$

```python
import torch
import math

a = torch.tensor([1., 0.])
b = torch.tensor([0.5, 0.866])
dot = torch.dot(a, b)
norm_a = torch.norm(a)
norm_b = torch.norm(b)
cos_theta = dot / (norm_a * norm_b)
theta = math.degrees(math.acos(cos_theta))
print(f"内積: {dot:.4f}, 角度: {theta:.1f}°")
```

### 2.2 微分の核心

**偏微分**：$f(x, y) = x^2 y$ のとき

$$
\frac{\partial f}{\partial x} = 2xy, \quad \frac{\partial f}{\partial y} = x^2
$$

**具体例**：$(x, y) = (3, 2)$ のとき

$$
\frac{\partial f}{\partial x} = 2 \times 3 \times 2 = 12, \quad \frac{\partial f}{\partial y} = 3^2 = 9
$$

**連鎖律**：$z = f(y)$、$y = g(x)$ のとき

$$
\frac{dz}{dx} = \frac{dz}{dy} \cdot \frac{dy}{dx}
$$

**具体例**：$z = e^y$、$y = 2x$ のとき

$$
\frac{dz}{dx} = e^y \cdot 2 = 2e^{2x}
$$

$x = 1$ のとき：$\frac{dz}{dx} = 2e^2 \approx 14.78$

```python
import torch

x = torch.tensor(1., requires_grad=True)
y = 2 * x
z = torch.exp(y)
z.backward()
print(f"dz/dx at x=1: {x.grad:.4f}")  # 14.7781
```

### 2.3 確率と情報理論の核心

**エントロピー**：分布 $p = [0.5, 0.5]$ のとき

$$
H(p) = -(0.5 \log 0.5 + 0.5 \log 0.5) = \log 2 \approx 0.693
$$

**KL ダイバージェンス**：$p = [0.5, 0.5]$、$q = [0.9, 0.1]$ のとき

$$
\mathrm{KL}(p \| q) = 0.5 \log\frac{0.5}{0.9} + 0.5 \log\frac{0.5}{0.1} = 0.5 \times (-0.588) + 0.5 \times 1.609 = 0.511
$$

**交差エントロピー**：

$$
H(p, q) = H(p) + \mathrm{KL}(p \| q) = 0.693 + 0.511 = 1.204
$$

```python
import torch
import torch.nn.functional as F

p = torch.tensor([0.5, 0.5])
q = torch.tensor([0.9, 0.1])

H_p = -(p * torch.log(p)).sum()
KL_pq = (p * torch.log(p / q)).sum()
H_pq = -(p * torch.log(q)).sum()

print(f"H(p) = {H_p:.4f}")
print(f"KL(p||q) = {KL_pq:.4f}")
print(f"H(p,q) = {H_pq:.4f}")
print(f"H(p) + KL(p||q) = {H_p + KL_pq:.4f}")
```

## 3. 理解を深めるための学習順

### 3.1 ステップ1：手で計算する

まずは小さいサイズで手計算します。

**練習問題例**：

1. 2次元ベクトルの内積を手計算する
2. $2 \times 2$ 行列とベクトルの乗法を手計算する
3. 3要素のソフトマックスを電卓で計算する
4. 2変数関数 $f(x, y) = x^2 + xy$ の偏微分を計算する

**手計算の重要性**：

手計算で形がつかめると、コードの shape も追いやすくなります。また、バグの原因が「数式の理解不足」か「実装のミス」かを切り分けられます。

### 3.2 ステップ2：小さいコードで再現する

NumPy / PyTorch で最小実装を動かします。

**勾配降下法の最小例**：

```python
import torch

# f(x) = x^2 の最小化
x = torch.tensor(5.0, requires_grad=True)
lr = 0.1

for step in range(20):
    loss = x ** 2
    loss.backward()
    with torch.no_grad():
        x -= lr * x.grad
    x.grad.zero_()
    print(f"Step {step}: x = {x.item():.4f}, loss = {loss.item():.4f}")
```

**ソフトマックスの温度変化**：

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.1, -1.0])
for T in [0.3, 0.5, 1.0, 2.0]:
    p = F.softmax(z / T, dim=-1)
    entropy = -(p * torch.log(p + 1e-10)).sum()
    print(f"T={T}: p={p.numpy()}, H={entropy:.4f}")
```

**Attention スコアの計算**：

```python
import torch
import math

d_k = 4
q = torch.randn(1, d_k)
k = torch.randn(5, d_k)
scores = (q @ k.T) / math.sqrt(d_k)
print(f"Scores: {scores}")
weights = torch.softmax(scores, dim=-1)
print(f"Weights sum: {weights.sum():.4f}")
```

### 3.3 ステップ3：実際のモデル構造に対応づける

数式を読めるようになったら、Transformer 実装のどこに対応するかを確認します。

| PyTorch API | 対応する数式 | 章 |
|---|---|---|
| `nn.Linear` | $\mathbf{y} = W\mathbf{x} + \mathbf{b}$ | 第2章 |
| `F.softmax` | $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | 第5章 |
| `F.cross_entropy` | $-\log p(y)$ | 第7章 |
| `nn.LayerNorm` | $\frac{x - \mu}{\sigma}$ | 第11章 |
| `nn.TransformerEncoderLayer` | Pre-Norm ブロック全体 | 第12章 |

## 4. つまずきやすいポイントの詳細

### 4.1 記号の意味と shape

本書に登場する主要な記号を、意味と典型的な shape 付きで整理します。

| 記号 | 意味 | 典型的な shape / 単位 |
|---|---|---|
| $B$ | バッチサイズ | スカラー（例：8） |
| $n$（または $T$） | 系列長（トークン数） | スカラー（例：512） |
| $d$（$d_{model}$） | 隠れ状態の次元数 | スカラー（例：768） |
| $d_k, d_v$ | Key / Value のヘッドごとの次元 | スカラー（例：64） |
| $h$ | ヘッド数 | スカラー（例：12） |
| $L$ | 層数（ブロック数） | スカラー（例：12） |
| $\|V\|$ | 語彙数 | スカラー（例：50257） |
| $\mathbf{x}, \mathbf{h}$ | 入力・隠れ状態ベクトル | $(B, n, d)$ |
| $W$ | 重み行列 | 行列（例：$(d, d)$） |
| $E$ | 埋め込み行列 | $(\|V\|, d)$ |
| $Q, K, V$ | Query / Key / Value | $(B, h, n, d_k)$ |
| $S$ | スコア行列 | $(B, h, n, n)$ |
| $A$ | 注意重み（$S$ の softmax） | $(B, h, n, n)$、行和 = 1 |
| $\mathbf{z}$ | ロジット | $(B, n, \|V\|)$ |
| $p$（$q$） | 確率分布 | $(\|V\|)$、合計 = 1 |
| $L$（損失） | スカラー損失 | スカラー |
| $\nabla L$ | 勾配 | パラメータと同じ shape |
| $\eta$ | 学習率 | スカラー |
| $\mu, \sigma^2, \sigma$ | 平均・分散・標準偏差 | スカラー |
| $\gamma, \beta$ | 正規化のスケール・シフト | $(d)$ |
| $T$ | サンプリングの温度 | スカラー |
| $\|\mathbf{x}\|$ | ノルム | スカラー |

### 4.2 shape の追跡方法

forward の shape フローを常に意識します。

```text
(B, n)  --埋め込み-->  (B, n, d)  --ブロック x L-->  (B, n, d)  --出力層-->  (B, n, |V|)
```

各段階で shape を確認する習慣をつけます。

```python
import torch
import torch.nn as nn

class ShapePrinter(nn.Module):
    """各層の shape を表示するラッパー"""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        print(f"Input shape: {x.shape}")
        out = self.module(x)
        print(f"Output shape: {out.shape}")
        return out

# 使用例
linear = ShapePrinter(nn.Linear(768, 768))
x = torch.randn(2, 512, 768)
out = linear(x)
```

### 4.3 数学と実装の対応づけ

実装は最適化の都合で形が変わりますが、核となる計算は同じです。

**例：ソフトマックスの数値安定化**

数式：$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$

実装（数値安定化あり）：

```python
import torch

def stable_softmax(z):
    m = z.max(dim=-1, keepdim=True).values  # 最大値を引く
    e = torch.exp(z - m)
    return e / e.sum(dim=-1, keepdim=True)

z = torch.tensor([1000.0, 1001.0, 1002.0])
p = stable_softmax(z)
print(f"Stable softmax: {p}")
# 直接 exp するとオーバーフローする
```

**例：LayerNorm の実装**

数式：$\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma_i + \beta_i$

実装：

```python
import torch
import torch.nn as nn

# PyTorch の LayerNorm
ln = nn.LayerNorm(4, elementwise_affine=True)
x = torch.randn(2, 3, 4)
out = ln(x)

# 手動実装
mu = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
x_hat = (x - mu) / torch.sqrt(var + 1e-5)
# gamma と beta は学習可能パラメータ
```


## 5. Big-O と計算量の基礎

### 5.1 計算量の定義

計算量は「入力サイズ $n$ に対して、処理時間やメモリがどれだけ増加するか」を表します。

| 記号 | 読み方 | 例 | LLM での例 |
|---|---|---|---|
| $O(1)$ | 定数時間 | 配列のインデックス参照 | バイアスの加算 |
| $O(\log n)$ | 対数時間 | 二分探索 | — |
| $O(n)$ | 線形時間 | 1ループ | FFN の系列方向処理 |
| $O(n \log n)$ | 線形対数時間 | マージソート | — |
| $O(n^2)$ | 2乗時間 | 二重ループ | Attention のスコア計算 |
| $O(n^2 d)$ | — | — | Attention 全体 |
| $O(n d^2)$ | — | — | FFN 全体 |

### 5.2 LLM での計算量の対比

**Attention vs FFN**：

- Attention：系列長に対して $O(n^2)$、次元に対して $O(d)$
- FFN：系列長に対して $O(n)$、次元に対して $O(d^2)$

**具体例**：$n = 1024$、$d = 768$ のとき

- Attention FLOPs：$4 \times 1024^2 \times 768 = 3{,}221{,}225{,}472$
- FFN FLOPs：$2 \times 1024 \times 768^2 = 1{,}207{,}959{,}552$

$n > 3d$ のとき、Attention が FFN より計算量が大きくなります。

### 5.3 パラメータ数の対比

- Attention：$4d^2$（Q, K, V, O）
- FFN：$8d^2$（$d_{ff} = 4d$ のとき）

FFN の方がパラメータ数が多いです。

**まとめ**：

- メモリと計算時間の主犯（長文時）：Attention の $n^2$
- パラメータ数の主犯：FFN の $d^2$

```python
# 計算量の見積もり: n を2倍にするとどうなるか
for n in [1000, 2000]:
    attn = n * n          # Attention
    ffn = n * 4           # FFN（d_ff=4d を固定）
    print(f"n={n}: Attention={attn:,}, FFN={ffn:,}")
# n=1000: Attention=1,000,000, FFN=4,000
# n=2000: Attention=4,000,000, FFN=8,000   <- Attention は4倍、FFN は2倍
```


## 6. 数値型と NaN デバッグ

### 6.1 浮動小数点型の比較

| 型 | ビット数 | 指数部 | 有効数字 | 主な用途 |
|---|---|---|---|---|
| fp32 | 32 | 8 bit | 約7桁 | 学習の基準、勾配の蓄積 |
| fp16 | 16 | 5 bit | 約3桁 | 推論の高速化（オーバーフローに弱い） |
| bf16 | 16 | 8 bit | 約2〜3桁 | 学習の主流（指数部が fp32 と同じ） |
| fp64 | 64 | 11 bit | 約15桁 | 検証・基準値の計算 |

**bf16 が学習に適している理由**：

fp16 の指数部は 5 bit（範囲：$\pm 65504$）ですが、bf16 は 8 bit（範囲：$\pm 3.4 \times 10^{38}$、fp32 と同じ）です。大きな値でも溢れにくいため、学習が安定します。

### 6.2 混合精度学習

forward・backward を fp16/bf16 で行い、パラメータ更新は fp32 で行います。

理由：勾配が小さすぎると fp16/bf16 で丸められて 0 になります（アンダーフロー）。fp32 のマスターコピーを保持することで、この問題を回避します。

### 6.3 NaN が出たときのチェックリスト

`loss` や `grad` が NaN になったら、上流から順に切り分けます。

1. **入力に NaN/inf が無いか**

```python
assert not torch.isnan(x).any()
assert not torch.isinf(x).any()
```

2. **どこから最初に NaN が出たか**

```python
def find_first_nan(module, x):
    for name, layer in module.named_children():
        x = layer(x)
        if torch.isnan(x).any():
            print(f"NaN detected at: {name}")
            return name
    return None
```

3. **学習率が大きすぎないか**

勾配クリップとウォームアップを確認します。

4. **0 で割っていないか**

LayerNorm の分散が 0 のとき、$\epsilon$ が適切に設定されているか確認します。

5. **有効数字の枯渇**

fp16 での `exp` や大きな logits。ソフトマックスの数値安定化（最大値引き）を確認します。

```python
import torch

def check_nan_inf(**tensors):
    """複数のテンソルを一括チェック"""
    for name, t in tensors.items():
        nan = torch.isnan(t).any().item()
        inf = torch.isinf(t).any().item()
        if nan or inf:
            print(f"{name}: NaN={nan}, inf={inf}")

# 使用例
x = torch.tensor([1.0, float('nan'), 3.0])
check_nan_inf(input=x, output=x * 2)
```


## 7. さらなる学習の方向性

### 7.1 深層学習の基礎を固める

- **最適化理論**：SGD、Adam、学習率スケジュールの収束解析
- **正則化**：Dropout、Weight Decay、Early Stopping
- **初期化**：Xavier、He 初期化の数学的根拠

### 7.2 Transformer の発展を学ぶ

- **マルチモーダル**：Vision Transformer、CLIP
- **長文処理**：Sparse Attention、Linear Attention、RWKV、Mamba
- **効率化**：量子化、プルーニング、知識蒸留

### 7.3 数学のさらなる深掘り

- **線形代数**：固有値分解、SVD、低ランク近似
- **確率論**：大数の法則、中心極限定理、ベイズ推論
- **情報理論**：相互情報量、レート歪み理論


## 8. まとめ

LLM の数学は、難解な暗号ではなく「情報をどう表し、どう比較し、どう更新するか」の積み重ねです。

- **ベクトルで表す**：トークンをベクトルに変換し、意味を空間に配置する
- **内積で比べる**：類似度を計算し、関連性を定量化する
- **確率で選ぶ**：ソフトマックスで分布を生成し、サンプリングで選択する
- **勾配で直す**：損失の勾配を計算し、パラメータを更新する

この4つの流れが見えるようになると、Transformer の数式はぐっと読みやすくなります。手計算 → 小さな実装 → 既存コードの読解、の順で進めると効率的です。


## 演習問題

### 問1（手計算）：行列とベクトルの乗法

$$
W = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}, \quad \mathbf{x} = \begin{bmatrix} 4 \\ 5 \end{bmatrix}
$$

$\mathbf{y} = W\mathbf{x}$ を手計算せよ。

### 問2（手計算）：内積と角度

$\mathbf{a} = [3, 4]$、$\mathbf{b} = [4, 3]$ の内積と、2つのベクトルのなす角 $\theta$ を求めよ。$\|\mathbf{a}\| = 5$、$\|\mathbf{b}\| = 5$ を使用してよい。

### 問3（手計算）：偏微分

$f(x, y) = x^2 y + xy^2$ の偏微分 $\frac{\partial f}{\partial x}$、$\frac{\partial f}{\partial y}$ を計算せよ。また、点 $(2, 3)$ での値を求めよ。

### 問4（手計算）：連鎖律

$z = e^{x^2}$ の微分 $\frac{dz}{dx}$ を連鎖律で求めよ。$x = 1$ での値も計算せよ。

### 問5（手計算）：ソフトマックス

$\mathbf{z} = [1, 2, 3]$ のソフトマックス確率を計算せよ。$e^1 = 2.718$、$e^2 = 7.389$、$e^3 = 20.086$ を使用してよい。

### 問6（コード）：勾配降下法の実装

$f(x) = (x - 3)^2$ を勾配降下法で最小化せよ。初期値 $x = 0$、学習率 $\eta = 0.1$、20ステップで $x$ が 3 に近づくことを確認せよ。

### 問7（コード）：Attention スコアの計算

$d_k = 8$、クエリ $\mathbf{q} \in \mathbb{R}^{1 \times 8}$、キー $K \in \mathbb{R}^{5 \times 8}$（両方ランダム）でスコアを計算し、ソフトマックス後の重みの和が 1 になることを確認せよ。

### 問8（コード）：LayerNorm の手動実装

PyTorch の `nn.LayerNorm` と同じ結果を手動で計算せよ。$\gamma = 1$、$\beta = 0$、$\epsilon = 10^{-5}$ とする。

### 問9（コード）：計算量の比較

$n \in \{100, 200, 400, 800, 1600\}$ で、Attention（$O(n^2)$）と FFN（$O(n)$）の計算量を比較し、$n$ を2倍にするたびに Attention は4倍、FFN は2倍になることを確認せよ。

### 問10（コード）：NaN の検出

大きな値のソフトマックス（fp16）でオーバーフローを起こし、数値安定化（最大値引き）で解決することを実証せよ。

## 解答

### 問1

$$
\mathbf{y} = \begin{bmatrix} 2 \times 4 + 1 \times 5 \\ 1 \times 4 + 3 \times 5 \end{bmatrix} = \begin{bmatrix} 13 \\ 19 \end{bmatrix}
$$

```python
import torch

W = torch.tensor([[2., 1.], [1., 3.]])
x = torch.tensor([4., 5.])
y = W @ x
print(f"y = {y}")  # [13, 19]
```

### 問2

内積：$\mathbf{a} \cdot \mathbf{b} = 3 \times 4 + 4 \times 3 = 24$

$\cos\theta = \frac{24}{5 \times 5} = \frac{24}{25} = 0.96$

$\theta = \arccos(0.96) \approx 16.26^\circ$

```python
import torch
import math

a = torch.tensor([3., 4.])
b = torch.tensor([4., 3.])
dot = torch.dot(a, b)
cos_theta = dot / (torch.norm(a) * torch.norm(b))
theta = math.degrees(math.acos(cos_theta))
print(f"内積: {dot:.4f}, 角度: {theta:.2f}°")
```

### 問3

$$
\frac{\partial f}{\partial x} = 2xy + y^2, \quad \frac{\partial f}{\partial y} = x^2 + 2xy
$$

点 $(2, 3)$ で：

$$
\frac{\partial f}{\partial x} = 2 \times 2 \times 3 + 3^2 = 12 + 9 = 21
$$

$$
\frac{\partial f}{\partial y} = 2^2 + 2 \times 2 \times 3 = 4 + 12 = 16
$$

```python
import torch

x = torch.tensor(2., requires_grad=True)
y = torch.tensor(3., requires_grad=True)
f = x**2 * y + x * y**2
f.backward()
print(f"df/dx = {x.grad:.4f}, df/dy = {y.grad:.4f}")
```

### 問4

$z = e^u$、$u = x^2$ とおくと

$$\frac{dz}{dx} = \frac{dz}{du} \cdot \frac{du}{dx} = e^u \cdot 2x = 2x e^{x^2}$$

$x = 1$ で：$\frac{dz}{dx} = 2 \times 1 \times e^1 = 2e \approx 5.437$

```python
import torch

x = torch.tensor(1., requires_grad=True)
z = torch.exp(x ** 2)
z.backward()
print(f"dz/dx at x=1: {x.grad:.4f}")
```

### 問5

$\exp(\mathbf{z}) = [2.718, 7.389, 20.086]$

和 $= 29.193$

$p = [2.718/29.193, 7.389/29.193, 20.086/29.193] = [0.093, 0.253, 0.688]$

```python
import torch
import torch.nn.functional as F

z = torch.tensor([1., 2., 3.])
p = F.softmax(z, dim=-1)
print(f"p = {p}")
```

### 問6

```python
import torch

x = torch.tensor(0.0, requires_grad=True)
lr = 0.1

for step in range(20):
    loss = (x - 3) ** 2
    loss.backward()
    with torch.no_grad():
        x -= lr * x.grad
    x.grad.zero_()
    print(f"Step {step}: x = {x.item():.4f}")

assert abs(x.item() - 3) < 0.1
print("x が 3 に収束: OK")
```

### 問7

```python
import torch
import torch.nn.functional as F
import math

d_k = 8
torch.manual_seed(0)
q = torch.randn(1, d_k)
k = torch.randn(5, d_k)

scores = (q @ k.T) / math.sqrt(d_k)
weights = F.softmax(scores, dim=-1)

print(f"Weights: {weights}")
print(f"Sum: {weights.sum():.6f}")
assert abs(weights.sum().item() - 1.0) < 1e-5
```

### 問8

```python
import torch
import torch.nn as nn

x = torch.randn(2, 3, 4)

# PyTorch の LayerNorm
ln = nn.LayerNorm(4, elementwise_affine=False, eps=1e-5)
out_pytorch = ln(x)

# 手動実装
mu = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
out_manual = (x - mu) / torch.sqrt(var + 1e-5)

assert torch.allclose(out_pytorch, out_manual, atol=1e-5)
print("LayerNorm の手動実装: OK")
```

### 問9

```python
for n in [100, 200, 400, 800, 1600]:
    attn = n * n
    ffn = n * 4
    print(f"n={n}: Attention={attn:,}, FFN={ffn:,}")

# n を2倍にするたびに Attention は4倍、FFN は2倍
```

### 問10

```python
import torch

# fp16 で大きな値のソフトマックス
z = torch.tensor([1000.0, 1001.0, 1002.0], dtype=torch.float16)

# 直接 exp を計算するとオーバーフロー
try:
    p_unstable = torch.exp(z) / torch.exp(z).sum()
    print(f"Unstable: {p_unstable}")
except Exception as e:
    print(f"Unstable failed: {e}")

# 数値安定化（最大値引き）
z_stable = z - z.max()
p_stable = torch.exp(z_stable) / torch.exp(z_stable).sum()
print(f"Stable: {p_stable}")
print(f"Sum: {p_stable.sum():.6f}")
```

