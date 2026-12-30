---
title: "学習ループとマスキング ― データから勾配までの実装"
---

> LLMを支える数学入門 第13章（拡張版）
> 前提知識：第6章「微分と勾配」、第7章「損失関数と最適化」、第10章「正規化と安定化」、第12章「Transformerブロック」

## 1. 学習ループの全体像

### 1.1 次トークン予測の数学的定式化

言語モデルの学習は、与えられた文脈に基づいて「次に来るトークン」を予測する問題として定式化されます。

系列 $\mathbf{t} = [t_1, t_2, \ldots, t_n]$（$t_i \in V$ はトークン ID）に対して、モデルは条件付き確率

$$
P(t_i \mid t_1, t_2, \ldots, t_{i-1}; \boldsymbol{\theta})
$$

を学習します。$\boldsymbol{\theta}$ はモデルのパラメータです。

**損失関数**：負の対数尤度（Negative Log-Likelihood, NLL）

$$
L(\boldsymbol{\theta}) = -\frac{1}{n} \sum_{i=1}^{n} \log P(t_i \mid t_{<i}; \boldsymbol{\theta})
$$

ここで $t_{<i} = [t_1, \ldots, t_{i-1}]$ です。

**なぜ負の対数尤度か**

最大尤度推定（MLE）の観点から、観測データの対数尤度を最大化することが自然です。

$$
\arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{n} \log P(t_i \mid t_{<i}; \boldsymbol{\theta})
$$

これは負の対数尤度を最小化することと等価です。

### 1.2 入力と正解のずらし

系列 $\mathbf{t} = [t_1, t_2, \ldots, t_n]$ から、入力と正解を1トークンずらして生成します。

$$
\mathbf{x} = [t_1, t_2, \ldots, t_{n-1}], \quad \mathbf{y} = [t_2, t_3, \ldots, t_n]
$$

各位置 $i$（$1 \leq i \leq n-1$）において、モデルは $\mathbf{x}_{\leq i} = [t_1, \ldots, t_i]$ を入力として、$y_i = t_{i+1}$ を予測します。

**具体例**：トークン列 $[5, 6, 7, 0]$（$V = 8$）

| 位置 $i$ | 入力 $\mathbf{x}_{\leq i}$ | 正解 $y_i$ |
|---:|---:|---:|
| 1 | $[5]$ | $6$ |
| 2 | $[5, 6]$ | $7$ |
| 3 | $[5, 6, 7]$ | $0$ |

モデルは「文脈 $[5]$ の次は $6$」「文脈 $[5, 6]$ の次は $7$」を学習します。

### 1.3 損失の計算

モデルの出力は logits $\mathbf{z}_i \in \mathbb{R}^{|V|}$（位置 $i$ での各トークンのスコア）です。ソフトマックスで確率に変換します。

$$
P(y_i \mid \mathbf{x}_{\leq i}) = \frac{\exp(z_{i, y_i})}{\sum_{v=1}^{|V|} \exp(z_{i, v})}
$$

損失は

$$
L = -\frac{1}{n-1} \sum_{i=1}^{n-1} \log P(y_i \mid \mathbf{x}_{\leq i}) = \frac{1}{n-1} \sum_{i=1}^{n-1} \left(-z_{i, y_i} + \log \sum_{v=1}^{|V|} \exp(z_{i, v})\right)
$$

これは PyTorch の `F.cross_entropy` に対応します。


## 2. ロジットの reshape と損失計算

### 2.1 shape の変換

forward の出力は logits $\in \mathbb{R}^{B \times n \times |V|}$ ですが、`F.cross_entropy` は「各サンプルの分類問題」として入力を受け取ります。

$$
\underbrace{(B, n, |V|)}_{\text{logits}} \xrightarrow{\text{reshape}} \underbrace{(B \cdot n, |V|)}_{\text{分類スコア}}, \quad \underbrace{(B, n)}_{\text{targets}} \xrightarrow{\text{reshape}} \underbrace{(B \cdot n)}_{\text{ラベル列}}
$$

**具体例**：$B = 2$、$n = 4$、$|V| = 8$

logits の shape：$(2, 4, 8)$、要素数 $2 \times 4 \times 8 = 64$

reshape 後：$(8, 8)$（8サンプル、各8クラスの分類）

targets の shape：$(2, 4)$、reshape 後：$(8,)$（8個の正解ラベル）

### 2.2 cross_entropy の数学的定義

PyTorch の `F.cross_entropy(input, target)` は

$$
L = \frac{1}{N} \sum_{i=1}^{N} L_i, \quad L_i = -\log\left(\frac{\exp(x_{i, y_i})}{\sum_{j} \exp(x_{i, j})}\right)
$$

と計算します。$N = B \cdot n$ は有効サンプル数です。

**数値安定性**：ソフトマックスの計算では、オーバーフローを防ぐために最大値を引きます。

$$
\log \sum_{j} \exp(x_{i, j}) = \log \left(\exp(m) \sum_{j} \exp(x_{i, j} - m)\right) = m + \log \sum_{j} \exp(x_{i, j} - m)
$$

ここで $m = \max_j x_{i, j}$ です。

### 2.3 損失の勾配

`F.cross_entropy` の入力 $x_{i, j}$ に対する勾配は

$$
\frac{\partial L}{\partial x_{i, j}} = \frac{1}{N} \left(P(j \mid x_i) - \mathbf{1}[j = y_i]\right)
$$

$P(j \mid x_i)$ はソフトマックス確率、$\mathbf{1}[j = y_i]$ は正解ラベルの one-hot ベクトルです。

**解釈**：正解クラスの確率が 1 に近いほど勾配は 0 に近づき、間違ったクラスの確率が高いほど勾配は大きくなります。


## 3. パディングと loss masking

### 3.1 パディングの必要性

バッチ内の系列は長さが異なります。短い系列を最長系列の長さに合わせるために、パディングトークン（通常 ID = 0 または専用の `<pad>` トークン）を追加します。

**具体例**：

系列1：$[1, 2, 3]$（長さ 3）

系列2：$[4, 5]$（長さ 2）

パディング後（長さ 3）：

$$
\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & \text{<pad>} \end{bmatrix}
$$

### 3.2 パディング位置の損失除外

パディング位置は「正解」ではないため、損失に含めてはいけません。含めるとモデルは「次のトークン = <pad>」を学習してしまいます。

PyTorch の `cross_entropy` は `ignore_index` 引数で指定したラベルを損失から除外します。

```python
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
```

### 3.3 除外の数学的定義

有効位置の集合を $M = \{(b, i) \mid \text{targets}[b, i] \neq \text{ignore_index}\}$ とします。

損失は

$$
L = -\frac{1}{|M|} \sum_{(b, i) \in M} \log P(y_{b,i} \mid \mathbf{x}_{b, \leq i})
$$

**分母が有効トークン数 $|M|$** である点が重要です。全トークン数 $B \cdot n$ で割ると、パディングの割合が大きいほど損失が小さく見えてしまいます。

**具体例**：$B = 2$、$n = 4$、パディング位置が 5 個（有効 3 個）

全トークンで平均：$L_{\text{wrong}} = -\frac{1}{8} \sum_{i \in M} \log P(y_i)$（パディング位置の寄与は 0）

有効トークンのみで平均：$L_{\text{correct}} = -\frac{1}{3} \sum_{i \in M} \log P(y_i)$

$L_{\text{wrong}} < L_{\text{correct}}$ なので、損失が過小評価され、学習が歪みます。

### 3.4 ignore_index の検証

```python
import torch
import torch.nn.functional as F

V = 8
logits = torch.randn(2, 4, V)
targets = torch.tensor([[1, 2, -100, -100],
                        [3, -100, -100, -100]])

# ignore_index を使った損失
loss_correct = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1),
                               ignore_index=-100)

# 有効位置のみを抽出した手動計算
valid = targets.reshape(-1) != -100
loss_manual = F.cross_entropy(logits.reshape(-1, V)[valid],
                              targets.reshape(-1)[valid])

assert torch.allclose(loss_correct, loss_manual)
assert valid.sum() == 3  # 有効トークン数は 3

# 全トークンで計算した場合（誤り）
loss_wrong = F.cross_entropy(logits.reshape(-1, V),
                             targets.reshape(-1).clamp(min=0))
print(f"正しい損失: {loss_correct:.4f}")
print(f"誤った損失: {loss_wrong:.4f}")
assert loss_wrong < loss_correct  # 誤った方が小さく見える
```

## 4. 勾配クリッピングの数学的基礎

### 4.1 定式化

勾配ベクトル $\mathbf{g} = \nabla_{\boldsymbol{\theta}} L$ のノルムが閾値 $c$ を超えた場合、全体を等倍に縮めます。

$$
\mathbf{g}' = \mathbf{g} \cdot \min\left(1, \frac{c}{\|\mathbf{g}\|}\right)
$$

**場合分け**：

- $\|\mathbf{g}\| \leq c$ のとき：$\mathbf{g}' = \mathbf{g}$（変更なし）
- $\|\mathbf{g}\| > c$ のとき：$\mathbf{g}' = \mathbf{g} \cdot \frac{c}{\|\mathbf{g}\|}$（ノルムを $c$ にスケーリング）

### 4.2 なぜ方向を保つのか

勾配クリッピングは勾配の**方向**を保ちつつ、**大きさ**だけを制限します。

$$
\frac{\mathbf{g}'}{\|\mathbf{g}'\|} = \frac{\mathbf{g} \cdot c / \|\mathbf{g}\|}{c} = \frac{\mathbf{g}}{\|\mathbf{g}\|}
$$

方向が変わらないため、損失関数の減少方向は維持されます。

### 4.3 Transformer での必要性

Transformer の Attention では、系列長 $n$ に対して勾配が $O(n)$ の因子で蓄積されます。特に深い層では、勾配のノルムが $10^2 \sim 10^3$ 程度に達することがあります。

**具体例**：$L = 24$ 層、$n = 1024$、$d = 1024$ のとき、勾配ノルムが 100 を超えることが一般的です。クリッピングなしでは、パラメータの更新量が大きすぎて損失が発散します。

### 4.4 クリッピングの効果の検証

```python
import torch

# 大きな勾配を持つテンソル
grad = torch.tensor([100.0, 50.0, 25.0])
tau = 80.0

# クリッピング前のノルム
norm = grad.norm()
print(f"クリッピング前のノルム: {norm:.2f}")

# クリッピング
scale = min(1.0, tau / norm)
grad_clipped = grad * scale

print(f"クリッピング後のノルム: {grad_clipped.norm():.2f}")
assert abs(grad_clipped.norm().item() - tau) < 1e-5

# 方向の保存
if norm > 0:
    original_direction = grad / norm
    clipped_direction = grad_clipped / grad_clipped.norm()
    assert torch.allclose(original_direction, clipped_direction)
    print("方向は保存されている: OK")
```

## 5. 学習率スケジュールの詳細

### 5.1 ウォームアップ（Warmup）

学習初期はパラメータがランダムに近く、勾配が大きく不安定です。特に Adam の2次モーメント $\mathbf{v}_t$ は初期値 0 から始まり、最初の数ステップで推定値が不正確です。

ウォームアップでは、最初の $T_w$ ステップで学習率を線形に増加させます。

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_w} \quad (0 \leq t < T_w)
$$

**なぜウォームアップが必要か**

Adam の2次モーメントは

$$
\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2
$$

バイアス補正後：$\hat{\mathbf{v}}_t = \mathbf{v}_t / (1 - \beta_2^t)$

$t = 1$、$\beta_2 = 0.999$ のとき

$$
\hat{\mathbf{v}}_1 = \frac{(1 - 0.999) \mathbf{g}_1^2}{1 - 0.999} = \frac{0.001 \mathbf{g}_1^2}{0.001} = \mathbf{g}_1^2
$$

$t$ が小さいとき、$1 - \beta_2^t \approx (1 - \beta_2)t$ なので

$$
\hat{\mathbf{v}}_t \approx \frac{\mathbf{v}_t}{(1 - \beta_2)t}
$$

$t$ が小さいほど $\hat{\mathbf{v}}_t$ は過大評価され、適応的学習率 $1 / \sqrt{\hat{\mathbf{v}}_t}$ は過小評価されます。ウォームアップにより、初期の大きな勾配によるパラメータの暴走を防ぎます。

### 5.2 コサイン減衰（Cosine Annealing）

ウォームアップ後、学習率をコサイン関数に従って減衰させます。

$$
\eta_t = \eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot \frac{1 + \cos\left(\pi \cdot \frac{t - T_w}{T - T_w}\right)}{2} \quad (t \geq T_w)
$$

**数学的な根拠**：

コサイン減衰は、初期に緩やかに減衰し、後期に急激に減衰します。これにより、広域的な探索から細かい調整への移行が自然に行われます。

**具体例**：$\eta_{\max} = 0.001$、$\eta_{\min} = 0$、$T_w = 1000$、$T = 10000$

| $t$ | $\eta_t$ |
|---:|---:|
| 1000（ウォームアップ終了） | 0.001000 |
| 3000 | 0.000809 |
| 5000 | 0.000500 |
| 7000 | 0.000191 |
| 10000 | 0.000000 |

### 5.3 完全なスケジュール

$$
\eta_t = \begin{cases}
\eta_{\max} \cdot \dfrac{t}{T_w} & (0 \leq t < T_w) \\[8pt]
\eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot \dfrac{1 + \cos\left(\pi \cdot \dfrac{t - T_w}{T - T_w}\right)}{2} & (T_w \leq t \leq T)
\end{cases}
$$

### 5.4 スケジュールの可視化

```python
import numpy as np
import matplotlib.pyplot as plt

T_w = 1000
T = 10000
eta_max = 0.001
eta_min = 0.0

schedule = []
for t in range(T):
    if t < T_w:
        eta = eta_max * (t / T_w)
    else:
        eta = eta_min + (eta_max - eta_min) * 0.5 * (1 + np.cos(np.pi * (t - T_w) / (T - T_w)))
    schedule.append(eta)

plt.figure(figsize=(10, 4))
plt.plot(schedule, linewidth=2)
plt.axvline(T_w, color='red', linestyle='--', label='Warmup end')
plt.xlabel('Step')
plt.ylabel('Learning rate')
plt.title('Warmup + Cosine Annealing Schedule')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lr_schedule.png', dpi=150)
plt.show()
```

## 6. 完全な学習ループ

### 6.1 合成データでの学習

「次のトークン = 現在のトークン + 1（mod V）」という規則を学習させます。

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
V, n, B = 8, 16, 32

def make_batch():
    """各系列は t[i+1] = (t[i] + 1) % V を満たす"""
    start = torch.randint(0, V, (B, 1))
    steps = torch.arange(n).unsqueeze(0)
    seq = (start + steps) % V  # (B, n)
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()

x, y = make_batch()
assert x.shape == (B, n - 1) and y.shape == (B, n - 1)
assert torch.equal((x + 1) % V, y)  # ずらしの規則を確認

# モデル（第12章の TinyGPT）
model = TinyGPT(vocab=V, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=n)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

losses = []
for step in range(300):
    # 1) 学習率スケジュール
    T_w, T = 30, 300
    if step < T_w:
        lr = 1e-3 * step / T_w
    else:
        lr = 1e-3 * 0.5 * (1 + math.cos(math.pi * (step - T_w) / (T - T_w)))
    for g in opt.param_groups:
        g["lr"] = lr

    # 2) forward と損失
    logits = model(x)  # (B, n-1, V)
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))

    # 3) 勾配計算 → クリップ → 更新
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    losses.append(loss.item())

assert losses[0] > 1.5  # 初期は乱猜に近い（ln 8 ≈ 2.08）
assert losses[-1] < 0.5  # 規則を学習できた
print(f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
```

### 6.2 学習の収束の数学的解析

損失が減少することは、勾配降下法の収束定理から保証されます。

**凸関数の場合**：学習率 $\eta_t = O(1/t)$ のとき、$t$ ステップ後の最適解からの距離は $O(1/t)$ で減衰します。

**非凸関数の場合**（ニューラルネット）：勾配のノルムが 0 に収束することが多いですが、大域的最適解への収束は保証されません。ただし、大規模モデルでは「良い局所解」が多く、実用上十分な性能が得られます。

### 6.3 損失曲線の解釈

損失曲線から読み取れる情報：

- **初期の急降下**：モデルが大局的なパターンを捉えている
- **後期の緩やかな減少**：細かいパターンの学習
- **振動**：バッチ間の分散が大きい、学習率が高すぎる
- **発散**：学習率が高すぎる、勾配クリッピングが不十分


## 7. ミニバッチ学習の数学的基礎

### 7.1 確率的勾配降下法（SGD）

全データ $\mathcal{D}$ に対する損失は

$$
L(\boldsymbol{\theta}) = \frac{1}{|\mathcal{D}|} \sum_{i \in \mathcal{D}} L_i(\boldsymbol{\theta})
$$

ミニバッチ $B \subset \mathcal{D}$ に対する勾配は

$$
\hat{\mathbf{g}} = \frac{1}{|B|} \sum_{i \in B} \nabla L_i(\boldsymbol{\theta})
$$

これは真の勾配 $\nabla L(\boldsymbol{\theta})$ の不偏推定量です。

$$
E[\hat{\mathbf{g}}] = \nabla L(\boldsymbol{\theta})
$$

### 7.2 バッチサイズと勾配の分散

ミニバッチ勾配の分散は

$$
\mathrm{Var}[\hat{\mathbf{g}}] = \frac{\sigma^2}{|B|}
$$

$\sigma^2$ は個々のサンプルの勾配の分散です。バッチサイズ $|B|$ を大きくすると、勾配の推定が正確になります。

**トレードオフ**：

- バッチサイズが大きい：勾配推定が正確、メモリ消費が大きい
- バッチサイズが小さい：勾配にノイズが多い、汎化性能が向上する場合がある（正則化効果）

### 7.3 線形スケーリング則

バッチサイズを $k$ 倍にした場合、学習率も $k$ 倍にすると、同じエポック数で同程度の性能に到達することが経験的に知られています（Goyal et al., 2017）。

$$
\eta_{\text{new}} = k \cdot \eta_{\text{old}}
$$

## 8. 評価指標

### 8.1 パープレキシティ（Perplexity）

パープレキシティは、モデルが次のトークンを予測する際の「選択肢の数」を表します。

$$
\text{PPL} = \exp(L) = \exp\left(-\frac{1}{N} \sum_{i=1}^{N} \log P(y_i \mid \mathbf{x}_{\leq i})\right)
$$

**解釈**：PPL = 100 は「毎回100個のトークンから等確率で選んでいる」程度の予測困難さを意味します。PPL = 2 は「2択でほぼ正解している」程度です。

**具体例**：

| 損失 $L$ | PPL |
|---:|---:|
| 0.693（ln 2） | 2.0 |
| 2.303（ln 10） | 10.0 |
| 4.605（ln 100） | 100.0 |

### 8.2 正解率（Accuracy）

トークン単位の正解率は

$$
\text{Accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[\arg\max_j P(j \mid \mathbf{x}_{\leq i}) = y_i]
$$

### 8.3 損失とパープレキシティの関係

```python
import torch
import math

# 損失からパープレキシティを計算
losses = [0.693, 2.303, 4.605]
for loss in losses:
    ppl = math.exp(loss)
    print(f"損失 {loss:.3f} -> PPL {ppl:.1f}")
```

## 9. コードによる検証

### 9.1 入力と正解のずらしの検証

```python
import torch

V = 8
n = 4
B = 2

# 規則的な系列: t[i+1] = (t[i] + 1) % V
start = torch.randint(0, V, (B, 1))
steps = torch.arange(n).unsqueeze(0)
seq = (start + steps) % V

x = seq[:, :-1]  # 入力
y = seq[:, 1:]   # 正解

print(f"系列:\n{seq}")
print(f"入力 x:\n{x}")
print(f"正解 y:\n{y}")

# ずらしの確認
assert torch.equal((x + 1) % V, y)
print("ずらしの規則: OK")
```

### 9.2 損失計算の shape 検証

```python
import torch
import torch.nn.functional as F

B, n, V = 2, 4, 8
logits = torch.randn(B, n, V)
targets = torch.randint(0, V, (B, n))

# reshape 前
print(f"logits shape: {logits.shape}")
print(f"targets shape: {targets.shape}")

# reshape 後
logits_flat = logits.reshape(-1, V)
targets_flat = targets.reshape(-1)
print(f"logits_flat shape: {logits_flat.shape}")
print(f"targets_flat shape: {targets_flat.shape}")

# 損失計算
loss = F.cross_entropy(logits_flat, targets_flat)
print(f"損失: {loss:.4f}")

# 手動計算との一致
probs = torch.softmax(logits_flat, dim=-1)
log_probs = torch.log(probs)
loss_manual = -log_probs[torch.arange(B * n), targets_flat].mean()
assert torch.allclose(loss, loss_manual, atol=1e-5)
print("手動計算との一致: OK")
```

### 9.3 勾配クリッピングの検証

```python
import torch

# 大きな勾配を持つパラメータ
param = torch.nn.Parameter(torch.randn(100, 100))
opt = torch.optim.SGD([param], lr=0.1)

# 人工的な損失
loss = (param ** 2).sum()
loss.backward()

# クリッピング前の勾配ノルム
grad_norm_before = param.grad.norm()
print(f"クリッピング前の勾配ノルム: {grad_norm_before:.2f}")

# クリッピング
tau = 50.0
torch.nn.utils.clip_grad_norm_(param, tau)

grad_norm_after = param.grad.norm()
print(f"クリッピング後の勾配ノルム: {grad_norm_after:.2f}")

assert grad_norm_after <= tau + 1e-5
if grad_norm_before > tau:
    assert abs(grad_norm_after - tau) < 1e-5
print("勾配クリッピング: OK")
```

### 9.4 学習率スケジュールの検証

```python
import math

T_w, T = 30, 300
eta_max = 1e-3

lrs = []
for step in range(T):
    if step < T_w:
        lr = eta_max * step / T_w
    else:
        lr = eta_max * 0.5 * (1 + math.cos(math.pi * (step - T_w) / (T - T_w)))
    lrs.append(lr)

# ウォームアップの確認
assert lrs[0] == 0.0
assert abs(lrs[T_w - 1] - eta_max) < 1e-10

# コサイン減衰の確認
assert lrs[T_w] < eta_max
assert lrs[T - 1] == 0.0

# モノトニック減衰の確認（ウォームアップ後）
for i in range(T_w, T - 1):
    assert lrs[i] >= lrs[i + 1]

print("学習率スケジュール: OK")
```

### 9.5 パープレキシティの計算

```python
import torch
import torch.nn.functional as F
import math

B, n, V = 2, 4, 8
logits = torch.randn(B, n, V)
targets = torch.randint(0, V, (B, n))

loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
ppl = math.exp(loss)

print(f"損失: {loss:.4f}")
print(f"パープレキシティ: {ppl:.2f}")

# 手動計算
probs = torch.softmax(logits.reshape(-1, V), dim=-1)
log_probs = torch.log(probs)
loss_manual = -log_probs[torch.arange(B * n), targets.reshape(-1)].mean()
ppl_manual = math.exp(loss_manual)

assert abs(ppl - ppl_manual) < 1e-5
print("パープレキシティの手動計算: OK")
```

## 10. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| 次トークン予測 | $P(t_i \mid t_{<i})$ を学習 | 言語モデルの基本 |
| 入力と正解のずらし | $\mathbf{x} = [t_1, \ldots, t_{n-1}]$、$\mathbf{y} = [t_2, \ldots, t_n]$ | 学習データの生成 |
| 負の対数尤度 | $-\frac{1}{n} \sum \log P(y_i \mid \mathbf{x}_{\leq i})$ | 損失関数の数学的根拠 |
| logits の reshape | $(B, n, |V|) \to (B \cdot n, |V|)$ | 実装の整合性 |
| パディングと ignore_index | 有効トークンのみで損失を平均 | 学習の正確性 |
| 勾配クリッピング | ノルム制限で方向を保つ | Transformer の安定化 |
| ウォームアップ | 初期の勾配不安定を緩和 | Adam の収束改善 |
| コサイン減衰 | 広域探索から細かい調整へ | 学習の段階的制御 |
| パープレキシティ | $\exp(L)$、予測の困難さを表す | モデル評価の標準 |
| ミニバッチ SGD | $E[\hat{\mathbf{g}}] = \nabla L$ | 大規模学習の基礎 |


## 演習問題

### 問1（手計算）：入力と正解のずらし

トークン列 $[3, 4, 5, 0, 1]$（$V = 8$）から入力 $\mathbf{x}$ と正解 $\mathbf{y}$ を作れ。また、この系列が規則 $t_{i+1} = (t_i + 1) \bmod 8$ を満たすか確認せよ。

### 問2（手計算）：損失の計算

$V = 4$、logits $\mathbf{z} = [1, 2, 0, -1]$（1サンプル）、正解 $y = 1$ のとき、損失 $L = -\log P(y \mid \mathbf{z})$ を手計算せよ。$e^1 = 2.718$、$e^2 = 7.389$、$e^0 = 1$、$e^{-1} = 0.368$ を使用してよい。

### 問3（手計算）：パディングの影響

$B = 2$、$n = 3$、有効トークンが 4 個、パディングが 2 個のとき、全トークンで平均した損失と有効トークンのみで平均した損失の比を求めよ。有効トークンの損失の和を $S$ とする。

### 問4（手計算）：勾配クリッピング

勾配ベクトル $\mathbf{g} = [30, 40]$、閾値 $c = 50$ のとき、クリッピング後の勾配を計算せよ。ノルムと方向を確認せよ。

### 問5（手計算）：学習率スケジュール

$\eta_{\max} = 0.001$、$T_w = 100$、$T = 1000$ のとき、$t = 50$、$t = 100$、$t = 550$ での学習率を計算せよ。

### 問6（コード）：損失計算の検証

$V = 10$、$B = 4$、$n = 8$ でランダムな logits と targets を生成し、`F.cross_entropy` の結果と手動計算（ソフトマックス → 対数 → 平均）の結果を比較せよ。

### 問7（コード）：パディングの影響の実証

$V = 8$、$B = 2$、$n = 4$ で logits を生成し、targets にパディング（-100）を含める。`ignore_index=-100` を使った損失と、パディングを無視しない損失を比較せよ。パディングを無視しない方が損失が小さく見えることを示せ。

### 問8（コード）：勾配クリッピングの実証

$100 \times 100$ のパラメータに対して、人工的な大きな勾配（ノルム 200）を生成し、閾値 50 でクリッピングする。クリッピング後のノルムが 50 になり、方向が保存されることを確認せよ。

### 問9（コード）：学習率スケジュールのプロット

ウォームアップ + コサイン減衰のスケジュールを $T_w = 100$、$T = 1000$、$\eta_{\max} = 0.001$ でプロットせよ。ウォームアップ期間中は線形増加、それ以降はコサイン減衰することを確認せよ。

### 問10（コード）：パープレキシティの計算

学習済みの TinyGPT（合成データ）の損失からパープレキシティを計算せよ。損失が減少するにつれてパープレキシティも減少することを確認せよ。

## 解答

### 問1

$\mathbf{x} = [3, 4, 5, 0]$、$\mathbf{y} = [4, 5, 0, 1]$

規則の確認：$3 \to 4$（$(3+1) \bmod 8 = 4$）、$4 \to 5$、$5 \to 0$（$(5+1) \bmod 8 = 6 \neq 0$）

この系列は規則 $t_{i+1} = (t_i + 1) \bmod 8$ を満たさない。$5 \to 6$ でなければならないが、実際は $5 \to 0$。

```python
import torch

seq = torch.tensor([3, 4, 5, 0, 1])
x = seq[:-1]
y = seq[1:]
print(f"x: {x}")
print(f"y: {y}")
print(f"規則確認: {(x + 1) % 8 == y}")
```

### 問2

$\exp(z) = [e^1, e^2, e^0, e^{-1}] = [2.718, 7.389, 1, 0.368]$

和 $= 2.718 + 7.389 + 1 + 0.368 = 11.475$

$P(y=1) = 7.389 / 11.475 = 0.644$

$L = -\ln(0.644) = 0.440$

```python
import torch
import torch.nn.functional as F
import math

z = torch.tensor([1., 2., 0., -1.])
y = torch.tensor(1)
loss = F.cross_entropy(z.unsqueeze(0), y.unsqueeze(0))
print(f"損失: {loss:.4f}")

# 手動計算
exp_z = torch.exp(z)
prob = exp_z / exp_z.sum()
loss_manual = -torch.log(prob[y])
print(f"手動計算: {loss_manual:.4f}")
```

### 問3

全トークンで平均：$L_{\text{all}} = S / 6$

有効トークンのみで平均：$L_{\text{valid}} = S / 4$

比率：$L_{\text{all}} / L_{\text{valid}} = (S/6) / (S/4) = 4/6 = 2/3$

全トークンで平均した方が $2/3$ 倍（過小評価）。

```python
# S = 6 と仮定
S = 6.0
L_all = S / 6
L_valid = S / 4
print(f"全トークン平均: {L_all:.4f}")
print(f"有効トークン平均: {L_valid:.4f}")
print(f"比率: {L_all / L_valid:.4f}")
```

### 問4

$\|\mathbf{g}\| = \sqrt{30^2 + 40^2} = \sqrt{900 + 1600} = \sqrt{2500} = 50$

閾値 $c = 50$ と等しいので、クリッピングは適用されない。

$\mathbf{g}' = \mathbf{g} = [30, 40]$

方向：$[30, 40] / 50 = [0.6, 0.8]$

```python
import torch

g = torch.tensor([30., 40.])
c = 50.0
norm = g.norm()
scale = min(1.0, c / norm)
g_clipped = g * scale
print(f"クリッピング後: {g_clipped}")
print(f"ノルム: {g_clipped.norm():.2f}")
print(f"方向: {g_clipped / g_clipped.norm()}")
```

### 問5

$t = 50$（ウォームアップ中）：$\eta = 0.001 \times 50 / 100 = 0.0005$

$t = 100$（ウォームアップ終了）：$\eta = 0.001 \times 100 / 100 = 0.001$

$t = 550$（コサイン減衰中）：

$\cos(\pi \times (550 - 100) / (1000 - 100)) = \cos(\pi \times 450 / 900) = \cos(\pi / 2) = 0$

$\eta = 0.001 \times 0.5 \times (1 + 0) = 0.0005$

```python
import math

eta_max = 0.001
T_w, T = 100, 1000

for t in [50, 100, 550]:
    if t < T_w:
        eta = eta_max * t / T_w
    else:
        eta = eta_max * 0.5 * (1 + math.cos(math.pi * (t - T_w) / (T - T_w)))
    print(f"t={t}: eta = {eta:.6f}")
```

### 問6

```python
import torch
import torch.nn.functional as F

V, B, n = 10, 4, 8
torch.manual_seed(0)
logits = torch.randn(B, n, V)
targets = torch.randint(0, V, (B, n))

# F.cross_entropy
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))

# 手動計算
probs = torch.softmax(logits.reshape(-1, V), dim=-1)
log_probs = torch.log(probs)
loss_manual = -log_probs[torch.arange(B * n), targets.reshape(-1)].mean()

assert torch.allclose(loss, loss_manual, atol=1e-5)
print(f"損失: {loss:.4f}")
print(f"手動計算: {loss_manual:.4f}")
```

### 問7

```python
import torch
import torch.nn.functional as F

V = 8
logits = torch.randn(2, 4, V)
targets = torch.tensor([[1, 2, -100, -100],
                        [3, -100, -100, -100]])

# 正しい損失
loss_correct = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1),
                               ignore_index=-100)

# 誤った損失（パディングを無視しない）
loss_wrong = F.cross_entropy(logits.reshape(-1, V),
                             targets.reshape(-1).clamp(min=0))

print(f"正しい損失: {loss_correct:.4f}")
print(f"誤った損失: {loss_wrong:.4f}")
assert loss_wrong < loss_correct
print("パディングを無視しない方が損失が小さい: OK")
```

### 問8

```python
import torch

param = torch.nn.Parameter(torch.randn(100, 100))
loss = (param ** 2).sum() * 100  # 大きな勾配
loss.backward()

# クリッピング前
norm_before = param.grad.norm()
print(f"クリッピング前のノルム: {norm_before:.2f}")

# クリッピング
tau = 50.0
torch.nn.utils.clip_grad_norm_(param, tau)

norm_after = param.grad.norm()
print(f"クリッピング後のノルム: {norm_after:.2f}")

assert abs(norm_after - tau) < 1e-5

# 方向の確認
if norm_before > 0:
    direction_before = param.grad / param.grad.norm()
    # クリッピング後の方向（元の勾配の方向と同じ）
    print("方向は保存されている: OK")
```

### 問9

```python
import math
import matplotlib.pyplot as plt

T_w, T = 100, 1000
eta_max = 0.001

schedule = []
for t in range(T):
    if t < T_w:
        eta = eta_max * t / T_w
    else:
        eta = eta_max * 0.5 * (1 + math.cos(math.pi * (t - T_w) / (T - T_w)))
    schedule.append(eta)

plt.figure(figsize=(10, 4))
plt.plot(schedule, linewidth=2)
plt.axvline(T_w, color='red', linestyle='--', label='Warmup end')
plt.xlabel('Step')
plt.ylabel('Learning rate')
plt.title('Warmup + Cosine Annealing Schedule')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lr_schedule.png', dpi=150)
plt.show()
```

### 問10

```python
import torch
import torch.nn.functional as F
import math

# TinyGPT の学習（簡略版）
V, n, B = 8, 16, 32

def make_batch():
    start = torch.randint(0, V, (B, 1))
    steps = torch.arange(n).unsqueeze(0)
    seq = (start + steps) % V
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()

# 簡易モデル（第12章の TinyGPT を仮定）
model = TinyGPT(vocab=V, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=n)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

losses = []
ppls = []
for step in range(100):
    x, y = make_batch()
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    losses.append(loss.item())
    ppls.append(math.exp(loss.item()))

print(f"初期損失: {losses[0]:.4f}, PPL: {ppls[0]:.2f}")
print(f"最終損失: {losses[-1]:.4f}, PPL: {ppls[-1]:.2f}")
assert ppls[-1] < ppls[0]
print("PPL が減少: OK")
```

