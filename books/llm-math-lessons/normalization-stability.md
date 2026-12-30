---
title: "正規化と安定化 ― LayerNormと学習を壊れにくくする数学"
---

> LLMを支える数学入門 特別補講：正規化と安定化
> 前提知識：第2章「ベクトルと行列」、第5章「確率とソフトマックス」、第6章「微分と勾配」

## 1. なぜ正規化が必要か

### 1.1 学習の不安定性の根源

深いニューラルネットワークでは、入力が層を通過するたびに統計量（平均・分散）が変化します。これを**内部共変量シフト（Internal Covariate Shift）**といいます。

第 $l$ 層の入力を $\mathbf{h}^{(l)}$、出力を $\mathbf{h}^{(l+1)} = f(W^{(l)} \mathbf{h}^{(l)} + \mathbf{b}^{(l)})$ とすると、学習中に $W^{(l)}$ が更新されるたびに $\mathbf{h}^{(l+1)}$ の分布も変化します。次の層 $l+1$ は、この変化した分布に適応しなければならず、学習が不安定になります。

### 1.2 勾配消失と勾配爆発

$\mathbf{h}^{(l+1)} = W^{(l)} \mathbf{h}^{(l)}$ と仮定すると、$L$ 層後の出力は

$$
\mathbf{h}^{(L)} = W^{(L-1)} W^{(L-2)} \cdots W^{(0)} \mathbf{h}^{(0)}
$$

です。$W^{(l)}$ の固有値の絶対値が 1 より大きければ、層を進むたびに値が指数関数的に増大（**勾配爆発**）。1 より小さければ指数関数的に減衰（**勾配消失**）します。

$W^{(l)}$ の最大固有値を $\lambda_{\max}^{(l)}$ とすると、出力のノルムの増大率はおおむね $\prod_{l} \lambda_{\max}^{(l)}$ でスケールします。$L = 100$ 層で各層の $\lambda_{\max} = 1.05$ なら、$1.05^{100} \approx 131$ 倍に増大します。

### 1.3 正規化の役割

正規化は、各層の入力分布を**平均 0、分散 1**（またはそれに近い状態）に固定することで、以下を実現します。

1. **学習の安定化**：各層が同じスケールの入力を受け取るため、学習率を統一的に設定できる
2. **勾配の健康な流れ**：極端な値が抑制され、勾配が適度な大きさを保つ
3. **正則化効果**：バッチ正規化ではミニバッチの統計量に依存することで間接的な正則化が働く

---

## 2. バッチ正規化（Batch Normalization）

### 2.1 定式化

バッチ正規化（BatchNorm）は、ミニバッチ $B = \{\mathbf{x}_1, \ldots, \mathbf{x}_m\}$ に対して、各特徴量次元 $j$ ごとに正規化します。

まず、ミニバッチ内の平均と分散を計算します。

$$
\mu_j = \frac{1}{m} \sum_{i=1}^{m} x_{i,j}, \quad \sigma_j^2 = \frac{1}{m} \sum_{i=1}^{m} (x_{i,j} - \mu_j)^2
$$

次に、正規化します。

$$
\hat{x}_{i,j} = \frac{x_{i,j} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}
$$

$\epsilon$ は数値安定化のための小さな定数（通常 $10^{-5}$）です。

最後に、スケール変換パラメータ $\gamma_j$ とシフトパラメータ $\beta_j$ を学習します。

$$
y_{i,j} = \gamma_j \hat{x}_{i,j} + \beta_j
$$

### 2.2 なぜ $\gamma$ と $\beta$ が必要か

正規化だけを行うと、すべての層が強制的に平均 0・分散 1 になります。しかし、活性化関数（例えば ReLU）は正の領域と負の領域で異なる性質を持ちます。完全に平均 0 にすると、シグモイドや tanh の線形領域に入力が集中し、非線形性が失われる可能性があります。

$\gamma$ と $\beta$ は、ネットワークに「正規化後の分布をどう調整するか」を学習させる自由度を与えます。$\gamma = \sqrt{\sigma_j^2 + \epsilon}$、$\beta = \mu_j$ とすれば元の分布に戻せるので、**正規化を「無効化できる」**という意味で表現力を損ないません。

### 2.3 推論時の処理

学習時はミニバッチの統計量を使いますが、推論時は学習中に蓄積した**移動平均**を使います。

$$
\mu_{\mathrm{mov}}^{(t)} = \alpha \mu_{\mathrm{mov}}^{(t-1)} + (1 - \alpha) \mu^{(t)}, \quad \sigma_{\mathrm{mov}}^{(t)} = \alpha \sigma_{\mathrm{mov}}^{(t-1)} + (1 - \alpha) \sigma^{(t)}
$$

推論時の正規化は

$$
y_j = \gamma_j \cdot \frac{x_j - \mu_{\mathrm{mov},j}}{\sqrt{\sigma_{\mathrm{mov},j}^2 + \epsilon}} + \beta_j
$$

### 2.4 BatchNorm の勾配

学習時は $\mu$ と $\sigma$ も入力に依存するため、勾配計算が複雑になります。

$\hat{x} = (x - \mu) / \sqrt{\sigma^2 + \epsilon}$ とおくと

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial \hat{x}} \cdot \frac{1}{\sqrt{\sigma^2 + \epsilon}} + \frac{\partial L}{\partial \sigma^2} \cdot \frac{2(x - \mu)}{m} + \frac{\partial L}{\partial \mu} \cdot \frac{1}{m}
$$

ここで

$$
\frac{\partial L}{\partial \sigma^2} = \sum_{i=1}^{m} \frac{\partial L}{\partial \hat{x}_i} \cdot (x_i - \mu) \cdot \left(-\frac{1}{2}\right)(\sigma^2 + \epsilon)^{-3/2}
$$

$$
\frac{\partial L}{\partial \mu} = \sum_{i=1}^{m} \frac{\partial L}{\partial \hat{x}_i} \cdot \frac{-1}{\sqrt{\sigma^2 + \epsilon}} + \frac{\partial L}{\partial \sigma^2} \cdot \frac{-2}{m} \sum_{i=1}^{m} (x_i - \mu) = \sum_{i=1}^{m} \frac{\partial L}{\partial \hat{x}_i} \cdot \frac{-1}{\sqrt{\sigma^2 + \epsilon}}
$$

### 2.5 BatchNorm の限界

バッチサイズが小さい場合、ミニバッチ統計量の推定が不正確になります。また、系列データ（RNN、Transformer）では各時刻の統計量が異なるため、バッチ次元で正規化すると系列間の依存関係を破壊する可能性があります。これが LLM で BatchNorm が使われにくい理由です。

---

## 3. レイヤー正規化（Layer Normalization）

### 3.1 定式化

レイヤー正規化（LayerNorm）は、**各サンプルごとに、すべての特徴量次元にわたって**正規化します。バッチ次元には依存しません。

入力 $\mathbf{x} = (x_1, \ldots, x_d)$ に対して

$$
\mu = \frac{1}{d} \sum_{j=1}^{d} x_j, \quad \sigma^2 = \frac{1}{d} \sum_{j=1}^{d} (x_j - \mu)^2
$$

$$
\hat{x}_j = \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}}
$$

$$
y_j = \gamma_j \hat{x}_j + \beta_j
$$

### 3.2 BatchNorm との違い

| 特性 | BatchNorm | LayerNorm |
|---|---|---|
| 正規化の方向 | バッチ次元（$m$ サンプル） | 特徴量次元（$d$ 次元） |
| バッチサイズ依存 | あり（小さいと不安定） | なし |
| 推論時の統計量 | 移動平均が必要 | 不要（各サンプルで独立計算） |
| 系列データへの適用 | 困難 | 容易 |
| LLM での使用 | ほぼなし | 標準 |

### 3.3 LayerNorm が Transformer で標準になった理由

Transformer は自己注意機構を持ち、系列長が可変です。BatchNorm はバッチ内の系列を横断して統計量を計算しますが、パディングされたトークンを含むと統計量が歪みます。LayerNorm は各トークンの埋め込みベクトル内で正規化するため、系列長やバッチサイズに依存しません。

### 3.4 LayerNorm の勾配

$\hat{x}_j = (x_j - \mu) / \sigma$（$\sigma = \sqrt{\sigma^2 + \epsilon}$）とおくと

$$
\frac{\partial \hat{x}_j}{\partial x_k} = \frac{\delta_{jk} - \frac{1}{d}}{\sigma} - \frac{(x_j - \mu)}{\sigma^2} \cdot \frac{\partial \sigma}{\partial x_k}
$$

$\frac{\partial \sigma}{\partial x_k} = \frac{x_k - \mu}{d \sigma}$ より

$$
\frac{\partial \hat{x}_j}{\partial x_k} = \frac{1}{\sigma}\left(\delta_{jk} - \frac{1}{d} - \frac{\hat{x}_j \hat{x}_k}{d}\right)
$$

これは $d \times d$ の行列です。勾配の流れは

$$
\frac{\partial L}{\partial x_k} = \sum_j \frac{\partial L}{\partial \hat{x}_j} \cdot \frac{\partial \hat{x}_j}{\partial x_k}
$$

### 3.5 LayerNorm の数学的性質

**性質 1**：LayerNorm は入力のスケールに不変（scale invariant）です。

$\mathbf{x}' = c \mathbf{x}$（$c > 0$）とすると、$\mu' = c\mu$、$\sigma' = c\sigma$ なので

$$
\hat{x}'_j = \frac{cx_j - c\mu}{c\sigma} = \frac{x_j - \mu}{\sigma} = \hat{x}_j
$$

**性質 2**：LayerNorm は入力の平均を 0 に、分散を 1 にします（$\gamma = 1$、$\beta = 0$ のとき）。

$$
E[\hat{x}_j] = 0, \quad \mathrm{Var}[\hat{x}_j] = 1
$$

---

## 4. RMSNorm（Root Mean Square Layer Normalization）

### 4.1 定式化

RMSNorm は LayerNorm から**平均の引き算を省略**した簡易版です。LLaMA などの最新 LLM で採用されています。

$$
\mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d} \sum_{j=1}^{d} x_j^2 + \epsilon}
$$

$$
\hat{x}_j = \frac{x_j}{\mathrm{RMS}(\mathbf{x})} \cdot \gamma_j
$$

平均を引かないため、計算コストが削減されます。実験的に、LayerNorm と同等以上の性能を示すことが報告されています。

### 4.2 LayerNorm との比較

LayerNorm は $\mathbf{x}$ を平均 0 にシフトしてからスケーリングしますが、RMSNorm はシフトを省略します。入力が既に平均 0 近辺にある場合（例えば、注意機構の出力）、シフトの効果は限定的です。

---

## 5. 残差接続（Skip Connection）

### 5.1 定式化

残差接続（Residual Connection、Skip Connection）は

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{h}_{\mathrm{in}} + f(\mathbf{h}_{\mathrm{in}})
$$

と書けます。$f$ はサブレイヤー（自己注意や FFN）です。

### 5.2 勾配消失を防ぐメカニズム

損失 $L$ に対する入力の勾配は

$$
\frac{\partial L}{\partial \mathbf{h}_{\mathrm{in}}} = \frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}} \cdot \left(1 + \frac{\partial f}{\partial \mathbf{h}_{\mathrm{in}}}\right) = \frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}} + \frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}} \cdot \frac{\partial f}{\partial \mathbf{h}_{\mathrm{in}}}
$$

第1項 $\frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}}$ は**恒等写像による直接伝播**です。$f$ の勾配が小さくなっても、少なくともこの項で勾配が流れます。

$L$ 層のネットワークで残差接続がない場合、勾配は

$$
\frac{\partial L}{\partial \mathbf{h}_0} = \frac{\partial L}{\partial \mathbf{h}_L} \cdot \prod_{l=0}^{L-1} \frac{\partial f_l}{\partial \mathbf{h}_l}
$$

となり、$\|\frac{\partial f_l}{\partial \mathbf{h}_l}\| < 1$ なら指数関数的に減衰します。

残差接続がある場合、各層の勾配伝播は

$$
\frac{\partial \mathbf{h}_{l+1}}{\partial \mathbf{h}_l} = I + \frac{\partial f_l}{\partial \mathbf{h}_l}
$$

となり、$\frac{\partial f_l}{\partial \mathbf{h}_l}$ が小さくても $I$ の項で勾配が直接伝わります。

### 5.3 Transformer への応用

Transformer では、各サブレイヤーに残差接続と LayerNorm を組み合わせます。

**Post-LN**（元の Transformer）：

$$
\mathbf{h}_{\mathrm{out}} = \mathrm{LayerNorm}(\mathbf{h}_{\mathrm{in}} + \mathrm{Attention}(\mathbf{h}_{\mathrm{in}}))
$$

**Pre-LN**（後続の研究で主流に）：

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{h}_{\mathrm{in}} + \mathrm{Attention}(\mathrm{LayerNorm}(\mathbf{h}_{\mathrm{in}}))
$$

Pre-LN は勾配の流れがより直接的で、深いモデルの学習が安定します。

---

## 6. 勾配クリッピング

### 6.1 定式化

勾配のノルムが閾値 $\tau$ を超えた場合、勾配をスケーリングします。

$$
\text{if } \|\nabla L\| > \tau: \quad \nabla L \leftarrow \frac{\tau}{\|\nabla L\|} \nabla L
$$

これにより、勾配の方向は保ちつつ、大きさを制限します。

### 6.2 なぜ有効か

RNN や Transformer では、系列が長いほど勾配が累積され、爆発しやすくなります。勾配クリッピングは、**勾配のノルムの期待値を一定に保つ**効果があります。

$\|\nabla L\|$ の分布が重いテール（外れ値が大きい）場合、クリッピングは更新の分散を抑制し、学習を安定化します。

---

## 7. 学習率スケジュール

### 7.1 ウォームアップ（Warmup）

学習初期はパラメータがランダムに近く、大きな勾配が発生しやすいです。ウォームアップでは、最初の $T_w$ ステップで学習率を線形に増加させます。

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_w} \quad (t \leq T_w)
$$

Transformer では $T_w = 4000$ などが一般的でした。これにより、初期の大きな勾配によるパラメータの暴走を防ぎます。

### 7.2 コサイン減衰（Cosine Annealing）

ウォームアップ後、学習率をコサイン関数に従って減衰させます。

$$
\eta_t = \eta_{\min} + (\eta_{\max} - \eta_{\min}) \cdot \frac{1 + \cos(\frac{t - T_w}{T_{\max} - T_w} \pi)}{2}
$$

これにより、学習後半で細かい調整が可能になります。

### 7.3 数学的な根拠

学習率が大きいと損失関数の広域的な形状を探索でき、小さいと局所解に収束します。ウォームアップ + 減衰は、このトレードオフを時間軸で制御する戦略です。

---

## 8. 正則化

### 8.1 L2 正則化（重み減衰）

損失関数にパラメータの L2 ノルムを加えます。

$$
L_{\mathrm{reg}}(\boldsymbol{\theta}) = L(\boldsymbol{\theta}) + \frac{\lambda}{2} \|\boldsymbol{\theta}\|^2
$$

勾配は

$$
\nabla L_{\mathrm{reg}} = \nabla L + \lambda \boldsymbol{\theta}
$$

更新式は

$$
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta (\nabla L + \lambda \boldsymbol{\theta}) = (1 - \eta\lambda)\boldsymbol{\theta} - \eta \nabla L
$$

$(1 - \eta\lambda)$ の項でパラメータが毎ステップ小さくなるため、**重み減衰（Weight Decay）**と呼ばれます。

### 8.2 AdamW

Adam に重み減衰を適切に組み込んだものが AdamW です。従来の Adam は重み減衰を勾配に加えてから適用しますが、AdamW は**更新ステップの後に重み減衰を適用**します。

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \boldsymbol{\theta}_t\right)
$$

これにより、重み減衰の効果が勾配のスケールに依存しなくなり、より安定した正則化が実現します。

### 8.3 Dropout

Dropout は学習時にニューロンの出力を確率 $p$ で 0 にします。

$$
h'_j = \frac{\xi_j}{1 - p} h_j, \quad \xi_j \sim \mathrm{Bernoulli}(1 - p)
$$

$\frac{1}{1-p}$ はスケーリング係数で、推論時の期待値を一致させます。期待値は

$$
E[h'_j] = \frac{1}{1-p} \cdot (1-p) \cdot h_j = h_j
$$

Dropout は共適応（co-adaptation）を防ぎ、個々のニューロンが独立に意味のある特徴を学習することを促します。

---

## 9. Transformer における正規化の全体像

### 9.1 Pre-LN Transformer の構造

現代の LLM（GPT、LLaMA など）では Pre-LN が標準です。

$$
\mathbf{x}' = \mathbf{x} + \mathrm{Attention}(\mathrm{LayerNorm}(\mathbf{x}))
$$

$$
\mathbf{x}'' = \mathbf{x}' + \mathrm{FFN}(\mathrm{LayerNorm}(\mathbf{x}'))
$$

各サブレイヤーへの入力が LayerNorm により正規化されるため、Attention と FFN は常に適切なスケールの入力を受け取ります。

### 9.2 数値的安定性の証明（概略）

LayerNorm 後の出力 $\hat{\mathbf{x}}$ は分散が 1 に制御されます。Attention の出力 $\mathbf{y} = \sum_j \alpha_j \mathbf{v}_j$（$\alpha_j$ は注意重み、$\sum_j \alpha_j = 1$）の分散は

$$
\mathrm{Var}[y_i] = \sum_j \alpha_j^2 \mathrm{Var}[v_{j,i}] + \sum_{j \neq k} \alpha_j \alpha_k \mathrm{Cov}(v_{j,i}, v_{k,i})
$$

$\mathrm{Var}[v_{j,i}] = 1$ と仮定すると、$\sum_j \alpha_j = 1$、$\sum_j \alpha_j^2 \leq 1$ より、$\mathrm{Var}[y_i] \leq 1$ 程度に抑えられます。これが次の層への入力となり、値の爆発が防げます。

---

## 10. コードによる検証

### 10.1 LayerNorm の手計算と比較

```python
import torch
import torch.nn as nn

# 入力
d = 4
x = torch.tensor([1.0, 2.0, 3.0, 4.0])

# 手計算
mu = x.mean()
var = x.var(unbiased=False)  # 母分散
sigma = torch.sqrt(var + 1e-5)
x_hat = (x - mu) / sigma

# PyTorch
ln = nn.LayerNorm(d, elementwise_affine=False)
y = ln(x)

assert torch.allclose(x_hat, y, atol=1e-4)
print(f"手計算: {x_hat}")
print(f"PyTorch: {y}")
```

### 10.2 BatchNorm vs LayerNorm の挙動比較

```python
import torch
import torch.nn as nn

# バッチ x 特徴量 = 2 x 3
x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

# BatchNorm: バッチ次元で正規化（各特徴量次元ごと）
bn = nn.BatchNorm1d(3, affine=False)
bn.train()
y_bn = bn(x)
print(f"BatchNorm:\n{y_bn}")
# 列ごとに平均0、分散1

# LayerNorm: 特徴量次元で正規化（各サンプルごと）
ln = nn.LayerNorm(3, elementwise_affine=False)
y_ln = ln(x)
print(f"LayerNorm:\n{y_ln}")
# 行ごとに平均0、分散1
```

### 10.3 残差接続の勾配流れ

```python
import torch

# 残差接続あり vs なしの勾配比較
def residual_block(x, use_residual=True):
    h = torch.tanh(x @ W1) @ W2
    return x + h if use_residual else h

d = 10
W1 = torch.randn(d, d, requires_grad=True) * 0.1
W2 = torch.randn(d, d, requires_grad=True) * 0.1

x = torch.randn(d)

# 残差あり
y_res = residual_block(x, use_residual=True)
y_res.sum().backward()
grad_res = W1.grad.clone()

W1.grad = None
W2.grad = None

# 残差なし
y_no = residual_block(x, use_residual=False)
y_no.sum().backward()
grad_no = W1.grad.clone()

print(f"残差ありの勾配ノルム: {grad_res.norm():.6f}")
print(f"残差なしの勾配ノルム: {grad_no.norm():.6f}")
# 残差ありの方が勾配が大きい（勾配消失が抑制される）
```

### 10.4 RMSNorm の実装

```python
import torch

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.gamma

# 検証
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
rmsnorm = RMSNorm(4)
y = rmsnorm(x)

# RMSNorm後の平均二乗は1に近い
rms = torch.sqrt(x.pow(2).mean())
expected = x / rms
assert torch.allclose(y / rmsnorm.gamma, expected, atol=1e-4)
print(f"RMSNorm: {y}")
```

### 10.5 勾配クリッピング

```python
import torch
import torch.nn as nn

# 大きな勾配を持つテンソル
grad = torch.tensor([100.0, 50.0, 25.0])
tau = 80.0

# クリッピング前のノルム
norm = grad.norm()
print(f"クリッピング前のノルム: {norm:.2f}")

# クリッピング
if norm > tau:
    grad_clipped = grad * (tau / norm)
else:
    grad_clipped = grad

print(f"クリッピング後のノルム: {grad_clipped.norm():.2f}")
assert abs(grad_clipped.norm().item() - tau) < 1e-5
```

---

## 11. まとめ

| 手法 | 正規化の方向 | 主要な効果 | LLM での使用 |
|---|---|---|---|
| BatchNorm | バッチ次元 | 学習安定化、正則化 | ほぼなし |
| LayerNorm | 特徴量次元 | バッチ非依存、系列対応 | 標準 |
| RMSNorm | 特徴量次元（シフトなし） | 計算効率、LayerNorm同等 | LLaMA など |
| 残差接続 | なし（スキップ） | 勾配消失の防止 | 必須 |
| 勾配クリッピング | なし | 勾配爆発の防止 | RNN/Transformer |
| 学習率スケジュール | なし | 学習の段階的制御 | 必須 |
| L2正則化/AdamW | なし | 過学習抑制 | 広く使用 |
| Dropout | なし | 共適応防止 | 学習時のみ |

---

## 演習問題

### 問1（手計算）：LayerNorm

入力 $\mathbf{x} = [2, 4, 6, 8]$ に対して LayerNorm（$\gamma = 1$、$\beta = 0$、$\epsilon = 0$）を適用した結果を手計算で求めよ。

### 問2（手計算）：BatchNorm の移動平均

ある特徴量次元のミニバッチ平均が順に $0.5$、$0.7$、$0.6$、$0.8$ であった。移動平均の減衰率 $\alpha = 0.9$ とすると、4ステップ後の移動平均はいくつか。

### 問3（手計算）：残差接続の勾配

$\mathbf{h}_{\mathrm{out}} = \mathbf{h}_{\mathrm{in}} + W \mathbf{h}_{\mathrm{in}}$、$L = \|\mathbf{h}_{\mathrm{out}}\|^2$ のとき、$\frac{\partial L}{\partial \mathbf{h}_{\mathrm{in}}}$ を求めよ。$W = \begin{bmatrix} 0.1 & 0 \\ 0 & 0.1 \end{bmatrix}$、$\mathbf{h}_{\mathrm{in}} = [1, 1]$ とする。

### 問4（手計算）：RMSNorm

入力 $\mathbf{x} = [1, 2, 3, 4]$ に対して RMSNorm（$\gamma = 1$、$\epsilon = 0$）を適用した結果を手計算で求めよ。LayerNorm の結果と比較せよ。

### 問5（コード）：正規化の分布変化

標準正規分布から $1000 \times 50$ の行列を生成し、各列の平均と分散を計算せよ。次に BatchNorm と LayerNorm を適用し、適用後の平均・分散を比較せよ。matplotlib でヒストグラムを描け。

### 問6（コード）：深いネットワークの勾配消失

$\mathbf{h}^{(l+1)} = \tanh(W \mathbf{h}^{(l)})$（$W$ は $50 \times 50$、初期値は標準正規分布）を 50 層繰り返したとき、入力 $\mathbf{h}^{(0)}$ に対する損失の勾配 $\|\frac{\partial L}{\partial \mathbf{h}^{(0)}}\|$ を測定せよ。残差接続 $\mathbf{h}^{(l+1)} = \mathbf{h}^{(l)} + \tanh(W \mathbf{h}^{(l)})$ の場合と比較せよ。

### 問7（コード）：学習率スケジュールの可視化

ウォームアップステップ $T_w = 1000$、最大学習率 $\eta_{\max} = 0.001$、総ステップ $T_{\max} = 10000$ のコサイン減衰スケジュールを実装し、学習率の推移をプロットせよ。

### 問8（理論）：LayerNorm のスケール不変性

任意のスカラー $c > 0$ と入力 $\mathbf{x}$ に対して、$\mathrm{LayerNorm}(c\mathbf{x}) = \mathrm{LayerNorm}(\mathbf{x})$ を証明せよ。RMSNorm についても同様に証明せよ。

### 問9（理論）：重み減衰の効果

L2正則化付きの更新式 $\boldsymbol{\theta}_{t+1} = (1 - \eta\lambda)\boldsymbol{\theta}_t - \eta \nabla L$ において、$\eta\lambda = 0.01$、$\|\boldsymbol{\theta}_t\| = 10$、$\|\nabla L\| = 1$ のとき、更新後の $\|\boldsymbol{\theta}_{t+1}\|$ の上界を求めよ。

### 問10（応用）：Transformer の正規化設計

Pre-LN と Post-LN の勾配流れを比較し、なぜ Pre-LN が深いモデルで優位かを数学的に説明せよ。具体的に、$L$ 層の Pre-LN Transformer で損失から入力までの勾配がどのように伝播するかを導出せよ。

---

<details>
<summary>解答を表示</summary>

### 問1

$\mu = \frac{2+4+6+8}{4} = 5$

$\sigma^2 = \frac{(2-5)^2 + (4-5)^2 + (6-5)^2 + (8-5)^2}{4} = \frac{9+1+1+9}{4} = 5$

$\sigma = \sqrt{5} \approx 2.236$

$$
\hat{\mathbf{x}} = \frac{[2, 4, 6, 8] - 5}{\sqrt{5}} = \frac{[-3, -1, 1, 3]}{\sqrt{5}} \approx [-1.3416, -0.4472, 0.4472, 1.3416]
$$

```python
import torch
import torch.nn as nn
x = torch.tensor([2., 4., 6., 8.])
ln = nn.LayerNorm(4, elementwise_affine=False)
print(ln(x))
```

### 問2

$\mu_{\mathrm{mov}}^{(0)} = 0$

$\mu_{\mathrm{mov}}^{(1)} = 0.9 \cdot 0 + 0.1 \cdot 0.5 = 0.05$

$\mu_{\mathrm{mov}}^{(2)} = 0.9 \cdot 0.05 + 0.1 \cdot 0.7 = 0.045 + 0.07 = 0.115$

$\mu_{\mathrm{mov}}^{(3)} = 0.9 \cdot 0.115 + 0.1 \cdot 0.6 = 0.1035 + 0.06 = 0.1635$

$\mu_{\mathrm{mov}}^{(4)} = 0.9 \cdot 0.1635 + 0.1 \cdot 0.8 = 0.14715 + 0.08 = 0.22715$

### 問3

$\mathbf{h}_{\mathrm{out}} = \mathbf{h}_{\mathrm{in}} + W\mathbf{h}_{\mathrm{in}} = (I + W)\mathbf{h}_{\mathrm{in}}$

$\mathbf{h}_{\mathrm{out}} = \begin{bmatrix} 1.1 & 0 \\ 0 & 1.1 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.1 \\ 1.1 \end{bmatrix}$

$L = 1.1^2 + 1.1^2 = 2.42$

$\frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}} = 2\mathbf{h}_{\mathrm{out}} = [2.2, 2.2]$

$\frac{\partial L}{\partial \mathbf{h}_{\mathrm{in}}} = (I + W)^\top \frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}} = \begin{bmatrix} 1.1 & 0 \\ 0 & 1.1 \end{bmatrix} \begin{bmatrix} 2.2 \\ 2.2 \end{bmatrix} = \begin{bmatrix} 2.42 \\ 2.42 \end{bmatrix}$

残差なしの場合：$\frac{\partial L}{\partial \mathbf{h}_{\mathrm{in}}} = W^\top \frac{\partial L}{\partial \mathbf{h}_{\mathrm{out}}} = \begin{bmatrix} 0.22 \\ 0.22 \end{bmatrix}$

残差接続により勾配が約 11 倍大きくなる。

### 問4

$\mathrm{RMS} = \sqrt{\frac{1^2 + 2^2 + 3^2 + 4^2}{4}} = \sqrt{\frac{30}{4}} = \sqrt{7.5} \approx 2.7386$

$$
\hat{\mathbf{x}} = \frac{[1, 2, 3, 4]}{2.7386} \approx [0.3651, 0.7303, 1.0954, 1.4606]
$$

LayerNorm（問1）では平均を引くため、値は正負混在する。RMSNorm は平均を引かないため、すべて正の値のままスケーリングされる。

### 問5

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# データ生成
torch.manual_seed(0)
x = torch.randn(1000, 50)

# BatchNorm
bn = nn.BatchNorm1d(50, affine=False)
bn.train()
x_bn = bn(x)

# LayerNorm
ln = nn.LayerNorm(50, elementwise_affine=False)
x_ln = ln(x)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].hist(x.mean(dim=0).numpy(), bins=20)
axes[0].set_title('Original: column means')
axes[1].hist(x_bn.mean(dim=0).numpy(), bins=20)
axes[1].set_title('BatchNorm: column means')
axes[2].hist(x_ln.mean(dim=-1).numpy(), bins=20)
axes[2].set_title('LayerNorm: row means')
plt.tight_layout()
plt.savefig('norm_comparison.png', dpi=150)
plt.show()
```

### 問6

```python
import torch

def compute_gradient_norm(use_residual=False, depth=50, dim=50):
    W = torch.randn(dim, dim) * 0.5
    h = torch.randn(dim, requires_grad=True)

    current = h
    for _ in range(depth):
        Wh = torch.tanh(current @ W)
        current = current + Wh if use_residual else Wh

    loss = current.sum()
    loss.backward()
    return h.grad.norm().item()

grad_no = compute_gradient_norm(use_residual=False)
grad_res = compute_gradient_norm(use_residual=True)
print(f"残差なし: {grad_no:.6f}")
print(f"残差あり: {grad_res:.6f}")
# 残差ありの方が勾配ノルムが大きい
```

### 問7

```python
import numpy as np
import matplotlib.pyplot as plt

T_w = 1000
T_max = 10000
eta_max = 0.001
eta_min = 0.0

schedule = []
for t in range(T_max):
    if t < T_w:
        eta = eta_max * (t / T_w)
    else:
        eta = eta_min + (eta_max - eta_min) * (1 + np.cos((t - T_w) / (T_max - T_w) * np.pi)) / 2
    schedule.append(eta)

plt.figure(figsize=(8, 4))
plt.plot(schedule)
plt.xlabel('Step')
plt.ylabel('Learning rate')
plt.title('Warmup + Cosine Annealing')
plt.axvline(T_w, color='red', linestyle='--', label='Warmup end')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('lr_schedule.png', dpi=150)
plt.show()
```

### 問8

LayerNorm：$\mathbf{x}' = c\mathbf{x}$ とすると、$\mu' = c\mu$、$\sigma' = c\sigma$ なので

$$
\hat{x}'_j = \frac{cx_j - c\mu}{c\sigma} = \frac{x_j - \mu}{\sigma} = \hat{x}_j
$$

RMSNorm：$\mathrm{RMS}(c\mathbf{x}) = \sqrt{\frac{1}{d}\sum_j c^2 x_j^2} = c \cdot \mathrm{RMS}(\mathbf{x})$ なので

$$
\hat{x}'_j = \frac{cx_j}{c \cdot \mathrm{RMS}(\mathbf{x})} = \frac{x_j}{\mathrm{RMS}(\mathbf{x})} = \hat{x}_j
$$

### 問9

三角不等式より

$$
\|\boldsymbol{\theta}_{t+1}\| = \|(1 - \eta\lambda)\boldsymbol{\theta}_t - \eta \nabla L\| \leq (1 - \eta\lambda)\|\boldsymbol{\theta}_t\| + \eta \|\nabla L\|
$$

$= 0.99 \cdot 10 + 0.01 \cdot 1 = 9.9 + 0.01 = 9.91$

### 問10

Post-LN：$\mathbf{h}_{l+1} = \mathrm{LN}(\mathbf{h}_l + f_l(\mathbf{h}_l))$

$\frac{\partial \mathbf{h}_{l+1}}{\partial \mathbf{h}_l} = \frac{\partial \mathrm{LN}}{\partial \mathbf{z}} \cdot (I + \frac{\partial f_l}{\partial \mathbf{h}_l})$ ここで $\mathbf{z} = \mathbf{h}_l + f_l(\mathbf{h}_l)$

LN の勾配は $O(1/\sqrt{d})$ 程度に抑えられるため、深い層では勾配が減衰する可能性がある。

Pre-LN：$\mathbf{h}_{l+1} = \mathbf{h}_l + f_l(\mathrm{LN}(\mathbf{h}_l))$

$\frac{\partial \mathbf{h}_{l+1}}{\partial \mathbf{h}_l} = I + \frac{\partial f_l}{\partial \mathrm{LN}} \cdot \frac{\partial \mathrm{LN}}{\partial \mathbf{h}_l}$

$I$ の項が直接残るため、$\frac{\partial f_l}{\partial \mathrm{LN}}$ が小さくても勾配が流れる。$L$ 層後の勾配は

$$
\frac{\partial L}{\partial \mathbf{h}_0} = \frac{\partial L}{\partial \mathbf{h}_L} \cdot \prod_{l=0}^{L-1} \left(I + \frac{\partial f_l}{\partial \mathrm{LN}_l} \cdot \frac{\partial \mathrm{LN}_l}{\partial \mathbf{h}_l}\right)
$$

各因子に $I$ が含まれるため、Post-LN より勾配消失が抑制される。

</details>
