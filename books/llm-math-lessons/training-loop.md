---
title: "学習ループとマスキング ― データから勾配までの実装"
---

## 学習ループでやること

第6章・第7章で「勾配を求め、損失を下げる」と言いました。本章ではその一連の流れを、実装に落とし込みます。

1. 文章をトークン ID 列にする
2. 入力と正解を **1つずらして** 用意する
3. ミニバッチを作って forward
4. バリデーション位置だけを対象に損失を計算する
5. `backward` → クリップ → `step`

## 入力と正解のずらし

次トークン予測では、各位置の正解は「その位置の入力の次のトークン」です。

```text
トークン列:  the   cat   sat   down
入力 x    :  the   cat   sat
正解 y    :  cat   sat   down
```

ID 列を $[t_1, t_2, \ldots, t_n]$ とすると、

$$
\mathbf{x} = [t_1, \ldots, t_{n-1}],\quad
\mathbf{y} = [t_2, \ldots, t_n]
$$

$$
L = -\frac{1}{n-1} \sum_{i=1}^{n-1} \log P(y_i \mid \mathbf{x}_{\le i})
$$

第7章で出した「平均負の対数尤度」が、そのままこのループの損失になります。

## ロジットの reshape と損失

forward の出力は logits $\in \mathbb{R}^{B \times n \times |V|}$ ですが、損失関数は「サンプルごとの分類」を受け取ります。次のように flatten します。

$$
\underbrace{B \times n \times |V|}_{\text{logits}}
\;\longrightarrow\;
\underbrace{(Bn) \times |V|}_{\text{分類問題として}}
,\quad
\underbrace{B \times n}_{\text{targets}}
\;\longrightarrow\;
\underbrace{(Bn)}_{\text{ラベル列}}
$$

```python
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
```

この1行の shape の変化を説明できることが、実装 debugging の起点になります。

## パディングと loss masking

バッチ内の系列は長さがバラバラなので、短い系列を埋め合わせます（padding）。**埋めた位置は損失に含めてはいけません**（モデルが「正解＝パディング」だと学習してしまうため）。

PyTorch の `cross_entropy` は `ignore_index` を指定したラベルを損失の平均から除外します。慣例として `-100` を使います。

```python
targets = torch.tensor([[1, 2, -100, -100],     # 2トークン分だけ有効
                        [3, -100, -100, -100]])  # 1トークン分だけ有効
```

有効位置の集合を $M$ とすれば、損失は

$$
L = -\frac{1}{|M|} \sum_{i \in M} \log P(y_i \mid \cdot)
$$

**分母が有効トークン数** になる点がポイントです（全トークンで割ると padding の分だけ損失が小さく見えて、学習が歪みます）。

## 勾配クリップと学習率スケジュール

### 勾配クリップ

勾配ベクトルのノルムが閾値 $c$ を超えたら、全体を等倍に縮めます。

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\left(1, \frac{c}{\|\mathbf{g}\|}\right)
$$

方向は変えず、**大きさだけ**を制限します。$\|\mathbf{g}\| = 5$、$c = 1$ なら5分の1に縮みます。

### 学習率スケジュール

冒頭は学習率を 0 から線形に上げる **ウォームアップ**、その後 **コサイン減衰** で下げる、が定番です。

$$
\eta_t =
\begin{cases}
\eta_{\max} \cdot \dfrac{t}{T_w} & (t < T_w) \\[6pt]
\eta_{\max} \cdot \dfrac{1}{2}\left(1 + \cos\left(\pi \dfrac{t - T_w}{T - T_w}\right)\right) & (\text{それ以降})
\end{cases}
$$

まだ安定していない初期に大きい学習率を当てない（ウォームアップ）、後半は細かく詰める（減衰）という意図です。

## 完全な学習ループ

合成データで「次のトークン＝現在のトークン+1」という規則を学習させます。1ループの構造がそのまま本物の学習と同じです。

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
    seq = (start + steps) % V                    # (B, n) の規則的な系列
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()  # 入力 / 正解（1つずらす）

x, y = make_batch()
assert x.shape == (B, n - 1) and y.shape == (B, n - 1)
assert torch.equal((x + 1) % V, y)               # ずらしの規則を確認

model = TinyGPT(vocab=V, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=n)  # 第12章のモデル
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

losses = []
for step in range(300):
    # 1) 学習率スケジュール（ウォームアップ + コサイン減衰）
    T_w, T = 30, 300
    if step < T_w:
        lr = 1e-3 * step / T_w
    else:
        lr = 1e-3 * 0.5 * (1 + math.cos(math.pi * (step - T_w) / (T - T_w)))
    for g in opt.param_groups:
        g["lr"] = lr

    # 2) forward と損失（（B, n, V) -> (B*n, V)）
    logits = model(x)                              # (B, n, V)
    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))

    # 3) 勾配計算 → クリップ → 更新
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())

assert losses[0] > 1.5          # 初期は乱猜に近い（ln 8 ≈ 2.08）
assert losses[-1] < 0.5         # 規則を学習できた
print(f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
```

## mask の効き方を検証する

```python
logits = torch.randn(2, 4, V)
targets = torch.tensor([[1, 2, -100, -100],
                        [3, -100, -100, -100]])

loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1),
                       ignore_index=-100)

# 有効な位置だけを平均したものと一致するはず
valid = targets.reshape(-1) != -100
manual = F.cross_entropy(logits.reshape(-1, V)[valid],
                         targets.reshape(-1)[valid])
assert torch.allclose(loss, manual)
assert valid.sum() == 3            # 分母は 3（= 4*2 ではない）
```

`ignore_index` が効いていると、分母は有効トークン数の 3 になります。ここが崩れると「パディングを予測するモデル」が出来上がります。

## まとめ

- 入力と正解は1トークンずらし、損失は平均負の対数尤度
- logits は $(B, n, |V|) \to (Bn, |V|)$ に flatten してから `cross_entropy` を渡す
- padding は `ignore_index=-100` で損失から除外（分母も有効トークン数）
- ゼロクリップ（勾配クリップ）とウォームアップ＋コサイン減衰が安定化の定番

次章では、学習したモデルからトークンを生成する「推論とサンプリング」を見ます。

## 演習

**問1（手計算）** トークン列 $[5, 6, 7, 0]$（$V = 8$）から作る入力 $\mathbf{x}$ と正解 $\mathbf{y}$ を書け。またこの系列が上の `make_batch` の規則を満たすか確かめよ。

**問2（shape）** $B = 4$、$n = 128$、$|V| = 50{,}257$ のとき、logits と targets を `cross_entropy` に渡す直前の shape は？また logits テンソルの要素数と fp32 メモリは？

**問3（コード）** `ignore_index` の検証コードを実行し、`valid.sum() == 3` が成り立つことと、分母を全トークン数（8）で割った場合は損失が異なることを確認せよ。

**問4（思考）** ウォームアップを無効にして最初から $\eta_{\max}$ で学習すると何が起きうるか、初期の勾配のばらつきの観点から説明せよ。

:::details 解答

**問1**

$$
\mathbf{x} = [5, 6, 7],\quad \mathbf{y} = [6, 7, 0]
$$

規則は $t_{i+1} = (t_i + 1) \bmod 8$ で、$5 \to 6 \to 7 \to 0$ と満たしています。

**問2**

- logits: $(4, 128, 50257) \to$ flatten して $(512, 50257)$
- targets: $(4, 128) \to$ flatten して $(512)$
- logits の要素数 $4 \times 128 \times 50{,}257 = 25{,}731{,}072$、fp32 で約 103MB（$B \times n$ が大きいほど出力層が重い理由がここにあります）

**問3**

```python
import torch
import torch.nn.functional as F

V = 8
logits = torch.randn(2, 4, V)
targets = torch.tensor([[1, 2, -100, -100],
                        [3, -100, -100, -100]])

loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1),
                       ignore_index=-100)
valid = targets.reshape(-1) != -100
assert valid.sum() == 3

# 分母が違うと値も違う（正しくは有効位置の平均）
loss_all = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1).clamp(min=0))
assert not torch.allclose(loss, loss_all)
```

**問4**

初期の勾配は乱数に近く、方向も大きさも不安定です。大きい学習率でそのまま更新すると、パラメータが急激に飛んで**損失が発散**したり、後で有効だった方向を消してしまったりします。ウォームアップは「勾配の統計（Adam のモーメント）が落ち着くまで学習率を上げない」期間として機能します。

:::
