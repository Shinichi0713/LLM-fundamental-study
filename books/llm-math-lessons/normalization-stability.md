---
title: "正規化と安定化 ― LayerNormと学習を壊れにくくする数学"
---

## なぜ正規化が必要か

深いニューラルネットワークでは、層を通るにつれて値のスケールが大きくなったり小さくなったりします。  
すると次の問題が起きやすくなります。

- 勾配爆発（値が大きくなりすぎて学習が壊れる）
- 勾配消失（値が小さくなりすぎて学習が進まない）
- 学習率の調整が難しい

これを抑える代表的な方法が **Layer Normalization（LayerNorm）** です。

## 平均と分散

正規化の前に、平均と分散を確認します。

ベクトル $\mathbf{x} = (x_1,\ldots,x_d)$ に対して、

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i
$$

$$
\sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2
$$

- 平均 $\mu$ は値の中心
- 分散 $\sigma^2$ はばらつきの大きさ
- 標準偏差 $\sigma$ は分散の平方根

:::message
実装では注意が必要です。PyTorch の `x.var()` は既定で分母 $1/(d-1)$ の**不偏分散**を返し、教科書の式（分母 $1/d$）と値が変わります。本書の式に合わせるには `x.var(unbiased=False)` を使います。
:::

## LayerNorm の式

LayerNorm は、1つのトークンの特徴ベクトル内で正規化します。入力が $X \in \mathbb{R}^{B \times n \times d}$（バッチ・系列・特徴）のとき、正規化が行われるのは**最後の軸 $d$ のみ**です。$B$ や $n$ は関係ありません。

$$
\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}
$$

$$
y_i = \gamma \hat{x}_i + \beta
$$

- $\epsilon$ は 0 除算を防ぐ小さな値（例: $10^{-5}$）
- $\gamma, \beta$ は学習可能パラメータ

### なぜ $\gamma, \beta$ が必要か

単に平均0・分散1に固定すると、表現力が落ちる場合があります。  
$\gamma, \beta$ によって、モデルは「必要なら元のスケールに戻す」ことも「別のスケールに調整する」こともできます。

## 具体例

$$
\mathbf{x} = [2, 4, 6, 8]
$$

平均は $\mu = 5$、分散は

$$
\sigma^2 = \frac{(2-5)^2 + (4-5)^2 + (6-5)^2 + (8-5)^2}{4} = 5
$$

標準偏差は $\sqrt{5} \approx 2.236$ なので、

$$
\hat{\mathbf{x}} \approx [-1.342,\; -0.447,\; 0.447,\; 1.342]
$$

値の中心とスケールがそろいました。

```python
import torch

x = torch.tensor([2.0, 4.0, 6.0, 8.0])

# 教科書の式どおり（分母 1/d）には unbiased=False を指定する
mu = x.mean()
var = x.var(unbiased=False)
assert torch.allclose(mu, torch.tensor(5.0))
assert torch.allclose(var, torch.tensor(5.0))

normalized = (x - mu) / torch.sqrt(var + 1e-5)
# 手計算した例
assert torch.allclose(normalized,
                      torch.tensor([-1.342, -0.447, 0.447, 1.342]),
                      atol=1e-3)
assert abs(normalized.mean()) < 1e-6                     # 平均0
assert abs(normalized.var(unbiased=False) - 1.0) < 1e-3  # 分散1
```

## BatchNorm との違い

| 手法 | 正規化する方向 | LLM との相性 |
| --- | --- | --- |
| BatchNorm | バッチ方向（同じ特徴量を複数サンプルで） | 系列長が可変な言語処理では扱いにくい |
| LayerNorm | 特徴方向（1サンプル内の次元で） | トークン単位で安定しやすい |

LLM ではバッチサイズや系列長が状況により変わるため、LayerNorm がよく使われます。

## Transformer での位置

Transformer ブロックでは、Attention や FFN の前後に LayerNorm と残差接続が置かれます。

代表的な形（Pre-Norm）は次のイメージです。

```text
x -> LayerNorm -> Attention -> + -> LayerNorm -> FFN -> +
^------------------------------|   ^--------------------|
        (residual)                      (residual)
```

残差接続は

$$
\mathbf{y} = \mathbf{x} + f(\mathbf{x})
$$

の形で、入力情報をそのまま次へ渡せるため勾配が流れやすくなります。  
LayerNorm と組み合わせることで、深いモデルでも学習が安定しやすくなります。

## RMSNorm という選択肢

最近の LLM では RMSNorm もよく使われます。  
RMSNorm は平均を引く代わりに、二乗平均平方根（RMS）でスケールを整えます。

$$
\mathrm{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

$$
\hat{x}_i = \frac{x_i}{\mathrm{RMS}(x)}
$$

計算が少し簡単で、実装効率の面で有利なことがあります。

## 数値安定性の視点

LayerNorm が効く理由は「魔法」ではなく、計算のスケールを制御しているからです。

- ソフトマックスは大きすぎる入力で不安定になる
- 勾配は層をまたぐ積で爆発・消失しやすい
- 正規化はこれらのスケールを管理しやすくする

第5章のソフトマックス安定化、第6章の勾配の話とつながるポイントです。

## まとめ

- LayerNorm は1トークンの特徴ベクトルを平均・分散で正規化する
- $\gamma, \beta$ により正規化後も表現力を保てる
- 残差接続と組み合わせることで深い Transformer を学習しやすくする
- RMSNorm などの派生も実用で広く使われている

次章では、ここまでの部品（Attention・FFN・正規化・残差）を1つのモデルに組み立てます。

## 演習

**問1（手計算）** $\mathbf{x} = [1, 3, 5]$ の平均・分散・標準偏差を求め、正規化したベクトルを計算せよ（$\sqrt{8/3} \approx 1.633$ を使ってよい）。

**問2（コード）** 問1を `assert` で確かめ、$\gamma = 2, \beta = 1$ を適用した結果も計算せよ。

**問3（思考）** LayerNorm の式から $\epsilon$ を取り除いた場合、どんな入力で計算が壊れるか説明せよ。

:::details 解答

**問1**

$\mu = (1 + 3 + 5)/3 = 3$、分散は $\{(1-3)^2 + 0 + (5-3)^2\}/3 = 8/3 \approx 2.667$、$\sigma \approx 1.633$。

$$
\hat{\mathbf{x}} = \frac{[1, 3, 5] - 3}{1.633} \approx [-1.225,\ 0,\ 1.225]
$$

**問2**

```python
import torch

x = torch.tensor([1.0, 3.0, 5.0])
mu = x.mean()
var = x.var(unbiased=False)          # 教科書は分母 1/d
assert torch.allclose(mu, torch.tensor(3.0))
assert torch.allclose(var, torch.tensor(8 / 3), atol=1e-6)

norm = (x - mu) / torch.sqrt(var + 1e-5)
assert torch.allclose(norm, torch.tensor([-1.225, 0.0, 1.225]), atol=1e-3)

y = 2 * norm + 1                     # γ=2, β=1
assert torch.allclose(y, torch.tensor([-1.449, 1.0, 3.449]), atol=1e-3)
```

**問3**

全要素が同じ値の入力（例: $[5, 5, 5]$）では分散が $0$ になり、$(x_i - \mu)/\sqrt{0 + \epsilon}$ の $\epsilon$ が無いと $0/0$ で NaN が出ます。$\epsilon$ はこの除算を防ぐための保険です。

:::
