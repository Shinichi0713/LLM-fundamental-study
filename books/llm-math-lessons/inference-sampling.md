---
title: "推論とサンプリング ― 確率分布からトークンを選ぶ"
---

## 生成は「1トークンずつ」の繰り返し

学習済みモデルは、系列全体の確率を一度に返すのではなく、**条件付き確率**を1つずつ出します。

$$
P(w_1, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, \ldots, w_{t-1})
$$

生成の手順は単純です。

1. プロンプトを forward して、最後の位置の logits を得る
2. logits を確率分布に変換し、トークンを1つ選ぶ
3. 系列に追加して 1 に戻る

ロジット $\in \mathbb{R}^{|V|}$ からどう選ぶかを決めるのが **サンプリング戦略** です。

## グレーディー（貪欲）選択とその限界

最も素朴なのは確率最大のトークンを選ぶこと。

$$
w_t = \arg\max_i P(w_t = i \mid w_{<t})
$$

確率が僅差でも同じ入力なら常に同じ出力になり、**同じ文が繰り返される**（退屈・ループ）問題が起きます。そこで確率に従ってランダムに選ぶ方法が使われます。

## 温度（temperature）

第5章で見たように、温度 $T$ で分布の鋭さを制御できます。

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

- $T < 1$: 分布が尖る（保守的・決定的な寄り）
- $T > 1$: 分布が平らになる（多様・破綻しやすい）
- $T \to 0$: greedy に近づく

### 数値例

$\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$ に $T = 0.5$ をかけると $\mathbf{z}/T = [4, 2, 0.2, -2]$ で、

$$
\mathrm{softmax} \approx [0.862,\ 0.117,\ 0.019,\ 0.002]
$$

温度を下げると1番目に集中し、上げると下位候補にも確率が回ります。

## top-k サンプリング

確率上位 $k$ 個の候補だけを残し、そこから選びます。

$$
\mathcal{C}_k = \{i : i \text{ は確率上位 } k \text{ 個}\}
$$

$\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$ で $k = 2$ なら候補は $\{0, 1\}$、$\{0.1, -1.0\}$ は排除されます。残った logits $[2.0, 1.0]$ の softmax は

$$
[0.731,\ 0.269]
$$

**明らかに馬鹿な候補を確率0にできる** と同時に、上位候補の間のばらつきは保てます。

## top-p（nucleus）サンプリング

累積確率が $p$ に達するまで最小の候補集合 $\mathcal{C}_p$ を使います。

$$
\mathcal{C}_p = \text{最小の集合で } \sum_{i \in \mathcal{C}_p} p_i \ge p
$$

確率分布の「裾の太さ」に応じて候補数が変わるのが特徴です（top-k は候補数が固定）。

例: $p_i = [0.5, 0.3, 0.15, 0.05]$ なら

| $p$ | 累積 | 候補数 |
| ---: | --- | ---: |
| 0.7 | $0.5 \to 0.8 \ge 0.7$ | 2 |
| 0.9 | $0.5 \to 0.8 \to 0.95 \ge 0.9$ | 3 |

温度・top-k・top-p は組み合わせて使うのが普通です。

## KV キャッシュ

生成ループで毎回 forward すると、**過去のトークンの Q・K・V を毎回計算し直す** ことになります。すでに計算済みの K・V は使い回せて、新しく来た1トークン分だけ追加すれば済みます。

この「各層の K・V を保存しておく」仕組みが **KV キャッシュ** です。

$$
K^{(\ell)}, V^{(\ell)} \in \mathbb{R}^{B \times h \times t \times d_k}
\quad (t = \text{現在までの系列長})
$$

### メモリはいくらか

1トークン分のキャッシュは「層数 $L$ × 2（KとV）× $d_{model}$」要素です。

$$
L \times 2 \times t \times d_{model} \times (\text{要素サイズ})
$$

$L = 32$、$d_{model} = 4096$、$t = 4096$、fp16（2バイト）なら

$$
32 \times 2 \times 4096 \times 4096 \times 2 \text{ byte} \approx 2.1\ \text{GB}
$$

系列が長いほどキャッシュが巨大になる理由が、この式で分かります。$O(n^2)$ の計算量（第9章）と並んで、長文処理のもう一つの課題です。

## サンプリングの実装

```python
import torch
import torch.nn.functional as F


def sample(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (|V|) -> 選択するトークン ID (スカラー)"""
    if temperature <= 0:                      # greedy
        return logits.argmax()

    logits = logits / temperature

    if top_k is not None:                     # 上位 k 以外を候補から外す
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p is not None:                     # 累積確率 p まで残す
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = sorted_probs.cumsum(-1)
        remove = (cum - sorted_probs) >= top_p          # 今の要素で p 未満のうちの1つ目まで
        sorted_logits = logits.gather(-1, sorted_idx)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")) \
                     .scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()
```

## 挙動を検証する

```python
logits = torch.tensor([2.0, 1.0, 0.1, -1.0])

# 1) greedy: 最大のロジットの位置
assert sample(logits, temperature=0) == 0

# 2) 温度 0.5 の分布（手計算した値）
p = F.softmax(logits / 0.5, dim=-1)
assert torch.allclose(p[:2], torch.tensor([0.862, 0.117]), atol=1e-3)

# 3) top-k=2 にすると分布が1番目により集中する
assert F.softmax(logits, dim=-1)[0] < \
       F.softmax(torch.tensor([2.0, 1.0]), dim=-1)[0]

# 4) top-p の候補数（手計算した表と一致）
def n_candidates(probs, p):
    cum = probs.cumsum(0)
    return int(((cum - probs) < p).sum())

probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
assert n_candidates(probs, 0.7) == 2
assert n_candidates(probs, 0.9) == 3
```

## まとめ

- 生成は「logits → 分布 → 1トークン選択 → 追加」の自回帰ループ
- greedy は同じ出力に引きずられるため、温度・top-k・top-p で分布を整える
- top-k は候補数固定、top-p は分布の裾に応じて候補数が可変
- KV キャッシュは計算済みの K・V を再利用するが、メモリは $O(t)$ で増える

次章では、こうして作ったモデルの性能を測る指標であるパープレキシティを見ます。

## 演習

**問1（手計算）** $\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$ について、(a) greedy の選択、(b) $T = 0.5$ の分布の先頭2つを求めよ（$e^4 \approx 54.6$、$e^2 \approx 7.39$、$e^{0.2} \approx 1.22$、$e^{-2} \approx 0.14$ を使う）。

**問2（手計算）** 同じ logits で $T = 1$ のときの top-$k$（$k = 2$）の分布を求めよ。また $p_i = [0.5, 0.3, 0.15, 0.05]$ に対する top-$p$ の候補数を $p = 0.7$ と $p = 0.9$ で求めよ。

**問3（コード）** 本編の `sample` と検証コードを実行し、greedy・温度・top-$p$ の候補数の assert が通ることを確認せよ。

**問4（計算）** KV キャッシュのサイズを、$L = 80$、$d_{model} = 8192$、$t = 131{,}072$（128Kコンテキスト）、要素が bf16（2バイト）のとき求めよ。系列長を2倍にするとどうなるかも述べよ。

:::details 解答

**問1**

- (a) greedy: 最大は $z_0 = 2.0$ より **トークン0**
- (b) 分母は $54.6 + 7.39 + 1.22 + 0.14 = 63.35$ なので

$$
\left[\frac{54.6}{63.35},\ \frac{7.39}{63.35},\ \ldots\right]
\approx [0.862,\ 0.117,\ 0.019,\ 0.002]
$$

**問2**

top-$k$（$k=2$）は候補が $[2.0, 1.0]$。分母 $7.39 + 2.72 = 10.11$ で

$$
[0.731,\ 0.269]
$$

top-$p$ の候補数は、$p = 0.7$ なら $0.5 < 0.7$ かつ $0.5 + 0.3 = 0.8 \ge 0.7$ より **2個**、$p = 0.9$ なら $0.95 \ge 0.9$ まで進むので **3個**。

**問3**

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.1, -1.0])
assert sample(logits, temperature=0) == 0

p = F.softmax(logits / 0.5, dim=-1)
assert torch.allclose(p[:2], torch.tensor([0.862, 0.117]), atol=1e-3)

def n_candidates(probs, p):
    cum = probs.cumsum(0)
    return int(((cum - probs) < p).sum())

probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
assert n_candidates(probs, 0.7) == 2
assert n_candidates(probs, 0.9) == 3
```

**問4**

要素数は

$$
80 \times 2 \times 131{,}072 \times 8{,}192 = 171{,}798{,}691{,}840
$$

bf16（2バイト）で

$$
171{,}798{,}691{,}840 \times 2 \approx 343.6\ \text{GB}
$$

（1系列分。バッチ分は $B$ 倍）。系列長 $t$ は式に線形に掛かるため、**長さを2倍にするとキャッシュも2倍** になります。長文対応では、このキャッシュの削減（MQA/GQA、量子化、オフロードなど）が重要になります。

:::
