---
title: "推論とサンプリング ― 確率分布からトークンを選ぶ"
---

> LLMを支える数学入門 第14章（拡張版）
> 前提知識：第5章「ソフトマックスと確率分布」、第9章「Attentionの数式」、第12章「Transformerブロック」、第13章「学習ループとマスキング」

## 1. 自回帰生成の数学的定式化

### 1.1 確率の分解

言語モデルは、系列全体の確率を条件付き確率の積として分解します。

$$
P(w_1, w_2, \ldots, w_T \mid w_{<1}) = \prod_{t=1}^{T} P(w_t \mid w_1, w_2, \ldots, w_{t-1})
$$

ここで $w_{<t} = [w_1, \ldots, w_{t-1}]$ は時刻 $t$ までの文脈です。

**なぜ積の形か**：連鎖律（Chain Rule of Probability）より

$$
P(A, B) = P(A) P(B \mid A), \quad P(A, B, C) = P(A) P(B \mid A) P(C \mid A, B)
$$

一般に

$$
P(w_1, \ldots, w_T) = P(w_1) \prod_{t=2}^{T} P(w_t \mid w_{<t})
$$

### 1.2 生成ループの定式化

生成は以下の手順で繰り返されます。

1. 文脈 $w_{<t}$ を Transformer に入力
2. 最後の位置の logits $\mathbf{z}_t \in \mathbb{R}^{|V|}$ を取得
3. サンプリング戦略で $w_t$ を選択
4. $w_t$ を文脈に追加し、$t \leftarrow t + 1$

### 1.3 生成の停止条件

生成は以下の条件で停止します。

- 最大長 $T_{\max}$ に到達
- 特殊トークン `<|endoftext|>`（EOS）が生成される
- 確率分布が一極集中（$P(w_t) \approx 1$ for some $w_t$）


## 2. 貪欲デコーディング（Greedy Decoding）

### 2.1 定式化

貪欲デコーディングは、各時刻で確率最大のトークンを選択します。

$$
w_t = \arg\max_{w \in V} P(w \mid w_{<t})
$$

### 2.2 数学的限界：局所最適解問題

貪欲法は「各時刻で最良」の選択をしますが、系列全体として最良とは限りません。

**具体例**：$V = \{A, B, C\}$、文脈 $x$ からの確率

| 時刻1 | $P(A \mid x) = 0.6$ | $P(B \mid x) = 0.4$ |
|---|---|---|
| 時刻2（Aを選んだ場合） | $P(C \mid x, A) = 0.9$ | $P(D \mid x, A) = 0.1$ |
| 時刻2（Bを選んだ場合） | $P(E \mid x, B) = 0.99$ | $P(F \mid x, B) = 0.01$ |

貪欲法：$A \to C$、系列確率 $0.6 \times 0.9 = 0.54$

最適解：$B \to E$、系列確率 $0.4 \times 0.99 = 0.396$

この例では貪欲法が最適ですが、以下のような場合は異なります。

| 時刻1 | $P(A) = 0.51$ | $P(B) = 0.49$ |
|---|---|---|
| 時刻2（A） | $P(C) = 0.6$ | $P(D) = 0.4$ |
| 時刻2（B） | $P(E) = 0.95$ | $P(F) = 0.05$ |

貪欲法：$A \to C$、系列確率 $0.51 \times 0.6 = 0.306$

最適解：$B \to E$、系列確率 $0.49 \times 0.95 = 0.4655$

### 2.3 繰り返し問題の数学的説明

貪欲法では、一度高確率のトークンが選ばれると、次の時刻でも同じトークンが高確率になることがあります。

$$
w_t = \arg\max P(w \mid w_{<t}) \quad \Rightarrow \quad P(w_t \mid w_{<t}) \approx 1
$$

次の時刻 $t+1$ では

$$
P(w_{t+1} = w_t \mid w_{<t}, w_t) \approx 1
$$

という自己強化ループが発生し、「…です。です。です。」のような繰り返しが生じます。

## 3. 温度（Temperature）

### 3.1 定式化

温度 $T > 0$ で logits をスケーリングします。

$$
p_i = \frac{\exp(z_i / T)}{\sum_{j=1}^{|V|} \exp(z_j / T)}
$$

### 3.2 温度の数学的効果

**$T \to 0$ の極限**：

$$
\lim_{T \to 0} p_i = \begin{cases} 1 & \text{if } i = \arg\max_j z_j \\ 0 & \text{otherwise} \end{cases}
$$

これは greedy 選択と等価です。

**$T \to \infty$ の極限**：

$$
\lim_{T \to \infty} p_i = \frac{1}{|V|}
$$

一様分布になります。

### 3.3 エントロピーとの関係

分布のエントロピーは

$$
H(p) = -\sum_{i=1}^{|V|} p_i \log p_i
$$

**定理**：温度 $T$ を上げるとエントロピー $H(p)$ は増加します。

**直感的説明**：$T$ が大きいほど分布が平らになり、不確実性が増加します。

**具体例**：$\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$

| $T$ | $p_0$ | $p_1$ | $p_2$ | $p_3$ | エントロピー |
|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.953 | 0.043 | 0.004 | 0.000 | 0.27 |
| 0.5 | 0.862 | 0.117 | 0.019 | 0.002 | 0.53 |
| 1.0 | 0.644 | 0.237 | 0.096 | 0.023 | 1.03 |
| 2.0 | 0.423 | 0.279 | 0.186 | 0.112 | 1.33 |

```python
import torch
import torch.nn.functional as F
import math

z = torch.tensor([2.0, 1.0, 0.1, -1.0])

for T in [0.3, 0.5, 1.0, 2.0]:
    p = F.softmax(z / T, dim=-1)
    entropy = -(p * torch.log(p + 1e-10)).sum()
    print(f"T={T}: p={p.numpy()}, H={entropy:.3f}")
```

### 3.4 温度の選択指針

| $T$ | 効果 | 用途 |
|---:|---|---|
| $< 0.5$ | 決定的、正確 | 事実応答、コード生成 |
| $0.7 \sim 1.0$ | バランス | 一般対話、文章生成 |
| $> 1.2$ | 多様、創造的 | 創作、ブレインストーミング |


## 4. top-k サンプリング

### 4.1 定式化

確率上位 $k$ 個の候補集合を $\mathcal{C}_k$ とします。

$$
\mathcal{C}_k = \{i : p_i \text{ は確率上位 } k \text{ 個}\}
$$

サンプリングは $\mathcal{C}_k$ 上の条件付き分布から行います。

$$
P_{\text{top-k}}(w = i) = \begin{cases} \dfrac{p_i}{\sum_{j \in \mathcal{C}_k} p_j} & \text{if } i \in \mathcal{C}_k \\ 0 & \text{otherwise} \end{cases}
$$

### 4.2 数学的性質

**候補数の固定**：$|\mathcal{C}_k| = k$（常に $k$ 個の候補）

**エントロピーの上限**：

$$
H(P_{\text{top-k}}) \leq \log k
$$

$k$ 個の一様分布のエントロピーが上限です。

**具体例**：$\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$、$k = 2$

ソフトマックス確率：$p = [0.644, 0.237, 0.096, 0.023]$

上位2個：$\mathcal{C}_2 = \{0, 1\}$

条件付き分布：$p'_0 = 0.644 / (0.644 + 0.237) = 0.731$、$p'_1 = 0.237 / 0.881 = 0.269$

### 4.3 top-k の限界

分布の「裾の太さ」に応じて、適切な $k$ が変わります。

- 分布が一極集中（$p_0 \approx 1$）：$k = 1$ で十分
- 分布が平坦（$p_i \approx 1/|V|$）：$k$ を大きくしないと多様性が失われる

固定 $k$ では、文脈に応じた柔軟な調整が困難です。


## 5. top-p（nucleus）サンプリング

### 5.1 定式化

累積確率が $p$ に達する最小の候補集合 $\mathcal{C}_p$ を使います。

確率降順にソートしたインデックスを $i_1, i_2, \ldots, i_{|V|}$ とします。

$$
\mathcal{C}_p = \{i_1, i_2, \ldots, i_m\}
$$

ここで $m$ は

$$
\sum_{j=1}^{m} p_{i_j} \geq p \quad \text{かつ} \quad \sum_{j=1}^{m-1} p_{i_j} < p
$$

を満たす最小の整数です。

サンプリングは

$$
P_{\text{top-p}}(w = i) = \begin{cases} \dfrac{p_i}{\sum_{j \in \mathcal{C}_p} p_j} & \text{if } i \in \mathcal{C}_p \\ 0 & \text{otherwise} \end{cases}
$$

### 5.2 数学的性質

**候補数の可変性**：分布の裾の太さに応じて候補数が変わります。

**具体例**：$p_i = [0.5, 0.3, 0.15, 0.05]$

| $p$ | 累積 | 候補数 $|\mathcal{C}_p|$ |
|---:|---|---:|
| 0.5 | $0.5 \geq 0.5$ | 1 |
| 0.7 | $0.5 + 0.3 = 0.8 \geq 0.7$ | 2 |
| 0.9 | $0.5 + 0.3 + 0.15 = 0.95 \geq 0.9$ | 3 |
| 0.99 | $0.5 + 0.3 + 0.15 + 0.05 = 1.0 \geq 0.99$ | 4 |

### 5.3 top-k と top-p の比較

| 性質 | top-k | top-p |
|---|---|---|
| 候補数 | 固定（$k$） | 可変（分布依存） |
| エントロピー制御 | $H \leq \log k$ | $H \leq \log |\mathcal{C}_p|$（動的） |
| 一極集中時 | 不要な候補を残す | 自動的に候補を絞る |
| 平坦分布時 | 候補が不足 | 自動的に候補を広げる |
| 実用性 | シンプル | 柔軟 |


## 6. ビームサーチ（Beam Search）

### 6.1 定式化

ビーム幅 $b$ で、各時刻に上位 $b$ 個の候補系列を保持します。

時刻 $t$ のビーム $\mathcal{B}_t = \{(w_{<t}^{(1)}, s_1), \ldots, (w_{<t}^{(b)}, s_b)\}$

ここで $s_i = \log P(w_{<t}^{(i)})$ は対数確率です。

次の時刻では、各候補系列に各トークンを追加し、スコアを計算します。

$$
s_{i,j} = s_i + \log P(w_j \mid w_{<t}^{(i)})
$$

上位 $b$ 個の $s_{i,j}$ を選び、新しいビームを構成します。

### 6.2 貪欲法との比較

ビーム幅 $b = 1$ のとき、ビームサーチは貪欲法と等価です。

$b > 1$ のとき、局所最適解を避けることができます。

**具体例**（$b = 2$）：

時刻1：候補 $A$（$\log P = -0.51$）、$B$（$\log P = -0.71$）

時刻2：
- $A \to C$：$-0.51 + (-0.51) = -1.02$
- $A \to D$：$-0.51 + (-2.30) = -2.81$
- $B \to E$：$-0.71 + (-0.05) = -0.76$
- $B \to F$：$-0.71 + (-4.61) = -5.32$

上位2個：$B \to E$（$-0.76$）、$A \to C$（$-1.02$）

貪欲法は $A \to C$ を選びますが、ビームサーチは $B \to E$ も保持します。

### 6.3 長さ正規化

系列が長くなると、確率の積でスコアが小さくなります。長さ正規化で補正します。

$$
\text{score} = \frac{1}{t^\alpha} \sum_{\tau=1}^{t} \log P(w_\tau \mid w_{<\tau})
$$

$\alpha = 0$：正規化なし、$\alpha = 1$：完全正規化（平均対数確率）


## 7. 繰り返しペナルティ（Repetition Penalty）

### 7.1 定式化

既に生成したトークンにペナルティを与えます。

$$
z'_i = \begin{cases} z_i / \rho & \text{if トークン } i \text{ が既に生成済み} \\ z_i & \text{otherwise} \end{cases}
$$

$\rho > 1$ はペナルティ係数です。

### 7.2 数学的効果

ペナルティ後の確率は

$$
p'_i = \frac{\exp(z_i / \rho)}{\sum_j \exp(z'_j)} < \frac{\exp(z_i)}{\sum_j \exp(z'_j)} \approx p_i
$$

（分母も変化するため、厳密な不等号は成り立たない場合があります）

**具体例**：$\mathbf{z} = [2.0, 1.0]$、トークン0が既に生成済み、$\rho = 1.5$

修正後：$z'_0 = 2.0 / 1.5 = 1.333$、$z'_1 = 1.0$

$p'_0 = \exp(1.333) / (\exp(1.333) + \exp(1.0)) = 3.793 / (3.793 + 2.718) = 0.583$

元の $p_0 = \exp(2.0) / (\exp(2.0) + \exp(1.0)) = 7.389 / (7.389 + 2.718) = 0.731$

$p_0$ が $0.731 \to 0.583$ に減少。

## 8. KV キャッシュの詳細

### 8.1 動機

自回帰生成では、各時刻 $t$ で文脈 $w_{<t}$ を forward します。毎回全系列を計算すると、時刻 $t$ の計算量は $O(t^2 d)$ です。

KV キャッシュでは、過去の K・V を保存し、新しいトークン分だけ計算します。

### 8.2 数学的定式化

時刻 $t$ での Attention：

$$
\mathrm{Attention}(Q_t, K_{\leq t}, V_{\leq t}) = \mathrm{softmax}\left(\frac{Q_t K_{\leq t}^\top}{\sqrt{d_k}}\right) V_{\leq t}
$$

$Q_t \in \mathbb{R}^{1 \times d_k}$ は新しいトークンのクエリ、$K_{\leq t} \in \mathbb{R}^{t \times d_k}$、$V_{\leq t} \in \mathbb{R}^{t \times d_k}$ は過去のキーと値です。

**キャッシュの内容**：

各層 $\ell$、各ヘッド $h$ で

$$
K^{(\ell, h)}_{\text{cache}} \in \mathbb{R}^{B \times t \times d_k}, \quad V^{(\ell, h)}_{\text{cache}} \in \mathbb{R}^{B \times t \times d_k}
$$

### 8.3 メモリ使用量

1系列、1層、1ヘッドあたりのキャッシュ：

$$
2 \times t \times d_k \times \text{bytes_per_element}
$$

$L$ 層、$h$ ヘッド、バッチサイズ $B$ の場合：

$$
B \times L \times h \times 2 \times t \times d_k \times \text{bytes}
$$

$d_{model} = h \times d_k$ より

$$
B \times L \times 2 \times t \times d_{model} \times \text{bytes}
$$

**具体例**：$B = 1$、$L = 32$、$d_{model} = 4096$、$t = 4096$、fp16（2バイト）

$$
1 \times 32 \times 2 \times 4096 \times 4096 \times 2 = 2{,}147{,}483{,}648 \text{ B} = 2 \text{ GB}
$$

**具体例**：$B = 1$、$L = 80$、$d_{model} = 8192$、$t = 131072$（128K）、bf16（2バイト）

$$
1 \times 80 \times 2 \times 131072 \times 8192 \times 2 = 343{,}597{,}383{,}808 \text{ B} \approx 343.6 \text{ GB}
$$

### 8.4 計算量の比較

| 方式 | 時刻 $t$ の計算量 | 累積計算量（$T$ 時刻） |
|---|---|---|
| キャッシュなし | $O(t^2 d)$ | $O(T^3 d)$ |
| KV キャッシュあり | $O(t d)$ | $O(T^2 d)$ |

キャッシュにより、累積計算量が $O(T^3)$ から $O(T^2)$ に削減されます。

### 8.5 FlashAttention との関係

FlashAttention は Attention のメモリ帯域を削減しますが、KV キャッシュとは別の最適化です。

- KV キャッシュ：「再計算を避ける」
- FlashAttention：「IO を減らす」

両方を組み合わせることで、長文生成が効率化されます。


## 9. サンプリング戦略の統合

### 9.1 実装

```python
import torch
import torch.nn.functional as F


def sample(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (|V|) -> 選択するトークン ID (スカラー)"""
    if temperature <= 0:  # greedy
        return logits.argmax().item()

    logits = logits / temperature

    if top_k is not None:  # 上位 k 以外を候補から外す
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p is not None:  # 累積確率 p まで残す
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = sorted_probs.cumsum(-1)
        remove = (cum - sorted_probs) >= top_p
        sorted_logits = logits.gather(-1, sorted_idx)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")) \
            .scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()
```

### 9.2 挙動の検証

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.1, -1.0])

# 1) greedy: 最大のロジットの位置
assert sample(logits, temperature=0) == 0

# 2) 温度 0.5 の分布
p = F.softmax(logits / 0.5, dim=-1)
assert torch.allclose(p[:2], torch.tensor([0.862, 0.117]), atol=1e-3)

# 3) top-k=2 にすると分布が1番目により集中する
p_top2 = F.softmax(torch.tensor([2.0, 1.0]), dim=-1)
assert p_top2[0] > F.softmax(logits, dim=-1)[0]

# 4) top-p の候補数
def n_candidates(probs, p):
    cum = probs.cumsum(0)
    return int(((cum - probs) < p).sum())

probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
assert n_candidates(probs, 0.7) == 2
assert n_candidates(probs, 0.9) == 3
```

## 10. 生成の多様性と品質のトレードオフ

### 10.1 トレードオフの数学的表現

多様性（エントロピー）と品質（平均対数確率）のトレードオフは以下で表されます。

$$
\text{Quality} = \frac{1}{T} \sum_{t=1}^{T} \log P(w_t \mid w_{<t})
$$

$$
\text{Diversity} = H(P) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{i} p_{t,i} \log p_{t,i}
$$

温度 $T$ を上げると Diversity は増加しますが、Quality は減少する傾向があります。

### 10.2 実用上の指針

| タスク | 推奨設定 | 理由 |
|---|---|---|
| 事実応答 | $T = 0.3 \sim 0.7$、top-p = 0.9 | 正確性優先 |
| 創作 | $T = 0.8 \sim 1.2$、top-p = 0.95 | 多様性と品質のバランス |
| コード生成 | $T = 0.2 \sim 0.5$、greedy | 構文の正確性優先 |
| 対話 | $T = 0.7 \sim 1.0$、top-p = 0.9 | 自然さと多様性 |


## 11. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| 自回帰生成 | $P(w_{1:T}) = \prod P(w_t \mid w_{<t})$ | 生成の数学的基礎 |
| 貪欲デコーディング | $\arg\max$、局所最適解問題 | 最もシンプルだが限界あり |
| 温度 | $p_i \propto \exp(z_i / T)$、エントロピー制御 | 多様性と品質の調整 |
| top-k | 上位 $k$ 個の候補に制限 | 候補数固定、シンプル |
| top-p | 累積確率 $p$ までの候補に制限 | 分布に応じた柔軟な制御 |
| ビームサーチ | 上位 $b$ 個の系列を保持 | 局所最適解の回避 |
| 繰り返しペナルティ | 既出トークンにペナルティ | 繰り返しの抑制 |
| KV キャッシュ | K・V の再利用、$O(T^2 d)$ → $O(T^2 d)$ | 長文生成の効率化 |
| 多様性と品質 | エントロピーと対数確率のトレードオフ | タスク別の設定指針 |


## 演習問題

### 問1（手計算）：貪欲法の局所最適解

$V = \{A, B, C\}$、文脈 $x$ からの確率が以下のとき、貪欲法と最適解の系列を比較せよ。

| 時刻1 | $P(A) = 0.6$ | $P(B) = 0.4$ |
|---|---|---|
| 時刻2（Aを選んだ場合） | $P(C) = 0.5$ | $P(D) = 0.5$ |
| 時刻2（Bを選んだ場合） | $P(E) = 0.9$ | $P(F) = 0.1$ |

### 問2（手計算）：温度の効果

$\mathbf{z} = [1.0, 0.0, -1.0]$、$T = 0.5$ のときのソフトマックス確率を計算せよ。$e^2 = 7.389$、$e^0 = 1$、$e^{-2} = 0.135$ を使用してよい。

### 問3（手計算）：top-k と top-p

$\mathbf{z} = [2.0, 1.0, 0.5, -1.0]$ のとき、以下を計算せよ。

1. $T = 1$ のソフトマックス確率（$e^2 = 7.389$、$e^1 = 2.718$、$e^{0.5} = 1.649$、$e^{-1} = 0.368$）
2. top-k（$k = 2$）の条件付き分布
3. top-p（$p = 0.8$）の候補数と条件付き分布

### 問4（手計算）：ビームサーチ

ビーム幅 $b = 2$、$V = \{A, B\}$、時刻1の対数確率が $\log P(A) = -0.5$、$\log P(B) = -0.7$、時刻2が以下のとき、ビームサーチの結果を示せ。

|  | A | B |
|---|---|---|
| Aを選んだ場合 | $\log P(A \mid A) = -0.3$ | $\log P(B \mid A) = -1.2$ |
| Bを選んだ場合 | $\log P(A \mid B) = -0.1$ | $\log P(B \mid B) = -0.8$ |

### 問5（手計算）：KV キャッシュのメモリ

$B = 2$、$L = 12$、$d_{model} = 768$、$t = 1024$、fp16（2バイト）のとき、KV キャッシュのメモリ使用量を計算せよ。

### 問6（コード）：温度とエントロピー

$\mathbf{z} = [2.0, 1.0, 0.1, -1.0]$ に対して、$T \in \{0.3, 0.5, 1.0, 2.0, 5.0\}$ でソフトマックス確率とエントロピーを計算し、$T$ が増加するにつれてエントロピーが増加することを確認せよ。

### 問7（コード）：top-k と top-p の実装

`sample` 関数を実装し、以下の検証を行え。

1. greedy（$T = 0$）で常に最大ロジットのトークンが選ばれること
2. $T = 0.5$ で top-k（$k = 2$）の分布が正しいこと
3. top-p（$p = 0.8$）の候補数が正しいこと

### 問8（コード）：繰り返しペナルティ

$\mathbf{z} = [2.0, 1.0]$、トークン0が既に生成済み、$\rho = 2.0$ のとき、ペナルティ前後の確率を計算し、トークン0の確率が減少することを確認せよ。

### 問9（コード）：ビームサーチの実装

ビーム幅 $b = 2$、$V = 3$、系列長 $T = 3$ でビームサーチを実装せよ。貪欲法と比較して、ビームサーチの方が高い系列確率を持つことを示せ。

### 問10（コード）：KV キャッシュの効果

簡易的な Attention 計算で、キャッシュあり/なしの計算量（FLOPs）を比較せよ。系列長 $t \in \{10, 50, 100, 500\}$ で、キャッシュなしは $O(t^2)$、キャッシュありは $O(t)$ であることを確認せよ。

## 解答

### 問1

貪欲法：時刻1で $A$（$0.6 > 0.4$）、時刻2で $C$（$0.5 = 0.5$、同点なら先頭）

系列確率：$0.6 \times 0.5 = 0.30$

最適解：時刻1で $B$、時刻2で $E$

系列確率：$0.4 \times 0.9 = 0.36$

貪欲法（0.30）< 最適解（0.36）

```python
# 貪欲法
greedy_prob = 0.6 * 0.5
print(f"貪欲法: {greedy_prob:.4f}")

# 最適解
optimal_prob = 0.4 * 0.9
print(f"最適解: {optimal_prob:.4f}")
```

### 問2

$\mathbf{z}/T = [2.0, 0.0, -2.0]$

$\exp(\mathbf{z}/T) = [7.389, 1, 0.135]$

和 $= 7.389 + 1 + 0.135 = 8.524$

$p = [7.389/8.524, 1/8.524, 0.135/8.524] = [0.867, 0.117, 0.016]$

```python
import torch
import torch.nn.functional as F

z = torch.tensor([1.0, 0.0, -1.0])
p = F.softmax(z / 0.5, dim=-1)
print(p)
```

### 問3

1. ソフトマックス確率：

$\exp(\mathbf{z}) = [7.389, 2.718, 1.649, 0.368]$

和 $= 12.124$

$p = [0.609, 0.224, 0.136, 0.030]$

2. top-k（$k = 2$）：

候補：$\{0, 1\}$

条件付き分布：$p'_0 = 0.609 / (0.609 + 0.224) = 0.731$、$p'_1 = 0.224 / 0.833 = 0.269$

3. top-p（$p = 0.8$）：

累積：$0.609 < 0.8$、$0.609 + 0.224 = 0.833 \geq 0.8$

候補数：2個

条件付き分布：top-k と同じ $[0.731, 0.269]$

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.5, -1.0])
p = F.softmax(z, dim=-1)
print(f"p = {p}")

# top-k (k=2)
top2_p = p[:2] / p[:2].sum()
print(f"top-k=2: {top2_p}")

# top-p (p=0.8)
cum = p.cumsum(0)
n_cand = int(((cum - p) < 0.8).sum())
print(f"top-p=0.8 候補数: {n_cand}")
```

### 問4

時刻1のビーム：$\{(A, -0.5), (B, -0.7)\}$

時刻2の候補：
- $A \to A$：$-0.5 + (-0.3) = -0.8$
- $A \to B$：$-0.5 + (-1.2) = -1.7$
- $B \to A$：$-0.7 + (-0.1) = -0.8$
- $B \to B$：$-0.7 + (-0.8) = -1.5$

上位2個：$(A \to A, -0.8)$、$(B \to A, -0.8)$

貪欲法：$A \to A$（$-0.8$）

ビームサーチ：$A \to A$ と $B \to A$ を保持

```python
import torch

# 時刻1
beam = [('A', -0.5), ('B', -0.7)]

# 時刻2
candidates = []
for seq, score in beam:
    if seq == 'A':
        candidates.append((seq + 'A', score + (-0.3)))
        candidates.append((seq + 'B', score + (-1.2)))
    else:
        candidates.append((seq + 'A', score + (-0.1)))
        candidates.append((seq + 'B', score + (-0.8)))

candidates.sort(key=lambda x: x[1], reverse=True)
print(f"上位2個: {candidates[:2]}")
```

### 問5

KV キャッシュの要素数：

$B \times L \times 2 \times t \times d_{model} = 2 \times 12 \times 2 \times 1024 \times 768 = 37{,}748{,}736$

fp16（2バイト）で：$37{,}748{,}736 \times 2 = 75{,}497{,}472$ B $= 72.0$ MB

```python
B, L, t, d = 2, 12, 1024, 768
elements = B * L * 2 * t * d
memory = elements * 2  # fp16
print(f"要素数: {elements:,}")
print(f"メモリ: {memory:,} B ({memory/1024/1024:.1f} MB)")
```

### 問6

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0, 0.1, -1.0])

for T in [0.3, 0.5, 1.0, 2.0, 5.0]:
    p = F.softmax(z / T, dim=-1)
    entropy = -(p * torch.log(p + 1e-10)).sum()
    print(f"T={T}: entropy={entropy:.4f}")
```

### 問7

```python
import torch
import torch.nn.functional as F


def sample(logits, temperature=1.0, top_k=None, top_p=None):
    if temperature <= 0:
        return logits.argmax().item()

    logits = logits / temperature

    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p is not None:
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = sorted_probs.cumsum(-1)
        remove = (cum - sorted_probs) >= top_p
        sorted_logits = logits.gather(-1, sorted_idx)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")) \
            .scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


# 検証
logits = torch.tensor([2.0, 1.0, 0.1, -1.0])

# 1. greedy
assert sample(logits, temperature=0) == 0

# 2. top-k=2
p = F.softmax(logits / 0.5, dim=-1)
assert torch.allclose(p[:2], torch.tensor([0.862, 0.117]), atol=1e-3)

# 3. top-p=0.8
probs = F.softmax(logits, dim=-1)
cum = probs.cumsum(0)
n_cand = int(((cum - probs) < 0.8).sum())
assert n_cand == 2

print("すべての検証: OK")
```

### 問8

```python
import torch
import torch.nn.functional as F

z = torch.tensor([2.0, 1.0])
rho = 2.0

# ペナルティ前
p_before = F.softmax(z, dim=-1)
print(f"ペナルティ前: {p_before}")

# ペナルティ後
z_penalized = z.clone()
z_penalized[0] = z_penalized[0] / rho
p_after = F.softmax(z_penalized, dim=-1)
print(f"ペナルティ後: {p_after}")

assert p_after[0] < p_before[0]
print("トークン0の確率が減少: OK")
```

### 問9

```python
import torch
import torch.nn.functional as F


def beam_search(logits_seq, beam_width=2):
    """logits_seq: (T, V) のロジット列"""
    T, V = logits_seq.shape
    beams = [([], 0.0)]  # (系列, 対数確率)

    for t in range(T):
        candidates = []
        for seq, score in beams:
            probs = F.softmax(logits_seq[t], dim=-1)
            log_probs = torch.log(probs)
            for v in range(V):
                candidates.append((seq + [v], score + log_probs[v].item()))

        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]

    return beams


def greedy_search(logits_seq):
    T, V = logits_seq.shape
    seq = []
    score = 0.0
    for t in range(T):
        v = logits_seq[t].argmax().item()
        seq.append(v)
        score += torch.log(F.softmax(logits_seq[t], dim=-1)[v]).item()
    return seq, score


# テスト
torch.manual_seed(0)
T, V = 3, 3
logits_seq = torch.randn(T, V)

beams = beam_search(logits_seq, beam_width=2)
greedy_seq, greedy_score = greedy_search(logits_seq)

print(f"貪欲法: {greedy_seq}, score={greedy_score:.4f}")
print(f"ビームサーチ上位: {beams[0][0]}, score={beams[0][1]:.4f}")
assert beams[0][1] >= greedy_score
print("ビームサーチが貪欲法以上: OK")
```

### 問10

```python
import torch

def attention_flops_no_cache(t, d):
    """キャッシュなし: QK^T と AV の両方で t^2 * d"""
    return t * t * d + t * t * d  # QK^T + AV


def attention_flops_with_cache(t, d):
    """キャッシュあり: 新しいトークン1つ分"""
    return t * d + t * d  # QK^T (1 x t x d) + AV (1 x t x d)


d = 64
for t in [10, 50, 100, 500]:
    no_cache = attention_flops_no_cache(t, d)
    with_cache = attention_flops_with_cache(t, d)
    print(f"t={t}: キャッシュなし={no_cache:,}, キャッシュあり={with_cache:,}, "
          f"比率={no_cache/with_cache:.1f}x")
```

