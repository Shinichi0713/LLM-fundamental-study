---
title: "パープレキシティと評価 ― モデルの良さを測る数学"
---

> LLMを支える数学入門 第15章（拡張版）
> 前提知識：第5章「ソフトマックスと確率分布」、第7章「損失関数と最適化」、第13章「学習ループとマスキング」、第14章「推論とサンプリング」

## 1. パープレキシティの定義と直感的意味

### 1.1 定義

テストデータのトークン列 $w_1, w_2, \ldots, w_T$（$T$ は評価データの総トークン数）に対して、パープレキシティ（Perplexity, PPL）は以下で定義されます。

$$
\mathrm{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log P(w_t \mid w_{<t})\right)
$$

ここで $w_{<t} = [w_1, \ldots, w_{t-1}]$ は時刻 $t$ までの文脈です。

### 1.2 指数の中身：平均負の対数尤度

指数の中身は、第7章で扱った平均負の対数尤度（Average Negative Log-Likelihood）です。

$$
L = -\frac{1}{T}\sum_{t=1}^{T}\log P(w_t \mid w_{<t})
$$

したがって、パープレキシティと損失の関係は

$$
\mathrm{PPL} = \exp(L)
$$

となります。

### 1.3 直感的な意味：「分岐数」

パープレキシティは「モデルが次のトークンを予測する際の平均的な分岐数」と解釈できます。

- PPL = 10：毎回10個のトークンから等確率で選んでいる程度の予測困難さ
- PPL = 100：毎回100個のトークンから等確率で選んでいる程度の予測困難さ
- PPL = 2：2択でほぼ正解している程度

**具体例**：$|V| = 10000$ の語彙で PPL = 100 のモデルは、語彙全体の 1% 程度に絞って予測できていることになります。

### 1.4 なぜ指数を取るか

対数尤度は「情報量（nats）」の単位で、人間にとって直感的ではありません。指数を取ることで「分岐数」という解釈可能な単位に変換します。

$$
\exp(\text{情報量}) = \text{分岐数}
$$

## 2. パープレキシティの具体例

### 2.1 手計算例

あるモデルが5トークンの予測で以下の確率を出力したとします。

| トークン | 正解確率 $P$ | $-\log P$ |
|---:|---:|---:|
| 私 | 0.8 | 0.2231 |
| は | 0.9 | 0.1054 |
| 猫 | 0.2 | 1.6094 |
| が | 0.7 | 0.3567 |
| 好き | 0.5 | 0.6931 |

平均損失：

$$
L = \frac{0.2231 + 0.1054 + 1.6094 + 0.3567 + 0.6931}{5} = \frac{2.9877}{5} = 0.5975
$$

パープレキシティ：

$$
\mathrm{PPL} = \exp(0.5975) \approx 1.818
$$

このモデルは「約1.8個の選択肢に迷っている」程度の予測精度です。

### 2.2 コードによる検証

```python
import math

probs = [0.8, 0.9, 0.2, 0.7, 0.5]
nll = [-math.log(p) for p in probs]

# 手計算した表と一致することを確認
expected_nll = [0.2231, 0.1054, 1.6094, 0.3567, 0.6931]
assert all(abs(a - b) < 1e-3 for a, b in zip(nll, expected_nll))

avg_loss = sum(nll) / len(nll)
ppl = math.exp(avg_loss)

assert abs(avg_loss - 0.5975) < 1e-3
assert abs(ppl - 1.818) < 1e-2
print(f"CE={avg_loss:.4f}, PPL={ppl:.4f}")  # CE=0.5975, PPL=1.818
```

### 2.3 損失とパープレキシティの対応表

| 平均損失 $L$ | PPL | 解釈 |
|---:|---:|:---|
| 0.0 | 1.0 | 完全予測（確率1で正解） |
| 0.693（$\ln 2$） | 2.0 | 2択でほぼ正解 |
| 1.0 | 2.718 | 約2.7個の分岐 |
| 2.303（$\ln 10$） | 10.0 | 約10個の分岐 |
| 4.605（$\ln 100$） | 100.0 | 約100個の分岐 |
| 6.908（$\ln 1000$） | 1000.0 | 約1000個の分岐 |

```python
import math

for L in [0.0, math.log(2), 1.0, math.log(10), math.log(100), math.log(1000)]:
    ppl = math.exp(L)
    print(f"L={L:.4f} -> PPL={ppl:.1f}")
```


## 3. パープレキシティの数学的性質

### 3.1 幾何平均としての解釈

パープレキシティは、各トークンの正解確率の幾何平均の逆数として表せます。

$$
\mathrm{PPL} = \left(\prod_{t=1}^{T} P(w_t \mid w_{<t})\right)^{-1/T}
$$

**証明**：

$$
\begin{aligned}
\mathrm{PPL} &= \exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log P(w_t \mid w_{<t})\right) \\
&= \exp\left(\frac{1}{T}\sum_{t=1}^{T}\log \frac{1}{P(w_t \mid w_{<t})}\right) \\
&= \exp\left(\log \left(\prod_{t=1}^{T} \frac{1}{P(w_t \mid w_{<t})}\right)^{1/T}\right) \\
&= \left(\prod_{t=1}^{T} \frac{1}{P(w_t \mid w_{<t})}\right)^{1/T} \\
&= \left(\prod_{t=1}^{T} P(w_t \mid w_{<t})\right)^{-1/T}
\end{aligned}
$$

**具体例**：3トークンの予測確率が $0.5, 0.25, 0.125$ のとき

幾何平均：$(0.5 \times 0.25 \times 0.125)^{1/3} = (0.015625)^{1/3} = 0.25$

パープレキシティ：$1 / 0.25 = 4.0$

```python
import math

probs = [0.5, 0.25, 0.125]
geometric_mean = (math.prod(probs)) ** (1/len(probs))
ppl = 1 / geometric_mean
print(f"幾何平均: {geometric_mean:.4f}")
print(f"PPL: {ppl:.4f}")
```

### 3.2 一様分布との比較

語彙サイズ $|V|$ の一様分布では、各トークンの確率は $1/|V|$ です。

$$
\mathrm{PPL}_{\text{uniform}} = \exp(-\log(1/|V|)) = |V|
$$

**具体例**：$|V| = 50{,}257$（GPT-2 の語彙）のとき、一様分布の PPL = 50{,}257。

実際のモデルが PPL = 20 なら、一様分布よりもはるかに良い予測をしていることになります。

### 3.3 パープレキシティの下限

パープレキシティの理論的下限は 1 です（すべてのトークンを確率 1 で予測した場合）。

$$
\mathrm{PPL} \geq 1
$$

等号は $P(w_t \mid w_{<t}) = 1$ for all $t$ のときのみ成立します。


## 4. エントロピーと情報理論

### 4.1 エントロピーの定義

確率分布 $p$ のエントロピーは

$$
H(p) = -\sum_{i} p_i \log p_i
$$

「この分布から1回サンプリングしたときの、平均的な驚き（surprisal）$-\log p_i$」の期待値です。

**具体例**：

- コインが表裏同確率：$H = -2 \times 0.5 \log 0.5 = \log 2 \approx 0.693$
- 4つが同確率：$H = -4 \times 0.25 \log 0.25 = \log 4 \approx 1.386$
- 一極集中（$p_0 = 1$）：$H = -1 \times \log 1 = 0$

```python
import math

# コイン
p = [0.5, 0.5]
H = -sum(pi * math.log(pi) for pi in p)
print(f"コインのエントロピー: {H:.4f} (理論値: {math.log(2):.4f})")

# 4つ同確率
p = [0.25] * 4
H = -sum(pi * math.log(pi) for pi in p)
print(f"4つ同確率のエントロピー: {H:.4f} (理論値: {math.log(4):.4f})")

# 一極集中
p = [1.0]
H = -sum(pi * math.log(pi) for pi in p)
print(f"一極集中のエントロピー: {H:.4f}")
```

### 4.2 エントロピーとパープレキシティの関係

分布 $p$ のエントロピー $H(p)$ とパープレキシティの関係は

$$
\mathrm{PPL} = \exp(H(p))
$$

**証明**：一様分布の場合、$H(p) = \log |V|$ なので $\exp(H(p)) = |V| = \mathrm{PPL}$。

一般の分布では、モデルの予測分布 $q$ と真の分布 $p$ の交差エントロピー $H(p, q)$ を使います。

### 4.3 最大エントロピー原理

制約なしでエントロピーを最大化する分布は一様分布です。

$$
\max_p H(p) = \log |V| \quad \text{(一様分布のとき)}
$$

これは、事前知識がない場合は一様分布が最も「無情報」な分布であることを意味します。

## 5. 交差エントロピー

### 5.1 定義

真の分布 $p$ に対してモデル $q$ を当てはめたときの交差エントロピーは

$$
H(p, q) = -\sum_{i} p_i \log q_i
$$

### 5.2 言語モデルとの関係

言語モデルの学習では、正解トークンが one-hot 分布として表されます。

$$
p_i = \begin{cases} 1 & \text{if } i = y \\ 0 & \text{otherwise} \end{cases}
$$

このとき

$$
H(p, q) = -\log q(y)
$$

これは第7章の損失関数そのものです。つまり、LLM の学習は「真の分布に対する交差エントロピーを最小化する」作業です。

### 5.3 交差エントロピーの分解

交差エントロピーはエントロピーと KL ダイバージェンスに分解できます。

$$
H(p, q) = H(p) + \mathrm{KL}(p \| q)
$$

**証明**：

$$
\begin{aligned}
H(p, q) &= -\sum_i p_i \log q_i \\
&= -\sum_i p_i \log p_i + \sum_i p_i \log \frac{p_i}{q_i} \\
&= H(p) + \mathrm{KL}(p \| q)
\end{aligned}
$$

この分解により、交差エントロピーの最小化は「真の分布のエントロピー（固定）+ モデルと真の分布の距離（KL）」を最小化することと等価です。

## 6. KL ダイバージェンス

### 6.1 定義

2つの分布 $p, q$ の KL ダイバージェンス（Kullback-Leibler divergence）は

$$
\mathrm{KL}(p \| q) = \sum_i p_i \log \frac{p_i}{q_i} = H(p, q) - H(p)
$$

### 6.2 数学的性質

**非負性**：$\mathrm{KL}(p \| q) \geq 0$、等号は $p = q$ のときのみ。

**非対称性**：一般に $\mathrm{KL}(p \| q) \neq \mathrm{KL}(q \| p)$。

**具体例**：$p = [0.5, 0.5]$、$q = [0.9, 0.1]$ のとき

$$
\mathrm{KL}(p \| q) = 0.5 \log \frac{0.5}{0.9} + 0.5 \log \frac{0.5}{0.1} = 0.5 \times (-0.588) + 0.5 \times 1.609 = 0.511
$$

逆方向：

$$
\mathrm{KL}(q \| p) = 0.9 \log \frac{0.9}{0.5} + 0.1 \log \frac{0.1}{0.5} = 0.9 \times 0.588 + 0.1 \times (-1.609) = 0.368
$$

$\mathrm{KL}(p \| q) \neq \mathrm{KL}(q \| p)$ であることを確認できます。

```python
import math

p = [0.5, 0.5]
q = [0.9, 0.1]

KL_pq = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
KL_qp = sum(qi * math.log(qi / pi) for qi, pi in zip(q, p))

print(f"KL(p||q) = {KL_pq:.4f}")
print(f"KL(q||p) = {KL_qp:.4f}")
assert abs(KL_pq - 0.511) < 1e-3
assert abs(KL_qp - 0.368) < 1e-3
assert not math.isclose(KL_pq, KL_qp)
```

### 6.3 LLM での応用

KL ダイバージェンスは以下の場面で使われます。

- **知識蒸留**：教師モデル $p$ と生徒モデル $q$ の KL ダイバージェンスを最小化
- **RLHF**：参照モデルとポリシーモデルの KL ペナルティで過学習を防止
- **モデル比較**：2つのモデルの予測分布の差を定量化


## 7. パープレキシティの注意点

### 7.1 データセット依存性

パープレキシティは評価データセットに大きく依存します。

- 同じモデルでも、Wikipedia と Twitter では PPL が大きく異なる
- トークナイザの違い（BPE、SentencePiece、WordPiece など）で同じ文でもトークン数が異なる
- 語彙サイズ $|V|$ が異なると、一様分布の PPL が異なる

**具体例**：同じモデルでも、語彙サイズが 50K と 100K では PPL のスケールが異なります。

### 7.2 文章の質を完全には測れない

PPL が低くても、以下は保証されません。

- **事実の正確性**：PPL は統計的な予測精度であって、事実の正確さではない
- **指示追従性**：タスクに応じた適切な応答であるかは測れない
- **自然さ・流暢さ**：文法的には正しくても不自然な文章の可能性
- **安全性**：有害な出力の可能性

### 7.3 他の評価指標との併用

実際の LLM 評価では、PPL と以下を組み合わせます。

| 指標 | 測るもの | 例 |
|---|---|---|
| 正解率（Accuracy） | 多肢選択の正答率 | MMLU、HellaSwag |
| BLEU/ROUGE | 生成文と参照文の重なり | 翻訳、要約 |
| 人手評価 | 自然さ、有用性、安全性 | Likert スケール |
| タスク成功率 | コード実行、数学問題 | HumanEval、GSM8K |


## 8. パープレキシティの計算実装

### 8.1 基本的な計算

```python
import torch
import torch.nn.functional as F
import math

def compute_perplexity(model, dataloader, device='cpu'):
    """モデルとデータローダーから PPL を計算"""
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for input_ids, target_ids in dataloader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            # forward
            logits = model(input_ids)  # (B, n, V)

            # 損失計算
            B, n, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(-1, V),
                target_ids.reshape(-1),
                reduction='sum'  # 合計を取る
            )

            total_nll += loss.item()
            total_tokens += B * n

    avg_nll = total_nll / total_tokens
    ppl = math.exp(avg_nll)
    return ppl
```

### 8.2 トークン単位の PPL

```python
import torch
import torch.nn.functional as F
import math

# 簡易例：1系列の PPL 計算
V = 1000
n = 10

# ランダムな logits と正解
torch.manual_seed(0)
logits = torch.randn(1, n, V)
targets = torch.randint(0, V, (1, n))

# 損失計算（平均）
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
ppl = math.exp(loss.item())

print(f"損失: {loss:.4f}")
print(f"PPL: {ppl:.2f}")
```

### 8.3 幾何平均による計算

```python
import torch
import torch.nn.functional as F
import math

V = 1000
n = 10
torch.manual_seed(0)
logits = torch.randn(1, n, V)
targets = torch.randint(0, V, (1, n))

# ソフトマックス確率
probs = F.softmax(logits, dim=-1)

# 正解トークンの確率を抽出
target_probs = probs[0, torch.arange(n), targets[0]]

# 幾何平均の逆数
geometric_mean = torch.prod(target_probs) ** (1/n)
ppl_geometric = 1 / geometric_mean

# cross_entropy による計算
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
ppl_ce = math.exp(loss.item())

print(f"幾何平均による PPL: {ppl_geometric:.4f}")
print(f"CE による PPL: {ppl_ce:.4f}")
assert abs(ppl_geometric - ppl_ce) < 1e-3
```


## 9. パープレキシティの応用

### 9.1 モデル選択

検証セットの PPL が最小となるモデルを選択します。

$$
\theta^* = \arg\min_{\theta} \mathrm{PPL}_{\text{val}}(\theta)
$$

### 9.2 学習のモニタリング

学習中の PPL の推移を監視し、過学習を検出します。

- 訓練 PPL が減少し続けるが、検証 PPL が増加 → 過学習の兆候
- 訓練・検証 PPL がともに高い → アンダーフィッティング

### 9.3 モデル比較

同じデータセット・トークナイザで複数モデルの PPL を比較します。

| モデル | 検証 PPL | 備考 |
|---|---|---|
| モデルA | 25.3 | ベースライン |
| モデルB | 22.1 | Attention 層追加 |
| モデルC | 28.7 | 層数減少 |


## 10. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| パープレキシティ | $\exp(-\frac{1}{T}\sum \log P(w_t \mid w_{<t}))$ | 言語モデルの基本評価指標 |
| 幾何平均の逆数 | $(\prod P(w_t))^{-1/T}$ | PPL の等価表現 |
| エントロピー | $H(p) = -\sum p_i \log p_i$ | 不確実性の定量化 |
| 交差エントロピー | $H(p, q) = -\sum p_i \log q_i$ | 学習損失の数学的根拠 |
| KL ダイバージェンス | $\mathrm{KL}(p \| q) = H(p, q) - H(p)$ | 分布間の距離（非対称） |
| データセット依存性 | トークナイザ・語彙・コーパスの影響 | 比較時の注意 |
| 他の指標との併用 | Accuracy、BLEU、人手評価 | 多面的な評価 |


## 演習問題

### 問1（手計算）：損失から PPL

平均損失が $L = 1.5$ のとき、パープレキシティを求めよ。また $L = 0.693$（$\ln 2$）のときも求めよ。

### 問2（手計算）：幾何平均による PPL

3トークンの予測確率が $0.8, 0.4, 0.2$ のとき、幾何平均とパープレキシティを手計算せよ。

### 問3（手計算）：エントロピー

3つのトークンが確率 $[0.6, 0.3, 0.1]$ で出現するとき、エントロピーを計算せよ。$\ln 0.6 = -0.511$、$\ln 0.3 = -1.204$、$\ln 0.1 = -2.303$ を使用してよい。

### 問4（手計算）：KL ダイバージェンス

$p = [0.5, 0.3, 0.2]$、$q = [0.4, 0.4, 0.2]$ のとき、$\mathrm{KL}(p \| q)$ を計算せよ。$\ln 0.5 = -0.693$、$\ln 0.3 = -1.204$、$\ln 0.2 = -1.609$、$\ln 0.4 = -0.916$ を使用してよい。

### 問5（手計算）：交差エントロピーの分解

$p = [0.5, 0.5]$、$q = [0.8, 0.2]$ のとき、$H(p)$、$H(p, q)$、$\mathrm{KL}(p \| q)$ を計算し、$H(p, q) = H(p) + \mathrm{KL}(p \| q)$ が成り立つことを確認せよ。

### 問6（コード）：PPL の計算

$V = 100$、$n = 20$ でランダムな logits と正解 targets を生成し、`F.cross_entropy` と幾何平均の2通りで PPL を計算せよ。両者が一致することを確認せよ。

### 問7（コード）：エントロピーの計算

3つの分布 $p_1 = [0.5, 0.5]$、$p_2 = [0.9, 0.1]$、$p_3 = [0.99, 0.01]$ のエントロピーを計算し、一極集中するほどエントロピーが減少することを確認せよ。

### 問8（コード）：KL ダイバージェンスの非対称性

$p = [0.5, 0.3, 0.2]$、$q = [0.4, 0.4, 0.2]$ で $\mathrm{KL}(p \| q)$ と $\mathrm{KL}(q \| p)$ を計算し、非対称であることを確認せよ。

### 問9（コード）：PPL とモデルサイズの関係

$d \in \{64, 128, 256, 512\}$、$L = 4$、$|V| = 1000$ の TinyGPT を学習し（合成データ）、検証 PPL を比較せよ。モデルサイズが大きいほど PPL が低くなることを確認せよ。

### 問10（コード）：過学習の検出

小さなデータセットで TinyGPT を多 epoch 学習し、訓練 PPL と検証 PPL の推移を記録せよ。検証 PPL が最小となるエポックを特定し、過学習の兆候を示せ。

## 解答

### 問1

$L = 1.5$ のとき：$\mathrm{PPL} = e^{1.5} \approx 4.482$

$L = 0.693$ のとき：$\mathrm{PPL} = e^{0.693} = 2.0$

```python
import math

for L in [1.5, math.log(2)]:
    ppl = math.exp(L)
    print(f"L={L:.4f} -> PPL={ppl:.4f}")
```

### 問2

幾何平均：$(0.8 \times 0.4 \times 0.2)^{1/3} = (0.064)^{1/3} = 0.4$

パープレキシティ：$1 / 0.4 = 2.5$

```python
import math

probs = [0.8, 0.4, 0.2]
geometric_mean = (math.prod(probs)) ** (1/len(probs))
ppl = 1 / geometric_mean
print(f"幾何平均: {geometric_mean:.4f}")
print(f"PPL: {ppl:.4f}")
```

### 問3

$$
H = -(0.6 \times (-0.511) + 0.3 \times (-1.204) + 0.1 \times (-2.303)) = 0.307 + 0.361 + 0.230 = 0.898
$$

```python
import math

p = [0.6, 0.3, 0.1]
H = -sum(pi * math.log(pi) for pi in p)
print(f"エントロピー: {H:.4f}")
```

### 問4

$$
\mathrm{KL}(p \| q) = 0.5 \log \frac{0.5}{0.4} + 0.3 \log \frac{0.3}{0.4} + 0.2 \log \frac{0.2}{0.2}
$$

$= 0.5 \times 0.223 + 0.3 \times (-0.288) + 0.2 \times 0 = 0.112 - 0.086 = 0.026$

```python
import math

p = [0.5, 0.3, 0.2]
q = [0.4, 0.4, 0.2]
KL = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
print(f"KL(p||q) = {KL:.4f}")
```

### 問5

$H(p) = -(0.5 \log 0.5 + 0.5 \log 0.5) = \log 2 = 0.693$

$H(p, q) = -(0.5 \log 0.8 + 0.5 \log 0.2) = -(0.5 \times (-0.223) + 0.5 \times (-1.609)) = 0.112 + 0.805 = 0.916$

$\mathrm{KL}(p \| q) = 0.5 \log \frac{0.5}{0.8} + 0.5 \log \frac{0.5}{0.2} = 0.5 \times (-0.470) + 0.5 \times 0.916 = 0.223$

確認：$H(p) + \mathrm{KL}(p \| q) = 0.693 + 0.223 = 0.916 = H(p, q)$ $ \square$

```python
import math

p = [0.5, 0.5]
q = [0.8, 0.2]

H_p = -sum(pi * math.log(pi) for pi in p)
H_pq = -sum(pi * math.log(qi) for pi, qi in zip(p, q))
KL = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))

print(f"H(p) = {H_p:.4f}")
print(f"H(p,q) = {H_pq:.4f}")
print(f"KL(p||q) = {KL:.4f}")
print(f"H(p) + KL = {H_p + KL:.4f}")
assert abs(H_pq - (H_p + KL)) < 1e-10
```

### 問6

```python
import torch
import torch.nn.functional as F
import math

V, n = 100, 20
torch.manual_seed(0)
logits = torch.randn(1, n, V)
targets = torch.randint(0, V, (1, n))

# cross_entropy による計算
loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
ppl_ce = math.exp(loss.item())

# 幾何平均による計算
probs = F.softmax(logits, dim=-1)
target_probs = probs[0, torch.arange(n), targets[0]]
geometric_mean = torch.prod(target_probs) ** (1 / n)
ppl_geo = 1 / geometric_mean

print(f"CE による PPL: {ppl_ce:.4f}")
print(f"幾何平均による PPL: {ppl_geo:.4f}")
assert abs(ppl_ce - ppl_geo) < 1e-3
```

### 問7

```python
import torch
import math

distributions = [
    torch.tensor([0.5, 0.5]),
    torch.tensor([0.9, 0.1]),
    torch.tensor([0.99, 0.01])
]

for p in distributions:
    H = -(p * torch.log(p)).sum()
    print(f"p={p.numpy()}, H={H:.4f}")
```

### 問8

```python
import math

p = [0.5, 0.3, 0.2]
q = [0.4, 0.4, 0.2]

KL_pq = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
KL_qp = sum(qi * math.log(qi / pi) for qi, pi in zip(q, p))

print(f"KL(p||q) = {KL_pq:.4f}")
print(f"KL(q||p) = {KL_qp:.4f}")
assert not math.isclose(KL_pq, KL_qp)
```

### 問9

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def make_data(V, n, num_samples):
    """合成データ: t[i+1] = (t[i] + 1) % V"""
    data = []
    for _ in range(num_samples):
        start = torch.randint(0, V, (1,))
        seq = [(start[0] + i) % V for i in range(n + 1)]
        data.append((torch.tensor(seq[:-1]), torch.tensor(seq[1:])))
    return data


class TinyGPT(nn.Module):
    def __init__(self, vocab, d_model, n_head, d_ff, n_layer):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_head, d_ff, batch_first=True)
            for _ in range(n_layer)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x):
        x = self.emb(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


V = 1000
d_values = [64, 128, 256, 512]
results = []

for d in d_values:
    model = TinyGPT(V, d, 4, d * 4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    train_data = make_data(V, 16, 100)
    val_data = make_data(V, 16, 20)

    # 簡易学習
    for epoch in range(10):
        for x, y in train_data:
            logits = model(x.unsqueeze(0))
            loss = F.cross_entropy(logits.reshape(-1, V), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    # 検証 PPL
    total_nll = 0
    total_tokens = 0
    with torch.no_grad():
        for x, y in val_data:
            logits = model(x.unsqueeze(0))
            loss = F.cross_entropy(logits.reshape(-1, V), y, reduction='sum')
            total_nll += loss.item()
            total_tokens += len(y)

    ppl = math.exp(total_nll / total_tokens)
    results.append((d, ppl))
    print(f"d={d}: PPL={ppl:.2f}")

# d が大きいほど PPL が低いことを確認
for i in range(len(results) - 1):
    assert results[i][1] > results[i + 1][1]
print("モデルサイズが大きいほど PPL が低い: OK")
```

### 問10

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 小さなデータセットで過学習を再現
V = 100
n = 8

# 極めて小さな訓練データ
train_data = make_data(V, n, 10)
val_data = make_data(V, n, 50)

model = TinyGPT(V, 32, 2, 128, 2)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

train_ppls = []
val_ppls = []

for epoch in range(50):
    # 訓練
    model.train()
    for x, y in train_data:
        logits = model(x.unsqueeze(0))
        loss = F.cross_entropy(logits.reshape(-1, V), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 評価
    model.eval()
    for split_name, data in [('train', train_data), ('val', val_data)]:
        total_nll = 0
        total_tokens = 0
        with torch.no_grad():
            for x, y in data:
                logits = model(x.unsqueeze(0))
                loss = F.cross_entropy(logits.reshape(-1, V), y, reduction='sum')
                total_nll += loss.item()
                total_tokens += len(y)
        ppl = math.exp(total_nll / total_tokens)
        if split_name == 'train':
            train_ppls.append(ppl)
        else:
            val_ppls.append(ppl)

# 最小検証 PPL のエポック
best_epoch = val_ppls.index(min(val_ppls))
print(f"最小検証 PPL のエポック: {best_epoch}")
print(f"訓練 PPL: {train_ppls[best_epoch]:.2f}")
print(f"検証 PPL: {val_ppls[best_epoch]:.2f}")

# 過学習の確認
assert val_ppls[-1] > val_ppls[best_epoch]
print(f"最終エポックの検証 PPL: {val_ppls[-1]:.2f}")
print("過学習が発生: OK")
```


