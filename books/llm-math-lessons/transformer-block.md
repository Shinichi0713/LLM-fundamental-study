---
title: "Transformerブロック ― 部品を1つの forward に組み立てる"
---

> LLMを支える数学入門 第12章（拡張版）
> 前提知識：第2章「ベクトルと行列」、第6章「微分と勾配」、第8章「FFNと活性化関数」、第9章「Attentionの数式」、第10章「正規化と安定化」、第11章「位置エンコーディングとRoPE」

## 1. Transformer ブロックの全体構造

### 1.1 なぜブロック構造か

Transformer は、同じ構造を持つブロックを $L$ 層重ねることで、複雑な言語表現を構築します。各ブロックは「Attention で集約」「FFN で変換」を行い、層を深くするほど抽象度の高い表現が得られます。

**アナロジー**：各ブロックは「文脈を読み取り、意味を加工する」層です。浅い層では単語レベルの関係（品詞、構文）を捉え、深い層では文全体の意味や推論（照応、含意）を捉えます。

### 1.2 Pre-Norm ブロックの定式化

現代の LLM で標準的な Pre-Norm ブロックは、各サブレイヤーに対して LayerNorm を先に適用し、残差接続で元の信号を足し戻します。

入力を $\mathbf{x}^{(l)} \in \mathbb{R}^{n \times d}$（$l$ 層目の入力、$n$ は系列長、$d = d_{model}$）とすると

**サブレイヤー1（Attention）**：

$$
\mathbf{x}'^{(l)} = \mathbf{x}^{(l)} + \mathrm{Attention}(\mathrm{LayerNorm}(\mathbf{x}^{(l)}))
$$

**サブレイヤー2（FFN）**：

$$
\mathbf{x}^{(l+1)} = \mathbf{x}'^{(l)} + \mathrm{FFN}(\mathrm{LayerNorm}(\mathbf{x}'^{(l)}))
$$

### 1.3 Post-Norm ブロックの定式化

元の Transformer 論文（Vaswani et al., 2017）では Post-Norm が使われました。

**サブレイヤー1（Attention）**：

$$
\mathbf{x}'^{(l)} = \mathrm{LayerNorm}\left(\mathbf{x}^{(l)} + \mathrm{Attention}(\mathbf{x}^{(l)})\right)
$$

**サブレイヤー2（FFN）**：

$$
\mathbf{x}^{(l+1)} = \mathrm{LayerNorm}\left(\mathbf{x}'^{(l)} + \mathrm{FFN}(\mathbf{x}'^{(l)})\right)
$$

### 1.4 Pre-Norm vs Post-Norm の数学的な比較

**勾配流れの違い**（第10章の詳細を踏まえて）：

Post-Norm の場合、$l$ 層目の勾配は

$$
\frac{\partial \mathbf{x}^{(l+1)}}{\partial \mathbf{x}^{(l)}} = \frac{\partial \mathrm{LN}}{\partial \mathbf{z}} \cdot \left(I + \frac{\partial \mathrm{FFN}}{\partial \mathbf{x}'^{(l)}} \cdot \frac{\partial \mathrm{LN}}{\partial \mathbf{x}^{(l)}} \cdot \left(I + \frac{\partial \mathrm{Attention}}{\partial \mathbf{x}^{(l)}}\right)\right)
$$

LayerNorm の Jacobian $\frac{\partial \mathrm{LN}}{\partial \mathbf{z}}$ は $O(1/\sqrt{d})$ のノルムを持ち、深い層で累積すると勾配が減衰します。

Pre-Norm の場合、$l$ 層目の勾配は

$$
\frac{\partial \mathbf{x}^{(l+1)}}{\partial \mathbf{x}^{(l)}} = I + \frac{\partial \mathrm{FFN}}{\partial \mathrm{LN}} \cdot \frac{\partial \mathrm{LN}}{\partial \mathbf{x}'^{(l)}} \cdot \left(I + \frac{\partial \mathrm{Attention}}{\partial \mathrm{LN}} \cdot \frac{\partial \mathrm{LN}}{\partial \mathbf{x}^{(l)}}\right)
$$

$I$ の項が各層で直接残るため、勾配消失が抑制されます。

**具体例**：$d = 768$、$L = 24$ のとき、Post-Norm の勾配ノルムは $0.9^{24} \approx 0.08$ に減衰する可能性がありますが、Pre-Norm は $1.0$ 近傍を維持します。


## 2. 残差接続の数学的解析

### 2.1 残差接続の定式化

残差接続（Skip Connection）は

$$
\mathbf{y} = \mathbf{x} + f(\mathbf{x})
$$

$f$ はサブレイヤー（Attention または FFN）です。

### 2.2 勾配の直通道路（厳密密導出）

損失 $L$ に対する入力 $\mathbf{x}$ の勾配は連鎖律より

$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} \cdot \frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} \left(I + \frac{\partial f}{\partial \mathbf{x}}\right) = \frac{\partial L}{\partial \mathbf{y}} + \frac{\partial L}{\partial \mathbf{y}} \cdot \frac{\partial f}{\partial \mathbf{x}}
$$

**第1項** $\frac{\partial L}{\partial \mathbf{y}}$ は**恒等写像による直接伝播**です。$f$ の勾配が小さくなっても（例えば、活性化関数の飽和により）、少なくともこの項で勾配が流れ続けます。

**残差接続なしの場合**：

$$
\mathbf{y} = f(\mathbf{x}) \quad \Rightarrow \quad \frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} \cdot \frac{\partial f}{\partial \mathbf{x}}
$$

$L$ 層のネットワークで残差接続がない場合

$$
\frac{\partial L}{\partial \mathbf{x}^{(0)}} = \frac{\partial L}{\partial \mathbf{x}^{(L)}} \cdot \prod_{l=0}^{L-1} \frac{\partial f_l}{\partial \mathbf{x}^{(l)}}
$$

$\left\|\frac{\partial f_l}{\partial \mathbf{x}^{(l)}}\right\|_{op} < 1$ なら、勾配は指数関数的に減衰します。

### 2.3 Jacobian の固有値解析

$f(\mathbf{x}) = W\mathbf{x}$（線形）の場合、残差接続ありの Jacobian は

$$
J = I + W
$$

固有値は $1 + \lambda_i$（$\lambda_i$ は $W$ の固有値）です。

**具体例**：$W$ の固有値が $\lambda_i = 0.5$ のとき

- 残差なし：$\lambda_i = 0.5$（勾配は $0.5^L$ で減衰）
- 残差あり：$1 + \lambda_i = 1.5$（勾配は $1.5^L$ で増大、勾配クリッピングで制御）

$W$ の固有値が $\lambda_i = -0.8$ のとき

- 残差なし：$\lambda_i = -0.8$（勾配は $(-0.8)^L$ で振動しながら減衰）
- 残差あり：$1 + \lambda_i = 0.2$（勾配は $0.2^L$ で減衰）

**重要**：残差接続は勾配消失を防ぐ一方、固有値が大きい場合は勾配爆発のリスクもあります。LayerNorm と勾配クリッピングがこれを補います。

### 2.4 深いネットワークでの効果

$L$ 層の Pre-Norm Transformer で、各層の Jacobian を $J_l = I + \epsilon_l$（$\epsilon_l$ は小さな摂動）と仮定すると

$$
\prod_{l=0}^{L-1} J_l \approx I + \sum_{l=0}^{L-1} \epsilon_l + O(\epsilon^2)
$$

$I$ が支配的に残るため、勾配は「ほぼ恒等写像」として伝播します。


## 3. 完全な shape フロー

### 3.1 入力から出力までの shape 変化

系列長 $n$、バッチサイズ $B$、語彙サイズ $|V|$、モデル次元 $d$、FFN 中間次元 $d_{ff} = 4d$ とします。

| 段階 | 演算 | 入力 shape | 出力 shape |
|---|---|---|---|
| 1 | トークン ID | $(B, n)$ | — |
| 2 | トークン埋め込み | $(B, n)$ | $(B, n, d)$ |
| 3 | 位置エンコーディング加算 | $(B, n, d) + (n, d)$ | $(B, n, d)$ |
| 4 | LayerNorm | $(B, n, d)$ | $(B, n, d)$ |
| 5 | Attention QKV 変換 | $(B, n, d)$ | $(B, n, 3d)$ |
| 6 | ヘッド分割 | $(B, n, 3d)$ | $(B, h, n, d/h) \times 3$ |
| 7 | スコア行列 $QK^\top$ | $(B, h, n, d/h) \times 2$ | $(B, h, n, n)$ |
| 8 | ソフトマックス | $(B, h, n, n)$ | $(B, h, n, n)$ |
| 9 | Attention 出力 $AV$ | $(B, h, n, n) \times (B, h, n, d/h)$ | $(B, h, n, d/h)$ |
| 10 | ヘッド結合 | $(B, h, n, d/h)$ | $(B, n, d)$ |
| 11 | 出力投影 $W_O$ | $(B, n, d)$ | $(B, n, d)$ |
| 12 | 残差接続 | $(B, n, d) + (B, n, d)$ | $(B, n, d)$ |
| 13 | LayerNorm | $(B, n, d)$ | $(B, n, d)$ |
| 14 | FFN 第1層 $W_1$ | $(B, n, d)$ | $(B, n, d_{ff})$ |
| 15 | 活性化関数 | $(B, n, d_{ff})$ | $(B, n, d_{ff})$ |
| 16 | FFN 第2層 $W_2$ | $(B, n, d_{ff})$ | $(B, n, d)$ |
| 17 | 残差接続 | $(B, n, d) + (B, n, d)$ | $(B, n, d)$ |
| 18 | 上記を $L$ 層繰り返し | $(B, n, d)$ | $(B, n, d)$ |
| 19 | 最終 LayerNorm | $(B, n, d)$ | $(B, n, d)$ |
| 20 | 出力層 $W_{out}$ | $(B, n, d)$ | $(B, n, |V|)$ |

### 3.2 各段階のメモリ使用量（float32）

| 段階 | テンソル | 要素数 | メモリ（float32） |
|---|---|---:|---:|
| 2 | トークン埋め込み出力 | $B \cdot n \cdot d$ | $4Bn d$ B |
| 7 | スコア行列 | $B \cdot h \cdot n^2$ | $4Bh n^2$ B |
| 9 | Attention 出力（各ヘッド） | $B \cdot h \cdot n \cdot d/h$ | $4Bn d$ B |
| 14 | FFN 中間活性化 | $B \cdot n \cdot d_{ff}$ | $4Bn d_{ff}$ B |

**具体例**：$B = 8$、$n = 2048$、$d = 1024$、$h = 16$、$d_{ff} = 4096$ のとき

- スコア行列：$4 \times 8 \times 16 \times 2048^2 = 2{,}147{,}483{,}648$ B $= 2$ GB
- FFN 中間：$4 \times 8 \times 2048 \times 4096 = 268{,}435{,}456$ B $= 256$ MB


## 4. パラメータ数の詳細計算

### 4.1 1ブロックあたりのパラメータ数

**Attention 層**：

- $W_Q, W_K, W_V$：各 $d \times d$、計 $3d^2$
- $W_O$：$d \times d$
- バイアス（あれば）：$4d$
- **小計**：$4d^2 + 4d$（バイアス込み）または $4d^2$（バイアスなし）

**FFN 層**（$d_{ff} = 4d$）：

- $W_1$：$d \times d_{ff} = 4d^2$
- $W_2$：$d_{ff} \times d = 4d^2$
- バイアス：$d_{ff} + d = 5d$
- **小計**：$8d^2 + 5d$（バイアス込み）または $8d^2$（バイアスなし）

**LayerNorm**（2個）：

- $\gamma, \beta$：各 $d$
- **小計**：$4d$

**1ブロック合計**（バイアスなし、LayerNorm あり）：

$$
4d^2 + 8d^2 + 4d = 12d^2 + 4d
$$

### 4.2 モデル全体のパラメータ数

**埋め込み層**：

- トークン埋め込み：$|V| \times d$
- 位置埋め込み（学習可能な場合）：$L_{max} \times d$

**$L$ 層のブロック**：

$$
L \times (12d^2 + 4d)
$$

**出力層**（Weight Tying あり）：

トークン埋め込み行列を出力層と共有するため、追加パラメータはなし。

**Weight Tying なし**：

- 出力層：$d \times |V|$

### 4.3 GPT-2 small の具体例

GPT-2 small の仕様：$|V| = 50{,}257$、$d = 768$、$L = 12$、$h = 12$、$d_{ff} = 4d = 3072$

| コンポーネント | 計算式 | パラメータ数 |
|---|---|---:|
| トークン埋め込み | $50{,}257 \times 768$ | 38{,}597{,}376 |
| 位置埋め込み | $1{,}024 \times 768$ | 786{,}432 |
| 12 ブロック | $12 \times (12 \times 768^2 + 4 \times 768)$ | 84{,}662{,}272 |
| 出力層（Weight Tying） | 共有（追加なし） | 0 |
| **合計** | | **124{,}045{,}080** |

公式の約 124M と一致します。

### 4.4 LLaMA-7B の具体例

LLaMA-7B の仕様：$|V| = 32{,}000$、$d = 4096$、$L = 32$、$h = 32$、$d_{ff} = 8d/3 \approx 10923$（SwiGLU）、バイアスなし

| コンポーネント | 計算式 | パラメータ数 |
|---|---|---:|
| トークン埋め込み | $32{,}000 \times 4096$ | 131{,}072{,}000 |
| 位置エンコーディング | RoPE（パラメータなし） | 0 |
| 32 ブロック | $32 \times (12 \times 4096^2 + 4 \times 4096)$ | 6{,}442{,}450{,}688 |
| 出力層（Weight Tying） | 共有 | 0 |
| RMSNorm（各ブロック2個 + 最終1個） | $65 \times 4096$ | 266{,}240 |
| **合計** | | **約 67 億** |

## 5. TinyGPT の各コンポーネントの詳細解説

### 5.1 CausalSelfAttention の詳細

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)   # Q, K, V を1本で作る
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):                            # x: (B, n, d)
        B, n, d = x.shape
        h = self.n_head
        q, k, v = self.qkv(x).split(d, dim=-1)       # 各 (B, n, d)

        # (B, n, d) -> (B, h, n, d/h)
        q = q.view(B, n, h, d // h).transpose(1, 2)
        k = k.view(B, n, h, d // h).transpose(1, 2)
        v = v.view(B, n, h, d // h).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // h)   # (B, h, n, n)
        mask = torch.tril(torch.ones(n, n, device=x.device)) == 0
        att = att.masked_fill(mask, float("-inf"))            # 因果マスク
        att = F.softmax(att, dim=-1)                          # 行和 = 1
        y = att @ v                                           # (B, h, n, d/h)

        y = y.transpose(1, 2).contiguous().view(B, n, d)      # ヘッド結合
        return self.proj(y)                                   # (B, n, d)
```

**各ステップの数学的対応**：

| コード | 数式 | 章 |
|---|---|---|
| `self.qkv(x).split(d, dim=-1)` | $Q = XW_Q, K = XW_K, V = XW_V$ | 第9章 |
| `q.view(B, n, h, d//h).transpose(1, 2)` | ヘッド分割 | 第9章 |
| `q @ k.transpose(-2, -1)` | $S = QK^\top$ | 第9章 |
| `/ math.sqrt(d // h)` | $S' = S / \sqrt{d_k}$ | 第9章 |
| `masked_fill(mask, float("-inf"))` | 因果マスク | 第9章 |
| `F.softmax(att, dim=-1)` | $A = \mathrm{softmax}(S')$ | 第5章 |
| `att @ v` | $O = AV$ | 第9章 |
| `transpose(1, 2).contiguous().view` | ヘッド結合 | 第9章 |
| `self.proj(y)` | $O W_O$ | 第9章 |

### 5.2 FeedForward の詳細

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):                            # (B, n, d)
        return self.fc2(F.gelu(self.fc1(x)))         # -> (B, n, d)
```

**数式**：$\mathrm{FFN}(\mathbf{x}) = W_2 \, \mathrm{GELU}(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$

**shape フロー**：$(B, n, d) \to (B, n, d_{ff}) \to (B, n, d)$

### 5.3 Block の詳細

```python
class Block(nn.Module):
    def __init__(self, d_model, n_head, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):                            # (B, n, d)
        x = x + self.attn(self.ln1(x))               # 残差 + Attention
        x = x + self.ffn(self.ln2(x))                # 残差 + FFN
        return x
```

**数式**：

$$
\mathbf{x}' = \mathbf{x} + \mathrm{Attention}(\mathrm{LN}(\mathbf{x}))
$$

$$
\mathbf{x}'' = \mathbf{x}' + \mathrm{FFN}(\mathrm{LN}(\mathbf{x}'))
$$

### 5.4 TinyGPT の詳細

```python
class TinyGPT(nn.Module):
    def __init__(self, vocab, d_model, n_head, d_ff, n_layer, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)   # 簡略化: 学習可能な絶対位置
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, d_ff) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx):                           # idx: (B, n)
        B, n = idx.shape
        pos = torch.arange(n, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)     # (B, n, d)

        for blk in self.blocks:
            x = blk(x)                                # (B, n, d) を維持
        x = self.ln_f(x)
        return self.lm_head(x)                        # (B, n, vocab)
```

**数式**：

$$
\mathbf{x}^{(0)} = E_{token}(idx) + E_{pos}(pos)
$$

$$
\mathbf{x}^{(l+1)} = \mathrm{Block}^{(l)}(\mathbf{x}^{(l)}), \quad l = 0, 1, \ldots, L-1
$$

$$
\mathbf{x}^{(L)} = \mathrm{LayerNorm}(\mathbf{x}^{(L)})
$$

$$
\mathrm{logits} = W_{out} \mathbf{x}^{(L)}
$$


## 6. 因果性の数学的証明

### 6.1 因果マスクの定義

因果マスク行列 $M \in \{0, 1\}^{n \times n}$ は

$$
M_{ij} = \begin{cases} 1 & (j \leq i) \\ 0 & (j > i) \end{cases}
$$

スコア行列 $S \in \mathbb{R}^{n \times n}$ に対して、マスク後のスコアは

$$
S'_{ij} = \begin{cases} S_{ij} & (M_{ij} = 1) \\ -\infty & (M_{ij} = 0) \end{cases}
$$

### 6.2 因果性の証明

**定理**：因果マスクを持つ Transformer は、位置 $i$ の出力が位置 $j > i$ のトークンに依存しない。

**証明**：

Attention の出力の位置 $i$ は

$$
\mathbf{o}_i = \sum_{j=1}^{n} A_{ij} \mathbf{v}_j
$$

因果マスクにより $j > i$ のとき $A_{ij} = 0$ なので

$$
\mathbf{o}_i = \sum_{j=1}^{i} A_{ij} \mathbf{v}_j
$$

したがって、$\mathbf{o}_i$ は $j > i$ の $\mathbf{v}_j$ に依存しません。

残差接続 $\mathbf{x}' = \mathbf{x} + \mathbf{o}$ も、$\mathbf{x}'_i = \mathbf{x}_i + \mathbf{o}_i$ なので、$j > i$ のトークンに依存しません。

FFN はトークンごと独立に適用されるので、$\mathbf{x}''_i$ も $j > i$ のトークンに依存しません。

帰納法により、$L$ 層後の出力も位置 $i$ が $j > i$ のトークンに依存しません。$\square$

### 6.3 因果性のコード検証

```python
import torch

# 因果性: 末尾のトークンを変えても、それより前の位置の出力は不変
gpt = TinyGPT(vocab=100, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=16)
idx = torch.randint(0, 100, (3, 8))          # (B, n) = (3, 8)

logits = gpt(idx)
assert logits.shape == (3, 8, 100)           # (B, n, |V|)

idx2 = idx.clone()
idx2[:, -1] = (idx2[:, -1] + 1) % 100
logits2 = gpt(idx2)

# 位置 0〜n-2 の出力は不変
assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)
```

## 7. 計算量の詳細解析

### 7.1 1ブロックあたりの FLOPs

**Attention 層**：

| 操作 | FLOPs | 説明 |
|---|---|---|
| QKV 変換 | $3 \cdot B \cdot n \cdot d^2$ | 行列積 |
| スコア行列 | $B \cdot h \cdot n^2 \cdot (d/h)$ | $QK^\top$ |
| ソフトマックス | $B \cdot h \cdot n^2$ | exp, 和, 除算 |
| Attention 出力 | $B \cdot h \cdot n^2 \cdot (d/h)$ | $AV$ |
| 出力投影 | $B \cdot n \cdot d^2$ | $W_O$ |
| **小計** | $4Bd n^2 + 4Bn d^2$ | |

**FFN 層**：

| 操作 | FLOPs | 説明 |
|---|---|---|
| 第1層 | $B \cdot n \cdot d \cdot d_{ff}$ | $W_1$ |
| 活性化 | $B \cdot n \cdot d_{ff}$ | GELU |
| 第2層 | $B \cdot n \cdot d_{ff} \cdot d$ | $W_2$ |
| **小計** | $2Bn d \cdot d_{ff}$ | |

**1ブロック合計**：

$$
4Bd n^2 + 4Bn d^2 + 2Bn d \cdot d_{ff}
$$

$d_{ff} = 4d$ のとき

$$
4Bd n^2 + 4Bn d^2 + 8Bn d^2 = 4Bd n^2 + 12Bn d^2
$$

### 7.2 モデル全体の FLOPs

$L$ 層の場合

$$
L \cdot (4Bd n^2 + 12Bn d^2) + Bn d \cdot |V|
$$

（最後の項は出力層）

**具体例**：GPT-2 small（$B = 1$、$n = 1024$、$d = 768$、$L = 12$、$|V| = 50257$）

- Attention：$12 \times 4 \times 1 \times 768 \times 1024^2 = 38{,}805{,}354{,}496$ FLOPs
- FFN：$12 \times 12 \times 1 \times 1024 \times 768^2 = 8{,}707{,}581{,}696$ FLOPs
- 出力層：$1 \times 1024 \times 768 \times 50257 = 39{,}507{,}893{,}184$ FLOPs
- **合計**：約 87B FLOPs（1トークン生成あたり約 87M FLOPs）

### 7.3 Attention が支配的になる条件

Attention の FLOPs と FFN の FLOPs の比は

$$
\frac{4Bd n^2}{12Bn d^2} = \frac{n}{3d}
$$

$n > 3d$ のとき、Attention が FFN より計算量が大きくなります。

**具体例**：$d = 4096$ のとき、$n > 12288$ で Attention が支配的。


## 8. 重み共有（Weight Tying）

### 8.1 定式化

重み共有（Inan et al., 2017; Press & Wolf, 2017）は、トークン埋め込み行列 $E \in \mathbb{R}^{|V| \times d}$ と出力層の線形変換行列 $W_{out} \in \mathbb{R}^{d \times |V|}$ を共有します。

$$
W_{out} = E^\top
$$

入力埋め込み：$\mathbf{x} = E_{idx}$（$idx$ はトークン ID）

出力：$\mathrm{logits} = E \mathbf{h}$（$\mathbf{h}$ は最終隠れ状態）

### 8.2 なぜ有効か

**パラメータ削減**：$|V| \times d$ パラメータを削減。GPT-2 で約 3800万パラメータ（30%）の削減。

**表現の一貫性**：入力と出力で同じ「語彙空間」を使うため、学習が安定します。トークン $w$ の入力表現と出力表現が強制的に整合します。

**情報理論的解釈**：入力埋め込み $E_w$ は「トークン $w$ が持つ意味」の表現、出力層 $E_w^\top \mathbf{h}$ は「隠れ状態 $\mathbf{h}$ がトークン $w$ を予測する確率」の計算に使われます。同じ行列を使うことで、意味表現と予測が整合します。

### 8.3 数学的な効果

出力確率は

$$
P(w \mid \mathbf{h}) = \mathrm{softmax}(E \mathbf{h})_w = \frac{\exp(E_w^\top \mathbf{h})}{\sum_{w'} \exp(E_{w'}^\top \mathbf{h})}
$$

$E_w^\top \mathbf{h} = \|E_w\| \|\mathbf{h}\| \cos\theta_{w,h}$ は、トークン $w$ の埋め込みと隠れ状態の類似度を測ります。

## 9. コードによる検証

### 9.1 TinyGPT の完全実装（解説付き）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """因果的自己注意層

    数式: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    入力: (B, n, d) -> 出力: (B, n, d)
    """
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)   # Q, K, V を1本で作る
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, n, d = x.shape
        h = self.n_head

        # QKV 変換: (B, n, d) -> (B, n, 3d) -> 3 x (B, n, d)
        q, k, v = self.qkv(x).split(d, dim=-1)

        # ヘッド分割: (B, n, d) -> (B, h, n, d/h)
        q = q.view(B, n, h, self.d_head).transpose(1, 2)
        k = k.view(B, n, h, self.d_head).transpose(1, 2)
        v = v.view(B, n, h, self.d_head).transpose(1, 2)

        # スコア行列: (B, h, n, d/h) @ (B, h, d/h, n) -> (B, h, n, n)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # 因果マスク: 未来のトークンを -inf に
        mask = torch.tril(torch.ones(n, n, device=x.device)) == 0
        att = att.masked_fill(mask, float("-inf"))

        # ソフトマックス: 行和 = 1
        att = F.softmax(att, dim=-1)

        # Attention 出力: (B, h, n, n) @ (B, h, n, d/h) -> (B, h, n, d/h)
        y = att @ v

        # ヘッド結合: (B, h, n, d/h) -> (B, n, d)
        y = y.transpose(1, 2).contiguous().view(B, n, d)

        # 出力投影: (B, n, d) -> (B, n, d)
        return self.proj(y)


class FeedForward(nn.Module):
    """FFN 層

    数式: FFN(x) = W2 * GELU(W1 * x + b1) + b2
    入力: (B, n, d) -> 出力: (B, n, d)
    """
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    """Transformer ブロック（Pre-Norm）

    数式:
        x' = x + Attention(LN(x))
        x'' = x' + FFN(LN(x'))
    """
    def __init__(self, d_model, n_head, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """最小構成の GPT モデル

    数式:
        x^(0) = tok_emb(idx) + pos_emb(pos)
        x^(l+1) = Block(x^(l)) for l = 0, ..., L-1
        logits = lm_head(LN(x^(L)))
    """
    def __init__(self, vocab, d_model, n_head, d_ff, n_layer, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, d_ff) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

        # 重み共有
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        B, n = idx.shape
        pos = torch.arange(n, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)

        for blk in self.blocks:
            x = blk(x)

        x = self.ln_f(x)
        return self.lm_head(x)
```

### 9.2 パラメータ数の検証

```python
import torch
import torch.nn as nn

# TinyGPT のパラメータ数検証
vocab = 100
d_model = 32
n_head = 4
d_ff = 64
n_layer = 2
max_len = 16

gpt = TinyGPT(vocab, d_model, n_head, d_ff, n_layer, max_len)

# 理論値計算
# 埋め込み: vocab * d + max_len * d
embedding_params = vocab * d_model + max_len * d_model

# 1ブロック: Attention(4d^2 + 4d) + FFN(2*d*d_ff + d_ff + d) + LayerNorm(4d)
# バイアスありの場合
attn_params = 4 * d_model * d_model + 4 * d_model
ffn_params = d_model * d_ff + d_ff * d_model + d_ff + d_model
ln_params = 4 * d_model
block_params = attn_params + ffn_params + ln_params

# 出力層: Weight Tying なので追加なし
# ただし lm_head は tok_emb と共有されるが、パラメータ数としては tok_emb に含まれる

# 合計
total_theoretical = embedding_params + n_layer * block_params

total_actual = sum(p.numel() for p in gpt.parameters())

print(f"埋め込みパラメータ: {embedding_params:,}")
print(f"1ブロックパラメータ: {block_params:,}")
print(f"理論合計: {total_theoretical:,}")
print(f"実際の合計: {total_actual:,}")
assert total_theoretical == total_actual
```

### 9.3 因果性の検証

```python
import torch

gpt = TinyGPT(vocab=100, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=16)
gpt.eval()

# テスト1: 系列長 n で因果性を確認
for n in [4, 8, 16]:
    idx = torch.randint(0, 100, (2, n))
    logits = gpt(idx)

    # 末尾のトークンを変更
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % 100
    logits2 = gpt(idx2)

    # 位置 0〜n-2 は不変
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)
    print(f"系列長 {n}: 因果性 OK")

# テスト2: 系列長が変わっても shape が一貫することを確認
for n in [1, 4, 16, 32]:
    idx = torch.randint(0, 100, (1, n))
    logits = gpt(idx)
    assert logits.shape == (1, n, 100)
    print(f"系列長 {n}: shape {logits.shape} OK")
```

### 9.4 勾配の検証

```python
import torch

gpt = TinyGPT(vocab=100, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=16)
idx = torch.randint(0, 100, (2, 8))
logits = gpt(idx)

# 損失計算（仮のターゲット）
target = torch.randint(0, 100, (2, 8))
loss = F.cross_entropy(logits.view(-1, 100), target.view(-1))

# 勾配計算
loss.backward()

# 各パラメータの勾配ノルムを確認
for name, param in gpt.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        print(f"{name}: 勾配ノルム = {grad_norm:.6f}")
```

## 10. まとめ

| 概念 | 内容 | 重要性 |
|---|---|---|
| Pre-Norm ブロック | LN -> Attention/FFN -> 残差 | 現代 LLM の標準 |
| Post-Norm vs Pre-Norm | 勾配流れの違い、Pre-Norm が安定 | 深いモデルでの必須選択 |
| 残差接続 | $y = x + f(x)$、$I$ による勾配直通 | 勾配消失の防止 |
| Jacobian の固有値 | $I + W$ の固有値が勾配伝播を支配 | 安定性の理論的根拠 |
| shape フロー | $(B, n) \to (B, n, d) \to (B, n, d) \to (B, n, |V|)$ | 実装の整合性確認 |
| パラメータ数 | $12d^2 + 4d$ / ブロック | モデル設計の基礎 |
| 因果性 | 未来トークンへの依存を数学的に遮断 | 次トークン予測の正当性 |
| 計算量 | Attention $O(n^2 d)$、FFN $O(n d^2)$ | ボトルネックの理解 |
| 重み共有 | $W_{out} = E^\top$ | パラメータ削減と表現の一貫性 |

## 演習問題

### 問1（手計算）：Pre-Norm ブロックの出力

入力 $\mathbf{x} = [1, 2, 3, 4]$（$d = 4$）に対して、LayerNorm（$\gamma = 1$、$\beta = 0$）を適用した後、$f(\mathbf{x}) = W\mathbf{x}$（$W = \begin{bmatrix} 0.1 & 0 & 0 & 0 \\ 0 & 0.1 & 0 & 0 \\ 0 & 0 & 0.1 & 0 \\ 0 & 0 & 0 & 0.1 \end{bmatrix}$）を適用し、残差接続で元の入力を足した結果を計算せよ。

### 問2（手計算）：パラメータ数

$d = 512$、$d_{ff} = 2048$、$h = 8$、$L = 6$、$|V| = 10{,}000$、$max\_len = 1024$ の TinyGPT のパラメータ数を、以下の内訳で計算せよ。

1. トークン埋め込み
2. 位置埋め込み
3. 1ブロックの Attention
4. 1ブロックの FFN
5. 1ブロックの LayerNorm
6. 6ブロック合計
7. モデル全体（Weight Tying あり）

### 問3（手計算）：計算量

$B = 4$、$n = 512$、$d = 768$、$h = 12$、$d_{ff} = 3072$、$L = 12$ のとき、1フォワードパスあたりの FLOPs を計算せよ。Attention と FFN の比率はいくつか。

### 問4（手計算）：残差接続の勾配

$\mathbf{y} = \mathbf{x} + f(\mathbf{x})$、$f(\mathbf{x}) = W\mathbf{x}$、$W = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}$、$\mathbf{x} = [1, 1]$、損失 $L = \|\mathbf{y}\|^2$ のとき、$\frac{\partial L}{\partial \mathbf{x}}$ を計算せよ。残差なしの場合との比較も示せ。

### 問5（手計算）：因果マスク

系列長 $n = 4$ の因果マスク行列 $M$ を書け。$S = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{bmatrix}$ に因果マスクを適用した後のソフトマックス出力の各行の和を計算せよ。

### 問6（コード）：TinyGPT の実装と検証

TinyGPT クラスを実装し、$vocab = 50$、$d = 16$、$h = 4$、$d_{ff} = 32$、$L = 2$、$max\_len = 32$ でテストせよ。以下を assert で検証せよ。

1. 入力 $(B, n)$ に対して出力が $(B, n, vocab)$ であること
2. 系列長 $n \in \{1, 4, 8, 16\}$ で shape が一貫していること
3. 因果性（末尾トークン変更で前の位置の出力が不変）が成立すること
4. パラメータ数が理論値と一致すること

### 問7（コード）：Pre-Norm vs Post-Norm の勾配比較

同じパラメータを持つ Pre-Norm と Post-Norm の2層 Transformer を実装し、同じ入力に対して入力への勾配ノルムを比較せよ。Pre-Norm の方が勾配が大きいことを示せ。

### 問8（コード）：パラメータ数の可視化

$d \in \{128, 256, 512, 1024, 2048\}$、$L = 12$、$d_{ff} = 4d$、$|V| = 50{,}000$ でのモデル全体のパラメータ数を計算し、matplotlib でプロットせよ。$d$ に対して $O(d^2)$ で増加することを確認せよ。

### 問9（理論）：残差接続の Jacobian 固有値

$f(\mathbf{x}) = W\mathbf{x}$ のとき、残差接続ありの Jacobian $J = I + W$ の固有値が、$W$ の固有値 $\lambda_i$ に対して $1 + \lambda_i$ となることを証明せよ。$\lambda_i = -0.9$ と $\lambda_i = 2.0$ の場合、残差あり/なしの勾配伝播を比較せよ。

### 問10（応用）：GPT-2 サイズの設計

GPT-2 medium の仕様（$|V| = 50{,}257$、$d = 1024$、$L = 24$、$h = 16$、$d_{ff} = 4096$）に基づいて、以下を計算せよ。

1. モデル全体のパラメータ数
2. 1フォワードパスあたりの FLOPs（$B = 1$、$n = 1024$）
3. Attention と FFN の FLOPs 比率
4. スコア行列のメモリ使用量（float32）

## 解答

### 問1

LayerNorm($\mathbf{x}$)：$\mu = 2.5$、$\sigma^2 = 1.25$、$\sigma = \sqrt{1.25} \approx 1.118$

$\hat{\mathbf{x}} = \frac{[1, 2, 3, 4] - 2.5}{1.118} = [-1.3416, -0.4472, 0.4472, 1.3416]$

$W\hat{\mathbf{x}} = 0.1 \cdot \hat{\mathbf{x}} = [-0.1342, -0.0447, 0.0447, 0.1342]$

残差接続：$\mathbf{x}' = \mathbf{x} + W\hat{\mathbf{x}} = [0.8658, 1.9553, 3.0447, 4.1342]$

```python
import torch
import torch.nn as nn

x = torch.tensor([1., 2., 3., 4.])
ln = nn.LayerNorm(4, elementwise_affine=False)
x_ln = ln(x)
W = torch.diag(torch.tensor([0.1, 0.1, 0.1, 0.1]))
x_out = x + W @ x_ln
print(x_out)
```

### 問2

1. トークン埋め込み：$10{,}000 \times 512 = 5{,}120{,}000$
2. 位置埋め込み：$1024 \times 512 = 524{,}288$
3. 1ブロック Attention：$4 \times 512^2 + 4 \times 512 = 1{,}048{,}576 + 2{,}048 = 1{,}050{,}624$
4. 1ブロック FFN：$512 \times 2048 + 2048 \times 512 + 2048 + 512 = 2{,}097{,}152 + 2{,}560 = 2{,}099{,}712$
5. 1ブロック LayerNorm：$2 \times 2 \times 512 = 2{,}048$
6. 6ブロック合計：$6 \times (1{,}050{,}624 + 2{,}099{,}712 + 2{,}048) = 6 \times 3{,}152{,}384 = 18{,}914{,}304$
7. モデル全体：$5{,}120{,}000 + 524{,}288 + 18{,}914{,}304 = 24{,}558{,}592$

```python
d, d_ff, h, L, vocab, max_len = 512, 2048, 8, 6, 10000, 1024
embedding = vocab * d + max_len * d
attn = 4 * d * d + 4 * d
ffn = d * d_ff + d_ff * d + d_ff + d
ln = 4 * d
blocks = L * (attn + ffn + ln)
total = embedding + blocks
print(f"合計: {total:,}")
```

### 問3

Attention FLOPs：$L \times (4Bd n^2 + 4Bn d^2) = 12 \times (4 \times 4 \times 768 \times 512^2 + 4 \times 4 \times 512 \times 768^2)$

$= 12 \times (3{,}221{,}225{,}472 + 4{,}824{,}338{,}208) = 12 \times 8{,}045{,}563{,}680 = 96{,}546{,}764{,}160$

FFN FLOPs：$L \times 2Bn d \cdot d_{ff} = 12 \times 2 \times 4 \times 512 \times 768 \times 3072 = 12 \times 9{,}663{,}676{,}800 = 115{,}964{,}121{,}600$

比率：$\frac{96{,}546{,}764{,}160}{115{,}964{,}121{,}600} \approx 0.833$（Attention : FFN = 0.83 : 1）

```python
B, n, d, h, d_ff, L = 4, 512, 768, 12, 3072, 12
attn_flops = L * (4*B*d*n*n + 4*B*n*d*d)
ffn_flops = L * (2*B*n*d*d_ff)
print(f"Attention: {attn_flops:,}")
print(f"FFN: {ffn_flops:,}")
print(f"比率: {attn_flops/ffn_flops:.3f}")
```

### 問4

$\mathbf{y} = \mathbf{x} + W\mathbf{x} = (I + W)\mathbf{x} = \begin{bmatrix} 1.5 & 0 \\ 0 & 1.5 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.5 \\ 1.5 \end{bmatrix}$

$L = 1.5^2 + 1.5^2 = 4.5$

$\frac{\partial L}{\partial \mathbf{y}} = 2\mathbf{y} = [3, 3]$

残差あり：$\frac{\partial L}{\partial \mathbf{x}} = (I + W)^\top \frac{\partial L}{\partial \mathbf{y}} = \begin{bmatrix} 1.5 & 0 \\ 0 & 1.5 \end{bmatrix} \begin{bmatrix} 3 \\ 3 \end{bmatrix} = \begin{bmatrix} 4.5 \\ 4.5 \end{bmatrix}$

残差なし：$\frac{\partial L}{\partial \mathbf{x}} = W^\top \frac{\partial L}{\partial \mathbf{y}} = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix} \begin{bmatrix} 3 \\ 3 \end{bmatrix} = \begin{bmatrix} 1.5 \\ 1.5 \end{bmatrix}$

残差接続により勾配が 3 倍大きくなる。

```python
import torch

x = torch.tensor([1., 1.], requires_grad=True)
W = torch.diag(torch.tensor([0.5, 0.5]))

# 残差あり
y = x + W @ x
loss = y.pow(2).sum()
loss.backward()
print(f"残差あり: {x.grad}")  # [4.5, 4.5]

x.grad = None

# 残差なし
y = W @ x
loss = y.pow(2).sum()
loss.backward()
print(f"残差なし: {x.grad}")  # [1.5, 1.5]
```

### 問5

因果マスク：

$$
M = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 \end{bmatrix}
$$

マスク後のスコア：

$$
S' = \begin{bmatrix} 1 & -\infty & -\infty & -\infty \\ 5 & 6 & -\infty & -\infty \\ 9 & 10 & 11 & -\infty \\ 13 & 14 & 15 & 16 \end{bmatrix}
$$

ソフトマックス後の各行の和はすべて 1。

```python
import torch
import torch.nn.functional as F

S = torch.tensor([[1., 2., 3., 4.],
                  [5., 6., 7., 8.],
                  [9., 10., 11., 12.],
                  [13., 14., 15., 16.]])
mask = torch.tril(torch.ones(4, 4)) == 0
S_masked = S.masked_fill(mask, float('-inf'))
A = F.softmax(S_masked, dim=-1)
print(A)
print(f"行和: {A.sum(dim=-1)}")
```

### 問6

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, n, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        h = d // (d // 4)  # n_head = 4
        # 簡略化: n_head = 4, d_head = d // 4
        q = q.view(B, n, 4, d // 4).transpose(1, 2)
        k = k.view(B, n, 4, d // 4).transpose(1, 2)
        v = v.view(B, n, 4, d // 4).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // 4)
        mask = torch.tril(torch.ones(n, n, device=x.device)) == 0
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, n, d)
        return self.proj(y)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

class Block(nn.Module):
    def __init__(self, d_model, n_head, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab, d_model, n_head, d_ff, n_layer, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head, d_ff) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        B, n = idx.shape
        pos = torch.arange(n, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.lm_head(x)

# テスト
vocab, d, h, d_ff, L, max_len = 50, 16, 4, 32, 2, 32
gpt = TinyGPT(vocab, d, h, d_ff, L, max_len)

# 1. shape 検証
idx = torch.randint(0, vocab, (2, 8))
logits = gpt(idx)
assert logits.shape == (2, 8, vocab)

# 2. 系列長一貫性
for n in [1, 4, 8, 16]:
    idx = torch.randint(0, vocab, (1, n))
    logits = gpt(idx)
    assert logits.shape == (1, n, vocab)

# 3. 因果性
idx = torch.randint(0, vocab, (2, 8))
logits = gpt(idx)
idx2 = idx.clone()
idx2[:, -1] = (idx2[:, -1] + 1) % vocab
logits2 = gpt(idx2)
assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)

# 4. パラメータ数
embedding = vocab * d + max_len * d
attn = 4 * d * d + 4 * d
ffn = d * d_ff + d_ff * d + d_ff + d
ln = 4 * d
blocks = L * (attn + ffn + ln)
total = embedding + blocks
actual = sum(p.numel() for p in gpt.parameters())
assert total == actual

print("すべての検証: OK")
```

### 問7

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PreNormTransformer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, n_layer):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'ln1': nn.LayerNorm(d_model),
                'attn': nn.MultiheadAttention(d_model, n_head, batch_first=True),
                'ln2': nn.LayerNorm(d_model),
                'ffn': nn.Sequential(
                    nn.Linear(d_model, d_ff),
                    nn.GELU(),
                    nn.Linear(d_ff, d_model)
                )
            }) for _ in range(n_layer)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = x + blk['attn'](blk['ln1'](x), blk['ln1'](x), blk['ln1'](x))[0]
            x = x + blk['ffn'](blk['ln2'](x))
        return x

class PostNormTransformer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, n_layer):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'ln1': nn.LayerNorm(d_model),
                'attn': nn.MultiheadAttention(d_model, n_head, batch_first=True),
                'ln2': nn.LayerNorm(d_model),
                'ffn': nn.Sequential(
                    nn.Linear(d_model, d_ff),
                    nn.GELU(),
                    nn.Linear(d_ff, d_model)
                )
            }) for _ in range(n_layer)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk['ln1'](x + blk['attn'](x, x, x)[0])
            x = blk['ln2'](x + blk['ffn'](x))
        return x

d_model, n_head, d_ff, n_layer = 64, 4, 256, 4
x = torch.randn(2, 8, d_model, requires_grad=True)

# Pre-Norm
pre_model = PreNormTransformer(d_model, n_head, d_ff, n_layer)
out_pre = pre_model(x)
out_pre.sum().backward()
grad_pre = x.grad.norm().item()

x.grad = None

# Post-Norm
post_model = PostNormTransformer(d_model, n_head, d_ff, n_layer)
out_post = post_model(x)
out_post.sum().backward()
grad_post = x.grad.norm().item()

print(f"Pre-Norm 勾配ノルム: {grad_pre:.6f}")
print(f"Post-Norm 勾配ノルム: {grad_post:.6f}")
print(f"比率: {grad_pre / grad_post:.2f}x")
```

### 問8

```python
import matplotlib.pyplot as plt

d_values = [128, 256, 512, 1024, 2048]
L = 12
vocab = 50000
params = []

for d in d_values:
    d_ff = 4 * d
    embedding = vocab * d
    attn = 4 * d * d + 4 * d
    ffn = d * d_ff + d_ff * d + d_ff + d
    ln = 4 * d
    blocks = L * (attn + ffn + ln)
    total = embedding + blocks
    params.append(total)

plt.figure(figsize=(10, 4))
plt.plot(d_values, [p / 1e6 for p in params], 'o-', linewidth=2)
plt.xlabel('d_model')
plt.ylabel('Parameters (millions)')
plt.title('Model Parameters vs d_model (L=12, vocab=50000)')
plt.grid(True, alpha=0.3)
plt.savefig('param_scaling.png', dpi=150)
plt.show()

# O(d^2) の確認
for i in range(1, len(d_values)):
    ratio_params = params[i] / params[i-1]
    ratio_d = (d_values[i] / d_values[i-1]) ** 2
    print(f"d={d_values[i]}: パラメータ比={ratio_params:.2f}, d^2比={ratio_d:.2f}")
```

### 問9

$J = I + W$ の固有値：$J\mathbf{v} = (I + W)\mathbf{v} = \mathbf{v} + \lambda_i \mathbf{v} = (1 + \lambda_i)\mathbf{v}$

したがって、固有値は $1 + \lambda_i$。$\square$

$\lambda_i = -0.9$ の場合：

- 残差なし：$\lambda_i = -0.9$、$L$ 層後 $(-0.9)^L$（振動しながら減衰）
- 残差あり：$1 + \lambda_i = 0.1$、$L$ 層後 $0.1^L$（急速に減衰）

$\lambda_i = 2.0$ の場合：

- 残差なし：$\lambda_i = 2.0$、$L$ 層後 $2.0^L$（指数関数的に爆発）
- 残差あり：$1 + \lambda_i = 3.0$、$L$ 層後 $3.0^L$（さらに急速に爆発）

```python
import torch

# lambda_i = -0.9
lam = -0.9
L = 10
print(f"lambda=-0.9, L={L}:")
print(f"  残差なし: {lam**L:.6f}")
print(f"  残差あり: {(1+lam)**L:.6f}")

# lambda_i = 2.0
lam = 2.0
print(f"lambda=2.0, L={L}:")
print(f"  残差なし: {lam**L:.6f}")
print(f"  残差あり: {(1+lam)**L:.6f}")
```

### 問10

1. パラメータ数：

埋め込み：$50{,}257 \times 1024 = 51{,}463{,}168$

1ブロック：$12 \times 1024^2 + 4 \times 1024 = 12{,}582{,}912 + 4{,}096 = 12{,}587{,}008$

24ブロック：$24 \times 12{,}587{,}008 = 302{,}088{,}192$

合計：$51{,}463{,}168 + 302{,}088{,}192 = 353{,}551{,}360$（約 3.54 億）

2. FLOPs：

Attention：$24 \times (4 \times 1 \times 1024 \times 1024^2 + 4 \times 1 \times 1024 \times 1024^2) = 24 \times 8 \times 1024^3 = 206{,}158{,}430{,}208$

FFN：$24 \times 2 \times 1 \times 1024 \times 1024 \times 4096 = 24 \times 8{,}589{,}934{,}592 = 206{,}158{,}430{,}208$

合計：約 412B FLOPs

3. 比率：Attention : FFN = 1 : 1

4. スコア行列メモリ：$1 \times 16 \times 1024 \times 1024 \times 4 = 67{,}108{,}864$ B $= 64$ MB

```python
V, d, L, h, d_ff, n = 50257, 1024, 24, 16, 4096, 1024

# 1. パラメータ数
embedding = V * d
block = 12 * d * d + 4 * d
total = embedding + L * block
print(f"パラメータ数: {total:,} ({total/1e6:.2f}M)")

# 2. FLOPs
attn_flops = L * (4 * 1 * d * n * n + 4 * 1 * n * d * d)
ffn_flops = L * (2 * 1 * n * d * d_ff)
print(f"Attention FLOPs: {attn_flops:,}")
print(f"FFN FLOPs: {ffn_flops:,}")
print(f"合計: {attn_flops + ffn_flops:,}")

# 3. 比率
print(f"比率: {attn_flops/ffn_flops:.3f}")

# 4. スコア行列メモリ
score_memory = 1 * h * n * n * 4
print(f"スコア行列メモリ: {score_memory:,} B ({score_memory/1024/1024:.1f} MB)")
```

