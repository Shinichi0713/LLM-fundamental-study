---
title: "Transformerブロック ― 部品を1つの forward に組み立てる"
---

## ここまでの部品をつなぐ

第8章の FFN、第9章の Attention、第10章の位置エンコーディング、第11章の正規化。ここまでは部品別に見てきました。本章ではそれらを1つの forward につなぎます。

## Pre-Norm ブロックの数式

現代の LLM で標準的な **Pre-Norm** の形は次の2行です。

$$
\mathbf{x}' = \mathbf{x} + \mathrm{Attention}(\mathrm{LN}(\mathbf{x}))
$$

$$
\mathbf{x}'' = \mathbf{x}' + \mathrm{FFN}(\mathrm{LN}(\mathbf{x}'))
$$

- 各部品の前に LayerNorm（第11章）を置く
- 各部品の出力を足し戻す（**残差接続**）
- shape は入力も出力も $(B, n, d_{model})$ のまま

元の Transformer 論文は部品の後に LN を置く **Post-Norm** ですが、深く積む現代の LLM では学習の安定性から Pre-Norm が主流です。

### 残差接続は勾配の「直通道路」

$\mathbf{y} = \mathbf{x} + f(\mathbf{x})$ の微分（第6章の連鎖律）は

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = I + \frac{\partial f}{\partial \mathbf{x}}
$$

恒等項 $I$ があるため、勾配が $f$ の微分だけに依存せず **入力側へ直接届きます**。100層の先頭でも勾配が消えにくいのはこのためです。

## forward 全体の shape フロー

| 段階 | 演算 | shape |
| --- | --- | --- |
| トークン ID | — | $(B, n)$ |
| 埋め込み + 位置（第3章 / 第10章） | lookup | $(B, n, d)$ |
| ブロック ×$L$ 層 | Pre-Norm + Attention + FFN | $(B, n, d)$ |
| 最終 LayerNorm | 正規化 | $(B, n, d)$ |
| 出力層 | $E^\top \mathbf{h}$（weight tying） | $(B, n, \lvert V \rvert)$ |

1つのブロックの主な計算量は Attention が $O(n^2 d)$、FFN が $O(n d^2)$。パラメータは Attention $4d^2$ + FFN $8d^2$ で、**1層あたりおよそ $12d^2$**（バイアス除く）です。本章の TinyGPT は実行を速くするため $d_{ff} = 2d$ にしています。

## 最小構成の完全実装

部品の shape と対応づけて読むための、動く最小 GPT です。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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

        # (B, n, d) -> (B, h, n, d/h)  ヘッド分割は reshape と transpose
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


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):                            # (B, n, d)
        return self.fc2(F.gelu(self.fc1(x)))         # -> (B, n, d)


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

位置エンコーディングはコードを簡潔にするため学習可能な絶対位置にしています。実際の LLM は第10章の RoPE を Query/Key に適用します。

## forward の性質を検証する

```python
torch.manual_seed(0)
gpt = TinyGPT(vocab=100, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=16)
idx = torch.randint(0, 100, (3, 8))          # (B, n) = (3, 8)

logits = gpt(idx)
assert logits.shape == (3, 8, 100)           # (B, n, |V|)

# 1) 因果性: 末尾のトークンを変えても、それより前の位置の出力は不変
idx2 = idx.clone()
idx2[:, -1] = (idx2[:, -1] + 1) % 100
logits2 = gpt(idx2)
assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)

# 2) 全層の shape が (B, n, d) のまま維持されること
x = torch.randn(3, 8, 32)
for blk in gpt.blocks:
    x = blk(x)
    assert x.shape == (3, 8, 32)

# 3) パラメータ数の内訳（d=32, d_ff=64 の TinyGPT で厳密に一致する）
d, d_ff = 32, 64
expected = (4 * d * d + 4 * d            # Attention: QKV + proj + バイアス
            + 2 * d * d_ff + d_ff + d    # FFN: 2つのLinear + バイアス
            + 4 * d)                     # LayerNorm 2個（γ, β）
n_params = sum(p.numel() for p in gpt.blocks[0].parameters())
assert n_params == expected              # 8544
assert expected < 12 * d * d             # d_ff=4d の標準形なら約12d^2
```

因果性の assert は特に重要です。**未来のトークンを見た時点で、このモデルは次トークン予測器として失格** になります。マスクの実装を疑わしいと思ったとき、まずこれが確かめられます。

## 手計算から実装への対応表

| 数式 | コード | 章 |
| --- | --- | --- |
| $\mathbf{q} = W_Q\mathbf{x}$ 等 | `self.qkv(x).split(...)` | 第2章 |
| $QK^\top / \sqrt{d_k}$ | `q @ k.transpose(-2,-1) / sqrt(...)` | 第9章 |
| 因果マスク $-\infty$ | `masked_fill(mask, float("-inf"))` | 第9章 |
| $\mathrm{softmax}(\cdot)V$ | `F.softmax(...) @ v` | 第5章 |
| $d \to 4d \to d$ | `fc1` → `gelu` → `fc2` | 第8章 |
| $\mathbf{y} = \mathbf{x} + f(\mathbf{x})$ | `x = x + ...` | 第11章 |
| $(B, n) \to (B, n, \lvert V \rvert)$ | `lm_head(x)` | 第3章 |

## まとめ

- Pre-Norm ブロックは「LN → Attention → 残差」「LN → FFN → 残差」の2段
- 残差接続の恒等項 $I$ が勾配の直通道路になる
- forward は $(B, n) \to (B, n, d) \to (B, n, \lvert V \rvert)$ の一貫した shape フロー
- 因果性はコードの assert で機械的に検証できる

次章では、このモデルを実際に学習させるループ（データ・マスキング・更新）を実装します。

## 演習

**問1（shape・計算）** GPT-2 small（$|V| = 50{,}257$、$d = 768$、ヘッド12、12層、$d_{ff} = 4d$）のパラメータ数を、(a) 埋め込み、(b) 1層のブロック、(c) 合計 の順に概算し、実際の約 1.24 億と比べよ。

**問2（コード）** 本編の TinyGPT を実行し、因果性の assert が通ることを確認せよ。さらに系列長 $n$ を変えても同じ assert が通ることを確かめよ。

**問3（思考）** 残差接続をすべて外した場合、深さを増やすと学習がどうなるかを、第6章の連鎖律の式を使って説明せよ。

**問4（計算量）** $n = 4096$、ヘッド12、バッチ1のときの Attention スコア行列 $(1, 12, 4096, 4096)$ が fp32 で必要とするメモリを求めよ。

:::details 解答

**問1**

- (a) 埋め込み: $50{,}257 \times 768 \approx 3{,}860$ 万
- (b) 1層: Attention $4d^2$ + FFN $8d^2$ = $12 \times 768^2 \approx 708$ 万
- (c) 合計: $3{,}860万 + 708万 \times 12 \approx 1.24$ 億

GPT-2 small の公式な約 124M とほぼ一致します。

**問2**

```python
import torch

gpt = TinyGPT(vocab=100, d_model=32, n_head=4, d_ff=64, n_layer=2, max_len=64)
for n in [4, 16, 32]:
    idx = torch.randint(0, 100, (2, n))
    out = gpt(idx)
    assert out.shape == (2, n, 100)
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % 100
    assert torch.allclose(gpt(idx)[:, :-1], gpt(idx2)[:, :-1], atol=1e-5)
```

**問3**

残差が無いと、入力から損失までの微分は各層の Jacobian の**積**になり、

$$
\frac{\partial L}{\partial \mathbf{x}_0} =
\frac{\partial L}{\partial \mathbf{x}_L}
\prod_{l=1}^{L} \frac{\partial f_l}{\partial \mathbf{x}_{l-1}}
$$

各因子の固有値が1より小さければ指数的に減り（勾配消失）、大きければ指数的に増えます（勾配爆発）。残差があると $I + \partial f/\partial x$ という因子になり、積の中に「1」が入ることで勾配が素通りします。

**問4**

要素数 $1 \times 12 \times 4096 \times 4096 = 201{,}326{,}592$。fp32 は4バイトなので

$$
201{,}326{,}592 \times 4 \approx 805\ \text{MB}
$$

1つのブロックで約 805MB に達します（学習時は中間値も加わります）。これが $O(n^2)$ の実害であり、FlashAttention や KV キャッシュ（第14章）などの工夫につながります。

:::
