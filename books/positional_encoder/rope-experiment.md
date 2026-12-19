---
title: "第10章 mini BERTでRoPEを検証する"
---

## この章で学ぶこと

- 小さなTransformerで位置エンコーダの効果を測る方法を理解する
- 「先頭トークン当て」というタスクで、位置情報の有無を比較できる
- 位置エンコーダなし・Sinusoidal・学習型・RoPEを実際に学習させる
- 実験結果を正しく解釈する注意点を知る

ここまでの章で、位置エンコーダの理論と実装を学びました。この章では、実際に小さなTransformerを学習させて、位置エンコーダの有無が性能にどう影響するかを確認します。

## 1. 検証の目的

検証したいことはシンプルです。

> 位置情報を与えないと、モデルは「先頭のトークン」を特定できるのか？

もし位置エンコーダが本当に必要なら、位置なしモデルはこのタスクを解けず、位置ありモデルは解けるはずです。

比較するのは次の4つです。

| モード | 位置の与え方 |
| --- | --- |
| `none` | 位置情報なし |
| `sinusoidal` | 入力にSinusoidalを加算 |
| `learned` | 入力に学習型絶対位置を加算 |
| `rope` | Q/Kを回転 |

## 2. 実験設計

### タスク: 先頭トークン当て

長さ8のトークン列をランダムに作り、**先頭のトークン**を当てる分類タスクを考えます。

```text
入力: [7, 2, 11, 5, 0, 9, 3, 14]
正解: 7
```

トークンの内容だけを見ても、どれが先頭かは分かりません。位置情報が必須のタスクです。

### モデル: 双方向Attention + 平均プーリング

モデルは次の構成にします。

1. トークン埋め込み
2. 位置エンコーディング（モードによる）
3. Transformerブロック（双方向Attention + FFN）
4. 系列方向の平均プーリング
5. 語彙数への線形分類

双方向Attentionと平均プーリングを使うのは、位置情報がない場合に**順列不変**にするためです。入力トークンを並べ替えても、平均プーリングの出力は変わりません。

### トークンの重複を避ける

各系列内でトークンが重複しないようにサンプリングします。重複があると、「系列内で一番多く出現するトークン」を予測する近道ができてしまい、純粋な位置情報の比較にならないからです。

この設定では、位置なしモデルは「集合の中から1つを当てる」ことしかできません。系列長8なら、上限は約 $1/8 = 12.5\%$ です。

## 3. モデルの実装

### SinusoidalとRoPEの部品

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def sinusoidal_pe(max_len, d_model, base=10000.0):
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    i = torch.arange(0, d_model, 2, dtype=torch.float)
    div = torch.exp(-math.log(base) * i / d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

def build_rope_cache(seq_len, dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    pos = torch.arange(seq_len).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(q, k, cos, sin):
    cos = cos.to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin.to(q.dtype).unsqueeze(0).unsqueeze(0)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
```

### マルチヘッドSelf-Attention

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len, use_rope=False):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        if use_rope:
            cos, sin = build_rope_cache(max_len, self.head_dim)
            self.register_buffer("cos_cached", cos, persistent=False)
            self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = apply_rope(q, k, self.cos_cached[:T], self.sin_cached[:T])

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out)
```

### TinyEncoder

```python
class TinyEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=64, num_heads=4, max_len=8, pos_mode="none"):
        super().__init__()
        assert pos_mode in {"none", "sinusoidal", "learned", "rope"}
        self.pos_mode = pos_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)

        if pos_mode == "sinusoidal":
            self.register_buffer("pe", sinusoidal_pe(max_len, d_model), persistent=False)
        elif pos_mode == "learned":
            self.pos_emb = nn.Embedding(max_len, d_model)

        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(
            d_model, num_heads, max_len, use_rope=(pos_mode == "rope")
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx)

        if self.pos_mode == "sinusoidal":
            x = x + self.pe[:T]
        elif self.pos_mode == "learned":
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)

        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        x = self.ln_f(x)

        pooled = x.mean(dim=1)
        return self.head(pooled)
```

## 4. データと学習ループ

```python
def make_data(vocab_size, seq_len, num_samples, seed):
    g = torch.Generator().manual_seed(seed)
    rows = [
        torch.randperm(vocab_size, generator=g)[:seq_len]
        for _ in range(num_samples)
    ]
    x = torch.stack(rows)
    y = x[:, 0]  # 先頭トークン
    return x, y

def train_and_eval(mode, train_x, train_y, eval_x, eval_y, steps=400):
    torch.manual_seed(0)
    model = TinyEncoder(
        vocab_size=16,
        d_model=64,
        num_heads=4,
        max_len=8,
        pos_mode=mode,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for step in range(steps):
        idx = torch.randint(0, train_x.size(0), (64,))
        logits = model(train_x[idx])
        loss = F.cross_entropy(logits, train_y[idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(eval_x)
        acc = (logits.argmax(dim=-1) == eval_y).float().mean().item()
    return loss.item(), acc
```

## 5. 実験結果

実行した結果の一例です（環境やシードによって数値は変わります）。

| モード | loss | accuracy |
| --- | --- | --- |
| `none` | 2.1863 | 13.67% |
| `sinusoidal` | 0.0037 | 100.00% |
| `learned` | 0.0033 | 100.00% |
| `rope` | 0.0046 | 100.00% |

### 結果の読み方

**位置なしモデル**は、精度が約13.7%に留まりました。これは「系列長8の集合から1つを当てる」上限（12.5%）に近い値です。位置情報がないため、先頭を特定できていません。

**位置ありモデル**は、Sinusoidal・学習型・RoPEのすべてが100%に達しました。このタスクでは、位置情報さえ与えれば、どの方式でも解けることを示しています。

### この実験から分かること

- 位置情報は、語順を扱うために本当に必要
- 正しい位置情報を与えれば、小さなモデルでもタスクを解ける
- この単純なタスクでは、位置エンコーディングの方式による差は出にくい

### この実験から分からないこと

- 長い系列への外挿性能
- 長文脈での性能
- 学習効率やメモリ効率
- 実際のLLMでの性能差

方式の優劣を判断するには、長文脈や外挿を含む、より現実的なベンチマークが必要です。

## 6. 発展実験

余裕があれば、次の実験を試してみてください。

1. **推論時の系列長を伸ばす**  
   学習時は8、推論時は16にすると、学習型絶対位置は `IndexError` になります。SinusoidalとRoPEは計算できますが、精度は劣化する可能性があります。

2. **位置をシャッフルする**  
   推論時にトークンを並べ替えて、予測がどう変わるかを見ます。位置ありモデルは大きく変化し、位置なしモデルは変化しないはずです。

3. **層を増やす**  
   `num_layers=2` などにして、性能と学習時間の変化を確認します。

4. **トークンを重複させる**  
   重複ありのデータにすると、位置なしモデルが「頻度」で近道をするため、精度が上がります。この近道を防ぐために、本章では重複なしにしています。

## 7. 演習

1. `steps` を100, 200, 400に変えて、学習曲線の違いを確認しましょう。
2. `d_model` を32, 128に変えて、精度と学習時間を比べましょう。
3. 推論時だけ系列長16にして、各モードの挙動を確認しましょう。
4. 位置なしモデルがなぜ12.5%前後になるのか、順列不変性から説明してみましょう。

## 8. まとめ

- 「先頭トークン当て」は位置情報が必須のタスク
- 双方向Attention + 平均プーリングでは、位置なしモデルは順列不変になる
- 位置なしモデルは約12.5%、位置ありモデルは100%に到達
- Sinusoidal・学習型・RoPEのどれでも、このタスクは解ける
- 方式の優劣は、長文脈・外挿・効率を含む実験で判断する

次章では、テキスト以外のデータ、特に画像の2D位置エンコーディングを見ていきます。

> 本章の完全なコードは `code/ch10_mini_bert_experiment.py` にまとめています。
