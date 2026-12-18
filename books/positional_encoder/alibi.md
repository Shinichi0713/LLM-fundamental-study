---
title: "第6章 ALiBi ── 距離ペナルティで外挿する"
---

## この章で学ぶこと

- ALiBiの基本的なアイデアを説明できる
- 距離に比例したペナルティをAttentionに入れる方法を理解する
- なぜ長い系列への外挿がしやすいのかを知る
- PythonでALiBiを実装し、距離減衰を確認できる

前章の相対位置バイアスは、距離をバケットに分けて学習しました。この章では、もっとシンプルに**距離に比例したペナルティ**をAttentionに加える **ALiBi** を学びます。

ALiBiは "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" で提案された手法です。名前の通り、短い系列で学習しても長い系列に外挿しやすいことを狙っています。

## 1. ALiBiとは

ALiBi（Attention with Linear Biases）は、位置埋め込みを入力に足しません。代わりに、Attentionスコアに**距離に応じた線形のペナルティ**を加えます。

- 位置埋め込みのパラメータを持たない
- 距離が離れるほどスコアを下げる
- ヘッドごとにペナルティの傾きを変える

「遠くのトークンは見えにくくする」という、直感的でシンプルな仕組みです。

## 2. 数式を読む

トークン $i$ と $j$ のAttentionスコアを考えます。ALiBiでは、次のバイアスを加えます。

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} - m_h |i-j|
$$

- $m_h$: ヘッド $h$ ごとの傾き（正の値）
- $|i-j|$: トークン間の距離
- 距離が大きいほど、スコアが大きく下がる

因果マスクを使う場合は、未来のトークンを見ないようにマスクした上で、過去のトークンとの距離に応じたペナルティを加えます。

### ヘッドごとに異なる傾き

ALiBiでは、ヘッドごとに傾き $m_h$ を変えます。傾きは次の幾何級数で決めます。

$$
m_h = 2^{-8h/H}, \quad h = 1, 2, \dots, H
$$

例えばヘッド数 $H=8$ なら、傾きは次のようになります。

```text
1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256
```

- 傾きが大きいヘッド: 近距離に強く注目する
- 傾きが小さいヘッド: 遠距離にも広く注目する

これにより、モデルは複数の距離スケールを同時に扱えます。

## 3. なぜ外挿しやすいのか

ALiBiが長い系列に強い理由は、次の3つです。

### 位置IDを使わない

学習型絶対位置のように「位置10のベクトル」を持たないため、未知の位置IDに困りません。

### 距離は連続量として扱える

距離 $|i-j|$ は、系列が長くなっても同じ式で計算できます。学習時より長い距離でも、ペナルティの値を計算できます。

### 線形ペナルティは単純で安定

距離に対して線形に減衰するため、遠距離でも値が爆発せず、挙動が予測しやすいです。

> **注意**: ALiBiが「どんなに長くても完璧に外挿できる」という意味ではありません。学習分布から大きく外れれば性能は劣化します。あくまで「位置埋め込みより外挿しやすい」という性質です。

## 4. Pythonで実装する

まず、ヘッドごとの傾きとバイアス行列を作ります。

```python
import torch

def alibi_slopes(num_heads):
    # h = 1, ..., H に対して 2^(-8h/H)
    h = torch.arange(1, num_heads + 1, dtype=torch.float)
    return 2.0 ** (-8.0 * h / num_heads)

def alibi_bias(seq_len, num_heads, causal=False):
    pos = torch.arange(seq_len)
    distance = pos[:, None] - pos[None, :]  # i - j

    if causal:
        distance = distance.clamp(min=0)  # 未来は後でマスクする
    else:
        distance = distance.abs()

    slopes = alibi_slopes(num_heads)
    # (num_heads, seq_len, seq_len)
    return -slopes[:, None, None] * distance.float()[None, :, :]

bias = alibi_bias(seq_len=8, num_heads=4)
print("bias shape:", bias.shape)
print("傾き:", alibi_slopes(4))
```

バイアスをAttentionスコアに足します。

```python
def softmax(x):
    x = x - x.max(dim=-1, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=-1, keepdim=True)

seq_len, d_model, num_heads = 8, 16, 4

q = torch.randn(seq_len, d_model)
k = torch.randn(seq_len, d_model)

scores = q @ k.T / d_model ** 0.5
scores = scores.unsqueeze(0) + bias  # ヘッド方向にブロードキャスト
weights = softmax(scores)

print("weights shape:", weights.shape)
print("各ヘッドの重みの合計:", weights.sum(dim=-1))
```

## 5. 距離減衰を確認する

QueryとKeyをすべて0にすると、スコアは0になり、バイアスだけが効きます。このとき、softmaxの重みは距離によってどう変わるでしょうか。

```python
seq_len = 8
q = torch.zeros(seq_len, 16)
k = torch.zeros(seq_len, 16)

scores = q @ k.T / 16 ** 0.5
scores = scores.unsqueeze(0) + alibi_bias(seq_len, num_heads=4)
weights = softmax(scores)

# 最後のトークンが、各過去トークンをどれくらい見るか
print("ヘッド0:", weights[0, -1].tolist())
print("ヘッド3:", weights[3, -1].tolist())
```

ヘッド0（傾きが大きい）は直前のトークンに強く注目し、ヘッド3（傾きが小さい）はより広く注目するはずです。

### 因果マスクと組み合わせる

```python
def causal_mask(seq_len):
    return torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

scores = q @ k.T / 16 ** 0.5
scores = scores.unsqueeze(0) + alibi_bias(seq_len, num_heads=4, causal=True)
scores = scores.masked_fill(causal_mask(seq_len), float("-inf"))
weights = softmax(scores)

print("未来の重みが0か:", torch.allclose(
    weights.triu(diagonal=1), torch.zeros_like(weights)
))
```

## 6. 相対位置バイアスとの比較

| 項目 | T5型相対位置 | ALiBi |
| --- | --- | --- |
| バイアスの形 | 学習するバケット | 固定の線形ペナルティ |
| パラメータ | あり | なし |
| 距離の上限 | バケット設計に依存 | 実質なし |
| 外挿 | 設計次第 | しやすい |
| 実装 | やや複雑 | とても簡単 |
| 表現力 | 高い | シンプル |

ALiBiは「学習パラメータを増やさず、距離減衰だけで位置を表現する」潔い手法です。一方で、距離の減衰の仕方が固定なので、タスクによっては表現力が不足することがあります。

## 7. 長所と限界

### 長所

- 実装が非常にシンプル
- 位置埋め込みのパラメータが不要
- 長い系列への外挿がしやすい
- ヘッドごとに異なる距離スケールを持てる

### 限界

- 距離減衰が固定で、学習の柔軟性は低い
- 相対位置の細かい関係を表現するのは苦手
- すべてのタスクでRoPEより優れるわけではない
- 因果マスクとの組み合わせを間違えると未来が見えてしまう

## 8. 演習

1. ヘッド数を4, 8, 16に変えて、傾きの分布を確認しましょう。
2. `alibi_bias` をヒートマップで可視化し、距離が離れるほど値が下がることを確かめましょう。
3. 傾きをすべて同じ値にした場合と、幾何級数にした場合で、Attentionの重みがどう変わるか比較しましょう。
4. ALiBiが学習型絶対位置より外挿しやすい理由を、3行で説明してみましょう。

## 9. まとめ

- ALiBiはAttentionスコアに距離に比例したペナルティを加える
- 位置埋め込みを使わず、ヘッドごとに異なる傾きを持つ
- 距離は連続量なので、長い系列でも同じ式で計算できる
- 実装が簡単で、長文脈への外挿に強い
- 一方で、距離減衰が固定という表現力の制約がある

次章からは、現代のLLMで最も広く使われている **RoPE** に入ります。まずは数学的な仕組みを丁寧に見ていきます。

> 本章のコードは `code/ch06_alibi.py` にまとめています。
