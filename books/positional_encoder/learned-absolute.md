---
title: "第4章 学習型絶対位置埋め込み"
---

## この章で学ぶこと

- 位置IDを埋め込みベクトルとして学習する方法
- Sinusoidalとの違いと使い分け
- 最大長を超えたときに何が起きるか
- Pythonで学習型位置埋め込みを実装できるようになる

前章のSinusoidalは、三角関数で位置を表す**固定**の手法でした。この章では、位置ごとのベクトルを**学習**する方法を見ます。BERTやGPT-2など、多くのモデルで使われてきたシンプルな手法です。

## 1. 学習型絶対位置とは

学習型絶対位置埋め込みでは、位置 $0, 1, 2, \dots$ のそれぞれにベクトルを割り当て、そのベクトルを学習で更新します。

- 位置IDを `nn.Embedding` で引く
- トークンの埋め込みに足す
- 誤差逆伝播で位置ベクトルも更新される

Sinusoidalとの最大の違いは、**位置ベクトルがパラメータとして学習される**ことです。

## 2. nn.Embeddingで実装する

PyTorchの `nn.Embedding` は、整数IDからベクトルを引く層です。トークンの埋め込みと同じ仕組みを、位置IDに対しても使います。

```python
import torch
import torch.nn as nn

class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device)
        return x + self.pos_emb(pos)

model = LearnedPositionalEmbedding(max_len=128, d_model=64)
x = torch.randn(2, 10, 64)  # バッチ2、系列長10、次元64
out = model(x)
print("shape:", out.shape)
```

`self.pos_emb(pos)` の形状は `(seq_len, d_model)` です。これを `(batch, seq_len, d_model)` の `x` に足すと、ブロードキャストによって全バッチに同じ位置ベクトルが加算されます。

### パラメータ数を確認する

```python
def count_params(module):
    return sum(p.numel() for p in module.parameters())

print("位置埋め込みのパラメータ数:", count_params(model))
# max_len * d_model = 128 * 64 = 8192
```

`max_len` と `d_model` の積がそのままパラメータ数になります。`max_len=512`、`d_model=768` なら約39万個です。トークン埋め込みに比べれば小さいですが、無視できる量ではありません。

## 3. 学習で位置ベクトルが更新される

位置埋め込みも通常のパラメータなので、勾配が流れます。実際に確認してみましょう。

```python
pos_emb = nn.Embedding(10, 4)
pos = torch.arange(10)

out = pos_emb(pos)
loss = (out ** 2).sum()
loss.backward()

print("勾配が存在する？:", pos_emb.weight.grad is not None)
print("勾配の最大値:", pos_emb.weight.grad.abs().max().item())
```

学習が進むと、位置ごとのベクトルはタスクに都合のよい形に調整されます。ただし、Sinusoidalのような「隣り合う位置は似ている」といった構造は、明示的には与えられません。データから必要なら学ぶ、というスタンスです。

## 4. Sinusoidalとの比較

| 項目 | Sinusoidal | 学習型絶対位置 |
| --- | --- | --- |
| パラメータ | なし | あり（`max_len * d_model`） |
| 位置の表現 | 三角関数で固定 | データから学習 |
| 長さの外挿 | 弱い | できない |
| 実装 | やや複雑 | とても簡単 |
| 表現力 | 固定 | 学習次第で柔軟 |
| 相対位置の構造 | ある程度ある | 明示的にはない |

学習型は「位置ごとに独立したベクトルを覚える」イメージです。そのため、学習データにない位置は基本的に扱えません。

## 5. 最大長を超えたとき

学習型の最も大きな制約は、**学習時に決めた最大長を超えられない**ことです。

```python
model = LearnedPositionalEmbedding(max_len=10, d_model=64)
x = torch.randn(1, 15, 64)  # 最大長10なのに15トークン

try:
    out = model(x)
except IndexError as e:
    print("IndexError:", e)
```

`max_len=10` に対して位置IDが10以上になると、埋め込み表の範囲外アクセスになり、`IndexError` が発生します。

### なぜ外挿できないのか

学習型は、位置0から位置9までのベクトルしか持っていません。位置10のベクトルは存在しないため、計算できません。

無理やり新しい位置を割り当てても、そのベクトルは学習されていないので、モデルは意味のある表現として扱えません。コンテキスト長を広げるには、以下のどれかが必要です。

- 最大長を大きくして再学習する
- 位置埋め込みを補間する
- 相対位置やRoPEなど、長さに依存しにくい手法に変える

## 6. 長所と限界

### 長所

- 実装が非常にシンプル
- 位置ごとに自由な表現を学習できる
- 固定長のタスクでは十分な性能が出る
- BERT系のエンコーダと相性がよい

### 限界

- 学習時の最大長を超えられない
- 位置ベクトルが独立で、相対的な構造を持たない
- 長い系列に拡張するたびに再学習が必要
- パラメータ数が最大長に比例する

## 7. 演習

1. `max_len=10` のモデルに系列長15を入力し、どんなエラーが出るか確認しましょう。
2. `max_len` と `d_model` を変えて、パラメータ数を計算してみましょう。
3. 位置埋め込みをランダム初期化した場合と、Sinusoidalで初期化した場合で、学習の収束に違いが出るか実験してみましょう。
4. 学習型の位置埋め込みをヒートマップで可視化し、Sinusoidalと見比べてみましょう。

## 8. まとめ

- 学習型絶対位置は、位置IDを埋め込みベクトルとして学習する
- 実装は `nn.Embedding` だけでとても簡単
- 最大長を超えると `IndexError` になり、外挿できない
- 固定長タスクでは強いが、長文脈には向かない
- この限界が、相対位置やRoPEへの動機になる

次章では、「何番目か」ではなく「どれくらい離れているか」を扱う **相対位置エンコーディング** を見ていきます。

> 本章のコードは `code/ch04_learned_absolute.py` にまとめています。
