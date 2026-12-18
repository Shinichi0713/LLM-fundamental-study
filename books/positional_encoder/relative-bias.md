---
title: "第5章 相対位置エンコーディング"
---

## この章で学ぶこと

- 絶対位置と相対位置の違いを説明できる
- 距離に応じたバイアスをAttentionに入れる考え方を理解する
- T5型の相対位置バイアスをPythonで実装できる
- 相対位置が「位置のずれ」に対して頑健な理由を知る

前章までの方法は、「何番目か」という**絶対位置**を扱っていました。しかし、文章の意味は「何番目か」よりも「相手からどれくらい離れているか」で決まることが多くあります。この章では、**相対位置エンコーディング**を学びます。

## 1. 絶対位置と相対位置

| 種類 | 表すもの | 例 |
| --- | --- | --- |
| 絶対位置 | 文中の何番目か | 「3番目の単語」 |
| 相対位置 | 相手との距離 | 「2つ前の単語」 |

例えば「私は昨日、駅前のカフェで友達と会った」という文を、1文だけ後ろにずらしても意味は変わりません。大切なのは「昨日」が「会った」より前にある、といった**相対的な関係**です。

絶対位置埋め込みは、このようなずれに対して弱いという課題があります。相対位置は、最初から距離だけを扱うことで、この問題を緩和します。

## 2. 相対位置のアイデア

トークン $i$ とトークン $j$ の距離を $i-j$ とします。相対位置エンコーディングでは、この距離に応じてAttentionのスコアを補正します。

基本的な形は次の通りです。

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} + b(i-j)
$$

$b(i-j)$ が相対位置バイアスです。距離が同じなら、文中のどこにいても同じバイアスが加わります。

### Shaw et al. の方法

初期の相対位置表現では、距離ごとに学習可能なベクトルを用意し、Keyに足す方法が提案されました。

$$
s_{ij} = \frac{\mathbf{q}_i \cdot (\mathbf{k}_j + \mathbf{a}_{i-j})}{\sqrt{d_k}}
$$

- $\mathbf{a}_{i-j}$: 距離 $i-j$ に対応する学習可能なベクトル
- 距離が大きすぎる場合は、最大距離でクリップする

距離ごとにパラメータを持つため、表現力は高いですが、距離の最大値を決める必要があります。

### T5型の相対位置バイアス

T5では、距離をそのまま使うのではなく、いくつかの**バケット**に量子化して、スカラーのバイアスを学習します。

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} + b_{\mathrm{bucket}(i-j)}
$$

- 近距離は細かく、遠距離は粗くバケット分けする
- バケットごとにヘッド別のバイアスを学習する
- 距離の上限を決めつつ、広い範囲をカバーできる

T5のバケット関数は、距離が小さいうちは1つずつ、大きくなると対数的に粗くなります。

## 3. なぜ相対位置が嬉しいのか

### 位置のずれに強い

相対位置バイアスは距離だけで決まるため、文全体が後ろにずれてもバイアスは変わりません。

例えば、位置0〜4の相対バイアス行列と、位置3〜7の相対バイアス行列は、同じ距離のパターンを持ちます。

### 学習時の長さを超えやすい

絶対位置IDを使わないため、学習時より長い系列でも「距離」という連続量で扱えます。ただし、バケットの最大距離を超えると粗くなるため、完全に自由に外挿できるわけではありません。

### パラメータを共有できる

距離ごとのバイアスは、系列の長さに依存しません。そのため、長さが変わっても同じパラメータを使えます。

## 4. PythonでT5型バイアスを実装する

まず、距離をバケットに変換する関数を実装します。

```python
import math
import torch
import torch.nn as nn

def relative_position_bucket(
    relative_position,
    num_buckets=32,
    max_distance=128,
    bidirectional=True,
):
    """
    relative_position: (..., ) の整数テンソル（i - j）
    戻り値: 同じ形状のバケットID
    """
    relative_buckets = 0

    if bidirectional:
        num_buckets //= 2
        relative_buckets += (relative_position > 0).long() * num_buckets
        relative_position = relative_position.abs()
    else:
        relative_position = -torch.min(
            relative_position, torch.zeros_like(relative_position)
        )

    max_exact = num_buckets // 2
    is_small = relative_position < max_exact

    # logスケールのバケット（0除算を避けるためclamp）
    relative_position_f = relative_position.float().clamp(min=1.0)
    relative_position_if_large = max_exact + (
        torch.log(relative_position_f / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).long()
    relative_position_if_large = torch.clamp(
        relative_position_if_large,
        max=num_buckets - 1,
    )

    relative_buckets += torch.where(
        is_small,
        relative_position,
        relative_position_if_large,
    )
    return relative_buckets
```

次に、系列長からバイアス行列を作ります。

```python
def relative_bias_matrix(seq_len, num_buckets=32, max_distance=128):
    pos = torch.arange(seq_len)
    relative_position = pos[:, None] - pos[None, :]  # (seq_len, seq_len)
    return relative_position_bucket(
        relative_position,
        num_buckets=num_buckets,
        max_distance=max_distance,
    )

buckets = relative_bias_matrix(6, num_buckets=8, max_distance=16)
print(buckets)
```

最後に、バケットIDを埋め込み表でバイアスに変換し、Attentionスコアに足します。

```python
seq_len = 6
num_heads = 4
num_buckets = 8

bias_table = nn.Embedding(num_buckets, num_heads)
buckets = relative_bias_matrix(seq_len, num_buckets=num_buckets)

# (seq_len, seq_len, num_heads) -> (num_heads, seq_len, seq_len)
bias = bias_table(buckets).permute(2, 0, 1)
print("bias shape:", bias.shape)

# ダミーのQ, K
q = torch.randn(seq_len, 16)
k = torch.randn(seq_len, 16)
scores = q @ k.T / 16 ** 0.5
scores = scores.unsqueeze(0) + bias  # ヘッド方向にブロードキャスト
print("scores shape:", scores.shape)
```

## 5. 位置のずれに対する頑健性を確認する

相対位置バイアスが、文全体のずれに影響されないことを確認します。

```python
buckets = relative_bias_matrix(10, num_buckets=8, max_distance=16)

# 位置0〜4の部分行列
part1 = buckets[0:5, 0:5]

# 位置3〜7の部分行列
part2 = buckets[3:8, 3:8]

print("位置0〜4:")
print(part1)
print("位置3〜7:")
print(part2)
print("一致する？:", torch.equal(part1, part2))
```

どちらも距離のパターンが同じなので、`True` になります。絶対位置埋め込みでは、位置0〜4と位置3〜7は異なるベクトルになるため、この性質はありません。

## 6. 長所と限界

### 長所

- 距離の情報を直接扱える
- 文全体の位置ずれに頑健
- 学習時の長さを超えても、距離として扱える
- 長さに依存せずパラメータを共有できる

### 限界

- バケット設計や最大距離の設定が必要
- 実装が絶対位置より複雑
- 距離の上限を超えると表現が粗くなる
- モデルごとに流儀が異なり、互換性がない

## 7. 演習

1. `num_buckets` を4, 8, 16に変えて、バケットの割り当てがどう変わるか確認しましょう。
2. `max_distance` を変えて、遠距離のバケットがどう粗くなるか観察しましょう。
3. `bidirectional=False` にして、因果マスク用の片方向バケットを実装してみましょう。
4. 相対位置バイアスを可視化し、対角線からの距離で値が変化することを確かめましょう。

## 8. まとめ

- 相対位置は「何番目か」ではなく「どれくらい離れているか」を扱う
- Attentionスコアに距離に応じたバイアスを足す
- Shaw et al. は距離ごとのベクトル、T5はバケット化したスカラーを使う
- 相対位置は文全体の位置ずれに頑健
- バケット設計と最大距離の設定が実装上のポイント

次章では、距離に比例したシンプルなペナルティで長文脈に強い **ALiBi** を見ていきます。

> 本章のコードは `code/ch05_relative_bias.py` にまとめています。
