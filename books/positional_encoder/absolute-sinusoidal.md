---
title: "第3章 Sinusoidal位置エンコーディング"
---

## この章で学ぶこと

- Sinusoidal位置エンコーディングの数式を1行ずつ読めるようになる
- なぜ sin と cos を使うのか、周波数の設計を理解する
- Pythonで位置行列を作り、性質を確認できるようになる

前章では、Attentionが順番を扱えないことを確認しました。この章から、具体的な位置エンコーディングの手法に入ります。最初に取り上げるのは、原論文 "Attention Is All You Need" で提案された **Sinusoidal位置エンコーディング** です。

## 1. Sinusoidalとは

Sinusoidal位置エンコーディングは、位置 $pos$ を**三角関数の組**で表す手法です。

- 学習するパラメータを持たない（固定）
- 位置ごとにユニークなベクトルを作る
- 埋め込みベクトルに足し算して使う

「学習しないのに、位置を表現できる」のが大きな特徴です。

## 2. 数式を1行ずつ読む

位置 $pos$、次元インデックス $i$、埋め込み次元 $d_{model}$ に対して、位置エンコーディング $PE$ は次のように定義されます。

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

記号の意味を整理します。

| 記号 | 意味 |
| --- | --- |
| $pos$ | トークンの位置（0, 1, 2, ...） |
| $i$ | 次元のペア番号（0, 1, 2, ...） |
| $d_{model}$ | 埋め込みの次元数 |
| $2i$ | 偶数番目の次元 |
| $2i+1$ | 奇数番目の次元 |

偶数次元に sin、奇数次元に cos を置き、同じ周波数のペアを作ります。

例えば $d_{model}=4$ のとき、次元は次のように構成されます。

| 次元 | 使う関数 | 周波数の分母 |
| --- | --- | --- |
| 0 | sin | $10000^{0/4}=1$ |
| 1 | cos | $10000^{0/4}=1$ |
| 2 | sin | $10000^{2/4}=100$ |
| 3 | cos | $10000^{2/4}=100$ |

## 3. なぜ sin と cos なのか

### 位置ごとにユニークなパターンを作れる

sin と cos は周期的な関数です。周波数を少しずつ変えることで、位置ごとに異なるパターンを作れます。

### 波長を幾何級数で並べる

周波数の分母 $10000^{2i/d}$ は、次元が進むにつれて指数的に大きくなります。つまり、**波長が指数的に長くなる**ように設計されています。

- 低次元: 短い波長で、近距離の変化に敏感
- 高次元: 長い波長で、遠距離の大まかな位置を表現

これは、2進数で数を表すときに、下の桁が細かく、上の桁が大きく変化するのに似ています。

### 値が -1 から 1 に収まる

sin と cos の出力は常に $-1$ から $1$ の範囲です。埋め込みに足しても、値が爆発しにくいという実用上の利点があります。

## 4. 加法定理と相対位置

Sinusoidalの重要な性質は、**位置 $pos+k$ の表現が、位置 $pos$ の表現の線形変換で表せる**ことです。三角関数の加法定理を使います。

$$
\sin(a+b) = \sin a \cos b + \cos a \sin b
$$

$$
\cos(a+b) = \cos a \cos b - \sin a \sin b
$$

ここで $a = pos \cdot \omega_i$、$b = k \cdot \omega_i$ とすると、位置 $pos+k$ の sin/cos は、位置 $pos$ の sin/cos の線形結合で書けます。

つまり、固定したオフセット $k$ に対して、行列 $M_k$ が存在して次が成り立ちます。

$$
PE_{pos+k} = M_k \, PE_{pos}
$$

この性質により、モデルは「絶対位置」を受け取りながら、「相対的な位置関係」も学習しやすくなります。

> **注意**: これは位置エンコーディング単体の性質です。実際のAttentionでは $W_Q, W_K$ を通すため、相対性がそのまま保たれるとは限りません。それでも、学習の助けになる設計上の工夫です。

### 内積はオフセットだけで決まる

Sinusoidalのペアは sin と cos で構成されているため、位置 $pos$ と $pos+k$ の内積を計算すると、次が得られます。

$$
PE_{pos} \cdot PE_{pos+k}
= \sum_i \cos(k \omega_i)
$$

これは $pos$ に依存せず、**オフセット $k$ だけで決まります**。実際にコードで確認してみましょう。

## 5. Pythonで実装する

```python
import math
import torch
import matplotlib.pyplot as plt

def sinusoidal_pe(max_len, d_model, base=10000.0):
    assert d_model % 2 == 0, "d_modelは偶数にしてください"
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
    i = torch.arange(0, d_model, 2, dtype=torch.float)           # (d_model/2,)
    div = torch.exp(-math.log(base) * i / d_model)               # (d_model/2,)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

pe = sinusoidal_pe(max_len=50, d_model=64)
print("shape:", pe.shape)
print("位置0:", pe[0][:8])
print("位置1:", pe[1][:8])
```

`pe` の形状は `(max_len, d_model)` です。各行が1つの位置に対応します。

### ヒートマップで可視化する

```python
plt.figure(figsize=(8, 4))
plt.imshow(pe[:30].tolist(), aspect="auto", cmap="viridis")
plt.xlabel("次元")
plt.ylabel("位置")
plt.colorbar(label="値")
plt.title("Sinusoidal位置エンコーディング")
plt.show()
```

低次元（左側）は細かく振動し、高次元（右側）はゆっくり変化していることがわかります。

## 6. 性質を確認する

### 内積がオフセットだけで決まること

```python
def dot_at_offset(pe, k, positions=(0, 5, 10, 20)):
    return [round(torch.dot(pe[p], pe[p + k]).item(), 6) for p in positions]

for k in [1, 3, 7]:
    print(f"k={k}:", dot_at_offset(pe, k))
```

同じ $k$ に対して、どの $pos$ でも同じ値になれば成功です。

### 線形変換で表せること

各ペアの回転行列をブロック対角に並べた行列 $M_k$ を作り、$PE_{pos+k} = M_k PE_{pos}$ を確認します。

```python
def offset_matrix(d_model, k, base=10000.0):
    i = torch.arange(0, d_model, 2, dtype=torch.float)
    omega = 1.0 / (base ** (i / d_model))
    angles = k * omega
    m = torch.zeros(d_model, d_model)
    for j, a in enumerate(angles):
        c, s = torch.cos(a), torch.sin(a)
        # [sin(a+b), cos(a+b)]^T = [[c, s], [-s, c]] [sin a, cos a]^T
        m[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = torch.tensor(
            [[c, s], [-s, c]]
        )
    return m

k = 3
M = offset_matrix(pe.size(1), k)
pos = 7
print("誤差:", (M @ pe[pos] - pe[pos + k]).abs().max().item())
```

誤差がほぼ0になれば、線形変換（回転）で位置を移動できることが確認できます。

## 7. 長所と限界

### 長所

- 学習パラメータが不要
- 実装が比較的シンプル
- 位置ごとにユニークな表現を作れる
- 相対位置を学習しやすい構造を持つ
- 値が有界で数値的に安定

### 限界

- 学習時より長い系列への外挿は保証されない
- 周波数が固定なので、タスクに合わせた調整が難しい
- 実際のAttentionでは $W_Q, W_K$ を通すため、相対性が崩れることがある
- 現代のLLMではRoPEに置き換わることが多い

## 8. 演習

1. `d_model` を 16, 64, 256 に変えて、ヒートマップの見え方を比べましょう。
2. `base` を 10000 から 100000 に変えると、内積の値がどう変わるか確認しましょう。
3. 位置 $pos$ と $pos+k$ のコサイン類似度を計算し、$k$ に対してどのように変化するか調べましょう。
4. なぜ高次元ほどゆっくり振動するのか、2進数のアナロジーで説明してみましょう。

## 9. まとめ

- Sinusoidalは sin と cos で位置を表す固定の手法
- 偶数次元に sin、奇数次元に cos を置く
- 周波数を幾何級数で並べ、近距離と遠距離の両方を表現する
- 加法定理により、位置 $pos+k$ は $pos$ の線形変換で表せる
- 生の位置ベクトル同士の内積は、オフセット $k$ だけで決まる
- 学習パラメータ不要だが、長さの外挿は保証されない

次章では、このSinusoidalと対比される **学習型絶対位置埋め込み** を見ていきます。

> 本章のコードは `code/ch03_sinusoidal.py` にまとめています。
