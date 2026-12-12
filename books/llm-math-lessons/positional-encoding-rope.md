---
title: "位置エンコーディングとRoPE ― 回転で位置を表す"
---

## なぜ位置情報が必要か

Attention はトークン同士の関係を計算しますが、そのままだと **順序** が分かりません。

- 「犬が人を噛んだ」
- 「人が犬を噛んだ」

単語の集合が同じでも意味は逆です。  
そこで、トークンに位置情報を与える仕組みが必要になります。

## 位置エンコーディングの考え方

位置エンコーディングにはいくつかの方式があります。

| 方式 | アイデア | 特徴 |
| --- | --- | --- |
| 学習可能な位置埋め込み | 位置ごとのベクトルを学習 | シンプルだが長さ汎化が弱い場合がある |
| Sinusoidal（正弦波） | sin/cos で位置を符号化 | 固定式で外挿しやすい |
| RoPE | ベクトルを回転させる | 相対位置を扱いやすく現代LLMで主流 |

本章では、現代の LLM で広く使われる RoPE を中心に説明します。

## Sinusoidal の直感

Sinusoidal 位置エンコーディングは、位置 $pos$ と次元 $i$ に対して次のように定義されます。

$$
PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$
$$
PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

異なる周波数の波を組み合わせることで、各位置に固有のパターンを与えます。  
低次元は速く変化し、高次元はゆっくり変化するため、複数スケールの位置情報を持てます。

## RoPE の基本アイデア

RoPE（Rotary Positional Embedding）は、位置を「加算」するのではなく、Query/Key ベクトルを **回転** させます。

2次元ベクトルを角度 $\theta$ だけ回転させる行列は次の通りです。

$$
R(\theta)=
\begin{bmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{bmatrix}
$$

位置 $m$ のトークンには $m\theta$ を使って回転させます。

$$
\mathbf{q}_m = R(m\theta)\mathbf{q},\quad \mathbf{k}_n = R(n\theta)\mathbf{k}
$$

## なぜ回転が効くのか

Attention のスコアは内積でした。RoPE を入れた内積を見ると、

$$
\mathbf{q}_m^\top \mathbf{k}_n
=
\left(R(m\theta)\mathbf{q}\right)^\top \left(R(n\theta)\mathbf{k}\right)
$$

回転行列の性質（直交行列）を使うと、これは

$$
\mathbf{q}^\top R((n-m)\theta)\mathbf{k}
$$

のように、**相対位置 $n-m$** に依存する形になります。

これが RoPE の強みです。

- 絶対位置 $m, n$ だけでなく
- 「どれだけ離れているか」という相対関係が自然にスコアへ入る

## 多次元への拡張

実際のベクトルは高次元なので、2次元ずつのペアに分けて回転します。

$$
(x_1, x_2), (x_3, x_4), \ldots, (x_{d-1}, x_d)
$$

各ペアに異なる周波数 $\theta_i$ を割り当てます。

$$
\theta_i = 10000^{-2i/d}
$$

これにより、

- 一部の次元は短距離の位置変化に敏感
- 一部の次元は長距離の位置変化を表現

という多スケール表現が得られます。

## 実装での計算イメージ

行列積を毎回そのまま計算する代わりに、実装では要素ごとの積で効率化します。

$$
\begin{bmatrix}
x_1\cos\theta - x_2\sin\theta\\
x_2\cos\theta + x_1\sin\theta
\end{bmatrix}
=
\begin{bmatrix}
x_1\\
x_2
\end{bmatrix}\otimes
\begin{bmatrix}
\cos\theta\\
\cos\theta
\end{bmatrix}
+
\begin{bmatrix}
-x_2\\
x_1
\end{bmatrix}\otimes
\begin{bmatrix}
\sin\theta\\
\sin\theta
\end{bmatrix}
$$

```python
import torch

def apply_rope(x, cos, sin):
    # x: (..., seq_len, dim), dimは偶数
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * cos + rotated * sin
```

実際のライブラリ実装は shape 管理やキャッシュ最適化が入りますが、数学の核はこの回転です。

## RoPE スケーリング（長文対応）

RoPE は学習時の長さを大きく超えると性能が落ちることがあります。  
そのため、位置の扱い方を補正する RoPE スケーリングが使われます。

| 手法 | 概要 |
| --- | --- |
| Position Interpolation | 位置インデックスを縮めて既存範囲に収める |
| NTK-aware scaling | 周波数のスケールを調整して長距離性能を改善 |
| YaRN | 複数の補正を組み合わせて長文安定性を高める |

長コンテキスト LLM では、この種の工夫が重要になります。

## まとめ

- Transformer は順序を知るために位置エンコーディングが必要
- RoPE は Query/Key を回転させ、相対位置を内積に組み込む
- 2次元回転の積み重ねとして高次元ベクトルに適用される
- 長文対応では RoPE スケーリングが使われる

次章では、学習を安定させる正規化（特に LayerNorm）の数学を扱います。
