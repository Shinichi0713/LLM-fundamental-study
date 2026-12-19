---
title: "第7章 RoPEの数学 ── 回転で位置を表す"
---

## この章で学ぶこと

- RoPE（Rotary Position Embedding）のアイデアを説明できる
- 2次元の回転行列から高次元への拡張を理解する
- 内積に相対位置だけが残る理由を数式で追える
- Pythonで回転と内積の性質を確認できる

ここからは、現代のLLMで最も広く使われている **RoPE（Rotary Position Embedding）** を扱います。LLaMAやQwenなど、多くのモデルが採用しています。

RoPEのアイデアはとてもシンプルです。

> トークンの位置に応じて、QueryとKeyのベクトルを「回転」させる。

回転させるだけなのに、内積を取ると相対位置が自然に現れる。これがRoPEの面白さです。

## 1. 2次元の回転

まずは2次元で考えます。ベクトル $\mathbf{x} = (x_1, x_2)$ を角度 $\phi$ だけ回転させる行列は、次の通りです。

$$
R(\phi) =
\begin{bmatrix}
\cos\phi & -\sin\phi \\
\sin\phi & \cos\phi
\end{bmatrix}
$$

回転後のベクトルは $R(\phi)\mathbf{x}$ です。

$$
\begin{bmatrix}
x_1' \\ x_2'
\end{bmatrix}
=
\begin{bmatrix}
\cos\phi & -\sin\phi \\
\sin\phi & \cos\phi
\end{bmatrix}
\begin{bmatrix}
x_1 \\ x_2
\end{bmatrix}
$$

回転行列の性質として、ベクトルの長さ（ノルム）は変わりません。

$$
\|R(\phi)\mathbf{x}\| = \|\mathbf{x}\|
$$

### 複素数で表すと

2次元ベクトル $(x_1, x_2)$ を複素数 $x = x_1 + i x_2$ とみなすと、角度 $\phi$ の回転は $e^{i\phi}$ を掛ける操作になります。

$$
x' = e^{i\phi} x
$$

オイラーの公式 $e^{i\phi} = \cos\phi + i\sin\phi$ を使うと、先ほどの行列と同じ計算になります。複素数表示は、RoPEの性質を考えるときに便利です。

## 2. 位置に応じて回転させる

位置 $m$ のトークンのQueryを $\mathbf{q}$、位置 $n$ のトークンのKeyを $\mathbf{k}$ とします。RoPEでは、位置に応じた角度で回転させます。

$$
\mathbf{q}_m = R(m\theta)\mathbf{q}
$$

$$
\mathbf{k}_n = R(n\theta)\mathbf{k}
$$

- 位置 $m$ のトークンは $m\theta$ だけ回転
- 位置 $n$ のトークンは $n\theta$ だけ回転
- $\theta$ は周波数（角度の進み方）

位置が大きいほど、より大きく回転します。

## 3. 内積に相対位置が現れる

回転したQueryとKeyの内積を計算します。

$$
\mathbf{q}_m \cdot \mathbf{k}_n
= (R(m\theta)\mathbf{q})^\top (R(n\theta)\mathbf{k})
$$

回転行列の転置は逆回転なので、$R(m\theta)^\top = R(-m\theta)$ です。したがって、

$$
\mathbf{q}_m \cdot \mathbf{k}_n
= \mathbf{q}^\top R(-m\theta) R(n\theta) \mathbf{k}
= \mathbf{q}^\top R((n-m)\theta) \mathbf{k}
$$

最終的な値は、**位置の差 $n-m$ だけで決まります**。これがRoPEの核心です。

- 絶対位置 $m, n$ で回転している
- しかし内積を取ると、相対位置 $n-m$ だけが残る

### 複素数で確認する

複素数表示では、$\mathbf{q}_m = \mathbf{q} e^{im\theta}$、$\mathbf{k}_n = \mathbf{k} e^{in\theta}$ です。内積に対応する実部は、

$$
\mathrm{Re}\left(\mathbf{q}_m \overline{\mathbf{k}_n}\right)
= \mathrm{Re}\left(\mathbf{q} \overline{\mathbf{k}} e^{i(m-n)\theta}\right)
$$

となり、こちらも $m-n$ だけに依存します。

## 4. 高次元への拡張

実際のQueryとKeyは $d$ 次元です。RoPEでは、ベクトルを**2次元ずつのペア**に分け、ペアごとに異なる周波数で回転させます。

$i$ 番目のペア（$i = 0, 1, \dots, d/2-1$）の周波数を次で定義します。

$$
\theta_i = 10000^{-2i/d}
$$

位置 $m$ のベクトル $\mathbf{x}$ に対するRoPEは、各ペアに回転を適用したものです。

$$
\mathrm{RoPE}(\mathbf{x}, m) = R_{\Theta, m}\mathbf{x}
$$

$R_{\Theta, m}$ は、各ペアの2次元回転行列を対角に並べたブロック対角行列です。

### 内積はどうなるか

2つのベクトルの内積は、ペアごとの内積の和になります。

$$
\mathbf{q}_m \cdot \mathbf{k}_n
= \sum_{i=0}^{d/2-1}
\mathbf{q}^{(i)\top} R((n-m)\theta_i) \mathbf{k}^{(i)}
$$

各ペアの回転角の差が $n-m$ で共通なので、全体の内積も **$n-m$ だけで決まります**。

これが、RoPEが「絶対位置を付与しているのに、Attentionでは相対位置として振る舞う」と言われる理由です。

## 5. 周波数の設計

周波数 $\theta_i = 10000^{-2i/d}$ は、次元が進むにつれて小さくなります。

- 低次元（$i$ が小さい）: 周波数が大きい → 速く回転する
- 高次元（$i$ が大きい）: 周波数が小さい → ゆっくり回転する

波長 $\lambda_i = 2\pi / \theta_i$ で考えると、低次元は短い波長、高次元は長い波長になります。これにより、近距離の細かい違いと、遠距離の大まかな位置を同時に表現できます。

Sinusoidalと似ていますが、決定的な違いがあります。

| 項目 | Sinusoidal | RoPE |
| --- | --- | --- |
| 位置の入れ方 | 入力に足す | Q/Kを回転 |
| 相対性 | 生のPEでは成立、射影後は保証なし | 内積で常に成立 |
| パラメータ | なし | なし |
| ノルム | 変化しうる | 保存される |

RoPEはQ/Kの射影**後**に回転を適用するため、内積の相対性が保たれます。

## 6. なぜQとKだけなのか

RoPEは通常、QueryとKeyにだけ適用し、Valueには適用しません。

- QueryとKey: 「どのトークンに注目するか」を決める
- Value: 「実際に渡す内容」を表す

位置は「注目の仕方」に影響を与えるべきですが、Valueの中身まで回転させる必要はありません。スコアの段階で相対位置が反映されていれば、Valueはそのまま使えます。

## 7. Pythonで試す

### 2次元の回転

```python
import math
import torch

def rotate_2d(x, angle):
    angle = torch.as_tensor(angle, dtype=x.dtype, device=x.device)
    cos, sin = torch.cos(angle), torch.sin(angle)
    x1, x2 = x[..., 0], x[..., 1]
    return torch.stack(
        [x1 * cos - x2 * sin, x1 * sin + x2 * cos],
        dim=-1,
    )

q = torch.tensor([1.0, 0.0])
k = torch.tensor([0.0, 1.0])
theta = 0.1

for m, n in [(0, 1), (3, 4), (10, 11)]:
    qm = rotate_2d(q, m * theta)
    kn = rotate_2d(k, n * theta)
    print(f"m={m}, n={n}: 内積 = {torch.dot(qm, kn).item():.6f}")
```

どの組でも $n-m=1$ なので、内積が同じ値になるはずです。

### ノルムが保存されること

```python
x = torch.tensor([3.0, 4.0])
x_rot = rotate_2d(x, 1.234)

print("元のノルム:", x.norm().item())
print("回転後のノルム:", x_rot.norm().item())
```

### 高次元のペア回転

```python
def rope_pairs(x, pos, base=10000.0):
    d = x.shape[-1]
    i = torch.arange(0, d, 2, dtype=torch.float)
    theta = base ** (-i / d)
    angles = pos * theta

    x_pair = x.view(*x.shape[:-1], d // 2, 2)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x1, x2 = x_pair[..., 0], x_pair[..., 1]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.view(*x.shape[:-1], d)

q = torch.randn(64)
k = torch.randn(64)

def rope_dot(m, n):
    qm = rope_pairs(q, m)
    kn = rope_pairs(k, n)
    return torch.dot(qm, kn).item()

print("差が2の組:")
print(rope_dot(0, 2), rope_dot(5, 7), rope_dot(20, 22))
```

同じ位置差であれば、内積がほぼ同じ値になることを確認できます。

## 8. 長所と限界

### 長所

- 内積に相対位置が自然に現れる
- 学習パラメータが不要
- ノルムを保存するので数値的に安定
- 実装が比較的シンプル
- 長文脈拡張の土台になる

### 限界

- 学習時より長い系列への外挿は自動では保証されない
- 周波数 $10000$ の設計が性能に影響する
- 長文脈では追加のスケーリング（PI, NTK-aware, YaRN）が必要
- 2D画像などへの拡張は別の工夫が必要

## 9. 演習

1. 2次元で $m-n$ を固定し、$m, n$ を変えても内積が同じになることを確認しましょう。
2. 回転行列を掛けてもノルムが変わらないことを、ランダムなベクトルで確かめましょう。
3. $d=64$ のときの各ペアの波長を計算し、最短と最長を比べましょう。
4. RoPEをValueに適用すると、何が問題になるか考えてみましょう。

## 10. まとめ

- RoPEは位置に応じてQ/Kを回転させる
- 2次元の回転行列をペアごとに適用する
- 内積を取ると、位置の差 $n-m$ だけが残る
- 周波数を次元ごとに変え、近距離と遠距離を表現する
- Q/Kにだけ適用し、Valueには適用しない
- 長文脈への外挿には追加の工夫が必要

次章では、このRoPEを実際にPyTorchで実装し、Attentionに組み込みます。

> 本章のコードは `code/ch07_rope_theory.py` にまとめています。
