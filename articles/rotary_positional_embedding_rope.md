---
title: "RoPE（Rotary Positional Embedding）をやさしく理解する：仕組みと実装"
emoji: "🌀"
type: "tech" # tech: 技術記事 / idea: アイデア記事
topics: ["llm", "transformer", "rope", "positional-encoding", "pytorch"]
published: true
---

TransformerのAttentionは、単体ではトークンの「順番」を知りません。  
そのため、LLMには位置情報を与える仕組みが必要です。現在の多くのLLM（LLaMA系など）で採用されているのが **RoPE（Rotary Positional Embedding）** です。

この記事では、RoPEの仕組みとPyTorchでの最小実装を分かりやすく解説します。

## 1. なぜ位置情報が必要か

Attentionは各トークン同士の類似度で重みを決めますが、入力を並べ替えても計算自体は同じ形で成立します。つまり、**順序に不変（permutation-invariant）** です。

しかし自然言語では語順が意味を変えます。

- 「犬が人を噛んだ」
- 「人が犬を噛んだ」

これを区別するために、位置エンコーディングが必要になります。

代表的な方式は次の通りです。

| 方式 | 考え方 | 特徴 |
|---|---|---|
| 絶対位置埋め込み | 位置ごとのベクトルを足す | シンプル。学習時の長さに制約が出やすい |
| 相対位置バイアス | 距離に応じたバイアスをAttentionスコアに足す | 相対関係を扱いやすい |
| **RoPE** | Q/Kを位置に応じて回転させる | 相対位置が内積に自然に現れる。現代LLMで主流 |

## 2. RoPEの直感

RoPEのアイデアはシンプルです。

> トークンの位置 $m$ に応じて、Query/Keyベクトルを少しずつ「回転」させる。

2次元で考えると分かりやすいです。ベクトルを角度 $\theta$ だけ回転すると向きが変わります。  
位置1なら $\theta$、位置2なら $2\theta$、位置 $m$ なら $m\theta$ 回すイメージです。

このとき、位置 $m$ のQueryと位置 $n$ のKeyの内積を取ると、回転角の差 $m-n$（= 相対位置）が効いてきます。  
つまり、**絶対位置で回転しているのに、Attentionスコアには相対位置情報が入る** のがRoPEのポイントです。

## 3. 数式で見るRoPE

### 3.1 2次元の回転

2次元ベクトル $(x_1, x_2)$ を角度 $\phi$ だけ回転する行列は次の通りです。

$$
R(\phi)=
\begin{bmatrix}
\cos\phi & -\sin\phi \\
\sin\phi & \cos\phi
\end{bmatrix}
$$

位置 $m$ のトークンには $\phi = m\theta$ を使います。

$$
\begin{bmatrix}
x'_1 \\
x'_2
\end{bmatrix}
=
\begin{bmatrix}
\cos(m\theta) & -\sin(m\theta) \\
\sin(m\theta) & \cos(m\theta)
\end{bmatrix}
\begin{bmatrix}
x_1 \\
x_2
\end{bmatrix}
$$

### 3.2 高次元ベクトルへの拡張

実際のQuery/Keyは $d$ 次元（偶数）です。RoPEではベクトルを2次元ずつのペアに分け、各ペアを異なる角速度で回転させます。

$i$ 番目のペア（$i = 0, 1, ..., d/2 - 1$）に対する角速度を次で定義します。

$$
\theta_i = 10000^{-2i/d}
$$

- 次元ペアによって回転速度が異なる
- 低い次元（小さい $i$）ほど速く回り、高い次元ほどゆっくり回る
- これにより、短距離から長距離までの位置関係を表現しやすくなる

位置 $m$ のベクトル $x$ に対するRoPEは、各ペアに回転を適用したものです。

$$
\mathrm{RoPE}(x, m) = R_{\Theta,m}x
$$

（$R_{\Theta,m}$ は2次元回転ブロックを対角に並べた行列）

### 3.3 QとKにだけ適用する

RoPEは通常、Attentionスコア計算に関わる **QueryとKeyだけ** に適用します。Valueには適用しません。

$$
q'_m = \mathrm{RoPE}(q_m, m), \quad k'_n = \mathrm{RoPE}(k_n, n)
$$

$$
\mathrm{score}(m,n) = \frac{q'_m \cdot k'_n}{\sqrt{d}}
$$

### 3.4 なぜ相対位置が現れるのか

回転行列には $R(\alpha)^\top R(\beta) = R(\beta-\alpha)$ という性質があります。  
このため、2次元ペアで見ると次が成り立ちます。

$$
(R(m\theta_i)q)^\top (R(n\theta_i)k) = q^\top R((n-m)\theta_i)k
$$

スコアが **絶対位置 $m, n$ そのものではなく、差 $n-m$** に依存する形になります。  
これがRoPEが「相対位置を自然に表現できる」と言われる理由です。

## 4. 実装のポイント

実装では、回転行列をそのまま作るよりも、要素ごとの計算で書くのが一般的です。

2次元ペア $(x_1, x_2)$ に対して、

$$
x'_1 = x_1\cos(m\theta) - x_2\sin(m\theta)
$$
$$
x'_2 = x_1\sin(m\theta) + x_2\cos(m\theta)
$$

を全ペアに適用します。

また、実装上は `cos` / `sin` を事前計算（キャッシュ）しておき、系列長ぶんだけ使い回すのが効率的です。

## 5. PyTorchで最小実装する

以下は、RoPEの考え方が見える最小実装です（学習用の実用実装では、形状やdtype/castの扱いをモデルに合わせて調整します）。

```python
import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPEの次元は偶数である必要があります"
        self.dim = dim

        # theta_i = base^(-2i/dim), i = 0..dim/2-1
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        # 学習しない定数として保持（モデル保存対象にするなら register_buffer）
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_cache(self, seq_len: int, device, dtype):
        # positions: [0, 1, ..., seq_len-1]
        positions = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        # 外積で各位置・各周波数の角度を作る: (seq_len, dim/2)
        freqs = torch.outer(positions, self.inv_freq)

        # cos/sin をペア分に複製して (seq_len, dim) にする
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)
        return cos, sin

    def forward(self, seq_len: int, device, dtype):
        return self._build_cache(seq_len, device, dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    (x1, x2, x3, x4, ...) を (-x_{d/2+1}, ..., -x_d, x1, ..., x_{d/2}) に変換する。
    RoPEの回転式をベクトル演算で書くための補助関数。
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x:   (batch, num_heads, seq_len, head_dim)
    cos: (seq_len, head_dim)
    sin: (seq_len, head_dim)
    """
    # broadcast用に次元を揃える -> (1, 1, seq_len, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    # RoPEの回転:
    # [x1']   [cos -sin] [x1]
    # [x2'] = [sin  cos] [x2]
    # をペア全体に対して一括計算する形
    return (x * cos) + (rotate_half(x) * sin)
```

### 動作確認

```python
torch.manual_seed(0)

batch = 2
heads = 4
seq_len = 8
head_dim = 16  # 偶数

q = torch.randn(batch, heads, seq_len, head_dim)
k = torch.randn(batch, heads, seq_len, head_dim)

rope = RotaryEmbedding(dim=head_dim, base=10000.0)
cos, sin = rope(seq_len=seq_len, device=q.device, dtype=q.dtype)

q_rot = apply_rope(q, cos, sin)
k_rot = apply_rope(k, cos, sin)

print(q.shape)      # torch.Size([2, 4, 8, 16])
print(q_rot.shape)  # torch.Size([2, 4, 8, 16])

# RoPE適用後のAttentionスコア（形状確認）
scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) / (head_dim ** 0.5)
print(scores.shape) # torch.Size([2, 4, 8, 8])
```

この実装では、`cos`/`sin` を `(seq_len, head_dim)` で作り、`apply_rope` でQ/Kに回転を適用しています。  
実際のLLM実装では、KVキャッシュ使用時に「現在トークンの位置分だけ」回転を適用する点が追加されます。

## 6. 仕組みをもう一段だけ理解するコツ

### 6.1 なぜ複数の周波数を使うのか

1つの回転角だけだと表現が粗くなります。RoPEは複数の $\theta_i$ を使うことで、

- 速く回る成分: 近い位置の違いを捉えやすい
- 遅く回る成分: 遠い位置関係も表現しやすい

という多スケールな位置表現を持たせています。

### 6.2 Attention本体は変えない

RoPEはAttentionの式そのものを置き換えるのではなく、**Q/Kを作った後に位置依存の回転をかける** だけです。  
そのため既存のTransformer実装に組み込みやすく、効率的なAttention実装とも相性が良いのが利点です。

### 6.3 長文コンテキスト拡張との関係

RoPEは便利ですが、学習時より長い系列をそのまま扱うと性能が落ちることがあります。  
そのため実運用では次のような拡張が使われます。

- **Position Interpolation (PI)**: 位置インデックスを縮めて内挿する
- **NTK-aware scaling**: 回転のベース周波数を調整する
- **YaRN**: 周波数帯ごとに調整して長文対応を改善する

「RoPEそのもの」と「RoPEの長文拡張」は分けて理解すると整理しやすいです。

## 7. まとめ

RoPEは、Query/Keyを位置に応じて回転させることで、Attention内積に相対位置情報を持ち込む手法です。

- 位置 $m$ に応じてベクトルを回転する
- Q/Kの内積に相対位置 $(m-n)$ が現れる
- Attention本体を大きく変えずに組み込める
- 現代のLLMで広く使われる位置エンコーディング

Attentionの仕組みに続いてRoPEを理解すると、「LLMがトークンの内容だけでなく順序もどう扱っているか」がつながって見えてきます。

## 参考

- Jianlin Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Hugging Face Transformers 実装（LLaMA系モデルのRoPE実装）

## 関連記事（筆者ブログ）

RoPEや位置エンコーディングに関する関連メモです。

- [RoPEのメカニズムを論文から読んでみた](https://yoshishinnze.hatenablog.com/entry/2025/10/22/000000)
- [LLMの中で言葉の距離をはかる仕組み](https://yoshishinnze.hatenablog.com/entry/2025/11/13/000000)
- [位置エンコーディングについて種類を整理してみる](https://yoshishinnze.hatenablog.com/entry/2026/08/27/043000)
- [RoPEの特性について実験して性能評価する(1)](https://yoshishinnze.hatenablog.com/entry/2026/07/31/043000)
- [RoPEの特性について実験して性能評価する(2)](https://yoshishinnze.hatenablog.com/entry/2026/08/06/043000)
