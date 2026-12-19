---
title: "第2章 Attentionはなぜ「順番」を知らないのか"
---

## この章で学ぶこと

- Attentionの計算を3ステップで説明できる
- 順列同変性（並べ替えると出力も並べ替えられる性質）を理解する
- 位置情報を入れないと、なぜ語順を区別できないのかを実験で確認する
- 位置情報の3つの入れ方（加算型・バイアス型・回転型）の違いを知る

前章では、単語がベクトルになり、位置ベクトルを足せることを学びました。
この章では、そもそも**なぜ位置情報を足す必要があるのか**を、Attentionの性質から考えます。

結論を先に言うと、Attentionはトークンを「順番のある列」ではなく「集合」として扱うからです。集合には「1番目」「2番目」という区別がありません。そのため、位置情報を明示的に与えない限り、モデルは語順を区別できません。

## 1. Attentionをやさしくおさらい

### Query / Key / Value の役割

Attentionには、**Query（クエリ）**、**Key（キー）**、**Value（バリュー）** という3つのベクトルが登場します。

| 名前 | 役割 | 図書館の比喩 |
| --- | --- | --- |
| Query | 「私は何を知りたいか」 | 検索したいキーワード |
| Key | 「私は何を持っているか」 | 本のタイトルやラベル |
| Value | 「実際に渡す内容」 | 本の中身 |

各トークンは、自分自身のQueryを投げかけ、他のトークンのKeyと照合します。相性が良ければ、そのトークンのValueを多く受け取ります。

### 計算は3ステップ

Attentionの計算は、次の3ステップに分けられます。

**ステップ1: スコアを計算する**

QueryとKeyの内積を取ります。内積が大きいほど「相性が良い」と判断します。

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}}
$$

- $i$: Query側のトークン
- $j$: Key側のトークン
- $d_k$: Keyの次元数
- $\sqrt{d_k}$ で割るのは、次元が大きいときにスコアが大きくなりすぎるのを防ぐため

**ステップ2: softmaxで重みに変換する**

スコアを0〜1の重みに変換し、合計が1になるようにします。

$$
\alpha_{ij} = \frac{\exp(s_{ij})}{\sum_{j'} \exp(s_{ij'})}
$$

**ステップ3: Valueを重み付きで足す**

重み $\alpha_{ij}$ を使って、Valueを足し合わせます。

$$
\mathbf{o}_i = \sum_j \alpha_{ij} \mathbf{v}_j
$$

行列でまとめて書くと、次のようになります。

$$
\mathrm{Attention}(Q, K, V)
= \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

### Pythonで1ステップずつ見る

まずは、Q・K・Vをすべて同じベクトルにした、最もシンプルなSelf-Attentionを実装します。

```python
import torch

torch.manual_seed(0)

def softmax(x):
    # 数値安定化のため、各行の最大値を引く
    x = x - x.max(dim=-1, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=-1, keepdim=True)

def attention(x, causal=False):
    # x: (seq_len, d_model)
    # 簡単のため Q = K = V = x とする
    d = x.size(-1)
    scores = x @ x.T / d ** 0.5

    if causal:
        # 未来のトークンを見ないようにマスクする
        mask = torch.triu(torch.ones(x.size(0), x.size(0)), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))

    weights = softmax(scores)
    out = weights @ x
    return out, weights

x = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],  # トークン0
        [0.0, 1.0, 0.0, 0.0],  # トークン1
        [0.0, 0.0, 1.0, 0.0],  # トークン2
    ]
)

out, weights = attention(x)
print("スコアと重み:")
print(weights)
print("出力:")
print(out)
```

`weights` の各行の合計が1になっていることを確認してください。これが「どのトークンをどれくらい見たか」を表す重みです。

## 2. 順列不変性 ── Attentionは「集合」を見る

### 並べ替えると出力も並べ替えられる

Attentionの計算には、トークンの「位置」を表す項がどこにもありません。使っているのは、Query・Key・Valueの内積と足し算だけです。

そのため、入力トークンを並べ替えると、出力も同じように並べ替えられます。これを**順列同変性（permutation equivariance）**と呼びます。

入力の並べ替えを表す行列を $P$ とすると、次が成り立ちます。

$$
\mathrm{Attention}(PX) = P\,\mathrm{Attention}(X)
$$

「入力の順番を変えたら、出力の順番も同じように変わる」という意味です。

### 「不変」と「同変」の違い

| 用語 | 意味 | Attention |
| --- | --- | --- |
| 順列不変（invariant） | 並べ替えても出力が全く変わらない | 集合としての出力は不変 |
| 順列同変（equivariant） | 並べ替えると出力も同じように並べ替わる | 列としての出力は同変 |

Attentionを「トークンの集合を処理する関数」と見ると順列不変、「トークンの列を処理する関数」と見ると順列同変です。どちらの言い方も本質は同じで、**位置の情報が入っていない**ことを表しています。

### 数式で確認する

入力 $X$ を並べ替えた $PX$ でAttentionを計算してみます。

$$
\mathrm{Attention}(PX)
= \mathrm{softmax}\left(\frac{(PX)(PX)^\top}{\sqrt{d_k}}\right)(PX)
$$

ここで $(PX)(PX)^\top = PXX^\top P^\top$ です。softmaxは行ごとの操作なので、行と列を同じように並べ替えても結果は対応します。最終的に $P$ が外側に残り、$P\,\mathrm{Attention}(X)$ になります。

つまり、計算のどこにも「何番目か」を表す項がありません。これが位置情報が必要な理由です。

## 3. Pythonで順列同変性を確かめる

実際にコードで確認しましょう。

```python
# 4トークン、8次元のランダムな入力
x = torch.randn(4, 8)

out, _ = attention(x)

# トークンを並べ替える
perm = torch.tensor([2, 0, 3, 1])
x_perm = x[perm]

out_perm, _ = attention(x_perm)

print("元の出力:")
print(out)
print("並べ替えた入力の出力:")
print(out_perm)
print("元の出力を同じ順に並べ替えたもの:")
print(out[perm])

print("一致する？:", torch.allclose(out_perm, out[perm], atol=1e-5))
```

`一致する？: True` と表示されれば、順列同変性が確認できました。

## 4. 位置がないと何が起きるか

### 語順が意味を変える例

日本語では助詞があるため語順の影響が比較的小さいですが、英語では語順が意味を大きく変えます。

```text
The dog bit the man.   （犬が人を噛んだ）
The man bit the dog.   （人が犬を噛んだ）
```

単語の集合は同じでも、順番が違うだけで意味が正反対になります。

### 「犬が人を噛んだ」と「人が犬を噛んだ」

3つのトークン「犬」「噛んだ」「人」を考えます。順番だけが違う2つの文をAttentionに入れてみましょう。

```python
dog = torch.tensor([1.0, 0.0, 0.0, 0.0])
bit = torch.tensor([0.0, 1.0, 0.0, 0.0])
man = torch.tensor([0.0, 0.0, 1.0, 0.0])

# 「犬が人を噛んだ」
s1 = torch.stack([dog, bit, man])

# 「人が犬を噛んだ」
s2 = torch.stack([man, bit, dog])

o1, w1 = attention(s1)
o2, w2 = attention(s2)

# s1では犬は0番目、s2では犬は2番目
print("犬の出力が一致する？:", torch.allclose(o1[0], o2[2], atol=1e-6))
print("噛んだの出力が一致する？:", torch.allclose(o1[1], o2[1], atol=1e-6))
print("人の出力が一致する？:", torch.allclose(o1[2], o2[0], atol=1e-6))
```

すべて `True` になります。つまり、**犬というトークンの表現は、それが先頭にあっても末尾にあっても同じ**です。Attentionは「犬・噛んだ・人」という集合を見ているだけで、誰が誰を噛んだかを区別できていません。

これは、モデルが文の意味を理解できないという意味ではありません。**位置情報を別途与えればよい**、というだけです。次の節でその方法を見ます。

### 因果マスクは順序を教えない

「未来を見ない」ための**因果マスク（causal mask）**を入れれば、順序が分かるのでは？と思うかもしれません。

因果マスクは、トークン $t$ が自分より後ろのトークンを見ないようにする制約です。しかし、これは「見える範囲」を決めるだけで、見えているトークン同士の**順序や距離**を教えるものではありません。

```python
# 最初の2トークンの順番だけを入れ替える
s3 = torch.stack([bit, dog, man])

o1c, _ = attention(s1, causal=True)
o3c, _ = attention(s3, causal=True)

print("因果マスクあり:")
print("最後のトークンの出力が一致する？:", torch.allclose(o1c[2], o3c[2], atol=1e-6))
```

最後のトークン（人）から見ると、見えているトークンの集合は「犬・噛んだ・人」で同じです。そのため、最初の2つの順番を入れ替えても、最後の出力は変わりません。

因果マスクは「過去だけを見る」という制約であって、「何番目か」「どれくらい離れているか」を伝える信号ではないのです。

## 5. 位置情報の3つの入れ方

では、どうやって位置情報を入れればよいのでしょうか。代表的な方法は3つに分類できます。

### 加算型（Additive）

入力の埋め込みに位置ベクトルを足します。

$$
\mathbf{x}_t = \mathbf{e}(w_t) + \mathbf{p}_t
$$

- 代表例: Sinusoidal、学習型絶対位置
- 長所: 実装がシンプル
- 短所: 位置ベクトルの設計が重要。長さの外挿が苦手

### バイアス型（Bias）

Attentionのスコアに、位置に応じたバイアスを足します。

$$
s_{ij} = \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} + b(i, j)
$$

- 代表例: 相対位置バイアス、ALiBi
- 長所: 距離の情報を直接扱える
- 短所: バイアスの設計・実装が必要

### 回転型（Rotary）

QueryとKeyを、位置に応じた角度だけ回転させます。

$$
\mathbf{q}_i' = R_i \mathbf{q}_i, \quad \mathbf{k}_j' = R_j \mathbf{k}_j
$$

- 代表例: RoPE
- 長所: 内積に相対位置が自然に現れる。ノルムを保てる
- 短所: 回転の実装と周波数設計が必要

### 3つの方法の比較

| 方式 | どこに入れるか | 代表例 | 向いている場面 |
| --- | --- | --- | --- |
| 加算型 | 入力ベクトル | Sinusoidal、学習型 | 短文脈、まず試す |
| バイアス型 | Attentionスコア | T5、ALiBi | 相対距離、長文脈 |
| 回転型 | Query / Key | RoPE | 現代のLLM全般 |

## 6. まとめ

- AttentionはQuery・Key・Valueの内積と重み付き和で計算される
- 計算に位置の項がないため、Attentionは順列同変である
- 入力の順番を変えると、出力も同じように並べ替えられる
- 位置情報を入れないと、「犬が人を噛んだ」と「人が犬を噛んだ」を区別できない
- 因果マスクは「見える範囲」を決めるだけで、順序や距離は教えない
- 位置情報の入れ方は、加算型・バイアス型・回転型の3つに分類できる

次章では、歴史的にもっとも有名な加算型の手法、**Sinusoidal位置エンコーディング**を数式とPythonで詳しく見ていきます。

## 7. 演習

1. `perm` を別の順列に変えて、順列同変性が成り立つことを確認しましょう。
2. Query・Key・Valueを別々の線形変換にしても、順列同変性が成り立つか確かめましょう。
3. 因果マスクありで、最初の2トークンを入れ替えても最後の出力が変わらないことを確認しましょう。
4. 因果マスクは「順序」を教えるのに十分か、自分の言葉で説明してみましょう。

> 本章のコードは `code/ch02_attention_permutation.py` にまとめています。
