---
title: "第9章 長いコンテキストへの拡張"
---

## この章で学ぶこと

- RoPEが学習長を超えると壊れる理由を説明できる
- Position Interpolation / NTK-aware / YaRN の違いを理解する
- Pythonで各手法の周波数と位相を比較できる
- 長文脈モデルを選ぶときの注意点を知る

前章でRoPEを実装しました。しかし、学習時が4096トークンだったモデルに、いきなり16384トークンを入力すると、性能が大きく劣化することがあります。この章では、RoPEを長い系列に拡張する代表的な手法を学びます。

## 1. なぜ長文脈で壊れるのか

RoPEは、位置 $m$ に対して角度 $m\theta_i$ だけ回転させます。位置が大きくなると、角度も大きくなります。

学習時に見たことのない大きな角度になると、次の問題が起きます。

- 周波数の高い次元は、何周も回転して位相がぐちゃぐちゃになる
- 学習時と異なる内積の分布になり、Attentionが不安定になる
- 遠距離のトークンに対するスコアが、意図した距離減衰から外れる

特に、学習長を超えた位置では「未知の角度領域」に入るため、モデルは正しい相対位置を表現できなくなります。

## 2. Position Interpolation（PI）

最もシンプルな方法は、**位置を圧縮する**ことです。目標長 $L_{target}$、学習長 $L_{train}$ に対して、位置 $m$ を次のようにスケールします。

$$
m' = m \times \frac{L_{train}}{L_{target}}
$$

これにより、$L_{target}$ までの位置が、学習時の $L_{train}$ 以内に収まります。

例えば $L_{train}=4096$、$L_{target}=16384$ なら、位置16383は約4095.75に対応します。すべての位置が学習済みの範囲に収まるため、未知の角度領域を避けられます。

### PIの長所と短所

- 長所: 実装が簡単。追加学習なしでもある程度動く
- 短所: 位置の分解能が下がる。近距離の細かい違いが潰れやすい
- 短所: 高い周波数の情報が失われることがある

## 3. NTK-aware Scaling

PIはすべての周波数を同じように圧縮します。これに対して、**NTK-aware** は「周波数ごとに圧縮の度合いを変える」手法です。

基本アイデアは、RoPEの基準周波数 `base` を大きくすることです。

$$
base' = base \times s^{\frac{d}{d-2}}, \quad s = \frac{L_{target}}{L_{train}}
$$

ここで $d$ はヘッド次元、$s$ は拡張倍率です。

`base` を大きくすると、周波数 $\theta_i = base^{-2i/d}$ は全体的に小さくなります。特に高次元（低周波数）の成分が大きく圧縮され、低次元（高周波数）は比較的そのまま残ります。

- 高周波数（近距離）: あまり変えない
- 低周波数（遠距離）: 大きく圧縮する

これにより、近距離の分解能を保ちながら、遠距離の位相の巻き戻りを抑えます。

### NTK-awareの長所と短所

- 長所: PIより近距離の情報を保ちやすい
- 長所: 追加学習なしでも動くことがある
- 短所: 拡張倍率によっては性能が不安定
- 短所: 最適な `base` はモデルやタスクに依存する

## 4. YaRN

YaRNは、NTK-awareをさらに発展させた手法です。大きく分けて2つの工夫があります。

### NTK-by-parts

次元ごとに波長を見て、スケーリングの仕方を変えます。

- 波長が短い次元（高周波数）: 補間しない
- 波長が長い次元（低周波数）: 補間する
- 中間の次元: なめらかに補間する

すべてを一律に圧縮するのではなく、次元の性質に応じて扱いを変えることで、近距離と遠距離の両方をバランスよく保ちます。

### Attention temperature

長い系列では、Attentionの分布が平坦になりすぎたり、逆に尖りすぎたりします。YaRNでは、Attentionのロジットに温度パラメータを掛けて、分布を調整します。

### Hugging Faceでの設定例

Transformersでは、`rope_scaling` で設定できます。

```python
rope_scaling = {
    "type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 4096,
}
```

実際の設定名や対応状況は、モデルとライブラリのバージョンによって異なります。

## 5. Pythonで周波数と位相を比較する

まず、元のRoPE、PI、NTK-awareの周波数を作ります。

```python
import math
import torch

def inv_freq(dim, base=10000.0):
    i = torch.arange(0, dim, 2, dtype=torch.float)
    return 1.0 / (base ** (i / dim))

dim = 64
train_len, target_len = 4096, 16384
s = target_len / train_len

inv_orig = inv_freq(dim, base=10000.0)
inv_pi = inv_orig / s

base_ntk = 10000.0 * s ** (dim / (dim - 2))
inv_ntk = inv_freq(dim, base=base_ntk)

print("拡張倍率:", s)
print("NTK base:", base_ntk)
print("元の周波数（最初と最後）:", inv_orig[0].item(), inv_orig[-1].item())
print("PIの周波数（最初と最後）:", inv_pi[0].item(), inv_pi[-1].item())
print("NTKの周波数（最初と最後）:", inv_ntk[0].item(), inv_ntk[-1].item())
```

次に、目標長の最後の位置で、位相が何周するかを比べます。

```python
def turns_at(pos, inv):
    phase = pos * inv
    return phase / (2 * math.pi)

pos = target_len - 1
for name, inv in [("original", inv_orig), ("PI", inv_pi), ("NTK", inv_ntk)]:
    turns = turns_at(pos, inv)
    print(f"{name}: dim0={turns[0]:.1f}周, dim16={turns[16]:.1f}周, dim31={turns[31]:.1f}周")
```

PIではすべての次元の周回数が $1/s$ に減り、NTKでは次元によって減り方が異なることを確認できます。

### cos/sinテーブルを作る

```python
def rope_cache(seq_len, dim, base=10000.0, pos_scale=1.0):
    inv = inv_freq(dim, base) / pos_scale
    pos = torch.arange(seq_len, dtype=torch.float)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

cos, sin = rope_cache(target_len, dim, base=base_ntk)
print("cos shape:", cos.shape)
```

PIなら `pos_scale=s`、NTKなら `base=base_ntk` を渡します。

## 6. どの手法を選ぶか

| 手法 | 追加学習 | 近距離の分解能 | 実装の簡単さ | 用途 |
| --- | --- | --- | --- | --- |
| PI | 不要でも可 | 低くなりやすい | とても簡単 | まず試す |
| NTK-aware | 不要でも可 | 比較的保たれる | 簡単 | 推論時の拡張 |
| YaRN | 推奨 | 高い | やや複雑 | 本格的な長文脈 |
| 再学習 | 必要 | 高い | 大規模 | 最高品質 |

実運用では、次の順番で試すとよいでしょう。

1. まずPIやNTK-awareで推論だけ試す
2. 品質が足りなければ、長文脈データで追加学習する
3. 本格的に長文脈を扱うならYaRNなどを検討する

## 7. 評価のポイント

長文脈拡張では、次の指標を確認します。

- 長い系列での言語モデリング損失（perplexity）
- 長文脈ベンチマーク（Needle-in-a-Haystackなど）
- 位置をずらしたときの一貫性
- 短い系列での性能が劣化していないか

「長い系列で動く」だけでなく、「短い系列の性能を壊していないか」も重要です。

## 8. 長所と限界

### 長所

- 学習済みモデルを、追加学習なしである程度長文脈化できる
- PIは実装が特に簡単
- NTK-awareは近距離の分解能を保ちやすい
- YaRNは品質と拡張性のバランスがよい

### 限界

- どの手法も、学習分布から大きく外れると性能が落ちる
- 最適な設定はモデル・タスク依存
- 追加学習なしの拡張には限界がある
- 長文脈化にはメモリと計算コストがかかる

## 9. 演習

1. `target_len` を8192, 32768に変えて、PIとNTKの周波数の変化を比較しましょう。
2. `dim` を32, 128に変えて、NTKの `base` がどう変わるか確認しましょう。
3. PIとNTKで、位置16383の位相がそれぞれ何周するか計算しましょう。
4. YaRNの「NTK-by-parts」が、なぜ近距離の分解能を保ちやすいのか考えてみましょう。

## 10. まとめ

- RoPEは学習長を超えると、未知の角度領域に入り性能が劣化する
- PIは位置を圧縮して学習範囲に収める
- NTK-awareは `base` を変えて、周波数ごとに圧縮の度合いを変える
- YaRNはNTK-by-partsと温度調整で、長文脈の品質を高める
- 実運用では、推論時の拡張と追加学習を組み合わせる
- 長文脈化では、短い系列の性能劣化にも注意する

次章では、ここまでの知識を使って、mini BERTで位置エンコーダの効果を検証します。

> 本章のコードは `code/ch09_rope_long_context.py` にまとめています。
