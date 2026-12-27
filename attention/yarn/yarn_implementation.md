
今回は先日説明したPositional Encoderの手法 [YaRN](https://yoshishinnze.hatenablog.com/entry/2027/02/07/043000)について実装を行い、特徴について実験を行い理解を深めていこうと思います。


## 実装法

- 論文: *YaRN: Efficient Context Window Extension of Large Language Models* (Peng et al., ICLR 2024)
- arXiv: https://arxiv.org/abs/2309.00071
- 公式実装: https://github.com/jquesnelle/yarn

### 1. YaRN実装の全体像

YaRNは「新しいアテンション機構」ではなく、**RoPE（Rotary Position Embedding）の周波数の作り方**と、**attention score のスケーリング**を変更する手法です。  
そのため、既存のLlama系Transformerに組み込む場合の変更点は基本的に次の2つだけです。

1. **RoPEの `inv_freq`（各次元の回転周波数）を NTK-by-parts で計算する**
2. **attention score に温度スケーリング（mscale）を適用する**

モデル重みの形やTransformer本体の層構造は変えません（推論時のDynamic YaRNの場合）。  
長コンテキストへfine-tuningする場合も、学習対象は通常のモデル重みで、RoPE側の計算ルールをYaRNに差し替えます。


### 2. ベースとなるRoPEの実装

まず通常のRoPEを確認します。RoPEは head 次元 `dim` を2次元ずつのペアに分け、各ペアを位置 `m` に応じて回転させます。

各次元（ペア）`i` の周波数は以下です。

$$
\theta_i = \text{base}^{-2i/d}, \qquad i = 0, 1, \dots, d/2 - 1
$$

実装では `inv_freq = 1 / base^(2i/d)`（= $\theta_i$）を持ち、位置との外積で角度を作ります。

```python
import torch
import math

def compute_rope_inv_freq(dim: int, base: float = 10000.0) -> torch.Tensor:
    # shape: [dim/2]
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

def build_cos_sin(seq_len: int, inv_freq: torch.Tensor):
    t = torch.arange(seq_len, dtype=inv_freq.dtype)   # [seq_len]
    freqs = torch.outer(t, inv_freq)                   # [seq_len, dim/2]
    return torch.cos(freqs), torch.sin(freqs)
```

回転の適用は次の形が一般的です（`rotate_half` は `[x1, x2] -> [-x2, x1]`）。

```python
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # cos/sin: [seq_len, dim/2] -> [1, 1, seq_len, dim]
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(0).unsqueeze(0)
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

YaRNでは、この `inv_freq` の作り方を差し替えます。


### 3. NTK-by-parts の実装

#### 3.1 考え方

PI（Position Interpolation）は全次元を一律に `scale = L'/L` で縮めるため、高周波（細かい位置情報）が壊れます。  
YaRNは各次元の**波長**を見て、次元ごとに補間率を変えます。

- 波長: $\lambda_i = 2\pi / \theta_i$
- 元コンテキスト長 $L$ 内での回転数: $r_i = L / \lambda_i$

$r_i$ を使って3領域に分けます（論文推奨: $\alpha=1, \beta=32$）。

| 領域 | 条件 | 扱い | 意味 |
|---|---|---|---|
| 低周波（長波長） | $r_i < \alpha$ | $\theta_i' = \theta_i / s$ | PIと同じく補間 |
| 高周波（短波長） | $r_i > \beta$ | $\theta_i' = \theta_i$ | そのまま保持 |
| 中間 | それ以外 | 線形補間 | 滑らかにブレンド |

線形ランプ $\gamma$ を

$$
\gamma_i = \mathrm{clip}\left(\frac{r_i-\alpha}{\beta-\alpha}, 0, 1\right)
$$

とすると、まとめて次の式になります。

$$
\theta_i' = (1-\gamma_i)\frac{\theta_i}{s} + \gamma_i\theta_i
$$

#### 3.2 コード

```python
def compute_yarn_inv_freq(
    dim: int,
    base: float,
    scale: float,
    original_max_position_embeddings: int,
    beta_fast: float = 32.0,  # 論文の beta
    beta_slow: float = 1.0,   # 論文の alpha
) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if scale <= 1.0:
        return inv_freq

    # PI: 全次元を一律に縮めた場合
    inv_freq_pi = inv_freq / scale

    # 波長と回転数 r_i
    wavelengths = 2.0 * math.pi / inv_freq
    rotations = original_max_position_embeddings / wavelengths

    # 線形ランプ: 0 -> PI, 1 -> 元周波数を保持
    gamma = (rotations - beta_slow) / (beta_fast - beta_slow)
    gamma = torch.clamp(gamma, 0.0, 1.0)

    # NTK-by-parts
    return inv_freq_pi * (1.0 - gamma) + inv_freq * gamma
```

この関数がYaRNの実装の中核です。`beta_fast/beta_slow` はLlama系で一般に `32/1` が使われます（モデルやbaseにより調整されることがあります）。

### 4. Attention temperature scaling（mscale）の実装

コンテキスト拡張後は attention 分布が崩れやすくなるため、YaRNは温度スケーリングを入れます。  
論文の形は次です。

$$
\mathrm{softmax}\left(\frac{QK^\top \cdot t}{\sqrt{d_k}}\right)V
$$

実用近似としてよく使われるのが次の式です（$s>1$）。

$$
t \approx 0.1 \ln(s) + 1
$$

```python
def get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0
```

#### どこに掛けるか

実装上は次のどちらかで等価にできます（どちらか一方に統一すること）。

- **attention logits に掛ける**（分かりやすい）: `scores = (q @ k.T) * t / sqrt(d)`
- **cos/sin（= q,k の回転ベクトル）に `sqrt(t)` を掛ける**: 内積が $t$ 倍になる

本リポジトリの参照コード [`yarn_rope.py`](yarn_rope.py) では、挙動を追いやすくするため **logits 側に掛ける** 形にしています。

```python
attn_scores = (q_rot @ k_rot.transpose(-2, -1)) * rope.attention_scaling / math.sqrt(head_dim)
attn_probs = torch.softmax(attn_scores, dim=-1)
```

> 注意: Hugging Face Transformers の実装では `attention_scaling` を cos/sin に掛ける形を採用しているバージョンがあります。採用箇所が違っても、最終的に attention score へ同じ倍率が入るように整合していればOKです。

### 5. Dynamic YaRN の実装

Dynamic YaRN は、推論時の実際の系列長に合わせて `scale` を動的に決める方式です。

- `seq_len <= original_max_position_embeddings` なら `scale = 1`（通常RoPE）
- それを超えたら `scale = seq_len / original_max_position_embeddings`

これにより、短い入力では元のRoPEの挙動を保ちつつ、長い入力が来たときだけ拡張できます。

```python
if dynamic:
    scale = max(1.0, seq_len / original_max_position_embeddings)
    inv_freq = compute_yarn_inv_freq(dim, base, scale, original_max_position_embeddings, beta_fast, beta_slow)
    attention_scaling = get_mscale(scale)
```

`inv_freq` と `mscale` は `scale` に依存するため、**Dynamicではキャッシュ更新時に両方を再計算**します。

### 6. 完成版コード（参照実装）

このフォルダに実装を置いています。

- [`yarn_rope.py`](yarn_rope.py): YaRN RoPEモジュールの参照実装

主な構成:

- `get_mscale(scale, mscale)`: 温度スケーリング係数
- `_compute_yarn_inv_freq(...)`: NTK-by-parts による `inv_freq` 計算
- `YaRNRotaryEmbedding`: cos/sin キャッシュ、Static/Dynamic 切替
- `apply_rotary_pos_emb(q, k, cos, sin)`: q/k への回転適用

#### 最小使用例

```python
import math
import torch
from yarn_rope import YaRNRotaryEmbedding, apply_rotary_pos_emb

batch, heads, seq_len, head_dim = 1, 8, 32768, 128
rope = YaRNRotaryEmbedding(
    dim=head_dim,
    base=10000.0,
    scale=8.0,                         # 4096 -> 32768
    original_max_position_embeddings=4096,
    beta_fast=32.0,
    beta_slow=1.0,
    dynamic=False,                     # True にすると Dynamic YaRN
)

q = torch.randn(batch, heads, seq_len, head_dim)
k = torch.randn(batch, heads, seq_len, head_dim)

cos, sin = rope(q, seq_len=seq_len)
q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

# attention score に YaRN の scaling を適用
attn_scores = (q_rot @ k_rot.transpose(-2, -1)) * rope.attention_scaling / math.sqrt(head_dim)
```

### 7. Hugging Face Transformers での利用

実際のモデル利用では、Transformersの `rope_scaling` 設定でYaRNを指定できます（対応モデル・バージョンに依存）。

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    rope_scaling={
        "type": "yarn",          # 実装/バージョンにより "yarn" / "YaRN" 等の表記差あり
        "factor": 8.0,           # 拡張倍率 s
        "original_max_position_embeddings": 4096,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        # "attention_factor": 1.0,  # 任意
    },
)
```

設定キー名はTransformersのバージョンで差分があるため、利用中のバージョンのモデル設定（`config.rope_scaling`）に合わせて確認してください。

### 8. 実装時のチェックポイント

- **`dim` は偶数**（RoPEは2次元ペアで回転するため）。
- **`scale = target_len / original_len`** を正しく設定する。
- **`original_max_position_embeddings`** は学習時の元コンテキスト長を入れる。
- **Dynamic YaRNでは `inv_freq` と `mscale` を同時に更新**する。
- **mscaleの適用場所を二重にしない**（logitsとcos/sinの両方に掛けると過剰になる）。
- **`beta_fast/beta_slow`** はまず論文推奨値（32/1）から試す。
- 数値確認の簡易チェック:
  - `scale <= 1` のとき通常RoPEと一致する
  - 高周波次元（回転数が大きい次元）の `inv_freq` が元に近い
  - 低周波次元の `inv_freq` が `1/scale` に近い

### 9. まとめ

YaRNの実装は次の2点に集約されます。

1. `inv_freq` を **波長ベースのランプ関数（NTK-by-parts）** で作る
2. 拡張倍率 `s` に応じた **attention scaling（mscale）** を入れる

この2つをRoPE実装に差し込むだけで、Llama系モデルのコンテキスト拡張を再現できます。  
実装の詳細は [yarn_rope.py](https://github.com/Shinichi0713/LLM-fundamental-study/tree/main/attention/yarn/doc) を参照してください。

## 実験

YaRNの特徴である未学習であるコンテキスト長でも性能が落ちないという特性について実験で効果確認しようと思います。

### 実験条件

今回実験の条件について示します。
学習時のコンテキスト長は2048なので、この長さを越える文で性能を維持できるかについて確認していきます。
また実験はGoogle Colabを用います。

| 項目 | 内容 |
|---|---|
| **モデル** | TinyLlama-1.1B-Chat-v1.0（学習時コンテキスト長 L = 2048） |
| **追加学習** | なし。RoPE の差し替えのみで比較 |
| **比較手法（6種類）** | ① RoPE（無改造）、② PI、③ NTK-by-parts、④ YaRN（添付実装）、⑤ YaRN（論文式）、⑥ Dynamic YaRN |
| **静的倍率 s** | 4.0（2048 → 8192 相当） |
| **温度補正 m** | m = 0.1·ln(s) + 1 |


### 実験内容

#### 1. Perplexity（困惑度）評価


長文全体での言語モデリングの自然さを指標 `Perplexity` としようと思います。
長文のどの位置でも、次のトークンをどれだけ正確に予測できるかを数値化できます。これは、コンテキスト窓拡張の直接的な効果を測る最も自然な指標です。

- **データ**: Project Gutenberg の古典作品（5冊）
- **入力長**: L（2048）、2L（4096）、4L（8192）の 3 パターン
- **評価指標**:
  - `ppl_all`: 全文の perplexity
  - `ppl_beyond_L`: **学習長 L を超えた位置のみ**の perplexity（最重要）


#### 2. Passkey 検索（長文からの情報検索）

Passkey 検索（別名: Needle-in-a-Haystack / 針山の中の針）とは、長い文章中に埋め込まれた特定の情報（passkey）を、モデルが正確に取り出せるかどうかを測るテストです。

Perplexity だけでは測れない「長距離の情報参照能力」を直接評価できるため、補完的な指標として活用されます。

- **タスク**: 長い文章中に埋め込まれた 5 桁の番号（passkey）を正しく取り出す
- **方法**: 埋め込み位置（depth）を変えながら、greedy 生成での正解一致を判定
- **評価指標**:
  - 正解率（accuracy）と 95% 信頼区間
  - `key_nll`: 正解トークンへの負の対数尤度（低いほど自信あり）


### 実験結果

今回実験の結果を示します。

YaRNとRoPEとの差は明確でした。
RoPEは学習長2048を超えると全く取り出せなくなりますが、Dynamic YaRNは4倍の8192でも全問正解でした。Perplexityも同じ傾向です(8192で1457.60に対して10.06)。

__Perplexity__

Perplexityでは、YaRNは2048を超える長さで従来のRoPEを大きく上回っています。

以下は結果です。
縦軸がPerplexityで横軸はコンテキスト長。
Perplexityは小さいほうが迷いがないことを示しており、YaRNはいずれもRoPEを上回るという結果でした。

![1798335092645](image/yarn_implementation/1798335092645.png)

__Passkey 検索__

Passkeyの結果もYaRNが良好だという結果でした。
以下は縦軸が正解率、横軸はコンテキスト長。
YaRN系のシーケンスはいずれもRoPE、PIを上回っていることが確認出来ました。

![1798333560137](image/yarn_implementation/1798333560137.png)

因みにパスキーを埋めた深さと正解率の相関をとった図が以下です。
晃かですね。

![1798333028070](image/yarn_implementation/1798333028070.png)

![1798333046649](image/yarn_implementation/1798333046649.png)

## 総括

今回の YaRN トライアルのエッセンスは以下の 3 点です。

**1. YaRN の本質は RoPE の「作り方」を変えるだけ**

新しい層を追加するのではなく、既存モデルの RoPE 周波数計算を差し替えるだけでコンテキスト窓を拡張できます。変更点は 2 つだけです。

- **NTK-by-parts**: 各次元の波長に応じて補間率を変える（高周波は保護し、低周波だけ補間）
- **温度補正（mscale）**: attention score に $0.1 \ln(s) + 1$ のスケーリングを掛け、長文での attention 分布の崩壊を防ぐ

**2. 追加学習なしでも劇的な効果が確認できた**

TinyLlama-1.1B（学習長 2048）で RoPE 差し替えのみの実験を行った結果、8192 トークン（4 倍）まで性能を維持できました。

| 指標 | RoPE | YaRN | 差 |
|---|---|---|---|
| Perplexity（2048 超） | 8,516 | 10.98 | **約 775 倍改善** |
| Passkey 正解率（8192） | 0% | ほぼ 100% | **長距離参照が獲得** |

**3. 改善の内訳：周波数補間が 9 割、温度補正が 1 割**

- **NTK-by-parts（周波数補間）**: PI（一律補間）から perplexity が約 92% 低下。最も大きな効果
- **温度補正（mscale）**: NTK-by-parts からさらに約 8% 改善。一貫した安定化効果
- **Dynamic YaRN**: 入力長に応じて自動で scale を調整するため、短い入力では元の RoPE と同等、長い入力では自動拡張と最も実用的


**結論**: YaRN は「周波数を賢く補間し、attention を軽く調整する」だけで、追加学習なしでも 4 倍のコンテキスト拡張が可能。周波数補間が効果の主体で、温度補正がその上に安定性を加える構成です。

