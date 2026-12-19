# サンプルコード

本書『位置エンコーダ入門』の各章に対応する実行可能なPythonスクリプトです。

## 実行環境

- Python 3.9 以上
- PyTorch
- Matplotlib（画像を保存する章のみ）

```bash
pip install torch matplotlib
```

## 実行方法

リポジトリのルート、または `books/positional_encoder` で実行します。

```bash
python code/ch01_position_basics.py
python code/ch08_rope_implementation.py
```

画像を生成するスクリプトは `code/output/` にPNGを保存します。GUIを開かずに実行できるよう、Matplotlibは `Agg` バックエンドを使っています。

## 章とスクリプトの対応

| 章 | ファイル | 内容 |
| --- | --- | --- |
| 第1章 | `ch01_position_basics.py` | 位置の基本とSinusoidalの観察 |
| 第2章 | `ch02_attention_permutation.py` | Attentionの順列不変性 |
| 第3章 | `ch03_sinusoidal.py` | Sinusoidalの実装と相対性 |
| 第4章 | `ch04_learned_absolute.py` | 学習型絶対位置と最大長 |
| 第5章 | `ch05_relative_bias.py` | T5型の相対位置バイアス |
| 第6章 | `ch06_alibi.py` | ALiBiの距離減衰 |
| 第7章 | `ch07_rope_theory.py` | RoPEの数学と相対性 |
| 第8章 | `ch08_rope_implementation.py` | RoPEの実装とAttentionへの組み込み |
| 第9章 | `ch09_rope_long_context.py` | PI / NTK-awareの比較 |
| 第10章 | `ch10_mini_bert_experiment.py` | mini BERTでの位置エンコーダ比較 |
| 第11章 | `ch11_2d_positional.py` | 2D Sinusoidalと2D RoPE |
| 第12章 | `ch12_beyond_rope.py` | CoPE・NoPE・SSMの体験 |
| 第13章 | `ch13_comparison.py` | パラメータ数とメモリの見積もり |

## 注意

- 乱数を使うスクリプトは、シードを固定していても環境によって細かい数値が変わることがあります。
- 第10章の実験は、CPUでも数分かかる場合があります。
- NumPyとPyTorchのバージョンによっては、起動時に `Failed to initialize NumPy` という警告が出ることがあります。計算自体は動作します。
- 画像の可視化では、PyTorchテンソルを直接渡さず `.tolist()` を経由しています。環境によっては直接渡すとエラーになるためです。
