---
title: "Self-Attentionを画像で理解する"
---

# Self-Attentionを画像で理解する

## この章のゴール

- Self-Attentionがパッチ同士の関係を計算する仕組みを理解する
- Multi-Head Self-Attention（MHSA）の処理の流れを追える
- PyTorchでMHSAを実装し、shapeを確認できる

## 画像におけるSelf-Attentionの直感

<!-- TODO: あるパッチが、他のどのパッチを参照すべきかを学ぶ。例: 犬の耳パッチが顔パッチを見る -->

## Self-Attentionの計算手順

### 1. Q, K, Vを作る

<!-- TODO: 入力トークン列から線形変換でQuery/Key/Valueを作る -->

### 2. 類似度（Attentionスコア）を計算する

<!-- TODO: QとKの内積で「どれくらい関係があるか」を測る -->

### 3. スケーリングとsoftmax

<!-- TODO: sqrt(d_k)で割る理由、softmaxで重みにする -->

### 4. Valueの重み付き和を取る

<!-- TODO: 関係の強いパッチの情報を多く取り込む -->

## 数式（最小限）

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

<!-- TODO: 数式の各記号が何に対応するかを丁寧に説明 -->

## Multi-Head Attention

<!-- TODO: 複数のヘッドで異なる関係性を同時に見る。headごとに分割→計算→結合 -->

### shapeの流れ

```text
入力:          (B, N, D)
Q,K,V線形変換:  (B, N, D)
ヘッド分割:     (B, h, N, D/h)
Attention後:   (B, h, N, D/h)
結合:          (B, N, D)
出力射影:      (B, N, D)
```

## 実装

### コード

<!-- TODO: code/ch06_self_attention.py の主要部分を掲載 -->

```python
# code/ch06_self_attention.py を参照
```

## 動作確認

<!-- TODO: ダミー入力でforwardし、出力shapeが入力と同じになることを確認 -->

```text
期待する出力例:
input:  torch.Size([1, 197, 768])
output: torch.Size([1, 197, 768])
```

## まとめ

- Self-Attentionは「各パッチが他のパッチをどれだけ参照するか」を計算する
- Multi-Headにすることで複数の関係パターンを同時に捉えられる
- 次章では、このAttentionを含むTransformer Encoderブロックを組み立てる
