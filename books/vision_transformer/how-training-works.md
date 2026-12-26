---
title: "学習の仕組みを理解する（実行不要）"
---

# 学習の仕組みを理解する（実行不要）

## この章のゴール

- ViTの学習ループがどのように構成されるか理解する
- 損失関数・Optimizer・バッチ学習の役割を説明できる
- 学習コードを読んで、何をしているか追える

> 本章は**仕組みの理解**が目的です。実際の学習実行は必須ではありません（時間・計算資源がかかるため）。

## 学習の全体フロー

画像分類モデルの学習は、基本的に次の繰り返しです。

```text
1. 画像と正解ラベルを取り出す
2. モデルに画像を入力して予測（logits）を出す
3. 予測と正解を比べて損失（loss）を計算する
4. lossから勾配を計算する（backward）
5. Optimizerで重みを更新する
6. 次のバッチで繰り返す
```

ViTでも、この流れ自体はCNNなど他のモデルと同じです。違うのは主にモデルの中身（forward）です。

## 画像分類で使う基本要素

### データセットと前処理

学習では、画像とラベルのペアが必要です。

- 画像: モデル入力（例: `(B, 3, 224, 224)`）
- ラベル: 正解クラス（例: `0=cat, 1=dog, ...`）

前処理では、サイズ合わせやテンソル化、正規化を行います。  
9章の推論と同様に、入力形式を揃えることが重要です。

### DataLoader

`DataLoader` はデータをミニバッチ単位で取り出す仕組みです。

- `batch_size`: 一度に処理する枚数
- `shuffle=True`: 学習時にデータ順を混ぜる（偏りを減らす）

### 損失関数（CrossEntropyLoss）

分類タスクでは `CrossEntropyLoss` がよく使われます。

- モデル出力: logits（クラスごとのスコア）
- 正解: クラスID
- 出力が正解クラスに高いスコアを出すほど損失が小さくなる

### Optimizer（AdamWなど）

Optimizerは、勾配を使ってモデルの重みを更新します。  
ViTの学習例では `AdamW` がよく使われます。

```python
optimizer = optim.AdamW(model.parameters(), lr=3e-4)
```

### 学習率（learning rate）

学習率は「1回の更新でどれくらい重みを動かすか」を決める値です。

- 大きすぎる: 学習が不安定になりやすい
- 小さすぎる: 学習が進みにくい

本書ではチューニングには踏み込みませんが、学習コードを読むときに意味だけ押さえておけば十分です。

## 学習ループのコード（解説用）

`code/ch12_training_loop.py` に、学習ループの構造を示すサンプルを置いています。  
実際の学習はコメントアウトしてあり、**実行不要**です。

### 1エポックの学習

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # 1) forward
        logits = model(images)
        loss = criterion(logits, labels)

        # 2) backward
        optimizer.zero_grad()
        loss.backward()

        # 3) update
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)
```

この中の3ステップが学習の核心です。

- `loss = criterion(...)`: どれくらい間違っているか測る
- `loss.backward()`: どう直すべきか（勾配）を計算する
- `optimizer.step()`: 重みを更新する

`optimizer.zero_grad()` を毎回呼ぶのは、勾配が累積される仕様のためです。

### 評価（accuracy）

```python
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    # logits.argmax(dim=1) で予測クラスを取り、正解数を数える
```

評価時は `model.eval()` と `torch.no_grad()` を使うのが基本です。

## ViTを学習するときの実務的な注意点

本書では実行しませんが、ViTを学習する際によく話題になるポイントです。

- **データ量が重要**: ViTはデータが少ないとCNNより学習しにくい場合がある
- **事前学習が強力**: 大規模データで事前学習した重みを使うと実用的
- **データ拡張が効く**: 小規模データでは特に重要
- **計算コストが高め**: 画像サイズ・パッチ数・深さで負荷が変わる

初心者が最初から大規模学習を目指す必要はありません。まずは構造理解と推論・可視化が有効です。

## 「学習しない」場合の現実的な進め方

本書の方針に沿った次のステップは以下です。

1. **学習済みViTで推論する**（9章）  
   入力から出力までの流れを掴む
2. **Attentionを可視化する**（11章）  
   モデルの振る舞いを観察する
3. **小さなfine-tuningに挑戦する**（将来）  
   必要になったら、学習済みモデルを小規模データで微調整する

「ゼロから学習」より「学習済みモデルを理解して使う」ほうが、ViT入門には向いています。

## まとめ

- ViTの学習ループ自体は一般的なPyTorchの画像分類と同じ
- 重要なのは `forward -> loss -> backward -> step` の流れを読めること
- ViTでは事前学習済みモデルの活用が現実的な出発点になりやすい
