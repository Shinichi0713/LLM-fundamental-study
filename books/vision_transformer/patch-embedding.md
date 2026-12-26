---
title: "画像をパッチに分割する"
---

# 画像をパッチに分割する（Patch Embedding）

## この章のゴール

- ViTが画像をどのようにトークン列へ変換するか説明できる
- Patch Embeddingの入出力shapeを追える
- PyTorchでPatch Embeddingを実装できる

## なぜ画像をパッチに分けるのか

<!-- TODO: ピクセル単位は系列が長すぎる。意味のあるまとまり（パッチ）として扱う発想を説明 -->

## Patch Embeddingの考え方

<!-- TODO: 画像をP×Pのパッチに切り、各パッチをベクトルに変換する -->

### 例: 224×224画像を16×16パッチに分ける

<!-- TODO: パッチ数 N = (H/P)*(W/P) = 14*14 = 196 を図とともに説明 -->

## shapeの変化を追う

```text
入力画像:      (B, C, H, W)
パッチ化後:    (B, N, P*P*C)      # 一度フラットにする考え方
線形射影後:    (B, N, D)          # D次元のトークン列
```

<!-- TODO: 実際の実装ではConv2dで効率的に行えることも説明 -->

## 実装

### 方針

<!-- TODO: nn.Conv2d(kernel_size=patch_size, stride=patch_size) を使う方法を説明 -->

### コード

<!-- TODO: code/ch04_patch_embedding.py の主要部分を掲載 -->

```python
# code/ch04_patch_embedding.py を参照
```

## 動作確認

<!-- TODO: ダミー画像を入力してshapeをprintする -->

```text
期待する出力例:
input:  torch.Size([1, 3, 224, 224])
output: torch.Size([1, 196, 768])
```

## よくあるつまずき

- `H` や `W` がパッチサイズで割り切れない
- `(B, D, H/P, W/P)` から `(B, N, D)` への並べ替えで `permute` / `flatten` を間違える

## まとめ

- Patch Embeddingは「画像をトークン列に変換する」入口
- Conv2dを使うとパッチ分割と線形射影をまとめて実装できる
- 次章では、このトークン列に `[CLS]` と位置情報を追加する
