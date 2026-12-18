"""第1章 位置情報をベクトルで表すための基礎

実行方法:
    python code/ch01_position_basics.py
"""

import torch
import torch.nn as nn

torch.manual_seed(0)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dot(a, b) / (a.norm() * b.norm())


# 1. 埋め込み
section("1. 埋め込み")
vocab_size, d_model = 5, 4
embedding = nn.Embedding(vocab_size, d_model)

with torch.no_grad():
    embedding.weight.copy_(
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],  # 犬
                [0.9, 0.2, 0.0, 0.0],  # 猫
                [0.0, 1.0, 0.0, 0.0],  # 車
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )

x = embedding(torch.tensor([0, 1, 2]))
print(x)
print("shape:", x.shape)

# 2. 内積とコサイン類似度
section("2. 内積とコサイン類似度")
dog, cat, car = x[0], x[1], x[2]
print("犬・猫:", cosine_similarity(dog, cat).item())
print("犬・車:", cosine_similarity(dog, car).item())

# 3. 位置ベクトルを足す
section("3. 位置ベクトルを足す")
positions = torch.tensor(
    [
        [0.0, 0.0, 0.5, 0.0],  # 位置0
        [0.0, 0.5, 0.0, 0.0],  # 位置1
        [0.5, 0.0, 0.0, 0.0],  # 位置2
    ]
)

for t in range(3):
    print(f"位置{t}:", dog + positions[t])

print("\n位置の組み合わせによる内積の変化")
b = torch.tensor([0.9, 0.2, 0.0, 0.0])
for i in range(3):
    for j in range(3):
        score = torch.dot(dog + positions[i], b + positions[j])
        print(f"  A@{i} と B@{j}: {score.item():.2f}")

# 4. 高次元ではランダムベクトルがほぼ直交する
section("4. 高次元空間の余白")
for dim in [3, 16, 64, 512, 4096]:
    a = torch.randn(1000, dim)
    b = torch.randn(1000, dim)
    cos = (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1))
    print(f"次元 {dim:4d}: |コサイン類似度| の平均 = {cos.abs().mean().item():.3f}")
