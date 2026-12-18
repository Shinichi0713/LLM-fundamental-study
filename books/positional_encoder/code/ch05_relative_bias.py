"""第5章 相対位置エンコーディング（T5型バイアス）

実行方法:
    python code/ch05_relative_bias.py
"""

import math

import torch
import torch.nn as nn


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def relative_position_bucket(
    relative_position: torch.Tensor,
    num_buckets: int = 32,
    max_distance: int = 128,
    bidirectional: bool = True,
) -> torch.Tensor:
    """距離をバケットIDに変換する（T5方式）。"""
    relative_buckets = 0

    if bidirectional:
        num_buckets //= 2
        relative_buckets += (relative_position > 0).long() * num_buckets
        relative_position = relative_position.abs()
    else:
        relative_position = -torch.min(
            relative_position, torch.zeros_like(relative_position)
        )

    max_exact = num_buckets // 2
    is_small = relative_position < max_exact

    relative_position_f = relative_position.float().clamp(min=1.0)
    relative_position_if_large = max_exact + (
        torch.log(relative_position_f / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).long()
    relative_position_if_large = torch.clamp(
        relative_position_if_large,
        max=num_buckets - 1,
    )

    relative_buckets += torch.where(
        is_small,
        relative_position,
        relative_position_if_large,
    )
    return relative_buckets


def relative_bias_matrix(
    seq_len: int,
    num_buckets: int = 32,
    max_distance: int = 128,
    bidirectional: bool = True,
) -> torch.Tensor:
    pos = torch.arange(seq_len)
    relative_position = pos[:, None] - pos[None, :]
    return relative_position_bucket(
        relative_position,
        num_buckets=num_buckets,
        max_distance=max_distance,
        bidirectional=bidirectional,
    )


section("1. 距離のバケット分け")
buckets = relative_bias_matrix(6, num_buckets=8, max_distance=16)
print(buckets)

section("2. バケットからバイアスを作る")
seq_len, num_heads, num_buckets = 6, 4, 8
bias_table = nn.Embedding(num_buckets, num_heads)
buckets = relative_bias_matrix(seq_len, num_buckets=num_buckets)
bias = bias_table(buckets).permute(2, 0, 1)
print("bias shape:", tuple(bias.shape))

q = torch.randn(seq_len, 16)
k = torch.randn(seq_len, 16)
scores = q @ k.T / 16**0.5
scores = scores.unsqueeze(0) + bias
print("scores shape:", tuple(scores.shape))

section("3. 位置のずれに対する頑健性")
buckets = relative_bias_matrix(10, num_buckets=8, max_distance=16)
part1 = buckets[0:5, 0:5]
part2 = buckets[3:8, 3:8]
print("位置0〜4:")
print(part1)
print("位置3〜7:")
print(part2)
print("一致する？:", torch.equal(part1, part2))

section("4. 片方向（因果マスク用）のバケット")
causal_buckets = relative_bias_matrix(
    6, num_buckets=8, max_distance=16, bidirectional=False
)
print(causal_buckets)
