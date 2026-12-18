"""第9章 長いコンテキストへの拡張

実行方法:
    python code/ch09_rope_long_context.py
"""

import math

import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def inv_freq(dim: int, base: float = 10000.0) -> torch.Tensor:
    i = torch.arange(0, dim, 2, dtype=torch.float)
    return 1.0 / (base ** (i / dim))


def rope_cache(seq_len, dim, base=10000.0, pos_scale=1.0):
    inv = inv_freq(dim, base) / pos_scale
    pos = torch.arange(seq_len, dtype=torch.float)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


section("1. 周波数の比較")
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

section("2. 目標長の最後の位置での周回数")
pos = target_len - 1
for name, inv in [("original", inv_orig), ("PI", inv_pi), ("NTK", inv_ntk)]:
    turns = pos * inv / (2 * math.pi)
    print(
        f"{name}: dim0={turns[0]:.1f}周, "
        f"dim16={turns[16]:.1f}周, dim31={turns[31]:.1f}周"
    )

section("3. cos/sinテーブル")
cos, sin = rope_cache(target_len, dim, base=base_ntk)
print("cos shape:", tuple(cos.shape))
print("sin shape:", tuple(sin.shape))

section("4. PIの実効位置")
for m in [0, 4095, 8191, 16383]:
    print(f"位置{m} -> PIでは {m / s:.2f}")

section("5. NTKの次元ごとのスケール比")
ratio = inv_ntk / inv_orig
print("dim0:", ratio[0].item())
print("dim16:", ratio[16].item())
print("dim31:", ratio[31].item())
print("低次元ほど1に近く、高次元ほど圧縮される")
