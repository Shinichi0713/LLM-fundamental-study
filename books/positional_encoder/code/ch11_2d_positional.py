"""第11章 2D位置エンコーディング

実行方法:
    python code/ch11_2d_positional.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def sinusoidal_pe_1d(coords: torch.Tensor, dim: int, base: float = 10000.0) -> torch.Tensor:
    """coords: (N,) の座標 -> (N, dim) のSinusoidal"""
    pe = torch.zeros(len(coords), dim)
    i = torch.arange(0, dim, 2, dtype=torch.float)
    div = torch.exp(-math.log(base) * i / dim)
    angles = coords.float().unsqueeze(1) * div.unsqueeze(0)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe


def sinusoidal_pe_2d(
    h: int, w: int, dim: int, base: float = 10000.0
) -> torch.Tensor:
    assert dim % 4 == 0, "dimは4の倍数にしてください"
    rows = torch.arange(h).repeat_interleave(w)
    cols = torch.arange(w).repeat(h)
    row_pe = sinusoidal_pe_1d(rows, dim // 2, base)
    col_pe = sinusoidal_pe_1d(cols, dim // 2, base)
    return torch.cat([row_pe, col_pe], dim=-1)


def build_rope_cache_1d(
    coords: torch.Tensor, dim: int, base: float = 10000.0
):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    freqs = coords.float().unsqueeze(1) * inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_2d(
    x: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    base: float = 10000.0,
) -> torch.Tensor:
    """x: (N, dim), rows/cols: (N,)"""
    dim = x.shape[-1]
    dim_row = dim // 2
    dim_col = dim - dim_row

    x_row, x_col = x[..., :dim_row], x[..., dim_row:]
    cos_r, sin_r = build_rope_cache_1d(rows, dim_row, base)
    cos_c, sin_c = build_rope_cache_1d(cols, dim_col, base)

    out_row = x_row * cos_r + rotate_half(x_row) * sin_r
    out_col = x_col * cos_c + rotate_half(x_col) * sin_c
    return torch.cat([out_row, out_col], dim=-1)


section("1. 2D Sinusoidal")
pe = sinusoidal_pe_2d(h=8, w=8, dim=32)
print("shape:", tuple(pe.shape))
print("パッチ(0,0) の先頭4次元:", pe[0][:4].tolist())
print("パッチ(0,1) の先頭4次元:", pe[1][:4].tolist())
print("パッチ(1,0) の先頭4次元:", pe[8][:4].tolist())

section("2. 行と列の成分を可視化")
grid = pe.view(8, 8, 32)
row_component = grid[:, :, 0].tolist()
col_component = grid[:, :, 16].tolist()

out_dir = Path(__file__).parent / "output"
out_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, data, title in zip(
    axes,
    [row_component, col_component],
    ["行方向の成分（次元0）", "列方向の成分（次元16）"],
):
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("列")
    ax.set_ylabel("行")
    fig.colorbar(im, ax=ax)

path = out_dir / "ch11_2d_sinusoidal.png"
fig.tight_layout()
fig.savefig(path, dpi=120)
print("saved:", path)

section("3. 2D RoPEの相対性")
torch.manual_seed(0)
q = torch.randn(64)
k = torch.randn(64)


def dot_2d(r1: int, c1: int, r2: int, c2: int) -> float:
    x = torch.stack([q, k])
    rows = torch.tensor([r1, r2])
    cols = torch.tensor([c1, c2])
    out = apply_rope_2d(x, rows, cols)
    return torch.dot(out[0], out[1]).item()


print("Δr=1, Δc=2 の組:")
print(dot_2d(0, 0, 1, 2))
print(dot_2d(2, 3, 3, 5))
print(dot_2d(5, 4, 6, 6))

print("Δr=3, Δc=0 の組:")
print(dot_2d(0, 0, 3, 0))
print(dot_2d(1, 2, 4, 2))
print(dot_2d(4, 5, 7, 5))

print("Δr=0, Δc=3 の組:")
print(dot_2d(0, 0, 0, 3))
print(dot_2d(1, 2, 1, 5))
print(dot_2d(4, 5, 4, 8))

section("4. ノルムの保存")
x = torch.randn(4, 64)
rows = torch.tensor([0, 0, 1, 1])
cols = torch.tensor([0, 1, 0, 1])
out = apply_rope_2d(x, rows, cols)
print("元のノルム:", x.norm(dim=-1).tolist())
print("回転後のノルム:", out.norm(dim=-1).tolist())
print("一致する？:", torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-5))

section("5. 解像度変更と補間")
table = torch.randn(1, 64, 8, 8)
resized = F.interpolate(table, size=(16, 16), mode="bicubic", align_corners=False)
print("元:", tuple(table.shape))
print("補間後:", tuple(resized.shape))

section("6. 2D Sinusoidalは補間なしで任意の解像度に対応")
pe_small = sinusoidal_pe_2d(8, 8, 32)
pe_large = sinusoidal_pe_2d(16, 16, 32)
print("8x8:", tuple(pe_small.shape))
print("16x16:", tuple(pe_large.shape))
print("同じ関数で計算できる（補間不要）")
