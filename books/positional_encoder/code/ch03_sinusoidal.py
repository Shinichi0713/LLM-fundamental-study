"""第3章 Sinusoidal位置エンコーディング

実行方法:
    python code/ch03_sinusoidal.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def sinusoidal_pe(max_len: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    assert d_model % 2 == 0, "d_modelは偶数にしてください"
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
    i = torch.arange(0, d_model, 2, dtype=torch.float)           # (d_model/2,)
    div = torch.exp(-math.log(base) * i / d_model)               # (d_model/2,)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def offset_matrix(d_model: int, k: int, base: float = 10000.0) -> torch.Tensor:
    i = torch.arange(0, d_model, 2, dtype=torch.float)
    omega = 1.0 / (base ** (i / d_model))
    angles = k * omega
    m = torch.zeros(d_model, d_model)
    for j, a in enumerate(angles):
        c, s = torch.cos(a), torch.sin(a)
        # [sin(a+b), cos(a+b)]^T = [[c, s], [-s, c]] [sin a, cos a]^T
        m[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = torch.tensor([[c, s], [-s, c]])
    return m


section("1. 位置エンコーディングを作る")
pe = sinusoidal_pe(max_len=50, d_model=64)
print("shape:", pe.shape)
print("位置0:", pe[0][:8])
print("位置1:", pe[1][:8])

section("2. 内積がオフセットだけで決まるか")
for k in [1, 3, 7]:
    values = [round(torch.dot(pe[p], pe[p + k]).item(), 6) for p in (0, 5, 10, 20)]
    print(f"k={k}:", values)

section("3. 線形変換（回転）で位置を移動できるか")
k = 3
M = offset_matrix(pe.size(1), k)
pos = 7
error = (M @ pe[pos] - pe[pos + k]).abs().max().item()
print(f"PE[{pos}+{k}] と M @ PE[{pos}] の最大誤差:", error)

section("4. ヒートマップを保存")
out_dir = Path(__file__).parent / "output"
out_dir.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, d in zip(axes, [16, 64]):
    p = sinusoidal_pe(50, d)
    im = ax.imshow(p[:30].tolist(), aspect="auto", cmap="viridis")
    ax.set_title(f"d_model={d}")
    ax.set_xlabel("次元")
    ax.set_ylabel("位置")
    fig.colorbar(im, ax=ax)
path = out_dir / "ch03_sinusoidal_pe.png"
fig.tight_layout()
fig.savefig(path, dpi=120)
print("saved:", path)
