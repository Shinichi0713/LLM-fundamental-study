"""第7章 RoPEの数学

実行方法:
    python code/ch07_rope_theory.py
"""

import math

import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def rotate_2d(x: torch.Tensor, angle) -> torch.Tensor:
    angle = torch.as_tensor(angle, dtype=x.dtype, device=x.device)
    cos, sin = torch.cos(angle), torch.sin(angle)
    x1, x2 = x[..., 0], x[..., 1]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def rope_pairs(x: torch.Tensor, pos: int, base: float = 10000.0) -> torch.Tensor:
    d = x.shape[-1]
    i = torch.arange(0, d, 2, dtype=torch.float)
    theta = base ** (-i / d)
    angles = pos * theta

    x_pair = x.view(*x.shape[:-1], d // 2, 2)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x1, x2 = x_pair[..., 0], x_pair[..., 1]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.view(*x.shape[:-1], d)


def rope_dot(q: torch.Tensor, k: torch.Tensor, m: int, n: int) -> float:
    return torch.dot(rope_pairs(q, m), rope_pairs(k, n)).item()


section("1. 2次元の回転と内積")
q = torch.tensor([1.0, 0.0])
k = torch.tensor([0.0, 1.0])
theta = 0.1
for m, n in [(0, 1), (3, 4), (10, 11)]:
    qm = rotate_2d(q, m * theta)
    kn = rotate_2d(k, n * theta)
    print(f"m={m}, n={n}: 内積 = {torch.dot(qm, kn).item():.6f}")

section("2. ノルムの保存")
x = torch.tensor([3.0, 4.0])
x_rot = rotate_2d(x, torch.tensor(1.234))
print("元のノルム:", x.norm().item())
print("回転後のノルム:", x_rot.norm().item())
print("一致する？:", torch.allclose(x.norm(), x_rot.norm()))

section("3. 高次元での相対性")
torch.manual_seed(0)
q = torch.randn(64)
k = torch.randn(64)
print("差が2の組:")
print(rope_dot(q, k, 0, 2), rope_dot(q, k, 5, 7), rope_dot(q, k, 20, 22))
print("差が5の組:")
print(rope_dot(q, k, 0, 5), rope_dot(q, k, 10, 15), rope_dot(q, k, 30, 35))

section("4. 周波数と波長")
d = 64
i = torch.arange(0, d, 2, dtype=torch.float)
theta = 10000.0 ** (-i / d)
wavelength = 2 * math.pi / theta
print("最初の3つの周波数:", theta[:3].tolist())
print("最後の3つの周波数:", theta[-3:].tolist())
print("最初の3つの波長:", wavelength[:3].tolist())
print("最後の3つの波長:", wavelength[-3:].tolist())
