"""第4章 学習型絶対位置埋め込み

実行方法:
    python code/ch04_learned_absolute.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def section(title: str) -> None:
    print(f"\n=== {title} ===")


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device)
        return x + self.pos_emb(pos)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


section("1. 順伝播と形状")
model = LearnedPositionalEmbedding(max_len=128, d_model=64)
x = torch.randn(2, 10, 64)
out = model(x)
print("入力:", tuple(x.shape))
print("出力:", tuple(out.shape))
print("位置埋め込みのパラメータ数:", count_params(model))

section("2. 位置ベクトルは学習される")
pos_emb = nn.Embedding(10, 4)
out = pos_emb(torch.arange(10))
loss = (out**2).sum()
loss.backward()
print("勾配が存在する？:", pos_emb.weight.grad is not None)
print("勾配の最大値:", pos_emb.weight.grad.abs().max().item())

section("3. 最大長を超えるとどうなるか")
short_model = LearnedPositionalEmbedding(max_len=10, d_model=64)
try:
    short_model(torch.randn(1, 15, 64))
except IndexError as e:
    print("IndexError:", e)

section("4. 学習型とSinusoidalのヒートマップ比較")
torch.manual_seed(0)
learned = nn.Embedding(30, 16)
learned_matrix = learned.weight.detach().tolist()

import math

def sinusoidal_pe(max_len: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    i = torch.arange(0, d_model, 2, dtype=torch.float)
    div = torch.exp(-math.log(base) * i / d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

sin_matrix = sinusoidal_pe(30, 16).tolist()

out_dir = Path(__file__).parent / "output"
out_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, matrix, title in zip(
    axes,
    [learned_matrix, sin_matrix],
    ["学習型（初期化直後）", "Sinusoidal"],
):
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("次元")
    ax.set_ylabel("位置")
    fig.colorbar(im, ax=ax)

path = out_dir / "ch04_learned_vs_sinusoidal.png"
fig.tight_layout()
fig.savefig(path, dpi=120)
print("saved:", path)
