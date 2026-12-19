"""第6章 ALiBi

実行方法:
    python code/ch06_alibi.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def softmax(x: torch.Tensor) -> torch.Tensor:
    x = x - x.max(dim=-1, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=-1, keepdim=True)


def alibi_slopes(num_heads: int) -> torch.Tensor:
    h = torch.arange(1, num_heads + 1, dtype=torch.float)
    return 2.0 ** (-8.0 * h / num_heads)


def alibi_bias(seq_len: int, num_heads: int, causal: bool = False) -> torch.Tensor:
    pos = torch.arange(seq_len)
    distance = pos[:, None] - pos[None, :]

    if causal:
        distance = distance.clamp(min=0)
    else:
        distance = distance.abs()

    slopes = alibi_slopes(num_heads)
    return -slopes[:, None, None] * distance.float()[None, :, :]


def causal_mask(seq_len: int) -> torch.Tensor:
    return torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()


section("1. 傾きとバイアス")
print("ヘッド数4の傾き:", alibi_slopes(4).tolist())
print("ヘッド数8の傾き:", alibi_slopes(8).tolist())
bias = alibi_bias(seq_len=8, num_heads=4)
print("bias shape:", tuple(bias.shape))
print("ヘッド0のバイアス:")
print(bias[0])

section("2. 距離減衰（Q=K=0）")
seq_len, d_model = 8, 16
q = torch.zeros(seq_len, d_model)
k = torch.zeros(seq_len, d_model)

scores = q @ k.T / d_model**0.5
scores = scores.unsqueeze(0) + alibi_bias(seq_len, num_heads=4)
weights = softmax(scores)

for head in range(4):
    print(f"ヘッド{head} の最後のトークンの重み:", [round(v, 4) for v in weights[head, -1].tolist()])

section("3. 因果マスクとの組み合わせ")
scores = q @ k.T / d_model**0.5
scores = scores.unsqueeze(0) + alibi_bias(seq_len, num_heads=4, causal=True)
scores = scores.masked_fill(causal_mask(seq_len), float("-inf"))
weights = softmax(scores)
print("未来の重みが0か:", torch.allclose(weights.triu(diagonal=1), torch.zeros_like(weights)))

section("4. ヒートマップを保存")
out_dir = Path(__file__).parent / "output"
out_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, data, title in zip(
    axes,
    [bias[0].tolist(), weights[0].tolist()],
    ["ALiBiバイアス（ヘッド0）", "Attention重み（ヘッド0、因果）"],
):
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("Keyの位置 j")
    ax.set_ylabel("Queryの位置 i")
    fig.colorbar(im, ax=ax)

path = out_dir / "ch06_alibi.png"
fig.tight_layout()
fig.savefig(path, dpi=120)
print("saved:", path)
