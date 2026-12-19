"""第8章 RoPEをPythonで実装する

実行方法:
    python code/ch08_rope_implementation.py
"""

import math

import torch
import torch.nn as nn


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def build_rope_cache(seq_len, dim, base=10000.0, device=None):
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, device=device).float() / dim)
    )
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    cos = cos.to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin.to(q.dtype).unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


class RoPESelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len=2048, base=10000.0):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        cos, sin = build_rope_cache(max_len, self.head_dim, base)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, x, causal=True):
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, self.cos_cached[:T], self.sin_cached[:T])

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out), attn


section("1. cos/sinテーブル")
cos, sin = build_rope_cache(seq_len=16, dim=64)
print("cos shape:", tuple(cos.shape))
print("sin shape:", tuple(sin.shape))

section("2. rotate_half")
x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
print("x:", x.tolist())
print("rotate_half(x):", rotate_half(x).tolist())

section("3. Attentionに組み込む")
torch.manual_seed(0)
model = RoPESelfAttention(d_model=32, num_heads=4, max_len=64)
x = torch.randn(2, 8, 32)
out, attn = model(x)
print("出力 shape:", tuple(out.shape))
print("Attention shape:", tuple(attn.shape))
print("重みの合計:", attn.sum(dim=-1)[0, 0])

section("4. ノルムの保存")
q = torch.randn(1, 1, 1, 64)
cos, sin = build_rope_cache(10, 64)
q_rot, _ = apply_rope(q, q, cos[:1], sin[:1])
print("元のノルム:", q.norm().item())
print("回転後のノルム:", q_rot.norm().item())
print("一致する？:", torch.allclose(q.norm(), q_rot.norm(), atol=1e-5))

section("5. 内積が位置差だけで決まること")


def dot_at(q, k, m, n):
    max_pos = max(m, n)
    cos, sin = build_rope_cache(max_pos + 1, q.shape[-1])
    qm, _ = apply_rope(q, q, cos[m : m + 1], sin[m : m + 1])
    _, kn = apply_rope(k, k, cos[n : n + 1], sin[n : n + 1])
    return torch.dot(qm.flatten(), kn.flatten()).item()


q = torch.randn(1, 1, 1, 64)
k = torch.randn(1, 1, 1, 64)

print("差が3の組:")
print(dot_at(q, k, 2, 5), dot_at(q, k, 10, 13), dot_at(q, k, 30, 33))
print("差が10の組:")
print(dot_at(q, k, 0, 10), dot_at(q, k, 20, 30), dot_at(q, k, 40, 50))

section("6. 因果マスクの確認")
out, attn = model(x, causal=True)
print("未来の重みが0か:", torch.allclose(
    attn.triu(diagonal=1), torch.zeros_like(attn)
))
