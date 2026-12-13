"""
mod_utils.py
ユーティリティ関数群（FLOPs計算、シード設定、RoPE、正規化など）
"""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --- 再現性 ---
def set_seed(seed=0):
    """乱数シードを固定する"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --- FLOPs概算 ---
def estimate_flops_per_step(cfg, mod_config=None):
    """
    1ステップあたりのFLOPsを概算（forward + backward）。
    mod_configが与えられるとMoD版、なければDense版。
    """
    B = cfg.batch_size
    S = cfg.block_size
    V = cfg.vocab_size
    L = cfg.n_layer
    D = cfg.n_embd
    H = cfg.n_head
    Dh = D // H

    # Embedding (lookupなので実際は小さいが概算)
    embed_flops = B * S * D

    # 1層あたりのDense FLOPs
    # QKV projection: 3 * (B,S,D) @ (D,D) -> 3BSD^2
    qkv_flops = 3 * B * S * D * D
    # Attention scores: B,H,S,S,Dh -> 2BH S^2 Dh = 2B S^2 D
    attn_scores_flops = 2 * B * S * S * D
    # Output projection: BSD^2
    out_proj_flops = B * S * D * D
    # MLP (up + down): 通常中間次元 = 4D
    # up: BSD * 4D, down: BS4D * D -> 合計 8BSD^2
    mlp_flops = 8 * B * S * D * D
    # LayerNorm x2: BSD x2
    norm_flops = 2 * B * S * D

    layer_flops = qkv_flops + attn_scores_flops + out_proj_flops + mlp_flops + norm_flops

    # MoD適用層の調整
    if mod_config:
        capacity = mod_config.get("capacity_ratio", 1.0)
        routing_freq = mod_config.get("routing_freq", 1.0)
        # Linear部分はcapacity倍、Attention score部分はcapacity倍（Queryがk個）
        mod_layer_flops = (
            capacity * (qkv_flops + out_proj_flops + mlp_flops + norm_flops)
            + capacity * attn_scores_flops  # Queryがk個なのでk*S
        )
        # ルーターFLOPs: B,S,D -> hidden -> 1
        router_flops = B * S * (D * cfg.mod_router_dim + cfg.mod_router_dim)
        # ルーティング層と非ルーティング層の混合
        total_layer_flops = (
            mod_layer_flops * routing_freq * L
            + layer_flops * (1 - routing_freq) * L
            + router_flops * routing_freq * L
        )
    else:
        total_layer_flops = layer_flops * L

    # Output head
    output_flops = B * S * D * V

    total = embed_flops + total_layer_flops + output_flops

    # Backwardは概ねforwardの2倍 -> 合計x3
    return total * 3


# --- 正規化層 ---
class RMSNorm(nn.Module):
    def __init__(self, ndim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def get_norm(ndim, norm_type="rmsnorm"):
    if norm_type == "rmsnorm":
        return RMSNorm(ndim)
    return nn.LayerNorm(ndim)


# --- RoPE (Rotary Position Embedding) ---
def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """
    q, k: (B, H, T, Dh)
    cos, sin: (1, 1, T, Dh)
    """
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def get_rope_cache(seq_len, head_dim, device, base=10000):
    """
    RoPEのcos/sinキャッシュを生成。
    戻り値: cos, sin のタプル。形状は (1, 1, seq_len, head_dim)
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.einsum("i,j->ij", pos, inv_freq)  # (seq_len, head_dim//2)
    # cos/sinをhead_dimに合わせて繰り返し
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    # 各2次元を繰り返してhead_dimに
    cos = torch.repeat_interleave(cos, 2, dim=-1)  # (seq_len, head_dim)
    sin = torch.repeat_interleave(sin, 2, dim=-1)  # (seq_len, head_dim)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
