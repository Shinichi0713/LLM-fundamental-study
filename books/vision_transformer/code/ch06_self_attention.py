"""第6章: Multi-Head Self-Attention

パッチ同士の関係を計算するSelf-Attentionを実装する。
"""

import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention (MHSA)。"""

    def __init__(self, embed_dim: int = 768, num_heads: int = 12, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim は num_heads で割り切れる必要があります"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Q, K, V をまとめて作る線形層
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            x: (B, N, D)
        Returns:
            out: (B, N, D)
        """
        b, n, d = x.shape

        qkv = self.qkv(x)  # (B, N, 3D)
        qkv = qkv.reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attentionスコア: (B, heads, N, N)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # 重み付き和: (B, heads, N, head_dim)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, d)  # (B, N, D)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


def main() -> None:
    x = torch.randn(1, 197, 768)  # CLS + 196パッチを想定
    mhsa = MultiHeadSelfAttention(embed_dim=768, num_heads=12)
    out = mhsa(x)

    print("input:", x.shape)
    print("output:", out.shape)  # 期待: (1, 197, 768)


if __name__ == "__main__":
    main()
