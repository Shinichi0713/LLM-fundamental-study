from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig


class TransformerEncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block."""

    def __init__(self, width: int, heads: int, mlp_ratio: float, dropout: float, eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.attn = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(width, eps=eps)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # key_padding_mask: True for positions that should be ignored.
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class VisionEncoder(nn.Module):
    """ViT-style image encoder.

    Outputs:
        tokens: [B, 1 + N_patches, D]  (CLS token + patch tokens)
        pooled: [B, D]                 (CLS token, L2-normalizable)

    The patch tokens are used for token-level alignment / multimodal fusion.
    The pooled token is used for global contrastive alignment (CLIP-style).
    """

    def __init__(self, config: VLMConfig):
        super().__init__()
        self.config = config

        patch = config.vision_patch_size
        width = config.vision_width

        self.patch_embed = nn.Conv2d(
            config.in_channels,
            width,
            kernel_size=patch,
            stride=patch,
            bias=False,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, config.vision_seq_len, width))
        self.pos_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    width=width,
                    heads=config.vision_heads,
                    mlp_ratio=config.vision_mlp_ratio,
                    dropout=config.dropout,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.vision_layers)
            ]
        )
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.kaiming_normal_(self.patch_embed.weight, mode="fan_out")

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: [B, C, H, W], typically normalized float tensor.
        Returns:
            tokens: [B, 1 + N, D]
            pooled: [B, D]
        """
        bsz = images.size(0)
        x = self.patch_embed(images)  # [B, D, Gh, Gw]
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]

        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        pooled = x[:, 0]
        return x, pooled
