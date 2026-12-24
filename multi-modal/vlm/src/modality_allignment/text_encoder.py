from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig
try:
    from .vision_encoder import TransformerEncoderBlock
except ImportError:
    from vision_encoder import TransformerEncoderBlock


class TextEncoder(nn.Module):
    """Transformer text encoder.

    This encoder is used for:
    - global text embeddings for contrastive modality alignment
    - token-level text representations for cross-modal alignment

    Outputs:
        tokens: [B, L, D]  contextual token representations
        pooled: [B, D]     pooled sentence representation
        mask:   [B, L]     boolean attention mask (True = valid token)
    """

    def __init__(self, config: VLMConfig):
        super().__init__()
        self.config = config
        width = config.text_width

        self.token_embed = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
        self.pos_embed = nn.Embedding(config.max_text_length, width)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    width=width,
                    heads=config.text_heads,
                    mlp_ratio=config.text_mlp_ratio,
                    dropout=config.dropout,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.text_layers)
            ]
        )
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        if self.token_embed.padding_idx is not None:
            nn.init.zeros_(self.token_embed.weight[self.token_embed.padding_idx])
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            input_ids: [B, L]
            attention_mask: [B, L] with 1 for valid tokens, 0 for padding.
                If None, all tokens are treated as valid.
        Returns:
            tokens: [B, L, D]
            pooled: [B, D]
            mask:   [B, L] boolean (True = valid)
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [B, L]")
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_text_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_text_length {self.config.max_text_length}"
            )

        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.token_embed(input_ids) + self.pos_embed(pos)
        x = self.drop(x)

        key_padding_mask = attention_mask == 0  # True = ignore
        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)

        x = self.norm(x)

        # Mean pooling over valid tokens for global alignment.
        mask = attention_mask.bool()
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / denom

        return x, pooled, mask
