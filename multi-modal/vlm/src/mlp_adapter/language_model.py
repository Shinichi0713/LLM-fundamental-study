from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an additive attention mask."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
            attn_mask: [T, T] boolean mask where True means the position is allowed.
        """
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            mask = attn_mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(~mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class DecoderBlock(nn.Module):
    """Pre-norm causal Transformer block."""

    def __init__(self, width: int, heads: int, mlp_ratio: float, dropout: float, eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.attn = CausalSelfAttention(width, heads, dropout)
        self.norm2 = nn.LayerNorm(width, eps=eps)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class CausalLanguageModel(nn.Module):
    """Causal LM that can consume visual prefix tokens.

    Visual tokens are prepended to text token embeddings. A prefix-causal mask
    is used so that:
    - visual tokens attend bidirectionally within the visual prefix
    - text tokens attend to all visual tokens and previous text tokens
    """

    def __init__(self, config: VLMConfig):
        super().__init__()
        self.config = config
        width = config.lm_width

        self.token_embed = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
        self.pos_embed = nn.Embedding(config.max_total_seq_len, width)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    width=width,
                    heads=config.lm_heads,
                    mlp_ratio=config.lm_mlp_ratio,
                    dropout=config.dropout,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.lm_layers)
            ]
        )
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(width, config.vocab_size, bias=False)

        # Weight tying reduces parameters and is common in LMs.
        self.lm_head.weight = self.token_embed.weight
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        if self.token_embed.padding_idx is not None:
            nn.init.zeros_(self.token_embed.weight[self.token_embed.padding_idx])
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

    def build_prefix_causal_mask(
        self,
        num_prefix_tokens: int,
        num_text_tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Create a prefix-causal attention mask.

        Returns:
            [T, T] boolean mask where True means attention is allowed.
        """
        total = num_prefix_tokens + num_text_tokens
        mask = torch.zeros(total, total, dtype=torch.bool, device=device)

        if num_prefix_tokens > 0:
            mask[:num_prefix_tokens, :num_prefix_tokens] = True

        for i in range(num_text_tokens):
            row = num_prefix_tokens + i
            if num_prefix_tokens > 0:
                mask[row, :num_prefix_tokens] = True
            mask[row, num_prefix_tokens : row + 1] = True

        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_tokens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [B, Lt]
            visual_tokens: [B, Nv, D] projected visual tokens (optional)
            attention_mask: [B, Lt] with 1 for valid text tokens, 0 for padding

        Returns:
            logits: [B, Lt, vocab_size] for text positions.
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [B, L]")

        bsz, text_len = input_ids.shape
        text_emb = self.token_embed(input_ids)

        if visual_tokens is None:
            visual_tokens = text_emb.new_zeros((bsz, 0, self.config.lm_width))
        if visual_tokens.dim() != 3:
            raise ValueError("visual_tokens must have shape [B, N, D]")
        if visual_tokens.size(-1) != self.config.lm_width:
            raise ValueError(
                f"visual_tokens width {visual_tokens.size(-1)} does not match lm_width {self.config.lm_width}"
            )

        n_visual = visual_tokens.size(1)
        total_len = n_visual + text_len
        if total_len > self.config.max_total_seq_len:
            raise ValueError(
                f"Total sequence length {total_len} exceeds max_total_seq_len {self.config.max_total_seq_len}"
            )

        x = torch.cat([visual_tokens, text_emb], dim=1)
        pos = torch.arange(total_len, device=x.device).unsqueeze(0).expand(bsz, -1)
        x = x + self.pos_embed(pos)
        x = self.drop(x)

        attn_mask = self.build_prefix_causal_mask(n_visual, text_len, x.device)

        # Conservative handling for padded text: if the padding pattern is identical
        # across the batch, prevent attention to padded text columns.
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids")
            pad = attention_mask == 0
            if pad.any() and torch.all(pad == pad[:1]):
                padded_cols = torch.zeros(total_len, dtype=torch.bool, device=x.device)
                padded_cols[n_visual:] = pad[0]
                attn_mask[:, padded_cols] = False

        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)

        x = self.norm(x)
        text_hidden = x[:, n_visual:, :]
        logits = self.lm_head(text_hidden)
        return logits
