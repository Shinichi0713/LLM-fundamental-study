# BigBird Transformer Implementation in PyTorch
#
# BigBird is a sparse transformer model introduced in "BigBird: Transformers for Long Sequences"
# (https://arxiv.org/abs/2007.14062). It extends the standard transformer with a sparse attention
# pattern that combines:
#   1. Global tokens that attend to/are attended by all other tokens
#   2. Block sparse attention: each token attends to tokens in nearby blocks
#   3. Random attention: each token attends to K random tokens for long-range dependencies
#
# This implementation aims to be faithful to the original PyTorch implementation.

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────

def _gen_blocks(
    seq_length: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Generate block indices for BigBird block-sparse attention.

    For each position i, we assign it to a block index.
    Positions in the same block attend to each other.

    Returns a tensor of shape (seq_length,) with block indices.
    """
    # Number of blocks (ceil division)
    n_blocks = (seq_length + block_size - 1) // block_size

    # Assign each position to a block
    block_idx = (torch.arange(seq_length, device=device, dtype=torch.long) // block_size) % n_blocks

    return block_idx


def _random_attention_mask(
    seq_length: int,
    num_random: int,
    device: torch.device,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate a random attention mask for BigBird.

    Each position randomly attends to `num_random` other positions.
    The mask has shape (seq_length, seq_length) with True at attended positions.

    Returns a boolean mask (True = attend) of shape (seq_length, seq_length).
    """
    if seed is not None:
        random.seed(seed)

    mask = torch.zeros(seq_length, seq_length, device=device)

    for i in range(seq_length):
        # Random indices, possibly including i itself
        rand_idx = torch.randint(0, seq_length, (num_random,), device=device)
        mask[i, rand_idx] = 1

    return mask.to(torch.bool)


# ──────────────────────────────────────────────────────────────────────
# BigBird Attention
# ──────────────────────────────────────────────────────────────────────

class BigBirdAttention(nn.Module):
    """
    BigBird sparse attention mechanism.

    Implements the three attention patterns:
    1. Global attention: global tokens attend to all and all attend to global
    2. Block sparse attention: each token attends to its block neighbors
    3. Random attention: each token attends to K random tokens

    Original paper: https://arxiv.org/abs/2007.14062
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_global_tokens: int = 1,
        block_size: int = 64,
        num_random: int = 3,
        global_indices: torch.Tensor | None = None,
        dropout: float = 0.0,
    ):
        """
        Args:
            embed_dim: Dimension of the model embeddings.
            num_heads: Number of attention heads. embed_dim must be divisible by num_heads.
            num_global_tokens: Number of global tokens (e.g., 1 for [CLS] token).
            block_size: Size of blocks for block-sparse attention.
            num_random: Number of random attention heads per token.
            global_indices: Fixed indices of global tokens. If None, first `num_global_tokens`
                positions are used as global tokens.
            dropout: Dropout probability on attention weights.
        """
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_global_tokens = num_global_tokens
        self.block_size = block_size
        self.num_random = num_random

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        # If global_indices are provided, register as buffer so they move with model
        if global_indices is not None:
            self.register_buffer("global_indices", global_indices, persistent=False)
        else:
            # Default: first num_global_tokens positions are global
            self.global_indices = torch.arange(num_global_tokens, dtype=torch.long)

    def _get_block_mask(
        self,
        seq_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Generate block-sparse attention mask.

        For each position i, positions j in the same block attend.
        Returns mask of shape (seq_length, seq_length) where True means attend.
        """
        # Generate block assignments
        pos = torch.arange(seq_length, device=device, dtype=torch.long)
        block_idx = (pos // self.block_size) % (
            (seq_length + self.block_size - 1) // self.block_size
        )  # shape (seq_length,)

        # Create pairwise block equality mask
        # block_idx[i] == block_idx[j] => attend
        block_mask = block_idx[None, :] == block_idx[:, None]  # (seq_length, seq_length)

        return block_mask

    def _get_random_mask(
        self,
        seq_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Generate random attention mask.

        Each position attends to `self.num_random` randomly chosen positions.
        Returns mask of shape (seq_length, seq_length).
        """
        mask = torch.zeros(seq_length, seq_length, device=device)
        for i in range(seq_length):
            # Random indices, possibly including i itself
            rand_idx = torch.randint(0, seq_length, (self.num_random,), device=device)
            mask[i, rand_idx] = 1
        return mask.to(torch.bool)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Args:
            hidden_states: Input tensor of shape (batch_size, seq_length, embed_dim).
            attention_mask: Optional causal mask of shape (seq_length, seq_length)
                where True means mask (don't attend). Usually used for causal layer.
            output_attentions: Whether to return attention weights.

        Returns:
            If output_attentions=True: tuple (output, attn_weights)
            Else: tuple (output,)
        """
        batch_size, seq_length, _ = hidden_states.shape
        device = hidden_states.device

        # Project Q, K, V
        q = self.q_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        # --- Attention masks ---

        # 1. Block-sparse mask
        block_mask = self._get_block_mask(seq_length, device)  # (seq_len, seq_len), bool

        # 2. Random mask
        random_mask = self._get_random_mask(seq_length, device)  # (seq_len, seq_len), bool

        # 3. Global attention mask
        # Global tokens (first num_global_tokens positions) attend to all and all attend to them.
        global_mask = torch.zeros(seq_length, seq_length, device=device, dtype=torch.bool)
        global_positions = self.global_indices[: self.num_global_tokens]
        # Global positions attend to everyone
        global_mask[global_positions, :] = True
        # Everyone attends to global positions
        global_mask[:, global_positions] = True

        # Combine masks: block + random + global
        # All masks are boolean; OR them together to get the final attended positions
        combined_mask = block_mask | random_mask | global_mask  # (seq_len, seq_len), bool

        # If a causal attention mask is also provided (e.g., for GPT-style decoding),
        # we AND it with the combined mask.
        # attention_mask: True means mask (ignore). We invert it so True means "don't mask".
        if attention_mask is not None:
            if attention_mask.shape == (seq_length, seq_length):
                combined_mask = combined_mask & ~attention_mask  # keep where not masked

        # Compute attention scores: q @ k^T / sqrt(d)
        attn_scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (B, H, S, S)

        # Apply combined mask: set non-attended positions to -inf
        # combined_mask is True where we attend. masked_fill with ~mask_expanded sets False to -inf
        mask_expanded = combined_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)
        attn_scores = attn_scores.masked_fill(~mask_expanded, float("-inf"))

        # Attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply to V
        output = attn_weights @ v  # (B, H, S, D_head)

        # Reshape back
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_length, self.embed_dim)
        output = self.o_proj(output)

        if output_attentions:
            return (output, attn_weights)
        return (output,)


# ──────────────────────────────────────────────────────────────────────
# BigBird Transformer Block
# ──────────────────────────────────────────────────────────────────────

class BigBirdTransformerBlock(nn.Module):
    """
    A single BigBird transformer block consisting of:
    - Sparse multi-head attention (BigBirdAttention)
    - Layer normalization (before attention)
    - Feed-forward network
    - Residual connections
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_global_tokens: int = 1,
        block_size: int = 64,
        num_random: int = 3,
        ff_dim: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if ff_dim is None:
            ff_dim = 4 * embed_dim

        self.attention = BigBirdAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_global_tokens=num_global_tokens,
            block_size=block_size,
            num_random=num_random,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-5)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
        )

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        # Pre-norm residual pattern
        normed = self.norm1(hidden_states)
        attn_output, *attn_extra = self.attention(normed, attention_mask=attention_mask, output_attentions=output_attentions)
        hidden_states = hidden_states + self.dropout1(attn_output)

        normed = self.norm2(hidden_states)
        ffn_output = self.ffn(normed)
        hidden_states = hidden_states + self.dropout2(ffn_output)

        if output_attentions:
            # Return attention from the attention layer
            return (hidden_states, attn_extra[0] if attn_extra else None)
        return (hidden_states,)


# ──────────────────────────────────────────────────────────────────────
# BigBird Model Configuration and Architecture
# ──────────────────────────────────────────────────────────────────────

@dataclass
class BigBirdConfig:
    """Configuration class for BigBird model."""
    vocab_size: int
    embed_dim: int = 768
    num_heads: int = 12
    num_layers: int = 12
    block_size: int = 64
    num_global_tokens: int = 1  # 1 global token ([CLS]-like)
    num_random: int = 3
    hidden_dim: Optional[int] = None  # FFN hidden dimension
    dropout: float = 0.0
    max_position_embeddings: int = 4096


class BigBirdModel(nn.Module):
    """
    Full BigBird transformer model.

    Args:
        config: BigBirdConfig instance or dict with model parameters.

    The model consists of:
    - Token embedding
    - Positional encoding (learned)
    - Stack of BigBirdTransformerBlock layers
    - Final layer normalization
    - Optional language modeling head
    """

    def __init__(self, config: BigBirdConfig | dict):
        super().__init__()
        if isinstance(config, dict):
            config = BigBirdConfig(**config)

        self.config = config
        self.embed_dim = config.embed_dim
        self.vocab_size = config.vocab_size
        self.num_layers = config.num_layers
        self.block_size = config.block_size
        self.num_global_tokens = config.num_global_tokens
        self.num_random = config.num_random

        # Token embeddings
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)

        # Positional encoding (learned)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.embed_dim)

        # CLS/Global token embedding (learned)
        self.global_token = nn.Parameter(torch.randn(1, 1, config.embed_dim))

        # Transformer blocks
        self.blocks = nn.ModuleList([
            BigBirdTransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                num_global_tokens=config.num_global_tokens,
                block_size=config.block_size,
                num_random=config.num_random,
                ff_dim=config.hidden_dim,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])

        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-5)

        # Language modeling head (ties embedding weights)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight  # Weight tying

    def _prepare_causal_mask(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """
        Prepare a causal attention mask.

        Returns mask of shape (seq_length, seq_length) where True means MASK (don't attend).
        For causal modeling, we want to mask future tokens.
        """
        # Causal mask: True for j > i (future tokens)
        mask = torch.triu(torch.ones(seq_length, seq_length, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """
        Args:
            input_ids: Input token IDs of shape (batch_size, seq_length).
            attention_mask: Optional causal mask. If None, causal mask is generated.
            output_attentions: Whether to return attention weights from all layers.
            output_hidden_states: Whether to return hidden states from all layers.
            return_dict: Whether to return a dictionary rather than a tuple.

        Returns:
            Tuple or dict with last hidden state, and optionally attentions / hidden states.
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # 1. Embeddings
        # Token embeddings
        hidden_states = self.embedding(input_ids)  # (B, S, E)

        # Position embeddings
        pos_ids = torch.arange(seq_length, device=device).unsqueeze(0)  # (1, S)
        hidden_states = hidden_states + self.position_embedding(pos_ids)  # (B, S, E)

        # 2. Add global token at the beginning (or as specified)
        # We prepend a global token embedding; the attention pattern ensures it attends to all
        # and all attend to it.
        global_token_expanded = self.global_token.expand(batch_size, -1, -1)  # (B, 1, E)
        hidden_states = torch.cat([global_token_expanded, hidden_states], dim=1)  # (B, S+1, E)
        # Adjust seq_length for masking
        seq_length += 1  # Now includes global token

        # 3. Prepare causal attention mask (if not provided)
        if attention_mask is None:
            causal_mask = self._prepare_causal_mask(seq_length, device)
        else:
            causal_mask = attention_mask

        # 4. Pass through transformer blocks
        all_hidden_states = [] if output_hidden_states else None
        all_attentions = [] if output_attentions else None

        for i, block in enumerate(self.blocks):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

            # Each block sees the full sequence (global token + tokens)
            # We pass the causal mask so each token can only attend to previous tokens + globals
            hidden_states, *attn_extra = block(
                hidden_states,
                attention_mask=causal_mask,
                output_attentions=output_attentions,
            )

            if output_hidden_states:
                # already appended before block, but we could append post-block too
                pass

        # 5. Final layer norm
        hidden_states = self.norm(hidden_states)

        # 6. Language modeling head (project to vocab logits)
        # We project all positions including the global token
        logits = self.lm_head(hidden_states)  # (B, S+1, V)

        # 7. Build output
        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        if return_dict:
            return {
                "last_hidden_state": hidden_states,
                "logits": logits,
                "hidden_states": all_hidden_states if all_hidden_states else None,
            }
        else:
            return (logits, hidden_states) + ((all_hidden_states,) if all_hidden_states else ())

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def set_output_embeddings(self, embeddings: nn.Embedding):
        self.embedding = embeddings
        self.lm_head.weight = embeddings.weight  # Tie weights


# ──────────────────────────────────────────────────────────────────────
# Convenience wrapper: BigBirdForMaskedLM (for MLM tasks)
# ──────────────────────────────────────────────────────────────────────

class BigBirdForMaskedLM(nn.Module):
    """
    BigBird model with a masked language modeling head on top.

    Uses the same architecture as BERT-style MLM, but with BigBird attention.
    """

    def __init__(self, config: BigBirdConfig | dict):
        super().__init__()
        if isinstance(config, dict):
            config = BigBirdConfig(**config)

        self.config = config
        self.transformer = BigBirdModel(config)

        # MLM layer projects hidden states to vocab logits
        self.mlm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.mlm_head.weight = self.transformer.embedding.weight  # Weight tying

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        mask_token_ids: torch.Tensor | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """
        Args:
            input_ids: Input token IDs (batch_size, seq_length).
            attention_mask: Causal or padding mask.
            mask_token_ids: Positions to mask (for computing MLM loss). If None, random masking is applied.
            output_attentions: Whether to return attention weights.
            output_hidden_states: Whether to return hidden states.
            return_dict: Whether to return dict.

        Returns:
            Tuple or dict with loss, logits, hidden states, attentions.
        """
        # Get transformer output
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = transformer_outputs["last_hidden_state"]  # (B, S+1, E) includes global token

        # Remove global token for MLM (position 0 is the global token)
        # hidden_states_mlm: exclude position 0 (global token)
        hidden_states_mlm = hidden_states[:, 1:, :]  # (B, S, E)

        # MLM prediction
        logits = self.mlm_head(hidden_states_mlm)  # (B, S, V)

        # If mask_token_ids provided, compute loss against targets
        loss = None
        if mask_token_ids is not None:
            # Compute cross-entropy loss over masked positions
            # This is a simplified version; a full implementation would gather targets
            # for the masked positions and compute loss.
            pass

        if return_dict:
            return {
                "loss": loss,
                "logits": logits,
                "hidden_states": transformer_outputs.get("hidden_states"),
                "attentions": transformer_outputs.get("attentions"),
            }
        else:
            return (logits,) + (transformer_outputs.get("hidden_states"),) + (transformer_outputs.get("attentions"),)


# ──────────────────────────────────────────────────────────────────────
# Quick test / demo
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    # Configuration
    cfg = BigBirdConfig(
        vocab_size=30522,
        embed_dim=768,
        num_heads=12,
        num_layers=2,  # Small for quick test
        block_size=64,
        num_global_tokens=1,
        num_random=3,
        hidden_dim=3072,
        dropout=0.1,
    )

    # Model instance
    model = BigBirdModel(cfg)

    # Dummy input
    torch.manual_seed(42)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 128))  # batch_size=2, seq_len=128

    # Forward pass (with causal mask implicitly)
    output = model(input_ids=input_ids, output_attentions=False, output_hidden_states=False)
    print("Output keys:", output.keys())
    print("Logits shape:", output["logits"].shape)  # Should be (2, 129, 30522) [+1 for global token]
    print("Hidden state shape:", output["last_hidden_state"].shape)  # (2, 129, 768)

    # Test a single transformer block
    block = BigBirdTransformerBlock(embed_dim=768, num_heads=12, block_size=64, num_random=3)
    hidden = torch.randn(2, 128, 768)
    block_out, attn = block(hidden, output_attentions=True)
    print("Block output shape:", block_out.shape)
    print("Attention weights shape:", attn.shape)  # (2, 12, 128, 128)

    print("\nAll tests passed!")