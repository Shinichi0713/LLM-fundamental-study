import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================================================================
# Rotary Position Embeddings (RoPE)
# - Precomputed cos/sin cache for efficiency
# - Supports position offset for KV-cache decoding
# ====================================================================
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def build_rope_cache(
    head_dim: int,
    max_seq_len: int,
    device: torch.device,
    theta: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build cos/sin cache for RoPE. Shapes: (max_seq_len, head_dim)."""
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=dtype)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)   # (seq_len, head_dim)
    cos = emb.cos()
    sin = emb.sin()
    return cos, sin


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key.

    Args:
        q, k: (batch, heads, seq_len, head_dim)
        cos, sin: (max_seq_len, head_dim)
        position_offset: start position for cached decoding
    """
    seq_len = q.size(2)
    cos = cos[position_offset : position_offset + seq_len].unsqueeze(0).unsqueeze(0)  # (1,1,seq,dim)
    sin = sin[position_offset : position_offset + seq_len].unsqueeze(0).unsqueeze(0)
    # Cast for numerical stability when q/k are fp16/bf16
    q_dtype, k_dtype = q.dtype, k.dtype
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q.to(q_dtype), k.to(k_dtype)


# ====================================================================
# RMSNorm (more efficient than LayerNorm, used in modern LLMs)
# ====================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for stability
        x_f = x.float()
        norm = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_f * torch.rsqrt(norm + self.eps)
        return (self.weight * x_norm).to(x.dtype)


# ====================================================================
# SwiGLU Feed-Forward Network (GPT-3/LLaMA style)
# ====================================================================
class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        # Modern LLMs typically use no bias in linear layers
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


# ====================================================================
# Grouped-Query Attention (GQA) with RoPE and KV cache
# - GQA reduces KV heads (faster inference, lower memory)
# - Uses PyTorch scaled_dot_product_attention for efficient kernels
# ====================================================================
class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        assert self.num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.head_dim = embed_dim // num_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * self.head_dim, embed_dim, bias=False)

        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def _repeat_kv(self, x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Repeat KV heads to match query heads for GQA.
        x: (batch, num_kv_heads, seq_len, head_dim) -> (batch, num_heads, seq_len, head_dim)
        """
        if n_rep == 1:
            return x
        b, kv_heads, seq_len, head_dim = x.shape
        x = x[:, :, None, :, :].expand(b, kv_heads, n_rep, seq_len, head_dim)
        return x.reshape(b, kv_heads * n_rep, seq_len, head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Position offset is determined by cached sequence length
        position_offset = past_key_value[0].size(2) if past_key_value is not None else 0
        q, k = apply_rope(q, k, cos, sin, position_offset=position_offset)

        # Append to KV cache
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)

        present_key_value = (k, v) if use_cache else None

        # Expand KV heads for GQA
        k = self._repeat_kv(k, self.num_key_value_groups)
        v = self._repeat_kv(v, self.num_key_value_groups)

        # Efficient attention (uses FlashAttention / memory-efficient kernels when available)
        # For prefill (seq_len > 1) with no explicit mask, use causal optimization.
        # For cached decode (seq_len == 1), no causal mask needed (can attend to all past).
        dropout_p = self.attn_dropout if self.training else 0.0
        if attention_mask is not None:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, dropout_p=dropout_p, is_causal=False
            )
        elif seq_len > 1:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False
            )

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.resid_dropout(self.out_proj(attn_output))
        return output, present_key_value


# ====================================================================
# Transformer Decoder Block (Pre-Norm)
# ====================================================================
class DecoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        self.attention = GroupedQueryAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            dropout=dropout,
        )
        self.ffn = SwiGLU(embed_dim, ffn_hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Pre-norm + attention + residual
        attn_out, present_key_value = self.attention(
            self.norm1(x),
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attn_out

        # Pre-norm + FFN + residual
        x = x + self.ffn(self.norm2(x))
        return x, present_key_value


# ====================================================================
# Improved GPT-3 Model
# ====================================================================
class GPT3Improved(nn.Module):
    """
    GPT-3 style decoder-only Transformer with modern performance upgrades:
    - RMSNorm (instead of LayerNorm)
    - SwiGLU FFN
    - Rotary Position Embeddings (RoPE) with precomputed cache
    - Grouped-Query Attention (GQA) for faster inference / lower memory
    - PyTorch scaled_dot_product_attention (FlashAttention-compatible path)
    - KV cache for fast autoregressive generation
    - Weight tying (token embedding <-> lm_head)
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_hidden_dim: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
        tie_word_embeddings: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                DecoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ffn_hidden_dim=ffn_hidden_dim,
                    num_kv_heads=num_kv_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Weight tying (common in modern LLMs; reduces params and can improve quality)
        if tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        # Precompute RoPE cache
        head_dim = embed_dim // num_heads
        cos, sin = build_rope_cache(head_dim, seq_len, device=torch.device("cpu"), theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        # GPT-2/3 style initialization
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: optional additive/bool mask broadcastable to (batch, 1, q_len, kv_len)
            past_key_values: tuple of (key, value) per layer for KV caching
            use_cache: whether to return updated KV cache

        Returns:
            logits: (batch, seq_len, vocab_size)
            past_key_values (optional): updated cache
        """
        bsz, seq_len = input_ids.shape
        if past_key_values is not None:
            past_len = past_key_values[0][0].size(2)
        else:
            past_len = 0

        if past_len + seq_len > self.rope_cos.size(0):
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max cached RoPE length {self.rope_cos.size(0)}. "
                "Increase seq_len when constructing the model."
            )

        x = self.drop(self.token_embedding(input_ids))

        # If a 2D padding mask is provided (batch, kv_len), convert to attention mask.
        # Expect 1 for tokens to keep, 0 for padding.
        attn_mask = None
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                # Build causal + padding mask
                # attention_mask covers keys (including past)
                kv_len = past_len + seq_len
                if attention_mask.size(1) != kv_len:
                    # If only current tokens provided, left-pad with ones for past
                    if attention_mask.size(1) == seq_len and past_len > 0:
                        past_ones = torch.ones((bsz, past_len), device=attention_mask.device, dtype=attention_mask.dtype)
                        attention_mask = torch.cat([past_ones, attention_mask], dim=1)
                    else:
                        raise ValueError("attention_mask length must match total key/value length")
                # causal mask for the query positions
                causal = torch.ones((seq_len, kv_len), device=input_ids.device, dtype=torch.bool).tril(diagonal=past_len)
                mask = attention_mask[:, None, None, :].bool() & causal[None, None, :, :]
                # SDPA expects float mask with -inf for masked positions or bool mask (True=keep) depending version.
                # Use float mask for broad compatibility.
                attn_mask = torch.zeros(mask.shape, device=input_ids.device, dtype=x.dtype)
                attn_mask = attn_mask.masked_fill(~mask, float("-inf"))
            else:
                attn_mask = attention_mask

        cos = self.rope_cos.to(device=x.device, dtype=x.dtype)
        sin = self.rope_sin.to(device=x.device, dtype=x.dtype)

        next_cache = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, present_kv = layer(
                x,
                cos=cos,
                sin=sin,
                attention_mask=attn_mask,
                past_key_value=past_kv,
                use_cache=use_cache,
            )
            if use_cache:
                next_cache.append(present_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        if use_cache:
            return logits, tuple(next_cache)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with KV cache.

        Returns only the newly generated tokens.
        """
        self.eval()
        generated = input_ids
        past_key_values = None

        for _ in range(max_new_tokens):
            # Use full prompt on first step, then only the last token with cache
            if past_key_values is None:
                model_input = generated[:, -self.seq_len :]
            else:
                model_input = generated[:, -1:]

            outputs = self.forward(model_input, past_key_values=past_key_values, use_cache=True)
            logits, past_key_values = outputs

            next_logits = logits[:, -1, :]
            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature

                # Top-k filtering
                if top_k is not None and top_k > 0:
                    top_k_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    cutoff = top_k_vals[..., -1, None]
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

                # Top-p (nucleus) filtering
                if top_p is not None and 0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    # Remove tokens with cumulative prob above threshold (keep first above)
                    remove = cumulative_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    next_logits = torch.full_like(next_logits, float("-inf"))
                    next_logits.scatter_(1, sorted_indices, sorted_logits)

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=-1)

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

        return generated[:, input_ids.size(1) :]


# ====================================================================
# Example configuration (GPT-3 125M-like, small enough to experiment)
# ====================================================================
def build_small_model() -> GPT3Improved:
    return GPT3Improved(
        vocab_size=50257,
        seq_len=1024,
        embed_dim=768,
        num_heads=12,
        num_kv_heads=4,      # GQA: 12 query heads, 4 KV heads
        num_layers=12,
        ffn_hidden_dim=3072,  # ~4x embed_dim (SwiGLU)
        dropout=0.0,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )


if __name__ == "__main__":
    # Quick sanity check (small config to run on CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPT3Improved(
        vocab_size=3200,
        seq_len=256,
        embed_dim=256,
        num_heads=8,
        num_kv_heads=2,   # GQA
        num_layers=4,
        ffn_hidden_dim=1024,
        dropout=0.0,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Forward pass
    x = torch.randint(0, 3200, (2, 32), device=device)
    logits = model(x)
    print(f"Input shape:  {tuple(x.shape)}")
    print(f"Logits shape: {tuple(logits.shape)}")

    # Generation with KV cache
    prompt = torch.randint(0, 3200, (1, 8), device=device)
    out = model.generate(prompt, max_new_tokens=16, temperature=0.8, top_k=50)
    print(f"Prompt shape:    {tuple(prompt.shape)}")
    print(f"Generated shape: {tuple(out.shape)}")
    print("Sanity check passed.")