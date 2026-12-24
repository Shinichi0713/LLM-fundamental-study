from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig


class ModalityProjector(nn.Module):
    """Projects vision features into the language embedding space.

    This is the core alignment mechanism used by LLaVA-style VLMs:
    visual tokens are mapped into the LLM token embedding space so they can be
    consumed as "visual tokens" alongside text tokens.

    Supported modes:
    - linear: a single linear projection
    - mlp:    two-layer MLP projection (stronger alignment capacity)
    """

    def __init__(self, input_dim: int, output_dim: int, config: VLMConfig):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.projection_type = config.projection_type

        if config.projection_type == "linear":
            self.net = nn.Linear(input_dim, output_dim)
        elif config.projection_type == "mlp":
            hidden = config.projection_hidden_dim
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(hidden, output_dim),
            )
        else:
            raise ValueError(f"Unsupported projection_type: {config.projection_type}")

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: [B, N, input_dim] or [B, input_dim]
        Returns:
            projected features with last dim = output_dim
        """
        return self.net(vision_features)


class CrossAttentionBlock(nn.Module):
    """Cross-attention alignment block.

    Query comes from one modality and key/value come from the other modality.
    This makes the query modality attend to relevant information in the other
    modality, producing an aligned representation.
    """

    def __init__(self, query_dim: int, context_dim: int, heads: int, dropout: float, eps: float):
        super().__init__()
        self.q_norm = nn.LayerNorm(query_dim, eps=eps)
        self.ctx_norm = nn.LayerNorm(context_dim, eps=eps)
        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
            kdim=context_dim,
            vdim=context_dim,
        )
        self.dropout = nn.Dropout(dropout)

        self.ff_norm = nn.LayerNorm(query_dim, eps=eps)
        self.ff = nn.Sequential(
            nn.Linear(query_dim, query_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim * 4, query_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        context_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [B, Lq, Dq]
            context: [B, Lc, Dc]
            context_key_padding_mask: [B, Lc], True for positions to ignore.
        Returns:
            aligned_query: [B, Lq, Dq]
            attn_weights:  [B, Lq, Lc] (averaged over heads)
        """
        q = self.q_norm(query)
        ctx = self.ctx_norm(context)
        attn_out, attn_weights = self.attn(
            q,
            ctx,
            ctx,
            key_padding_mask=context_key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        query = query + self.dropout(attn_out)
        query = query + self.ff(self.ff_norm(query))
        return query, attn_weights


class CrossModalAligner(nn.Module):
    """Token-level modality alignment via stacked cross-attention.

    Given text tokens and projected visual tokens, this module aligns text
    representations to visual evidence by letting text queries attend to image
    tokens. The result is a text representation grounded in the image.

    This is useful for:
    - visual question answering
    - image-conditioned reasoning
    - reducing modality gap at token granularity
    """

    def __init__(self, config: VLMConfig, query_dim: Optional[int] = None, context_dim: Optional[int] = None):
        super().__init__()
        query_dim = config.decoder_width if query_dim is None else query_dim
        context_dim = config.decoder_width if context_dim is None else context_dim
        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    query_dim=query_dim,
                    context_dim=context_dim,
                    heads=config.aligner_heads,
                    dropout=config.dropout,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.aligner_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(query_dim, eps=config.layer_norm_eps)

    def forward(
        self,
        text_tokens: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            text_tokens: [B, Lt, D_text]
            visual_tokens: [B, Lv, D_visual] (already projected to decoder space)
            visual_key_padding_mask: [B, Lv], True for ignored visual tokens.
        Returns:
            aligned_text_tokens: [B, Lt, D_text]
            attention_maps: list of [B, Lt, Lv]
        """
        x = text_tokens
        attention_maps: list[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, visual_tokens, context_key_padding_mask=visual_key_padding_mask)
            attention_maps.append(attn)
        return self.output_norm(x), attention_maps


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean-pool over sequence dimension with an optional boolean mask."""
    if x.dim() != 3:
        raise ValueError("x must have shape [B, L, D]")
    if mask is None:
        return x.mean(dim=1)
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom


def compute_itc_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: float | torch.Tensor = 0.07,
) -> torch.Tensor:
    """Symmetric image-text contrastive (ITC) loss.

    This aligns global image and text representations in a shared embedding space.
    Matching pairs are pushed together; non-matching pairs are pushed apart.

    Args:
        image_embeddings: [B, D] (preferably L2-normalized)
        text_embeddings:  [B, D] (preferably L2-normalized)
        temperature: scalar or tensor temperature. Smaller values sharpen logits.
    Returns:
        Scalar loss.
    """
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError("image_embeddings and text_embeddings must have the same shape")
    if image_embeddings.dim() != 2:
        raise ValueError("embeddings must have shape [B, D]")

    if isinstance(temperature, torch.Tensor):
        temp = temperature.clamp(min=1e-4)
    else:
        temp = max(float(temperature), 1e-4)

    logits = image_embeddings @ text_embeddings.t()
    logits = logits / temp

    targets = torch.arange(logits.size(0), device=logits.device)
    loss_i2t = F.cross_entropy(logits, targets)
    loss_t2i = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_i2t + loss_t2i)


class ContrastiveAlignmentLoss(nn.Module):
    """CLIP-style contrastive alignment module.

    The module optionally learns a temperature parameter and applies projection
    heads before computing symmetric InfoNCE loss.

    This represents *global* modality alignment: whole image <-> whole caption.
    """

    def __init__(self, embed_dim: int, config: VLMConfig):
        super().__init__()
        self.image_proj = nn.Linear(embed_dim, embed_dim)
        self.text_proj = nn.Linear(embed_dim, embed_dim)

        if config.learnable_temperature:
            # CLIP initializes logit_scale as log(1/0.07).
            init = math.log(1.0 / max(config.contrastive_temperature, 1e-4))
            self.logit_scale = nn.Parameter(torch.tensor(init))
            self.fixed_temperature = None
        else:
            self.register_parameter("logit_scale", None)
            self.fixed_temperature = config.contrastive_temperature

    @property
    def temperature(self) -> torch.Tensor:
        if self.logit_scale is None:
            # type: ignore[return-value]
            return torch.tensor(self.fixed_temperature)
        # Clamp for numerical stability (similar to CLIP practice).
        scale = self.logit_scale.exp().clamp(max=100.0)
        return 1.0 / scale

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Args:
            image_features: [B, D] or [B, N, D]
            text_features:  [B, D] or [B, L, D]
            image_mask: optional [B, N] boolean mask
            text_mask:  optional [B, L] boolean mask
        Returns:
            loss: scalar
            metrics: dict with temperature/logit_scale for logging
        """
        if image_features.dim() == 3:
            image_features = _masked_mean(image_features, image_mask)
        if text_features.dim() == 3:
            text_features = _masked_mean(text_features, text_mask)

        image_z = F.normalize(self.image_proj(image_features), dim=-1)
        text_z = F.normalize(self.text_proj(text_features), dim=-1)

        temp = self.temperature.to(image_z.device)
        loss = compute_itc_loss(image_z, text_z, temperature=temp)

        metrics = {
            "contrastive_loss": loss.detach(),
            "temperature": temp.detach(),
        }
        return loss, metrics
