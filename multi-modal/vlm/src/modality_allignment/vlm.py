from __future__ import annotations

from dataclasses import asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .alignment import ContrastiveAlignmentLoss, CrossModalAligner, ModalityProjector
except ImportError:
    from alignment import ContrastiveAlignmentLoss, CrossModalAligner, ModalityProjector
try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig
try:
    from .text_encoder import TextEncoder
except ImportError:
    from text_encoder import TextEncoder
try:
    from .vision_encoder import VisionEncoder
except ImportError:
    from vision_encoder import VisionEncoder


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with optional prefix-causal masking."""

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
            attn_mask: [T, T] boolean where True means "allowed to attend".
        """
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            # attn_mask: True = allowed.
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


class MultimodalDecoder(nn.Module):
    """Causal language decoder that accepts visual prefix tokens.

    The decoder is intentionally simple: it models p(text | image) by
    concatenating projected visual tokens and text tokens, then applying a
    prefix-causal attention mask.
    """

    def __init__(self, config: VLMConfig):
        super().__init__()
        self.config = config
        width = config.decoder_width

        self.token_embed = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
        self.pos_embed = nn.Embedding(config.vision_seq_len + config.max_text_length, width)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    width=width,
                    heads=config.decoder_heads,
                    mlp_ratio=config.decoder_mlp_ratio,
                    dropout=config.dropout,
                    eps=config.layer_norm_eps,
                )
                for _ in range(config.decoder_layers)
            ]
        )
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(width, config.vocab_size, bias=False)

        # Weight tying is a common parameter-saving choice.
        self.lm_head.weight = self.token_embed.weight
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        if self.token_embed.padding_idx is not None:
            nn.init.zeros_(self.token_embed.weight[self.token_embed.padding_idx])
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

    def build_prefix_causal_mask(self, num_prefix_tokens: int, num_text_tokens: int, device: torch.device) -> torch.Tensor:
        """Build mask where prefix tokens are bidirectional and text is causal.

        Returns:
            mask: [T, T] bool, True = allowed.
        """
        total = num_prefix_tokens + num_text_tokens
        mask = torch.zeros(total, total, dtype=torch.bool, device=device)

        # Prefix (visual) tokens can attend to all prefix tokens.
        if num_prefix_tokens > 0:
            mask[:num_prefix_tokens, :num_prefix_tokens] = True

        # Text tokens can attend to all prefix tokens and to previous text tokens.
        for i in range(num_text_tokens):
            t = num_prefix_tokens + i
            if num_prefix_tokens > 0:
                mask[t, :num_prefix_tokens] = True
            mask[t, num_prefix_tokens : t + 1] = True

        return mask

    def forward(
        self,
        visual_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            visual_tokens: [B, Nv, D]
            input_ids: [B, Lt] token ids (teacher-forcing input)
            attention_mask: [B, Lt], 1 for valid tokens.
        Returns:
            logits: [B, Lt, vocab_size] for text positions.
        """
        bsz, n_visual, _ = visual_tokens.shape
        seq_len = input_ids.size(1)
        if n_visual + seq_len > self.pos_embed.num_embeddings:
            raise ValueError("visual prefix + text length exceeds decoder positional capacity")

        text_emb = self.token_embed(input_ids)
        x = torch.cat([visual_tokens, text_emb], dim=1)

        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0).expand(bsz, -1)
        x = x + self.pos_embed(pos)
        x = self.drop(x)

        attn_mask = self.build_prefix_causal_mask(n_visual, seq_len, x.device)

        # If padding exists in text, prevent all tokens from attending to padded text positions.
        if attention_mask is not None:
            pad = attention_mask == 0
            if pad.any():
                # attn_mask is [T, T]; disallow attending to padded text columns.
                padded_cols = torch.zeros(x.size(1), dtype=torch.bool, device=x.device)
                padded_cols[n_visual:] = pad.any(dim=0) if False else False
                # Per-sample padding is ideal, but for simplicity we use a conservative
                # batch-level rule only when padding is identical across samples.
                # Otherwise we keep the causal mask and rely on loss masking.
                same_pad = torch.all(pad == pad[:1])
                if same_pad:
                    padded_cols[n_visual:] = pad[0]
                    attn_mask[:, padded_cols] = False

        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)

        x = self.norm(x)
        text_hidden = x[:, n_visual:, :]
        logits = self.lm_head(text_hidden)
        return logits


class ModalityAlignedVLM(nn.Module):
    """Vision-Language Model with explicit modality alignment.

    Alignment mechanisms included:
    1. Token-level projection alignment:
       Vision patch tokens are projected into decoder embedding space.
    2. Global contrastive alignment:
       Pooled image/text embeddings are aligned with symmetric InfoNCE loss.
    3. Token-level cross-modal alignment:
       Text tokens can attend to projected visual tokens via cross-attention.

    The aligned visual tokens are then used as a prefix for causal language
    generation, enabling image-conditioned text generation.
    """

    def __init__(self, config: Optional[VLMConfig] = None):
        super().__init__()
        self.config = config or VLMConfig()

        self.vision_encoder = VisionEncoder(self.config)
        self.text_encoder = TextEncoder(self.config)

        # Project vision encoder outputs into decoder/model space.
        self.vision_projector = ModalityProjector(
            input_dim=self.config.vision_width,
            output_dim=self.config.decoder_width,
            config=self.config,
        )

        # Optional projection for text side when dimensions differ.
        if self.config.text_width != self.config.decoder_width:
            self.text_to_decoder = nn.Linear(self.config.text_width, self.config.decoder_width)
        else:
            self.text_to_decoder = nn.Identity()

        # Global contrastive alignment operates in decoder space.
        self.contrastive_aligner = ContrastiveAlignmentLoss(
            embed_dim=self.config.decoder_width,
            config=self.config,
        )

        # Token-level cross-modal alignment (text queries over visual tokens).
        self.cross_modal_aligner = CrossModalAligner(self.config)

        self.decoder = MultimodalDecoder(self.config)

    def encode_image(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode image and project it into the language/model space."""
        vision_tokens, vision_pooled = self.vision_encoder(images)
        projected_tokens = self.vision_projector(vision_tokens)
        projected_pooled = self.vision_projector(vision_pooled)
        return {
            "vision_tokens": vision_tokens,
            "vision_pooled": vision_pooled,
            "projected_tokens": projected_tokens,
            "projected_pooled": projected_pooled,
        }

    def encode_text(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> dict[str, torch.Tensor]:
        """Encode text for alignment and conditioning."""
        text_tokens, text_pooled, mask = self.text_encoder(input_ids, attention_mask=attention_mask)
        projected_text_tokens = self.text_to_decoder(text_tokens)
        projected_text_pooled = self.text_to_decoder(text_pooled)
        return {
            "text_tokens": text_tokens,
            "text_pooled": text_pooled,
            "text_mask": mask,
            "projected_text_tokens": projected_text_tokens,
            "projected_text_pooled": projected_text_pooled,
        }

    def forward_contrastive(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute global modality alignment loss (CLIP-style ITC).

        This is typically used in an alignment/pretraining stage.
        """
        image_out = self.encode_image(images)
        text_out = self.encode_text(input_ids, attention_mask=attention_mask)

        loss, metrics = self.contrastive_aligner(
            image_features=image_out["projected_pooled"],
            text_features=text_out["projected_text_pooled"],
        )
        return {
            "loss": loss,
            "image_embedding": F.normalize(image_out["projected_pooled"], dim=-1),
            "text_embedding": F.normalize(text_out["projected_text_pooled"], dim=-1),
            **metrics,
        }

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cross_modal_aligner: bool = True,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | dict]:
        """Image-conditioned language modeling forward pass.

        Args:
            images: [B, 3, H, W]
            input_ids: [B, Lt] decoder input tokens (e.g., BOS + prompt/answer tokens)
            attention_mask: [B, Lt]
            labels: [B, Lt] target tokens. Positions with -100 are ignored.
            use_cross_modal_aligner: whether to apply token-level cross-attention alignment.
        Returns:
            dict containing logits, optional losses, and alignment artifacts.
        """
        image_out = self.encode_image(images)
        visual_tokens = image_out["projected_tokens"]

        alignment_maps: list[torch.Tensor] = []
        aligned_text_tokens = None
        if use_cross_modal_aligner:
            text_out = self.encode_text(input_ids, attention_mask=attention_mask)
            aligned_text_tokens, alignment_maps = self.cross_modal_aligner(
                text_tokens=text_out["projected_text_tokens"],
                visual_tokens=visual_tokens,
            )
            # The aligned text representation can be used as an auxiliary feature.
            # For a simple LM decoder, we keep visual prefix alignment as the main path.
            # The returned aligned_text_tokens can be used by downstream heads.

        logits = self.decoder(
            visual_tokens=visual_tokens,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        output: dict[str, torch.Tensor | list[torch.Tensor] | dict] = {
            "logits": logits,
            "projected_visual_tokens": visual_tokens,
            "alignment_maps": alignment_maps,
            "config": asdict(self.config),
        }
        if aligned_text_tokens is not None:
            output["aligned_text_tokens"] = aligned_text_tokens

        if labels is not None:
            # Standard causal LM shift: predict token t+1 from token t.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            output["loss"] = lm_loss
            output["lm_loss"] = lm_loss.detach()

        return output

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Simple greedy generation conditioned on an image prefix.

        Args:
            images: [B, 3, H, W]
            input_ids: [B, Lt] prompt tokens, usually starting with BOS.
            max_new_tokens: number of tokens to generate.
            eos_token_id: optional stop token.
        Returns:
            generated token ids [B, Lt + generated]
        """
        self.eval()
        eos_token_id = self.config.eos_token_id if eos_token_id is None else eos_token_id

        generated = input_ids
        for _ in range(max_new_tokens):
            # Keep only the last max_text_length tokens for the decoder.
            model_input = generated[:, -self.config.max_text_length :]
            outputs = self.forward(images=images, input_ids=model_input, use_cross_modal_aligner=False)
            logits = outputs["logits"]  # type: ignore[assignment]
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

        return generated
