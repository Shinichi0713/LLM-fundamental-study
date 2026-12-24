from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class VLMConfig:
    """Configuration for the modality-aligned VLM.

    The design intentionally separates three concerns:
    1. Vision encoding
    2. Language encoding / decoding
    3. Modality alignment (projection + contrastive + cross-attention)
    """

    # Image
    image_size: int = 224
    in_channels: int = 3
    vision_patch_size: int = 16
    vision_width: int = 512
    vision_layers: int = 8
    vision_heads: int = 8
    vision_mlp_ratio: float = 4.0

    # Text encoder (used for contrastive alignment / conditioning)
    vocab_size: int = 32000
    max_text_length: int = 64
    text_width: int = 512
    text_layers: int = 6
    text_heads: int = 8
    text_mlp_ratio: float = 4.0
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # Language decoder (multimodal generation)
    decoder_width: int = 512
    decoder_layers: int = 6
    decoder_heads: int = 8
    decoder_mlp_ratio: float = 4.0
    max_decode_length: int = 64

    # Modality alignment
    projection_type: Literal["linear", "mlp"] = "mlp"
    projection_hidden_dim: int = 1024
    aligner_layers: int = 2
    aligner_heads: int = 8
    contrastive_temperature: float = 0.07
    learnable_temperature: bool = True

    # Common
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5

    @property
    def vision_num_patches(self) -> int:
        if self.image_size % self.vision_patch_size != 0:
            raise ValueError("image_size must be divisible by vision_patch_size")
        grid = self.image_size // self.vision_patch_size
        return grid * grid

    @property
    def vision_seq_len(self) -> int:
        # +1 for CLS token
        return self.vision_num_patches + 1
