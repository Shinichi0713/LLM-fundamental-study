from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VLMConfig:
    """Configuration for an MLP-adapter based VLM.

    The model follows a LLaVA-style design:
    1. A vision encoder extracts image patch features.
    2. An MLP adapter projects visual features into the LM embedding space.
    3. A causal language model generates text conditioned on visual tokens.
    """

    # Image / vision encoder
    image_size: int = 224
    in_channels: int = 3
    patch_size: int = 16
    vision_width: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    vision_mlp_ratio: float = 4.0
    use_cls_token: bool = False

    # Language model
    vocab_size: int = 32000
    max_text_length: int = 256
    lm_width: int = 768
    lm_layers: int = 12
    lm_heads: int = 12
    lm_mlp_ratio: float = 4.0
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    ignore_index: int = -100

    # MLP adapter
    adapter_hidden_dim: int = 3072
    adapter_dropout: float = 0.0

    # Common
    dropout: float = 0.0
    layer_norm_eps: float = 1e-5

    @property
    def num_patches(self) -> int:
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        grid = self.image_size // self.patch_size
        return grid * grid

    @property
    def vision_seq_len(self) -> int:
        # +1 for CLS token when enabled.
        return self.num_patches + (1 if self.use_cls_token else 0)

    @property
    def max_total_seq_len(self) -> int:
        return self.vision_seq_len + self.max_text_length
