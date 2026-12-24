from __future__ import annotations

import torch
import torch.nn as nn

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig


class MLPAdapter(nn.Module):
    """Projects vision encoder features into the LM embedding space.

    This is the LLaVA-style connector: a small MLP that maps each visual token
    from vision_width to lm_width so the tokens can be used as a visual prefix
    in the language model.

    Architecture:
        Linear(vision_width, adapter_hidden_dim)
        -> GELU
        -> Linear(adapter_hidden_dim, lm_width)
    """

    def __init__(self, config: VLMConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Sequential(
            nn.Linear(config.vision_width, config.adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.adapter_dropout),
            nn.Linear(config.adapter_hidden_dim, config.lm_width),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, visual_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_features: [B, N, vision_width] or [B, vision_width]

        Returns:
            Projected visual tokens with last dim = lm_width.
        """
        if visual_features.dim() not in (2, 3):
            raise ValueError("visual_features must have shape [B, D] or [B, N, D]")
        if visual_features.size(-1) != self.config.vision_width:
            raise ValueError(
                f"Expected visual feature dim {self.config.vision_width}, got {visual_features.size(-1)}"
            )
        return self.proj(visual_features)
