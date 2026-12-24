from __future__ import annotations

from dataclasses import asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig
try:
    from .language_model import CausalLanguageModel
except ImportError:
    from language_model import CausalLanguageModel
try:
    from .mlp_adapter import MLPAdapter
except ImportError:
    from mlp_adapter import MLPAdapter
try:
    from .vision_encoder import VisionEncoder
except ImportError:
    from vision_encoder import VisionEncoder


class MLPAdapterVLM(nn.Module):
    """Vision-Language Model connected by an MLP adapter.

    Architecture (LLaVA-style):
        image -> VisionEncoder -> visual tokens
              -> MLPAdapter   -> projected visual tokens (LM embedding space)
              -> CausalLanguageModel (visual prefix + text tokens) -> logits

    The MLP adapter is the modality bridge: it makes visual features look like
    token embeddings that the language model can attend to.
    """

    def __init__(self, config: Optional[VLMConfig] = None):
        super().__init__()
        self.config = config or VLMConfig()

        self.vision_encoder = VisionEncoder(self.config)
        self.adapter = MLPAdapter(self.config)
        self.language_model = CausalLanguageModel(self.config)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode_image(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode an image into LM-space visual tokens.

        Args:
            images: [B, C, H, W]

        Returns:
            dict with:
                vision_tokens:   raw tokens from the vision encoder [B, S, Dv]
                patch_tokens:    raw patch tokens [B, N, Dv]
                visual_tokens:   adapter-projected tokens for the LM [B, N, Dl]
        """
        vision_out = self.vision_encoder(images)
        patch_tokens = vision_out["patch_tokens"]
        visual_tokens = self.adapter(patch_tokens)
        return {
            "vision_tokens": vision_out["tokens"],
            "patch_tokens": patch_tokens,
            "visual_tokens": visual_tokens,
        }

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor | dict]:
        """Compute image-conditioned LM logits (and optional loss).

        Args:
            images: [B, C, H, W]
            input_ids: [B, Lt] input token ids (e.g. BOS + prompt + answer)
            attention_mask: [B, Lt] 1 for valid text tokens, 0 for padding
            labels: [B, Lt] target token ids. Positions with ignore_index are
                excluded from the loss. Typically prompt positions are masked.

        Returns:
            dict containing logits, visual tokens, and optional losses.
        """
        image_out = self.encode_image(images)
        visual_tokens = image_out["visual_tokens"]

        logits = self.language_model(
            input_ids=input_ids,
            visual_tokens=visual_tokens,
            attention_mask=attention_mask,
        )

        output: dict[str, torch.Tensor | dict] = {
            "logits": logits,
            "visual_tokens": visual_tokens,
            "config": asdict(self.config),
        }

        if labels is not None:
            # Causal LM shift: predict next token.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=self.config.ignore_index,
            )
            output["loss"] = loss
            output["lm_loss"] = loss.detach()

        return output

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy generation conditioned on image + prompt tokens.

        Args:
            images: [B, C, H, W]
            input_ids: [B, Lt] prompt token ids (usually starting with BOS)
            max_new_tokens: number of tokens to generate
            eos_token_id: stop token id (defaults to config.eos_token_id)

        Returns:
            generated token ids with shape [B, Lt + num_generated]
        """
        self.eval()
        eos_token_id = self.config.eos_token_id if eos_token_id is None else eos_token_id

        generated = input_ids
        for _ in range(max_new_tokens):
            model_input = generated[:, -self.config.max_text_length :]
            outputs = self.forward(images=images, input_ids=model_input)
            logits = outputs["logits"]
            assert isinstance(logits, torch.Tensor)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

        return generated
