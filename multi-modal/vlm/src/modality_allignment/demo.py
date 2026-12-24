"""Minimal sanity check for the modality-aligned VLM.

Run from this directory:
    python demo.py
"""

from __future__ import annotations

import torch

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig
try:
    from .vlm import ModalityAlignedVLM
except ImportError:
    from vlm import ModalityAlignedVLM


def main() -> None:
    torch.manual_seed(0)

    config = VLMConfig(
        vocab_size=1000,
        max_text_length=32,
        image_size=64,
        vision_patch_size=16,
        vision_width=128,
        vision_layers=2,
        vision_heads=4,
        text_width=128,
        text_layers=2,
        text_heads=4,
        decoder_width=128,
        decoder_layers=2,
        decoder_heads=4,
        projection_type="mlp",
        projection_hidden_dim=256,
        aligner_layers=1,
        aligner_heads=4,
        dropout=0.0,
    )

    model = ModalityAlignedVLM(config)
    model.eval()

    batch_size = 2
    images = torch.randn(batch_size, 3, config.image_size, config.image_size)
    input_ids = torch.randint(3, config.vocab_size, (batch_size, 12))
    attention_mask = torch.ones_like(input_ids)

    # 1) Global contrastive modality alignment (image-text matching space).
    contrastive_out = model.forward_contrastive(images, input_ids, attention_mask)
    print("contrastive_loss:", float(contrastive_out["loss"]))
    print("image_embedding:", tuple(contrastive_out["image_embedding"].shape))
    print("text_embedding:", tuple(contrastive_out["text_embedding"].shape))

    # 2) Image-conditioned language modeling.
    labels = input_ids.clone()
    labels[:, 0] = -100  # ignore first token (common practice)
    lm_out = model(images, input_ids, attention_mask=attention_mask, labels=labels)
    print("logits:", tuple(lm_out["logits"].shape))  # type: ignore[arg-type]
    print("lm_loss:", float(lm_out["loss"]))  # type: ignore[arg-type]
    print("num_alignment_maps:", len(lm_out["alignment_maps"]))  # type: ignore[arg-type]

    # 3) Greedy generation from an image prefix.
    prompt = torch.full((batch_size, 1), config.bos_token_id, dtype=torch.long)
    generated = model.generate(images, prompt, max_new_tokens=8)
    print("generated:", tuple(generated.shape))

    total_params = sum(p.numel() for p in model.parameters())
    print(f"total_params: {total_params:,}")


if __name__ == "__main__":
    main()
