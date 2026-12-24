"""Minimal sanity check for the MLP-adapter VLM.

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
    from .vlm import MLPAdapterVLM
except ImportError:
    from vlm import MLPAdapterVLM


def main() -> None:
    torch.manual_seed(0)

    config = VLMConfig(
        image_size=64,
        patch_size=16,
        in_channels=3,
        vision_width=128,
        vision_layers=2,
        vision_heads=4,
        vocab_size=1000,
        max_text_length=32,
        lm_width=128,
        lm_layers=2,
        lm_heads=4,
        adapter_hidden_dim=256,
        dropout=0.0,
        adapter_dropout=0.0,
    )

    model = MLPAdapterVLM(config)
    model.eval()

    batch_size = 2
    images = torch.randn(batch_size, 3, config.image_size, config.image_size)
    input_ids = torch.randint(3, config.vocab_size, (batch_size, 12))
    attention_mask = torch.ones_like(input_ids)

    # 1) Encode image into visual prefix tokens.
    image_out = model.encode_image(images)
    print("patch_tokens:", tuple(image_out["patch_tokens"].shape))
    print("visual_tokens:", tuple(image_out["visual_tokens"].shape))

    # 2) Image-conditioned language modeling.
    labels = input_ids.clone()
    labels[:, :6] = config.ignore_index  # mask prompt part; compute loss on answer part
    out = model(images=images, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    logits = out["logits"]
    loss = out["loss"]
    assert isinstance(logits, torch.Tensor)
    assert isinstance(loss, torch.Tensor)
    print("logits:", tuple(logits.shape))
    print("lm_loss:", float(loss))

    # 3) Greedy generation from an image + BOS prompt.
    prompt = torch.full((batch_size, 1), config.bos_token_id, dtype=torch.long)
    generated = model.generate(images=images, input_ids=prompt, max_new_tokens=8)
    print("generated:", tuple(generated.shape))

    total_params = sum(p.numel() for p in model.parameters())
    print(f"total_params: {total_params:,}")


if __name__ == "__main__":
    main()
