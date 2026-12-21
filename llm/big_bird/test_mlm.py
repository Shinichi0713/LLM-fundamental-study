import torch
from bigbird import BigBirdConfig, BigBirdForMaskedLM


def test_mlm():
    cfg = BigBirdConfig(
        vocab_size=30522,
        embed_dim=768,
        num_heads=12,
        num_layers=2,
        block_size=64,
        num_global_tokens=1,
        num_random=3,
        hidden_dim=3072,
        dropout=0.1,
    )

    model = BigBirdForMaskedLM(cfg)
    torch.manual_seed(42)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 128))

    # Forward pass with MLM head
    output = model(input_ids=input_ids, output_attentions=False, output_hidden_states=False)
    print("MLM Output keys:", output.keys())
    print("Logits shape:", output["logits"].shape)  # Should be (2, 128, 30522) [excluding global token]
    assert output["logits"].shape == (2, 128, 30522), f"Expected (2, 128, 30522) got {output['logits'].shape}"
    print("MLM test passed!")


if __name__ == "__main__":
    test_mlm()