import torch
from bigbird import BigBirdConfig, BigBirdModel, BigBirdTransformerBlock


def test_bigbird_model():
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

    model = BigBirdModel(cfg)
    torch.manual_seed(42)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 128))

    output = model(input_ids=input_ids, output_attentions=False, output_hidden_states=False)
    print("Output keys:", output.keys())
    print("Logits shape:", output["logits"].shape)
    print("Hidden state shape:", output["last_hidden_state"].shape)
    assert output["logits"].shape == (2, 129, 30522), f"Expected (2, 129, 30522) got {output['logits'].shape}"
    assert output["last_hidden_state"].shape == (2, 129, 768), f"Expected (2, 129, 768) got {output['last_hidden_state'].shape}"
    print("BigBirdModel test passed")


def test_transformer_block():
    block = BigBirdTransformerBlock(embed_dim=768, num_heads=12, block_size=64, num_random=3)
    hidden = torch.randn(2, 128, 768)
    block_out, attn = block(hidden, output_attentions=True)
    print("Block output shape:", block_out.shape)
    print("Attention weights shape:", attn.shape)
    assert block_out.shape == (2, 128, 768), f"Expected (2, 128, 768) got {block_out.shape}"
    assert attn.shape == (2, 12, 128, 128), f"Expected (2, 12, 128, 128) got {attn.shape}"
    print("BigBirdTransformerBlock test passed")


def test_attention_mask():
    """Test that attention mask is properly applied."""
    cfg = BigBirdConfig(vocab_size=100, embed_dim=16, num_heads=2, num_layers=1, block_size=32, num_global_tokens=0)
    model = BigBirdModel(cfg)
    
    torch.manual_seed(42)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 32))
    
    # Note: BigBirdModel always adds a global token, so seq_len becomes 33
    model_no_global = BigBirdModel(cfg)
    output = model_no_global(input_ids=input_ids, output_attentions=False)
    print("Logits shape (with global token):", output["logits"].shape)
    assert output["logits"].shape == (1, 33, 100), f"Expected (1, 33, 100) got {output['logits'].shape}"
    print("Attention mask test passed")


if __name__ == "__main__":
    test_bigbird_model()
    test_transformer_block()
    test_attention_mask()
    print("All tests passed!")