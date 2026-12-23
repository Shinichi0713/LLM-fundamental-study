"""
Inference script for GPT3Improved.

Supports:
- Loading a checkpoint saved by train_gpt3.py
- Text prompt encoding via tiktoken or Hugging Face tokenizer
- Greedy / temperature / top-k / top-p sampling
- Interactive mode

Examples:
  # Single prompt (tiktoken)
  python infer_gpt3.py --checkpoint checkpoint_gpt3_improved.pt --prompt "Once upon a time" \
      --tokenizer tiktoken --tiktoken-encoding gpt2 --max-new-tokens 100

  # Interactive mode
  python infer_gpt3.py --checkpoint checkpoint_gpt3_improved.pt --interactive \
      --tokenizer tiktoken --tiktoken-encoding gpt2

  # Without tokenizer (uses token IDs as space/comma-separated integers)
  python infer_gpt3.py --checkpoint checkpoint_gpt3_improved.pt --prompt-ids "1,2,3,4" --max-new-tokens 20
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

import torch

from gpt3_improved import GPT3Improved


def load_checkpoint(checkpoint_path: str, device: torch.device) -> dict:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Invalid checkpoint format: expected dict with 'model_state_dict'")
    return ckpt


def build_model_from_checkpoint(ckpt: dict, device: torch.device, args: argparse.Namespace) -> GPT3Improved:
    cfg = ckpt.get("config", {})

    # CLI args override checkpoint config when explicitly provided
    def pick(name: str, ckpt_key: str, default):
        cli_val = getattr(args, name, None)
        if cli_val is not None:
            return cli_val
        return cfg.get(ckpt_key, default)

    model = GPT3Improved(
        vocab_size=pick("vocab_size", "vocab_size", 3200),
        seq_len=pick("seq_len", "seq_len", 256),
        embed_dim=pick("embed_dim", "embed_dim", 512),
        num_heads=pick("num_heads", "num_heads", 8),
        num_kv_heads=pick("num_kv_heads", "num_kv_heads", None),
        num_layers=pick("num_layers", "num_layers", 8),
        ffn_hidden_dim=pick("ffn_hidden_dim", "ffn_hidden_dim", 2048),
        dropout=0.0,  # no dropout at inference
        rope_theta=pick("rope_theta", "rope_theta", 10000.0),
        tie_word_embeddings=cfg.get("tie_word_embeddings", True),
    ).to(device)

    state = ckpt["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] Missing keys when loading checkpoint: {missing}")
    if unexpected:
        print(f"[warn] Unexpected keys when loading checkpoint: {unexpected}")

    model.eval()
    return model


def build_tokenizer(args: argparse.Namespace):
    """Return (encode, decode) functions. decode may be None."""
    if args.tokenizer == "none":
        return None, None

    if args.tokenizer == "tiktoken":
        try:
            import tiktoken
        except ImportError as e:
            raise SystemExit("tiktoken is required. Install with: pip install tiktoken") from e

        enc = tiktoken.get_encoding(args.tiktoken_encoding)

        def encode(text: str) -> List[int]:
            return enc.encode_ordinary(text)

        def decode(ids: List[int]) -> str:
            return enc.decode(ids)

        return encode, decode

    if args.tokenizer == "hf":
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise SystemExit("transformers is required. Install with: pip install transformers") from e

        tok = AutoTokenizer.from_pretrained(args.hf_tokenizer_name, use_fast=True)

        def encode(text: str) -> List[int]:
            return tok.encode(text, add_special_tokens=False)

        def decode(ids: List[int]) -> str:
            return tok.decode(ids, skip_special_tokens=True)

        return encode, decode

    raise SystemExit(f"Unknown tokenizer: {args.tokenizer}")


def parse_prompt_ids(text: str) -> List[int]:
    # Accept "1,2,3" or "1 2 3"
    parts = text.replace(",", " ").split()
    return [int(p) for p in parts if p.strip()]


@torch.no_grad()
def generate_text(
    model: GPT3Improved,
    prompt_ids: List[int],
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    eos_token_id: Optional[int],
) -> List[int]:
    if len(prompt_ids) == 0:
        raise ValueError("Prompt is empty. Provide --prompt/--prompt-ids or input text.")

    # Trim prompt to model context window (leave room for generation)
    max_prompt_len = max(1, model.seq_len - 1)
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_token_id,
    )
    return out[0].detach().cpu().tolist()


def format_output(prompt: str, generated_ids: List[int], decode_fn, show_ids: bool) -> str:
    parts = []
    if decode_fn is not None:
        generated_text = decode_fn(generated_ids)
        parts.append("=== Generated ===")
        parts.append(prompt + generated_text)
    else:
        parts.append("=== Generated Token IDs ===")
        parts.append(" ".join(str(x) for x in generated_ids))

    if show_ids:
        parts.append("\n=== Generated IDs ===")
        parts.append(" ".join(str(x) for x in generated_ids))

    return "\n".join(parts)


def run_once(args: argparse.Namespace, model: GPT3Improved, encode_fn, decode_fn, device: torch.device, prompt_text: Optional[str] = None) -> None:
    if prompt_text is None:
        prompt_text = args.prompt

    if args.prompt_ids is not None:
        prompt_ids = parse_prompt_ids(args.prompt_ids)
        prompt_for_display = ""
    else:
        if prompt_text is None:
            raise SystemExit("Provide --prompt, --prompt-ids, or use --interactive")
        if encode_fn is None:
            raise SystemExit("Text prompt requires a tokenizer. Use --tokenizer tiktoken/hf, or pass --prompt-ids.")
        prompt_ids = encode_fn(prompt_text)
        prompt_for_display = prompt_text

    generated_ids = generate_text(
        model=model,
        prompt_ids=prompt_ids,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=args.eos_token_id,
    )

    print(format_output(prompt_for_display, generated_ids, decode_fn, show_ids=args.show_ids))


def interactive_loop(args: argparse.Namespace, model: GPT3Improved, encode_fn, decode_fn, device: torch.device) -> None:
    print("Interactive mode. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            prompt = input("\nPrompt> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        prompt = prompt.rstrip("\n")
        if prompt.strip().lower() in {"exit", "quit"}:
            print("Bye.")
            break
        if not prompt.strip():
            continue

        try:
            run_once(args, model, encode_fn, decode_fn, device, prompt_text=prompt)
        except Exception as e:
            print(f"[error] {e}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inference for GPT3Improved")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt)")
    p.add_argument("--prompt", type=str, default=None, help="Text prompt")
    p.add_argument("--prompt-ids", type=str, default=None, help="Prompt as token IDs (comma/space separated)")
    p.add_argument("--interactive", action="store_true", help="Interactive prompt loop")

    # Generation params
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--eos-token-id", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show-ids", action="store_true", help="Also print generated token IDs")

    # Tokenizer
    p.add_argument("--tokenizer", choices=["tiktoken", "hf", "none"], default="tiktoken")
    p.add_argument("--tiktoken-encoding", type=str, default="gpt2")
    p.add_argument("--hf-tokenizer-name", type=str, default="gpt2")

    # Runtime / optional model overrides
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--num-heads", type=int, default=None)
    p.add_argument("--num-kv-heads", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--ffn-hidden-dim", type=int, default=None)
    p.add_argument("--rope-theta", type=float, default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    print(f"Using device: {device}")

    ckpt = load_checkpoint(args.checkpoint, device)
    model = build_model_from_checkpoint(ckpt, device, args)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    if "config" in ckpt:
        # Show a compact view of key config values
        cfg = ckpt["config"]
        keys = ["vocab_size", "seq_len", "embed_dim", "num_heads", "num_kv_heads", "num_layers", "ffn_hidden_dim"]
        summary = {k: cfg.get(k) for k in keys if k in cfg}
        if summary:
            print(f"Checkpoint config: {json.dumps(summary, ensure_ascii=False)}")

    encode_fn, decode_fn = build_tokenizer(args)

    if args.interactive:
        interactive_loop(args, model, encode_fn, decode_fn, device)
    else:
        run_once(args, model, encode_fn, decode_fn, device)


if __name__ == "__main__":
    main()
