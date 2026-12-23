"""
Simple inference API server for GPT3Improved.

Endpoints:
- GET  /health
- POST /generate

Run:
  python serve_api.py --checkpoint checkpoint_gpt3_improved.pt --host 0.0.0.0 --port 8000

Example request:
  curl -X POST http://localhost:8000/generate ^
    -H "Content-Type: application/json" ^
    -d "{\"prompt\":\"Once upon a time\",\"max_new_tokens\":64,\"temperature\":0.8,\"top_k\":50}"

Dependencies:
  pip install fastapi uvicorn torch tiktoken
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gpt3_improved import GPT3Improved


# ====================================================================
# Request / Response schemas
# ====================================================================
class GenerateRequest(BaseModel):
    prompt: Optional[str] = Field(default=None, description="Text prompt (requires tokenizer)")
    prompt_ids: Optional[List[int]] = Field(default=None, description="Prompt token IDs (alternative to prompt)")
    max_new_tokens: int = Field(default=100, ge=1, le=2048)
    temperature: float = Field(default=0.8, ge=0.0)
    top_k: Optional[int] = Field(default=50, ge=1)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    eos_token_id: Optional[int] = None
    seed: Optional[int] = None
    return_ids: bool = False


class GenerateResponse(BaseModel):
    prompt: str
    generated_text: Optional[str] = None
    generated_ids: List[int]
    full_text: Optional[str] = None
    usage: Dict[str, int]


# ====================================================================
# Model / tokenizer loading
# ====================================================================
def load_checkpoint(checkpoint_path: str, device: torch.device) -> dict:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Invalid checkpoint format: expected dict with 'model_state_dict'")
    return ckpt


def build_model_from_checkpoint(ckpt: dict, device: torch.device, args: argparse.Namespace) -> GPT3Improved:
    cfg = ckpt.get("config", {})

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
        dropout=0.0,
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
    """Return (encode, decode) functions. Either/both may be None."""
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


# ====================================================================
# App factory
# ====================================================================
def create_app(model: GPT3Improved, encode_fn, decode_fn, device: torch.device) -> FastAPI:
    app = FastAPI(title="GPT3Improved Inference API", version="1.0.0")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "device": str(device),
            "model_params": sum(p.numel() for p in model.parameters()),
            "seq_len": model.seq_len,
            "vocab_size": model.vocab_size,
        }

    @torch.no_grad()
    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest) -> GenerateResponse:
        if req.prompt_ids is None and req.prompt is None:
            raise HTTPException(status_code=400, detail="Either 'prompt' or 'prompt_ids' is required")

        if req.prompt_ids is not None:
            prompt_ids = list(req.prompt_ids)
            prompt_text = req.prompt or ""
        else:
            if encode_fn is None:
                raise HTTPException(
                    status_code=400,
                    detail="Text prompt requires a tokenizer. Send 'prompt_ids' or start server with a tokenizer.",
                )
            prompt_text = req.prompt or ""
            prompt_ids = encode_fn(prompt_text)

        if len(prompt_ids) == 0:
            raise HTTPException(status_code=400, detail="Prompt is empty after encoding")

        # Trim prompt to context window
        max_prompt_len = max(1, model.seq_len - 1)
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        if req.seed is not None:
            torch.manual_seed(req.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(req.seed)

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            eos_token_id=req.eos_token_id,
        )
        generated_ids = out[0].detach().cpu().tolist()

        generated_text = decode_fn(generated_ids) if decode_fn is not None else None
        full_text = (prompt_text + generated_text) if (decode_fn is not None and req.prompt is not None) else None

        return GenerateResponse(
            prompt=prompt_text,
            generated_text=generated_text,
            generated_ids=generated_ids if req.return_ids else generated_ids,
            full_text=full_text,
            usage={
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(generated_ids),
                "total_tokens": len(prompt_ids) + len(generated_ids),
            },
        )

    return app


# ====================================================================
# CLI / main
# ====================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Serve GPT3Improved inference API")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt)")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)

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

    device = torch.device(args.device)
    print(f"Using device: {device}")

    ckpt = load_checkpoint(args.checkpoint, device)
    model = build_model_from_checkpoint(ckpt, device, args)
    encode_fn, decode_fn = build_tokenizer(args)

    app = create_app(model, encode_fn, decode_fn, device)

    # Import uvicorn only when actually serving
    try:
        import uvicorn
    except ImportError as e:
        raise SystemExit("uvicorn is required to run the API server. Install with: pip install uvicorn") from e

    uvicorn.run(app, host=args.host, port=args.port)


# Expose `app` for `uvicorn serve_api:app` style usage when env vars are set.
# Example:
#   set GPT_CHECKPOINT=checkpoint_gpt3_improved.pt
#   uvicorn serve_api:app --host 0.0.0.0 --port 8000
_checkpoint_env = os.environ.get("GPT_CHECKPOINT")
if _checkpoint_env:
    _device = torch.device(os.environ.get("GPT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    _args = build_arg_parser().parse_args(
        ["--checkpoint", _checkpoint_env,
         "--tokenizer", os.environ.get("GPT_TOKENIZER", "tiktoken"),
         "--tiktoken-encoding", os.environ.get("GPT_TIKTOKEN_ENCODING", "gpt2"),
         "--hf-tokenizer-name", os.environ.get("GPT_HF_TOKENIZER", "gpt2"),
         "--device", str(_device)]
    )
    _ckpt = load_checkpoint(_checkpoint_env, _device)
    _model = build_model_from_checkpoint(_ckpt, _device, _args)
    _encode_fn, _decode_fn = build_tokenizer(_args)
    app = create_app(_model, _encode_fn, _decode_fn, _device)
else:
    app = None  # created in main() when run as script