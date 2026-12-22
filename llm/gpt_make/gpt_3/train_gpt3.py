import math
import os
import random
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from gpt3_improved import GPT3Improved


# ====================================================================
# Config
# ====================================================================
@dataclass
class TrainConfig:
    # Data
    vocab_size: int = 3200
    seq_len: int = 256
    num_train_samples: int = 20000
    num_val_samples: int = 1000

    # Model (small default for local training)
    embed_dim: int = 512
    num_heads: int = 8
    num_kv_heads: int = 2  # GQA
    num_layers: int = 8
    ffn_hidden_dim: int = 2048
    dropout: float = 0.0
    rope_theta: float = 10000.0

    # Training
    batch_size: int = 8
    grad_accum_steps: int = 4
    max_epochs: int = 3
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 100

    # Runtime
    seed: int = 42
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True  # mixed precision on CUDA
    log_interval: int = 20
    eval_interval: int = 200
    save_path: str = "checkpoint_gpt3_improved.pt"


# ====================================================================
# Utilities
# ====================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Linear warmup + cosine decay."""
    if total_steps <= 0:
        return cfg.lr
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def configure_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Weight decay only for matrix weights (not biases/norms/embeddings' 1D params)."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas)


# ====================================================================
# Dataset (mock next-token prediction data)
# Replace this with a real tokenized dataset for actual training.
# ====================================================================
class RandomTokenDataset(Dataset):
    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, seed: int = 0):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        # Deterministic per-index sample for reproducibility
        g = torch.Generator()
        g.manual_seed(self.seed + idx)
        tokens = torch.randint(0, self.vocab_size, (self.seq_len + 1,), generator=g)
        input_ids = tokens[:-1]
        labels = tokens[1:]
        return {"input_ids": input_ids, "labels": labels}


# ====================================================================
# Train / Eval
# ====================================================================
@torch.no_grad()
def evaluate(model: GPT3Improved, loader: DataLoader, device: torch.device, amp: bool) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        use_amp = amp and device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

        total_loss += loss.item()
        total_tokens += labels.numel()

    model.train()
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20))  # clamp for numeric safety
    return avg_loss, ppl


def save_checkpoint(
    model: GPT3Improved,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    cfg: TrainConfig,
    val_loss: Optional[float] = None,
) -> None:
    path = os.path.join(os.path.dirname(__file__), cfg.save_path) if not os.path.isabs(cfg.save_path) else cfg.save_path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "config": cfg.__dict__,
        "val_loss": val_loss,
    }
    torch.save(checkpoint, path)
    print(f"[checkpoint] saved to: {path}")


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    print(f"Using device: {device}")

    # Data
    train_ds = RandomTokenDataset(cfg.num_train_samples, cfg.seq_len, cfg.vocab_size, seed=cfg.seed)
    val_ds = RandomTokenDataset(cfg.num_val_samples, cfg.seq_len, cfg.vocab_size, seed=cfg.seed + 10_000)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # Model
    model = GPT3Improved(
        vocab_size=cfg.vocab_size,
        seq_len=cfg.seq_len,
        embed_dim=cfg.embed_dim,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        num_layers=cfg.num_layers,
        ffn_hidden_dim=cfg.ffn_hidden_dim,
        dropout=cfg.dropout,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = configure_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()

    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_steps = (len(train_loader) // cfg.grad_accum_steps) * cfg.max_epochs
    print(f"Total optimizer steps: {total_steps}")

    model.train()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, cfg.max_epochs + 1):
        running_loss = 0.0
        for batch_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids)
                loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                loss = loss / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * cfg.grad_accum_steps

            # Optimizer step on accumulation boundary
            if batch_idx % cfg.grad_accum_steps == 0:
                # Set LR (warmup + cosine)
                lr = get_lr(global_step, total_steps, cfg)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1

                if global_step % cfg.log_interval == 0:
                    avg_loss = running_loss / cfg.log_interval
                    print(
                        f"epoch {epoch}/{cfg.max_epochs} | step {global_step}/{total_steps} | "
                        f"lr {lr:.6e} | loss {avg_loss:.4f} | grad_norm {grad_norm.item():.2f}"
                    )
                    running_loss = 0.0

                if global_step % cfg.eval_interval == 0:
                    val_loss, val_ppl = evaluate(model, val_loader, device, amp=use_amp)
                    print(f"[eval] step {global_step} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")
                    save_checkpoint(model, optimizer, global_step, epoch, cfg, val_loss=val_loss)

        # End of epoch eval + save
        val_loss, val_ppl = evaluate(model, val_loader, device, amp=use_amp)
        print(f"[epoch {epoch} done] val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")
        save_checkpoint(model, optimizer, global_step, epoch, cfg, val_loss=val_loss)

    print("Training complete.")


if __name__ == "__main__":
    config = TrainConfig()
    train(config)
