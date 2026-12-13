"""
mod_train.py
学習・評価ループ
"""
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from mod_utils import set_seed


def train_model(model, cfg, train_loader, val_loader, exp_name, device="cpu"):
    """
    モデルを学習し、検証損失を追跡する。

    Parameters
    ----------
    model : nn.Module
    cfg : CFG
    train_loader : DataLoader
    val_loader : DataLoader
    exp_name : str
    device : str

    Returns
    -------
    losses : dict
        {"train": [...], "val": [...], "steps": [...]}
    best_val_loss : float
    """
    model.to(device)
    set_seed(cfg.seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    # 学習率スケジューラ（warmup + cosine decay）
    def lr_schedule(step):
        if step < cfg.warmup_iters:
            return step / max(1, cfg.warmup_iters)
        # cosine decay
        progress = (step - cfg.warmup_iters) / max(
            1, cfg.max_iters - cfg.warmup_iters
        )
        return max(
            cfg.min_lr / cfg.learning_rate,
            0.5 * (1.0 + math.cos(math.pi * progress))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    # AMP（自動混合精度）
    use_amp = (device == "cuda" and cfg.dtype == "float16")
    ctx = torch.amp.autocast(
        device_type="cuda", dtype=torch.float16
    ) if use_amp else nullcontext()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    losses = {"train": [], "val": [], "steps": []}
    best_val_loss = float("inf")
    t0 = time.time()

    os.makedirs(cfg.out_dir, exist_ok=True)

    pbar = tqdm(range(cfg.max_iters), desc=exp_name)
    train_iter = iter(train_loader)

    for step in pbar:
        model.train()

        # データ取得（無限ループ）
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        # Forward
        with ctx:
            logits, loss, aux_loss, _, _ = model(x, targets=y)

        # Backward
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip
            )
            optimizer.step()

        scheduler.step()

        # 評価
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            val_loss = evaluate_model(
                model, val_loader, cfg, device, ctx
            )
            losses["train"].append(loss.item())
            losses["val"].append(val_loss)
            losses["steps"].append(step)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt = {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "step": step,
                    "val_loss": val_loss,
                }
                save_path = os.path.join(
                    cfg.out_dir, f"{exp_name}_best.pt"
                )
                torch.save(ckpt, save_path)

            pbar.set_postfix({
                "train": f"{loss.item():.4f}",
                "val": f"{val_loss:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })

    elapsed = time.time() - t0
    print(
        f"\n[{exp_name}] Done: {cfg.max_iters} steps "
        f"in {elapsed:.1f}s ({cfg.max_iters / elapsed:.1f} it/s)"
    )
    print(f"  Best val loss: {best_val_loss:.4f}")

    return losses, best_val_loss


@torch.no_grad()
def evaluate_model(model, val_loader, cfg, device, ctx=None):
    """
    検証セットで損失を評価する。
    """
    if ctx is None:
        ctx = nullcontext()

    model.eval()
    val_losses = []

    for i, (vx, vy) in enumerate(val_loader):
        if i >= cfg.eval_iters:
            break
        vx, vy = vx.to(device), vy.to(device)
        with ctx:
            _, vloss, _, _, _ = model(vx, targets=vy)
        val_losses.append(vloss.item())

    return np.mean(val_losses)


@torch.no_grad()
def evaluate_with_predictor(model, val_loader, cfg, device, ctx=None):
    """
    予測器ルーティングを使って評価する（E3用）。
    """
    if ctx is None:
        ctx = nullcontext()

    model.eval()
    losses_topk = []
    losses_pred = []

    for vx, vy in val_loader:
        vx, vy = vx.to(device), vy.to(device)

        # top-k（非因果、学習時と同じ）
        with ctx:
            _, loss_tk, _, _, _ = model(
                vx, targets=vy, use_predictor=False
            )
        losses_topk.append(loss_tk.item())

        # 予測器（因果、推論時）
        with ctx:
            _, loss_pd, _, _, _ = model(
                vx, targets=vy, use_predictor=True
            )
        losses_pred.append(loss_pd.item())

    return np.mean(losses_topk), np.mean(losses_pred)


import math  # noqa: E402
