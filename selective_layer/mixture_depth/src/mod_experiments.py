"""
mod_experiments.py
E0〜E4の実験実装
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from mod_config import CFG
from mod_utils import set_seed, estimate_flops_per_step
from mod_dataset import SyntheticTokenDataset
from mod_model import MoDTransformer
from mod_train import train_model, evaluate_model, evaluate_with_predictor


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_loaders(cfg):
    """訓練・検証用DataLoaderを生成"""
    train_ds = SyntheticTokenDataset(
        cfg.vocab_size, cfg.block_size,
        num_samples=cfg.num_train_samples, seed=cfg.seed
    )
    val_ds = SyntheticTokenDataset(
        cfg.vocab_size, cfg.block_size,
        num_samples=cfg.num_val_samples, seed=cfg.seed + 999
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size,
        num_workers=0, pin_memory=False
    )
    return train_loader, val_loader


# ============================================================
# E0: Verification Tests
# ============================================================
def run_e0_verification(cfg_base: CFG):
    """
    E0: 実装の正しさを3つのテストで検証。
    """
    print("=" * 60)
    print("E0: Verification Tests")
    print("=" * 60)

    device = get_device()
    results = {}

    # --- Test 1: capacity=1.0 => identical to dense ---
    print("\n[Test 1] capacity=1.0 => identical to dense transformer")
    cfg_dense = CFG(**cfg_base.__dict__)
    cfg_dense.use_mod = False

    cfg_mod_full = CFG(**cfg_base.__dict__)
    cfg_mod_full.use_mod = True
    cfg_mod_full.mod_capacity_ratio = 1.0
    cfg_mod_full.mod_every_other = False

    set_seed(cfg_dense.seed)
    model_dense = MoDTransformer(cfg_dense).to(device)
    set_seed(cfg_dense.seed)
    model_mod_full = MoDTransformer(cfg_mod_full).to(device)

    # 共通の重みをコピー（厳密にはアーキテクチャが異なるためstrict=False）
    dense_sd = model_dense.state_dict()
    mod_sd = model_mod_full.state_dict()
    common_keys = set(dense_sd.keys()) & set(mod_sd.keys())
    for k in common_keys:
        if mod_sd[k].shape == dense_sd[k].shape:
            mod_sd[k].copy_(dense_sd[k])

    x_test = torch.randint(
        0, cfg_base.vocab_size, (2, cfg_base.block_size), device=device
    )
    model_dense.eval()
    model_mod_full.eval()

    with torch.no_grad():
        logits_dense, _, _, _, _ = model_dense(x_test)
        logits_mod, _, _, _, _ = model_mod_full(x_test)

    diff = (logits_dense - logits_mod).abs().max().item()
    results["test1_capacity1_identical"] = diff < 1e-3
    print(f"  Max diff: {diff:.2e} => "
          f"{'PASS' if diff < 1e-3 else 'FAIL'}")

    # --- Test 2: Causality (predictive routing) ---
    print("\n[Test 2] Causality: predictive routing")
    cfg_pred = CFG(**cfg_base.__dict__)
    cfg_pred.use_mod = True
    cfg_pred.mod_capacity_ratio = 0.5
    cfg_pred.mod_every_other = True

    set_seed(cfg_pred.seed)
    model_pred = MoDTransformer(cfg_pred).to(device)
    model_pred.eval()

    x_t = torch.randint(
        0, cfg_base.vocab_size, (1, cfg_base.block_size), device=device
    )
    x_t1 = torch.randint(
        0, cfg_base.vocab_size,
        (1, cfg_base.block_size + 1), device=device
    )
    x_t1[0, :cfg_base.block_size] = x_t[0]

    with torch.no_grad():
        logits_t, _, _, _, _ = model_pred(x_t, use_predictor=True)
        logits_t1, _, _, _, _ = model_pred(x_t1, use_predictor=True)

    causal_diff = (
        logits_t - logits_t1[:, :cfg_base.block_size]
    ).abs().max().item()
    results["test2_causality"] = causal_diff < 1e-3
    print(f"  Prefix diff (T vs T+1): {causal_diff:.2e} => "
          f"{'PASS' if causal_diff < 1e-3 else 'FAIL'}")

    # --- Test 3: k tokens processed per routing layer ---
    print("\n[Test 3] Routing layer processes ~k tokens")
    cfg_k = CFG(**cfg_base.__dict__)
    cfg_k.use_mod = True
    cfg_k.mod_capacity_ratio = 0.125
    cfg_k.mod_every_other = True

    set_seed(cfg_k.seed)
    model_k = MoDTransformer(cfg_k).to(device)
    model_k.eval()

    with torch.no_grad():
        _, _, _, router_scores, masks = model_k(x_test)

    expected_k = int(cfg_k.block_size * cfg_k.mod_capacity_ratio)
    all_correct = True
    for i, (rs, mask) in enumerate(zip(router_scores, masks)):
        actual_k = mask.sum(dim=-1).float().mean().item()
        ok = abs(actual_k - expected_k) <= 2
        print(f"  Layer {i}: expected k={expected_k}, "
              f"actual k={actual_k:.1f} => {'OK' if ok else 'NG'}")
        if not ok:
            all_correct = False
    results["test3_k_tokens"] = all_correct
    print(f"  => {'PASS' if all_correct else 'FAIL'}")

    # クリーンアップ
    del model_dense, model_mod_full, model_pred, model_k
    if device == "cuda":
        torch.cuda.empty_cache()

    print("\nE0 Summary:")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    return results


# ============================================================
# E1: isoFLOP Comparison
# ============================================================
def run_e1_isoflop_comparison(cfg_base: CFG):
    """
    E1: ベースライン vs MoD（同じ学習FLOPsで比較）。
    """
    print("\n" + "=" * 60)
    print("E1: isoFLOP Comparison (Baseline vs MoD)")
    print("=" * 60)

    device = get_device()
    train_loader, val_loader = make_loaders(cfg_base)
    results = {}

    # --- Baseline ---
    print("\n--- Training Baseline (Dense) ---")
    cfg_b = CFG(**cfg_base.__dict__)
    cfg_b.use_mod = False
    cfg_b.exp_name = "e1_baseline"
    set_seed(cfg_b.seed)
    model_b = MoDTransformer(cfg_b)
    losses_b, best_val_b = train_model(
        model_b, cfg_b, train_loader, val_loader, "e1_baseline", device
    )
    results["baseline"] = {
        "best_val_loss": best_val_b, "losses": losses_b
    }
    flops_b = estimate_flops_per_step(cfg_b) * cfg_b.max_iters
    print(f"  Est. training FLOPs: {flops_b:.2e}")

    del model_b
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- MoD ---
    print("\n--- Training MoD (capacity=12.5%, every other) ---")
    cfg_m = CFG(**cfg_base.__dict__)
    cfg_m.use_mod = True
    cfg_m.mod_capacity_ratio = 0.125
    cfg_m.mod_every_other = True
    cfg_m.exp_name = "e1_mod_12.5"
    set_seed(cfg_m.seed)
    model_m = MoDTransformer(cfg_m)
    losses_m, best_val_m = train_model(
        model_m, cfg_m, train_loader, val_loader, "e1_mod_12.5", device
    )
    results["mod_12.5"] = {
        "best_val_loss": best_val_m, "losses": losses_m
    }
    flops_m = estimate_flops_per_step(
        cfg_m, {"capacity_ratio": 0.125, "routing_freq": 0.5}
    ) * cfg_m.max_iters
    print(f"  Est. training FLOPs: {flops_m:.2e}")

    del model_m
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- Plot ---
    _plot_e1(results, cfg_base)

    print(f"\n[E1 Summary]")
    print(f"  Baseline: {best_val_b:.4f}")
    print(f"  MoD:      {best_val_m:.4f}")
    diff = best_val_m - best_val_b
    pct = (best_val_m / best_val_b - 1) * 100
    print(f"  Diff: {diff:+.4f} ({pct:+.2f}%)")
    return results


def _plot_e1(results, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Loss curve
    for key in ["baseline", "mod_12.5"]:
        if key in results:
            axes[0].plot(
                results[key]["losses"]["steps"],
                results[key]["losses"]["val"],
                "o-",
                label=key.replace("_", " ")
            )
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Val Loss")
    axes[0].legend()
    axes[0].set_title("E1: Validation Loss")
    axes[0].grid(alpha=0.3)

    # Best val loss bar
    labels = ["Baseline", "MoD 12.5%"]
    vals = [
        results["baseline"]["best_val_loss"],
        results["mod_12.5"]["best_val_loss"]
    ]
    colors = ["steelblue", "coral"]
    axes[1].bar(labels, vals, color=colors)
    axes[1].set_ylabel("Best Val Loss")
    axes[1].set_title("Best Val Loss")
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.01, f"{v:.4f}", ha="center")

    plt.tight_layout()
    path = os.path.join(cfg.out_dir, "e1_isoflop.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Saved: {path}")


# ============================================================
# E2: Ablation Study
# ============================================================
def run_e2_ablation(cfg_base: CFG):
    """
    E2: 容量 x ルーティング頻度の切り分け。
    """
    print("\n" + "=" * 60)
    print("E2: Ablation (Capacity x Routing Frequency)")
    print("=" * 60)

    device = get_device()
    cfg_e2 = CFG(**cfg_base.__dict__)
    cfg_e2.max_iters = 2000
    cfg_e2.eval_interval = 500
    cfg_e2.num_train_samples = 20000
    cfg_e2.num_val_samples = 2000

    train_loader, val_loader = make_loaders(cfg_e2)

    capacities = [0.125, 0.25, 0.5, 0.875]
    every_other_flags = [True, False]
    labels = ["every_other", "every_block"]
    results = {}

    for cap in capacities:
        for every_other, label in zip(every_other_flags, labels):
            cfg_run = CFG(**cfg_e2.__dict__)
            cfg_run.use_mod = True
            cfg_run.mod_capacity_ratio = cap
            cfg_run.mod_every_other = every_other
            cfg_run.exp_name = f"e2_cap{cap}_{label}"

            print(f"\n--- cap={cap}, {label} ---")
            set_seed(cfg_run.seed)
            model = MoDTransformer(cfg_run)
            _, best_val = train_model(
                model, cfg_run, train_loader, val_loader,
                cfg_run.exp_name, device
            )
            results[f"cap{cap}_{label}"] = best_val

            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    _plot_e2(results, capacities, cfg_base)

    print("\n[E2 Summary]")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")
    return results


def _plot_e2(results, capacities, cfg):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(capacities))
    width = 0.35

    vals_every = [results.get(f"cap{c}_every_other", 0) for c in capacities]
    vals_all = [results.get(f"cap{c}_every_block", 0) for c in capacities]

    ax.bar(x - width / 2, vals_every, width,
           label="Every other block", color="steelblue")
    ax.bar(x + width / 2, vals_all, width,
           label="Every block", color="coral")
    ax.set_xlabel("Capacity Ratio")
    ax.set_ylabel("Best Val Loss")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c * 100:.1f}%" for c in capacities])
    ax.legend()
    ax.set_title("E2: Capacity vs Routing Frequency")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(cfg.out_dir, "e2_ablation.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Saved: {path}")


# ============================================================
# E3: Predictor Evaluation
# ============================================================
def run_e3_predictor_evaluation(cfg_base: CFG):
    """
    E3: top-k（非因果）vs 予測器（因果）の損失差。
    """
    print("\n" + "=" * 60)
    print("E3: Predictor Evaluation")
    print("=" * 60)

    device = get_device()
    ckpt_path = os.path.join(
        cfg_base.out_dir, "e1_mod_12.5_best.pt"
    )
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print("Run E1 first. Skipping E3.")
        return None

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_m = ckpt["cfg"]
    model = MoDTransformer(cfg_m)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    _, val_loader = make_loaders(cfg_base)
    mean_topk, mean_pred = evaluate_with_predictor(
        model, val_loader, cfg_base, device
    )

    print(f"\n[E3 Results]")
    print(f"  top-k (non-causal): {mean_topk:.4f}")
    print(f"  predictor (causal): {mean_pred:.4f}")
    print(f"  Difference: {mean_pred - mean_topk:+.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        ["top-k\n(non-causal)", "predictor\n(causal)"],
        [mean_topk, mean_pred],
        color=["steelblue", "coral"]
    )
    ax.set_ylabel("Validation Loss")
    ax.set_title("E3: top-k vs Predictor")
    for i, v in enumerate([mean_topk, mean_pred]):
        ax.text(i, v + 0.01, f"{v:.4f}", ha="center")

    plt.tight_layout()
    path = os.path.join(cfg_base.out_dir, "e3_predictor.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Saved: {path}")

    return {"topk": mean_topk, "predictor": mean_pred}


# ============================================================
# E4: Routing Analysis
# ============================================================
def run_e4_routing_analysis(cfg_base: CFG):
    """
    E4: ルーティング挙動の解析。
    """
    print("\n" + "=" * 60)
    print("E4: Routing Analysis")
    print("=" * 60)

    device = get_device()
    ckpt_path = os.path.join(
        cfg_base.out_dir, "e1_mod_12.5_best.pt"
    )
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print("Run E1 first. Skipping E4.")
        return None

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_m = ckpt["cfg"]
    model = MoDTransformer(cfg_m)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    val_ds = SyntheticTokenDataset(
        cfg_base.vocab_size, cfg_base.block_size,
        num_samples=1000, seed=cfg_base.seed + 999
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg_base.batch_size
    )

    all_router_scores = []
    all_masks = []
    all_logits = []

    with torch.no_grad():
        for x, _ in val_loader:
            x = x.to(device)
            logits, _, _, router_scores, masks = model(
                x, use_predictor=False
            )
            all_logits.append(logits.cpu())
            if router_scores:
                all_router_scores.append([r.cpu() for r in router_scores])
            if masks:
                all_masks.append([m.cpu() for m in masks])

    if not all_masks:
        print("No routing layers found. Skipping analysis.")
        return None

    # 最初のバッチで解析
    mask_batch = all_masks[0]  # list of (B, S)
    logits_batch = all_logits[0]  # (B, S, V)

    # 層ごとのルーティング率
    layer_rates = [m.float().mean().item() for m in mask_batch]
    print("\nRouting rate per layer:")
    for i, rate in enumerate(layer_rates):
        print(f"  Layer {i}: {rate * 100:.1f}%")

    # 位置ごとのルーティング率
    position_rates = torch.stack(
        [m.float().mean(0) for m in mask_batch]
    ).mean(0).numpy()

    # エントロピーとの相関
    probs = F.softmax(logits_batch, dim=-1)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)  # (B, S)

    # 各トークンのルーティング回数
    mask_stack = torch.stack(mask_batch, dim=0).float()  # (L, B, S)
    routing_counts = mask_stack.sum(dim=0)  # (B, S)

    ent_flat = entropy.flatten().numpy()
    cnt_flat = routing_counts.flatten().numpy()
    corr = np.corrcoef(ent_flat, cnt_flat)[0, 1]

    print(f"\nCorrelation (entropy vs routing count): {corr:.4f}")
    print(f"  (Positive = harder tokens get more compute)")

    _plot_e4(layer_rates, position_rates, ent_flat, cnt_flat, corr, cfg_base)

    return {
        "layer_rates": layer_rates,
        "position_rates": position_rates,
        "entropy_correlation": corr
    }


def _plot_e4(layer_rates, position_rates, ent_flat, cnt_flat, corr, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(range(len(layer_rates)),
                [r * 100 for r in layer_rates], color="steelblue")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Routing Rate (%)")
    axes[0].set_title("E4: Routing Rate per Layer")
    axes[0].grid(alpha=0.3)

    axes[1].plot(position_rates, color="coral")
    axes[1].set_xlabel("Position in Sequence")
    axes[1].set_ylabel("Routing Rate")
    axes[1].set_title("E4: Routing Rate per Position")
    axes[1].grid(alpha=0.3)

    axes[2].scatter(ent_flat[::100], cnt_flat[::100], alpha=0.3, s=1)
    axes[2].set_xlabel("Prediction Entropy")
    axes[2].set_ylabel("Routing Count")
    axes[2].set_title(f"E4: Entropy vs Routing Count (r={corr:.3f})")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(cfg.out_dir, "e4_routing_analysis.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Saved: {path}")
