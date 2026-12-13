"""
mod_config.py
MoD実験の設定クラス
"""
from dataclasses import dataclass


@dataclass
class CFG:
    """MoD実験の設定"""
    # --- モデル構造 ---
    vocab_size: int = 4096
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    block_size: int = 512
    use_rope: bool = True
    norm_type: str = "rmsnorm"

    # --- MoD設定 ---
    use_mod: bool = True
    mod_every_other: bool = True
    mod_capacity_ratio: float = 0.125
    mod_router_dim: int = 128
    mod_use_predictor: bool = True
    mod_aux_loss_weight: float = 0.001

    # --- 学習 ---
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 100
    max_iters: int = 5000
    grad_clip: float = 1.0

    # --- 評価 ---
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 100

    # --- データ ---
    dataset_name: str = "synthetic"
    num_train_samples: int = 50000
    num_val_samples: int = 5000

    # --- 実験制御 ---
    exp_name: str = "mod_baseline"
    seed: int = 0
    dtype: str = "float16"
    compile: bool = False

    # --- パス ---
    out_dir: str = "./mod_experiment_results"
    use_drive: bool = False
