"""
mod_main.py
MoD実験のエントリーポイント

Usage:
    python mod_main.py --exp e0      # 検証テストのみ
    python mod_main.py --exp e1      # isoFLOP比較
    python mod_main.py --exp e2      # アブレーション
    python mod_main.py --exp e3      # 予測器評価（E1後）
    python mod_main.py --exp e4      # ルーティング解析（E1後）
    python mod_main.py --exp all     # E0→E1→E2→E3→E4

Colab上では:
    %run mod_main.py --exp all
"""
import os
import sys
import argparse

import torch

from mod_config import CFG
from mod_utils import set_seed
from mod_experiments import (
    run_e0_verification,
    run_e1_isoflop_comparison,
    run_e2_ablation,
    run_e3_predictor_evaluation,
    run_e4_routing_analysis,
)


def print_system_info():
    """実行環境の情報を表示"""
    print("=" * 60)
    print("Mixture-of-Depths (MoD) Experiment")
    print("=" * 60)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")
    print("=" * 60)
    return device


def create_default_cfg():
    """デフォルト設定を生成"""
    cfg = CFG()
    os.makedirs(cfg.out_dir, exist_ok=True)
    return cfg


def run_all_experiments(cfg):
    """E0〜E4を順番に実行"""
    print("\n>>> Running ALL experiments (E0 -> E1 -> E2 -> E3 -> E4)")

    # E0: 検証
    e0_results = run_e0_verification(cfg)
    e0_pass = all(e0_results.values())
    print(f"\nE0 All Passed: {e0_pass}")
    if not e0_pass:
        print("WARNING: E0 verification failed. Continue anyway? (y/n)")
        # Colabでは自動的に続行
        pass

    # E1: isoFLOP比較（メイン実験）
    e1_results = run_e1_isoflop_comparison(cfg)

    # E2: アブレーション
    e2_results = run_e2_ablation(cfg)

    # E3: 予測器評価（E1のチェックポイントが必要）
    e3_results = run_e3_predictor_evaluation(cfg)

    # E4: ルーティング解析（E1のチェックポイントが必要）
    e4_results = run_e4_routing_analysis(cfg)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)

    return {
        "e0": e0_results,
        "e1": e1_results,
        "e2": e2_results,
        "e3": e3_results,
        "e4": e4_results,
    }


def main():
    parser = argparse.ArgumentParser(description="MoD Experiment")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["e0", "e1", "e2", "e3", "e4", "all"],
        help="実行する実験"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./mod_experiment_results",
        help="結果の出力ディレクトリ"
    )
    parser.add_argument(
        "--max_iters",
        type=int,
        default=None,
        help="学習イテレーション数の上書き"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="乱数シード"
    )

    args = parser.parse_args()

    # 設定
    cfg = create_default_cfg()
    cfg.out_dir = args.out_dir
    cfg.seed = args.seed
    if args.max_iters is not None:
        cfg.max_iters = args.max_iters

    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)

    print_system_info()
    print(f"\nConfig: {cfg}")
    print(f"Output dir: {cfg.out_dir}")

    # 実験実行
    if args.exp == "e0":
        print("\n>>> Running E0: Verification Tests")
        results = run_e0_verification(cfg)
        print(f"\nE0 Results: {results}")

    elif args.exp == "e1":
        print("\n>>> Running E1: isoFLOP Comparison")
        results = run_e1_isoflop_comparison(cfg)

    elif args.exp == "e2":
        print("\n>>> Running E2: Ablation Study")
        results = run_e2_ablation(cfg)

    elif args.exp == "e3":
        print("\n>>> Running E3: Predictor Evaluation")
        results = run_e3_predictor_evaluation(cfg)

    elif args.exp == "e4":
        print("\n>>> Running E4: Routing Analysis")
        results = run_e4_routing_analysis(cfg)

    elif args.exp == "all":
        results = run_all_experiments(cfg)

    print(f"\nResults saved to: {cfg.out_dir}")


if __name__ == "__main__":
    main()
