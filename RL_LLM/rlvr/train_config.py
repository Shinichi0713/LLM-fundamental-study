"""
train_config.py -- 学習設定 (PyTorch 非依存)

  * Colab/Jupyter: TrainConfig(...) を直接書き換えて run(cfg) に渡す (argparse は使わない)
  * ターミナル   : parse_cli() が TrainConfig の全項目を自動で CLI 引数化 (--n-envs 16 のように指定)
"""
import argparse
import typing
from dataclasses import dataclass, fields
from typing import Optional


@dataclass
class TrainConfig:
    # ---- 学習規模 ----
    iters: int = 1000                 # イテレーション総数 (再開時もこの値まで続行)
    n_envs: int = 8                   # 並列環境数 (Colab の CPU は 2 コア程度。8〜16 が目安)
    rollout: int = 128                # 1 イテレーションあたりの各環境ステップ数
    epochs: int = 4
    minibatches: int = 4
    # ---- 最適化 ----
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.003
    vf_coef: float = 1.0
    mirror_coef: float = 0.1          # 左右鏡映の一貫性損失 (0 で無効)
    max_grad_norm: float = 1.0
    target_kl: float = 0.03
    # ---- ネットワーク ----
    dim: int = 64
    depth: int = 2
    heads: int = 4
    init_log_std: float = -1.2        # 初期の探索幅 (σ≈0.3)。大きいと 2 台がばらばらに動いて間隔超過で落下し学習が進まない
    # ---- 模倣学習(BC)のウォームスタート: 上位プランナの指令に従うエキスパートのデモで事前学習 → PPO で微調整 ----
    bc_steps: int = 40000             # デモのサンプル数 (0 で無効 = 従来どおり PPO のみ)
    bc_epochs: int = 8
    bc_batch: int = 256
    bc_lr: float = 3e-4
    bc_noise: float = 0.15            # デモ収集時に実行行動へ加える速度ノイズ (状態分布を広げる。ラベルはノイズ無し)
    bc_max_difficulty: float = 0.5    # デモを集める迷路の最大難易度
    bc_eval_episodes: int = 5         # BC 後に各ステージ(A/B/C)で行う決定的評価のエピソード数 (0 で省略)
    critic_warmup_iters: int = 10     # BC 後、この iter 数は Actor を固定して Critic だけ学習 (BC 方策の破壊を防ぐ)
    # ---- 環境 / カリキュラム ----
    no_curriculum: bool = False       # True なら下の stage / difficulty を固定
    stage: str = "A"                  # no_curriculum=True のとき有効 (A/B/C)
    difficulty: float = 0.0           # 同上 (0..1)
    env_overrides: Optional[str] = None   # 環境設定の上書き。JSON 文字列 または dict。 例:
                                          #   '{"reward": {"track_weight": 0.0}}'  (指令追従報酬を切る = アブレーション)
                                          #   '{"sensor": {"cmd_obs": false}}'     (指令を観測に入れない)
                                          #   '{"sensor": {"fov_deg": 120, "n_rays": 32}}' (視野を元に戻す)
    auto_release: int = 3             # ゴール内保持の自動成功step数 (0=仕様通り解除が必要)
    seed: int = 0
    # ---- チェックポイント (None なら train_mappo.py 冒頭の CKPT の値を使う) ----
    out: Optional[str] = None         # Colab: "/content/drive/MyDrive/coop_transport/runs" など Drive 上を推奨
    save_every: Optional[int] = None  # N iter ごと (0=無効)
    save_every_steps: Optional[int] = None
    keep_last: Optional[int] = None
    no_best: bool = False
    resume: Optional[str] = None      # 'latest' または ckpt のパス
    # ---- 実行 ----
    device: str = "auto"              # "auto" | "cuda" | "cpu"
    eval: Optional[str] = None        # 指定すると評価のみ実行 (actor_*.pt / ckpt_*.pt)
    eval_episodes: int = 20
    eval_gif: Optional[str] = None    # 評価 1 エピソード目を GIF 保存するパス
    smoke: bool = False               # 動作確認用の極小設定で実行


def _base_type(tp):
    """型注釈 → 実際の型。 `from __future__ import annotations` 下 (注釈が文字列 'int' / 'Optional[int]' になる)
    や、複数ファイルを 1 つの Jupyter セルに貼り付けた場合でも動くようにする。"""
    if isinstance(tp, str):
        for name, t in (("bool", bool), ("float", float), ("int", int), ("str", str)):
            if name in tp:
                return t
        return str
    if typing.get_origin(tp) is typing.Union:
        return [a for a in typing.get_args(tp) if a is not type(None)][0]
    return tp


def parse_cli(argv=None, cls=None):
    """TrainConfig の全項目から CLI を自動生成。未知の引数 (Jupyter の -f kernel.json など) は無視する。"""
    cls = cls or TrainConfig
    p = argparse.ArgumentParser()
    for f in fields(cls):
        flag, tp = "--" + f.name.replace("_", "-"), _base_type(f.type)
        if tp is bool:
            # BooleanOptionalAction は no_xxx という名前の項目で意味が反転するため使わない
            p.add_argument(flag, dest=f.name, action="store_true", default=f.default)
            if f.default and not f.name.startswith("no_"):
                p.add_argument("--no-" + f.name.replace("_", "-"), dest=f.name, action="store_false")
        else:
            p.add_argument(flag, type=tp, default=f.default)
    ns, _ = p.parse_known_args(argv)
    return cls(**vars(ns))
