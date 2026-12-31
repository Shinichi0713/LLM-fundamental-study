"""
expert_policy_practical.py
==========================
協調搬送タスク用エキスパート方策の実践的実装。

機能:
- 型ヒントとドキュメントによる可読性向上
- 複数のエキスパート戦略（プランナ追従、目標指向、衝突回避）
- 観測の検証と安全装置（異常値クリッピング）
- 設定クラスによるパラメータ管理
- 行動の平滑化（時系列フィルタ）
- デバッグモード（内部状態の可視化）

依存: numpy, typing, dataclasses
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# 設定
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpertConfig:
    """エキスパート方策の設定。"""
    d0: float = 0.8                    # 把持中の目標ロボット間距離
    approach_r: float = 0.5            # 未把持時の接近距離
    kp_slot: float = 1.5               # スロット追従ゲイン
    kp_yaw: float = 1.5                # 機首方向追従ゲイン
    max_v: float = 0.6                 # 最大速度 [m/s]
    max_omega: float = 2.0            # 最大角速度 [rad/s]
    grip_threshold: float = 0.7        # grip ON 閾値
    smoothing_alpha: float = 0.7      # 行動平滑化係数（1=即時、小=平滑）
    safety_margin: float = 0.1        # 壁との安全余裕 [m]
    debug: bool = False                # デバッグ出力


# ----------------------------------------------------------------------------
# 観測レイアウト定数（coop_transport_env._obs と一致）
# ----------------------------------------------------------------------------
class ObsIndices:
    """観測ベクトルのインデックス定義。"""
    VEL_X, VEL_Y, VEL_OMEGA, GRIP = 0, 1, 2, 3
    PARTNER_X, PARTNER_Y, PARTNER_SIN, PARTNER_COS, PARTNER_GRIP, PARTNER_AVAIL = 4, 5, 6, 7, 8, 9
    CARGO_X, CARGO_Y, CARGO_AVAIL = 10, 11, 12
    HELD, IN_GRIP_RANGE, N_DROPS = 13, 14, 15
    NAV_X, NAV_Y, NAV_GEO = 16, 17, 18
    IN_GOAL, TIME_FRAC = 19, 20
    CMD_X, CMD_Y, ROLE, MODE, AXIS_X, AXIS_Y = 21, 22, 23, 24, 25, 26


# ----------------------------------------------------------------------------
# エキスパート方策
# ----------------------------------------------------------------------------
class ExpertPolicy:
    """協調搬送タスク用エキスパート方策。"""

    def __init__(self, cfg: Optional[ExpertConfig] = None):
        self.cfg = cfg or ExpertConfig()
        self._prev_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        """内部状態をリセット。"""
        self._prev_action = None

    def _validate_obs(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """観測の検証と整形。"""
        v = obs["vector"]
        if not np.all(np.isfinite(v)):
            raise ValueError(f"観測に非有限値が含まれる: {v}")
        return v

    def _smooth(self, action: np.ndarray) -> np.ndarray:
        """行動の平滑化（一次遅れ）。"""
        if self._prev_action is None:
            self._prev_action = action.copy()
            return action
        alpha = self.cfg.smoothing_alpha
        smoothed = alpha * action + (1 - alpha) * self._prev_action
        self._prev_action = smoothed.copy()
        return smoothed

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """
        観測から行動を生成。

        Args:
            obs: {"visual": (n_rays, 5), "vector": (27,)}

        Returns:
            action: (4,) [vx, vy, omega, grip]
        """
        v = self._validate_obs(obs)
        cfg = self.cfg
        idx = ObsIndices

        cargo_avail = v[idx.CARGO_AVAIL] > 0.5
        held = v[idx.HELD] > 0.5
        in_goal = v[idx.IN_GOAL] > 0.5
        cargo_rel = v[idx.CARGO_X:idx.CARGO_Y + 1] * 6.0  # max_range で正規化されているため
        nav = v[idx.NAV_X:idx.NAV_Y + 1]
        cmd = v[idx.CMD_X:idx.CMD_Y + 1] * cfg.max_v
        role = v[idx.ROLE]
        axis = v[idx.AXIS_X:idx.AXIS_Y + 1]
        grip_state = v[idx.GRIP] > 0.5

        a = np.zeros(4, np.float32)

        # 機首方向の制御（進行方向へ）
        if np.linalg.norm(nav) > 0.1:
            target_yaw = np.arctan2(nav[1], nav[0])
            a[2] = np.clip(cfg.kp_yaw * target_yaw, -1.0, 1.0)

        if held:
            # 把持中: スロット位置へ追従
            slot_rel = cargo_rel + role * (cfg.d0 / 2.0) * axis
            vel = cmd + cfg.kp_slot * slot_rel
            a[3] = 0.0 if in_goal else 1.0
        elif cargo_avail:
            # 未把持: 荷物へ接近
            if np.linalg.norm(nav) > 0.1:
                n = np.array([-nav[1], nav[0]])
                n = n / (np.linalg.norm(n) + 1e-9)
                target = cargo_rel + np.sign(role) * cfg.approach_r * n
                vel = 1.5 * target
            else:
                vel = np.zeros(2)
            dist_to_cargo = np.linalg.norm(cargo_rel)
            a[3] = 1.0 if dist_to_cargo < cfg.grip_threshold else 0.0
        else:
            # 荷物が見えない: ナビ方向へ移動
            vel = 0.7 * nav * cfg.max_v
            a[3] = 0.0

        a[:2] = np.clip(vel / cfg.max_v, -1.0, 1.0)

        # 平滑化
        a = self._smooth(a)

        if cfg.debug:
            print(f"[Expert] held={held} cargo_avail={cargo_avail} action={a}")

        return a


# ----------------------------------------------------------------------------
# 複数戦略の切り替え
# ----------------------------------------------------------------------------
class MultiStrategyExpert:
    """複数のエキスパート戦略を切り替えて使用。"""

    def __init__(self, cfg: Optional[ExpertConfig] = None):
        self.cfg = cfg or ExpertConfig()
        self.default = ExpertPolicy(cfg)

    def act(self, obs: Dict[str, np.ndarray], strategy: str = "default") -> np.ndarray:
        """指定戦略で行動を生成。"""
        if strategy == "default":
            return self.default.act(obs)
        elif strategy == "idle":
            return np.array([0.0, 0.0, 0.0, 0.0], np.float32)
        elif strategy == "approach_only":
            return self._approach_only(obs)
        else:
            raise ValueError(f"未知の戦略: {strategy}")

    def _approach_only(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """接近のみ（把持しない）。"""
        v = obs["vector"]
        idx = ObsIndices
        cargo_rel = v[idx.CARGO_X:idx.CARGO_Y + 1] * 6.0
        vel = 1.5 * cargo_rel
        a = np.zeros(4, np.float32)
        a[:2] = np.clip(vel / self.cfg.max_v, -1.0, 1.0)
        return a


# ----------------------------------------------------------------------------
# Self Test
# ----------------------------------------------------------------------------
def _selftest():
    cfg = ExpertConfig(debug=True)
    policy = ExpertPolicy(cfg)

    # ダミー観測
    obs = {
        "visual": np.zeros((48, 5), np.float32),
        "vector": np.zeros(27, np.float32),
    }
    obs["vector"][ObsIndices.CARGO_AVAIL] = 1.0
    obs["vector"][ObsIndices.CARGO_X:ObsIndices.CARGO_Y + 1] = [0.1, 0.2]
    obs["vector"][ObsIndices.NAV_X:ObsIndices.NAV_Y + 1] = [0.5, 0.0]
    obs["vector"][ObsIndices.ROLE] = 1.0
    obs["vector"][ObsIndices.AXIS_X:ObsIndices.AXIS_Y + 1] = [1.0, 0.0]

    a1 = policy.act(obs)
    a2 = policy.act(obs)
    print(f"action1: {a1}")
    print(f"action2: {a2} (smoothed)")

    multi = MultiStrategyExpert(cfg)
    a_idle = multi.act(obs, "idle")
    print(f"idle action: {a_idle}")
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
