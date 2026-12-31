"""
rl_utils_practical.py
=====================
強化学習ユーティリティの実践的実装。

機能:
- 型ヒントとドキュメントによる可読性向上
- 観測のスタック化と正規化
- GAE(λ) の効率的実装
- エキスパートデータ収集の並列化対応
- 行動のクリッピングと安全装置
- バッチ処理のユーティリティ
- NumPy のみで動作（PyTorch 非依存）

依存: numpy, typing, dataclasses
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# 定数
# ----------------------------------------------------------------------------
AGENT_NAMES = ["agent_0", "agent_1"]
N_AGENTS = len(AGENT_NAMES)


# ----------------------------------------------------------------------------
# 設定
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class GAEConfig:
    """GAE(λ) の設定。"""
    gamma: float = 0.99
    lam: float = 0.95
    eps: float = 1e-8

    def __post_init__(self):
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma は 0.0〜1.0 の範囲である必要があります: {self.gamma}")
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError(f"lam は 0.0〜1.0 の範囲である必要があります: {self.lam}")


@dataclass(frozen=True)
class DataCollectionConfig:
    """エキスパートデータ収集の設定。"""
    n_samples: int = 10000
    noise: float = 0.15
    max_difficulty: float = 0.5
    seed: int = 0
    stages: Tuple[str, ...] = ("A", "B", "C")


# ----------------------------------------------------------------------------
# 観測ユーティリティ
# ----------------------------------------------------------------------------
class ObservationStacker:
    """観測リストをバッチテンソルに変換。"""

    def __init__(self, agent_names: Optional[List[str]] = None):
        self.agent_names = agent_names or AGENT_NAMES

    def stack(self, obs_list: List[Dict[str, Dict]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        観測リストを視覚・ベクトルに分離してスタック。

        Args:
            obs_list: 各要素は {agent_name: {"visual": ..., "vector": ...}}

        Returns:
            vis: (E, A, R, C) 視覚観測
            vec: (E, A, V) ベクトル観測
        """
        if not obs_list:
            raise ValueError("obs_list が空です")
        n_envs = len(obs_list)
        n_agents = len(self.agent_names)

        # 最初の観測から shape を推定
        first_vis = obs_list[0][self.agent_names[0]]["visual"]
        first_vec = obs_list[0][self.agent_names[0]]["vector"]

        vis_shape = (n_envs, n_agents, *first_vis.shape)
        vec_shape = (n_envs, n_agents, first_vec.shape[0])

        vis = np.zeros(vis_shape, dtype=np.float32)
        vec = np.zeros(vec_shape, dtype=np.float32)

        for e, obs in enumerate(obs_list):
            for a, name in enumerate(self.agent_names):
                vis[e, a] = np.asarray(obs[name]["visual"], dtype=np.float32)
                vec[e, a] = np.asarray(obs[name]["vector"], dtype=np.float32)

        return vis, vec

    def unstack(
        self, vis: np.ndarray, vec: np.ndarray
    ) -> List[Dict[str, Dict[str, np.ndarray]]]:
        """バッチテンソルを観測リストに逆変換。"""
        n_envs = vis.shape[0]
        obs_list = []
        for e in range(n_envs):
            obs = {}
            for a, name in enumerate(self.agent_names):
                obs[name] = {"visual": vis[e, a], "vector": vec[e, a]}
            obs_list.append(obs)
        return obs_list


# ----------------------------------------------------------------------------
# 行動ユーティリティ
# ----------------------------------------------------------------------------
class ActionConverter:
    """行動の変換とクリッピング。"""

    def __init__(self, agent_names: Optional[List[str]] = None, max_v: float = 0.6):
        self.agent_names = agent_names or AGENT_NAMES
        self.max_v = max_v

    def to_env_action(self, action_array: np.ndarray) -> Dict[str, np.ndarray]:
        """
        (A, 4) の行動配列を環境用の辞書に変換。

        Args:
            action_array: (n_agents, 4) [vx, vy, omega, grip]

        Returns:
            {agent_name: action}
        """
        if action_array.shape != (len(self.agent_names), 4):
            raise ValueError(
                f"action_array の shape が不正: {action_array.shape}, "
                f"期待値: ({len(self.agent_names)}, 4)"
            )

        out = {}
        for i, name in enumerate(self.agent_names):
            x = action_array[i].astype(np.float32).copy()
            x[:3] = np.clip(x[:3], -1.0, 1.0)
            out[name] = x
        return out

    def from_env_action(self, action_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """環境用辞書を (A, 4) 配列に変換。"""
        arr = np.stack([action_dict[name] for name in self.agent_names])
        return arr.astype(np.float32)

    def add_noise(
        self, action: np.ndarray, noise_scale: float, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """行動にガウスノイズを追加。"""
        if rng is None:
            rng = np.random.default_rng()
        noise = rng.normal(0.0, noise_scale, size=action.shape)
        noisy = action.copy()
        noisy[:, :3] += noise[:, :3]
        return np.clip(noisy, -1.0, 1.0)


# ----------------------------------------------------------------------------
# GAE(λ)
# ----------------------------------------------------------------------------
def compute_gae(
    rew: np.ndarray,
    val: np.ndarray,
    done: np.ndarray,
    last_val: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    GAE(λ) を計算。

    Args:
        rew: (T, E, A) 報酬
        val: (T, E, A) 価値
        done: (T, E) エピソード終了フラグ (1=終了)
        last_val: (E, A) 最終状態の価値
        gamma: 割引率
        lam: GAEパラメータ

    Returns:
        adv: (T, E, A) アドバンテージ
        ret: (T, E, A) リターン (adv + val)
    """
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    last = np.zeros_like(last_val)

    for t in reversed(range(T)):
        nextv = last_val if t == T - 1 else val[t + 1]
        nonterm = (1.0 - done[t])[:, None]
        delta = rew[t] + gamma * nextv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last

    return adv, adv + val


def compute_gae_vectorized(
    rew: np.ndarray,
    val: np.ndarray,
    done: np.ndarray,
    last_val: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ベクトル化された GAE(λ)（高速版）。

    Args:
        rew: (T, E, A) 報酬
        val: (T, E, A) 価値
        done: (T, E) エピソード終了フラグ
        last_val: (E, A) 最終状態の価値
        gamma: 割引率
        lam: GAEパラメータ

    Returns:
        adv: (T, E, A) アドバンテージ
        ret: (T, E, A) リターン
    """
    T = rew.shape[0]

    # delta: (T, E, A)
    next_val = np.concatenate([val[1:], last_val[None]], axis=0)
    nonterm = (1.0 - done)[:, :, None]  # (T, E, 1)
    delta = rew + gamma * next_val * nonterm - val

    # GAE の係数
    gae_coeff = gamma * lam

    # 後ろ向きに累積
    adv = np.zeros_like(rew)
    adv[-1] = delta[-1]
    for t in range(T - 2, -1, -1):
        adv[t] = delta[t] + gae_coeff * nonterm[t] * adv[t + 1]

    return adv, adv + val


# ----------------------------------------------------------------------------
# エキスパートデータ収集
# ----------------------------------------------------------------------------
class ExpertDataCollector:
    """エキスパート方策からのデータ収集。"""

    def __init__(self, cfg: Optional[DataCollectionConfig] = None):
        self.cfg = cfg or DataCollectionConfig()

    def collect(
        self,
        envs: List,
        expert_fn: Callable,
        n_samples: Optional[int] = None,
        noise: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        エキスパート方策からデモデータを収集。

        Args:
            envs: 環境インスタンスのリスト
            expert_fn: エキスパート方策関数
            n_samples: サンプル数（None=cfg の値を使用）
            noise: ノイズスケール（None=cfg の値を使用）
            seed: 乱数シード

        Returns:
            vis: (N, R, C) 視覚観測
            vec: (N, V) ベクトル観測
            act: (N, 4) 行動
        """
        cfg = self.cfg
        n_samples = n_samples or cfg.n_samples
        noise = noise if noise is not None else cfg.noise
        rng = np.random.default_rng(seed or cfg.seed)

        n_envs = len(envs)
        n_agents = len(AGENT_NAMES)
        stacker = ObservationStacker()
        converter = ActionConverter()

        # 環境をリセット
        obs_list = []
        for env in envs:
            stage = rng.choice(cfg.stages)
            difficulty = rng.uniform(0.0, cfg.max_difficulty)
            obs, _ = env.reset(seed=int(rng.integers(2**31 - 1)),
                               options={"stage": stage, "difficulty": difficulty})
            obs_list.append(obs)

        VIS, VEC, ACT = [], [], []
        n_needed = n_samples
        n_collected = 0

        while n_collected < n_needed:
            vis, vec = stacker.stack(obs_list)
            a_exp = np.stack([[expert_fn(o[n]) for n in AGENT_NAMES] for o in obs_list])

            VIS.append(vis.reshape(n_envs * n_agents, *vis.shape[2:]))
            VEC.append(vec.reshape(n_envs * n_agents, -1))
            ACT.append(a_exp.reshape(n_envs * n_agents, 4))
            n_collected += n_envs * n_agents

            for e, env in enumerate(envs):
                a_exec = a_exp[e].copy()
                a_exec[:, :3] += rng.normal(0.0, noise, size=(n_agents, 3))
                obs, _, term, trunc, _ = env.step(converter.to_env_action(a_exec))

                if term[AGENT_NAMES[0]] or trunc[AGENT_NAMES[0]]:
                    stage = rng.choice(cfg.stages)
                    difficulty = rng.uniform(0.0, cfg.max_difficulty)
                    obs, _ = env.reset(seed=int(rng.integers(2**31 - 1)),
                                       options={"stage": stage, "difficulty": difficulty})
                obs_list[e] = obs

        return (
            np.concatenate(VIS)[:n_samples],
            np.concatenate(VEC)[:n_samples],
            np.concatenate(ACT)[:n_samples].astype(np.float32),
        )


# ----------------------------------------------------------------------------
# 正規化ユーティリティ
# ----------------------------------------------------------------------------
class RunningNormalizer:
    """実行中の平均と標準偏差を追跡して正規化。"""

    def __init__(self, shape: Tuple, eps: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 0
        self.eps = eps

    def update(self, x: np.ndarray) -> None:
        """バッチデータで統計を更新。"""
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.var = M2 / total_count
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """正規化。"""
        return (x - self.mean) / np.sqrt(self.var + self.eps)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """逆正規化。"""
        return x * np.sqrt(self.var + self.eps) + self.mean


# ----------------------------------------------------------------------------
# Self Test
# ----------------------------------------------------------------------------
def _selftest():
    # GAE テスト
    T, E, A = 10, 4, 2
    rew = np.random.randn(T, E, A).astype(np.float32)
    val = np.random.randn(T, E, A).astype(np.float32)
    done = np.zeros((T, E), dtype=np.float32)
    done[5] = 1.0  # エピソード終了
    last_val = np.random.randn(E, A).astype(np.float32)

    adv1, ret1 = compute_gae(rew, val, done, last_val)
    adv2, ret2 = compute_gae_vectorized(rew, val, done, last_val)

    assert adv1.shape == (T, E, A)
    assert np.allclose(adv1, adv2, atol=1e-5)
    print("GAE test: OK")

    # ObservationStacker テスト
    dummy_obs = []
    for _ in range(3):
        obs = {}
        for name in AGENT_NAMES:
            obs[name] = {
                "visual": np.random.randn(48, 5).astype(np.float32),
                "vector": np.random.randn(27).astype(np.float32),
            }
        dummy_obs.append(obs)

    stacker = ObservationStacker()
    vis, vec = stacker.stack(dummy_obs)
    assert vis.shape == (3, 2, 48, 5)
    assert vec.shape == (3, 2, 27)

    obs_back = stacker.unstack(vis, vec)
    assert len(obs_back) == 3
    print("ObservationStacker test: OK")

    # ActionConverter テスト
    converter = ActionConverter()
    action = np.random.randn(2, 4).astype(np.float32)
    action_dict = converter.to_env_action(action)
    assert len(action_dict) == 2
    action_back = converter.from_env_action(action_dict)
    assert action_back.shape == (2, 4)
    print("ActionConverter test: OK")

    # RunningNormalizer テスト
    normalizer = RunningNormalizer((27,))
    data = np.random.randn(100, 27).astype(np.float32)
    normalizer.update(data)
    normalized = normalizer.normalize(data)
    assert normalized.shape == (100, 27)
    print(f"RunningNormalizer test: OK (mean≈{normalized.mean():.4f})")

    print("\nselftest OK")


if __name__ == "__main__":
    _selftest()
