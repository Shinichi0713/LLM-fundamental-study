"""
multi_agent_env.py
マルチエージェント協調環境 (MPE-like)

- N エージェントが 2D 連続空間で行動
- 観測: 自位置、他エージェント相対位置、ターゲット相対位置
- 行動: 連続 2D 速度指令 (clip 後 [-1, 1])
- 報酬: 全エージェントの中心とターゲットの距離 + 衝突回避
"""

import numpy as np
from typing import List, Tuple, Dict


class MultiAgentEnv:
    def __init__(self, num_agents: int = 3, num_landmarks: int = 2,
                 world_size: float = 2.0, dt: float = 0.1,
                 max_steps: int = 100, seed: int = 0):
        self.num_agents = num_agents
        self.num_landmarks = num_landmarks
        self.world_size = world_size
        self.dt = dt
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)

        # 状態次元
        self.obs_dim = 4 + (num_agents - 1) * 2 + num_landmarks * 2
        self.act_dim = 2  # [vx, vy]

        self.reset()

    def reset(self) -> np.ndarray:
        self.steps = 0
        # エージェント位置初期化 (ランダム)
        self.agent_pos = self._rng.uniform(
            -self.world_size, self.world_size, (self.num_agents, 2)
        )
        # ランドマーク位置初期化
        self.landmark_pos = self._rng.uniform(
            -self.world_size, self.world_size, (self.num_landmarks, 2)
        )
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        """各エージェントの観測をスタックして返す
        Returns: (num_agents, obs_dim)
        """
        obs_list = []
        for i in range(self.num_agents):
            # 自位置 (2)
            self_pos = self.agent_pos[i]
            # 自速度 (2) - 簡易的に前ステップからの変位を使用
            self_vel = getattr(self, 'prev_vel', np.zeros((self.num_agents, 2)))[i]

            # 他エージェント相対位置 ((N-1)*2)
            other_pos = np.delete(self.agent_pos, i, axis=0)
            rel_other = (other_pos - self_pos).flatten()

            # ランドマーク相対位置 (M*2)
            rel_landmarks = (self.landmark_pos - self_pos).flatten()

            obs = np.concatenate([self_pos, self_vel, rel_other, rel_landmarks])
            obs_list.append(obs)
        return np.stack(obs_list)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, Dict]:
        """
        Args:
            actions: (num_agents, act_dim) 連続速度指令
        Returns:
            obs: (num_agents, obs_dim)
            rewards: (num_agents,)
            done: bool
            info: dict
        """
        actions = np.clip(actions, -1.0, 1.0)
        self.prev_vel = actions.copy()

        # 位置更新
        self.agent_pos += actions * self.dt * 2.0  # スケール係数
        # 境界クリップ
        self.agent_pos = np.clip(
            self.agent_pos, -self.world_size, self.world_size
        )

        # 報酬計算
        rewards = self._compute_rewards()

        self.steps += 1
        done = self.steps >= self.max_steps

        # 全エージェントの中心と各ランドマークの平均距離を info に記録
        centroid = self.agent_pos.mean(axis=0)
        dists = [np.linalg.norm(centroid - l) for l in self.landmark_pos]
        info = {
            'avg_landmark_dist': np.mean(dists),
            'step': self.steps
        }

        return self._get_obs(), rewards, done, info

    def _compute_rewards(self) -> np.ndarray:
        """協調報酬:
        - 全エージェントの重心と各ランドマークの距離に基づくチーム報酬
        - エージェント同士の衝突ペナルティ
        """
        centroid = self.agent_pos.mean(axis=0)

        # ランドマーク接近報酬 (負の距離)
        landmark_rew = 0.0
        for l_pos in self.landmark_pos:
            dist = np.linalg.norm(centroid - l_pos)
            landmark_rew -= dist * 0.5

        # 衝突ペナルティ (エージェント同士が近すぎる)
        collision_pen = 0.0
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                dist = np.linalg.norm(self.agent_pos[i] - self.agent_pos[j])
                if dist < 0.1:
                    collision_pen -= 1.0

        team_reward = landmark_rew + collision_pen
        # 全エージェントに共通報酬 (完全協調)
        return np.full(self.num_agents, team_reward)

    def render_dict(self) -> Dict:
        """可視化用状態を返す"""
        return {
            'agent_pos': self.agent_pos.copy(),
            'landmark_pos': self.landmark_pos.copy(),
            'world_size': self.world_size
        }
