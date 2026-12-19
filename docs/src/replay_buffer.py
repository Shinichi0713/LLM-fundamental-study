"""
replay_buffer.py
マルチエージェント用 Experience Replay Buffer

- 全エージェントの観測・行動・報酬・次観測・終了フラグを保存
- ランダムサンプリング (uniform) または PER (Prioritized Experience Replay) 対応
"""

import numpy as np
import torch
from typing import Tuple, Dict, List
from collections import deque


class MultiAgentReplayBuffer:
    """マルチエージェント用リプレイバッファ"""
    def __init__(self, num_agents: int, obs_dim: int, act_dim: int,
                 buffer_size: int = int(1e6), seed: int = 0):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.buffer_size = buffer_size

        self.rng = np.random.default_rng(seed)

        # 各エージェントごとのバッファ
        self.obs_buf = np.zeros((buffer_size, num_agents, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((buffer_size, num_agents, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros((buffer_size, num_agents), dtype=np.float32)
        self.next_obs_buf = np.zeros((buffer_size, num_agents, obs_dim), dtype=np.float32)
        self.done_buf = np.zeros((buffer_size, 1), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray,
            next_obs: np.ndarray, done: bool):
        """遷移を追加
        Args:
            obs:      (num_agents, obs_dim)
            act:      (num_agents, act_dim)
            rew:      (num_agents,)
            next_obs: (num_agents, obs_dim)
            done:     bool
        """
        idx = self.ptr % self.buffer_size
        self.obs_buf[idx] = obs
        self.act_buf[idx] = act
        self.rew_buf[idx] = rew
        self.next_obs_buf[idx] = next_obs
        self.done_buf[idx] = float(done)

        self.ptr += 1
        self.size = min(self.size + 1, self.buffer_size)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """ランダムサンプリング
        Returns:
            obs, act, rew, next_obs, done (各 torch.Tensor)
        """
        indices = self.rng.integers(0, self.size, size=batch_size)

        obs = torch.FloatTensor(self.obs_buf[indices])
        act = torch.FloatTensor(self.act_buf[indices])
        rew = torch.FloatTensor(self.rew_buf[indices])
        next_obs = torch.FloatTensor(self.next_obs_buf[indices])
        done = torch.FloatTensor(self.done_buf[indices])

        return obs, act, rew, next_obs, done

    def __len__(self):
        return self.size


class PrioritizedReplayBuffer(MultiAgentReplayBuffer):
    """優先度付き経験再生 (PER) 版
    TD誤差が大きい遷移を優先的にサンプリング
    """
    def __init__(self, num_agents: int, obs_dim: int, act_dim: int,
                 buffer_size: int = int(1e6), alpha: float = 0.6,
                 beta: float = 0.4, beta_increment: float = 0.001, seed: int = 0):
        super().__init__(num_agents, obs_dim, act_dim, buffer_size, seed)
        self.alpha = alpha          # 優先度の指数
        self.beta = beta            # 重要度サンプリング補正の指数
        self.beta_increment = beta_increment
        self.max_priority = 1.0

        # 優先度ツリー (簡易版: 配列で管理)
        self.priorities = np.zeros(buffer_size, dtype=np.float32)

    def add(self, obs, act, rew, next_obs, done):
        """新規遷移は最大優先度で追加"""
        idx = self.ptr % self.buffer_size
        super().add(obs, act, rew, next_obs, done)
        self.priorities[idx] = self.max_priority

    def sample(self, batch_size: int):
        """優先度に基づくサンプリング + IS重み"""
        if self.size < batch_size:
            batch_size = self.size

        # 優先度に基づく確率
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = self.rng.choice(self.size, size=batch_size, p=probs, replace=False)

        # 重要度サンプリング重み
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        obs = torch.FloatTensor(self.obs_buf[indices])
        act = torch.FloatTensor(self.act_buf[indices])
        rew = torch.FloatTensor(self.rew_buf[indices])
        next_obs = torch.FloatTensor(self.next_obs_buf[indices])
        done = torch.FloatTensor(self.done_buf[indices])
        weights = torch.FloatTensor(weights)
        indices_t = torch.LongTensor(indices)

        return obs, act, rew, next_obs, done, weights, indices_t

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """TD誤差に基づいて優先度を更新"""
        for idx, prio in zip(indices, priorities):
            self.priorities[idx] = prio + 1e-6  # 微小値を加算
            self.max_priority = max(self.max_priority, prio)
