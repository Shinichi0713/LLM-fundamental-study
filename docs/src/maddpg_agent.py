"""
maddpg_agent.py
MADDPG (Multi-Agent Deep Deterministic Policy Gradient) エージェント実装

- Actor: 各エージェントが自観測から決定論的行動を出力
- Critic: Centralised (全エージェントの観測と行動を入力) して状態価値を推定
- Target Network + Soft Update
- Ornstein-Uhlenbeck Noise (探索)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import List, Tuple


# ============================================================
#  ネットワーク定義
# ============================================================
class Actor(nn.Module):
    """Actorネットワーク: 観測 -> 行動
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),  # 行動を [-1, 1] に正規化
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class CentralisedCritic(nn.Module):
    """Centralised Critic: 全エージェントの観測と行動 -> Q値
    """
    def __init__(self, total_obs_dim: int, total_act_dim: int,
                 hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(total_obs_dim + total_act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (B, total_obs_dim) 全エージェントの観測を連結
            act: (B, total_act_dim) 全エージェントの行動を連結
        """
        x = torch.cat([obs, act], dim=-1)
        return self.net(x)


# ============================================================
#  Ornstein-Uhlenbeck Noise
# ============================================================
class OUNoise:
    """Ornstein-Uhlenbeck プロセスによる探索ノイズ"""
    def __init__(self, action_dim: int, mu: float = 0.0,
                 theta: float = 0.15, sigma: float = 0.2, seed: int = 0):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.state = np.ones(self.action_dim) * self.mu

    def sample(self) -> np.ndarray:
        dx = self.theta * (self.mu - self.state) +              self.sigma * self.rng.standard_normal(self.action_dim)
        self.state += dx
        return self.state


# ============================================================
#  MADDPG エージェント
# ============================================================
class MADDPGAgent:
    """単一エージェントの MADDPG 構成 (Actor + Centralised Critic)"""
    def __init__(self,
                 agent_id: int,
                 obs_dim: int,
                 act_dim: int,
                 total_obs_dim: int,
                 total_act_dim: int,
                 hidden_dim: int = 256,
                 lr_actor: float = 1e-3,
                 lr_critic: float = 1e-3,
                 gamma: float = 0.95,
                 tau: float = 0.01,
                 device: str = 'cpu'):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        # Actor
        self.actor = Actor(obs_dim, act_dim, hidden_dim).to(self.device)
        self.actor_target = Actor(obs_dim, act_dim, hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)

        # Centralised Critic (このエージェント専用の Critic)
        self.critic = CentralisedCritic(total_obs_dim, total_act_dim,
                                        hidden_dim).to(self.device)
        self.critic_target = CentralisedCritic(total_obs_dim, total_act_dim,
                                               hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # 探索ノイズ
        self.noise = OUNoise(act_dim, seed=agent_id)

    def select_action(self, obs: np.ndarray, noise: bool = True) -> np.ndarray:
        """観測から行動を選択"""
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            act = self.actor(obs_t).cpu().numpy()[0]
        if noise:
            act += self.noise.sample()
        return np.clip(act, -1.0, 1.0)

    def reset_noise(self):
        self.noise.reset()

    def soft_update(self, local_model: nn.Module, target_model: nn.Module):
        """ターゲットネットワークのソフト更新"""
        for param, target_param in zip(local_model.parameters(),
                                       target_model.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )

    def save(self, path: str):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.actor_target.load_state_dict(ckpt['actor'])
        self.critic_target.load_state_dict(ckpt['critic'])
        self.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
        self.critic_optimizer.load_state_dict(ckpt['critic_optimizer'])
