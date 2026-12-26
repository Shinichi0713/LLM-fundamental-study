"""
シンプルなワールドモデルの例

このスクリプトは、ワールドモデルの最小構成を示します。
1. 小さな2D環境(GridWorld)でランダムにデータを集める
2. ニューラルネットで「世界の動き」(次状態・報酬)を学習する
3. 学習したモデルの中だけで未来をシミュレーション(想像)して行動を選ぶ

ポイント:
- 実環境の代わりに「学習したモデル」で先読みするのがワールドモデルの基本アイデア
- ここでは分かりやすさ優先で、状態は (x, y) の2次元ベクトルにしている
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ------------------------------------------------------------
# 1. シンプルな環境
# ------------------------------------------------------------
@dataclass
class StepResult:
    state: torch.Tensor
    reward: float
    done: bool


class GridWorld:
    """(0,0)〜(size-1,size-1) の2Dグリッド。ゴールに到達すると報酬+1。"""

    def __init__(self, size: int = 5, max_steps: int = 20):
        self.size = size
        self.max_steps = max_steps
        self.goal = torch.tensor([size - 1, size - 1], dtype=torch.float32)
        # action: 0=up, 1=down, 2=left, 3=right
        self.action_to_delta = {
            0: torch.tensor([0.0, 1.0]),
            1: torch.tensor([0.0, -1.0]),
            2: torch.tensor([-1.0, 0.0]),
            3: torch.tensor([1.0, 0.0]),
        }
        self.state = torch.zeros(2, dtype=torch.float32)
        self.steps = 0

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def state_dim(self) -> int:
        return 2

    def reset(self, start: Tuple[int, int] = (0, 0)) -> torch.Tensor:
        self.state = torch.tensor(start, dtype=torch.float32)
        self.steps = 0
        return self.state.clone()

    def step(self, action: int) -> StepResult:
        self.steps += 1
        delta = self.action_to_delta[int(action)]
        next_state = torch.clamp(self.state + delta, min=0.0, max=float(self.size - 1))

        # ゴールに近づいたら小さな報酬、到達したら大きな報酬
        prev_dist = torch.linalg.norm(self.goal - self.state).item()
        next_dist = torch.linalg.norm(self.goal - next_state).item()
        reward = (prev_dist - next_dist) - 0.01  # 1ステップのコスト
        done = False
        if torch.equal(next_state, self.goal):
            reward += 1.0
            done = True
        if self.steps >= self.max_steps:
            done = True

        self.state = next_state
        return StepResult(state=next_state.clone(), reward=float(reward), done=done)


# ------------------------------------------------------------
# 2. ワールドモデル (次状態と報酬を予測)
# ------------------------------------------------------------
class WorldModel(nn.Module):
    """
    入力: 状態 s_t と 行動 a_t
    出力: 次状態の予測 s_{t+1}, 報酬の予測 r_t, 終了確率 done_t

    これが「環境のシミュレータ」をニューラルネットで近似したもの。
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.backbone = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.next_state_head = nn.Linear(hidden_dim, state_dim)
        self.reward_head = nn.Linear(hidden_dim, 1)
        self.done_head = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor, action_one_hot: torch.Tensor):
        x = torch.cat([state, action_one_hot], dim=-1)
        feat = self.backbone(x)
        next_state = self.next_state_head(feat)
        reward = self.reward_head(feat).squeeze(-1)
        done_logit = self.done_head(feat).squeeze(-1)
        return next_state, reward, done_logit

    def predict_next(self, state: torch.Tensor, action: int) -> Tuple[torch.Tensor, float, float]:
        """単一サンプル用の便利関数。"""
        self.eval()
        with torch.no_grad():
            action_one_hot = F.one_hot(
                torch.tensor([action]), num_classes=self.action_dim
            ).float()
            if state.dim() == 1:
                state = state.unsqueeze(0)
            next_state, reward, done_logit = self.forward(state, action_one_hot)
            done_prob = torch.sigmoid(done_logit).item()
        return next_state.squeeze(0), float(reward.item()), float(done_prob)


# ------------------------------------------------------------
# 3. データ収集
# ------------------------------------------------------------
def collect_random_data(env: GridWorld, num_episodes: int = 300) -> dict:
    """ランダム方策で環境を動かし、遷移データを集める。"""
    states: List[torch.Tensor] = []
    actions: List[int] = []
    next_states: List[torch.Tensor] = []
    rewards: List[float] = []
    dones: List[float] = []

    for _ in range(num_episodes):
        s = env.reset(start=(random.randint(0, env.size - 1), random.randint(0, env.size - 1)))
        done = False
        while not done:
            a = random.randrange(env.action_dim)
            result = env.step(a)
            states.append(s.clone())
            actions.append(a)
            next_states.append(result.state.clone())
            rewards.append(result.reward)
            dones.append(1.0 if result.done else 0.0)
            s = result.state
            done = result.done

    return {
        "states": torch.stack(states),  # (N, state_dim)
        "actions": torch.tensor(actions, dtype=torch.long),  # (N,)
        "next_states": torch.stack(next_states),  # (N, state_dim)
        "rewards": torch.tensor(rewards, dtype=torch.float32),  # (N,)
        "dones": torch.tensor(dones, dtype=torch.float32),  # (N,)
    }


# ------------------------------------------------------------
# 4. ワールドモデルの学習
# ------------------------------------------------------------
def train_world_model(model: WorldModel, data: dict, epochs: int = 30, batch_size: int = 64, lr: float = 1e-3):
    dataset = TensorDataset(
        data["states"],
        data["actions"],
        data["next_states"],
        data["rewards"],
        data["dones"],
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_state_loss = 0.0
        total_reward_loss = 0.0
        total_done_loss = 0.0
        n = 0

        for states, actions, next_states, rewards, dones in loader:
            action_one_hot = F.one_hot(actions, num_classes=model.action_dim).float()
            pred_next, pred_reward, pred_done_logit = model(states, action_one_hot)

            # 次状態・報酬・終了の3つを同時に学習する
            state_loss = F.mse_loss(pred_next, next_states)
            reward_loss = F.mse_loss(pred_reward, rewards)
            done_loss = F.binary_cross_entropy_with_logits(pred_done_logit, dones)
            loss = state_loss + reward_loss + 0.1 * done_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = states.size(0)
            total_loss += loss.item() * bs
            total_state_loss += state_loss.item() * bs
            total_reward_loss += reward_loss.item() * bs
            total_done_loss += done_loss.item() * bs
            n += bs

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"epoch {epoch:>3d} | loss={total_loss / n:.4f} "
                f"(state={total_state_loss / n:.4f}, reward={total_reward_loss / n:.4f}, done={total_done_loss / n:.4f})"
            )


# ------------------------------------------------------------
# 5. 学習したワールドモデルを使った計画 (想像ロールアウト)
# ------------------------------------------------------------
def imagine_rollout(
    model: WorldModel,
    start_state: torch.Tensor,
    action_sequence: List[int],
) -> Tuple[List[torch.Tensor], List[float], List[float]]:
    """実環境を使わず、モデル内部だけで未来をシミュレーションする。"""
    state = start_state.clone()
    imagined_states = [state.clone()]
    imagined_rewards: List[float] = []
    imagined_done_probs: List[float] = []

    for action in action_sequence:
        state, reward, done_prob = model.predict_next(state, action)
        # 予測が暴走しないように状態の範囲を軽く制限する
        state = torch.clamp(state, min=0.0, max=10.0)
        imagined_states.append(state.clone())
        imagined_rewards.append(reward)
        imagined_done_probs.append(done_prob)

    return imagined_states, imagined_rewards, imagined_done_probs


def plan_with_model(
    model: WorldModel,
    state: torch.Tensor,
    action_dim: int,
    horizon: int = 6,
    num_candidates: int = 256,
) -> int:
    """
    ランダムシューティングによる簡単なプランニング。
    複数の行動系列を「頭の中で」試し、合計報酬が最大の系列の先頭行動を選ぶ。
    """
    best_score = -math.inf
    best_first_action = 0

    for _ in range(num_candidates):
        action_seq = [random.randrange(action_dim) for _ in range(horizon)]
        _, rewards, done_probs = imagine_rollout(model, state, action_seq)

        # 終了確率が高くなった後の報酬は少し割り引く
        score = 0.0
        alive = 1.0
        for r, d_prob in zip(rewards, done_probs):
            score += alive * r
            alive *= (1.0 - d_prob)
        score += alive * 0.0

        if score > best_score:
            best_score = score
            best_first_action = action_seq[0]

    return best_first_action


# ------------------------------------------------------------
# 6. 実環境での評価
# ------------------------------------------------------------
def run_episode_with_planner(env: GridWorld, model: WorldModel, max_steps: int = 20) -> Tuple[List[Tuple[int, int]], float]:
    state = env.reset(start=(0, 0))
    trajectory = [(int(state[0].item()), int(state[1].item()))]
    total_reward = 0.0

    for _ in range(max_steps):
        action = plan_with_model(model, state, env.action_dim, horizon=6, num_candidates=256)
        result = env.step(action)
        state = result.state
        total_reward += result.reward
        trajectory.append((int(round(state[0].item())), int(round(state[1].item()))))
        if result.done:
            break

    return trajectory, total_reward


def run_random_episode(env: GridWorld, max_steps: int = 20) -> Tuple[List[Tuple[int, int]], float]:
    state = env.reset(start=(0, 0))
    trajectory = [(int(state[0].item()), int(state[1].item()))]
    total_reward = 0.0
    for _ in range(max_steps):
        action = random.randrange(env.action_dim)
        result = env.step(action)
        state = result.state
        total_reward += result.reward
        trajectory.append((int(round(state[0].item())), int(round(state[1].item()))))
        if result.done:
            break
    return trajectory, total_reward


# ------------------------------------------------------------
# 7. メイン
# ------------------------------------------------------------
def main():
    random.seed(0)
    torch.manual_seed(0)

    env = GridWorld(size=5, max_steps=20)
    model = WorldModel(state_dim=env.state_dim, action_dim=env.action_dim, hidden_dim=64)

    print("=== 1. ランダム行動でデータ収集 ===")
    data = collect_random_data(env, num_episodes=400)
    print(f"収集した遷移数: {len(data['states'])}")

    print("\n=== 2. ワールドモデルを学習 ===")
    train_world_model(model, data, epochs=30, batch_size=64, lr=1e-3)

    print("\n=== 3. 学習したモデルで「想像ロールアウト」 ===")
    start_state = torch.tensor([0.0, 0.0])
    example_actions = [3, 3, 0, 0, 3, 0]  # right, right, up, up, right, up
    imag_states, imag_rewards, imag_done_probs = imagine_rollout(model, start_state, example_actions)
    print("行動系列:", example_actions)
    for t, (s, r, d) in enumerate(zip(imag_states[1:], imag_rewards, imag_done_probs), start=1):
        print(
            f" t={t}: pred_state=({s[0].item(): .2f}, {s[1].item(): .2f}), "
            f"pred_reward={r: .3f}, done_prob={d: .3f}"
        )

    print("\n=== 4. 実環境でプランニング実行 ===")
    planned_traj, planned_reward = run_episode_with_planner(env, model, max_steps=20)
    print(f"プランナー軌跡: {planned_traj}")
    print(f"プランナー合計報酬: {planned_reward:.3f}")

    random_traj, random_reward = run_random_episode(env, max_steps=20)
    print(f"ランダム軌跡(参考): {random_traj}")
    print(f"ランダム合計報酬(参考): {random_reward:.3f}")

    reached = planned_traj[-1] == (env.size - 1, env.size - 1)
    print(f"\nゴール到達: {'Yes' if reached else 'No'}")


if __name__ == "__main__":
    main()
