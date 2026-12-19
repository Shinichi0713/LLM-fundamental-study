"""
train_maddpg.py
MADDPG マルチエージェント学習スクリプト

- MADDPG による協調学習
- Experience Replay
- Target Network Soft Update
- 学習曲線の記録と可視化

実行例:
  python train_maddpg.py --episodes 5000 --batch_size 256 --seed 42
"""

import os
import argparse
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from multi_agent_env import MultiAgentEnv
from maddpg_agent import MADDPGAgent
from replay_buffer import MultiAgentReplayBuffer


def train_maddpg(args):
    # デバイス設定
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')
    print(f"Device: {device}")

    # 環境
    env = MultiAgentEnv(
        num_agents=args.num_agents,
        num_landmarks=args.num_landmarks,
        world_size=args.world_size,
        dt=args.dt,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    obs_dim = env.obs_dim
    act_dim = env.act_dim
    total_obs_dim = obs_dim * args.num_agents
    total_act_dim = act_dim * args.num_agents

    print(f"Agents: {args.num_agents}, Obs dim: {obs_dim}, Act dim: {act_dim}")

    # エージェント群
    agents = [
        MADDPGAgent(
            agent_id=i,
            obs_dim=obs_dim,
            act_dim=act_dim,
            total_obs_dim=total_obs_dim,
            total_act_dim=total_act_dim,
            hidden_dim=args.hidden_dim,
            lr_actor=args.lr_actor,
            lr_critic=args.lr_critic,
            gamma=args.gamma,
            tau=args.tau,
            device=str(device),
        )
        for i in range(args.num_agents)
    ]

    # リプレイバッファ
    replay_buffer = MultiAgentReplayBuffer(
        num_agents=args.num_agents,
        obs_dim=obs_dim,
        act_dim=act_dim,
        buffer_size=args.buffer_size,
        seed=args.seed,
    )

    # 学習ログ
    episode_rewards = []
    avg_rewards = []
    landmark_dists = []

    os.makedirs(args.save_dir, exist_ok=True)

    # ===== 学習ループ =====
    for episode in tqdm(range(1, args.episodes + 1), desc="Training"):
        obs = env.reset()
        for agent in agents:
            agent.reset_noise()

        episode_reward = np.zeros(args.num_agents)
        done = False
        step = 0

        while not done and step < args.max_steps:
            # 各エージェントが行動を選択
            actions = np.array([
                agents[i].select_action(obs[i], noise=True)
                for i in range(args.num_agents)
            ])

            next_obs, rewards, done, info = env.step(actions)
            episode_reward += rewards

            replay_buffer.add(obs, actions, rewards, next_obs, done)
            obs = next_obs
            step += 1

            # 学習更新
            if len(replay_buffer) >= args.batch_size:
                update(agents, replay_buffer, args.batch_size, args.num_agents)

        # ログ記録
        episode_rewards.append(episode_reward.mean())
        landmark_dists.append(info.get('avg_landmark_dist', 0.0))
        avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        avg_rewards.append(avg_reward)

        if episode % args.log_interval == 0:
            print(f"
Episode {episode}: "
                  f"Reward={episode_rewards[-1]:.3f}, "
                  f"Avg(100)={avg_reward:.3f}, "
                  f"LandmarkDist={landmark_dists[-1]:.3f}, "
                  f"Buffer={len(replay_buffer)}")

        # チェックポイント保存
        if episode % args.save_interval == 0:
            save_agents(agents, args.save_dir, episode)

    # ===== 学習完了 =====
    print("\nTraining completed.")

    # 結果保存
    results = {
        'episode_rewards': episode_rewards,
        'avg_rewards': avg_rewards,
        'landmark_dists': landmark_dists,
        'args': vars(args),
    }
    np.save(os.path.join(args.save_dir, 'results.npy'), results)

    # グラフ描画
    plot_results(results, args.save_dir)

    return agents, results


def update(agents, replay_buffer, batch_size, num_agents):
    """MADDPG 更新ステップ"""
    obs, act, rew, next_obs, done = replay_buffer.sample(batch_size)
    device = agents[0].device

    obs = obs.to(device)           # (B, N, obs_dim)
    act = act.to(device)           # (B, N, act_dim)
    rew = rew.to(device)           # (B, N)
    next_obs = next_obs.to(device) # (B, N, obs_dim)
    done = done.to(device)         # (B, 1)

    # 全エージェントの観測・行動を連結 (Centralised Critic 用)
    obs_flat = obs.view(batch_size, -1)       # (B, N*obs_dim)
    act_flat = act.view(batch_size, -1)       # (B, N*act_dim)
    next_obs_flat = next_obs.view(batch_size, -1)

    for i, agent in enumerate(agents):
        # ===== Critic 更新 =====
        with torch.no_grad():
            # 次状態でのターゲット行動
            next_actions = torch.stack([
                agents[j].actor_target(next_obs[:, j])
                for j in range(num_agents)
            ], dim=1)  # (B, N, act_dim)
            next_act_flat = next_actions.view(batch_size, -1)

            # ターゲット Q 値
            target_q = agent.critic_target(next_obs_flat, next_act_flat)
            target_q = rew[:, i:i+1] + agent.gamma * target_q * (1 - done)

        # 現在の Q 値
        current_q = agent.critic(obs_flat, act_flat)
        critic_loss = F.mse_loss(current_q, target_q)

        agent.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 1.0)
        agent.critic_optimizer.step()

        # ===== Actor 更新 =====
        # 現在の観測での Actor の行動
        actor_actions = torch.stack([
            agents[j].actor(obs[:, j]) if j == i else agents[j].actor(obs[:, j]).detach()
            for j in range(num_agents)
        ], dim=1)  # (B, N, act_dim)
        actor_act_flat = actor_actions.view(batch_size, -1)

        actor_loss = -agent.critic(obs_flat, actor_act_flat).mean()

        agent.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
        agent.actor_optimizer.step()

        # ===== ターゲットネットワーク ソフト更新 =====
        agent.soft_update(agent.actor, agent.actor_target)
        agent.soft_update(agent.critic, agent.critic_target)


def save_agents(agents, save_dir, episode):
    for i, agent in enumerate(agents):
        path = os.path.join(save_dir, f"agent{i}_episode{episode}.pt")
        agent.save(path)


def plot_results(results, save_dir):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    axes[0].plot(results['episode_rewards'], alpha=0.3, label='Episode Reward')
    axes[0].plot(results['avg_rewards'], label='Avg Reward (100 ep)', linewidth=2)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('MADDPG Training: Episode Rewards')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(results['landmark_dists'], label='Avg Landmark Distance', color='orange')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Distance')
    axes[1].set_title('Landmark Distance (lower is better)')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curve.png'), dpi=150)
    print(f"Saved training curve to {save_dir}/training_curve.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MADDPG')
    parser.add_argument('--num_agents', type=int, default=3)
    parser.add_argument('--num_landmarks', type=int, default=2)
    parser.add_argument('--world_size', type=float, default=2.0)
    parser.add_argument('--dt', type=float, default=0.1)
    parser.add_argument('--max_steps', type=int, default=100)
    parser.add_argument('--episodes', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--buffer_size', type=int, default=int(1e6))
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--lr_actor', type=float, default=1e-3)
    parser.add_argument('--lr_critic', type=float, default=1e-3)
    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--tau', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--save_dir', type=str, default='./maddpg_results')
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--save_interval', type=int, default=1000)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_maddpg(args)
