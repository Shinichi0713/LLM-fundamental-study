"""
evaluate_maddpg.py
学習済み MADDPG エージェントの評価と可視化

- 学習済みチェックポイントを読み込み
- ノイズなしでエピソードを実行
- エージェント軌跡とランドマークをアニメーション/静的画像で可視化

実行例:
  python evaluate_maddpg.py --load_dir ./maddpg_results --episodes 5 --render
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import torch

from multi_agent_env import MultiAgentEnv
from maddpg_agent import MADDPGAgent


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')

    # 環境
    env = MultiAgentEnv(
        num_agents=args.num_agents,
        num_landmarks=args.num_landmarks,
        world_size=args.world_size,
        dt=args.dt,
        max_steps=args.max_steps,
        seed=args.seed + 1000,
    )

    obs_dim = env.obs_dim
    act_dim = env.act_dim
    total_obs_dim = obs_dim * args.num_agents
    total_act_dim = act_dim * args.num_agents

    # エージェント作成
    agents = [
        MADDPGAgent(
            agent_id=i,
            obs_dim=obs_dim,
            act_dim=act_dim,
            total_obs_dim=total_obs_dim,
            total_act_dim=total_act_dim,
            hidden_dim=args.hidden_dim,
            device=str(device),
        )
        for i in range(args.num_agents)
    ]

    # チェックポイント読み込み
    for i, agent in enumerate(agents):
        ckpt_path = os.path.join(args.load_dir, f"agent{i}_episode{args.load_episode}.pt")
        if os.path.exists(ckpt_path):
            agent.load(ckpt_path)
            print(f"Loaded agent {i} from {ckpt_path}")
        else:
            print(f"Warning: checkpoint not found: {ckpt_path}")

    all_episode_rewards = []
    all_landmark_dists = []

    for ep in range(args.episodes):
        obs = env.reset()
        episode_reward = np.zeros(args.num_agents)
        done = False
        step = 0

        # 軌跡記録
        traj = [env.agent_pos.copy()]
        landmark_traj = [env.landmark_pos.copy()]

        while not done and step < args.max_steps:
            actions = np.array([
                agents[i].select_action(obs[i], noise=False)  # 評価時はノイズなし
                for i in range(args.num_agents)
            ])
            obs, rewards, done, info = env.step(actions)
            episode_reward += rewards
            traj.append(env.agent_pos.copy())
            landmark_traj.append(env.landmark_pos.copy())
            step += 1

        all_episode_rewards.append(episode_reward.mean())
        all_landmark_dists.append(info.get('avg_landmark_dist', 0.0))

        print(f"Episode {ep+1}: Reward={episode_reward.mean():.3f}, "
              f"LandmarkDist={info.get('avg_landmark_dist', 0.0):.3f}, Steps={step}")

        # 可視化
        if args.render:
            traj_array = np.array(traj)  # (steps, num_agents, 2)
            render_trajectory(traj_array, landmark_traj, ep, args)

    print(f"\nAverage Reward: {np.mean(all_episode_rewards):.3f} +/- {np.std(all_episode_rewards):.3f}")
    print(f"Average Landmark Dist: {np.mean(all_landmark_dists):.3f}")


def render_trajectory(traj, landmark_traj, episode_idx, args):
    """エピソード軌跡を静的画像で保存"""
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12', '#9B59B6']

    world = args.world_size
    ax.set_xlim(-world, world)
    ax.set_ylim(-world, world)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(f'Episode {episode_idx + 1} Trajectory')

    # ランドマーク (固定)
    for j, l_pos in enumerate(landmark_traj[0]):
        ax.plot(l_pos[0], l_pos[1], 'k*', markersize=15, label=f'Landmark {j}' if j == 0 else "")

    # エージェント軌跡
    for i in range(args.num_agents):
        x = traj[:, i, 0]
        y = traj[:, i, 1]
        ax.plot(x, y, color=colors[i % len(colors)], alpha=0.5, linewidth=1)
        ax.plot(x[0], y[0], 'o', color=colors[i % len(colors)], markersize=8,
                label=f'Agent {i} start')
        ax.plot(x[-1], y[-1], 's', color=colors[i % len(colors)], markersize=8,
                label=f'Agent {i} end')

    ax.legend(loc='upper right', fontsize=8)
    save_path = os.path.join(args.load_dir, f'trajectory_ep{episode_idx + 1}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved trajectory to {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate MADDPG')
    parser.add_argument('--load_dir', type=str, default='./maddpg_results')
    parser.add_argument('--load_episode', type=int, default=5000)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--num_agents', type=int, default=3)
    parser.add_argument('--num_landmarks', type=int, default=2)
    parser.add_argument('--world_size', type=float, default=2.0)
    parser.add_argument('--dt', type=float, default=0.1)
    parser.add_argument('--max_steps', type=int, default=100)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--render', action='store_true', help='Save trajectory plots')
    args = parser.parse_args()

    evaluate(args)
