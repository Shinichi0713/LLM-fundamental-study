"""rl_utils.py -- 学習コードの純 numpy 部分 (PyTorch 非依存なので単体テストできる)"""
from typing import Callable, List

import numpy as np

NAMES = ["agent_0", "agent_1"]
A = len(NAMES)


def stack_obs(obs_list):
    """[obs dict] → (E,A,R,C), (E,A,V)"""
    vis = np.stack([[o[n]["visual"] for n in NAMES] for o in obs_list]).astype(np.float32)
    vec = np.stack([[o[n]["vector"] for n in NAMES] for o in obs_list]).astype(np.float32)
    return vis, vec


def to_env_action(a: np.ndarray) -> dict:
    """(A,4) → {agent: action}。 速度は [-1,1] にクリップ、grip は 0/1 (環境側のヒステリシスで解釈)。"""
    out = {}
    for i, n in enumerate(NAMES):
        x = a[i].astype(np.float32).copy()
        x[:3] = np.clip(x[:3], -1.0, 1.0)
        out[n] = x
    return out


def compute_gae(rew, val, done, last_val, gamma: float, lam: float):
    """GAE(λ)。 rew,val:(T,E,A)  done:(T,E) (1=その step でエピソード終了)  last_val:(E,A)  → adv, ret:(T,E,A)
    done の step では次状態の価値を使わない (時間切れのブートストラップは rew に加算済みの前提)。"""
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


def collect_expert_data(envs: List, expert_fn: Callable, n_samples: int, noise: float = 0.15,
                        max_difficulty: float = 0.5, seed: int = 0, stages=("A", "B", "C")):
    """エキスパート方策のデモ収集 (DART 方式)。 実行する行動には速度ノイズを加えて状態分布を広げ、
    ラベルにはノイズ無しのエキスパート行動を記録する。 エピソードごとにステージ/難易度をランダムに選ぶ。
    返り値: vis (N,R,C), vec (N,V), act (N,4)  (N >= n_samples)"""
    rng = np.random.default_rng(seed)
    E = len(envs)

    def reset(env):
        st = stages[int(rng.integers(len(stages)))]
        return env.reset(seed=int(rng.integers(2 ** 31 - 1)),            # 迷路も再現できるよう環境の乱数を固定
                         options={"stage": st, "difficulty": float(rng.uniform(0.0, max_difficulty))})[0]

    obs_list = [reset(env) for env in envs]
    VIS, VEC, ACT = [], [], []
    for _ in range(int(np.ceil(n_samples / (E * A)))):
        vis, vec = stack_obs(obs_list)
        a_exp = np.stack([[expert_fn(o[n]) for n in NAMES] for o in obs_list])          # (E,A,4)
        VIS.append(vis.reshape(E * A, *vis.shape[2:]))
        VEC.append(vec.reshape(E * A, -1))
        ACT.append(a_exp.reshape(E * A, 4))
        for e, env in enumerate(envs):
            a_exec = a_exp[e].copy()
            a_exec[:, :3] += rng.normal(0.0, noise, size=(A, 3))
            obs, _, term, trunc, _ = env.step(to_env_action(a_exec))
            obs_list[e] = reset(env) if (term[NAMES[0]] or trunc[NAMES[0]]) else obs
    return np.concatenate(VIS), np.concatenate(VEC), np.concatenate(ACT).astype(np.float32)
