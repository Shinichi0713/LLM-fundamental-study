"""rl_utils のテスト (PyTorch 不要)。 python test_rl_utils.py"""
import numpy as np
from rl_utils import compute_gae, collect_expert_data, stack_obs, to_env_action, NAMES
from coop_transport_env import CooperativeTransportEnv, EnvConfig, VEC_DIM
from expert_policy import planner_expert

# 1) GAE を、素朴な(1 系列ずつ・定義どおりの)実装と比較
rng = np.random.default_rng(0)
T, E, A = 12, 3, 2
rew, val = rng.normal(size=(T, E, A)), rng.normal(size=(T, E, A))
done = (rng.random((T, E)) < 0.2).astype(float); last = rng.normal(size=(E, A)); g, lam = 0.99, 0.95
adv, ret = compute_gae(rew, val, done, last, g, lam)
ref = np.zeros_like(rew)
for e in range(E):
    for a in range(A):
        for t in range(T):                      # A_t = Σ_k (γλ)^k δ_{t+k}  (done で打ち切り)
            s, w = 0.0, 1.0
            for k in range(t, T):
                nv = last[e, a] if k == T - 1 else val[k + 1, e, a]
                nt = 1.0 - done[k, e]
                s += w * (rew[k, e, a] + g * nv * nt - val[k, e, a])
                if nt == 0.0: break
                w *= g * lam
            ref[t, e, a] = s
assert np.allclose(adv, ref) and np.allclose(ret, ref + val)
print("OK 1: GAE が定義どおりの実装と一致 (done での打ち切り含む)")

# 2) エキスパートのデモ収集
cfg = EnvConfig(); cfg.term.auto_release_steps = 3
envs = [CooperativeTransportEnv(cfg) for _ in range(3)]
vis, vec, act = collect_expert_data(envs, planner_expert, 600, noise=0.15, max_difficulty=0.3, seed=0)
print(f"OK 2: デモ {vis.shape} {vec.shape} {act.shape} | 行動範囲 [{act[:, :3].min():.2f}, {act[:, :3].max():.2f}] grip率 {act[:, 3].mean():.2f}")
assert vec.shape[1] == VEC_DIM and len(vis) == len(vec) == len(act) >= 600
assert np.all(np.abs(act[:, :3]) <= 1.0) and set(np.unique(act[:, 3])) <= {0.0, 1.0}
assert 0.2 < act[:, 3].mean() < 0.95 and np.isfinite(vis).all() and np.isfinite(vec).all()
# ステージ A/B/C が混ざっているか (stage A は開始時から保持 = held=1)
held = vec[:, 13]
print(f"      保持中の割合 {held.mean():.2f} (A=保持済み開始, B/C=接近から)")
assert 0.1 < held.mean() < 0.99

# 3) 同じ seed なら同じデータ (再現性)
envs2 = [CooperativeTransportEnv(cfg) for _ in range(3)]
v2, x2, a2 = collect_expert_data(envs2, planner_expert, 600, noise=0.15, max_difficulty=0.3, seed=0)
assert np.allclose(a2, act) and np.allclose(x2, vec)
print("OK 3: seed を固定すると、迷路もデモも完全に再現する")
# 4) ノイズ 0 で実行したときエキスパートが解けている (ラベルの質)
ok = []
env = envs[0]
for k in range(6):
    obs, _ = env.reset(seed=k, options={"stage": "B", "difficulty": 0.0})
    while env.agents:
        obs, *_, info = env.step(to_env_action(np.stack([planner_expert(obs[n]) for n in NAMES])))
    ok.append(info["agent_0"]["episode"]["success"])
print("OK 4: ノイズ無しのエキスパート成功率 (stage B)", np.mean(ok)); assert np.mean(ok) >= 0.8
print("ALL OK")
