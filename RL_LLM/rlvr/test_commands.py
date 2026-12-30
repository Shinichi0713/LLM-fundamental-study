"""上位プランナの指令 / 隊形モード / 役割 / 指令追従報酬 / エキスパート方策のテスト (PyTorch 不要)。 python test_commands.py"""
import math
import numpy as np
from coop_transport_env import CooperativeTransportEnv, EnvConfig, VEC_DIM, STATE_DIM
from expert_policy import planner_expert

NAMES = ["agent_0", "agent_1"]
EV = lambda **k: dict(dict(drop=False, hit_drop=False, success=False, attach=False, cargo_hit=False,
                           wall_hit=[False, False], robot_hit=[False, False]), **k)


def fresh(stage="A", d=0.0, seed=0, **over):
    cfg = EnvConfig()
    for k, v in over.items():
        sec, key = k.split("__"); setattr(getattr(cfg, sec), key, v)
    env = CooperativeTransportEnv(cfg)
    env.reset(seed=seed, options={"stage": stage, "difficulty": d})
    return env


# 1) 観測/状態の次元と役割
env = fresh("B")
o = env._obs(0)
assert o["vector"].shape == (VEC_DIM,) == (27,) and env.state().shape == (STATE_DIM,) == (29,)
assert env.role.sum() == 0 and set(env.role.tolist()) == {1, -1}
assert abs(np.linalg.norm(o["vector"][25:27]) - 1.0) < 1e-5 and o["vector"][24] in (0.0, 1.0)
print("OK 1: 観測", o["vector"].shape, "状態", env.state().shape, "| 役割", env.role, "| 軸の長さ=1")

# 2) 指令速度: 広い直線では最大速度 / ゴール内では 0 / 経路方向を向く
env = fresh("A")
m = env.map
env.held = False
env.cargo = m.route[len(m.route) // 3].copy(); env._update_command(force_roles=True)
sp_mid = float(np.linalg.norm(env.cmd))
fd = m.flow_dir(env.cargo)
assert abs(sp_mid - env.cfg.planner.speed) < 1e-6 and float(np.dot(env.cmd / sp_mid, fd)) > 0.99
env.cargo = m.goal_pos.copy(); env._update_command(force_roles=True)
assert float(np.linalg.norm(env.cmd)) == 0.0
print(f"OK 2: 広い直線の指令速度 {sp_mid:.2f} m/s (=最大) / ゴール内 0 / 向きは経路方向")

# 3) 隊形モード: 広い通路は横並び(0), 狭い通路は縦列(1)
wide = fresh("C", 0.0, seed=1); narrow = fresh("C", 1.0, seed=1)
print(f"OK 3: 広い通路(幅{wide.map.report['width_m']:.1f}m) mode={wide.mode} / 狭い通路(幅{narrow.map.report['width_m']:.1f}m) mode={narrow.mode}")
assert wide.mode == 0 and narrow.mode == 1

# 4) 隊形軸は最大 axis_rate でなめらかに回転 (エキスパートで迷路を走らせて全 step 確認)
env = fresh("C", 0.5, seed=2); rate = env.cfg.planner.axis_rate; mx = 0.0; prev = env.axis_ang
obs = {a: env._obs(i) for i, a in enumerate(NAMES)}
for _ in range(300):
    obs, *_ = env.step({a: planner_expert(obs[a]) for a in NAMES})
    if not env.agents: break
    d = abs((env.axis_ang - prev + math.pi) % (2 * math.pi) - math.pi); mx = max(mx, d); prev = env.axis_ang
print(f"OK 4: 軸の最大回転 {mx:.3f} rad/step (上限 {rate})")
assert mx <= rate + 1e-9

# 5) 指令追従報酬: 指令どおり動けば満額, 静止/逆走はほぼ 0, 指令が 0 (ゴール停止) なら 0 (静止で稼げない)
env = fresh("A"); w = env.cfg.reward.track_weight
def set_vel(env, v_world):
    for i in range(2):
        c, s = math.cos(env.yaw[i]), math.sin(env.yaw[i])
        env.vel_b[i][:2] = [c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1]]
cmd = env._cmd_used.copy(); assert np.linalg.norm(cmd) > 0.3
def track(env, v): set_vel(env, v); return env._compute_rewards(EV(), False, False)[1][0]["track"]
r_follow, r_idle, r_back = track(env, cmd), track(env, np.zeros(2)), track(env, -cmd)
env._cmd_used = np.zeros(2); r_goal = track(env, np.zeros(2))
print(f"OK 5: 追従 {r_follow:.4f} (満額 {w}) / 静止 {r_idle:.5f} / 逆走 {r_back:.6f} / 指令0で静止 {r_goal:.4f}")
assert abs(r_follow - w) < 1e-6 and r_idle < 0.01 * w and r_back < 1e-3 * w and r_goal == 0.0

# 6) スイッチ: track_weight=0 / cmd_obs=False
env = fresh("A", reward__track_weight=0.0); set_vel(env, env._cmd_used)
assert env._compute_rewards(EV(), False, False)[1][0]["track"] == 0.0
env = fresh("A", sensor__cmd_obs=False); assert np.all(env._obs(0)["vector"][21:27] == 0.0)
print("OK 6: track_weight=0 / cmd_obs=False で無効化できる")

# 7) エキスパート方策 (自機の局所観測+指令のみ): 分散実行で解けるか
def expert_sr(stage, d, n):
    env = fresh(stage, d); ok = []
    for k in range(n):
        obs, _ = env.reset(seed=k, options={"stage": stage, "difficulty": d})
        while env.agents:
            obs, *_, info = env.step({a: planner_expert(obs[a]) for a in NAMES})
        ok.append(info["agent_0"]["episode"]["success"])
    return float(np.mean(ok))
res = {f"{s}/{d}": expert_sr(s, d, 10) for s, d in [("A", 0), ("B", 0), ("C", 0.0), ("C", 0.3)]}
print("OK 7: エキスパート成功率", res)
assert res["A/0"] >= .9 and res["B/0"] >= .9 and res["C/0.0"] >= .9 and res["C/0.3"] >= .4
print("ALL OK")
