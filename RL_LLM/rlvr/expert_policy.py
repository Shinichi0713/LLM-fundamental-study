"""expert_policy.py -- 観測(自機の局所観測 + 上位プランナの指令)だけで動くエキスパート方策 (numpy のみ)

  * 各ロボットが独立に、自分の観測だけから行動を決める (分散実行と同じ条件)
  * 未把持: 荷物の左右(進行方向に直交する側, 相手と反対側)へ接近し、近づいたら grip
  * 把持中: 指令速度 + 自分のスロット(荷物中心から role × d0/2 の位置)へ戻すばね + 進行方向を向く旋回
  * ゴール内: 停止して grip を切る (解除 → 成功)
用途: ① 模倣学習(BC)の教師データ  ② 環境/指令設計が「指令どおりに追従すれば解ける」ことの検証
観測ベクトルのレイアウトは coop_transport_env._obs と一致させること (idx: cargo_rel 10:12, held 13, nav 16:18, in_goal 19,
cmd 21:23, role 23, mode 24, axis 25:27)。
"""
import numpy as np

D0 = 0.8           # 把持中の目標ロボット間距離 (RewardConfig.constellation_pair_dist と同じ)
APPROACH_R = 0.5   # 未把持時に荷物中心から立つ距離 (ロボット半径+荷物半径=0.45 より外側, 間隔上限 1.2 の内側)


def planner_expert(ob, max_range: float = 6.0, kp_slot: float = 1.5, kp_yaw: float = 1.5) -> np.ndarray:
    v = ob["vector"]
    cargo_avail, held, in_goal = v[12] > 0.5, v[13] > 0.5, v[19] > 0.5
    cargo_rel = v[10:12] * max_range
    nav, cmd, role, axis = v[16:18], v[21:23], v[23], v[25:27]
    a = np.zeros(4, np.float32)
    if np.linalg.norm(nav) > 0.3:                                   # 進行方向(経路)へ機首を向ける
        a[2] = np.clip(kp_yaw * np.arctan2(nav[1], nav[0]), -1.0, 1.0)
    if held:
        slot_rel = cargo_rel + role * (D0 / 2.0) * axis             # 自分のスロットまでのベクトル (自機座標)
        vel = cmd + kp_slot * slot_rel
        a[3] = 0.0 if in_goal else 1.0
    elif cargo_avail:
        # 接近は常に荷物の左右(進行方向に直交する側)から: 縦列モードでも 2 台が同じ線上で渋滞しないようにする。
        # 側は「相手と反対側」(相手が自分の左にいれば右側, 右にいれば左側)。相手と同列で決まらないときは role で決める。
        n = np.array([-nav[1], nav[0]]) if np.linalg.norm(nav) > 0.3 else np.array([-axis[1], axis[0]])
        n = n / (np.linalg.norm(n) + 1e-9)
        pside = float(np.dot(v[4:6], n))
        side = -np.sign(pside) if abs(pside) > 0.02 else float(role)
        target = cargo_rel + side * APPROACH_R * n
        vel = 1.5 * target
        a[3] = 1.0 if np.linalg.norm(cargo_rel) < 0.7 else 0.0
    else:
        vel = 0.7 * nav
    a[:2] = np.clip(vel, -1.0, 1.0)
    return a
