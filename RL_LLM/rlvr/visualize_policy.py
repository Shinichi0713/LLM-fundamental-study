"""
visualize_policy.py -- 学習済み方策(または比較用の手書き/ランダム/静止方策)を動かして GIF 保存 + 診断

  Colab/Jupyter:
      from visualize_policy import VizConfig, run_viz
      run_viz(VizConfig(ckpt=".../runs/actor_final.pt", stage="A", episodes=3, gif="/content/a.gif"))
      from IPython.display import Image; Image("/content/a.gif")
  ターミナル:
      python visualize_policy.py --ckpt runs/actor_final.pt --stage A --episodes 3
      python visualize_policy.py --policy scripted --stage B       # 手書き方策 (PyTorch 不要。環境の健全性確認)

出力
  * GIF : 各フレーム下部に step / 保持状態 / ロボット間距離 / grip 状態 / 方策の grip 確率 / 進捗 / 累積報酬 を表示
  * CSV : 毎ステップの数値トレース (trace_csv)。落下の直前に何が起きたかを後から確認できる
  * 標準出力 : エピソードごとの診断 (落下回数と原因 = stretch(間隔超過) / release(grip 解除), 初回落下step, 保持割合 など)
  * ckpt 方策のとき: 方策の「grip 確率」と探索幅 (log_std) の要約 → 方策崩壊の切り分けに使う
"""
import csv
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

import json

from coop_transport_env import CooperativeTransportEnv, EnvConfig, load_config
from expert_policy import planner_expert
from train_config import parse_cli

NAMES = ["agent_0", "agent_1"]


@dataclass
class VizConfig:
    policy: str = "ckpt"              # ckpt | planner (指令追従のエキスパート) | scripted | random | idle
    ckpt: Optional[str] = None        # actor_*.pt でも ckpt_*.pt (full) でも可
    stage: str = "A"                  # A / B / C
    difficulty: float = 0.0           # stage=C のとき有効
    episodes: int = 3
    seed: int = 1000
    stochastic: bool = False          # False: 決定的 (平均行動 + grip>0.5) / True: 学習時と同じサンプリング
    auto_release: int = 3             # 学習時と同じ値にすること
    env_overrides: Optional[str] = None   # 学習時と同じ JSON を指定 (例: 視野を変えて学習した場合)
    gif: Optional[str] = "viz/episode.gif"
    gif_every: int = 3                # N step ごとに 1 フレーム
    frame_ms: int = 80
    scale: float = 2.5                # 画像の拡大率 (通路部分に切り出した後)
    trace_csv: Optional[str] = "viz/trace.csv"
    device: str = "cpu"
    dim: int = 64                     # ckpt が full でない (args を持たない) 場合のみ使用。学習時と一致させること
    depth: int = 2
    heads: int = 4


# ----------------------------------------------------------------------------
# policies: act(obs) -> (actions dict, extra info dict)
# ----------------------------------------------------------------------------
class CkptPolicy:
    def __init__(self, cfg: VizConfig, env_cfg: EnvConfig):
        import torch
        from networks import Actor
        self.torch = torch
        ck = torch.load(cfg.ckpt, map_location=cfg.device)
        a = ck.get("args") or {}
        enc_kw = dict(n_rays=env_cfg.sensor.n_rays, ray_ch=5, fov_deg=env_cfg.sensor.fov_deg,
                      dim=a.get("dim", cfg.dim), depth=a.get("depth", cfg.depth), heads=a.get("heads", cfg.heads))
        self.actor = Actor(enc_kw).to(cfg.device)
        self.actor.load_state_dict(ck["actor"])
        self.actor.eval()
        self.dev, self.stochastic = cfg.device, cfg.stochastic
        print(f"loaded {cfg.ckpt} (iteration={ck.get('iteration')}, steps={ck.get('steps')}, level={ck.get('level')})")
        print(f"  ネットワーク: dim={enc_kw['dim']} depth={enc_kw['depth']} heads={enc_kw['heads']}")
        print(f"  探索幅 std(vx,vy,omega) = {self.actor.log_std.clamp(-3, 0.5).exp().detach().cpu().numpy().round(3)}")

    def act(self, obs):
        t = self.torch
        vis = t.as_tensor(np.stack([obs[n]["visual"] for n in NAMES]), device=self.dev)
        vec = t.as_tensor(np.stack([obs[n]["vector"] for n in NAMES]), device=self.dev)
        with t.no_grad():
            mu, std, gl = self.actor.params(vis, vec)
            p = t.sigmoid(gl)
            if self.stochastic:
                ac, g = mu + std * t.randn_like(mu), t.bernoulli(p)
            else:
                ac, g = mu, (p > 0.5).float()
        a = t.cat([ac, g[:, None]], -1).cpu().numpy()
        a[:, :3] = np.clip(a[:, :3], -1, 1)
        return {n: a[i].astype(np.float32) for i, n in enumerate(NAMES)}, {"p_grip": p.cpu().numpy()}


class SimplePolicy:
    def __init__(self, kind, env):
        self.kind, self.env = kind, env
        if kind == "scripted":
            from smoke_test import scripted_action
            self.fn = scripted_action

    def act(self, obs):
        if self.kind == "planner":
            return {n: planner_expert(obs[n]) for n in NAMES}, {}
        if self.kind == "scripted":
            return {n: self.fn(obs[n]) for n in NAMES}, {}
        if self.kind == "random":
            return {n: self.env.action_space().sample() for n in NAMES}, {}
        return {n: np.zeros(4, np.float32) for n in NAMES}, {}


# ----------------------------------------------------------------------------
# frame with overlay
# ----------------------------------------------------------------------------
def make_frame(env, text_lines, scale):
    from PIL import Image, ImageDraw
    arr = env.render()
    wall, ppc, m = env.map.wall, 6, 2                      # 通路(空きセル)の外接矩形 + 余白 m セルに切り出す
    xs, ys = np.where(~wall)
    H = wall.shape[1]
    c0, c1 = max(xs.min() - m, 0), min(xs.max() + 1 + m, wall.shape[0])
    r0, r1 = max(H - ys.max() - 1 - m, 0), min(H - ys.min() + m, H)
    img = Image.fromarray(arr[r0 * ppc:r1 * ppc, c0 * ppc:c1 * ppc])
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.NEAREST)
    strip = 18 * len(text_lines) + 8
    canvas = Image.new("RGB", (img.width, img.height + strip), (20, 20, 20))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    for i, line in enumerate(text_lines):
        d.text((6, img.height + 4 + 18 * i), line, fill=(235, 235, 235))
    return canvas


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def run_viz(cfg: VizConfig = None):
    cfg = cfg or parse_cli(cls=VizConfig)
    ov = json.loads(cfg.env_overrides) if isinstance(cfg.env_overrides, str) else cfg.env_overrides
    env_cfg = load_config(ov)
    env_cfg.term.auto_release_steps = cfg.auto_release
    env = CooperativeTransportEnv(env_cfg)
    if cfg.policy == "ckpt":
        assert cfg.ckpt, "policy='ckpt' には ckpt の指定が必要です"
        pol = CkptPolicy(cfg, env_cfg)
    else:
        pol = SimplePolicy(cfg.policy, env)

    frames, rows, summaries = [], [], []
    for ep in range(cfg.episodes):
        obs, _ = env.reset(seed=cfg.seed + ep, options={"stage": cfg.stage, "difficulty": cfg.difficulty})
        cum, info, pgrip_hist = 0.0, {}, []
        while env.agents:
            actions, extra = pol.act(obs)
            obs, rew, term, trunc, info = env.step(actions)
            r = float(np.mean([rew[n] for n in NAMES]))
            cum += r
            sep = float(np.linalg.norm(env.pos[0] - env.pos[1]))
            d_cargo = np.linalg.norm(env.pos - env.cargo, axis=1)
            progress = 1.0 - env.map.geo(env.cargo) / env.map.G0
            pg = extra.get("p_grip")
            if pg is not None:
                pgrip_hist.append((env.held, pg.copy()))
            rows.append(dict(ep=ep, t=env.t, held=int(env.held), sep=round(sep, 3), grip0=int(env.grip[0]), grip1=int(env.grip[1]),
                             p_grip0=None if pg is None else round(float(pg[0]), 3), p_grip1=None if pg is None else round(float(pg[1]), 3),
                             d_cargo0=round(float(d_cargo[0]), 3), d_cargo1=round(float(d_cargo[1]), 3),
                             progress=round(progress, 3), n_drops=env.n_drops, reward=round(r, 4)))
            if cfg.gif and (env.t % cfg.gif_every == 0 or not env.agents):
                pgs = "" if pg is None else f" p_grip=({pg[0]:.2f},{pg[1]:.2f})"
                lines = [f"ep {ep + 1}/{cfg.episodes} [{cfg.policy}] stage={cfg.stage}  t={env.t:3d}  held={'YES' if env.held else 'no '}  sep={sep:.2f}m",
                         f"grip=({int(env.grip[0])},{int(env.grip[1])}){pgs}  progress={progress:+.0%}  drops={env.n_drops}  cum_r={cum:+.2f}",
                         f"cmd={np.linalg.norm(env.cmd):.2f}m/s  formation={'in-line' if env.mode else 'side-by-side'}  role=({int(env.role[0]):+d},{int(env.role[1]):+d})"]
                frames.append(make_frame(env, lines, cfg.scale))
        e = info["agent_0"]["episode"]
        if cfg.gif and frames:
            frames += [frames[-1]] * 8                                  # 終了フレームを少し止める
        summaries.append(e)
        msg = (f"[ep {ep + 1}] success={e['success']} steps={e['steps']} progress={1 - e['final_geo_frac']:+.2f} "
               f"drops={e['drops']} (stretch={e['drops_stretch']}, release={e['drops_release']}) first_drop_t={e['first_drop_t']} "
               f"grips={e['grips']} held_frac={e['held_frac']:.2f} collisions={e['collisions']} return={cum:+.2f}")
        if pgrip_hist:
            h = np.array([x[1].mean() for x in pgrip_hist if x[0]] or [np.nan])
            n = np.array([x[1].mean() for x in pgrip_hist if not x[0]] or [np.nan])
            msg += f"\n        方策の grip 確率: 保持中の平均={np.nanmean(h):.2f} / 未保持の平均={np.nanmean(n):.2f}"
        print(msg)

    print(f"\n成功率 {np.mean([s['success'] for s in summaries]):.2f} | 平均落下 {np.mean([s['drops'] for s in summaries]):.1f} "
          f"| 平均保持割合 {np.mean([s['held_frac'] for s in summaries]):.2f}")
    if cfg.gif and frames:
        os.makedirs(os.path.dirname(cfg.gif) or ".", exist_ok=True)
        from PIL import Image
        W, H = max(f.width for f in frames), max(f.height for f in frames)   # エピソード間でサイズが違うため揃える
        padded = []
        for f in frames:
            c = Image.new("RGB", (W, H), (20, 20, 20))
            c.paste(f, (0, 0))
            padded.append(c)
        frames = padded
        frames[0].save(cfg.gif, save_all=True, append_images=frames[1:], duration=cfg.frame_ms, loop=0)
        print("saved GIF:", cfg.gif, f"({len(frames)} frames)")
    if cfg.trace_csv and rows:
        os.makedirs(os.path.dirname(cfg.trace_csv) or ".", exist_ok=True)
        with open(cfg.trace_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("saved trace:", cfg.trace_csv)
    return summaries


if __name__ == "__main__":
    run_viz()
