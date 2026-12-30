"""
train_mappo.py -- MAPPO (CTDE, パラメータ共有) + ViT-RoPE + ステージカリキュラム + 模倣学習ウォームスタート

  python train_mappo.py --smoke                       # 動作確認 (数十秒)
  python train_mappo.py --iters 2000 --n-envs 16      # 本学習 (BC → PPO。A→B→C を自動昇格)
  python train_mappo.py --bc-steps 0                  # BC なし (PPO のみ)
  python train_mappo.py --no-curriculum --stage C --difficulty 0.3
  python train_mappo.py --resume latest                # 中断した学習を latest.pt から再開 (optimizer/カリキュラムも復元)
  python train_mappo.py --eval runs/actor_final.pt --stage C --difficulty 0.5
  python train_mappo.py --env-overrides '{"reward": {"track_weight": 0.0}}'   # アブレーション: 指令追従報酬なし

要点
  * Actor は局所観測のみ (分散実行)。Critic は global state(特権情報込み) + 自分の観測 + agent id (集中学習, per-agent 価値)
  * 上位プランナの指令 (速度/役割/隊形) は観測に入る。下位方策はこの指令を追従する (decPLM 流)
  * BC: planner_expert (自機の観測だけで動く) のデモで Actor を事前学習 → critic_warmup_iters の間 Actor を固定して Critic を温め → PPO
  * Critic の推論は 1 step ごとではなくロールアウト後に一括 (高速化)。時間切れ(truncation)は最終状態の価値でブートストラップ
  * γ は環境の RewardConfig.gamma を使う (ポテンシャル整形の前提。ずらさないこと)
"""
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from coop_transport_env import (CooperativeTransportEnv, EnvConfig, StageCurriculum, STATE_DIM, REWARD_KEYS, load_config)
from networks import Actor, Critic, ValueNorm, mirror_consistency_loss
from checkpoint import CheckpointConfig, CheckpointManager
from train_config import TrainConfig, parse_cli
from rl_utils import NAMES, A, stack_obs, to_env_action, compute_gae, collect_expert_data
from expert_policy import planner_expert

# ============================================================================
# ★ チェックポイント設定 (ここを編集。CLI 引数を指定した項目だけ上書きされる) ★
# ============================================================================
CKPT = CheckpointConfig(
    out_dir="runs",
    save_every_iters=50,    # N イテレーションごとに保存 (0 で無効)
    save_every_steps=0,     # N 環境ステップごとに保存 (0 で無効)。例: 500_000
    keep_last=5,            # 周期保存の保持数 (0 で全保持)
    save_latest=True,       # latest.pt を毎回上書き (--resume latest 用)
    save_actor_only=True,   # 軽量な actor のみのファイルも保存
    save_final=True,
    save_best=True,         # カリキュラム段階ごとのベスト
    best_metric="success",  # "success" | "return"
    best_window=50,
    best_min_episodes=20,
)


class Trainer:
    def __init__(self, args):
        self.args = args
        self.dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
        print(f"device: {self.dev}" + (f" ({torch.cuda.get_device_name(0)})" if self.dev.type == "cuda" else ""))
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        ov = args.env_overrides
        ov = json.loads(ov) if isinstance(ov, str) else ov          # JSON 文字列 / dict / None
        self.cfg = load_config(ov)
        self.cfg.term.auto_release_steps = args.auto_release
        self.gamma = self.cfg.reward.gamma
        if ov:
            print("環境設定の上書き:", ov)
        self.envs = [CooperativeTransportEnv(self.cfg) for _ in range(args.n_envs)]
        self.cur = None if args.no_curriculum else StageCurriculum(window=50)
        self.fixed_opts = {"stage": args.stage, "difficulty": args.difficulty}
        s = self.cfg.sensor
        enc_kw = dict(n_rays=s.n_rays, ray_ch=5, fov_deg=s.fov_deg, dim=args.dim, depth=args.depth, heads=args.heads)
        self.actor = Actor(enc_kw, init_log_std=args.init_log_std).to(self.dev)
        self.critic = Critic(enc_kw, STATE_DIM, A).to(self.dev)
        self.vnorm = ValueNorm().to(self.dev)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=args.lr_actor, eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=args.lr_critic, eps=1e-5)
        self.eye = torch.eye(A, device=self.dev)
        self.it, self.steps, self.bc_done = 0, 0, False
        self._run_disc, self._run_g = np.zeros(args.n_envs), np.ones(args.n_envs)   # 割引報酬ログ用
        ck = CheckpointConfig(**vars(CKPT))
        if args.out is not None: ck.out_dir = args.out
        if args.save_every is not None: ck.save_every_iters = args.save_every
        if args.save_every_steps is not None: ck.save_every_steps = args.save_every_steps
        if args.keep_last is not None: ck.keep_last = args.keep_last
        if args.no_best: ck.save_best = False
        self.ckpt = CheckpointManager(ck, self.save)

    # ---- helpers ----------------------------------------------------------
    def opts(self):
        return self.cur.options() if self.cur else self.fixed_opts

    def T(self, x):
        return torch.as_tensor(x, device=self.dev)

    @torch.no_grad()
    def values_flat(self, vis, vec, state, chunk: int = 4096):
        """Critic の価値 (denormalized)。 vis (N,R,C), vec (N,V), state (N,S) → (N,)。 N は A の倍数で、
        各 A 個が (エージェント 0..A-1) の順に並んでいること。 チャンク分割して一括推論する。"""
        N = vis.shape[0]
        onehot, out = self.eye.repeat(N // A, 1), []
        for i in range(0, N, chunk):
            sl = slice(i, i + chunk)
            v = self.critic(self.T(vis[sl]), self.T(vec[sl]), self.T(state[sl]), onehot[sl])
            out.append(self.vnorm.denormalize(v).cpu().numpy())
        return np.concatenate(out)

    # ---- rollout ----------------------------------------------------------
    def rollout(self, obs_list, state_list, ep_stats, run_ret):
        a, E, Tn = self.args, self.args.n_envs, self.args.rollout
        R, V = obs_list[0]["agent_0"]["visual"].shape, obs_list[0]["agent_0"]["vector"].shape[0]
        buf = dict(vis=np.zeros((Tn, E, A) + R, np.float32), vec=np.zeros((Tn, E, A, V), np.float32),
                   state=np.zeros((Tn, E, STATE_DIM), np.float32), act=np.zeros((Tn, E, A, 4), np.float32),
                   logp=np.zeros((Tn, E, A), np.float32), rew=np.zeros((Tn, E, A), np.float32),
                   done=np.zeros((Tn, E), np.float32))
        boots = []          # 時間切れで終わったエピソードの最終状態 (価値は後でまとめて計算)
        for t in range(Tn):
            vis, vec = stack_obs(obs_list)
            state = np.stack(state_list).astype(np.float32)
            buf["vis"][t], buf["vec"][t], buf["state"][t] = vis, vec, state
            with torch.no_grad():
                act, logp = self.actor.act(self.T(vis.reshape(E * A, *R)), self.T(vec.reshape(E * A, -1)))
            buf["act"][t] = act.cpu().numpy().reshape(E, A, 4)
            buf["logp"][t] = logp.cpu().numpy().reshape(E, A)
            for e, env in enumerate(self.envs):
                obs, rew, term, trunc, info = env.step(to_env_action(buf["act"][t, e]))
                r = np.array([rew[n] for n in NAMES], np.float32)
                run_ret[e] += r.mean()
                self._run_disc[e] += self._run_g[e] * r.mean()
                self._run_g[e] *= self.gamma
                terminated, truncated = term[NAMES[0]], trunc[NAMES[0]]
                if terminated or truncated:
                    ep = info[NAMES[0]]["episode"]
                    ep["return"] = float(run_ret[e])
                    ep["return_disc"] = float(self._run_disc[e])     # 学習が実際に最大化する量 (γ割引)
                    self._run_disc[e], self._run_g[e] = 0.0, 1.0
                    ep_stats.append(ep)
                    run_ret[e] = 0.0
                    if truncated and not terminated:
                        ov, ox = stack_obs([obs])
                        boots.append((t, e, ov[0], ox[0], env.state().astype(np.float32)))
                    buf["done"][t, e] = 1.0
                    self.ckpt.record_episode(self.level(), bool(ep["success"]), ep["return"])
                    if self.cur is not None:
                        self.cur.update(bool(ep["success"]))
                    obs, _ = env.reset(options=self.opts())
                buf["rew"][t, e] = r
                obs_list[e], state_list[e] = obs, env.state()
        # --- 価値をロールアウト後に一括計算 (1 step ごとの Critic 推論をやめて高速化) ---
        Nf = Tn * E * A
        st_rep = np.repeat(buf["state"][:, :, None, :], A, axis=2).reshape(Nf, STATE_DIM)
        buf["val"] = self.values_flat(buf["vis"].reshape(Nf, *R), buf["vec"].reshape(Nf, -1), st_rep).reshape(Tn, E, A)
        if boots:                                              # 時間切れ: 最終状態の価値でブートストラップ
            K = len(boots)
            vb = np.stack([b[2] for b in boots]).reshape(K * A, *R)
            xb = np.stack([b[3] for b in boots]).reshape(K * A, -1)
            sb = np.repeat(np.stack([b[4] for b in boots]), A, axis=0)
            v_boot = self.values_flat(vb, xb, sb).reshape(K, A)
            for (t, e, *_), v in zip(boots, v_boot):
                buf["rew"][t, e] += self.gamma * v
        vis, vec = stack_obs(obs_list)
        last_val = self.values_flat(vis.reshape(E * A, *R), vec.reshape(E * A, -1),
                                    np.repeat(np.stack(state_list).astype(np.float32), A, axis=0)).reshape(E, A)
        return buf, last_val

    # ---- PPO update ----------------------------------------------------------
    def update(self, buf, adv, ret, train_actor: bool = True):
        a = self.args
        N = a.rollout * a.n_envs * A
        vis = self.T(buf["vis"].reshape(N, *buf["vis"].shape[3:]))
        vec = self.T(buf["vec"].reshape(N, -1))
        act = self.T(buf["act"].reshape(N, 4))
        old_lp = self.T(buf["logp"].reshape(N))
        state = self.T(np.repeat(buf["state"][:, :, None, :], A, axis=2).reshape(N, STATE_DIM))
        onehot = self.eye.repeat(a.rollout * a.n_envs, 1)
        advt = self.T(adv.reshape(N))
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)
        rett = self.T(ret.reshape(N))
        self.vnorm.update(rett)
        ret_n = self.vnorm.normalize(rett)

        logs = defaultdict(list)
        mb = N // a.minibatches
        stop = False
        for _ in range(a.epochs):
            perm = torch.randperm(N, device=self.dev)
            for i in range(a.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                kl = 0.0
                if train_actor:                                  # critic ウォームアップ中は Actor を更新しない
                    lp, ent, mu, gl = self.actor.evaluate(vis[idx], vec[idx], act[idx])
                    ratio = (lp - old_lp[idx]).exp()
                    s1, s2 = ratio * advt[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * advt[idx]
                    pl = -torch.min(s1, s2).mean()
                    loss_a = pl - a.ent_coef * ent.mean()
                    if a.mirror_coef > 0:
                        ml = mirror_consistency_loss(self.actor, vis[idx], vec[idx], mu, gl)
                        loss_a = loss_a + a.mirror_coef * ml
                        logs["mirror"].append(ml.item())
                    self.opt_a.zero_grad()
                    loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), a.max_grad_norm)
                    self.opt_a.step()
                    kl = ((ratio - 1) - (ratio.log())).mean().item()
                    logs["pl"].append(pl.item()); logs["ent"].append(ent.mean().item()); logs["kl"].append(kl)

                v = self.critic(vis[idx], vec[idx], state[idx], onehot[idx])
                vl = F.huber_loss(v, ret_n[idx], delta=10.0)
                self.opt_c.zero_grad()
                (a.vf_coef * vl).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), a.max_grad_norm)
                self.opt_c.step()
                logs["vl"].append(vl.item())
                if train_actor and kl > 1.5 * a.target_kl:
                    stop = True
                    break
            if stop:
                break
        return {k: float(np.mean(v)) for k, v in logs.items()}

    # ---- 模倣学習 (BC) ----------------------------------------------------------------
    def bc_pretrain(self):
        """planner_expert のデモで Actor を事前学習。 エキスパートは自機の観測 (局所観測 + 上位プランナの指令) だけで動く。"""
        a = self.args
        t0 = time.time()
        print(f"[BC] エキスパートのデモ収集: {a.bc_steps} サンプル (実行ノイズ {a.bc_noise}, 迷路難易度 ≤ {a.bc_max_difficulty})")
        vis, vec, act = collect_expert_data(self.envs, planner_expert, a.bc_steps, a.bc_noise, a.bc_max_difficulty, a.seed + 777)
        N = len(vis)
        vis_t, vec_t, act_t = self.T(vis), self.T(vec), self.T(act)
        opt = torch.optim.Adam(self.actor.parameters(), lr=a.bc_lr)
        for ep in range(a.bc_epochs):
            perm = torch.randperm(N, device=self.dev)
            ls = []
            for i in range(0, N, a.bc_batch):
                idx = perm[i:i + a.bc_batch]
                mu, _, gl = self.actor.params(vis_t[idx], vec_t[idx])
                loss = F.mse_loss(mu, act_t[idx, :3]) + F.binary_cross_entropy_with_logits(gl, act_t[idx, 3])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                opt.step()
                ls.append(loss.item())
            print(f"[BC] epoch {ep + 1}/{a.bc_epochs} loss={np.mean(ls):.4f}", flush=True)
        self.bc_done = True
        print(f"[BC] 完了 ({time.time() - t0:.0f}s)。 {self.ckpt.save_named('bc_pretrained.pt')} に保存")
        if a.bc_eval_episodes > 0:
            for st, d in (("A", 0.0), ("B", 0.0), ("C", 0.0), ("C", 0.3)):
                self.eval_policy({"stage": st, "difficulty": d}, a.bc_eval_episodes, tag="[BC後]")

    # ---- main loop --------------------------------------------------------------
    def train(self):
        a = self.args
        if a.resume:
            self.load(os.path.join(self.ckpt.cfg.out_dir, "latest.pt") if a.resume == "latest" else a.resume)
        elif a.bc_steps > 0:
            if self.cfg.sensor.cmd_obs:
                self.bc_pretrain()
            else:
                print("sensor.cmd_obs=False のためエキスパート(指令を使う)による BC をスキップします")
        self.ckpt.set_progress(self.steps)
        start_it = self.it
        warm = a.critic_warmup_iters if self.bc_done else 0
        obs_list, state_list = [], []
        for e, env in enumerate(self.envs):
            o, _ = env.reset(seed=a.seed + e, options=self.opts())
            obs_list.append(o)
            state_list.append(env.state())
        run_ret = np.zeros(a.n_envs)
        t0, steps0 = time.time(), self.steps
        for it in range(self.it + 1, a.iters + 1):
            ep_stats = []
            buf, last_val = self.rollout(obs_list, state_list, ep_stats, run_ret)
            adv, ret = compute_gae(buf["rew"], buf["val"], buf["done"], last_val, self.gamma, a.lam)
            train_actor = (it - start_it) > warm
            logs = self.update(buf, adv, ret, train_actor)
            self.it, self.steps = it, self.steps + a.rollout * a.n_envs
            steps = self.steps
            msg = f"[it {it:4d}] steps={steps:8d} sps={(steps - steps0) / (time.time() - t0):6.0f}"
            if not train_actor:
                msg += " [critic warmup]"
            if self.cur:
                msg += f" | stage={self.cur.stage} diff={self.cur.difficulty:.1f}"
            if ep_stats:
                sr = np.mean([e["success"] for e in ep_stats])
                comp = {k: np.mean([e["comp_sum"][k] for e in ep_stats]) for k in REWARD_KEYS}
                top = " ".join(f"{k[:5]}={v:+.1f}" for k, v in comp.items() if abs(v) >= 0.05)
                msg += (f" | eps={len(ep_stats)} succ={sr:.2f} ret={np.mean([e['return'] for e in ep_stats]):+.2f} retd={np.mean([e['return_disc'] for e in ep_stats]):+.2f} "
                        f"drops={np.mean([e['drops'] for e in ep_stats]):.1f}(str={np.mean([e['drops_stretch'] for e in ep_stats]):.1f}"
                        f"/rel={np.mean([e['drops_release'] for e in ep_stats]):.1f}) grips={np.mean([e['grips'] for e in ep_stats]):.1f} "
                        f"held={np.mean([e['held_frac'] for e in ep_stats]):.2f} "
                        f"| {top}")
            msg += " | " + " ".join(f"{k}={v:.3f}" for k, v in logs.items())
            print(msg, flush=True)
            for p in self.ckpt.step(it, steps, self.level()):
                print("  saved", p, flush=True)
        for p in self.ckpt.finish(self.it, self.steps):
            print("  saved", p, flush=True)

    def level(self) -> str:
        return self.cur.level() if self.cur else f"{self.fixed_opts['stage']}_{self.fixed_opts['difficulty']:.1f}"

    def save(self, path, kind="full"):
        """CheckpointManager から呼ばれる。kind='actor' は配備/評価用の軽量版。"""
        if kind == "actor":
            torch.save(dict(actor=self.actor.state_dict(), iteration=self.it, steps=self.steps,
                            level=self.level(), args=vars(self.args)), path)
            return
        torch.save(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        vnorm=self.vnorm.state_dict(), opt_a=self.opt_a.state_dict(), opt_c=self.opt_c.state_dict(),
                        curriculum=self.cur.state_dict() if self.cur else None, level=self.level(),
                        iteration=self.it, steps=self.steps, args=vars(self.args)), path)

    def load(self, path):
        ck = torch.load(path, map_location=self.dev)
        assert "critic" in ck, "再開には full チェックポイント (ckpt_*.pt / latest.pt / bc_pretrained.pt) が必要です (actor_*.pt は不可)"
        self.actor.load_state_dict(ck["actor"]); self.critic.load_state_dict(ck["critic"])
        self.vnorm.load_state_dict(ck["vnorm"])
        self.opt_a.load_state_dict(ck["opt_a"]); self.opt_c.load_state_dict(ck["opt_c"])
        if self.cur and ck.get("curriculum"):
            self.cur.load_state_dict(ck["curriculum"])
        self.it, self.steps = int(ck["iteration"]), int(ck["steps"])
        print(f"resumed from {path}: it={self.it} steps={self.steps} level={ck.get('level')}")

    # ---- evaluation (決定的方策) --------------------------------------------------
    def eval_policy(self, opts, n, gif=None, tag="eval"):
        self.actor.eval()
        env = self.envs[0]
        res, frames = [], []
        for k in range(n):
            obs, _ = env.reset(seed=1000 + k, options=opts)
            while env.agents:
                vis, vec = stack_obs([obs])
                act, _ = self.actor.act(self.T(vis[0]), self.T(vec[0]), deterministic=True)
                obs, _, _, _, info = env.step(to_env_action(act.cpu().numpy()))
                if gif and k == 0 and env.t % 3 == 0:
                    frames.append(env.render())
            res.append(info[NAMES[0]]["episode"])
        self.actor.train()
        print(f"{tag} {opts}: success={np.mean([r['success'] for r in res]):.2f} "
              f"steps={np.mean([r['steps'] for r in res]):.0f} drops={np.mean([r['drops'] for r in res]):.2f} "
              f"collisions={np.mean([r['collisions'] for r in res]):.1f} progress={np.mean([1 - r['final_geo_frac'] for r in res]):+.2f}")
        if gif and frames:
            from PIL import Image
            Image.fromarray(frames[0]).save(gif, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]],
                                            duration=80, loop=0)
            print("saved GIF:", gif)
        return res

    def evaluate(self, path, n, gif=None):
        ck = torch.load(path, map_location=self.dev)
        self.actor.load_state_dict(ck["actor"])
        return self.eval_policy(self.fixed_opts, n, gif)


def run(cfg: TrainConfig = None):
    """Colab/Jupyter: cfg = TrainConfig(iters=..., out="/content/drive/...") ; run(cfg)
       ターミナル: cfg を省略すると CLI 引数をパースする。"""
    cfg = cfg or parse_cli()
    if cfg.smoke:
        cfg.iters, cfg.n_envs, cfg.rollout, cfg.epochs, cfg.dim, cfg.depth = 3, 2, 32, 1, 32, 1
        cfg.bc_steps, cfg.bc_epochs, cfg.bc_eval_episodes, cfg.critic_warmup_iters = min(cfg.bc_steps, 400), 1, 1, 1
        cfg.out, cfg.save_every, cfg.keep_last = cfg.out or "runs_smoke", 1, 2
    tr = Trainer(cfg)
    if cfg.eval:
        tr.evaluate(cfg.eval, cfg.eval_episodes, cfg.eval_gif)
    else:
        tr.train()
    return tr


if __name__ == "__main__":
    run()
