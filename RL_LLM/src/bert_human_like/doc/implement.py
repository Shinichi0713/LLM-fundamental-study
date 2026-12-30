"""
train_integrated.py
===================
提供された全モジュールを統合した学習・評価・再開パイプライン:
  - coop_transport_env.py : 協調搬送 MARL 環境 & StageCurriculum
  - expert_policy.py      : 分散実行エキスパート方策 (planner_expert)
  - rl_utils.py           : GAE(λ), DART 方式デモ収集, 観測/行動変換
  - networks.py           : 連続方位角 RoPE ViT Actor / CTDE Critic / ValueNorm / Mirror 対称性
  - checkpoint.py         : アトミック保存 / ローテーション / best_<level>.pt / latest.pt
  - train_config.py       : TrainConfig & CLI 自動生成
  - grpo.py / rlvr_cpp.cpp: グループ相対アドバンテージ & k3 KL 推定量 (algo="grpo" で有効化)

使い方:
  # 1) 通常の BC ウォームスタート + MAPPO 学習
  python train_integrated.py --iters 1000 --n-envs 8 --bc-steps 40000

  # 2) 動作確認用スモークテスト
  python train_integrated.py --smoke

  # 3) GRPO 風 (Critic なし / グループ内相対アドバンテージ + k3 KL) モード
  python train_integrated.py --algo grpo --iters 200 --n-envs 8

  # 4) 再開 & 評価 (GIF 出力)
  python train_integrated.py --resume latest --iters 2000
  python train_integrated.py --eval runs/actor_final.pt --eval-episodes 10 --eval-gif eval.gif
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from checkpoint import CheckpointConfig, CheckpointManager
from coop_transport_env import (
    CooperativeTransportEnv,
    EnvConfig,
    STATE_DIM,
    StageCurriculum,
    VEC_DIM,
    load_config,
)
from expert_policy import planner_expert
from networks import (
    Actor,
    Critic,
    ValueNorm,
    mirror_consistency_loss,
)
from rl_utils import (
    A,
    NAMES,
    collect_expert_data,
    compute_gae,
    stack_obs,
    to_env_action,
)
from train_config import TrainConfig, parse_cli


# ============================================================================
# 1. 統合設定 (TrainConfig を拡張して MAPPO / GRPO 共通化)
# ============================================================================
@dataclass
class IntegratedConfig(TrainConfig):
    algo: str = "mappo"            # "mappo" | "grpo"
    kl_coef: float = 0.02          # GRPO 用: Reference Policy との k3 KL ペナルティ係数
    # checkpoint.py デフォルト上書き用
    ckpt_save_actor_only: bool = True
    ckpt_best_metric: str = "success"


# ============================================================================
# 2. ユーティリティ (シード・デバイス・環境生成・評価)
# ============================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_env_config(cfg: IntegratedConfig) -> EnvConfig:
    env_cfg = EnvConfig()
    env_cfg.term.auto_release_steps = cfg.auto_release
    if cfg.env_overrides:
        ov = json.loads(cfg.env_overrides) if isinstance(cfg.env_overrides, str) else cfg.env_overrides
        base = asdict(env_cfg)

        def deep_merge(dst, src):
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    deep_merge(dst[k], v)
                else:
                    dst[k] = v

        deep_merge(base, ov)
        env_cfg = load_config(base)
    return env_cfg


def make_envs(env_cfg: EnvConfig, n_envs: int) -> List[CooperativeTransportEnv]:
    return [CooperativeTransportEnv(copy.deepcopy(env_cfg)) for _ in range(n_envs)]


def stack_states(envs: List[CooperativeTransportEnv]) -> np.ndarray:
    """(E, STATE_DIM)"""
    return np.stack([env.state() for env in envs]).astype(np.float32)


def k3_kl_divergence(ref_logp: torch.Tensor, new_logp: torch.Tensor) -> torch.Tensor:
    """grpo.py / rlvr_cpp.cpp 準拠の不偏 KL 推定量: exp(ref - new) - (ref - new) - 1 >= 0"""
    diff = torch.clamp(ref_logp - new_logp, min=-20.0, max=20.0)
    return torch.exp(diff) - diff - 1.0


@torch.no_grad()
def evaluate_actor(
    actor: Actor,
    env_cfg: EnvConfig,
    stages: Tuple[str, ...] = ("A", "B", "C"),
    difficulty: float = 0.0,
    episodes: int = 5,
    device: torch.device = torch.device("cpu"),
    gif_path: Optional[str] = None,
    seed_offset: int = 10000,
) -> Dict[str, dict]:
    """決定的方策で各ステージを評価し、必要なら 1 エピソード目を GIF 保存する。"""
    actor.eval()
    env = CooperativeTransportEnv(copy.deepcopy(env_cfg))
    results: Dict[str, dict] = {}
    frames = []

    for st in stages:
        succs, steps_list, drops_list, colls_list = [], [], [], []
        for ep in range(episodes):
            obs, _ = env.reset(
                seed=seed_offset + ep,
                options={"stage": st, "difficulty": difficulty},
            )
            record_this = (gif_path is not None) and (st == stages[-1]) and (ep == 0)
            if record_this:
                frames.append(env.render())

            while env.agents:
                vis_np = np.stack([obs[n]["visual"] for n in NAMES]).astype(np.float32)
                vec_np = np.stack([obs[n]["vector"] for n in NAMES]).astype(np.float32)
                vis_t = torch.from_numpy(vis_np).to(device)
                vec_t = torch.from_numpy(vec_np).to(device)
                act_t, _ = actor.act(vis_t, vec_t, deterministic=True)
                obs, _, _, _, infos = env.step(to_env_action(act_t.cpu().numpy()))
                if record_this:
                    frames.append(env.render())

            ep_info = infos[NAMES[0]]["episode"]
            succs.append(float(ep_info["success"]))
            steps_list.append(ep_info["steps"])
            drops_list.append(ep_info["drops"])
            colls_list.append(ep_info["collisions"])

        results[st] = dict(
            success_rate=float(np.mean(succs)),
            mean_steps=float(np.mean(steps_list)),
            mean_drops=float(np.mean(drops_list)),
            mean_collisions=float(np.mean(colls_list)),
        )

    if gif_path and frames:
        try:
            import imageio
            os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)
            imageio.mimsave(gif_path, frames, fps=15)
            print(f"[eval] GIF saved: {gif_path} ({len(frames)} frames)")
        except Exception as e:
            print(f"[eval] GIF save skipped: {e}")

    env.close()
    return results


# ============================================================================
# 3. 模倣学習 (Behavior Cloning ウォームスタート)
# ============================================================================
def run_bc_pretraining(
    actor: Actor,
    cfg: IntegratedConfig,
    env_cfg: EnvConfig,
    device: torch.device,
) -> Dict[str, float]:
    """DART 方式でエキスパートデモを収集し、Actor を事前学習する。"""
    print(f"[BC] Collecting >= {cfg.bc_steps} expert samples (noise={cfg.bc_noise})...")
    bc_envs = make_envs(env_cfg, max(2, min(cfg.n_envs, 8)))
    vis, vec, act = collect_expert_data(
        bc_envs,
        planner_expert,
        n_samples=cfg.bc_steps,
        noise=cfg.bc_noise,
        max_difficulty=cfg.bc_max_difficulty,
        seed=cfg.seed,
        stages=("A", "B", "C"),
    )
    N = len(vis)
    print(f"[BC] Collected {N} samples | grip_rate={act[:, 3].mean():.3f}")

    opt = optim.AdamW(actor.parameters(), lr=cfg.bc_lr, weight_decay=1e-4)
    actor.train()
    last_loss = 0.0

    for ep in range(1, cfg.bc_epochs + 1):
        perm = np.random.permutation(N)
        ep_loss_sum, nb = 0.0, 0
        for s in range(0, N, cfg.bc_batch):
            idx = perm[s : s + cfg.bc_batch]
            vt = torch.from_numpy(vis[idx]).to(device)
            xt = torch.from_numpy(vec[idx]).to(device)
            at = torch.from_numpy(act[idx]).to(device)

            mu, _, gl = actor.params(vt, xt)
            loss_vel = F.mse_loss(mu, at[:, :3])
            loss_grip = F.binary_cross_entropy_with_logits(gl, at[:, 3])
            loss = loss_vel + 0.5 * loss_grip
            if cfg.mirror_coef > 0.0:
                loss = loss + cfg.mirror_coef * mirror_consistency_loss(actor, vt, xt, mu, gl)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            opt.step()

            ep_loss_sum += loss.item()
            nb += 1

        last_loss = ep_loss_sum / max(nb, 1)
        print(f"[BC] Epoch {ep}/{cfg.bc_epochs} | loss={last_loss:.4f}")

    if cfg.bc_eval_episodes > 0:
        res = evaluate_actor(
            actor, env_cfg, stages=("A", "B", "C"),
            difficulty=min(0.2, cfg.bc_max_difficulty),
            episodes=cfg.bc_eval_episodes, device=device,
        )
        print("[BC] Eval:", {k: round(v["success_rate"], 3) for k, v in res.items()})

    return {"bc_samples": float(N), "bc_loss": float(last_loss)}


# ============================================================================
# 4. 統合トレーナー (MAPPO / GRPO + Checkpoint + Curriculum)
# ============================================================================
class IntegratedTrainer:
    def __init__(self, cfg: IntegratedConfig):
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = resolve_device(cfg.device)
        self.env_cfg = build_env_config(cfg)

        # エンコーダ設定 (coop_transport_env.SensorConfig と自動整合)
        self.enc_kw = dict(
            n_rays=self.env_cfg.sensor.n_rays,
            ray_ch=5,
            fov_deg=self.env_cfg.sensor.fov_deg,
            patch=2,
            dim=cfg.dim,
            depth=cfg.depth,
            heads=cfg.heads,
        )

        # モデル構築
        self.actor = Actor(self.enc_kw, init_log_std=cfg.init_log_std).to(self.device)
        self.critic = Critic(self.enc_kw, state_dim=STATE_DIM, n_agents=A).to(self.device)
        self.vnorm = ValueNorm().to(self.device)
        self.ref_actor: Optional[Actor] = None

        self.opt_actor = optim.AdamW(self.actor.parameters(), lr=cfg.lr_actor, eps=1e-5)
        self.opt_critic = optim.AdamW(self.critic.parameters(), lr=cfg.lr_critic, eps=1e-5)

        # カリキュラム & 並列環境
        self.curriculum = StageCurriculum(
            window=50, up=0.8, down=0.3, diff_step=0.1, start_stage=cfg.stage
        )
        if cfg.no_curriculum:
            self.curriculum.difficulty = cfg.difficulty

        self.envs = make_envs(self.env_cfg, cfg.n_envs)
        self.start_it = 1
        self.global_steps = 0

        # チェックポイント管理
        ckpt_cfg = CheckpointConfig(
            out_dir=cfg.out or "runs",
            save_every_iters=50 if cfg.save_every is None else cfg.save_every,
            save_every_steps=0 if cfg.save_every_steps is None else cfg.save_every_steps,
            keep_last=5 if cfg.keep_last is None else cfg.keep_last,
            save_actor_only=cfg.ckpt_save_actor_only,
            save_best=not cfg.no_best,
            best_metric=cfg.ckpt_best_metric,
        )
        self.ckpt = CheckpointManager(ckpt_cfg, self._save_fn)

    # ---- 保存 / 再開 ---------------------------------------------------------
    def _save_fn(self, path: str, kind: str):
        if kind == "actor":
            torch.save(
                {"actor": self.actor.state_dict(), "enc_kw": self.enc_kw, "cfg": asdict(self.cfg)},
                path,
            )
            return
        payload = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "vnorm": self.vnorm.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "curriculum": self.curriculum.state_dict(),
            "iteration": self._cur_it,
            "steps": self.global_steps,
            "enc_kw": self.enc_kw,
            "cfg": asdict(self.cfg),
        }
        torch.save(payload, path)

    def _load_checkpoint(self, path: str):
        if path == "latest":
            path = self.ckpt.path("latest.pt")
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        if "critic" in ckpt:
            self.critic.load_state_dict(ckpt["critic"])
        if "vnorm" in ckpt:
            self.vnorm.load_state_dict(ckpt["vnorm"])
        if "opt_actor" in ckpt:
            self.opt_actor.load_state_dict(ckpt["opt_actor"])
        if "opt_critic" in ckpt:
            self.opt_critic.load_state_dict(ckpt["opt_critic"])
        if "curriculum" in ckpt:
            self.curriculum.load_state_dict(ckpt["curriculum"])
        self.start_it = int(ckpt.get("iteration", 0)) + 1
        self.global_steps = int(ckpt.get("steps", 0))
        self.ckpt.set_progress(self.global_steps)
        print(
            f"[resume] Loaded {path} | next_it={self.start_it} | steps={self.global_steps} "
            f"| level={self.curriculum.level()}"
        )

    def _reset_env(self, env: CooperativeTransportEnv, seed: Optional[int] = None):
        opts = {"stage": self.cfg.stage, "difficulty": self.cfg.difficulty} if self.cfg.no_curriculum \
            else self.curriculum.options()
        obs, _ = env.reset(seed=seed, options=opts)
        return obs

    def _freeze_ref_actor(self):
        self.ref_actor = copy.deepcopy(self.actor).to(self.device)
        self.ref_actor.eval()
        for p in self.ref_actor.parameters():
            p.requires_grad_(False)

    # ---- メイン学習ループ -----------------------------------------------------
    def train(self):
        cfg = self.cfg
        self._cur_it = 0

        if cfg.resume:
            self._load_checkpoint(cfg.resume)
        elif cfg.bc_steps > 0:
            run_bc_pretraining(self.actor, cfg, self.env_cfg, self.device)
            self.ckpt.save_named("actor_bc.pt", "actor")
            self.ckpt.save_named("ckpt_bc.pt", "full")

        if cfg.algo == "grpo":
            self._freeze_ref_actor()

        E, T = cfg.n_envs, cfg.rollout
        obs_list = [self._reset_env(env, seed=cfg.seed + 100 + e) for e, env in enumerate(self.envs)]
        ep_ret = np.zeros(E, dtype=np.float32)
        agent_oh = torch.eye(A, device=self.device)

        print(
            f"[train] algo={cfg.algo.upper()} | device={self.device} | iters={self.start_it}..{cfg.iters} "
            f"| n_envs={E} | rollout={T} | level={self.curriculum.level()}"
        )

        t0 = time.time()
        for it in range(self.start_it, cfg.iters + 1):
            self._cur_it = it

            # ---- Rollout バッファ ----
            buf_vis = np.zeros((T, E, A, self.env_cfg.sensor.n_rays, 5), dtype=np.float32)
            buf_vec = np.zeros((T, E, A, VEC_DIM), dtype=np.float32)
            buf_state = np.zeros((T, E, STATE_DIM), dtype=np.float32)
            buf_act = np.zeros((T, E, A, 4), dtype=np.float32)
            buf_logp = np.zeros((T, E, A), dtype=np.float32)
            buf_rew = np.zeros((T, E, A), dtype=np.float32)
            buf_val = np.zeros((T, E, A), dtype=np.float32)
            buf_done = np.zeros((T, E), dtype=np.float32)

            it_succ, it_ret = [], []

            self.actor.eval()
            self.critic.eval()
            for t in range(T):
                vis_np, vec_np = stack_obs(obs_list)          # (E,A,R,C), (E,A,V)
                st_np = stack_states(self.envs)               # (E,S)

                buf_vis[t] = vis_np
                buf_vec[t] = vec_np
                buf_state[t] = st_np

                with torch.no_grad():
                    vt = torch.from_numpy(vis_np.reshape(E * A, *vis_np.shape[2:])).to(self.device)
                    xt = torch.from_numpy(vec_np.reshape(E * A, VEC_DIM)).to(self.device)
                    act_t, lp_t = self.actor.act(vt, xt, deterministic=False)

                    st_t = torch.from_numpy(np.repeat(st_np, A, axis=0)).to(self.device)
                    oh_t = agent_oh.repeat(E, 1)
                    val_norm_t = self.critic(vt, xt, st_t, oh_t)
                    val_t = self.vnorm.denormalize(val_norm_t)

                act_np = act_t.cpu().numpy().reshape(E, A, 4)
                buf_act[t] = act_np
                buf_logp[t] = lp_t.cpu().numpy().reshape(E, A)
                buf_val[t] = val_t.cpu().numpy().reshape(E, A)

                next_obs_list = []
                for e, env in enumerate(self.envs):
                    n_obs, rews, terms, truncs, infos = env.step(to_env_action(act_np[e]))
                    r_vec = np.array([rews[n] for n in NAMES], dtype=np.float32)
                    buf_rew[t, e] = r_vec
                    ep_ret[e] += float(r_vec.mean())
                    self.global_steps += 1

                    done = bool(terms[NAMES[0]] or truncs[NAMES[0]])
                    buf_done[t, e] = float(done)
                    if done:
                        ep_info = infos[NAMES[0]]["episode"]
                        succ = bool(ep_info["success"])
                        it_succ.append(float(succ))
                        it_ret.append(float(ep_ret[e]))
                        lv = self.curriculum.level()
                        self.ckpt.record_episode(lv, succ, float(ep_ret[e]))
                        if not cfg.no_curriculum:
                            self.curriculum.update(succ)
                        ep_ret[e] = 0.0
                        n_obs = self._reset_env(env)
                    next_obs_list.append(n_obs)

                obs_list = next_obs_list

            # ---- Advantage 計算 (MAPPO: GAE / GRPO: グループ内相対正規化) ----
            if cfg.algo == "mappo":
                with torch.no_grad():
                    vis_l, vec_l = stack_obs(obs_list)
                    st_l = stack_states(self.envs)
                    vt = torch.from_numpy(vis_l.reshape(E * A, *vis_l.shape[2:])).to(self.device)
                    xt = torch.from_numpy(vec_l.reshape(E * A, VEC_DIM)).to(self.device)
                    st_t = torch.from_numpy(np.repeat(st_l, A, axis=0)).to(self.device)
                    last_val = self.vnorm.denormalize(
                        self.critic(vt, xt, st_t, agent_oh.repeat(E, 1))
                    ).cpu().numpy().reshape(E, A)
                adv_np, ret_np = compute_gae(
                    buf_rew, buf_val, buf_done, last_val,
                    gamma=self.env_cfg.reward.gamma, lam=cfg.lam,
                )
            else:
                # GRPO 風: ステップ報酬の割引累積を環境グループ (E) 間で相対正規化 (Critic 不要)
                ret_np = np.zeros_like(buf_rew)
                g_disc = np.zeros((E, A), dtype=np.float32)
                gamma = self.env_cfg.reward.gamma
                for t in reversed(range(T)):
                    g_disc = buf_rew[t] + gamma * (1.0 - buf_done[t])[:, None] * g_disc
                    ret_np[t] = g_disc
                mean_g = ret_np.mean(axis=1, keepdims=True)
                std_g = ret_np.std(axis=1, keepdims=True) + 1e-6
                adv_np = (ret_np - mean_g) / std_g

            adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

            # ---- Tensor 化 (N = T * E * A) ----
            N = T * E * A
            b_vis = torch.from_numpy(buf_vis.reshape(N, self.env_cfg.sensor.n_rays, 5)).to(self.device)
            b_vec = torch.from_numpy(buf_vec.reshape(N, VEC_DIM)).to(self.device)
            b_st = torch.from_numpy(np.repeat(buf_state.reshape(T * E, STATE_DIM), A, axis=0)).to(self.device)
            b_oh = agent_oh.repeat(T * E, 1)
            b_act = torch.from_numpy(buf_act.reshape(N, 4)).to(self.device)
            b_old_lp = torch.from_numpy(buf_logp.reshape(N)).to(self.device)
            b_adv = torch.from_numpy(adv_np.reshape(N)).to(self.device)
            b_ret = torch.from_numpy(ret_np.reshape(N)).to(self.device)

            b_ref_lp = None
            if cfg.algo == "grpo" and self.ref_actor is not None:
                with torch.no_grad():
                    b_ref_lp, _, _, _ = self.ref_actor.evaluate(b_vis, b_vec, b_act)

            # ValueNorm 更新
            if cfg.algo == "mappo":
                self.vnorm.update(b_ret)
            b_ret_norm = self.vnorm.normalize(b_ret)

            # ---- 更新エポック ----
            freeze_actor = (not cfg.resume) and (cfg.bc_steps > 0) and (it <= cfg.critic_warmup_iters)
            self.actor.train()
            self.critic.train()
            mb_size = max(1, N // cfg.minibatches)
            last_kl, last_pi_loss, last_vf_loss = 0.0, 0.0, 0.0

            for _ in range(cfg.epochs):
                perm = torch.randperm(N, device=self.device)
                for s in range(0, N, mb_size):
                    idx = perm[s : s + mb_size]

                    # Critic 更新 (MAPPO モード)
                    if cfg.algo == "mappo":
                        v_pred = self.critic(b_vis[idx], b_vec[idx], b_st[idx], b_oh[idx])
                        vf_loss = F.mse_loss(v_pred, b_ret_norm[idx]) * cfg.vf_coef
                        self.opt_critic.zero_grad()
                        vf_loss.backward()
                        nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                        self.opt_critic.step()
                        last_vf_loss = vf_loss.item()

                    # Actor 更新
                    if not freeze_actor:
                        new_lp, ent, mu, gl = self.actor.evaluate(b_vis[idx], b_vec[idx], b_act[idx])
                        log_ratio = torch.clamp(new_lp - b_old_lp[idx], -20.0, 20.0)
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * b_adv[idx]
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * b_adv[idx]
                        pi_loss = -torch.min(surr1, surr2).mean()
                        ent_loss = -cfg.ent_coef * ent.mean()
                        loss = pi_loss + ent_loss

                        if cfg.mirror_coef > 0.0:
                            loss = loss + cfg.mirror_coef * mirror_consistency_loss(
                                self.actor, b_vis[idx], b_vec[idx], mu, gl
                            )
                        if cfg.algo == "grpo" and b_ref_lp is not None:
                            kl_ref = k3_kl_divergence(b_ref_lp[idx], new_lp).mean()
                            loss = loss + cfg.kl_coef * kl_ref

                        self.opt_actor.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                        self.opt_actor.step()

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        last_kl = approx_kl
                        last_pi_loss = pi_loss.item()

                if (not freeze_actor) and last_kl > 1.5 * cfg.target_kl:
                    break

            # ---- チェックポイント & ログ ----
            lv = self.curriculum.level()
            saved = self.ckpt.step(it, self.global_steps, level=lv)
            if it == self.start_it or it % 10 == 0 or saved:
                sr = float(np.mean(it_succ)) if it_succ else float("nan")
                mr = float(np.mean(it_ret)) if it_ret else float("nan")
                fps = self.global_steps / max(time.time() - t0, 1e-6)
                tag = " [critic-warmup]" if freeze_actor else ""
                print(
                    f"it {it:4d}/{cfg.iters} | steps {self.global_steps:7d} | lvl {lv} "
                    f"| sr {sr:.2f} | ret {mr:+.2f} | pi {last_pi_loss:+.3f} "
                    f"| vf {last_vf_loss:.3f} | kl {last_kl:.4f} | {fps:.0f} sps{tag}"
                )

        self.ckpt.finish(cfg.iters, self.global_steps)
        for env in self.envs:
            env.close()
        print(f"[done] Training finished. Final checkpoints saved in: {self.ckpt.cfg.out_dir}")


# ============================================================================
# 5. エントリポイント
# ============================================================================
def run(cfg: IntegratedConfig):
    if cfg.smoke:
        cfg.iters = 4
        cfg.n_envs = 2
        cfg.rollout = 32
        cfg.bc_steps = 400
        cfg.bc_epochs = 2
        cfg.bc_eval_episodes = 1
        cfg.critic_warmup_iters = 1
        cfg.save_every = 2

    if cfg.eval:
        device = resolve_device(cfg.device)
        env_cfg = build_env_config(cfg)
        ckpt = torch.load(cfg.eval, map_location=device)
        enc_kw = ckpt["enc_kw"]
        actor = Actor(enc_kw).to(device)
        actor.load_state_dict(ckpt["actor"])
        res = evaluate_actor(
            actor, env_cfg, stages=(cfg.stage,) if cfg.no_curriculum else ("A", "B", "C"),
            difficulty=cfg.difficulty, episodes=cfg.eval_episodes,
            device=device, gif_path=cfg.eval_gif,
        )
        print("[eval] Results:", json.dumps(res, indent=2, ensure_ascii=False))
        return

    IntegratedTrainer(cfg).train()


if __name__ == "__main__":
    cli_cfg = parse_cli(cls=IntegratedConfig)
    run(cli_cfg)