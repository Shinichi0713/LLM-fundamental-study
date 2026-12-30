"""
networks.py  --  Vision Transformer (連続方位角 RoPE) による Actor / Critic
=============================================================================
【設計の要点】
1. 入力トークン (1 エージェント分)
     * レイスキャン (n_rays, 5) を patch 化した「視覚トークン」 (n_rays/patch 個)
     * 観測ベクトルを意味単位に分けた「エンティティトークン」 5 個: self / partner / cargo / nav / cmd
       cmd = 上位プランナの指令 (指令速度, 役割, 隊形モード, 隊形軸)。 decPLM の「指令追従」の入力に相当
2. RoPE の位置 = 「機首基準の方位角[rad]」(連続値)
     視覚トークン = パッチ中心のレイ角, partner/cargo/nav トークン = その相対位置の方位 atan2(y, x), self = 0。
     → 「荷物トークンが、荷物の方向にあるレイ(壁/相手/ゴールの見え)へ注意する」ことが
       回転不変な"相対角"で自然に表現される。FOV / レイ数を変えても同じ重みを使える。
     周波数は整数 (1..hd/2) なので 2π 周期 (方位の巻き戻りに整合)。
3. 工夫点
     * QK RMSNorm (注意ロジットの発散防止), GEGLU MLP, Pre-Norm
     * 混合行動分布: 速度 3 次元は対角ガウス、grip は Bernoulli (環境側のヒステリシス閾値と相性が良い)
     * Critic は CTDE: グローバル state + 自分の観測 (別 ViT) + agent one-hot。個別報酬項があるので per-agent 価値
     * ValueNorm (MAPPO と同じ移動統計による価値正規化)
     * 左右鏡映対称性: mirror_obs / mirror_consistency_loss (データ2倍相当・左右の癖の除去)
     * 出力層は小さい gain の直交初期化 (初期方策をほぼ一様に)
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from coop_transport_env import (VEC_DIM, STATE_DIM, VEC_MIRROR_NEG, IDX_ROLE, IDX_MODE, IDX_AXIS_X, IDX_AXIS_Y)

# 観測ベクトルのレイアウト (coop_transport_env._obs と一致させること)
N_SELF, N_PARTNER, N_CARGO, N_NAV, N_CMD = 4, 6, 6, 5, 6      # 計 27
assert N_SELF + N_PARTNER + N_CARGO + N_NAV + N_CMD == VEC_DIM
ACTION_MIRROR = (1.0, -1.0, -1.0)   # [vx, vy, omega] を左右反転したときの符号


# ----------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class RoPEAttention(nn.Module):
    """連続位置(ang [rad])を使う RoPE 付きマルチヘッド自己注意。ang の一様シフトに対して出力不変。"""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.h, self.hd = heads, dim // heads
        assert self.hd % 2 == 0, "head_dim は偶数にすること"
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        self.register_buffer("freqs", torch.arange(1, self.hd // 2 + 1).float(), persistent=False)

    def forward(self, x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)   # 各 (B,h,T,hd)
        q, k = self.qn(q), self.kn(k)
        th = ang[:, None, :, None] * self.freqs                                        # (B,1,T,hd/2)
        cos, sin = torch.cat([th.cos()] * 2, -1), torch.cat([th.sin()] * 2, -1)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v)                                  # (B,h,T,hd)
        return self.o(out.transpose(1, 2).reshape(B, T, D))


class GEGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 2 * hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        a, b = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.gelu(a) * b)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.n1, self.n2 = RMSNorm(dim), RMSNorm(dim)
        self.attn = RoPEAttention(dim, heads)
        self.mlp = GEGLU(dim, int(dim * mlp_ratio))

    def forward(self, x, ang):
        x = x + self.attn(self.n1(x), ang)
        return x + self.mlp(self.n2(x))


# ----------------------------------------------------------------------------
# encoder
# ----------------------------------------------------------------------------
class RayEntityViT(nn.Module):
    def __init__(self, n_rays: int = 32, ray_ch: int = 5, fov_deg: float = 120.0, patch: int = 2,
                 dim: int = 64, depth: int = 2, heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        assert n_rays % patch == 0
        self.patch, self.ray_ch = patch, ray_ch
        offs = torch.deg2rad(torch.linspace(-fov_deg / 2, fov_deg / 2, n_rays))
        self.register_buffer("patch_ang", offs.view(-1, patch).mean(-1), persistent=False)   # (P,)
        self.patch_embed = nn.Linear(patch * ray_ch, dim)
        self.emb_self = nn.Linear(N_SELF, dim)
        self.emb_partner = nn.Linear(N_PARTNER, dim)
        self.emb_cargo = nn.Linear(N_CARGO, dim)
        self.emb_nav = nn.Linear(N_NAV, dim)
        self.emb_cmd = nn.Linear(N_CMD, dim)
        self.type_emb = nn.Parameter(torch.randn(6, dim) * 0.02)    # 0: ray, 1: self, 2: partner, 3: cargo, 4: nav, 5: cmd
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.out_dim = 2 * dim

    def forward(self, visual: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """visual: (B, n_rays, ray_ch), vector: (B, VEC_DIM) → (B, 2*dim)"""
        B = visual.shape[0]
        v = vector
        rays = self.patch_embed(visual.reshape(B, -1, self.patch * self.ray_ch)) + self.type_emb[0]
        ents = torch.stack([self.emb_self(v[:, 0:4]),
                            self.emb_partner(v[:, 4:10]),
                            self.emb_cargo(v[:, 10:16]),
                            self.emb_nav(v[:, 16:21]),
                            self.emb_cmd(v[:, 21:27])], dim=1) + self.type_emb[1:6]
        x = torch.cat([ents, rays], dim=1)                                         # (B, 5+P, D)
        zeros = torch.zeros(B, 1, device=v.device, dtype=v.dtype)
        ang = torch.cat([zeros,                                                      # self: 機首方向
                         torch.atan2(v[:, 5], v[:, 4])[:, None],                     # partner の方位
                         torch.atan2(v[:, 11], v[:, 10])[:, None],                   # cargo の方位
                         torch.atan2(v[:, 17], v[:, 16])[:, None],                   # 経路ヒントの方位
                         torch.atan2(v[:, 22], v[:, 21])[:, None],                   # 指令速度の方位
                         self.patch_ang[None].expand(B, -1).to(v.dtype)], dim=1)     # 各パッチのレイ角
        for blk in self.blocks:
            x = blk(x, ang)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 5:].mean(1)], dim=-1)                      # self 読み出し + 視覚平均


# ----------------------------------------------------------------------------
# actor / critic
# ----------------------------------------------------------------------------
def _ortho(m: nn.Module, gain: float):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)


class Actor(nn.Module):
    """分散実行用: 局所観測のみ入力。 行動 = [vx, vy, omega] (ガウス) + grip (Bernoulli)。"""

    def __init__(self, enc_kw: Dict, hidden: int = 128, init_log_std: float = -0.5, grip_bias_init: float = 2.0):
        super().__init__()
        self.enc = RayEntityViT(**enc_kw)
        self.trunk = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU())
        self.mu = nn.Linear(hidden, 3)
        self.grip = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((3,), init_log_std))
        self.trunk.apply(lambda m: _ortho(m, math.sqrt(2)))
        _ortho(self.mu, 0.01)
        _ortho(self.grip, 0.01)
        nn.init.constant_(self.grip.bias, grip_bias_init)   # 初期は grip ON 寄り (p≈0.88): 保持が続く状態から探索を始める

    def params(self, visual, vector):
        h = self.trunk(self.enc(visual, vector))
        mu = self.mu(h)
        return mu, self.log_std.clamp(-3.0, 0.5).exp().expand_as(mu), self.grip(h).squeeze(-1)

    @staticmethod
    def _logp(mu, std, gl, action):
        lp_c = torch.distributions.Normal(mu, std).log_prob(action[:, :3]).sum(-1)
        lp_g = -F.binary_cross_entropy_with_logits(gl, action[:, 3], reduction="none")
        return lp_c + lp_g

    @torch.no_grad()
    def act(self, visual, vector, deterministic: bool = False):
        mu, std, gl = self.params(visual, vector)
        if deterministic:
            a_c, g = mu, (gl > 0).float()
        else:
            a_c, g = mu + std * torch.randn_like(mu), torch.bernoulli(torch.sigmoid(gl))
        action = torch.cat([a_c, g[:, None]], dim=-1)
        return action, self._logp(mu, std, gl, action)

    def evaluate(self, visual, vector, action):
        mu, std, gl = self.params(visual, vector)
        ent = torch.distributions.Normal(mu, std).entropy().sum(-1) + torch.distributions.Bernoulli(logits=gl).entropy()
        return self._logp(mu, std, gl, action), ent, mu, gl


class Critic(nn.Module):
    """集中 Critic (学習時のみ使用)。  V(global state, 自分の観測, agent id)。"""

    def __init__(self, enc_kw: Dict, state_dim: int = STATE_DIM, n_agents: int = 2, hidden: int = 128):
        super().__init__()
        self.enc = RayEntityViT(**enc_kw)                      # Actor とは別の encoder (勾配干渉を避ける)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim + n_agents, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(hidden + self.enc.out_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.state_mlp.apply(lambda m: _ortho(m, math.sqrt(2)))
        self.head.apply(lambda m: _ortho(m, math.sqrt(2)))
        _ortho(self.head[-1], 1.0)

    def forward(self, visual, vector, state, agent_onehot):
        s = self.state_mlp(torch.cat([state, agent_onehot], -1))
        return self.head(torch.cat([s, self.enc(visual, vector)], -1)).squeeze(-1)   # 正規化スケールの価値


class ValueNorm(nn.Module):
    """MAPPO 流の価値正規化 (指数移動平均 + デバイアス)。 Critic は正規化スケールで学習する。"""

    def __init__(self, beta: float = 0.999, eps: float = 1e-5):
        super().__init__()
        self.beta, self.eps = beta, eps
        for n in ("rm", "rmsq", "deb"):
            self.register_buffer(n, torch.zeros(1))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.detach().flatten().float()
        self.rm.mul_(self.beta).add_(x.mean() * (1 - self.beta))
        self.rmsq.mul_(self.beta).add_((x ** 2).mean() * (1 - self.beta))
        self.deb.mul_(self.beta).add_(1 - self.beta)

    def _stats(self):
        deb = self.deb.clamp(min=self.eps)
        mean = self.rm / deb
        var = (self.rmsq / deb - mean ** 2).clamp(min=1e-2)
        return mean, var

    def normalize(self, x):
        m, v = self._stats()
        return (x - m) / v.sqrt()

    def denormalize(self, x):
        m, v = self._stats()
        return x * v.sqrt() + m


# ----------------------------------------------------------------------------
# mirror symmetry
# ----------------------------------------------------------------------------
def mirror_obs(visual: torch.Tensor, vector: torch.Tensor):
    """環境側 mirror_obs_np と同一の変換 (レイ順反転 + y/回転成分の符号反転 + 隊形モード依存の役割/軸の反転)。"""
    sign = vector.new_ones(VEC_DIM)
    sign[list(VEC_MIRROR_NEG)] = -1.0
    v = vector * sign
    sg = 2.0 * vector[:, IDX_MODE] - 1.0                     # 横並び(0)→-1 / 縦列(1)→+1
    v[:, IDX_ROLE] = vector[:, IDX_ROLE] * sg
    v[:, IDX_AXIS_X] = vector[:, IDX_AXIS_X] * sg
    v[:, IDX_AXIS_Y] = -vector[:, IDX_AXIS_Y] * sg
    return torch.flip(visual, dims=[-2]), v


def mirror_consistency_loss(actor: Actor, visual, vector, mu, gl):
    """π(mirror(o)) ≈ mirror(π(o)):  平均行動と grip ロジットの左右対称性を課す。 mu, gl は元観測での出力。"""
    mv, mx = mirror_obs(visual, vector)
    mu_m, _, gl_m = actor.params(mv, mx)
    sign = mu.new_tensor(ACTION_MIRROR)
    return F.mse_loss(mu_m, mu * sign) + F.mse_loss(gl_m, gl)


# ----------------------------------------------------------------------------
# self test:  python networks.py
# ----------------------------------------------------------------------------
def _selftest():
    torch.manual_seed(0)
    enc_kw = dict(n_rays=32, ray_ch=5, fov_deg=120.0, dim=64, depth=2, heads=4)
    B = 6
    vis, vec = torch.rand(B, 32, 5), torch.randn(B, VEC_DIM)
    vec[:, IDX_MODE] = (torch.arange(B) % 2).float()           # 隊形モードは 0/1
    actor, critic = Actor(enc_kw), Critic(enc_kw)
    a, lp = actor.act(vis, vec)
    assert a.shape == (B, 4) and lp.shape == (B,)
    lp2, ent, mu, gl = actor.evaluate(vis, vec, a)
    assert torch.allclose(lp, lp2, atol=1e-5)
    v = critic(vis, vec, torch.randn(B, STATE_DIM), F.one_hot(torch.arange(B) % 2, 2).float())
    assert v.shape == (B,)
    # RoPE: 全位置を一様にシフトしても出力は不変 (相対角のみに依存)
    att = RoPEAttention(32, 2)
    x, ang = torch.randn(2, 7, 32), torch.rand(2, 7) * 3
    assert torch.allclose(att(x, ang), att(x, ang + 0.7), atol=1e-4)
    # 鏡映は対合 (2回で元に戻る)
    mv, mx = mirror_obs(vis, vec)
    v2, x2 = mirror_obs(mv, mx)
    assert torch.equal(v2, vis) and torch.equal(x2, vec)
    loss = mirror_consistency_loss(actor, vis, vec, mu, gl)
    loss.backward()
    n_a = sum(p.numel() for p in actor.parameters())
    n_c = sum(p.numel() for p in critic.parameters())
    print(f"selftest OK | actor params {n_a:,} | critic params {n_c:,} | mirror loss {loss.item():.4f}")


if __name__ == "__main__":
    _selftest()
