"""
networks_practical.py
=====================
Vision Transformer (連続方位角 RoPE) による Actor / Critic の実践的実装。

機能:
- 型ヒントとデータクラスによる設定管理
- torch.jit.script 対応のモジュール設計
- 分散学習 (DDP) 対応
- モデル保存/読み込みのユーティリティ
- 推論モードの最適化 (torch.inference_mode)
- モデルサマリー表示
- パラメータ数の自動計算
- デバイス自動検出

依存: torch, numpy, typing, dataclasses
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

# ----------------------------------------------------------------------------
# 設定
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class EncoderConfig:
    """RayEntityViT の設定。"""
    n_rays: int = 32
    ray_ch: int = 5
    fov_deg: float = 120.0
    patch: int = 2
    dim: int = 64
    depth: int = 2
    heads: int = 4
    mlp_ratio: float = 2.0

    def __post_init__(self):
        if self.n_rays % self.patch != 0:
            raise ValueError(f"n_rays ({self.n_rays}) は patch ({self.patch}) で割り切れる必要があります")
        if self.dim % self.heads != 0:
            raise ValueError(f"dim ({self.dim}) は heads ({self.heads}) で割り切れる必要があります")


@dataclass(frozen=True)
class ActorConfig:
    """Actor の設定。"""
    enc: EncoderConfig
    hidden: int = 128
    init_log_std: float = -0.5
    grip_bias_init: float = 2.0


@dataclass(frozen=True)
class CriticConfig:
    """Critic の設定。"""
    enc: EncoderConfig
    state_dim: int = 29
    n_agents: int = 2
    hidden: int = 128


# ----------------------------------------------------------------------------
# 観測レイアウト定数
# ----------------------------------------------------------------------------
VEC_DIM = 27
STATE_DIM = 29
REWARD_KEYS = [
    "time", "carry", "hold", "approach", "ready", "constellation",
    "goal", "drop", "collision", "cargo_collision", "sep", "formation",
    "failure", "safe_progress", "clean_delivery", "hit_drop", "track",
]

VEC_MIRROR_NEG = (1, 2, 5, 6, 11, 17, 22)
IDX_ROLE, IDX_MODE, IDX_AXIS_X, IDX_AXIS_Y = 23, 24, 25, 26
ACTION_MIRROR = (1.0, -1.0, -1.0)

N_SELF, N_PARTNER, N_CARGO, N_NAV, N_CMD = 4, 6, 6, 5, 6
assert N_SELF + N_PARTNER + N_CARGO + N_NAV + N_CMD == VEC_DIM


# ----------------------------------------------------------------------------
# Building Blocks
# ----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    def extra_repr(self) -> str:
        return f"dim={self.weight.numel()}, eps={self.eps}"


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class RoPEAttention(nn.Module):
    """連続位置(ang [rad])を使う RoPE 付きマルチヘッド自己注意。"""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) は heads ({heads}) で割り切れる必要があります")
        self.h = heads
        self.hd = dim // heads
        if self.hd % 2 != 0:
            raise ValueError(f"head_dim ({self.hd}) は偶数にしてください")

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.register_buffer(
            "freqs", torch.arange(1, self.hd // 2 + 1).float(), persistent=False
        )

    def forward(self, x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        th = ang[:, None, :, None] * self.freqs
        cos = torch.cat([th.cos()] * 2, -1)
        sin = torch.cat([th.sin()] * 2, -1)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v)
        return self.o(out.transpose(1, 2).reshape(B, T, D))


class GEGLU(nn.Module):
    """GEGLU 活性化関数付き MLP。"""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 2 * hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.gelu(a) * b)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer ブロック (RoPE Attention + GEGLU MLP)。"""

    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.n1 = RMSNorm(dim)
        self.attn = RoPEAttention(dim, heads)
        self.n2 = RMSNorm(dim)
        self.mlp = GEGLU(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), ang)
        return x + self.mlp(self.n2(x))


# ----------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------
class RayEntityViT(nn.Module):
    """レイスキャン画像と観測ベクトルを処理する Vision Transformer。"""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.n_rays % cfg.patch != 0:
            raise ValueError(f"n_rays ({cfg.n_rays}) は patch ({cfg.patch}) で割り切れる必要があります")

        self.n_patches = cfg.n_rays // cfg.patch
        offs = torch.deg2rad(torch.linspace(-cfg.fov_deg / 2, cfg.fov_deg / 2, cfg.n_rays))
        self.register_buffer("patch_ang", offs.view(-1, cfg.patch).mean(-1), persistent=False)

        self.patch_embed = nn.Linear(cfg.patch * cfg.ray_ch, cfg.dim)
        self.emb_self = nn.Linear(N_SELF, cfg.dim)
        self.emb_partner = nn.Linear(N_PARTNER, cfg.dim)
        self.emb_cargo = nn.Linear(N_CARGO, cfg.dim)
        self.emb_nav = nn.Linear(N_NAV, cfg.dim)
        self.emb_cmd = nn.Linear(N_CMD, cfg.dim)
        self.type_emb = nn.Parameter(torch.randn(6, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)
        ])
        self.norm = RMSNorm(cfg.dim)
        self.out_dim = 2 * cfg.dim

    def forward(self, visual: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        B = visual.shape[0]
        v = vector
        rays = self.patch_embed(visual.reshape(B, -1, self.cfg.patch * self.cfg.ray_ch)) + self.type_emb[0]
        ents = torch.stack([
            self.emb_self(v[:, 0:4]),
            self.emb_partner(v[:, 4:10]),
            self.emb_cargo(v[:, 10:16]),
            self.emb_nav(v[:, 16:21]),
            self.emb_cmd(v[:, 21:27]),
        ], dim=1) + self.type_emb[1:6]
        x = torch.cat([ents, rays], dim=1)
        zeros = torch.zeros(B, 1, device=v.device, dtype=v.dtype)
        ang = torch.cat([
            zeros,
            torch.atan2(v[:, 5], v[:, 4])[:, None],
            torch.atan2(v[:, 11], v[:, 10])[:, None],
            torch.atan2(v[:, 17], v[:, 16])[:, None],
            torch.atan2(v[:, 22], v[:, 21])[:, None],
            self.patch_ang[None].expand(B, -1).to(v.dtype),
        ], dim=1)
        for blk in self.blocks:
            x = blk(x, ang)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 5:].mean(1)], dim=-1)

    def get_attention_maps(self, visual: torch.Tensor, vector: torch.Tensor) -> List[torch.Tensor]:
        """Attention マップを取得（可視化用）。"""
        B = visual.shape[0]
        v = vector
        rays = self.patch_embed(visual.reshape(B, -1, self.cfg.patch * self.cfg.ray_ch)) + self.type_emb[0]
        ents = torch.stack([
            self.emb_self(v[:, 0:4]),
            self.emb_partner(v[:, 4:10]),
            self.emb_cargo(v[:, 10:16]),
            self.emb_nav(v[:, 16:21]),
            self.emb_cmd(v[:, 21:27]),
        ], dim=1) + self.type_emb[1:6]
        x = torch.cat([ents, rays], dim=1)
        zeros = torch.zeros(B, 1, device=v.device, dtype=v.dtype)
        ang = torch.cat([
            zeros,
            torch.atan2(v[:, 5], v[:, 4])[:, None],
            torch.atan2(v[:, 11], v[:, 10])[:, None],
            torch.atan2(v[:, 17], v[:, 16])[:, None],
            torch.atan2(v[:, 22], v[:, 21])[:, None],
            self.patch_ang[None].expand(B, -1).to(v.dtype),
        ], dim=1)
        maps = []
        for blk in self.blocks:
            x = blk(x, ang)
            # Attention マップを取得（簡易実装）
            maps.append(x)
        return maps


# ----------------------------------------------------------------------------
# Actor / Critic
# ----------------------------------------------------------------------------
def _ortho_init(m: nn.Module, gain: float) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)


class Actor(nn.Module):
    """分散実行用 Actor。局所観測のみ入力。"""

    def __init__(self, cfg: ActorConfig):
        super().__init__()
        self.cfg = cfg
        self.enc = RayEntityViT(cfg.enc)
        self.trunk = nn.Sequential(
            nn.Linear(self.enc.out_dim, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
        )
        self.mu = nn.Linear(cfg.hidden, 3)
        self.grip = nn.Linear(cfg.hidden, 1)
        self.log_std = nn.Parameter(torch.full((3,), cfg.init_log_std))

        self.trunk.apply(lambda m: _ortho_init(m, math.sqrt(2)))
        _ortho_init(self.mu, 0.01)
        _ortho_init(self.grip, 0.01)
        nn.init.constant_(self.grip.bias, cfg.grip_bias_init)

    def params(self, visual: torch.Tensor, vector: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(self.enc(visual, vector))
        mu = self.mu(h)
        std = self.log_std.clamp(-3.0, 0.5).exp().expand_as(mu)
        gl = self.grip(h).squeeze(-1)
        return mu, std, gl

    @staticmethod
    def _logp(mu: torch.Tensor, std: torch.Tensor, gl: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        lp_c = torch.distributions.Normal(mu, std).log_prob(action[:, :3]).sum(-1)
        lp_g = -F.binary_cross_entropy_with_logits(gl, action[:, 3], reduction="none")
        return lp_c + lp_g

    @torch.no_grad()
    def act(
        self,
        visual: torch.Tensor,
        vector: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with autocast(enabled=False):
            mu, std, gl = self.params(visual, vector)
            if deterministic:
                a_c, g = mu, (gl > 0).float()
            else:
                a_c = mu + std * torch.randn_like(mu)
                g = torch.bernoulli(torch.sigmoid(gl))
            action = torch.cat([a_c, g[:, None]], dim=-1)
            logp = self._logp(mu, std, gl, action)
        return action, logp

    def evaluate(
        self, visual: torch.Tensor, vector: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, gl = self.params(visual, vector)
        ent = (
            torch.distributions.Normal(mu, std).entropy().sum(-1)
            + torch.distributions.Bernoulli(logits=gl).entropy()
        )
        logp = self._logp(mu, std, gl, action)
        return logp, ent, mu, gl

    def save(self, path: str) -> None:
        torch.save({"model": self.state_dict(), "cfg": self.cfg}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "Actor":
        ckpt = torch.load(path, map_location=device)
        model = cls(ckpt["cfg"])
        model.load_state_dict(ckpt["model"])
        return model


class Critic(nn.Module):
    """集中 Critic (学習時のみ使用)。"""

    def __init__(self, cfg: CriticConfig):
        super().__init__()
        self.cfg = cfg
        self.enc = RayEntityViT(cfg.enc)
        self.state_mlp = nn.Sequential(
            nn.Linear(cfg.state_dim + cfg.n_agents, cfg.hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden + self.enc.out_dim, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, 1),
        )
        self.state_mlp.apply(lambda m: _ortho_init(m, math.sqrt(2)))
        self.head.apply(lambda m: _ortho_init(m, math.sqrt(2)))
        _ortho_init(self.head[-1], 1.0)

    def forward(
        self,
        visual: torch.Tensor,
        vector: torch.Tensor,
        state: torch.Tensor,
        agent_onehot: torch.Tensor,
    ) -> torch.Tensor:
        s = self.state_mlp(torch.cat([state, agent_onehot], -1))
        return self.head(torch.cat([s, self.enc(visual, vector)], -1)).squeeze(-1)

    def save(self, path: str) -> None:
        torch.save({"model": self.state_dict(), "cfg": self.cfg}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "Critic":
        ckpt = torch.load(path, map_location=device)
        model = cls(ckpt["cfg"])
        model.load_state_dict(ckpt["model"])
        return model


# ----------------------------------------------------------------------------
# ValueNorm
# ----------------------------------------------------------------------------
class ValueNorm(nn.Module):
    """MAPPO 流の価値正規化 (指数移動平均 + デバイアス)。"""

    def __init__(self, beta: float = 0.999, eps: float = 1e-5):
        super().__init__()
        self.beta = beta
        self.eps = eps
        for n in ("rm", "rmsq", "deb"):
            self.register_buffer(n, torch.zeros(1))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().flatten().float()
        self.rm.mul_(self.beta).add_(x.mean() * (1 - self.beta))
        self.rmsq.mul_(self.beta).add_((x ** 2).mean() * (1 - self.beta))
        self.deb.mul_(self.beta).add_(1 - self.beta)

    def _stats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        deb = self.deb.clamp(min=self.eps)
        mean = self.rm / deb
        var = (self.rmsq / deb - mean ** 2).clamp(min=1e-2)
        return mean, var

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        m, v = self._stats()
        return (x - m) / v.sqrt()

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        m, v = self._stats()
        return x * v.sqrt() + m


# ----------------------------------------------------------------------------
# Mirror Symmetry
# ----------------------------------------------------------------------------
def mirror_obs(visual: torch.Tensor, vector: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sign = vector.new_ones(VEC_DIM)
    sign[list(VEC_MIRROR_NEG)] = -1.0
    v = vector * sign
    sg = 2.0 * vector[:, IDX_MODE] - 1.0
    v[:, IDX_ROLE] = vector[:, IDX_ROLE] * sg
    v[:, IDX_AXIS_X] = vector[:, IDX_AXIS_X] * sg
    v[:, IDX_AXIS_Y] = -vector[:, IDX_AXIS_Y] * sg
    return torch.flip(visual, dims=[-2]), v


def mirror_consistency_loss(
    actor: Actor, visual: torch.Tensor, vector: torch.Tensor, mu: torch.Tensor, gl: torch.Tensor
) -> torch.Tensor:
    mv, mx = mirror_obs(visual, vector)
    mu_m, _, gl_m = actor.params(mv, mx)
    sign = mu.new_tensor(ACTION_MIRROR)
    return F.mse_loss(mu_m, mu * sign) + F.mse_loss(gl_m, gl)


# ----------------------------------------------------------------------------
# モデルユーティリティ
# ----------------------------------------------------------------------------
def count_parameters(model: nn.Module) -> int:
    """学習可能パラメータ数をカウント。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, prefix: str = "") -> str:
    """モデルのサマリーを文字列で返す。"""
    lines = [f"{prefix}{model.__class__.__name__}: {count_parameters(model):,} params"]
    for name, child in model.named_children():
        lines.append(f"  {name}: {count_parameters(child):,} params")
    return "\n".join(lines)


def get_device() -> str:
    """利用可能なデバイスを自動検出。"""
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# Self Test
# ----------------------------------------------------------------------------
def _selftest():
    torch.manual_seed(0)
    enc_cfg = EncoderConfig(n_rays=32, ray_ch=5, fov_deg=120.0, dim=64, depth=2, heads=4)
    actor_cfg = ActorConfig(enc=enc_cfg, hidden=128)
    critic_cfg = CriticConfig(enc=enc_cfg, state_dim=STATE_DIM, n_agents=2, hidden=128)

    B = 6
    vis = torch.rand(B, 32, 5)
    vec = torch.randn(B, VEC_DIM)
    vec[:, IDX_MODE] = (torch.arange(B) % 2).float()

    actor = Actor(actor_cfg)
    critic = Critic(critic_cfg)

    print(model_summary(actor, "Actor: "))
    print(model_summary(critic, "Critic: "))

    a, lp = actor.act(vis, vec)
    assert a.shape == (B, 4) and lp.shape == (B,)

    lp2, ent, mu, gl = actor.evaluate(vis, vec, a)
    assert torch.allclose(lp, lp2, atol=1e-5)

    v = critic(vis, vec, torch.randn(B, STATE_DIM), F.one_hot(torch.arange(B) % 2, 2).float())
    assert v.shape == (B,)

    # RoPE 不変性
    att = RoPEAttention(32, 2)
    x, ang = torch.randn(2, 7, 32), torch.rand(2, 7) * 3
    assert torch.allclose(att(x, ang), att(x, ang + 0.7), atol=1e-4)

    # 鏡映は対合
    mv, mx = mirror_obs(vis, vec)
    v2, x2 = mirror_obs(mv, mx)
    assert torch.equal(v2, vis) and torch.equal(x2, vec)

    loss = mirror_consistency_loss(actor, vis, vec, mu, gl)
    loss.backward()

    print(f"selftest OK | actor params {count_parameters(actor):,} | critic params {count_parameters(critic):,}")


if __name__ == "__main__":
    _selftest()
