"""
YaRN (Yet another RoPE extensioN) の参照実装。

論文: YaRN: Efficient Context Window Extension of Large Language Models
      Peng et al., ICLR 2024
      https://arxiv.org/abs/2309.00071

このモジュールは以下を実装する:
- NTK-by-parts による RoPE 周波数 (inv_freq) の補間
- attention temperature scaling 用の mscale
- Static / Dynamic YaRN の両対応
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


def get_mscale(scale: float, mscale: float = 1.0) -> float:
    """YaRN の attention scaling factor (mscale) を計算する。

    論文では attention score に温度 t を掛ける:
        softmax(QK^T * t / sqrt(d))

    実用近似として t ≈ 0.1 * ln(s) + 1 が使われる (s > 1 のとき)。
    mscale 引数は追加の補正係数 (デフォルト 1.0)。

    Args:
        scale: コンテキスト拡張倍率 s = target_len / original_len
        mscale: 追加のスケーリング係数

    Returns:
        attention scaling factor
    """
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _compute_yarn_inv_freq(
    dim: int,
    base: float,
    scale: float,
    original_max_position_embeddings: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> torch.Tensor:
    """NTK-by-parts で補間した RoPE の inv_freq を計算する。

    各次元 i (0-indexed, ペア単位) について:
        theta_i = base^(-2i / dim)
        lambda_i = 2*pi / theta_i          (波長)
        r_i = L / lambda_i                  (元コンテキスト内の回転数)

    補間ルール:
        r_i < beta_slow  (低周波 / 長波長):  PI と同様に theta_i / scale
        r_i > beta_fast  (高周波 / 短波長):  そのまま theta_i
        中間: 線形ランプでブレンド

    Args:
        dim: head_dim (RoPE を適用する次元数。偶数)
        base: RoPE の基底 (Llama 系は 10000)
        scale: 拡張倍率 s
        original_max_position_embeddings: 学習時のコンテキスト長 L
        beta_fast: 高周波側の閾値 (論文の beta, 推奨 32)
        beta_slow: 低周波側の閾値 (論文の alpha, 推奨 1)

    Returns:
        inv_freq: shape [dim/2]
    """
    # 基本の周波数
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    if scale <= 1.0:
        return inv_freq

    # PI (線形補間): 全次元を一律に s で割る
    inv_freq_pi = inv_freq / scale

    # 各次元の波長と、元コンテキスト内での回転数 r_i
    wavelengths = 2.0 * math.pi / inv_freq
    rotations = original_max_position_embeddings / wavelengths  # r_i

    # 線形ランプ gamma:
    #   r_i <= beta_slow -> gamma = 0 (PI)
    #   r_i >= beta_fast -> gamma = 1 (元の周波数を保持)
    #   中間 -> 線形補間
    gamma = (rotations - beta_slow) / (beta_fast - beta_slow)
    gamma = torch.clamp(gamma, 0.0, 1.0)

    # NTK-by-parts: 低周波は PI、高周波はそのまま、中間はブレンド
    inv_freq_yarn = inv_freq_pi * (1.0 - gamma) + inv_freq * gamma
    return inv_freq_yarn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """RoPE 用の half rotation: [x1, x2] -> [-x2, x1]."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """クエリとキーに RoPE を適用する。

    Args:
        q: [batch, heads, seq_len, head_dim]
        k: [batch, heads, seq_len, head_dim]
        cos: [seq_len, head_dim] or [1, 1, seq_len, head_dim]
        sin: [seq_len, head_dim] or [1, 1, seq_len, head_dim]
        position_ids: 未使用 (cos/sin が既に位置に対応している前提)

    Returns:
        回転後の (q, k)
    """
    # cos/sin を [1, 1, seq_len, head_dim] に揃える
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    # head_dim 全体に適用するため、ペア分を複製: [d/2] -> [d]
    cos = torch.cat([cos, cos], dim=-1)
    sin = torch.cat([sin, sin], dim=-1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class YaRNRotaryEmbedding(nn.Module):
    """YaRN 対応の Rotary Position Embedding。

    Static YaRN:
        scale を固定値 (target_len / original_len) として初期化する。

    Dynamic YaRN:
        dynamic=True にすると、入力系列長に応じて scale を動的に決める。
        (元の長さ以下では scale=1、超えたら seq_len/original_len)

    使い方:
        rope = YaRNRotaryEmbedding(
            dim=128,
            base=10000.0,
            scale=8.0,  # 4k -> 32k
            original_max_position_embeddings=4096,
        )
        cos, sin = rope(x, seq_len=seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        # attention 計算時に scaling を適用:
        # attn_scores = (q @ k.transpose(-2, -1)) * rope.attention_scaling / math.sqrt(head_dim)
    """

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        scale: float = 1.0,
        original_max_position_embeddings: int = 4096,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale_coeff: float = 1.0,
        attn_factor: Optional[float] = None,
        dynamic: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self.scale = scale
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale_coeff = mscale_coeff
        self.dynamic = dynamic

        # attention scaling factor (論文の温度 t の実用近似)
        yarn_mscale = get_mscale(scale, mscale_coeff)
        self.attention_scaling = attn_factor if attn_factor is not None else yarn_mscale

        inv_freq = _compute_yarn_inv_freq(
            dim=dim,
            base=base,
            scale=scale if not dynamic else 1.0,
            original_max_position_embeddings=original_max_position_embeddings,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # キャッシュ
        self._seq_len_cached = 0
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None

        if device is not None:
            self.to(device)

    def _update_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if seq_len <= self._seq_len_cached and self._cos_cached is not None:
            return

        # Dynamic YaRN: 入力長に応じて scale を決める
        if self.dynamic:
            scale = max(1.0, seq_len / self.original_max_position_embeddings)
            inv_freq = _compute_yarn_inv_freq(
                dim=self.dim,
                base=self.base,
                scale=scale,
                original_max_position_embeddings=self.original_max_position_embeddings,
                beta_fast=self.beta_fast,
                beta_slow=self.beta_slow,
            ).to(device)
            # dynamic の場合も mscale を合わせて更新
            self.attention_scaling = get_mscale(scale, self.mscale_coeff)
        else:
            inv_freq = self.inv_freq.to(device)

        t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)  # [seq_len, dim/2]

        # cos/sin は純粋な回転係数として保持する。
        # attention scaling は attention 計算側で使う (self.attention_scaling)。
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)

        self._cos_cached = cos.to(dtype)
        self._sin_cached = sin.to(dtype)
        self._seq_len_cached = seq_len

    def forward(
        self,
        x: torch.Tensor,
        seq_len: Optional[int] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """cos, sin を返す。

        Args:
            x: 入力テンソル (dtype/device 参照用)。shape は任意。
            seq_len: 必要な系列長。省略時は x.shape から推測しないため明示推奨。
            position_ids: 与えられた場合は最大位置+1を seq_len として使う。

        Returns:
            (cos, sin): shape [seq_len, dim/2] (apply_rotary_pos_emb 側で複製される)
        """
        if seq_len is None:
            if position_ids is not None:
                seq_len = int(position_ids.max().item()) + 1
            else:
                raise ValueError("seq_len または position_ids を指定してください")

        self._update_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        assert self._cos_cached is not None and self._sin_cached is not None
        return self._cos_cached[:seq_len], self._sin_cached[:seq_len]


if __name__ == "__main__":
    # 簡単な動作確認
    torch.manual_seed(0)

    batch, heads, seq_len, head_dim = 1, 8, 16, 64
    original_len = 8
    scale = 2.0  # 8 -> 16

    rope = YaRNRotaryEmbedding(
        dim=head_dim,
        base=10000.0,
        scale=scale,
        original_max_position_embeddings=original_len,
        beta_fast=32.0,
        beta_slow=1.0,
    )

    q = torch.randn(batch, heads, seq_len, head_dim)
    k = torch.randn(batch, heads, seq_len, head_dim)

    cos, sin = rope(q, seq_len=seq_len)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

    # attention scaling を適用したスコア計算例
    attn_scores = (q_rot @ k_rot.transpose(-2, -1)) * rope.attention_scaling / math.sqrt(head_dim)

    print("cos shape:", cos.shape)
    print("sin shape:", sin.shape)
    print("q_rot shape:", q_rot.shape)
    print("k_rot shape:", k_rot.shape)
    print("attn_scores shape:", attn_scores.shape)
    print("attention_scaling:", rope.attention_scaling)
    print("inv_freq (first 5):", rope.inv_freq[:5].tolist())
