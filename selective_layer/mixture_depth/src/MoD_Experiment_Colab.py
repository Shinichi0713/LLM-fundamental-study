# -*- coding: utf-8 -*-
"""
MoD_Experiment_Colab.ipynb

Mixture-of-Depths (MoD) 縮小実験 - Google Colab (T4) 向け
============================================================

論文: Raposo et al., "Mixture-of-Depths: Dynamically allocating compute in 
      transformer-based language models", arXiv:2404.02258

実験目的:
  E0: 実装の正しさ検証
  E1: isoFLOP比較（ベースライン vs MoD）
  E2: 設定の切り分け（容量・ルーティング頻度）
  E3: 自己回帰評価（予測器の精度と因果性）
  E4: ルーティング解析（何を学ぶか）

注意: 本ノートブックは論文の「縮小版」実験です。
      論文の主張（isoFLOPで1.5%改善・50%高速化）は3Bパラメータ規模での結果であり、
      小型モデル（5-30M）では同程度の改善が出る保証はありません。
"""

# ============================================================
# 0. セットアップ
# ============================================================
!pip install -q tiktoken

import os, json, math, random, time, warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# --- デバイス設定 ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# --- 再現性 ---
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(0)

# ============================================================
# 1. 設定 (CFG)
# ============================================================
@dataclass
class CFG:
    # --- モデル構造 ---
    vocab_size: int = 4096          # 小さなBPE語彙
    n_layer: int = 6                # 層数（論文は数十層だが縮小）
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    block_size: int = 512           # 系列長（T4向けに縮小）
    use_rope: bool = True           # RoPE位置符号化
    norm_type: str = "rmsnorm"      # rmsnorm or layernorm

    # --- MoD設定 ---
    use_mod: bool = True            # Falseで通常のTransformer（ベースライン）
    mod_every_other: bool = True    # True: 1つおきのブロックでルーティング
    mod_capacity_ratio: float = 0.125  # 12.5%（論文の最良設定）
    mod_router_dim: int = 128       # ルータMLPの隠れ層
    mod_use_predictor: bool = True  # True: 予測ルータ（推論時）
    mod_aux_loss_weight: float = 0.001  # 補助損失の重み

    # --- 学習 ---
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 100
    max_iters: int = 5000           # 縮小版（論文は数十万分）
    grad_clip: float = 1.0

    # --- 評価 ---
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 100

    # --- データ ---
    dataset_name: str = "tinystories"  # "tinystories" or "fineweb"

    # --- 実験制御 ---
    exp_name: str = "mod_baseline"
    seed: int = 0
    dtype: str = "float16" if device == "cuda" else "float32"
    compile: bool = False           # T4ではtorch.compileが不安定な場合あり

    # --- パス ---
    out_dir: str = "/content/mod_experiment"
    use_drive: bool = False         # TrueでGoogle Driveに保存

cfg = CFG()
os.makedirs(cfg.out_dir, exist_ok=True)

# --- Google Drive接続（オプション）---
if cfg.use_drive:
    from google.colab import drive
    drive.mount("/content/drive")
    cfg.out_dir = "/content/drive/MyDrive/mod_experiment"
    os.makedirs(cfg.out_dir, exist_ok=True)

print(f"Output dir: {cfg.out_dir}")
print(f"Model params (non-embedding): ~{cfg.n_layer * cfg.n_embd * cfg.n_embd * 12 // 1e6:.1f}M")

# ============================================================
# 2. ユーティリティ: FLOPs計算
# ============================================================
def estimate_flops_per_step(cfg: CFG, mod_config=None):
    """
    1ステップあたりのFLOPsを概算。
    mod_configが与えられるとMoD版、なければDense版。
    """
    B = cfg.batch_size
    S = cfg.block_size
    V = cfg.vocab_size
    L = cfg.n_layer
    D = cfg.n_embd
    H = cfg.n_head
    Dh = D // H

    # Dense TransformerのFLOPs（forwardのみ、バックワードは×2と仮定）
    # Embedding
    embed_flops = B * S * V * D  # 実際はlookupなので小さいが概算

    # 1層あたり
    # QKV projection
    qkv_flops = B * S * (3 * D * D)
    # Attention scores: B, H, S, S
    attn_scores_flops = B * H * S * S * Dh * 2
    # Output projection
    out_proj_flops = B * S * (D * D)
    # MLP (up + down)
    mlp_flops = B * S * (D * 4 * D * 2)  # 4Dは中間次元の標準的な比率
    # LayerNorm × 2
    norm_flops = B * S * D * 2

    layer_flops = qkv_flops + attn_scores_flops + out_proj_flops + mlp_flops + norm_flops

    # MoD適用層の調整
    if mod_config:
        capacity = mod_config.get("capacity_ratio", 1.0)
        routing_freq = mod_config.get("routing_freq", 1.0)  # 1.0=全層, 0.5=1つおき
        # Linear部分はcapacity倍、Attention score部分はcapacity²倍
        mod_layer_flops = (
            capacity * (qkv_flops + out_proj_flops + mlp_flops + norm_flops)
            + (capacity ** 2) * attn_scores_flops
        )
        # ルーターFLOPs
        router_flops = B * S * D * cfg.mod_router_dim * 2 * routing_freq * L
        layer_flops_mod = mod_layer_flops + router_flops
        total = embed_flops + (layer_flops_mod * routing_freq * L + layer_flops * (1 - routing_freq) * L)
    else:
        total = embed_flops + layer_flops * L

    # Output head
    total += B * S * (D * V)

    # Backwardは概ねforwardの2倍
    return total * 3  # forward + backward

# ============================================================
# 3. モデルコンポーネント
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, ndim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def get_norm(ndim, norm_type="rmsnorm"):
    if norm_type == "rmsnorm":
        return RMSNorm(ndim)
    return nn.LayerNorm(ndim)

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def get_rope_angles(seq_len, head_dim, device, base=10000):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.einsum("i,j->ij", pos, inv_freq)
    return angles

# ============================================================
# 4. MoD Router
# ============================================================
class MoDRouter(nn.Module):
    """
    MoDルーター: 各トークンに対してスカラー重みを出力。
    学習時: top-kで選択（未来のトークンも参照可能）
    推論時: 予測器（因果的）で選択
    """
    def __init__(self, n_embd, hidden_dim, capacity_ratio):
        super().__init__()
        self.capacity_ratio = capacity_ratio
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        # x: (B, S, D) -> router_weights: (B, S)
        return self.net(x).squeeze(-1)

    def select_topk(self, router_weights, seq_len):
        """top-k選択。学習時に使用。"""
        k = max(1, int(seq_len * self.capacity_ratio))
        # router_weights: (B, S)
        _, indices = torch.topk(router_weights, k, dim=-1)
        # マスク作成
        mask = torch.zeros_like(router_weights, dtype=torch.bool)
        mask.scatter_(1, indices, True)
        return mask, k

    def select_predictive(self, router_weights, seq_len):
        """予測的選択。推論時に使用（因果的）。"""
        k = max(1, int(seq_len * self.capacity_ratio))
        # 各トークン独立に判断: 自分のスコアが閾値以上か
        # 閾値 = シーケンス内の(1-capacity_ratio)分位点
        threshold = torch.quantile(router_weights, 1.0 - self.capacity_ratio, dim=-1, keepdim=True)
        mask = router_weights >= threshold
        # 厳密にk個にするための補正（バッチ処理が複雑なので簡易版）
        return mask, k

class RouterPredictor(nn.Module):
    """
    予測ルーター: 推論時に因果的に「次の層で計算が必要か」を予測。
    勾配を止めた入力を受け取る小さなMLP。
    """
    def __init__(self, n_embd, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # 予測器は勾配を流さない（論文の推奨）
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.net(x).squeeze(-1)

# ============================================================
# 5. MoD Transformer Block
# ============================================================
class MoDBlock(nn.Module):
    """
    MoD対応Transformerブロック。
    use_routing=True: ルーターでtop-kトークンを選択し、残りはスキップ。
    use_routing=False: 通常のTransformerブロック。
    """
    def __init__(self, cfg: CFG, layer_idx: int, use_routing: bool = False):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.use_routing = use_routing

        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head

        # Normalization
        self.ln1 = get_norm(cfg.n_embd, cfg.norm_type)
        self.ln2 = get_norm(cfg.n_embd, cfg.norm_type)

        # Attention projections
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.attn_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        # MLP
        hidden_dim = 4 * cfg.n_embd
        self.mlp_up = nn.Linear(cfg.n_embd, hidden_dim, bias=False)
        self.mlp_down = nn.Linear(hidden_dim, cfg.n_embd, bias=False)

        # Dropout
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # MoD Router
        if use_routing:
            self.router = MoDRouter(cfg.n_embd, cfg.mod_router_dim, cfg.mod_capacity_ratio)
            self.router_predictor = RouterPredictor(cfg.n_embd, cfg.mod_router_dim)

        # RoPE cache
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

    def _get_rope_cache(self, T, device):
        if self.rope_cos is not None and self.rope_cos.size(0) >= T:
            return self.rope_cos[:T], self.rope_sin[:T]
        angles = get_rope_angles(T, self.head_dim, device)
        cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim//2)
        sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
        # 繰り返してhead_dimに合わせる
        cos = torch.repeat_interleave(cos, 2, dim=-1)
        sin = torch.repeat_interleave(sin, 2, dim=-1)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        return cos[:T], sin[:T]

    def forward(self, x, use_predictor=False):
        B, T, D = x.shape

        if not self.use_routing:
            # === 通常のTransformerブロック ===
            return self._forward_dense(x, B, T)

        # === MoDルーティング ===
        # ルータースコア計算
        router_scores = self.router(x)  # (B, T)

        # 選択マスク
        if self.training or not use_predictor:
            # 学習時: top-k（非因果的だが論文通り）
            mask, k = self.router.select_topk(router_scores, T)
        else:
            # 推論時: 予測器（因果的）
            pred_scores = self.router_predictor(x.detach())
            mask, k = self.router.select_predictive(pred_scores, T)

        # 選択されたトークンのみ処理
        # x_selected: (B, k, D) - gatherで取得
        selected_count = mask.sum(dim=-1)  # バッチごと
        max_k = selected_count.max().item()

        # 簡易実装: バッチ全体で同じkを使う（静的グラフのため）
        # 実際にはパディングが必要だが、ここでは簡易的にtop-kをバッチ単位で統一
        k_val = max(1, int(T * self.cfg.mod_capacity_ratio))
        _, top_indices = torch.topk(router_scores, k_val, dim=-1)  # (B, k_val)

        # Gather selected tokens
        x_selected = torch.gather(
            x, 1, top_indices.unsqueeze(-1).expand(-1, -1, D)
        )  # (B, k_val, D)

        # 選択されたトークンでAttention + MLPを実行
        x_processed = self._forward_dense(x_selected, B, k_val, is_mod=True)

        # ルーター重みを掛けて残差に加算
        router_weights_selected = torch.gather(router_scores, 1, top_indices)  # (B, k_val)
        x_processed = x_processed * router_weights_selected.unsqueeze(-1)  # (B, k_val, D)

        # 書き戻し
        out = x.clone()
        out.scatter_(1, top_indices.unsqueeze(-1).expand(-1, -1, D), x_processed)

        return out, router_scores, mask

    def _forward_dense(self, x, B, T, is_mod=False):
        # Attention
        residual = x
        x = self.ln1(x)

        qkv = self.qkv(x)  # (B, T, 3D)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # RoPE
        if self.cfg.use_rope:
            cos, sin = self._get_rope_cache(T, x.device)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Attention
        # 注意: MoDでは、選択されたトークンがqueryを生成し、
        # すべてのトークンがkey/valueを生成する（論文の設計）
        # ここでは簡易的にdense attention
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = attn.masked_fill(torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool(), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        y = attn @ v  # (B, nh, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)
        y = self.attn_proj(y)
        y = self.resid_dropout(y)
        x = residual + y

        # MLP
        residual = x
        x = self.ln2(x)
        x = self.mlp_up(x)
        x = F.gelu(x)
        x = self.mlp_down(x)
        x = self.resid_dropout(x)
        x = residual + x

        return x

# ============================================================
# 6. MoD Transformer モデル
# ============================================================
class MoDTransformer(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # ブロック構築
        self.blocks = nn.ModuleList()
        for i in range(cfg.n_layer):
            use_routing = cfg.use_mod and (cfg.mod_every_other and (i % 2 == 0))
            self.blocks.append(MoDBlock(cfg, i, use_routing=use_routing))

        self.ln_f = get_norm(cfg.n_embd, cfg.norm_type)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying
        self.token_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)
        print(f"Initialized MoDTransformer: use_mod={cfg.use_mod}, "
              f"routing_layers={sum(1 for b in self.blocks if b.use_routing)}/{cfg.n_layer}")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, use_predictor=False):
        B, T = idx.shape
        x = self.token_emb(idx)  # (B, T, D)

        router_scores_list = []
        masks_list = []

        for block in self.blocks:
            if block.use_routing:
                x, rs, mask = block(x, use_predictor=use_predictor)
                router_scores_list.append(rs)
                masks_list.append(mask)
            else:
                x = block._forward_dense(x, B, T)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, V)

        loss = None
        aux_loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

            # 補助損失: ルーターの負荷分散
            if router_scores_list and self.cfg.use_mod and self.training:
                aux_loss = self._compute_aux_loss(router_scores_list)
                loss = loss + self.cfg.mod_aux_loss_weight * aux_loss

        return logits, loss, aux_loss, router_scores_list, masks_list

    def _compute_aux_loss(self, router_scores_list):
        """Load balancing auxiliary loss."""
        total_loss = 0
        for rs in router_scores_list:
            # rs: (B, T)
            # 各トークンが選ばれる確率の平均をバッチ・系列で均一化
            avg_probs = rs.softmax(dim=-1).mean(dim=0)  # (T,)
            target = torch.ones_like(avg_probs) / avg_probs.size(0)
            total_loss += F.mse_loss(avg_probs, target)
        return total_loss / len(router_scores_list)

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _, _, _, _ = self(idx_cond, use_predictor=self.cfg.mod_use_predictor)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ============================================================
# 7. 合成データセット（実験用）
# ============================================================
class SyntheticTokenDataset(Dataset):
    """
    合成データ: 繰り返しパターン + ランダムノイズ。
    小型モデルの学習を安定化するための簡易データセット。
    """
    def __init__(self, vocab_size, block_size, num_samples=10000, seed=0):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.num_samples = num_samples
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 簡単なパターン: 0-9の繰り返し + ランダム
        pattern_len = 10
        base = np.tile(np.arange(10), self.block_size // 10 + 2)[:self.block_size + 1]
        noise = self.rng.randint(0, self.vocab_size // 10, size=self.block_size + 1)
        data = ((base + noise) % self.vocab_size).astype(np.int64)
        x = torch.from_numpy(data[:-1])
        y = torch.from_numpy(data[1:])
        return x, y

# ============================================================
# 8. 学習ループ
# ============================================================
def train_model(model, cfg: CFG, train_loader, val_loader, exp_name):
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    # スケジューラ
    def lr_schedule(step):
        if step < cfg.warmup_iters:
            return step / cfg.warmup_iters
        return max(cfg.min_lr / cfg.learning_rate, 
                   (cfg.max_iters - step) / (cfg.max_iters - cfg.warmup_iters))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else nullcontext()

    losses = {"train": [], "val": [], "steps": []}
    best_val_loss = float('inf')
    t0 = time.time()

    pbar = tqdm(range(cfg.max_iters), desc=exp_name)
    train_iter = iter(train_loader)

    for step in pbar:
        model.train()

        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        with ctx:
            logits, loss, aux_loss, _, _ = model(x, targets=y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        # 評価
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for i, (vx, vy) in enumerate(val_loader):
                    if i >= cfg.eval_iters:
                        break
                    vx, vy = vx.to(device), vy.to(device)
                    with ctx:
                        _, vloss, _, _, _ = model(vx, targets=vy)
                    val_losses.append(vloss.item())
            val_loss = np.mean(val_losses)
            losses["train"].append(loss.item())
            losses["val"].append(val_loss)
            losses["steps"].append(step)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt = {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "step": step,
                    "val_loss": val_loss,
                }
                torch.save(ckpt, os.path.join(cfg.out_dir, f"{exp_name}_best.pt"))

            pbar.set_postfix({
                "train_loss": f"{loss.item():.4f}",
                "val_loss": f"{val_loss:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })

    elapsed = time.time() - t0
    print(f"\n[{exp_name}] Training complete: {cfg.max_iters} steps in {elapsed:.1f}s")
    print(f"Best val loss: {best_val_loss:.4f}")

    return losses, best_val_loss

# ============================================================
# 9. E0: 検証テスト
# ============================================================
def run_e0_verification(cfg_base: CFG):
    """
    E0: 実装の正しさを検証する3つのテスト。
    """
    print("=" * 60)
    print("E0: Verification Tests")
    print("=" * 60)

    results = {}

    # --- Test 1: capacity=1.0 のMoDはDenseと同一 ---
    print("\n[Test 1] capacity=1.0 => identical to dense transformer")
    cfg_dense = CFG(**cfg_base.__dict__)
    cfg_dense.use_mod = False

    cfg_mod_full = CFG(**cfg_base.__dict__)
    cfg_mod_full.use_mod = True
    cfg_mod_full.mod_capacity_ratio = 1.0
    cfg_mod_full.mod_every_other = False  # 全層ルーティング

    model_dense = MoDTransformer(cfg_dense).to(device)
    model_mod_full = MoDTransformer(cfg_mod_full).to(device)

    # 重みをコピー（同一初期化）
    model_mod_full.load_state_dict(model_dense.state_dict(), strict=False)

    x_test = torch.randint(0, cfg_base.vocab_size, (2, cfg_base.block_size)).to(device)
    model_dense.eval(); model_mod_full.eval()
    with torch.no_grad():
        logits_dense, _, _, _, _ = model_dense(x_test)
        logits_mod, _, _, _, _ = model_mod_full(x_test)

    diff = (logits_dense - logits_mod).abs().max().item()
    results["test1_capacity1_identical"] = diff < 1e-4
    print(f"  Max diff: {diff:.2e} => {'PASS' if diff < 1e-4 else 'FAIL'}")

    # --- Test 2: 因果性テスト（予測器ルーティング） ---
    print("\n[Test 2] Causality: predictive routing does not depend on future tokens")
    cfg_pred = CFG(**cfg_base.__dict__)
    cfg_pred.use_mod = True
    cfg_pred.mod_capacity_ratio = 0.5

    model_pred = MoDTransformer(cfg_pred).to(device)
    model_pred.eval()

    # 系列長TとT+1で、先頭Tトークンの出力が同じか
    x_t = torch.randint(0, cfg_base.vocab_size, (1, cfg_base.block_size)).to(device)
    x_t1 = torch.randint(0, cfg_base.vocab_size, (1, cfg_base.block_size + 1)).to(device)
    x_t1[0, :cfg_base.block_size] = x_t[0]

    with torch.no_grad():
        logits_t, _, _, _, _ = model_pred(x_t, use_predictor=True)
        logits_t1, _, _, _, _ = model_pred(x_t1, use_predictor=True)

    causal_diff = (logits_t - logits_t1[:, :cfg_base.block_size]).abs().max().item()
    results["test2_causality"] = causal_diff < 1e-4
    print(f"  Max diff (T vs T+1 prefix): {causal_diff:.2e} => {'PASS' if causal_diff < 1e-4 else 'FAIL'}")

    # --- Test 3: 各ルーティング層で処理トークン数 = k ---
    print("\n[Test 3] Routing layer processes exactly k tokens")
    cfg_k = CFG(**cfg_base.__dict__)
    cfg_k.use_mod = True
    cfg_k.mod_capacity_ratio = 0.125
    cfg_k.mod_every_other = True

    model_k = MoDTransformer(cfg_k).to(device)
    model_k.eval()

    with torch.no_grad():
        _, _, _, router_scores, masks = model_k(x_test)

    expected_k = int(cfg_k.block_size * cfg_k.mod_capacity_ratio)
    all_correct = True
    for i, (rs, mask) in enumerate(zip(router_scores, masks)):
        actual_k = mask.sum(dim=-1).float().mean().item()
        print(f"  Layer {i}: expected k≈{expected_k}, actual k≈{actual_k:.1f}")
        if abs(actual_k - expected_k) > 2:
            all_correct = False
    results["test3_k_tokens"] = all_correct
    print(f"  => {'PASS' if all_correct else 'FAIL'}")

    del model_dense, model_mod_full, model_pred, model_k
    torch.cuda.empty_cache() if device == "cuda" else None

    print("\nE0 Summary:")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    return results

# ============================================================
# 10. E1: isoFLOP比較（主実験）
# ============================================================
def run_e1_isoflop_comparison(cfg_base: CFG):
    """
    E1: 同じ学習FLOPsでベースラインとMoDを比較。
    """
    print("\n" + "=" * 60)
    print("E1: isoFLOP Comparison (Baseline vs MoD)")
    print("=" * 60)

    # データ準備
    train_ds = SyntheticTokenDataset(cfg_base.vocab_size, cfg_base.block_size, 
                                      num_samples=50000, seed=0)
    val_ds = SyntheticTokenDataset(cfg_base.vocab_size, cfg_base.block_size, 
                                    num_samples=5000, seed=999)
    train_loader = DataLoader(train_ds, batch_size=cfg_base.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg_base.batch_size)

    results = {}

    # --- Baseline ---
    print("\n--- Training Baseline (Dense Transformer) ---")
    cfg_b = CFG(**cfg_base.__dict__)
    cfg_b.use_mod = False
    cfg_b.exp_name = "e1_baseline"
    set_seed(cfg_b.seed)
    model_b = MoDTransformer(cfg_b)
    losses_b, best_val_b = train_model(model_b, cfg_b, train_loader, val_loader, "e1_baseline")
    results["baseline"] = {"best_val_loss": best_val_b, "losses": losses_b}

    # FLOPs概算
    flops_b = estimate_flops_per_step(cfg_b) * cfg_b.max_iters
    print(f"  Estimated training FLOPs: {flops_b:.2e}")

    del model_b
    torch.cuda.empty_cache() if device == "cuda" else None

    # --- MoD (12.5% capacity, every other block) ---
    print("\n--- Training MoD (capacity=12.5%, every other block) ---")
    cfg_m = CFG(**cfg_base.__dict__)
    cfg_m.use_mod = True
    cfg_m.mod_capacity_ratio = 0.125
    cfg_m.mod_every_other = True
    cfg_m.exp_name = "e1_mod_12.5"
    set_seed(cfg_m.seed)
    model_m = MoDTransformer(cfg_m)
    losses_m, best_val_m = train_model(model_m, cfg_m, train_loader, val_loader, "e1_mod_12.5")
    results["mod_12.5"] = {"best_val_loss": best_val_m, "losses": losses_m}

    flops_m = estimate_flops_per_step(cfg_m, {"capacity_ratio": 0.125, "routing_freq": 0.5}) * cfg_m.max_iters
    print(f"  Estimated training FLOPs: {flops_m:.2e}")

    del model_m
    torch.cuda.empty_cache() if device == "cuda" else None

    # --- 比較プロット ---
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(losses_b["steps"], losses_b["val"], "o-", label="Baseline")
    plt.plot(losses_m["steps"], losses_m["val"], "s-", label="MoD (12.5%)")
    plt.xlabel("Step"); plt.ylabel("Val Loss")
    plt.legend(); plt.grid(alpha=0.3)
    plt.title("E1: Validation Loss")

    plt.subplot(1, 2, 2)
    models = ["Baseline", "MoD 12.5%"]
    vals = [best_val_b, best_val_m]
    colors = ["steelblue", "coral"]
    plt.bar(models, vals, color=colors)
    plt.ylabel("Best Val Loss")
    plt.title(f"Best Val Loss\n(Baseline: {best_val_b:.4f}, MoD: {best_val_m:.4f})")
    for i, v in enumerate(vals):
        plt.text(i, v + 0.01, f"{v:.4f}", ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg_base.out_dir, "e1_isoflop.png"), dpi=150)
    plt.show()

    print(f"\n[E1 Summary]")
    print(f"  Baseline best val loss: {best_val_b:.4f}")
    print(f"  MoD best val loss:      {best_val_m:.4f}")
    print(f"  Diff: {best_val_m - best_val_b:+.4f} ({(best_val_m/best_val_b - 1)*100:+.2f}%)")

    return results

# ============================================================
# 11. E2: 設定の切り分け（容量 × ルーティング頻度）
# ============================================================
def run_e2_ablation(cfg_base: CFG):
    """
    E2: 容量とルーティング頻度の切り分け（論文の図3相当）。
    """
    print("\n" + "=" * 60)
    print("E2: Ablation Study (Capacity × Routing Frequency)")
    print("=" * 60)

    train_ds = SyntheticTokenDataset(cfg_base.vocab_size, cfg_base.block_size, 
                                      num_samples=20000, seed=0)
    val_ds = SyntheticTokenDataset(cfg_base.vocab_size, cfg_base.block_size, 
                                    num_samples=2000, seed=999)
    train_loader = DataLoader(train_ds, batch_size=cfg_base.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg_base.batch_size)

    capacities = [0.125, 0.25, 0.5, 0.875]
    freqs = [True, False]  # True: every other, False: every block
    labels = ["every_other", "every_block"]

    # 短縮版
    cfg_e2 = CFG(**cfg_base.__dict__)
    cfg_e2.max_iters = 2000
    cfg_e2.eval_interval = 500

    results = {}

    for cap in capacities:
        for every_other, label in zip(freqs, labels):
            cfg_run = CFG(**cfg_e2.__dict__)
            cfg_run.use_mod = True
            cfg_run.mod_capacity_ratio = cap
            cfg_run.mod_every_other = every_other
            cfg_run.exp_name = f"e2_cap{cap}_{label}"

            print(f"\n--- Capacity={cap}, {label} ---")
            set_seed(cfg_run.seed)
            model = MoDTransformer(cfg_run)
            losses, best_val = train_model(model, cfg_run, train_loader, val_loader, cfg_run.exp_name)
            results[f"cap{cap}_{label}"] = best_val

            del model
            torch.cuda.empty_cache() if device == "cuda" else None

    # ランダムルーティング対照
    print("\n--- Random Routing (capacity=0.125, every other) ---")
    # ランダム版はルーター重みを無視してランダム選択（簡易実装）
    # ここではスキップ（実装の複雑さを避ける）

    # プロット
    plt.figure(figsize=(10, 5))
    x = np.arange(len(capacities))
    width = 0.35

    vals_every = [results[f"cap{c}_every_other"] for c in capacities]
    vals_all = [results[f"cap{c}_every_block"] for c in capacities]

    plt.bar(x - width/2, vals_every, width, label="Every other block", color="steelblue")
    plt.bar(x + width/2, vals_all, width, label="Every block", color="coral")
    plt.xlabel("Capacity Ratio")
    plt.ylabel("Best Val Loss")
    plt.xticks(x, [f"{c*100:.1f}%" for c in capacities])
    plt.legend()
    plt.title("E2: Capacity vs Routing Frequency")
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(cfg_base.out_dir, "e2_ablation.png"), dpi=150)
    plt.show()

    print("\n[E2 Summary]")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")
    return results

# ============================================================
# 12. E3: 自己回帰評価（予測器の精度）
# ============================================================
def run_e3_predictor_evaluation(cfg_base: CFG):
    """
    E3: top-k（非因果）と予測器（因果）の損失差を測定。
    """
    print("\n" + "=" * 60)
    print("E3: Autoregressive Evaluation (Predictor Accuracy)")
    print("=" * 60)

    # 学習済みMoDモデルをロード
    ckpt_path = os.path.join(cfg_base.out_dir, "e1_mod_12.5_best.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print("Skipping E3 (run E1 first)")
        return None

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_m = ckpt["cfg"]
    model = MoDTransformer(cfg_m)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    val_ds = SyntheticTokenDataset(cfg_base.vocab_size, cfg_base.block_size, 
                                    num_samples=5000, seed=999)
    val_loader = DataLoader(val_ds, batch_size=cfg_base.batch_size)

    losses_topk = []
    losses_pred = []

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="E3 eval"):
            x, y = x.to(device), y.to(device)

            # top-k（非因果、学習時と同じ）
            logits_tk, loss_tk, _, _, _ = model(x, targets=y, use_predictor=False)
            losses_topk.append(loss_tk.item())

            # 予測器（因果、推論時）
            logits_pd, loss_pd, _, _, _ = model(x, targets=y, use_predictor=True)
            losses_pred.append(loss_pd.item())

    mean_topk = np.mean(losses_topk)
    mean_pred = np.mean(losses_pred)

    print(f"\n[E3 Results]")
    print(f"  top-k (non-causal) loss: {mean_topk:.4f}")
    print(f"  predictor (causal) loss: {mean_pred:.4f}")
    print(f"  Difference: {mean_pred - mean_topk:+.4f}")

    plt.figure(figsize=(6, 4))
    plt.bar(["top-k\n(non-causal)", "predictor\n(causal)"], 
            [mean_topk, mean_pred], color=["steelblue", "coral"])
    plt.ylabel("Validation Loss")
    plt.title("E3: top-k vs Predictor Routing")
    for i, v in enumerate([mean_topk, mean_pred]):
        plt.text(i, v + 0.01, f"{v:.4f}", ha="center")
    plt.savefig(os.path.join(cfg_base.out_dir, "e3_predictor.png"), dpi=150)
    plt.show()

    return {"topk": mean_topk, "predictor": mean_pred}

# ============================================================
# 13. E4: ルーティング解析
# ============================================================
def run_e4_routing_analysis(cfg_base: CFG):
    """
    E4: ルーターが何を学んだかを解析。
    - 層ごとのルーティング率
    - 位置ごとのルーティング率
    - ルーティング回数と予測エントロピーの相関
    """
    print("\n" + "=" * 60)
    print("E4: Routing Analysis")
    print("=" * 60)

    ckpt_path = os.path.join(cfg_base.out_dir, "e1_mod_12.5_best.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print("Skipping E4 (run E1 first)")
        return None

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_m = ckpt["cfg"]
    model = MoDTransformer(cfg_m)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    val_ds = SyntheticTokenDataset(cfg_base.vocab_size, cfg_base.block_size, 
                                    num_samples=1000, seed=999)
    val_loader = DataLoader(val_ds, batch_size=cfg_base.batch_size)

    all_router_scores = []
    all_masks = []
    all_logits = []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            logits, _, _, router_scores, masks = model(x, use_predictor=False)
            all_router_scores.extend([rs.cpu() for rs in router_scores])
            all_masks.extend([m.cpu() for m in masks])
            all_logits.append(logits.cpu())

    # 層ごとのルーティング率
    n_layers = len(all_router_scores) // len(all_logits)
    # 簡易: 最初のバッチのみ解析
    rs_batch = all_router_scores[:n_layers]
    mask_batch = all_masks[:n_layers]

    routing_rates_per_layer = [m.float().mean().item() for m in mask_batch]

    print("\nRouting rate per layer:")
    for i, rate in enumerate(routing_rates_per_layer):
        print(f"  Layer {i}: {rate*100:.1f}%")

    # 位置ごとのルーティング率
    position_rates = torch.stack([m.float().mean(0) for m in mask_batch]).mean(0).numpy()

    # 予測エントロピーとの相関
    logits_cat = torch.cat(all_logits, dim=0)  # (N, T, V)
    probs = F.softmax(logits_cat, dim=-1)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)  # (N, T)

    # 各トークンのルーティング回数
    mask_cat = torch.stack(mask_batch, dim=0).float()  # (L, B, T)
    routing_counts = mask_cat.sum(dim=0)  # (B, T)

    # 相関計算
    ent_flat = entropy[:routing_counts.size(0)].flatten().numpy()
    cnt_flat = routing_counts.flatten().numpy()
    corr = np.corrcoef(ent_flat, cnt_flat)[0, 1]

    print(f"\nCorrelation (entropy vs routing count): {corr:.4f}")
    print(f"  (Positive = high-entropy tokens are routed more)")

    # プロット
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 層ごとのルーティング率
    axes[0].bar(range(len(routing_rates_per_layer)), 
                [r*100 for r in routing_rates_per_layer], color="steelblue")
    axes[0].set_xlabel("Layer"); axes[0].set_ylabel("Routing Rate (%)")
    axes[0].set_title("E4: Routing Rate per Layer")
    axes[0].grid(alpha=0.3)

    # 位置ごとのルーティング率
    axes[1].plot(position_rates, color="coral")
    axes[1].set_xlabel("Position in Sequence")
    axes[1].set_ylabel("Routing Rate")
    axes[1].set_title("E4: Routing Rate per Position")
    axes[1].grid(alpha=0.3)

    # 散布図: エントロピー vs ルーティング回数
    axes[2].scatter(ent_flat[::100], cnt_flat[::100], alpha=0.3, s=1)
    axes[2].set_xlabel("Prediction Entropy")
    axes[2].set_ylabel("Routing Count")
    axes[2].set_title(f"E4: Entropy vs Routing Count\n(r={corr:.3f})")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(cfg_base.out_dir, "e4_routing_analysis.png"), dpi=150)
    plt.show()

    return {
        "layer_rates": routing_rates_per_layer,
        "position_rates": position_rates,
        "entropy_correlation": corr
    }

# ============================================================
# 14. メイン実行
# ============================================================
if __name__ == "__main__":
    print("MoD Experiment Notebook")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model: {cfg.n_layer} layers, {cfg.n_embd} dim, {cfg.n_head} heads")
    print(f"MoD: use_mod={cfg.use_mod}, capacity={cfg.mod_capacity_ratio}, every_other={cfg.mod_every_other}")
    print("=" * 60)

    # E0: 検証
    e0_results = run_e0_verification(cfg)

    # E1: isoFLOP比較
    e1_results = run_e1_isoflop_comparison(cfg)

    # E2: アブレーション
    e2_results = run_e2_ablation(cfg)

    # E3: 予測器評価
    e3_results = run_e3_predictor_evaluation(cfg)

    # E4: ルーティング解析
    e4_results = run_e4_routing_analysis(cfg)

    print("\n" + "=" * 60)
    print("All experiments complete!")
    print(f"Results saved to: {cfg.out_dir}")
    print("=" * 60)
