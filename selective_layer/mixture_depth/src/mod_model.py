"""
mod_model.py
MoD Transformerのモデル定義
- MoDRouter: トークンごとの計算需要スコアリング
- RouterPredictor: 推論時の因果的ルーティング予測
- MoDBlock: MoD対応Transformerブロック
- MoDTransformer: 全体モデル
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mod_utils import get_norm, get_rope_cache, apply_rotary_pos_emb
from mod_config import CFG


class MoDRouter(nn.Module):
    """
    MoDルーター: 各トークンの隠れ状態からスカラー値を出力。
    学習時はtop-kで選択、推論時は予測器が代替。
    """
    def __init__(self, n_embd: int, hidden_dim: int, capacity_ratio: float):
        super().__init__()
        self.capacity_ratio = capacity_ratio
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        """
        x: (B, S, D) -> router_scores: (B, S)
        """
        return self.net(x).squeeze(-1)

    def select_topk(self, router_scores, seq_len):
        """
        top-k選択（学習時）。
        router_scores: (B, S)
        戻り値: mask (B, S), k (int)
        """
        k = max(1, int(seq_len * self.capacity_ratio))
        _, indices = torch.topk(router_scores, k, dim=-1)  # (B, k)
        mask = torch.zeros_like(router_scores, dtype=torch.bool)
        mask.scatter_(1, indices, True)
        return mask, k


class RouterPredictor(nn.Module):
    """
    予測ルーター: 推論時に因果的に「次の層で計算が必要か」を予測。
    勾配を流さない（stop_grad）設計。
    """
    def __init__(self, n_embd: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # 予測器は勾配を受け取らない
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        x: (B, S, D) -> pred_scores: (B, S)
        """
        return self.net(x).squeeze(-1)

    def select_predictive(self, pred_scores, seq_len, capacity_ratio):
        """
        予測的選択（推論時・因果的）。
        各トークン独立に判断し、容量比率に応じた閾値でマスク。
        """
        k = max(1, int(seq_len * capacity_ratio))
        # 閾値 = (1-capacity_ratio)分位点
        threshold = torch.quantile(
            pred_scores, 1.0 - capacity_ratio, dim=-1, keepdim=True
        )
        mask = pred_scores >= threshold
        return mask, k


class MoDBlock(nn.Module):
    """
    MoD対応Transformerブロック。
    use_routing=True: ルーターでtop-kトークンを選択、残りは残差スキップ。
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

        # 正規化
        self.ln1 = get_norm(cfg.n_embd, cfg.norm_type)
        self.ln2 = get_norm(cfg.n_embd, cfg.norm_type)

        # Attention投影
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.attn_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        # MLP (Feedforward)
        hidden_dim = 4 * cfg.n_embd
        self.mlp_up = nn.Linear(cfg.n_embd, hidden_dim, bias=False)
        self.mlp_down = nn.Linear(hidden_dim, cfg.n_embd, bias=False)

        # Dropout
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # MoDルーター（ルーティング層のみ）
        if use_routing:
            self.router = MoDRouter(
                cfg.n_embd, cfg.mod_router_dim, cfg.mod_capacity_ratio
            )
            self.router_predictor = RouterPredictor(
                cfg.n_embd, cfg.mod_router_dim
            )

        # RoPEキャッシュ
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

    def _get_rope_cache(self, T, device):
        if self.rope_cos is not None and self.rope_cos.size(2) >= T:
            return self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        cos, sin = get_rope_cache(T, self.head_dim, device)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        return cos[:, :, :T, :], sin[:, :, :T, :]

    def forward(self, x, use_predictor=False):
        """
        x: (B, T, D)
        戻り値:
          - use_routing=True: (out, router_scores, mask) または (out, None, None)
          - use_routing=False: outのみ（後方互換のためタプルで統一しない）
        """
        B, T, D = x.shape

        if not self.use_routing:
            out = self._forward_dense(x, B, T)
            return out, None, None

        # --- MoDルーティング ---
        router_scores = self.router(x)  # (B, T)

        # マスク選択
        if self.training or not use_predictor:
            mask, k = self.router.select_topk(router_scores, T)
        else:
            pred_scores = self.router_predictor(x.detach())
            mask, k = self.router_predictor.select_predictive(
                pred_scores, T, self.cfg.mod_capacity_ratio
            )

        # top-kインデックス取得（バッチ全体で同じkを使う）
        k_val = max(1, int(T * self.cfg.mod_capacity_ratio))
        _, top_indices = torch.topk(router_scores, k_val, dim=-1)  # (B, k_val)

        # Gather: 選ばれたk個のトークン
        x_selected = torch.gather(
            x, 1, top_indices.unsqueeze(-1).expand(-1, -1, D)
        )  # (B, k_val, D)

        # 選ばれたトークンでDense forward
        x_processed = self._forward_dense(x_selected, B, k_val)

        # ルーター重みを掛ける（勾配経路を維持）
        router_weights_selected = torch.gather(router_scores, 1, top_indices)
        x_processed = x_processed * router_weights_selected.unsqueeze(-1)

        # Scatter: 元の位置に書き戻し
        out = x.clone()
        out.scatter_(
            1, top_indices.unsqueeze(-1).expand(-1, -1, D), x_processed
        )

        return out, router_scores, mask

    def _forward_dense(self, x, B, T):
        """
        標準的なSelf-Attention + MLPブロック。
        x: (B, T, D) -> out: (B, T, D)
        """
        # --- Self-Attention ---
        residual = x
        x = self.ln1(x)

        qkv = self.qkv(x)  # (B, T, 3D)
        q, k, v = qkv.split(self.n_embd, dim=-1)

        # Multi-head reshape
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # RoPE
        if self.cfg.use_rope:
            cos, sin = self._get_rope_cache(T, x.device)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Attention
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale  # (B, H, T, T)

        # Causal mask
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1
        )
        attn = attn.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v  # (B, H, T, Dh)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)
        y = self.attn_proj(y)
        y = self.resid_dropout(y)
        x = residual + y

        # --- MLP ---
        residual = x
        x = self.ln2(x)
        x = self.mlp_up(x)
        x = F.gelu(x)
        x = self.mlp_down(x)
        x = self.resid_dropout(x)
        x = residual + x

        return x


class MoDTransformer(nn.Module):
    """
    MoD Transformer全体モデル。
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # ブロック構築
        self.blocks = nn.ModuleList()
        for i in range(cfg.n_layer):
            use_routing = cfg.use_mod and cfg.mod_every_other and (i % 2 == 0)
            self.blocks.append(MoDBlock(cfg, i, use_routing=use_routing))

        self.ln_f = get_norm(cfg.n_embd, cfg.norm_type)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # 重み共有（Weight Tying）
        self.token_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)

        routing_count = sum(1 for b in self.blocks if b.use_routing)
        print(
            f"MoDTransformer initialized: use_mod={cfg.use_mod}, "
            f"routing_layers={routing_count}/{cfg.n_layer}"
        )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, use_predictor=False):
        """
        idx: (B, T) 入力トークンID
        targets: (B, T) 教師ラベル
        use_predictor: 推論時に予測ルーターを使用するか
        戻り値: logits, loss, aux_loss, router_scores_list, masks_list
        """
        B, T = idx.shape
        x = self.token_emb(idx)  # (B, T, D)

        router_scores_list = []
        masks_list = []

        for block in self.blocks:
            if block.use_routing:
                x, rs, mask = block(x, use_predictor=use_predictor)
                if rs is not None:
                    router_scores_list.append(rs)
                if mask is not None:
                    masks_list.append(mask)
            else:
                x = block._forward_dense(x, B, T)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, V)

        loss = None
        aux_loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            # 補助損失（Load Balancing）
            if router_scores_list and self.cfg.use_mod and self.training:
                aux_loss = self._compute_aux_loss(router_scores_list)
                loss = loss + self.cfg.mod_aux_loss_weight * aux_loss

        return logits, loss, aux_loss, router_scores_list, masks_list

    def _compute_aux_loss(self, router_scores_list):
        """
        Load Balancing補助損失。
        各層でルーターの選択確率が均一になるように正則化。
        """
        total_loss = 0.0
        for rs in router_scores_list:
            # rs: (B, T)
            avg_probs = rs.softmax(dim=-1).mean(dim=0)  # (T,)
            target = torch.ones_like(avg_probs) / avg_probs.size(0)
            total_loss += F.mse_loss(avg_probs, target)
        return total_loss / len(router_scores_list)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        自己回帰生成。
        idx: (B, T) 文脈トークン
        戻り値: (B, T+max_new_tokens)
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _, _, _, _ = self(
                idx_cond, use_predictor=self.cfg.mod_use_predictor
            )
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
