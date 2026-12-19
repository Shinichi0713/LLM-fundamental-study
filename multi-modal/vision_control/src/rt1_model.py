"""
RT-1 (Robotics Transformer 1) PyTorch Implementation
====================================================
Brohan et al., "RT-1: Robotics Transformer for Real-World Control at Scale" (RSS 2023)

Architecture Overview:
1. Language Instruction -> FiLM conditioning
2. Image (300x300) -> EfficientNet-B3 -> Feature map (9x9x384 = 81 tokens)
3. FiLM layers inject language into image features
4. TokenLearner compresses 81 tokens -> 8 tokens
5. Causal Transformer decodes image tokens + action tokens
6. Action Tokenizer: continuous actions -> 256 discrete bins per dimension

Note: This implementation uses a lightweight LSTM language encoder in place of
Universal Sentence Encoder (USE) for standalone reproducibility. In production,
replace with a pretrained sentence embedding model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional, Union
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights


# =============================================================================
# 1. FiLM (Feature-wise Linear Modulation)
# =============================================================================
class FiLMGenerator(nn.Module):
    """
    Generates per-channel gamma and beta from a language embedding.
    Given language embedding `l`, outputs:
        gamma(l), beta(l)  ->  applied as:  x * gamma + beta
    """
    def __init__(self, lang_dim: int, num_features: int, hidden_dim: int = 512):
        super().__init__()
        self.lang_dim = lang_dim
        self.num_features = num_features
        self.mlp = nn.Sequential(
            nn.Linear(lang_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_features * 2)  # gamma + beta
        )
        # Identity initialization: gamma=1, beta=0 at start
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias[:num_features], 1.0)  # gamma = 1
        nn.init.zeros_(self.mlp[-1].bias[num_features:])           # beta = 0

    def forward(self, lang_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lang_embed: [B, lang_dim]
        Returns:
            gamma: [B, num_features]
            beta:  [B, num_features]
        """
        film_params = self.mlp(lang_embed)  # [B, num_features*2]
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        return gamma, beta


# =============================================================================
# 2. EfficientNet-B3 with FiLM
# =============================================================================
class EfficientNetB3WithFiLM(nn.Module):
    """
    EfficientNet-B3 backbone where the final convolutional feature map
    is modulated by FiLM conditioned on the language instruction.

    Input:  image [B, 3, 300, 300]
    Output: feature map [B, 384, 9, 9]  ->  flattened to 81 tokens
    """
    def __init__(self, lang_dim: int = 512):
        super().__init__()
        # Load pretrained EfficientNet-B3
        effnet = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
        self.features = effnet.features  # output will be [B, 384, H, W]

        # For 300x300 input, EfficientNet-B3 with stride reductions produces
        # roughly 9x9 spatial resolution at the final feature map.
        # The final conv_head output channels = 384.
        self.num_features = 384

        # FiLM generator for the final feature map
        self.film = FiLMGenerator(lang_dim, self.num_features, hidden_dim=512)

    def forward(self, images: torch.Tensor, lang_embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images:     [B, 3, H, W]  (expected 300x300)
            lang_embed: [B, lang_dim]
        Returns:
            feature_map: [B, 384, 9, 9]
        """
        x = self.features(images)  # [B, 384, S, S]  (S ~ 9 for 300x300)
        gamma, beta = self.film(lang_embed)  # [B, 384] each
        # Apply FiLM: per-channel scaling and shifting
        x = x * gamma[:, :, None, None] + beta[:, :, None, None]
        return x


# =============================================================================
# 3. TokenLearner
# =============================================================================
class TokenLearner(nn.Module):
    """
    Element-wise attention module that compresses N spatial tokens into M tokens.
    From Ryoo et al., "TokenLearner: Adaptive Space-Time Tokenization".

    Input:  [B, N, C]  (N = H*W spatial tokens)
    Output: [B, M, C]  (M << N, e.g., M=8)
    """
    def __init__(self, in_dim: int, num_tokens: int = 8, hidden_dim: int = 512):
        super().__init__()
        self.num_tokens = num_tokens
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_tokens)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C]
        Returns:
            out: [B, M, C]
        """
        # Compute attention weights over spatial locations for each target token
        attn = self.mlp(x)  # [B, N, M]
        attn = F.softmax(attn, dim=1)  # softmax over N spatial locations
        # Weighted combination: for each of M tokens, compute weighted sum over N
        out = torch.einsum('bnc,bnm->bmc', x, attn)  # [B, M, C]
        return out


# =============================================================================
# 4. Positional Encoding
# =============================================================================
class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        """
        return x + self.pe[:, :x.size(1), :]


# =============================================================================
# 5. Causal Transformer (Decoder-only)
# =============================================================================
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with causal masking."""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: [B, T, D]
            causal_mask: [T, T] bool. True = allow attend. If None, full causal.
        Returns:
            out: [B, T, D]
        """
        B, T, D = x.shape
        qkv = self.qkv_proj(x)  # [B, T, 3D]
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        # Reshape to multi-head
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)   # [B, H, T, d]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)   # [B, H, T, d]
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)   # [B, H, T, d]

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]

        # Apply causal mask
        if causal_mask is None:
            # Default: strict lower-triangular (including diagonal)
            causal_mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # [B, H, T, d]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(out)
        return out


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with causal self-attention."""
    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None):
        # Pre-norm + residual
        x = x + self.attn(self.norm1(x), causal_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class RT1Transformer(nn.Module):
    """
    Causal Transformer for RT-1.
    - Image tokens are treated as a bidirectional prefix (all image tokens see each other).
    - Action tokens are causal (each action token sees image tokens + previous action tokens).
    """
    def __init__(
        self,
        d_model: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 256
    ):
        super().__init__()
        self.d_model = d_model
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def build_rt1_causal_mask(self, num_image_tokens: int, num_action_tokens: int, device):
        """
        Build the RT-1 causal mask:
        - Image tokens: bidirectional among themselves, visible to all actions.
        - Action tokens: causal among themselves.

        Total tokens = num_image_tokens + num_action_tokens
        Mask shape: [T, T], True = allowed to attend.
        """
        T = num_image_tokens + num_action_tokens
        mask = torch.zeros(T, T, dtype=torch.bool, device=device)

        # Image tokens can attend to all image tokens
        mask[:num_image_tokens, :num_image_tokens] = True

        # Action tokens can attend to all image tokens
        mask[num_image_tokens:, :num_image_tokens] = True

        # Action tokens can attend to themselves causally (including current position)
        action_start = num_image_tokens
        for i in range(num_action_tokens):
            # action i can see action 0..i
            mask[action_start + i, action_start:action_start + i + 1] = True

        return mask

    def forward(self, x: torch.Tensor, num_image_tokens: int) -> torch.Tensor:
        """
        Args:
            x: [B, num_image_tokens + num_action_tokens, D]
            num_image_tokens: int
        Returns:
            out: [B, T, D]
        """
        B, T, D = x.shape
        num_action_tokens = T - num_image_tokens

        causal_mask = self.build_rt1_causal_mask(num_image_tokens, num_action_tokens, x.device)

        x = self.pos_enc(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, causal_mask)
        x = self.norm(x)
        return x


# =============================================================================
# 6. Action Tokenizer / Detokenizer
# =============================================================================
class RT1ActionTokenizer:
    """
    Continuous action discretizer for RT-1.
    Each continuous action dimension is independently clipped to [min, max],
    normalized to [0, 1], then quantized into `vocab_size` integer bins.

    Discrete actions (e.g., terminate as one-hot) are converted to a token index.
    """
    def __init__(
        self,
        action_spec: Dict[str, Dict],
        vocab_size: int = 256,
        action_order: Optional[List[str]] = None
    ):
        """
        action_spec example:
        {
            "world_vector":        {"dims": 3, "min": -1.0, "max": 1.0, "type": "continuous"},
            "rotation_delta":      {"dims": 3, "min": -3.14, "max": 3.14, "type": "continuous"},
            "gripper_closedness":  {"dims": 1, "min": -1.0, "max": 1.0, "type": "continuous"},
            "terminate":           {"dims": 2, "type": "discrete"}  # one-hot -> token
        }
        """
        self.action_spec = action_spec
        self.vocab_size = vocab_size
        self.action_order = action_order or list(action_spec.keys())

        # Pre-compute total action tokens
        self.num_action_tokens = sum(
            spec["dims"] if spec.get("type", "continuous") == "continuous" else 1
            for spec in self.action_spec.values()
        )

    def tokenize(self, actions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            actions: dict of tensors, each [B, dim]
        Returns:
            tokens: [B, num_action_tokens]  (int64)
        """
        tokens = []
        for key in self.action_order:
            spec = self.action_spec[key]
            a = actions[key]  # [B, dim]
            if spec.get("type", "continuous") == "discrete":
                # Assume one-hot -> argmax to token index
                token = torch.argmax(a, dim=-1, keepdim=True).long()  # [B, 1]
                tokens.append(token)
            else:
                # Continuous -> clip, normalize, quantize
                a = torch.clamp(a, spec["min"], spec["max"])
                a_norm = (a - spec["min"]) / (spec["max"] - spec["min"])
                token = (a_norm * (self.vocab_size - 1)).long()  # [B, dims]
                tokens.append(token)
        return torch.cat(tokens, dim=-1).long()  # [B, num_action_tokens]

    def detokenize(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            tokens: [B, num_action_tokens]  (int64)
        Returns:
            actions: dict of tensors
        """
        actions = {}
        idx = 0
        for key in self.action_order:
            spec = self.action_spec[key]
            if spec.get("type", "continuous") == "discrete":
                token = tokens[:, idx]  # [B]
                # Clamp to valid range
                token = torch.clamp(token, 0, spec["dims"] - 1)
                # One-hot encode
                a = F.one_hot(token, num_classes=spec["dims"]).float()  # [B, dims]
                actions[key] = a
                idx += 1
            else:
                dims = spec["dims"]
                token = tokens[:, idx:idx + dims].float()  # [B, dims]
                # Clamp and normalize
                token = torch.clamp(token, 0, self.vocab_size - 1)
                a = token / (self.vocab_size - 1)
                a = a * (spec["max"] - spec["min"]) + spec["min"]
                actions[key] = a
                idx += dims
        return actions


# =============================================================================
# 7. Language Encoder (Lightweight replacement for Universal Sentence Encoder)
# =============================================================================
class SimpleLanguageEncoder(nn.Module):
    """
    Stand-in for Universal Sentence Encoder (USE).
    In production, swap this with a pretrained sentence transformer or USE port.

    Input: token indices [B, seq_len] (for dummy use)
    Output: sentence embedding [B, lang_dim]
    """
    def __init__(self, vocab_size: int = 10000, lang_dim: int = 512, hidden_dim: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(hidden_dim * 2, lang_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: [B, seq_len]  (padded token indices)
        Returns:
            embed: [B, lang_dim]
        """
        x = self.embedding(tokens)  # [B, T, H]
        _, (h_n, _) = self.lstm(x)  # h_n: [2, B, H]
        h = torch.cat([h_n[0], h_n[1]], dim=-1)  # [B, H*2]
        return self.proj(h)  # [B, lang_dim]


# =============================================================================
# 8. RT-1 Full Model
# =============================================================================
class RT1(nn.Module):
    """
    Full RT-1 model integrating all components.

    Args:
        action_spec: specification of action space for tokenization
        action_order: order of action keys for tokenization
        vocab_size: discretization bins per continuous action dimension (default 256)
        num_image_tokens: output tokens from TokenLearner (default 8)
        d_model: Transformer dimension (default 512)
        num_layers: Transformer layers (default 8)
        num_heads: Transformer heads (default 8)
        dim_feedforward: FFN hidden dim (default 2048)
        lang_dim: language embedding dimension (default 512)
        num_images: number of history images (default 1 for simplicity; paper uses 6)
    """
    def __init__(
        self,
        action_spec: Dict[str, Dict],
        action_order: List[str],
        vocab_size: int = 256,
        num_image_tokens: int = 8,
        d_model: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        lang_dim: int = 512,
        num_images: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_image_tokens = num_image_tokens
        self.d_model = d_model
        self.num_images = num_images
        self.action_order = action_order

        # Action tokenizer (stateless utility)
        self.action_tokenizer = RT1ActionTokenizer(action_spec, vocab_size, action_order)
        self.num_action_tokens = self.action_tokenizer.num_action_tokens

        # Language encoder (replaceable with USE or sentence-transformers)
        self.lang_encoder = SimpleLanguageEncoder(lang_dim=lang_dim)

        # Vision backbone with FiLM
        self.image_encoder = EfficientNetB3WithFiLM(lang_dim=lang_dim)
        self.image_feature_dim = self.image_encoder.num_features  # 384

        # TokenLearner: compresses spatial tokens per image
        self.token_learner = TokenLearner(self.image_feature_dim, num_tokens=num_image_tokens, hidden_dim=512)

        # Projection from image feature dim to Transformer dim
        self.image_proj = nn.Linear(self.image_feature_dim, d_model)

        # Action token embedding (discrete tokens -> d_model)
        self.action_embed = nn.Embedding(vocab_size, d_model)

        # Causal Transformer
        self.transformer = RT1Transformer(
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=256
        )

        # Output heads: one classifier per action token position
        self.action_heads = nn.ModuleList([
            nn.Linear(d_model, vocab_size) for _ in range(self.num_action_tokens)
        ])

    def encode_images(self, images: torch.Tensor, lang_embed: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of images (or image history) into a compact set of tokens.

        Args:
            images: [B, num_images, 3, H, W] or [B, 3, H, W]
            lang_embed: [B, lang_dim]
        Returns:
            img_tokens: [B, num_images * num_image_tokens, d_model]
        """
        if images.dim() == 4:
            images = images.unsqueeze(1)  # [B, 1, 3, H, W]

        B, N_img, C, H, W = images.shape
        # Flatten batch and image dimensions
        images_flat = images.view(B * N_img, C, H, W)
        lang_embed_rep = lang_embed.unsqueeze(1).expand(-1, N_img, -1).reshape(B * N_img, -1)

        # EfficientNet + FiLM
        features = self.image_encoder(images_flat, lang_embed_rep)  # [B*N_img, 384, S, S]

        # Flatten spatial dims -> tokens
        features = features.flatten(2).permute(0, 2, 1)  # [B*N_img, S*S, 384]

        # TokenLearner compression
        tokens = self.token_learner(features)  # [B*N_img, num_image_tokens, 384]

        # Project to d_model
        tokens = self.image_proj(tokens)  # [B*N_img, num_image_tokens, d_model]

        # Restore batch dimension
        tokens = tokens.view(B, N_img * self.num_image_tokens, self.d_model)
        return tokens

    def forward(
        self,
        images: torch.Tensor,
        lang_tokens: torch.Tensor,
        action_tokens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Training forward pass (teacher forcing).

        Args:
            images:     [B, num_images, 3, H, W] or [B, 3, H, W]
            lang_tokens:[B, seq_len]  (token indices for language instruction)
            action_tokens: [B, num_action_tokens]  (teacher forcing input, long)
                           If None, assumes inference mode with zero-init actions.
        Returns:
            logits: [B, num_action_tokens, vocab_size]
        """
        B = images.size(0)

        # Encode language
        lang_embed = self.lang_encoder(lang_tokens)  # [B, lang_dim]

        # Encode images -> tokens
        img_tokens = self.encode_images(images, lang_embed)  # [B, N_img*8, d_model]
        num_img_tokens = img_tokens.size(1)

        # Action tokens (teacher forcing)
        if action_tokens is None:
            action_tokens = torch.zeros(B, self.num_action_tokens, dtype=torch.long, device=images.device)
        act_tokens_emb = self.action_embed(action_tokens)  # [B, num_action_tokens, d_model]

        # Concatenate image prefix + action sequence
        transformer_input = torch.cat([img_tokens, act_tokens_emb], dim=1)  # [B, num_img_tokens + num_action_tokens, D]

        # Causal Transformer
        hidden = self.transformer(transformer_input, num_image_tokens=num_img_tokens)  # [B, T, D]

        # Extract action positions
        action_hidden = hidden[:, num_img_tokens:, :]  # [B, num_action_tokens, D]

        # Per-action-token classification
        logits = torch.stack([head(action_hidden[:, i, :]) for i, head in enumerate(self.action_heads)], dim=1)
        # [B, num_action_tokens, vocab_size]
        return logits

    @torch.no_grad()
    def infer(
        self,
        images: torch.Tensor,
        lang_tokens: torch.Tensor,
        temperature: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Autoregressive inference (or parallel if preferred).
        RT-1 paper uses parallel prediction for action tokens, but here we
        support causal generation for generality.

        Args:
            images:      [B, num_images, 3, H, W] or [B, 3, H, W]
            lang_tokens: [B, seq_len]
            temperature: sampling temperature
        Returns:
            actions: dict of detokenized action tensors
        """
        self.eval()
        B = images.size(0)
        device = images.device

        # Encode language and images once
        lang_embed = self.lang_encoder(lang_tokens)
        img_tokens = self.encode_images(images, lang_embed)  # [B, num_img_tokens, D]
        num_img_tokens = img_tokens.size(1)

        # Autoregressively generate action tokens
        generated = torch.zeros(B, self.num_action_tokens, dtype=torch.long, device=device)

        for t in range(self.num_action_tokens):
            # Embed currently generated tokens
            act_emb = self.action_embed(generated)  # [B, num_action_tokens, D]
            transformer_input = torch.cat([img_tokens, act_emb], dim=1)
            hidden = self.transformer(transformer_input, num_image_tokens=num_img_tokens)
            action_hidden = hidden[:, num_img_tokens:, :]  # [B, num_action_tokens, D]

            # Predict only the t-th token
            logit = self.action_heads[t](action_hidden[:, t, :])  # [B, vocab_size]
            if temperature > 0:
                prob = F.softmax(logit / temperature, dim=-1)
                next_token = torch.multinomial(prob, num_samples=1).squeeze(-1)  # [B]
            else:
                next_token = torch.argmax(logit, dim=-1)  # [B]
            generated[:, t] = next_token

        # Detokenize
        actions = self.action_tokenizer.detokenize(generated)
        return actions


# =============================================================================
# 9. Demo / Sanity Check
# =============================================================================
if __name__ == "__main__":
    # Action spec matching a typical robot arm (e.g., Google Robot)
    ACTION_SPEC = {
        "world_vector":       {"dims": 3, "min": -1.0, "max": 1.0, "type": "continuous"},
        "rotation_delta":     {"dims": 3, "min": -3.14, "max": 3.14, "type": "continuous"},
        "gripper_closedness_action": {"dims": 1, "min": -1.0, "max": 1.0, "type": "continuous"},
        "terminate":          {"dims": 2, "type": "discrete"}
    }
    ACTION_ORDER = ["world_vector", "rotation_delta", "gripper_closedness_action", "terminate"]

    # Model instantiation
    model = RT1(
        action_spec=ACTION_SPEC,
        action_order=ACTION_ORDER,
        vocab_size=256,
        num_image_tokens=8,
        d_model=512,
        num_layers=8,
        num_heads=8,
        dim_feedforward=2048,
        lang_dim=512,
        num_images=1,
        dropout=0.1
    )

    # Dummy inputs
    B = 2
    images = torch.randn(B, 3, 300, 300)
    lang_tokens = torch.randint(0, 10000, (B, 10))  # dummy tokenized instructions

    # Dummy ground-truth actions for teacher forcing
    gt_actions = {
        "world_vector": torch.randn(B, 3).clamp(-1, 1),
        "rotation_delta": torch.randn(B, 3).clamp(-3.14, 3.14),
        "gripper_closedness_action": torch.randn(B, 1).clamp(-1, 1),
        "terminate": F.one_hot(torch.randint(0, 2, (B,)), num_classes=2).float()
    }
    action_tokens = model.action_tokenizer.tokenize(gt_actions)  # [B, 8]
    print("Action tokens shape:", action_tokens.shape)  # [2, 8]

    # Forward pass
    logits = model(images, lang_tokens, action_tokens)
    print("Logits shape:", logits.shape)  # [2, 8, 256]

    # Inference
    pred_actions = model.infer(images, lang_tokens, temperature=0.0)
    print("Predicted actions keys:", pred_actions.keys())
    for k, v in pred_actions.items():
        print(f"  {k}: shape {v.shape}, dtype {v.dtype}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,} (~{total_params/1e6:.1f}M)")
    print("RT-1 model ready for training or inference.")
