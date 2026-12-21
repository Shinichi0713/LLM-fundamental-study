import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================================================================
# Rotary Position Embeddings (RoPE) - Key feature of GPT-3
# ====================================================================
def rotate_half(x):
    """Rotates half the channels of x."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(q, k, seq_len, device):
    """
    Apply Rotary Position Embeddings to query and key.
    
    Args:
        q: (batch, heads, seq_len, head_dim)
        k: (batch, heads, seq_len, head_dim)
        seq_len: int - sequence length
        device: torch.device
    
    Returns:
        q_rotated, k_rotated - both have same shape as input
    """
    head_dim = q.size(-1)
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    
    # 周波数
    theta = 10000 ** (-torch.arange(0, head_dim, 2, device=device) / head_dim)
    positions = torch.arange(seq_len, device=device)  # (seq_len,)
    
    # Compute frequencies: (seq_len, head_dim // 2)
    freqs = torch.einsum("i,j->ij", positions, theta)  # (seq_len, head_dim//2)
    
    # sin/cos: (1, 1, seq_len, head_dim//2) for broadcasting
    sin = freqs.sin()[None, None, :, :]
    cos = freqs.cos()[None, None, :, :]
    
    # RoPE: apply to even-odd dimension pairs
    # q_rot has same shape as q: (..., head_dim)
    # We compute rotated version of even-indexed elements
    # cos/sin have shape (1, 1, seq_len, head_dim//2), broadcasting works directly
    q_rot = (q[..., ::2] * cos) + (rotate_half(q)[..., ::2] * sin)
    k_rot = (k[..., ::2] * cos) + (rotate_half(k)[..., ::2] * sin)
    
    # Concatenate rotated even parts with original odd parts
    # This preserves the head_dim size
    q_out = torch.cat([q_rot, q[..., 1::2]], dim=-1)
    k_out = torch.cat([k_rot, k[..., 1::2]], dim=-1)
    
    return q_out, k_out


# ====================================================================
# RMSNorm (Root Mean Square Layer Normalization) - GPT-3 feature
# ====================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    
    def forward(self, x):
        # Compute RMS (Root Mean Square) along the last dimension
        norm = x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        x = x * torch.rsqrt(norm)
        return self.weight * x


# ====================================================================
# SwiGLU Feed-Forward Network - GPT-3 feature
# ====================================================================
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
    
    def forward(self, x):
        # SwiGLU: SiLU(w1(x)) * w2(x) then project with w3
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


# ====================================================================
# Multi-Head Self-Attention with RoPE - GPT-3 feature
# ====================================================================
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, x, mask=None, position_ids=None):
        batch_size, seq_len, _ = x.shape
        
        # 1. Q, K, V の射影
        q = self.q_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 2. RoPE を適用
        q, k = apply_rope(q, k, seq_len, x.device)
        
        # 3. Scaled Dot-Product Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # 塗りつぶしマスク ( causal mask )
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = F.softmax(scores, dim=-1)
        
        # SDPA出力
        y = torch.matmul(attention_weights, v)
        
        # 4. ゲートの適用 (G1ポジション - Gating)
        # これはGPT-3独自の機能ではなく、実装のオプションとして含めています
        # 通常のGPT-3ではゲートは使用しませんが、互換性のために実装
        
        # 5. 出力の統合
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.out_linear(y)
        return output


# ====================================================================
# Decoder Block - GPT-3 architecture
# ====================================================================
class DecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_hidden_dim, dropout=0.1):
        super().__init__()
        
        # Layer Normalization (GPT-3 uses RMSNorm)
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        
        # Multi-Head Attention with RoPE
        self.attention = SelfAttention(embed_dim, num_heads)
        
        # SwiGLU Feed-Forward Network (GPT-3特有)
        self.ffn = SwiGLU(embed_dim, ffn_hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None, position_ids=None):
        # Pre-LN (Pre-normalization): LN before attention/FFN (standard in GPT-3)
        
        # 1. Attention with residual connection
        attend_out = self.attention(self.norm1(x), mask=mask, position_ids=position_ids)
        x = x + self.dropout(attend_out)
        
        # 2. FFN with residual connection
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout(ffn_out)
        
        return x


# ====================================================================
# GPT-3 Model
# ====================================================================
class GPT3(nn.Module):
    def __init__(self, vocab_size, seq_len, embed_dim, num_heads, num_layers, 
                 ffn_hidden_dim, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # トークン埋め込み層
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 位置埋め込みはRoPEを使用するため、位置IDだけを保持
        # 学習可能な位置埋め込みは不要 (RoPEでは位置を正弦余弦で表現)
        self.position_embedding = None  # RoPE uses absolute position IDs at inference
        
        # Transformer Decoderブロックのスタック
        self.decoder_layers = nn.ModuleList([
            DecoderBlock(embed_dim, num_heads, ffn_hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # 最終のLayer Normalization (出力前)
        self.final_norm = RMSNorm(embed_dim)
        
        # 出力層 (語彙サイズへの線形変換)
        self.lm_head = nn.Linear(embed_dim, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_ids, position_ids=None):
        """
        Args:
            input_ids: (batch_size, seq_len) - token IDs
            position_ids: (batch_size, seq_len) - position indices (optional, 
                         if None, will be generated from input_ids)
        
        Returns:
            logits: (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape
        
        # トークン埋め込み
        token_embeds = self.token_embedding(input_ids)
        
        # 位置IDの生成 (存在しない場合)
        if position_ids is None:
            position_ids = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        # 位置埋め込み (RoPE用の位置インデックスとして使用)
        # RoPE自体が位置情報をエンコードするため、別の埋め込みは不要
        # ただし、トークン埋め込みと組み合わせるためのスケーリングを適用
        position_embeds = position_ids.float()  # 位置情報はRoPEで直接扱う
        
        # 埋め込みの結合 (GPT-3の論文ではトークンエンベ딩と位置エンコーディングを足す)
        # ただしRoPEの場合は位置情報を別途足さず、attentionに渡す位置IDだけで済ませる
        x = token_embeds
        
        # Causal mask の作成 (未来のトークンを参照しないようにする)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=input_ids.device)).bool()
        
        # Decoderブロックを順に適用
        for layer in self.decoder_layers:
            x = layer(x, mask=causal_mask, position_ids=position_ids)
        
        # 最終Layer Normalization
        x = self.final_norm(x)
        
        # 言語モデルヘッド (logits)
        logits = self.lm_head(x)  # (batch_size, seq_len, vocab_size)
        
        return logits
    
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None):
        """
        テキスト生成 (自回帰的)
        """
        self.eval()
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # 入力シーケンスをトリミング (seq_len制限)
                if generated.size(1) > self.seq_len:
                    generated = generated[:, -self.seq_len:]
                
                # モデルの順伝播
                logits = self.forward(generated)
                
                # 最後のトークンのlogitsを取得
                next_token_logits = logits[:, -1, :] / temperature
                
                # Top-k フィルタリング (オプション)
                if top_k is not None:
                    # 上位トークンだけを残し、それ以外は非常に小さな値にする
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # ソフトマックスとサンプリング
                probs = F.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)
                
                # 生成されたトークンを連結
                generated = torch.cat([generated, next_token_id], dim=-1)
        
        return generated[:, input_ids.size(1):]  # 新しく生成されたトークンのみ返す


# ====================================================================
# ハイパーパラメータ設定 (GPT-3 1.3B規模の小規模バージョン)
# ====================================================================
VOCAB_SIZE = 50499  # GPT-3の実vocab size（BPEトークナイザー使用）
SEQ_LEN = 2048      # シーケンス長 (GPT-3の標準)
EMBED_DIM = 2048    # 埋め込み次元 (d_model) - 1.3Bモデル
NUM_HEADS = 32      # Attention Headの数 (2048/64=32)
NUM_LAYERS = 48     # Transformer Decoderブロックの層数 - 1.3Bモデル
FFN_HIDDEN_DIM = 8192  # FFNの隠れ層の次元 (4 * d_model の4倍がGPT-3の規則)
DROPOUT = 0.1

# MoEはGPT-3にも導入されましたが、基本実装はMLPとし約

BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS = 10


# ====================================================================
# データセットの模擬 (次単語予測タスク)
# ====================================================================
class MockTokenizer:
    def __init__(self, vocab_size):
        self.vocab = {i: f"token_{i}" for i in range(vocab_size)}
        self.vocab[0] = "<PAD>"
        self.id_to_word = self.vocab
    
    def decode(self, token_ids):
        return " ".join([self.id_to_word.get(i, f"<UNK_{i}>") for i in token_ids if i != 0 and i != -100])


class MockDataset(torch.utils.data.Dataset):
    def __init__(self, num_samples, seq_len, vocab_size, tokenizer):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.tokenizer = tokenizer
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # ダミーの入力シーケンスを生成
        # BOS開始のシーケンス (BOSトークンは含めず、input_idsとして扱う)
        input_ids = torch.randint(low=1, high=self.vocab_size, size=(self.seq_len,))
        
        # ラベルは入力そのもの (次単語予測のため、shiftして比較)
        labels = input_ids.clone()
        
        return {"input_ids": input_ids, "labels": labels}


# ====================================================================
# モデルの初期化と訓練ループ
# ====================================================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # トークナイザとデータセットの準備
    tokenizer = MockTokenizer(VOCAB_SIZE)
    train_dataset = MockDataset(num_samples=1000, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE, tokenizer=tokenizer)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # GPT-3モデルの初期化
    gpt_model = GPT3(
        vocab_size=VOCAB_SIZE,
        seq_len=SEQ_LEN,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ffn_hidden_dim=FFN_HIDDEN_DIM,
        dropout=DROPOUT
    ).to(device)
    
    # オプティマイザと損失関数
    optimizer = torch.optim.AdamW(gpt_model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    
    print(f"\nModel initialized with {sum(p.numel() for p in gpt_model.parameters()):,} parameters.")
    print(f"Architecture: GPT-3 style (RoPE + SwiGLU + RMSNorm)")
    print(f"Using MoE: No (standard MLP FFN)")
    print(f"Starting training for {EPOCHS} epochs...")
    
    for epoch in range(EPOCHS):
        gpt_model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            # 前方伝播
            logits = gpt_model(input_ids)
            
            # 損失計算:
            # logits: (batch_size, seq_len, vocab_size) -> (batch_size * seq_len, vocab_size)
            # labels: (batch_size, seq_len) -> (batch_size * seq_len)
            # Causal LMなので、1トークン予測ずらして計算
            loss = criterion(logits[:, :-1, :].reshape(-1, VOCAB_SIZE), labels[:, 1:].reshape(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")
    
    print("\nTraining Finished!")
    
    # ====================================================================
    # テキスト生成の例 (非常に単純な例)
    # ====================================================================
    gpt_model.eval()
    print("\n--- Text Generation Example ---")
    
    # シードテキスト (BOSトークンで開始)
    seed_text_ids = torch.randint(low=1, high=VOCAB_SIZE, size=(1, 10))  # 例: 10トークンのシード
    generated_tokens = gpt_model.generate(seed_text_ids, max_new_tokens=20, temperature=0.8, top_k=50)
    
    decoded_generated_text = tokenizer.decode(generated_tokens.tolist())
    print(f"Seed: {tokenizer.decode(seed_text_ids.squeeze().tolist())}")
    print(f"Generated: {decoded_generated_text}")


if __name__ == "__main__":
    train()