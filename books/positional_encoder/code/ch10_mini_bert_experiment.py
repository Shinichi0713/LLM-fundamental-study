"""第10章 mini BERTで位置エンコーダを検証する

タスク: 系列の先頭トークンを当てる（first-token retrieval）
- 双方向Attention + 平均プーリング
- 位置エンコーダなしでは、並べ替えに対して不変なので先頭を特定できない
- 位置エンコーダありなら、先頭を特定できる

実行方法:
    python code/ch10_mini_bert_experiment.py
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def build_rope_cache(seq_len, dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    pos = torch.arange(seq_len).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    cos = cos.to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin.to(q.dtype).unsqueeze(0).unsqueeze(0)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def sinusoidal_pe(max_len, d_model, base=10000.0):
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    i = torch.arange(0, d_model, 2, dtype=torch.float)
    div = torch.exp(-math.log(base) * i / d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_len, use_rope=False):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        if use_rope:
            cos, sin = build_rope_cache(max_len, self.head_dim)
            self.register_buffer("cos_cached", cos, persistent=False)
            self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = apply_rope(q, k, self.cos_cached[:T], self.sin_cached[:T])

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out)


class TinyEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=64,
        num_heads=4,
        max_len=8,
        pos_mode="none",
        num_layers=1,
    ):
        super().__init__()
        assert pos_mode in {"none", "sinusoidal", "learned", "rope"}
        self.pos_mode = pos_mode
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)

        if pos_mode == "sinusoidal":
            self.register_buffer(
                "pe", sinusoidal_pe(max_len, d_model), persistent=False
            )
        elif pos_mode == "learned":
            self.pos_emb = nn.Embedding(max_len, d_model)

        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model),
                        "attn": MultiHeadSelfAttention(
                            d_model,
                            num_heads,
                            max_len,
                            use_rope=(pos_mode == "rope"),
                        ),
                        "ln2": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, 4 * d_model),
                            nn.GELU(),
                            nn.Linear(4 * d_model, d_model),
                        ),
                    }
                )
                for _ in range(num_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx)

        if self.pos_mode == "sinusoidal":
            x = x + self.pe[:T]
        elif self.pos_mode == "learned":
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)

        for block in self.blocks:
            x = x + block["attn"](block["ln1"](x))
            x = x + block["ffn"](block["ln2"](x))

        x = self.ln_f(x)
        pooled = x.mean(dim=1)
        return self.head(pooled)


def make_data(vocab_size, seq_len, num_samples, seed):
    g = torch.Generator().manual_seed(seed)
    # 各系列内でトークンが重複しないようにサンプリングする
    # （頻度による近道を防ぎ、純粋に位置の情報だけを比較する）
    rows = [
        torch.randperm(vocab_size, generator=g)[:seq_len]
        for _ in range(num_samples)
    ]
    x = torch.stack(rows)
    y = x[:, 0]  # 先頭トークン
    return x, y


def train_and_eval(mode, train_x, train_y, eval_x, eval_y, steps=400, batch_size=64):
    torch.manual_seed(0)
    model = TinyEncoder(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        max_len=SEQ_LEN,
        pos_mode=mode,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for step in range(steps):
        idx = torch.randint(0, train_x.size(0), (batch_size,))
        logits = model(train_x[idx])
        loss = F.cross_entropy(logits, train_y[idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(eval_x)
        acc = (logits.argmax(dim=-1) == eval_y).float().mean().item()
    return loss.item(), acc


VOCAB_SIZE = 16
SEQ_LEN = 8
D_MODEL = 64
NUM_HEADS = 4
TRAIN_SIZE = 4096
EVAL_SIZE = 1024

if __name__ == "__main__":
    train_x, train_y = make_data(VOCAB_SIZE, SEQ_LEN, TRAIN_SIZE, seed=1)
    eval_x, eval_y = make_data(VOCAB_SIZE, SEQ_LEN, EVAL_SIZE, seed=2)

    section("実験設定")
    print("語彙数:", VOCAB_SIZE)
    print("系列長:", SEQ_LEN)
    print("d_model:", D_MODEL)
    print("ヘッド数:", NUM_HEADS)
    print("学習サンプル数:", TRAIN_SIZE)
    print("評価サンプル数:", EVAL_SIZE)
    print("タスク: 先頭トークンを当てる")
    print("ランダム予測の精度（全体）:", 1 / VOCAB_SIZE)
    print("位置なしモデルの上限（集合から1つ）:", 1 / SEQ_LEN)

    section("各位置エンコーディングの結果")
    results = {}
    for mode in ["none", "sinusoidal", "learned", "rope"]:
        loss, acc = train_and_eval(mode, train_x, train_y, eval_x, eval_y)
        results[mode] = acc
        print(f"{mode:10s}: loss={loss:.4f}, accuracy={acc:.4f}")

    section("まとめ")
    for mode, acc in results.items():
        print(f"{mode:10s}: {acc * 100:.2f}%")
