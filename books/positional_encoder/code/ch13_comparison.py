"""第13章 手法の比較と選び方

実行方法:
    python code/ch13_comparison.py
"""


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def human_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PiB"


def learned_pe_params(max_len: int, d_model: int) -> int:
    return max_len * d_model


def kv_cache_bytes(
    layers: int, d_model: int, seq_len: int, batch: int = 1, bytes_per: int = 2
) -> int:
    return 2 * layers * d_model * seq_len * batch * bytes_per


def attn_matrix_bytes(
    heads: int, seq_len: int, batch: int = 1, bytes_per: int = 2
) -> int:
    return heads * seq_len * seq_len * batch * bytes_per


def rope_cache_bytes(seq_len: int, head_dim: int, bytes_per: int = 4) -> int:
    return 2 * seq_len * head_dim * bytes_per


section("1. 学習型絶対位置のパラメータ数（d_model=4096）")
for max_len in [512, 2048, 4096, 131072]:
    n = learned_pe_params(max_len, 4096)
    print(f"max_len={max_len:6d}: {n:>12,} 個")

section("2. 位置方式ごとの学習パラメータ")
rows = [
    ("Sinusoidal", 0),
    ("学習型絶対位置（4096）", learned_pe_params(4096, 4096)),
    ("相対位置バイアス（32バケット×32ヘッド）", 32 * 32),
    ("ALiBi", 0),
    ("RoPE", 0),
    ("2D Sinusoidal", 0),
    ("2D RoPE", 0),
]
for name, n in rows:
    print(f"{name:40s}: {n:>12,} 個")

section("3. 長文脈のメモリ（32層, d_model=4096, 32ヘッド, fp16, batch=1）")
layers, d_model, heads, head_dim = 32, 4096, 32, 128
print(f"{'seq_len':>8} | {'KV cache':>10} | {'scores':>10} | {'RoPE':>10}")
for seq_len in [4096, 16384, 131072]:
    kv = kv_cache_bytes(layers, d_model, seq_len)
    scores = attn_matrix_bytes(heads, seq_len)
    rope = rope_cache_bytes(seq_len, head_dim)
    print(
        f"{seq_len:>8} | {human_bytes(kv):>10} | "
        f"{human_bytes(scores):>10} | {human_bytes(rope):>10}"
    )

section("4. 系列長を4倍にしたときの増加率")
base = 4096
for seq_len in [16384, 131072]:
    print(f"seq_len {base} -> {seq_len}")
    print("  KV cache  :", seq_len // base, "倍")
    print("  scores    :", (seq_len // base) ** 2, "倍")
    print("  RoPE cache:", seq_len // base, "倍")

section("5. 学習型位置を長文脈化するコスト（fp16 / fp32）")
for max_len in [4096, 16384, 131072]:
    n = learned_pe_params(max_len, 4096)
    print(
        f"max_len={max_len:6d}: "
        f"{human_bytes(n * 2):>10} (fp16), "
        f"{human_bytes(n * 4):>10} (fp32)"
    )

section("6. 選定の目安")
guidance = {
    "短文脈の分類（BERT型）": "学習型絶対位置",
    "長文脈のテキスト生成": "RoPE + PI / NTK-aware / YaRN",
    "軽量に長文脈外挿したい": "ALiBi",
    "画像・動画": "2D Sinusoidal / 2D RoPE",
    "研究の基準実装": "Sinusoidal",
    "位置パラメータをなくしたい": "NoPE（因果マスク付き）/ ALiBi",
}
for task, method in guidance.items():
    print(f"{task:28s} -> {method}")
