"""第2章 Attentionはなぜ「順番」を知らないのか

実行方法:
    python code/ch02_attention_permutation.py
"""

import torch

torch.manual_seed(0)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def softmax(x: torch.Tensor) -> torch.Tensor:
    # 数値安定化のため、各行の最大値を引く
    x = x - x.max(dim=-1, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=-1, keepdim=True)


def attention(x: torch.Tensor, causal: bool = False):
    # x: (seq_len, d_model)
    # 簡単のため Q = K = V = x とする
    d = x.size(-1)
    scores = x @ x.T / d**0.5

    if causal:
        # 未来のトークンを見ないようにマスクする
        mask = torch.triu(torch.ones(x.size(0), x.size(0)), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))

    weights = softmax(scores)
    out = weights @ x
    return out, weights


# 1. Attentionの重みを確認する
section("1. Attentionの重み")
x = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],  # トークン0
        [0.0, 1.0, 0.0, 0.0],  # トークン1
        [0.0, 0.0, 1.0, 0.0],  # トークン2
    ]
)
out, weights = attention(x)
print("重み（各行の合計が1）:")
print(weights)
print("行ごとの合計:", weights.sum(dim=-1))
print("出力:")
print(out)

# 2. 順列同変性
section("2. 順列同変性")
x = torch.randn(4, 8)
out, _ = attention(x)

perm = torch.tensor([2, 0, 3, 1])
out_perm, _ = attention(x[perm])

print("入力の並べ替え:", perm.tolist())
print("一致する？:", torch.allclose(out_perm, out[perm], atol=1e-5))

# 3. 位置がないと語順を区別できない
section("3. 語順の区別")
dog = torch.tensor([1.0, 0.0, 0.0, 0.0])
bit = torch.tensor([0.0, 1.0, 0.0, 0.0])
man = torch.tensor([0.0, 0.0, 1.0, 0.0])

s1 = torch.stack([dog, bit, man])  # 犬が人を噛んだ
s2 = torch.stack([man, bit, dog])  # 人が犬を噛んだ

o1, _ = attention(s1)
o2, _ = attention(s2)

print("犬の出力が一致する？:", torch.allclose(o1[0], o2[2], atol=1e-6))
print("噛んだの出力が一致する？:", torch.allclose(o1[1], o2[1], atol=1e-6))
print("人の出力が一致する？:", torch.allclose(o1[2], o2[0], atol=1e-6))

# 4. 因果マスクは順序を教えない
section("4. 因果マスク")
s3 = torch.stack([bit, dog, man])  # 最初の2トークンだけ入れ替え

o1c, _ = attention(s1, causal=True)
o3c, _ = attention(s3, causal=True)

print("最後のトークンの出力が一致する？:", torch.allclose(o1c[2], o3c[2], atol=1e-6))

# 5. 因果マスクの重み（未来が見えていないことの確認）
section("5. 因果マスクの重み")
_, weights_causal = attention(s1, causal=True)
print(weights_causal)
print("上三角（未来）が0か:", torch.allclose(weights_causal.triu(diagonal=1), torch.zeros_like(weights_causal)))
