"""第12章 RoPE以後の位置表現

実行方法:
    python code/ch12_beyond_rope.py
"""

import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def contextual_positions(gate: torch.Tensor) -> torch.Tensor:
    """gate: (T,) の0/1。1のトークンだけを位置として数える。"""
    T = len(gate)
    positions = torch.zeros(T, T)
    for i in range(T):
        for j in range(i + 1):
            positions[i, j] = gate[j + 1 : i + 1].sum()
    return positions


def causal_uniform_weights(T: int) -> torch.Tensor:
    mask = torch.tril(torch.ones(T, T))
    return mask / mask.sum(dim=-1, keepdim=True)


def ssm(u, a: float = 0.8):
    x = 0.0
    out = []
    for v in u:
        x = a * x + v
        out.append(x)
    return out


section("1. CoPE的な内容依存の位置")
# トークン: Alice went home . Bob went out . Carol stayed .
#          0     1    2    3 4    5    6   7 8     9
gate = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
pos = contextual_positions(gate)
print("ゲート:", gate.tolist())
print("Carol（位置9）から見た各トークンの位置:")
print(pos[9].tolist())

section("2. 通常の相対位置との比較")
T = len(gate)
standard = torch.arange(T).unsqueeze(1) - torch.arange(T).unsqueeze(0)
standard = standard.clamp(min=0).float()
print("通常の相対位置（位置9の行）:")
print(standard[9].tolist())
print("CoPEの位置（位置9の行）:")
print(pos[9].tolist())
print("CoPEでは文の境界を越えるごとにだけ位置が増える")

section("3. 位置バイアスとしての利用")
alpha = 1.0
scores = torch.zeros(T, T) - alpha * pos
weights = torch.softmax(scores[9], dim=-1)
print("位置9のAttention重み:")
print([round(v, 4) for v in weights.tolist()])

section("4. 因果マスクが作る暗黙の位置情報")
w = causal_uniform_weights(8)
print("位置0の重み:", w[0].tolist())
print("位置7の重み:", w[7].tolist())
print("見えるトークン数:", torch.tril(torch.ones(8, 8)).sum(dim=-1).tolist())

section("5. SSMの再帰が順序を扱うこと")
print("1を先頭に入れる:", ssm([1.0, 0.0, 0.0]))
print("1を末尾に入れる:", ssm([0.0, 0.0, 1.0]))
print("減衰を強くする（a=0.5）:")
print("  先頭:", ssm([1.0, 0.0, 0.0], a=0.5))
print("  末尾:", ssm([0.0, 0.0, 1.0], a=0.5))

section("6. ゲートを段落単位にすると")
# 段落末（トークン7）だけを数える
gate_paragraph = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
pos_paragraph = contextual_positions(gate_paragraph)
print("段落ゲートの位置9の行:", pos_paragraph[9].tolist())
print("数える単位を変えると、同じ系列でも位置の見え方が変わる")
