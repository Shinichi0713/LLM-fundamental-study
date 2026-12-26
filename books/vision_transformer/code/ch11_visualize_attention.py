"""第11章: Attentionの可視化（最小例）

学習済みViTのAttentionを取り出して、画像上に重ねて確認するための雛形。
モデル/実装によってAttentionの取り出し方は異なる点に注意。

注意:
- 実行には画像ファイルと学習済みモデルの重みが必要です。
- 環境によっては重みダウンロードが発生します。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.models import ViT_B_16_Weights, vit_b_16


def get_attention_maps(model: torch.nn.Module, x: torch.Tensor):
    """Attention重みを取得するための簡易フック。

    torchvisionのViT実装はバージョン差があるため、
    実際にはモデル構造に合わせて調整が必要。
    """
    attn_weights = []

    def hook(_module, _input, output):
        # outputの形式は実装により異なる場合がある
        # ここでは (attn_output, attn_weights) を想定
        if isinstance(output, tuple) and len(output) >= 2:
            attn_weights.append(output[1].detach().cpu())

    handles = []
    for block in model.encoder.layers:
        # need_weights=True でattention重みが返る設定が必要な場合がある
        handles.append(block.self_attention.register_forward_hook(hook))

    with torch.no_grad():
        _ = model(x)

    for h in handles:
        h.remove()

    return attn_weights


def main() -> None:
    image_path = "sample.jpg"
    if not Path(image_path).exists():
        print(f"[INFO] 画像ファイルが見つかりません: {image_path}")
        print("Attention可視化の流れを確認するための雛形です。")
        print("1) 画像をモデル入力に変換 2) attention重み取得 3) パッチ格子へ整形 4) 画像に重ねて表示")
        return

    weights = ViT_B_16_Weights.DEFAULT
    preprocess = weights.transforms()
    model = vit_b_16(weights=weights)
    model.eval()

    # torchvisionの実装でattention重みを返すように設定（バージョンにより調整）
    for block in model.encoder.layers:
        block.self_attention.need_weights = True

    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0)

    attn_maps = get_attention_maps(model, x)
    if not attn_maps:
        print("[INFO] Attention重みを取得できませんでした。torchvisionのバージョンに合わせてフック部分を調整してください。")
        return

    # 最終ブロックのCLS -> パッチattentionを可視化（例）
    attn = attn_maps[-1][0]          # (heads, N, N) を想定
    cls_attn = attn.mean(dim=0)[0, 1:]  # (N_patches,)

    grid_size = int(cls_attn.numel() ** 0.5)
    cls_attn = cls_attn.reshape(grid_size, grid_size)
    cls_attn = cls_attn / cls_attn.max()

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.title("Input")
    plt.imshow(img)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("CLS Attention (last block)")
    plt.imshow(img)
    plt.imshow(cls_attn.numpy(), cmap="jet", alpha=0.5, extent=(0, img.size[0], img.size[1], 0))
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
