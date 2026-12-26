"""第9章: 学習済みViTで推論する

torchvisionの学習済みViTを使って画像分類を行う。
※実際の学習は行わない。
"""

from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ViT_B_16_Weights, vit_b_16


def load_image(image_path: str) -> Image.Image:
    """画像をRGBで読み込む。"""
    return Image.open(image_path).convert("RGB")


def main() -> None:
    # TODO: 推論したい画像パスを指定する
    image_path = "sample.jpg"
    if not Path(image_path).exists():
        print(f"[INFO] 画像ファイルが見つかりません: {image_path}")
        print("sample.jpg を用意するか、image_path を変更して実行してください。")
        print("このスクリプトは学習済みViTでの推論手順を示すサンプルです。")
        return

    # 学習済み重みと前処理を取得
    weights = ViT_B_16_Weights.DEFAULT
    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    # モデルを準備（学習済み重みを使用）
    model = vit_b_16(weights=weights)
    model.eval()

    # 前処理
    img = load_image(image_path)
    x = preprocess(img).unsqueeze(0)  # (1, 3, 224, 224)

    # 推論
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=-1)

    top_probs, top_indices = probs.topk(5, dim=-1)

    print("input shape:", tuple(x.shape))
    print("logits shape:", tuple(logits.shape))
    print("top-5 predictions:")
    for prob, idx in zip(top_probs[0], top_indices[0]):
        label = categories[idx]
        print(f"  {label}: {prob.item():.4f}")


if __name__ == "__main__":
    main()
