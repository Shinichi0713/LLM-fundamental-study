"""第4章: Patch Embedding

画像をパッチに分割して、Transformerが扱えるトークン列に変換する。
"""

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """画像をパッチ埋め込みに変換するモジュール。

    Args:
        img_size: 入力画像サイズ（正方形を想定）
        patch_size: パッチサイズ
        in_channels: 入力チャネル数（RGBなら3）
        embed_dim: 埋め込み次元 D
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        # TODO: img_size が patch_size で割り切れることを確認する
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        # Conv2dで「パッチ分割 + 線形射影」を同時に行う
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            x: (B, C, H, W)
        Returns:
            tokens: (B, N, D)
        """
        # TODO: shapeを追いやすいように途中のshapeをprintして確認してもよい
        x = self.proj(x)  # (B, D, H/P, W/P)
        x = x.flatten(2)  # (B, D, N)
        x = x.transpose(1, 2)  # (B, N, D)
        return x


def main() -> None:
    batch_size = 1
    img = torch.randn(batch_size, 3, 224, 224)

    patch_embed = PatchEmbedding(img_size=224, patch_size=16, in_channels=3, embed_dim=768)
    tokens = patch_embed(img)

    print("input:", img.shape)
    print("num_patches:", patch_embed.num_patches)
    print("output:", tokens.shape)  # 期待: (1, 196, 768)


if __name__ == "__main__":
    main()
