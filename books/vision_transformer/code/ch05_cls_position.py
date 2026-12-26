"""第5章: [CLS]トークンと位置埋め込み

パッチトークン列にCLSトークンを追加し、位置情報を与える。
"""

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """第4章の最小実装（本章の動作確認用）。"""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class ViTInputEmbedding(nn.Module):
    """Patch Embedding + CLSトークン + 位置埋め込み。"""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 学習可能なCLSトークン（1, 1, D）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 学習可能な位置埋め込み（1, N+1, D）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # TODO: 初期化方法（trunc_normal_など）を追加してもよい

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        x = self.patch_embed(x)  # (B, N, D)

        cls_tokens = self.cls_token.expand(b, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, N+1, D)
        x = x + self.pos_embed  # 位置情報を加算
        return x


def main() -> None:
    img = torch.randn(1, 3, 224, 224)
    module = ViTInputEmbedding(img_size=224, patch_size=16, embed_dim=768)
    out = module(img)

    print("input:", img.shape)
    print("output:", out.shape)  # 期待: (1, 197, 768)


if __name__ == "__main__":
    main()
