"""第12章: 学習ループの仕組み（解説用・実行不要）

ViTの学習がどのようなコード構造になるかを示すサンプル。
本書の方針として、実際の学習実行は必須ではありません。
"""

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from vit import VisionTransformer


def build_dummy_loader(batch_size: int = 8) -> DataLoader:
    """説明用のダミーデータローダー。

    実際には MNIST/CIFAR-10 などのDatasetを使う。
    """
    images = torch.randn(32, 3, 32, 32)
    labels = torch.randint(0, 10, (32,))
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # 1) forward
        logits = model(images)
        loss = criterion(logits, labels)

        # 2) backward
        optimizer.zero_grad()
        loss.backward()

        # 3) update
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total


def main() -> None:
    print("このスクリプトは学習ループの構造を説明するためのサンプルです。")
    print("本書方針: 実際の学習実行は必須ではありません。")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 小さめのViT（説明用）
    model = VisionTransformer(
        img_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=128,
        depth=4,
        num_heads=4,
        mlp_ratio=4.0,
        dropout=0.1,
    ).to(device)

    loader = build_dummy_loader(batch_size=8)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    # 実行したい場合は以下のコメントを外す（CPUでも小規模なら動くが必須ではない）
    # for epoch in range(1, 3):
    #     loss = train_one_epoch(model, loader, criterion, optimizer, device)
    #     acc = evaluate(model, loader, device)
    #     print(f"epoch={epoch} loss={loss:.4f} acc={acc:.4f}")

    # 学習ループの形だけ確認
    print("model:", model.__class__.__name__)
    print("criterion:", criterion.__class__.__name__)
    print("optimizer:", optimizer.__class__.__name__)
    print("dataloader batches:", len(loader))


if __name__ == "__main__":
    main()
