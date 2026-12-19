"""
train_rt1.py
RT-1 の学習スクリプト (PyTorch)

模倣学習 (Behavioral Cloning) による訓練:
  - 画像履歴 + 自然言語命令 → アクショントークン予測
  - 損失関数: クロスエントロピー (離散アクション)

実行例:
  python train_rt1.py --data_dir ./robot_data --epochs 50 --batch_size 8 --lr 3e-4
"""

import os
import argparse
import json
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from rt1_model import RT1Model, ActionTokenizer, SimpleLanguageEncoder, count_parameters


# ============================================================
#  1. ダミーデータセット (実データに置き換えてください)
# ============================================================
class RobotDataset(Dataset):
    """ロボット模倣学習データセット

    各サンプルは以下を含む:
      - images: (T, C, H, W)  画像履歴 (T=7)
      - lang_tokens: (L,)      言語命令のトークンID列
      - action_tokens: (A,)    離散化されたアクショントークン (A=11)
    """
    def __init__(self, data_dir: str, num_samples: int = 1000,
                 num_images: int = 7, image_size: int = 224,
                 num_lang_tokens: int = 32, num_action_tokens: int = 11,
                 action_bins: int = 256):
        self.data_dir = data_dir
        self.num_images = num_images
        self.image_size = image_size
        self.num_lang_tokens = num_lang_tokens
        self.num_action_tokens = num_action_tokens
        self.action_bins = action_bins
        self.num_samples = num_samples

        # 実データがあればここで読み込む
        # ダミー生成のためのパラメータ
        self.vocab_size = 10000

        os.makedirs(data_dir, exist_ok=True)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # --- ダミーデータ生成 (実データに置き換えてください) ---
        # 画像: 正規化済みテンソル (T, C, H, W)
        images = torch.randn(self.num_images, 3, self.image_size, self.image_size)

        # 言語トークン: ランダム単語ID列
        lang_len = np.random.randint(5, self.num_lang_tokens)
        lang_tokens = torch.zeros(self.num_lang_tokens, dtype=torch.long)
        lang_tokens[:lang_len] = torch.randint(1, self.vocab_size, (lang_len,))

        # アクショントークン: ランダム離散値
        action_tokens = torch.randint(0, self.action_bins,
                                      (self.num_action_tokens,), dtype=torch.long)

        return {
            'images': images,
            'lang_tokens': lang_tokens,
            'lang_len': torch.tensor(lang_len, dtype=torch.long),
            'action_tokens': action_tokens,
        }


# ============================================================
#  2. 学習ループ
# ============================================================
def train_epoch(model, lang_encoder, dataloader, optimizer, criterion,
                  device, epoch, writer=None):
    model.train()
    lang_encoder.train()

    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        images = batch['images'].to(device)           # (B, T, C, H, W)
        lang_tokens = batch['lang_tokens'].to(device)  # (B, L)
        lang_len = batch['lang_len'].to(device)        # (B,)
        action_tokens = batch['action_tokens'].to(device)  # (B, A)

        B = images.size(0)

        # 言語埋め込み
        lang_embed = lang_encoder(lang_tokens, lang_len)  # (B, 512)

        # 順伝播
        logits = model(images, lang_embed, action_tokens)  # (B, A, bins)

        # 損失計算
        loss = criterion(logits.view(-1, logits.size(-1)),
                         action_tokens.view(-1))

        # バックプロパゲーション
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 統計
        total_loss += loss.item() * B
        pred = torch.argmax(logits, dim=-1)
        correct_tokens += (pred == action_tokens).sum().item()
        total_tokens += action_tokens.numel()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{correct_tokens / total_tokens:.4f}'
        })

    avg_loss = total_loss / len(dataloader.dataset)
    avg_acc = correct_tokens / total_tokens

    if writer is not None:
        writer.add_scalar('train/loss', avg_loss, epoch)
        writer.add_scalar('train/acc', avg_acc, epoch)

    return avg_loss, avg_acc


def validate(model, lang_encoder, dataloader, criterion, device, epoch, writer=None):
    model.eval()
    lang_encoder.eval()

    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Valid {epoch}"):
            images = batch['images'].to(device)
            lang_tokens = batch['lang_tokens'].to(device)
            lang_len = batch['lang_len'].to(device)
            action_tokens = batch['action_tokens'].to(device)

            B = images.size(0)
            lang_embed = lang_encoder(lang_tokens, lang_len)
            logits = model(images, lang_embed, action_tokens)

            loss = criterion(logits.view(-1, logits.size(-1)),
                             action_tokens.view(-1))

            total_loss += loss.item() * B
            pred = torch.argmax(logits, dim=-1)
            correct_tokens += (pred == action_tokens).sum().item()
            total_tokens += action_tokens.numel()

    avg_loss = total_loss / len(dataloader.dataset)
    avg_acc = correct_tokens / total_tokens

    if writer is not None:
        writer.add_scalar('val/loss', avg_loss, epoch)
        writer.add_scalar('val/acc', avg_acc, epoch)

    return avg_loss, avg_acc


# ============================================================
#  3. メイン
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Train RT-1')
    parser.add_argument('--data_dir', type=str, default='./robot_data',
                        help='データディレクトリ')
    parser.add_argument('--output_dir', type=str, default='./checkpoints',
                        help='チェックポイント保存先')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda',
                        help='cuda or cpu')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # --- データセット ---
    train_dataset = RobotDataset(args.data_dir, num_samples=5000)
    val_dataset = RobotDataset(args.data_dir, num_samples=500)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)

    # --- モデル ---
    model = RT1Model(
        lang_dim=512,
        image_dim=512,
        num_images=7,
        tokens_per_image=8,
        num_action_tokens=11,
        action_bins=256,
        d_model=512,
        nhead=8,
        num_decoder_layers=6,
    ).to(device)

    lang_encoder = SimpleLanguageEncoder(
        vocab_size=10000,
        embed_dim=512,
        hidden_dim=512,
        output_dim=512,
    ).to(device)

    print(f"RT-1 parameters: {count_parameters(model):,}")
    print(f"Language encoder parameters: {count_parameters(lang_encoder):,}")

    # --- 最適化 ---
    params = list(model.parameters()) + list(lang_encoder.parameters())
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, 'logs'))

    # --- 学習ループ ---
    best_val_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(
            model, lang_encoder, train_loader, optimizer, criterion,
            device, epoch, writer
        )
        val_loss, val_acc = validate(
            model, lang_encoder, val_loader, criterion, device, epoch, writer
        )

        scheduler.step()

        print(f"Epoch {epoch}: "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # チェックポイント保存
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'lang_encoder': lang_encoder.state_dict(),
                'optimizer': optimizer.state_dict(),
            }
            torch.save(checkpoint,
                       os.path.join(args.output_dir, 'rt1_best.pt'))
            print(f"  -> Saved best checkpoint (val_loss={val_loss:.4f})")

    writer.close()
    print("Training completed.")


if __name__ == '__main__':
    main()
