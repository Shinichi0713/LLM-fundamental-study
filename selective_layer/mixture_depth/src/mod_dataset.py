"""
mod_dataset.py
データセット定義（合成データ）
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticTokenDataset(Dataset):
    """
    合成データセット: 繰り返しパターン + ランダムノイズ。
    小型モデルの学習を安定化するための簡易データセット。
    """
    def __init__(self, vocab_size, block_size, num_samples=10000, seed=0):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.num_samples = num_samples
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # パターン長10の繰り返し + ランダムノイズ
        pattern_len = 10
        base = np.tile(
            np.arange(pattern_len),
            self.block_size // pattern_len + 2
        )[:self.block_size + 1]
        noise = self.rng.randint(
            0, max(1, self.vocab_size // 10),
            size=self.block_size + 1
        )
        data = ((base + noise) % self.vocab_size).astype(np.int64)
        x = torch.from_numpy(data[:-1])
        y = torch.from_numpy(data[1:])
        return x, y
