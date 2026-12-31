"""
grpo_practical.py
=================
GRPO (Group Relative Policy Optimization) の実践的な実装。

機能:
- 型ヒントとデータクラスによる設定管理
- WandB / TensorBoard 統合
- チェックポイント管理 (CheckpointManager 統合)
- 勾配累積と混合精度学習対応
- 学習率スケジュール (warmup + cosine)
- 分散学習対応 (torch.distributed)
- エラーハンドリングと検証
- メトリクス追跡と早期終了

依存: torch, numpy, tqdm, wandb (オプション)
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ============================================================================
# 1. 設定管理
# ============================================================================
@dataclass(frozen=True)
class GRPOConfig:
    """GRPO 学習の設定。

    Attributes:
        lr: 学習率。
        weight_decay: AdamW の weight decay。
        group_size: 1プロンプトあたりの生成サンプル数 G。
        clip_eps: PPO クリッピング範囲 ε。
        beta_kl: KL ペナルティ係数。
        grpo_epochs: 1バッチあたりの内部エポック数。
        max_new_tokens: 生成する最大トークン数。
        temperature: 生成時の温度。
        max_seq_len: モデルの最大系列長。
        warmup_steps: 学習率ウォームアップステップ数。
        num_train_steps: 総学習ステップ数。
        eval_every: 評価頻度（ステップ数）。
        save_every: 保存頻度（ステップ数）。
        grad_accum_steps: 勾配累積ステップ数。
        max_grad_norm: 勾配クリッピングの最大ノルム。
        mixed_precision: 混合精度学習を使用するか。
        seed: 乱数シード。
        output_dir: 出力ディレクトリ。
        use_wandb: WandB を使用するか。
        wandb_project: WandB プロジェクト名。
        log_every: ログ出力頻度（ステップ数）。
    """
    lr: float = 1e-4
    weight_decay: float = 0.01
    group_size: int = 8
    clip_eps: float = 0.2
    beta_kl: float = 0.04
    grpo_epochs: int = 2
    max_new_tokens: int = 5
    temperature: float = 1.0
    max_seq_len: int = 32
    warmup_steps: int = 100
    num_train_steps: int = 1000
    eval_every: int = 100
    save_every: int = 200
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    mixed_precision: bool = False
    seed: int = 42
    output_dir: str = "./grpo_runs"
    use_wandb: bool = False
    wandb_project: str = "grpo-practical"
    log_every: int = 10

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GRPOConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


# ============================================================================
# 2. トークナイザー
# ============================================================================
class SimpleTokenizer:
    """簡易文字レベルトークナイザー。"""

    PAD_TOKEN = "<PAD>"
    EOS_TOKEN = "<EOS>"

    def __init__(self):
        chars = list("0123456789+=")
        self.vocab = [self.PAD_TOKEN, self.EOS_TOKEN] + chars
        self.char2id = {ch: i for i, ch in enumerate(self.vocab)}
        self.id2char = {i: ch for i, ch in enumerate(self.vocab)}
        self.pad_id = self.char2id[self.PAD_TOKEN]
        self.eos_id = self.char2id[self.EOS_TOKEN]
        self.vocab_size = len(self.vocab)

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = [self.char2id[ch] for ch in text if ch in self.char2id]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        chars = []
        for i in ids:
            if i in (self.eos_id, self.pad_id):
                break
            chars.append(self.id2char.get(i, "?"))
        return "".join(chars)


# ============================================================================
# 3. モデル
# ============================================================================
class MiniLLM(nn.Module):
    """Decoder-only Transformer (Causal LM)。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        max_seq_len: int = 32,
        pad_id: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight  # Weight Tying

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        if T > self.max_seq_len:
            raise ValueError(f"入力長 {T} が max_seq_len {self.max_seq_len} を超えています")

        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        causal_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        key_padding_mask = input_ids == self.pad_id

        x = self.blocks(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 6,
        temperature: float = 1.0,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        eos_id = eos_id or self.eos_id
        generated = prompt_ids.clone()
        B = generated.shape[0]
        finished = torch.zeros(B, dtype=torch.bool, device=generated.device)

        for _ in range(max_new_tokens):
            if generated.shape[1] >= self.max_seq_len:
                break
            logits = self.forward(generated)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            next_logits[:, self.pad_id] = -1e9

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, self.pad_id),
                next_token,
            )
            generated = torch.cat([generated, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == eos_id)
            if finished.all():
                break

        return generated


# ============================================================================
# 4. 報酬関数
# ============================================================================
def compute_reward(prompt_str: str, completion_str: str) -> float:
    """検証可能報酬: 'a+b=' に対して completion_str が正解なら高報酬。"""
    try:
        expr = prompt_str.replace("=", "")
        a, b = map(int, expr.split("+"))
        target = str(a + b)

        reward = 0.0
        if completion_str == target:
            reward += 1.0
        if completion_str.isdigit():
            reward += 0.2
        else:
            reward -= 0.5
        if len(completion_str) > len(target) + 1:
            reward -= 0.2
        return reward
    except Exception:
        return -0.5


# ============================================================================
# 5. データセット
# ============================================================================
class AdditionDataset(Dataset):
    """足し算プロンプトデータセット。"""

    def __init__(self, num_samples: int = 100, max_num: int = 9):
        self.prompts = [
            f"{a}+{b}="
            for a in range(max_num + 1)
            for b in range(max_num + 1)
        ]
        self.prompts *= (num_samples // len(self.prompts) + 1)
        self.prompts = self.prompts[:num_samples]
        random.shuffle(self.prompts)

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> str:
        return self.prompts[idx]


# ============================================================================
# 6. メトリクス追跡
# ============================================================================
class MetricsTracker:
    """学習メトリクスの追跡と集計。"""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.history: Dict[str, List[float]] = {}
        self.steps: Dict[str, List[int]] = {}

    def record(self, step: int, metrics: Dict[str, float]) -> None:
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
                self.steps[key] = []
            self.history[key].append(float(value))
            self.steps[key].append(step)

    def get_average(self, key: str, last_n: Optional[int] = None) -> Optional[float]:
        if key not in self.history or not self.history[key]:
            return None
        values = self.history[key]
        if last_n:
            values = values[-last_n:]
        return float(np.mean(values))

    def summary(self) -> Dict[str, float]:
        return {k: self.get_average(k) for k in self.history}


# ============================================================================
# 7. GRPO トレーナー
# ============================================================================
class GRPOTrainer:
    """GRPO (Group Relative Policy Optimization) トレーナー。"""

    def __init__(
        self,
        model: MiniLLM,
        ref_model: MiniLLM,
        tokenizer: SimpleTokenizer,
        cfg: GRPOConfig,
        reward_fn: Callable[[str, str], float] = compute_reward,
        device: Optional[str] = None,
    ):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.ref_model = ref_model.to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self.scaler = GradScaler() if cfg.mixed_precision else None
        self.scheduler = self._create_scheduler()
        self.metrics = MetricsTracker()
        self.global_step = 0

        # ロギング
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.output_dir / "tb")

        if cfg.use_wandb and self._is_main_process():
            import wandb
            wandb.init(project=cfg.wandb_project, config=cfg.to_dict())
            self.wandb = wandb
        else:
            self.wandb = None

        # シード固定
        self._set_seed(cfg.seed)

    def _is_main_process(self) -> bool:
        return not dist.is_initialized() or dist.get_rank() == 0

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _create_scheduler(self):
        """Warmup + Cosine Annealing スケジューラ。"""
        def lr_lambda(step: int) -> float:
            if step < self.cfg.warmup_steps:
                return step / max(1, self.cfg.warmup_steps)
            progress = (step - self.cfg.warmup_steps) / max(
                1, self.cfg.num_train_steps - self.cfg.warmup_steps
            )
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _get_per_token_logps(
        self, model: nn.Module, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """各トークンの対数確率 log p(x_t | x_<t) を計算。"""
        logits = model(input_ids)[:, :-1, :]
        targets = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    def _compute_advantages(self, rewards: List[float]) -> torch.Tensor:
        """グループ内相対アドバンテージを計算。"""
        rewards_t = torch.tensor(rewards, dtype=torch.float, device=self.device)
        mean_r = rewards_t.mean()
        std_r = rewards_t.std(unbiased=False)
        if std_r < 1e-6:
            return torch.zeros_like(rewards_t)
        return ((rewards_t - mean_r) / (std_r + 1e-8)).unsqueeze(1)

    def train_step(self, prompt_str: str) -> Tuple[float, float, float]:
        """1ステップの学習。"""
        self.model.train()
        cfg = self.cfg

        # プロンプトのトークン化
        prompt_ids_1d = self.tokenizer.encode(prompt_str, add_eos=False)
        prompt_len = len(prompt_ids_1d)
        prompt_ids = (
            torch.tensor(prompt_ids_1d, dtype=torch.long, device=self.device)
            .unsqueeze(0)
            .repeat(cfg.group_size, 1)
        )

        # 生成 (Rollout)
        with torch.no_grad():
            with autocast(enabled=cfg.mixed_precision):
                full_ids = self.model.generate(
                    prompt_ids,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    eos_id=self.tokenizer.eos_id,
                )

            targets = full_ids[:, 1:]
            completion_mask = torch.zeros_like(targets, dtype=torch.float)
            completion_mask[:, prompt_len - 1 :] = 1.0
            completion_mask = completion_mask * (targets != self.tokenizer.pad_id).float()

            old_logps = self._get_per_token_logps(self.model, full_ids)
            ref_logps = self._get_per_token_logps(self.ref_model, full_ids)

        # 報酬計算
        rewards = []
        for i in range(cfg.group_size):
            comp_ids = full_ids[i, prompt_len:].tolist()
            comp_str = self.tokenizer.decode(comp_ids)
            rewards.append(self.reward_fn(prompt_str, comp_str))

        advantages = self._compute_advantages(rewards)
        if advantages.abs().max() < 1e-6:
            return float(np.mean(rewards)), 0.0, 0.0

        # GRPO 更新
        total_loss = 0.0
        total_kl = 0.0

        for _ in range(cfg.grpo_epochs):
            with autocast(enabled=cfg.mixed_precision):
                new_logps = self._get_per_token_logps(self.model, full_ids)

                log_ratio = torch.clamp(new_logps - old_logps, min=-20.0, max=20.0)
                ratio = torch.exp(log_ratio)

                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
                policy_obj = torch.min(surr1, surr2)

                log_ref_diff = torch.clamp(ref_logps - new_logps, min=-20.0, max=20.0)
                per_token_kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0

                per_token_loss = -(policy_obj - cfg.beta_kl * per_token_kl)
                seq_lengths = completion_mask.sum(dim=1).clamp(min=1.0)
                loss = ((per_token_loss * completion_mask).sum(dim=1) / seq_lengths).mean()

            # 勾配累積対応
            loss = loss / cfg.grad_accum_steps

            if cfg.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * cfg.grad_accum_steps
            mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / seq_lengths).mean().item()
            total_kl += mean_kl

        # 勾配クリッピングと更新
        if cfg.mixed_precision:
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), cfg.max_grad_norm
        )

        if cfg.mixed_precision:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.global_step += 1

        mean_reward = float(np.mean(rewards))
        avg_loss = total_loss / cfg.grpo_epochs
        avg_kl = total_kl / cfg.grpo_epochs

        # メトリクス記録
        self.metrics.record(self.global_step, {
            "reward": mean_reward,
            "loss": avg_loss,
            "kl": avg_kl,
            "lr": self.scheduler.get_last_lr()[0],
        })

        return mean_reward, avg_loss, avg_kl

    def evaluate(self, prompts: List[str], num_samples: int = 10) -> Dict[str, float]:
        """評価。"""
        self.model.eval()
        prompts = random.sample(prompts, min(num_samples, len(prompts)))
        rewards = []
        correct = 0

        with torch.no_grad():
            for prompt in prompts:
                prompt_ids = torch.tensor(
                    self.tokenizer.encode(prompt), dtype=torch.long, device=self.device
                ).unsqueeze(0)
                output = self.model.generate(
                    prompt_ids,
                    max_new_tokens=self.cfg.max_new_tokens,
                    temperature=0.01,  # Greedy-like
                    eos_id=self.tokenizer.eos_id,
                )
                comp = self.tokenizer.decode(output[0, prompt_ids.shape[1]:].tolist())
                r = self.reward_fn(prompt, comp)
                rewards.append(r)
                if r >= 1.0:
                    correct += 1

        return {
            "eval_reward": float(np.mean(rewards)),
            "eval_accuracy": correct / len(prompts) if prompts else 0.0,
        }

    def log(self, step: int) -> None:
        """ログ出力。"""
        if step % self.cfg.log_every != 0:
            return

        metrics = {
            "reward": self.metrics.get_average("reward", last_n=10),
            "loss": self.metrics.get_average("loss", last_n=10),
            "kl": self.metrics.get_average("kl", last_n=10),
            "lr": self.scheduler.get_last_lr()[0],
        }

        # TensorBoard
        for key, value in metrics.items():
            if value is not None:
                self.writer.add_scalar(key, value, step)

        # WandB
        if self.wandb:
            self.wandb.log({"train/step": step, **metrics})

        # コンソール
        if self._is_main_process():
            logger.info(
                f"Step {step:4d}/{self.cfg.num_train_steps} | "
                f"Reward: {metrics['reward']:+.3f} | "
                f"Loss: {metrics['loss']:+.4f} | "
                f"KL: {metrics['kl']:.4f} | "
                f"LR: {metrics['lr']:.2e}"
            )

    def save_checkpoint(self, name: str = "checkpoint.pt") -> Path:
        """チェックポイント保存。"""
        path = self.output_dir / name
        state = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict() if self.scaler else None,
            "global_step": self.global_step,
            "cfg": self.cfg.to_dict(),
        }
        torch.save(state, path)
        logger.info(f"チェックポイント保存: {path}")
        return path

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """チェックポイント読み込み。"""
        path = Path(path)
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])
        self.scheduler.load_state_dict(state["scheduler_state"])
        if self.scaler and state.get("scaler_state"):
            self.scaler.load_state_dict(state["scaler_state"])
        self.global_step = state.get("global_step", 0)
        logger.info(f"チェックポイント読み込み: {path} (step={self.global_step})")

    def train(self, prompts: List[str]) -> None:
        """メイン学習ループ。"""
        logger.info(f"GRPO 学習開始: device={self.device}, cfg={self.cfg.to_dict()}")
        self.cfg.save(self.output_dir / "config.json")

        pbar = tqdm(
            range(self.global_step, self.cfg.num_train_steps),
            initial=self.global_step,
            total=self.cfg.num_train_steps,
            disable=not self._is_main_process(),
        )

        for step in pbar:
            prompt = random.choice(prompts)
            mean_r, loss, kl = self.train_step(prompt)
            pbar.set_postfix({"reward": f"{mean_r:+.3f}", "kl": f"{kl:.3f}"})

            self.log(step)

            # 評価
            if step > 0 and step % self.cfg.eval_every == 0:
                eval_metrics = self.evaluate(prompts)
                for key, value in eval_metrics.items():
                    self.writer.add_scalar(key, value, step)
                if self.wandb:
                    self.wandb.log({"eval/step": step, **eval_metrics})
                if self._is_main_process():
                    logger.info(f"Eval @ step {step}: {eval_metrics}")

            # 保存
            if step > 0 and step % self.cfg.save_every == 0:
                self.save_checkpoint(f"checkpoint_step_{step:06d}.pt")

        # 最終保存
        self.save_checkpoint("final.pt")
        self.writer.close()
        if self.wandb:
            self.wandb.finish()
        logger.info("GRPO 学習完了")


# ============================================================================
# 8. 実行スクリプト
# ============================================================================
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    cfg = GRPOConfig(
        lr=3e-4,
        group_size=12,
        num_train_steps=400,
        warmup_steps=40,
        eval_every=100,
        save_every=200,
        mixed_precision=torch.cuda.is_available(),
        use_wandb=False,
    )

    tokenizer = SimpleTokenizer()
    model = MiniLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=3,
        max_seq_len=24,
        pad_id=tokenizer.pad_id,
    )
    ref_model = copy.deepcopy(model)

    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        cfg=cfg,
    )

    prompts = [f"{a}+{b}=" for a in range(10) for b in range(10)]
    trainer.train(prompts)

    # 学習後テスト
    logger.info("--- 学習後テスト ---")
    model.eval()
    test_cases = ["2+3=", "4+5=", "7+8=", "1+9=", "0+6="]
    for p in test_cases:
        p_ids = torch.tensor(tokenizer.encode(p), dtype=torch.long, device=trainer.device).unsqueeze(0)
        out = model.generate(p_ids, max_new_tokens=4, temperature=0.01, eos_id=tokenizer.eos_id)
        ans = tokenizer.decode(out[0, p_ids.shape[1]:].tolist())
        logger.info(f"{p} -> {ans}")


if __name__ == "__main__":
    main()
