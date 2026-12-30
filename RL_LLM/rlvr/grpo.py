import copy
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# 再現性のためのシード固定
torch.manual_seed(42)
random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================
# 1. トークナイザー（文字レベル・トイタスク用）
# ================================================================
class SimpleTokenizer:
    """
    '1+2=3' のような簡易タスク用の文字レベルトークナイザー。
    実運用では HuggingFace の AutoTokenizer 等に置き換えます。
    """

    def __init__(self):
        chars = list("0123456789+=")
        self.pad_token = "<PAD>"
        self.eos_token = "<EOS>"
        self.vocab = [self.pad_token, self.eos_token] + chars
        self.char2id = {ch: i for i, ch in enumerate(self.vocab)}
        self.id2char = {i: ch for i, ch in enumerate(self.vocab)}
        self.pad_id = self.char2id[self.pad_token]
        self.eos_id = self.char2id[self.eos_token]
        self.vocab_size = len(self.vocab)

    def encode(self, text, add_eos=False):
        ids = [self.char2id[ch] for ch in text if ch in self.char2id]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        chars = []
        for i in ids:
            if i == self.eos_id or i == self.pad_id:
                break
            chars.append(self.id2char[i])
        return "".join(chars)


# ================================================================
# 2. LLM モデル定義（Causal Transformer Decoder-Only）
# ================================================================
class MiniLLM(nn.Module):
    """
    RoPEを使わず学習可能な位置埋め込みを用いたシンプルな Decoder-only Transformer。
    Causal Mask（下三角マスク）により自己回帰生成を行う。
    """

    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=3,
        max_seq_len=32,
        pad_id=0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        # PPO/GRPOでは出力の分散を抑えるため dropout=0.0 を推奨
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight Tying（埋め込み層と出力層の重み共有）
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        # input_ids: (B, T)
        B, T = input_ids.shape
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device).unsqueeze(0)

        x = self.token_emb(input_ids) + self.pos_emb(pos)

        # Causal Mask: 未来のトークンを参照させない (True がマスク=遮断)
        causal_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        # Padding Mask
        key_padding_mask = input_ids == self.pad_id

        x = self.blocks(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=6, temperature=1.0, eos_id=1):
        """
        prompt_ids: (B, T_prompt) のバッチから G 個の補完を自己回帰で生成
        """
        self.eval()
        generated = prompt_ids.clone()
        B = generated.shape[0]
        finished = torch.zeros(B, dtype=torch.bool, device=generated.device)

        for _ in range(max_new_tokens):
            if generated.shape[1] >= self.max_seq_len:
                break
            logits = self.forward(generated)
            next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)
            # PADトークンを生成させない
            next_token_logits[:, self.pad_id] = -1e9

            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # 既にEOSを出した系列はPADで埋める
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


# ================================================================
# 3. 報酬関数（Verifiable Reward: 検証可能報酬）
# ================================================================
def compute_reward(prompt_str, completion_str):
    """
    'a+b=' というプロンプトに対して、completion_str が正しい合計値なら高報酬を与える。
    """
    try:
        # '12+34=' から 12 と 34 を抽出
        expr = prompt_str.replace("=", "")
        a, b = map(int, expr.split("+"))
        target = str(a + b)

        reward = 0.0
        # 1. 完全一致（正解報酬）
        if completion_str == target:
            reward += 1.0
        # 2. フォーマット報酬（数字のみで構成されているか）
        if completion_str.isdigit():
            reward += 0.2
        else:
            reward -= 0.5
        # 3. 長さの過剰な生成への軽微なペナルティ
        if len(completion_str) > len(target) + 1:
            reward -= 0.2
        return reward
    except Exception:
        return -0.5


# ================================================================
# 4. GRPO トレーナー
# ================================================================
class GRPOTrainer:
    def __init__(
        self,
        model,
        ref_model,
        tokenizer,
        lr=1e-4,
        group_size=8,       # G: 1プロンプトあたりの生成サンプル数
        clip_eps=0.2,       # PPOクリッピング範囲
        beta_kl=0.04,       # KLペナルティ係数
        grpo_epochs=2,      # 1バッチあたりの更新エポック数
        max_new_tokens=5,
        temperature=1.0,
        device="cpu",
    ):
        self.model = model.to(device)
        self.ref_model = ref_model.to(device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.tokenizer = tokenizer
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.beta_kl = beta_kl
        self.grpo_epochs = grpo_epochs
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)

    def _get_per_token_logps(self, model, input_ids):
        """
        各トークンの対数確率 log p(x_t | x_<t) を計算する。
        戻り値: (B, T-1)
        """
        logits = model(input_ids)[:, :-1, :]       # (B, T-1, V)
        targets = input_ids[:, 1:]                 # (B, T-1)
        log_probs = F.log_softmax(logits, dim=-1)  # (B, T-1, V)
        token_logps = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        return token_logps

    def train_step(self, prompt_str):
        """
        1つのプロンプトに対して G 個の回答を生成し、GRPOでモデルを更新する。
        """
        # 1. プロンプトのトークン化と G 倍への複製
        prompt_ids_1d = self.tokenizer.encode(prompt_str, add_eos=False)
        prompt_len = len(prompt_ids_1d)
        prompt_ids = (
            torch.tensor(prompt_ids_1d, dtype=torch.long, device=self.device)
            .unsqueeze(0)
            .repeat(self.group_size, 1)
        )  # (G, prompt_len)

        # 2. 現在の方策から G 個の回答をサンプリング（Rollout）
        with torch.no_grad():
            full_ids = self.model.generate(
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                eos_id=self.tokenizer.eos_id,
            )  # (G, total_len)

            # 生成された回答部分のマスク作成（プロンプトとPADは Loss 計算から除外）
            # logps は 1トークンずれた (G, total_len - 1) に対応させる
            targets = full_ids[:, 1:]
            completion_mask = torch.zeros_like(targets, dtype=torch.float)
            # prompt_len - 1 以降が「最初の生成トークン」を予測する位置
            completion_mask[:, prompt_len - 1 :] = 1.0
            # PAD トークンはマスクする（EOS自体は学習対象に含める）
            completion_mask = completion_mask * (targets != self.tokenizer.pad_id).float()

            # old_logps と ref_logps を事前計算
            old_logps = self._get_per_token_logps(self.model, full_ids)
            ref_logps = self._get_per_token_logps(self.ref_model, full_ids)

        # 3. 各サンプルの報酬計算
        rewards = []
        for i in range(self.group_size):
            comp_ids = full_ids[i, prompt_len:].tolist()
            comp_str = self.tokenizer.decode(comp_ids)
            rewards.append(compute_reward(prompt_str, comp_str))

        rewards_t = torch.tensor(rewards, dtype=torch.float, device=self.device)

        # 4. グループ内相対アドバンテージの計算
        mean_r = rewards_t.mean()
        std_r = rewards_t.std(unbiased=False)
        if std_r < 1e-6:
            # 全員同じ報酬のときは勾配が発生しないためスキップ
            return mean_r.item(), 0.0, 0.0

        advantages = (rewards_t - mean_r) / (std_r + 1e-8)  # (G,)
        advantages = advantages.unsqueeze(1)                # (G, 1) -> 各トークンへブロードキャスト

        # 5. GRPO の目的関数で複数エポック更新
        self.model.train()
        total_loss_val = 0.0
        total_kl_val = 0.0

        for _ in range(self.grpo_epochs):
            new_logps = self._get_per_token_logps(self.model, full_ids)

            # Policy Ratio: exp(log pi_new - log pi_old)
            log_ratio = torch.clamp(new_logps - old_logps, min=-20.0, max=20.0)
            ratio = torch.exp(log_ratio)

            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            policy_obj = torch.min(surr1, surr2)

            # KL Divergence の不偏推定量 (DeepSeekMath / k3 estimator)
            # kl = exp(ref - new) - (ref - new) - 1 >= 0
            log_ref_diff = torch.clamp(ref_logps - new_logps, min=-20.0, max=20.0)
            per_token_kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0

            # 損失関数: 最大化したい目的関数にマイナスをかける
            per_token_loss = -(policy_obj - self.beta_kl * per_token_kl)

            # 有効な生成トークンのみで平均をとる
            seq_lengths = completion_mask.sum(dim=1).clamp(min=1.0)
            loss = ((per_token_loss * completion_mask).sum(dim=1) / seq_lengths).mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss_val += loss.item()
            mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / seq_lengths).mean().item()
            total_kl_val += mean_kl

        return mean_r.item(), total_loss_val / self.grpo_epochs, total_kl_val / self.grpo_epochs


# ================================================================
# 5. 実行スクリプト（学習と評価）
# ================================================================
if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    # ベースモデルの定義
    model = MiniLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=3,
        max_seq_len=24,
        pad_id=tokenizer.pad_id,
    )
    # Reference Model は学習前のモデルを凍結コピーして使用
    ref_model = copy.deepcopy(model)

    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        lr=3e-4,
        group_size=12,
        clip_eps=0.2,
        beta_kl=0.02,
        grpo_epochs=2,
        max_new_tokens=4,
        temperature=1.0,
        device=device,
    )

    # 1桁の足し算プロンプト群 (例: '0+0=' 〜 '9+9=')
    prompts = [f"{a}+{b}=" for a in range(10) for b in range(10)]

    print(f"Starting GRPO Training on {device}...")
    num_steps = 400
    reward_history = []

    for step in range(1, num_steps + 1):
        prompt = random.choice(prompts)
        mean_r, loss, kl = trainer.train_step(prompt)
        reward_history.append(mean_r)

        if step % 40 == 0:
            recent_r = sum(reward_history[-40:]) / 40
            print(
                f"Step {step:3d}/{num_steps} | Recent Avg Reward: {recent_r:+.3f} "
                f"| Loss: {loss:+.4f} | KL: {kl:.4f}"
            )

    # 学習後の推論テスト（Greedy生成）
    print("\n--- 学習後のテスト推論 ---")
    model.eval()
    test_cases = ["2+3=", "4+5=", "7+8=", "1+9=", "0+6="]
    for p in test_cases:
        p_ids = torch.tensor(tokenizer.encode(p), dtype=torch.long, device=device).unsqueeze(0)
        out_ids = model.generate(p_ids, max_new_tokens=4, temperature=0.01, eos_id=tokenizer.eos_id)
        ans = tokenizer.decode(out_ids[0, p_ids.shape[1]:].tolist())
        print(f"Prompt: {p}  ->  Model Answer: {ans}")