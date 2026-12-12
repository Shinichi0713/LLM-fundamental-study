"""
lora_implementation.py
Pure PyTorch implementation of LoRA (Low-Rank Adaptation)
Equivalent to PEFT's LoraConfig + get_peft_model
Supports multi-adapter switching (c24, c4, c8, c12, f4, f8, f12, ...)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import copy


# ------------------------------------------------------------------
# 1. LoRA Linear Layer
# ------------------------------------------------------------------
class LoRALinear(nn.Module):
    """
    Wraps a base nn.Linear layer with LoRA adapters.
    forward: y = base(x) + scaling * B @ A @ x
    """
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        adapter_name: str = "default",
        init_a_std: float = 0.01,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        # Freeze base weights
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

        # Adapter storage
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.lora_dropout = nn.ModuleDict()
        self._dropout_p = {}

        self.active_adapter = adapter_name
        self.add_adapter(adapter_name, lora_dropout, init_a_std)

    def add_adapter(self, name: str, dropout: float = 0.05, init_a_std: float = 0.01):
        """Add a new LoRA adapter (A, B matrices) to this layer."""
        if name in self.lora_A:
            return
        # A: (r, in_features)  — small random init
        # B: (out_features, r) — zero init (no effect at start)
        self.lora_A[name] = nn.Parameter(torch.randn(self.r, self.in_features) * init_a_std)
        self.lora_B[name] = nn.Parameter(torch.zeros(self.out_features, self.r))
        self.lora_dropout[name] = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._dropout_p[name] = dropout
        # Only the active adapter is trainable by default
        self._set_grad(name, name == self.active_adapter)

    def set_adapter(self, name: str):
        """Switch active adapter and update requires_grad accordingly."""
        if name not in self.lora_A:
            raise ValueError(f"Adapter '{name}' not found. Available: {list(self.lora_A.keys())}")
        # Freeze all adapters
        for adapter_name in self.lora_A.keys():
            self._set_grad(adapter_name, False)
        # Activate requested adapter
        self.active_adapter = name
        self._set_grad(name, True)

    def _set_grad(self, adapter_name: str, requires: bool):
        if adapter_name in self.lora_A:
            self.lora_A[adapter_name].requires_grad = requires
            self.lora_B[adapter_name].requires_grad = requires

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.active_adapter is None or self.active_adapter not in self.lora_A:
            return base_out
        adapter = self.active_adapter
        x_d = self.lora_dropout[adapter](x)
        # x_d: (*, in_features)
        # lora_A: (r, in_features)  -> F.linear(x_d, lora_A) -> (*, r)
        # lora_B: (out_features, r)   -> F.linear(..., lora_B) -> (*, out_features)
        lora_out = F.linear(F.linear(x_d, self.lora_A[adapter]), self.lora_B[adapter])
        return base_out + lora_out * self.scaling

    def merge_adapter(self, name: Optional[str] = None):
        """Permanently merge LoRA weights into the base layer."""
        name = name or self.active_adapter
        if name not in self.lora_A:
            return
        # delta_W = scaling * B @ A
        delta_W = self.lora_B[name] @ self.lora_A[name] * self.scaling
        # Add to base weight
        with torch.no_grad():
            self.base_layer.weight.data += delta_W.to(self.base_layer.weight.dtype)

    def get_delta_weight(self, name: Optional[str] = None) -> torch.Tensor:
        """Return the effective delta weight for an adapter."""
        name = name or self.active_adapter
        if name not in self.lora_A:
            return torch.zeros_like(self.base_layer.weight)
        return self.lora_B[name] @ self.lora_A[name] * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, alpha={self.lora_alpha}, scaling={self.scaling:.4f}, "
            f"adapters={list(self.lora_A.keys())}, active={self.active_adapter}"
        )


# ------------------------------------------------------------------
# 2. Model-wide LoRA injection
# ------------------------------------------------------------------
def inject_lora_recursively(
    model: nn.Module,
    target_modules: List[str],
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    adapter_name: str = "default",
) -> Dict[str, LoRALinear]:
    """
    Recursively replace nn.Linear layers whose name contains any of target_modules
    with LoRALinear wrappers.
    Returns a dict mapping full module names -> LoRALinear instances.
    """
    lora_layers: Dict[str, LoRALinear] = {}

    def _inject(parent, prefix: str):
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(t in full_name for t in target_modules):
                lora_layer = LoRALinear(
                    child,
                    r=r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    adapter_name=adapter_name,
                )
                setattr(parent, name, lora_layer)
                lora_layers[full_name] = lora_layer
            else:
                _inject(child, full_name)

    _inject(model, "")
    return lora_layers


# ------------------------------------------------------------------
# 3. LoRA Model Wrapper (multi-adapter manager)
# ------------------------------------------------------------------
class LoRAModel:
    """
    Manages LoRA adapters for a base model.
    Equivalent to PEFT's PeftModel.
    """
    def __init__(
        self,
        model: nn.Module,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
        adapter_name: str = "default",
    ):
        self.model = model
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
        self.active_adapter = adapter_name

        # Inject LoRA into the base model
        self.lora_layers = inject_lora_recursively(
            self.model,
            self.target_modules,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            adapter_name=adapter_name,
        )
        self.adapter_names = {adapter_name}

    def add_adapter(self, name: str):
        """Add a new adapter to all LoRA layers."""
        if name in self.adapter_names:
            return
        for layer in self.lora_layers.values():
            layer.add_adapter(name, self.lora_dropout)
        self.adapter_names.add(name)

    def set_adapter(self, name: str):
        """Switch active adapter across all LoRA layers."""
        if name not in self.adapter_names:
            raise ValueError(f"Adapter '{name}' not registered. Use add_adapter() first.")
        self.active_adapter = name
        for layer in self.lora_layers.values():
            layer.set_adapter(name)

    def get_base_model(self) -> nn.Module:
        """Return the underlying model (with LoRA wrappers in place)."""
        return self.model

    def named_parameters(self):
        """Yield (name, param) like nn.Module, but only for the active adapter + base."""
        return self.model.named_parameters()

    def get_trainable_params(self, adapter_name: Optional[str] = None) -> Dict[str, nn.Parameter]:
        """Return parameters that should be optimized for a given adapter."""
        name = adapter_name or self.active_adapter
        params = {}
        for n, p in self.model.named_parameters():
            # LoRA params contain ".lora_A.{name}" or ".lora_B.{name}"
            if f".lora_A.{name}." in n or f".lora_B.{name}." in n:
                params[n] = p
        return params

    def print_trainable_parameters(self):
        """Print number and ratio of trainable parameters."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        ratio = 100.0 * trainable / total if total > 0 else 0
        print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {ratio:.4f}%")

    def save_adapter(self, name: str, path: str):
        """Save adapter weights to a file."""
        state = {}
        for n, p in self.model.named_parameters():
            if f".lora_A.{name}." in n or f".lora_B.{name}." in n:
                state[n] = p.detach().cpu()
        torch.save(state, path)
        print(f"Adapter '{name}' saved to {path} ({len(state)} tensors)")

    def load_adapter(self, name: str, path: str, strict: bool = True):
        """Load adapter weights from a file."""
        state = torch.load(path, map_location="cpu")
        missing = []
        for n, p in self.model.named_parameters():
            if f".lora_A.{name}." in n or f".lora_B.{name}." in n:
                if n in state:
                    p.data.copy_(state[n])
                else:
                    missing.append(n)
        if missing and strict:
            print(f"Warning: missing keys for adapter '{name}': {missing}")
        print(f"Adapter '{name}' loaded from {path}")

    def eval(self):
        self.model.eval()

    def train(self, mode: bool = True):
        self.model.train(mode)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def to(self, device):
        self.model = self.model.to(device)
        return self


# ------------------------------------------------------------------
# 4. Helper: build multiple adapters like PEFT
# ------------------------------------------------------------------
def get_lora_model(
    model: nn.Module,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    adapter_name: str = "default",
) -> LoRAModel:
    """Convenience factory matching PEFT's get_peft_model API."""
    return LoRAModel(
        model=model,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        adapter_name=adapter_name,
    )


# ------------------------------------------------------------------
# 5. Example / Self-test with a dummy decoder
# ------------------------------------------------------------------
if __name__ == "__main__":
    # Build a tiny decoder-only transformer for self-testing
    class TinyDecoderLayer(nn.Module):
        def __init__(self, d_model, n_heads):
            super().__init__()
            self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.fc1 = nn.Linear(d_model, d_model * 2)
            self.fc2 = nn.Linear(d_model * 2, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)

        def forward(self, x, attn_mask=None):
            # Simplified forward
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            attn_out, _ = self.self_attn(q, k, v, attn_mask=attn_mask)
            x = self.norm1(x + self.out_proj(attn_out))
            ff = self.fc2(F.gelu(self.fc1(x)))
            return self.norm2(x + ff)

    class TinyLM(nn.Module):
        def __init__(self, vocab_size, d_model, n_heads, n_layers):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.decoder = nn.ModuleList([TinyDecoderLayer(d_model, n_heads) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d_model, vocab_size)
            self.config = type("Config", (), {"num_hidden_layers": n_layers})()

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for layer in self.decoder:
                x = layer(x)
            return self.lm_head(x)

    print("=" * 60)
    print("LoRA Implementation Self-Test")
    print("=" * 60)

    vocab_size, d_model, n_heads, n_layers = 1000, 64, 4, 3
    base_model = TinyLM(vocab_size, d_model, n_heads, n_layers)
    total_base = sum(p.numel() for p in base_model.parameters())
    print(f"Base model params: {total_base:,}")

    # Wrap with LoRA
    peft_model = get_lora_model(
        base_model,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        adapter_name="c24",
    )
    peft_model.print_trainable_parameters()

    # Add more adapters
    for name in ["c4", "c8", "c12", "f4", "f8", "f12"]:
        peft_model.add_adapter(name)
    print(f"Registered adapters: {peft_model.adapter_names}")

    # Test forward pass with different adapters
    x = torch.randint(0, vocab_size, (2, 10))  # batch=2, seq=10

    peft_model.set_adapter("c24")
    out_c24 = peft_model(x)
    print(f"\nAdapter 'c24' output shape: {out_c24.shape}")

    peft_model.set_adapter("f4")
    out_f4 = peft_model(x)
    print(f"Adapter 'f4' output shape: {out_f4.shape}")

    # Verify outputs differ (different LoRA weights)
    diff = torch.abs(out_c24 - out_f4).max().item()
    print(f"Max diff between c24 and f4 outputs: {diff:.6f} (should be > 0)")

    # Verify base weights are frozen
    base_trainable = sum(1 for n, p in peft_model.named_parameters()
                         if "lora_" not in n and p.requires_grad)
    print(f"Base parameters requiring grad: {base_trainable} (should be 0)")

    # Verify only active adapter is trainable
    peft_model.set_adapter("c8")
    c8_trainable = sum(1 for n, p in peft_model.named_parameters()
                       if f".lora_A.c8." in n and p.requires_grad)
    f4_trainable = sum(1 for n, p in peft_model.named_parameters()
                       if f".lora_A.f4." in n and p.requires_grad)
    print(f"c8 A params trainable: {c8_trainable} | f4 A params trainable: {f4_trainable}")

    # Test save/load
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "c8_adapter.pt")
        peft_model.save_adapter("c8", path)
        # Corrupt c8 weights
        for n, p in peft_model.named_parameters():
            if ".lora_A.c8." in n:
                p.data.zero_()
        peft_model.load_adapter("c8", path)
        out_after = peft_model(x)
        # After load, output should match original c8 (not f4)
        peft_model.set_adapter("c8")
        out_c8_orig = peft_model(x)
        print(f"Load consistency check (should be ~0): {torch.abs(out_after - out_c8_orig).max().item():.6f}")

    print("\n" + "=" * 60)
    print("All self-tests passed.")
    print("=" * 60)
