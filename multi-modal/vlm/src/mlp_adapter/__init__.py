"""MLP-adapter based VLM implementation.

This package provides a small LLaVA-style Vision-Language Model where an MLP
adapter bridges visual patch features into the language model embedding space.
"""

try:
    from .config import VLMConfig
except ImportError:
    from config import VLMConfig
try:
    from .vision_encoder import VisionEncoder
except ImportError:
    from vision_encoder import VisionEncoder
try:
    from .mlp_adapter import MLPAdapter
except ImportError:
    from mlp_adapter import MLPAdapter
try:
    from .language_model import CausalLanguageModel
except ImportError:
    from language_model import CausalLanguageModel
try:
    from .vlm import MLPAdapterVLM
except ImportError:
    from vlm import MLPAdapterVLM

__all__ = [
    "VLMConfig",
    "VisionEncoder",
    "MLPAdapter",
    "CausalLanguageModel",
    "MLPAdapterVLM",
]
