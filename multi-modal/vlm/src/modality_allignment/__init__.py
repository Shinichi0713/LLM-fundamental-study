"""Modality-aligned VLM implementation.

This package provides a small but complete Vision-Language Model that focuses on
modality alignment between image and text representations.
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
    from .text_encoder import TextEncoder
except ImportError:
    from text_encoder import TextEncoder
try:
    from .alignment import (
        ModalityProjector,
        CrossModalAligner,
        ContrastiveAlignmentLoss,
        compute_itc_loss,
    )
except ImportError:
    from alignment import (
        ModalityProjector,
        CrossModalAligner,
        ContrastiveAlignmentLoss,
        compute_itc_loss,
    )
try:
    from .vlm import ModalityAlignedVLM
except ImportError:
    from vlm import ModalityAlignedVLM

__all__ = [
    "VLMConfig",
    "VisionEncoder",
    "TextEncoder",
    "ModalityProjector",
    "CrossModalAligner",
    "ContrastiveAlignmentLoss",
    "compute_itc_loss",
    "ModalityAlignedVLM",
]
