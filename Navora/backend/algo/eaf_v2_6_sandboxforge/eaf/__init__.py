"""Evolving Algorithm Forge modular core."""
from .core.config import EngineConfig
from .api.public import optimize, repair, harden, QuickOperator, TaskRunResult

try:
    from .neural import NeuralConfig, NeuralEmbedder, OnlineContrastiveTrainer
except Exception:
    NeuralConfig = None  # type: ignore[assignment]
    NeuralEmbedder = None  # type: ignore[assignment]
    OnlineContrastiveTrainer = None  # type: ignore[assignment]

__all__ = [
    "EngineConfig",
    "QuickOperator",
    "TaskRunResult",
    "NeuralConfig",
    "NeuralEmbedder",
    "OnlineContrastiveTrainer",
    "optimize",
    "repair",
    "harden",
]
