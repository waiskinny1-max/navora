from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class NeuralConfig:
    embedding_dim: int = 64
    hidden_dim: int = 128
    num_hidden_layers: int = 2
    activation: str = "relu"

    lr: float = 1e-3
    weight_decay: float = 1e-5
    temperature: float = 0.5
    train_interval: int = 50
    train_batch_size: int = 128
    train_steps_per_interval: int = 3
    buffer_size: int = 2000
    buffer_warmup: int = 200

    fuzzy_dedup_threshold: float = 0.92
    diversity_strength: float = 1.0
    context_bucket_resolution: int = 8

    novelty_weight: float = 0.05
    embedding_novelty_decay: float = 0.995
