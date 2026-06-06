from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(F.layer_norm(x + self.net(x), x.shape[-1:]))


class NeuralEmbedder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_hidden_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim

        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
        ]
        for _ in range(num_hidden_layers):
            layers.append(_ResidualBlock(hidden_dim, dropout=dropout))
        layers.append(nn.Linear(hidden_dim, embedding_dim))
        layers.append(nn.LayerNorm(embedding_dim))
        self.encoder = nn.Sequential(*layers)

        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, embedding_dim),
        )

        self._momentum_encoder: nn.Sequential | None = None
        self._momentum_pred: nn.Sequential | None = None
        self._momentum_rate = 0.0

    def forward(self, x: torch.Tensor, use_predictor: bool = False) -> torch.Tensor:
        h = self.encoder(x)
        h = F.normalize(h, p=2, dim=-1)
        if use_predictor:
            h = self.predictor(h)
            h = F.normalize(h, p=2, dim=-1)
        return h

    @torch.no_grad()
    def forward_momentum(self, x: torch.Tensor) -> torch.Tensor:
        if self._momentum_encoder is None:
            return self(x, use_predictor=False)
        h = self._momentum_encoder(x)
        h = F.normalize(h, p=2, dim=-1)
        if self._momentum_pred is not None:
            h = self._momentum_pred(h)
            h = F.normalize(h, p=2, dim=-1)
        return h

    def init_momentum(self, rate: float = 0.99) -> None:
        self._momentum_rate = rate
        self._momentum_encoder = nn.Sequential(*[copy(m) for m in self.encoder])
        self._momentum_pred = nn.Sequential(*[copy(m) for m in self.predictor])
        for p in self._momentum_encoder.parameters():
            p.requires_grad_(False)
        for p in self._momentum_pred.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_momentum(self) -> None:
        if self._momentum_encoder is None:
            return
        m = self._momentum_rate
        for mp, p in zip(self._momentum_encoder.parameters(), self.encoder.parameters()):
            mp.data = m * mp.data + (1.0 - m) * p.data
        if self._momentum_pred is not None:
            for mp, p in zip(self._momentum_pred.parameters(), self.predictor.parameters()):
                mp.data = m * mp.data + (1.0 - m) * p.data

    @torch.no_grad()
    def embed(
        self, features: torch.Tensor | Sequence[float], use_predictor: bool = False
    ) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            features = torch.tensor(features, dtype=torch.float32)
        if features.dim() == 1:
            features = features.unsqueeze(0)
        self.eval()
        return self(features, use_predictor=use_predictor).squeeze(0)

    @torch.no_grad()
    def embed_many(
        self, features_batch: Sequence[Sequence[float] | torch.Tensor]
    ) -> torch.Tensor:
        tensors = []
        for f in features_batch:
            if not isinstance(f, torch.Tensor):
                tensors.append(torch.tensor(f, dtype=torch.float32))
            else:
                tensors.append(f)
        self.eval()
        return self(torch.stack(tensors), use_predictor=False)

    @torch.no_grad()
    def cluster_key(self, embedding: torch.Tensor, resolution: int = 16) -> str:
        if embedding.dim() == 1:
            embedding = embedding.unsqueeze(0)
        quantized = torch.round(embedding * resolution).clip(-resolution, resolution)
        return "emb:" + ",".join(str(int(q)) for q in quantized[0].tolist())

    @torch.no_grad()
    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        a = F.normalize(a if a.dim() == 1 else a.squeeze(), p=2, dim=-1)
        b = F.normalize(b if b.dim() == 1 else b.squeeze(), p=2, dim=-1)
        return float((a @ b).item())

    @torch.no_grad()
    def embedding_entropy(self, embedding: torch.Tensor, eps: float = 1e-8) -> float:
        if embedding.dim() == 1:
            embedding = embedding.unsqueeze(0)
        abs_vals = embedding.abs()
        probs = abs_vals / (abs_vals.sum(dim=-1, keepdim=True) + eps)
        entropy = -(probs * (probs + eps).log()).sum(dim=-1).mean()
        return float(entropy.item())

    def feature_dim(self) -> int:
        return self.input_dim


def copy(m: nn.Module) -> nn.Module:
    import copy as _copy
    return _copy.deepcopy(m)
