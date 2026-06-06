from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F

from .config import NeuralConfig
from .embedder import NeuralEmbedder


@dataclass(slots=True)
class _Experience:
    features: list[float]
    score: float


class OnlineContrastiveTrainer:
    def __init__(self, embedder: NeuralEmbedder, config: NeuralConfig):
        self.embedder = embedder
        self.config = config
        self.buffer: deque[_Experience] = deque(maxlen=config.buffer_size)
        self.optimizer = torch.optim.AdamW(
            embedder.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.steps_since_train = 0
        self.total_train_steps = 0
        self._warmed_up = False

        self.embedder.init_momentum(rate=0.99)

    def push(self, features: Sequence[float], score: float) -> None:
        self.buffer.append(_Experience(list(features), score))
        self.steps_since_train += 1

    def maybe_train(self) -> dict[str, float] | None:
        if len(self.buffer) < self.config.buffer_warmup:
            return None
        if self.steps_since_train < self.config.train_interval and self._warmed_up:
            return None
        self._warmed_up = True
        self.steps_since_train = 0
        return self._train_step()

    def _train_step(self) -> dict[str, float]:
        self.embedder.train()
        total_loss = 0.0
        total_cl = 0.0
        total_unif = 0.0
        total_var = 0.0

        for _ in range(self.config.train_steps_per_interval):
            batch = random.sample(list(self.buffer), min(self.config.train_batch_size, len(self.buffer)))
            features = torch.tensor([exp.features for exp in batch], dtype=torch.float32)
            scores = torch.tensor([exp.score for exp in batch], dtype=torch.float32)

            embeddings = self.embedder(features, use_predictor=True)
            momentum_embs = self.embedder.forward_momentum(features)

            cl_loss = self._nt_xent_loss(embeddings, momentum_embs, scores)
            unif_loss = self._uniformity_loss(embeddings)
            var_loss = self._variance_reg(embeddings)

            loss = cl_loss + 0.1 * unif_loss + 0.01 * var_loss

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.embedder.parameters(), 1.0)
            self.optimizer.step()
            self.embedder.update_momentum()

            total_loss += float(loss.item())
            total_cl += float(cl_loss.item())
            total_unif += float(unif_loss.item())
            total_var += float(var_loss.item())
            self.total_train_steps += 1

        self.embedder.eval()
        steps = self.config.train_steps_per_interval
        return {
            "loss": total_loss / steps,
            "contrastive": total_cl / steps,
            "uniformity": total_unif / steps,
            "variance": total_var / steps,
        }

    def _nt_xent_loss(
        self,
        embeddings: torch.Tensor,
        momentum_embs: torch.Tensor,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        n = embeddings.size(0)
        if n <= 1:
            return torch.tensor(0.0, requires_grad=True)

        sim = (embeddings @ momentum_embs.T) / self.config.temperature

        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()

        score_diff = scores.unsqueeze(0) - scores.unsqueeze(1)
        target = torch.exp(-(score_diff ** 2) / (2 * self.config.temperature ** 2))
        target = target / (target.sum(dim=1, keepdim=True) + 1e-8)

        exp_sim = torch.exp(sim)
        diag_mask = ~torch.eye(n, dtype=torch.bool, device=embeddings.device)
        partition = torch.log(exp_sim.masked_fill(~diag_mask, 0).sum(dim=1) + 1e-8)

        log_prob = sim - partition.unsqueeze(1)
        loss = -(target.detach() * log_prob).sum(dim=1).mean()

        return loss

    def _uniformity_loss(self, embeddings: torch.Tensor) -> torch.Tensor:
        sim = embeddings @ embeddings.T
        mask = ~torch.eye(embeddings.size(0), dtype=torch.bool, device=embeddings.device)
        pairwise = sim.masked_select(mask)
        return pairwise.pow(2).mean().log()

    def _variance_reg(self, embeddings: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
        std = torch.sqrt(embeddings.var(dim=0) + 1e-8)
        return torch.relu(gamma - std).mean()

    def state_dict(self) -> dict:
        out: dict = {
            "embedder": self.embedder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_train_steps": self.total_train_steps,
        }
        if self.embedder._momentum_encoder is not None:
            out["momentum_encoder"] = self.embedder._momentum_encoder.state_dict()
        if self.embedder._momentum_pred is not None:
            out["momentum_pred"] = self.embedder._momentum_pred.state_dict()
        return out

    def load_state_dict(self, state: dict) -> None:
        self.embedder.load_state_dict(state["embedder"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.total_train_steps = state.get("total_train_steps", 0)
        if "momentum_encoder" in state and self.embedder._momentum_encoder is not None:
            self.embedder._momentum_encoder.load_state_dict(state["momentum_encoder"])
        if "momentum_pred" in state and self.embedder._momentum_pred is not None:
            self.embedder._momentum_pred.load_state_dict(state["momentum_pred"])
