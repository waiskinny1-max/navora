from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalMetrics:
    """Evaluation result.

    `scalar` is minimized. `score` is maximized. The public API exposes score.
    """

    score: float
    scalar: float
    valid: bool = True
    complexity: int = 0
    novelty: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CandidateRecord:
    candidate: Any
    path: list[str]
    metrics: EvalMetrics
    signature: str
    depth: int


@dataclass(slots=True)
class OperatorStats:
    name: str
    tries: int = 0
    successes: int = 0
    failures: int = 0
    total_gain: float = 0.0
    best_gain: float = float("-inf")
    invalids: int = 0
    exceptions: int = 0

    @property
    def mean_gain(self) -> float:
        return self.total_gain / self.tries if self.tries else 0.0

    @property
    def success_rate(self) -> float:
        return self.successes / self.tries if self.tries else 0.0


@dataclass(slots=True)
class RunReport:
    version: str
    mode: str
    evaluations: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_evictions: int = 0
    batch_duplicates_collapsed: int = 0
    cheap_invalid_pruned: int = 0
    timeout_pruned: int = 0
    parallel_batches: int = 0
    sequential_batches: int = 0
    process_batches: int = 0
    sandbox_timeouts: int = 0
    sandbox_kills: int = 0
    sandbox_crashes: int = 0
    sandbox_repros: list[dict[str, Any]] = field(default_factory=list)
    evaluator_fallbacks: int = 0
    eval_seconds: float = 0.0
    duplicates_pruned: int = 0
    invalid_pruned: int = 0
    exceptions: int = 0
    macro_children: int = 0
    expanded_children: int = 0
    adaptive_beam_events: int = 0
    depth_best: list[dict[str, Any]] = field(default_factory=list)
    operator_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    context_operator_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    macro_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    learned_macros: dict[str, list[str]] = field(default_factory=dict)
    memory_path: str | None = None
    memory_loaded_skills: int = 0
    memory_saved_skills: int = 0
    memory_loaded_antipatterns: int = 0
    memory_saved_antipatterns: int = 0
    memory_operator_priors: dict[str, float] = field(default_factory=dict)
    memory_motif_edges: dict[str, int] = field(default_factory=dict)
    memory_events: list[str] = field(default_factory=list)
    pareto_frontier_count: int = 0
    pareto_frontier_buckets: dict[str, int] = field(default_factory=dict)
    strategic_events: list[str] = field(default_factory=list)
    counterforge_enabled: bool = False
    counterforge_rounds: int = 0
    counterforge_attacks: int = 0
    counter_cases_found: int = 0
    counter_cases_added: int = 0
    counter_cases_shrunk: int = 0
    counter_repair_attempts: int = 0
    counter_repairs: int = 0
    counter_resisted_rounds: int = 0
    counter_events: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RunResult:
    champion: Any
    champion_score: float
    champion_scalar: float
    path: list[str]
    report: RunReport
    records: list[CandidateRecord] = field(default_factory=list)
