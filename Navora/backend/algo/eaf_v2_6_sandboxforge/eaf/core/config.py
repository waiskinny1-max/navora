from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EngineConfig:
    """Configuration for the EAF core.

    v2.6 keeps memory and CounterForge, then adds SandboxForge: optional
    process-isolated evaluation with hard timeouts, crash containment, and
    minimal repro telemetry. Defaults remain backward compatible.
    """

    max_depth: int = 5
    beam_width: int = 8
    beam_adapt_max: int = 18
    stagnation_patience: int = 2

    # Expansion controls
    expansion_cap: int = 240
    seq_depth: int = 2
    seq_lookahead_width: int = 6
    keep_per_signature: int = 1
    keep_per_novelty: int = 3

    # Evaluation controls
    cache_enabled: bool = True
    cache_max_entries: int = 50_000
    batch_deduplicate: bool = True
    cheap_validate_before_eval: bool = True
    parallel_eval: bool = False
    evaluator_backend: str = "thread"  # "sequential", "thread", or "process".
    max_workers: int = 0
    timeout_seconds: float | None = None
    timeout_score: float = float("-inf")
    timeout_scalar: float = float("inf")

    # v2.6 sandbox controls. The process backend is slower than threads but can
    # terminate hung or crashing candidate evaluations instead of only marking
    # them as timed out. Resource limits are best-effort and platform dependent.
    sandbox_memory_mb: int | None = 256
    sandbox_cpu_seconds: int | None = None
    sandbox_start_method: str | None = None
    sandbox_repro_max_chars: int = 240

    # Ranking controls
    complexity_weight: float = 0.0125
    novelty_weight: float = 0.025
    exploration_weight: float = 0.20
    score_epsilon: float = 1e-12

    # v2.3 strategic search controls
    context_operator_ranking: bool = True
    ucb_exploration: float = 0.45
    context_weight: float = 0.62
    global_weight: float = 0.38
    best_gain_weight: float = 0.30
    failure_penalty_weight: float = 0.35
    pareto_enabled: bool = True
    pareto_frontier_cap: int = 64
    pareto_min_fraction: float = 0.35
    macro_mining_enabled: bool = True
    macro_min_tries: int = 2
    macro_min_mean_gain: float = 0.0
    macro_min_success_rate: float = 0.34
    macro_max_promotions: int = 16
    learned_macro_bonus: float = 0.15

    # v2.4 persistent memory controls. Memory is opt-in so old behavior and
    # tests stay deterministic unless the caller asks for persistence.
    memory_enabled: bool = False
    memory_path: str | None = None
    memory_task: str = "default"
    memory_autoload: bool = True
    memory_autosave: bool = True
    memory_macro_top_k: int = 12
    memory_operator_prior_weight: float = 0.35
    memory_macro_bonus: float = 0.35
    memory_antipattern_penalty: float = 0.85
    memory_min_macro_tries: int = 1
    memory_min_macro_success_rate: float = 0.20
    memory_min_macro_mean_gain: float = 0.0
    memory_antipattern_failure_rate: float = 0.85
    memory_motif_enabled: bool = True

    # v2.5 CounterForge controls. CounterForge is opt-in. A domain may expose
    # attack/shrink/add-counter-case hooks; otherwise enabling this is a no-op
    # except for telemetry.
    counterforge_enabled: bool = False
    counterforge_rounds: int = 2
    counterforge_attack_budget: int = 16
    counterforge_max_cases_per_round: int = 8
    counterforge_shrink_enabled: bool = True
    counterforge_autorepair: bool = True
    counterforge_repair_depth: int = 2
    counterforge_repair_beam: int = 8
    counterforge_repair_candidates: int = 4
    counterforge_stop_when_resistant: bool = True

    # v2.7 Neural embedding controls. Neural embedding is opt-in. When enabled,
    # the engine learns latent candidate representations online via contrastive
    # learning. Embeddings replace or augment novelty_key, diversity ordering,
    # context bucketing, and near-duplicate detection.
    neural_enabled: bool = False
    neural_embedding_dim: int = 64
    neural_hidden_dim: int = 128
    neural_num_hidden_layers: int = 2
    neural_activation: str = "relu"
    neural_lr: float = 1e-3
    neural_weight_decay: float = 1e-5
    neural_temperature: float = 0.5
    neural_train_interval: int = 50
    neural_train_batch_size: int = 128
    neural_train_steps_per_interval: int = 3
    neural_buffer_size: int = 2000
    neural_buffer_warmup: int = 200
    neural_fuzzy_dedup_threshold: float = 0.92
    neural_diversity_strength: float = 1.0
    neural_context_bucket_resolution: int = 8
    neural_novelty_weight: float = 0.05
    neural_embedding_novelty_decay: float = 0.995

    # Behavior
    early_stop_if_perfect: bool = True
    target_score: float | None = None
    seed: int = 19
