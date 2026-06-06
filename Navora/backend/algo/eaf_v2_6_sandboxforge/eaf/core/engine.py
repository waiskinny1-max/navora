from __future__ import annotations

import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

from .config import EngineConfig
from .domain import Domain
from .evaluator import Evaluator
from .metrics import CandidateRecord, EvalMetrics, OperatorStats, RunReport, RunResult
from .operator import Operator
try:
    from eaf.memory.store import MemorySnapshot, MemoryStore
except Exception:  # pragma: no cover - memory is optional at import time
    MemorySnapshot = None  # type: ignore[assignment]
    MemoryStore = None  # type: ignore[assignment]

try:
    from eaf.neural import NeuralConfig, NeuralEmbedder, OnlineContrastiveTrainer
    import torch
except Exception:  # pragma: no cover - neural is optional at import time
    NeuralConfig = None  # type: ignore[assignment]
    NeuralEmbedder = None  # type: ignore[assignment]
    OnlineContrastiveTrainer = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

T = TypeVar("T")


def torch_save(obj: object, path: str) -> None:
    if torch is not None:
        torch.save(obj, path)


def torch_load(path: str) -> object:
    if torch is not None:
        return torch.load(path, weights_only=True)
    raise FileNotFoundError(f"torch not available: {path}")


@dataclass(slots=True)
class _Node(Generic[T]):
    candidate: T
    path: list[str]
    metrics: EvalMetrics
    signature: str
    depth: int


class ForgeEngine(Generic[T]):
    """Clean sync-safe EAF engine.

    v2.6 keeps memory and CounterForge, then adds SandboxForge:

    - process-isolated evaluation for unsafe / unstable candidates;
    - hard timeout termination for hanging candidate evaluation;
    - crash containment and minimal repro telemetry;
    - backward-compatible search, memory, and CounterForge behavior.

    This is still intentionally compact. It is not a merge of unavailable
    desynced rescue-zip work.
    """

    version = "eaf-v2.6-sandboxforge"

    def __init__(self, domain: Domain[T], operators: Sequence[Operator[T]], config: EngineConfig | None = None):
        self.domain = domain
        self.operators = list(operators)
        self.config = config or EngineConfig()
        self.rng = random.Random(self.config.seed)
        self.report = RunReport(version=self.version, mode="optimize")
        self.evaluator = Evaluator(domain, self.config, self.report)
        self.op_stats: dict[str, OperatorStats] = {op.name: OperatorStats(op.name) for op in self.operators}
        self.context_stats: dict[tuple[str, str], OperatorStats] = {}
        self.macro_stats: dict[str, OperatorStats] = {}
        self.learned_macros: dict[str, list[str]] = {}
        self.op_by_name: dict[str, Operator[T]] = {op.name: op for op in self.operators}
        self.memory_store = None
        self.memory_snapshot = None
        self.memory_macro_labels: set[str] = set()
        self.memory_antipatterns: dict[str, dict[str, object]] = {}
        self.memory_operator_priors: dict[str, float] = {}
        self._load_memory_if_enabled()
        self._init_neural_if_enabled()

    def _init_neural_if_enabled(self) -> None:
        self.neural_embedder = None
        self.neural_trainer = None
        self.neural_embedding_cache: dict[str, object] = {}
        self.neural_feature_cache: dict[str, list[float]] = {}
        self.neural_novelty_cache: dict[str, float] = {}
        self.neural_novelty_decay = self.config.neural_embedding_novelty_decay
        self._neural_ready = False
        if not self.config.neural_enabled:
            return
        if NeuralEmbedder is None:
            self.report.notes.append("neural module unavailable: import failed")
            return
        self._neural_ready = True

    def _ensure_neural_embedder(self, input_dim: int) -> bool:
        if not self._neural_ready:
            return False
        if input_dim < 1:
            self.report.notes.append(f"neural: invalid input_dim={input_dim}")
            return False
        if self.neural_embedder is not None:
            if self.neural_embedder.feature_dim() != input_dim:
                self.report.notes.append(
                    f"neural: feature dim mismatch got={input_dim} expected={self.neural_embedder.feature_dim()}"
                )
                return False
            return True
        try:
            self.neural_embedder = NeuralEmbedder(
                input_dim=input_dim,
                embedding_dim=self.config.neural_embedding_dim,
                hidden_dim=self.config.neural_hidden_dim,
                num_hidden_layers=self.config.neural_num_hidden_layers,
            )
            self.neural_trainer = OnlineContrastiveTrainer(
                self.neural_embedder,
                NeuralConfig(
                    embedding_dim=self.config.neural_embedding_dim,
                    hidden_dim=self.config.neural_hidden_dim,
                    num_hidden_layers=self.config.neural_num_hidden_layers,
                    lr=self.config.neural_lr,
                    weight_decay=self.config.neural_weight_decay,
                    temperature=self.config.neural_temperature,
                    train_interval=self.config.neural_train_interval,
                    train_batch_size=self.config.neural_train_batch_size,
                    train_steps_per_interval=self.config.neural_train_steps_per_interval,
                    buffer_size=self.config.neural_buffer_size,
                    buffer_warmup=self.config.neural_buffer_warmup,
                    fuzzy_dedup_threshold=self.config.neural_fuzzy_dedup_threshold,
                    diversity_strength=self.config.neural_diversity_strength,
                    context_bucket_resolution=self.config.neural_context_bucket_resolution,
                    novelty_weight=self.config.neural_novelty_weight,
                    embedding_novelty_decay=self.config.neural_embedding_novelty_decay,
                ),
            )
            self.report.notes.append(f"neural embedder initialized (dim={self.config.neural_embedding_dim})")
            if self.config.memory_enabled and self.config.memory_autoload:
                memory_path = self.config.memory_path or ".eaf_memory.json"
                self._load_neural_if_enabled(memory_path)
            return True
        except Exception as exc:
            self._neural_ready = False
            self.report.notes.append(f"neural: initialization failed: {exc!r}")
            return False

    def _get_neural_features(self, candidate: object) -> list[float] | None:
        if not self._neural_ready:
            return None
        sig = self.domain.signature(candidate)
        cached = self.neural_feature_cache.get(sig)
        if cached is not None:
            return cached
        try:
            features = self.domain.to_features(candidate)
        except Exception as exc:
            self.report.exceptions += 1
            return None
        if not features or not self._ensure_neural_embedder(len(features)):
            return None
        self.neural_feature_cache[sig] = features
        return features

    def _get_neural_embedding(self, sig: str, features: list[float]) -> object:
        cached = self.neural_embedding_cache.get(sig)
        if cached is not None:
            return cached
        if self.neural_embedder is None:
            return None
        try:
            emb = self.neural_embedder.embed(features)
        except Exception:
            return None
        self.neural_embedding_cache[sig] = emb
        return emb

    def _push_neural_observation(self, features: list[float], score: float) -> None:
        if self.neural_trainer is None or not self._neural_ready:
            return
        self.neural_trainer.push(features, score)

    def _maybe_train_neural(self) -> None:
        if self.neural_trainer is None or not self._neural_ready:
            return
        loss_info = self.neural_trainer.maybe_train()
        if loss_info is not None:
            cl = loss_info.get('contrastive', 0.0)
            unif = loss_info.get('uniformity', 0.0)
            var_ = loss_info.get('variance', 0.0)
            self.report.strategic_events.append(
                f"neural train step={self.neural_trainer.total_train_steps} "
                f"cl={cl:.4g} unif={unif:.4g} var={var_:.4g}"
            )


    def _load_memory_if_enabled(self) -> None:
        if not self.config.memory_enabled:
            return
        if MemoryStore is None:
            self.report.memory_events.append("memory unavailable: import failed")
            return
        path = self.config.memory_path or ".eaf_memory.json"
        self.report.memory_path = path
        self.memory_store = MemoryStore(path, task=self.config.memory_task)  # type: ignore[operator]
        if not self.config.memory_autoload:
            return
        snapshot = self.memory_store.snapshot(macro_top_k=self.config.memory_macro_top_k)
        self.memory_snapshot = snapshot
        self.memory_antipatterns = dict(snapshot.antipatterns)
        self.memory_operator_priors = dict(snapshot.operator_priors)
        self.report.memory_operator_priors = dict(sorted(snapshot.operator_priors.items()))
        self.report.memory_loaded_antipatterns = len(snapshot.antipatterns)
        loaded = 0
        for label, seq in sorted(snapshot.macros.items()):
            if not seq:
                continue
            if any(name not in self.op_by_name for name in seq):
                self.report.memory_events.append(f"skipped memory macro {label}: missing operator")
                continue
            if label in self.memory_antipatterns:
                self.report.memory_events.append(f"skipped memory macro {label}: marked anti-pattern")
                continue
            self.learned_macros[label] = list(seq)
            self.memory_macro_labels.add(label)
            loaded += 1
        self.report.memory_loaded_skills = loaded
        if loaded:
            self.report.memory_events.append(f"loaded {loaded} memory macro(s) for task={self.config.memory_task}")
        if snapshot.motif_edges:
            self.report.memory_motif_edges = dict(sorted(snapshot.motif_edges.items()))

    def _save_neural_if_enabled(self, memory_path: str) -> None:
        if not self.config.neural_enabled or self.neural_trainer is None:
            return
        try:
            neural_path = memory_path.replace(".json", "_neural.pt") if memory_path.endswith(".json") else memory_path + "_neural.pt"
            state = self.neural_trainer.state_dict()
            torch_save(state, neural_path)
            self.report.notes.append(f"neural state saved ({self.neural_trainer.total_train_steps} steps)")
        except Exception as exc:
            self.report.notes.append(f"neural save failed: {exc!r}")

    def _load_neural_if_enabled(self, memory_path: str) -> None:
        if not self.config.neural_enabled or self.neural_trainer is None:
            return
        try:
            neural_path = memory_path.replace(".json", "_neural.pt") if memory_path.endswith(".json") else memory_path + "_neural.pt"
            if os.path.exists(neural_path):
                state = torch_load(neural_path)
                self.neural_trainer.load_state_dict(state)
                self.report.notes.append(
                    f"neural state loaded ({self.neural_trainer.total_train_steps} prior steps)"
                )
        except Exception as exc:
            self.report.notes.append(f"neural load failed: {exc!r}")

    def _save_memory_if_enabled(self, champion_path: Sequence[str], beam: Sequence[_Node[T]]) -> None:
        if not self.config.memory_enabled or not self.config.memory_autosave or self.memory_store is None:
            return
        payload = self.memory_store.merge_run(
            operator_stats=self.report.operator_stats,
            macro_stats=self.report.macro_stats,
            learned_macros=self.report.learned_macros,
            paths=[champion_path, *[n.path for n in beam]],
            min_macro_tries=self.config.memory_min_macro_tries,
            min_macro_success_rate=self.config.memory_min_macro_success_rate,
            min_macro_mean_gain=self.config.memory_min_macro_mean_gain,
            antipattern_failure_rate=self.config.memory_antipattern_failure_rate,
        )
        self.report.memory_saved_skills = int(payload.get("saved_skills", 0))
        self.report.memory_saved_antipatterns = int(payload.get("saved_antipatterns", 0))
        try:
            self.memory_store.save()
            self.report.memory_events.append(
                f"saved memory skills={self.report.memory_saved_skills} antipatterns={self.report.memory_saved_antipatterns}"
            )
        except Exception as exc:
            self.report.memory_events.append(f"memory save failed: {exc!r}")
        self._save_neural_if_enabled(self.config.memory_path or ".eaf_memory.json")

    def run(self, initial: T, *, mode: str = "optimize") -> RunResult:
        self.report.mode = mode
        self.report.counterforge_enabled = bool(self.config.counterforge_enabled)
        root_metrics = self.evaluator.evaluate_one(initial, mode=mode)
        root = _Node(initial, [], root_metrics, self.domain.signature(initial), 0)
        beam: list[_Node[T]] = [root]
        champion = root
        best_history = [root.metrics.scalar]

        if self.config.neural_enabled:
            root_features = self._get_neural_features(initial)
            if root_features is not None:
                self._get_neural_embedding(root.signature, root_features)
                self._push_neural_observation(root_features, root_metrics.score)

        for depth in range(1, self.config.max_depth + 1):
            current_beam_width = self._adaptive_beam_width(best_history)
            children = self._expand_beam(beam, depth, mode=mode)

            if not children:
                self.report.notes.append(f"depth {depth}: no children survived expansion")
                break

            beam = self._select_next_beam(children, current_beam_width)
            depth_best_node = min(beam, key=lambda n: (n.metrics.scalar, len(n.path), n.signature))
            if depth_best_node.metrics.scalar < champion.metrics.scalar - self.config.score_epsilon:
                champion = depth_best_node

            best_history.append(champion.metrics.scalar)
            self.report.depth_best.append(
                {
                    "depth": depth,
                    "score": champion.metrics.score,
                    "scalar": champion.metrics.scalar,
                    "path": list(champion.path),
                    "beam_width": current_beam_width,
                    "evaluations": self.report.evaluations,
                    "learned_macros": sorted(self.learned_macros),
                }
            )

            if self._is_perfect(champion.metrics):
                self.report.notes.append(f"early stop at depth {depth}: target reached")
                break

        if self.config.counterforge_enabled:
            champion, beam = self._run_counterforge(champion, beam, mode=mode)

        self.report.operator_stats = {name: self._stats_payload(st) for name, st in sorted(self.op_stats.items())}
        self.report.context_operator_stats = {
            f"{ctx}::{name}": self._stats_payload(st) for (ctx, name), st in sorted(self.context_stats.items())
        }
        self.report.macro_stats = {name: self._stats_payload(st) for name, st in sorted(self.macro_stats.items())}
        self.report.learned_macros = {name: list(seq) for name, seq in sorted(self.learned_macros.items())}
        self._save_memory_if_enabled(champion.path, beam)

        records = [CandidateRecord(n.candidate, list(n.path), n.metrics, n.signature, n.depth) for n in beam]
        return RunResult(
            champion=champion.candidate,
            champion_score=champion.metrics.score,
            champion_scalar=champion.metrics.scalar,
            path=list(champion.path),
            report=self.report,
            records=records,
        )

    def _run_counterforge(self, champion: _Node[T], beam: Sequence[_Node[T]], *, mode: str) -> tuple[_Node[T], list[_Node[T]]]:
        """Attack the champion, add counter-cases, then attempt bounded repair."""
        working_beam = list(beam) if beam else [champion]
        self.report.counter_events.append("counterforge enabled")

        for round_idx in range(1, self.config.counterforge_rounds + 1):
            self.report.counterforge_rounds += 1
            records = [CandidateRecord(n.candidate, list(n.path), n.metrics, n.signature, n.depth) for n in working_beam]
            try:
                found = list(
                    self.domain.generate_counter_cases(
                        champion.candidate,
                        records,
                        self.rng,
                        self.config.counterforge_attack_budget,
                    )
                )
            except Exception as exc:
                self.report.counter_events.append(f"round {round_idx}: attack failed {exc!r}")
                self.report.exceptions += 1
                break

            self.report.counterforge_attacks += 1
            if not found:
                self.report.counter_resisted_rounds += 1
                self.report.counter_events.append(f"round {round_idx}: no counter-cases found")
                if self.config.counterforge_stop_when_resistant:
                    break
                continue

            limited = found[: max(1, self.config.counterforge_max_cases_per_round)]
            self.report.counter_cases_found += len(limited)
            cases: list[object] = []
            for case in limited:
                shrunk = case
                if self.config.counterforge_shrink_enabled:
                    try:
                        shrunk = self.domain.shrink_counter_case(champion.candidate, case)
                        if shrunk != case:
                            self.report.counter_cases_shrunk += 1
                    except Exception as exc:
                        self.report.counter_events.append(f"round {round_idx}: shrink failed {exc!r}")
                        self.report.exceptions += 1
                cases.append(shrunk)

            try:
                added = int(self.domain.add_counter_cases(cases))
            except Exception as exc:
                self.report.counter_events.append(f"round {round_idx}: add counter-cases failed {exc!r}")
                self.report.exceptions += 1
                break

            self.report.counter_cases_added += added
            self.report.counter_events.append(f"round {round_idx}: found={len(limited)} added={added}")
            if added <= 0:
                self.report.counter_resisted_rounds += 1
                if self.config.counterforge_stop_when_resistant:
                    break
                continue

            # Re-evaluate champion under the expanded test distribution. The
            # domain cache token changes when counter-cases are added, so old
            # cached scores are not reused.
            refreshed = self.evaluator.evaluate_one(champion.candidate, mode=mode)
            champion = _Node(champion.candidate, list(champion.path), refreshed, champion.signature, champion.depth)

            if not self.config.counterforge_autorepair:
                continue

            champion, working_beam = self._counter_repair(champion, working_beam, mode=mode, round_idx=round_idx)
            if self._is_perfect(champion.metrics):
                self.report.counter_events.append(f"round {round_idx}: repaired to target")

        return champion, working_beam

    def _counter_repair(
        self,
        champion: _Node[T],
        beam: Sequence[_Node[T]],
        *,
        mode: str,
        round_idx: int,
    ) -> tuple[_Node[T], list[_Node[T]]]:
        self.report.counter_repair_attempts += 1
        repair_pool = [champion]
        for node in sorted(beam, key=lambda n: (n.metrics.scalar, len(n.path), n.signature))[: self.config.counterforge_repair_candidates]:
            if node.signature != champion.signature:
                repair_pool.append(node)

        working = repair_pool
        start_scalar = champion.metrics.scalar
        best = champion
        for repair_depth in range(1, self.config.counterforge_repair_depth + 1):
            children = self._expand_beam(working, champion.depth + repair_depth, mode=mode)
            if not children:
                self.report.counter_events.append(f"round {round_idx}: repair depth {repair_depth} produced no children")
                break
            working = self._select_next_beam(children, max(1, self.config.counterforge_repair_beam))
            candidate = min(working, key=lambda n: (n.metrics.scalar, len(n.path), n.signature))
            if candidate.metrics.scalar < best.metrics.scalar - self.config.score_epsilon:
                best = candidate
            if self._is_perfect(best.metrics):
                break

        if best.metrics.scalar < start_scalar - self.config.score_epsilon:
            self.report.counter_repairs += 1
            self.report.counter_events.append(
                f"round {round_idx}: repaired scalar {start_scalar:.6g} -> {best.metrics.scalar:.6g} via {best.path}"
            )
            return best, working

        self.report.counter_events.append(f"round {round_idx}: no improving repair found")
        return champion, working

    def _stats_payload(self, st: OperatorStats) -> dict[str, float | int | None]:
        return {
            "tries": st.tries,
            "successes": st.successes,
            "failures": st.failures,
            "invalids": st.invalids,
            "exceptions": st.exceptions,
            "mean_gain": st.mean_gain,
            "best_gain": None if st.best_gain == float("-inf") else st.best_gain,
            "success_rate": st.success_rate,
        }

    def _is_perfect(self, metrics: EvalMetrics) -> bool:
        if not self.config.early_stop_if_perfect:
            return False
        target = self.config.target_score
        return target is not None and metrics.score >= target - self.config.score_epsilon

    def _adaptive_beam_width(self, best_history: Sequence[float]) -> int:
        width = self.config.beam_width
        if len(best_history) <= self.config.stagnation_patience:
            return width
        recent = best_history[-self.config.stagnation_patience - 1 :]
        improved = min(recent[:-1]) > recent[-1] + self.config.score_epsilon
        flat = max(recent) - min(recent) <= self.config.score_epsilon
        if flat or not improved:
            widened = min(self.config.beam_adapt_max, max(width + 2, int(math.ceil(width * 1.35))))
            if widened > width:
                self.report.adaptive_beam_events += 1
                self.report.strategic_events.append(f"adaptive beam widened from {width} to {widened}")
            return widened
        return width

    def _context_key(self, node: _Node[T], depth: int, mode: str) -> str:
        complexity_bucket = max(0, int(node.metrics.complexity) // 8)
        novelty = self.domain.novelty_key(node.candidate)
        trend = "root" if not node.path else "improving"
        emb_cluster = ""
        if self.config.neural_enabled and self.neural_embedder is not None:
            try:
                sig = self.domain.signature(node.candidate)
                cached_emb = self.neural_embedding_cache.get(sig)
                if cached_emb is None:
                    features = self._get_neural_features(node.candidate)
                    if features is not None:
                        cached_emb = self._get_neural_embedding(sig, features)
                if cached_emb is not None and hasattr(cached_emb, "dim"):
                    res = self.config.neural_context_bucket_resolution
                    emb_cluster = "|emb=" + self.neural_embedder.cluster_key(cached_emb, resolution=res)
            except Exception:
                pass
        return f"mode={mode}|depth={depth}|c={complexity_bucket}|n={novelty}|{trend}{emb_cluster}"

    def _context_stat(self, context: str, op_name: str) -> OperatorStats:
        key = (context, op_name)
        st = self.context_stats.get(key)
        if st is None:
            st = OperatorStats(f"{context}::{op_name}")
            self.context_stats[key] = st
        return st

    def _macro_stat(self, macro_label: str) -> OperatorStats:
        st = self.macro_stats.get(macro_label)
        if st is None:
            st = OperatorStats(macro_label)
            self.macro_stats[macro_label] = st
        return st

    def _ranked_ops_for_node(self, node: _Node[T], depth: int, mode: str) -> list[Operator[T]]:
        context = self._context_key(node, depth, mode)
        total_global_tries = sum(st.tries for st in self.op_stats.values()) + 1
        total_context_tries = sum(st.tries for (ctx, _), st in self.context_stats.items() if ctx == context) + 1

        def op_score(op: Operator[T]) -> tuple[float, str]:
            gst = self.op_stats[op.name]
            cst = self.context_stats.get((context, op.name))
            if not self.config.context_operator_ranking or cst is None:
                cst = OperatorStats(op.name)

            global_mean = gst.mean_gain
            context_mean = cst.mean_gain
            mean = self.config.global_weight * global_mean + self.config.context_weight * context_mean
            best = 0.0 if gst.best_gain == float("-inf") else gst.best_gain
            denom = cst.tries + 1
            ucb = self.config.ucb_exploration * math.sqrt(math.log(total_global_tries + total_context_tries + 2) / denom)
            cold_start = self.config.exploration_weight if gst.tries == 0 else 0.0
            bad = gst.failures + gst.invalids + gst.exceptions + cst.failures + cst.invalids + cst.exceptions
            tries = max(1, gst.tries + cst.tries)
            penalty = self.config.failure_penalty_weight * bad / tries
            memory_prior = 0.0
            if self.config.memory_enabled:
                memory_prior = self.config.memory_operator_prior_weight * self.memory_operator_priors.get(op.name, 0.0)
            return (mean + self.config.best_gain_weight * best + ucb + cold_start + memory_prior - penalty - 0.01 * op.cost, op.name)

        return sorted(self.operators, key=op_score, reverse=True)

    def _ranked_learned_macros(self) -> list[tuple[str, list[str]]]:
        def score(item: tuple[str, list[str]]) -> tuple[float, str]:
            label, _seq = item
            st = self.macro_stats.get(label)
            memory_bonus = self.config.memory_macro_bonus if label in self.memory_macro_labels else 0.0
            anti_penalty = self.config.memory_antipattern_penalty if label in self.memory_antipatterns else 0.0
            if st is None:
                return (memory_bonus - anti_penalty, label)
            best = 0.0 if st.best_gain == float("-inf") else st.best_gain
            return (st.mean_gain + 0.25 * best + self.config.learned_macro_bonus * st.success_rate + memory_bonus - anti_penalty, label)

        return sorted(self.learned_macros.items(), key=score, reverse=True)

    def _expand_beam(self, beam: Sequence[_Node[T]], depth: int, *, mode: str) -> list[_Node[T]]:
        out: list[_Node[T]] = []
        global_seen: set[str] = set()
        for node in beam:
            ops = self._ranked_ops_for_node(node, depth, mode)
            out.extend(self._expand_node(node, ops, depth, global_seen, mode=mode))
        if self.config.neural_enabled:
            self._maybe_train_neural()
        return out

    def _apply_sequence(self, candidate: T, seq: Sequence[str]) -> T:
        out = candidate
        for name in seq:
            out = self.op_by_name[name].apply(out)
        return out

    def _expand_node(self, node: _Node[T], ops: Sequence[Operator[T]], depth: int, global_seen: set[str], *, mode: str) -> list[_Node[T]]:
        raw: list[tuple[str, T, list[str], str | None, str]] = []
        local_seen: set[str] = set()
        cap = max(1, self.config.expansion_cap)
        context = self._context_key(node, depth, mode)

        _neural_embeddings_at_depth: list[object] = []
        _fuzzy_seen: set[str] = set()

        def add(label: str, cand: T, labels: list[str], macro_label: str | None = None) -> None:
            if len(raw) >= cap:
                return
            try:
                sig = self.domain.signature(cand)
            except Exception:
                self.report.exceptions += 1
                return
            if sig in local_seen or sig in global_seen:
                self.report.duplicates_pruned += 1
                return
            if (
                self.config.neural_enabled
                and self.neural_embedder is not None
                and _neural_embeddings_at_depth
            ):
                try:
                    cand_features = self._get_neural_features(cand)
                    if cand_features is not None:
                        cand_emb = self._get_neural_embedding(sig, cand_features)
                        if cand_emb is not None and hasattr(cand_emb, "dim") and cand_emb.dim() == 1:
                            threshold = self.config.neural_fuzzy_dedup_threshold
                            for existing_emb in _neural_embeddings_at_depth:
                                if existing_emb is None:
                                    continue
                                try:
                                    sim = float((cand_emb @ existing_emb).item())
                                    if sim > threshold:
                                        self.report.duplicates_pruned += 1
                                        return
                                except Exception:
                                    pass
                except Exception:
                    pass
            local_seen.add(sig)
            global_seen.add(sig)
            raw.append((label, cand, labels, macro_label, context))

        for op in ops:
            try:
                add(op.name, op.apply(node.candidate), [op.name])
            except Exception:
                self.report.exceptions += 1
                self.op_stats[op.name].exceptions += 1
                self._context_stat(context, op.name).exceptions += 1
            if len(raw) >= cap:
                break

        if self.config.macro_mining_enabled and self.learned_macros and len(raw) < cap:
            for label, seq in self._ranked_learned_macros():
                if len(raw) >= cap:
                    break
                if label in self.memory_antipatterns:
                    self.report.memory_events.append(f"skipped anti-pattern macro {label}")
                    continue
                try:
                    add(label, self._apply_sequence(node.candidate, seq), list(seq), label)
                    self.report.macro_children += 1
                except Exception:
                    self.report.exceptions += 1
                    for name in seq:
                        self.op_stats[name].exceptions += 1
                        self._context_stat(context, name).exceptions += 1

        if self.config.seq_depth >= 2 and self.config.seq_lookahead_width > 0 and len(raw) < cap:
            head = list(ops[: self.config.seq_lookahead_width])
            for first in head:
                if len(raw) >= cap:
                    break
                try:
                    mid = first.apply(node.candidate)
                except Exception:
                    self.report.exceptions += 1
                    self.op_stats[first.name].exceptions += 1
                    self._context_stat(context, first.name).exceptions += 1
                    continue
                for second in head:
                    if len(raw) >= cap:
                        break
                    try:
                        label = f"{first.name}+{second.name}"
                        if label in self.memory_antipatterns:
                            self.report.memory_events.append(f"skipped anti-pattern macro {label}")
                            continue
                        add(label, second.apply(mid), [first.name, second.name], label)
                        self.report.macro_children += 1
                    except Exception:
                        self.report.exceptions += 1
                        self.op_stats[second.name].exceptions += 1
                        self._context_stat(context, second.name).exceptions += 1

        metrics = self.evaluator.evaluate_many([cand for _, cand, _, _, _ in raw], mode=mode)
        children: list[_Node[T]] = []
        for (label, cand, labels, macro_label, ctx), met in zip(raw, metrics):
            gain = node.metrics.scalar - met.scalar
            for op_name in labels:
                st = self.op_stats[op_name]
                self._update_stats(st, gain, met)
                cst = self._context_stat(ctx, op_name)
                self._update_stats(cst, gain, met)
            if macro_label is not None:
                mst = self._macro_stat(macro_label)
                self._update_stats(mst, gain, met)
                if self.config.macro_mining_enabled:
                    self._maybe_promote_macro(macro_label, labels)
            if not met.valid:
                continue
            sig = self.domain.signature(cand)
            child_node = _Node(cand, node.path + [label], met, sig, depth)
            children.append(child_node)
            self.report.expanded_children += 1

            if self.config.neural_enabled:
                child_features = self._get_neural_features(cand)
                if child_features is not None:
                    child_emb = self._get_neural_embedding(sig, child_features)
                    if child_emb is not None:
                        _neural_embeddings_at_depth.append(child_emb)
                    self._push_neural_observation(child_features, met.score)

        return children

    def _update_stats(self, st: OperatorStats, gain: float, met: EvalMetrics) -> None:
        st.tries += 1
        st.total_gain += gain
        st.best_gain = max(st.best_gain, gain)
        if not met.valid:
            st.invalids += 1
        elif gain > self.config.score_epsilon:
            st.successes += 1
        else:
            st.failures += 1

    def _maybe_promote_macro(self, macro_label: str, seq: Sequence[str]) -> None:
        if macro_label in self.learned_macros:
            return
        if len(self.learned_macros) >= self.config.macro_max_promotions:
            return
        st = self.macro_stats.get(macro_label)
        if st is None:
            return
        if st.tries < self.config.macro_min_tries:
            return
        if st.mean_gain < self.config.macro_min_mean_gain:
            return
        if st.success_rate < self.config.macro_min_success_rate:
            return
        self.learned_macros[macro_label] = list(seq)
        self.report.strategic_events.append(
            f"promoted macro {macro_label} mean_gain={st.mean_gain:.6g} success_rate={st.success_rate:.3f}"
        )

    def _select_next_beam(self, nodes: Sequence[_Node[T]], width: int) -> list[_Node[T]]:
        novelty_counts: dict[str, int] = defaultdict(int)
        selected: list[_Node[T]] = []
        seen_sig: set[str] = set()
        width = max(1, width)

        neural_diversity = self.config.neural_enabled and self.neural_embedder is not None

        def rank_key(n: _Node[T]) -> tuple[float, int, str]:
            scalar = n.metrics.scalar
            scalar += self.config.complexity_weight * n.metrics.complexity
            scalar -= self.config.novelty_weight * n.metrics.novelty
            if neural_diversity:
                sig = n.signature
                cached = self.neural_embedding_cache.get(sig)
                if cached is not None and hasattr(cached, "dim"):
                    try:
                        entropy = float(self.neural_embedder.embedding_entropy(cached))
                        ent_weight = self.neural_novelty_cache.get(sig, self.neural_novelty_decay)
                        scalar -= self.config.neural_novelty_weight * entropy * ent_weight
                    except Exception:
                        pass
            return (scalar, len(n.path), n.signature)

        def add_node(node: _Node[T]) -> bool:
            if node.signature in seen_sig:
                self.report.duplicates_pruned += 1
                return False
            novelty = self.domain.novelty_key(node.candidate)
            if novelty_counts[novelty] >= self.config.keep_per_novelty and len(selected) >= max(1, width // 2):
                if not neural_diversity:
                    return False
                sig = node.signature
                cached = self.neural_embedding_cache.get(sig)
                if cached is None or not hasattr(cached, "dim"):
                    return False
                is_diverse = True
                for sel in selected:
                    sel_emb = self.neural_embedding_cache.get(sel.signature)
                    if sel_emb is None or not hasattr(sel_emb, "dim"):
                        continue
                    try:
                        sim = float((cached @ sel_emb).item())
                        if sim > 0.85:
                            is_diverse = False
                            break
                    except Exception:
                        pass
                if not is_diverse:
                    self.report.duplicates_pruned += 1
                    return False
            novelty_counts[novelty] += 1
            seen_sig.add(node.signature)
            selected.append(node)
            if neural_diversity:
                sig = node.signature
                self.neural_novelty_cache[sig] = self.neural_novelty_decay
                for existing_sig in list(self.neural_novelty_cache.keys()):
                    self.neural_novelty_cache[existing_sig] *= self.neural_novelty_decay
            return True

        if self.config.pareto_enabled:
            frontier = self._pareto_frontier(nodes)
            self.report.pareto_frontier_count += len(frontier)
            min_frontier = min(width, max(1, int(math.ceil(width * self.config.pareto_min_fraction))))
            for node in self._order_frontier_for_diversity(frontier, rank_key):
                if len(selected) >= min_frontier:
                    break
                add_node(node)

        for node in sorted(nodes, key=rank_key):
            if len(selected) >= width:
                break
            add_node(node)

        if not selected and nodes:
            selected = [min(nodes, key=rank_key)]

        for node in selected:
            bucket = self.domain.novelty_key(node.candidate)
            self.report.pareto_frontier_buckets[bucket] = self.report.pareto_frontier_buckets.get(bucket, 0) + 1
        return selected

    def _pareto_frontier(self, nodes: Sequence[_Node[T]]) -> list[_Node[T]]:
        pool = sorted(nodes, key=lambda n: (n.metrics.scalar, len(n.path), n.signature))[: max(1, self.config.pareto_frontier_cap)]
        frontier: list[_Node[T]] = []
        for node in pool:
            dominated = False
            for other in pool:
                if other is node:
                    continue
                if self._dominates(other, node):
                    dominated = True
                    break
            if not dominated:
                frontier.append(node)
        return frontier

    def _dominates(self, a: _Node[T], b: _Node[T]) -> bool:
        eps = self.config.score_epsilon
        a_vec = (a.metrics.scalar, a.metrics.complexity, len(a.path), -a.metrics.novelty)
        b_vec = (b.metrics.scalar, b.metrics.complexity, len(b.path), -b.metrics.novelty)
        no_worse = all(x <= y + eps for x, y in zip(a_vec, b_vec))
        strictly_better = any(x < y - eps for x, y in zip(a_vec, b_vec))
        return no_worse and strictly_better

    def _order_frontier_for_diversity(self, frontier: Sequence[_Node[T]], rank_key) -> list[_Node[T]]:
        neural_diversity = self.config.neural_enabled and self.neural_embedder is not None
        by_bucket: dict[str, list[_Node[T]]] = defaultdict(list)

        if neural_diversity:
            for node in frontier:
                sig = node.signature
                cached = self.neural_embedding_cache.get(sig)
                if cached is not None and hasattr(cached, "dim"):
                    try:
                        res = self.config.neural_context_bucket_resolution
                        bucket = self.neural_embedder.cluster_key(cached, resolution=res)
                        by_bucket[bucket].append(node)
                        continue
                    except Exception:
                        pass
                by_bucket[self.domain.novelty_key(node.candidate)].append(node)
        else:
            for node in frontier:
                by_bucket[self.domain.novelty_key(node.candidate)].append(node)

        ordered: list[_Node[T]] = []
        for bucket in sorted(by_bucket):
            ordered.extend(sorted(by_bucket[bucket], key=rank_key)[:1])
        remaining = [n for n in frontier if n not in ordered]
        ordered.extend(sorted(remaining, key=rank_key))
        return ordered
