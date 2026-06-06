from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass, field
from typing import Generic, Sequence, TypeVar

from .cache import LRUCache
from .config import EngineConfig
from .domain import Domain
from .metrics import EvalMetrics, RunReport
from .sandbox import ProcessSandbox

T = TypeVar("T")


@dataclass(slots=True)
class Evaluator(Generic[T]):
    """Fast evaluator with batch de-duplication, cache, and optional sandboxing.

    Threads are faster but cannot forcibly stop CPU-bound Python once running.
    The v2.6 process backend uses child processes for hard timeout/crash
    containment when candidate evaluation is unreliable or untrusted.
    """

    domain: Domain[T]
    config: EngineConfig
    report: RunReport
    cache: LRUCache[tuple[str, str, str], EvalMetrics] = field(init=False)

    def __post_init__(self) -> None:
        self.cache = LRUCache(max_entries=self.config.cache_max_entries)

    def evaluate_one(self, candidate: T, *, mode: str = "optimize") -> EvalMetrics:
        sig = self.domain.signature(candidate)
        return self._evaluate_by_signature(sig, candidate, mode=mode)

    def evaluate_many(self, candidates: Sequence[T], *, mode: str = "optimize") -> list[EvalMetrics]:
        if not candidates:
            return []

        start = time.perf_counter()
        try:
            ordered: list[EvalMetrics | None] = [None] * len(candidates)
            pending: list[tuple[int, str, T]] = []
            first_idx_by_key: dict[tuple[str, str, str], int] = {}

            for idx, cand in enumerate(candidates):
                try:
                    sig = self.domain.signature(cand)
                except Exception as exc:
                    self.report.exceptions += 1
                    ordered[idx] = EvalMetrics(
                        score=float("-inf"),
                        scalar=float("inf"),
                        valid=False,
                        details={"signature_exception": repr(exc)},
                    )
                    continue

                key = (sig, mode, self.domain.cache_token())
                if self.config.batch_deduplicate and key in first_idx_by_key:
                    self.report.batch_duplicates_collapsed += 1
                    ordered[idx] = ordered[first_idx_by_key[key]]
                    if ordered[idx] is None:
                        # First occurrence is not evaluated yet. Keep this slot for
                        # final fan-out below.
                        pass
                    continue

                first_idx_by_key[key] = idx
                cached = self.cache.get(key) if self.config.cache_enabled else None
                if cached is not None:
                    self.report.cache_hits += 1
                    ordered[idx] = cached
                    continue

                if self.config.cheap_validate_before_eval:
                    try:
                        if not self.domain.validate(cand):
                            met = EvalMetrics(
                                score=float("-inf"),
                                scalar=float("inf"),
                                valid=False,
                                complexity=self.domain.complexity(cand),
                                details={"rejected_by": "cheap_validate"},
                            )
                            self.report.cheap_invalid_pruned += 1
                            self.report.invalid_pruned += 1
                            if self.config.cache_enabled:
                                self.cache.put(key, met)
                            ordered[idx] = met
                            continue
                    except Exception as exc:
                        met = EvalMetrics(
                            score=float("-inf"),
                            scalar=float("inf"),
                            valid=False,
                            details={"validate_exception": repr(exc)},
                        )
                        self.report.exceptions += 1
                        self.report.invalid_pruned += 1
                        if self.config.cache_enabled:
                            self.cache.put(key, met)
                        ordered[idx] = met
                        continue

                pending.append((idx, sig, cand))

            if pending:
                evaluated = self._evaluate_pending(pending, mode=mode)
                for idx, sig, met in evaluated:
                    ordered[idx] = met
                    key = (sig, mode, self.domain.cache_token())
                    if self.config.cache_enabled:
                        before = len(self.cache)
                        self.cache.put(key, met)
                        if len(self.cache) < before + 1:
                            self.report.cache_evictions += 1

            # Fan out duplicate slots after first occurrences have metrics.
            if self.config.batch_deduplicate:
                for idx, cand in enumerate(candidates):
                    if ordered[idx] is not None:
                        continue
                    sig = self.domain.signature(cand)
                    first_idx = first_idx_by_key[(sig, mode, self.domain.cache_token())]
                    ordered[idx] = ordered[first_idx]

            return [m if m is not None else self._timeout_metric() for m in ordered]
        finally:
            self.report.eval_seconds += time.perf_counter() - start

    def _evaluate_by_signature(self, sig: str, candidate: T, *, mode: str) -> EvalMetrics:
        key = (sig, mode, self.domain.cache_token())
        cached = self.cache.get(key) if self.config.cache_enabled else None
        if cached is not None:
            self.report.cache_hits += 1
            return cached

        if self.config.cheap_validate_before_eval:
            try:
                if not self.domain.validate(candidate):
                    met = EvalMetrics(
                        score=float("-inf"),
                        scalar=float("inf"),
                        valid=False,
                        complexity=self.domain.complexity(candidate),
                        details={"rejected_by": "cheap_validate"},
                    )
                    self.report.cheap_invalid_pruned += 1
                    self.report.invalid_pruned += 1
                    if self.config.cache_enabled:
                        self.cache.put(key, met)
                    return met
            except Exception as exc:
                self.report.exceptions += 1
                met = EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, details={"validate_exception": repr(exc)})
                if self.config.cache_enabled:
                    self.cache.put(key, met)
                return met

        self.report.cache_misses += 1
        self.report.evaluations += 1
        start = time.perf_counter()
        try:
            metrics = self.domain.evaluate(candidate, mode=mode)
            metrics = self._finalize_metrics(candidate, metrics)
        except Exception as exc:
            self.report.exceptions += 1
            metrics = EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, details={"evaluate_exception": repr(exc)})
        finally:
            self.report.eval_seconds += time.perf_counter() - start

        if self.config.cache_enabled:
            before = len(self.cache)
            self.cache.put(key, metrics)
            if len(self.cache) < before + 1:
                self.report.cache_evictions += 1
        if not metrics.valid:
            self.report.invalid_pruned += 1
        return metrics

    def _evaluate_pending(self, pending: Sequence[tuple[int, str, T]], *, mode: str) -> list[tuple[int, str, EvalMetrics]]:
        if not pending:
            return []
        if (not self.config.parallel_eval) or self.config.evaluator_backend == "sequential":
            self.report.sequential_batches += 1
            return [(idx, sig, self._evaluate_uncached(cand, mode=mode)) for idx, sig, cand in pending]

        if self.config.evaluator_backend == "process":
            return self._evaluate_pending_process(pending, mode=mode)

        if self.config.evaluator_backend != "thread":
            self.report.notes.append(f"unsupported evaluator_backend={self.config.evaluator_backend!r}; using sequential")
            self.report.evaluator_fallbacks += 1
            self.report.sequential_batches += 1
            return [(idx, sig, self._evaluate_uncached(cand, mode=mode)) for idx, sig, cand in pending]

        if len(pending) < 8:
            self.report.sequential_batches += 1
            return [(idx, sig, self._evaluate_uncached(cand, mode=mode)) for idx, sig, cand in pending]

        self.report.parallel_batches += 1
        workers = self.config.max_workers or min(32, len(pending))
        timeout = self.config.timeout_seconds
        out: list[tuple[int, str, EvalMetrics]] = []
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(self._evaluate_uncached, cand, mode=mode): (idx, sig) for idx, sig, cand in pending}
                try:
                    iterator = as_completed(futures, timeout=timeout)
                    for fut in iterator:
                        idx, sig = futures[fut]
                        try:
                            out.append((idx, sig, fut.result(timeout=0)))
                        except Exception as exc:
                            self.report.exceptions += 1
                            out.append((idx, sig, EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, details={"future_exception": repr(exc)})))
                except TimeoutError:
                    done_ids = {idx for idx, _, _ in out}
                    for fut, (idx, sig) in futures.items():
                        if idx in done_ids:
                            continue
                        if fut.done():
                            try:
                                out.append((idx, sig, fut.result(timeout=0)))
                            except Exception as exc:
                                self.report.exceptions += 1
                                out.append((idx, sig, EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, details={"future_exception": repr(exc)})))
                        else:
                            fut.cancel()
                            self.report.timeout_pruned += 1
                            out.append((idx, sig, self._timeout_metric()))
        except Exception as exc:
            self.report.notes.append(f"parallel evaluator fell back to sequential mode: {exc!r}")
            self.report.evaluator_fallbacks += 1
            self.report.sequential_batches += 1
            return [(idx, sig, self._evaluate_uncached(cand, mode=mode)) for idx, sig, cand in pending]

        return out


    def _evaluate_pending_process(self, pending: Sequence[tuple[int, str, T]], *, mode: str) -> list[tuple[int, str, EvalMetrics]]:
        self.report.process_batches += 1
        sandbox = ProcessSandbox(
            self.domain,
            timeout_seconds=self.config.timeout_seconds,
            timeout_score=self.config.timeout_score,
            timeout_scalar=self.config.timeout_scalar,
            max_workers=self.config.max_workers or min(8, len(pending)),
            memory_mb=self.config.sandbox_memory_mb,
            cpu_seconds=self.config.sandbox_cpu_seconds,
            start_method=self.config.sandbox_start_method,
        )
        try:
            results = sandbox.evaluate(pending, mode=mode)
        except Exception as exc:
            self.report.notes.append(f"process sandbox fell back to sequential mode: {exc!r}")
            self.report.evaluator_fallbacks += 1
            self.report.sequential_batches += 1
            return [(idx, sig, self._evaluate_uncached(cand, mode=mode)) for idx, sig, cand in pending]

        out: list[tuple[int, str, EvalMetrics]] = []
        cand_by_idx = {idx: cand for idx, _sig, cand in pending}
        for item in results:
            met = item.metrics
            if item.timed_out:
                self.report.timeout_pruned += 1
                self.report.sandbox_timeouts += 1
            if item.killed:
                self.report.sandbox_kills += 1
            if item.crashed:
                self.report.sandbox_crashes += 1
                self.report.exceptions += 1
            if not met.valid:
                self.report.invalid_pruned += 1
            self.report.cache_misses += 1
            self.report.evaluations += 1
            if item.timed_out or item.crashed:
                self._record_repro(item.index, item.signature, cand_by_idx.get(item.index), met, item.exitcode, item.wall_seconds)
            out.append((item.index, item.signature, met))
        return out

    def _record_repro(
        self,
        idx: int,
        sig: str,
        candidate: T | None,
        metrics: EvalMetrics,
        exitcode: int | None,
        wall_seconds: float,
    ) -> None:
        try:
            hint = self.domain.repro_hint(candidate) if candidate is not None else None
        except Exception as exc:
            hint = f"<repro unavailable: {exc!r}>"
        if hint is not None:
            text = str(hint)
            max_chars = max(32, int(self.config.sandbox_repro_max_chars))
            if len(text) > max_chars:
                text = text[: max_chars - 3] + "..."
            hint = text
        self.report.sandbox_repros.append(
            {
                "index": idx,
                "signature": sig,
                "reason": metrics.details.get("rejected_by") or metrics.details.get("sandbox_exception") or metrics.details.get("sandbox_crash") or "invalid",
                "exitcode": exitcode,
                "wall_seconds": round(float(wall_seconds), 6),
                "candidate": hint,
            }
        )

    def _evaluate_uncached(self, candidate: T, *, mode: str) -> EvalMetrics:
        self.report.cache_misses += 1
        self.report.evaluations += 1
        try:
            metrics = self.domain.evaluate(candidate, mode=mode)
            metrics = self._finalize_metrics(candidate, metrics)
        except Exception as exc:
            self.report.exceptions += 1
            metrics = EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, details={"evaluate_exception": repr(exc)})
        if not metrics.valid:
            self.report.invalid_pruned += 1
        return metrics

    def _finalize_metrics(self, candidate: T, metrics: EvalMetrics) -> EvalMetrics:
        if metrics.valid and metrics.novelty == 0.0:
            try:
                metrics.novelty = float(self.domain.novelty(candidate))
            except Exception:
                metrics.novelty = 0.0
        return metrics

    def _timeout_metric(self) -> EvalMetrics:
        return EvalMetrics(
            score=self.config.timeout_score,
            scalar=self.config.timeout_scalar,
            valid=False,
            details={"rejected_by": "timeout"},
        )
