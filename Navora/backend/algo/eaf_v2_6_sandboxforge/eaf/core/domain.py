from __future__ import annotations

import hashlib
import json
import math
import random
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Sequence, TypeVar

from .metrics import CandidateRecord, EvalMetrics

T = TypeVar("T")


def _stable_repr(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=repr, ensure_ascii=False)
    except Exception:
        return repr(value)


class Domain(ABC, Generic[T]):
    @abstractmethod
    def evaluate(self, candidate: T, *, mode: str = "optimize") -> EvalMetrics:
        raise NotImplementedError

    def validate(self, candidate: T) -> bool:
        return True

    def signature(self, candidate: T) -> str:
        raw = _stable_repr(candidate).encode("utf-8", errors="replace")
        return hashlib.blake2b(raw, digest_size=16).hexdigest()

    def cache_token(self) -> str:
        """Return a token that changes when scoring semantics change.

        CounterForge can add adversarial counter-cases after earlier metrics have
        been cached. The evaluator includes this token in cache keys so old
        champion scores are not reused after the test distribution changes.
        """
        return "0"

    def complexity(self, candidate: T) -> int:
        try:
            return len(candidate)  # type: ignore[arg-type]
        except Exception:
            return len(repr(candidate))

    def novelty_key(self, candidate: T) -> str:
        return type(candidate).__name__ + ":" + str(self.complexity(candidate) // 8)

    def novelty(self, candidate: T) -> float:
        """Cheap deterministic novelty signal used for Pareto retention."""
        text = _stable_repr(candidate)
        if not text:
            return 0.0
        return len(set(text)) / max(1, len(text))

    def to_features(self, candidate: T) -> list[float]:
        """Convert a candidate into a fixed-size feature vector for the neural embedder.

        Extracts ~22 features capturing length, character distribution, numeric
        signals, structural hashes, and pattern-level statistics. Domains with
        custom types should override this for better signal.
        """
        text = _stable_repr(candidate)
        feats: list[float] = []

        raw = text.encode("utf-8", errors="replace")
        length = len(raw)
        feats.append(math.log(max(1, length)))

        unique_chars = len(set(text))
        feats.append(unique_chars / max(1, length))

        counter = Counter(text)
        if counter:
            probs = [c / max(1, length) for c in counter.values()]
            entropy = -sum(p * math.log(p) for p in probs if p > 0)
            max_entropy = math.log(max(1, len(counter)))
            feats.append(entropy / max(max_entropy, 1e-8))
        else:
            feats.append(0.0)

        digit_ratio = sum(c.isdigit() for c in text) / max(1, length)
        alpha_ratio = sum(c.isalpha() for c in text) / max(1, length)
        upper_ratio = sum(c.isupper() for c in text) / max(1, alpha_ratio * length + 1e-8)
        punct_ratio = sum(not c.isalnum() and not c.isspace() for c in text) / max(1, length)
        space_ratio = sum(c.isspace() for c in text) / max(1, length)
        feats.extend([digit_ratio, alpha_ratio, upper_ratio, punct_ratio, space_ratio])

        try:
            val = float(text)
            feats.append(math.tanh(val * 0.01))
            feats.append(math.log(max(1e-8, abs(val) + 1e-8)))
            feats.append(1.0 if val == int(val) else 0.0)
        except (ValueError, TypeError):
            feats.append(0.0)
            feats.append(0.0)
            feats.append(0.0)

        fp = int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "big")
        for i in range(4):
            feats.append(float((fp >> (i * 8)) & 0xFF) / 255.0)

        fp2 = int.from_bytes(hashlib.blake2b(raw + b"||salt", digest_size=4).digest(), "big")
        for i in range(4):
            feats.append(float((fp2 >> (i * 8)) & 0xFF) / 255.0)

        avg_ord = sum(ord(c) for c in text) / max(1, length)
        feats.append(avg_ord / 127.0)

        sequential = sum(1 for i in range(len(text) - 1) if ord(text[i]) + 1 == ord(text[i + 1])) / max(1, length)
        repeating = sum(1 for i in range(len(text) - 1) if text[i] == text[i + 1]) / max(1, length)
        feats.extend([sequential, repeating])

        return feats

    def repro_hint(self, candidate: T) -> Any:
        """Return a compact reproducibility hint for reports.

        Domains with executable candidates can override this to return a source
        snippet, AST id, input seed, or any other safe minimal repro payload.
        """
        return _stable_repr(candidate)

    # CounterForge hooks. Generic domains can override any of these.
    def generate_counter_cases(
        self,
        champion: T,
        records: Sequence[CandidateRecord],
        rng: random.Random,
        budget: int,
    ) -> Sequence[Any]:
        return []

    def shrink_counter_case(self, champion: T, case: Any) -> Any:
        return case

    def add_counter_cases(self, cases: Sequence[Any]) -> int:
        return 0


@dataclass(slots=True)
class CallableDomain(Domain[T]):
    score_fn: Callable[..., float]
    validate_fn: Callable[[T], bool] | None = None
    cases: Sequence[Any] | None = None
    counter_cases: Sequence[Any] | None = None
    attack_fn: Callable[..., Sequence[Any]] | None = None
    shrink_fn: Callable[..., Any] | None = None
    complexity_fn: Callable[[T], int] | None = None
    serialize_fn: Callable[[T], str] | None = None
    repro_fn: Callable[[T], Any] | None = None
    target_score: float | None = None
    _dynamic_counter_cases: list[Any] = field(default_factory=list, init=False)
    _counter_case_keys: set[str] = field(default_factory=set, init=False)
    _cache_epoch: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.counter_cases:
            self.add_counter_cases(list(self.counter_cases))

    def cache_token(self) -> str:
        return f"counter_epoch={self._cache_epoch}"

    def validate(self, candidate: T) -> bool:
        if self.validate_fn is None:
            return True
        return bool(self.validate_fn(candidate))

    def complexity(self, candidate: T) -> int:
        if self.complexity_fn is not None:
            return int(self.complexity_fn(candidate))
        return Domain.complexity(self, candidate)

    def signature(self, candidate: T) -> str:
        if self.serialize_fn is not None:
            raw_text = self.serialize_fn(candidate)
            raw = raw_text.encode("utf-8", errors="replace")
            return hashlib.blake2b(raw, digest_size=16).hexdigest()
        return Domain.signature(self, candidate)

    def repro_hint(self, candidate: T) -> Any:
        if self.repro_fn is not None:
            return self.repro_fn(candidate)
        if self.serialize_fn is not None:
            return self.serialize_fn(candidate)
        return Domain.repro_hint(self, candidate)

    def _all_cases(self) -> list[Any]:
        out: list[Any] = []
        if self.cases:
            out.extend(self.cases)
        out.extend(self._dynamic_counter_cases)
        return out

    def evaluate(self, candidate: T, *, mode: str = "optimize") -> EvalMetrics:
        if not self.validate(candidate):
            return EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, complexity=self.complexity(candidate))

        try:
            all_cases = self._all_cases()
            if all_cases:
                values: list[float] = []
                for case in all_cases:
                    try:
                        values.append(float(self.score_fn(candidate, case)))
                    except TypeError:
                        # Some callers prefer score(candidate, *case).
                        if isinstance(case, (tuple, list)):
                            values.append(float(self.score_fn(candidate, *case)))
                        else:
                            raise
                score = sum(values) / max(1, len(values))
            else:
                score = float(self.score_fn(candidate))
        except Exception as exc:
            return EvalMetrics(
                score=float("-inf"),
                scalar=float("inf"),
                valid=False,
                complexity=self.complexity(candidate),
                details={"exception": repr(exc)},
            )

        complexity = self.complexity(candidate)
        scalar = -score
        return EvalMetrics(score=score, scalar=scalar, valid=True, complexity=complexity)

    def generate_counter_cases(
        self,
        champion: T,
        records: Sequence[CandidateRecord],
        rng: random.Random,
        budget: int,
    ) -> Sequence[Any]:
        if self.attack_fn is None:
            return []
        # Support common callback shapes without forcing callers into a custom
        # protocol: attack(champion, records, rng, budget), attack(champion, rng,
        # budget), attack(champion, budget), or attack(champion).
        for args in (
            (champion, records, rng, budget),
            (champion, rng, budget),
            (champion, budget),
            (champion,),
        ):
            try:
                return list(self.attack_fn(*args))
            except TypeError:
                continue
        return []

    def shrink_counter_case(self, champion: T, case: Any) -> Any:
        if self.shrink_fn is None:
            return case
        for args in ((champion, case), (case,)):
            try:
                return self.shrink_fn(*args)
            except TypeError:
                continue
        return case

    def add_counter_cases(self, cases: Sequence[Any]) -> int:
        added = 0
        for case in cases:
            key = _stable_repr(case)
            if key in self._counter_case_keys:
                continue
            self._counter_case_keys.add(key)
            self._dynamic_counter_cases.append(case)
            added += 1
        if added:
            self._cache_epoch += 1
        return added
