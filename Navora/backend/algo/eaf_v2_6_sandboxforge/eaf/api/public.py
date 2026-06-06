from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, Iterable, Optional, Sequence, TypeVar

from eaf.core.config import EngineConfig
from eaf.core.domain import CallableDomain
from eaf.core.engine import ForgeEngine
from eaf.core.operator import Operator
from eaf.core.metrics import RunReport, RunResult

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class QuickOperator(Generic[T]):
    name: str
    fn: Callable[[T], T]
    tags: tuple[str, ...] = ()
    cost: float = 1.0


@dataclass(slots=True)
class TaskRunResult(Generic[T]):
    champion: T
    champion_score: float
    path: list[str]
    report: RunReport
    raw: RunResult[T]

    @property
    def best(self) -> T:
        return self.champion


def _normalize_ops(operators: Sequence[QuickOperator[T] | Operator[T] | Callable[[T], T]] | Dict[str, Callable[[T], T]]) -> list[Operator[T]]:
    out: list[Operator[T]] = []
    if isinstance(operators, dict):
        for name, fn in operators.items():
            out.append(Operator(str(name), fn))
        return out

    for idx, item in enumerate(operators):
        if isinstance(item, Operator):
            out.append(item)
        elif isinstance(item, QuickOperator):
            out.append(Operator(item.name, item.fn, item.tags, item.cost))
        elif callable(item):
            name = getattr(item, "__name__", f"op_{idx}")
            out.append(Operator(name, item))
        else:
            raise TypeError(f"unsupported operator at index {idx}: {item!r}")
    return out


def optimize(
    *,
    initial: T,
    operators: Sequence[QuickOperator[T] | Operator[T] | Callable[[T], T]] | Dict[str, Callable[[T], T]],
    score: Callable[..., float],
    validate: Optional[Callable[[T], bool]] = None,
    cases: Optional[Sequence[Any]] = None,
    proof_cases: Optional[Sequence[Any]] = None,
    hidden_cases: Optional[Sequence[Any]] = None,
    counter_cases: Optional[Sequence[Any]] = None,
    name: str = "task",
    summarize: Optional[Callable[[T], str]] = None,
    classify: Optional[Callable[[T], str]] = None,
    pathology: Optional[Callable[[T, str], str]] = None,
    complexity: Optional[Callable[[T], int]] = None,
    serialize: Optional[Callable[[T], str]] = None,
    repro: Optional[Callable[[T], Any]] = None,
    edit_distance: Optional[Callable[[Optional[T], T], int]] = None,
    policy_hints: Optional[dict[str, dict[str, float]]] = None,
    attack: Optional[Callable[..., Sequence[Any]]] = None,
    shrink: Optional[Callable[..., Any]] = None,
    config: Optional[EngineConfig] = None,
) -> TaskRunResult[T]:
    del proof_cases, hidden_cases, summarize, classify, pathology, edit_distance, policy_hints
    cfg = config or EngineConfig()
    domain = CallableDomain(
        score_fn=score,
        validate_fn=validate,
        cases=cases,
        counter_cases=counter_cases,
        attack_fn=attack,
        shrink_fn=shrink,
        complexity_fn=complexity,
        serialize_fn=serialize,
        repro_fn=repro,
        target_score=cfg.target_score,
    )
    engine = ForgeEngine(domain, _normalize_ops(operators), cfg)
    result = engine.run(initial, mode="optimize")
    result.report.notes.append(f"task={name}")
    return TaskRunResult(result.champion, result.champion_score, result.path, result.report, result)


def repair(
    *,
    initial: T,
    operators: Sequence[QuickOperator[T] | Operator[T] | Callable[[T], T]] | Dict[str, Callable[[T], T]],
    score: Callable[..., float],
    validate: Callable[[T], bool],
    cases: Optional[Sequence[Any]] = None,
    proof_cases: Optional[Sequence[Any]] = None,
    hidden_cases: Optional[Sequence[Any]] = None,
    counter_cases: Optional[Sequence[Any]] = None,
    name: str = "task",
    summarize: Optional[Callable[[T], str]] = None,
    classify: Optional[Callable[[T], str]] = None,
    pathology: Optional[Callable[[T, str], str]] = None,
    complexity: Optional[Callable[[T], int]] = None,
    serialize: Optional[Callable[[T], str]] = None,
    repro: Optional[Callable[[T], Any]] = None,
    edit_distance: Optional[Callable[[Optional[T], T], int]] = None,
    policy_hints: Optional[dict[str, dict[str, float]]] = None,
    attack: Optional[Callable[..., Sequence[Any]]] = None,
    shrink: Optional[Callable[..., Any]] = None,
    config: Optional[EngineConfig] = None,
) -> TaskRunResult[T]:
    return optimize(
        initial=initial,
        operators=operators,
        score=score,
        validate=validate,
        cases=cases,
        proof_cases=proof_cases,
        hidden_cases=hidden_cases,
        counter_cases=counter_cases,
        name=name,
        summarize=summarize,
        classify=classify,
        pathology=pathology,
        complexity=complexity,
        serialize=serialize,
        repro=repro,
        edit_distance=edit_distance,
        policy_hints=policy_hints,
        attack=attack,
        shrink=shrink,
        config=config,
    )


def harden(
    *,
    initial: T,
    operators: Sequence[QuickOperator[T] | Operator[T] | Callable[[T], T]] | Dict[str, Callable[[T], T]],
    score: Callable[..., float],
    validate: Callable[[T], bool],
    cases: Optional[Sequence[Any]] = None,
    proof_cases: Optional[Sequence[Any]] = None,
    hidden_cases: Optional[Sequence[Any]] = None,
    counter_cases: Optional[Sequence[Any]] = None,
    name: str = "task",
    summarize: Optional[Callable[[T], str]] = None,
    classify: Optional[Callable[[T], str]] = None,
    pathology: Optional[Callable[[T, str], str]] = None,
    complexity: Optional[Callable[[T], int]] = None,
    serialize: Optional[Callable[[T], str]] = None,
    repro: Optional[Callable[[T], Any]] = None,
    edit_distance: Optional[Callable[[Optional[T], T], int]] = None,
    policy_hints: Optional[dict[str, dict[str, float]]] = None,
    attack: Optional[Callable[..., Sequence[Any]]] = None,
    shrink: Optional[Callable[..., Any]] = None,
    config: Optional[EngineConfig] = None,
) -> TaskRunResult[T]:
    # harden uses the same public repair API, but callers can enable CounterForge
    # through EngineConfig and provide attack/shrink hooks.
    return repair(
        initial=initial,
        operators=operators,
        score=score,
        validate=validate,
        cases=cases,
        proof_cases=proof_cases,
        hidden_cases=hidden_cases,
        counter_cases=counter_cases,
        name=name,
        summarize=summarize,
        classify=classify,
        pathology=pathology,
        complexity=complexity,
        serialize=serialize,
        repro=repro,
        edit_distance=edit_distance,
        policy_hints=policy_hints,
        attack=attack,
        shrink=shrink,
        config=config,
    )
