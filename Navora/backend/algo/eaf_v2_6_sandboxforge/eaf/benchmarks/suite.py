from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from eaf import EngineConfig, optimize


@dataclass(slots=True)
class BenchmarkResult:
    name: str
    champion: Any
    score: float
    path: list[str]
    evaluations: int
    passed: bool


def arithmetic_bridge() -> BenchmarkResult:
    # Starting at 1, target is 42. The macro lookahead should discover useful
    # sequences faster than one-step-only search.
    target = 42

    def score(x: int) -> float:
        return -abs(target - x)

    ops = {
        "inc": lambda x: x + 1,
        "dec": lambda x: x - 1,
        "dbl": lambda x: x * 2,
        "half_floor": lambda x: x // 2,
        "plus_five": lambda x: x + 5,
    }

    cfg = EngineConfig(max_depth=6, beam_width=8, seq_depth=2, seq_lookahead_width=5, target_score=0)
    result = optimize(initial=1, operators=ops, score=score, config=cfg, name="arithmetic_bridge")
    return BenchmarkResult(
        name="arithmetic_bridge",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=result.champion == target,
    )


def string_repair() -> BenchmarkResult:
    target = "forge"

    def score(s: str) -> float:
        matches = sum(1 for a, b in zip(s, target) if a == b)
        return matches - abs(len(s) - len(target))

    def replace_at(i: int, ch: str):
        def op(s: str) -> str:
            if i >= len(s):
                return s + ch
            return s[:i] + ch + s[i + 1 :]
        return op

    ops = {f"set_{i}_{ch}": replace_at(i, ch) for i, ch in enumerate(target)}
    ops["trim"] = lambda s: s[: len(target)]
    ops["append_e"] = lambda s: s + "e"

    cfg = EngineConfig(max_depth=5, beam_width=10, seq_depth=2, seq_lookahead_width=6, target_score=len(target))
    result = optimize(initial="xxxxx", operators=ops, score=score, validate=lambda s: len(s) <= 8, config=cfg, name="string_repair")
    return BenchmarkResult(
        name="string_repair",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=result.champion == target,
    )


def duplicate_pressure() -> BenchmarkResult:
    target = 16

    def score(x: int) -> float:
        return -abs(target - x)

    # Several operators intentionally produce the same output. v2.2 should
    # collapse duplicate batch evaluations instead of paying for each clone.
    ops = {
        "plus1_a": lambda x: x + 1,
        "plus1_b": lambda x: x + 1,
        "plus1_c": lambda x: x + 1,
        "dbl_a": lambda x: x * 2,
        "dbl_b": lambda x: x * 2,
        "minus1": lambda x: x - 1,
    }

    cfg = EngineConfig(max_depth=5, beam_width=8, seq_depth=2, seq_lookahead_width=6, target_score=0, batch_deduplicate=True)
    result = optimize(initial=1, operators=ops, score=score, config=cfg, name="duplicate_pressure")
    return BenchmarkResult(
        name="duplicate_pressure",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=result.champion == target and result.report.duplicates_pruned + result.report.batch_duplicates_collapsed > 0,
    )


def cheap_validation_gate() -> BenchmarkResult:
    target = 20

    def score(x: int) -> float:
        return -abs(target - x)

    ops = {
        "inc": lambda x: x + 1,
        "dbl": lambda x: x * 2,
        "explode": lambda x: x + 10_000,
    }

    cfg = EngineConfig(max_depth=5, beam_width=8, seq_depth=2, seq_lookahead_width=3, target_score=0, cheap_validate_before_eval=True)
    result = optimize(initial=1, operators=ops, score=score, validate=lambda x: -100 <= x <= 100, config=cfg, name="cheap_validation_gate")
    return BenchmarkResult(
        name="cheap_validation_gate",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=result.report.cheap_invalid_pruned > 0 and result.champion == target,
    )


SUITES = {
    "smoke": [arithmetic_bridge, string_repair],
    "fast": [arithmetic_bridge, string_repair, duplicate_pressure, cheap_validation_gate],
}


def temporary_regression_bridge() -> BenchmarkResult:
    """A small trap where the winning path requires keeping a worse setup state.

    Pure scalar sorting with a narrow beam tends to retain the immediate +score
    candidates and drop the setup. The Pareto beam keeps a low-complexity setup
    lineage long enough for the conditional finisher to fire.
    """
    target = 50

    State = tuple[str, int]

    def score(state: State) -> float:
        return -abs(target - state[1])

    def complexity(state: State) -> int:
        # Make the setup state structurally cheap so Pareto retention has a
        # principled reason to keep it despite temporary scalar damage.
        return 0 if state[0] == "setup" else 10

    def greedy_plus(state: State) -> State:
        return (state[0], state[1] + 4)

    def greedy_plus_small(state: State) -> State:
        return (state[0], state[1] + 1)

    def setup(state: State) -> State:
        return ("setup", -abs(state[1]))

    def finish(state: State) -> State:
        if state[0] == "setup":
            return ("done", target)
        return state

    ops = {
        "greedy_plus": greedy_plus,
        "greedy_plus_small": greedy_plus_small,
        "setup": setup,
        "finish_if_setup": finish,
        "noop": lambda s: s,
    }

    cfg = EngineConfig(
        max_depth=2,
        beam_width=3,
        beam_adapt_max=3,
        seq_depth=1,
        target_score=0,
        pareto_enabled=True,
        pareto_min_fraction=0.67,
        keep_per_novelty=4,
    )
    result = optimize(initial=("normal", 10), operators=ops, score=score, complexity=complexity, config=cfg, name="temporary_regression_bridge")
    return BenchmarkResult(
        name="temporary_regression_bridge",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=result.champion == ("done", target) and result.report.pareto_frontier_count > 0,
    )


def macro_mining_pressure() -> BenchmarkResult:
    """Confirm useful two-step sequences are promoted into run-local macros."""
    target = 128

    def score(x: int) -> float:
        return -abs(target - x)

    ops = {
        "dbl": lambda x: x * 2,
        "inc": lambda x: x + 1,
        "dec": lambda x: x - 1,
        "plus_three": lambda x: x + 3,
        "noop": lambda x: x,
    }

    cfg = EngineConfig(
        max_depth=4,
        beam_width=6,
        seq_depth=2,
        seq_lookahead_width=5,
        early_stop_if_perfect=False,
        macro_mining_enabled=True,
        macro_min_tries=2,
        macro_min_success_rate=0.25,
        target_score=0,
    )
    result = optimize(initial=1, operators=ops, score=score, config=cfg, name="macro_mining_pressure")
    return BenchmarkResult(
        name="macro_mining_pressure",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=bool(result.report.learned_macros) and bool(result.report.macro_stats),
    )


# Extend suite registry after defining strategic benchmarks.
SUITES["strategic"] = [
    arithmetic_bridge,
    string_repair,
    duplicate_pressure,
    cheap_validation_gate,
    temporary_regression_bridge,
    macro_mining_pressure,
]


def persistent_macro_reuse() -> BenchmarkResult:
    """Prove v2.4 memory changes a later run, not just the report.

    First run: two-step lookahead discovers and stores unlock+finish.
    Second run: lookahead is disabled, depth is shallow, and the only way to
    solve is by loading that stored macro from the JSON skill bank.
    """
    import tempfile
    from pathlib import Path

    State = tuple[str, int]

    def score(state: State) -> float:
        return 100.0 if state == ("done", 10) else -abs(10 - state[1])

    def unlock(state: State) -> State:
        return ("open", state[1] - 20)

    def finish(state: State) -> State:
        if state[0] == "open":
            return ("done", 10)
        return state

    ops = {
        "nudge": lambda s: (s[0], s[1] + 1),
        "unlock": unlock,
        "finish": finish,
        "noop": lambda s: s,
    }

    with tempfile.TemporaryDirectory() as tmp:
        memory_path = str(Path(tmp) / "memory.json")
        teaching_cfg = EngineConfig(
            max_depth=1,
            beam_width=4,
            seq_depth=2,
            seq_lookahead_width=4,
            target_score=100,
            memory_enabled=True,
            memory_path=memory_path,
            memory_task="persistent_macro_reuse",
            macro_min_tries=1,
            macro_min_success_rate=0.0,
            memory_min_macro_tries=1,
            memory_min_macro_success_rate=0.0,
        )
        teaching = optimize(initial=("locked", 0), operators=ops, score=score, config=teaching_cfg, name="persistent_macro_reuse_teach")

        reuse_cfg = EngineConfig(
            max_depth=1,
            beam_width=4,
            seq_depth=1,
            seq_lookahead_width=0,
            target_score=100,
            memory_enabled=True,
            memory_path=memory_path,
            memory_task="persistent_macro_reuse",
            memory_macro_top_k=8,
        )
        reused = optimize(initial=("locked", 0), operators=ops, score=score, config=reuse_cfg, name="persistent_macro_reuse_apply")

    return BenchmarkResult(
        name="persistent_macro_reuse",
        champion=reused.champion,
        score=reused.champion_score,
        path=reused.path,
        evaluations=reused.report.evaluations,
        passed=(
            teaching.champion == ("done", 10)
            and teaching.report.memory_saved_skills > 0
            and reused.champion == ("done", 10)
            and reused.report.memory_loaded_skills > 0
            and any("unlock+finish" in step for step in reused.path)
        ),
    )


SUITES["memory"] = [
    arithmetic_bridge,
    string_repair,
    duplicate_pressure,
    cheap_validation_gate,
    temporary_regression_bridge,
    macro_mining_pressure,
    persistent_macro_reuse,
]


def counterforge_abs_repair() -> BenchmarkResult:
    """Champion is perfect on visible positive cases but fails hidden negatives.

    CounterForge attacks the champion with negative inputs, adds those cases to
    scoring, and repairs the candidate by switching from identity to abs mode.
    """

    Candidate = tuple[str, int]

    def predict(candidate: Candidate, x: int) -> int:
        mode, scale = candidate
        if mode == "abs":
            return scale * abs(x)
        return scale * x

    def score(candidate: Candidate, x: int) -> float:
        return -abs(predict(candidate, x) - abs(x))

    def attack(candidate: Candidate, _records, _rng, budget: int) -> list[int]:
        # If the champion already handles negative inputs, no attack is found.
        probes = [-1, -2, -3, -5, -8, -13][: max(1, budget)]
        return [x for x in probes if score(candidate, x) < 0]

    def shrink(_candidate: Candidate, case: int) -> int:
        # Minimal negative case is enough to expose the identity bug.
        return -1 if case < 0 else case

    ops = {
        "enable_abs": lambda c: ("abs", c[1]),
        "identity": lambda c: ("identity", c[1]),
        "inc_scale": lambda c: (c[0], c[1] + 1),
        "dec_scale": lambda c: (c[0], max(1, c[1] - 1)),
        "noop": lambda c: c,
    }

    cfg = EngineConfig(
        max_depth=1,
        beam_width=4,
        seq_depth=1,
        seq_lookahead_width=0,
        target_score=0,
        counterforge_enabled=True,
        counterforge_rounds=2,
        counterforge_attack_budget=6,
        counterforge_max_cases_per_round=4,
        counterforge_repair_depth=1,
        counterforge_repair_beam=6,
    )
    result = optimize(
        initial=("identity", 1),
        operators=ops,
        score=score,
        cases=[1, 2, 3, 5],
        attack=attack,
        shrink=shrink,
        config=cfg,
        name="counterforge_abs_repair",
    )
    return BenchmarkResult(
        name="counterforge_abs_repair",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=(
            result.champion == ("abs", 1)
            and result.report.counter_cases_found > 0
            and result.report.counter_cases_added > 0
            and result.report.counter_cases_shrunk > 0
            and result.report.counter_repairs > 0
        ),
    )


SUITES["counterforge"] = [
    arithmetic_bridge,
    string_repair,
    duplicate_pressure,
    cheap_validation_gate,
    temporary_regression_bridge,
    macro_mining_pressure,
    persistent_macro_reuse,
    counterforge_abs_repair,
]


# v2.6 SandboxForge benchmark helpers. These are intentionally module-level so
# the process sandbox can evaluate them without relying on closures/lambdas.
def _sandbox_score(candidate: str) -> float:
    import os
    import time

    if candidate == "hang":
        time.sleep(2.0)
        return -999.0
    if candidate == "die":
        os._exit(13)
    if candidate == "crash":
        raise RuntimeError("intentional sandbox crash")
    if candidate == "good":
        return 10.0
    return 0.0


def _sandbox_repro(candidate: str) -> str:
    return f"candidate={candidate}"


def _to_hang(_candidate: str) -> str:
    return "hang"


def _to_die(_candidate: str) -> str:
    return "die"


def _to_crash(_candidate: str) -> str:
    return "crash"


def _to_good(_candidate: str) -> str:
    return "good"


def _to_bad(_candidate: str) -> str:
    return "bad"


def sandbox_containment() -> BenchmarkResult:
    """Prove process isolation contains hangs and child crashes.

    The engine should still promote the valid candidate even when sibling
    candidates time out or terminate their worker process.
    """
    ops = {
        "hang": _to_hang,
        "die": _to_die,
        "crash": _to_crash,
        "good": _to_good,
        "bad": _to_bad,
    }
    cfg = EngineConfig(
        max_depth=1,
        beam_width=4,
        seq_depth=1,
        seq_lookahead_width=0,
        target_score=10,
        parallel_eval=True,
        evaluator_backend="process",
        max_workers=5,
        timeout_seconds=0.15,
        sandbox_memory_mb=None,
    )
    result = optimize(
        initial="root",
        operators=ops,
        score=_sandbox_score,
        repro=_sandbox_repro,
        config=cfg,
        name="sandbox_containment",
    )
    return BenchmarkResult(
        name="sandbox_containment",
        champion=result.champion,
        score=result.champion_score,
        path=result.path,
        evaluations=result.report.evaluations,
        passed=(
            result.champion == "good"
            and result.report.process_batches > 0
            and result.report.sandbox_timeouts > 0
            and result.report.sandbox_kills > 0
            and result.report.sandbox_crashes > 0
            and len(result.report.sandbox_repros) >= 2
        ),
    )


SUITES["sandbox"] = [
    arithmetic_bridge,
    string_repair,
    duplicate_pressure,
    cheap_validation_gate,
    temporary_regression_bridge,
    macro_mining_pressure,
    persistent_macro_reuse,
    counterforge_abs_repair,
    sandbox_containment,
]
