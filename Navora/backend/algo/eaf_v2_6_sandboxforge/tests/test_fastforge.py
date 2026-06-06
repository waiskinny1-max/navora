from eaf import EngineConfig, optimize
from eaf.benchmarks.suite import cheap_validation_gate, duplicate_pressure


def test_duplicate_pressure_passes_and_prunes():
    result = duplicate_pressure()
    assert result.passed
    assert result.champion == 16


def test_cheap_validation_gate_prunes_invalid_candidates():
    result = cheap_validation_gate()
    assert result.passed


def test_batch_duplicate_collapse_limits_score_calls():
    calls = {"n": 0}

    def score(x: int) -> float:
        calls["n"] += 1
        return -abs(8 - x)

    ops = {
        "same_a": lambda x: x + 1,
        "same_b": lambda x: x + 1,
        "same_c": lambda x: x + 1,
        "dbl": lambda x: x * 2,
    }
    result = optimize(
        initial=1,
        operators=ops,
        score=score,
        config=EngineConfig(max_depth=3, beam_width=8, seq_depth=2, seq_lookahead_width=4, target_score=0, batch_deduplicate=True),
    )
    assert result.champion == 8
    assert result.report.duplicates_pruned + result.report.batch_duplicates_collapsed > 0
    assert calls["n"] == result.report.evaluations
