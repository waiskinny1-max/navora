from eaf import EngineConfig, optimize
from eaf.benchmarks.suite import macro_mining_pressure, temporary_regression_bridge


def test_temporary_regression_bridge_passes_with_pareto_retention():
    result = temporary_regression_bridge()
    assert result.passed
    assert result.champion == ("done", 50)


def test_macro_mining_promotes_at_least_one_macro():
    result = macro_mining_pressure()
    assert result.passed


def test_contextual_operator_stats_are_reported():
    result = optimize(
        initial=1,
        operators={"inc": lambda x: x + 1, "dbl": lambda x: x * 2},
        score=lambda x: -abs(8 - x),
        config=EngineConfig(max_depth=3, beam_width=4, target_score=0, context_operator_ranking=True),
    )
    assert result.champion == 8
    assert result.report.context_operator_stats
