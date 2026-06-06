from eaf import EngineConfig, optimize
from eaf.benchmarks.suite import arithmetic_bridge, string_repair


def test_arithmetic_bridge_passes():
    result = arithmetic_bridge()
    assert result.passed
    assert result.champion == 42


def test_string_repair_passes():
    result = string_repair()
    assert result.passed
    assert result.champion == "forge"


def test_public_api_keeps_best_alias():
    result = optimize(
        initial=0,
        operators={"inc": lambda x: x + 1, "dbl": lambda x: x * 2},
        score=lambda x: -abs(4 - x),
        config=EngineConfig(max_depth=3, target_score=0),
    )
    assert result.best == result.champion
    assert result.champion == 4
