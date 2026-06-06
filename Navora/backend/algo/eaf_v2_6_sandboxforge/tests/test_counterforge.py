from eaf.benchmarks.suite import counterforge_abs_repair


def test_counterforge_abs_repair():
    result = counterforge_abs_repair()
    assert result.passed, result
