from eaf.benchmarks.suite import sandbox_containment


def test_process_sandbox_contains_hangs_and_crashes():
    result = sandbox_containment()
    assert result.passed
    assert result.champion == "good"
