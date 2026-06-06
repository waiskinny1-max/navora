from __future__ import annotations

from eaf.benchmarks.suite import persistent_macro_reuse


def test_persistent_macro_reuse() -> None:
    result = persistent_macro_reuse()
    assert result.passed, result
