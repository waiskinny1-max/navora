# Changelog — v2.3 StrategicForge

## Added

- Context-aware operator ranking keyed by mode, depth, complexity bucket, novelty key, and local search state.
- UCB-style exploration/exploitation scoring for operators.
- Context operator telemetry via `RunReport.context_operator_stats`.
- Pareto-style candidate retention so the beam can preserve candidates that are structurally different, not merely immediately high-scoring.
- Default deterministic novelty signal in `Domain.novelty`.
- Run-local macro mining:
  - tracks two-step macro stats;
  - promotes repeatedly useful sequences;
  - reuses promoted macros later in the same run.
- Strategic benchmark suite:
  - `temporary_regression_bridge`;
  - `macro_mining_pressure`.

## Changed

- Engine version moved to `eaf-v2.3-strategicforge`.
- Champion selection now chooses the best scalar node from the retained beam, not necessarily the first retained diversity node.
- Benchmark registry now exposes `smoke`, `fast`, and `strategic` suites.

## Verified

```bash
python -m pytest -q
python -m eaf.benchmarks.runner --suite smoke
python -m eaf.benchmarks.runner --suite fast --json
python -m eaf.benchmarks.runner --suite strategic --json
```

Observed result: 9 tests passed. Smoke, fast, and strategic benchmarks passed.

## Known limitation

This is still not the full persistent-memory or CounterForge phase. Macro mining is run-local only. Persistent skill bank and anti-pattern memory belong to the next roadmap step.
