# EAF v2.3 StrategicForge

This is a sync-safe continuation of the modular EAF core.

It is intentionally versioned as a new artifact so it does not overwrite work from a desynced device.

## Run tests

```bash
python -m pytest -q
```

## Run benchmarks

```bash
python -m eaf.benchmarks.runner --suite smoke
python -m eaf.benchmarks.runner --suite fast --json
python -m eaf.benchmarks.runner --suite strategic --json
```

## Public API

```python
from eaf import EngineConfig, optimize

result = optimize(
    initial=1,
    operators={"inc": lambda x: x + 1, "dbl": lambda x: x * 2},
    score=lambda x: -abs(42 - x),
    config=EngineConfig(max_depth=6, target_score=0),
)

print(result.champion)
print(result.path)
print(result.report.evaluations)
print(result.report.learned_macros)
```

## What changed from v2.2

- Added context-aware UCB-style operator ranking.
- Added context operator telemetry in `report.context_operator_stats`.
- Added Pareto-style beam retention across scalar score, complexity, path length, and novelty.
- Added deterministic default novelty scoring for generic domains.
- Added run-local macro mining and promotion into `report.learned_macros`.
- Added strategic telemetry in `report.strategic_events`.
- Added the `strategic` benchmark suite.

## Important sync warning

This artifact still cannot include material from an unavailable `eaf_v2_rescue.zip`. Treat this as the safe v2.3 branch. Compare before merging on the synced device.
