# EAF v2.6 — SandboxForge

This release continues the clean forward branch from `eaf_v2_5_counterforge.zip`.
It keeps the public `eaf` API stable while adding a process-isolated evaluation
backend for crash-prone or hanging candidate evaluation.

## Added

- `evaluator_backend="process"` for process-isolated candidate evaluation.
- Hard timeout handling for candidate evaluation through child-process termination.
- Best-effort POSIX memory / CPU resource-limit hooks.
- Sandbox telemetry on `RunReport`:
  - `process_batches`
  - `sandbox_timeouts`
  - `sandbox_kills`
  - `sandbox_crashes`
  - `sandbox_repros`
- Domain-level `repro_hint(candidate)` hook.
- Public API `repro=` callback for compact minimal-repro reporting.
- `sandbox` benchmark suite.

## Why this matters

Thread timeouts cannot safely stop CPU-bound Python. A candidate can hang the
worker even if the engine marks it as timed out. The process backend gives the
engine a real containment boundary: failed candidates can be terminated while the
run continues.

## New config fields

```python
EngineConfig(
    parallel_eval=True,
    evaluator_backend="process",
    timeout_seconds=0.25,
    max_workers=8,
    sandbox_memory_mb=256,
    sandbox_cpu_seconds=None,
    sandbox_start_method=None,
    sandbox_repro_max_chars=240,
)
```

## Verification

Executed successfully during packaging:

```bash
python -m pytest -q
python -m eaf.benchmarks.runner --suite smoke
python -m eaf.benchmarks.runner --suite fast --json
python -m eaf.benchmarks.runner --suite strategic --json
python -m eaf.benchmarks.runner --suite memory --json
python -m eaf.benchmarks.runner --suite counterforge --json
python -m eaf.benchmarks.runner --suite sandbox --json
```

Observed result: 12 tests passed and all benchmark suites passed.

## Limitations

- The process backend is intentionally slower than thread/sequential evaluation.
  Use it for untrusted, hanging, crash-prone, or expensive candidates where
  containment matters more than raw throughput.
- Resource limits are best-effort and platform dependent.
- This is still not a merge with the unavailable/desynced `eaf_v2_rescue.zip`.
