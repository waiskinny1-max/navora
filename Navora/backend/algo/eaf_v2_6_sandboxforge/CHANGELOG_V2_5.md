# EAF v2.5 — CounterForge

This version keeps the v2.4 memory layer and adds an opt-in adversarial hardening loop.

## Added

- `counterforge_enabled` and related `EngineConfig` controls.
- Domain hooks for adversarial counter-case generation:
  - `generate_counter_cases(...)`
  - `shrink_counter_case(...)`
  - `add_counter_cases(...)`
  - `cache_token()` for cache-safe scoring changes.
- `CallableDomain` support for:
  - initial `counter_cases`
  - dynamic counter-cases
  - `attack` callback
  - `shrink` callback
- CounterForge telemetry on `RunReport`:
  - attacks
  - cases found/added/shrunk
  - repair attempts
  - successful repairs
  - event log
- CounterForge autorepair: after new cases are added, the engine re-evaluates the champion and performs bounded repair search.
- New benchmark suite: `counterforge`.
- New test: `tests/test_counterforge.py`.

## Verified behavior

The new benchmark `counterforge_abs_repair` creates a champion that is perfect on visible positive cases but fails hidden negative cases. CounterForge finds the negative cases, shrinks them, adds them to scoring, and repairs the champion by switching to abs-mode.

## Compatibility

CounterForge is opt-in. Existing smoke, fast, strategic, and memory behavior remains compatible.
