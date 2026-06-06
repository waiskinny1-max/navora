# EAF v2.4 — Memory Forge

This release continues the safe forward branch from `eaf_v2_3_strategicforge.zip`.
It is not a merge of any unavailable/desynced rescue zip.

## Added

- Opt-in persistent JSON memory store.
- Skill-bank macro reuse across runs.
- Operator priors loaded from previous run telemetry.
- Anti-pattern memory for failing macro sequences.
- Motif edge accounting from successful/retained paths.
- Memory promotion thresholds in `EngineConfig`.
- Memory telemetry on `RunReport`.
- `memory` benchmark suite.
- Regression test proving that a second run solves a task using a macro learned by a prior run.

## New config fields

- `memory_enabled`
- `memory_path`
- `memory_task`
- `memory_autoload`
- `memory_autosave`
- `memory_macro_top_k`
- `memory_operator_prior_weight`
- `memory_macro_bonus`
- `memory_antipattern_penalty`
- `memory_min_macro_tries`
- `memory_min_macro_success_rate`
- `memory_min_macro_mean_gain`
- `memory_antipattern_failure_rate`
- `memory_motif_enabled`

## New report fields

- `memory_path`
- `memory_loaded_skills`
- `memory_saved_skills`
- `memory_loaded_antipatterns`
- `memory_saved_antipatterns`
- `memory_operator_priors`
- `memory_motif_edges`
- `memory_events`

## Verification performed

```bash
python -m pytest -q
python -m eaf.benchmarks.runner --suite smoke
python -m eaf.benchmarks.runner --suite fast --json
python -m eaf.benchmarks.runner --suite strategic --json
python -m eaf.benchmarks.runner --suite memory --json
```

Observed result:

```text
10 passed
memory suite passed, including persistent_macro_reuse
```
