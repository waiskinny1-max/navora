# EAF v2.2 FastForge

This version continues from the sync-safe core and implements the roadmap's v21 speed layer.

## Added

- Bounded deterministic LRU evaluation cache.
- Batch-level duplicate collapse before expensive scoring.
- Cheap validation gate before full domain evaluation.
- Threaded batch evaluator with safe fallback.
- Timeout accounting for parallel batches.
- Extra evaluator telemetry: cache hits/misses, duplicate collapse count, cheap invalid pruning, timeout pruning, parallel/sequential batch counts, eval seconds.
- New benchmark suite: `fast`.

## Preserved

- Public API: `optimize`, `repair`, `harden`.
- Sync-safe folder strategy. This zip does not overwrite the prior rescue/core artifacts.

## Known limits

- Threaded timeouts cannot forcibly kill already-running Python bytecode. A true hard sandbox requires a later process/subprocess evaluator.
- This version still does not include any unavailable `eaf_v2_rescue.zip` material from the desynced device.
