# Migration Notes

## What this package does not do

It does not claim to be the newest rescue build. The rescue zip was not available in this session.

It does not mutate your old monolithic file.

It does not delete, rename, or replace anything.

## Recommended merge path

If your local machine has `eaf_v2_rescue.zip`, extract both trees side by side:

```bash
unzip eaf_v2_rescue.zip -d rescue_tree
unzip eaf_v2_1_syncsafe_core.zip -d syncsafe_tree
```

Then compare:

```bash
diff -ru rescue_tree syncsafe_tree | less
```

Better:

```bash
git init merge-work
cd merge-work
cp -R ../rescue_tree/* .
git add . && git commit -m rescue-baseline
cp -R ../syncsafe_tree/eaf .
cp -R ../syncsafe_tree/examples .
cp -R ../syncsafe_tree/tests .
cp ../syncsafe_tree/*.md .
git diff
```

## Files most likely safe to copy

- `eaf/core/*`
- `eaf/api/*`
- `eaf/benchmarks/*`
- `examples/arithmetic_target.py`
- `tests/test_smoke.py`
- `ROADMAP_NEXT.md`

## Files to treat cautiously

Any local file that already exists in your rescue tree with substantial different content.

## Version naming

This package uses `v2.1` because prior context says `v2_rescue` already existed. It is intentionally named after that to avoid implying it replaces the rescue build.
