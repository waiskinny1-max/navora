#!/usr/bin/env python3
"""
Navora Algorithm Runner - bridges Node.js backend to the eaf evolution engine.
Reads JSON task from stdin, outputs JSON result to stdout.
"""
import json
import sys
import os
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'algo', 'eaf_v2_6_sandboxforge'))

from eaf import EngineConfig, optimize
from eaf.benchmarks.suite import SUITES


def run_arithmetic(params):
    target = params.get('target', 42)
    initial = params.get('initial', 1)
    cfg_overrides = params.get('config', {})

    def score(x):
        return -abs(target - x)

    operators = {
        "inc": lambda x: x + 1,
        "dec": lambda x: x - 1,
        "dbl": lambda x: x * 2,
        "half_floor": lambda x: x // 2,
        "plus_five": lambda x: x + 5,
    }

    cfg = EngineConfig(
        max_depth=cfg_overrides.get('max_depth', 6),
        beam_width=cfg_overrides.get('beam_width', 8),
        seq_depth=cfg_overrides.get('seq_depth', 2),
        seq_lookahead_width=cfg_overrides.get('seq_lookahead_width', 5),
        target_score=cfg_overrides.get('target_score', 0),
        parallel_eval=cfg_overrides.get('parallel_eval', False),
        cache_enabled=cfg_overrides.get('cache_enabled', True),
        pareto_enabled=cfg_overrides.get('pareto_enabled', True),
        macro_mining_enabled=cfg_overrides.get('macro_mining_enabled', True),
        counterforge_enabled=cfg_overrides.get('counterforge_enabled', False),
        early_stop_if_perfect=cfg_overrides.get('early_stop_if_perfect', True),
        seed=cfg_overrides.get('seed', 19),
        neural_enabled=cfg_overrides.get('neural_enabled', False),
        neural_embedding_dim=cfg_overrides.get('neural_embedding_dim', 64),
        neural_hidden_dim=cfg_overrides.get('neural_hidden_dim', 128),
        neural_num_hidden_layers=cfg_overrides.get('neural_num_hidden_layers', 2),
        neural_lr=cfg_overrides.get('neural_lr', 1e-3),
        neural_weight_decay=cfg_overrides.get('neural_weight_decay', 1e-5),
        neural_temperature=cfg_overrides.get('neural_temperature', 0.5),
        neural_train_interval=cfg_overrides.get('neural_train_interval', 50),
        neural_train_batch_size=cfg_overrides.get('neural_train_batch_size', 128),
        neural_train_steps_per_interval=cfg_overrides.get('neural_train_steps_per_interval', 3),
        neural_buffer_size=cfg_overrides.get('neural_buffer_size', 2000),
        neural_buffer_warmup=cfg_overrides.get('neural_buffer_warmup', 200),
        neural_fuzzy_dedup_threshold=cfg_overrides.get('neural_fuzzy_dedup_threshold', 0.92),
        neural_diversity_strength=cfg_overrides.get('neural_diversity_strength', 1.0),
        neural_context_bucket_resolution=cfg_overrides.get('neural_context_bucket_resolution', 8),
        neural_novelty_weight=cfg_overrides.get('neural_novelty_weight', 0.05),
        neural_embedding_novelty_decay=cfg_overrides.get('neural_embedding_novelty_decay', 0.995),
    )

    result = optimize(initial=initial, operators=operators, score=score, config=cfg, name="arithmetic")
    return _serialize(result, target)


def run_string(params):
    target = params.get('target', 'forge')
    initial = params.get('initial', 'xxxxx')
    cfg_overrides = params.get('config', {})

    def score(s):
        matches = sum(1 for a, b in zip(s, target) if a == b)
        return matches - abs(len(s) - len(target))

    def replace_at(i, ch):
        def op(s):
            if i >= len(s):
                return s + ch
            return s[:i] + ch + s[i + 1:]
        return op

    operators = {f"set_{i}_{ch}": replace_at(i, ch) for i, ch in enumerate(target)}
    operators["trim"] = lambda s: s[:len(target)]
    operators["append_e"] = lambda s: s + "e"

    cfg = EngineConfig(
        max_depth=cfg_overrides.get('max_depth', 5),
        beam_width=cfg_overrides.get('beam_width', 10),
        seq_depth=cfg_overrides.get('seq_depth', 2),
        seq_lookahead_width=cfg_overrides.get('seq_lookahead_width', 6),
        target_score=cfg_overrides.get('target_score', len(target)),
        early_stop_if_perfect=cfg_overrides.get('early_stop_if_perfect', True),
        seed=cfg_overrides.get('seed', 19),
        neural_enabled=cfg_overrides.get('neural_enabled', False),
        neural_embedding_dim=cfg_overrides.get('neural_embedding_dim', 64),
        neural_hidden_dim=cfg_overrides.get('neural_hidden_dim', 128),
        neural_num_hidden_layers=cfg_overrides.get('neural_num_hidden_layers', 2),
        neural_lr=cfg_overrides.get('neural_lr', 1e-3),
        neural_weight_decay=cfg_overrides.get('neural_weight_decay', 1e-5),
        neural_temperature=cfg_overrides.get('neural_temperature', 0.5),
        neural_train_interval=cfg_overrides.get('neural_train_interval', 50),
        neural_train_batch_size=cfg_overrides.get('neural_train_batch_size', 128),
        neural_train_steps_per_interval=cfg_overrides.get('neural_train_steps_per_interval', 3),
        neural_buffer_size=cfg_overrides.get('neural_buffer_size', 2000),
        neural_buffer_warmup=cfg_overrides.get('neural_buffer_warmup', 200),
        neural_fuzzy_dedup_threshold=cfg_overrides.get('neural_fuzzy_dedup_threshold', 0.92),
        neural_diversity_strength=cfg_overrides.get('neural_diversity_strength', 1.0),
        neural_context_bucket_resolution=cfg_overrides.get('neural_context_bucket_resolution', 8),
        neural_novelty_weight=cfg_overrides.get('neural_novelty_weight', 0.05),
        neural_embedding_novelty_decay=cfg_overrides.get('neural_embedding_novelty_decay', 0.995),
    )

    result = optimize(initial=initial, operators=operators, score=score,
                      validate=lambda s: len(s) <= 8, config=cfg, name="string_repair")
    return _serialize(result, target)


def run_counterforge(params):
    cfg_overrides = params.get('config', {})

    Candidate = tuple[str, int]

    def predict(candidate, x):
        mode, scale = candidate
        if mode == "abs":
            return scale * abs(x)
        return scale * x

    def score(candidate, x):
        return -abs(predict(candidate, x) - abs(x))

    def attack(candidate, _records, _rng, budget):
        probes = [-1, -2, -3, -5, -8, -13][:max(1, budget)]
        return [x for x in probes if score(candidate, x) < 0]

    def shrink(_candidate, case):
        return -1 if case < 0 else case

    operators = {
        "enable_abs": lambda c: ("abs", c[1]),
        "identity": lambda c: ("identity", c[1]),
        "inc_scale": lambda c: (c[0], c[1] + 1),
        "dec_scale": lambda c: (c[0], max(1, c[1] - 1)),
        "noop": lambda c: c,
    }

    cfg = EngineConfig(
        max_depth=cfg_overrides.get('max_depth', 1),
        beam_width=cfg_overrides.get('beam_width', 4),
        seq_depth=cfg_overrides.get('seq_depth', 1),
        seq_lookahead_width=cfg_overrides.get('seq_lookahead_width', 0),
        target_score=cfg_overrides.get('target_score', 0),
        counterforge_enabled=True,
        counterforge_rounds=cfg_overrides.get('counterforge_rounds', 2),
        counterforge_attack_budget=cfg_overrides.get('counterforge_attack_budget', 6),
        counterforge_max_cases_per_round=cfg_overrides.get('counterforge_max_cases_per_round', 4),
        counterforge_repair_depth=cfg_overrides.get('counterforge_repair_depth', 1),
        counterforge_repair_beam=cfg_overrides.get('counterforge_repair_beam', 6),
        seed=cfg_overrides.get('seed', 19),
        neural_enabled=cfg_overrides.get('neural_enabled', False),
        neural_embedding_dim=cfg_overrides.get('neural_embedding_dim', 64),
        neural_hidden_dim=cfg_overrides.get('neural_hidden_dim', 128),
        neural_num_hidden_layers=cfg_overrides.get('neural_num_hidden_layers', 2),
        neural_lr=cfg_overrides.get('neural_lr', 1e-3),
        neural_weight_decay=cfg_overrides.get('neural_weight_decay', 1e-5),
        neural_temperature=cfg_overrides.get('neural_temperature', 0.5),
        neural_train_interval=cfg_overrides.get('neural_train_interval', 50),
        neural_train_batch_size=cfg_overrides.get('neural_train_batch_size', 128),
        neural_train_steps_per_interval=cfg_overrides.get('neural_train_steps_per_interval', 3),
        neural_buffer_size=cfg_overrides.get('neural_buffer_size', 2000),
        neural_buffer_warmup=cfg_overrides.get('neural_buffer_warmup', 200),
        neural_fuzzy_dedup_threshold=cfg_overrides.get('neural_fuzzy_dedup_threshold', 0.92),
        neural_diversity_strength=cfg_overrides.get('neural_diversity_strength', 1.0),
        neural_context_bucket_resolution=cfg_overrides.get('neural_context_bucket_resolution', 8),
        neural_novelty_weight=cfg_overrides.get('neural_novelty_weight', 0.05),
        neural_embedding_novelty_decay=cfg_overrides.get('neural_embedding_novelty_decay', 0.995),
    )

    result = optimize(
        initial=("identity", 1),
        operators=operators,
        score=score,
        cases=[1, 2, 3, 5],
        attack=attack,
        shrink=shrink,
        config=cfg,
        name="counterforge_abs_repair",
    )
    return _serialize(result, ("abs", 1))


def run_benchmark_suite(params):
    suite_name = params.get('suite', 'smoke')
    suite = SUITES.get(suite_name)
    if not suite:
        return {"error": f"Unknown suite '{suite_name}'. Available: {list(SUITES.keys())}"}

    results = []
    for bench_fn in suite:
        try:
            bench_result = bench_fn()
            results.append({
                'name': bench_result.name,
                'champion': _safe(bench_result.champion),
                'score': bench_result.score,
                'path': bench_result.path,
                'evaluations': bench_result.evaluations,
                'passed': bench_result.passed,
            })
        except Exception as e:
            results.append({
                'name': bench_fn.__name__,
                'error': str(e),
                'passed': False,
            })

    passed = all(r.get('passed', False) for r in results)
    return {'suite': suite_name, 'results': results, 'passed': passed, 'total': len(results)}


def run_evolve(params):
    task_type = params.get('task', 'arithmetic')

    if task_type == 'arithmetic':
        return run_arithmetic(params)
    elif task_type == 'string':
        return run_string(params)
    elif task_type == 'counterforge':
        return run_counterforge(params)
    elif task_type == 'benchmark':
        return run_benchmark_suite(params)
    else:
        return {"error": f"Unknown task type '{task_type}'"}


def _serialize(result, target=None):
    reached = False
    if target is not None:
        if isinstance(target, (int, float)):
            reached = result.champion == target
        elif isinstance(target, str):
            reached = result.champion == target
        elif isinstance(target, tuple):
            reached = result.champion == target

    path_str = ' → '.join(result.path) if result.path else '(root)'

    return {
        'champion': _safe(result.champion),
        'champion_score': _safe(result.champion_score),
        'path': result.path,
        'path_str': path_str,
        'evaluations': result.report.evaluations,
        'eval_seconds': result.report.eval_seconds,
        'cache_hits': result.report.cache_hits,
        'cache_misses': result.report.cache_misses,
        'duplicates_pruned': result.report.duplicates_pruned,
        'invalid_pruned': result.report.invalid_pruned,
        'batch_duplicates_collapsed': result.report.batch_duplicates_collapsed,
        'cheap_invalid_pruned': result.report.cheap_invalid_pruned,
        'exceptions': result.report.exceptions,
        'macro_children': result.report.macro_children,
        'expanded_children': result.report.expanded_children,
        'adaptive_beam_events': result.report.adaptive_beam_events,
        'pareto_frontier_count': result.report.pareto_frontier_count,
        'depth_best': result.report.depth_best,
        'operator_stats': dict(result.report.operator_stats),
        'macro_stats': dict(result.report.macro_stats),
        'learned_macros': {k: list(v) for k, v in result.report.learned_macros.items()},
        'counterforge_enabled': result.report.counterforge_enabled,
        'counterforge_rounds': result.report.counterforge_rounds,
        'counter_cases_found': result.report.counter_cases_found,
        'counter_cases_added': result.report.counter_cases_added,
        'counter_cases_shrunk': result.report.counter_cases_shrunk,
        'counter_repair_attempts': result.report.counter_repair_attempts,
        'counter_repairs': result.report.counter_repairs,
        'counter_resisted_rounds': result.report.counter_resisted_rounds,
        'counter_events': result.report.counter_events,
        'pareto_frontier_buckets': dict(result.report.pareto_frontier_buckets),
        'strategic_events': result.report.strategic_events,
        'reached_target': reached,
    }


def _safe(val):
    if isinstance(val, float) and (val != val or val == float('inf') or val == float('-inf')):
        return str(val)
    try:
        json.dumps(val)
        return val
    except (TypeError, OverflowError):
        return str(val)


if __name__ == '__main__':
    try:
        raw = sys.stdin.read()
        params = json.loads(raw) if raw.strip() else {}
        start = time.time()
        result = run_evolve(params)
        elapsed = time.time() - start
        result['elapsed_seconds'] = round(elapsed, 3)
        json.dump(result, sys.stdout, indent=2, default=str)
    except Exception as e:
        json.dump({"error": str(e), "traceback": traceback.format_exc()}, sys.stdout, indent=2)
        sys.exit(1)
