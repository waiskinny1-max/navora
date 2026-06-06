from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .suite import SUITES


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EAF benchmarks")
    parser.add_argument("--suite", default="smoke", choices=sorted(SUITES))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    results = [fn() for fn in SUITES[args.suite]]
    payload = [asdict(r) for r in results]
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            print(f"[{status}] {r.name}: champion={r.champion!r} score={r.score:.4f} evals={r.evaluations} path={r.path}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
