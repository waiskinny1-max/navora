from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


SCHEMA_VERSION = 1


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


@dataclass(slots=True)
class MemorySnapshot:
    """Loaded memory subset for one task."""

    macros: dict[str, list[str]] = field(default_factory=dict)
    operator_priors: dict[str, float] = field(default_factory=dict)
    antipatterns: dict[str, dict[str, Any]] = field(default_factory=dict)
    motif_edges: dict[str, int] = field(default_factory=dict)


class MemoryStore:
    """Small JSON-backed skill bank.

    The store is intentionally boring and inspectable. It writes atomically and
    namespaces all knowledge by task name so experiments do not poison each
    other by default.
    """

    def __init__(self, path: str | os.PathLike[str], *, task: str = "default") -> None:
        self.path = Path(path)
        self.task = task or "default"
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": SCHEMA_VERSION, "tasks": {}}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {"schema_version": SCHEMA_VERSION, "tasks": {}}
            raw.setdefault("schema_version", SCHEMA_VERSION)
            raw.setdefault("tasks", {})
            return raw
        except Exception:
            # Corrupt memory must not kill a run. Preserve the bad file by not
            # overwriting until save() is called after new evidence is produced.
            return {"schema_version": SCHEMA_VERSION, "tasks": {}, "load_warning": "failed_to_parse_existing_memory"}

    def _task_data(self) -> dict[str, Any]:
        tasks = self.data.setdefault("tasks", {})
        task = tasks.setdefault(self.task, {})
        task.setdefault("macros", {})
        task.setdefault("operators", {})
        task.setdefault("antipatterns", {})
        task.setdefault("motifs", {})
        return task

    def snapshot(self, *, macro_top_k: int = 12) -> MemorySnapshot:
        task = self._task_data()
        macros_raw = task.get("macros", {}) if isinstance(task.get("macros", {}), dict) else {}
        ranked_macros = sorted(
            macros_raw.items(),
            key=lambda kv: (
                _safe_float(kv[1].get("mean_gain"), 0.0),
                _safe_float(kv[1].get("success_rate"), 0.0),
                _safe_float(kv[1].get("best_gain"), 0.0),
                kv[0],
            ),
            reverse=True,
        )[: max(0, macro_top_k)]
        macros: dict[str, list[str]] = {}
        for label, payload in ranked_macros:
            seq = payload.get("sequence") if isinstance(payload, dict) else None
            if isinstance(seq, list) and all(isinstance(x, str) for x in seq):
                macros[str(label)] = list(seq)

        operators_raw = task.get("operators", {}) if isinstance(task.get("operators", {}), dict) else {}
        priors: dict[str, float] = {}
        for name, payload in operators_raw.items():
            if not isinstance(payload, dict):
                continue
            tries = max(1.0, _safe_float(payload.get("tries"), 1.0))
            mean_gain = _safe_float(payload.get("mean_gain"), 0.0)
            success_rate = _safe_float(payload.get("success_rate"), 0.0)
            invalid_rate = _safe_float(payload.get("invalid_rate"), 0.0)
            priors[str(name)] = mean_gain + 0.25 * success_rate - 0.20 * invalid_rate + min(0.15, tries / 10_000.0)

        antipatterns_raw = task.get("antipatterns", {}) if isinstance(task.get("antipatterns", {}), dict) else {}
        antipatterns = {str(k): v for k, v in antipatterns_raw.items() if isinstance(v, dict)}

        motifs_raw = task.get("motifs", {}) if isinstance(task.get("motifs", {}), dict) else {}
        motifs: dict[str, int] = {}
        for key, value in motifs_raw.items():
            try:
                motifs[str(key)] = int(value)
            except Exception:
                pass

        return MemorySnapshot(macros=macros, operator_priors=priors, antipatterns=antipatterns, motif_edges=motifs)

    def merge_run(
        self,
        *,
        operator_stats: dict[str, dict[str, Any]],
        macro_stats: dict[str, dict[str, Any]],
        learned_macros: dict[str, list[str]],
        paths: Iterable[Sequence[str]],
        min_macro_tries: int,
        min_macro_success_rate: float,
        min_macro_mean_gain: float,
        antipattern_failure_rate: float,
    ) -> dict[str, int]:
        task = self._task_data()
        saved_skills = 0
        saved_antipatterns = 0

        operators = task.setdefault("operators", {})
        for name, payload in operator_stats.items():
            if not isinstance(payload, dict):
                continue
            prev = operators.setdefault(name, {"tries": 0, "successes": 0, "invalids": 0, "exceptions": 0, "total_gain": 0.0, "best_gain": None})
            prev_tries = int(prev.get("tries", 0) or 0)
            tries = int(payload.get("tries", 0) or 0)
            prev_total = _safe_float(prev.get("total_gain"), _safe_float(prev.get("mean_gain"), 0.0) * prev_tries)
            total_gain = _safe_float(payload.get("mean_gain"), 0.0) * tries
            new_tries = prev_tries + tries
            prev["tries"] = new_tries
            prev["successes"] = int(prev.get("successes", 0) or 0) + int(payload.get("successes", 0) or 0)
            prev["invalids"] = int(prev.get("invalids", 0) or 0) + int(payload.get("invalids", 0) or 0)
            prev["exceptions"] = int(prev.get("exceptions", 0) or 0) + int(payload.get("exceptions", 0) or 0)
            prev["total_gain"] = prev_total + total_gain
            prev["mean_gain"] = (prev["total_gain"] / new_tries) if new_tries else 0.0
            prev["success_rate"] = (prev["successes"] / new_tries) if new_tries else 0.0
            bad = int(prev.get("invalids", 0) or 0) + int(prev.get("exceptions", 0) or 0)
            prev["invalid_rate"] = (bad / new_tries) if new_tries else 0.0
            best_gain = payload.get("best_gain")
            if best_gain is not None:
                old_best = prev.get("best_gain")
                prev["best_gain"] = _safe_float(best_gain) if old_best is None else max(_safe_float(old_best), _safe_float(best_gain))

        macros = task.setdefault("macros", {})
        antipatterns = task.setdefault("antipatterns", {})
        for label, payload in macro_stats.items():
            if not isinstance(payload, dict):
                continue
            seq = learned_macros.get(label)
            if seq is None and "+" in label:
                seq = [part for part in label.split("+") if part]
            if not seq:
                continue
            tries = int(payload.get("tries", 0) or 0)
            success_rate = _safe_float(payload.get("success_rate"), 0.0)
            mean_gain = _safe_float(payload.get("mean_gain"), 0.0)
            invalids = int(payload.get("invalids", 0) or 0)
            failures = int(payload.get("failures", 0) or 0)
            exceptions = int(payload.get("exceptions", 0) or 0)
            if tries >= min_macro_tries and success_rate >= min_macro_success_rate and mean_gain >= min_macro_mean_gain:
                prev = macros.setdefault(label, {"sequence": list(seq), "tries": 0, "successes": 0, "total_gain": 0.0, "best_gain": None})
                prev_tries = int(prev.get("tries", 0) or 0)
                prev_total = _safe_float(prev.get("total_gain"), _safe_float(prev.get("mean_gain"), 0.0) * prev_tries)
                new_tries = prev_tries + tries
                prev["sequence"] = list(seq)
                prev["tries"] = new_tries
                prev["successes"] = int(prev.get("successes", 0) or 0) + int(payload.get("successes", 0) or 0)
                prev["total_gain"] = prev_total + mean_gain * tries
                prev["mean_gain"] = (prev["total_gain"] / new_tries) if new_tries else 0.0
                prev["success_rate"] = (prev["successes"] / new_tries) if new_tries else 0.0
                best_gain = payload.get("best_gain")
                if best_gain is not None:
                    old_best = prev.get("best_gain")
                    prev["best_gain"] = _safe_float(best_gain) if old_best is None else max(_safe_float(old_best), _safe_float(best_gain))
                saved_skills += 1
            elif tries > 0:
                failure_rate = (failures + invalids + exceptions) / max(1, tries)
                if failure_rate >= antipattern_failure_rate:
                    antipatterns[label] = {
                        "sequence": list(seq),
                        "tries": tries,
                        "failure_rate": failure_rate,
                        "mean_gain": mean_gain,
                    }
                    saved_antipatterns += 1

        motifs = task.setdefault("motifs", {})
        for path in paths:
            clean = [p for p in path if isinstance(p, str)]
            for left, right in zip(clean, clean[1:]):
                edge = f"{left}->{right}"
                motifs[edge] = int(motifs.get(edge, 0) or 0) + 1

        return {"saved_skills": saved_skills, "saved_antipatterns": saved_antipatterns}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)
