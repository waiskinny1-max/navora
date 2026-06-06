from __future__ import annotations

import os
import queue
import signal
import sys
import time
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from typing import Any, Generic, Sequence, TypeVar

from .domain import Domain
from .metrics import EvalMetrics

T = TypeVar("T")


def _apply_resource_limits(memory_mb: int | None, cpu_seconds: int | None) -> None:
    """Best-effort POSIX resource limiting for sandboxed child processes."""
    try:
        import resource  # type: ignore
    except Exception:
        return

    if memory_mb is not None and memory_mb > 0:
        limit = int(memory_mb) * 1024 * 1024
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            res = getattr(resource, name, None)
            if res is None:
                continue
            try:
                resource.setrlimit(res, (limit, limit))
            except Exception:
                pass

    if cpu_seconds is not None and cpu_seconds > 0:
        res = getattr(resource, "RLIMIT_CPU", None)
        if res is not None:
            try:
                limit = max(1, int(cpu_seconds))
                resource.setrlimit(res, (limit, limit))
            except Exception:
                pass


def _sandbox_worker(
    conn: Connection,
    domain: Domain[Any],
    candidate: Any,
    mode: str,
    memory_mb: int | None,
    cpu_seconds: int | None,
) -> None:
    """Evaluate one candidate in an isolated process and send a compact result."""
    try:
        _apply_resource_limits(memory_mb, cpu_seconds)
        metrics = domain.evaluate(candidate, mode=mode)
        if metrics.valid and metrics.novelty == 0.0:
            try:
                metrics.novelty = float(domain.novelty(candidate))
            except Exception:
                metrics.novelty = 0.0
        conn.send(("ok", metrics))
    except BaseException as exc:  # include SystemExit inside child
        try:
            conn.send(("error", repr(exc)))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


@dataclass(slots=True)
class SandboxResult:
    index: int
    signature: str
    metrics: EvalMetrics
    timed_out: bool = False
    crashed: bool = False
    killed: bool = False
    wall_seconds: float = 0.0
    exitcode: int | None = None


@dataclass(slots=True)
class ProcessSandbox(Generic[T]):
    """Small hard-timeout process evaluator.

    This intentionally uses one child process per candidate. That is slower than
    threads, but it gives actual containment: if candidate evaluation hangs, the
    parent terminates the child instead of merely marking a future as timed out.
    It is meant for untrusted / crash-prone domains, not maximum throughput.
    """

    domain: Domain[T]
    timeout_seconds: float | None
    timeout_score: float
    timeout_scalar: float
    max_workers: int = 0
    memory_mb: int | None = None
    cpu_seconds: int | None = None
    start_method: str | None = None

    def evaluate(self, pending: Sequence[tuple[int, str, T]], *, mode: str) -> list[SandboxResult]:
        if not pending:
            return []

        workers = self.max_workers or min(8, max(1, len(pending)))
        workers = max(1, workers)
        try:
            ctx = get_context(self.start_method) if self.start_method else get_context()
        except Exception:
            ctx = get_context()

        out: list[SandboxResult] = []
        pending_q = list(pending)
        running: dict[int, tuple[Any, Connection, float, str]] = {}

        def launch_one(item: tuple[int, str, T]) -> None:
            idx, sig, cand = item
            parent_conn, child_conn = ctx.Pipe(duplex=False)
            proc = ctx.Process(
                target=_sandbox_worker,
                args=(child_conn, self.domain, cand, mode, self.memory_mb, self.cpu_seconds),
            )
            proc.daemon = True
            start = time.perf_counter()
            proc.start()
            try:
                child_conn.close()
            except Exception:
                pass
            running[idx] = (proc, parent_conn, start, sig)

        while pending_q or running:
            while pending_q and len(running) < workers:
                launch_one(pending_q.pop(0))

            now = time.perf_counter()
            finished: list[int] = []
            for idx, (proc, conn, start, sig) in list(running.items()):
                timeout = self.timeout_seconds
                expired = timeout is not None and (now - start) >= timeout
                if expired and proc.is_alive():
                    self._kill_process(proc)
                    met = EvalMetrics(
                        score=self.timeout_score,
                        scalar=self.timeout_scalar,
                        valid=False,
                        details={"rejected_by": "sandbox_timeout", "timeout_seconds": timeout},
                    )
                    out.append(SandboxResult(idx, sig, met, timed_out=True, killed=True, wall_seconds=now - start, exitcode=proc.exitcode))
                    self._close_conn(conn)
                    finished.append(idx)
                    continue

                if conn.poll():
                    try:
                        status, payload = conn.recv()
                    except EOFError:
                        status, payload = "crash", "child closed pipe"
                    proc.join(timeout=0.02)
                    wall = time.perf_counter() - start
                    if status == "ok" and isinstance(payload, EvalMetrics):
                        met = payload
                        crashed = False
                    else:
                        met = EvalMetrics(
                            score=float("-inf"),
                            scalar=float("inf"),
                            valid=False,
                            details={"sandbox_exception": str(payload)},
                        )
                        crashed = True
                    out.append(SandboxResult(idx, sig, met, crashed=crashed, wall_seconds=wall, exitcode=proc.exitcode))
                    self._close_conn(conn)
                    finished.append(idx)
                    continue

                if not proc.is_alive():
                    proc.join(timeout=0.02)
                    wall = time.perf_counter() - start
                    if conn.poll():
                        try:
                            status, payload = conn.recv()
                        except EOFError:
                            status, payload = "crash", "child closed pipe"
                        if status == "ok" and isinstance(payload, EvalMetrics):
                            met = payload
                            crashed = False
                        else:
                            met = EvalMetrics(score=float("-inf"), scalar=float("inf"), valid=False, details={"sandbox_exception": str(payload)})
                            crashed = True
                    else:
                        met = EvalMetrics(
                            score=float("-inf"),
                            scalar=float("inf"),
                            valid=False,
                            details={"sandbox_crash": True, "exitcode": proc.exitcode},
                        )
                        crashed = True
                    out.append(SandboxResult(idx, sig, met, crashed=crashed, wall_seconds=wall, exitcode=proc.exitcode))
                    self._close_conn(conn)
                    finished.append(idx)

            for idx in finished:
                running.pop(idx, None)

            if running:
                time.sleep(0.005)

        return sorted(out, key=lambda r: r.index)

    def _kill_process(self, proc: Any) -> None:
        try:
            proc.terminate()
            proc.join(timeout=0.05)
            if proc.is_alive():
                try:
                    proc.kill()
                except Exception:
                    pass
                proc.join(timeout=0.05)
        except Exception:
            pass

    def _close_conn(self, conn: Connection) -> None:
        try:
            conn.close()
        except Exception:
            pass
