"""Bounded, killable child-process execution for BLOCKING tool adapters.

A Python thread cannot be cancelled: after a timeout the underlying call keeps running. Adapters that block in code we cannot
bound (a vendor SDK, a legacy client) can therefore declare `execution_mode = "process"`; the call then runs in a spawned child
process that IS terminated (SIGTERM, then SIGKILL) when the deadline passes. Limits: number of concurrent children is bounded,
the adapter and its arguments must be picklable, and the child inherits no database handles.

Killing the child stops OUR side of the operation. It does not prove the remote system did not act, so a side-effecting call that
times out is still recorded as an UNCERTAIN outcome by the executor."""

from __future__ import annotations

import multiprocessing as mp
import threading
from typing import Any, Callable

from app.utils.exceptions import ToolError


class ProcessTimeout(Exception):
    """The child exceeded its deadline and was killed."""


_SLOTS: threading.BoundedSemaphore | None = None
_LOCK = threading.Lock()


def _slots(n: int) -> threading.BoundedSemaphore:
    global _SLOTS
    with _LOCK:
        if _SLOTS is None:
            _SLOTS = threading.BoundedSemaphore(n)
        return _SLOTS


STARTUP_GRACE_SECONDS = 20.0  # interpreter + import time of a spawned child does not count against the tool's own deadline


def _child(conn, fn, args) -> None:  # runs in the child
    try:
        conn.send(("ready",))
        conn.send(("ok", fn(*args)))
    except BaseException as exc:  # noqa: BLE001 - everything must be reported to the parent
        conn.send(("err", type(exc).__name__, str(exc)[:300], bool(getattr(exc, "retryable", False))))
    finally:
        conn.close()


def run_in_process(fn: Callable[..., Any], args: tuple, timeout: float, *, max_children: int = 4, start_method: str = "spawn") -> Any:
    sem = _slots(max_children)
    if not sem.acquire(blocking=False):
        raise ToolError("Tool process pool is saturated", retryable=True)  # nothing was started: safe to retry
    try:
        ctx = mp.get_context(start_method)
        parent, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_child, args=(child_conn, fn, args), daemon=True)
        proc.start()
        child_conn.close()
        try:
            if not parent.poll(STARTUP_GRACE_SECONDS):
                raise ToolError("Tool process failed to start", retryable=True)  # never reached user code: safe to retry
            parent.recv()  # ("ready",): the clock for the call itself starts now
            if not parent.poll(timeout):
                raise ProcessTimeout()
            msg = parent.recv()
        except EOFError as exc:  # child died without answering
            raise ToolError("Tool process terminated unexpectedly", retryable=True) from exc
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(2)
                if proc.is_alive():
                    proc.kill()
                    proc.join(2)
            parent.close()
        if msg[0] == "ok":
            return msg[1]
        raise ToolError(f"Tool failed in isolated process ({msg[1]}): {msg[2]}", retryable=msg[3])
    finally:
        sem.release()
