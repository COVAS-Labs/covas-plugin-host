from __future__ import annotations

import heapq
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Literal, Mapping

Priority = Literal["realtime", "background"]

PRIORITY_RANK: dict[Priority, int] = {
    "realtime": 0,
    "background": 1,
}


class OverloadedError(RuntimeError):
    """Raised when fail-fast is enabled and no capacity is immediately available."""


def parse_priority_headers(headers: Mapping[str, str]) -> tuple[Priority, bool]:
    raw_priority = (headers.get("x-priority") or "realtime").strip().lower()
    priority: Priority = "background" if raw_priority == "background" else "realtime"
    raw_fail_fast = (headers.get("x-fail-fast") or "").strip().lower()
    fail_fast = raw_fail_fast in {"1", "true", "yes"}
    return priority, fail_fast


@dataclass(order=True)
class _Waiter:
    rank: int
    seq: int
    event: threading.Event = field(compare=False, default_factory=threading.Event)
    cancelled: bool = field(compare=False, default=False)
    granted: bool = field(compare=False, default=False)


class PriorityConcurrencyLimiter:
    """Thread-safe host-wide concurrency limiter with realtime > background priority."""

    def __init__(self, limit: int):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit = limit
        self._active = 0
        self._seq = 0
        self._waiters: list[_Waiter] = []
        self._lock = threading.Lock()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @property
    def waiting(self) -> int:
        with self._lock:
            return sum(1 for w in self._waiters if not w.cancelled)

    def acquire(
        self,
        *,
        priority: Priority = "realtime",
        fail_fast: bool = False,
        timeout: float | None = None,
    ) -> None:
        rank = PRIORITY_RANK.get(priority, 0)
        with self._lock:
            self._prune_cancelled_locked()
            if self._active < self._limit and not self._waiters:
                self._active += 1
                return
            if fail_fast:
                raise OverloadedError(
                    f"Host concurrency limit reached ({self._active}/{self._limit})"
                )
            self._seq += 1
            waiter = _Waiter(rank=rank, seq=self._seq)
            heapq.heappush(self._waiters, waiter)

        acquired = waiter.event.wait(timeout=timeout)
        if acquired and waiter.granted:
            return

        with self._lock:
            if waiter.granted:
                return
            waiter.cancelled = True
        raise OverloadedError(f"Timed out waiting for host concurrency slot ({self._limit})")

    def release(self) -> None:
        with self._lock:
            while self._waiters:
                waiter = heapq.heappop(self._waiters)
                if waiter.cancelled:
                    continue
                waiter.granted = True
                waiter.event.set()
                return
            if self._active > 0:
                self._active -= 1

    def _prune_cancelled_locked(self) -> None:
        while self._waiters and self._waiters[0].cancelled:
            heapq.heappop(self._waiters)

    @contextmanager
    def lease(
        self,
        *,
        priority: Priority = "realtime",
        fail_fast: bool = False,
        timeout: float | None = None,
    ) -> Iterator[None]:
        self.acquire(priority=priority, fail_fast=fail_fast, timeout=timeout)
        try:
            yield
        finally:
            self.release()
