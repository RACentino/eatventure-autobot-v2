"""The shared time and cancellation budget for one synchronous device repair."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class RepairAttempt:
    clock: Callable[[], float]
    deadline: float
    cancelled: threading.Event
    desktop_idle: Callable[[], bool] | None

    def remaining(self) -> float:
        return 0. if self.cancelled.is_set() else max(0., self.deadline - self.clock())


current_repair: ContextVar[RepairAttempt | None] = ContextVar("current_repair", default=None)


@contextmanager
def repair_attempt(
    clock: Callable[[], float], seconds: float, cancelled: threading.Event,
    desktop_idle: Callable[[], bool] | None = None,
) -> Iterator[None]:
    # Starting from inside poll_resume shares the poll's original deadline and idle guard.
    if current_repair.get() is not None:
        yield
        return
    token = current_repair.set(RepairAttempt(clock, clock() + seconds, cancelled, desktop_idle))
    try:
        yield
    finally:
        current_repair.reset(token)


def time_left(limit: float = float("inf")) -> float:
    attempt = current_repair.get()
    return limit if attempt is None else min(limit, attempt.remaining())


def window_change_allowed() -> bool:
    attempt = current_repair.get()
    if attempt is None:
        return True
    return (attempt.remaining() > 0 and (attempt.desktop_idle is None or attempt.desktop_idle())
            and attempt.remaining() > 0)
