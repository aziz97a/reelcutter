"""Optional progress reporting scoped to the current pipeline worker."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_listener: ContextVar[Callable[[float], None] | None] = ContextVar("progress", default=None)


@contextmanager
def reporting(listener: Callable[[float], None]) -> Iterator[None]:
    """Route stage fractions to a listener without changing CLI behaviour."""
    token = _listener.set(listener)
    try:
        yield
    finally:
        _listener.reset(token)


def report(done: float, total: float) -> None:
    """Ignore unavailable totals and cap estimated byte or frame counts."""
    listener = _listener.get()
    if listener and total > 0:
        listener(max(0.0, min(1.0, done / total)))


@contextmanager
def clip_progress(index: int, count: int) -> Iterator[None]:
    """Map frame progress into the current clip's part of the batch."""
    parent = _listener.get()
    if parent and count:
        with reporting(lambda fraction: parent((index + fraction) / count)):
            yield
        parent((index + 1) / count)
    else:
        yield
