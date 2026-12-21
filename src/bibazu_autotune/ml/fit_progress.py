"""Optional optimization progress for a single model fit."""

from contextlib import contextmanager
from contextvars import ContextVar

_progress = ContextVar("fit_progress", default=None)


@contextmanager
def observe_fit(callback):
    token = _progress.set(callback)
    try:
        yield
    finally:
        _progress.reset(token)


def optimization_callback(description, max_iterations=None):
    progress = _progress.get()
    if progress is None:
        return None

    progress(f"{description} · Optimierung startet")
    iteration = 0

    def report(_parameters):
        nonlocal iteration
        iteration += 1
        limit = f" / max. {max_iterations}" if max_iterations is not None else ""
        progress(f"{description} · Iteration {iteration}{limit}")

    return report
