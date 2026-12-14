"""Общие структуры из ЛР6."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    x: object
    iterations: int
    converged: bool
    history: list
    kernel_seconds: float
    stop_reason: str


def partition(length, size):
    counts = np.full(size, length // size, dtype=np.int32)
    counts[: length % size] += 1
    offsets = np.r_[0, np.cumsum(counts[:-1])].astype(np.int32)
    return counts, offsets


def on_root(comm, load):
    value = error = None
    if comm.rank == 0:
        try:
            value = load()
        except (ValueError, TypeError) as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error is not None:
        raise ValueError(error)
    return value
