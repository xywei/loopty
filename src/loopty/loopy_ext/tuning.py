"""Measured selection with explicit numerical permission and sample checks."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice
from statistics import median
from time import perf_counter

import numpy as np

from .plan import Mma, Refusal, Simd
from .runtime import _buffers, _cupy


@dataclass(frozen=True)
class Trial:
    schedule: Simd | Mma | str
    first_s: float
    samples_s: tuple[float, ...]
    max_error: float
    checks: tuple[str, ...]

    @property
    def median_s(self) -> float:
        return median(self.samples_s)


@dataclass(frozen=True)
class Selection:
    """Trials sorted by warm median. A winning binding keeps its arrays live."""

    trials: tuple[Trial, ...]
    refused: tuple[Refusal, ...]
    _winner: Callable | None = field(repr=False)

    @property
    def best(self) -> Trial | None:
        return self.trials[0] if self.trials else None

    def run(self):
        """Run the selected implementation again on the original buffers."""
        if self._winner is None:
            raise ValueError("no candidate passed validation, inspect refused")
        return self._winner()


def warm_samples(calls, sync, *, rounds, batch, seed, clock):
    """Time equal batches with shuffled order, synchronizing after each."""
    order = list(calls)
    samples = {key: [] for key in calls}
    shuffle = random.Random(seed)
    sync()
    for _ in range(rounds):
        shuffle.shuffle(order)
        for key in order:
            call = calls[key]
            start = clock()
            for _ in range(batch):
                call()
            sync()
            samples[key].append((clock() - start) / batch)
    return samples


def tune(
    problem,
    proposals,
    a,
    b,
    *,
    reference,
    budget,
    rounds,
    batch,
    rtol,
    atol,
    include_blas,
    seed,
):
    for name, value in (("budget", budget), ("rounds", rounds), ("batch", batch)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(include_blas) is not bool:
        raise ValueError("include_blas must be a boolean")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0
        for v in (rtol, atol)
    ):
        raise ValueError("rtol and atol must be finite nonnegative numbers")
    gpu = not isinstance(a, np.ndarray)
    xp = _cupy() if gpu else np
    out = _buffers(problem, a, b, None, xp)
    if not (
        isinstance(reference, xp.ndarray)
        and reference.shape == out.shape
        and reference.dtype == np.float64
        and (not gpu or reference.device.id == out.device.id)
        and bool(xp.isfinite(reference).all())
    ):
        raise ValueError(
            "reference must be finite FP64 on the same device with shape (m,n)"
        )
    sync = xp.cuda.get_current_stream().synchronize if gpu else lambda: None
    calls, records, refused = {}, {}, []

    def accept(schedule, call, checks):
        # Poison the shared output to expose missing stores even when a
        # preceding candidate computed exactly the expected values.
        out.fill(xp.nan)
        sync()
        start = perf_counter()
        result = call()
        sync()
        elapsed = perf_counter() - start
        error = float(xp.max(xp.abs(result - reference)))
        if not math.isfinite(error) or not bool(
            xp.allclose(result, reference, rtol=rtol, atol=atol)
        ):
            refused.append(
                Refusal(schedule, f"reference mismatch, max absolute error {error:g}")
            )
            return
        calls[schedule] = call
        records[schedule] = (elapsed, error, checks)
        call()
        sync()

    if include_blas:
        left = a.T if problem.transpose_a else a
        right = b.T if problem.transpose_b else b

        def matmul():
            if gpu and xp.cuda.runtime.getDevice() != out.device.id:
                raise ValueError("return to the original CUDA device")
            return xp.matmul(left, right, out=out)

        accept(f"{xp.__name__}.matmul", matmul, ())

    for schedule in islice(proposals, budget):
        if not isinstance(schedule, (Simd, Mma)):
            raise TypeError("expected Simd(...) or Mma(...)")
        if isinstance(schedule, Mma) != gpu:
            refused.append(Refusal(schedule, "schedule and array backends differ"))
            continue
        try:
            kernel = problem.build(schedule)
            if schedule in calls:
                continue
            call = kernel.prepare(a, b, out=out)
        except ValueError as exc:
            refused.append(Refusal(schedule, str(exc)))
            continue
        accept(schedule, call, kernel.checks)

    samples = warm_samples(
        calls, sync, rounds=rounds, batch=batch, seed=seed, clock=perf_counter
    )
    trials = [
        Trial(key, first, tuple(samples[key]), error, checks)
        for key, (first, error, checks) in records.items()
    ]
    trials.sort(key=lambda item: item.median_s)
    return Selection(
        tuple(trials), tuple(refused), calls[trials[0].schedule] if trials else None
    )
