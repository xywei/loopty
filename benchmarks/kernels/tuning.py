"""Measured selection with explicit numerical permission and sample checks."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from itertools import islice
from statistics import median
from time import perf_counter

import numpy as np

from .plan import AsyncCopy, Mma, Refusal, Simd
from .resources import LaunchResources, inspect_launch
from .runtime import _bind, _buffers, _cupy


@dataclass(frozen=True)
class Trial:
    schedule: Simd | Mma | str
    first_s: float
    samples_s: tuple[float, ...]
    max_error: float
    checks: tuple[str, ...]
    generation: int = 0
    resources: tuple[LaunchResources, ...] = ()

    @property
    def median_s(self) -> float:
        return median(self.samples_s)


@dataclass(frozen=True)
class Selection:
    """Trials sorted by warm median. A winning binding keeps its arrays live."""

    trials: tuple[Trial, ...]
    refused: tuple[Refusal, ...]
    _winner: Callable | None = field(repr=False)
    execution: str = "eager"

    @property
    def best(self) -> Trial | None:
        return self.trials[0] if self.trials else None

    def to_json(self) -> dict:
        """Return portable measurements and recipes, excluding device buffers."""

        def row(item):
            if isinstance(item, Refusal):
                try:
                    data = asdict(item)
                    json.dumps(data, allow_nan=False)
                except (TypeError, ValueError):
                    data = dict(schedule=repr(item.schedule), reason=item.reason)
            else:
                data = asdict(item)
            data["kind"] = (
                type(item.schedule).__name__
                if not isinstance(item.schedule, str)
                else "vendor"
            )
            return data

        return dict(
            version=1,
            execution=self.execution,
            trials=[row(t) for t in self.trials],
            refused=[row(t) for t in self.refused],
        )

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


def schedules_from_report(report: dict) -> tuple[Simd | Mma, ...]:
    """Read generated recipes in report order. Discard all measurements.

    Vendor calls have no portable schedule. Build each recipe against the
    intended problem to check geometry and arithmetic permissions again.
    """
    if report.get("version") != 1:
        raise ValueError("unsupported tuning report version")
    seeds = []
    for row in report["trials"]:
        if row["kind"] == "vendor":
            continue
        params = dict(row["schedule"])
        if row["kind"] == "Mma":
            if isinstance(params.get("warps"), list):
                params["warps"] = tuple(params["warps"])
            if params.get("movement") is not None:
                if not isinstance(params["movement"], dict):
                    raise ValueError("expected an async copy recipe in report")
                movement = dict(params["movement"])
                for field_name in ("padding", "swizzle"):
                    if isinstance(movement.get(field_name), list):
                        movement[field_name] = tuple(movement[field_name])
                params["movement"] = AsyncCopy(**movement)
            seeds.append(Mma(**params))
        elif row["kind"] == "Simd":
            seeds.append(Simd(**params))
        else:
            raise ValueError("unknown schedule in tuning report")
    return tuple(seeds)


def tune(problem, proposals, a, b, *, budget, **options):
    """Measure one bounded sequence of caller-supplied schedules."""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    measure = measurement_session(problem, a, b, **options)
    return measure(islice(proposals, budget))


def measurement_session(
    problem,
    a,
    b,
    *,
    reference,
    bias=None,
    rounds=5,
    batch=1,
    rtol=0.0,
    atol=0.0,
    include_blas=False,
    seed=0,
    execution="eager",
    resources=False,
) -> Callable[[Iterable[Simd | Mma]], Selection]:
    """Bind one experiment and return a function that measures finite batches.

    Each call checks new schedules and times all accepted bindings together.
    An empty batch remeasures the current set. The caller controls the number
    and size of batches. Keep inputs, reference, and device unchanged between
    calls. Results share one output buffer, overwritten by subsequent calls.
    """
    for name, value in (("rounds", rounds), ("batch", batch)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(include_blas) is not bool:
        raise ValueError("include_blas must be a boolean")
    if include_blas and problem.exact:
        raise ValueError("product requires exact accumulation")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0
        for v in (rtol, atol)
    ):
        raise ValueError("rtol and atol must be finite nonnegative numbers")
    gpu = not isinstance(a, np.ndarray)
    if execution not in ("eager", "cuda_graph"):
        raise ValueError("execution must be eager or cuda_graph")
    if execution == "cuda_graph" and not gpu:
        raise ValueError("cuda_graph requires CUDA arrays")
    if type(resources) is not bool or (resources and not gpu):
        raise ValueError("resources must be boolean and require CUDA when enabled")
    xp = _cupy() if gpu else np
    out = _buffers(problem, a, b, None, xp, bias)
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

    if gpu:
        from cupy.cuda.compiler import CompileException as CompileError
    else:
        from codepy import CompileError

    def accept(schedule, call, checks, generation=0, compiled=()):
        # Poison the shared output to expose missing stores even when a
        # preceding candidate computed exactly the expected values.
        out.fill(xp.nan)
        sync()
        start = perf_counter()
        try:
            if execution == "cuda_graph":
                from .graph import capture

                try:
                    call = capture(call, out=out)
                except ValueError as exc:
                    refused.append(Refusal(schedule, str(exc)))
                    return
                # Warmup wrote the output. Check coverage of replay itself.
                out.fill(xp.nan)
            result = call()
        except CompileError as exc:
            refused.append(Refusal(schedule, f"compilation failed: {exc}"))
            return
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
        # Inspect the actual bound kernels after compilation and verification,
        # outside all timing intervals. No duplicate code generation.
        observations = tuple(inspect_launch(xp, stage, raw) for stage, raw in compiled)
        records[schedule] = (elapsed, error, checks, generation, observations)
        call()
        sync()

    if include_blas:
        left = a.T if problem.transpose_a else a
        right = b.T if problem.transpose_b else b

        def matmul():
            if gpu and xp.cuda.runtime.getDevice() != out.device.id:
                raise ValueError("return to the original CUDA device")
            xp.matmul(left, right, out=out)
            return problem.epilogue.apply(xp, out, bias)

        name = f"{xp.__name__}.matmul"
        if not problem.epilogue.identity:
            name += " + epilogue"
        if execution == "cuda_graph":
            refused.append(
                Refusal(name, "CuPy matmul baseline requires eager execution")
            )
        else:
            accept(name, matmul, ())

    def snapshot(generation):
        samples = warm_samples(
            calls,
            sync,
            rounds=rounds,
            batch=batch,
            seed=seed + generation,
            clock=perf_counter,
        )
        trials = [
            Trial(key, first, tuple(samples[key]), error, checks, born, observations)
            for key, (first, error, checks, born, observations) in records.items()
        ]
        trials.sort(key=lambda item: item.median_s)
        return tuple(trials)

    generation = 0

    def measure(proposals):
        nonlocal generation
        for schedule in proposals:
            if not isinstance(schedule, (Simd, Mma)):
                raise TypeError("expected Simd(...) or Mma(...)")
            if isinstance(schedule, Mma) != gpu:
                refused.append(Refusal(schedule, "schedule and array backends differ"))
                continue
            try:
                kernel = problem.build(schedule)
                if schedule in calls:
                    continue
                compiled = []
                if resources:
                    call, _ = _bind(kernel, a, b, bias=bias, out=out, compiled=compiled)
                else:
                    call = kernel.prepare(a, b, bias=bias, out=out)
            except ValueError as exc:
                refused.append(Refusal(schedule, str(exc)))
                continue
            accept(schedule, call, kernel.checks, generation, compiled)
        trials = snapshot(generation)
        generation += 1
        winner = calls[trials[0].schedule] if trials else None
        return Selection(trials, tuple(refused), winner, execution)

    return measure
