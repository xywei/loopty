"""A compiled schedule, called with its arguments prepared, and timed.

What a wall time of a kernel measures here is the compiled code: the
schedule is lowered, its arguments laid out and its arrays allocated once,
as :meth:`loopty.executor.LoopyExecutor.run` does on every call, and then
loopy's executor is called with them, as ``benchmarks/l2p.py`` calls it. The
checks the executor makes of a call (storage, contracts, sizes) and the
conversions of its arguments happen outside the timer, once.

:func:`prepare` gives a :class:`Prepared` call; :func:`timed` is the
protocol: untimed calls first, then rounds of timed calls with the
candidates shuffled in each round by a fixed seed, so that a drift of the
machine spreads over all of them, and per candidate the median, the
interquartile range and the minimum. Outputs a statement accumulates into
are reset before each call, outside the timer.

The C target only: a device's time is its events', which this module does
not read.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "Prepared",
    "Timing",
    "disjoint",
    "examples_of",
    "machine_state",
    "prepare",
    "timed",
]


@dataclass(eq=False)
class Prepared:
    """One schedule compiled, with its call's arguments laid out.

    ``call`` are loopy's arguments, ``initial`` a copy of each output as it
    was before the first call, ``first_call_seconds`` the wall of the first
    call through the executor, and ``executor`` and ``kernel`` loopy's.
    :meth:`__call__` runs the compiled code once.

    The first call is the executor's checks and one run, plus code
    generation and the compiler only where neither this process nor loopy's
    caches on disk hold the kernel yet. It is not a compile time: a search
    has usually built the same kernel in its accuracy and artifact gates
    before it prepares the timed call.
    """

    schedule: Any
    kernel: Any
    executor: Any
    lowering: Any
    call: dict[str, Any]
    initial: dict[str, np.ndarray]
    first_call_seconds: float
    outputs: tuple[str, ...]
    last: Any = None

    def reset(self) -> None:
        """Every output as it was before the first call, in place."""
        for name, value in self.initial.items():
            self.call[name][...] = value

    def __call__(self) -> None:
        self.last = self.executor(**self.call)

    def results(self) -> dict[str, np.ndarray]:
        """A copy of each output the last call left, as loopy returned them."""
        if self.last is None:
            return {name: np.array(self.call[name], copy=True) for name in self.outputs}
        _event, values = self.last
        if not isinstance(values, tuple):
            values = (values,)
        named = dict(zip(self.lowering.outputs, values, strict=False))
        return {name: np.array(named[name], copy=True) for name in self.outputs}


def prepare(
    schedule: Any,
    arguments: Mapping[str, Any],
    *,
    cache: dict[Any, Any] | None = None,
    platform_key: str | None = None,
) -> Prepared:
    """``schedule`` compiled for the C target, called once on copies of ``arguments``.

    The arguments are checked as the executor checks them, by running the
    schedule through it once first; then laid out as the executor lays
    them out, and the compiled code is called with them.
    """
    from loopty import executor as ex
    from loopty.isl_reading import declining

    if schedule.target != "c":
        raise ValueError(
            f"timing reads the C target's wall time, and {schedule!r} is for "
            f"{schedule.target}"
        )
    copies = {name: ex._copy(value) for name, value in arguments.items()}
    # the executor's own checks of the call, once, outside any timer; the
    # first call builds the kernel only where no cache holds it yet
    start = time.perf_counter()
    ex.LoopyExecutor().run(schedule, **{n: ex._copy(v) for n, v in copies.items()})
    first_call = time.perf_counter() - start
    with declining():
        term, kernel, lowering, _target = ex._resolve(schedule)
        supplied = dict(copies)
        if term.result is not None and term.result not in supplied:
            from loopty.faithful import with_result

            supplied[term.result] = with_result(term, {})[term.result]
        layouts = ex._declared_layouts(term, lowering, supplied)
        call = ex._call_arguments(term, lowering, (), dict(supplied), layouts)
        call, _empty = ex._pad_empty_arrays(call, lowering)
        lengths = {arg: call[arg] for arg in lowering.temporary_sizes.values()}
        kernel, heap = ex._off_the_stack(kernel, term, supplied, lengths)
        for name, (shape, dtype) in heap.items():
            call[name] = np.zeros(shape, dtype=dtype)
        outputs = tuple(name for name in lowering.outputs if name in call)
        initial = {
            name: np.array(call[name], copy=True)
            for name in outputs
            if isinstance(call[name], np.ndarray)
        }
        if cache is None:
            executor = kernel.executor()
        else:
            # Cache only the executor of the final translation unit. The call,
            # temporary buffers, outputs and contract checks are always fresh.
            from loopty.contract import resolve_sizes

            sizes = resolve_sizes(dict(term.params), arguments)
            token = (
                "loopty.timing-executor",
                platform_key,
                schedule.target,
                schedule.key,
                tuple(sorted(sizes.items())),
            )
            # A cold lowering and its deserialized translation unit can
            # compare equal yet have different hashes. Use the recipe only
            # to locate a candidate and require full equality before reuse.
            entry = cache.get(token)
            if entry is None or entry[0] != kernel:
                entry = cache[token] = (kernel, kernel.executor())
            executor = entry[1]
        with ExitStack() as stack:
            stack.enter_context(ex._quiet_parameter_finder())
            last = executor(**call)
    return Prepared(
        schedule=schedule,
        kernel=kernel,
        executor=executor,
        lowering=lowering,
        call=call,
        initial=initial,
        first_call_seconds=first_call,
        outputs=outputs,
        last=last,
    )


@dataclass
class Timing:
    """The timed calls of one candidate, in nanoseconds per call."""

    samples: list[int] = field(default_factory=list)
    rounds: list[list[int]] = field(default_factory=list)

    @property
    def median(self) -> float:
        return float(np.median(self.samples)) if self.samples else float("nan")

    @property
    def minimum(self) -> float:
        return float(min(self.samples)) if self.samples else float("nan")

    @property
    def iqr(self) -> tuple[float, float]:
        if not self.samples:
            return (float("nan"), float("nan"))
        low, high = np.percentile(self.samples, [25, 75])
        return float(low), float(high)

    @property
    def round_medians(self) -> list[float]:
        return [float(np.median(one)) for one in self.rounds if one]

    @property
    def median_of_rounds(self) -> float:
        medians = self.round_medians
        return float(np.median(medians)) if medians else float("nan")

    @property
    def variation(self) -> float:
        """The coefficient of variation of the samples: their spread over their mean."""
        if len(self.samples) < 2:
            return 0.0
        values = np.asarray(self.samples, dtype=np.float64)
        mean = float(values.mean())
        return float(values.std(ddof=1) / mean) if mean > 0 else 0.0

    def to_json(self) -> dict[str, Any]:
        low, high = self.iqr
        return {
            "median_ns": self.median,
            "median_of_rounds_ns": self.median_of_rounds,
            "iqr_ns": [low, high],
            "min_ns": self.minimum,
            "calls": len(self.samples),
            "variation": self.variation,
        }


def timed(
    calls: Mapping[str, Callable[[], None]],
    *,
    warmup: int = 3,
    rounds: int = 3,
    repeat: int = 7,
    seed: int = 0,
    resets: Mapping[str, Callable[[], None]] | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, Timing]:
    """The wall time of each call, by the protocol of the module.

    ``calls`` are named; ``resets`` gives, for a name, what to run before
    each of its calls outside the timer. ``clock`` is injectable for tests.
    """
    resets = dict(resets or {})
    names = list(calls)
    for name in names:
        for _ in range(warmup):
            reset = resets.get(name)
            if reset is not None:
                reset()
            calls[name]()
    out = {name: Timing() for name in names}
    order = random.Random(seed)
    for _round in range(rounds):
        shuffled = list(names)
        order.shuffle(shuffled)
        for name in shuffled:
            one: list[int] = []
            reset = resets.get(name)
            for _ in range(repeat):
                if reset is not None:
                    reset()
                start = clock()
                calls[name]()
                one.append(clock() - start)
            out[name].rounds.append(one)
            out[name].samples.extend(one)
    return out


def machine_state() -> dict[str, Any]:
    """The affinity and the load average, as a timing records them beside its times."""
    state: dict[str, Any] = {}
    try:
        state["affinity"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        state["affinity"] = None
    try:
        state["load"] = list(os.getloadavg())
    except OSError:
        state["load"] = None
    state["threads_env"] = {
        name: os.environ.get(name)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    return state


def disjoint(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether two interquartile ranges do not overlap: two times told apart."""
    return a[1] < b[0] or b[1] < a[0]


def examples_of(schedule: Any) -> Mapping[str, Any] | None:
    """The example inputs of ``schedule``, or its file's ``example_inputs()``'s."""
    from loopty.rewriting import _file_examples

    found = schedule.examples
    if found is not None:
        return found
    return _file_examples(schedule.source)
