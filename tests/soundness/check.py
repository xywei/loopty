"""Run a kernel, or a transform of it, every way there is, and compare.

:func:`check` answers with an :class:`Outcome`: ``agrees``, ``refused``,
``broken`` for an error that is no refusal, or ``wrong`` for a result that is
not what plain Python gives. Only the last is a wrong number.
"""

from __future__ import annotations

import os
import re
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import library
from loopty.verify.random_kernels.kernels import (
    ELEMENT,
    SIZES,
    Invalid,
    arguments,
    load,
    plain,
    shrink,
)

__all__ = [
    "Outcome", "check", "is_refusal", "names", "open_queue", "report", "smallest",
]


@dataclass(frozen=True)
class Outcome:
    """What came of one kernel and one step."""

    kind: str
    detail: str = ""
    #: The number of sizes compared, and of those the compiled kernel refused.
    compared: int = 0
    stopped: int = 0


def is_refusal(error: BaseException) -> bool:
    """Whether loopty said no, rather than fell over."""
    if type(error).__module__.partition(".")[0] in ("loopty", "lanky"):
        return True
    if not isinstance(
        error, TypeError | ValueError | AttributeError | NotImplementedError
    ):
        return False
    frame = error.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    module = frame.tb_frame.f_globals.get("__name__", "") if frame else ""
    # an attribute or a call that failed inside loopty is no refusal: loopty
    # raises its refusals itself
    return module.startswith("loopty") and _raised_by_hand(frame)


def _raised_by_hand(frame: Any) -> bool:
    import linecache

    code = frame.tb_frame.f_code
    positions = list(code.co_positions())[frame.tb_lasti // 2]
    line = positions[0] or frame.tb_lineno
    text = linecache.getline(code.co_filename, line).strip()
    return text.startswith("raise")


def _failed(stage: str, error: BaseException) -> Outcome:
    first = str(error).split("\n", 1)[0]
    kind = "refused" if is_refusal(error) else "broken"
    return Outcome(kind, f"{stage}: {type(error).__name__}: {first}")


# {{{ running a compiled kernel


def open_queue() -> Any:
    """A queue on the device ``PYOPENCL_CTX`` names.

    PoCL runs without its optimizer, which has stores run twice: issue 764.
    """
    import pyopencl as cl

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    if queue.device.platform.name == "Portable Computing Language":
        options = os.environ.get("PYOPENCL_BUILD_OPTIONS", "")
        if "-cl-opt-disable" not in options:
            os.environ["PYOPENCL_BUILD_OPTIONS"] = f"{options} -cl-opt-disable".strip()
    return queue


#: Cells kept on each side of an array handed to compiled C, to see a write
#: outside it.
MARGIN = 16


def _padded(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A copy of ``value`` inside a larger buffer of a value it never has."""
    room = np.full(value.size + 2 * MARGIN, -7777, dtype=value.dtype)
    inside = room[MARGIN : MARGIN + value.size].reshape(value.shape)
    inside[...] = value
    return room, inside


def _call(run: Callable, given: dict[str, np.ndarray], queue: Any) -> dict:
    if queue is not None:
        import pyopencl.array as cla

        device = {name: cla.to_device(queue, value) for name, value in given.items()}
        run(**device)
        queue.finish()
        return {name: value.get() for name, value in device.items()}
    rooms = {name: _padded(value) for name, value in given.items()}
    run(**{name: inside for name, (_room, inside) in rooms.items()})
    for name, (room, _inside) in rooms.items():
        if (room[:MARGIN] != -7777).any() or (room[-MARGIN:] != -7777).any():
            raise _Outside(f"the compiled kernel wrote outside {name}")
    return {name: inside for name, (_room, inside) in rooms.items()}


class _Outside(Exception):
    """Compiled code wrote a cell no array has."""


def _built(result: Any, queue: Any) -> Callable:
    """A call for whatever a step returned: a schedule, a dispatch, a library."""
    if hasattr(result, "run") and hasattr(result, "strips"):
        return lambda **given: result.run(**given, executor="c")
    if hasattr(result, "branches"):
        return result.compiled(target="c")
    if hasattr(result, "compiled"):
        return result.compiled(queue) if queue is not None else result.compiled()
    return result


# }}}


# {{{ steps that change the arguments


def _batched(source: str, sizes: dict, seed: int, result: Any, step: str) -> tuple:
    """Three different inputs side by side, and the three results."""
    ranks = {
        name: len(typ.axes) for name, typ in result.term.params if hasattr(typ, "axes")
    }
    first = arguments(source, sizes, seed)
    axis = 0 if "leading" in step else -1
    copies = [(first, plain(source, first, sizes))]
    for other in range(seed + 1, seed + 20):
        given = arguments(source, sizes, other)
        for name, value in first.items():
            if ranks.get(name) == value.ndim:
                given[name] = value  # one array for all copies
        try:
            copies.append((given, plain(source, given, sizes)))
        except Invalid:  # a kernel is only known to have a meaning at ``seed``
            continue
    copies = (copies * 3)[:3]

    def together(at: int) -> dict:
        return {
            name: np.ascontiguousarray(np.stack([c[at][name] for c in copies], axis))
            if ranks.get(name) != value.ndim else value
            for name, value in first.items()
        }

    return together(0), together(1)


def _folding(given: dict[str, np.ndarray], step: str) -> dict[str, np.ndarray]:
    """The arguments with each matrix made one the fold's parity takes."""

    def folded(a: np.ndarray) -> np.ndarray:
        if "'even_odd'" in step:
            return a + a[::-1, ::-1]
        if "'alternating'" in step:
            return a + (-1) ** np.arange(len(a))[:, None] * a[:, ::-1]
        return a + (-1 if "'odd'" in step else 1) * a[:, ::-1]

    return {
        name: np.ascontiguousarray(folded(value)).astype(value.dtype)
        if value.ndim == 2 else value
        for name, value in given.items()
    }


def _adapted(source: str, sizes: dict, seed: int, result: Any, step: str) -> tuple:
    """The arguments of the kernel a step made, what they should become, and back."""
    same = lambda arrays: arrays  # noqa: E731
    if ".batch(" in step:
        return *_batched(source, sizes, seed, result, step), same
    given = arguments(source, sizes, seed)
    if ".fold_symmetric(" in step:
        given = _folding(given, step)
    want = plain(source, given, sizes)
    if ".split_complex(" in step:
        from loopty.schedule.algebraic import join_complex_outputs, split_complex_args

        meta = result._split_complex_meta
        return split_complex_args(given, meta), want, (
            lambda arrays: given | join_complex_outputs(arrays, meta)
        )
    if ".precision('fp32'" in step:
        given = {name: value.astype(np.float32) for name, value in given.items()}
    return given, want, same


# }}}


@library(c="fma", within=1e-14)
def soundness_fma(x: Real, y: Real, z: Real) -> Real:
    return x * y + z


def names(s: Any, k: Any, queue: Any) -> dict[str, Any]:
    """What the text of a step may name."""
    from examples.steps.step_6 import two_passes

    from loopty import running_max
    from loopty.math import exp
    from loopty.perf.profiler import CalibratedDevice
    from loopty.schedule.guards import Divisible, RangeBound

    def staged(schedule: Any, value: Any, at: tuple) -> Any:
        plan = schedule.storage(value)
        plan.stage(name="held", memory="private", at=at)
        return schedule.materialize(plan)

    small = CalibratedDevice(
        target="c", fingerprint="small", device_label="small", dram_bw_gbs=10.0,
        l1_bw_gbs=100.0, compute_gflops=50.0, launch_overhead_us=1.0,
        calibrated_at=0.0, simd_width_bits=256, compute_units=2,
    )
    return {
        "s": s, "k": k, "np": np, "queue": queue, "T": ELEMENT, "small": small,
        "Divisible": Divisible, "RangeBound": RangeBound, "staged": staged,
        "fused": soundness_fma, "two_passes": two_passes, "exp": exp,
        "running_max": running_max,
    }


def _differs(want: dict, got: dict) -> str:
    for name, value in want.items():
        here = np.asarray(got[name])
        if not np.array_equal(value, here):
            where = np.argwhere(value != here)[0]
            at = ", ".join(map(str, where))
            return f"{name}[{at}] is {here[tuple(where)]} and should be " \
                f"{value[tuple(where)]}"
    return ""


def _falsely_refuted(knl: Any) -> str:
    """A fact loopty calls false of a kernel plain Python has shown to be right.

    A cell of a parameter written twice is refuted on purpose, whatever comes out.
    """
    from lanky.ledger import Status

    from loopty.verify.typing import decided_facts

    given = {name for name, _type in knl.term.params}
    for fact in decided_facts(knl.term):
        twice = fact.kind == "disjoint-writes" and fact.provenance["array"] in given
        if fact.status is Status.REFUTED and not twice:
            return f"the kernel is right, and this is refuted: {fact.statement}"
    return ""


#: Steps that ask for the stores between two others after a step has moved them.
#: What they ask is computed when a schedule starts, or read from the build cache.
_AGAIN = re.compile(r"\)\.(substitute|contract)\(|\.ring_buffer\(.*\)\.")


def check(source: str, step: str = "s", queue: Any = None) -> Outcome:
    """Compare a kernel after ``step`` with plain Python at every size.

    A step that depends on what the build cache keeps is taken twice: by the
    first schedule of the kernel, and by one that starts from the cache, as every
    later process does. Both have to end in the same way.
    """
    if not _AGAIN.search(step):
        return _compare(source, step, queue)
    with tempfile.TemporaryDirectory() as empty, pytest.MonkeyPatch.context() as patch:
        patch.setenv("LOOPTY_BUILD_CACHE", empty)
        first = _compare(source, step, queue, "<soundness-again>")
        if first.kind == "wrong":
            return first
        second = _compare(source, step, queue, "<soundness-again>", kept=True)
    if second.kind == "wrong":
        return replace(second, detail=f"from the build cache: {second.detail}")
    if first.kind != second.kind:
        return Outcome("wrong", f"{first.kind}, and from the build cache "
                       f"{second.kind}: {first.detail or second.detail}")
    return first


def _compare(
    source: str, step: str, queue: Any, filename: str = "", kept: bool = False
) -> Outcome:
    """One such comparison, by a schedule read from the build cache if ``kept``.

    The interpreter runs the term the step leaves, where the step keeps the
    arguments; the compiled kernel runs for C, or for OpenCL on ``queue``. The
    facts of the kernel as it stands may not say that it is wrong.
    """
    from loopty import Schedule
    from loopty.ir.interpret import interpret

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        target = "c" if queue is None else "opencl"
        try:
            knl = load(source, filename)
            schedule = Schedule(knl, target=target)
            if kept and not schedule.cached:  # the first trace of a text can have
                knl = load(source, filename)  # a key of its own; later ones share one
                schedule = Schedule(knl, target=target)
        except Exception as error:  # noqa: BLE001 - every one is an answer
            return _failed("trace", error)
        assert not kept or schedule.cached, "the build cache kept nothing"
        scope = names(schedule, knl, queue)
        try:
            result = eval(step, scope)  # noqa: S307 - our own text
            term = getattr(result, "term", None)
        except Exception as error:  # noqa: BLE001
            return _failed("step", error)
        ways: list[tuple[str, Callable]] = []
        # a Python call has no value for a size, nor for ``Fin[n]``
        body = source.split("):\n", 1)[1]
        if step == "s" and not re.search(r"\bFin\[|\b[nm]\b", body):
            ways.append(("the kernel called from Python", lambda **a: knl(**a)))
        if term is not None:
            ways.append(("the interpreter", lambda **a: interpret(term, a)))
        try:
            ways.append(("the compiled kernel", _built(result, queue)))
        except Exception as error:  # noqa: BLE001
            built = _failed("compile", error)
        else:
            built = None
        compared = stopped = 0
        refusal = ""
        for n, m in SIZES:
            shape = {"n": n, "m": m}
            given, want, back = _adapted(source, shape, 0, result, step)
            wrong = []
            for way, run in ways:
                device = queue if way == "the compiled kernel" else None
                copies = {name: value.copy() for name, value in given.items()}
                try:
                    got = back(_call(run, copies, device))
                except _Outside as error:
                    return Outcome("wrong", f"n={n}, m={m}: {error}")
                except Exception as error:  # noqa: BLE001
                    failed = _failed(f"{way} at n={n}, m={m}", error)
                    if failed.kind == "broken":
                        return failed
                    stopped += way == "the compiled kernel"
                    refusal = failed.detail
                    continue
                different = _differs(want, got)
                if different:
                    wrong.append(f"{way}: {different}")
                compared += way == "the compiled kernel"
            if wrong:
                return Outcome("wrong", f"n={n}, m={m}: " + "; ".join(wrong))
        if built is not None:
            return built
        if not compared:
            return Outcome("refused", refusal, stopped=stopped)
        if step == "s" and (denied := _falsely_refuted(knl)):
            return Outcome("wrong", denied)
        return Outcome("agrees", compared=compared, stopped=stopped)


def smallest(source: str, step: str, queue: Any = None, kind: str = "wrong") -> str:
    """The kernel shrunk while the same step still ends in the same way."""
    first = check(source, step, queue)

    def fails(smaller: str) -> bool:
        try:
            found = check(smaller, step, queue)
        except Invalid:
            return False
        same = found.detail.split(":")[:2] == first.detail.split(":")[:2]
        return found.kind == kind and (kind == "wrong" or same)

    return shrink(source, fails)


def report(source: str, step: str, outcome: Outcome) -> str:
    """A failure as someone can paste it into an issue."""
    return f"\n{source}\nstep: {step}\n{outcome.kind}: {outcome.detail}\n"
