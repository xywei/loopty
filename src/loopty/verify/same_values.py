"""Two terms run on the same drawn inputs, for a step whose algebra nothing decides."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty.ir.contract import native_storage
from loopty.ir.term import ArrType, Term

__all__ = ["Comparison", "compare"]

#: How many draws are compared, and how many are tried to get them.
_RUNS = 3
_TRIES = 8

#: The instances of a run: a larger kernel is left uncompared, not waited for.
_MOST = 50_000


@dataclass(frozen=True)
class Comparison:
    """What :func:`compare` saw: ``runs`` inputs, or the ``reason`` there are none."""

    runs: int = 0
    #: The largest difference, beside the largest value of the same array.
    worst: float = 0.0
    reason: str = ""

    #: Whether every run agreed, as far as the two kernels' numbers can.
    agree: bool = False


def _numbers(value: Any) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def _off(old: np.ndarray, new: np.ndarray) -> float | None:
    """The largest difference where ``old`` is finite, or ``None`` if it nowhere is."""
    finite = np.isfinite(old)
    if not finite.any():
        return None
    old, new = old[finite].astype(complex), new[finite].astype(complex)
    if not np.isfinite(new).all():
        return np.inf
    return float(np.max(np.abs(new - old)) / max(1.0, float(np.max(np.abs(old)))))


def _widen(given: dict[str, Any], types: dict[str, Any], seed: int) -> None:
    """Draw unsigned words over all their bits: the drawn ones are below four."""
    rng = np.random.default_rng(seed)
    for name, typ in types.items():
        if isinstance(typ, ArrType) and native_storage(typ.dtype) is not None:
            kind = np.dtype(native_storage(typ.dtype))
            if kind.kind == "u" and typ.domain is None and not any(typ.ragged):
                cells = given[name].numpy()
                cells[...] = rng.integers(
                    0, np.iinfo(kind).max, cells.shape, kind, endpoint=True
                )


def _slack(sort: Any) -> float:
    """What roundoff may leave between two ways to compute an array of ``sort``."""
    kind = np.dtype(native_storage(sort) or np.float64)
    if kind.kind not in "fc":
        return 0.0
    return 1e-6 if np.finfo(kind).eps < 1e-10 else 1e-2


def compare(
    old: Term,
    new: Term,
    *,
    adjust: Callable[[dict[str, Any]], None] | None = None,
    slack: float = 0.0,
) -> Comparison:
    """Interpret both terms on drawn inputs, and measure how far their results differ.

    ``adjust`` changes the drawn inputs in place, where the step holds only for
    some, such as a symmetric matrix, and ``slack`` is a difference the step allows
    beside roundoff. A cell where ``old`` gives no finite number is not compared.
    """
    from loopty.ir.interpret import interpret
    from loopty.ir.quiet import ignored_warnings
    from loopty.verify.faithful import _copy, _NoSample, sample_arguments

    had, has = dict(old.params), dict(new.params)
    if had.keys() != has.keys():
        return Comparison(reason="the two kernels take different arguments")
    outputs = {stmt.assignee.array for stmt in old.stmts} & {
        name for name, typ in had.items() if isinstance(typ, ArrType)
    }
    runs, worst, agree, reason = 0, 0.0, True, "no inputs could be drawn"
    for seed in range(_TRIES):
        try:
            # the new one may take fewer sizes than the old
            given, _sizes = sample_arguments(new, seed=seed)
            if seed % 2:
                _widen(given, has, seed)
            if adjust is not None:
                adjust(given)
            before, after = (
                {name: _copy(value) for name, value in given.items()} for _ in "12"
            )
            with np.errstate(all="ignore"), ignored_warnings():
                interpret(old, before, limit=_MOST)
                interpret(new, after, limit=_MOST)
        except _NoSample as exc:
            reason = str(exc)
            continue
        except Exception as exc:  # noqa: BLE001 - said in the fact, never a crash
            reason = f"{type(exc).__name__}: {exc}"
            continue
        off = {
            name: _off(_numbers(before[name]), _numbers(after[name]))
            for name in outputs
        }
        seen = {name: value for name, value in off.items() if value is not None}
        if not seen:
            reason = "the drawn inputs give no finite result"
            continue
        runs += 1
        worst = max(worst, *seen.values())
        agree = agree and all(
            value <= _slack(had[name].dtype) + slack for name, value in seen.items()
        )
        if runs == _RUNS:
            break
    return Comparison(runs, worst, "" if runs else reason, agree and runs > 0)
