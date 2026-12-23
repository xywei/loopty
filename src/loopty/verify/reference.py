"""A kernel's term evaluated in high precision: the reference a search measures ag..."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from loopty.ir.interpret import InterpretError, _Run
from loopty.ir.term import Term

__all__ = ["PRECISIONS", "Reference", "reference", "relative_errors"]

#: The precisions, in bits, the term is evaluated at, in turn.
PRECISIONS = (128, 256, 512, 1024)

#: Two evaluations of a cell agree when they differ by no more than this,
AGREEMENT_BITS = 100


def _mpmath() -> Any:
    try:
        import mpmath
    except ImportError as exc:  # pragma: no cover - mpmath is in the dev group
        raise ImportError(
            "the high-precision reference needs mpmath, which is not installed; "
            "install loopty's 'precision' extra, pip install 'loopty[precision]'"
        ) from exc
    return mpmath


#: The calls of a term, by name, and the mpmath function that computes each.
_MPMATH = {
    "sqrt": "sqrt",
    "exp": "exp",
    "log": "log",
    "log10": "log10",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "erf": "erf",
    "erfc": "erfc",
    "expm1": "expm1",
    "log1p": "log1p",
    "floor": "floor",
    "ceil": "ceil",
    "fabs": "fabs",
}


def _lifted(value: Any) -> Any:
    """``value`` as an mpmath number where it is floating or complex, exactly."""
    mpmath = _mpmath()
    if isinstance(value, bool | np.bool_):
        return value
    if isinstance(value, float | np.floating):
        # float() of a binary32 or binary64 number is exact
        return mpmath.mpf(float(value))
    if isinstance(value, complex | np.complexfloating):
        return mpmath.mpc(complex(value))
    return value


class _Cells:
    """An array the reference writes: its cells as mpmath numbers."""

    domain = None

    def __init__(self, base: Any) -> None:
        self.over = getattr(base, "domain", None)
        self.given = base
        self.base = np.asarray(base.numpy() if hasattr(base, "numpy") else base)
        self.written: dict[tuple[int, ...], Any] = {}

    @staticmethod
    def _index(key: Any) -> tuple[int, ...]:
        if isinstance(key, tuple):
            return tuple(int(item) for item in key)
        return (int(key),)

    def __getitem__(self, key: Any) -> Any:
        index = self._index(key)
        if index in self.written:
            return self.written[index]
        if self.over is not None:
            return _lifted(self.given[index])
        return _lifted(self.base[index])

    def __setitem__(self, key: Any, value: Any) -> None:
        self.written[self._index(key)] = _lifted(value)

    def numpy(self) -> np.ndarray:
        if self.over is not None:
            points = self.over.points()
            out = np.empty(len(points), dtype=object)
            for position, point in enumerate(points):
                out[position] = self[point]
            return out
        out = np.empty(self.base.shape, dtype=object)
        for index in np.ndindex(*self.base.shape):
            out[index] = _lifted(self.base[index])
        for index, value in self.written.items():
            out[index] = value
        return out


class _Lifted(_Run):
    """The interpreter's walk, with floating values and arithmetic in mpmath."""

    def __init__(self, term: Term, arguments: Mapping[str, Any]) -> None:
        super().__init__(term, arguments)
        self.binary64: set[str] = set()
        floating = {"f", "c"}
        for name in list(self.arrays):
            array = self.arrays[name]
            values = array.numpy() if hasattr(array, "numpy") else np.asarray(array)
            if values.dtype.kind not in floating:
                continue
            if name not in self.written:
                continue
            if getattr(array, "is_ragged", False):
                raise InterpretError(
                    f"the high-precision reference holds {name} over a box or a "
                    "domain, and it is ragged"
                )
            domain = getattr(array, "domain", None)
            if domain is not None and getattr(domain, "union", False):
                raise InterpretError(
                    f"the high-precision reference holds {name} over a box or a "
                    "domain, and it is over a union of domains"
                )
            self.arrays[name] = _Cells(array)

    def read(self, array: str, indices: Sequence[Any], env: Mapping[str, Any]) -> Any:
        return _lifted(super().read(array, indices, env))

    def variable(self, name: str, env: Mapping[str, Any]) -> Any:
        return _lifted(super().variable(name, env))

    def value(self, node: Any, env: Mapping[str, Any]) -> Any:
        if isinstance(node, float | np.floating | complex | np.complexfloating) and (
            not isinstance(node, bool | np.bool_)
        ):
            return _lifted(node)
        return super().value(node, env)

    def call(self, node: Any, env: Mapping[str, Any]) -> Any:
        import pymbolic.primitives as prim

        mpmath = _mpmath()
        function = node.function
        name = function.name if isinstance(function, prim.Variable) else None
        arguments = [self.value(arg, env) for arg in node.parameters]
        if name in _MPMATH:
            return getattr(mpmath, _MPMATH[name])(*arguments)
        if name == "log2":
            return mpmath.log(arguments[0], 2)
        if name == "exp2":
            return mpmath.power(2, arguments[0])
        if name in ("bessel_j", "bessel_y"):
            # loopty.math's Bessel functions of an integer order
            bessel = mpmath.besselj if name == "bessel_j" else mpmath.bessely
            return bessel(arguments[0], arguments[1])
        if name == "abs":
            return abs(arguments[0])
        if name in ("pow", "ipow"):
            return mpmath.power(arguments[0], arguments[1])
        if name in ("fmin", "fmax"):
            pick = min if name == "fmin" else max
            return pick(arguments[0], arguments[1])
        if name == "real":
            return mpmath.re(arguments[0])
        if name == "imag":
            return mpmath.im(arguments[0])
        if name == "conj":
            return mpmath.conj(arguments[0])
        from loopty.ir.contract import CONVERSIONS
        from loopty.ir.interpret import _FUNCTIONS

        if name in CONVERSIONS and CONVERSIONS[name].kind in "fc":
            # a conversion into a floating type rounds the program's value,
            # and the math as written does not
            return arguments[0]
        lowered = [
            float(arg)
            if isinstance(arg, mpmath.mpf)
            else complex(arg)
            if isinstance(arg, mpmath.mpc)
            else arg
            for arg in arguments
        ]
        given = self.scalars.get(name) if name is not None else None
        if callable(given) and not isinstance(given, np.generic):
            found = given
        else:
            found = _FUNCTIONS.get(name) if name is not None else None
        if found is None and name is not None:
            # a function of a target's library without a counterpart here:
            # its Python reference, in binary64
            from loopty.ir.library import native_function

            found = native_function(name)
        if found is None:
            raise InterpretError(f"the high-precision reference has no function {name}")
        # anything else in binary64, and the reference says so
        if name not in CONVERSIONS:
            self.binary64.add(str(name))
        return _lifted(found(*lowered))


@dataclass
class Reference:
    """What a term computes in high precision, cell by cell."""

    values: dict[str, np.ndarray]
    stable: dict[str, np.ndarray]
    precision: dict[str, np.ndarray]
    binary64: tuple[str, ...] = ()
    evaluations: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def unstable(self) -> int:
        """How many cells no two precisions agreed on: excluded, and counted."""
        return int(sum(int((~mask).sum()) for mask in self.stable.values()))


def _copies(arguments: Mapping[str, Any]) -> dict[str, Any]:
    from loopty.backends.executor import _copy

    return {name: _copy(value) for name, value in arguments.items()}


def _agree(a: Any, b: Any, bits: int) -> bool:
    mpmath = _mpmath()
    if a == b:
        return True
    try:
        scale = abs(b)
        return abs(a - b) <= mpmath.ldexp(scale, -bits)
    except TypeError:
        return False


def reference(
    term: Term,
    arguments: Mapping[str, Any],
    *,
    precisions: Sequence[int] = PRECISIONS,
    agreement: int = AGREEMENT_BITS,
    limit: int | None = 2_000_000,
    evaluator: type[_Lifted] = _Lifted,
) -> Reference:
    """What ``term`` computes on ``arguments``, in precision that has settled."""
    mpmath = _mpmath()
    runs: list[dict[str, np.ndarray]] = []
    calls: set[str] = set()

    def at(bits: int) -> dict[str, np.ndarray]:
        with mpmath.workprec(bits):
            run = evaluator(term, _copies(arguments))
            out = run.run(limit)
            calls.update(run.binary64)
            return {
                name: np.asarray(value, dtype=object) for name, value in out.items()
            }

    precisions = tuple(precisions)
    if len(precisions) < 2:
        raise ValueError("the reference compares at least two precisions")
    runs.append(at(precisions[0]))
    runs.append(at(precisions[1]))
    values = {name: runs[1][name].copy() for name in runs[1]}
    stable: dict[str, np.ndarray] = {}
    precision: dict[str, np.ndarray] = {}
    for name, value in values.items():
        mask = np.zeros(value.shape, dtype=bool)
        bits = np.zeros(value.shape, dtype=np.int64)
        for index in np.ndindex(*value.shape):
            if _agree(runs[0][name][index], value[index], agreement):
                mask[index] = True
                bits[index] = precisions[1]
        stable[name] = mask
        precision[name] = bits
    previous = runs[1]
    for bits in precisions[2:]:
        if all(mask.all() for mask in stable.values()):
            break
        current = at(bits)
        for name, value in values.items():
            mask = stable[name]
            for index in zip(*np.nonzero(~mask), strict=False):
                if _agree(previous[name][index], current[name][index], agreement):
                    mask[index] = True
                    value[index] = current[name][index]
                    precision[name][index] = bits
        previous = current
        runs.append(current)
    return Reference(
        values=values,
        stable=stable,
        precision=precision,
        binary64=tuple(sorted(calls)),
        evaluations=len(runs),
    )


def relative_errors(got: Any, ref: Reference, name: str) -> dict[str, Any]:
    """How far the binary64 ``got`` is from the reference, cell by cell."""
    mpmath = _mpmath()
    want = ref.values[name]
    mask = ref.stable[name]
    got = np.asarray(got)
    if got.shape != want.shape:
        raise ValueError(
            f"{name} is {got.shape} compiled and {want.shape} in the reference"
        )
    cells = [index for index in np.ndindex(*want.shape) if mask[index]]
    if not cells:
        return {
            "max": float("nan"),
            "p99": float("nan"),
            "bits": float("nan"),
            "compared": 0,
            "excluded": int((~mask).sum()),
        }
    scale = max(float(abs(want[index])) for index in cells)
    floor = 1e-3 * scale
    errors = []
    bits = []
    for index in cells:
        exact = want[index]
        value = got[index]
        if isinstance(value, complex | np.complexfloating):
            difference = abs(mpmath.mpc(complex(value)) - exact)
        else:
            difference = abs(mpmath.mpf(float(value)) - exact)
        magnitude = max(float(abs(exact)), floor)
        error = float(difference) / magnitude if magnitude > 0 else float(difference)
        if not np.isfinite(
            float(value) if not isinstance(value, complex) else abs(value)
        ):
            error = float("inf")
        errors.append(error)
        rounded = (
            float(exact) if not isinstance(exact, mpmath.mpc) else abs(complex(exact))
        )
        ulp = float(np.spacing(np.float64(abs(rounded)))) or float(
            np.spacing(np.float64(0))
        )
        bits.append(float(np.log2(1.0 + float(difference) / ulp)))
    errors_array = np.array(errors)
    # Linear interpolation involving infinity can subtract inf from inf
    # and turn an overflow into a NaN (ignored by search.accuracy).
    if np.isposinf(errors_array).any():
        ordered = np.sort(errors_array)
        lo, remainder = divmod(99 * (len(ordered) - 1), 100)
        hi = lo + bool(remainder)
        if np.isposinf(ordered[hi]):
            p99 = float("inf")
        else:
            p99 = ordered[lo] + (ordered[hi] - ordered[lo]) * (remainder / 100)
    else:
        p99 = np.percentile(errors_array, 99)
    return {
        "max": float(np.max(errors_array)),
        "p99": float(p99),
        "bits": float(np.mean(bits)),
        "compared": len(cells),
        "excluded": int((~mask).sum()),
    }
