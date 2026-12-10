"""The kernels :func:`loopty.platform.measure` times: each a loopty kernel.

A platform's costs are measured with kernels loopty lowers, compiles and
calls exactly as it does a user's, with the same toolchain, flags and
contraction policy, so that a cost is what the same operation costs in a
kernel. Each is a loop over ``i`` of one statement:

* an operator applied in a chain to ``x[i]``, eight times for an
  arithmetic operator and four for a division, so that the arithmetic and
  not the load is what the time grows with;
* a function of ``x[i]``, once;
* ``y[i] = x[i]``, the copy every other time is measured from;
* ``y[i] = a[i] + s * b[i]``, the stream, at footprints from the first cache
  to memory;
* ``y[i] = t[idx[i]]``, a gather from a table through an index array, which
  is what reading a precomputed table costs.

The functions here are not decorated: :func:`kernels` makes each a
:class:`loopty.kernel.Kernel` when it is asked, which registers nothing, so
that importing this module adds nothing to a file's ledger.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lanky.prelude import Real

from loopty import math as lm
from loopty.arr import Arr
from loopty.idx import Fin

__all__ = ["CHAIN", "Operator", "functions", "kernels", "operators"]

#: How many times a cheap operator is applied to one element.
CHAIN = 8


def micro_copy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """The copy the other times are measured from."""
    for i in y.dom:
        y[i] = x[i]


def micro_add(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Eight additions."""
    for i in y.dom:
        t = x[i]
        t = t + 0.5
        t = t + 0.5
        t = t + 0.5
        t = t + 0.5
        t = t + 0.5
        t = t + 0.5
        t = t + 0.5
        t = t + 0.5
        y[i] = t


def micro_mul(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Eight multiplications."""
    for i in y.dom:
        t = x[i]
        t = t * 1.0000001
        t = t * 1.0000001
        t = t * 1.0000001
        t = t * 1.0000001
        t = t * 1.0000001
        t = t * 1.0000001
        t = t * 1.0000001
        t = t * 1.0000001
        y[i] = t


def micro_fma(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Eight multiply-adds, which the build may fuse (an approx output)."""
    for i in y.dom:
        t = x[i]
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        y[i] = t


def micro_fma_exact(x: Arr[Fin[n], Real.exact], y: Arr[Fin[n], Real.exact]):
    """Eight multiply-adds in two roundings each (an exact output)."""
    for i in y.dom:
        t = x[i]
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        t = t * 0.5 + 0.5
        y[i] = t


def micro_div(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Four divisions."""
    for i in y.dom:
        t = x[i]
        t = 1.5 / t
        t = 1.5 / t
        t = 1.5 / t
        t = 1.5 / t
        y[i] = t


def micro_pow(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """A power of a real exponent, the C library's ``pow``."""
    for i in y.dom:
        y[i] = x[i] ** 1.5


def micro_stream(
    a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], s: Real, y: Arr[Fin[n], Real]
):
    """The stream: two loads, a multiply-add and a store per element."""
    for i in y.dom:
        y[i] = a[i] + s * b[i]


def micro_gather(t: Arr[Fin[m], Real], idx: Arr[Fin[n], Fin[m]], y: Arr[Fin[n], Real]):
    """A table read through an index array."""
    for i in y.dom:
        y[i] = t[idx[i]]


def _unary(name: str) -> Callable[..., Any]:
    """``y[i] = f(x[i])`` for the function ``name`` of :mod:`loopty.math`."""
    function = getattr(lm, name)

    def body(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = function(x[i])

    body.__name__ = body.__qualname__ = f"micro_{name}"
    body.__doc__ = f"{name} of each element, once."
    return body


@dataclass(frozen=True)
class Operator:
    """One operator a platform measures: what it is, how, over which arguments.

    ``key`` names it in the platform file (``exp.f64``); ``real`` is the
    real operation it implements and ``impl`` how the build computes it;
    ``body`` the kernel's function; ``domain`` the range ``x`` is drawn in;
    ``per`` how many times one element applies it.
    """

    key: str
    real: str
    impl: str
    body: Callable[..., Any]
    domain: tuple[float, float]
    per: int


#: The library functions measured where :mod:`loopty.math` has them, each with
#: the range its argument is drawn in: a library function's cost depends on
#: the argument.
_FUNCTIONS = (
    ("sqrt", (0.5, 2.0)),
    ("exp", (-30.0, 0.0)),
    ("log", (0.5, 2.0)),
    ("sin", (-3.14159, 3.14159)),
    ("cos", (-3.14159, 3.14159)),
    ("tanh", (-4.0, 4.0)),
    ("erf", (0.0, 6.0)),
    ("erfc", (0.0, 6.0)),
)


def functions() -> tuple[tuple[str, tuple[float, float]], ...]:
    """The library functions of :data:`_FUNCTIONS` :mod:`loopty.math` has here."""
    return tuple((name, domain) for name, domain in _FUNCTIONS if hasattr(lm, name))


def operators() -> tuple[Operator, ...]:
    """Every operator measured: the arithmetic, then the functions there are."""
    out = [
        Operator("add.f64", "+", "instruction", micro_add, (1.0, 2.0), CHAIN),
        Operator("mul.f64", "*", "instruction", micro_mul, (1.0, 2.0), CHAIN),
        Operator(
            "fma.f64", "a*b+c", "as the build contracts", micro_fma, (1.0, 2.0), CHAIN
        ),
        Operator(
            "fma-exact.f64",
            "a*b+c",
            "two roundings (contraction off)",
            micro_fma_exact,
            (1.0, 2.0),
            CHAIN,
        ),
        Operator("div.f64", "/", "instruction", micro_div, (1.0, 2.0), 4),
        Operator("pow.f64", "pow", "libm pow", micro_pow, (0.5, 2.0), 1),
    ]
    for name, domain in functions():
        out.append(
            Operator(f"{name}.f64", name, f"libm {name}", _unary(name), domain, 1)
        )
    return tuple(out)


def kernels(bodies: Any) -> dict[str, Any]:
    """Each function a :class:`~loopty.kernel.Kernel`, registered nowhere, by name."""
    from loopty.kernel import Kernel

    return {body.__name__: Kernel(body) for body in bodies}
