"""Regression tests for #966 (commutativity), #961 (DevEx), and #965 (import)."""

from __future__ import annotations

import inspect
import subprocess
import sys

import numpy as np
import pytest

from loopty import (
    Arr,
    DType,
    Fin,
    IllegalCast,
    Nat,
    Real,
    Schedule,
    TraceError,
    atomic_max,
    atomic_min,
    atomic_or,
    dims,
    kernel,
)
from loopty.ir.flow import dependences as flow_dependences

# {{{ #966: mixed-operator commuting updates on the same cell


def test_mixmax_reproducer_refuses_illegal_interchange() -> None:
    """Exact #966 reproducer: += and atomic_max on one cell do NOT commute."""
    n, m, p = dims("n m p")

    @kernel
    def mixmax(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    y[k] += a[i]
                    atomic_max(y, k, b[j])

    sched = Schedule(mixmax.term)
    assert len(sched._deps) > 0
    assert not flow_dependences(mixmax.term).is_empty()
    assert "agree" in sched._flow_note

    with pytest.raises(IllegalCast):
        sched.interchange(mixmax.j, mixmax.i)

    with pytest.raises(IllegalCast):
        sched.atomic(mixmax.y).on_groups(mixmax.i)

    # Base schedule still executes and matches native Python.
    a = np.array([-7, 3, 5], dtype=np.int64)
    b = np.array([4, -2, 1], dtype=np.int64)
    y_nat = np.array([0, 9], dtype=np.int64)
    y_c = np.array([0, 9], dtype=np.int64)
    mixmax(a, b, y_nat)
    sched.compiled()(a=a, b=b, y=y_c)
    np.testing.assert_array_equal(y_c, y_nat)
    np.testing.assert_array_equal(y_c, np.array([25, 25], dtype=np.int64))


def test_atomic_min_and_atomic_max_do_not_commute() -> None:
    """#966: atomic_min and atomic_max on one cell must carry dependences."""
    n, m, p = dims("n m p")

    @kernel
    def minmax(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_min(y, k, a[i])
                    atomic_max(y, k, b[j])

    sched = Schedule(minmax.term)
    assert len(sched._deps) > 0
    assert not flow_dependences(minmax.term).is_empty()
    with pytest.raises(IllegalCast):
        sched.interchange(minmax.j, minmax.i)


def test_atomic_or_mixed_with_sum_or_max_does_not_commute() -> None:
    """#966: atomic_or does not commute with += or atomic_max."""
    n, m, p = dims("n m p")

    @kernel
    def or_and_add(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_or(y, k, a[i])
                    y[k] += b[j]

    s1 = Schedule(or_and_add.term)
    assert len(s1._deps) > 0
    assert not flow_dependences(or_and_add.term).is_empty()
    with pytest.raises(IllegalCast):
        s1.interchange(or_and_add.j, or_and_add.i)

    @kernel
    def or_and_max(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_or(y, k, a[i])
                    atomic_max(y, k, b[j])

    s2 = Schedule(or_and_max.term)
    assert len(s2._deps) > 0
    assert not flow_dependences(or_and_max.term).is_empty()
    with pytest.raises(IllegalCast):
        s2.interchange(or_and_max.j, or_and_max.i)


def test_same_operator_updates_still_commute() -> None:
    """#966 positive control: matching ops (+=/-=, max/max) still commute."""
    n, m, p = dims("n m p")

    @kernel
    def sum_and_sub(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    y[k] += a[i]
                    y[k] -= b[j]

    s_sum = Schedule(sum_and_sub.term)
    assert len(s_sum._deps) == 0
    assert flow_dependences(sum_and_sub.term).is_empty()
    swapped = s_sum.interchange(sum_and_sub.j, sum_and_sub.i)
    a = np.array([-7, 3, 5], dtype=np.int64)
    b = np.array([4, -2, 1], dtype=np.int64)
    y0 = np.array([0, 9], dtype=np.int64)
    y1 = np.array([0, 9], dtype=np.int64)
    s_sum.compiled()(a=a, b=b, y=y0)
    swapped.compiled()(a=a, b=b, y=y1)
    np.testing.assert_array_equal(y0, y1)

    @kernel
    def max_and_max(
        a: Arr[m, np.int64],
        b: Arr[p, np.int64],
        y: Arr[n, np.int64],
    ):
        for k in y.dom:
            for i in a.dom:
                for j in b.dom:
                    atomic_max(y, k, a[i])
                    atomic_max(y, k, b[j])

    s_max = Schedule(max_and_max.term)
    assert len(s_max._deps) == 0
    assert flow_dependences(max_and_max.term).is_empty()
    s_max.interchange(max_and_max.j, max_and_max.i)


# }}}


# {{{ #961: Compiled.__call__ positional args, no-op interchange, and range(n)


def test_compiled_call_accepts_positional_args_and_exposes_signature() -> None:
    """#961.1: Host Compiled.__call__ matches @kernel positional signature."""

    @kernel
    def stencil_1d(
        n: Nat,
        u: Arr[Fin[n + 2], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = 0.25 * u[i] + 0.5 * u[i + 1] + 0.25 * u[i + 2]

    fn = Schedule(stencil_1d).split(stencil_1d.i, 16).compile()

    sig = inspect.signature(fn)
    assert list(sig.parameters)[:3] == ["n", "u", "out"]

    u = np.linspace(0.0, 10.0, 102, dtype=np.float64)
    out_nat = np.zeros(100, dtype=np.float64)
    out_pos = np.zeros(100, dtype=np.float64)
    out_mix = np.zeros(100, dtype=np.float64)
    out_kw = np.zeros(100, dtype=np.float64)

    stencil_1d(100, u, out_nat)
    fn(100, u, out_pos)
    fn(100, u, out=out_mix)
    fn(n=100, u=u, out=out_kw)

    np.testing.assert_allclose(out_pos, out_nat)
    np.testing.assert_allclose(out_mix, out_nat)
    np.testing.assert_allclose(out_kw, out_nat)

    # Extra positional arguments raise a clear TypeError.
    with pytest.raises(TypeError, match="takes at most 3 positional arguments"):
        fn(100, u, out_pos, 999)

    # Host target still rejects queue= keyword.
    with pytest.raises(TypeError, match="does not accept queue="):
        fn(n=100, u=u, out=out_kw, queue=object())


def test_polymorphic_compiled_call_accepts_positional_args_on_host() -> None:
    """#961.1: Host PolymorphicCompiled.__call__ also binds positional args."""
    T = DType("T")

    @kernel
    def scale(
        x: Arr[Fin[n], T],  # noqa: F821
        y: Arr[Fin[n], T],  # noqa: F821
    ) -> None:
        for i in x.dom:
            y[i] = 2 * x[i]

    fn = Schedule(scale, target="c").compile()
    sig = inspect.signature(fn)
    assert list(sig.parameters)[:2] == ["x", "y"]

    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y = np.zeros_like(x)
    fn(x, y)
    np.testing.assert_allclose(y, 2.0 * x)


def test_interchange_warns_on_silent_identity_noop() -> None:
    """#961.2: interchange(i, j) on an (i, j) nest emits a clear warning with a hint."""
    import warnings

    @kernel
    def copy_2d(
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        b: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ) -> None:
        for i, j in b.dom:
            b[i, j] = a[i, j]

    base = Schedule(copy_2d)
    with pytest.warns(UserWarning, match="already in order") as caught:
        noop = base.interchange(copy_2d.i, copy_2d.j)
    msg = str(caught[0].message)
    assert "interchange(copy_2d.j, copy_2d.i)" in msg
    assert "reorder(" in msg
    assert noop.order == ("i", "j")

    # Swapping and explicit reorder(...) emit no identity-interchange warning.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        swapped = base.interchange(copy_2d.j, copy_2d.i)
        same = base.reorder(copy_2d.i, copy_2d.j)
    assert swapped.order == ("j", "i")
    assert same.order == ("i", "j")
    assert not [w for w in rec if "already in order" in str(w.message)]


def test_range_over_symbolic_size_raises_helpful_trace_error() -> None:
    """#961.3: for i in range(n) inside @kernel raises TraceError suggesting Fin[n]."""

    @kernel
    def bad_range(n: Nat, x: Arr[Fin[n], Real]) -> None:  # noqa: F821
        for i in range(n):
            x[i] = 1.0

    with pytest.raises(TraceError) as exc_info:
        _ = bad_range.term
    msg = str(exc_info.value)
    assert "range(n)" in msg
    assert "Fin[n]" in msg

    @kernel
    def bad_range_expr(n: Nat, x: Arr[Fin[n + 1], Real]) -> None:  # noqa: F821
        for i in range(n + 1):
            x[i] = 1.0

    with pytest.raises(TraceError) as exc_info2:
        _ = bad_range_expr.term
    msg2 = str(exc_info2.value)
    assert "range(n + 1)" in msg2
    assert "Fin[n + 1]" in msg2

    # Concrete Python range(4) unrolled loop continues to trace normally.
    @kernel
    def concrete_range(x: Arr[Fin[4], Real]) -> None:
        for i in range(4):
            x[i] = 1.0

    assert len(concrete_range.term.stmts) == 4


# }}}


# {{{ #965: lazy-load islpy, loopy, and backends.lower on Schedule import


def test_importing_schedule_does_not_eagerly_load_heavy_compiler_modules() -> None:
    """#965: importing Schedule must not eagerly import islpy, loopy, or lower."""
    probe = """from __future__ import annotations
import sys
from loopty import Arr, Fin, Nat, Real, Schedule, kernel

forbidden = [
    m for m in ("islpy", "loopy", "loopty.backends.lower") if m in sys.modules
]
assert not forbidden, f"Eagerly imported heavy modules on Schedule import: {forbidden}"

# Verify Schedule still works end-to-end once actually invoked.
@kernel
def add_one(n: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
    for i in Fin[n]:
        y[i] = x[i] + 1.0

import numpy as np
fn = Schedule(add_one).split(add_one.i, 4).compile()
x = np.arange(8, dtype=np.float64)
y = np.zeros(8, dtype=np.float64)
fn(8, x, y)
np.testing.assert_allclose(y, x + 1.0)
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
