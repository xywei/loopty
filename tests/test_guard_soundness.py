"""A condition numpy may compute otherwise than isl counts it, and numpy's extrema.

isl decides a guard such as ``if i + k < n`` in mathematical integers, and
numpy computes it in the operands' types: where ``i + k`` wraps, the native
run takes the branch the wrapped value chooses. The compiled kernel computes
a guard on a scalar at each point of its loops, in numpy's types, so it
takes that branch too; but the in-bounds facts and the replay that checks a
call on its values both counted isl's points, and an access the wrapped
guard lets through was read out of bounds, silently, where the native run
raises. At sizes where a guard may wrap the call now walks those statements
over their loops with the guard computed natively, raising what the native
run raises, and refuses in words where numpy would run an instance the
kernel leaves out (:class:`loopty.verify.refusal.WrappedCondition`). A sum's ``if``
clause is kept in the term and bounded the same way; the kernel sums over
isl's points, so a clause that may wrap is refused in words.
``numpy.maximum(s, t)`` of an ``int8`` and an ``int16`` is computed by numpy
in int16, and the trace, which follows the comparison numpy makes, would
take ``s`` in int8: it is refused, naming ``loopty.math.fmax``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from lanky.prelude import Int, Nat, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.compiled import SlowCall
from loopty.backends.executor import LoopyExecutor
from loopty.ir.trace import TraceError
from loopty.math import fmax, where
from loopty.verify import refusal as refusal_module
from loopty.verify.refusal import WrappedCondition

pytest.importorskip("loopy")

NEAR = 2**63 - 3


@kernel
def shift_k_nat(k: Nat, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i + k < x.dom.size:
            y[i] = x[i + k]


@kernel
def guarded_nat(k: Nat, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i + k < x.dom.size:
            y[i] = x[i]


@kernel
def guarded_difference(k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i - k < x.dom.size and k <= 0:
            y[i] = x[i]


@kernel
def guarded_unsigned(u: np.uint8, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i < u - 1:
            y[i] = x[i]


@kernel
def flag_nat(k: Nat, y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i + k < y.dom.size:
            y[i] = 1.0


@kernel
def narrow_guard(s: np.int8, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if s + 1 > 0:
            y[i] = x[i]
        else:
            y[i] = -x[i]


@kernel
def clause_sum(k: Nat, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = reduce_sum(x[j] for j in x.dom if j + k < x.dom.size)


@kernel
def clause_shift(k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = reduce_sum(
            x[j + k] for j in x.dom if j + k < x.dom.size and j + k >= 0
        )


def _native(kern, arrays):
    """The native run of ``kern`` on a copy of ``arrays``: its outputs or its error."""
    copied = {
        name: value.copy() if isinstance(value, np.ndarray) else value
        for name, value in arrays.items()
    }
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kern(**copied)
    except Exception as error:  # noqa: BLE001 - compared with the compiled run's
        return error
    return copied


def _compiled(call, arrays):
    """One call on copies of ``arrays``: its outputs or its error, and the replays."""
    before = refusal_module._VALUE_CHECKS[0]
    copied = {
        name: value.copy() if isinstance(value, np.ndarray) else value
        for name, value in arrays.items()
    }
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            call(**copied)
        except Exception as error:  # noqa: BLE001 - compared with the native run's
            return error, refusal_module._VALUE_CHECKS[0] - before
    return copied, refusal_module._VALUE_CHECKS[0] - before


def _agrees_or_refuses(kern, arrays, *, refusal=None):
    """The compiled call and run() do what the native run does, or refuse in words.

    ``refusal`` is what a refusal has to name. Returns the compiled call's
    outcome.
    """
    native = _native(kern, arrays)
    outcomes = [_compiled(Schedule(kern).compiled(), arrays)[0]]

    def ran(**given):
        return LoopyExecutor().run(kern, **given)

    outcomes.append(_compiled(ran, arrays)[0])
    for got in outcomes:
        if isinstance(got, WrappedCondition):
            for word in refusal or ():
                assert word in str(got), (word, str(got))
            continue
        if isinstance(native, Exception):
            assert type(got) is type(native), (got, native)
            continue
        assert not isinstance(got, Exception), (got, native)
        for name, value in native.items():
            if isinstance(value, np.ndarray):
                assert np.array_equal(got[name], value), (name, got[name], value)
    return outcomes[0]


# {{{ a statement's guard


def test_a_guard_that_wraps_raises_as_natively():
    # Natively i + k wraps to a negative number at i = 3, the guard holds and
    # x[-2**63] raises; the replay walked isl's points, none, and the call
    # returned silently.
    arrays = {"k": NEAR, "x": np.arange(6.0), "y": np.zeros(4)}
    assert isinstance(_native(shift_k_nat, arrays), IndexError)
    got = _agrees_or_refuses(shift_k_nat, arrays, refusal=("i + k", "int64"))
    assert isinstance(got, IndexError | WrappedCondition), got


@pytest.mark.parametrize(
    ("kern", "scalars"),
    [
        (guarded_nat, {"k": NEAR}),
        (guarded_difference, {"k": -(2**63 - 2)}),
        (guarded_unsigned, {"u": np.uint8(0)}),
    ],
    ids=["nat", "difference", "unsigned"],
)
def test_an_access_a_wrapped_guard_lets_through_raises_as_natively(kern, scalars):
    # isl's count of the guard keeps x[i] in bounds, so nothing was checked,
    # and the compiled predicate, computed natively, read x[4] and on. (A
    # guard computed in a narrow integer is not read by loopy's bounds check,
    # which refuses such a kernel unless another guard keeps x[i] in bounds;
    # the unsigned one is replayed on its values at every call already.)
    arrays = {**scalars, "x": np.arange(4.0), "y": np.zeros(8)}
    assert isinstance(_native(kern, arrays), IndexError)
    got = _agrees_or_refuses(kern, arrays)
    assert isinstance(got, IndexError | WrappedCondition), got


@pytest.mark.parametrize(
    ("kern", "scalars"),
    [
        (guarded_nat, {"k": 1}),
        (guarded_difference, {"k": -1}),
    ],
    ids=["nat", "difference"],
)
def test_a_guard_that_fits_is_not_replayed(kern, scalars):
    arrays = {**scalars, "x": np.arange(4.0), "y": np.zeros(8)}
    got, replays = _compiled(Schedule(kern).compiled(), arrays)
    assert replays == 0
    assert np.array_equal(got["y"], _native(kern, arrays)["y"])


def test_a_wrapped_guard_the_kernel_computes_natively_runs_as_natively():
    # The kernel computes the guard on k at each point, as numpy does: it
    # writes y[3] as the native run does, after one replay that finds no
    # access out of bounds.
    arrays = {"k": NEAR, "y": np.zeros(4)}
    assert list(_native(flag_nat, arrays)["y"]) == [0.0, 0.0, 0.0, 1.0]
    call = Schedule(flag_nat).compiled()
    got = {"k": NEAR, "y": np.zeros(4)}
    before = refusal_module._VALUE_CHECKS[0]
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        call(**got)
    assert refusal_module._VALUE_CHECKS[0] - before == 1
    assert list(got["y"]) == [0.0, 0.0, 0.0, 1.0]
    (said,) = [str(w.message) for w in caught if w.category is SlowCall]
    assert "condition whose arithmetic may wrap" in said, said
    assert "i + k" in said and "int64" in said, said
    _agrees_or_refuses(flag_nat, arrays)


def test_a_guard_on_a_narrow_scalar_takes_the_native_branch():
    x = np.arange(1.0, 5.0)
    for s in (5, 127):
        arrays = {"s": np.int8(s), "x": x, "y": np.zeros(4)}
        _agrees_or_refuses(narrow_guard, arrays)
    got, replays = _compiled(
        Schedule(narrow_guard).compiled(), {"s": np.int8(5), "x": x, "y": np.zeros(4)}
    )
    assert replays == 0


def test_a_guard_that_wraps_natively_false_everywhere_runs_after_one_replay():
    # i + k wraps only at i = 3, where it is negative and fails i + k >= 0
    # natively as well.
    @kernel
    def shift_k_int(k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if i + k < x.dom.size and i + k >= 0:
                y[i] = x[i + k]

    arrays = {"k": NEAR, "x": np.arange(9.0), "y": np.zeros(4)}
    got, replays = _compiled(Schedule(shift_k_int).compiled(), arrays)
    assert replays == 1
    assert np.array_equal(got["y"], np.zeros(4))


def test_a_guard_on_a_numpy_literal_that_wraps_runs_as_natively():
    # isl does not state the literal's guard, which the kernel computes at
    # each point, in numpy's types, as the native run does.
    @kernel
    def literal(y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if i + np.int64(2**63 - 2) < y.dom.size:
                y[i] = 1.0

    arrays = {"y": np.zeros(4)}
    assert list(_native(literal, arrays)["y"]) == [0.0, 0.0, 1.0, 1.0]
    got = _agrees_or_refuses(literal, arrays, refusal=("int64", "i = "))
    assert not isinstance(got, Exception), got


# }}}


# {{{ a sum's if clause


def test_a_sum_clause_that_wraps_is_refused_in_words():
    x = np.arange(1.0, 7.0)
    arrays = {"k": NEAR, "x": x, "y": np.zeros(2)}
    native = _native(clause_sum, arrays)
    assert list(native["y"]) == [x[3:].sum()] * 2
    got = _agrees_or_refuses(clause_sum, arrays, refusal=("j + k", "int64"))
    assert isinstance(got, WrappedCondition), got


def test_a_sum_clause_on_a_scalar_is_bounded_not_replayed():
    x = np.arange(1.0, 7.0)
    call = Schedule(clause_shift).compiled()
    for k in (1, 0, 2, -2):
        arrays = {"k": k, "x": x, "y": np.zeros(2)}
        got, replays = _compiled(call, arrays)
        assert replays == 0, k
        assert np.array_equal(got["y"], _native(clause_shift, arrays)["y"]), k


def test_the_clause_is_kept_in_the_term():
    (stmt,) = clause_sum.term.stmts
    assert "k" in str(stmt.expr.clause)


# }}}


# {{{ numpy's extrema in the trace


def test_numpy_maximum_of_two_widths_is_refused_at_trace():
    @kernel
    def larger(
        s: np.int8, t: np.int16, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[np.maximum(s, t) + 1]

    arrays = {"s": np.int8(127), "t": np.int16(0), "x": np.arange(300.0),
              "y": np.zeros(2)}
    assert list(_native(larger, arrays)["y"]) == [128.0, 128.0]
    with pytest.raises(TraceError, match=r"loopty\.math\.fmax\(s, t\)") as caught:
        larger.term  # noqa: B018
    assert "int16" in str(caught.value) and "max(s, t)" in str(caught.value)


def test_numpy_minimum_of_two_widths_is_refused_at_trace():
    @kernel
    def smaller(
        s: np.int8, t: np.int16, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[np.minimum(s, t) + 1]

    arrays = {"s": np.int8(127), "t": np.int16(300), "x": np.arange(300.0),
              "y": np.zeros(2)}
    assert list(_native(smaller, arrays)["y"]) == [128.0, 128.0]
    with pytest.raises(TraceError, match=r"loopty\.math\.fmin\(s, t\)"):
        smaller.term  # noqa: B018


def test_numpy_maximum_beside_a_literal_is_refused_at_trace():
    @kernel
    def floor_one(s: np.int8, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = x[np.maximum(s, 1) + 1]

    with pytest.raises(TraceError, match=r"loopty\.math\.fmax"):
        floor_one.term  # noqa: B018


def test_numpy_maximum_of_one_width_follows_the_comparison():
    @kernel
    def same(
        s: np.int8, u: np.int8, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[np.maximum(s, u) + 1]

    x = np.arange(300.0)
    for s, u in ((5, 3), (3, 5)):
        arrays = {"s": np.int8(s), "u": np.int8(u), "x": x, "y": np.zeros(2)}
        got, _replays = _compiled(Schedule(same).compiled(), arrays)
        assert np.array_equal(got["y"], _native(same, arrays)["y"]), (s, u)


def test_a_numpy_function_called_through_a_subscript_is_refused_at_trace():
    @kernel
    def picked(
        s: np.int8, t: np.int16, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[_PICKS[0](s, t) + 1]

    with pytest.raises(TraceError, match="cannot read which function"):
        picked.term  # noqa: B018


_PICKS = (np.maximum,)


def test_loopty_fmax_of_two_widths_runs_as_natively():
    @kernel
    def larger(
        s: np.int8, t: np.int16, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[fmax(s, t) + 1]

    x = np.arange(300.0)
    arrays = {"s": np.int8(127), "t": np.int16(0), "x": x, "y": np.zeros(2)}
    assert list(_native(larger, arrays)["y"]) == [128.0, 128.0]
    got = _agrees_or_refuses(larger, arrays)
    assert not isinstance(got, Exception), got


def test_where_takes_each_operand_in_its_own_type_as_natively():
    @kernel
    def chosen(
        s: np.int8, t: np.int16, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[where(s >= t, s, t) + 1]

    x = np.arange(300.0)
    wraps = {"s": np.int8(127), "t": np.int16(0), "x": x, "y": np.zeros(2)}
    assert isinstance(_native(chosen, wraps), IndexError)
    _agrees_or_refuses(chosen, wraps)
    fits = {"s": np.int8(3), "t": np.int16(200), "x": x, "y": np.zeros(2)}
    _agrees_or_refuses(chosen, fits)


def test_numpy_where_on_a_number_is_refused_at_trace():
    # numpy.where(c, s, t) asks the truth of the number c; the trace took
    # both ways, s in int8 and t in int16, so + 1 wrapped at s = 127 in int8
    # where numpy adds it in int16.
    @kernel
    def chosen(c: Int, s: np.int8, t: np.int16, y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = np.where(c, s, t) + 1

    arrays = {"c": 1, "s": np.int8(127), "t": np.int16(0), "y": np.zeros(2)}
    assert list(_native(chosen, arrays)["y"]) == [128.0, 128.0]
    with pytest.raises(TraceError, match=r"numpy\.where") as caught:
        chosen.term  # noqa: B018
    assert "loopty.math.where" in str(caught.value)


def test_numpy_where_on_an_array_element_is_refused_at_trace():
    # The same, in a subscript: natively x[128], compiled IndexError -128.
    @kernel(non_polyhedral=True)
    def chosen(
        s: np.int8, t: np.int16, m: Arr[Fin[n], Int],  # noqa: F821
        x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[np.where(m[i], s, t) + 1]

    arrays = {"s": np.int8(127), "t": np.int16(0), "m": np.ones(2, dtype=np.int64),
              "x": np.arange(300.0), "y": np.zeros(2)}
    assert list(_native(chosen, arrays)["y"]) == [128.0, 128.0]
    with pytest.raises(TraceError, match=r"numpy\.where"):
        chosen.term  # noqa: B018


def test_loopty_where_on_a_number_runs_as_natively():
    @kernel
    def chosen(
        c: Int, s: np.int8, t: np.int16,
        x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[where(c != 0, s, t) + 1]

    x = np.arange(300.0)
    wraps = {"c": 1, "s": np.int8(127), "t": np.int16(0), "x": x, "y": np.zeros(2)}
    assert isinstance(_native(chosen, wraps), IndexError)
    _agrees_or_refuses(chosen, wraps)
    fits = {"c": 0, "s": np.int8(127), "t": np.int16(3), "x": x, "y": np.zeros(2)}
    _agrees_or_refuses(chosen, fits)


# }}}


# {{{ a statement the kernel counts exactly

C_LOOP = 2**63 - 10


@kernel
def counted_write(k: Nat, y: Arr[Fin[n], Real]):  # noqa: F821
    for j in Fin[k - C_LOOP]:
        if j + k < y.dom.size:
            y[j] = 1.0


@kernel
def counted_read(k: Nat, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for j in Fin[k - C_LOOP]:
        if j + k < x.dom.size:
            y[j] = x[j]


def test_a_counted_statement_whose_guard_wraps_is_not_silently_left_out():
    # With k = 2**63 - 3 the loop runs j in 0..6, and j + k wraps at j = 3, so
    # natively y[3..6] = 1 is written; isl, which counts the guard exactly
    # without wrapping, leaves every instance out, and the compiled call
    # wrote nothing.
    arrays = {"k": NEAR, "y": np.zeros(8)}
    native = _native(counted_write, arrays)
    assert list(native["y"]) == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    got = _agrees_or_refuses(counted_write, arrays, refusal=("j = 3",))
    assert isinstance(got, WrappedCondition), got


def test_a_counted_read_whose_guard_wraps_raises_as_natively():
    # The same with a read x[j] that natively runs past the 3 cells of x.
    arrays = {"k": NEAR, "x": np.arange(3.0), "y": np.zeros(8)}
    assert isinstance(_native(counted_read, arrays), IndexError)
    got = _agrees_or_refuses(counted_read, arrays, refusal=("j = 3",))
    assert isinstance(got, IndexError | WrappedCondition), got


# }}}
