"""Index arithmetic in a numpy integer is bounded at each size, not replayed.

isl counts in mathematical integers, so an in-bounds fact about ``x[i + k]``
or ``x[idx[i] + 1]`` holds natively only where numpy computes the index
exactly: ``b[i] + 1`` of an ``np.int8`` ``b`` wraps at 127. A compiled call
used to replay the body in Python on its arguments at every call for any
such subscript, about 30 us per loop point. Now each operation of a
subscript, and of a condition that narrows its loops, is bounded at the
call's sizes and scalars in the dtypes numpy computes it in
(:func:`loopty.verify.refusal.subscript_spans`); where every one fits, the facts
apply and nothing is replayed, and where one may not, the call replays and
says which and why (:class:`loopty.backends.compiled.SlowCall`).
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest
from lanky.prelude import Int, Nat, Real
from lanky.terms import Abs

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.compiled import SlowCall
from loopty.backends.executor import LoopyExecutor
from loopty.math import where
from loopty.verify import refusal as refusal_module

pytest.importorskip("loopy")


@kernel
def shift_one(x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i + 1 < x.dom.size:
            y[i] = x[i + 1]


@kernel
def shift_k_nat(k: Nat, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i + k < x.dom.size:
            y[i] = x[i + k]


@kernel
def shift_k_int(k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i + k < x.dom.size and i + k >= 0:
            y[i] = x[i + k]


@kernel
def gather(
    idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def gather_plus_one(
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    x: Arr[Fin[m + 1], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i] + 1]


@kernel(non_polyhedral=True)
def inner_narrow(
    b: Arr[Fin[n], np.int8], k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[b[i] + 1 + k]


@kernel(non_polyhedral=True)
def one_node(
    b: Arr[Fin[n], np.int8], k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[b[i] + k]


@kernel
def narrow_scalar(
    s: np.int16, k: Int, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if s + 1 + k + i < x.dom.size and s + 1 + k + i >= 0:
            y[i] = x[s + 1 + k + i]


@kernel
def larger_of(
    s: np.int8, t: np.int16, x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[max(s, t) + 1]


@kernel
def narrow_fin(
    idx: Arr[Fin[n], Fin[128]],  # noqa: F821
    x: Arr[Fin[129], Real],
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i] + 1]


@kernel(non_polyhedral=True)
def absolute(
    b: Arr[Fin[n], np.int8], x: Arr[Fin[200], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[abs(b[i])]


@kernel
def rewritten_index(
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    x: Arr[Fin[m + 1], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        idx[i] = x.dom.size - 1
    for i in y.dom:
        y[i] = x[idx[i] + 1]


@kernel
def written_gather(
    idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        idx[i] = 0
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def chosen_narrow(s: np.int8, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[where(s + 1 > 0, i, i + 1000)]


@kernel
def explicit_count(
    s: np.int8, cnt: Arr[Fin[n], Nat], y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(1.0 for j in Fin[cnt[s + 1]])


@kernel
def ragged_count(
    s: np.int8,
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(1.0 for j in val.dom[s + 1])


@kernel
def masked_narrow(
    a: Arr[Fin[n], Real], b: Arr[Fin[n], np.int8], y: Arr[Fin[n], np.int8],  # noqa: F821
):
    for i in y.dom:
        if a[i] > 0.0:
            y[i] = b[i] + i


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


def _calls(call, kern, arrays, times=5):
    """Call ``call`` on copies of ``arrays``: the replays and the warnings.

    The outputs of the last call are compared with the native run's.
    """
    before = refusal_module._VALUE_CHECKS[0]
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        for _ in range(times):
            got = {
                name: value.copy() if isinstance(value, np.ndarray) else value
                for name, value in arrays.items()
            }
            call(**got)
    replays = refusal_module._VALUE_CHECKS[0] - before
    slow = [str(w.message) for w in caught if w.category is SlowCall]
    native = _native(kern, arrays)
    assert not isinstance(native, Exception), native
    for name, value in native.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(got[name], value), (name, got[name], value)
    return replays, slow


def _measured(name, size):
    rng = np.random.default_rng(0)
    if name == "shift_one":
        return {"x": rng.normal(size=size + 1), "y": np.zeros(size)}
    if name in ("shift_k_nat", "shift_k_int"):
        return {"k": 2, "x": rng.normal(size=size + 2), "y": np.zeros(size)}
    idx = rng.integers(0, size, size).astype(np.int32)
    if name == "gather":
        return {"idx": idx, "x": rng.normal(size=size), "y": np.zeros(size)}
    return {"idx": idx, "x": rng.normal(size=size + 1), "y": np.zeros(size)}


@pytest.mark.parametrize(
    "kern", [shift_one, shift_k_nat, shift_k_int, gather, gather_plus_one]
)
def test_index_arithmetic_on_scalars_and_index_cells_is_not_replayed(kern):
    call = Schedule(kern).compiled()
    replays, slow = _calls(call, kern, _measured(kern.__name__, 1000))
    assert replays == 0
    assert slow == []


def test_an_index_cell_plus_one_inside_a_longer_axis_is_in_bounds():
    from lanky.ledger import Status

    from loopty.verify.oracle import IslOracle
    from loopty.verify.typing import in_bounds_facts

    (fact,) = [
        fact
        for fact in in_bounds_facts(gather_plus_one.term, "gather_plus_one")
        if fact.statement.startswith("x[idx[i] + 1]")
    ]
    assert "idx[i] : Fin(m)" in fact.statement, fact.statement
    established = IslOracle().establish(fact)
    assert established is not None and established.status is Status.DECIDED


def test_an_inner_narrow_node_in_a_subscript_replays():
    # b[i] + 1 is an int8 addition natively, inside a sum computed in int64:
    # checking only the outer sum would pass, and the native run would read
    # x[k - 128] where the facts count x[k + 128].
    call = Schedule(inner_narrow).compiled()
    arrays = {
        "b": np.array([127, 0], np.int8), "k": 200,
        "x": np.arange(400.0), "y": np.zeros(2),
    }
    replays, slow = _calls(call, inner_narrow, arrays, times=2)
    assert replays == 2
    (said,) = slow
    assert "b[i] + 1" in said and "int8" in said, said
    assert "declare b's elements fin[m] or int" in said.lower(), said
    assert "conversion" not in said, said
    assert "np.int64(" not in said, said
    spans = inner_narrow.term.subscript_spans
    assert any(str(span.dtypes[0]) == "int8" for span in spans), spans


def test_one_node_beside_an_int64_is_bounded_by_the_cells_dtype():
    # b[i] + k is computed in int64, and b's int8 cells range over -128 .. 127,
    # so with k >= 128 the read stays inside x, decided at these sizes.
    call = Schedule(one_node).compiled()
    arrays = {
        "b": np.array([127, -128], np.int8), "k": 200,
        "x": np.arange(400.0), "y": np.zeros(2),
    }
    replays, slow = _calls(call, one_node, arrays)
    assert replays == 0
    assert slow == []


def test_a_narrow_scalar_is_bounded_at_each_call():
    call = Schedule(narrow_scalar).compiled()
    x, y = np.arange(32800.0), np.zeros(3)
    fits = {"s": np.int16(32766), "k": 0, "x": x, "y": y}
    wraps = {"s": np.int16(32767), "k": 0, "x": x, "y": y}
    assert _calls(call, narrow_scalar, fits, times=2) == (0, [])
    replays, slow = _calls(call, narrow_scalar, wraps, times=2)
    assert replays == 2
    (said,) = slow
    assert "s + 1" in said and "int16" in said and "s is 32767" in said, said
    assert "declare s as int" in said.lower(), said
    # Back to a value that fits, on the same arrays: asked again, not served
    # from the call before.
    assert _calls(call, narrow_scalar, fits, times=2)[0] == 0


def test_an_integer_scalar_is_read_at_each_call():
    schedule = Schedule(shift_k_int)
    # On an empty shifted domain loopy could start at -k and end at n-1.
    # Check this before trying the huge shift so a regression fails promptly.
    from loopty.verify.named import param_names

    (domain,) = schedule.kernel.default_entrypoint.domains
    assert "k" not in param_names(domain)
    call = schedule.compiled()
    x, y = np.arange(9.0), np.zeros(4)
    for k in (0, 5, 0, -3, -(2**63)):
        replays, slow = _calls(call, shift_k_int, {"k": k, "x": x, "y": y}, times=2)
        assert (replays, slow) == (0, []), k
    replays, _slow = _calls(
        call, shift_k_int, {"k": 2**63 - 3, "x": x, "y": y}, times=2
    )
    assert replays == 2


def test_a_scalar_near_the_int64_limit_still_replays():
    call = Schedule(shift_k_nat).compiled()
    before = refusal_module._VALUE_CHECKS[0]
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            call(k=2**63 - 3, x=np.arange(6.0), y=np.zeros(4))
        except IndexError:
            pass
    assert refusal_module._VALUE_CHECKS[0] - before == 1
    (said,) = [str(w.message) for w in caught if w.category is SlowCall]
    assert "i + k" in said and "int64" in said and "k is" in said, said


def test_disagreeing_samples_are_checked_against_every_dtype():
    from loopty.ir.contract import resolve_sizes
    from loopty.verify.refusal import Span, _span_fault

    term = larger_of.term
    span = next(span for span in term.subscript_spans if "t" in str(span.expr))
    dtypes = (np.dtype(np.int16), np.dtype(np.int8))
    both = Span(span.expr, dtypes, span.points, span.stmt)
    x, y = np.arange(300.0), np.zeros(3)

    def sizes(t):
        given = {"s": np.int8(5), "t": np.int16(t), "x": x, "y": y}
        return resolve_sizes(dict(term.params), given)

    small, large = sizes(100), sizes(200)
    assert _span_fault(term, both, small) is None
    said = _span_fault(term, both, large)
    assert said is not None and "int8" in said, said
    assert _span_fault(term, span, large) is None


def test_the_larger_of_two_narrow_scalars_runs_as_natively():
    call = Schedule(larger_of).compiled()
    x, y = np.arange(300.0), np.zeros(3)
    fits = {"s": np.int8(5), "t": np.int16(100), "x": x, "y": y}
    assert _calls(call, larger_of, fits)[0] == 0
    wrapped = {"s": np.int8(127), "t": np.int16(0), "x": x, "y": y}
    assert isinstance(_native(larger_of, wrapped), IndexError)
    with np.errstate(all="ignore"), pytest.raises(IndexError, match="-128"):
        call(**wrapped)


def test_a_fin_array_passed_narrow_is_read_in_int64():
    idx = np.array([127, 0], np.int8)
    arrays = {"idx": idx, "x": np.arange(129.0), "y": np.zeros(2)}
    before = refusal_module._VALUE_CHECKS[0]
    got = LoopyExecutor().run(narrow_fin, **{k: v.copy() for k, v in arrays.items()})
    assert refusal_module._VALUE_CHECKS[0] == before
    native = _native(narrow_fin, arrays)
    assert np.array_equal(got["y"], native["y"])
    assert native["y"].tolist() == [128.0, 1.0]


def test_a_body_int64_conversion_does_not_trace_and_no_message_names_it():
    with pytest.raises(TypeError):

        @kernel(non_polyhedral=True)
        def converted(
            b: Arr[Fin[n], np.int8], x: Arr[Fin[300], Real], y: Arr[Fin[n], Real],  # noqa: F821
        ):
            for i in y.dom:
                y[i] = x[np.int64(b[i]) + 1]

        converted.term  # noqa: B018 - tracing is what is tested


def test_abs_in_a_subscript_is_bounded_in_its_dtype():
    # abs of an int8 -128 is -128 natively: the span of abs(b[i]) is 0 .. 128,
    # which int8 does not hold, so the call replays and stops where natively.
    call = Schedule(absolute).compiled()
    bad = {"b": np.array([-128, 3], np.int8), "x": np.arange(200.0), "y": np.zeros(2)}
    assert isinstance(_native(absolute, bad), IndexError)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(IndexError, match="-128 is negative"):
            call(**bad)
    (said,) = [str(w.message) for w in caught if w.category is SlowCall]
    assert "b[i]" in said and "int8" in said and "may wrap" in said, said
    good = {"b": np.array([5, -3], np.int8), "x": np.arange(200.0), "y": np.zeros(2)}
    replays, _slow = _calls(call, absolute, good, times=2)
    assert replays == 2
    assert any(isinstance(span.expr, Abs) for span in absolute.term.subscript_spans)


def test_a_call_to_abs_reads_its_argument_not_its_name():
    # The trace writes abs as lanky's Abs; a term built by hand may write the
    # call, whose function is not a value the arithmetic reads.
    from loopty.ir.contract import resolve_sizes
    from loopty.verify.refusal import Span, _span_fault

    term = absolute.term
    span = next(span for span in term.subscript_spans if isinstance(span.expr, Abs))
    from lanky.ir import Call, Var

    called = Call(Var("abs"), (span.expr.operand,))
    by_hand = Span(called, span.dtypes, span.points, span.stmt)
    given = {"b": np.array([-128, 3], np.int8), "x": np.arange(200.0), "y": np.zeros(2)}
    said = _span_fault(term, by_hand, resolve_sizes(dict(term.params), given))
    assert said is not None, said
    assert "nothing bounds abs" not in said, said
    assert "b[i]" in said and "int8" in said, said


def test_an_index_array_the_kernel_writes_is_not_bounded_by_its_sort():
    call = Schedule(rewritten_index).compiled()
    arrays = {"idx": np.array([0, 1], np.int32), "x": np.arange(5.0), "y": np.zeros(2)}
    assert isinstance(_native(rewritten_index, arrays), IndexError)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(IndexError, match="out of bounds"):
            call(**arrays)
    (said,) = [str(w.message) for w in caught if w.category is SlowCall]
    # The second loop's variable is i_0 in the term.
    assert re.search(
        r"x\[idx\[i(_0)?\] \+ 1\] rests on the element sort of idx, which "
        r"rewritten_index writes",
        said,
    ), said
    assert "Compute idx in another kernel" in said, said
    assert "element type is the axis's" not in said, said


def test_a_gather_through_an_index_array_the_kernel_writes_names_the_write():
    # x[idx[i]] is decided by idx's element sort, which the contract checks
    # when the call starts; the kernel writes idx first, so the call checks
    # the access on its values, and says that this is why.
    call = Schedule(written_gather).compiled()
    arrays = {"idx": np.array([1, 2], np.int32), "x": np.arange(4.0), "y": np.zeros(2)}
    replays, slow = _calls(call, written_gather, arrays, times=2)
    assert replays == 2
    (said,) = slow
    assert re.search(
        r"x\[idx\[i(_0)?\]\] rests on the element sort of idx, which "
        r"written_gather writes",
        said,
    ), said
    assert "The contract checks idx when the call starts" in said, said
    assert "Compute idx in another kernel and pass it in" in said, said
    assert "could not decide" not in said, said
    assert "conversion" not in said, said


def test_the_condition_of_a_select_in_a_subscript_is_bounded():
    # where(s + 1 > 0, ...) picks the index: s + 1 is an int8 addition, which
    # is index arithmetic like any other in the subscript.
    call = Schedule(chosen_narrow).compiled()
    fits = {"s": np.int8(5), "x": np.arange(8.0), "y": np.zeros(4)}
    replays, _slow = _calls(call, chosen_narrow, fits, times=2)
    assert replays == 2  # the select's access is not decided at these sizes
    wrapped = {"s": np.int8(127), "x": np.arange(8.0), "y": np.zeros(4)}
    assert isinstance(_native(chosen_narrow, wrapped), IndexError)
    with np.errstate(all="ignore"), pytest.raises(IndexError, match="1000"):
        call(**wrapped)
    spans = chosen_narrow.term.subscript_spans
    assert any(np.dtype(np.int8) in span.dtypes for span in spans), spans


@pytest.mark.parametrize("kern", [explicit_count, ragged_count])
def test_count_subscript_is_checked_before_an_empty_reduction(kern):
    # Row 128 exists, but an int8 addition would read row -128 instead.
    # No output points means no loop bound read. An empty *inner* loop
    # still has to read its bound.
    term = kern.term
    sizes = dict(n=129, m=1, s=127)
    check = refusal_module._check_access_values
    assert check(term, sizes)
    assert not check(term, dict(sizes, m=0))
    assert not check(term, dict(sizes, s=126))
    (reason,) = refusal_module.wrapping_spans(term, sizes)
    assert "s + 1" in reason and "int8" in reason

    from loopty.ir.interpret import interpret

    counts = np.zeros(129, dtype=np.int64)
    args = dict(s=np.int8(127), cnt=counts, y=np.zeros(1))
    if kern is ragged_count:
        args["val"] = Arr.ragged(counts, values=[])
    assert isinstance(_native(kern, args), IndexError)
    with np.errstate(all="ignore"), pytest.raises(IndexError, match="-128"):
        interpret(term, args)


def test_refusal_replays_the_bound_in_the_native_dtype():
    call = Schedule(explicit_count).compiled()
    cnt = np.zeros(129, dtype=np.int64)
    cnt[127] = 3
    output = np.zeros(1)
    call(s=np.int8(126), cnt=cnt, y=output)
    assert output[0] == 3
    with (
        np.errstate(all="ignore"),
        pytest.warns(SlowCall, match="may wrap"),
        pytest.raises(IndexError, match="-128"),
    ):
        call(s=np.int8(127), cnt=cnt, y=output)
    assert output[0] == 3


def test_discarded_condition_checks_the_native_index():
    @kernel(non_polyhedral=True)
    def ignored(
        b: Arr[Fin[n], np.int8],  # noqa: F821
        x: Arr[Fin[256], Real],
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            if x[b[i] + 1 + 127] > 0:
                pass
            y[i] = 1.0

    # The exact index belongs to [0, 255]. In int8 the second index is -1.
    arrays = dict(b=np.array([-128, 127], np.int8), x=np.zeros(256), y=np.zeros(2))
    assert isinstance(_native(ignored, arrays), IndexError)
    call = Schedule(ignored).compiled()
    with (
        np.errstate(all="ignore"),
        pytest.warns(SlowCall, match="may wrap"),
        pytest.raises(IndexError, match="-1 is negative"),
    ):
        call(**arrays)
    np.testing.assert_array_equal(arrays["y"], [1.0, 0.0])


def test_discarded_read_cannot_trust_a_rewritten_index_sort():
    @kernel
    def ignored(
        idx: Arr[Fin[n], Fin[4]], x: Arr[Fin[2], Real], y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            idx[i] = 6
        for i in y.dom:
            if x[idx[i] // 2] > 0:
                pass
            y[i] = 1.0

    # The division cannot wrap, but the Fin[4] premise no longer holds.
    args = dict(idx=np.array([1], np.int32), x=np.zeros(2), y=np.zeros(1))
    assert isinstance(_native(ignored, args), IndexError)
    call = Schedule(ignored).compiled()
    with (
        pytest.warns(SlowCall, match="element sort of idx"),
        pytest.raises(IndexError, match="index 3"),
    ):
        call(**args)
    np.testing.assert_array_equal(args["idx"], [6])
    np.testing.assert_array_equal(args["y"], [0.0])


def test_a_store_whose_safety_the_values_decide_names_the_store():
    call = Schedule(masked_narrow).compiled()
    a = np.where(np.arange(200) < 100, 1.0, -1.0)
    arrays = {"a": a, "b": np.zeros(200, np.int8), "y": np.zeros(200, np.int8)}
    replays, slow = _calls(call, masked_narrow, arrays, times=2)
    assert replays == 2
    (said,) = slow
    assert "a conversion or a store in" in said, said
    assert "may wrap" not in said, said


def test_sixty_sizes_of_an_index_cell_plus_one_make_no_replay():
    call = Schedule(gather_plus_one).compiled()
    before = refusal_module._VALUE_CHECKS[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        for size in range(1, 61):
            idx = (np.arange(size) * 7 % size).astype(np.int32)
            x = np.arange(size + 1.0)
            y = np.zeros(size)
            call(idx=idx, x=x, y=y)
            assert np.array_equal(y, x[idx + 1])
    assert refusal_module._VALUE_CHECKS[0] == before
