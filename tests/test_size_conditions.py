"""``require(n >= 1)``: stated once, used by the facts, checked at the call."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Schedule,
    decided_facts,
    dims,
    facts_for,
    kernel,
    program,
    require,
)
from loopty.ir.trace import TraceError

n, m = dims("n m")


@kernel
def bare(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    first: Arr[Fin[n], Real]
    first[0] = 2.0  # noqa: F821
    for i in x.dom:
        y[i] = first[0] * x[i]  # noqa: F821


@kernel
def rows(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """The same body, with what it needs of ``n`` written down."""
    require(n >= 1)
    first: Arr[Fin[n], Real]
    first[0] = 2.0  # noqa: F821
    for i in x.dom:
        y[i] = first[0] * x[i]  # noqa: F821


@kernel
def wide(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    require(n % 4 == 0, m >= n + 1)
    for i in x.dom:
        y[i + 1] = x[i]


@kernel
def with_local(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    require(n >= 2)
    kept: Arr[Fin[n - 1], Real]
    for i in kept.dom:  # noqa: F821
        kept[i] = x[i]  # noqa: F821
    for i in x.dom:
        y[i] = kept[0]  # noqa: F821


def _refuted(term):
    """The facts isl finds a case against, each with the case."""
    settled = [IslOracle().establish(fact) or fact for fact in facts_for(term)]
    return [fact for fact in settled if fact.status is Status.REFUTED]


def test_the_facts_use_the_condition():
    assert _refuted(bare.term)
    assert not _refuted(rows.term)
    assert not _refuted(wide.term)
    assert not _refuted(with_local.term)
    assert not [f for f in rows.facts() if f.status is Status.REFUTED]


def test_the_condition_is_a_row_of_the_ledger():
    (row,) = [f for f in decided_facts(rows.term) if f.kind == "assumption"]
    assert row.statement == "n >= 1, which rows requires of its sizes"
    assert row.status is Status.ASSUMED
    assert row.where.startswith("test_size_conditions.py:")
    assert not [f for f in facts_for(bare.term) if f.kind == "assumption"]


def _callers(kern):
    return {
        "python": kern,
        "c": Schedule(kern).compile_c(),
        "scheduled": Schedule(kern).compiled(),
    }


@pytest.mark.parametrize("how", ["python", "c", "scheduled"])
def test_each_way_of_calling_checks_it(how):
    call = _callers(rows)[how]
    x, y = np.arange(3.0), np.zeros(3)
    call(x=x, y=y)
    np.testing.assert_array_equal(y, 2 * x)
    with pytest.raises(ValueError, match=r"needs n >= 1 .*this call has n = 0"):
        call(x=np.zeros(0), y=np.zeros(0))
    # sizes that hold, then sizes that do not, on the same compiled kernel
    call(x=x, y=y)


@pytest.mark.parametrize("how", ["python", "c", "scheduled"])
def test_conditions_on_two_sizes(how):
    call = _callers(wide)[how]
    x, y = np.arange(4.0), np.zeros(6)
    call(x=x, y=y)
    np.testing.assert_array_equal(y, [0, 0, 1, 2, 3, 0])
    with pytest.raises(ValueError, match=r"needs n % 4 == 0 .*n = 3"):
        call(x=np.zeros(3), y=np.zeros(6))
    with pytest.raises(ValueError, match=r"needs m >= n \+ 1 .*m = 4, n = 4"):
        call(x=np.zeros(4), y=np.zeros(4))


@pytest.mark.parametrize("how", ["python", "scheduled"])
def test_it_is_checked_before_a_local_array_is_made(how):
    call = _callers(with_local)[how]
    y = np.zeros(3)
    call(x=np.arange(1.0, 4.0), y=y)
    np.testing.assert_array_equal(y, 1.0)
    with pytest.raises(ValueError, match=r"needs n >= 2 .*n = 0"):
        call(x=np.zeros(0), y=np.zeros(0))


def test_the_executor_checks_it():
    from loopty.backends.executor import LoopyExecutor

    run = LoopyExecutor("c").run
    run(rows, x=np.ones(2), y=np.zeros(2))
    with pytest.raises(ValueError, match=r"n = 0"):
        run(rows, x=np.zeros(0), y=np.zeros(0))


def test_a_schedule_starts_from_it_and_keeps_it():
    plan = Schedule(wide)
    assert [str(a) for a in plan.assumptions] == ["n % 4 == 0", "m >= n + 1"]
    # Full groups of four need n % 4 == 0, which nobody repeats here.
    grouped = plan.split(wide.i, 4)
    fast = grouped.compile_c()
    y = np.zeros(9)
    fast(x=np.arange(8.0), y=y)
    np.testing.assert_array_equal(y[1:], np.arange(8.0))
    with pytest.raises(ValueError, match=r"n % 4 == 0"):
        fast(x=np.zeros(6), y=np.zeros(9))


def test_the_generated_code_has_no_test_of_it():
    from loopty.backends.executor import emit_code

    assert "if (" not in emit_code(Schedule(rows))


def test_compiled_c_checks_what_a_schedule_assumed():
    fast = Schedule(bare).assume(bare.n >= 1).compile_c()
    with pytest.raises(ValueError, match=r"n >= 1.*n = 0"):
        fast(x=np.zeros(0), y=np.zeros(0))


# {{{ kernels that call kernels


@kernel
def ends(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    require(x.dom.size >= 1)
    y[0] = x[x.dom.size - 1]


@kernel
def caller_says_nothing(x: Arr[Fin[m], Real], y: Arr[Fin[m], Real]):
    ends(x, y)


@kernel
def caller_requires(x: Arr[Fin[m], Real], y: Arr[Fin[m], Real]):
    require(m >= 3)
    ends(x, y)


@kernel
def caller_asks(x: Arr[Fin[m], Real], y: Arr[Fin[m], Real]):
    if m >= 1:
        ends(x, y)


@program
def twice(x, z, y):
    rows(x, z)
    rows(z, y)


def test_a_call_inside_a_kernel_has_to_meet_it():
    with pytest.raises(TraceError, match=r"ends needs n >= 1 .*require\(m >= 1\)"):
        caller_says_nothing.term  # noqa: B018
    assert not _refuted(caller_requires.term)
    assert not _refuted(caller_asks.term)


def test_a_program_requires_what_its_kernels_do():
    (condition,) = twice.term.size_conditions
    assert condition.text.endswith(">= 1")
    fast = Schedule(twice).compiled()
    y = np.zeros(2)
    fast(x=np.ones(2), z=np.zeros(2), y=y)
    np.testing.assert_array_equal(y, 4.0)
    with pytest.raises(ValueError, match=r">= 1"):
        fast(x=np.zeros(0), z=np.zeros(0), y=np.zeros(0))


# }}}


# {{{ what is refused


def test_it_belongs_at_the_top():
    @kernel
    def late(x: Arr[Fin[n], Real]):
        for i in x.dom:
            x[i] = 0.0
        require(n >= 1)

    @kernel
    def chained(x: Arr[Fin[n], Real]):
        require(1 <= n <= 4)
        for i in x.dom:
            x[i] = 0.0

    with pytest.raises(TraceError, match="top of the kernel"):
        late.term  # noqa: B018
    with pytest.raises(TraceError, match="two arguments"):
        chained.term  # noqa: B018


def test_it_is_about_sizes():
    @kernel
    def values(x: Arr[Fin[n], Real]):
        require(x[0] >= 1)
        for i in x.dom:
            x[i] = 0.0

    @kernel
    def curved(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
        require(n * m >= 1)
        for i in x.dom:
            x[i] = 0.0

    @kernel
    def foreign(x: Arr[Fin[n], Real]):
        require(m >= 1)
        for i in x.dom:
            x[i] = 0.0

    for kern in (values, curved, foreign):
        with pytest.raises(TraceError, match="not a condition of the sizes"):
            kern.term  # noqa: B018


def test_outside_a_kernel_it_says_where_it_goes():
    with pytest.raises(TypeError, match="body of a @kernel"):
        require(n >= 1)
    with pytest.raises(TypeError, match="needs a condition"):
        require()


# }}}
