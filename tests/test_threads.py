"""Kernels traced, checked and compiled on many threads are those made on one.

The first tests put two threads at the points where they used to meet, with a
barrier. The last ones run many kernels at a small switch interval.
"""

from __future__ import annotations

import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any

import islpy as isl
import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Int,
    Ragged,
    Real,
    Schedule,
    dims,
    kernel,
    local,
    program,
    reduce_sum,
    require,
    table,
)
from loopty.backends.executor import emit_code
from loopty.ir.quiet import ignored_warnings
from loopty.verify.isl_quota import isl_quota

n, m = dims("n m")
rows = Ragged("rows")
WEIGHT = table([1.0, 4.0, 1.0])

_THREADS = 6


class _Meeting:
    """Where the bodies of two threads wait for each other."""

    def __init__(self) -> None:
        self.start()

    def start(self) -> None:
        self.both = threading.Barrier(2, timeout=20)

    def here(self, value: Any = None) -> Any:
        self.both.wait()
        return value


_meeting = _Meeting()


def together(*work: Callable[[], Any]) -> list[Any]:
    _meeting.start()
    with ThreadPoolExecutor(len(work)) as pool:
        return [each.result(60) for each in [pool.submit(one) for one in work]]


@pytest.fixture
def switching() -> Iterator[None]:
    """Change the thread every few bytecodes."""
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(before)


# {{{ two bodies at once


def test_a_condition_stays_with_the_kernel_that_states_it() -> None:
    inside = threading.Event()

    def enter() -> None:
        inside.set()
        _meeting.here()

    @kernel
    def needs_rows(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
        enter()
        require(n >= 1)  # the other body has begun, and waits
        _meeting.here()
        for i in y.dom:
            y[i] = x[i]

    @kernel
    def needs_nothing(y: Annotated[Arr, Fin[n], Real]):
        _meeting.here()
        _meeting.here()
        for i in y.dom:
            y[i] = 0.0

    def second() -> Any:
        assert inside.wait(20)
        return needs_nothing.term

    first, other = together(lambda: needs_rows.term, second)
    assert [each.text for each in first.size_conditions] == ["n >= 1"]
    assert other.size_conditions == ()


def test_a_call_on_arrays_runs_while_another_body_is_traced() -> None:
    @kernel
    def traced(y: Annotated[Arr, Fin[n], Real]):
        _meeting.here()
        _meeting.here()
        for i in y.dom:
            y[i] = 1.0

    @kernel
    def doubled(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
        for i in y.dom:
            y[i] = 2 * x[i]

    @program
    def composed(y: Annotated[Arr, Fin[n], Real]):
        _meeting.here()
        _meeting.here()
        traced_alone(y)

    @kernel
    def traced_alone(y: Annotated[Arr, Fin[n], Real]):
        for i in y.dom:
            y[i] = 1.0

    def run() -> np.ndarray:
        x, y = np.arange(4.0), np.zeros(4)
        _meeting.here()
        try:
            doubled(x, y)
        finally:
            _meeting.here()
        return y

    for other in (traced, composed):
        term, y = together(lambda other=other: other.term, run)
        assert len(term.stmts) == 1
        assert term.param_names == ("y",)
        np.testing.assert_array_equal(y, [0, 2, 4, 6])


def test_each_sum_keeps_its_own_clauses() -> None:
    def summed(repeats: bool):
        """A sum of x, or of x times m, which both wait inside their sum."""

        @kernel
        def many(
            x: Annotated[Arr, Fin[n], Real], z: Annotated[Arr, Fin[m], Real],
            y: Annotated[Arr, Fin[1], Real],
        ):
            y[0] = reduce_sum(x[k] for k in x.dom for s in _meeting.here(z.dom))

        @kernel
        def once(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[1], Real]):
            y[0] = reduce_sum(x[k] for k in x.dom if _meeting.here(True))

        return many if repeats else once

    many, once = together(lambda: summed(True).term, lambda: summed(False).term)
    assert many.stmts[0].expr.inames == ("k", "s")
    assert once.stmts[0].expr.inames == ("k",)


def test_two_threads_that_trace_one_kernel_get_one_term() -> None:
    @kernel
    def shared(y: Annotated[Arr, Fin[n], Real]):
        _meeting.here()
        for i in y.dom:
            y[i] = 1.0

    first, second = together(lambda: shared.term, lambda: shared.term)
    assert first is second is shared.term


# }}}


# {{{ what the process has once


def test_a_quota_ends_with_its_block() -> None:
    held, both, left = (threading.Event() for _ in range(3))

    def first() -> None:
        with isl_quota(max_ops=50_000):
            held.set()
            both.wait(0.3)  # in vain: the other waits for the end of this block
        left.set()

    def second() -> None:
        assert held.wait(20)
        with isl_quota(max_ops=70_000):
            both.set()
            assert left.wait(20)
            assert isl.DEFAULT_CONTEXT.get_max_operations() == 70_000

    assert isl.DEFAULT_CONTEXT.get_max_operations() == 0
    try:
        together(first, second)
        assert isl.DEFAULT_CONTEXT.get_max_operations() == 0
    finally:
        isl.DEFAULT_CONTEXT.set_max_operations(0)


def test_an_ignored_warning_is_heard_again() -> None:
    held, both, left = (threading.Event() for _ in range(3))

    def first() -> None:
        with ignored_warnings("a test of threads", UserWarning):
            held.set()
            assert both.wait(20)
        left.set()

    def second() -> None:
        assert held.wait(20)
        with ignored_warnings("a test of threads", UserWarning):
            both.set()
            assert left.wait(20)
            warnings.warn("a test of threads", UserWarning, stacklevel=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        before = list(warnings.filters)
        together(first, second)
        assert list(warnings.filters) == before


def _a_trace() -> None:
    @kernel
    def halved(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] / 2 + 1

    assert halved.facts()  # reads annotations, looks for numpy's types, and runs it


IGNORE = ("ignore", None, Warning, None, 0)


def _the_users_filters() -> list[Any]:
    """Filters of a user's, one of them that of ``python -W ignore``."""
    warnings.resetwarnings()
    warnings.simplefilter("error", FutureWarning)
    warnings.simplefilter("ignore")
    warnings.filterwarnings("default", message="mine", category=UserWarning)
    assert warnings.filters[1] == IGNORE
    return list(warnings.filters)


@pytest.mark.parametrize("threads", [1, 2])
def test_the_users_filters_stay_as_they_are(switching, threads: int) -> None:
    with warnings.catch_warnings():
        before = _the_users_filters()
        with ThreadPoolExecutor(threads) as pool:
            for each in [pool.submit(_a_trace) for _ in range(4 * threads)]:
                each.result(60)
        assert list(warnings.filters) == before


def test_a_filter_set_in_the_block_stays() -> None:
    with warnings.catch_warnings():
        before = _the_users_filters()
        with ignored_warnings():
            warnings.simplefilter("error", UserWarning)
            warnings.simplefilter("ignore")  # Python moves the user's to the front
        others = [entry for entry in before if entry != IGNORE]
        assert list(warnings.filters) == [
            IGNORE, ("error", None, UserWarning, None, 0), *others
        ]


def test_filters_taken_away_in_the_block() -> None:
    with warnings.catch_warnings():
        _the_users_filters()
        with ignored_warnings():
            warnings.resetwarnings()
            warnings.simplefilter("error")
            with ignored_warnings():  # is put back for a block that begins now
                warnings.warn("not heard", UserWarning, stacklevel=1)
        assert list(warnings.filters) == [("error", None, Warning, None, 0)]


@pytest.mark.parametrize("block_first", [True, False])
def test_a_catch_warnings_that_ends_in_between(block_first: bool) -> None:
    with warnings.catch_warnings():
        before = _the_users_filters()
        both = [ignored_warnings(), warnings.catch_warnings()]
        for each in both if block_first else reversed(both):
            each.__enter__()
        for each in both if block_first else reversed(both):
            each.__exit__(None, None, None)
        assert list(warnings.filters) == before


# }}}


# {{{ many kernels


def a_row_sum() -> Any:
    @kernel
    def row_sums(
        v: Annotated[Arr, Fin[n], rows, Real], y: Annotated[Arr, Fin[n], Real]
    ):
        for r in y.dom:
            y[r] = reduce_sum(v[r, j] for j in v.dom[r])

    return row_sums


def a_branch() -> Any:
    @kernel
    def stencil(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
        require(n >= 2)
        for i in y.dom:
            if i > 0:
                y[i] = x[i] - x[i - 1]
            else:
                y[i] = -x[i] * -1

    return stencil


def nested_sums() -> Any:
    @kernel
    def product(
        a: Annotated[Arr, Fin[n], Fin[m], Real],
        b: Annotated[Arr, Fin[m], Fin[3], Real],
        c: Annotated[Arr, Fin[n], Fin[3], Real],
    ):
        t = local(Fin[n], Real)
        for i in Fin[n]:
            t[i] = reduce_sum(
                a[i, k] * reduce_sum(WEIGHT[q] * b[k, q] for q in Fin[3])
                for k in Fin[m]
            )
        for i, j in c.dom:
            c[i, j] = t[i] + j

    return product


def a_call() -> Any:
    @kernel
    def shifted(x: Annotated[Arr, Fin[n], Int], y: Annotated[Arr, Fin[n], Int]):
        for i in y.dom:
            y[i] = x[i] + 1

    @kernel
    def calls(
        x: Annotated[Arr, Fin[n], Int], w: Annotated[Arr, Fin[n], Int],
        y: Annotated[Arr, Fin[n], Int],
    ):
        shifted(x, w)
        shifted(w, y)

    return calls


def a_program() -> Any:
    shifted = a_call()

    @program
    def twice(
        x: Annotated[Arr, Fin[n], Int], w: Annotated[Arr, Fin[n], Int],
        y: Annotated[Arr, Fin[n], Int],
    ):
        shifted(x, w, y)
        shifted(y, w, x)

    return twice


MAKERS = (a_row_sum, a_branch, nested_sums, a_call, a_program)


def shown(made: Any) -> str:
    """All of a term, without the lines of this file, which are the same anyway."""
    return repr(made.term)


def checked(made: Any) -> tuple[Any, ...]:
    facts = [(fact.kind, fact.statement, fact.status) for fact in made.facts()]
    return shown(made), facts, emit_code(Schedule(made, target="c"))


@pytest.mark.parametrize("ask, rounds", [(shown, 25), (checked, 3)])
def test_many_kernels_on_many_threads(
    switching, ask: Callable[[Any], Any], rounds: int
) -> None:
    alone = {make: ask(make()) for make in MAKERS}
    ready = threading.Barrier(_THREADS, timeout=60)

    def work(k: int) -> None:
        for step in range(rounds):
            make = MAKERS[(k + step) % len(MAKERS)]
            made = make()
            ready.wait()
            assert ask(made) == alone[make], make.__name__

    with ThreadPoolExecutor(_THREADS) as pool:
        for each in [pool.submit(work, k) for k in range(_THREADS)]:
            each.result(120)
    assert isl.DEFAULT_CONTEXT.get_max_operations() == 0


def test_one_kernel_on_many_threads(switching) -> None:
    ready = threading.Barrier(_THREADS, timeout=60)
    with ThreadPoolExecutor(_THREADS) as pool:
        for _round in range(6):
            for make in MAKERS:
                made = make()

                def ask(_k: int, made: Any = made) -> Any:
                    ready.wait()
                    return made.term, checked(made)

                terms, said = zip(*pool.map(ask, range(_THREADS)), strict=True)
                assert all(term is made.term for term in terms)
                assert all(each == said[0] for each in said)


# }}}
