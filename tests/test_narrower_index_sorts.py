"""An index of a narrower ``Fin`` sort indexes a longer axis, decided by type.

``fs: Arr[Fin[nf], Fin[120]]`` read as ``C[q, fs[f], i]`` with ``C`` 240 long
on that axis: every point of ``Fin[120]`` is a point of ``Fin[240]``. The
by-type rule asked for the same sort, so the fact was left to the values,
and every compiled call replayed the body in Python on its arguments to
check it, thousands of times the kernel's own cost. A call that still does
so says it once (:class:`loopty.backends.compiled.SlowCall`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.compiled import SlowCall
from loopty.verify import refusal as refusal_module
from loopty.verify.typing import decided_facts

pytest.importorskip("loopy")


@kernel
def gather_narrow(
    fs: Arr[Fin[nf], Fin[120]],  # noqa: F821
    C: Arr[Fin[5], Fin[240], Fin[n], Real],  # noqa: F821
    out: Arr[Fin[5], Fin[nf], Fin[n], Real],  # noqa: F821
):
    """A mixed access: two affine axes and one typed by a shorter sort."""
    for q, f, i in out.dom:
        out[q, f, i] = C[q, fs[f], i]


@kernel
def lookup_narrow(
    fs: Arr[Fin[nf], Fin[120]],  # noqa: F821
    x: Arr[Fin[240], Real],  # noqa: F821
    y: Arr[Fin[nf], Real],  # noqa: F821
):
    """An access typed on its only axis by a shorter sort."""
    for f in y.dom:
        y[f] = x[fs[f]]


@kernel
def lookup_one_shorter(
    fs: Arr[Fin[k], Fin[m]],  # noqa: F821
    x: Arr[Fin[m + 1], Real],  # noqa: F821
    y: Arr[Fin[k], Real],  # noqa: F821
):
    """A symbolic sort inside a longer symbolic axis: ``Fin[m]`` into ``m + 1``."""
    for f in y.dom:
        y[f] = x[fs[f]]


@kernel
def lookup_wider(
    fs: Arr[Fin[nf], Fin[300]],  # noqa: F821
    x: Arr[Fin[240], Real],  # noqa: F821
    y: Arr[Fin[nf], Real],  # noqa: F821
):
    """A sort longer than the axis: not decided by type."""
    for f in y.dom:
        y[f] = x[fs[f]]


@kernel
def copy_into_wider(
    fs: Arr[Fin[nf], Fin[120]],  # noqa: F821
    gs: Arr[Fin[nf], Fin[240]],  # noqa: F821
):
    """A write of a point of ``Fin[120]`` into an array of ``Fin[240]`` elements."""
    for f in gs.dom:
        gs[f] = fs[f]


def _in_bounds(term, text: str):
    found = [
        fact
        for fact in decided_facts(term, owner=term.name)
        if fact.kind == "in-bounds" and fact.id.endswith(f":read:{text}")
    ]
    assert found, text
    return found[0]


@pytest.mark.parametrize(
    ("kern", "access"),
    [
        (gather_narrow, "C[q, fs[f], i]"),
        (lookup_narrow, "x[fs[f]]"),
        (lookup_one_shorter, "x[fs[f]]"),
    ],
)
def test_a_shorter_sort_indexes_a_longer_axis(kern, access) -> None:
    fact = _in_bounds(kern.term, access)
    assert fact.status is not Status.REFUTED
    assert "inside Fin(" in fact.statement or "inside Fin(" in str(
        fact.provenance
    ), fact.statement
    assert not kern.term.access_check_sizes


def test_the_all_typed_access_is_decided_by_type() -> None:
    fact = _in_bounds(lookup_narrow.term, "x[fs[f]]")
    assert fact.status is Status.DECIDED and fact.decided_by == "type"


def test_a_longer_sort_is_not_decided_by_type() -> None:
    fact = _in_bounds(lookup_wider.term, "x[fs[f]]")
    assert fact.status is not Status.DECIDED


def test_a_point_of_a_shorter_sort_is_a_point_of_the_longer_one() -> None:
    sorts = [
        fact
        for fact in decided_facts(copy_into_wider.term, owner="copy_into_wider")
        if fact.kind == "element-sort"
    ]
    assert sorts and all(fact.status is Status.DECIDED for fact in sorts), sorts


def _gather_arrays(call, count=64, extent=16):
    rng = np.random.default_rng(1)
    fs = (np.arange(count) % 120).astype(call.dtypes["fs"])
    C = rng.normal(size=(5, 240, extent))
    return {"fs": fs, "C": C, "out": np.zeros((5, count, extent))}


def test_a_compiled_call_runs_the_kernel_alone() -> None:
    call = Schedule(gather_narrow).compiled()
    arrays = _gather_arrays(call)
    before = refusal_module._VALUE_CHECKS[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlowCall)
        for _ in range(3):
            call(**arrays)
    assert refusal_module._VALUE_CHECKS[0] == before
    assert np.array_equal(arrays["out"], arrays["C"][:, arrays["fs"], :])


def test_a_call_that_replays_the_body_says_so_once() -> None:
    call = Schedule(lookup_wider).compiled()
    fs = (np.arange(10) % 240).astype(call.dtypes["fs"])
    x = np.arange(240.0)
    y = np.zeros(10)
    with pytest.warns(SlowCall, match=r"x\[fs\[f\]\]") as caught:
        call(fs=fs, x=x, y=y)
        call(fs=fs, x=x, y=y)
    (said,) = [str(w.message) for w in caught if w.category is SlowCall]
    assert "whose element type is the axis's" in said, said
    assert np.array_equal(y, x[fs])
    bad = fs.copy()
    bad[3] = 250
    with pytest.raises(IndexError):
        call(fs=bad, x=x, y=np.zeros(10))
