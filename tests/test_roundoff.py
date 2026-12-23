"""Certificates for bounded binary64 computations and controls for unsafe domains."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.plugins import registry
from lanky.terms import Abs, Subscript, Var

from loopty.verify.dataflow import stores
from loopty.verify.roundoff import _ETA, _Enclosure, bounded_postcondition
from test_reals import ROOT, kernels, load, post


def test_native_reading_and_traced_float_bound_have_distinct_evidence():
    facts = kernels.bounded_thirds.facts()
    (bounded,) = [f for f in facts if f.kind == "binary64-postcondition"]
    native = post(kernels.bounded_thirds)
    (store,) = [f for f in facts if f.kind == "single-assignment"]
    assert bounded.status is Status.DECIDED and bounded.rests_on == (store.id,)
    assert native.status is Status.TESTED and native.rests_on != bounded.rests_on
    (trace,) = bounded.provenance["roundoff"]
    assert len(trace["inputs"]) == 3
    assert len(trace["operations"]) == 9
    assert Fraction(trace["residual_bound"]) < Fraction(trace["allowance_lower_bound"])
    assert not any(f.kind == "binary64-postcondition" for f in kernels.thirds.facts())


def _over_box(kernel, bounds, *, table_dtype=None):
    """Ask for the same kernel's claims under an explicit guard on its input cells."""
    term = kernel.term
    tests = [
        Abs(Subscript(Var("x"), indices)) <= maximum for indices, maximum in bounds
    ]
    guard = tests[0]
    for test in tests[1:]:
        guard = guard & test
    term = replace(term, post=(~guard) | term.post)
    if table_dtype is not None:
        term = replace(
            term,
            tables=tuple(
                (name, np.asarray(table).astype(table_dtype))
                for name, table in term.tables
            ),
        )
    stored = stores(term, kernel.qualname, module=kernel.module, line=kernel.line)
    return bounded_postcondition(term, post(kernel), stored, "test-roundoff")


def test_missing_ranges_overflow_and_the_wrong_table_dtype_are_declined():
    assert _over_box(kernels.thirds, [(0, 1), (1, 1)]) is None
    assert _over_box(kernels.thirds, [(i, 1e308) for i in range(3)]) is None
    assert (
        _over_box(kernels.thirds, [(i, 1) for i in range(3)], table_dtype="float32")
        is None
    )
    assert _over_box(kernels.off_mean, [(i, 1) for i in range(3)]) is None


def test_subnormal_rounding_has_an_absolute_error_floor():
    term = kernels.thirds.term
    cell = Subscript(Var("x"), 0)
    model = _Enclosure(term, [Abs(cell) <= float.fromhex("0x0.0000000000001p-1022")])
    model.read(cell / 2)
    assert Fraction(model.operations[0]["error_bound"]) >= _ETA


def test_all_nine_ffc_mass_entries_have_a_bound_in_the_unit_coordinate_box():
    with registry.collecting():
        assembly = load(ROOT / "examples" / "assembly.py")
    kernel = assembly.mass_ffc
    assert not any(f.kind == "binary64-postcondition" for f in kernel.facts())
    bounded = _over_box(kernel, [((i, j), 1) for i in range(3) for j in range(2)])
    assert len(bounded.term.lean_obligation().parts) == 9
    assert all(
        Fraction(row["residual_bound"]) < Fraction(1, 10**6)
        for row in bounded.provenance["roundoff"]
    )


@pytest.mark.lean
def test_lean_proves_the_traced_binary64_bound():
    import os

    from lanky.oracles.lean import LeanOracle

    if os.environ.get("LANKY_LEAN_DISABLE") or not os.environ.get("LANKY_LEAN_MATHLIB"):
        pytest.skip("requires the Mathlib oracle")
    (bounded,) = [
        f for f in kernels.bounded_thirds.facts() if f.kind == "binary64-postcondition"
    ]
    result = LeanOracle(timeout=120).establish(bounded)
    assert result.status is Status.PROVED, result.provenance.get("lean_reason")
