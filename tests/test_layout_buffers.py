"""Declared rectangular buffers retain their individual coordinate bounds."""

from __future__ import annotations

import islpy as isl
import pytest
from lanky.ledger import Status

from loopty import Fin, IslOracle, layout
from loopty.ir.layout import LayoutError


@layout
def dof_rows(e: Fin[ne], a: Fin[3], b: Fin[3], c: Fin[3]) -> (Fin[ne], Fin[27]):  # noqa: F821
    return e, a + 3 * b + 9 * c


@layout
def carried(e: Fin[ne], a: Fin[3], b: Fin[3], c: Fin[3]) -> (Fin[ne], Fin[27]):  # noqa: F821
    # Same flat address as dof_rows, with an invalid outer or inner coordinate.
    return e - 1, a + 3 * b + 9 * c + 27


def test_rectangular_layout_maps_the_actual_tuple_and_each_coordinate():
    assert dof_rows(2, 2, 1, 2) == (2, 23)
    assert dof_rows.relation().dim(isl.dim_type.out) == 2
    assert all(
        IslOracle().establish(f).status is Status.DECIDED for f in dof_rows.facts()
    )
    assert all(
        IslOracle().establish(f).status is Status.DECIDED
        for f in dof_rows.same_as("N3,N0,N1,N2").facts()
    )
    wrong, unique, onto = [IslOracle().establish(f) for f in carried.facts()]
    assert wrong.status is onto.status is Status.REFUTED
    assert unique.status is Status.DECIDED
    assert "outside" in wrong.provenance["reason"]
    (different,) = carried.same_as(dof_rows).facts()
    assert IslOracle().establish(different).status is Status.REFUTED


def test_buffer_and_returned_coordinate_ranks_must_match():
    def wrong(i: Fin[3]) -> (Fin[1], Fin[3]):
        return i

    with pytest.raises(LayoutError, match="2 coordinates"):
        layout(wrong)
