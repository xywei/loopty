"""Standalone domains use the same names and points as kernel annotations."""

from __future__ import annotations

import pytest
from lanky import Real

from loopty import Arr, Fin, Sigma, Where, declare_domain, kernel


def test_standalone_triangle_matches_annotation_and_packed_allocation():
    @kernel
    def lower(f: Arr[Where[i : Fin[n], j : Fin[n], j < i], Real]):  # noqa: F821
        for i in f.dom:
            for j in f.dom[i]:
                f[i, j] = i + j

    triangle = declare_domain(lambda: Where[i : Fin[n], j : Fin[n], j < i])  # noqa: F821
    assert triangle == lower.arg_types["f"].domain
    f = Arr.zeros(triangle, n=4, storage="packed")
    lower(f)
    assert f.cells().tolist() == [1, 2, 3, 3, 4, 5]
    assert "i" not in globals() and "j" not in globals() and "n" not in globals()


def test_enclosing_values_and_union():
    Size = Fin
    width = 4
    made = declare_domain(
        lambda: Where[i : Size[width], i < 1] + Sigma[j : Size[width]]  # noqa: F821
    )
    assert len(made.pieces) == 2
    assert made.size_names() == set()
    assert Arr.zeros(made).cells().size == 5


def test_invalid_declaration_explains_what_to_supply():
    with pytest.raises(TypeError, match="zero-argument"):
        declare_domain(lambda n: n)
    with pytest.raises(TypeError, match="expected Where"):
        declare_domain(lambda: 3)
