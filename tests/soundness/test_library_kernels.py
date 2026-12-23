"""Every kernel loopty ships computes what it is defined to compute."""

from __future__ import annotations

import pytest

pytest.importorskip("loopy")
pytest.importorskip("mpmath")

from soundness import definitions, library  # noqa: E402, F401


@pytest.mark.parametrize("names", library.DEFINED, ids=lambda names: names[0])
def test_a_kernel_is_what_it_is_defined_to_be(names) -> None:
    library.ran.clear()
    library.DEFINED[names]()
    assert library.ran == set(names), "the check runs other kernels than it names"


def test_every_kernel_has_a_definition() -> None:
    shipped = set(library.library_kernels().values())
    defined = [name for names in library.DEFINED for name in names]
    assert not shipped - set(defined), "no definition"
    assert not set(defined) - shipped, "loopty has no such kernel"
