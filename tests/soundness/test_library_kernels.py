"""Every kernel loopty ships computes what it is defined to compute."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("loopy")
pytest.importorskip("mpmath")

from soundness import definitions, library  # noqa: E402, F401


#: They compile every kernel, for minutes: in CI a job of its own runs them.
elsewhere = pytest.mark.skipif(
    "CI" in os.environ and "SOUNDNESS_LIBRARY" not in os.environ,
    reason="the job for library kernels in soundness.yml runs it",
)


@elsewhere
@pytest.mark.parametrize("names", library.DEFINED, ids=lambda names: names[0])
def test_a_kernel_is_what_it_is_defined_to_be(names) -> None:
    library.ran.clear()
    library.DEFINED[names]()
    assert library.ran == set(names), "the check runs other kernels than it names"


@elsewhere
@pytest.mark.parametrize("check", [
    pytest.param(check, id=f"{check.__name__}, issue {issue}", marks=pytest.mark.xfail(
        strict=True, reason=f"issue {issue}"))
    for issue, check in library.WRONG
])
def test_a_known_wrong_result(check) -> None:
    check()


def test_every_kernel_has_a_definition() -> None:
    shipped = set(library.library_kernels().values())
    defined = [name for names in library.DEFINED for name in names]
    assert not shipped - set(defined), "no definition"
    assert not set(defined) - shipped, "loopty has no such kernel"
