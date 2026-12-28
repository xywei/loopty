"""Compiled entry points check accesses whose declared domains need concrete data."""

from __future__ import annotations

import loopy as lp
import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor


@kernel
def read_other(x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[(i + y.dom.size) // 2]


@kernel
def write_other(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):  # noqa: F821
    for i in x.dom:
        y[(i + x.dom.size) // 2] = x[i]


@kernel
def shifted(x: Arr[Fin[m], Real], s: np.int8, y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[s + i]


@kernel(non_polyhedral=True)
def masked_gather(
    x: Arr[Fin[m], Real], a: Arr[Fin[n], np.int8], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if a[i] != 64:
            y[i] = x[a[i] + a[i]]


@kernel(non_polyhedral=True)
def sum_indices(
    x: Arr[Fin[m], Real], a: Arr[Fin[n], np.int8], y: Arr[Fin[1], Real],  # noqa: F821
):
    y[0] = reduce_sum(x[a[j] + a[j]] for j in a.dom)


@kernel(non_polyhedral=True)
def float_mask(
    x: Arr[Fin[m], Real], a: Arr[Fin[n], np.int8],  # noqa: F821
    w: Arr[Fin[n], Real], y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if w[i] * w[i] > 1.0:
            y[i] = x[a[i]]


@pytest.mark.parametrize(
    ("kern", "nx", "ny"), [(read_other, 3, 9), (write_other, 9, 3)]
)
def test_bound_violations_on_reads_and_writes_stop_before_launch(
    kern, nx, ny, monkeypatch
):
    def unexpected_launch(*args, **kwargs):
        pytest.fail("compiled execution began before checking the concrete access")

    monkeypatch.setattr(lp.TranslationUnit, "executor", unexpected_launch)
    with pytest.raises(IndexError, match=r"index 4 is out of bounds"):
        LoopyExecutor().run(kern, x=np.arange(nx, dtype=float), y=np.zeros(ny))


def test_affine_access_proved_at_this_shape_keeps_the_compiled_run(monkeypatch):
    from loopty.verify import refusal

    def unexpected_check(*args):
        pytest.fail("isl's size proof suffices for these accesses")

    monkeypatch.setattr(refusal, "_check_concrete_values", unexpected_check)
    x = np.arange(9, dtype=float)
    result = LoopyExecutor().run(Schedule(read_other), x=x, y=np.zeros(5))["y"]
    np.testing.assert_array_equal(result, x[[2, 3, 3, 4, 4]])


def test_wrapped_scalar_preserves_writes_before_the_bad_cell(monkeypatch):
    def unexpected_launch(*args, **kwargs):
        pytest.fail("compiled execution began before checking the narrowed index")

    monkeypatch.setattr(lp.TranslationUnit, "executor", unexpected_launch)
    x = np.arange(150, dtype=float)
    y = np.zeros(29)
    with np.errstate(over="ignore"), pytest.raises(IndexError, match=r"-128.*negative"):
        LoopyExecutor().run(shifted, x=x, s=np.int8(100), y=y)
    np.testing.assert_array_equal(y[:28], x[100:128])
    assert y[28] == 0


def test_indices_in_a_sum_and_a_mask_use_concrete_values(monkeypatch):
    x = np.arange(9, dtype=float)
    a = np.array([1, 64, 2], np.int8)
    result = LoopyExecutor().run(masked_gather, x=x, a=a, y=np.zeros(3))
    np.testing.assert_array_equal(result["y"], [2.0, 0.0, 4.0])

    def unexpected_launch(*args, **kwargs):
        pytest.fail("compiled execution began before checking the reduction")

    monkeypatch.setattr(lp.TranslationUnit, "executor", unexpected_launch)
    with np.errstate(over="ignore"), pytest.raises(IndexError, match=r"-128.*negative"):
        LoopyExecutor().run(sum_indices, x=x, a=a, y=np.zeros(1))


def test_a_reference_branch_cannot_prove_a_target_dependent_access(monkeypatch):
    def unexpected_launch(*args, **kwargs):
        pytest.fail("a reference branch cannot certify this device address")

    monkeypatch.setattr(lp.TranslationUnit, "executor", unexpected_launch)
    with pytest.raises(IndexError, match="floating-point computation.*integer guard"):
        LoopyExecutor().run(
            float_mask, x=np.arange(3, dtype=float), a=np.array([0, 12], np.int8),
            w=np.zeros(2), y=np.zeros(2),
        )


def test_flat_csr_reduction_checks_the_indirect_read_before_launch(monkeypatch):
    import hand_terms as ht

    def unexpected_launch(*args, **kwargs):
        pytest.fail("a bad column in the last CSR row reached the compiled executor")

    monkeypatch.setattr(lp.TranslationUnit, "executor", unexpected_launch)
    arrays = ht.csr_example()
    arrays["col"][-1] = arrays["x"].size
    with pytest.raises(IndexError, match="out of bounds"):
        LoopyExecutor().run(ht.spmv_term(), **arrays)
    assert arrays["y"][0] == arrays["val"][:2] @ arrays["x"][arrays["col"][:2]]
