"""``reduce_max`` and ``reduce_min``: the row maximum of a softmax, and its refusal.

A maximum is a reduction as a sum is, over a domain isl states, and loopy has
it (``MaxReductionOperation``). It folds C's ``fmax`` from ``-inf``, natively
in numpy and compiled in C or OpenCL, so the two agree to the bit, and it
rounds nothing, so it is ``exact``. A maximum of nothing has no value: the
kernel is refused where isl finds an instance whose domain is empty, naming
the domain and the instance.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, TraceError, kernel, reduce_max, reduce_min
from loopty.backends.executor import LoopyExecutor, emit_code

pytest.importorskip("loopy")


@kernel
def row_max(s: Arr[Fin[nq], Fin[nk], Real], m: Arr[Fin[nq], Real]):  # noqa: F821
    """The largest score of each row, where a row has one."""
    for i in m.dom:
        if s.dom[i].size > 0:
            m[i] = reduce_max(s[i, j] for j in s.dom[i])


@kernel
def causal_max(s: Arr[Fin[n], Fin[n], Real], m: Arr[Fin[n], Real]):  # noqa: F821
    """The largest score each query sees: keys up to its own, never none."""
    for i in m.dom:
        m[i] = reduce_max(s[i, j] for j in s.dom[i] if j <= i)


@kernel
def row_max32(
    s: Arr[Fin[nq], Fin[nk], np.float32],  # noqa: F821
    m: Arr[Fin[nq], np.float32],  # noqa: F821
):
    """Single precision stays single precision."""
    for i in m.dom:
        if s.dom[i].size > 0:
            m[i] = reduce_max(s[i, j] for j in s.dom[i])


@kernel
def smallest_count(c: Arr[Fin[nq], Fin[nk], Int], low: Arr[Fin[nq], Int]):  # noqa: F821
    """reduce_min of integers is Python's min."""
    for i in low.dom:
        if c.dom[i].size > 0:
            low[i] = reduce_min(c[i, j] for j in c.dom[i])


@kernel
def stable_exp(
    s: Arr[Fin[nq], Fin[nk], Real],  # noqa: F821
    p: Arr[Fin[nq], Fin[nk], Real],  # noqa: F821
):
    """The numerator of a softmax, shifted by the row maximum: every weight <= 1."""
    for i in p.dom:
        for j in p.dom[i]:
            p[i, j] = s[i, j] - reduce_max(s[i, k] for k in s.dom[i])


@kernel
def unguarded(s: Arr[Fin[nq], Fin[nk], Real], m: Arr[Fin[nq], Real]):  # noqa: F821
    """A row of no keys has no maximum."""
    for i in m.dom:
        m[i] = reduce_max(s[i, j] for j in s.dom[i])


@kernel
def above_the_diagonal(s: Arr[Fin[n], Fin[n], Real], m: Arr[Fin[n], Real]):  # noqa: F821
    """The last row has no key after its own."""
    for i in m.dom:
        m[i] = reduce_max(s[i, j] for j in s.dom[i] if j > i)


@kernel
def of_complex(z: Arr[Fin[n], np.complex128], m: Arr[Fin[1], np.complex128]):  # noqa: F821
    for i in m.dom:
        if z.dom.size > 0:
            m[i] = reduce_max(z[j] for j in z.dom)


@kernel
def masked_by_data(
    s: Arr[Fin[nq], Fin[nk], Real],  # noqa: F821
    keep: Arr[Fin[nq], Fin[nk], Fin[2]],  # noqa: F821
    m: Arr[Fin[nq], Real],  # noqa: F821
):
    for i in m.dom:
        if s.dom[i].size > 0:
            m[i] = reduce_max(s[i, j] for j in s.dom[i] if keep[i, j] == 1)


def scores(nq: int = 5, nk: int = 7, seed: int = 0, dtype=np.float64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(nq, nk)).astype(dtype)


def causal_reference(s: np.ndarray) -> np.ndarray:
    n = s.shape[0]
    masked = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
    return masked.max(axis=1)


# {{{ native


def test_natively_it_is_numpys_max_of_each_row() -> None:
    s = scores()
    m = Arr.zeros(5)
    row_max(s=Arr.from_numpy(s), m=m)
    np.testing.assert_array_equal(m.numpy(), s.max(axis=1))
    c = np.random.default_rng(1).integers(-50, 50, size=(4, 6))
    low = Arr.zeros(4, np.int64)
    smallest_count(c=Arr.from_numpy(c), low=low)
    np.testing.assert_array_equal(low.numpy(), c.min(axis=1))


def test_natively_the_causal_mask_is_the_domain() -> None:
    s = scores(6, 6)
    m = Arr.zeros(6)
    causal_max(s=Arr.from_numpy(s), m=m)
    np.testing.assert_array_equal(m.numpy(), causal_reference(s))


def test_natively_a_nan_is_skipped_as_fmax_skips_it() -> None:
    s = scores(3, 4)
    s[0, 0] = np.nan
    s[1, :] = np.nan
    m = Arr.zeros(3)
    row_max(s=Arr.from_numpy(s), m=m)
    assert m.numpy()[0] == np.nanmax(s[0])
    assert m.numpy()[1] == -np.inf  # the largest term that is not a NaN: none
    assert m.numpy()[2] == s[2].max()


def test_natively_an_empty_domain_is_refused_naming_it() -> None:
    with pytest.raises(ValueError, match=r"reduce_max over j at test_reduce_max\.py"):
        unguarded(s=Arr.from_numpy(np.zeros((2, 0))), m=Arr.zeros(2))
    with pytest.raises(ValueError, match=r"has no terms: the domain it is taken over"):
        reduce_max(x for x in range(0))
    assert reduce_max(x for x in [3, 1, 2]) == 3
    assert reduce_min(x / 2 for x in [3, 1, 2]) == 0.5
    with pytest.raises(TypeError, match="complex numbers have no order"):
        reduce_max(z for z in [1j, 2j])


# }}}


# {{{ compiled, C and OpenCL


def test_c_agrees_with_native_to_the_bit() -> None:
    s = scores()
    compiled = LoopyExecutor().run(row_max, s=s, m=np.zeros(5))["m"]
    np.testing.assert_array_equal(compiled, s.max(axis=1))
    s = scores(6, 6, seed=2)
    compiled = LoopyExecutor().run(causal_max, s=s, m=np.zeros(6))["m"]
    np.testing.assert_array_equal(compiled, causal_reference(s))
    c = np.random.default_rng(3).integers(-50, 50, size=(4, 6))
    compiled = LoopyExecutor().run(smallest_count, c=c, low=np.zeros(4, np.int64))
    np.testing.assert_array_equal(compiled["low"], c.min(axis=1))


def test_c_skips_a_nan_and_the_differential_row_is_tested() -> None:
    s = scores(3, 4)
    s[0, 0] = np.nan
    s[1, :] = np.nan
    compiled = LoopyExecutor().run(row_max, s=s, m=np.zeros(3))["m"]
    native = Arr.zeros(3)
    row_max(s=Arr.from_numpy(s), m=native)
    np.testing.assert_array_equal(compiled, native.numpy())
    fact = LoopyExecutor().differential(
        row_max, Schedule(row_max), {"s": Arr.from_numpy(scores()), "m": Arr.zeros(5)}
    )
    assert fact.status is Status.TESTED, fact.provenance


def test_the_code_is_loopys_max_reduction_in_the_rows_precision() -> None:
    code = emit_code(row_max)
    assert "fmax" in code, code
    single = emit_code(row_max32)
    assert "fmaxf" in single or "fmax(" in single, single
    assert "double" not in single.split("{", 1)[1], single


def test_single_precision_on_c() -> None:
    s = scores(4, 9, dtype=np.float32)
    compiled = LoopyExecutor().run(row_max32, s=s, m=np.zeros(4, np.float32))["m"]
    assert compiled.dtype == np.float32
    np.testing.assert_array_equal(compiled, s.max(axis=1))


def _opencl() -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        if not any(platform.get_devices() for platform in cl.get_platforms()):
            pytest.skip("no OpenCL device")
    except cl.LogicError:
        pytest.skip("no OpenCL device")


@pytest.mark.parametrize("kern", [row_max, row_max32])
def test_opencl_agrees_with_native_to_the_bit(kern) -> None:
    _opencl()
    dtype = np.float32 if kern is row_max32 else np.float64
    s = scores(8, 13, seed=4, dtype=dtype)
    schedule = Schedule(kern, target="opencl").tag(kern.i, "g.0")
    result = LoopyExecutor(target="opencl").run(schedule, s=s, m=np.zeros(8, dtype))
    np.testing.assert_array_equal(result["m"], s.max(axis=1))


def test_opencl_causal_and_shifted_rows() -> None:
    _opencl()
    s = scores(7, 7, seed=5)
    schedule = Schedule(causal_max, target="opencl").tag(causal_max.i, "g.0")
    result = LoopyExecutor(target="opencl").run(schedule, s=s, m=np.zeros(7))
    np.testing.assert_array_equal(result["m"], causal_reference(s))
    s = scores(3, 5, seed=6)
    result = LoopyExecutor(target="opencl").run(stable_exp, s=s, p=np.zeros((3, 5)))
    np.testing.assert_array_equal(result["p"], s - s.max(axis=1, keepdims=True))


def test_a_maximum_inside_a_statement_on_c() -> None:
    s = scores(3, 5, seed=7)
    result = LoopyExecutor().run(stable_exp, s=s, p=np.zeros((3, 5)))
    np.testing.assert_array_equal(result["p"], s - s.max(axis=1, keepdims=True))
    assert (result["p"] <= 0).all()


# }}}


# {{{ the ledger


def rows(kern) -> dict[str, list]:
    out: dict[str, list] = {}
    for fact in kern.facts():
        out.setdefault(fact.kind, []).append(fact)
    return out


def test_the_rows_say_the_maximum_is_exact_and_never_of_nothing() -> None:
    found = rows(row_max)
    (exactness,) = found["exactness"]
    assert exactness.statement == "the maximum stored in m[i] over j is exact"
    assert (exactness.status, exactness.decided_by) == (Status.DECIDED, "type")
    (nonempty,) = found["nonempty"]
    assert nonempty.statement == (
        "the maximum stored in m[i] over j has a term at every instance, so it "
        "has a value"
    )
    assert (nonempty.status, nonempty.decided_by) == (Status.DECIDED, "isl")
    (causal,) = rows(causal_max)["nonempty"]
    assert causal.status is Status.DECIDED
    (low,) = rows(smallest_count)["nonempty"]
    assert low.statement.startswith("the minimum stored in low[i] over j")
    faithful = [f for f in row_max.facts() if f.kind == "trace-faithful"]
    assert faithful and faithful[0].status is Status.TESTED, faithful[0].provenance


def test_a_maximum_inside_a_statement_has_its_rows() -> None:
    found = rows(stable_exp)
    (nonempty,) = found["nonempty"]
    assert nonempty.statement.startswith("the maximum stored in p[i, j] over k")
    assert nonempty.status is Status.DECIDED


# }}}


# {{{ refusals


def test_a_maximum_over_a_domain_that_may_be_empty_is_refused_naming_it() -> None:
    with pytest.raises(TraceError) as caught:
        unguarded.trace()
    message = str(caught.value)
    assert "reduce_max(s[i, j] for j in s.dom[i])" in message, message
    assert "has no term at i = 0, nq = 1, nk = 0" in message, message
    assert "a maximum of nothing has no value" in message
    assert "if s.dom[i].size > 0:" in message
    (refused,) = unguarded.facts()
    assert refused.status is Status.REFUTED


def test_an_empty_last_row_is_refused_at_that_row() -> None:
    refused = r"for j in s\.dom\[i\] if j > i\).*no term at i = "
    with pytest.raises(TraceError, match=refused):
        above_the_diagonal.trace()


def test_complex_terms_and_a_clause_on_data_are_refused_with_the_fix() -> None:
    with pytest.raises(TraceError, match="complex numbers have no order"):
        of_complex.trace()
    with pytest.raises(TraceError, match=r"a maximum has no such term"):
        masked_by_data.trace()


# }}}
