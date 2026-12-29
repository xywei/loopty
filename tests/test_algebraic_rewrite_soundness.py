# ruff: noqa: F821
"""Regression tests for algebraic/rewrite soundness & uv packaging (#728,#730-#732)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest
from lanky import claim
from lanky.ledger import Status
from lanky.prelude import Fn, Nat, Real

from loopty import (
    Arr,
    Fin,
    Schedule,
    decided_facts,
    derive,
    kernel,
    reduce_sum,
)
from loopty.schedule import IllegalCast
from loopty.schedule.algebraic import join_complex_outputs, split_complex_args
from loopty.schedule.batch_lift import TermKernel


def _get_opencl_queue():
    """Return a PyOpenCL CommandQueue (preferring CPU/PoCL) or None."""
    try:
        import pyopencl as cl
    except ImportError:
        return None
    try:
        platforms = cl.get_platforms()
    except Exception:  # noqa: BLE001
        return None
    for plat in platforms:
        if "Portable" in plat.name or "CPU" in plat.name:
            devs = plat.get_devices()
            if devs:
                return cl.CommandQueue(cl.Context([devs[0]]))
    for plat in platforms:
        devs = plat.get_devices()
        if devs:
            return cl.CommandQueue(cl.Context([devs[0]]))
    return None


def _assert_zero_refuted(sched_or_term) -> None:
    if hasattr(sched_or_term, "facts"):
        refuted = [f for f in sched_or_term.facts() if f.status == Status.REFUTED]
        assert not refuted, refuted
        term = sched_or_term.term
    else:
        term = sched_or_term
    checked = decided_facts(term)
    refuted_isl = [f for f in checked if f.status == Status.REFUTED]
    assert not refuted_isl, refuted_isl


def _make_symmetric_matrices(
    rng: np.random.Generator, m: int, n: int
) -> dict[str, np.ndarray]:
    base = rng.standard_normal((m, n))
    signs = ((-1.0) ** np.arange(m))[:, None]
    return {
        "even_odd": 0.5 * (base + base[::-1, ::-1]),
        "anti_even_odd": 0.5 * (base - base[::-1, ::-1]),
        "even": 0.5 * (base + base[:, ::-1]),
        "odd": 0.5 * (base - base[:, ::-1]),
        "alternating": 0.5 * (base + signs * base[:, ::-1]),
    }


# ---------------------------------------------------------------------------
# 1. #728: uv Git install must not depend on local ../lanky path
# ---------------------------------------------------------------------------


def test_pyproject_uv_sources_has_no_local_path() -> None:
    """pyproject.toml must not pin local paths in [tool.uv.sources] (#728)."""
    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))

    deps = data["project"]["dependencies"]
    assert any(d.startswith("lanky>=") for d in deps), deps

    sources = data.get("tool", {}).get("uv", {}).get("sources", {})
    for pkg, spec in sources.items():
        entries = spec if isinstance(spec, list) else [spec]
        for entry in entries:
            if isinstance(entry, dict):
                assert "path" not in entry, (
                    f"[tool.uv.sources] has local path for {pkg!r}: {entry!r}"
                )


# ---------------------------------------------------------------------------
# 2. #731: split_complex must compute both parts before storing either
# ---------------------------------------------------------------------------


@kernel
def _cx_mul_inplace(
    x: Arr[Fin[n], np.complex128], a: Arr[Fin[n], np.complex128]
):
    for i in x.dom:
        x[i] = x[i] * a[i]


@kernel
def _cx_acc_inplace(
    x: Arr[Fin[n], np.complex128], a: Arr[Fin[n], np.complex128]
):
    for i in x.dom:
        x[i] += x[i] * a[i]


@kernel
def _cx_sq_inplace(x: Arr[Fin[n], np.complex128]):
    for i in x.dom:
        x[i] = x[i] * x[i]


@kernel
def _cx_add_inplace(
    x: Arr[Fin[n], np.complex128], a: Arr[Fin[n], np.complex128]
):
    for i in x.dom:
        x[i] = x[i] + a[i]


@kernel
def _cx_times_i_inplace(x: Arr[Fin[n], np.complex128]):
    for i in x.dom:
        x[i] = 1j * x[i]


@kernel
def _cx_mul_inplace_c64(
    x: Arr[Fin[n], np.complex64], a: Arr[Fin[n], np.complex64]
):
    for i in x.dom:
        x[i] = x[i] * a[i]


@kernel
def _cx_self_matvec(
    A: Arr[Fin[n], Fin[n], np.complex128], x: Arr[Fin[n], np.complex128]
):
    for i in x.dom:
        x[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


@pytest.fixture(scope="module")
def _opencl_queue():
    """Return a shared PyOpenCL CommandQueue (preferring CPU/PoCL) or None."""
    return _get_opencl_queue()


@pytest.mark.parametrize(
    ("knl", "uses_a", "ref_fn"),
    [
        (_cx_mul_inplace, True, lambda x, a: x * a),
        (_cx_acc_inplace, True, lambda x, a: x + x * a),
        (_cx_sq_inplace, False, lambda x, a: x * x),
        (_cx_add_inplace, True, lambda x, a: x + a),
        (_cx_times_i_inplace, False, lambda x, a: 1j * x),
    ],
)
def test_split_complex_inplace_updates_c_native_opencl_and_derive(
    knl, uses_a: bool, ref_fn, _opencl_queue
) -> None:
    """split_complex preserves imag part on self-updating complex statements (#731)."""
    rng = np.random.default_rng(731)
    x0 = rng.standard_normal(16) + 1j * rng.standard_normal(16)
    a0 = rng.standard_normal(16) + 1j * rng.standard_normal(16)
    expected = ref_fn(x0, a0)

    # 1. Schedule(knl, target="c").split_complex() + vectorized schedule
    s = Schedule(knl, target="c").split_complex()
    _assert_zero_refuted(s)
    kw_in = {"x": x0.copy(), **({"a": a0.copy()} if uses_a else {})}
    kw = split_complex_args(kw_in, s._split_complex_meta)
    s.compiled()(**kw)
    got_c = join_complex_outputs(kw, s._split_complex_meta)["x"]
    np.testing.assert_allclose(got_c, expected, rtol=1e-13, atol=1e-13)

    s_vec = s.split(knl.i, 4).vectorize(knl.i.inner)
    _assert_zero_refuted(s_vec)
    kw_v = split_complex_args(
        {"x": x0.copy(), **({"a": a0.copy()} if uses_a else {})},
        s._split_complex_meta,
    )
    s_vec.compiled()(**kw_v)
    got_vec = join_complex_outputs(kw_v, s._split_complex_meta)["x"]
    np.testing.assert_allclose(got_vec, expected, rtol=1e-13, atol=1e-13)

    # 2. Native Python execution of the split TermKernel
    kw_nat = split_complex_args(
        {"x": x0.copy(), **({"a": a0.copy()} if uses_a else {})},
        s._split_complex_meta,
    )
    TermKernel(s.term)(**kw_nat)
    got_nat = join_complex_outputs(kw_nat, s._split_complex_meta)["x"]
    np.testing.assert_allclose(got_nat, expected, rtol=1e-13, atol=1e-13)

    # 3. derive(knl).split_complex()
    d = derive(knl).split_complex()
    d_sched = d.schedule(target="c")
    kw_d = split_complex_args(
        {"x": x0.copy(), **({"a": a0.copy()} if uses_a else {})},
        s._split_complex_meta,
    )
    d_sched.compiled()(**kw_d)
    got_d = join_complex_outputs(kw_d, s._split_complex_meta)["x"]
    np.testing.assert_allclose(got_d, expected, rtol=1e-13, atol=1e-13)

    # 4. OpenCL buildability + optional execution when a device is available
    s_ocl = Schedule(knl, target="opencl").split_complex().on_groups(knl.i)
    _assert_zero_refuted(s_ocl)
    s_ocl.require_buildable()
    q = _opencl_queue
    if q is not None:
        kw_ocl = split_complex_args(
            {"x": x0.copy(), **({"a": a0.copy()} if uses_a else {})},
            s_ocl._split_complex_meta,
        )
        import pyopencl.array as cl_array

        held = {name: cl_array.to_device(q, value) for name, value in kw_ocl.items()}
        s_ocl.compiled(q)(**held)
        q.finish()
        got_ocl = join_complex_outputs(
            {name: value.get() for name, value in held.items()},
            s_ocl._split_complex_meta,
        )["x"]
        np.testing.assert_allclose(got_ocl, expected, rtol=1e-13, atol=1e-13)


def test_split_complex_c64_and_inplace_reduction() -> None:
    """complex64 self-multiply and in-place complex reduction match sequential NumPy."""
    rng = np.random.default_rng(7310)
    x64 = (rng.standard_normal(12) + 1j * rng.standard_normal(12)).astype(np.complex64)
    a64 = (rng.standard_normal(12) + 1j * rng.standard_normal(12)).astype(np.complex64)
    s64 = Schedule(_cx_mul_inplace_c64, target="c").split_complex()
    _assert_zero_refuted(s64)
    kw64 = split_complex_args({"x": x64.copy(), "a": a64}, s64._split_complex_meta)
    s64.compiled()(**kw64)
    got64 = join_complex_outputs(kw64, s64._split_complex_meta)["x"]
    np.testing.assert_allclose(got64, x64 * a64, rtol=1e-5, atol=1e-6)

    # Sequential in-place contraction: x[i] = sum_j A[i, j] * x[j]
    A = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    x0 = rng.standard_normal(6) + 1j * rng.standard_normal(6)
    ref = x0.copy()
    for i in range(6):
        ref[i] = np.sum(A[i, :] * ref)
    s_mv = Schedule(_cx_self_matvec, target="c").split_complex()
    _assert_zero_refuted(s_mv)
    kw_mv = split_complex_args({"A": A, "x": x0.copy()}, s_mv._split_complex_meta)
    s_mv.compiled()(**kw_mv)
    got_mv = join_complex_outputs(kw_mv, s_mv._split_complex_meta)["x"]
    np.testing.assert_allclose(got_mv, ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. #730: fold_symmetric cache invalidation and dependence refusal
# ---------------------------------------------------------------------------


@kernel
def _fold_two_passes(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        y[i] = reduce_sum(M[i, j] * x[j] for j in M.dom[i])
    for k in x.dom:
        x[k] = y[k]
    for p in y.dom:
        y[p] = reduce_sum(M[p, j] * x[j] for j in M.dom[p])


@kernel
def _fold_same_loop_write_x(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        y[i] = reduce_sum(M[i, j] * x[j] for j in M.dom[i])
        x[i] = y[i]


@kernel
def _fold_per_row_cell_overwrite(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    t: Arr[Fin[1], Real]
    for i in y.dom:
        t[0] = x[i]
        y[i] = reduce_sum(M[i, j] * t[0] * x[j] for j in M.dom[i])


@kernel
def _fold_per_row_parameter_overwrite(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    t: Arr[Fin[1], Real],
):
    for i in y.dom:
        t[0] = x[i]
        y[i] = reduce_sum(M[i, j] * t[0] * x[j] for j in M.dom[i])


@kernel
def _fold_inplace_x(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
):
    for i in x.dom:
        x[i] = reduce_sum(M[i, j] * x[j] for j in M.dom[i])


@kernel
def _fold_outer_time_loop(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    steps: Arr[Fin[T], Real],
):
    for t in steps.dom:
        for i in y.dom:
            y[i] = reduce_sum(M[i, j] * steps[t] * x[j] for j in M.dom[i])
        for k in x.dom:
            x[k] = y[k]


@kernel
def _fold_unrolled_three_passes(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for _t in Fin[3]:
        for i in y.dom:
            y[i] = reduce_sum(M[i, j] * x[j] for j in M.dom[i])
        for k in x.dom:
            x[k] = y[k]


@kernel
def _fold_independent_sibling(
    M: Arr[Fin[n], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    t: Arr[Fin[n], Real],
):
    for i in y.dom:
        t[i] = x[i] + 1.0
        y[i] = reduce_sum(M[i, j] * x[j] for j in M.dom[i])


@pytest.mark.parametrize(
    "parity", ["even_odd", "anti_even_odd", "even", "odd", "alternating"]
)
def test_fold_symmetric_recomputes_input_after_write(parity: str) -> None:
    """Case 1 (#730): second contraction re-reads x after x[k]=y[k] for odd & even n."""
    # Compile symbolic-in-n Schedule and Derivation once per parity, then verify
    # both odd (n=5) and even (n=6) sizes against exact NumPy.
    mat5 = _make_symmetric_matrices(np.random.default_rng(735), 5, 5)[parity]
    s = Schedule(_fold_two_passes, target="c").fold_symmetric(
        "j", parity=parity, matrix=mat5
    )
    _assert_zero_refuted(s)
    fn_s = s.compiled()

    d = derive(_fold_two_passes).fold_symmetric("j", parity=parity, matrix=mat5)
    fn_d = d.schedule(target="c").compiled()

    for n in (5, 6):
        rng = np.random.default_rng(730 + n)
        mat = _make_symmetric_matrices(rng, n, n)[parity]
        xv = rng.standard_normal(n)
        expected = mat @ (mat @ xv)

        yv = np.zeros(n)
        fn_s(M=mat, x=xv.copy(), y=yv)
        np.testing.assert_allclose(yv, expected, rtol=1e-13, atol=1e-13)

        yv_d = np.zeros(n)
        fn_d(M=mat, x=xv.copy(), y=yv_d)
        np.testing.assert_allclose(yv_d, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    "parity", ["even_odd", "anti_even_odd", "even", "odd", "alternating"]
)
def test_fold_symmetric_refuses_same_loop_input_write(parity: str) -> None:
    """Case 2 (#730): x[i] written in the contraction loop refuses with witness pair."""
    rng = np.random.default_rng(7302)
    mat = _make_symmetric_matrices(rng, 6, 6)[parity]

    with pytest.raises(IllegalCast, match=r"writes x\[0\].*read by") as exc_info:
        Schedule(_fold_same_loop_write_x, target="c").fold_symmetric(
            "j", parity=parity, matrix=mat
        )
    assert exc_info.value.witness is not None
    assert len(exc_info.value.instances) == 2

    with pytest.raises(IllegalCast, match=r"writes x\[0\].*read by"):
        derive(_fold_same_loop_write_x).fold_symmetric(
            "j", parity=parity, matrix=mat
        )


@pytest.mark.parametrize(
    "parity", ["even_odd", "anti_even_odd", "even", "odd", "alternating"]
)
def test_fold_symmetric_per_row_cell_overwrite(parity: str) -> None:
    """Case 3 (#730): even_odd/anti_even_odd refuse; in-place parities stay exact."""
    rng = np.random.default_rng(7303)
    mat = _make_symmetric_matrices(rng, 6, 6)[parity]

    if parity in ("even_odd", "anti_even_odd"):
        with pytest.raises(
            IllegalCast, match=r"reads t\[0\].*overwritten by"
        ) as exc_info:
            Schedule(_fold_per_row_cell_overwrite, target="c").fold_symmetric(
                "j", parity=parity, matrix=mat
            )
        assert exc_info.value.witness is not None
        assert len(exc_info.value.instances) == 2
    else:
        xv = rng.standard_normal(6)
        yv = np.zeros(6)
        s = Schedule(_fold_per_row_cell_overwrite, target="c").fold_symmetric(
            "j", parity=parity, matrix=mat
        )
        _assert_zero_refuted(s)
        s.compiled()(M=mat, x=xv, y=yv)
        np.testing.assert_allclose(yv, xv * (mat @ xv), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("parity", ["even", "odd", "alternating"])
def test_fold_symmetric_refuses_an_overwritten_parameter(parity: str) -> None:
    """A parameter written once per row breaks `disjoint-writes`, a local does not."""
    mat = _make_symmetric_matrices(np.random.default_rng(7303), 6, 6)[parity]
    with pytest.raises(IllegalCast, match=r"distinct instances of .*t\[0\]"):
        Schedule(_fold_per_row_parameter_overwrite, target="c").fold_symmetric(
            "j", parity=parity, matrix=mat
        )


def test_fold_symmetric_additional_dependence_cases() -> None:
    """In-place/outer-loop carried deps refuse; valid siblings & multi-pass work."""
    rng = np.random.default_rng(7304)
    mat = _make_symmetric_matrices(rng, 7, 7)["even_odd"]
    xv = rng.standard_normal(7)

    with pytest.raises(IllegalCast, match=r"writes x\[0\].*read by") as exc1:
        Schedule(_fold_inplace_x, target="c").fold_symmetric(
            "j", parity="even_odd", matrix=mat
        )
    assert len(exc1.value.instances) == 2

    with pytest.raises(IllegalCast, match=r"scheduled earlier") as exc2:
        Schedule(_fold_outer_time_loop, target="c").fold_symmetric(
            "j", parity="even_odd", matrix=mat
        )
    assert len(exc2.value.instances) == 2

    # Valid unrolled 3-step power iteration
    s3 = Schedule(_fold_unrolled_three_passes, target="c").fold_symmetric(
        "j", parity="even_odd", matrix=mat
    )
    _assert_zero_refuted(s3)
    y3 = np.zeros(7)
    s3.compiled()(M=mat, x=xv.copy(), y=y3)
    np.testing.assert_allclose(y3, mat @ (mat @ (mat @ xv)), rtol=1e-13, atol=1e-13)

    # Valid independent sibling sharing loop iname `i` (no Loopy CycleError)
    s_sib = Schedule(_fold_independent_sibling, target="c").fold_symmetric(
        "j", parity="even_odd", matrix=mat
    )
    _assert_zero_refuted(s_sib)
    y_sib = np.zeros(7)
    t_sib = np.zeros(7)
    s_sib.compiled()(M=mat, x=xv, y=y_sib, t=t_sib)
    np.testing.assert_allclose(y_sib, mat @ xv, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(t_sib, xv + 1.0, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. #732: rewrite(..., keep=...) must refuse when enclosing nest mutates reads
# ---------------------------------------------------------------------------


@claim
def _two_passes(
    n: Nat,
    F: Fn[Fin[n], Fin[n], Real],
    G: Fn[Fin[n], Fin[n], Real],
    u: Fn[Fin[n], Fin[n], Real],
    k: Fin[n],
    j: Fin[n],
) -> sum(
    F[k, b] * G[j, a] * u[b, a] for b in Fin[n] for a in Fin[n]
) == sum(
    F[k, b] * sum(G[j, a] * u[b, a] for a in Fin[n]) for b in Fin[n]
):
    """Kronecker contraction factors into two passes."""


@kernel
def _rewrite_mutates_u_after(
    A: Arr[Fin[n], Fin[n], Real],
    B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real],
    Y: Arr[Fin[n], Fin[n], Real],
):
    for i in A.dom[0]:
        for j in B.dom[0]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
            )
        U[0, i] = 0.5 * Y[i, 0]


@kernel
def _rewrite_mutates_u_before(
    A: Arr[Fin[n], Fin[n], Real],
    B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real],
    Y: Arr[Fin[n], Fin[n], Real],
):
    for i in A.dom[0]:
        U[0, i] = 0.5 * A[i, 0]
        for j in B.dom[0]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
            )


@kernel
def _rewrite_self_writes_u(
    A: Arr[Fin[n], Fin[n], Real],
    B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real],
):
    for i in A.dom[0]:
        for j in B.dom[0]:
            U[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
            )


@kernel
def _rewrite_separate_earlier_write_u(
    A: Arr[Fin[n], Fin[n], Real],
    B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real],
    Y: Arr[Fin[n], Fin[n], Real],
):
    for p in U.dom[0]:
        for q in U.dom[1]:
            U[p, q] = U[p, q] + 1.0
    for i in A.dom[0]:
        for j in B.dom[0]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
            )


@kernel
def _rewrite_separate_later_write_u(
    A: Arr[Fin[n], Fin[n], Real],
    B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real],
    Y: Arr[Fin[n], Fin[n], Real],
):
    for i in A.dom[0]:
        for j in B.dom[0]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
            )
    for k in U.dom[0]:
        U[0, k] = 0.5 * Y[k, 0]


@kernel
def _rewrite_same_nest_unrelated_write(
    A: Arr[Fin[n], Fin[n], Real],
    B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real],
    Y: Arr[Fin[n], Fin[n], Real],
    W: Arr[Fin[n], Real],
):
    for i in A.dom[0]:
        W[i] = 2.0 * A[i, 0]
        for j in B.dom[0]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
            )


def test_rewrite_keep_refuses_enclosing_nest_mutation_and_names_cell() -> None:
    """#732 reproducer: keep= refuses with the conflicting write, read, and cell."""
    with pytest.raises(
        IllegalCast,
        match=r"writes U\[0, 0\].*read by",
    ):
        Schedule(_rewrite_mutates_u_after).rewrite(
            _rewrite_mutates_u_after.Y, by=_two_passes, keep=("V",)
        )

    # Without keep=, rewriting stays inside the loop and matches the original kernel.
    rng = np.random.default_rng(732)
    A = rng.standard_normal((4, 4))
    B = rng.standard_normal((4, 4))
    U0 = rng.standard_normal((4, 4))
    Y_ref = np.zeros((4, 4))
    U_ref = U0.copy()
    Schedule(_rewrite_mutates_u_after, target="c").compiled()(
        A=A, B=B, U=U_ref, Y=Y_ref
    )
    Y_got = np.zeros((4, 4))
    U_got = U0.copy()
    Schedule(_rewrite_mutates_u_after, target="c").rewrite(
        _rewrite_mutates_u_after.Y, by=_two_passes
    ).compiled()(A=A, B=B, U=U_got, Y=Y_got)
    np.testing.assert_allclose(Y_got, Y_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(U_got, U_ref, rtol=1e-13, atol=1e-13)

    # Write before stmt in same enclosing nest
    with pytest.raises(
        IllegalCast,
        match=r"writes U\[0, 0\].*read by",
    ):
        Schedule(_rewrite_mutates_u_before).rewrite(
            _rewrite_mutates_u_before.Y, by=_two_passes, keep=("V",)
        )

    # Self-write by the rewritten statement itself
    with pytest.raises(
        IllegalCast,
        match=r"writes U\[.*read by",
    ):
        Schedule(_rewrite_self_writes_u).rewrite(
            _rewrite_self_writes_u.U, by=_two_passes, keep=("V",)
        )


def test_rewrite_keep_allows_disjoint_and_separate_nest_writes() -> None:
    """Valid writes in separate nests or to unrelated arrays still allow keep=."""
    rng = np.random.default_rng(7321)
    A = rng.standard_normal((4, 4))
    B = rng.standard_normal((4, 4))
    U0 = rng.standard_normal((4, 4))

    # Separate earlier nest writes U -> kept V runs after that nest
    s_early = Schedule(_rewrite_separate_earlier_write_u, target="c").rewrite(
        _rewrite_separate_earlier_write_u.Y, by=_two_passes, keep=("V",)
    )
    Y_e = np.zeros((4, 4))
    s_early.compiled()(A=A, B=B, U=U0.copy(), Y=Y_e)
    np.testing.assert_allclose(Y_e, A @ (U0 + 1.0) @ B.T, rtol=1e-13, atol=1e-13)

    # Separate later nest writes U -> kept V runs before both nests
    s_late = Schedule(_rewrite_separate_later_write_u, target="c").rewrite(
        _rewrite_separate_later_write_u.Y, by=_two_passes, keep=("V",)
    )
    Y_l = np.zeros((4, 4))
    U_l = U0.copy()
    s_late.compiled()(A=A, B=B, U=U_l, Y=Y_l)
    expected_y = A @ U0 @ B.T
    np.testing.assert_allclose(Y_l, expected_y, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        U_l[0, :], 0.5 * expected_y[:, 0], rtol=1e-13, atol=1e-13
    )

    # Same enclosing nest writes unrelated array W before Y -> valid & stays fused
    s_unrel = Schedule(_rewrite_same_nest_unrelated_write, target="c").rewrite(
        _rewrite_same_nest_unrelated_write.Y, by=_two_passes, keep=("V",)
    )
    Y_u = np.zeros((4, 4))
    W_u = np.zeros(4)
    s_unrel.compiled()(A=A, B=B, U=U0.copy(), Y=Y_u, W=W_u)
    np.testing.assert_allclose(Y_u, expected_y, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(W_u, 2.0 * A[:, 0], rtol=1e-13, atol=1e-13)
