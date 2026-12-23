"""Tests for unified local arrays (#717) and ruff/pyright/mypy typing (#720).

This file uses ``local(...)`` and ``Annotated[Arr, ...]`` with zero
``# noqa: F821`` directives.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Bool,
    Complex,
    Const,
    Distinct,
    DType,
    Fin,
    Int,
    IslOracle,
    Nat,
    Ragged,
    Real,
    Schedule,
    ScopedTemp,
    TraceError,
    Where,
    dims,
    facts_for,
    kernel,
    local,
    reduce_sum,
    scratch,
)
from loopty.backends.executor import emit_code
from loopty.backends.lower import (
    DEFAULT_MAX_STACK_BYTES,
    StackLimitWarning,
    max_stack_bytes,
)
from loopty.ir.interpret import interpret

n, m, D, p_dim = dims("n m D p_dim")
i_dom, j_dom = dims("i_dom j_dom")
T_work = DType("T_work", default=Real, kind="inexact")


def _assert_zero_refuted(knl) -> None:
    oracle = IslOracle()
    refuted = []
    for fact in facts_for(knl.term):
        settled = oracle.establish(fact) or fact
        if settled.status is Status.REFUTED:
            refuted.append(settled)
    assert not refuted, f"Refuted facts for {knl.qualname}: {refuted}"


# {{{ 1. Unified affine size expressions across all local-array spellings


@kernel
def local_affine_shift(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
) -> None:
    work = local(Fin[n + 1], Real)
    for i in x.dom:
        work[i + 1] = x[i] * 2.0
    for i in y.dom:
        y[i] = work[i] + work[i + 1]


@kernel
def zeros_affine_shift(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
) -> None:
    work = Arr.zeros((Fin[n + 1],), Real)
    for i in x.dom:
        work[i + 1] = x[i] * 2.0
    for i in y.dom:
        y[i] = work[i] + work[i + 1]


@kernel
def scratch_affine_shift(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
) -> None:
    work = scratch((Fin[n + 1],), Real)
    for i in x.dom:
        work[i + 1] = x[i] * 2.0
    for i in y.dom:
        y[i] = work[i] + work[i + 1]


@kernel
def local_affine_2d_with_local_dim(
    x: Annotated[Arr, Fin[m], Fin[n], Real],
    y: Annotated[Arr, Fin[m], Fin[n], Real],
) -> None:
    work = local(Fin[m], Fin[n + D + 2], Real)
    for i, j in x.dom:
        work[i, j + 1] = x[i, j] + 1.0
    for i, j in y.dom:
        y[i, j] = work[i, j] + work[i, j + 1] + work[i, j + 2]


@kernel
def zeros_with_local_dim(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
) -> None:
    work = Arr.zeros((Fin[n + D + 2],), Real)
    for i in x.dom:
        work[i + 1] = x[i] * 3.0
    for i in y.dom:
        y[i] = work[i] + work[i + 1]


@kernel
def scratch_with_local_dim(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
) -> None:
    work = scratch((Fin[n + D + 2],), Real)
    for i in x.dom:
        work[i + 1] = x[i] * 3.0
    for i in y.dom:
        y[i] = work[i] + work[i + 1]


@kernel
def local_2m_plus_1(
    x: Annotated[Arr, Fin[m], Real],
    y: Annotated[Arr, Fin[m], Real],
) -> None:
    work = local(Fin[2 * m + 1], Real)
    for i in x.dom:
        work[2 * i + 1] = x[i] * 4.0
    for i in y.dom:
        y[i] = work[2 * i] + work[2 * i + 1]


@kernel
def local_init_variants(
    x: Annotated[Arr, Fin[n], Real],
    y_one: Annotated[Arr, Fin[n], Real],
    y_uninit: Annotated[Arr, Fin[n], Real],
) -> None:
    ones = local(Fin[n + 1], Real, init=1.0)
    raw = local(Fin[n], Real, init=None)
    for i in x.dom:
        ones[i + 1] = ones[i + 1] + x[i]
        raw[i] = x[i] * 2.0
    for i in y_one.dom:
        y_one[i] = ones[i] + ones[i + 1]
        y_uninit[i] = raw[i] + 0.5


@kernel
def local_inside_loop(
    a: Annotated[Arr, Fin[m], Fin[n], Real],
    y: Annotated[Arr, Fin[m], Real],
) -> None:
    for r in a.dom:
        row_buf = local(Fin[n + 1], Real)
        for c in a.dom[r]:
            row_buf[c + 1] = a[r, c] * a[r, c]
        y[r] = reduce_sum(row_buf[c] + row_buf[c + 1] for c in a.dom[r])


@kernel
def local_polymorphic_dtype(
    x: Annotated[Arr, Fin[n], T_work],
    y: Annotated[Arr, Fin[n], T_work],
) -> None:
    work = local(Fin[n + 1], T_work)
    for i in x.dom:
        work[i + 1] = x[i] + x[i]
    for i in y.dom:
        y[i] = work[i] + work[i + 1]


@pytest.mark.parametrize(
    "knl",
    [local_affine_shift, zeros_affine_shift, scratch_affine_shift],
)
def test_unified_affine_extent_n_plus_1_across_all_spellings(knl) -> None:
    _assert_zero_refuted(knl)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    want = np.zeros_like(x)
    want[0] = 2.0 * x[0]
    want[1:] = 2.0 * x[:-1] + 2.0 * x[1:]

    y_nat = np.full_like(x, np.nan)
    knl(x, y_nat)
    np.testing.assert_allclose(y_nat, want)

    y_interp = np.full_like(x, np.nan)
    interpret(knl.term, {"x": x, "y": y_interp})
    np.testing.assert_allclose(y_interp, want)

    y_comp = np.full_like(x, np.nan)
    Schedule(knl).compiled()(x=x, y=y_comp)
    np.testing.assert_allclose(y_comp, want)

    y_native_c = np.full_like(x, np.nan)
    Schedule(knl).compile_c()(x=x, y=y_native_c)
    np.testing.assert_allclose(y_native_c, want)


def test_local_2m_plus_1_and_init_variants_and_loop_scoped() -> None:
    _assert_zero_refuted(local_2m_plus_1)
    _assert_zero_refuted(local_init_variants)
    _assert_zero_refuted(local_inside_loop)

    x = np.array([1.5, -2.0, 3.25, 4.0])
    y_nat = np.zeros_like(x)
    y_c = np.zeros_like(x)
    local_2m_plus_1(x, y_nat)
    Schedule(local_2m_plus_1).compiled()(x=x, y=y_c)
    np.testing.assert_allclose(y_nat, 4.0 * x)
    np.testing.assert_allclose(y_c, y_nat)

    # init=1.0 and init=None
    y1_nat, yu_nat = np.zeros_like(x), np.zeros_like(x)
    y1_c, yu_c = np.zeros_like(x), np.zeros_like(x)
    local_init_variants(x, y1_nat, yu_nat)
    Schedule(local_init_variants).compiled()(x=x, y_one=y1_c, y_uninit=yu_c)
    np.testing.assert_allclose(y1_c, y1_nat)
    np.testing.assert_allclose(yu_c, yu_nat)
    assert "raw.zeros" not in {s.id for s in local_init_variants.term.stmts}

    # Loop-scoped local(...) creates a ScopedTemp with scope=("r",)
    scoped = local_inside_loop.term.scoped_temporaries
    assert len(scoped) == 1
    assert isinstance(scoped[0], ScopedTemp)
    assert scoped[0].scope == ("r",)
    a = np.arange(12.0).reshape(3, 4)
    yr_nat, yr_c = np.zeros(3), np.zeros(3)
    local_inside_loop(a, yr_nat)
    Schedule(local_inside_loop).compiled()(a=a, y=yr_c)
    np.testing.assert_allclose(yr_c, yr_nat)

    # Polymorphic DType works with local(...)
    x32 = x.astype(np.float32)
    y32_nat = np.zeros_like(x32)
    y32_c = np.zeros_like(x32)
    local_polymorphic_dtype(x32, y32_nat)
    Schedule(local_polymorphic_dtype.specialize(T_work=np.float32)).compiled()(
        x=x32, y=y32_c
    )
    np.testing.assert_allclose(y32_c, y32_nat)


def test_local_array_invalid_extents_rejected_uniformly() -> None:
    @kernel
    def bad_data_local(x: Annotated[Arr, Fin[n], Real]) -> None:
        buf = local(x[0], Real)
        x[0] = buf[0]

    @kernel
    def bad_loop_local(x: Annotated[Arr, Fin[n], Real]) -> None:
        for i in x.dom:
            buf = local(Fin[i + 1], Real)
            x[i] = buf[0]

    @kernel
    def bad_non_affine_local(
        x: Annotated[Arr, Fin[m], Fin[n], Real],
    ) -> None:
        buf = local(Fin[m * n], Real)
        x[0, 0] = buf[0]

    @kernel
    def bad_escape_local(x: Annotated[Arr, Fin[n], Real]) -> None:
        for i in x.dom:
            buf = local(Fin[4], Real)
            buf[0] = x[i]
        x[0] = buf[0]  # pyright: ignore[reportPossiblyUnboundVariable]

    with pytest.raises(TraceError, match="ragged or data-dependent"):
        _ = bad_data_local.term
    with pytest.raises(TraceError, match="depends on loop variable"):
        _ = bad_loop_local.term
    with pytest.raises(TraceError, match="affine"):
        _ = bad_non_affine_local.term
    with pytest.raises(TraceError, match="escaped its enclosing loop"):
        _ = bad_escape_local.term


# }}}


# {{{ 2. Native execution accepts local-only size kwargs (D=...)


def _load_body_ann_local_dim_kernel(tmp_path: Path):
    """Load a file-backed kernel using bare body annotation with local-only Dim."""
    import importlib.util

    mod_path = tmp_path / "body_ann_local_dim_mod.py"
    mod_path.write_text(
        """from __future__ import annotations
from typing import Annotated
from loopty import Arr, Fin, Real, dims, kernel

n, D = dims("n D")

@kernel
def body_ann_with_local_dim(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
) -> None:
    work: Annotated[Arr, Fin[n + D + 2], Real]
    for i in work.dom:
        work[i] = 0.0
    for i in x.dom:
        work[i + 1] = x[i] * 3.0
    for i in y.dom:
        y[i] = work[i] + work[i + 1]
"""
    )
    spec = importlib.util.spec_from_file_location("body_ann_local_dim_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.body_ann_with_local_dim


def test_native_execution_accepts_local_only_size_kwargs(tmp_path: Path) -> None:
    _assert_zero_refuted(local_affine_2d_with_local_dim)
    assert "D" in local_affine_2d_with_local_dim.term.sizes

    x2 = np.arange(12.0).reshape(3, 4)
    y2_nat = np.full_like(x2, np.nan)
    y2_interp = np.full_like(x2, np.nan)
    local_affine_2d_with_local_dim(x=x2, y=y2_nat, D=4)
    interpret(
        local_affine_2d_with_local_dim.term,
        {"x": x2, "y": y2_interp, "D": 4},
    )
    np.testing.assert_allclose(y2_nat, y2_interp)

    # Positional + size kwarg works too, across all 4 spellings!
    body_ann_knl = _load_body_ann_local_dim_kernel(tmp_path)
    x1 = np.array([1.0, 2.0, 3.0, 4.0])
    for knl in (zeros_with_local_dim, scratch_with_local_dim, body_ann_knl):
        assert "D" in knl.term.sizes
        y_nat = np.full_like(x1, np.nan)
        y_int = np.full_like(x1, np.nan)
        knl(x1, y_nat, D=3)
        interpret(knl.term, {"x": x1, "y": y_int, "D": 3})
        np.testing.assert_allclose(y_nat, y_int)

    # Emitted C takes D as an explicit size parameter
    code = emit_code(Schedule(local_affine_2d_with_local_dim))
    assert "D" in code


def test_native_and_interpret_validate_size_kwargs(tmp_path: Path) -> None:
    body_ann_knl = _load_body_ann_local_dim_kernel(tmp_path)
    x1 = np.array([1.0, 2.0, 3.0])
    y1 = np.zeros_like(x1)

    # Missing required local-only size symbol D
    with pytest.raises(TypeError, match="unresolved size symbol D"):
        zeros_with_local_dim(x1, y1)
    with pytest.raises(TypeError, match="unresolved size symbol D"):
        scratch_with_local_dim(x1, y1)
    with pytest.raises(TypeError, match="unresolved size symbol D"):
        body_ann_knl(x1, y1)

    # Negative size rejected
    with pytest.raises(ValueError, match="non-negative"):
        zeros_with_local_dim(x1, y1, D=-1)
    with pytest.raises(ValueError, match="non-negative"):
        interpret(zeros_with_local_dim.term, {"x": x1, "y": y1, "D": -1})

    # Non-integer / bool size rejected
    with pytest.raises(TypeError, match="integer"):
        zeros_with_local_dim(x1, y1, D=1.5)
    with pytest.raises(TypeError, match="integer"):
        zeros_with_local_dim(x1, y1, D=True)
    with pytest.raises(TypeError, match="integer"):
        interpret(zeros_with_local_dim.term, {"x": x1, "y": y1, "D": True})

    # Unknown kwarg still raises TypeError
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        zeros_with_local_dim(x1, y1, D=2, bogus=99)

    # Conflicting explicit size disagrees with array shape
    with pytest.raises(ValueError, match="disagrees"):
        zeros_with_local_dim(x1, y1, D=2, n=99)


# }}}


# {{{ 3. Stack-overflow protection: auto-heap promotion + StackLimitWarning


@kernel
def four_huge_scratch_arrays(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
    sz: Const[int] = 327_680,  # 327,680 * 8 B = 2.5 MiB each -> 10 MiB total!
) -> None:
    for r in x.dom:
        a = scratch((sz,), Real)
        b = scratch((sz,), Real)
        c = scratch((sz,), Real)
        d = scratch((sz,), Real)
        a[0] = x[r] + 1.0
        b[0] = x[r] + 2.0
        c[0] = x[r] + 3.0
        d[0] = x[r] + 4.0
        y[r] = a[0] + b[0] + c[0] + d[0]


@kernel
def four_cumulative_scratch_arrays(
    x: Annotated[Arr, Fin[n], Real],
    y: Annotated[Arr, Fin[n], Real],
    sz: Const[int] = 16_384,  # 16,384 * 8 B = 128 KiB each -> 512 KiB > 256 KiB!
) -> None:
    for r in x.dom:
        a = scratch((sz,), Real)
        b = scratch((sz,), Real)
        c = scratch((sz,), Real)
        d = scratch((sz,), Real)
        a[0] = x[r]
        b[0] = x[r] * 2.0
        c[0] = x[r] * 3.0
        d[0] = x[r] * 4.0
        y[r] = a[0] + b[0] + c[0] + d[0]


@kernel
def dynamic_loop_scratch(
    x: Annotated[Arr, Fin[m], Fin[n], Real],
    y: Annotated[Arr, Fin[m], Real],
) -> None:
    for r in x.dom:
        buf = scratch((Fin[n],), Real)
        for c in x.dom[r]:
            buf[c] = x[r, c] * 2.0
        y[r] = reduce_sum(buf[c] for c in buf.dom)


def test_four_2_5mb_scratch_arrays_auto_promoted_off_stack() -> None:
    assert max_stack_bytes() == DEFAULT_MAX_STACK_BYTES == 256 * 1024
    spec = four_huge_scratch_arrays.specialize(sz=327_680)
    code = emit_code(Schedule(spec))
    # All 4 buffers exceed 256 KiB -> promoted to heap pointer args, NOT C stack!
    for name in ("a", "b", "c", "d"):
        assert f"double {name}[327680]" not in code
        assert f"__restrict__ {name}" in code

    # Actually execute with 10 MiB total buffers (would blow an 8 MiB stack!)
    x = np.array([1.0, 2.0, 3.0])
    y_c = np.zeros_like(x)
    Schedule(spec).compile_c()(x=x, y=y_c)
    np.testing.assert_allclose(y_c, 4.0 * x + 10.0)


def test_cumulative_stack_budget_auto_promotes_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = four_cumulative_scratch_arrays.specialize(sz=16_384)
    # 4 * 128 KiB = 512 KiB > 256 KiB -> at least 2 arrays promoted so stack <= 256 KiB
    code_default = emit_code(Schedule(spec))
    on_stack = sum(
        1 for name in ("a", "b", "c", "d") if f"double {name}[16384]" in code_default
    )
    assert on_stack <= 2

    # Raising LOOPTY_MAX_STACK_BYTES above 512 KiB allows all 4 on stack
    monkeypatch.setenv("LOOPTY_MAX_STACK_BYTES", str(1024 * 1024))
    assert max_stack_bytes() == 1024 * 1024
    # Fresh schedule to bypass codegen cache key if any
    spec2 = four_cumulative_scratch_arrays.specialize(sz=16_384)
    from loopty.backends.lower import heap_temporaries

    heaped, _ = heap_temporaries(Schedule(spec2).kernel, spec2.term)
    assert set(heaped.default_entrypoint.temporary_variables) >= {"a", "b", "c", "d"}

    # Lowering LOOPTY_MAX_STACK_BYTES to 1024 promotes ALL 4
    monkeypatch.setenv("LOOPTY_MAX_STACK_BYTES", "1024")
    heaped_small, _ = heap_temporaries(Schedule(spec2).kernel, spec2.term)
    for name in ("a", "b", "c", "d"):
        assert name not in heaped_small.default_entrypoint.temporary_variables


def test_parallel_oversized_scratch_emits_stack_limit_warning() -> None:
    spec = four_huge_scratch_arrays.specialize(sz=327_680)
    sched = Schedule(spec).parallel(spec.r)
    from loopty.backends.lower import heap_temporaries

    with pytest.warns(StackLimitWarning, match="LOOPTY_MAX_STACK_BYTES"):
        heaped, _ = heap_temporaries(sched.kernel, spec.term)
    # Must stay thread-private (not shared across OpenMP threads!)
    for name in ("a", "b", "c", "d"):
        assert name in heaped.default_entrypoint.temporary_variables


def test_dynamic_symbolic_scratch_promotes_at_large_runtime_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOOPTY_MAX_STACK_BYTES", "1024")
    compiled = Schedule(dynamic_loop_scratch).compiled()
    # Small n=8 (64 bytes <= 1024): stays on stack
    x_small = np.ones((2, 8))
    y_small = np.zeros(2)
    compiled(x=x_small, y=y_small)
    np.testing.assert_allclose(y_small, [16.0, 16.0])

    # Large n=512 (4096 bytes > 1024): auto-promoted to heap at call time
    x_large = np.ones((2, 512))
    y_large = np.zeros(2)
    compiled(x=x_large, y=y_large)
    np.testing.assert_allclose(y_large, [1024.0, 1024.0])


# }}}


# {{{ 4. Typing ergonomics: Annotated[Arr, ...], lazy export, ruff / basedpyright / mypy


@kernel
def annotated_full_surface(
    k: Nat,
    s: Int,
    alpha: Real,
    flag: Bool,
    z: Complex,
    idx: Annotated[Arr, Fin[n], Distinct[Fin[m]]],
    x: Annotated[Arr, Fin[n], Fin[2], Real],
    y: Annotated[Arr, Fin[m], Real],
) -> None:
    work = local(Fin[m], Real)
    for i in x.dom:
        if flag:
            work[idx[i]] = alpha * (x[i, 0] + x[i, 1]) + k + s
    for j in y.dom:
        y[j] = work[j] + z.real


@kernel
def annotated_ragged_and_where(
    val: Annotated[Arr, Fin[n], Ragged, Real],
    tri: Annotated[
        Arr, Where[i_dom : Fin[n], j_dom : Fin[n], j_dom <= i_dom], Real
    ],
    out: Annotated[Arr, Fin[n], Real],
) -> None:
    for r in out.dom:
        out[r] = reduce_sum(val[r, j] for j in val.dom[r]) + reduce_sum(
            tri[r, j] for j in tri.dom[r]
        )


def test_annotated_parameter_syntax_parity_and_obligations() -> None:
    _assert_zero_refuted(annotated_full_surface)
    _assert_zero_refuted(annotated_ragged_and_where)

    idx = np.array([2, 0, 1], dtype=np.int64)
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y_nat = np.zeros(4)
    y_c = np.zeros(4)
    annotated_full_surface(1, -1, 2.0, True, 0.5 + 1.0j, idx, x, y_nat)
    Schedule(annotated_full_surface).compile_c()(
        k=1, s=-1, alpha=2.0, flag=True, z=0.5 + 1.0j, idx=idx, x=x, y=y_c
    )
    np.testing.assert_allclose(y_c, y_nat)
    np.testing.assert_allclose(y_nat, [14.5, 22.5, 6.5, 0.5])


def test_local_preserves_lazy_import_boundary() -> None:
    probe = """import sys
import loopty
from loopty import local
assert callable(local)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def _find_tool(name: str) -> str | None:
    candidate = Path(sys.executable).parent / name
    if candidate.exists():
        return str(candidate)
    return shutil.which(name)


def test_ruff_basedpyright_and_mypy_clean_on_annotated_local_kernel(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "clean_kernel.py"
    sample.write_text(
        '''"""Sample kernel module that must pass ruff, basedpyright, and mypy."""

from __future__ import annotations

from typing import Annotated

from loopty import (
    Arr,
    Bool,
    Complex,
    Distinct,
    Fin,
    Int,
    Nat,
    Real,
    dims,
    kernel,
    local,
)

n, m, D = dims("n m D")


@kernel
def clean_kernel(
    k: Nat,
    s: Int,
    alpha: Real,
    flag: Bool,
    z: Complex,
    idx: Annotated[Arr, Fin[n], Distinct[Fin[m]]],
    x: Annotated[Arr, Fin[n], Fin[2], Real],
    y: Annotated[Arr, Fin[m], Real],
) -> None:
    work = local(Fin[m], Fin[n + D + 2], Real)
    for i in x.dom:
        if flag:
            work[idx[i], i + D] = alpha * (x[i, 0] + x[i, 1]) + k + s
    for j in y.dom:
        y[j] = work[j, D] + z.real
'''
    )

    ruff = _find_tool("ruff")
    if ruff is not None:
        res = subprocess.run(
            [ruff, "check", "--select", "E,F,I,UP,W", str(sample)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"ruff failed:\n{res.stdout}\n{res.stderr}"

    basedpyright = _find_tool("basedpyright")
    if basedpyright is not None:
        res = subprocess.run(
            [basedpyright, "--level", "error", str(sample)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, (
            f"basedpyright failed:\n{res.stdout}\n{res.stderr}"
        )
        assert "0 errors" in res.stdout

    mypy = _find_tool("mypy")
    if mypy is not None:
        res = subprocess.run(
            [mypy, str(sample)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"mypy failed:\n{res.stdout}\n{res.stderr}"

    # Verify real mistakes in the kernel body ARE still caught by type checkers!
    buggy = tmp_path / "buggy_kernel.py"
    buggy.write_text(
        sample.read_text()
        + """

@kernel
def has_real_bug(x: Annotated[Arr, Fin[n], Real]) -> None:
    _ = x.nonexistent_method_name()
"""
    )
    if basedpyright is not None:
        res_bug = subprocess.run(
            [basedpyright, str(buggy)],
            capture_output=True,
            text=True,
        )
        assert res_bug.returncode != 0
        assert "nonexistent_method_name" in res_bug.stdout
    if mypy is not None:
        res_bug_mypy = subprocess.run(
            [mypy, str(buggy)],
            capture_output=True,
            text=True,
        )
        assert res_bug_mypy.returncode != 0
        assert "nonexistent_method_name" in res_bug_mypy.stdout


# }}}
