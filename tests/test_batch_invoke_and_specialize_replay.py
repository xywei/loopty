# ruff: noqa: F821
"""Regressions for batched indirect ValueArg calls and chained specialize replay."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
)
from loopty.backends.executor import LoopyExecutor

nb, nt, ns, nm, nrhs = dims("nb nt ns nm nrhs")
T = DType("T", default=Real, kind="inexact")


@kernel
def scatter(
    src: Arr[Fin[ns], Fin[nm], Real],
    sidx: Arr[Fin[nb], Fin[ns]],
    tidx: Arr[Fin[nb], Distinct[Fin[nt]]],
    out: Arr[Fin[nt], Fin[nm], Real],
):
    for b in tidx.dom:
        for m in src.dom[1]:
            out[tidx[b], m] = src[sidx[b], m]


@kernel
def copy_k(x: Arr[Fin[nb], Fin[nm], T], out: Arr[Fin[nb], Fin[nm], T]):
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = x[b, m]


@kernel
def other_k(x: Arr[Fin[nb], Fin[nm], T], out: Arr[Fin[nb], Fin[nm], T]):
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = x[b, m]


@kernel
def two_stmt_k(
    x: Arr[Fin[nb], Fin[nm], T],
    y: Arr[Fin[nb], Fin[nm], T],
    out: Arr[Fin[nb], Fin[nm], T],
):
    for b in out.dom:
        for m in out.dom[b]:
            y[b, m] = x[b, m]
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = y[b, m]


@kernel
def const_copy_k(
    x: Arr[Fin[nb], Fin[nm], T],
    out: Arr[Fin[nb], Fin[nm], T],
    factor: Const[int] = 2,
):
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = factor * x[b, m]


# ---------------------------------------------------------------------------
# Bug 1: Compiled._invoke / ArgumentPlan drops resolved batch ValueArg when
# all batched arrays are indirectly indexed (shape=None in loopy).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["leading", "trailing"])
def test_batched_indirect_arrays_compiled_call_launch_prepare_and_executor(
    layout: str,
) -> None:
    sched = Schedule(scatter, target="c").batch(
        nrhs, axis_name="k", layout=layout, shared_arrays=("sidx", "tidx")
    )
    compiled = sched.compiled()
    assert {"src", "out"} <= compiled._plan.shapeless
    assert "nrhs" in compiled._lowering.value_args

    sidx = np.array([2, 0, 3, 1], dtype=np.int32)
    tidx = np.array([1, 3, 0, 2], dtype=np.int32)
    src_lead = np.arange(3 * 4 * 8, dtype=np.float64).reshape(3, 4, 8)
    expected_lead = np.zeros_like(src_lead)
    for b in range(4):
        expected_lead[:, tidx[b], :] = src_lead[:, sidx[b], :]

    if layout == "trailing":
        src = np.ascontiguousarray(np.moveaxis(src_lead, 0, -1))
        expected = np.ascontiguousarray(np.moveaxis(expected_lead, 0, -1))
    else:
        src = src_lead
        expected = expected_lead

    # 1. Compiled.__call__
    out_call = np.zeros_like(expected)
    res = compiled(src=src, sidx=sidx, tidx=tidx, out=out_call)
    np.testing.assert_allclose(res["out"], expected)

    # 2. Schedule.launch (calls Compiled._invoke with _extra_sizes=None)
    out_launch = np.zeros_like(expected)
    sched.launch(None, src=src, sidx=sidx, tidx=tidx, out=out_launch)
    np.testing.assert_allclose(out_launch, expected)

    # 3. Compiled.prepare + repeated invocation
    out_prep = np.zeros_like(expected)
    prepared = compiled.prepare(src=src, sidx=sidx, tidx=tidx, out=out_prep)
    np.testing.assert_allclose(out_prep, expected)
    out_prep.fill(0.0)
    prepared()
    np.testing.assert_allclose(out_prep, expected)

    # 4. LoopyExecutor.run
    out_exec = np.zeros_like(expected)
    res_exec = LoopyExecutor().run(
        sched, src=src, sidx=sidx, tidx=tidx, out=out_exec
    )
    np.testing.assert_allclose(res_exec["out"], expected)

    # 5. Soundness / contract checks remain active (OOB sidx & duplicate tidx)
    bad_sidx = np.array([0, 1, 4, 2], dtype=np.int32)
    with pytest.raises(ValueError):
        compiled(src=src, sidx=bad_sidx, tidx=tidx, out=np.zeros_like(expected))
    dup_tidx = np.array([0, 0, 1, 2], dtype=np.int32)
    with pytest.raises(ValueError):
        compiled(src=src, sidx=sidx, tidx=dup_tidx, out=np.zeros_like(expected))


def test_compiled_invoke_populates_value_args_even_without_extra_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Compiled._invoke directly when _extra_sizes is None and _call omits
    resolved ValueArgs (e.g. a kernel variant or indirect-array lowering)."""
    sched = Schedule(scatter, target="c").batch(
        nrhs, axis_name="k", axis=0, shared_arrays=("sidx", "tidx")
    )
    compiled = sched.compiled()

    orig_call = compiled._call
    captured: list[dict] = []

    def stripped_call(supplied, sized, queue, launch_wait):
        call, flags = orig_call(supplied, sized, queue, launch_wait)
        call.pop("nrhs", None)
        return call, flags

    monkeypatch.setattr(compiled, "_call", stripped_call)

    orig_exec = compiled._executor

    def spying_executor(**kwargs):
        captured.append(dict(kwargs))
        return orig_exec(**kwargs)

    monkeypatch.setattr(compiled, "_executor", spying_executor)

    sidx = np.arange(4, dtype=np.int32)
    tidx = np.arange(4, dtype=np.int32)
    src = np.arange(2 * 4 * 8, dtype=np.float64).reshape(2, 4, 8)
    out = np.zeros_like(src)

    res = compiled._invoke(
        None,
        None,
        {"src": src, "sidx": sidx, "tidx": tidx, "out": out},
        _extra_sizes=None,
    )
    assert captured and captured[0]["nrhs"] == 2
    assert np.allclose(res["out"], src)


def test_batched_indirect_arrays_opencl_launch() -> None:
    cl = pytest.importorskip("pyopencl")
    cla = pytest.importorskip("pyopencl.array")
    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"No OpenCL context available: {exc}")
    q = cl.CommandQueue(ctx)

    sched = Schedule(scatter, target="opencl").batch(
        nrhs, axis_name="k", axis=0, shared_arrays=("sidx", "tidx")
    )
    idx_host = np.array([2, 0, 3, 1], dtype=np.int32)
    tidx_host = np.array([1, 3, 0, 2], dtype=np.int32)
    src_host = np.arange(2 * 4 * 8, dtype=np.float64).reshape(2, 4, 8)
    expected = np.zeros_like(src_host)
    for b in range(4):
        expected[:, tidx_host[b], :] = src_host[:, idx_host[b], :]

    d_sidx = cla.to_device(q, idx_host)
    d_tidx = cla.to_device(q, tidx_host)
    d_src = cla.to_device(q, src_host)
    d_out = cla.zeros(q, src_host.shape, np.float64)

    sched.launch(q, src=d_src, sidx=d_sidx, tidx=d_tidx, out=d_out).wait()
    np.testing.assert_allclose(d_out.get(), expected)


# ---------------------------------------------------------------------------
# Bug 2: Schedule._own / specialize() replay after chained term rewrites
# (.scale_output().batch() + loop/region tagging + .specialize(...)).
# ---------------------------------------------------------------------------


def test_scale_output_batch_parallel_and_specialize_cpu() -> None:
    sched = (
        Schedule(copy_k, target="c")
        .scale_output("s", axis=0)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s",))
    )
    sched = sched.parallel(sched.loop("b"))

    for dtype in (np.float64, np.float32):
        spec = sched.specialize(T=dtype)
        x = np.arange(2 * 4 * 6, dtype=dtype).reshape(2, 4, 6)
        scale = np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)
        out = np.zeros_like(x)
        spec.compiled()(x=x, s=scale, out=out)
        np.testing.assert_allclose(out, x * scale[None, :, None])

    # Positional DType specialization (`sched[np.float64]`) works identically.
    spec_pos = sched[np.float64]
    x64 = np.arange(2 * 4 * 6, dtype=np.float64).reshape(2, 4, 6)
    s64 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    out64 = np.zeros_like(x64)
    spec_pos.compiled()(x=x64, s=s64, out=out64)
    np.testing.assert_allclose(out64, x64 * s64[None, :, None])


def test_scale_output_batch_split_and_batch_axis_specialize() -> None:
    sched = (
        Schedule(copy_k, target="c")
        .scale_output("s", axis=0)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s",))
    )
    b_handle = sched.loop("b")
    sched_b = sched.split(b_handle, 2).parallel(b_handle.outer)
    spec_b = sched_b.specialize(T=np.float64)

    sched_k = sched.split(sched.loop("k"), 2)
    sched_k = sched_k.parallel(sched_k.loop("k_outer"))
    spec_k = sched_k.specialize(T=np.float64)

    x = np.arange(4 * 4 * 6, dtype=np.float64).reshape(4, 4, 6)
    scale = np.array([1.5, -2.0, 0.5, 3.0], dtype=np.float64)
    expected = x * scale[None, :, None]
    for spec in (spec_b, spec_k):
        out = np.zeros_like(x)
        spec.compiled()(x=x, s=scale, out=out)
        np.testing.assert_allclose(out, expected)


def test_scale_output_batch_on_groups_specialize_gpu_codegen() -> None:
    sched = (
        Schedule(copy_k, target="cuda")
        .scale_output("s", axis=0)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s",))
    )
    sched = sched.on_groups(sched.loop("b"), axis=0).on_items(sched.loop("m"), axis=0)
    spec = sched.specialize(T=np.float64)
    code = emit_code(spec)
    assert "blockIdx.x" in code
    assert "threadIdx.x" in code
    assert "double" in code


def test_scale_output_batch_on_groups_specialize_opencl() -> None:
    pytest.importorskip("pyopencl")
    sched = (
        Schedule(copy_k, target="opencl")
        .scale_output("s", axis=0)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s",))
    )
    sched = sched.on_groups(sched.loop("b"), axis=0)
    spec = sched.specialize(T=np.float64)
    code = emit_code(spec)
    assert "get_group_id(0)" in code
    assert "double" in code


def test_chained_rewrites_specialize_preserves_soundness_and_rejects_foreign() -> None:
    sched = (
        Schedule(copy_k, target="c", strict_soundness=True)
        .assume(copy_k.nb > 0)
        .scale_output("s1", axis=0)
        .scale_output("s2", axis=1)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s1", "s2"))
    )
    sched = sched.parallel(sched.loop("b"))
    spec = sched.specialize(T=np.float64)

    assert spec._strict_soundness is True
    assert spec._assumptions

    x = np.arange(2 * 4 * 6, dtype=np.float64).reshape(2, 4, 6)
    s1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    s2 = np.arange(1.0, 7.0, dtype=np.float64)
    out = np.zeros_like(x)
    spec.compiled()(x=x, s1=s1, s2=s2, out=out)
    np.testing.assert_allclose(out, x * s1[None, :, None] * s2[None, None, :])

    # Foreign kernel handle (same loop name, same rewrites) must still be refused.
    foreign = (
        Schedule(other_k, target="c")
        .scale_output("s1", axis=0)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s1",))
    )
    with pytest.raises(ValueError, match="names something of"):
        spec.parallel(foreign.loop("b"))


def test_multi_statement_and_const_specialize_after_scale_output_batch() -> None:
    x = np.arange(2 * 4 * 6, dtype=np.float64).reshape(2, 4, 6)
    scale = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    ms = (
        Schedule(two_stmt_k, target="c")
        .scale_output("s", axis=0, output="out")
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s",))
    )
    ms_spec = ms.parallel(ms.loops.k).specialize(T=np.float64)
    y_buf = np.zeros_like(x)
    out_ms = np.zeros_like(x)
    ms_spec.compiled()(x=x, y=y_buf, s=scale, out=out_ms)
    np.testing.assert_allclose(out_ms, x * scale[None, :, None])

    ck = (
        Schedule(const_copy_k, target="c")
        .scale_output("s", axis=0)
        .batch(nrhs, axis_name="k", axis=0, shared_arrays=("s",))
    )
    ck_spec = ck.parallel(ck.loop("b")).specialize(T=np.float64, factor=3)
    out_ck = np.zeros_like(x)
    ck_spec.compiled()(x=x, s=scale, out=out_ck)
    np.testing.assert_allclose(out_ck, 3.0 * x * scale[None, :, None])
