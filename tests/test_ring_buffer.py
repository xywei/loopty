# ruff: noqa: F821
"""Tests for ISL-verified Schedule.ring_buffer(...) across C, OpenCL, and Wasm."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Schedule,
    decided_facts,
    dims,
    emit_code,
    emit_wasm_c,
    kernel,
)
from loopty.ir.interpret import interpret
from loopty.schedule import IllegalCast

n, p, m = dims("n p m")


def _assert_zero_refuted(sched: Schedule) -> None:
    facts = sched.facts()
    refuted = [f for f in facts if f.status == Status.REFUTED]
    assert not refuted, refuted
    isl_facts = decided_facts(sched.term)
    refuted_isl = [f for f in isl_facts if f.status == Status.REFUTED]
    assert not refuted_isl, refuted_isl


# ---------------------------------------------------------------------------
# Test @kernels
# ---------------------------------------------------------------------------


@kernel
def power_rec(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = 1.0
            else:
                u[i, k] = x[i] * u[i, k - 1]
        if c.dom.size > 0:
            out[i] = u[i, p - 1] + c[0] * 0.0


@kernel
def cheb_rec(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = 1.0
            elif k == 1:
                u[i, k] = x[i]
            else:
                u[i, k] = 2.0 * x[i] * u[i, k - 1] - u[i, k - 2]
        if c.dom.size > 0:
            out[i] = u[i, p - 1] + c[0] * 0.0


@kernel
def cheb_rec_two_tails(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = 1.0
            elif k == 1:
                u[i, k] = x[i]
            else:
                u[i, k] = 2.0 * x[i] * u[i, k - 1] - u[i, k - 2]
        if c.dom.size >= 2:
            out[i] = u[i, p - 1] - x[i] * u[i, p - 2] + c[0] * 0.0


@kernel
def plane_3d_rec(
    a: Arr[Fin[p], Fin[m], Fin[m], np.float64],
    out: Arr[Fin[m], Fin[m], np.float64],
):
    u: Arr[Fin[p], Fin[m], Fin[m], np.float64]
    for k in a.dom:
        for r in a.dom[k]:
            for s in a.dom[k, r]:
                if k == 0:
                    u[k, r, s] = a[0, r, s]
                elif k == 1:
                    u[k, r, s] = a[1, r, s] + 0.5 * u[k - 1, r, s]
                else:
                    u[k, r, s] = (
                        a[k, r, s] + 0.5 * u[k - 1, r, s] - 0.25 * u[k - 2, r, s]
                    )
    for r, s in out.dom:
        if a.dom.size > 0:
            out[r, s] = u[p - 1, r, s]


@kernel
def backward_clenshaw_rec(
    c: Arr[Fin[p], np.float64],
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    b: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for t in c.dom:
            if t == 0:
                b[i, p - 1 - t] = c[p - 1]
            elif t == 1:
                b[i, p - 1 - t] = c[p - 2] + 2.0 * x[i] * b[i, p - t]
            else:
                b[i, p - 1 - t] = (
                    c[p - 1 - t] + 2.0 * x[i] * b[i, p - t] - b[i, p + 1 - t]
                )
        if c.dom.size >= 2:
            out[i] = b[i, 0] - x[i] * b[i, 1]


@kernel
def order4_rec(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k < 4:
                u[i, k] = x[i] + c[k]
            else:
                u[i, k] = (
                    0.4 * u[i, k - 1]
                    + 0.3 * u[i, k - 2]
                    + 0.2 * u[i, k - 3]
                    + 0.1 * u[i, k - 4]
                )
        if c.dom.size > 0:
            out[i] = u[i, p - 1]


@kernel
def bad_unbounded_lookback(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = x[i]
            else:
                u[i, k] = u[i, k - 1] + u[i, 0]
        if c.dom.size > 0:
            out[i] = u[i, p - 1] + c[0] * 0.0


@kernel
def bad_future_lookback(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k + 1 < p:
                u[i, k] = x[i] + u[i, k + 1]
            else:
                u[i, k] = x[i]
        if c.dom.size > 0:
            out[i] = u[i, p - 1] + c[0] * 0.0


@kernel
def bad_post_evicted(
    x: Arr[Fin[n], np.float64],
    c: Arr[Fin[p], np.float64],
    out: Arr[Fin[n], np.float64],
):
    u: Arr[Fin[n], Fin[p], np.float64]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = x[i]
            else:
                u[i, k] = x[i] * u[i, k - 1]
        if c.dom.size > 0:
            out[i] = u[i, 0] + c[0] * 0.0


# ---------------------------------------------------------------------------
# 1. Lazy import boundary
# ---------------------------------------------------------------------------


def test_ring_buffer_preserves_lazy_import_boundary() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe = f"""import sys
sys.path.insert(0, {src_dir!r})
import loopty.schedule.ring_buffer
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky', 'sympy')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 2. Auto window inference, registers vs modulo, C / OpenCL / Wasm parity
# ---------------------------------------------------------------------------


def test_ring_buffer_1term_auto_window_registers_and_modulo() -> None:
    x = np.linspace(-0.85, 0.85, 11)
    c = np.zeros(7)
    ref = x**6

    for mode in ("registers", "modulo"):
        sched = Schedule(power_rec, target="c").ring_buffer("u", "k", mode=mode)
        _assert_zero_refuted(sched)
        meta = sched.ring_buffers["u"]
        assert meta.window == 2
        assert meta.max_distance == 1
        assert meta.min_distance == 0
        assert meta.mode == mode
        assert meta.fact.kind == "ring-buffer"
        assert meta.fact.status == Status.DECIDED

        out = np.zeros_like(x)
        sched.compiled()(x=x, c=c, out=out)
        np.testing.assert_allclose(out, ref, atol=1e-14)


def test_ring_buffer_2term_registers_zero_array_indexing_and_multi_target() -> None:
    x = np.linspace(-0.9, 0.9, 13)
    c = np.zeros(8)
    ref = np.cos(7 * np.arccos(x))

    s_reg = Schedule(cheb_rec, target="c").ring_buffer("u", "k", mode="registers")
    _assert_zero_refuted(s_reg)
    meta = s_reg.ring_buffers["u"]
    assert meta.window == 3
    assert meta.max_distance == 2
    assert meta.register_names == ("u_r0", "u_r1", "u_r2")

    # C codegen must eliminate heap parameter `u` and use shift registers u_r0/u_r1/u_r2
    c_src = emit_code(s_reg)
    assert "u_r0" in c_src and "u_r1" in c_src and "u_r2" in c_src
    assert "loopty_mod_int64" not in c_src
    sig_line = next(ln for ln in c_src.splitlines() if ln.startswith("void "))
    assert "double *__restrict__ u)" not in sig_line

    out = np.zeros_like(x)
    s_reg.compiled()(x=x, c=c, out=out)
    np.testing.assert_allclose(out, ref, atol=1e-14)

    # OpenCL and Wasm C lowering both succeed cleanly
    s_cl = Schedule(cheb_rec, target="opencl").ring_buffer("u", "k", mode="registers")
    cl_src = emit_code(s_cl)
    assert "u_r0" in cl_src and "u_r2" in cl_src

    wasm_c = emit_wasm_c(s_reg)
    assert "u_r0" in wasm_c and "u_r2" in wasm_c


def test_ring_buffer_two_post_loop_tails_and_backward_clenshaw_loop() -> None:
    rng = np.random.default_rng(11)
    x = rng.uniform(-0.8, 0.8, size=10)
    c = rng.standard_normal(9)

    # Two post-loop reads: u[i, p - 1] (age 0) and u[i, p - 2] (age 1)
    ref_t = np.cos(8 * np.arccos(x)) - x * np.cos(7 * np.arccos(x))
    for mode in ("registers", "modulo"):
        s = Schedule(cheb_rec_two_tails, target="c").ring_buffer("u", "k", mode=mode)
        _assert_zero_refuted(s)
        out = np.zeros_like(x)
        s.compiled()(x=x, c=c, out=out)
        np.testing.assert_allclose(out, ref_t, atol=1e-14)

    # Backward Clenshaw indexing: b[i, p - 1 - t] with post-loop b[i, 0], b[i, 1]
    ref_cl = sum(c[k] * np.cos(k * np.arccos(x)) for k in range(len(c)))
    for mode in ("registers", "modulo"):
        s = Schedule(backward_clenshaw_rec, target="c").ring_buffer("b", "t", mode=mode)
        _assert_zero_refuted(s)
        assert s.ring_buffers["b"].window == 3
        out = np.zeros_like(x)
        s.compiled()(c=c, x=x, out=out)
        np.testing.assert_allclose(out, ref_cl, atol=1e-13)


def test_ring_buffer_3d_plane_compaction_op3_to_op2() -> None:
    """Compacts O(p * m^2) scratch u[p, m, m] -> O(3 * m^2) u_ring[3, m, m]."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((10, 4, 4))
    out_ref = np.zeros((4, 4))
    Schedule(plane_3d_rec, target="c").compiled()(a=a, out=out_ref)

    s_mod = Schedule(plane_3d_rec, target="c").ring_buffer("u", "k", mode="modulo")
    _assert_zero_refuted(s_mod)
    meta = s_mod.ring_buffers["u"]
    assert meta.window == 3
    temps = dict(s_mod.term.temporaries)
    ring_arr = temps[meta.ring_buffer_name]
    assert ring_arr.axes[0] == 3
    assert len(ring_arr.axes) == 3  # compacted from (p, m, m) to (3, m, m)

    out_mod = np.zeros((4, 4))
    s_mod.compiled()(a=a, out=out_mod)
    np.testing.assert_allclose(out_mod, out_ref, atol=1e-14)

    # Also verify Wasm & OpenCL emission work on modulo ring buffer
    # The numerators count from 0, so no call that handles a negative one is needed.
    c_wasm = emit_wasm_c(s_mod)
    assert meta.ring_buffer_name in c_wasm
    assert "loopty_mod_int64" not in c_wasm
    s_cl = Schedule(plane_3d_rec, target="opencl").ring_buffer("u", "k", mode="modulo")
    assert meta.ring_buffer_name in emit_code(s_cl)


def test_ring_buffer_window5_modulo_allowed_registers_refused() -> None:
    rng = np.random.default_rng(5)
    x = rng.uniform(-0.5, 0.5, size=6)
    c = rng.standard_normal(10)
    out_ref = np.zeros_like(x)
    Schedule(order4_rec, target="c").compiled()(x=x, c=c, out=out_ref)

    # Order-4 recurrence requires window=5 (> 4), so mode="registers" refuses
    with pytest.raises(IllegalCast, match="window <= 4"):
        Schedule(order4_rec, target="c").ring_buffer("u", "k", mode="registers")

    # mode="modulo" succeeds with auto-inferred window=5
    s_mod = Schedule(order4_rec, target="c").ring_buffer("u", "k", mode="modulo")
    _assert_zero_refuted(s_mod)
    assert s_mod.ring_buffers["u"].window == 5
    out_mod = np.zeros_like(x)
    s_mod.compiled()(x=x, c=c, out=out_mod)
    np.testing.assert_allclose(out_mod, out_ref, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. ISL Safety Refusals (clobber, unbounded, negative lookback, output param)
# ---------------------------------------------------------------------------


def test_ring_buffer_refuses_too_small_window() -> None:
    said = r"reads u\[i, k - 2\], which was stored 2 steps back"
    with pytest.raises(IllegalCast, match=said):
        Schedule(cheb_rec, target="c").ring_buffer("u", "k", window=2)


def test_ring_buffer_refuses_unbounded_lookback() -> None:
    with pytest.raises(IllegalCast, match="non-bounded lookback"):
        Schedule(bad_unbounded_lookback, target="c").ring_buffer("u", "k")


def test_ring_buffer_refuses_negative_future_lookback() -> None:
    with pytest.raises(IllegalCast, match="negative lookback"):
        Schedule(bad_future_lookback, target="c").ring_buffer("u", "k")


def test_ring_buffer_refuses_evicted_post_loop_read() -> None:
    with pytest.raises(IllegalCast, match="non-bounded lookback"):
        Schedule(bad_post_evicted, target="c").ring_buffer("u", "k")


def test_ring_buffer_refuses_caller_output_parameter() -> None:
    with pytest.raises(IllegalCast, match="nothing in loop 'k' stores into it"):
        Schedule(cheb_rec, target="c").ring_buffer("out", "k")


def test_ring_buffer_refuses_symbolic_slice_in_registers_mode() -> None:
    with pytest.raises(IllegalCast, match="mode='modulo'"):
        Schedule(plane_3d_rec, target="c").ring_buffer("u", "k", mode="registers")


# ---------------------------------------------------------------------------
# Loops around the axis loop that the buffer keeps no axis for (#762)
# ---------------------------------------------------------------------------


@kernel
def line_for_all(c: Arr[Fin[m], np.float64], y: Arr[Fin[n], np.float64]):
    u: Arr[Fin[m], np.float64]
    for i in Fin[n]:
        for j in Fin[m]:
            if j == 0:
                u[j] = 1.0
            else:
                u[j] = u[j - 1] + c[j]
        if m > 0:
            y[i] = u[m - 1]


@kernel
def line_per_outer(c: Arr[Fin[m], np.float64], y: Arr[Fin[n], Fin[p], np.float64]):
    u: Arr[Fin[n], Fin[m], np.float64]
    for h in Fin[n]:
        for i in Fin[p]:
            for j in Fin[m]:
                if j == 0:
                    u[h, j] = 1.0 + i
                else:
                    u[h, j] = u[h, j - 1] + c[j]
            if m > 0:
                y[h, i] = u[h, m - 1]


@kernel
def line_per_inner(c: Arr[Fin[m], np.float64], y: Arr[Fin[n], Fin[p], np.float64]):
    u: Arr[Fin[p], Fin[m], np.float64]
    for h in Fin[n]:
        for i in Fin[p]:
            for j in Fin[m]:
                if j == 0:
                    u[i, j] = 1.0 + h
                elif j == 1:
                    u[i, j] = c[j]
                else:
                    u[i, j] = u[i, j - 1] + u[i, j - 2]
            if m > 0:
                y[h, i] = u[i, m - 1]


@kernel
def base_inside(c: Arr[Fin[m], np.float64], y: Arr[Fin[n], np.float64]):
    u: Arr[Fin[m + 1], np.float64]
    for i in Fin[n]:
        u[0] = 1.0
        for j in Fin[m]:
            u[j + 1] = u[j] + c[j]
            y[i] += u[j + 1]


@kernel
def base_outside(c: Arr[Fin[m], np.float64], y: Arr[Fin[n], np.float64]):
    u: Arr[Fin[m + 1], np.float64]
    u[0] = 1.0
    for i in Fin[n]:
        for j in Fin[m]:
            u[j + 1] = u[j] + c[j]
            y[i] += u[j + 1]


@pytest.mark.parametrize("mode", ["registers", "modulo"])
@pytest.mark.parametrize(
    "fn", [line_for_all, line_per_outer, line_per_inner, base_inside]
)
def test_the_window_moves_on_in_every_loop_around_the_axis(fn, mode: str) -> None:
    sched = Schedule(fn, target="c").ring_buffer("u", "j", mode=mode)
    _assert_zero_refuted(sched)
    run = sched.compiled()
    for size in ((1, 1, 1), (2, 1, 1), (2, 3, 2), (3, 2, 5)):
        rows, columns, length = size
        shape = (rows, columns) if fn in (line_per_outer, line_per_inner) else rows
        c = np.random.default_rng(762).integers(-4, 5, length).astype(float)
        want, read, ran = (np.zeros(shape) for _ in range(3))
        interpret(fn.trace(), {"c": c, "y": want})
        interpret(sched.term, {"c": c, "y": read})
        run(c=c, y=ran)
        np.testing.assert_array_equal(read, want, err_msg=f"interpreted at {size}")
        np.testing.assert_array_equal(ran, want, err_msg=f"compiled at {size}")


@pytest.mark.parametrize("mode", ["registers", "modulo"])
def test_a_base_case_stored_once_for_a_repeated_axis_loop_is_refused(mode: str) -> None:
    with pytest.raises(IllegalCast, match="writes 'u' once, outside loop 'i'"):
        Schedule(base_outside, target="c").ring_buffer("u", "j", mode=mode)
