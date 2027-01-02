# SPDX-License-Identifier: MIT
"""Regression tests for Bug 7 (leading-batch ScopedTemp) and Bug 8 (OMP alloc hoist).

Covers:
1. Bug 7 (``schedule/batch_lift.py``): ``layout="leading"`` keeps ``ScopedTemp``
   shapes unlifted (private per batch lane, ``scope=(axis_name, *st.scope)``)
   across both LIR ``emit_c()`` and Loopy ``emit_code()``, eliminating
   ``O(n_m^2)`` scratch bloat and ISL compilation cliffs while keeping
   ``layout="trailing"`` 100% sound.
2. Bug 8 (``ir/lir/emit_c.py``): hoists loop-invariant heap ``LIRAlloc`` buffers
   from ``#pragma omp parallel for`` into a split ``#pragma omp parallel`` block
   (1 ``malloc``/``free`` per OpenMP thread instead of per iteration), preserving
   per-iteration ``init`` loops, static ``<= 32 KiB`` stack buffers, schedule
   policies, loop-variant/body-local allocs, ``LIRBreak``/``LIRContinue`` LIFO
   cleanup, scalar reductions, and non-parallel loops.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Real,
    Schedule,
    StageBundle,
    dims,
    kernel,
    local_scratch,
    reduce_sum,
    scratch,
)
from loopty.backends.c_cache import clear_c_cache_memory
from loopty.backends.executor import emit_code
from loopty.backends.lir_target import lower_loopy_to_lir
from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRBreak,
    LIRConst,
    LIRContinue,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.ir.lir_schedule import LIRSchedule


def _run_subprocess(script: str, env_overrides: dict[str, str] | None = None) -> str:
    import tempfile

    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parents[1])
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src_root, repo_root, prev_pp) if p
    )
    if env_overrides:
        env.update(env_overrides)
    # Write to a real .py file rather than passing `-c`: on Python 3.12,
    # inspect.getsource() cannot read source for @kernel definitions in `<string>`.
    with tempfile.TemporaryDirectory(prefix="loopty_subproc_") as tmp_dir:
        script_path = Path(tmp_dir) / "run_kernel.py"
        script_path.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return proc.stdout


def _strict_c99_compile(c_src: str, tmp_path: Path, stem: str, *, openmp: bool) -> None:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return
    c_file = tmp_path / f"{stem}.c"
    obj_file = tmp_path / f"{stem}.o"
    c_file.write_text(c_src, encoding="utf-8")
    cmd = [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
    if openmp:
        cmd.append("-fopenmp")
    cmd.extend(["-c", str(c_file), "-o", str(obj_file)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if openmp and res.returncode != 0 and "fopenmp" in res.stderr:
        return
    assert res.returncode == 0, (
        f"Strict C99 compile (openmp={openmp}) failed:\n{res.stderr}\n{c_src}"
    )


# ---------------------------------------------------------------------------
# 1. Exact 12-line tiny_scratch reproducer (Bug 7 + Bug 8 end-to-end)
# ---------------------------------------------------------------------------


def test_tiny_scratch_leading_batch_codegen_and_compile_speed(tmp_path: Path) -> None:
    """Reproduce #924 tiny_scratch: unlifted q scratch + OMP per-thread hoist."""
    n_m, n_b, q = dims("n_m n_b q")

    @kernel
    def tiny_scratch(
        x: Arr[Fin[n_b], Fin[q], np.float64],
        y: Arr[Fin[n_b], Fin[q], np.float64],
    ):
        for b in x.dom:
            buf = scratch((Fin[q],), dtype=np.float64)
            for i in Fin[q]:
                buf[i] = x[b, i] * 2.0
            for i in Fin[q]:
                y[b, i] = buf[i] + 1.0

    t0 = time.perf_counter()
    s = Schedule(tiny_scratch, target="c").batch(n_m, axis_name="m", layout="leading")
    s = s.parallel(s.loop("m"))
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 10.0, f"Schedule+batch took too long: {elapsed_s:.2f}s"

    # (a) Term IR keeps buf unlifted at shape (q,) with scope=('m', 'b').
    temps = dict(s.term.temporaries)
    assert len(temps["buf"].axes) == 1
    assert str(temps["buf"].axes[0]) == "q"
    assert s.term.scope_of("buf") == ("m", "b")
    assert s._batch_meta.batched_arrays == frozenset({"x", "y"})

    # (a') Loopy C allocates buf[q] (NOT n_m * q) with private(buf).
    loopy_c = emit_code(s)
    assert "double buf[q];" in loopy_c
    assert "n_m * q" not in loopy_c
    assert "q * n_m" not in loopy_c
    assert "#pragma omp parallel for private(buf)" in loopy_c

    # (a'' + b) LIR C allocates q elems (NOT n_m * q) and hoists alloc/free
    # outside `#pragma omp for` inside `#pragma omp parallel`.
    lir = lower_loopy_to_lir(s)
    assert verify_lir(lir) == []
    lir_c = emit_c(lir, openmp=True)
    assert "loopty_dim_to_size((int64_t)(n_m))" not in lir_c
    assert "loopty_dim_to_size((int64_t)(q))" in lir_c
    fn_body = lir_c[lir_c.index("void tiny_scratch_batch_m(") :]
    assert fn_body.count("loopty_heap_alloc(") == 1
    assert fn_body.count("free(buf);") == 1

    par_pos = lir_c.index("#pragma omp parallel\n")
    alloc_pos = lir_c.index("buf = (double *)loopty_heap_alloc(")
    omp_for_pos = lir_c.index("#pragma omp for schedule(static)")
    for_m_pos = lir_c.index("for (int64_t m = 0LL; m < n_m; m += 1LL)")
    free_pos = lir_c.index("free(buf);")
    assert par_pos < alloc_pos < omp_for_pos < for_m_pos < free_pos

    # Strict warning-free C99 compile both with and without -fopenmp.
    _strict_c99_compile(lir_c, tmp_path, "tiny_scratch_seq", openmp=False)
    _strict_c99_compile(lir_c, tmp_path, "tiny_scratch_omp", openmp=True)


def test_tiny_scratch_bit_exact_parity_1t_vs_4t_and_speed(tmp_path: Path) -> None:
    """Bit-exact numerical parity on OMP_NUM_THREADS=1 & 4 for n_m=40, n_b=64, q=12."""
    cache_dir = str(tmp_path / "tiny_scratch_cache")
    script = f"""
import json, os, time, numpy as np
os.environ["LOOPTY_CACHE_DIR"] = {cache_dir!r}
from loopty import Arr, Fin, Schedule, StageBundle, dims, kernel, scratch

n_m, n_b, q = dims("n_m n_b q")

@kernel
def tiny_scratch(
    x: Arr[Fin[n_b], Fin[q], np.float64],
    y: Arr[Fin[n_b], Fin[q], np.float64],
):
    for b in x.dom:
        buf = scratch((Fin[q],), dtype=np.float64)
        for i in Fin[q]:
            buf[i] = x[b, i] * 2.0
        for i in Fin[q]:
            y[b, i] = buf[i] + 1.0

s = Schedule(tiny_scratch, target="c").batch(n_m, axis_name="m", layout="leading")
s = s.parallel(s.loop("m"))

rng = np.random.default_rng(2026)
x = rng.standard_normal((40, 64, 12))
expected = x * 2.0 + 1.0

# 1. Loopy compiled()
y_lp = np.full_like(x, np.nan)
s.compiled()(x=x, y=y_lp)
assert np.array_equal(y_lp, expected), "Loopy mismatch"

# 2. LIR StageBundle
bundle = StageBundle(
    {{"tiny": s}}, name="tiny_scratch_b", openmp=True, native=False
).compile()
y_lir = np.full_like(x, np.nan)
bundle["tiny"](x=x, y=y_lir)
assert np.array_equal(y_lir, expected), "LIR mismatch"

# 3. Zero-trip safety
x0 = np.empty((0, 64, 12), dtype=np.float64)
y0 = np.empty((0, 64, 12), dtype=np.float64)
bundle["tiny"](x=x0, y=y0)

# 4. Warm timing across 50 calls.
t0 = time.perf_counter()
for _ in range(50):
    bundle["tiny"](x=x, y=y_lir)
elapsed_ms = (time.perf_counter() - t0) * 1000.0
assert np.array_equal(y_lir, expected)
print(json.dumps({{"ok": True, "elapsed_ms": elapsed_ms, "sum": float(y_lir.sum())}}))
"""
    out_1t = json.loads(
        _run_subprocess(
            script, {"OMP_NUM_THREADS": "1", "OMP_WAIT_POLICY": "PASSIVE"}
        ).strip().splitlines()[-1]
    )
    out_4t = json.loads(
        _run_subprocess(
            script, {"OMP_NUM_THREADS": "4", "OMP_WAIT_POLICY": "PASSIVE"}
        ).strip().splitlines()[-1]
    )
    assert out_1t["ok"] and out_4t["ok"]
    assert out_1t["sum"] == out_4t["sum"]
    assert out_1t["elapsed_ms"] < 5000.0
    assert out_4t["elapsed_ms"] < 5000.0


# ---------------------------------------------------------------------------
# 2. Bug 7 edge cases: trailing layout, top-level scratch, nested leading batch
# ---------------------------------------------------------------------------


def test_trailing_layout_keeps_scoped_temp_lifted_and_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In layout='trailing', scratch spans batch loops so it MUST stay lifted."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "trailing_cache"))
    clear_c_cache_memory()

    n_m, n_b, q = dims("n_m n_b q")

    @kernel
    def tiny_scratch(
        x: Arr[Fin[n_b], Fin[q], np.float64],
        y: Arr[Fin[n_b], Fin[q], np.float64],
    ):
        for b in x.dom:
            buf = scratch((Fin[q],), dtype=np.float64)
            for i in Fin[q]:
                buf[i] = x[b, i] * 2.0
            for i in Fin[q]:
                y[b, i] = buf[i] + 1.0

    s = Schedule(tiny_scratch, target="c").batch(n_m, axis_name="m", layout="trailing")
    temps = dict(s.term.temporaries)
    assert len(temps["buf"].axes) == 2
    assert tuple(str(ax) for ax in temps["buf"].axes) == ("q", "n_m")
    assert s.term.scope_of("buf") == ("b",)

    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 8, 12))
    y = np.full_like(x, np.nan)
    s.compiled()(x=x, y=y)
    np.testing.assert_array_equal(y, x * 2.0 + 1.0)


def test_top_level_scratch_and_nested_leading_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Top-level scratch and nested leading batches stay unlifted and race-free."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "nested_leading_cache"))
    clear_c_cache_memory()

    m1, m2, q = dims("m1 m2 q")

    @kernel
    def top_scratch(
        x: Arr[Fin[q], np.float64],
        y: Arr[Fin[q], np.float64],
    ):
        tmp = scratch((Fin[q],), dtype=np.float64)
        for i in Fin[q]:
            tmp[i] = x[i] * 3.0 - 0.5
        for i in Fin[q]:
            y[i] = tmp[q - 1 - i]

    s1 = Schedule(top_scratch, target="c").batch(m1, axis_name="a", layout="leading")
    assert s1.term.scope_of("tmp") == ("a",)
    assert len(dict(s1.term.temporaries)["tmp"].axes) == 1

    s2 = s1.batch(m2, axis_name="c", layout="leading").parallel(s1.loop("a"))
    assert s2.term.scope_of("tmp") == ("c", "a")
    assert len(dict(s2.term.temporaries)["tmp"].axes) == 1

    # Parallelizing outer batch axis 'c' should hoist tmp into #pragma omp parallel.
    s2_outer = (
        Schedule(top_scratch, target="c")
        .batch(m1, axis_name="a", layout="leading")
        .batch(m2, axis_name="c", layout="leading")
    )
    s2_outer = s2_outer.parallel(s2_outer.loop("c"))
    lir_c = emit_c(lower_loopy_to_lir(s2_outer), openmp=True)
    assert "loopty_dim_to_size((int64_t)(q))" in lir_c
    assert "loopty_dim_to_size((int64_t)(m1))" not in lir_c
    assert "loopty_dim_to_size((int64_t)(m2))" not in lir_c
    assert lir_c.index("#pragma omp parallel\n") < lir_c.index(
        "tmp = (double *)loopty_heap_alloc("
    ) < lir_c.index("#pragma omp for schedule(static)") < lir_c.index("free(tmp);")

    rng = np.random.default_rng(11)
    x = rng.standard_normal((5, 7, 13))
    expected = (x * 3.0 - 0.5)[..., ::-1]

    y_lp = np.full_like(x, np.nan)
    s2_outer.compiled()(x=x, y=y_lp)
    np.testing.assert_allclose(y_lp, expected, rtol=1e-14, atol=1e-14)

    bundle = StageBundle(
        {"k": s2_outer}, name="nested_lead_b", openmp=True, native=False
    ).compile()
    y_lir = np.full_like(x, np.nan)
    bundle["k"](x=x, y=y_lir)
    np.testing.assert_allclose(y_lir, expected, rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Bug 8 edge cases: multi-scratch, schedules, init, break/continue, leaks
# ---------------------------------------------------------------------------


def test_multi_scratch_non_polyhedral_dmk_pattern_hoists_all_and_preserves_init(
    tmp_path: Path,
) -> None:
    """8 dynamic local_scratch arrays in parallel for hoist to 1 alloc per thread."""
    n_b, q = dims("n_b q")

    @kernel(non_polyhedral=True)
    def multi_scratch_axis(
        x: Arr[Fin[n_b], Fin[q], Real],
        out: Arr[Fin[n_b], Fin[q], Real],
    ) -> None:
        for b in Fin[n_b]:
            t0 = local_scratch((q,), Real)
            t1 = local_scratch((q,), Real)
            t2 = local_scratch((q,), Real)
            t3 = local_scratch((q,), Real)
            for i in range(q):
                t0[i] += x[b, i]
                t1[i] += 2.0 * t0[i]
            t4 = local_scratch((q,), Real)
            t5 = local_scratch((q,), Real)
            t6 = local_scratch((q,), Real)
            t7 = local_scratch((q,), Real)
            for i in range(q):
                t2[i] += t1[i] + 1.0
                t3[i] += t2[i] * 0.5
                t4[i] += t3[i] - 0.25
                t5[i] += t4[i] + x[b, i]
                t6[i] += t5[i] * 1.5
                t7[i] += t6[i] + 0.125
                out[b, i] = t7[i]

    lowered = lower_kernel_ast_to_lir(multi_scratch_axis)
    c_src = (
        LIRSchedule(lowered.kernel)
        .parallelize_disjoint("b")
        .schedule_dynamic("b", policy="guided", chunk=4)
        .emit_c(openmp=True)
    )
    assert c_src.count("#pragma omp parallel\n") == 1
    assert "#pragma omp for schedule(guided, 4)" in c_src
    par_pos = c_src.index("#pragma omp parallel\n")
    omp_for_pos = c_src.index("#pragma omp for schedule(guided, 4)")
    for_b_pos = c_src.index("for (int64_t b = 0LL; b < n_b; b += 1LL)")

    # Every t0..t7 allocated before #pragma omp for, re-initialized inside for b,
    # and freed in reverse LIFO order after for b.
    free_positions: list[int] = []
    for idx in range(8):
        alloc_pos = c_src.index(f"t{idx} = (double *)loopty_heap_alloc(")
        init_pos = c_src.index(f"__init_t{idx}")
        free_pos = c_src.index(f"free(t{idx});")
        assert par_pos < alloc_pos < omp_for_pos < for_b_pos < init_pos < free_pos
        free_positions.append(free_pos)
    assert free_positions == sorted(free_positions, reverse=True)

    _strict_c99_compile(c_src, tmp_path, "multi_scratch_seq", openmp=False)
    _strict_c99_compile(c_src, tmp_path, "multi_scratch_omp", openmp=True)

    # Bit-exact 1T vs 4T parity (if init weren't re-run per b, += would corrupt output).
    cache_dir = str(tmp_path / "multi_scratch_cache")
    script = f"""
import json, os, numpy as np
os.environ["LOOPTY_CACHE_DIR"] = {cache_dir!r}
from loopty import Arr, Fin, Real, dims, kernel, local_scratch
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.ir.lir_schedule import LIRSchedule

n_b, q = dims("n_b q")

@kernel(non_polyhedral=True)
def multi_scratch_axis(
    x: Arr[Fin[n_b], Fin[q], Real],
    out: Arr[Fin[n_b], Fin[q], Real],
) -> None:
    for b in Fin[n_b]:
        t0 = local_scratch((q,), Real)
        t1 = local_scratch((q,), Real)
        t2 = local_scratch((q,), Real)
        t3 = local_scratch((q,), Real)
        for i in range(q):
            t0[i] += x[b, i]
            t1[i] += 2.0 * t0[i]
        t4 = local_scratch((q,), Real)
        t5 = local_scratch((q,), Real)
        t6 = local_scratch((q,), Real)
        t7 = local_scratch((q,), Real)
        for i in range(q):
            t2[i] += t1[i] + 1.0
            t3[i] += t2[i] * 0.5
            t4[i] += t3[i] - 0.25
            t5[i] += t4[i] + x[b, i]
            t6[i] += t5[i] * 1.5
            t7[i] += t6[i] + 0.125
            out[b, i] = t7[i]

fn = (
    LIRSchedule(lower_kernel_ast_to_lir(multi_scratch_axis).kernel)
    .parallelize_disjoint("b")
    .schedule_dynamic("b", policy="guided", chunk=4)
    .compile(openmp=True, native=False)
)

rng = np.random.default_rng(123)
x = rng.standard_normal((128, 32))
out = np.full_like(x, np.nan)
fn(x=x, out=out)
ref = (((((2.0 * x + 1.0) * 0.5) - 0.25) + x) * 1.5) + 0.125
assert np.allclose(out, ref, rtol=1e-13, atol=1e-13)
print(json.dumps({{"ok": True, "checksum": float(out.sum())}}))
"""
    r1 = json.loads(
        _run_subprocess(script, {"OMP_NUM_THREADS": "1"}).strip().splitlines()[-1]
    )
    r4 = json.loads(
        _run_subprocess(script, {"OMP_NUM_THREADS": "4"}).strip().splitlines()[-1]
    )
    assert r1["ok"] and r4["ok"]
    assert r1["checksum"] == pytest.approx(r4["checksum"], rel=0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("policy", "chunk", "expected_clause"),
    [
        ("static", None, "schedule(static)"),
        ("dynamic", 4, "schedule(dynamic, 4)"),
        ("guided", None, "schedule(guided)"),
        ("worksteal", 2, "schedule(guided, 2)"),
    ],
)
def test_omp_schedule_policies_preserved_with_hoist(
    policy: str, chunk: int | None, expected_clause: str
) -> None:
    """All OpenMP schedule policies & chunks transfer cleanly onto #pragma omp for."""
    n = LIRVar("n", I64)
    q = LIRVar("q", I64)
    b = LIRVar("b", I64)
    i = LIRVar("i", I64)
    knl = LIRKernel(
        name=f"sched_{policy}",
        params=(
            LIRParam("x", F64, (n, q), readonly=True),
            LIRParam("y", F64, (n, q)),
            LIRParam("n", I64),
            LIRParam("q", I64),
        ),
        body=(
            LIRFor(
                "b",
                0,
                n,
                parallel=True,
                schedule_policy=policy,
                schedule_chunk=chunk,
                body=(
                    LIRAlloc("buf", F64, shape=(q,)),
                    LIRFor(
                        "i",
                        0,
                        q,
                        body=(
                            LIRStore(
                                "buf",
                                (i,),
                                LIRLoad("x", (b, i), F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "y",
                                (b, i),
                                LIRLoad("buf", (i,), F64, AddressSpace.PRIVATE),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(knl) == []
    c_src = emit_c(knl, openmp=True)
    assert "#pragma omp parallel\n" in c_src
    assert f"#pragma omp for {expected_clause}" in c_src
    assert (
        c_src.index("#pragma omp parallel\n")
        < c_src.index("buf = (double *)loopty_heap_alloc(")
        < c_src.index(f"#pragma omp for {expected_clause}")
        < c_src.index("free(buf);")
    )


def test_static_small_stays_stack_and_loop_variant_or_body_let_stays_unhoisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small static stays stack; loop-variant and body-let allocs stay inside loop."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "edge_hoist_cache"))
    clear_c_cache_memory()

    n = LIRVar("n", I64)
    q = LIRVar("q", I64)
    b = LIRVar("b", I64)
    i = LIRVar("i", I64)

    # 1. Small static (<= 32 KiB) stays stack array inside `#pragma omp parallel for`.
    knl_small = LIRKernel(
        name="small_static_omp",
        params=(
            LIRParam("x", F64, (n, LIRConst(16, I64)), readonly=True),
            LIRParam("y", F64, (n, LIRConst(16, I64))),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                "b",
                0,
                n,
                parallel=True,
                body=(
                    LIRAlloc("sbuf", F64, shape=(LIRConst(16, I64),)),
                    LIRFor(
                        "i",
                        0,
                        16,
                        body=(
                            LIRStore(
                                "sbuf",
                                (i,),
                                LIRLoad("x", (b, i), F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "y",
                                (b, i),
                                LIRLoad("sbuf", (i,), F64, AddressSpace.PRIVATE),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    c_small = emit_c(knl_small, openmp=True)
    assert "#pragma omp parallel for schedule(static)" in c_small
    assert "double sbuf[16];" in c_small
    assert "malloc(" not in c_small

    # 2. Loop-variant shape (b + 1) and body-local LIRLet shape MUST NOT be hoisted.
    knl_mixed = LIRKernel(
        name="mixed_hoist_and_variant",
        params=(
            LIRParam("x", F64, (n, q), readonly=True),
            LIRParam("out", F64, (n,)),
            LIRParam("n", I64),
            LIRParam("q", I64),
        ),
        body=(
            LIRFor(
                "b",
                0,
                n,
                parallel=True,
                body=(
                    # Hoistable: shape (q,) is loop-invariant
                    LIRAlloc("inv_buf", F64, shape=(q,)),
                    # Non-hoistable: depends on parallel loop var b
                    LIRAlloc(
                        "var_buf",
                        F64,
                        shape=(LIRBinary("+", b, LIRConst(1, I64), I64),),
                    ),
                    # Non-hoistable: depends on body-local LIRLet
                    LIRLet("local_sz", LIRBinary("+", q, LIRConst(1, I64), I64)),
                    LIRAlloc("let_buf", F64, shape=(LIRVar("local_sz", I64),)),
                    # Early continue inside parallel loop: must free var_buf & let_buf,
                    # MUST NOT free hoisted inv_buf!
                    LIRIf(
                        cond=LIRBinary("==", b, LIRConst(0, I64), BOOL),
                        then_body=(
                            LIRStore("out", (b,), LIRConst(0.0, F64)),
                            LIRContinue(),
                        ),
                    ),
                    # Inner sequential loop with LIRBreak & inner heap alloc
                    LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
                    LIRFor(
                        "i",
                        0,
                        q,
                        body=(
                            LIRAlloc("inner_buf", F64, shape=(q,)),
                            LIRStore(
                                "inner_buf",
                                (i,),
                                LIRLoad("x", (b, i), F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "inv_buf",
                                (i,),
                                LIRLoad("inner_buf", (i,), F64, AddressSpace.PRIVATE),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "var_buf",
                                (LIRConst(0, I64),),
                                LIRLoad("inv_buf", (i,), F64, AddressSpace.PRIVATE),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "let_buf",
                                (i,),
                                LIRLoad(
                                    "var_buf",
                                    (LIRConst(0, I64),),
                                    F64,
                                    AddressSpace.PRIVATE,
                                ),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "acc",
                                (),
                                LIRLoad("let_buf", (i,), F64, AddressSpace.PRIVATE),
                                AddressSpace.PRIVATE,
                                op="+",
                            ),
                            LIRIf(
                                cond=LIRBinary("==", i, LIRConst(2, I64), BOOL),
                                then_body=(LIRBreak(),),
                            ),
                        ),
                    ),
                    LIRStore("out", (b,), LIRVar("acc", F64)),
                ),
            ),
        ),
    )
    assert verify_lir(knl_mixed) == []
    c_mixed = emit_c(knl_mixed, openmp=True)
    par_pos = c_mixed.index("#pragma omp parallel\n")
    omp_for_pos = c_mixed.index("#pragma omp for schedule(static)")
    for_b_pos = c_mixed.index("for (int64_t b = 0LL; b < n; b += 1LL)")
    inv_alloc = c_mixed.index("inv_buf = (double *)loopty_heap_alloc(")
    var_alloc = c_mixed.index("var_buf = (double *)loopty_heap_alloc(")
    let_alloc = c_mixed.index("let_buf = (double *)loopty_heap_alloc(")
    assert par_pos < inv_alloc < omp_for_pos < for_b_pos < var_alloc < let_alloc
    # inv_buf freed ONLY once (outside for b), NEVER before continue!
    assert c_mixed.count("free(inv_buf);") == 1
    assert (
        "free(let_buf);\n                free(var_buf);\n                continue;"
        in c_mixed
    )
    assert "free(inner_buf);\n                    break;" in c_mixed

    _strict_c99_compile(c_mixed, tmp_path, "mixed_seq", openmp=False)
    _strict_c99_compile(c_mixed, tmp_path, "mixed_omp", openmp=True)

    fn = LIRSchedule(knl_mixed).compile(openmp=True, native=False)
    rng = np.random.default_rng(99)
    x = rng.standard_normal((16, 8))
    out = np.full(16, np.nan)
    fn(x=x, out=out)
    expected = np.sum(x[:, :3], axis=1)
    expected[0] = 0.0
    np.testing.assert_allclose(out, expected, rtol=1e-13, atol=1e-13)

    # Non-parallel LIRFor MUST remain plain `for` with zero OpenMP directives.
    c_nonpar = emit_c(knl_mixed, openmp=False)
    assert "#pragma omp" not in c_nonpar
    assert "free(inv_buf);" in c_nonpar


def test_hoisted_omp_alloc_bounded_rss_no_memory_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated calls with large hoisted dynamic scratch stay bounded in RSS."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "rss_hoist_cache"))
    clear_c_cache_memory()

    n = LIRVar("n", I64)
    q = LIRVar("q", I64)
    b = LIRVar("b", I64)
    knl = LIRKernel(
        name="rss_hoist_check",
        params=(
            LIRParam("out", F64, (n,)),
            LIRParam("n", I64),
            LIRParam("q", I64),
        ),
        body=(
            LIRFor(
                "b",
                0,
                n,
                parallel=True,
                body=(
                    LIRAlloc("big_tmp", F64, shape=(q,)),
                    LIRStore(
                        "big_tmp",
                        (LIRConst(0, I64),),
                        LIRConst(1.25, F64),
                        AddressSpace.PRIVATE,
                    ),
                    LIRStore(
                        "out",
                        (b,),
                        LIRLoad(
                            "big_tmp", (LIRConst(0, I64),), F64, AddressSpace.PRIVATE
                        ),
                    ),
                ),
            ),
        ),
    )
    fn = LIRSchedule(knl).compile(openmp=True, native=False)
    out = np.zeros(8, dtype=np.float64)
    q_big = 2_000_000  # 16 MB per thread
    fn(out=out, n=8, q=q_big)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for _ in range(20):
        fn(out=out, n=8, q=q_big)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert (rss_after - rss_before) < 96 * 1024, (
        f"Suspected leak in hoisted OMP alloc: RSS grew by "
        f"{(rss_after - rss_before) / 1024.0:.1f} MiB"
    )
    np.testing.assert_array_equal(out, np.full(8, 1.25))


def test_omp_parallel_reduction_with_hoisted_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scalar reduction inside parallel loop with hoisted scratch stays exact."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "red_hoist_cache"))
    clear_c_cache_memory()

    n_m, q = dims("n_m q")

    @kernel
    def scratch_then_sum(
        x: Arr[Fin[q], Real],
        out: Arr[Fin[1], Real],
    ):
        buf = scratch((Fin[q],), dtype=np.float64)
        for i in Fin[q]:
            buf[i] = x[i] * x[i] + 0.5
        out[0] = reduce_sum(buf[i] for i in Fin[q])

    s = Schedule(scratch_then_sum, target="c").batch(
        n_m, axis_name="m", layout="leading"
    )
    s = s.parallel(s.loop("m"))
    lir_c = emit_c(lower_loopy_to_lir(s), openmp=True)
    assert (
        lir_c.index("#pragma omp parallel\n")
        < lir_c.index("buf = (double *)loopty_heap_alloc(")
        < lir_c.index("#pragma omp for schedule(static)")
        < lir_c.index("free(buf);")
    )

    bundle = StageBundle(
        {"red": s}, name="red_hoist_b", openmp=True, native=False
    ).compile()
    rng = np.random.default_rng(31)
    x = rng.standard_normal((32, 25))
    out = np.full((32, 1), np.nan)
    bundle["red"](x=x, out=out)
    expected = np.sum(x * x + 0.5, axis=1, keepdims=True)
    np.testing.assert_allclose(out, expected, rtol=1e-13, atol=1e-13)
