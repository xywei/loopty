# SPDX-License-Identifier: MIT
"""Regression tests for:
1. OpenMP hoisted-scratch / scalar-accumulator data race in
   ``lower_loopy_to_lir`` / ``sink_private_allocs_into_parallel_loops`` /
   ``verify_lir`` / ``emit_c``.
2. Multi-process atomic writes & cross-process locking in ``loopty.aot``
   (``build_library`` / ``AOTLibrary.load``), ``StageBundle``, and ``c_cache``.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Real,
    Schedule,
    StageBundle,
    dims,
    foreign,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.backends.aot import (
    AOTCompilationError,
    AOTExternalCFunc,
    AOTExternalCModule,
    AOTLibrary,
    build_library,
)
from loopty.backends.c_cache import clear_c_cache_memory
from loopty.backends.lir_target import lower_loopy_to_lir
from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.ir.lir.passes import sink_private_allocs_into_parallel_loops

# ---------------------------------------------------------------------------
# Multiprocessing worker entrypoints (module-level for 'spawn' pickling)
# ---------------------------------------------------------------------------


def _mp_aot_worker(
    worker_id: int,
    out_dir_str: str,
    rounds: int,
    barrier: Any,
    result_queue: Any,
) -> None:
    try:
        from loopty import Fin, Schedule, dims, kernel
        from loopty.backends.aot import AOTLibrary, build_library

        (n,) = dims("n")

        @kernel
        def mp_axpy(
            x: Arr[Fin[n], Real],
            y: Arr[Fin[n], Real],
            out: Arr[Fin[n], Real],
        ) -> None:
            for i in Fin[n]:
                out[i] = 2.25 * x[i] + y[i]

        sched = Schedule(mp_axpy, target="c")
        x = np.linspace(0.0, 3.0, 37, dtype=np.float64)
        y = np.linspace(-1.0, 2.0, 37, dtype=np.float64)
        expected = 2.25 * x + y

        for _r in range(rounds):
            barrier.wait(timeout=120)
            art = build_library(
                {"mp_axpy": sched},
                out_dir_str,
                name="mp_shared_aot",
                openmp=False,
                march_native=False,
                build_shared=True,
                build_static=False,
            )
            assert art.shared_lib_path is not None
            lib = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
            out = np.full_like(x, np.nan)
            lib["mp_axpy"](x=x, y=y, out=out)
            max_err = float(np.max(np.abs(out - expected)))
            if max_err > 1e-13:
                raise AssertionError(f"worker {worker_id}: max_err={max_err}")
        result_queue.put((worker_id, "ok", None))
    except BaseException as exc:  # noqa: BLE001
        result_queue.put((worker_id, "err", f"{type(exc).__name__}: {exc}"))


def _mp_stage_bundle_worker(
    worker_id: int,
    cache_dir_str: str,
    barrier: Any,
    result_queue: Any,
) -> None:
    try:
        os.environ["LOOPTY_CACHE_DIR"] = cache_dir_str
        from loopty import Fin, Schedule, StageBundle, dims, kernel
        from loopty.backends.c_cache import clear_c_cache_memory
        from loopty.backends.lir_target import lower_loopy_to_lir
        from loopty.ir.lir_schedule import LIRSchedule

        clear_c_cache_memory()
        (n,) = dims("n")

        @kernel
        def mp_scale(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
            for i in Fin[n]:
                out[i] = 1.75 * x[i] - 0.5

        @kernel
        def mp_shift(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
            for i in Fin[n]:
                out[i] = x[i] + 3.0

        s_scale = Schedule(mp_scale, target="c")
        s_shift = Schedule(mp_shift, target="c")
        lir_scale = lower_loopy_to_lir(s_scale)

        x = np.linspace(-2.0, 2.0, 41, dtype=np.float64)
        exp_scale = 1.75 * x - 0.5
        exp_shift = x + 3.0

        barrier.wait(timeout=120)
        bundle = StageBundle(
            {"scale": s_scale, "shift": s_shift},
            name="mp_concurrent_bundle",
            openmp=False,
            native=False,
        ).compile()

        # Also exercise standalone CachedLIRCKernel into the exact same shared cache.
        cached_fn = LIRSchedule(lir_scale).compile(openmp=False, native=False)

        out1 = np.full_like(x, np.nan)
        out2 = np.full_like(x, np.nan)
        out3 = np.full_like(x, np.nan)
        bundle["scale"](x=x, out=out1)
        bundle["shift"](x=x, out=out2)
        cached_fn(x=x, out=out3)

        assert float(np.max(np.abs(out1 - exp_scale))) <= 1e-13
        assert float(np.max(np.abs(out2 - exp_shift))) <= 1e-13
        assert float(np.max(np.abs(out3 - exp_scale))) <= 1e-13
        result_queue.put((worker_id, "ok", str(bundle.so_path)))
    except BaseException as exc:  # noqa: BLE001
        result_queue.put((worker_id, "err", f"{type(exc).__name__}: {exc}"))


# ---------------------------------------------------------------------------
# Bug #1: OpenMP Hoisted-Scratch & Scalar-Accumulator Data Race Regression
# ---------------------------------------------------------------------------


def _run_omp_parity_subprocess(
    script_path: Path, cache_dir: Path, num_threads: int
) -> np.ndarray[Any, Any]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(num_threads)
    env["LOOPTY_CACHE_DIR"] = str(cache_dir)
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"OMP_NUM_THREADS={num_threads} subprocess failed:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return np.asarray(data, dtype=np.float64)


def test_omp_nested_dynamic_and_fixed_scratch_and_reduction_sunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested sequential->parallel scratch & reductions sink into parallel LIRFor."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "omp_sink_cache"))
    clear_c_cache_memory()

    D, T, M = dims("D T M")

    @kernel
    def nested_dyn_scratch(
        x: Arr[Fin[D], Fin[T], Fin[M], Real],
        out: Arr[Fin[D], Fin[T], Fin[M], Real],
    ) -> None:
        for d in Fin[D]:
            for ta in Fin[T]:
                buf = scratch(Fin[M], Real)
                for m in Fin[M]:
                    buf[m] = x[d, ta, m] * (ta + 1.0) + d * 0.25
                for m in Fin[M]:
                    out[d, ta, m] = buf[m] + buf[M - 1 - m]

    @kernel
    def nested_fixed_scratch(
        x: Arr[Fin[D], Fin[T], Fin[16], Real],
        out: Arr[Fin[D], Fin[T], Fin[16], Real],
    ) -> None:
        for d in Fin[D]:
            for ta in Fin[T]:
                buf = scratch(Fin[16], Real)
                for m in Fin[16]:
                    buf[m] = x[d, ta, m] * (ta + 1.0) + d * 0.25
                for m in Fin[16]:
                    out[d, ta, m] = buf[m] + buf[15 - m]

    @kernel
    def nested_reduction(
        x: Arr[Fin[D], Fin[T], Fin[M], Real],
        out: Arr[Fin[D], Fin[T], Real],
    ) -> None:
        for d in Fin[D]:
            for ta in Fin[T]:
                out[d, ta] = reduce_sum(x[d, ta, m] for m in Fin[M])

    s_dyn = Schedule(nested_dyn_scratch, target="c").parallelize(nested_dyn_scratch.ta)
    s_fix = Schedule(nested_fixed_scratch, target="c").parallelize(
        nested_fixed_scratch.ta
    )
    s_red = Schedule(nested_reduction, target="c").parallelize(nested_reduction.ta)

    lir_dyn = lower_loopy_to_lir(s_dyn)
    lir_fix = lower_loopy_to_lir(s_fix)
    lir_red = lower_loopy_to_lir(s_red)

    assert verify_lir(lir_dyn) == []
    assert verify_lir(lir_fix) == []
    assert verify_lir(lir_red) == []

    # Dynamic scratch: heap alloc & free are hoisted to `#pragma omp parallel` scope
    # (AFTER `#pragma omp parallel`, BEFORE `#pragma omp for`, freed AFTER loop).
    c_dyn = emit_c(lir_dyn, openmp=True)
    omp_par_pos = c_dyn.index("#pragma omp parallel\n")
    alloc_pos = c_dyn.index("buf = (double *)loopty_heap_alloc(")
    omp_for_pos = c_dyn.index("#pragma omp for schedule(static)")
    free_pos = c_dyn.index("free(buf);")
    assert omp_par_pos < alloc_pos < omp_for_pos < free_pos

    # Fixed scratch: stack array `double buf[16];` MUST follow `#pragma omp`
    c_fix = emit_c(lir_fix, openmp=True)
    assert c_fix.index("#pragma omp parallel for") < c_fix.index("double buf[16];")
    assert "malloc" not in c_fix

    # Scalar reduction accumulator: MUST appear AFTER `#pragma omp parallel for`
    c_red = emit_c(lir_red, openmp=True)
    assert c_red.index("#pragma omp parallel for") < c_red.index("double acc_m;")

    # Verify zero-size edge case and NaN-filled outputs via StageBundle
    bundle = StageBundle(
        {"dyn": s_dyn, "fix": s_fix, "red": s_red},
        name="omp_nested_scratch_bundle",
        openmp=True,
        native=False,
    ).compile()

    empty_x = np.zeros((0, 4, 8), dtype=np.float64)
    empty_out = np.zeros((0, 4, 8), dtype=np.float64)
    bundle["dyn"](x=empty_x, out=empty_out)

    rng = np.random.default_rng(17)
    x_odd = rng.standard_normal((3, 19, 17))
    out_odd = np.full_like(x_odd, np.nan)
    bundle["dyn"](x=x_odd, out=out_odd)
    ref_odd = np.empty_like(x_odd)
    for d in range(3):
        for ta in range(19):
            b = x_odd[d, ta] * (ta + 1.0) + d * 0.25
            ref_odd[d, ta] = b + b[::-1]
    np.testing.assert_allclose(out_odd, ref_odd, rtol=1e-13, atol=1e-13)


def test_omp_nested_scratch_bit_exact_1_vs_4_threads(tmp_path: Path) -> None:
    """Bit-exact parity between 1 and 4 OpenMP threads on large race-prone shapes."""
    cache_dir = tmp_path / "omp_bit_exact_cache"
    script = """
import json
import numpy as np
from loopty import (
    Arr, Fin, Real, Schedule, StageBundle, dims, kernel,
    local_scratch, reduce_sum, scratch,
)
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.ir.lir_schedule import LIRSchedule

D, T, M = dims("D T M")

@kernel
def nested_dyn_scratch(
    x: Arr[Fin[D], Fin[T], Fin[M], Real],
    out: Arr[Fin[D], Fin[T], Fin[M], Real],
) -> None:
    for d in Fin[D]:
        for ta in Fin[T]:
            buf = scratch(Fin[M], Real)
            for m in Fin[M]:
                buf[m] = x[d, ta, m] * (ta + 1.0) + d * 0.25
            for m in Fin[M]:
                out[d, ta, m] = buf[m] + buf[M - 1 - m]

@kernel
def nested_red(
    x: Arr[Fin[D], Fin[T], Fin[M], Real],
    out: Arr[Fin[D], Fin[T], Real],
) -> None:
    for d in Fin[D]:
        for ta in Fin[T]:
            out[d, ta] = reduce_sum(x[d, ta, m] for m in Fin[M])

@kernel(non_polyhedral=True)
def nested_local_scratch(
    x: Arr[Fin[D], Fin[T], Fin[M], Real],
    out: Arr[Fin[D], Fin[T], Fin[M], Real],
) -> None:
    for d in Fin[D]:
        for ta in Fin[T]:
            buf = local_scratch((M,), Real)
            for m in Fin[M]:
                buf[m] = x[d, ta, m] * (ta + 1.0) - d * 0.5
            for m in Fin[M]:
                out[d, ta, m] = buf[m] + buf[M - 1 - m]

s_dyn = Schedule(nested_dyn_scratch, target="c").parallelize(nested_dyn_scratch.ta)
s_red = Schedule(nested_red, target="c").parallelize(nested_red.ta)
s_loc = LIRSchedule(
    lower_kernel_ast_to_lir(nested_local_scratch).kernel
).parallelize_disjoint("ta")

bundle = StageBundle(
    {"dyn": s_dyn, "red": s_red, "loc": s_loc},
    name="omp_parity_check",
    openmp=True,
    native=False,
).compile()

rng = np.random.default_rng(2026)
x = rng.standard_normal((6, 128, 512))
out_dyn = np.full_like(x, np.nan)
out_red = np.full((6, 128), np.nan, dtype=np.float64)
out_loc = np.full_like(x, np.nan)

bundle["dyn"](x=x, out=out_dyn)
bundle["red"](x=x, out=out_red)
bundle["loc"](x=x, out=out_loc)

# Emit a compact deterministic summary vector (all entries hashed via exact sums/slices)
summary = [
    float(np.sum(out_dyn)),
    float(np.max(np.abs(out_dyn))),
    float(out_dyn[5, 127, 255]),
    float(np.sum(out_red)),
    float(out_red[3, 77]),
    float(np.sum(out_loc)),
    float(out_loc[4, 99, 123]),
]
print(json.dumps(summary))
"""
    script_path = tmp_path / "omp_parity_driver.py"
    script_path.write_text(script, encoding="utf-8")
    res_1 = _run_omp_parity_subprocess(script_path, cache_dir, num_threads=1)
    res_4 = _run_omp_parity_subprocess(script_path, cache_dir, num_threads=4)
    assert np.array_equal(res_4, res_1), (
        f"OMP_NUM_THREADS=4 drifted from OMP_NUM_THREADS=1: {res_4} vs {res_1}"
    )


def test_sink_private_allocs_multi_parallel_and_preserves_disjoint() -> None:
    """Sinking handles nested/multiple parallel loops and preserves disjoint allocs."""
    n = LIRVar("n", I64)
    m = LIRVar("m", I64)
    d = LIRVar("d", I64)
    i = LIRVar("i", I64)
    j = LIRVar("j", I64)

    # 1. Hoisted PRIVATE buffer used in two parallel loops inside if/else in seq loop.
    stmts_two_par = (
        LIRAlloc("tmp", F64, shape=(m,)),
        LIRFor(
            "d",
            0,
            LIRConst(2, I64),
            body=(
                LIRIf(
                    cond=LIRBinary(">", n, LIRConst(0, I64), BOOL),
                    then_body=(
                        LIRFor(
                            "i",
                            0,
                            n,
                            parallel=True,
                            body=(
                                LIRStore(
                                    "tmp",
                                    (LIRConst(0, I64),),
                                    LIRConst(1.0, F64),
                                    AddressSpace.PRIVATE,
                                ),
                                LIRStore(
                                    "out",
                                    (i,),
                                    LIRLoad(
                                        "tmp",
                                        (LIRConst(0, I64),),
                                        F64,
                                        AddressSpace.PRIVATE,
                                    ),
                                ),
                            ),
                        ),
                    ),
                    else_body=(
                        LIRFor(
                            "i",
                            0,
                            n,
                            parallel=True,
                            body=(
                                LIRStore(
                                    "tmp",
                                    (LIRConst(0, I64),),
                                    LIRConst(2.0, F64),
                                    AddressSpace.PRIVATE,
                                ),
                                LIRStore(
                                    "out",
                                    (i,),
                                    LIRLoad(
                                        "tmp",
                                        (LIRConst(0, I64),),
                                        F64,
                                        AddressSpace.PRIVATE,
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    sunk = sink_private_allocs_into_parallel_loops(
        stmts_two_par, outer_vars=frozenset({"n", "m"})
    )
    assert len(sunk) == 1 and isinstance(sunk[0], LIRFor)
    if_node = sunk[0].body[0]
    assert isinstance(if_node, LIRIf)
    then_par = if_node.then_body[0]
    else_par = if_node.else_body[0]
    assert isinstance(then_par, LIRFor) and isinstance(then_par.body[0], LIRAlloc)
    assert isinstance(else_par, LIRFor) and isinstance(else_par.body[0], LIRAlloc)

    # 2. Disjointly indexed buffer `t1[i, j]` MUST NOT be sunk into `LIRFor("i")`.
    stmts_disjoint = (
        LIRAlloc("t1", F64, shape=(n, m)),
        LIRFor(
            "i",
            0,
            n,
            parallel=True,
            body=(
                LIRFor(
                    "j",
                    0,
                    m,
                    body=(
                        LIRStore(
                            "t1",
                            (i, j),
                            LIRConst(1.0, F64),
                            AddressSpace.PRIVATE,
                        ),
                    ),
                ),
            ),
        ),
    )
    kept = sink_private_allocs_into_parallel_loops(
        stmts_disjoint, outer_vars=frozenset({"n", "m"})
    )
    assert isinstance(kept[0], LIRAlloc) and kept[0].name == "t1"
    del d


def test_verify_lir_enclosing_alloc_parallel_write_soundness() -> None:
    """verify_lir rejects non-disjoint writes to enclosing LIRAlloc in parallel for."""
    n = LIRVar("n", I64)
    m = LIRVar("m", I64)
    i = LIRVar("i", I64)
    j = LIRVar("j", I64)

    base_params = (
        LIRParam("out", F64, shape=(n, m)),
        LIRParam("n", I64),
        LIRParam("m", I64),
    )

    # 1. Enclosing scalar LIRAlloc written inside parallel loop -> MUST reject!
    bad_scalar = LIRKernel(
        name="bad_scalar_race",
        params=base_params,
        body=(
            LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(
                    LIRStore(
                        "acc",
                        (),
                        LIRConst(1.0, F64),
                        AddressSpace.PRIVATE,
                        op="+",
                    ),
                    LIRStore("out", (i, LIRConst(0, I64)), LIRVar("acc", F64)),
                ),
            ),
        ),
    )
    errs_scalar = verify_lir(bad_scalar)
    assert any("enclosing scalar LIRAlloc 'acc'" in e for e in errs_scalar)

    # 2. Enclosing buffer LIRAlloc written at inner-only index `buf[j]` -> MUST reject!
    bad_buf = LIRKernel(
        name="bad_buf_race",
        params=base_params,
        body=(
            LIRAlloc("buf", F64, shape=(m,)),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(
                    LIRFor(
                        "j",
                        0,
                        m,
                        body=(
                            LIRStore(
                                "buf",
                                (j,),
                                LIRConst(1.0, F64),
                                AddressSpace.PRIVATE,
                            ),
                            LIRStore(
                                "out",
                                (i, j),
                                LIRLoad("buf", (j,), F64, AddressSpace.PRIVATE),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    errs_buf = verify_lir(bad_buf)
    assert any("enclosing LIRAlloc 'buf'" in e and "data race" in e for e in errs_buf)

    # 3. Non-injective modular index `buf[i % 4]` -> MUST reject!
    bad_mod = LIRKernel(
        name="bad_mod_race",
        params=base_params,
        body=(
            LIRAlloc("buf", F64, shape=(LIRConst(4, I64),)),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(
                    LIRStore(
                        "buf",
                        (LIRBinary("%", i, LIRConst(4, I64), I64),),
                        LIRConst(1.0, F64),
                        AddressSpace.PRIVATE,
                    ),
                ),
            ),
        ),
    )
    errs_mod = verify_lir(bad_mod)
    assert any("enclosing LIRAlloc 'buf'" in e for e in errs_mod)

    # 4. Overlapping `buf[i + j]` without stride >= m -> MUST reject!
    bad_overlap = LIRKernel(
        name="bad_overlap_race",
        params=base_params,
        body=(
            LIRAlloc("buf", F64, shape=(LIRBinary("+", n, m, I64),)),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(
                    LIRFor(
                        "j",
                        0,
                        m,
                        body=(
                            LIRStore(
                                "buf",
                                (LIRBinary("+", i, j, I64),),
                                LIRConst(1.0, F64),
                                AddressSpace.PRIVATE,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    errs_ov = verify_lir(bad_overlap)
    assert any("enclosing LIRAlloc 'buf'" in e for e in errs_ov)

    # 5. Writable LIRForeignCall targeting enclosing whole LIRAlloc -> MUST reject!
    (k_dim,) = dims("k_dim")

    @foreign(symbol="dummy_fill", reads=(), writes=("buf",), thread_safe=True)
    def dummy_fill(buf: Arr[Fin[k_dim], Real]) -> None: ...

    bad_ffi = LIRKernel(
        name="bad_ffi_race",
        params=base_params,
        body=(
            LIRAlloc("buf", F64, shape=(m,)),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(LIRForeignCall(spec=dummy_fill, args=("buf",)),),
            ),
        ),
    )
    errs_ffi = verify_lir(bad_ffi)
    assert any("enclosing LIRAlloc 'buf'" in e for e in errs_ffi)

    # 6. Provably disjoint flattened stride `buf[i * m + j]` (0 <= j < m) -> accepts!
    good_flat = LIRKernel(
        name="good_flat_disjoint",
        params=base_params,
        body=(
            LIRAlloc("buf", F64, shape=(LIRBinary("*", n, m, I64),)),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(
                    LIRFor(
                        "j",
                        0,
                        m,
                        body=(
                            LIRStore(
                                "buf",
                                (LIRBinary("+", LIRBinary("*", i, m, I64), j, I64),),
                                LIRConst(1.0, F64),
                                AddressSpace.PRIVATE,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(good_flat) == []

    # 7. Synchronized LIRAtomic on SHARED enclosing LIRAlloc -> MUST accept!
    good_atomic = LIRKernel(
        name="good_shared_atomic",
        params=base_params,
        body=(
            LIRAlloc(
                "shared_acc",
                F64,
                shape=(LIRConst(1, I64),),
                address_space=AddressSpace.SHARED,
                init=LIRConst(0.0, F64),
            ),
            LIRFor(
                "i",
                0,
                n,
                parallel=True,
                body=(
                    LIRAtomic(
                        op="add",
                        buffer="shared_acc",
                        indices=(LIRConst(0, I64),),
                        value=LIRConst(1.0, F64),
                        address_space=AddressSpace.SHARED,
                    ),
                ),
            ),
        ),
    )
    assert verify_lir(good_atomic) == []


# ---------------------------------------------------------------------------
# Bug #2: Multi-Process Atomic AOT & C-Cache Write Race Regression
# ---------------------------------------------------------------------------


def test_multiprocess_concurrent_aot_build_and_load_stress(tmp_path: Path) -> None:
    """4 concurrent processes build + SHA-256-verified load into one shared AOT dir."""
    out_dir = tmp_path / "shared_aot_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = multiprocessing.get_context("spawn")
    n_workers = 4
    barrier = ctx.Barrier(n_workers)
    queue: Any = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_aot_worker,
            args=(wid, str(out_dir), 3, barrier, queue),
        )
        for wid in range(n_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
        assert p.exitcode == 0, f"AOT worker exited with {p.exitcode}"

    results = [queue.get(timeout=10) for _ in range(n_workers)]
    failures = [(wid, msg) for wid, status, msg in results if status != "ok"]
    assert not failures, f"Concurrent AOT build/load race failures: {failures}"

    # Verify final directory has valid manifest + .so and zero leaked staging dirs.
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert parsed["name"] == "mp_shared_aot"
    leftover_tmps = [p.name for p in out_dir.iterdir() if p.name.startswith(".tmp_")]
    assert not leftover_tmps, f"Leaked staging artifacts: {leftover_tmps}"


def test_multiprocess_concurrent_stage_bundle_and_c_cache_stress(
    tmp_path: Path,
) -> None:
    """4 concurrent processes build the same StageBundle + CachedLIRCKernel in cache."""
    cache_dir = tmp_path / "shared_c_cache"
    ctx = multiprocessing.get_context("spawn")
    n_workers = 4
    barrier = ctx.Barrier(n_workers)
    queue: Any = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_stage_bundle_worker,
            args=(wid, str(cache_dir), barrier, queue),
        )
        for wid in range(n_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
        assert p.exitcode == 0, f"StageBundle worker exited with {p.exitcode}"

    results = [queue.get(timeout=10) for _ in range(n_workers)]
    failures = [(wid, msg) for wid, status, msg in results if status != "ok"]
    assert not failures, f"Concurrent StageBundle/c_cache race failures: {failures}"
    so_paths = {msg for _wid, status, msg in results if status == "ok"}
    # Every worker converges on the exact same content-addressed .so in cache_dir.
    assert len(so_paths) == 1
    so_path = Path(next(iter(so_paths)))
    assert so_path.is_file()
    meta_path = so_path.with_suffix(".meta.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "cache_key" in meta


def test_aot_failed_rebuild_preserves_existing_valid_artifacts(tmp_path: Path) -> None:
    """Failed AOT rebuild into an existing dir never corrupts prior .so/manifest."""
    out_dir = tmp_path / "rollback_aot"
    (n,) = dims("n")

    @kernel
    def good_k(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = 3.0 * x[i]

    art = build_library(
        {"good_k": Schedule(good_k, target="c")},
        out_dir,
        name="stable_lib",
        openmp=False,
        march_native=False,
        build_shared=True,
        build_static=False,
    )
    assert art.shared_lib_path is not None
    orig_manifest = art.manifest_path.read_text(encoding="utf-8")
    orig_so_bytes = art.shared_lib_path.read_bytes()

    broken_ext = AOTExternalCModule(
        name="broken_mod",
        c_source="void broken_fn(int64_t n) { THIS_IS_A_SYNTAX_ERROR !!! }\n",
        functions=(
            AOTExternalCFunc(
                name="broken_fn",
                arg_names=("n",),
                arg_dtypes=("i64",),
            ),
        ),
    )
    with pytest.raises(AOTCompilationError):
        build_library(
            {"good_k": Schedule(good_k, target="c")},
            out_dir,
            name="stable_lib",
            openmp=False,
            march_native=False,
            build_shared=True,
            build_static=False,
            external_modules=(broken_ext,),
        )

    assert art.manifest_path.read_text(encoding="utf-8") == orig_manifest
    assert art.shared_lib_path.read_bytes() == orig_so_bytes
    loaded = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
    x = np.array([1.0, 2.0, -3.0], dtype=np.float64)
    out = np.zeros_like(x)
    loaded["good_k"](x=x, out=out)
    assert np.allclose(out, 3.0 * x)


def test_aot_build_library_multiple_dynamic_alloc_kernels_no_redef(
    tmp_path: Path,
) -> None:
    """Bundling >=2 dynamic-scratch kernels in build_library compiles without redef."""
    T, M = dims("T M")

    @kernel
    def dyn_kernel_a(
        x: Arr[Fin[T], Fin[M], Real],
        out: Arr[Fin[T], Fin[M], Real],
    ) -> None:
        for ta in Fin[T]:
            buf = scratch(Fin[M], Real)
            for m in Fin[M]:
                buf[m] = x[ta, m] * 2.0
            for m in Fin[M]:
                out[ta, m] = buf[m] + buf[M - 1 - m]

    @kernel
    def dyn_kernel_b(
        x: Arr[Fin[T], Fin[M], Real],
        out: Arr[Fin[T], Fin[M], Real],
    ) -> None:
        for ta in Fin[T]:
            buf = scratch(Fin[M], Real)
            for m in Fin[M]:
                buf[m] = x[ta, m] - 1.5
            for m in Fin[M]:
                out[ta, m] = buf[m] * buf[M - 1 - m]

    art = build_library(
        {
            "dyn_a": Schedule(dyn_kernel_a, target="c").parallelize(dyn_kernel_a.ta),
            "dyn_b": Schedule(dyn_kernel_b, target="c").parallelize(dyn_kernel_b.ta),
        },
        tmp_path / "multi_dyn_aot",
        name="multi_dyn_lib",
        openmp=True,
        march_native=False,
        build_shared=True,
        build_static=False,
    )
    assert art.shared_lib_path is not None
    assert art.source_path is not None
    c_src = art.source_path.read_text(encoding="utf-8")
    assert "#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED" in c_src

    lib = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
    rng = np.random.default_rng(11)
    x = rng.standard_normal((16, 32))
    out_a = np.full_like(x, np.nan)
    out_b = np.full_like(x, np.nan)
    lib["dyn_a"](x=x, out=out_a)
    lib["dyn_b"](x=x, out=out_b)
    exp_a = 2.0 * x + 2.0 * x[:, ::-1]
    exp_b = (x - 1.5) * (x[:, ::-1] - 1.5)
    assert np.allclose(out_a, exp_a, atol=1e-13)
    assert np.allclose(out_b, exp_b, atol=1e-13)

