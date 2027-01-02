# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Fast (<15s) deterministic CI grammar-based differential soundness fuzzer.

Batches grammar-derived kernels into a single ``StageBundle`` compile + a single
``build_library`` AOT compile (verified in a fresh subprocess) plus guarded
``distribute_mpi`` reductions so standard pytest CI completes in < 15 seconds
while systematically fuzzing:

- signed, unsigned, mixed signed/unsigned, floating-point, and complex dtypes;
- ``+``, ``-``, ``*``, ``//``, ``%``, ``<<``, ``>>``, ``abs()``;
- guarded reductions (``reduce_sum``, ``reduce_min``, ``reduce_max``) preserving
  ``0``, ``-1``, ``INT_MIN``, ``INT_MAX``, ``NaN``, ``-0.0``;
- multi-indirect gather/scatter and ``assume(...)`` checks with informative
  ``IndexError``/``ValueError`` messages and slice-canary OOB protection;
- schedule pipelines: ``optimize_lir()``, ``with_ftz("on")``, ``aot_native``,
  and ``distribute_mpi``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Int,
    Real,
    Schedule,
    StageBundle,
    build_library,
    dims,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
)
from loopty.math import lshift, rshift

_CANARY_PAD = 4


def _fast_fuzz_seeds(default: int = 1) -> int:
    raw = os.environ.get("LOOPTY_FAST_FUZZ_SEEDS", "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < 1:
        raise ValueError(f"LOOPTY_FAST_FUZZ_SEEDS must be >= 1, got {raw!r}")
    return val


def _canary_val(dtype: Any) -> Any:
    dt = np.dtype(dtype)
    if dt.kind == "i":
        return dt.type(min(77, int(np.iinfo(dt).max)))
    if dt.kind == "u":
        return dt.type(min(177, int(np.iinfo(dt).max)))
    if dt.kind == "c":
        return dt.type(123.5 - 45.25j)
    return dt.type(12345.25)


def _alloc_canary(
    shape: tuple[int, ...], *, init: Any = 0, dtype: Any = np.float64
) -> tuple[np.ndarray, np.ndarray]:
    dt = np.dtype(dtype)
    n_elems = int(np.prod(shape))
    sentinel = _canary_val(dt)
    full = np.full(n_elems + 2 * _CANARY_PAD, sentinel, dtype=dt)
    view = full[_CANARY_PAD : _CANARY_PAD + n_elems].reshape(shape)
    view[...] = init
    return full, view


def _assert_canaries(full: np.ndarray, n_elems: int, *, ctx: str) -> None:
    sentinel = _canary_val(full.dtype)
    expected = np.full(_CANARY_PAD, sentinel, dtype=full.dtype)
    assert np.array_equal(full[:_CANARY_PAD], expected), f"lead canary ({ctx})"
    assert np.array_equal(
        full[_CANARY_PAD + n_elems :], expected
    ), f"trail canary ({ctx})"


def _array_bit_equal(got: np.ndarray, ref: np.ndarray) -> bool:
    if got.dtype != ref.dtype or got.shape != ref.shape:
        return False
    if got.dtype.kind == "f":
        u_dt = np.uint32 if got.dtype == np.float32 else np.uint64
        gn, rn = np.isnan(got), np.isnan(ref)
        if not np.array_equal(gn, rn):
            return False
        return bool(np.array_equal(got[~gn].view(u_dt), ref[~rn].view(u_dt)))
    if got.dtype.kind == "c":
        return bool(np.allclose(got, ref, rtol=1e-6, atol=1e-6, equal_nan=True))
    return bool(np.array_equal(got, ref))


def _exec_kernel(src: str, fn_name: str, extra: dict[str, Any] | None = None) -> Any:
    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "Int": Int,
        "Real": Real,
        "dims": dims,
        "kernel": kernel,
        "reduce_max": reduce_max,
        "reduce_min": reduce_min,
        "reduce_sum": reduce_sum,
        "lshift": lshift,
        "rshift": rshift,
        "np": np,
    }
    if extra:
        ns.update(extra)
    exec(compile(src, f"<grammar_fuzzer:{fn_name}>", "exec"), ns)
    return ns[fn_name]


def _sample_values(rng: np.random.Generator, dt: np.dtype, length: int) -> np.ndarray:
    if dt.kind == "i":
        info = np.iinfo(dt)
        edge = [int(info.min), -7, -1, 0, 5, int(info.max)]
        arr = rng.integers(-12, 13, size=length, dtype=np.int64)
        for k in range(min(length, len(edge))):
            arr[k] = edge[k]
        return arr.astype(dt)
    if dt.kind == "u":
        info = np.iinfo(dt)
        hi = int(info.max)
        edge = [0, 1, 3, min(200, hi), hi >> 1, hi]
        arr = rng.integers(1, min(50, hi), size=length, dtype=np.uint64)
        for k in range(min(length, len(edge))):
            arr[k] = edge[k]
        return arr.astype(dt)
    if dt.kind == "c":
        re = rng.integers(-5, 6, size=length).astype(np.float64)
        im = rng.integers(-5, 6, size=length).astype(np.float64)
        return (re + 1j * im).astype(dt)
    vals = (rng.integers(-16, 17, size=length) / 4.0).astype(dt)
    if length >= 2:
        vals[0] = dt.type(-0.0)
    return vals


def _gen_expr(
    rng: np.random.Generator,
    dt_a: np.dtype,
    res_dt: np.dtype,
) -> tuple[str, Any]:
    if res_dt.kind == "c":
        op = str(rng.choice(["+", "-", "*"]))
        if op == "+":
            return "a[i] + b[i]", lambda a, b, _d, _s: (a + b).astype(res_dt)
        if op == "-":
            return "a[i] - b[i]", lambda a, b, _d, _s: (a - b).astype(res_dt)
        return "a[i] * b[i]", lambda a, b, _d, _s: (a * b).astype(res_dt)

    choices = ["+", "-", "*", "//", "%", "abs"]
    if res_dt.kind in "iu":
        choices.extend(["<<", ">>"])
    op = str(rng.choice(choices))
    if op == "+":
        return "a[i] + b[i]", lambda a, b, _d, _s: (a + b).astype(res_dt)
    if op == "-":
        return "a[i] - b[i]", lambda a, b, _d, _s: (a - b).astype(res_dt)
    if op == "*":
        return "a[i] * b[i]", lambda a, b, _d, _s: (a * b).astype(res_dt)
    if op == "//":
        return "a[i] // d[i]", lambda a, _b, d, _s: (a // d).astype(res_dt)
    if op == "%":
        return "a[i] % d[i]", lambda a, _b, d, _s: (a % d).astype(res_dt)
    if op == "<<":
        return "lshift(a[i], s[i])", lambda a, _b, _d, s: (a << s).astype(res_dt)
    if op == ">>":
        return "rshift(a[i], s[i])", lambda a, _b, _d, s: (a >> s).astype(res_dt)
    return "abs(a[i])", lambda a, _b, _d, _s: np.abs(a).astype(dt_a).astype(res_dt)


def test_fast_grammar_fuzzer_differential_stagebundle_and_fresh_aot(
    tmp_path: Path,
) -> None:
    """Fast (<15s) deterministic grammar differential fuzzer across signed,
    unsigned, mixed signed/unsigned, float, and complex dtypes, all core ops,
    guarded reductions, multi-indirect + ``assume(...)`` checks, ``optimize_lir``
    + ``with_ftz``, ``StageBundle``, and fresh-process ``AOTLibrary.load()``."""
    n_seeds = _fast_fuzz_seeds()
    length = 6

    # Representative coverage across signed, unsigned, mixed signed/unsigned,
    # float, and complex dtypes packed into a single StageBundle + AOT build!
    dtype_pairs: tuple[tuple[np.dtype, np.dtype], ...] = (
        (np.dtype(np.int8), np.dtype(np.int8)),
        (np.dtype(np.uint32), np.dtype(np.uint32)),
        (np.dtype(np.int8), np.dtype(np.uint8)),
        (np.dtype(np.int32), np.dtype(np.uint32)),
        (np.dtype(np.int64), np.dtype(np.uint64)),
        (np.dtype(np.float32), np.dtype(np.float32)),
        (np.dtype(np.complex128), np.dtype(np.complex128)),
    )

    bundle_scheds: dict[str, Schedule] = {}
    aot_scheds: list[Schedule] = []
    case_specs: list[dict[str, Any]] = []

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(20260701 + s_idx * 997)
        for p_idx, (dt_a, dt_b) in enumerate(dtype_pairs):
            res_dt = np.result_type(dt_a, dt_b)
            # Pack 5 random grammar ops per pair (including deterministic coverage
            # of +, -, *, //, %, <<, >>, abs across the corpus).
            exprs = [_gen_expr(rng, dt_a, res_dt) for _ in range(5)]
            uses_b = any("b[i]" in e for e, _ in exprs)
            uses_d = any("d[i]" in e for e, _ in exprs)
            uses_s = any("s[i]" in e for e, _ in exprs)
            params = ["a: Arr[Fin[n], dt_a]"]
            if uses_b:
                params.append("b: Arr[Fin[n], dt_b]")
            if uses_d:
                params.append("d: Arr[Fin[n], dt_b]")
            if uses_s:
                params.append("s: Arr[Fin[n], dt_b]")
            params.append(f"y: Arr[Fin[{len(exprs)}], Fin[n], res_dt]")
            body = "\n".join(
                f"        y[{r}, i] = {expr_s}" for r, (expr_s, _) in enumerate(exprs)
            )
            kname = f"fg_s{s_idx}_p{p_idx}"
            src = (
                "n, = dims('n')\n"
                "@kernel\n"
                f"def {kname}({', '.join(params)}):\n"
                "    for i in a.dom:\n"
                f"{body}\n"
            )
            kern = _exec_kernel(
                src,
                kname,
                {"dt_a": dt_a.type, "dt_b": dt_b.type, "res_dt": res_dt.type},
            )
            a_arr = _sample_values(rng, dt_a, length)
            b_arr = _sample_values(rng, dt_b, length)
            if dt_b.kind in "iu":
                d_arr = rng.integers(1, 7, size=length).astype(dt_b)
                s_arr = rng.integers(0, 4, size=length).astype(dt_b)
            elif dt_b.kind == "f":
                d_arr = np.array([1.5, -2.0, 2.5, -0.5, 4.0, -1.25], dtype=dt_b)
                s_arr = np.zeros(length, dtype=dt_b)
            else:
                d_arr = np.ones(length, dtype=dt_b)
                s_arr = np.zeros(length, dtype=dt_b)

            with np.errstate(all="ignore"):
                ref = np.stack([fn(a_arr, b_arr, d_arr, s_arr) for _, fn in exprs])
            inputs: dict[str, np.ndarray] = {"a": a_arr}
            if uses_b:
                inputs["b"] = b_arr
            if uses_d:
                inputs["d"] = d_arr
            if uses_s:
                inputs["s"] = s_arr

            sched = Schedule(kern)
            if p_idx % 3 == 1 and res_dt.kind != "c":
                sched = sched.optimize_lir()
            elif p_idx % 3 == 2 and res_dt.kind == "f":
                sched = sched.optimize_lir().with_ftz("on")
            bundle_scheds[kname] = sched
            aot_scheds.append(Schedule(kern))
            case_specs.append(
                {
                    "name": kname,
                    "inputs": inputs,
                    "out_shape": ref.shape,
                    "out_dtype": ref.dtype,
                    "ref": ref,
                    "y_init": np.zeros_like(ref),
                }
            )

    # Guarded reductions (sum, min, max) across edge pre-existing outputs
    for gname, red_fn, gdt, inits in (
        ("fg_gred_sum_i64", reduce_sum, np.int64, [0, -1, -(1 << 63), (1 << 63) - 1]),
        ("fg_gred_min_i8", reduce_min, np.int8, [0, -1, -128, 127]),
        ("fg_gred_max_f64", reduce_max, np.float64, [0.0, -0.0, -1.0, float("nan")]),
    ):
        src = (
            "n, m = dims('n m')\n"
            "@kernel\n"
            f"def {gname}("
            "x: Arr[Fin[n], Fin[m + 1], dt], "
            "flag: Arr[Fin[n], Int], y: Arr[Fin[n], dt]):\n"
            "    for i in y.dom:\n"
            "        if flag[i] > 0:\n"
            "            y[i] = red_fn(x[i, j] for j in x.dom[i])\n"
        )
        kern = _exec_kernel(src, gname, {"red_fn": red_fn, "dt": gdt})
        x_in = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [2, 4, 6]], dtype=gdt)
        if np.issubdtype(gdt, np.signedinteger):
            x_in[1] = np.array([-10, -5, -20], dtype=gdt)
        flag_in = np.array([0, 1, 0, 0], dtype=np.int64)
        y_init = np.array(inits, dtype=gdt)
        y_ref = y_init.copy()
        kern(x=x_in.copy(), flag=flag_in.copy(), y=y_ref)
        bundle_scheds[gname] = Schedule(kern).optimize_lir()
        aot_scheds.append(Schedule(kern))
        case_specs.append(
            {
                "name": gname,
                "inputs": {"x": x_in, "flag": flag_in},
                "out_shape": y_ref.shape,
                "out_dtype": y_ref.dtype,
                "ref": y_ref,
                "y_init": y_init,
            }
        )

    # Multi-indirect gather/scatter & assume(n <= m)
    n_s, m_s = dims("n m")

    @kernel(non_polyhedral=True)
    def fg_multi_indirect(
        x: Arr[Fin[m_s], Real],
        p: Arr[Fin[n_s], Int],
        q: Arr[Fin[n_s], Int],
        y: Arr[Fin[n_s], Real],
    ):
        for i in y.dom:
            y[i] = x[p[i]] + x[q[i]]

    @kernel(non_polyhedral=True)
    def fg_indirect_rw(
        x: Arr[Fin[m_s], Real],
        p: Arr[Fin[n_s], Int],
        q: Arr[Fin[n_s], Int],
        y: Arr[Fin[m_s], Real],
    ):
        for i in p.dom:
            y[p[i]] = x[q[i]]

    @kernel
    def fg_assumed_copy(x: Arr[Fin[n_s], Real], y: Arr[Fin[m_s], Real]):
        for i in x.dom:
            y[i] = x[i]

    sched_assumed = Schedule(fg_assumed_copy).assume(
        fg_assumed_copy.n <= fg_assumed_copy.m
    )
    bundle_scheds["fg_multi_indirect"] = Schedule(fg_multi_indirect)
    bundle_scheds["fg_indirect_rw"] = Schedule(fg_indirect_rw)
    bundle_scheds["fg_assumed_copy"] = sched_assumed
    aot_scheds.extend(
        [Schedule(fg_multi_indirect), Schedule(fg_indirect_rw), sched_assumed]
    )

    # 1. Batched StageBundle compile covering optimize_lir / with_ftz / complex /
    # guarded reduction (1 C compiler invocation!).
    sb_subset = {
        k: v
        for k, v in bundle_scheds.items()
        if k
        in (
            "fg_s0_p2",
            "fg_s0_p5",
            "fg_s0_p6",
            "fg_gred_max_f64",
            "fg_multi_indirect",
            "fg_indirect_rw",
            "fg_assumed_copy",
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled_sb = StageBundle(
            sb_subset,
            name="fast_ci_grammar_sb",
            openmp=False,
            opt_level=0,
            native=False,
        ).compile()

    for spec in case_specs:
        if spec["name"] not in sb_subset:
            continue
        full, y_view = _alloc_canary(
            spec["out_shape"], init=spec["y_init"], dtype=spec["out_dtype"]
        )
        args = {k: v.copy() for k, v in spec["inputs"].items()}
        args["y"] = y_view
        compiled_sb[spec["name"]](**args)
        _assert_canaries(full, int(np.prod(spec["out_shape"])), ctx=spec["name"])
        assert _array_bit_equal(y_view, spec["ref"]), (
            f"StageBundle mismatch on {spec['name']}:\n"
            f"  got={y_view!r}\n  ref={spec['ref']!r}"
        )

    with pytest.raises(IndexError, match="'x'"):
        compiled_sb["fg_multi_indirect"](
            x=np.ones(4),
            p=np.array([0, 1, 2], dtype=np.int64),
            q=np.array([0, 5, 1], dtype=np.int64),
            y=np.zeros(3),
        )
    with pytest.raises(IndexError, match="'y'"):
        compiled_sb["fg_indirect_rw"](
            x=np.ones(4),
            p=np.array([0, 6, 1], dtype=np.int64),
            q=np.array([0, 1, 2], dtype=np.int64),
            y=np.zeros(4),
        )
    with pytest.raises(ValueError, match="n <= m"):
        compiled_sb["fg_assumed_copy"](x=np.ones(6), y=np.zeros(3))

    # 2. Single batched AOT library + fresh-process verification (verify_readback=True
    # checks L3 readback on every scalar kernel while allowing split-register complex).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        art = build_library(
            aot_scheds,
            output_dir=tmp_path / "fast_ci_grammar_aot",
            name="fast_ci_grammar_aot",
            openmp=False,
            opt_level=0,
            verify_readback=True,
        )
    assert art.shared_lib_path is not None and art.shared_lib_path.is_file()

    payload_dir = tmp_path / "aot_payload"
    payload_dir.mkdir()
    entries: list[dict[str, Any]] = []
    for idx, spec in enumerate(case_specs):
        in_paths = {}
        for k, arr in spec["inputs"].items():
            p = payload_dir / f"c{idx}_{k}.npy"
            np.save(p, arr)
            in_paths[k] = str(p)
        init_p = payload_dir / f"c{idx}_init.npy"
        ref_p = payload_dir / f"c{idx}_ref.npy"
        np.save(init_p, spec["y_init"])
        np.save(ref_p, spec["ref"])
        entries.append(
            {
                "name": spec["name"],
                "inputs": in_paths,
                "init": str(init_p),
                "ref": str(ref_p),
            }
        )
    cfg_path = payload_dir / "cfg.json"
    cfg_path.write_text(json.dumps(entries), encoding="utf-8")

    sub_script = """
import json, sys, numpy as np
from loopty.backends.aot import AOTLibrary

lib = AOTLibrary.load(sys.argv[1], verify_sha256=True)
entries = json.loads(open(sys.argv[2], encoding="utf-8").read())

for e in entries:
    fn = getattr(lib, e["name"])
    args = {k: np.load(p) for k, p in e["inputs"].items()}
    y = np.load(e["init"]).copy()
    ref = np.load(e["ref"])
    args["y"] = y
    fn(**args)
    if y.dtype.kind == "f":
        u = np.uint32 if y.dtype == np.float32 else np.uint64
        gn, rn = np.isnan(y), np.isnan(ref)
        same_nan = np.array_equal(gn, rn)
        same_bits = np.array_equal(y[~gn].view(u), ref[~rn].view(u))
        assert same_nan and same_bits, e["name"]
    elif y.dtype.kind == "c":
        assert np.allclose(y, ref, rtol=1e-6, atol=1e-6), e["name"]
    else:
        assert np.array_equal(y, ref), f"AOT mismatch {e['name']}: {y!r} vs {ref!r}"

probes = (
    (
        "fg_multi_indirect",
        {
            "x": np.ones(4),
            "p": np.array([0, 1, 2]),
            "q": np.array([0, 5, 1]),
            "y": np.zeros(3),
        },
        IndexError,
        "'x'",
    ),
    (
        "fg_indirect_rw",
        {
            "x": np.ones(4),
            "p": np.array([0, 6, 1]),
            "q": np.array([0, 1, 2]),
            "y": np.zeros(4),
        },
        IndexError,
        "'y'",
    ),
    ("fg_assumed_copy", {"x": np.ones(6), "y": np.zeros(3)}, ValueError, "n <= m"),
)
for fn_name, kwargs, exc_cls, token in probes:
    try:
        getattr(lib, fn_name)(**kwargs)
    except exc_cls as exc:
        assert token in str(exc), f"{fn_name} message missing {token!r}: {exc}"
    else:
        raise AssertionError(f"Fresh-process AOT failed to refuse {fn_name}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", sub_script, str(art.shared_lib_path), str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Fresh-process AOT verification failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_fast_grammar_fuzzer_mpi_guarded_reductions_edge_inits() -> None:
    """``distribute_mpi`` guarded reductions preserve ``0``, ``-1``, ``INT_MIN``,
    ``INT_MAX``, ``NaN``, ``-0.0`` across 1..5 ranks without sentinel collisions."""
    n, = dims("n")

    @kernel
    def fg_mpi_min_i8(
        x: Arr[Fin[n + 1], np.int8],
        flag: Arr[Fin[1], Int],
        y: Arr[Fin[4], np.int8],
    ):
        if flag[0] > 0:
            y[1] = reduce_min(x[i] for i in x.dom)

    @kernel
    def fg_mpi_sum_f64(
        x: Arr[Fin[n], np.float64],
        flag: Arr[Fin[1], Int],
        y: Arr[Fin[4], np.float64],
    ):
        if flag[0] > 0:
            y[1] = reduce_sum(x[i] for i in x.dom)

    for kern, rop, dt, inits in (
        (fg_mpi_min_i8, "min", np.int8, [0, -1, -128, 127]),
        (fg_mpi_sum_f64, "sum", np.float64, [0.0, -0.0, -1.0, float("nan")]),
    ):
        x_arr = np.array([2, 5, 3, 7, 1, 4], dtype=dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dist = Schedule(kern).distribute_mpi(
                axis=0,
                halo=0,
                reduce_op=rop,
                distributed_inputs=("x",),
                compile_kwargs={"openmp": False, "opt_level": 0, "native": False},
            )
        for flg in (0, 1):
            y_init = np.array(inits, dtype=dt)
            y_ref = y_init.copy()
            kern(x=x_arr.copy(), flag=np.array([flg], dtype=np.int64), y=y_ref)
            for ranks in (1, 2, 3, 5):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out, _ = dist.run_global_loopback(
                        ranks,
                        inputs={
                            "x": x_arr.copy(),
                            "flag": np.array([flg], dtype=np.int64),
                        },
                        outputs={"y": y_init.copy()},
                    )
                assert _array_bit_equal(out["y"], y_ref), (
                    f"MPI guarded {rop}/{dt.__name__} flg={flg} ranks={ranks}: "
                    f"got={out['y']!r}, ref={y_ref!r}"
                )
