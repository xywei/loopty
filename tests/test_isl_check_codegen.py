"""Tests for shared compile-time ISL predicate & symbolic expression codegen."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
import pytest

from loopty import Arr, Fin, Real, Schedule, dims, kernel, require
from loopty.backends.cuda.build import Build
from loopty.backends.cuda.executor import ArrayView, CudaKernel
from loopty.backends.isl_codegen import (
    CompiledPredicate,
    compile_bool_expr,
    compile_int_expr,
    compile_int_tuple,
    compile_isl_set_predicate,
    compile_launch_shape,
)


def _isl_oracle_allows(assumed_set: isl.Set, sizes: dict[str, int]) -> bool:
    here = assumed_set.params()
    ctx = here.get_ctx()
    for name, value in sizes.items():
        at = here.find_dim_by_name(isl.dim_type.param, name)
        if at >= 0:
            here = here.fix_val(
                isl.dim_type.param, at, isl.Val.read_from_str(ctx, str(int(value)))
            )
    return not bool(here.is_empty())


def _arm_isl_and_eval_tripwire(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any runtime ISL or eval_expr call is executed."""
    import lanky.terms as lanky_terms

    import loopty.ir.expr as expr_mod
    import loopty.verify.named as named_mod

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("runtime ISL / eval_expr must NOT be called")

    monkeypatch.setattr(named_mod, "as_isl_set", _boom)
    monkeypatch.setattr(expr_mod, "eval_expr", _boom)
    monkeypatch.setattr(lanky_terms, "evaluate", _boom)
    monkeypatch.setattr(isl.Val, "int_from_si", _boom)
    monkeypatch.setattr(isl.Val, "read_from_str", _boom)
    monkeypatch.setattr(isl.Set, "fix_val", _boom)
    monkeypatch.setattr(isl.Set, "is_empty", _boom)
    monkeypatch.setattr(isl.Set, "intersect", _boom)
    monkeypatch.setattr(isl.AstBuild, "from_context", _boom)


# {{{ 1. Module hygiene: zero heavy top-level imports


def test_isl_codegen_has_zero_heavy_top_level_imports() -> None:
    """Importing ``loopty.backends.isl_codegen`` must not pull in heavy deps."""
    code = (
        "import sys; "
        "import loopty.backends.isl_codegen as m; "
        "heavy = {'islpy', 'loopy', 'numpy', 'pymbolic', 'lanky'} & set(sys.modules); "
        "assert not heavy, f'heavy top-level imports: {sorted(heavy)}'; "
        "assert hasattr(m, 'compile_isl_set_predicate'); "
        "assert hasattr(m, 'compile_int_expr')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# }}}


# {{{ 2. compile_isl_set_predicate & .to_c_expr() vs live ISL oracle


def test_compile_isl_set_predicate_noop_and_empty_fast_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No-op fast paths (universe, extents subset, empty) return constant predicates."""
    univ = isl.Set("[n, m] -> { : }")
    pred_u = compile_isl_set_predicate(univ, non_negative_params=True)
    assert isinstance(pred_u, CompiledPredicate)
    assert pred_u.is_always_true is True
    assert pred_u.is_always_false is False
    assert pred_u.param_names == frozenset()
    assert pred_u.to_c_expr() == "1"

    nonneg = isl.Set("[n, m] -> { : n >= 0 and m >= 0 }")
    pred_nn = compile_isl_set_predicate(nonneg, non_negative_params=True)
    assert pred_nn.is_always_true is True
    assert pred_nn.param_names == frozenset()
    assert pred_nn.to_c_expr() == "1"

    # With non_negative_params=False, negative inputs MUST be rejected!
    pred_full = compile_isl_set_predicate(nonneg, non_negative_params=False)
    assert pred_full.is_always_true is False
    assert pred_full.param_names == frozenset({"n", "m"})

    empty = isl.Set("[n] -> { : false }")
    pred_e = compile_isl_set_predicate(empty, non_negative_params=True)
    assert pred_e.is_always_false is True
    assert pred_e.to_c_expr() == "0"

    neg_only = isl.Set("[n] -> { : n < 0 }")
    pred_neg = compile_isl_set_predicate(neg_only, non_negative_params=True)
    assert pred_neg.is_always_false is True
    assert pred_neg.to_c_expr() == "0"

    # BasicSet and set-with-set-dims are accepted and projected onto params.
    bset = isl.BasicSet("[n] -> { [i] : 0 <= i < n }")
    pred_b = compile_isl_set_predicate(bset, non_negative_params=True)
    assert pred_b.is_fallback is False
    assert "n" in pred_b.to_c_expr()

    _arm_isl_and_eval_tripwire(monkeypatch)
    assert pred_u({}) is True
    assert pred_nn({"n": 0, "m": 0}) is True
    assert pred_nn({"n": 100, "m": 42}) is True
    assert pred_full({"n": 0, "m": 0}) is True
    assert pred_full({"n": -1, "m": 0}) is False
    assert pred_full({"n": 0, "m": -3}) is False
    assert pred_e({"n": 5}) is False
    assert pred_neg({"n": 0}) is False
    assert pred_b({"n": 0}) is False
    assert pred_b({"n": 1}) is True
    assert pred_b({"n": 64}) is True


_ORACLE_CASES: list[tuple[str, bool, list[dict[str, int]]]] = [
    # Modular constraints
    (
        "[n] -> { : n >= 1 and n mod 16 = 0 }",
        True,
        [{"n": v} for v in (0, 1, 15, 16, 17, 31, 32, 48, 64, 100)],
    ),
    (
        "[n] -> { : exists k : n = 3*k + 1 and n >= -8 and n <= 20 }",
        False,
        [{"n": v} for v in range(-10, 23)],
    ),
    # Inequalities: 1 <= seq_len <= max_seq
    (
        "[seq_len, max_seq] -> { : 1 <= seq_len <= max_seq }",
        True,
        [
            {"seq_len": s, "max_seq": m}
            for s in (0, 1, 2, 16, 32, 64, 100)
            for m in (0, 1, 16, 32, 64, 128)
        ],
    ),
    # Disjunctions + modular congruences
    (
        "[n, m] -> { : (n >= 1 and n <= 32) or (n >= 64 and n <= m and n mod 8 = 0) }",
        True,
        [
            {"n": n, "m": m}
            for n in (0, 1, 16, 32, 33, 63, 64, 68, 72, 80, 96)
            for m in (0, 32, 64, 72, 80, 128)
        ],
    ),
    # Floor division (fdiv_q)
    (
        "[n, m] -> { : m = floor(n / 3) + floor((n + 1) / 2) }",
        False,
        [{"n": n, "m": m} for n in range(-7, 13) for m in range(-6, 12)],
    ),
    # Floor & ceil divisions
    (
        "[n, m] -> { : floor(n / 4) >= 2 and ceil(m / 3) <= 10 and n <= m }",
        True,
        [
            {"n": n, "m": m}
            for n in (0, 4, 7, 8, 9, 16, 28, 30, 31)
            for m in (0, 7, 8, 28, 30, 31, 33)
        ],
    ),
    # pdiv_r (remainder comparison across signed domain)
    (
        "[n, m] -> { : (n mod 5) <= (m mod 3) and "
        "n >= -10 and n <= 10 and m >= -10 and m <= 10 }",
        False,
        [{"n": n, "m": m} for n in range(-11, 12, 2) for m in range(-11, 12, 2)],
    ),
    # zdiv_r (existential lattice divisibility)
    (
        "[n, m] -> { : exists a, b : n = 3*a + 5*b and "
        "a >= 0 and b >= 0 and n <= 30 and m = a }",
        False,
        [{"n": n, "m": m} for n in range(-2, 32, 3) for m in range(-1, 11)],
    ),
    # Min/max constraints
    (
        "[n, m] -> { : n >= -6 and (n + 2) mod 3 = 0 and n <= min(m, 40) }",
        False,
        [
            {"n": n, "m": m}
            for n in (-7, -6, -5, -2, 0, 1, 4, 7, 37, 40, 43)
            for m in (-4, 0, 10, 38, 40, 50)
        ],
    ),
    # No-op fast path (extents subset of assumed)
    (
        "[n, m] -> { : n >= 0 and m >= 0 }",
        True,
        [{"n": n, "m": m} for n in (0, 1, 16, 100) for m in (0, 1, 16, 100)],
    ),
]


@pytest.mark.parametrize(("set_str", "non_neg", "points"), _ORACLE_CASES)
def test_compile_isl_set_predicate_matches_isl_oracle_exhaustively(
    monkeypatch: pytest.MonkeyPatch,
    set_str: str,
    non_neg: bool,
    points: list[dict[str, int]],
) -> None:
    """Compiled bytecode predicate matches live ISL oracle across every point."""
    isl_set = isl.Set(set_str).params()
    expected = [_isl_oracle_allows(isl_set, pt) for pt in points]

    pred = compile_isl_set_predicate(isl_set, non_negative_params=non_neg)
    assert pred.is_fallback is False
    c_expr = pred.to_c_expr()
    assert isinstance(c_expr, str) and len(c_expr) > 0

    _arm_isl_and_eval_tripwire(monkeypatch)
    for pt, want in zip(points, expected, strict=True):
        got = pred(pt)
        assert isinstance(got, bool)
        assert got is want, f"mismatch for {set_str} at {pt}: got={got}, want={want}"


def test_to_c_expr_compiles_as_valid_c99_and_matches_oracle(tmp_path: Path) -> None:
    """C99 expressions from ``.to_c_expr()`` compile cleanly and agree with ISL."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C99 compiler available")

    specs = [
        ("p_mod", "[n, m] -> { : n >= 1 and n mod 16 = 0 }", True),
        ("p_ineq", "[n, m] -> { : 1 <= n and n <= m }", True),
        (
            "p_disj",
            "[n, m] -> { : (n >= 1 and n <= 32) or "
            "(n >= 64 and n <= m and n mod 8 = 0) }",
            True,
        ),
        (
            "p_fdiv",
            "[n, m] -> { : m = floor(n / 3) + floor((n + 1) / 2) }",
            False,
        ),
        (
            "p_pdivr",
            "[n, m] -> { : (n mod 5) <= (m mod 3) and "
            "n >= -10 and n <= 10 and m >= -10 and m <= 10 }",
            False,
        ),
        ("p_noop", "[n, m] -> { : n >= 0 and m >= 0 }", True),
    ]

    c_lines = [
        "#include <stdint.h>",
        "static inline int64_t floord(int64_t n, int64_t d) {",
        "    int64_t q = n / d, r = n % d;",
        "    return (r != 0 && ((r < 0) != (d < 0))) ? (q - 1) : q;",
        "}",
        "static inline int64_t min(int64_t a, int64_t b) { return a < b ? a : b; }",
        "static inline int64_t max(int64_t a, int64_t b) { return a > b ? a : b; }",
    ]
    compiled_preds: list[tuple[str, CompiledPredicate, isl.Set, bool]] = []
    for fn_name, set_str, non_neg in specs:
        isl_set = isl.Set(set_str).params()
        pred = compile_isl_set_predicate(isl_set, non_negative_params=non_neg)
        compiled_preds.append((fn_name, pred, isl_set, non_neg))
        c_lines.append(
            f"int {fn_name}(int64_t n, int64_t m) "
            f"{{ return ({pred.to_c_expr()}) ? 1 : 0; }}"
        )

    c_file = tmp_path / "isl_preds.c"
    so_file = tmp_path / "isl_preds.so"
    c_file.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [cc, "-std=c99", "-O2", "-shared", "-fPIC", str(c_file), "-o", str(so_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"C99 compile failed:\n{proc.stderr}\n{c_file.read_text()}"
    )

    lib = ctypes.CDLL(str(so_file))
    for fn_name, pred, isl_set, non_neg in compiled_preds:
        c_fn = getattr(lib, fn_name)
        c_fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
        c_fn.restype = ctypes.c_int
        vals = (0, 1, 4, 8, 15, 16, 32, 33, 64, 72, 80) if non_neg else (
            -10, -5, -1, 0, 1, 2, 3, 5, 7, 10, 11
        )
        for nv in vals:
            for mv in vals:
                pt = {"n": nv, "m": mv}
                want = _isl_oracle_allows(isl_set, pt)
                assert pred(pt) is want, (fn_name, pt)
                assert bool(c_fn(nv, mv)) is want, (fn_name, pt, pred.to_c_expr())


# }}}


# {{{ 3. compile_int_expr / compile_bool_expr / compile_int_tuple / compile_launch_shape


def test_compile_int_and_bool_expr_zero_eval_expr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled pymbolic & lanky expressions match eval_expr with 0 runtime calls."""
    from lanky.ir import Abs, Extremum, FloorDiv, Remainder, Var

    import loopty.ir.expr as expr_mod

    n_p, m_p = prim.Variable("n"), prim.Variable("m")
    var_cls: Any = Var
    floordiv_cls: Any = FloorDiv
    rem_cls: Any = Remainder
    abs_cls: Any = Abs
    ext_cls: Any = Extremum
    n_l, m_l = var_cls("n"), var_cls("m")

    int_exprs: list[Any] = [
        42,
        n_p,
        (n_p + 127) // 128,
        2 * n_p + 3 * m_p - 5,
        prim.Max((n_p, m_p, 8)),
        prim.Min((n_p, m_p)),
        prim.If(prim.Comparison(n_p, ">", m_p), n_p - m_p, m_p - n_p),
        (n_p % 16) + ((m_p << 1) >> 1),
        floordiv_cls(n_l + 15, 16),
        rem_cls(n_l + m_l, 8),
        abs_cls(n_l - m_l),
        ext_cls("max", (n_l, m_l)),
    ]
    call_abs_expr = prim.Call(prim.Variable("abs"), (n_p - m_p,))
    bool_exprs = [
        True,
        False,
        prim.Comparison(n_p, ">=", 1),
        prim.LogicalAnd((
            prim.Comparison(n_p, ">=", 1),
            prim.Comparison(n_p, "<=", m_p),
            prim.Comparison(n_p % 16, "==", 0),
        )),
        prim.LogicalOr((
            prim.Comparison(n_p, "<=", 32),
            prim.Comparison(m_p, ">=", 64),
        )),
    ]

    points = [
        {"n": nv, "m": mv}
        for nv in (0, 1, 16, 33, 64, 129)
        for mv in (1, 16, 64, 128)
    ]
    expected_int = [
        [int(expr_mod.eval_expr(e, pt)) for pt in points] for e in int_exprs
    ]
    expected_bool = [
        [bool(expr_mod.eval_expr(e, pt)) for pt in points] for e in bool_exprs
    ]

    compiled_ints = [compile_int_expr(e, ("n", "m")) for e in int_exprs]
    compiled_call_abs = compile_int_expr(call_abs_expr, ("n", "m"))
    compiled_bools = [compile_bool_expr(e, ("n", "m")) for e in bool_exprs]
    compiled_tup = compile_int_tuple(((n_p + 127) // 128, m_p, 16))
    compiled_launch = compile_launch_shape(((n_p + 127) // 128,), (128,))

    _arm_isl_and_eval_tripwire(monkeypatch)

    for int_fn, int_wants in zip(compiled_ints, expected_int, strict=True):
        for pt, int_want in zip(points, int_wants, strict=True):
            assert int_fn(pt) == int_want

    for pt in points:
        assert compiled_call_abs(pt) == abs(pt["n"] - pt["m"])

    for bool_fn, bool_wants in zip(compiled_bools, expected_bool, strict=True):
        for pt, bool_want in zip(points, bool_wants, strict=True):
            assert bool_fn(pt) is bool_want

    for pt in points:
        assert compiled_tup(pt) == ((pt["n"] + 127) // 128, pt["m"], 16)
        assert compiled_launch(pt) == (((pt["n"] + 127) // 128, 1, 1), (128, 1, 1))


# }}}


# {{{ 4. Runtime ISL & eval_expr tripwires on BOTH CudaKernel AND Compiled


def _make_cuda_seq_kernel() -> Any:
    import loopy as lp

    from loopty.backends.cuda import CudaTarget

    knl = lp.make_kernel(
        "[seq_len, max_seq] -> {[i]: 0 <= i < seq_len}",
        "y[i] = x[i]",
        [
            lp.GlobalArg("x", np.float16, shape=("seq_len",)),
            lp.GlobalArg("y", np.float16, shape=("seq_len",)),
            lp.ValueArg("seq_len", np.int32),
            lp.ValueArg("max_seq", np.int32),
        ],
        assumptions="seq_len >= 1 and seq_len <= max_seq",
        target=CudaTarget("sm_90"),
        lang_version=(2018, 2),
        name="cuda_seq_copy",
    )
    return lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")


def test_cuda_kernel_zero_isl_across_100_unseen_seq_lens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CudaKernel runs 100 unseen seq_lens (1..100) with 0 runtime ISL/eval_expr."""
    import loopty.backends.cuda.build as build_mod

    fake = Build("k", None, b"cubin", (), "", "", cached=False)
    monkeypatch.setattr(build_mod, "build_kernel", lambda t_unit, **kw: fake)

    knl = CudaKernel(_make_cuda_seq_kernel())
    assert knl._assumed_pred is not None
    assert "seq_len" in knl._assumed_compiled.to_c_expr()
    assert "max_seq" in knl._assumed_compiled.to_c_expr()

    _arm_isl_and_eval_tripwire(monkeypatch)

    for seq_len in range(1, 101):
        max_seq = seq_len + (seq_len % 7)
        x = ArrayView(1 << 20, (seq_len,), (1,), 2, "f", False, 0, dtype_name="float16")
        y = ArrayView(2 << 20, (seq_len,), (1,), 2, "f", False, 0, dtype_name="float16")
        packed = knl.pack({"x": x, "y": y}, {"max_seq": max_seq}, device=0)
        assert packed.sizes == {"seq_len": seq_len, "max_seq": max_seq}
        grid, block = knl.launch_shape(packed.sizes)
        assert grid == ((seq_len + 127) // 128, 1, 1)
        assert block == (128, 1, 1)

    for bad_seq, bad_max in ((0, 64), (65, 64), (101, 100)):
        x = ArrayView(1 << 20, (bad_seq,), (1,), 2, "f", False, 0, dtype_name="float16")
        y = ArrayView(2 << 20, (bad_seq,), (1,), 2, "f", False, 0, dtype_name="float16")
        with pytest.raises(
            ValueError,
            match=rf"generated for sizes in .*max_seq = {bad_max}, seq_len = {bad_seq}",
        ):
            knl.pack({"x": x, "y": y}, {"max_seq": bad_max}, device=0)


def test_compiled_c_zero_isl_and_eval_expr_across_100_unseen_seq_lens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled(target='c') runs 100 unseen seq_lens (1..100) with 0 ISL/eval_expr."""
    seq_len, max_seq = dims("seq_len max_seq")

    @kernel
    def seq_scale(
        x: Arr[Fin[seq_len], Real],
        y: Arr[Fin[seq_len], Real],
        mask: Arr[Fin[max_seq], Real],
    ):
        require(seq_len >= 1, seq_len <= max_seq)
        for i in x.dom:
            y[i] = x[i] * mask[i]

    comp = Schedule(seq_scale, target="c").assume(seq_scale.seq_len <= 1024).compiled()

    _arm_isl_and_eval_tripwire(monkeypatch)

    # 100 distinct unseen dynamic sizes: seq_len = 1..100
    for sl in range(1, 101):
        ms = sl + (sl % 5)
        x = np.arange(1, sl + 1, dtype=np.float64)
        y = np.zeros(sl, dtype=np.float64)
        mask = np.full(ms, 2.5, dtype=np.float64)
        out = comp(x=x, y=y, mask=mask)
        assert out["y"][0] == pytest.approx(2.5)
        assert out["y"][-1] == pytest.approx(2.5 * sl)

    # Invalid unseen sizes raise exact ValueError with 0 runtime ISL/eval_expr!
    with pytest.raises(ValueError, match=r"seq_scale needs seq_len >= 1.*seq_len = 0"):
        comp(
            x=np.zeros(0, dtype=np.float64),
            y=np.zeros(0, dtype=np.float64),
            mask=np.zeros(10, dtype=np.float64),
        )
    with pytest.raises(
        ValueError,
        match=r"seq_scale needs seq_len <= max_seq.*max_seq = 10, seq_len = 12",
    ):
        comp(
            x=np.zeros(12, dtype=np.float64),
            y=np.zeros(12, dtype=np.float64),
            mask=np.zeros(10, dtype=np.float64),
        )
    with pytest.raises(
        ValueError, match=r"assumes seq_len <= 1024.*seq_len = 1025"
    ):
        comp(
            x=np.zeros(1025, dtype=np.float64),
            y=np.zeros(1025, dtype=np.float64),
            mask=np.zeros(1025, dtype=np.float64),
        )


def test_compiled_c_empty_launch_and_modular_constraints_zero_isl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty-launch detection and modular require() run with 0 runtime ISL calls."""
    (n,) = dims("n")

    @kernel
    def maybe_empty(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = x[i] + 1.0

    @kernel
    def mod16_kernel(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        require(n >= 1, n % 16 == 0)
        for i in x.dom:
            y[i] = 3.0 * x[i]

    comp_empty = Schedule(maybe_empty, target="c").compiled()
    comp_mod = Schedule(mod16_kernel, target="c").compiled()

    _arm_isl_and_eval_tripwire(monkeypatch)

    # Empty launch (n = 0) and non-empty launches (n = 1..20) all use zero ISL.
    out0 = comp_empty(x=np.zeros(0, dtype=np.float64), y=np.zeros(0, dtype=np.float64))
    assert out0["y"].shape == (0,)
    for nv in range(1, 21):
        x = np.ones(nv, dtype=np.float64)
        y = np.zeros(nv, dtype=np.float64)
        out = comp_empty(x=x, y=y)
        assert float(out["y"][0]) == 2.0

    # Modular kernel accepts multiples of 16 and refuses non-multiples with zero ISL.
    for step in range(1, 11):
        nv = step * 16
        out = comp_mod(
            x=np.ones(nv, dtype=np.float64), y=np.zeros(nv, dtype=np.float64)
        )
        assert float(out["y"][-1]) == 3.0
    for bad_n in (1, 15, 17, 31):
        with pytest.raises(
            ValueError, match=rf"mod16_kernel needs n % 16 == 0.*n = {bad_n}"
        ):
            comp_mod(
                x=np.ones(bad_n, dtype=np.float64),
                y=np.zeros(bad_n, dtype=np.float64),
            )


def test_compiled_opencl_zero_isl_across_100_unseen_seq_lens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled(target='opencl') runs 100 unseen seq_lens with 0 ISL/eval_expr."""
    cl = pytest.importorskip("pyopencl")
    cla = pytest.importorskip("pyopencl.array")
    try:
        ctx = cl.create_some_context(interactive=False)
        queue = cl.CommandQueue(ctx)
    except Exception:  # noqa: BLE001
        pytest.skip("no usable OpenCL device available")

    seq_len, max_seq = dims("seq_len max_seq")

    @kernel
    def ocl_scale(
        x: Arr[Fin[seq_len], Real],
        y: Arr[Fin[seq_len], Real],
        mask: Arr[Fin[max_seq], Real],
    ):
        require(seq_len >= 1, seq_len <= max_seq)
        for i in x.dom:
            y[i] = x[i] * mask[i]

    comp = (
        Schedule(ocl_scale, target="opencl")
        .assume(ocl_scale.seq_len <= 1024)
        .compiled(queue)
    )

    _arm_isl_and_eval_tripwire(monkeypatch)

    for sl in range(1, 101):
        ms = sl + (sl % 5)
        x_dev = cla.to_device(queue, np.arange(1, sl + 1, dtype=np.float64))
        y_dev = cla.zeros(queue, sl, dtype=np.float64)
        m_dev = cla.to_device(queue, np.full(ms, 2.0, dtype=np.float64))
        out = comp(x=x_dev, y=y_dev, mask=m_dev)
        host_y = out["y"].get()
        assert host_y[0] == pytest.approx(2.0)
        assert host_y[-1] == pytest.approx(2.0 * sl)

    with pytest.raises(
        ValueError,
        match=r"ocl_scale needs seq_len <= max_seq.*max_seq = 8, seq_len = 12",
    ):
        comp(
            x=cla.zeros(queue, 12, dtype=np.float64),
            y=cla.zeros(queue, 12, dtype=np.float64),
            mask=cla.zeros(queue, 8, dtype=np.float64),
        )


# }}}
