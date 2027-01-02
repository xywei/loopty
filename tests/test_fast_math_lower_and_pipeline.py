"""Tests for WS-3: CUDA fast exp2 lowering, host C pipeline fast_math flags,
and ``loopty.pipeline`` modularization.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import (
    Arr,
    MathPolicy,
    dims,
    kernel,
    math_policy_for,
    reduce_max,
    reduce_sum,
)
from loopty.backends.fast_math import c_compiler_flags
from loopty.backends.lower import _CudaFastExp2, _RealExp2, lower_generic
from loopty.math import exp, exp2
from loopty.pipeline import BufferSpec, _host_c_math_flags
from loopty.pipeline.arena import Pipeline, Stage, compile_pipeline
from loopty.verify.isl_reading import declining

lp = pytest.importorskip("loopy")

M, K, N = dims("M K N")


# {{{ Test kernels


@kernel
def _exp2_approx_f32(
    x: Arr[N, np.float32],
    y: Arr[N, np.float32],
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def _exp2_exact_f32(
    x: Arr[N, Real.exact],
    y: Arr[N, Real.exact],
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def _exp2_reassoc_f32(
    x: Arr[N, Real.reassoc],
    y: Arr[N, Real.reassoc],
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def _row_max_f32(
    x: Arr[M, K, np.float32],
    m: Arr[M, np.float32],
):
    for i in m.dom:
        if x.dom[i].size > 0:
            m[i] = reduce_max(x[i, j] for j in x.dom[i])


@kernel
def _row_exp_shifted_f32(
    x: Arr[M, K, np.float32],
    m: Arr[M, np.float32],
    e: Arr[M, K, np.float32],
):
    for i, j in e.dom:
        e[i, j] = exp(x[i, j] - m[i])


@kernel
def _row_normalize_f32(
    e: Arr[M, K, np.float32],
    out: Arr[M, K, np.float32],
):
    for i in e.dom:
        denom = reduce_sum(e[i, j] for j in e.dom[i])
        for k in out.dom[i]:
            out[i, k] = e[i, k] / denom


# }}}


# {{{ 1. CUDA _CudaFastExp2 lowering respects effective_fast_math


def _exp2f_callable(lowering) -> object:
    return lowering.kernel.callables_table["exp2f"]


@pytest.mark.parametrize("target", ["cuda", "cuda:sm_80", "cuda:sm_90a"])
def test_cuda_math_policy_fast_transcendentals_selects_cuda_fast_exp2(
    target: str,
) -> None:
    """MathPolicy(fast_transcendentals=True) selects _CudaFastExp2 even when
    raw fast_math=False.
    """
    approx_pol = MathPolicy(
        exactness="approx",
        target="cuda",
        allow_fma=True,
        fast_transcendentals=True,
        max_ulp_bound=4.0,
    )
    low = lower_generic(_exp2_approx_f32.term, target=target, math_policy=approx_pol)
    assert isinstance(_exp2f_callable(low), _CudaFastExp2)
    with declining():
        code = lp.generate_code_v2(low.kernel).device_code()
    assert "exp2f(" in code

    # Reassoc policy explicitly opting into fast_transcendentals=True also selects it.
    custom_pol = MathPolicy(
        exactness="reassoc",
        target="cuda",
        allow_fma=True,
        fast_transcendentals=True,
        max_ulp_bound=1.0,
    )
    low_custom = lower_generic(
        _exp2_approx_f32.term, target=target, math_policy=custom_pol
    )
    assert isinstance(_exp2f_callable(low_custom), _CudaFastExp2)


def test_cuda_fast_math_respects_effective_fast_math_gating() -> None:
    """_CudaFastExp2 is gated by effective_fast_math, never raw fast_math."""
    # Approx kernel with fast_math=True -> _CudaFastExp2
    low_ap = lower_generic(_exp2_approx_f32.term, target="cuda:sm_80", fast_math=True)
    assert isinstance(_exp2f_callable(low_ap), _CudaFastExp2)

    # Approx kernel with fast_math=False and no math_policy -> _RealExp2 (not fast)
    low_default = lower_generic(
        _exp2_approx_f32.term, target="cuda:sm_80", fast_math=False
    )
    assert type(_exp2f_callable(low_default)) is _RealExp2

    # Approx kernel with fast_math=True overridden by fast_transcendentals=False policy
    # -> effective_fast_math is False -> stays _RealExp2
    no_fast_pol = MathPolicy(
        exactness="reassoc",
        target="cuda",
        allow_fma=True,
        fast_transcendentals=False,
        max_ulp_bound=1.0,
    )
    low_override = lower_generic(
        _exp2_approx_f32.term,
        target="cuda:sm_80",
        fast_math=True,
        math_policy=no_fast_pol,
    )
    assert type(_exp2f_callable(low_override)) is _RealExp2

    # Exact kernel NEVER selects _CudaFastExp2, even with fast_math or approx policy
    approx_pol = math_policy_for("approx", target="cuda")
    for kwargs in ({"fast_math": True}, {"math_policy": approx_pol}):
        low_ex = lower_generic(_exp2_exact_f32.term, target="cuda:sm_80", **kwargs)
        assert type(_exp2f_callable(low_ex)) is _RealExp2

    # Reassoc kernel with fast_math=True has base_policy.fast_transcendentals == False
    # -> stays _RealExp2
    low_re = lower_generic(_exp2_reassoc_f32.term, target="cuda:sm_80", fast_math=True)
    assert type(_exp2f_callable(low_re)) is _RealExp2

    # Reassoc kernel with explicit approx MathPolicy(fast_transcendentals=True)
    # -> effective_fast_math is True -> selects _CudaFastExp2
    low_re_opt = lower_generic(
        _exp2_reassoc_f32.term, target="cuda:sm_80", math_policy=approx_pol
    )
    assert isinstance(_exp2f_callable(low_re_opt), _CudaFastExp2)


# }}}


# {{{ 2. Host C compile_pipeline uses loopty.backends.fast_math.c_compiler_flags(...)


def _make_softmax_pipeline(name: str = "softmax_pipe") -> Pipeline:
    return Pipeline(
        name=name,
        stages=[
            Stage(_row_max_f32, {"x": "x", "m": "m"}, name="row_max"),
            Stage(
                _row_exp_shifted_f32,
                {"x": "x", "m": "m", "e": "e"},
                name="row_exp",
            ),
            Stage(_row_normalize_f32, {"e": "e", "out": "out"}, name="row_norm"),
        ],
        inputs=[BufferSpec("x", ("M", "K"), np.float32)],
        outputs=[BufferSpec("out", ("M", "K"), np.float32)],
    )


def test_host_c_math_flags_delegate_to_c_compiler_flags() -> None:
    assert _host_c_math_flags(fast_math=False) == c_compiler_flags(
        math_policy_for("exact", target="c")
    )
    assert _host_c_math_flags(fast_math=False) == (
        "-fno-fast-math",
        "-ffp-contract=off",
    )

    assert _host_c_math_flags(fast_math=True) == c_compiler_flags(
        math_policy_for("approx", target="c")
    )
    assert _host_c_math_flags(fast_math=True) == (
        "-ffast-math",
        "-fno-finite-math-only",
    )

    reassoc_pol = math_policy_for("reassoc", target="c")
    assert _host_c_math_flags(math_policy=reassoc_pol) == ("-ffp-contract=fast",)

    with pytest.raises(TypeError, match="MathPolicy"):
        _host_c_math_flags(math_policy="approx")


def test_compile_pipeline_host_c_passes_c_compiler_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify the exact cc invocation uses c_compiler_flags (never raw -ffast-math)."""
    import tempfile

    import loopty.pipeline.arena as arena_mod

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "loopty_cache"))

    seen_cmds: list[list[str]] = []
    real_run = subprocess.run

    def _spy_run(cmd, *args, **kwargs):
        seen_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(arena_mod.subprocess, "run", _spy_run)

    pipe = _make_softmax_pipeline("softmax_flag_probe")
    try:
        compile_pipeline(pipe, target="c", fast_math=True)
        compile_pipeline(pipe, target="c", fast_math=False)
        compile_pipeline(
            pipe, target="c", math_policy=math_policy_for("reassoc", target="c")
        )
    except RuntimeError as exc:  # pragma: no cover - depends on local C toolchain
        if "no C compiler" in str(exc):
            pytest.skip(str(exc))
        raise

    assert len(seen_cmds) == 3

    fast_cmd, exact_cmd, reassoc_cmd = seen_cmds
    assert "-ffast-math" in fast_cmd
    assert "-fno-finite-math-only" in fast_cmd
    assert fast_cmd.index("-ffast-math") < fast_cmd.index("-fno-finite-math-only")

    assert "-fno-fast-math" in exact_cmd
    assert "-ffp-contract=off" in exact_cmd
    assert "-ffast-math" not in exact_cmd

    assert "-ffp-contract=fast" in reassoc_cmd
    assert "-ffast-math" not in reassoc_cmd


def test_compile_pipeline_host_c_fast_math_preserves_inf_and_nan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Host C pipeline with fast_math=True preserves -INFINITY and NaN semantics."""
    import tempfile

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "loopty_cache"))

    pipe = _make_softmax_pipeline("softmax_inf_nan_safe")
    try:
        compiled = compile_pipeline(pipe, target="c", fast_math=True)
    except RuntimeError as exc:  # pragma: no cover - depends on local C toolchain
        if "no C compiler" in str(exc):
            pytest.skip(str(exc))
        raise

    x = np.array(
        [
            [-1000.0, -500.0, -10.0, -10.0],
            [-np.inf, -np.inf, 0.0, -1.0],
            [np.nan, 1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )
    out = np.zeros_like(x)
    compiled(x=x, out=out)

    # Row 0: large negative values do not underflow to NaN
    r0 = np.exp(x[0] - np.max(x[0]))
    r0 = (r0 / np.sum(r0)).astype(np.float32)
    np.testing.assert_allclose(out[0], r0, rtol=1e-5, atol=1e-6)

    # Row 1: masked -inf entries yield 0.0, remaining entries sum to 1.0
    r1 = np.exp(x[1] - np.max(x[1]))
    r1 = (r1 / np.sum(r1)).astype(np.float32)
    assert out[1, 0] == 0.0
    assert out[1, 1] == 0.0
    np.testing.assert_allclose(out[1], r1, rtol=1e-5, atol=1e-6)

    # Row 2: NaN is preserved (not silently dropped by -ffinite-math-only)
    assert np.isnan(out[2, 0])


# }}}


# {{{ 3. pipeline.py modularization, facade compatibility, and lazy import boundary


def test_pipeline_modularization_and_facade_identity() -> None:
    import loopty.pipeline as facade
    import loopty.pipeline.arena as arena_mod
    import loopty.pipeline.conditioning as conditioning_mod
    import loopty.pipeline.cost_partition as cost_partition_mod
    import loopty.pipeline.native_drivers as native_drivers_mod
    import loopty.pipeline.protocol as protocol_mod
    import loopty.pipeline.slicing as slicing_mod
    import loopty.pipeline.wasm_driver as wasm_driver_mod

    # Clean subsystem split: all facade __all__ symbols come from protocol,
    # arena, conditioning, cost_partition, slicing, wasm_driver, or native_drivers
    subsystems = (
        ("protocol", protocol_mod),
        ("arena", arena_mod),
        ("conditioning", conditioning_mod),
        ("cost_partition", cost_partition_mod),
        ("slicing", slicing_mod),
        ("wasm_driver", wasm_driver_mod),
        ("native_drivers", native_drivers_mod),
    )
    sets = [set(mod.__all__) for _name, mod in subsystems]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    retired_public = {
        "Pipeline",
        "Stage",
        "LoopStage",
        "pipeline_from_program",
        "compile_pipeline",
        "emit_pipeline_c",
    }
    assert set(facade.__all__) == set().union(*sets) - retired_public
    assert not (set(facade.__all__) & retired_public)

    for _name, mod in subsystems:
        for sym in mod.__all__:
            if sym in retired_public:
                continue
            assert getattr(facade, sym) is getattr(mod, sym)

    # Private helpers imported by budget.py and internal callers remain re-exported
    for private_name in (
        "_eval_dim_expr",
        "_binding_target",
        "_estimate_term_work",
        "_estimate_domain_points",
        "_host_c_math_flags",
        "_theorem_path",
    ):
        assert hasattr(facade, private_name), private_name

    # _theorem_path still resolves to src/loopty/proofs/pipeline_protocol.py
    theorem_path = facade._theorem_path()
    assert theorem_path.exists()
    assert theorem_path.name == "pipeline_protocol.py"
    assert theorem_path.parent.name == "proofs"


def test_ast_all_pipeline_imports_resolve() -> None:
    """AST-verify every ``from loopty.pipeline import ...`` across repo trees."""
    import loopty.pipeline as facade

    repo_root = Path(__file__).resolve().parent.parent
    checked = 0
    missing: list[str] = []
    for dirname in ("src", "tests", "examples"):
        root = repo_root / dirname
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "loopty.pipeline"
                ):
                    for alias in node.names:
                        checked += 1
                        if not hasattr(facade, alias.name):
                            missing.append(f"{path}:{node.lineno}: {alias.name}")
    assert checked > 0
    assert not missing, missing


def test_import_loopty_remains_lazy_after_pipeline_split() -> None:
    probe = """import sys
import loopty
forbidden = (
    "loopty.pipeline",
    "loopty.pipeline",
    "loopty.pipeline.protocol",
    "loopty.pipeline.arena",
    "islpy",
    "loopy",
    "pyopencl",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
