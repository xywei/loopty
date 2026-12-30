"""Tests for ``loopty.stdlib.llm`` verified LLM inference kernel primitives.

Verifies:
- Lazy import hygiene (importing ``loopty.stdlib.llm`` or ``loopty.stdlib``
  does not load ``loopy``, ``islpy``, ``numpy``, ``pyopencl``, or ``lanky``).
- Zero ``DeprecationWarning``s, zero ``Scratch`` params (body-local ``Arr[...]``
  only), and top-level ``len(loopty.__all__) <= 100``.
- ``0 REFUTED`` obligations under ``IslOracle()`` on every kernel.
- ``0`` ``lint_numerics`` catastrophic-cancellation findings on every kernel.
- Exact numerical parity vs independent NumPy references across:
  - Python spec execution,
  - ``compile()`` (Loopy C),
  - ``compile(backend="lir")`` (LIR C99), and
  - checked ``schedule_*(..., target="c")`` compiled execution,
  using non-zero sentinel output buffers, dtype polymorphism (``float32`` and
  ``float64``), GQA ``n_q_heads=8, n_kv_heads=2``, multi-block paged KV caches,
  and non-contiguous ``pos_ids``, ``block_tables``, and ``expert_ids``.
- CUDA C++ codegen verification (codegen-tested, no live GPU required) for
  ``CudaTarget("sm_100a")``, ``CudaTarget("sm_90a")``, and ``"cuda:sm_80"``.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

import loopty
from loopty import IslOracle, Schedule, decided_facts, emit_code, facts_for
from loopty.backends.cuda import CudaTarget
from loopty.stdlib import llm
from loopty.verify.numeric_lint import lint_numerics

ALL_LLM_KERNELS = (
    "rms_norm",
    "fused_residual_rms_norm",
    "rope_apply",
    "swiglu",
    "paged_gqa_decode",
    "moe_grouped_gemm",
    "splitk_gemv",
)

ALL_LLM_SCHEDULES = (
    "schedule_rms_norm",
    "schedule_rope_apply",
    "schedule_swiglu",
    "schedule_paged_gqa_decode",
    "schedule_moe_grouped_gemm",
    "schedule_splitk_gemv",
)

_SENTINEL = 123.456


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in sys.path if p]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _compile_sched_c(sched: Schedule):
    ok, reason = sched.buildable
    assert ok, f"Schedule for {sched.source} not buildable: {reason}"
    return sched.compiled()


# ---------------------------------------------------------------------------
# 1. Lazy import hygiene, deprecation-freedom, and API boundary checks
# ---------------------------------------------------------------------------


def test_lazy_import_hygiene():
    """Importing ``loopty.stdlib.llm`` must not import heavy scientific deps."""
    code = (
        "import sys\n"
        "import loopty.stdlib as stdlib\n"
        "assert 'loopty.stdlib.llm' not in sys.modules\n"
        "import loopty.stdlib.llm as llm\n"
        "assert stdlib.llm is llm\n"
        "heavy = ('numpy', 'loopy', 'islpy', 'pyopencl', 'lanky')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy top-level imports: {loaded}'\n"
        "assert 'rms_norm' in dir(llm)\n"
        "assert 'paged_gqa_decode' in llm.__all__\n"
        "assert 'schedule_paged_gqa_decode' in llm.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_zero_deprecation_warnings_on_import_and_trace():
    """Accessing and tracing every kernel in ``stdlib.llm`` emits 0 warnings."""
    code = (
        "import loopty.stdlib.llm as llm\n"
        "for name in llm.__all__:\n"
        "    if name.startswith('schedule_'):\n"
        "        continue\n"
        "    obj = getattr(llm, name)\n"
        "    _ = obj.term\n"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_top_level_all_cap_preserved():
    assert len(loopty.__all__) <= 100


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = llm.nonexistent_llm_kernel_xyz


@pytest.mark.parametrize("name", ALL_LLM_KERNELS)
def test_body_local_temporaries_zero_scratch_params(name: str):
    """Every kernel uses body-local ``Arr[...]`` only (zero ``Scratch`` params)."""
    knl = getattr(llm, name)
    sig_params = set(inspect.signature(knl.fn).parameters)
    assert set(knl.scratch) == set(knl.local_types)
    for local_name in knl.scratch:
        assert local_name not in sig_params
    for param_name, ann in knl.annotations.items():
        assert "Scratch" not in str(ann), f"{name}.{param_name} uses deprecated Scratch"


# ---------------------------------------------------------------------------
# 2. Formal verification (0 REFUTED ISL) & numerical cancellation lint (0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_LLM_KERNELS)
def test_isl_oracle_zero_refuted(name: str):
    knl = getattr(llm, name)
    oracle = IslOracle()
    claims = facts_for(knl.term)
    assert len(claims) > 0, f"{name} produced no formal claims"
    oracle_facts = [oracle.establish(c) for c in claims]
    refuted = [f for f in oracle_facts if f.status.name == "REFUTED"]
    assert not refuted, f"{name} had REFUTED IslOracle obligations: {refuted}"

    decided = decided_facts(knl.term)
    non_decided = [f for f in decided if f.status.name != "DECIDED"]
    assert not non_decided, f"{name} had non-DECIDED obligations: {non_decided}"


@pytest.mark.parametrize("name", ALL_LLM_KERNELS)
def test_lint_numerics_zero_cancellation_findings(name: str):
    knl = getattr(llm, name)
    report = lint_numerics(knl)
    assert report.passed, f"{name} failed lint_numerics:\n{report.summary()}"
    assert len(report.findings) == 0


# ---------------------------------------------------------------------------
# 3. Exact parity across Python spec, Loopy C, LIR C99, and scheduled C
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nt,d", [(5, 13), (8, 64)])
def test_rms_norm_parity_all_backends(dtype, nt: int, d: int):
    rng = np.random.default_rng(1000 + nt * 17 + d)
    x = rng.standard_normal((nt, d)).astype(dtype)
    x[0, :] = dtype(0.0)  # zero-row stability check
    weight = rng.standard_normal((d,)).astype(dtype)
    eps = dtype(1e-5)

    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-5)
    ref = ((x.astype(np.float64) / rms) * weight.astype(np.float64)[None, :]).astype(
        dtype
    )
    tol = 1e-5 if dtype is np.float32 else 1e-12

    out_py = np.full((nt, d), _SENTINEL, dtype=dtype)
    llm.rms_norm(x, weight, eps, out_py)
    np.testing.assert_allclose(out_py, ref, atol=tol, rtol=tol)

    out_c = np.full((nt, d), _SENTINEL, dtype=dtype)
    llm.rms_norm[dtype].compile()(x=x, weight=weight, eps=eps, out=out_c)
    np.testing.assert_allclose(out_c, ref, atol=tol, rtol=tol)

    out_lir = np.full((nt, d), _SENTINEL, dtype=dtype)
    llm.rms_norm[dtype].compile(backend="lir")(x=x, weight=weight, eps=eps, out=out_lir)
    np.testing.assert_allclose(out_lir, ref, atol=tol, rtol=tol)

    out_sched = np.full((nt, d), _SENTINEL, dtype=dtype)
    _compile_sched_c(llm.schedule_rms_norm(llm.rms_norm[dtype], target="c"))(
        x=x, weight=weight, eps=eps, out=out_sched
    )
    np.testing.assert_allclose(out_sched, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("nt,d", [(4, 15), (9, 64)])
def test_fused_residual_rms_norm_parity_all_backends(nt: int, d: int):
    rng = np.random.default_rng(2000 + nt * 19 + d)
    x = rng.standard_normal((nt, d)).astype(np.float32)
    residual = rng.standard_normal((nt, d)).astype(np.float32)
    weight = rng.standard_normal((d,)).astype(np.float32)
    eps = np.float32(1e-5)

    ref_h = (x + residual).astype(np.float32)
    rms = np.sqrt(
        np.mean(ref_h.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-5
    )
    ref_out = (
        (ref_h.astype(np.float64) / rms) * weight.astype(np.float64)[None, :]
    ).astype(np.float32)

    h_py = np.full((nt, d), _SENTINEL, dtype=np.float32)
    out_py = np.full((nt, d), _SENTINEL, dtype=np.float32)
    llm.fused_residual_rms_norm(x, residual, weight, eps, h_py, out_py)
    np.testing.assert_allclose(h_py, ref_h, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_py, ref_out, atol=1e-5, rtol=1e-5)

    h_c = np.full((nt, d), _SENTINEL, dtype=np.float32)
    out_c = np.full((nt, d), _SENTINEL, dtype=np.float32)
    llm.fused_residual_rms_norm[np.float32].compile()(
        x=x, residual=residual, weight=weight, eps=eps, h_out=h_c, out=out_c
    )
    np.testing.assert_allclose(h_c, ref_h, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_c, ref_out, atol=1e-5, rtol=1e-5)

    h_lir = np.full((nt, d), _SENTINEL, dtype=np.float32)
    out_lir = np.full((nt, d), _SENTINEL, dtype=np.float32)
    llm.fused_residual_rms_norm[np.float32].compile(backend="lir")(
        x=x, residual=residual, weight=weight, eps=eps, h_out=h_lir, out=out_lir
    )
    np.testing.assert_allclose(h_lir, ref_h, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_lir, ref_out, atol=1e-5, rtol=1e-5)

    h_sched = np.full((nt, d), _SENTINEL, dtype=np.float32)
    out_sched = np.full((nt, d), _SENTINEL, dtype=np.float32)
    _compile_sched_c(
        llm.schedule_rms_norm(llm.fused_residual_rms_norm[np.float32], target="c")
    )(x=x, residual=residual, weight=weight, eps=eps, h_out=h_sched, out=out_sched)
    np.testing.assert_allclose(h_sched, ref_h, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_sched, ref_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "nt,nh,hd_half,max_pos,pos_list",
    [
        (6, 4, 8, 64, [17, 3, 42, 3, 0, 63]),
        (5, 8, 32, 128, [127, 19, 88, 1, 54]),
    ],
)
def test_rope_apply_parity_noncontiguous_pos_ids(
    nt: int, nh: int, hd_half: int, max_pos: int, pos_list: list[int]
):
    rng = np.random.default_rng(3000 + nt * 23 + hd_half)
    x = rng.standard_normal((nt, nh, 2 * hd_half)).astype(np.float32)
    positions = np.arange(max_pos, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(hd_half, dtype=np.float64) / hd_half))
    angles = positions * inv_freq[None, :]
    cos_cache = np.cos(angles).astype(np.float32)
    sin_cache = np.sin(angles).astype(np.float32)
    pos_ids = np.array(pos_list, dtype=np.int32)

    x_even = x[:, :, 0::2]
    x_odd = x[:, :, 1::2]
    c = cos_cache[pos_ids][:, None, :]
    s = sin_cache[pos_ids][:, None, :]
    ref = np.empty_like(x)
    ref[:, :, 0::2] = x_even * c - x_odd * s
    ref[:, :, 1::2] = x_even * s + x_odd * c

    out_py = np.full_like(x, _SENTINEL)
    llm.rope_apply(x, cos_cache, sin_cache, pos_ids, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-5, rtol=1e-5)

    out_c = np.full_like(x, _SENTINEL)
    llm.rope_apply[np.float32].compile()(
        x=x, cos_cache=cos_cache, sin_cache=sin_cache, pos_ids=pos_ids, out=out_c
    )
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    out_lir = np.full_like(x, _SENTINEL)
    llm.rope_apply[np.float32].compile(backend="lir")(
        x=x, cos_cache=cos_cache, sin_cache=sin_cache, pos_ids=pos_ids, out=out_lir
    )
    np.testing.assert_allclose(out_lir, ref, atol=1e-5, rtol=1e-5)

    out_sched = np.full_like(x, _SENTINEL)
    _compile_sched_c(llm.schedule_rope_apply(llm.rope_apply[np.float32], target="c"))(
        x=x, cos_cache=cos_cache, sin_cache=sin_cache, pos_ids=pos_ids, out=out_sched
    )
    np.testing.assert_allclose(out_sched, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nt,d", [(5, 17), (8, 64)])
def test_swiglu_parity_all_backends(nt: int, d: int):
    rng = np.random.default_rng(4000 + nt * 11 + d)
    gate = rng.uniform(-6.0, 6.0, size=(nt, d)).astype(np.float32)
    gate[0, 0] = np.float32(-60.0)  # deep negative tail (no NaN)
    gate[0, 1] = np.float32(0.0)
    up = rng.standard_normal((nt, d)).astype(np.float32)

    gate64 = gate.astype(np.float64)
    ref = ((gate64 / (1.0 + np.exp(-gate64))) * up.astype(np.float64)).astype(
        np.float32
    )

    out_py = np.full((nt, d), _SENTINEL, dtype=np.float32)
    llm.swiglu(gate, up, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-5, rtol=1e-5)

    out_c = np.full((nt, d), _SENTINEL, dtype=np.float32)
    llm.swiglu[np.float32].compile()(gate=gate, up=up, out=out_c)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    out_lir = np.full((nt, d), _SENTINEL, dtype=np.float32)
    llm.swiglu[np.float32].compile(backend="lir")(gate=gate, up=up, out=out_lir)
    np.testing.assert_allclose(out_lir, ref, atol=1e-5, rtol=1e-5)

    out_sched = np.full((nt, d), _SENTINEL, dtype=np.float32)
    _compile_sched_c(llm.schedule_swiglu(llm.swiglu[np.float32], target="c"))(
        gate=gate, up=up, out=out_sched
    )
    np.testing.assert_allclose(out_sched, ref, atol=1e-5, rtol=1e-5)


def _ref_paged_gqa_decode(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    block_tables: np.ndarray,
    seq_lens: np.ndarray,
    inv_sqrt_d: float,
) -> np.ndarray:
    bs, n_kv, g, hd = q.shape
    max_blks = block_tables.shape[1]
    ref = np.zeros((bs, n_kv, g, hd), dtype=np.float64)
    for bi in range(bs):
        seq_len = int(seq_lens[bi])
        if seq_len <= 0:
            continue
        k_seq = np.concatenate(
            [k_cache[block_tables[bi, lb]] for lb in range(max_blks)], axis=1
        )[:, :seq_len, :].astype(np.float64)
        v_seq = np.concatenate(
            [v_cache[block_tables[bi, lb]] for lb in range(max_blks)], axis=1
        )[:, :seq_len, :].astype(np.float64)
        for kv_h in range(n_kv):
            for gh in range(g):
                scores = (q[bi, kv_h, gh].astype(np.float64) @ k_seq[kv_h].T) * float(
                    inv_sqrt_d
                )
                scores = scores - scores.max()
                exps = np.exp(scores)
                probs = exps / exps.sum()
                ref[bi, kv_h, gh] = probs @ v_seq[kv_h]
    return ref.astype(q.dtype)


@pytest.mark.parametrize(
    "bs,n_kv,g,hd,num_blks,max_blks,blk_sz,bt_rows,seq_lens_list",
    [
        # Realistic GQA: n_q_heads=8, n_kv_heads=2 (g=4), multi-block non-contiguous
        # block tables, partial last block, exact block boundary, and seq_len=1.
        (
            3,
            2,
            4,
            16,
            16,
            4,
            4,
            [[11, 3, 7, 1], [14, 0, 9, 5], [15, 2, 6, 10]],
            [13, 8, 1],
        ),
        # Larger head_dim=32, block_size=8, including seq_len=0 edge case.
        (
            3,
            2,
            4,
            32,
            12,
            3,
            8,
            [[9, 2, 11], [4, 7, 0], [3, 5, 1]],
            [19, 8, 0],
        ),
    ],
)
def test_paged_gqa_decode_parity_all_backends(
    bs: int,
    n_kv: int,
    g: int,
    hd: int,
    num_blks: int,
    max_blks: int,
    blk_sz: int,
    bt_rows: list[list[int]],
    seq_lens_list: list[int],
):
    rng = np.random.default_rng(5000 + hd * 13 + blk_sz)
    # Construct from flat [bs, n_q_heads=8, hd] and reshape to [bs, n_kv=2, g=4, hd].
    n_q_heads = n_kv * g
    assert n_q_heads == 8 and n_kv == 2
    q_flat = (rng.standard_normal((bs, n_q_heads, hd)) * 4.0).astype(np.float32)
    q = q_flat.reshape(bs, n_kv, g, hd)
    k_cache = rng.standard_normal((num_blks, n_kv, blk_sz, hd)).astype(np.float32)
    v_cache = rng.standard_normal((num_blks, n_kv, blk_sz, hd)).astype(np.float32)
    block_tables = np.array(bt_rows, dtype=np.int32)
    seq_lens = np.array(seq_lens_list, dtype=np.int32)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(hd))

    ref = _ref_paged_gqa_decode(
        q, k_cache, v_cache, block_tables, seq_lens, float(inv_sqrt_d)
    )

    out_py = np.full_like(q, _SENTINEL)
    llm.paged_gqa_decode(
        q, k_cache, v_cache, block_tables, seq_lens, inv_sqrt_d, out_py
    )
    np.testing.assert_allclose(out_py, ref, atol=1e-5, rtol=1e-5)

    out_c = np.full_like(q, _SENTINEL)
    llm.paged_gqa_decode[np.float32].compile()(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        inv_sqrt_d=inv_sqrt_d,
        out=out_c,
    )
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    out_lir = np.full_like(q, _SENTINEL)
    llm.paged_gqa_decode[np.float32].compile(backend="lir")(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        inv_sqrt_d=inv_sqrt_d,
        out=out_lir,
    )
    np.testing.assert_allclose(out_lir, ref, atol=1e-5, rtol=1e-5)

    out_sched = np.full_like(q, _SENTINEL)
    _compile_sched_c(
        llm.schedule_paged_gqa_decode(llm.paged_gqa_decode[np.float32], target="c")
    )(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        inv_sqrt_d=inv_sqrt_d,
        out=out_sched,
    )
    np.testing.assert_allclose(out_sched, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "nt,n_exp,m,k,exp_list",
    [
        (7, 4, 19, 13, [3, 0, 2, 3, 1, 0, 2]),
        (12, 8, 32, 24, [7, 2, 5, 0, 7, 1, 4, 3, 6, 2, 0, 5]),
    ],
)
def test_moe_grouped_gemm_parity_all_backends(
    nt: int, n_exp: int, m: int, k: int, exp_list: list[int]
):
    rng = np.random.default_rng(6000 + nt * 17 + m)
    x = rng.standard_normal((nt, k)).astype(np.float32)
    w = rng.standard_normal((n_exp, m, k)).astype(np.float32)
    expert_ids = np.array(exp_list, dtype=np.int32)

    ref = np.einsum(
        "tk,tmk->tm",
        x.astype(np.float64),
        w[expert_ids].astype(np.float64),
    ).astype(np.float32)

    out_py = np.full((nt, m), _SENTINEL, dtype=np.float32)
    llm.moe_grouped_gemm(x, w, expert_ids, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-4, rtol=1e-5)

    out_c = np.full((nt, m), _SENTINEL, dtype=np.float32)
    llm.moe_grouped_gemm[np.float32].compile()(
        x=x, w=w, expert_ids=expert_ids, out=out_c
    )
    np.testing.assert_allclose(out_c, ref, atol=1e-4, rtol=1e-5)

    out_lir = np.full((nt, m), _SENTINEL, dtype=np.float32)
    llm.moe_grouped_gemm[np.float32].compile(backend="lir")(
        x=x, w=w, expert_ids=expert_ids, out=out_lir
    )
    np.testing.assert_allclose(out_lir, ref, atol=1e-4, rtol=1e-5)

    out_sched = np.full((nt, m), _SENTINEL, dtype=np.float32)
    _compile_sched_c(
        llm.schedule_moe_grouped_gemm(
            llm.moe_grouped_gemm[np.float32], target="c", tile_t=4, tile_o=8
        )
    )(x=x, w=w, expert_ids=expert_ids, out=out_sched)
    np.testing.assert_allclose(out_sched, ref, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("bs,m,k", [(1, 37, 29), (4, 64, 48)])
def test_splitk_gemv_parity_all_backends(bs: int, m: int, k: int):
    rng = np.random.default_rng(7000 + bs * 31 + m)
    x = rng.standard_normal((bs, k)).astype(np.float32)
    w = rng.standard_normal((m, k)).astype(np.float32)
    ref = (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)

    out_py = np.full((bs, m), _SENTINEL, dtype=np.float32)
    llm.splitk_gemv(x, w, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-4, rtol=1e-5)

    out_c = np.full((bs, m), _SENTINEL, dtype=np.float32)
    llm.splitk_gemv[np.float32].compile()(x=x, w=w, out=out_c)
    np.testing.assert_allclose(out_c, ref, atol=1e-4, rtol=1e-5)

    out_lir = np.full((bs, m), _SENTINEL, dtype=np.float32)
    llm.splitk_gemv[np.float32].compile(backend="lir")(x=x, w=w, out=out_lir)
    np.testing.assert_allclose(out_lir, ref, atol=1e-4, rtol=1e-5)

    out_sched = np.full((bs, m), _SENTINEL, dtype=np.float32)
    _compile_sched_c(
        llm.schedule_splitk_gemv(
            llm.splitk_gemv[np.float32], target="c", tile_o=16, tile_k=8
        )
    )(x=x, w=w, out=out_sched)
    np.testing.assert_allclose(out_sched, ref, atol=1e-4, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. CUDA C++ codegen verification (codegen-tested across sm_80/sm_90a/sm_100a)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory_name,kernel_name",
    [
        ("schedule_rms_norm", "rms_norm"),
        ("schedule_rms_norm", "fused_residual_rms_norm"),
        ("schedule_rope_apply", "rope_apply"),
        ("schedule_swiglu", "swiglu"),
        ("schedule_paged_gqa_decode", "paged_gqa_decode"),
        ("schedule_moe_grouped_gemm", "moe_grouped_gemm"),
        ("schedule_splitk_gemv", "splitk_gemv"),
    ],
)
@pytest.mark.parametrize(
    "target_spec,expected_arch",
    [
        (CudaTarget("sm_100a"), "sm_100a"),
        (CudaTarget("sm_90a"), "sm_90a"),
        ("cuda:sm_80", "sm_80"),
        ("cuda", None),
    ],
)
def test_cuda_codegen_schedules(
    factory_name: str,
    kernel_name: str,
    target_spec,
    expected_arch: str | None,
):
    """Codegen-tested CUDA emission for sm_100a, sm_90a, and sm_80."""
    factory = getattr(llm, factory_name)
    knl = getattr(llm, kernel_name)[np.float32]
    sched = factory(knl, target=target_spec)
    ok, reason = sched.buildable
    assert ok, (
        f"{factory_name}({kernel_name}, target={target_spec!r}) "
        f"not buildable: {reason}"
    )
    if expected_arch is not None:
        assert sched.kernel.target.arch == expected_arch
    code = emit_code(sched)
    assert 'extern "C" __global__ void' in code
    assert kernel_name in code
    assert ("blockIdx" in code) or ("bIdx" in code)


@pytest.mark.parametrize("factory_name", ALL_LLM_SCHEDULES)
def test_schedule_factories_default_polymorphic_c_and_cuda(factory_name: str):
    """Every schedule factory works with default (polymorphic ``Real``) kernel args."""
    factory = getattr(llm, factory_name)
    sched_c = factory(target="c")
    assert sched_c.buildable == (True, "")
    assert len(emit_code(sched_c)) > 0

    sched_cuda = factory(target=CudaTarget("sm_100a"))
    assert sched_cuda.buildable == (True, "")
    code_cuda = emit_code(sched_cuda)
    assert 'extern "C" __global__ void' in code_cuda
