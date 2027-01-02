"""Tests for ``loopty.stdlib.sort_csr`` parallel sort, compaction, and CSR binning.

Verifies:
- Lazy import hygiene (importing ``loopty.stdlib.sort_csr`` or ``loopty.stdlib``
  does not load ``loopy``, ``islpy``, ``numpy``, ``pyopencl``, or ``lanky``).
- Zero ``DeprecationWarning``s and zero ``Scratch`` params (body-local
  ``Arr[...]`` only).
- ``0 REFUTED`` obligations under ``IslOracle()`` on every kernel.
- ``0`` ``lint_numerics`` catastrophic-cancellation findings on every kernel.
- Cross-backend agreement via ``loopty.testing.check_backends_agree`` (with
  non-zero sentinel outputs) on every core primitive.
- Differential testing against ``numpy.argsort(..., kind="stable")`` and NumPy
  references across edge cases: ``N=0``, ``N=1``, ``N=2``, all-False/all-True
  masks, empty bins, duplicates (stability proof), negative keys (including
  ``INT32_MIN``/``INT32_MAX``/``INT64_MIN``/``INT64_MAX``), unsigned max keys,
  all ``(uint32/uint64/int32/int64) x (int32/int64)`` pairs, and multi-block
  large batches (> ``RADIX_BLOCK_SIZE``).
- Checked CPU/GPU schedule factories, CUDA codegen verification, and
  ``StageBundle`` builders.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

from loopty import IslOracle, emit_code, facts_for
from loopty.backends.cuda import CudaTarget
from loopty.stdlib import sort_csr
from loopty.testing import check_backends_agree
from loopty.verify.numeric_lint import lint_numerics

ALL_SORT_CSR_KERNELS = (
    "mask_to_flags",
    "exclusive_scan_plus_one",
    "compact_dst_indices",
    "compact_scatter_indices",
    "compact_scatter_values",
    "csr_bin_counts",
    "csr_bin_positions",
    "scatter_indices_by_pos",
    "extract_radix_digits",
    "radix_block_histogram",
    "radix_scan_histograms",
    "radix_block_positions",
    "scatter_pairs",
)

ALL_SORT_CSR_SCHEDULES = (
    "schedule_mask_to_flags",
    "schedule_exclusive_scan_plus_one",
    "schedule_compact_dst_indices",
    "schedule_compact_scatter_indices",
    "schedule_compact_scatter_values",
    "schedule_csr_bin_counts",
    "schedule_csr_bin_positions",
    "schedule_scatter_indices_by_pos",
    "schedule_extract_radix_digits",
    "schedule_radix_block_histogram",
    "schedule_radix_scan_histograms",
    "schedule_radix_block_positions",
    "schedule_scatter_pairs",
)

GPU_PARALLEL_SCHEDULES = (
    ("schedule_mask_to_flags", "mask_to_flags"),
    ("schedule_compact_dst_indices", "compact_dst_indices"),
    ("schedule_extract_radix_digits", "extract_radix_digits"),
    ("schedule_radix_block_histogram", "radix_block_histogram"),
    ("schedule_radix_block_positions", "radix_block_positions"),
)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in sys.path if p]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


# ---------------------------------------------------------------------------
# 1. Lazy import hygiene, deprecation-freedom, and API boundary checks
# ---------------------------------------------------------------------------


def test_lazy_import_hygiene():
    """Importing ``loopty.stdlib.sort_csr`` must not import heavy scientific deps."""
    code = (
        "import sys\n"
        "import loopty.stdlib as stdlib\n"
        "assert 'loopty.stdlib.sort_csr' not in sys.modules\n"
        "import loopty.stdlib.sort_csr as sort_csr\n"
        "assert stdlib.sort_csr is sort_csr\n"
        "heavy = ('numpy', 'loopy', 'islpy', 'pyopencl', 'lanky')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy top-level imports: {loaded}'\n"
        "assert 'compact_indices' in dir(sort_csr)\n"
        "assert 'csr_bin' in sort_csr.__all__\n"
        "assert 'radix_sort_pairs' in sort_csr.__all__\n"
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
    """Accessing and tracing every kernel in ``stdlib.sort_csr`` emits 0 warnings."""
    code = (
        "import loopty.stdlib.sort_csr as sc\n"
        "for name in (\n"
        "    'mask_to_flags', 'exclusive_scan_plus_one', 'compact_dst_indices',\n"
        "    'compact_scatter_indices', 'compact_scatter_values',\n"
        "    'csr_bin_counts', 'csr_bin_positions', 'scatter_indices_by_pos',\n"
        "    'extract_radix_digits', 'radix_block_histogram',\n"
        "    'radix_scan_histograms', 'radix_block_positions', 'scatter_pairs',\n"
        "):\n"
        "    obj = getattr(sc, name)\n"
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


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = sort_csr.nonexistent_sort_csr_kernel_xyz


@pytest.mark.parametrize("name", ALL_SORT_CSR_KERNELS)
def test_body_local_temporaries_zero_scratch_params(name: str):
    """Every kernel uses body-local ``Arr[...]`` only (zero ``Scratch`` params)."""
    knl = getattr(sort_csr, name)
    sig_params = set(inspect.signature(knl.fn).parameters)
    assert set(knl.scratch) == set(knl.local_types)
    for local_name in knl.scratch:
        assert local_name not in sig_params
    for param_name, ann in knl.annotations.items():
        assert "Scratch" not in str(ann), f"{name}.{param_name} uses deprecated Scratch"


# ---------------------------------------------------------------------------
# 2. Formal verification (0 REFUTED ISL) & numerical cancellation lint (0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_SORT_CSR_KERNELS)
def test_isl_oracle_zero_refuted(name: str):
    knl = getattr(sort_csr, name)
    oracle = IslOracle()
    claims = facts_for(knl.term)
    assert len(claims) > 0, f"{name} produced no formal claims"
    oracle_facts = [oracle.establish(c) for c in claims]
    refuted = [f for f in oracle_facts if f.status.name == "REFUTED"]
    assert not refuted, f"{name} had REFUTED IslOracle obligations: {refuted}"


@pytest.mark.parametrize("name", ALL_SORT_CSR_KERNELS)
def test_lint_numerics_zero_cancellation_findings(name: str):
    knl = getattr(sort_csr, name)
    report = lint_numerics(knl)
    assert report.passed, f"{name} failed lint_numerics:\n{report.summary()}"
    assert len(report.findings) == 0


# ---------------------------------------------------------------------------
# 3. Cross-backend agreement via check_backends_agree
# ---------------------------------------------------------------------------


def test_compact_kernels_check_backends_agree():
    mask = np.array([0, -5, 1, 0, 7, 0, 1], dtype=np.int32)
    vals = np.array([1.5, -2.25, 3.75, 4.0, 5.5, 6.0, -7.125], dtype=np.float64)

    rep_f = check_backends_agree(
        sort_csr.mask_to_flags,
        {"mask": mask, "flags": np.zeros_like(mask)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    flags = rep_f.outputs["flags"]
    np.testing.assert_array_equal(
        flags, np.array([0, 1, 1, 0, 1, 0, 1], dtype=np.int32)
    )

    rep_scan = check_backends_agree(
        sort_csr.exclusive_scan_plus_one,
        {"counts": flags, "row_ptr": np.zeros(len(mask) + 1, dtype=np.int32)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    offsets = rep_scan.outputs["row_ptr"]
    count = int(offsets[-1])
    assert count == 4

    rep_dst = check_backends_agree(
        sort_csr.compact_dst_indices,
        {"mask": mask, "offsets": offsets, "dst_idx": np.zeros_like(mask)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    dst_idx = rep_dst.outputs["dst_idx"]

    rep_idx = check_backends_agree(
        sort_csr.compact_scatter_indices,
        {
            "mask": mask,
            "dst_idx": dst_idx,
            "out_indices": np.zeros(count, dtype=np.int32),
        },
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    np.testing.assert_array_equal(
        rep_idx.outputs["out_indices"], np.array([1, 2, 4, 6], dtype=np.int32)
    )

    rep_val = check_backends_agree(
        sort_csr.compact_scatter_values[np.float64],
        {
            "values": vals,
            "mask": mask,
            "dst_idx": dst_idx,
            "out_values": np.zeros(count, dtype=np.float64),
        },
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    np.testing.assert_array_equal(rep_val.outputs["out_values"], vals[mask != 0])


def test_csr_bin_kernels_check_backends_agree():
    keys = np.array([3, 1, 3, 0, 1, 3, 2, 0], dtype=np.int32)
    n_bins = 5

    rep_cnt = check_backends_agree(
        sort_csr.csr_bin_counts,
        {"keys": keys, "counts": np.zeros(n_bins, dtype=np.int32)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    counts = rep_cnt.outputs["counts"]
    np.testing.assert_array_equal(counts, np.array([2, 2, 1, 3, 0], dtype=np.int32))

    rep_rp = check_backends_agree(
        sort_csr.exclusive_scan_plus_one,
        {"counts": counts, "row_ptr": np.zeros(n_bins + 1, dtype=np.int32)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    row_ptr = rep_rp.outputs["row_ptr"]

    rep_pos = check_backends_agree(
        sort_csr.csr_bin_positions,
        {"keys": keys, "row_ptr": row_ptr, "dst_pos": np.zeros_like(keys)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    dst_pos = rep_pos.outputs["dst_pos"]

    rep_col = check_backends_agree(
        sort_csr.scatter_indices_by_pos,
        {"dst_pos": dst_pos, "col_idx": np.zeros_like(keys)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    np.testing.assert_array_equal(
        rep_col.outputs["col_idx"], np.argsort(keys, kind="stable").astype(np.int32)
    )


@pytest.mark.parametrize(
    "kdt,shift,xor_mask,sample_keys",
    [
        (np.uint32, 0, 0, [0, 1, 255, 256, 0xFFFFFFFF, 42]),
        (np.int32, 24, 128, [-2147483648, -1, 0, 1, 2147483647, -123456]),
        (np.uint64, 56, 0, [0, 1, (1 << 64) - 1, 1 << 56, 42]),
        (np.int64, 56, 128, [-(1 << 63), -1, 0, 1, (1 << 63) - 1, -9876543210]),
    ],
)
def test_radix_kernels_check_backends_agree(kdt, shift, xor_mask, sample_keys):
    keys = np.array(sample_keys, dtype=kdt)
    vals = np.arange(len(keys), dtype=np.int64)

    rep_dig = check_backends_agree(
        sort_csr.extract_radix_digits[kdt],
        {
            "keys": keys,
            "shift": kdt(shift),
            "mask_ff": kdt(255),
            "xor_mask": kdt(xor_mask),
            "digits": np.zeros(len(keys), dtype=np.int32),
        },
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    digits = rep_dig.outputs["digits"]

    rep_hist = check_backends_agree(
        sort_csr.radix_block_histogram,
        {"digits": digits, "hist": np.zeros((1, 256), dtype=np.int32)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    hist = rep_hist.outputs["hist"]

    rep_scan = check_backends_agree(
        sort_csr.radix_scan_histograms,
        {"hist": hist, "offsets": np.zeros((1, 256), dtype=np.int32)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    offsets = rep_scan.outputs["offsets"]

    rep_pos = check_backends_agree(
        sort_csr.radix_block_positions,
        {
            "digits": digits,
            "offsets": offsets,
            "dst_pos": np.zeros(len(keys), dtype=np.int32),
        },
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    dst_pos = rep_pos.outputs["dst_pos"]

    rep_scat = check_backends_agree(
        sort_csr.scatter_pairs[kdt, np.int64],
        {
            "keys_in": keys,
            "vals_in": vals,
            "dst_pos": dst_pos,
            "keys_out": np.zeros_like(keys),
            "vals_out": np.zeros_like(vals),
        },
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
    )
    ref_ord = np.argsort(digits, kind="stable")
    np.testing.assert_array_equal(rep_scat.outputs["keys_out"], keys[ref_ord])
    np.testing.assert_array_equal(rep_scat.outputs["vals_out"], vals[ref_ord])


# ---------------------------------------------------------------------------
# 4. High-level stream compaction, CSR binning & radix sort edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["c", "native"])
@pytest.mark.parametrize(
    "mask_list",
    [
        [],
        [0],
        [1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 1, 0, 1, 0, 1],
        [-3, 0, 5, 0, -1, 9, 0],
    ],
)
def test_compact_indices_and_values_edge_cases(target: str, mask_list: list[int]):
    mask = np.array(mask_list, dtype=np.int32)
    ref_idx = np.flatnonzero(mask).astype(np.int32)
    idx, count = sort_csr.compact_indices(mask, target=target, return_count=True)
    np.testing.assert_array_equal(idx, ref_idx)
    assert count == len(ref_idx)
    np.testing.assert_array_equal(
        sort_csr.compact_indices(mask, target=target), ref_idx
    )

    # Boolean mask + float64 & int32 payloads
    bmask = mask != 0
    vals_f64 = np.arange(len(mask), dtype=np.float64) * 1.25 - 3.0
    out_f64, cnt_f64 = sort_csr.compact(
        vals_f64, bmask, target=target, return_count=True
    )
    np.testing.assert_array_equal(out_f64, vals_f64[bmask])
    assert cnt_f64 == len(ref_idx)

    vals_i32 = np.arange(len(mask), dtype=np.int32) * 7 - 11
    out_i32 = sort_csr.compact(vals_i32, bmask, target=target)
    np.testing.assert_array_equal(out_i32, vals_i32[bmask])


def test_compact_large_batch():
    rng = np.random.default_rng(1001)
    mask = rng.random(12_345) > 0.65
    vals = rng.standard_normal(12_345).astype(np.float32)
    idx, cnt = sort_csr.compact_indices(mask, target="c", return_count=True)
    comp = sort_csr.compact(vals, mask, target="c")
    ref_idx = np.flatnonzero(mask).astype(np.int32)
    np.testing.assert_array_equal(idx, ref_idx)
    assert cnt == len(ref_idx)
    np.testing.assert_array_equal(comp, vals[mask])


@pytest.mark.parametrize("target", ["c", "native"])
@pytest.mark.parametrize(
    "keys_list,n_bins",
    [
        ([], 0),
        ([], 5),
        ([0], 1),
        ([2], 4),
        ([0, 0, 0, 0], 1),
        ([3, 3, 3, 3], 5),
        ([4, 0, 4, 2, 0, 4, 2, 0], 6),
    ],
)
def test_csr_bin_edge_cases(target: str, keys_list: list[int], n_bins: int):
    keys = np.array(keys_list, dtype=np.int32)
    row_ptr, col_idx = sort_csr.csr_bin(keys, n_bins, target=target)

    ref_rp = np.zeros(n_bins + 1, dtype=np.int32)
    if len(keys) > 0:
        np.cumsum(np.bincount(keys, minlength=n_bins), out=ref_rp[1:])
    ref_ci = np.argsort(keys, kind="stable").astype(np.int32)

    np.testing.assert_array_equal(row_ptr, ref_rp)
    np.testing.assert_array_equal(col_idx, ref_ci)
    for b in range(n_bins):
        seg = col_idx[row_ptr[b] : row_ptr[b + 1]]
        assert np.all(keys[seg] == b)
        assert np.all(seg[:-1] < seg[1:])  # strict stability within each bin


def test_csr_bin_large_batch_and_validation():
    rng = np.random.default_rng(2002)
    n_bins = 257
    keys = rng.integers(0, n_bins, size=15_000, dtype=np.int32)
    row_ptr, col_idx = sort_csr.csr_bin(keys, n_bins, target="c")

    ref_rp = np.zeros(n_bins + 1, dtype=np.int32)
    np.cumsum(np.bincount(keys, minlength=n_bins), out=ref_rp[1:])
    ref_ci = np.argsort(keys, kind="stable").astype(np.int32)
    np.testing.assert_array_equal(row_ptr, ref_rp)
    np.testing.assert_array_equal(col_idx, ref_ci)

    with pytest.raises(ValueError, match="range"):
        sort_csr.csr_bin(np.array([-1, 0, 1], dtype=np.int32), 3)
    with pytest.raises(ValueError, match="range"):
        sort_csr.csr_bin(np.array([0, 3], dtype=np.int32), 3)
    with pytest.raises(ValueError, match="0 bins"):
        sort_csr.csr_bin(np.array([0], dtype=np.int32), 0)


@pytest.mark.parametrize("kdt", [np.uint32, np.uint64, np.int32, np.int64])
@pytest.mark.parametrize("vdt", [np.int32, np.int64])
def test_radix_sort_pairs_all_dtypes_and_edge_cases(kdt, vdt):
    rng = np.random.default_rng(3000 + np.dtype(kdt).itemsize * 17)
    info = np.iinfo(kdt)

    # N=0, N=1, N=2 edge cases
    for n_edge in (0, 1, 2):
        k_e = np.array([info.max, info.min][:n_edge], dtype=kdt)
        v_e = np.arange(n_edge, dtype=vdt)
        sk, sv = sort_csr.radix_sort_pairs(k_e, v_e, target="c")
        ref = np.argsort(k_e, kind="stable")
        np.testing.assert_array_equal(sk, k_e[ref])
        np.testing.assert_array_equal(sv, v_e[ref])

    # All-equal duplicates (pure stability proof)
    k_dup = np.full(128, kdt(42), dtype=kdt)
    v_dup = np.arange(128, dtype=vdt)
    sk_d, sv_d = sort_csr.radix_sort_pairs(k_dup, v_dup, target="c")
    np.testing.assert_array_equal(sk_d, k_dup)
    np.testing.assert_array_equal(sv_d, v_dup)

    # Multi-block batch (> 2 * RADIX_BLOCK_SIZE) with extremes, negatives, duplicates
    n_large = sort_csr.RADIX_BLOCK_SIZE * 2 + 317
    if np.issubdtype(kdt, np.signedinteger):
        keys = rng.integers(-200, 200, size=n_large, dtype=kdt)
        keys[:8] = np.array(
            [info.max, info.min, kdt(-1), kdt(0), info.min, kdt(1), info.max, kdt(-1)],
            dtype=kdt,
        )
    else:
        keys = rng.integers(0, 400, size=n_large, dtype=kdt)
        keys[:6] = np.array(
            [info.max, kdt(0), info.max, kdt(1), kdt(0), kdt(256)], dtype=kdt
        )
    vals = np.arange(n_large, dtype=vdt) * vdt(3) + vdt(1)

    sk, sv = sort_csr.radix_sort_pairs(keys, vals, target="c")
    ref = np.argsort(keys, kind="stable")
    np.testing.assert_array_equal(sk, keys[ref])
    np.testing.assert_array_equal(sv, vals[ref])


def test_radix_sort_pairs_default_payload_and_native_parity():
    keys = np.array([10, -5, 0, -5, 2147483647, -2147483648, 0, 10], dtype=np.int32)
    sk_c, sv_c = sort_csr.radix_sort_pairs(keys, target="c")
    sk_py, sv_py = sort_csr.radix_sort_pairs(keys, target="native")
    ref = np.argsort(keys, kind="stable").astype(np.int32)

    np.testing.assert_array_equal(sk_c, keys[ref])
    np.testing.assert_array_equal(sv_c, ref)
    np.testing.assert_array_equal(sk_py, sk_c)
    np.testing.assert_array_equal(sv_py, sv_c)


# ---------------------------------------------------------------------------
# 5. Schedule factories, CUDA codegen, and StageBundle builders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory_name", ALL_SORT_CSR_SCHEDULES)
def test_schedule_factories_buildable_c(factory_name: str):
    factory = getattr(sort_csr, factory_name)
    sched = factory(target="c")
    assert sched.buildable == (True, "")
    assert len(emit_code(sched)) > 0


@pytest.mark.parametrize("factory_name,kernel_name", GPU_PARALLEL_SCHEDULES)
@pytest.mark.parametrize("target_spec", [CudaTarget("sm_100a"), "cuda:sm_80", "cuda"])
def test_cuda_codegen_parallel_schedules(
    factory_name: str, kernel_name: str, target_spec
):
    factory = getattr(sort_csr, factory_name)
    sched = factory(target=target_spec)
    ok, reason = sched.buildable
    assert ok, f"{factory_name}({kernel_name}, target={target_spec!r}) failed: {reason}"
    code = emit_code(sched)
    assert 'extern "C" __global__ void' in code
    assert kernel_name in code
    assert ("blockIdx" in code) or ("bIdx" in code)


def test_stage_bundle_builders_compile_single_so():
    b_cmp = sort_csr.compact_bundle(value_dtype=np.float32, name="test_cmp_b").compile()
    assert b_cmp.cc_invocations <= 1
    assert "compact_scatter_values" in b_cmp.names

    b_csr = sort_csr.csr_bin_bundle(name="test_csr_b").compile()
    assert b_csr.cc_invocations <= 1
    assert "scatter_indices_by_pos" in b_csr.names

    b_rad = sort_csr.radix_sort_bundle(
        key_dtype=np.int32, payload_dtype=np.int64, name="test_rad_b"
    ).compile()
    assert b_rad.cc_invocations <= 1
    assert "scatter_pairs" in b_rad.names
