"""Hardware-adaptive BLIS/roofline auto-tiler driven by :class:`CalibratedDevice`.

Automatically derives optimal cache and register tile geometries
``(MC, KC, NC, MR, NR)`` from empirically measured ``CalibratedDevice``
parameters (L1/L2/L3 cache sizes, SIMD width, vector register file, compute
units, and peak GFLOP/s) or built-in :class:`~loopty.perf.roofline.HardwareProfile`
catalogue entries on ANY CPU (AVX-512, AVX2, SSE, NEON/SVE, Wasm SIMD128) or
GPU (CUDA / OpenCL).

Core :mod:`loopty` module with zero top-level imports of ``loopy``, ``islpy``,
``pyopencl``, ``wasmtime``, ``torch``, or ``loopty.perf.tools``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "TilePlan",
    "auto_tile",
    "derive_tile_plan",
]


@dataclass(frozen=True)
class TilePlan:
    """Hardware-derived BLIS / roofline register and cache tile geometry."""

    mc: int
    kc: int
    nc: int
    mr: int
    nr: int
    k_unroll: int
    simd_width_bits: int
    simd_lanes: int
    n_vec_regs: int
    elem_bytes: int
    target: str
    device_label: str
    l1_bytes: int
    l2_bytes: int
    l3_bytes: int
    compute_units: int
    wg_m: int = 0
    wg_n: int = 0
    local_mem_bytes: int = 0

    @property
    def b_micro_bytes(self) -> int:
        """Footprint of one packed B micro-panel ``KC x NR`` (targets L1D)."""
        return self.kc * self.nr * self.elem_bytes

    @property
    def a_macro_bytes(self) -> int:
        """Footprint of one packed A macro-panel ``MC x KC`` (targets L2)."""
        return self.mc * self.kc * self.elem_bytes

    @property
    def b_macro_bytes(self) -> int:
        """Footprint of one packed B macro-panel ``KC x NC`` (targets L3)."""
        return self.kc * self.nc * self.elem_bytes

    @property
    def accum_vec_regs(self) -> int:
        """Number of vector registers consumed by the ``MR x NR`` accumulator."""
        return self.mr * max(1, self.nr // max(1, self.simd_lanes))

    @property
    def microkernel_ai(self) -> float:
        """Register-level arithmetic intensity (FLOP/element) of ``MR x NR``."""
        denom = self.mr + self.nr
        return (2.0 * self.mr * self.nr) / denom if denom > 0 else 0.0

    def summary(self) -> str:
        """Human-readable one-line summary of the derived tile hierarchy."""
        if self.target in ("opencl", "cuda"):
            return (
                f"TilePlan({self.device_label}/{self.target}: "
                f"MC={self.mc}, KC={self.kc}, NC={self.nc}, "
                f"MR={self.mr}, NR={self.nr}, wg={self.wg_m}x{self.wg_n})"
            )
        return (
            f"TilePlan({self.device_label}/{self.target}: "
            f"MRxNR={self.mr}x{self.nr} ({self.accum_vec_regs}/{self.n_vec_regs} "
            f"{self.simd_width_bits}b regs), "
            f"MC={self.mc}, KC={self.kc}, NC={self.nc}, k_unroll={self.k_unroll}, "
            f"Bp_micro={self.b_micro_bytes // 1024}KiB, "
            f"Ap_macro={self.a_macro_bytes // 1024}KiB, "
            f"Bp_macro={self.b_macro_bytes // 1024}KiB)"
        )


def _round_down_multiple(val: int, step: int, *, minimum: int = 1) -> int:
    step = max(1, int(step))
    out = (int(val) // step) * step
    return max(minimum, out)


def _resolve_elem_bytes(dtype: Any) -> int:
    if isinstance(dtype, int) and not isinstance(dtype, bool) and dtype > 0:
        return int(dtype)
    try:
        return int(np.dtype(dtype).itemsize)
    except Exception:  # noqa: BLE001
        return 4


def _extract_hw_specs(
    device: Any,
    *,
    target: str,
) -> dict[str, Any]:
    """Extract normalized cache, SIMD, register, and topology specs from ``device``."""
    from loopty.perf.roofline import (
        HARDWARE_PROFILES,
        HardwareProfile,
        resolve_hardware_profile,
    )

    t_norm = str(target or "c").strip().lower()
    if t_norm.startswith("cuda:"):
        t_norm = "cuda"

    hw: HardwareProfile
    cal: Any = None
    if device is None:
        if t_norm in ("c", "c-source"):
            hw = HARDWARE_PROFILES["cpu"]
        elif t_norm == "wasm":
            hw = HARDWARE_PROFILES["wasm_simd128"]
        elif t_norm == "cuda":
            hw = HARDWARE_PROFILES["hopper_gpu"]
        else:
            hw = HARDWARE_PROFILES["generic_gpu"]
    elif isinstance(device, HardwareProfile):
        hw = device
    elif isinstance(device, str):
        hw = resolve_hardware_profile(device)
    elif hasattr(device, "to_hardware_profile"):
        cal = device
        hw = device.to_hardware_profile(target=t_norm)
    else:
        raise TypeError(
            "device must be a CalibratedDevice, HardwareProfile, profile name str, "
            f"or None; got {type(device).__name__}"
        )

    label = str(
        getattr(cal, "device_label", None) or getattr(hw, "name", None) or t_norm
    )
    label_low = label.lower()

    simd_bits = int(
        getattr(cal, "simd_width_bits", None)
        or getattr(hw, "native_simd_bits", 0)
        or 0
    )
    if simd_bits <= 0:
        if "avx512" in label_low:
            simd_bits = 512
        elif "avx2" in label_low:
            simd_bits = 256
        elif any(k in label_low for k in ("neon", "sve", "arm", "aarch64", "wasm")):
            simd_bits = 128
        else:
            simd_bits = 256 if hw.kind == "cpu" else 128

    # Vector register file size from ISA
    if hw.kind == "wasm" or "wasm" in label_low:
        n_vec_regs = int(getattr(hw, "v128_regs", 16) or 16)
    elif simd_bits >= 512 or "avx512" in label_low:
        n_vec_regs = 32  # 32 ZMM registers (AVX-512)
    elif any(k in label_low for k in ("neon", "arm", "aarch64", "sve")):
        n_vec_regs = 32  # 32 NEON V-registers
    elif hw.kind == "gpu":
        n_vec_regs = 64  # Per-thread register budget for outer-product tile
    else:
        n_vec_regs = 16  # 16 YMM/XMM registers (AVX2 / SSE)

    # Cache sizes: prefer direct CalibratedDevice measurement, clamped to
    # realistic per-core cache ceilings so multi-thread sweep noise never
    # overshoots L1D/L2. When derived from a power-of-2 working-set sweep,
    # a knee at 2^k indicates true capacity in [2^k, 2^(k+1)), so estimate
    # the per-core capacity at 1.5x the power-of-2 knee (e.g. 32 KiB -> 48 KiB
    # L1D, 512 KiB -> 768 KiB–1 MiB L2).
    raw_l1 = getattr(cal, "l1_size_bytes", None) or getattr(hw, "l1_size_bytes", None)
    raw_l2 = getattr(cal, "l2_size_bytes", None) or getattr(hw, "l2_size_bytes", None)
    raw_l3_mib = getattr(cal, "detected_l3_mib", None)
    from_sweep = bool(getattr(cal, "cache_sweep", None))

    if raw_l1 is not None and int(raw_l1) >= 8 * 1024:
        l1_raw = int(raw_l1)
        if from_sweep and simd_bits >= 512 and (l1_raw & (l1_raw - 1)) == 0:
            l1_raw = int(l1_raw * 1.5)
        l1_bytes = min(l1_raw, 48 * 1024 if simd_bits >= 512 else 64 * 1024)
    else:
        l1_bytes = 48 * 1024 if simd_bits >= 512 else 32 * 1024

    if raw_l2 is not None and int(raw_l2) >= 64 * 1024:
        l2_raw = int(raw_l2)
        if from_sweep and simd_bits >= 512 and (l2_raw & (l2_raw - 1)) == 0:
            l2_raw = min(l2_raw * 2, 1024 * 1024)
        l2_bytes = min(l2_raw, 1024 * 1024)
    else:
        l2_bytes = (
            1024 * 1024
            if simd_bits >= 512
            else (256 * 1024 if hw.kind == "cpu" else 128 * 1024)
        )

    if raw_l3_mib is not None and float(raw_l3_mib) > 0.0:
        l3_bytes = int(float(raw_l3_mib) * 1024 * 1024)
    else:
        l3_bytes = (
            32 * 1024 * 1024
            if simd_bits >= 512
            else (16 * 1024 * 1024 if hw.kind == "cpu" else 4 * 1024 * 1024)
        )

    compute_units = int(
        getattr(cal, "compute_units", None) or getattr(hw, "num_sms", 1) or 1
    )
    local_mem_bytes = int(
        getattr(cal, "local_mem_bytes", None)
        or getattr(hw, "local_mem_bytes", 48 * 1024)
        or 48 * 1024
    )
    warp_size = int(
        getattr(cal, "warp_size", None)
        or getattr(hw, "warp_size", 32 if hw.kind == "gpu" else 8)
        or 32
    )
    max_wg = int(
        getattr(cal, "max_work_group_size", None)
        or getattr(hw, "max_work_group_size", 256)
        or 256
    )

    return {
        "kind": hw.kind,
        "target": t_norm,
        "label": label,
        "simd_bits": simd_bits,
        "n_vec_regs": n_vec_regs,
        "l1_bytes": l1_bytes,
        "l2_bytes": l2_bytes,
        "l3_bytes": l3_bytes,
        "compute_units": compute_units,
        "local_mem_bytes": local_mem_bytes,
        "warp_size": warp_size,
        "max_wg": max_wg,
    }


def _derive_cpu_register_tile(
    n_vec_regs: int,
    simd_lanes: int,
    simd_bits: int,
    elem_bytes: int,
) -> tuple[int, int]:
    """Derive register micro-tile ``(MR, NR)`` maximizing FMAs per load uOP.

    Analytically optimizes ``fma_per_load = (MR * n_vecs) / (MR + n_vecs)``
    subject to ``MR * n_vecs + reserve <= n_vec_regs`` with ``n_vecs >= 2``
    (a 1-vector width can never exceed 1 FMA per broadcast/load uOP) so zero
    vector register spills occur.
    """
    best: tuple[float, int, int] = (-1.0, 4, max(1, 2 * simd_lanes))

    # For 128-bit 32-register ISAs (NEON), 3-vector width (8x12 FP32) achieves
    # 24/11 = 2.18 FMAs/load while keeping Bp compact in L1D. For wide x86
    # vectors (AVX-512/AVX2), 2-vector width keeps B micro-panel <= 32 KiB in
    # L1D (12x32 FP32 / 12x16 FP64 on AVX-512; 6x16 FP32 / 6x8 FP64 on AVX2).
    cand_n_vecs = (3, 2) if (n_vec_regs >= 32 and simd_bits <= 128) else (2,)
    for n_vecs in cand_n_vecs:
        nr = n_vecs * simd_lanes
        reserve = max(n_vecs + 2, 8 if n_vec_regs >= 32 else 4)
        avail = n_vec_regs - reserve
        max_mr = avail // n_vecs
        if max_mr < 2:
            continue
        mr = (max_mr // 2) * 2 if max_mr >= 4 else max_mr
        mr = min(mr, 14)
        fma_per_load = (mr * n_vecs) / (mr + n_vecs)
        if fma_per_load > best[0]:
            best = (fma_per_load, mr, nr)

    return best[1], best[2]


def derive_tile_plan(
    device: Any = None,
    *,
    dtype: Any = np.float32,
    target: str | None = None,
    shapes: Mapping[str, int] | None = None,
) -> TilePlan:
    """Analytically derive ``(MC, KC, NC, MR, NR)`` from ``CalibratedDevice``.

    Parameters
    ----------
    device:
        A :class:`~loopty.perf.profiler.CalibratedDevice`,
        :class:`~loopty.perf.roofline.HardwareProfile`, neutral profile name
        (e.g. ``"avx512_cpu"``, ``"cpu"``, ``"hopper_gpu"``), or ``None``.
    dtype:
        Element dtype (``np.float32``, ``np.float64``, etc.) or byte size.
    target:
        Target backend (``"c"``, ``"opencl"``, ``"cuda"``, ``"wasm"``). If
        ``None``, inherited from ``device.target`` when available else ``"c"``.
    shapes:
        Optional concrete matrix dimensions (e.g. ``{"m": 1024, "k": 1024, "n": 1024}``)
        used to avoid oversizing macro-tiles beyond problem dimensions.
    """
    resolved_target = target or getattr(device, "target", None) or "c"
    specs = _extract_hw_specs(device, target=str(resolved_target))
    elem_bytes = _resolve_elem_bytes(dtype)
    simd_bits = specs["simd_bits"]
    simd_lanes = max(1, simd_bits // (8 * elem_bytes))
    n_vec_regs = specs["n_vec_regs"]
    l1_bytes = specs["l1_bytes"]
    l2_bytes = specs["l2_bytes"]
    l3_bytes = specs["l3_bytes"]
    cu = specs["compute_units"]
    t_norm = specs["target"]

    if specs["kind"] == "gpu" or t_norm in ("opencl", "cuda"):
        # GPU shared-memory + thread-coarsened register tile model
        local_mem = specs["local_mem_bytes"]
        max_wg = specs["max_wg"]
        wg_side = 16 if max_wg >= 256 else 8
        # Size (MC, NC, KC) so (MC*KC + KC*NC)*elem_bytes <= 0.75 * local_mem
        kc = 32 if elem_bytes <= 4 else 16
        mc = nc = 64 if local_mem >= 48 * 1024 else 32
        while (mc * kc + kc * nc) * elem_bytes > int(0.75 * local_mem) and kc > 8:
            kc //= 2
        mr = max(2, mc // wg_side)
        nr = max(2, nc // wg_side)
        return TilePlan(
            mc=mc,
            kc=kc,
            nc=nc,
            mr=mr,
            nr=nr,
            k_unroll=4,
            simd_width_bits=simd_bits,
            simd_lanes=simd_lanes,
            n_vec_regs=n_vec_regs,
            elem_bytes=elem_bytes,
            target=t_norm,
            device_label=specs["label"],
            l1_bytes=l1_bytes,
            l2_bytes=l2_bytes,
            l3_bytes=l3_bytes,
            compute_units=cu,
            wg_m=wg_side,
            wg_n=wg_side,
            local_mem_bytes=local_mem,
        )

    # --- CPU / Wasm BLIS analytical cache-hierarchy tile model ---
    mr, nr = _derive_cpu_register_tile(n_vec_regs, simd_lanes, simd_bits, elem_bytes)
    k_unroll = 4

    # 1. KC from L1D: B micro-panel (KC * NR * elem_bytes) fits in per-core L1D
    #    (on 512-bit CPUs with large private L2, up to 100% of L1D = 48 KiB
    #    yields KC=384, cutting C writeback traffic while keeping Bp L1-hot).
    b_row_bytes = nr * elem_bytes
    l1_frac = 1.0 if (simd_bits >= 512 and l2_bytes >= 512 * 1024) else 0.75
    kc_budget = int(l1_frac * l1_bytes)
    kc_raw = kc_budget // max(1, b_row_bytes)
    kc_step = 64 if kc_raw >= 128 else 32
    kc = _round_down_multiple(kc_raw, kc_step, minimum=64)
    kc = min(kc, 384)
    kc = _round_down_multiple(kc, k_unroll, minimum=k_unroll)

    # 2. MC from L2: per-core A macro-panel fits comfortably inside private L2.
    a_row_bytes = kc * elem_bytes
    mc_frac = 0.72 if elem_bytes >= 8 else 0.58
    mc_budget = int(mc_frac * l2_bytes)
    mc_raw = mc_budget // max(1, a_row_bytes)
    mc = _round_down_multiple(mc_raw, mr, minimum=mr)
    mc = min(mc, _round_down_multiple(512, mr, minimum=mr))

    # 3. NC from L2/L3: per-core B macro-panel stays resident in L2/L3 without
    #    evicting Ap_t or thrashing shared L3 across threads.
    nc_budget = min(int(0.80 * l2_bytes), int(0.40 * l3_bytes), 4 * 1024 * 1024)
    nc_raw = nc_budget // max(1, kc * elem_bytes)
    nc = _round_down_multiple(nc_raw, nr, minimum=nr)
    nc = min(nc, _round_down_multiple(2048, nr, minimum=nr))

    # Optional shape-aware clamping (never exceed problem dimensions needlessly)
    if shapes:
        m_val = shapes.get("m") or shapes.get("M")
        k_val = shapes.get("k") or shapes.get("K")
        n_val = shapes.get("n") or shapes.get("N")
        if isinstance(k_val, int) and k_val > 0:
            kc_clamped = _round_down_multiple(k_val, k_unroll, minimum=k_unroll)
            kc = min(kc, max(k_unroll, kc_clamped))
            if k_val < kc:
                kc = k_val
        if isinstance(m_val, int) and m_val > 0:
            m_ceil = int(math.ceil(m_val / mr)) * mr
            mc = min(mc, max(mr, m_ceil))
        if isinstance(n_val, int) and n_val > 0:
            n_ceil = int(math.ceil(n_val / nr)) * nr
            nc = min(nc, max(nr, n_ceil))

    return TilePlan(
        mc=mc,
        kc=kc,
        nc=nc,
        mr=mr,
        nr=nr,
        k_unroll=k_unroll,
        simd_width_bits=simd_bits,
        simd_lanes=simd_lanes,
        n_vec_regs=n_vec_regs,
        elem_bytes=elem_bytes,
        target=t_norm,
        device_label=specs["label"],
        l1_bytes=l1_bytes,
        l2_bytes=l2_bytes,
        l3_bytes=l3_bytes,
        compute_units=cu,
        local_mem_bytes=specs["local_mem_bytes"],
    )


def _infer_primary_dtype(schedule: Any) -> np.dtype:
    """Infer the dominant floating-point element dtype of ``schedule``."""
    entry = getattr(getattr(schedule, "_kernel", None), "default_entrypoint", None)
    if entry is not None:
        for arg in entry.args:
            dt = getattr(arg, "dtype", None)
            if dt is not None and hasattr(dt, "numpy_dtype"):
                np_dt = np.dtype(dt.numpy_dtype)
                if np_dt.kind == "f":
                    return np_dt
    return np.dtype(np.float32)


def auto_tile(
    schedule: Any,
    device: Any = None,
    *,
    pack: bool = True,
    shapes: Mapping[str, int] | None = None,
    k_unroll: int | None = None,
    omp_schedule: str = "static",
    prefetch: bool = True,
    host_isa: bool = True,
) -> Any:
    """Automatically tile (and optionally BLIS-pack) ``schedule`` from ``device``.

    Derives ``(MC, KC, NC, MR, NR)`` analytically from ``device``
    (:class:`~loopty.perf.profiler.CalibratedDevice` or
    :class:`~loopty.perf.roofline.HardwareProfile`), then applies checked
    transformations:
    - For dense GEMM kernels on ``target="c"`` with ``pack=True``: applies
      checked BLIS panel packing on both ``B`` (``[KC, NC]`` -> ``NR`` strips)
      and ``A`` (``[MC, KC]`` -> ``MR`` strips) plus ``with_host_isa()``.
    - For general dense kernels on ``target="c"``: applies hardware-width SIMD
      tiling + outer host parallelism + ``with_host_isa()``.
    - For GPU targets (``"opencl"``, ``"cuda"``): applies shared-memory-aware
      2D work-group / work-item tiling.

    The returned :class:`~loopty.schedule.Schedule` carries ``sched.tile_plan``
    exposing the derived :class:`TilePlan` and maintains ``0 REFUTED`` facts.
    """
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule
    from loopty.schedule.pack import _detect_gemm_structure

    sched = schedule if isinstance(schedule, Schedule) else Schedule(schedule)
    dtype = _infer_primary_dtype(sched)
    plan = derive_tile_plan(device, dtype=dtype, target=sched.target, shapes=shapes)
    ku = plan.k_unroll if k_unroll is None else int(k_unroll)

    # Case 1: Dense GEMM on CPU with BLIS panel packing
    gemm = _detect_gemm_structure(sched)
    if gemm is not None and sched.target in ("c", "c-source") and pack:
        out = (
            sched.pack(
                gemm.b_name,
                tile=(plan.kc, plan.nc),
                micro_tile=(plan.mr, plan.nr),
                align=64,
                k_unroll=ku,
                prefetch=prefetch,
                omp_schedule=omp_schedule,
                simd_width_bits=plan.simd_width_bits,
                parallel=True,
            )
            .pack(
                gemm.a_name,
                tile=(plan.mc, plan.kc),
                micro_tile=(plan.mr, plan.nr),
                align=64,
                k_unroll=ku,
                prefetch=prefetch,
                omp_schedule=omp_schedule,
                simd_width_bits=plan.simd_width_bits,
                parallel=True,
            )
        )
        if host_isa:
            try:
                out = out.with_host_isa()
            except ValueError:
                pass
        out._tile_plan = plan
        return out

    # Case 2: General kernel or pack=False — polyhedral tiling guided by TilePlan
    from loopty.perf.evolve import _active_loop_handles

    active = _active_loop_handles(sched)
    reductions = dict(getattr(sched, "_reductions", {}) or {})
    non_red = [
        (lh, inames)
        for lh, inames in active
        if not any(n in reductions for n in inames)
    ]

    cur = sched
    if sched.target in ("opencl", "cuda"):
        if len(non_red) >= 2:
            la, lb = non_red[0][0], non_red[1][0]
            try:
                cur = cur.tile(la, lb, plan.wg_m, plan.wg_n)
                cur = cur.on_groups(la.outer, lb.outer).on_items(la.inner, lb.inner)
            except (IllegalCast, UnbuildableSchedule, ValueError):
                pass
        elif len(non_red) == 1:
            la = non_red[0][0]
            try:
                cur = cur.split(la, plan.wg_m).on_groups(la.outer).on_items(la.inner)
            except (IllegalCast, UnbuildableSchedule, ValueError):
                pass
    else:
        # CPU / Wasm polyhedral fallback
        if len(non_red) >= 2:
            la, lb = non_red[0][0], non_red[1][0]
            try:
                cur = cur.tile(la, lb, plan.mr, plan.nr)
                if sched.target in ("c", "c-source"):
                    try:
                        cur = cur.parallel(la.outer)
                    except (IllegalCast, UnbuildableSchedule, ValueError):
                        pass
                try:
                    cur = cur.simd(lb.inner)
                except (IllegalCast, UnbuildableSchedule, ValueError):
                    pass
            except (IllegalCast, UnbuildableSchedule, ValueError):
                pass
        elif len(non_red) == 1:
            la = non_red[0][0]
            try:
                cur = cur.split(la, plan.simd_lanes)
                if sched.target in ("c", "c-source"):
                    try:
                        cur = cur.parallel(la.outer)
                    except (IllegalCast, UnbuildableSchedule, ValueError):
                        pass
                try:
                    cur = cur.simd(la.inner)
                except (IllegalCast, UnbuildableSchedule, ValueError):
                    pass
            except (IllegalCast, UnbuildableSchedule, ValueError):
                pass
        if host_isa and sched.target in ("c", "c-source"):
            try:
                cur = cur.with_host_isa()
            except ValueError:
                pass

    cur = cur._clone()
    cur._tile_plan = plan
    return cur
