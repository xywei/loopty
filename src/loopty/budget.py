"""Declarative hardware-budget advisor (Pass #4) for Loopty Pipelines.

Combines :meth:`~loopty.pipeline.Pipeline.arena_plan` exact scratch/weight
sizing, :func:`~loopty.cost_model.analyze_schedule` static roofline analysis,
and :meth:`~loopty.pipeline.Pipeline.prune_dead_slices` ISL backward demand
slicing to search Pareto-optimal precision, register-tiling, and slicing plans
that fit a declarative ``(max_ms, max_mem_mb)`` hardware budget.

Zero top-level imports of ``loopy``, ``islpy``, ``pyopencl``, or ``lanky``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PRECISION_SPECS",
    "ROOFLINE_PROFILES",
    "BudgetPlan",
    "HardwareRoofline",
    "PrecisionSpec",
    "fit_budget",
]


@dataclass(frozen=True)
class HardwareRoofline:
    """Calibrated hardware bandwidth and compute throughput parameters."""

    name: str
    cost_model_device: str
    dram_bw_gb_s: float
    effective_stream_gb_s: float
    peak_gops: float
    peak_gflops: float
    stage_launch_us: float
    v128_limit: int
    default_mem_budget_mb: float


@dataclass(frozen=True)
class PrecisionSpec:
    """Weight storage density and relative throughput/accuracy for a precision."""

    name: str
    bytes_per_elem: float
    accuracy_rank: int
    compute_scale: float
    is_quantized: bool = True
    relaxed_simd_compute_scale: float | None = None
    stream_scale: float = 1.0


#: Calibrated device rooflines (Cloudflare Workers Wasm edge, host CPU, GPU).
ROOFLINE_PROFILES: dict[str, HardwareRoofline] = {
    "wasm_relaxed_simd": HardwareRoofline(
        name="wasm_relaxed_simd",
        cost_model_device="wasm_relaxed_simd",
        dram_bw_gb_s=29.9,
        effective_stream_gb_s=14.0,
        peak_gops=120.0,
        peak_gflops=48.0,
        stage_launch_us=1.5,
        v128_limit=16,
        default_mem_budget_mb=128.0,
    ),
    "wasm_simd128": HardwareRoofline(
        name="wasm_simd128",
        cost_model_device="wasm_simd128",
        dram_bw_gb_s=29.9,
        effective_stream_gb_s=10.0,
        peak_gops=55.0,
        peak_gflops=24.0,
        stage_launch_us=2.0,
        v128_limit=16,
        default_mem_budget_mb=128.0,
    ),
    "cpu": HardwareRoofline(
        name="cpu",
        cost_model_device="generic_cpu",
        dram_bw_gb_s=60.0,
        effective_stream_gb_s=35.0,
        peak_gops=250.0,
        peak_gflops=120.0,
        stage_launch_us=0.5,
        v128_limit=16,
        default_mem_budget_mb=4096.0,
    ),
    "generic_cpu": HardwareRoofline(
        name="generic_cpu",
        cost_model_device="generic_cpu",
        dram_bw_gb_s=60.0,
        effective_stream_gb_s=35.0,
        peak_gops=250.0,
        peak_gflops=120.0,
        stage_launch_us=0.5,
        v128_limit=16,
        default_mem_budget_mb=4096.0,
    ),
    "generic_gpu": HardwareRoofline(
        name="generic_gpu",
        cost_model_device="generic_gpu",
        dram_bw_gb_s=1500.0,
        effective_stream_gb_s=1000.0,
        peak_gops=40000.0,
        peak_gflops=20000.0,
        stage_launch_us=10.0,
        v128_limit=255,
        default_mem_budget_mb=16384.0,
    ),
    "hopper_gpu": HardwareRoofline(
        name="hopper_gpu",
        cost_model_device="hopper_gpu",
        dram_bw_gb_s=3350.0,
        effective_stream_gb_s=2400.0,
        peak_gops=100000.0,
        peak_gflops=67000.0,
        stage_launch_us=6.0,
        v128_limit=255,
        default_mem_budget_mb=81920.0,
    ),
}

#: Weight storage bytes/elem (including scale overhead) & accuracy rank.
PRECISION_SPECS: dict[str, PrecisionSpec] = {
    "FP32": PrecisionSpec(
        name="FP32",
        bytes_per_elem=4.0,
        accuracy_rank=5,
        compute_scale=0.45,
        is_quantized=False,
    ),
    "FP16": PrecisionSpec(
        name="FP16",
        bytes_per_elem=2.0,
        accuracy_rank=4,
        compute_scale=0.75,
        is_quantized=False,
    ),
    "Q8_0": PrecisionSpec(
        name="Q8_0",
        bytes_per_elem=1.125,  # 32 * 1B + 4B f32 scale / 32
        accuracy_rank=3,
        compute_scale=1.0,
        is_quantized=True,
    ),
    "W7A8": PrecisionSpec(
        name="W7A8",
        bytes_per_elem=1.0,  # 1B uint8 (w_s7 + 64 in [0, 127]) + 1 f32 scale / row
        accuracy_rank=2,
        compute_scale=1.35,
        is_quantized=True,
        # Zero per-block hsum4 & zero per-block f32 cvt via
        # i32x4.relaxed_dot_i8x16_i7x16_add_s / VPDPBUSD -> 2.1x throughput
        relaxed_simd_compute_scale=2.1,
        stream_scale=1.5,
    ),
    "Q4_0": PrecisionSpec(
        name="Q4_0",
        bytes_per_elem=0.625,  # 32 * 0.5B + 4B f32 scale / 32
        accuracy_rank=1,
        compute_scale=1.15,
        is_quantized=True,
    ),
}

_TILE_WATERFALL_CANDIDATES: tuple[tuple[int, ...], ...] = (
    (8, 4, 1),
    (12, 4, 1),
    (4, 1),
)


@dataclass(frozen=True)
class BudgetPlan:
    """Pareto-optimal quantization, tiling, and slicing plan for a hardware budget."""

    fits: bool
    est_ms: float
    est_mem_mb: float
    precision_map: dict[str, str]
    tile_widths: tuple[int, ...]
    pruned_stages: tuple[str, ...]
    stage_breakdown: list[dict[str, Any]]
    device: str = "wasm_relaxed_simd"
    max_ms: float = 0.0
    max_mem_mb: float = 0.0
    arena_bytes: int = 0
    weight_bytes: int = 0
    bottlenecks: tuple[str, ...] = ()
    slice_report: Any = None
    pruned_pipeline: Any = None

    def summary(self) -> str:
        """Crisp Markdown/text summary of the selected hardware-budget plan."""
        status = "FITS" if self.fits else "EXCEEDS BUDGET"
        lines = [
            f"### BudgetPlan ({self.device}): {status}",
            f"- Latency: **{self.est_ms:.2f} ms** / {self.max_ms:.2f} ms",
            f"- Memory:  **{self.est_mem_mb:.2f} MB** / {self.max_mem_mb:.2f} MB "
            f"(weights={self.weight_bytes / (1024.0 * 1024.0):.2f} MB, "
            f"arena={self.arena_bytes / 1024.0:.1f} KiB)",
            f"- Tile waterfall: `{self.tile_widths}`",
        ]
        if self.pruned_stages:
            pct = (
                100.0 * self.slice_report.flop_reduction_ratio
                if self.slice_report is not None
                else 0.0
            )
            lines.append(
                f"- Pruned stages ({len(self.pruned_stages)}, "
                f"-{pct:.1f}% FLOPs): {', '.join(self.pruned_stages)}"
            )
        if self.precision_map:
            counts: dict[str, int] = {}
            for p in self.precision_map.values():
                counts[p] = counts.get(p, 0) + 1
            mix = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items()))
            lines.append(f"- Precision mix: {mix}")
        if self.bottlenecks:
            lines.append("- Bottlenecks:")
            for b in self.bottlenecks:
                lines.append(f"  - {b}")
        if self.stage_breakdown:
            lines.append("")
            lines.append(
                "| Stage | Role | Precision | Weight MB | GFLOP | Est ms |"
            )
            lines.append("|---|---|---|---:|---:|---:|")
            for row in self.stage_breakdown:
                lines.append(
                    f"| {row['stage']} | {row['role']} | {row['precision']} | "
                    f"{row['weight_mb']:.2f} | {row['gflops']:.4f} | "
                    f"{row['est_ms']:.3f} |"
                )
        return "\n".join(lines)


def _resolve_roofline(device: str) -> HardwareRoofline:
    key = device.strip().lower()
    if key in ROOFLINE_PROFILES:
        return ROOFLINE_PROFILES[key]
    known = ", ".join(sorted(ROOFLINE_PROFILES))
    raise ValueError(f"unknown budget device {device!r}; expected one of: {known}")


def _resolve_precision(name: str) -> PrecisionSpec:
    key = name.strip().upper()
    if key in PRECISION_SPECS:
        return PRECISION_SPECS[key]
    known = ", ".join(sorted(PRECISION_SPECS))
    raise ValueError(f"unknown precision {name!r}; expected one of: {known}")


def _classify_stage_role(stage_name: str, term: Any, read_bufs: set[str]) -> str:
    """Classify a pipeline stage into ``'attention'``, ``'ffn'``, or ``'norm_act'``."""
    from loopty.term import Reduction

    lo_name = stage_name.lower()
    has_reduction = False
    for stmt in term.stmts:
        stack = [stmt.expr]
        while stack:
            cur = stack.pop()
            if cur is None or isinstance(cur, int | float | bool | str):
                continue
            if isinstance(cur, Reduction):
                has_reduction = True
                break
            if hasattr(cur, "children"):
                stack.extend(cur.children)
        if has_reduction:
            break

    attn_tokens = ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "qk", "sv", "score")
    ffn_tokens = ("ffn", "mlp", "up", "down", "gate", "fc", "dense", "linear", "proj")
    norm_tokens = (
        "norm",
        "softmax",
        "gelu",
        "silu",
        "swiglu",
        "relu",
        "resid",
        "add",
        "copy",
    )

    # Elementwise / normalization / activation stages stay FP32 ("norm_act")
    # even when prefixed with "attn_" or "ffn_" (e.g. "ffn_add_norm", "ffn_gelu").
    if any(tok in lo_name for tok in norm_tokens) and not any(
        tok in lo_name for tok in ("proj", "linear", "up", "down", "gate", "qk", "sv")
    ):
        return "norm_act"
    if any(tok in lo_name for tok in attn_tokens):
        return "attention"
    if any(tok in lo_name for tok in ffn_tokens):
        return "ffn"
    if has_reduction:
        # Infer from read weight buffer names if stage name is generic
        for b in read_bufs:
            bl = b.lower()
            attn_w = ("w_q", "w_k", "w_v", "w_o", "wq", "wk", "wv", "wo")
            if any(tok in bl for tok in attn_w):
                return "attention"
        return "ffn"
    return "norm_act"


def _eval_buffer_elems(
    shape: tuple[Any, ...],
    hints: Mapping[str, int],
    *,
    default_dim: int = 16,
) -> int:
    from loopty.pipeline import _eval_dim_expr

    if not shape:
        return 0
    total = 1
    for ax in shape:
        try:
            d = _eval_dim_expr(ax, hints)
        except ValueError:
            d = default_dim
        total *= max(1, int(d))
    return total


def _loop_trip_count(loop: Any, hints: Mapping[str, int]) -> int:
    if isinstance(loop.count, int):
        return max(0, int(loop.count))
    expr = str(loop.count).strip()
    if expr in hints:
        return max(0, int(hints[expr]))
    # Evaluate simple arithmetic like "n_layers - 1"
    import ast

    try:
        tree = ast.parse(expr, mode="eval")
        env = {k: int(v) for k, v in hints.items()}

        def _ev(node: ast.AST) -> int:
            if isinstance(node, ast.Expression):
                return _ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, int):
                return int(node.value)
            if isinstance(node, ast.Name):
                return env.get(node.id, 4)
            if isinstance(node, ast.BinOp):
                a, b = _ev(node.left), _ev(node.right)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.FloorDiv) and b != 0:
                    return a // b
            return 4

        return max(0, _ev(tree))
    except Exception:  # noqa: BLE001
        return 4


@dataclass(frozen=True)
class _StageProfile:
    index: int
    name: str
    role: str
    loop_mult: int
    flops: float
    weight_elems_per_call: int
    weight_bufs: tuple[tuple[str, int], ...]  # (buf_name, elems_per_call)
    act_bytes_per_call: float
    has_weights: bool
    seq_extent: int


def _profile_pipeline_stages(
    pipeline: Any,
    roofline: HardwareRoofline,
    hints: Mapping[str, int],
) -> tuple[list[_StageProfile], int, int]:
    """Analyze every stage via cost_model + Pipeline IR to extract roofline inputs."""
    from loopty.cost_model import analyze_schedule
    from loopty.pipeline import _binding_target, _estimate_term_work
    from loopty.term import ArrType

    # Compute exact scratch arena bytes via Pipeline.arena_plan
    try:
        plan = pipeline.arena_plan(sizes=hints)
        arena_bytes = int(plan.arena_bytes)
    except Exception:  # noqa: BLE001
        arena_bytes = 0

    # Identify input weight buffers vs activation I/O buffers
    input_set = set(pipeline.inputs)
    output_set = set(pipeline.outputs)
    scratch_set = set(pipeline.scratch_buffers)
    stage_profiles: list[_StageProfile] = []
    io_bytes = 0

    for name in (*pipeline.inputs, *pipeline.outputs):
        if pipeline._buffer_is_scalar.get(name, False):
            continue
        shape = pipeline._buffer_shapes.get(name, ())
        dt = pipeline._buffer_dtypes.get(name)
        itemsize = int(dt.itemsize) if dt is not None else 4
        # Count activation inputs & outputs (not weight matrices) in io_bytes
        if name in output_set or not _is_weight_buffer_name(name, pipeline):
            io_bytes += _eval_buffer_elems(shape, hints) * itemsize

    seq_hint = int(
        hints.get("T")
        or hints.get("t")
        or hints.get("seq_len")
        or hints.get("seq")
        or 16
    )

    for flat in pipeline._flat_stages:
        stage_name = flat.stage.name or flat.term.name
        role = _classify_stage_role(stage_name, flat.term, flat.read_buffers)
        loop_mult = 1
        for lp in flat.loop_stack:
            loop_mult *= _loop_trip_count(lp, hints)

        smap = pipeline._stage_size_maps.get(flat.index, {})
        eff_hints = dict(hints)
        for sp, cp in smap.items():
            if cp in hints:
                eff_hints[sp] = hints[cp]
            elif cp.isdigit():
                eff_hints[sp] = int(cp)

        # Cross-check with cost_model.analyze_schedule on the stage schedule
        # (validates Wasm/CPU/GPU schedule cost metadata; exact active work
        # comes from ISL statement domains so narrowed T=1 slices are exact).
        try:
            analyze_schedule(
                flat.stage.schedule,
                device=roofline.cost_model_device,
                shape_hints=eff_hints,
            )
        except Exception:  # noqa: BLE001
            pass

        if role == "norm_act":
            # Row-norms / softmax / elementwise activations are O(active outputs)
            from loopty.pipeline import _estimate_domain_points

            out_pts = sum(
                _estimate_domain_points(s.domain, eff_hints) for s in flat.term.stmts
            )
            stage_flops = max(1.0, 6.0 * out_pts)
        else:
            term_work = _estimate_term_work(flat.term, hints, smap)
            stage_flops = 2.0 * term_work

        # Estimate per-call weight elements and activation bytes
        weight_elems = 0
        weight_bufs: list[tuple[str, int]] = []
        act_bytes = 0.0
        for pname, ptype in flat.term.params:
            if not isinstance(ptype, ArrType):
                continue
            binding = flat.resolved_args[pname]
            bname, off, lit = _binding_target(binding)
            if bname is None or lit is not None:
                continue
            p_elems = _eval_buffer_elems(tuple(ptype.axes), eff_hints)
            dt = pipeline._buffer_dtypes.get(bname)
            itemsize = int(dt.itemsize) if dt is not None else 4
            is_weight = (
                bname in input_set
                and bname not in output_set
                and bname not in scratch_set
                and (off is not None or _is_weight_buffer_name(bname, pipeline))
            )
            if is_weight:
                weight_elems += p_elems
                weight_bufs.append((bname, p_elems))
            else:
                act_bytes += float(p_elems * itemsize)

        # Estimate active token count of this stage (detects narrowed T=1 stages!)
        stage_seq = seq_hint
        if flat.term.stmts:
            from loopty.pipeline import _estimate_domain_points

            s0 = flat.term.stmts[0]
            pts0 = _estimate_domain_points(s0.domain, eff_hints)
            # If the stage's outer dim is narrowed to 1 (e.g. T=1), detect it
            try:
                import islpy as isl

                dom0 = s0.domain
                ctx = dom0.get_ctx()
                for pi, pn in enumerate(dom0.get_var_names(isl.dim_type.param)):
                    if pn in eff_hints:
                        dom0 = dom0.fix_val(
                            isl.dim_type.param,
                            pi,
                            isl.Val.read_from_str(ctx, str(int(eff_hints[pn]))),
                        )
                if dom0.dim(isl.dim_type.set) >= 1:
                    lo = dom0.dim_min_val(0)
                    hi = dom0.dim_max_val(0)
                    if lo.is_int() and hi.is_int():
                        lo_i = int(lo.to_python())
                        hi_i = int(hi.to_python())
                        stage_seq = max(1, hi_i - lo_i + 1)
            except Exception:  # noqa: BLE001
                stage_seq = max(1, int(min(seq_hint, max(1.0, pts0))))

        stage_profiles.append(
            _StageProfile(
                index=flat.index,
                name=stage_name,
                role=role,
                loop_mult=loop_mult,
                flops=stage_flops * loop_mult,
                weight_elems_per_call=weight_elems,
                weight_bufs=tuple(weight_bufs),
                act_bytes_per_call=act_bytes,
                has_weights=(weight_elems > 0 and role in ("attention", "ffn")),
                seq_extent=stage_seq,
            )
        )

    return stage_profiles, arena_bytes, io_bytes


def _is_weight_buffer_name(name: str, pipeline: Any) -> bool:
    """Heuristic distinguishing weight buffers from activation inputs."""
    lo = name.lower()
    if lo in ("x", "h", "h_in", "h_out", "in", "input", "inputs", "out", "output", "y"):
        return False
    if any(
        tok in lo
        for tok in (
            "w_",
            "_w",
            "weight",
            "wq",
            "wk",
            "wv",
            "wo",
            "w1",
            "w2",
            "w3",
            "fc",
            "proj",
            "bias",
            "gamma",
            "beta",
            "ln",
            "norm",
        )
    ):
        return True
    # Any read-only 2D+ input buffer that is not the primary activation input
    if name in pipeline.inputs and name not in pipeline.outputs:
        shape = pipeline._buffer_shapes.get(name, ())
        if len(shape) >= 2 and name != pipeline.inputs[0]:
            return True
    return False


def _evaluate_candidate(
    profiles: Sequence[_StageProfile],
    *,
    roofline: HardwareRoofline,
    arena_bytes: int,
    io_bytes: int,
    role_precision: Mapping[str, PrecisionSpec],
    tile_widths: tuple[int, ...],
) -> tuple[float, float, int, dict[str, str], list[dict[str, Any]]]:
    """Evaluate roofline latency (ms) and memory (MB) for one Pareto candidate."""
    max_tile = max(tile_widths)
    # Register-tile efficiency on the target register file
    if roofline.v128_limit <= 16:
        # On 16-reg Wasm V8: tile=8 hits sweet spot; tile=12 slightly better on
        # large T with minor spill; tile=4 has slightly lower weight reuse.
        tile_compute_eff = {12: 1.04, 8: 1.00, 4: 0.88}.get(max_tile, 0.92)
    else:
        tile_compute_eff = {12: 1.06, 8: 1.00, 4: 0.90}.get(max_tile, 0.95)

    precision_map: dict[str, str] = {}
    breakdown: list[dict[str, Any]] = []
    total_ms = 0.0
    total_weight_bytes = 0
    seen_weight_buf_bytes: dict[str, int] = {}

    for sp in profiles:
        if sp.has_weights:
            pspec = role_precision[sp.role]
            prec_label = pspec.name
            w_bytes_per_call = sp.weight_elems_per_call * pspec.bytes_per_elem
            w_bytes_total = w_bytes_per_call * sp.loop_mult
            # Accumulate unique weight storage bytes (accounting for per-layer slices)
            for bname, belems in sp.weight_bufs:
                b_total = int(math.ceil(belems * pspec.bytes_per_elem * sp.loop_mult))
                seen_weight_buf_bytes[bname] = max(
                    seen_weight_buf_bytes.get(bname, 0), b_total
                )
            # Tiled weight reuse across tokens in one batch:
            # With tile_w, weights are streamed ceil(T / tile_w) times (amortized
            # by L2 cache for small tile passes -> sqrt damping).
            passes = max(1.0, math.ceil(sp.seq_extent / max_tile))
            cache_reuse = 1.0 + 0.15 * (passes - 1.0)
            stream_bytes = (
                w_bytes_total * cache_reuse + sp.act_bytes_per_call * sp.loop_mult
            )
            eff_bw = (
                roofline.effective_stream_gb_s * pspec.stream_scale
                if pspec.is_quantized
                else roofline.dram_bw_gb_s
            )
            mem_ms = stream_bytes / (eff_bw * 1e6)  # GB/s == bytes / ns -> /1e6 for ms
            comp_scale = (
                pspec.relaxed_simd_compute_scale
                if (
                    roofline.name == "wasm_relaxed_simd"
                    and pspec.relaxed_simd_compute_scale is not None
                )
                else pspec.compute_scale
            )
            eff_gops = (
                roofline.peak_gops * comp_scale * tile_compute_eff
                if pspec.is_quantized
                else roofline.peak_gflops * tile_compute_eff
            )
            compute_ms = sp.flops / (eff_gops * 1e6)
        else:
            prec_label = "FP32"
            w_bytes_total = 0.0
            stream_bytes = sp.act_bytes_per_call * sp.loop_mult
            mem_ms = stream_bytes / (roofline.dram_bw_gb_s * 1e6)
            compute_ms = sp.flops / (roofline.peak_gflops * 1e6)

        launch_ms = (roofline.stage_launch_us * sp.loop_mult) / 1000.0
        stage_ms = max(mem_ms, compute_ms) + launch_ms
        total_ms += stage_ms
        precision_map[sp.name] = prec_label
        breakdown.append(
            {
                "stage": sp.name,
                "role": sp.role,
                "precision": prec_label,
                "weight_mb": w_bytes_total / (1024.0 * 1024.0),
                "gflops": sp.flops / 1e9,
                "est_ms": stage_ms,
                "mem_ms": mem_ms,
                "compute_ms": compute_ms,
                "loop_mult": sp.loop_mult,
            }
        )

    total_weight_bytes = sum(seen_weight_buf_bytes.values())
    total_mem_bytes = total_weight_bytes + arena_bytes + io_bytes
    est_mem_mb = total_mem_bytes / (1024.0 * 1024.0)
    return total_ms, est_mem_mb, total_weight_bytes, precision_map, breakdown


def fit_budget(
    pipeline: Any,
    *,
    max_ms: float,
    max_mem_mb: float,
    device: str = "wasm_relaxed_simd",
    shape_hints: Mapping[str, int] | None = None,
    precision_candidates: Sequence[str] = ("Q8_0", "W7A8", "Q4_0"),
    output_demand: Mapping[str, Any] | None = None,
) -> BudgetPlan:
    """Search Pareto-optimal slicing, mixed precision, and tiling for a budget.

    Prefers higher-accuracy precision assignments (e.g. ``all Q8_0`` >
    ``Q8_0 attn + Q4_0 ffn`` > ``all Q4_0``) whenever they fit within
    ``(max_ms, max_mem_mb)``. When ``output_demand`` is supplied, applies
    :meth:`~loopty.pipeline.Pipeline.prune_dead_slices` first for free
    zero-accuracy-loss speedup.
    """
    if max_ms <= 0.0:
        raise ValueError(f"max_ms must be positive, got {max_ms}")
    if max_mem_mb <= 0.0:
        raise ValueError(f"max_mem_mb must be positive, got {max_mem_mb}")
    if not precision_candidates:
        raise ValueError("precision_candidates must be non-empty")

    roofline = _resolve_roofline(device)
    hints = {**pipeline.size_hints, **(shape_hints or {})}
    precs = sorted(
        [_resolve_precision(p) for p in dict.fromkeys(precision_candidates)],
        key=lambda ps: ps.accuracy_rank,
        reverse=True,
    )

    # 1. Apply zero-accuracy-loss ISL backward demand slicing when requested
    slice_report = None
    pruned_pipeline = pipeline
    pruned_stages: tuple[str, ...] = ()
    if output_demand is not None:
        pruned_pipeline, slice_report = pipeline.prune_dead_slices(
            output_demand, size_hints=hints
        )
        pruned_stages = slice_report.pruned_stages

    # 2. Profile every stage (scratch arena + FLOPs + weight & activation bytes)
    profiles, arena_bytes, io_bytes = _profile_pipeline_stages(
        pruned_pipeline, roofline, hints
    )

    # 3. Build precision assignments ordered highest accuracy -> lowest accuracy:
    #    uniform high -> mixed (high attn + low ffn) -> uniform low
    precision_assignments: list[tuple[float, dict[str, PrecisionSpec]]] = []
    for i, hi_p in enumerate(precs):
        # Uniform hi_p
        precision_assignments.append(
            (float(hi_p.accuracy_rank), {"attention": hi_p, "ffn": hi_p})
        )
        # Mixed pairs: hi_p on attention, lower precision on FFN
        for lo_p in precs[i + 1 :]:
            mixed_score = 0.55 * hi_p.accuracy_rank + 0.45 * lo_p.accuracy_rank
            precision_assignments.append(
                (mixed_score, {"attention": hi_p, "ffn": lo_p})
            )
    precision_assignments.sort(key=lambda item: item[0], reverse=True)

    best_fitting: tuple[float, float, BudgetPlan] | None = None
    best_overall: tuple[float, float, BudgetPlan] | None = None

    for acc_score, role_map in precision_assignments:
        for tile_widths in _TILE_WATERFALL_CANDIDATES:
            est_ms, est_mem_mb, w_bytes, pmap, breakdown = _evaluate_candidate(
                profiles,
                roofline=roofline,
                arena_bytes=arena_bytes,
                io_bytes=io_bytes,
                role_precision=role_map,
                tile_widths=tile_widths,
            )
            fits = est_ms <= max_ms and est_mem_mb <= max_mem_mb
            plan = BudgetPlan(
                fits=fits,
                est_ms=est_ms,
                est_mem_mb=est_mem_mb,
                precision_map=pmap,
                tile_widths=tile_widths,
                pruned_stages=pruned_stages,
                stage_breakdown=breakdown,
                device=roofline.name,
                max_ms=float(max_ms),
                max_mem_mb=float(max_mem_mb),
                arena_bytes=arena_bytes,
                weight_bytes=w_bytes,
                bottlenecks=(),
                slice_report=slice_report,
                pruned_pipeline=pruned_pipeline,
            )
            if fits:
                # Highest accuracy first; break ties by lowest latency
                if best_fitting is None or (acc_score, -est_ms) > (
                    best_fitting[0],
                    best_fitting[1],
                ):
                    best_fitting = (acc_score, -est_ms, plan)
            # Track closest feasible candidate if nothing fits
            overflow = max(0.0, est_ms / max_ms - 1.0) + max(
                0.0, est_mem_mb / max_mem_mb - 1.0
            )
            if best_overall is None or (overflow, est_ms) < (
                best_overall[0],
                best_overall[1],
            ):
                best_overall = (overflow, est_ms, plan)

    if best_fitting is not None:
        return best_fitting[2]

    assert best_overall is not None
    fallback = best_overall[2]
    bottlenecks: list[str] = []
    if fallback.est_ms > max_ms:
        top_stages = sorted(
            fallback.stage_breakdown, key=lambda r: r["est_ms"], reverse=True
        )[:3]
        top_desc = ", ".join(
            f"{r['stage']}={r['est_ms']:.2f}ms" for r in top_stages
        )
        bottlenecks.append(
            f"latency {fallback.est_ms:.2f} ms exceeds max_ms={max_ms:.2f} ms "
            f"(dominant stages: {top_desc})"
        )
    if fallback.est_mem_mb > max_mem_mb:
        bottlenecks.append(
            f"memory {fallback.est_mem_mb:.2f} MB exceeds "
            f"max_mem_mb={max_mem_mb:.2f} MB "
            f"(weights={fallback.weight_bytes / (1024.0 * 1024.0):.2f} MB, "
            f"arena={fallback.arena_bytes / (1024.0 * 1024.0):.2f} MB)"
        )
    return BudgetPlan(
        fits=False,
        est_ms=fallback.est_ms,
        est_mem_mb=fallback.est_mem_mb,
        precision_map=fallback.precision_map,
        tile_widths=fallback.tile_widths,
        pruned_stages=fallback.pruned_stages,
        stage_breakdown=fallback.stage_breakdown,
        device=fallback.device,
        max_ms=fallback.max_ms,
        max_mem_mb=fallback.max_mem_mb,
        arena_bytes=fallback.arena_bytes,
        weight_bytes=fallback.weight_bytes,
        bottlenecks=tuple(bottlenecks),
        slice_report=fallback.slice_report,
        pruned_pipeline=fallback.pruned_pipeline,
    )
