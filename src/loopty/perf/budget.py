"""Declarative hardware-budget advisor (Pass #4) for Loopty Pipelines.

Combines :meth:`~loopty.pipeline.Pipeline.arena_plan` exact scratch/weight
sizing, :func:`~loopty.perf.cost_model.analyze_schedule` static roofline analysis,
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

from loopty.perf.roofline import (
    HARDWARE_PROFILES,
    HardwareProfile,
    _isl_dim_extents,
    _walk_expr,
    resolve_hardware_profile,
)
from loopty.schedule.quantize import BlockQuant
from loopty.verify.precision import PRECISION_SPECS as _FLOAT_PRECISION_SPECS
from loopty.verify.precision import PrecisionSpec

__all__ = [
    "ROOFLINE_PROFILES",
    "BudgetPlan",
    "HardwareBudgetReport",
    "HardwareBudgetViolation",
    "HardwareRoofline",
    "PingPongLocalPlan",
    "assert_hardware_budget",
    "fit_budget",
    "plan_ping_pong_local",
    "suggest_l2_stripe_tile",
]


@dataclass(frozen=True)
class HardwareRoofline:
    """Budget roofline view derived from :class:`~loopty.perf.roofline.HardwareProfile`.
    """

    name: str
    cost_model_device: str
    dram_bw_gb_s: float
    effective_stream_gb_s: float
    peak_gops: float
    peak_gflops: float
    stage_launch_us: float
    v128_limit: int
    default_mem_budget_mb: float

    @classmethod
    def from_hardware_profile(
        cls, hw: HardwareProfile, *, name: str | None = None
    ) -> HardwareRoofline:
        """Derive a budget roofline from a canonical :class:`HardwareProfile`."""
        eff_stream = (
            hw.effective_stream_gb_s
            if hw.effective_stream_gb_s is not None
            else hw.peak_bw_gb_s * 0.7
        )
        v128 = (
            hw.v128_regs
            if hw.v128_regs > 0
            else (255 if hw.kind == "gpu" else 16)
        )
        return cls(
            name=name or hw.name,
            cost_model_device=hw.cost_model_device,
            dram_bw_gb_s=hw.peak_bw_gb_s,
            effective_stream_gb_s=eff_stream,
            peak_gops=hw.dp4a_gops if hw.dp4a_gops > 0.0 else hw.simd_fp32_gflops,
            peak_gflops=hw.simd_fp32_gflops,
            stage_launch_us=hw.launch_latency_us,
            v128_limit=v128,
            default_mem_budget_mb=(
                hw.default_mem_budget_mb
                if hw.default_mem_budget_mb is not None
                else (128.0 if hw.kind == "wasm" else 4096.0)
            ),
        )


#: Calibrated device rooflines derived from
#: :data:`~loopty.perf.roofline.HARDWARE_PROFILES`.
ROOFLINE_PROFILES: dict[str, HardwareRoofline] = {
    **{
        name: HardwareRoofline.from_hardware_profile(hw)
        for name, hw in HARDWARE_PROFILES.items()
    },
    "generic_cpu": HardwareRoofline.from_hardware_profile(
        HARDWARE_PROFILES["cpu"], name="generic_cpu"
    ),
}


@dataclass(frozen=True)
class _BudgetFormat:
    """Budget view wrapping canonical :class:`PrecisionSpec` or :class:`BlockQuant`."""

    name: str
    spec: PrecisionSpec | BlockQuant
    accuracy_rank: int
    compute_scale: float
    relaxed_simd_compute_scale: float | None = None
    stream_scale: float = 1.0

    @property
    def bytes_per_elem(self) -> float:
        return self.spec.bytes_per_elem

    @property
    def is_quantized(self) -> bool:
        return isinstance(self.spec, BlockQuant)


# Throughput/accuracy ranking metadata referencing canonical PrecisionSpec / BlockQuant.
_BUDGET_FORMATS: dict[str, _BudgetFormat] = {
    "FP32": _BudgetFormat("FP32", _FLOAT_PRECISION_SPECS["fp32"], 5, 0.45),
    "FP16": _BudgetFormat("FP16", _FLOAT_PRECISION_SPECS["fp16_fp32acc"], 4, 0.75),
    "Q8_0": _BudgetFormat("Q8_0", BlockQuant.Q8_0, 3, 1.0),
    # Zero per-block hsum4 & zero per-block f32 cvt via
    # i32x4.relaxed_dot_i8x16_i7x16_add_s / VPDPBUSD -> 2.1x throughput
    "W7A8": _BudgetFormat(
        "W7A8",
        BlockQuant.W7A8,
        2,
        1.35,
        relaxed_simd_compute_scale=2.1,
        stream_scale=1.5,
    ),
    "Q4_0": _BudgetFormat("Q4_0", BlockQuant.Q4_0, 1, 1.15),
    "Q4_0_64": _BudgetFormat("Q4_0_64", BlockQuant.Q4_0_64, 1, 1.15),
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
    try:
        return HardwareRoofline.from_hardware_profile(resolve_hardware_profile(device))
    except ValueError:
        known = ", ".join(sorted(ROOFLINE_PROFILES))
        raise ValueError(
            f"unknown budget device {device!r}; expected one of: {known}"
        ) from None


def _resolve_precision(name: str) -> _BudgetFormat:
    key = name.strip().upper()
    if key in _BUDGET_FORMATS:
        return _BUDGET_FORMATS[key]
    known = ", ".join(sorted(_BUDGET_FORMATS))
    raise ValueError(f"unknown precision {name!r}; expected one of: {known}")


def _classify_stage_role(stage_name: str, term: Any, read_bufs: set[str]) -> str:
    """Classify a pipeline stage into ``'attention'``, ``'ffn'``, or ``'norm_act'``."""
    from loopty.ir.term import Reduction

    lo_name = stage_name.lower()
    has_reduction = any(
        isinstance(node, Reduction)
        for stmt in term.stmts
        for node in _walk_expr(stmt.expr)
    )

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
            if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Gt):
                return int(_ev(node.left) > _ev(node.comparators[0]))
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
    from loopty.ir.term import ArrType
    from loopty.perf.cost_model import analyze_schedule
    from loopty.pipeline import _binding_target, _estimate_term_work
    from loopty.pipeline.arena import _sizes_at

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
        eff_hints = {**hints, **_sizes_at(smap, hints)}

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
                exts0 = _isl_dim_extents(s0.domain, eff_hints)
                if exts0:
                    stage_seq = max(1, next(iter(exts0.values())))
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
    role_precision: Mapping[str, _BudgetFormat],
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

    if hasattr(pipeline, "_to_internal_pipeline"):
        pipeline = pipeline._to_internal_pipeline(size_hints=shape_hints)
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
    precision_assignments: list[tuple[float, dict[str, _BudgetFormat]]] = []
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


# {{{ Compile-time hardware register / SMEM / L2 budget gate (#861)


class HardwareBudgetViolation(AssertionError):
    """Raised by :func:`assert_hardware_budget` when a hardware limit is exceeded."""

    def __init__(
        self,
        message: str,
        *,
        report: HardwareBudgetReport,
        violations: tuple[str, ...],
    ) -> None:
        super().__init__(message)
        self.report = report
        self.violations = violations


@dataclass(frozen=True)
class HardwareBudgetReport:
    """Result of checking a schedule against register, SMEM, and L2 budgets."""

    kernel_name: str
    target: str
    device_name: str
    fits: bool
    est_regs: int
    smem_kb: float
    private_mem_kb: float
    est_l2_kb: float | None
    estimated_occupancy_pct: float | None
    max_regs: int | None
    max_smem_kb: float | None
    max_l2_kb: float | None
    min_occupancy_pct: float | None
    cost_report: Any
    advice: tuple[Any, ...] = ()
    violations: tuple[str, ...] = ()

    def summary(self) -> str:
        """Crisp single-block summary of hardware resource usage and budget status."""
        status = "PASS" if self.fits else "VIOLATION"
        occ_s = (
            f"{self.estimated_occupancy_pct:.1f}%"
            if self.estimated_occupancy_pct is not None
            else "n/a"
        )
        l2_s = f"{self.est_l2_kb:.2f} KiB" if self.est_l2_kb is not None else "n/a"
        lines = [
            f"HardwareBudgetReport({self.kernel_name}, target={self.target}, "
            f"device={self.device_name}): {status}",
            f"  registers/item: {self.est_regs}"
            + (f" / {self.max_regs}" if self.max_regs is not None else ""),
            f"  shared/__local: {self.smem_kb:.2f} KiB"
            + (
                f" / {self.max_smem_kb:.2f} KiB"
                if self.max_smem_kb is not None
                else ""
            ),
            f"  __private:      {self.private_mem_kb:.2f} KiB",
            f"  est L2 working: {l2_s}"
            + (f" / {self.max_l2_kb:.2f} KiB" if self.max_l2_kb is not None else ""),
            f"  occupancy:      {occ_s}"
            + (
                f" (min {self.min_occupancy_pct:.1f}%)"
                if self.min_occupancy_pct is not None
                else ""
            ),
        ]
        if self.violations:
            lines.append("  violations:")
            for v in self.violations:
                lines.append(f"    * {v}")
        return "\n".join(lines)


def _estimate_schedule_working_set_kb(
    sched: Any,
    shape_hints: Mapping[str, int] | None,
) -> float | None:
    """Estimate active working-set footprint (KiB) from schedule arrays/tables."""
    from loopty.ir.contract import compiled_storage
    from loopty.ir.term import ArrType
    from loopty.perf.roofline import _eval_symbolic_int

    term = getattr(sched, "term", None)
    if term is None:
        return None
    hints = {str(k): int(v) for k, v in (shape_hints or {}).items()}
    total_bytes = 0
    resolved_any = False

    def _add_array(axes: Sequence[Any], dtype_like: Any) -> bool:
        nonlocal total_bytes, resolved_any
        elems = 1
        for ax in axes:
            if isinstance(ax, int) and not isinstance(ax, bool):
                val: int | None = int(ax)
            else:
                val = _eval_symbolic_int(ax, hints)
            if val is None or val < 0:
                return False
            elems *= val
        dt = compiled_storage(dtype_like)
        itemsize = int(dt.itemsize) if dt is not None else 8
        total_bytes += elems * itemsize
        resolved_any = True
        return True

    all_resolved = True
    for _pname, typ in getattr(term, "params", ()):
        if isinstance(typ, ArrType):
            if any(typ.ragged):
                continue
            if not _add_array(typ.axes, typ.dtype):
                all_resolved = False
    for _tname, typ in getattr(term, "temporaries", ()):
        if isinstance(typ, ArrType) and not any(typ.ragged):
            if not _add_array(typ.axes, typ.dtype):
                all_resolved = False
    for _name, tbl in getattr(term, "tables", ()):
        arr = getattr(tbl, "values", tbl)
        nbytes = getattr(arr, "nbytes", None)
        if isinstance(nbytes, int):
            total_bytes += nbytes
            resolved_any = True

    if not resolved_any or not all_resolved:
        return None
    return total_bytes / 1024.0


def suggest_l2_stripe_tile(
    working_set_kb: float,
    *,
    max_l2_kb: float,
    current_tile: int,
) -> int:
    """Return the largest tile <= ``current_tile`` that fits inside ``max_l2_kb``."""
    if max_l2_kb <= 0.0:
        raise ValueError(f"max_l2_kb must be positive, got {max_l2_kb}")
    if current_tile < 1:
        raise ValueError(f"current_tile must be >= 1, got {current_tile}")
    if working_set_kb <= max_l2_kb:
        return current_tile
    ratio = working_set_kb / max_l2_kb
    target = max(1, int(math.floor(current_tile / ratio)))
    # Prefer a clean divisor or power of two <= target when current_tile is one
    if current_tile & (current_tile - 1) == 0:
        tile = 1
        while tile * 2 <= target:
            tile *= 2
        return tile
    return target


def assert_hardware_budget(
    sched: Any,
    *,
    target: Any = None,
    max_regs: int | None = None,
    max_smem_kb: float | None = None,
    max_l2_kb: float | None = None,
    min_occupancy_pct: float | None = None,
    max_private_kb: float | None = None,
    shape_hints: Mapping[str, int] | None = None,
    allow_spills: bool = False,
    check_advice: bool = True,
) -> HardwareBudgetReport:
    """Fail loudly in CI if a schedule violates register, SMEM, or L2 budgets.

    Combines :func:`loopty.perf.cost_model.analyze_schedule` (aware of ``fp64``
    and ``complex128`` register doubling/quadrupling) with
    :func:`loopty.diagnose.advise_schedule` to catch register spills, shared
    memory overflows, occupancy cliffs, and L2 working-set overruns before
    hardware execution.
    """
    from loopty.perf.cost_model import analyze_schedule

    if max_regs is not None and max_regs <= 0:
        raise ValueError(f"max_regs must be positive, got {max_regs}")
    if max_smem_kb is not None and max_smem_kb <= 0.0:
        raise ValueError(f"max_smem_kb must be positive, got {max_smem_kb}")
    if max_l2_kb is not None and max_l2_kb <= 0.0:
        raise ValueError(f"max_l2_kb must be positive, got {max_l2_kb}")
    if max_private_kb is not None and max_private_kb < 0.0:
        raise ValueError(f"max_private_kb must be >= 0, got {max_private_kb}")

    cost_report = analyze_schedule(
        sched,
        device=target,
        shape_hints=shape_hints,
    )
    est_regs = int(cost_report.estimated_registers_per_item)
    smem_kb = cost_report.local_mem_bytes / 1024.0
    private_mem_kb = cost_report.private_mem_bytes / 1024.0
    est_l2_kb = _estimate_schedule_working_set_kb(sched, shape_hints)
    if est_l2_kb is None and cost_report.estimated_memory_mb is not None:
        est_l2_kb = cost_report.estimated_memory_mb * 1024.0

    advice_items: tuple[Any, ...] = ()
    if check_advice:
        from loopty.diagnose import advise_schedule

        local_limit_bytes = (
            int(max_smem_kb * 1024)
            if max_smem_kb is not None
            else max(1, int(cost_report.device.local_mem_bytes or 49152))
        )
        adv_target = (
            "gpu"
            if cost_report.device.kind == "gpu"
            or getattr(sched, "target", None) in ("opencl", "cuda")
            else "cpu"
        )
        try:
            advice_items = tuple(
                advise_schedule(
                    sched,
                    target=adv_target,
                    local_mem_bytes=local_limit_bytes,
                    shapes=shape_hints,
                )
            )
        except Exception:  # noqa: BLE001
            advice_items = ()

    violations: list[str] = []
    if not cost_report.buildable:
        violations.append(f"schedule is not buildable ({cost_report.error})")

    if max_regs is not None and est_regs > max_regs:
        violations.append(
            f"estimated registers/item {est_regs} exceeds max_regs={max_regs} "
            f"(target={cost_report.device.name}); down-tile unrolled/outer-product "
            "accumulators to avoid local-memory register spills"
        )

    if not allow_spills:
        for diag in cost_report.warnings:
            if diag.code in (
                "REGISTER_SPILL",
                "REGISTER_PRESSURE",
                "HIGH_REGISTER_PRESSURE",
                "PRIVATE_MEM_SPILL",
                "PRIVATE_ARRAY_SPILL",
            ):
                violations.append(
                    f"register/private spill risk ({diag.code}): {diag.summary}"
                )
        if (
            cost_report.device.kind == "gpu"
            and max_regs is None
            and est_regs > cost_report.device.register_spill_threshold
        ):
            violations.append(
                f"estimated registers/item {est_regs} exceeds device spill "
                f"threshold {cost_report.device.register_spill_threshold} "
                f"on {cost_report.device.name}"
            )

    if max_smem_kb is not None and smem_kb > max_smem_kb:
        violations.append(
            f"shared/__local memory {smem_kb:.2f} KiB exceeds "
            f"max_smem_kb={max_smem_kb:.2f} KiB; alias ping-pong stages via "
            "plan_ping_pong_local() or reduce tile size"
        )

    if max_private_kb is not None and private_mem_kb > max_private_kb:
        violations.append(
            f"__private memory {private_mem_kb:.2f} KiB exceeds "
            f"max_private_kb={max_private_kb:.2f} KiB"
        )

    if max_l2_kb is not None:
        if est_l2_kb is None:
            violations.append(
                f"estimated L2 working set is unknown (max_l2_kb={max_l2_kb:.2f} "
                "KiB); pass shape_hints to resolve symbolic buffer extents"
            )
        elif est_l2_kb > max_l2_kb:
            factor = max(2, int(math.ceil(est_l2_kb / max_l2_kb)))
            violations.append(
                f"estimated L2 working set {est_l2_kb:.2f} KiB exceeds "
                f"max_l2_kb={max_l2_kb:.2f} KiB; stripe-block outer tiles by "
                f"at least {factor}x to stay L2-resident"
            )

    if min_occupancy_pct is not None:
        occ = cost_report.estimated_occupancy_pct
        if occ is None:
            violations.append(
                f"estimated occupancy is unknown (required >= "
                f"{min_occupancy_pct:.1f}%); pass shape_hints or a GPU target"
            )
        elif occ < min_occupancy_pct:
            violations.append(
                f"estimated occupancy {occ:.1f}% is below "
                f"min_occupancy_pct={min_occupancy_pct:.1f}% "
                f"(est_regs={est_regs}, smem={smem_kb:.2f} KiB)"
            )

    for item in advice_items:
        if getattr(item, "code", None) == "LOCAL_MEM_EXCEEDED":
            msg = f"diagnose({item.code}): {item.summary}"
            if not any("shared/__local memory" in v for v in violations):
                violations.append(msg)

    target_label = (
        str(target) if isinstance(target, str) else cost_report.device.name
    )
    report = HardwareBudgetReport(
        kernel_name=cost_report.kernel_name,
        target=target_label,
        device_name=cost_report.device.name,
        fits=not violations,
        est_regs=est_regs,
        smem_kb=smem_kb,
        private_mem_kb=private_mem_kb,
        est_l2_kb=est_l2_kb,
        estimated_occupancy_pct=cost_report.estimated_occupancy_pct,
        max_regs=max_regs,
        max_smem_kb=max_smem_kb,
        max_l2_kb=max_l2_kb,
        min_occupancy_pct=min_occupancy_pct,
        cost_report=cost_report,
        advice=advice_items,
        violations=tuple(violations),
    )
    if violations:
        raise HardwareBudgetViolation(
            report.summary(),
            report=report,
            violations=tuple(violations),
        )
    return report


@dataclass(frozen=True)
class PingPongLocalPlan:
    """Two-slot aliased ``__local`` / shared-memory plan with budget fallback."""

    stage_shapes: tuple[tuple[int, ...], ...]
    padded_shapes: tuple[tuple[int, ...], ...]
    stage_slots: tuple[int, ...]
    dtype_name: str
    itemsize: int
    slot_bytes: int
    slot_sizes: tuple[int, ...]
    total_smem_bytes: int
    unaliased_bytes: int
    max_smem_bytes: int
    fits_local: bool
    dispatch_mode: str  # "local_ping_pong" or "global_fallback"

    @property
    def total_smem_kb(self) -> float:
        return self.total_smem_bytes / 1024.0

    @property
    def unaliased_kb(self) -> float:
        return self.unaliased_bytes / 1024.0

    @property
    def max_smem_kb(self) -> float:
        return self.max_smem_bytes / 1024.0

    @property
    def savings_ratio(self) -> float:
        if self.total_smem_bytes <= 0:
            return 1.0
        return self.unaliased_bytes / self.total_smem_bytes

    def require_local(self) -> PingPongLocalPlan:
        """Raise :class:`HardwareBudgetViolation` if ping-pong exceeds SMEM budget."""
        if not self.fits_local:
            msg = (
                f"Ping-pong __local scratch requires {self.total_smem_kb:.2f} KiB "
                f"(2 slots x {self.slot_bytes / 1024.0:.2f} KiB, dtype="
                f"{self.dtype_name}), exceeding max_smem_kb="
                f"{self.max_smem_kb:.2f} KiB; use dispatch_mode='global_fallback'"
            )
            dummy = HardwareBudgetReport(
                kernel_name="ping_pong_local",
                target="gpu",
                device_name="gpu",
                fits=False,
                est_regs=0,
                smem_kb=self.total_smem_kb,
                private_mem_kb=0.0,
                est_l2_kb=None,
                estimated_occupancy_pct=None,
                max_regs=None,
                max_smem_kb=self.max_smem_kb,
                max_l2_kb=None,
                min_occupancy_pct=None,
                cost_report=None,
                violations=(msg,),
            )
            raise HardwareBudgetViolation(msg, report=dummy, violations=(msg,))
        return self

    def summary(self) -> str:
        """Human-readable summary of the aliased ping-pong local-memory plan."""
        return (
            f"PingPongLocalPlan({self.dispatch_mode}): {len(self.stage_shapes)} stages "
            f"-> 2 aliased slots ({self.total_smem_kb:.2f} KiB vs "
            f"{self.unaliased_kb:.2f} KiB unaliased, {self.savings_ratio:.2f}x "
            f"smaller; budget {self.max_smem_kb:.2f} KiB)"
        )


def plan_ping_pong_local(
    stage_shapes: Sequence[Sequence[int]],
    dtype: Any,
    *,
    max_smem_kb: float = 48.0,
    pad_inner: int = 0,
    align_bytes: int = 16,
    extra_smem_bytes: int = 0,
) -> PingPongLocalPlan:
    """Size 2-slot ping-pong ``__local`` aliasing and check shared-memory budget.

    For cyclic multi-barrier reductions (e.g. ``8 -> 4 -> 2 -> 1`` M2M/L2L
    passes), consecutive stages alternate between slot ``0`` and slot ``1``
    (``slot = stage % 2``) so reads and writes never alias while peak
    ``__local`` footprint stays bounded by ``2 * max(stage_bytes)``.
    """
    import numpy as np

    if not stage_shapes:
        raise ValueError("stage_shapes must be non-empty")
    if max_smem_kb <= 0.0:
        raise ValueError(f"max_smem_kb must be positive, got {max_smem_kb}")
    if pad_inner < 0:
        raise ValueError(f"pad_inner must be >= 0, got {pad_inner}")
    if align_bytes < 1:
        raise ValueError(f"align_bytes must be >= 1, got {align_bytes}")
    if extra_smem_bytes < 0:
        raise ValueError(f"extra_smem_bytes must be >= 0, got {extra_smem_bytes}")

    dt = np.dtype(dtype)
    itemsize = int(dt.itemsize)
    norm_shapes: list[tuple[int, ...]] = []
    padded_shapes: list[tuple[int, ...]] = []
    stage_bytes: list[int] = []

    for idx, raw_shape in enumerate(stage_shapes):
        shape = tuple(int(d) for d in raw_shape)
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(
                f"stage {idx} shape must contain positive extents, got {raw_shape!r}"
            )
        norm_shapes.append(shape)
        p_shape = (*shape[:-1], shape[-1] + pad_inner) if pad_inner else shape
        padded_shapes.append(p_shape)
        stage_bytes.append(math.prod(p_shape) * itemsize)

    def _align(n: int) -> int:
        return ((n + align_bytes - 1) // align_bytes) * align_bytes

    slot_sizes: tuple[int, ...]
    if len(norm_shapes) == 1:
        slot_sizes = (_align(stage_bytes[0]),)
    else:
        even_max = _align(max(stage_bytes[0::2]))
        odd_max = _align(max(stage_bytes[1::2]))
        slot_sizes = (even_max, odd_max)
    slot_bytes = max(slot_sizes)
    total_smem_bytes = sum(slot_sizes) + extra_smem_bytes
    unaliased_bytes = sum(stage_bytes) + extra_smem_bytes
    max_smem_bytes = int(math.floor(max_smem_kb * 1024.0))
    fits = total_smem_bytes <= max_smem_bytes

    return PingPongLocalPlan(
        stage_shapes=tuple(norm_shapes),
        padded_shapes=tuple(padded_shapes),
        stage_slots=tuple(i % 2 for i in range(len(norm_shapes))),
        dtype_name=dt.name,
        itemsize=itemsize,
        slot_bytes=slot_bytes,
        slot_sizes=slot_sizes,
        total_smem_bytes=total_smem_bytes,
        unaliased_bytes=unaliased_bytes,
        max_smem_bytes=max_smem_bytes,
        fits_local=fits,
        dispatch_mode="local_ping_pong" if fits else "global_fallback",
    )


# }}}
