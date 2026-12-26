"""Stage-by-stage runtime precision tracing and culprit attribution.

Zero heavy top-level imports (preserves Loopty's lazy import boundary)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .codecs import quantize_tensor
from .mixed import (
    _compiled_param_dtype,
    _extract_param_rw,
    _is_floating_or_complex_param,
    _numpy_dtype_for_format,
)
from .spec import (
    PRECISION_SPECS,
    PrecisionPlan,
    PrecisionSpec,
    _check_pos_finite,
    _fmt_num,
    _json_float,
    get_precision_spec,
)


def _format_ulp_spacing(ref_abs: np.ndarray, spec: PrecisionSpec) -> np.ndarray:
    if spec.compute_fmt == "fp64":
        return np.spacing(ref_abs.astype(np.float64))
    if spec.compute_fmt == "fp32":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.spacing(ref_abs.astype(np.float32)).astype(np.float64)
    if spec.compute_fmt == "fp16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            clamped = np.minimum(ref_abs, spec.max_val).astype(np.float16)
            return np.maximum(
                np.spacing(clamped).astype(np.float64), spec.min_subnormal
            )
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.maximum(ref_abs, 1e-300)
        exp = np.where(ref_abs > 0.0, np.floor(np.log2(safe)), 0.0)
    normal_ulp = np.ldexp(
        np.ones_like(ref_abs), exp.astype(np.int32) - spec.mantissa_bits
    )
    return np.where(ref_abs < spec.min_normal, spec.min_subnormal, normal_ulp)


def _rel_l2_error(cand: np.ndarray, ref: np.ndarray) -> float:
    c, r = np.asarray(cand), np.asarray(ref)
    if np.any(~np.isfinite(c)):
        return math.inf
    dt = np.complex128 if (np.iscomplexobj(c) or np.iscomplexobj(r)) else np.float64
    c_f, r_f = c.astype(dt), r.astype(dt)
    diff_norm = float(np.linalg.norm((c_f - r_f).ravel()))
    ref_norm = float(np.linalg.norm(r_f.ravel()))
    return diff_norm if ref_norm == 0.0 else diff_norm / ref_norm


def _compute_err_amplification(
    stage_rel_err: float, incoming_rel_err: float, unit_roundoff: float
) -> float:
    if math.isinf(incoming_rel_err) or math.isnan(incoming_rel_err):
        return 1.0
    if math.isinf(stage_rel_err) or math.isnan(stage_rel_err):
        return math.inf
    return stage_rel_err / max(incoming_rel_err, unit_roundoff, 1e-16)


def _culprit_sort_key(st: StagePrecisionStats) -> tuple[int, float, float]:
    return (
        1 if math.isinf(st.err_amplification) else 0,
        0.0 if math.isnan(st.err_amplification) else st.err_amplification,
        0.0 if math.isnan(st.rel_l2_err) else st.rel_l2_err,
    )


@dataclass(frozen=True)
class StagePrecisionStats:
    """Per-stage, per-tensor telemetry captured by :class:`PrecisionTracer`."""

    stage_name: str
    tensor_name: str
    shape: tuple[int, ...]
    candidate_precision: str
    reference_precision: str
    max_abs: float
    min_nonzero_abs: float
    dynamic_range_decades: float
    n_elements: int
    n_nan: int
    n_inf: int
    n_subnormal: int
    n_overflow_risk: int
    n_underflow_to_zero: int
    rel_l2_err: float
    max_abs_err: float
    ulp_max: float
    incoming_rel_l2_err: float
    err_amplification: float
    recommendations: tuple[str, ...] = ()

    @property
    def has_nonfinite(self) -> bool:
        return self.n_nan > 0 or self.n_inf > 0

    def to_dict(self) -> dict[str, Any]:
        float_fields = (
            "max_abs", "min_nonzero_abs", "dynamic_range_decades",
            "rel_l2_err", "max_abs_err", "ulp_max",
            "incoming_rel_l2_err", "err_amplification",
        )
        plain_fields = (
            "stage_name", "tensor_name", "candidate_precision",
            "reference_precision", "n_elements", "n_nan", "n_inf",
            "n_subnormal", "n_overflow_risk", "n_underflow_to_zero",
        )
        out: dict[str, Any] = {k: getattr(self, k) for k in plain_fields}
        out["shape"] = list(self.shape)
        for k in float_fields:
            out[k] = _json_float(getattr(self, k))
        out["recommendations"] = list(self.recommendations)
        return out


@dataclass(frozen=True)
class PrecisionTraceReport:
    """Complete stage-by-stage mixed-precision diagnostic report."""

    candidate_precision: str
    reference_precision: str
    tol: float
    stages: tuple[StagePrecisionStats, ...]
    passed: bool
    culprit_stage: str | None
    recommendations: tuple[str, ...]
    diagnosis: str

    @property
    def culprit_stats(self) -> StagePrecisionStats | None:
        if self.culprit_stage is None:
            return None
        matches = [s for s in self.stages if s.stage_name == self.culprit_stage]
        return max(matches, key=_culprit_sort_key) if matches else None

    def stage_map(self) -> dict[str, StagePrecisionStats]:
        out: dict[str, StagePrecisionStats] = {}
        for st in self.stages:
            prev = out.get(st.stage_name)
            if prev is None or st.rel_l2_err > prev.rel_l2_err:
                out[st.stage_name] = st
        return out

    def summary(self) -> str:
        """Render a crisp Markdown table and culprit diagnosis."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"## Precision Trace Report: `{self.candidate_precision}` vs "
            f"`{self.reference_precision}` (tol=`{self.tol:.2e}`) — **{status}**",
            "",
            "| Stage | Tensor | Max Abs | Dyn Range (dec) | NaN/Inf | "
            "Ovfl Risk | Underflow | Rel L2 Err | Max Abs Err | ULP Max | "
            "Err Amp | Fixes |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | --- |",
        ]
        for st in self.stages:
            fixes = ", ".join(st.recommendations) if st.recommendations else "-"
            stage_label = (
                f"**{st.stage_name}**"
                if st.stage_name == self.culprit_stage
                else st.stage_name
            )
            lines.append(
                f"| {stage_label} | {st.tensor_name} | {_fmt_num(st.max_abs)} | "
                f"{_fmt_num(st.dynamic_range_decades, precision=2)} | "
                f"{st.n_nan}/{st.n_inf} | {st.n_overflow_risk} | "
                f"{st.n_underflow_to_zero} | {_fmt_num(st.rel_l2_err)} | "
                f"{_fmt_num(st.max_abs_err)} | {_fmt_num(st.ulp_max)} | "
                f"{_fmt_num(st.err_amplification, precision=2)}x | {fixes} |"
            )
        lines.append("")
        if self.culprit_stage is not None:
            lines.append(f"**Culprit Stage:** `{self.culprit_stage}`")
        lines.append(f"**Diagnosis:** {self.diagnosis}")
        if self.recommendations:
            lines.append(
                "**Recommended Fixes:** "
                + ", ".join(f"`{r}`" for r in self.recommendations)
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_precision": self.candidate_precision,
            "reference_precision": self.reference_precision,
            "tol": _json_float(self.tol),
            "passed": self.passed,
            "culprit_stage": self.culprit_stage,
            "recommendations": list(self.recommendations),
            "diagnosis": self.diagnosis,
            "stages": [st.to_dict() for st in self.stages],
        }


class PrecisionTracer:
    """Stateful stage-by-stage mixed-precision telemetry collector."""

    def __init__(
        self,
        *,
        candidate_precision: str | PrecisionSpec | PrecisionPlan = "fp16_fp32acc",
        reference_precision: str | PrecisionSpec | PrecisionPlan = "fp64",
        tol: float = 1e-3,
        auto_suggest_scaling: bool = True,
        per_box_scale: bool = False,
        unscaled_fp8: bool = False,
    ) -> None:
        _check_pos_finite(tol, "tol")
        self.cand_spec = get_precision_spec(candidate_precision)
        self.ref_spec = get_precision_spec(reference_precision)
        self.tol = float(tol)
        self.auto_suggest_scaling = bool(auto_suggest_scaling)
        self.per_box_scale = bool(per_box_scale)
        self.unscaled_fp8 = bool(unscaled_fp8)
        self._records: list[StagePrecisionStats] = []
        self._last_err: float = self.cand_spec.unit_roundoff

    @property
    def records(self) -> tuple[StagePrecisionStats, ...]:
        return tuple(self._records)

    def _suggest_fixes(
        self,
        *,
        max_abs: float,
        dynamic_range_decades: float,
        n_nan: int,
        n_inf: int,
        n_overflow_risk: int,
        n_underflow_to_zero: int,
        rel_l2_err: float,
        err_amplification: float,
        incoming_rel_l2_err: float,
    ) -> tuple[str, ...]:
        spec = self.cand_spec
        fixes: list[str] = []
        range_issue = (
            n_inf > 0
            or n_overflow_risk > 0
            or (math.isfinite(max_abs) and max_abs > 0.5 * spec.max_val)
            or n_underflow_to_zero > 0
        )
        inherited_nonfinite = math.isinf(incoming_rel_l2_err)
        if (
            self.auto_suggest_scaling
            and range_issue
            and not inherited_nonfinite
            and (spec.exponent_bits <= 5 or spec.is_block_scaled)
            and not self.per_box_scale
        ):
            fixes.append("per_box_scale")

        fp32_u = PRECISION_SPECS["fp32"].unit_roundoff
        if spec.accum_unit_roundoff > fp32_u and (
            rel_l2_err > self.tol or err_amplification > 10.0
        ):
            fixes.append("use_fp32_accum")

        if (
            not inherited_nonfinite
            and (rel_l2_err > self.tol or n_nan > 0)
            and (
                err_amplification > 10.0
                or not range_issue
                or (
                    math.isfinite(dynamic_range_decades)
                    and dynamic_range_decades > spec.normal_dynamic_range_decades
                )
            )
        ):
            if spec.unit_roundoff > fp32_u:
                fixes.append("promote_stage_to_fp32")
            elif spec.name == "fp32":
                fixes.append("promote_stage_to_fp64")
        return tuple(dict.fromkeys(fixes))

    def record(
        self,
        stage_name: str,
        candidate_tensor: Any,
        reference_tensor: Any,
        *,
        tensor_name: str = "output",
        incoming_rel_l2_err: float | None = None,
        pre_quant_candidate: Any | None = None,
    ) -> StagePrecisionStats:
        """Record telemetry comparing ``candidate_tensor`` to ``reference_tensor``."""
        spec = self.cand_spec
        cand, ref = np.asarray(candidate_tensor), np.asarray(reference_tensor)
        if cand.shape != ref.shape:
            raise ValueError(
                f"stage {stage_name!r} tensor {tensor_name!r} shape mismatch: "
                f"candidate {cand.shape} vs reference {ref.shape}"
            )

        abs_cand = np.abs(cand).astype(np.float64, copy=False)
        abs_ref = np.abs(ref).astype(np.float64, copy=False)
        abs_pre = (
            np.abs(np.asarray(pre_quant_candidate)).astype(np.float64, copy=False)
            if pre_quant_candidate is not None
            else abs_cand
        )
        n_elements = int(cand.size)
        is_nan, is_inf = np.isnan(cand), np.isinf(cand)
        n_nan, n_inf = int(np.sum(is_nan)), int(np.sum(is_inf))
        finite_mask = np.isfinite(abs_cand)

        if n_elements == 0:
            max_abs = min_nonzero_abs = dyn_decades = 0.0
        elif n_inf > 0:
            max_abs = dyn_decades = math.inf
            nz = abs_cand[finite_mask & (abs_cand > 0.0)]
            min_nonzero_abs = float(np.min(nz)) if nz.size else 0.0
        elif np.any(finite_mask):
            finite_vals = abs_cand[finite_mask]
            max_abs = float(np.max(finite_vals))
            nz = finite_vals[finite_vals > 0.0]
            min_nonzero_abs = float(np.min(nz)) if nz.size else 0.0
            dyn_decades = (
                float(math.log10(max_abs / min_nonzero_abs))
                if (max_abs > 0.0 and min_nonzero_abs > 0.0)
                else 0.0
            )
        else:
            max_abs = dyn_decades = math.nan
            min_nonzero_abs = 0.0

        n_subnormal = int(
            np.sum(finite_mask & (abs_cand > 0.0) & (abs_cand < spec.min_normal))
        )
        if self.per_box_scale:
            overflow_risk_mask = is_inf
        else:
            thr = 0.5 * spec.max_val
            overflow_risk_mask = (
                is_inf
                | (np.isfinite(abs_cand) & (abs_cand > thr))
                | (np.isfinite(abs_pre) & (abs_pre > thr))
                | (np.isfinite(abs_ref) & (abs_ref > thr))
            )
        n_overflow_risk = int(np.sum(overflow_risk_mask))
        n_underflow_to_zero = int(np.sum((abs_ref > 0.0) & (abs_cand == 0.0)))

        rel_l2_err = _rel_l2_error(cand, ref)
        if n_nan > 0 or n_inf > 0:
            max_abs_err = ulp_max = math.inf
        elif n_elements == 0:
            max_abs_err = ulp_max = 0.0
        else:
            cmp_dt = (
                np.complex128
                if np.iscomplexobj(cand) or np.iscomplexobj(ref)
                else np.float64
            )
            diff_abs = np.abs(cand.astype(cmp_dt) - ref.astype(cmp_dt))
            max_abs_err = float(np.max(diff_abs))
            spacing = _format_ulp_spacing(abs_ref, spec)
            with np.errstate(divide="ignore", invalid="ignore"):
                ulps = np.where(spacing > 0.0, diff_abs / spacing, 0.0)
            ulp_max = float(np.max(ulps)) if ulps.size else 0.0

        inc_err = (
            self._last_err
            if incoming_rel_l2_err is None
            else float(incoming_rel_l2_err)
        )
        err_amp = _compute_err_amplification(rel_l2_err, inc_err, spec.unit_roundoff)
        recs = self._suggest_fixes(
            max_abs=max_abs, dynamic_range_decades=dyn_decades,
            n_nan=n_nan, n_inf=n_inf, n_overflow_risk=n_overflow_risk,
            n_underflow_to_zero=n_underflow_to_zero, rel_l2_err=rel_l2_err,
            err_amplification=err_amp, incoming_rel_l2_err=inc_err,
        )
        stats = StagePrecisionStats(
            stage_name=stage_name, tensor_name=tensor_name,
            shape=tuple(int(d) for d in cand.shape),
            candidate_precision=spec.name, reference_precision=self.ref_spec.name,
            max_abs=max_abs, min_nonzero_abs=min_nonzero_abs,
            dynamic_range_decades=dyn_decades, n_elements=n_elements,
            n_nan=n_nan, n_inf=n_inf, n_subnormal=n_subnormal,
            n_overflow_risk=n_overflow_risk,
            n_underflow_to_zero=n_underflow_to_zero, rel_l2_err=rel_l2_err,
            max_abs_err=max_abs_err, ulp_max=ulp_max,
            incoming_rel_l2_err=inc_err, err_amplification=err_amp,
            recommendations=recs,
        )
        self._records.append(stats)
        self._last_err = rel_l2_err
        return stats

    def report(self) -> PrecisionTraceReport:
        """Finalize telemetry into a :class:`PrecisionTraceReport`."""
        stages = tuple(self._records)
        passed = all(
            (not st.has_nonfinite) and st.rel_l2_err <= self.tol for st in stages
        )

        culprit_stage: str | None = None
        if not passed and stages:
            origin = [
                st
                for st in stages
                if st.has_nonfinite and math.isinf(st.err_amplification)
            ]
            if origin:
                culprit_stage = origin[0].stage_name
            else:
                failing = [
                    st for st in stages if st.has_nonfinite or st.rel_l2_err > self.tol
                ]
                culprit_stage = max(
                    failing or list(stages), key=_culprit_sort_key
                ).stage_name

        all_recs = tuple(dict.fromkeys(r for st in stages for r in st.recommendations))
        if passed:
            max_err = max((st.rel_l2_err for st in stages), default=0.0)
            diagnosis = (
                f"All {len(stages)} stage record(s) passed within tol={self.tol:.2e} "
                f"in {self.cand_spec.name} (worst rel_l2_err={max_err:.3e})."
            )
        else:
            culprit = next(
                (st for st in stages if st.stage_name == culprit_stage), None
            )
            if culprit is None:
                diagnosis = f"Trace failed tol={self.tol:.2e} in {self.cand_spec.name}."
            elif culprit.n_inf > 0 or culprit.n_overflow_risk > 0:
                diagnosis = (
                    f"Dynamic-range overflow detected at stage {culprit.stage_name!r} "
                    f"(tensor={culprit.tensor_name!r}, n_inf={culprit.n_inf}, "
                    f"n_overflow_risk={culprit.n_overflow_risk}, "
                    f"max_abs={_fmt_num(culprit.max_abs)}, "
                    f"format max={self.cand_spec.max_val:.1f})."
                )
            elif culprit.n_nan > 0:
                diagnosis = (
                    f"NaN generated at stage {culprit.stage_name!r} "
                    f"(tensor={culprit.tensor_name!r}, n_nan={culprit.n_nan})."
                )
            else:
                diagnosis = (
                    f"Accuracy collapsed at stage {culprit.stage_name!r} "
                    f"(tensor={culprit.tensor_name!r}, "
                    f"rel_l2_err={culprit.rel_l2_err:.3e} > tol={self.tol:.2e}, "
                    f"err_amplification={culprit.err_amplification:.2f}x)."
                )

        return PrecisionTraceReport(
            candidate_precision=self.cand_spec.name,
            reference_precision=self.ref_spec.name,
            tol=self.tol, stages=stages, passed=passed,
            culprit_stage=culprit_stage, recommendations=all_recs,
            diagnosis=diagnosis,
        )


def _map_state_tree(state: Any, leaf_fn: Callable[[Any], Any]) -> Any:
    if isinstance(state, Mapping):
        return {k: _map_state_tree(v, leaf_fn) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(_map_state_tree(v, leaf_fn) for v in state)
    if isinstance(state, list):
        return [_map_state_tree(v, leaf_fn) for v in state]
    return leaf_fn(state)


def _cast_state_to_dtype(state: Any, dtype: type[np.generic]) -> Any:
    def _cast_leaf(val: Any) -> Any:
        if isinstance(val, np.ndarray):
            if val.dtype.kind == "c":
                return val.astype(
                    np.complex128 if dtype is np.float64 else np.complex64, copy=True
                )
            return val.astype(dtype, copy=True) if val.dtype.kind == "f" else val.copy()
        return dtype(val) if isinstance(val, float | np.floating) else val

    return _map_state_tree(state, _cast_leaf)


def _quantize_state(
    state: Any,
    spec: PrecisionSpec,
    *,
    per_box_scale: bool,
    accum_dtype: type[np.generic],
    unscaled_fp8: bool = False,
) -> Any:
    def _quant_leaf(val: Any) -> Any:
        if not isinstance(val, np.ndarray):
            return val
        if val.dtype.kind not in ("f", "c"):
            return val.copy()
        q = quantize_tensor(
            val, spec, per_box_scale=per_box_scale, unscaled_fp8=unscaled_fp8
        )
        if q.dtype.kind == "c":
            return q.astype(
                np.complex128 if accum_dtype is np.float64 else np.complex64, copy=False
            )
        return q.astype(accum_dtype, copy=False)

    return _map_state_tree(state, _quant_leaf)


def _invoke_stage_callable(fn: Callable[..., Any], state: Any) -> Any:
    if isinstance(state, Mapping):
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            return fn(state)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        if len(params) == 1 and params[0].name not in state and not has_var_kw:
            return fn(state)
        kw_kinds = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        if params and all(
            p.name in state or p.default is not inspect.Parameter.empty
            for p in params
            if p.kind in kw_kinds
        ):
            call_kw = (
                dict(state)
                if has_var_kw
                else {p.name: state[p.name] for p in params if p.name in state}
            )
            return fn(**call_kw)
    return fn(state)


def _extract_named_tensors(obj: Any) -> list[tuple[str, np.ndarray]]:
    if isinstance(obj, np.ndarray):
        return [("output", obj)]
    if isinstance(obj, Mapping):
        return [(str(k), v) for k, v in obj.items() if isinstance(v, np.ndarray)]
    if isinstance(obj, tuple | list):
        return [
            (f"output_{i}", v)
            for i, v in enumerate(obj)
            if isinstance(v, np.ndarray)
        ]
    return [("output", np.asarray(obj))]


def _state_rel_l2_error(cand_state: Any, ref_state: Any) -> float:
    cand_t = dict(_extract_named_tensors(cand_state))
    errs = [
        _rel_l2_error(cand_t[name], ref_arr)
        for name, ref_arr in _extract_named_tensors(ref_state)
        if name in cand_t and ref_arr.dtype.kind in ("f", "c")
    ]
    return max(errs) if errs else 0.0


def _trace_loopty_pipeline(
    pipeline: Any,
    inputs: Mapping[str, Any],
    *,
    tracer: PrecisionTracer,
    unscaled_fp8: bool = False,
) -> PrecisionTraceReport:
    """Execute a Loopty :class:`~loopty.pipeline.Pipeline` stage-by-stage."""
    from loopty.ir.term import ArrType
    from loopty.pipeline.arena import (
        LoopStage,
        Stage,
        _binding_target,
        _eval_dim_expr,
        _stage_rw_params,
        _stage_term,
    )

    if not isinstance(inputs, Mapping):
        raise TypeError(
            "tracing a Loopty Pipeline requires a dict/Mapping of named inputs"
        )

    cand_spec, ref_spec = tracer.cand_spec, tracer.ref_spec
    ref_dtype = _numpy_dtype_for_format(ref_spec.accum_fmt)
    cand_accum_dtype = _numpy_dtype_for_format(cand_spec.accum_fmt)

    sizes = pipeline.call_sizes(inputs)

    ref_bufs: dict[str, Any] = {}
    cand_bufs: dict[str, Any] = {}
    buf_errors: dict[str, float] = {}
    for name, val in inputs.items():
        if isinstance(val, np.ndarray):
            if val.dtype.kind in ("f", "c"):
                r_arr = _cast_state_to_dtype(val, ref_dtype)
                c_arr = _quantize_state(
                    val, cand_spec, per_box_scale=tracer.per_box_scale,
                    accum_dtype=cand_accum_dtype, unscaled_fp8=unscaled_fp8,
                )
                ref_bufs[name], cand_bufs[name] = r_arr, c_arr
                buf_errors[name] = _rel_l2_error(c_arr, r_arr)
            else:
                ref_bufs[name], cand_bufs[name], buf_errors[name] = (
                    val.copy(), val.copy(), 0.0
                )
        else:
            ref_bufs[name] = cand_bufs[name] = val

    all_bufs = (
        set(pipeline._buffer_shapes)
        | set(pipeline._output_specs)
        | set(pipeline._scratch_specs)
    )
    for bname in all_bufs:
        if bname in ref_bufs or pipeline._buffer_is_scalar.get(bname, False):
            continue
        shape_expr = pipeline._buffer_shapes.get(bname)
        if not shape_expr:
            continue
        shape = tuple(_eval_dim_expr(ax, sizes) for ax in shape_expr)
        dt = pipeline._buffer_dtypes.get(bname, np.dtype(np.float64))
        if dt.kind in ("f", "c"):
            ref_bufs[bname] = np.zeros(
                shape, dtype=np.complex128 if dt.kind == "c" else ref_dtype
            )
            cand_bufs[bname] = np.zeros(
                shape, dtype=np.complex64 if dt.kind == "c" else cand_accum_dtype
            )
        else:
            ref_bufs[bname] = np.zeros(shape, dtype=dt)
            cand_bufs[bname] = np.zeros(shape, dtype=dt)
        buf_errors[bname] = 0.0

    stage_counter = 0

    def _q_scalar(v: Any) -> Any:
        if not isinstance(v, float | np.floating):
            return v
        return float(
            quantize_tensor(
                np.asarray(v, dtype=np.float64), cand_spec, unscaled_fp8=unscaled_fp8
            ).item()
        )

    def _run_nodes(nodes: Sequence[Any], loop_env: dict[str, int]) -> None:
        nonlocal stage_counter
        for node in nodes:
            if isinstance(node, LoopStage):
                for it in range(_eval_dim_expr(node.count, {**sizes, **loop_env})):
                    _run_nodes(node.stages, {**loop_env, node.var: it})
                continue
            assert isinstance(node, Stage)
            term = _stage_term(node)
            reads, writes = _stage_rw_params(term)
            base_kern = getattr(node.schedule, "source", node.schedule)
            unbound = tuple(getattr(base_kern, "unbound_type_params", ()))
            if unbound:
                ref_kern = base_kern.specialize({dt: ref_dtype for dt in unbound})
                cand_kern = base_kern.specialize(
                    {dt: cand_accum_dtype for dt in unbound}
                )
            else:
                ref_kern = cand_kern = base_kern

            stage_label = node.name or getattr(
                base_kern, "__name__", f"stage_{stage_counter}"
            )
            if loop_env:
                suffix = ",".join(f"{k}={v}" for k, v in loop_env.items())
                stage_label = f"{stage_label}[{suffix}]"
            stage_counter += 1

            read_errs = [
                buf_errors[tb]
                for pname, ptype in term.params
                if pname in reads and isinstance(ptype, ArrType)
                for tb, _, _ in (_binding_target(node.args.get(pname, pname)),)
                if tb in buf_errors
            ]
            incoming_err = max(read_errs) if read_errs else cand_spec.unit_roundoff

            ref_call: dict[str, Any] = {}
            cand_call: dict[str, Any] = {}
            written_targets: list[tuple[str, str]] = []
            for pname, ptype in term.params:
                target_buf, _off, lit = _binding_target(node.args.get(pname, pname))
                if target_buf is None and lit is not None:
                    ref_call[pname] = lit
                    cand_call[pname] = _q_scalar(lit) if isinstance(lit, float) else lit
                    continue
                assert target_buf is not None
                if target_buf in loop_env:
                    ref_call[pname] = cand_call[pname] = loop_env[target_buf]
                    continue
                if isinstance(ptype, ArrType):
                    exp_dt = _compiled_param_dtype(ptype)
                    rv, cv = ref_bufs[target_buf], cand_bufs[target_buf]
                    ref_call[pname] = (
                        rv.astype(exp_dt, copy=True)
                        if exp_dt is not None and rv.dtype != exp_dt
                        else rv
                    )
                    cand_call[pname] = (
                        cv.astype(exp_dt, copy=True)
                        if exp_dt is not None and cv.dtype != exp_dt
                        else cv
                    )
                    if pname in writes:
                        written_targets.append((pname, target_buf))
                else:
                    ref_call[pname] = ref_bufs[target_buf]
                    cand_call[pname] = _q_scalar(cand_bufs[target_buf])

            ref_kern(**ref_call)
            cand_kern(**cand_call)
            for pname, target_buf in written_targets:
                r_out, c_pre = ref_call[pname], cand_call[pname]
                ref_bufs[target_buf] = r_out
                if r_out.dtype.kind not in ("f", "c"):
                    cand_bufs[target_buf] = c_pre
                    continue
                c_quant = quantize_tensor(
                    c_pre, cand_spec,
                    per_box_scale=tracer.per_box_scale, unscaled_fp8=unscaled_fp8,
                )
                cand_bufs[target_buf] = c_quant.astype(
                    np.complex64 if c_quant.dtype.kind == "c" else cand_accum_dtype,
                    copy=False,
                )
                st = tracer.record(
                    stage_label, c_quant, r_out, tensor_name=target_buf,
                    incoming_rel_l2_err=incoming_err, pre_quant_candidate=c_pre,
                )
                buf_errors[target_buf] = st.rel_l2_err

    _run_nodes(pipeline.stages, {})
    return tracer.report()


def _trace_loopty_kernel_or_schedule(
    obj: Any,
    inputs: Any,
    *,
    tracer: PrecisionTracer,
    unscaled_fp8: bool = False,
) -> PrecisionTraceReport:
    """Trace a Loopty ``@kernel`` or ``Schedule`` in ref and candidate precision."""
    if not isinstance(inputs, Mapping):
        raise TypeError(
            "tracing a Loopty Kernel or Schedule requires a dict/Mapping of inputs"
        )
    base_kern = getattr(obj, "source", obj)
    term = base_kern.term
    reads, writes, param_types = _extract_param_rw(term)
    cand_spec, ref_spec = tracer.cand_spec, tracer.ref_spec
    ref_dtype = _numpy_dtype_for_format(ref_spec.accum_fmt)
    cand_accum_dtype = _numpy_dtype_for_format(cand_spec.accum_fmt)

    if hasattr(base_kern, "refine_precision"):
        ref_kern = base_kern.refine_precision(ref_dtype)
        cand_kern = base_kern.refine_precision(cand_accum_dtype)
    elif getattr(base_kern, "unbound_type_params", ()):
        unbound = base_kern.unbound_type_params
        ref_kern = base_kern.specialize({dt: ref_dtype for dt in unbound})
        cand_kern = base_kern.specialize({dt: cand_accum_dtype for dt in unbound})
    else:
        ref_kern = cand_kern = base_kern

    ref_call: dict[str, Any] = {}
    cand_call: dict[str, Any] = {}
    in_errs: list[float] = []
    for name, val in inputs.items():
        ptype = param_types.get(name)
        is_fp = ptype is not None and _is_floating_or_complex_param(ptype)
        if isinstance(val, np.ndarray):
            if is_fp or val.dtype.kind in ("f", "c"):
                r_arr = _cast_state_to_dtype(val, ref_dtype)
                c_arr = _quantize_state(
                    val,
                    cand_spec,
                    per_box_scale=tracer.per_box_scale,
                    accum_dtype=cand_accum_dtype,
                    unscaled_fp8=unscaled_fp8,
                )
                ref_call[name], cand_call[name] = r_arr, c_arr
                if name in reads:
                    in_errs.append(_rel_l2_error(c_arr, r_arr))
            else:
                ref_call[name], cand_call[name] = val.copy(), val.copy()
        elif isinstance(val, float | np.floating):
            ref_call[name] = ref_dtype(val)
            q_s = quantize_tensor(
                np.asarray(val, dtype=np.float64), cand_spec, unscaled_fp8=unscaled_fp8
            )
            cand_call[name] = cand_accum_dtype(q_s.item())
        else:
            ref_call[name] = cand_call[name] = val

    ref_kern(**ref_call)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        cand_kern(**cand_call)

    stage_name = getattr(base_kern, "__name__", term.name)
    incoming_err = max(in_errs) if in_errs else cand_spec.unit_roundoff
    for name in sorted(writes):
        if name not in ref_call or not isinstance(ref_call[name], np.ndarray):
            continue
        r_out, c_pre = ref_call[name], cand_call[name]
        if r_out.dtype.kind not in ("f", "c"):
            continue
        c_quant = quantize_tensor(
            c_pre,
            cand_spec,
            per_box_scale=tracer.per_box_scale,
            unscaled_fp8=unscaled_fp8,
        )
        tracer.record(
            stage_name,
            c_quant,
            r_out,
            tensor_name=name,
            incoming_rel_l2_err=incoming_err,
            pre_quant_candidate=c_pre,
        )
    return tracer.report()


def trace_precision(
    stages_or_fn: Any,
    inputs: Any,
    *,
    candidate_precision: str | PrecisionSpec | PrecisionPlan = "fp16_fp32acc",
    reference_precision: str | PrecisionSpec | PrecisionPlan = "fp64",
    tol: float = 1e-3,
    auto_suggest_scaling: bool = True,
    per_box_scale: bool = False,
    unscaled_fp8: bool = False,
) -> PrecisionTraceReport:
    """Execute a multi-stage computation in reference & candidate precision and
    return stage-by-stage telemetry with exact culprit diagnosis.
    """
    tracer = PrecisionTracer(
        candidate_precision=candidate_precision,
        reference_precision=reference_precision,
        tol=tol,
        auto_suggest_scaling=auto_suggest_scaling,
        per_box_scale=per_box_scale,
        unscaled_fp8=unscaled_fp8,
    )
    if (
        type(stages_or_fn).__name__ == "Pipeline"
        and type(stages_or_fn).__module__.startswith("loopty")
    ):
        return _trace_loopty_pipeline(
            stages_or_fn, inputs, tracer=tracer, unscaled_fp8=unscaled_fp8
        )
    if (
        type(stages_or_fn).__name__ in ("Schedule", "Kernel")
        and type(stages_or_fn).__module__.startswith("loopty")
    ):
        return _trace_loopty_kernel_or_schedule(
            stages_or_fn, inputs, tracer=tracer, unscaled_fp8=unscaled_fp8
        )

    stage_list: list[tuple[str, Callable[..., Any]]]
    if callable(stages_or_fn):
        stage_list = [(getattr(stages_or_fn, "__name__", "stage_0"), stages_or_fn)]
    elif isinstance(stages_or_fn, Mapping):
        stage_list = [(str(k), v) for k, v in stages_or_fn.items()]
    elif isinstance(stages_or_fn, Sequence):
        stage_list = []
        for idx, item in enumerate(stages_or_fn):
            if isinstance(item, tuple) and len(item) == 2 and callable(item[1]):
                stage_list.append((str(item[0]), item[1]))
            elif callable(item):
                stage_list.append((getattr(item, "__name__", f"stage_{idx}"), item))
            else:
                raise TypeError(
                    f"expected (stage_name, callable) pair or callable at index {idx}, "
                    f"got {item!r}"
                )
    else:
        raise TypeError(
            "trace_precision expects a Pipeline, callable, dict of callables, or "
            f"list of (stage_name, callable) pairs, got {type(stages_or_fn).__name__}"
        )
    if not stage_list:
        raise ValueError("trace_precision requires at least one stage")

    cand_spec, ref_spec = tracer.cand_spec, tracer.ref_spec
    ref_dtype = _numpy_dtype_for_format(ref_spec.accum_fmt)
    cand_accum_dtype = _numpy_dtype_for_format(cand_spec.accum_fmt)
    ref_state = _cast_state_to_dtype(inputs, ref_dtype)
    cand_state = _quantize_state(
        inputs, cand_spec, per_box_scale=per_box_scale,
        accum_dtype=cand_accum_dtype, unscaled_fp8=unscaled_fp8,
    )
    incoming_err = _state_rel_l2_error(cand_state, ref_state)

    for stage_name, fn in stage_list:
        ref_out = _invoke_stage_callable(fn, ref_state)
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            cand_pre = _invoke_stage_callable(fn, cand_state)
        cand_out = _quantize_state(
            cand_pre, cand_spec, per_box_scale=per_box_scale,
            accum_dtype=cand_accum_dtype, unscaled_fp8=unscaled_fp8,
        )
        cand_pre_map = dict(_extract_named_tensors(cand_pre))
        cand_out_map = dict(_extract_named_tensors(cand_out))

        stage_errs: list[float] = []
        for tname, ref_arr in _extract_named_tensors(ref_out):
            if tname not in cand_out_map:
                continue
            st = tracer.record(
                stage_name, cand_out_map[tname], ref_arr, tensor_name=tname,
                incoming_rel_l2_err=incoming_err,
                pre_quant_candidate=cand_pre_map.get(tname),
            )
            stage_errs.append(st.rel_l2_err)

        if isinstance(ref_state, Mapping) and isinstance(ref_out, Mapping):
            ref_state = {**ref_state, **ref_out}
            cand_state = {**cand_state, **cand_out}
        else:
            ref_state, cand_state = ref_out, cand_out
        incoming_err = max(stage_errs) if stage_errs else incoming_err

    return tracer.report()
