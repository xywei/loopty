"""Contraction detection and emitted/optimal ISA pipe selection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loopty.perf.roofline.ast_isl import (
    _collect_reductions_generic,
    _collect_subscripts_generic,
    _dtype_itemsize_and_kind,
    _expr_vars_generic,
)
from loopty.perf.roofline.profiles import (
    HardwareProfile,
)


@dataclass(frozen=True)
class _ContractionInfo:
    stmt_id: str
    out_array: str
    lhs_array: str
    rhs_array: str
    output_axes: tuple[str, ...]
    reduction_axes: tuple[str, ...]
    dtype_kind: str
    itemsize: int
    is_2d_matmul: bool
    is_widening_int: bool


def _temp_enclosing_inames(
    term: Any, arr_types: Mapping[str, Any]
) -> dict[str, set[str]]:
    enclosing: dict[str, set[str]] = {}
    for st in term.stmts:
        w = st.assignee.array
        if w not in arr_types and getattr(st, "kind", "assign") == "assign":
            cur = {n for n in st.inames if not n.startswith(f"{w}_zero_")}
            enclosing[w] = cur if w not in enclosing else (enclosing[w] & cur)
        for aname, _ in _collect_subscripts_generic(st.expr):
            if aname not in arr_types and w != aname:
                cur = set(st.inames)
                enclosing[aname] = (
                    cur if aname not in enclosing else (enclosing[aname] & cur)
                )
    return enclosing


def _detect_contractions(term: Any) -> list[_ContractionInfo]:
    """Detect matrix-multiply / batched GEMM / dot-product contractions in ``Term``."""
    from loopty.ir.term import ArrType

    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    temp_enclosing = _temp_enclosing_inames(term, arr_types)
    found: list[_ContractionInfo] = []

    for stmt in term.stmts:
        out_arr = stmt.assignee.array
        out_vars = (
            set().union(*(_expr_vars_generic(idx) for idx in stmt.assignee.indices))
            if stmt.assignee.indices
            else set()
        )
        if out_arr not in arr_types and out_arr in temp_enclosing:
            out_vars |= temp_enclosing[out_arr] & set(stmt.inames)

        candidates = [
            (tuple(r.inames), r.body)
            for r in _collect_reductions_generic(stmt.expr)
            if getattr(r, "op", "") == "sum"
        ]
        if not candidates and getattr(stmt, "kind", "assign") in ("add", "accumulate"):
            red_axes = tuple(ax for ax in stmt.inames if ax not in out_vars)
            if red_axes:
                candidates.append((red_axes, stmt.expr))

        for red_axes, body in candidates:
            red_set = set(red_axes)
            red_reads: list[tuple[str, set[str]]] = []
            seen_pairs: set[tuple[str, frozenset[str]]] = set()
            for aname, idx_t in _collect_subscripts_generic(body):
                if aname == out_arr:
                    continue
                ivars = (
                    set().union(*(_expr_vars_generic(ix) for ix in idx_t))
                    if idx_t
                    else set()
                )
                if ivars & red_set:
                    sig = (aname, frozenset(ivars))
                    if sig not in seen_pairs:
                        seen_pairs.add(sig)
                        red_reads.append((aname, ivars))
            if len(red_reads) < 2:
                continue

            matched = next(
                (
                    (red_reads[a], red_reads[b])
                    for a in range(len(red_reads))
                    for b in range(a + 1, len(red_reads))
                    if (red_reads[a][1] & red_reads[b][1]) & red_set
                ),
                None,
            )
            if matched is None:
                continue

            (lhs_name, lhs_vars), (rhs_name, rhs_vars) = matched
            is_2d = bool(
                ((lhs_vars & out_vars) - rhs_vars)
                and ((rhs_vars & out_vars) - lhs_vars)
            )
            lhs_sz, lhs_kind = _dtype_itemsize_and_kind(
                getattr(arr_types.get(lhs_name), "dtype", None)
            )
            rhs_sz, rhs_kind = _dtype_itemsize_and_kind(
                getattr(arr_types.get(rhs_name), "dtype", None)
            )
            out_sz, out_kind = _dtype_itemsize_and_kind(
                getattr(arr_types.get(out_arr), "dtype", None)
            )
            is_widening_int = (
                lhs_kind in ("i", "u")
                and rhs_kind in ("i", "u")
                and lhs_sz <= 2
                and rhs_sz <= 2
            )

            found.append(
                _ContractionInfo(
                    stmt_id=stmt.id,
                    out_array=out_arr,
                    lhs_array=lhs_name,
                    rhs_array=rhs_name,
                    output_axes=tuple(sorted(out_vars)),
                    reduction_axes=red_axes,
                    dtype_kind="i" if is_widening_int else out_kind,
                    itemsize=min(lhs_sz, rhs_sz) if is_widening_int else out_sz,
                    is_2d_matmul=is_2d,
                    is_widening_int=is_widening_int,
                )
            )
    return found


def _schedule_step_names_and_kwargs(
    sched: Any,
) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    return [
        (str(item[0]), tuple(item[1]), dict(item[2]))
        for item in (getattr(sched, "_steps", ()) or ())
        if isinstance(item, tuple) and len(item) == 3
    ]


def _handle_axis_name(h: Any) -> str:
    if isinstance(h, str):
        return h.strip()
    bname = getattr(getattr(h, "_binder", None), "name", None)
    if isinstance(bname, str) and bname:
        return bname
    nm = getattr(h, "name", None)
    return nm.split(".")[-1] if (isinstance(nm, str) and nm) else str(h).split(".")[-1]


def _detect_emitted_and_best_pipe(
    term: Any,
    sched: Any | None,
    profile: HardwareProfile,
    contractions: list[_ContractionInfo],
    *,
    target: str = "opencl",
    code: str | None = None,
    allow_mixed_precision: bool = False,
) -> tuple[str, float, str, float, str | None]:
    """Return ``(emitted_pipe, emitted_peak, best_pipe, best_peak, warning)``."""
    from loopty.ir.term import ArrType

    steps = _schedule_step_names_and_kwargs(sched) if sched is not None else []
    step_names = {m for m, _, _ in steps}
    code_s = code or ""
    t_low = (target or "opencl").strip().lower()
    is_cuda = t_low == "cuda" or t_low.startswith("cuda:")

    sizes_kinds = [
        _dtype_itemsize_and_kind(typ.dtype)
        for _, typ in term.params
        if isinstance(typ, ArrType)
    ]
    has_fp64 = any(sz == 8 and k == "f" for sz, k in sizes_kinds)
    has_fp32 = any(sz == 4 and k == "f" for sz, k in sizes_kinds)
    has_fp16 = any(sz == 2 and k == "f" for sz, k in sizes_kinds)
    has_int8 = any(sz == 1 and k in ("i", "u") for sz, k in sizes_kinds)

    used_wmma = (
        "mma_tile" in step_names
        or "wmma::mma_sync" in code_s
        or "wgmma.mma_async" in code_s
    )
    used_dmma_fp64 = used_wmma and (
        "8, 8, 4, double" in code_s
        or "_loopty_wmma_f64_" in code_s
        or any(
            m == "mma_tile" and _dtype_itemsize_and_kind(kw.get("dtype")) == (8, "f")
            for m, _, kw in steps
        )
        or (has_fp64 and not has_fp16 and not has_fp32)
    )
    used_dot_isa = (
        any(m == "vectorize" and kw.get("pattern") is not None for m, _, kw in steps)
        or "quantize" in step_names
        or any(tok in code_s for tok in ("__dp4a", "relaxed_dot", "dpbusd", "vdotq"))
    )
    used_simd = bool({"simd", "vectorize", "tile_waterfall"} & step_names) or any(
        tok in code_s for tok in ("#pragma omp simd", "wasm_v128", "_mm256_", "_mm512_")
    )
    if not used_simd and sched is not None:
        try:
            knl = getattr(sched, "kernel", None)
            if knl is not None:
                from loopy.kernel.data import VectorizeTag

                used_simd = any(
                    isinstance(t, VectorizeTag)
                    for iname in knl.default_entrypoint.inames.values()
                    for t in iname.tags
                )
        except Exception:  # noqa: BLE001
            pass

    is_wasm_rel = "wasm_relaxed_simd" in (profile.name, profile.cost_model_device)
    if used_wmma and profile.supports_tensor_core:
        if used_dmma_fp64 and profile.tensor_fp64_gflops > 0:
            emitted_pipe, emitted_peak = "tensor_fp64", profile.tensor_fp64_gflops
        else:
            emitted_pipe, emitted_peak = "tensor_fp16", profile.tensor_fp16_gflops
    elif used_dot_isa and profile.supports_dp4a:
        emitted_pipe = "wasm_relaxed_dot" if is_wasm_rel else "dp4a"
        emitted_peak = (
            profile.int8_dot_gops if profile.kind != "gpu" else profile.dp4a_gops
        )
    elif used_simd and profile.kind in ("cpu", "wasm"):
        fp64_only = has_fp64 and not has_fp32
        emitted_pipe = (
            profile.cost_model_device
            if profile.kind == "wasm"
            else ("simd_fp64" if fp64_only else "simd_fp32")
        )
        emitted_peak = profile.simd_fp32_gflops * (0.5 if fp64_only else 1.0)
    elif has_fp64 and not has_fp32 and not has_fp16:
        emitted_pipe, emitted_peak = "scalar_fp64", profile.scalar_fp64_gflops
    else:
        emitted_pipe, emitted_peak = "scalar_fp32", profile.scalar_fp32_gflops

    has_2d = any(c.is_2d_matmul for c in contractions)
    has_dot = any(c.is_widening_int for c in contractions) or (
        bool(contractions) and has_int8
    )
    tc_ok = is_cuda and profile.supports_tensor_core

    if has_dot and profile.supports_dp4a:
        best_pipe = (
            "wasm_relaxed_dot" if is_wasm_rel else ("int8_tensor" if tc_ok else "dp4a")
        )
        best_peak = max(
            emitted_peak,
            profile.int8_dot_gops
            if best_pipe in ("wasm_relaxed_dot", "int8_tensor")
            else profile.dp4a_gops,
        )
    elif has_2d and profile.supports_tensor_core:
        if (
            has_fp16 and tc_ok or allow_mixed_precision and profile.kind == "gpu"
        ) and profile.tensor_fp16_gflops > 0:
            best_pipe, best_peak = (
                "tensor_fp16",
                max(emitted_peak, profile.tensor_fp16_gflops),
            )
        elif (
            has_fp64
            and not has_fp32
            and not has_fp16
            and tc_ok
            and profile.tensor_fp64_gflops > 0
        ):
            best_pipe, best_peak = (
                "tensor_fp64",
                max(emitted_peak, profile.tensor_fp64_gflops),
            )
        else:
            best_pipe, best_peak = emitted_pipe, emitted_peak
    elif profile.kind in ("cpu", "wasm"):
        if has_fp64 and not has_fp32:
            best_pipe, best_peak = (
                "simd_fp64",
                max(emitted_peak, profile.simd_fp32_gflops * 0.5),
            )
        else:
            best_pipe = (
                "wasm_simd128"
                if "wasm_simd128" in (profile.name, profile.cost_model_device)
                else "simd_fp32"
            )
            best_peak = max(emitted_peak, profile.simd_fp32_gflops)
    else:
        best_pipe, best_peak = emitted_pipe, emitted_peak

    gap = best_peak / max(1e-9, emitted_peak)
    warning: str | None = None
    if gap >= (1.5 if best_pipe == "tensor_fp64" else 2.0):
        if best_pipe == "tensor_fp16":
            warning = (
                f"Scalar {emitted_pipe.upper()} contraction leaves ~{gap:.1f}x "
                f"Tensor Core pipe ceiling unused ({emitted_peak / 1e3:.1f} vs "
                f"{best_peak / 1e3:.1f} TFLOP/s); see "
                "suggest_optimizations for a step that takes this kernel."
            )
        elif best_pipe == "tensor_fp64":
            warning = (
                f"Scalar {emitted_pipe.upper()} contraction leaves ~{gap:.1f}x "
                f"FP64 DMMA Tensor Core pipe ceiling unused "
                f"({emitted_peak / 1e3:.1f} vs {best_peak / 1e3:.1f} TFLOP/s); "
                "see suggest_optimizations for a step that takes this kernel."
            )
        elif best_pipe in ("wasm_relaxed_dot", "dp4a", "int8_tensor"):
            warning = (
                f"Emitted pipe '{emitted_pipe}' leaves ~{gap:.1f}x widening dot "
                f"('{best_pipe}') ceiling unused ({emitted_peak:.1f} vs "
                f"{best_peak:.1f} GOP/s); consider dot_isa / "
                "vectorize(..., pattern=...)."
            )
        else:
            warning = (
                f"Scalar pipe '{emitted_pipe}' leaves ~{gap:.1f}x SIMD pipe "
                f"('{best_pipe}') ceiling unused ({emitted_peak:.1f} vs "
                f"{best_peak:.1f} GFLOP/s); consider vectorize() / simd()."
            )

    return emitted_pipe, emitted_peak, best_pipe, best_peak, warning
