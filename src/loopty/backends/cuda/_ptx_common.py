"""Shared CUDA PTX/MMA/mask/epilogue codegen helpers for Loopty Stage-2 emitters.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, ``pyopencl``, or ``lanky``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loopty.verify.tcb_gate import (
    DomainContractCertificate,
    UnsupportedTemplateLowering,
)

__all__ = [
    "CudaDtypeSpec",
    "attention_mask_bounds",
    "cp_async_ptx_helpers",
    "emit_cp_async_ring_pipeline",
    "emit_pair_epilogue_store",
    "emit_warp_quad_softmax",
    "reconcile_mask_and_window",
    "resolve_half_dtype",
    "resolve_out_dtype",
    "validate_in",
]


@dataclass(frozen=True)
class CudaDtypeSpec:
    """Canonical CUDA C++ / PTX metadata for a floating-point storage type."""

    name: str
    header: str
    c_type: str
    vec2_type: str
    ptx_tag: str
    from_f32: str
    pack_f32x2: str
    vec2_to_f32x2: str


_F16_SPEC = CudaDtypeSpec(
    name="float16",
    header="#include <cuda_fp16.h>",
    c_type="half",
    vec2_type="__half2",
    ptx_tag="f16",
    from_f32="__float2half_rn",
    pack_f32x2="__floats2half2_rn",
    vec2_to_f32x2="__half22float2",
)

_BF16_SPEC = CudaDtypeSpec(
    name="bfloat16",
    header="#include <cuda_bf16.h>",
    c_type="__nv_bfloat16",
    vec2_type="__nv_bfloat162",
    ptx_tag="bf16",
    from_f32="__float2bfloat16",
    pack_f32x2="__floats2bfloat162_rn",
    vec2_to_f32x2="__bfloat1622float2",
)

_F32_SPEC = CudaDtypeSpec(
    name="float32",
    header="",
    c_type="float",
    vec2_type="float2",
    ptx_tag="f32",
    from_f32="",
    pack_f32x2="make_float2",
    vec2_to_f32x2="",
)

_HALF_ALIASES: dict[str, CudaDtypeSpec] = {
    "float16": _F16_SPEC,
    "fp16": _F16_SPEC,
    "f16": _F16_SPEC,
    "half": _F16_SPEC,
    "bfloat16": _BF16_SPEC,
    "bf16": _BF16_SPEC,
}

_OUT_ALIASES: dict[str, CudaDtypeSpec] = {
    **_HALF_ALIASES,
    "float32": _F32_SPEC,
    "fp32": _F32_SPEC,
    "f32": _F32_SPEC,
    "float": _F32_SPEC,
}


def resolve_half_dtype(dtype: str, *, context: str = "CUDA") -> CudaDtypeSpec:
    """Resolve an FP16/BF16 dtype string to its :class:`CudaDtypeSpec`."""
    spec = _HALF_ALIASES.get(dtype.strip().lower())
    if spec is None:
        raise ValueError(
            f"unsupported {context} dtype {dtype!r}; expected 'float16' or 'bfloat16'"
        )
    return spec


def resolve_out_dtype(out_dtype: str) -> CudaDtypeSpec:
    """Resolve an output dtype string (FP32/FP16/BF16) to its :class:`CudaDtypeSpec`."""
    spec = _OUT_ALIASES.get(out_dtype.strip().lower())
    if spec is None:
        raise ValueError(
            f"unsupported output dtype {out_dtype!r}; "
            "expected 'float32', 'float16', or 'bfloat16'"
        )
    return spec


def validate_in(name: str, value: Any, allowed: tuple[Any, ...]) -> None:
    """Raise ``ValueError`` if ``value`` is not one of ``allowed``."""
    if value not in allowed:
        raise ValueError(f"{name} must be in {allowed}, got {value}")


def reconcile_mask_and_window(
    cert: DomainContractCertificate,
    *,
    template_name: str,
    mask: str | None,
    window: int | None,
) -> tuple[str, int | None]:
    """Reconcile caller-supplied ``(mask, window)`` against a TCB certificate."""
    eff_mask = cert.matched_mask
    if mask is not None and mask != eff_mask:
        raise UnsupportedTemplateLowering(
            f"TCB domain-contract mismatch for {template_name!r}: kernel domain "
            f"matched {eff_mask!r} but caller requested mask={mask!r}",
            template_name=template_name,
            stmt_id=",".join(cert.checked_stmts),
            constraint=f"matched={eff_mask}, requested={mask}",
        )
    if eff_mask != "sliding_window":
        if window is not None:
            raise ValueError(f"mask={eff_mask!r} does not accept window={window!r}")
        return eff_mask, None

    meta_win = cert.details.get("mask_meta", {}).get("window")
    if isinstance(meta_win, int):
        if window is not None and window != meta_win:
            raise UnsupportedTemplateLowering(
                f"TCB domain-contract mismatch for {template_name!r}: kernel "
                f"sliding_window width is {meta_win} but caller requested "
                f"window={window}",
                template_name=template_name,
                stmt_id=",".join(cert.checked_stmts),
                constraint=f"window={meta_win} != {window}",
            )
        eff_win: int | None = meta_win
    else:
        eff_win = window

    if not isinstance(eff_win, int) or isinstance(eff_win, bool) or eff_win < 1:
        raise ValueError(
            f"mask='sliding_window' requires a positive integer window, got {eff_win!r}"
        )
    return eff_mask, eff_win


def cp_async_ptx_helpers(prefix: str = "") -> str:
    """Emit ``sm_80+`` ``cp.async.cg.shared.global`` inline PTX helpers + fallback."""
    p = prefix
    return f"""#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void {p}cp_async_cg_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(
        __cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}}

__device__ __forceinline__ void {p}cp_async_commit_group()
{{
    asm volatile("cp.async.commit_group;\\n" ::: "memory");
}}

template <int N>
__device__ __forceinline__ void {p}cp_async_wait_group()
{{
    asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}}

__device__ __forceinline__ void {p}cp_async_wait_all()
{{
    asm volatile("cp.async.wait_all;\\n" ::: "memory");
}}
#else
__device__ __forceinline__ void {p}cp_async_cg_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    *reinterpret_cast<uint4 *>(smem_ptr) =
        *reinterpret_cast<const uint4 *>(gmem_ptr);
}}
__device__ __forceinline__ void {p}cp_async_commit_group() {{}}
template <int N>
__device__ __forceinline__ void {p}cp_async_wait_group() {{}}
__device__ __forceinline__ void {p}cp_async_wait_all() {{}}
#endif"""


def attention_mask_bounds(
    mask: str,
    window: int | None,
    *,
    block_r: int,
    block_c: int,
    clamp_n_kv: bool = True,
) -> tuple[str, str, str]:
    """Return ``(mask_tag, blk_bounds_c, valid_expr_c)`` for an attention mask."""
    n_blocks_expr = (
        f"(n_kv + {block_c - 1}) / {block_c}" if clamp_n_kv else f"n_kv / {block_c}"
    )
    kv_guard = " && c_global < n_kv" if clamp_n_kv else ""
    if mask == "dense":
        if window is not None:
            raise ValueError(f"mask='dense' does not accept window={window!r}")
        bounds = (
            f"    const int n_blocks = {n_blocks_expr};\n"
            "    const int blk_start = 0;\n"
            "    const int blk_end = n_blocks;"
        )
        return ("dense", bounds, "(c_global < n_kv)" if clamp_n_kv else "")
    if mask == "causal":
        if window is not None:
            raise ValueError(f"mask='causal' does not accept window={window!r}")
        bounds = (
            f"    const int n_blocks = {n_blocks_expr};\n"
            "    const int blk_start = 0;\n"
            f"    const int n_seen = (q_row_base + {block_r - 1}) / {block_c} + 1;\n"
            "    const int blk_end = (n_seen < n_blocks) ? n_seen : n_blocks;"
        )
        return ("causal", bounds, f"(c_global <= r_global{kv_guard})")
    if mask == "sliding_window":
        if not isinstance(window, int) or isinstance(window, bool) or window < 1:
            raise ValueError(
                f"mask='sliding_window' requires a positive integer window, "
                f"got {window!r}"
            )
        bounds = (
            f"    constexpr int WINDOW = {window};\n"
            f"    const int n_blocks = {n_blocks_expr};\n"
            "    const int min_col = q_row_base - WINDOW + 1;\n"
            f"    const int blk_start = (min_col > 0) ? (min_col / {block_c}) : 0;\n"
            f"    const int n_seen = (q_row_base + {block_r - 1}) / {block_c} + 1;\n"
            "    const int blk_end = (n_seen < n_blocks) ? n_seen : n_blocks;"
        )
        valid = (
            f"((c_global <= r_global) && (c_global > r_global - WINDOW){kv_guard})"
            if clamp_n_kv
            else "(c_global <= r_global) && (c_global > r_global - WINDOW)"
        )
        return (f"win{window}", bounds, valid)
    raise ValueError(
        f"unsupported attention mask {mask!r}; expected "
        "'dense', 'causal', or 'sliding_window'"
    )


def emit_cp_async_ring_pipeline(
    stages: int,
    *,
    iter_var: str,
    start_var: str,
    end_var: str,
    stage_stmt: Callable[[str, str, str], str],
    cur_var: str = "cur_stage",
    nxt_var: str = "nxt_stage",
) -> tuple[str, str]:
    """Emit 2-stage or 3-stage ``cp.async`` ring prologue and per-iteration step.

    ``stage_stmt(stage_expr, blk_expr, indent)`` returns the C++ statements that
    issue ``cp.async`` loads for logical tile ``blk_expr`` into ring slot
    ``stage_expr`` (excluding ``cp_async_commit_group()``).
    """
    iter_rel = iter_var if start_var == "0" else f"({iter_var} - {start_var})"
    if stages == 2:
        prologue = (
            f"    if ({start_var} < {end_var}) {{\n"
            f"{stage_stmt('0', start_var, '        ')}\n"
            "        cp_async_commit_group();\n"
            "    }"
        )
        step = (
            f"        const int {cur_var} = {iter_rel} & 1;\n"
            f"        const int {nxt_var} = {cur_var} ^ 1;\n"
            f"        if ({iter_var} + 1 < {end_var}) {{\n"
            f"{stage_stmt(nxt_var, f'({iter_var} + 1)', '            ')}\n"
            "            cp_async_commit_group();\n"
            "            cp_async_wait_group<1>();\n"
            "        } else {\n"
            "            cp_async_wait_all();\n"
            "        }\n"
            "        __syncthreads();"
        )
        return prologue, step

    blk_init = "st" if start_var == "0" else f"{start_var} + st"
    prologue = (
        "    #pragma unroll\n"
        "    for (int st = 0; st < 2; ++st) {\n"
        f"        const int pf_blk = {blk_init};\n"
        f"        if (pf_blk < {end_var}) {{\n"
        f"{stage_stmt('st', 'pf_blk', '            ')}\n"
        "            cp_async_commit_group();\n"
        "        }\n"
        "    }"
    )
    step = (
        f"        const int _iter_idx = {iter_rel};\n"
        f"        const int {cur_var} = _iter_idx % 3;\n"
        f"        if ({iter_var} + 2 < {end_var}) {{\n"
        "            const int pf_stage = (_iter_idx + 2) % 3;\n"
        f"{stage_stmt('pf_stage', f'({iter_var} + 2)', '            ')}\n"
        "            cp_async_commit_group();\n"
        "            cp_async_wait_group<2>();\n"
        f"        }} else if ({iter_var} + 1 < {end_var}) {{\n"
        "            cp_async_wait_group<1>();\n"
        "        } else {\n"
        "            cp_async_wait_all();\n"
        "        }\n"
        "        __syncthreads();"
    )
    return prologue, step


def emit_pair_epilogue_store(
    out_spec: CudaDtypeSpec,
    top0: str,
    top1: str,
    bot0: str,
    bot1: str,
    *,
    indent: str = " " * 16,
) -> str:
    """Emit vectorized 2-element top/bot register-to-global epilogue stores."""
    v2 = out_spec.vec2_type
    pack = out_spec.pack_f32x2
    return (
        f"{indent}if (r_top < n_q) {{\n"
        f"{indent}    *reinterpret_cast<{v2} *>(\n"
        f"{indent}        o_head + static_cast<size_t>(r_top) * D + col_off) =\n"
        f"{indent}        {pack}({top0} * inv_l_top, {top1} * inv_l_top);\n"
        f"{indent}}}\n"
        f"{indent}if (r_bot < n_q) {{\n"
        f"{indent}    *reinterpret_cast<{v2} *>(\n"
        f"{indent}        o_head + static_cast<size_t>(r_bot) * D + col_off) =\n"
        f"{indent}        {pack}({bot0} * inv_l_bot, {bot1} * inv_l_bot);\n"
        f"{indent}}}"
    )


def emit_warp_quad_softmax(
    *,
    valid_expr: str,
    pack_fn: str,
    n_tiles_8: str,
    n_tiles_16: str,
    s_elem: Callable[[str, int], str],
    p_elem: Callable[[str, int], str],
    m_top: str,
    m_bot: str,
    l_top: str,
    l_bot: str,
    o_rescale_code: str,
    indent: str = " " * 12,
) -> str:
    """Emit in-register warp-quad online softmax + mask + ``p_reg`` pack."""
    ind = indent
    s0, s1, s2, s3 = (s_elem("nt", k) for k in range(4))
    p_lines = []
    for half_idx, nt_expr in enumerate(("2 * ks", "2 * ks + 1")):
        for lane_k, m_new in (
            (0, "m_new_top"),
            (1, "m_new_top"),
            (2, "m_new_bot"),
            (3, "m_new_bot"),
        ):
            sv = s_elem(nt_expr, lane_k)
            p_lines.append(
                f"{ind}    const float p{half_idx}{lane_k} = isfinite({sv}) "
                f"? exp2f(({sv} - {m_new}) * LOG2E) : 0.0f;"
            )
    p_pack = "\n".join(
        f"{ind}    {p_elem('ks', idx)} = {pack_fn}({a}, {b});"
        for idx, (a, b) in enumerate(
            (("p00", "p01"), ("p02", "p03"), ("p10", "p11"), ("p12", "p13"))
        )
    )
    return "\n".join(
        [
            f"{ind}float m_tile_top = -INFINITY;",
            f"{ind}float m_tile_bot = -INFINITY;",
            f"{ind}#pragma unroll",
            f"{ind}for (int nt = 0; nt < {n_tiles_8}; ++nt) {{",
            f"{ind}    const int c0 = kv_col_base + nt * 8 + tid_in_group * 2;",
            f"{ind}    const int c1 = c0 + 1;",
            f"{ind}    {{",
            f"{ind}        const int r_global = r_top;",
            f"{ind}        int c_global = c0;",
            f"{ind}        const bool v0 = {valid_expr};",
            f"{ind}        {s0} = v0 ? ({s0} * scale) : (-INFINITY);",
            f"{ind}        if (v0) m_tile_top = fmaxf(m_tile_top, {s0});",
            f"{ind}        c_global = c1;",
            f"{ind}        const bool v1 = {valid_expr};",
            f"{ind}        {s1} = v1 ? ({s1} * scale) : (-INFINITY);",
            f"{ind}        if (v1) m_tile_top = fmaxf(m_tile_top, {s1});",
            f"{ind}    }}",
            f"{ind}    {{",
            f"{ind}        const int r_global = r_bot;",
            f"{ind}        int c_global = c0;",
            f"{ind}        const bool v2 = {valid_expr};",
            f"{ind}        {s2} = v2 ? ({s2} * scale) : (-INFINITY);",
            f"{ind}        if (v2) m_tile_bot = fmaxf(m_tile_bot, {s2});",
            f"{ind}        c_global = c1;",
            f"{ind}        const bool v3 = {valid_expr};",
            f"{ind}        {s3} = v3 ? ({s3} * scale) : (-INFINITY);",
            f"{ind}        if (v3) m_tile_bot = fmaxf(m_tile_bot, {s3});",
            f"{ind}    }}",
            f"{ind}}}",
            f"{ind}m_tile_top = fmaxf(m_tile_top,\n"
            f"{ind}    __shfl_xor_sync(0xffffffffu, m_tile_top, 1));",
            f"{ind}m_tile_top = fmaxf(m_tile_top,\n"
            f"{ind}    __shfl_xor_sync(0xffffffffu, m_tile_top, 2));",
            f"{ind}m_tile_bot = fmaxf(m_tile_bot,\n"
            f"{ind}    __shfl_xor_sync(0xffffffffu, m_tile_bot, 1));",
            f"{ind}m_tile_bot = fmaxf(m_tile_bot,\n"
            f"{ind}    __shfl_xor_sync(0xffffffffu, m_tile_bot, 2));",
            f"{ind}const float m_new_top = fmaxf({m_top}, m_tile_top);",
            f"{ind}const float m_new_bot = fmaxf({m_bot}, m_tile_bot);",
            f"{ind}const float alpha_top = (m_new_top > {m_top}) ?\n"
            f"{ind}    exp2f(({m_top} - m_new_top) * LOG2E) : 1.0f;",
            f"{ind}const float alpha_bot = (m_new_bot > {m_bot}) ?\n"
            f"{ind}    exp2f(({m_bot} - m_new_bot) * LOG2E) : 1.0f;",
            o_rescale_code,
            f"{ind}float l_tile_top = 0.0f;",
            f"{ind}float l_tile_bot = 0.0f;",
            f"{ind}#pragma unroll",
            f"{ind}for (int ks = 0; ks < {n_tiles_16}; ++ks) {{",
            *p_lines,
            f"{ind}    l_tile_top += (p00 + p01) + (p10 + p11);",
            f"{ind}    l_tile_bot += (p02 + p03) + (p12 + p13);",
            p_pack,
            f"{ind}}}",
            f"{ind}l_tile_top += __shfl_xor_sync(0xffffffffu, l_tile_top, 1);",
            f"{ind}l_tile_top += __shfl_xor_sync(0xffffffffu, l_tile_top, 2);",
            f"{ind}l_tile_bot += __shfl_xor_sync(0xffffffffu, l_tile_bot, 1);",
            f"{ind}l_tile_bot += __shfl_xor_sync(0xffffffffu, l_tile_bot, 2);",
            f"{ind}{m_top} = m_new_top;",
            f"{ind}{m_bot} = m_new_bot;",
            f"{ind}{l_top} = {l_top} * alpha_top + l_tile_top;",
            f"{ind}{l_bot} = {l_bot} * alpha_bot + l_tile_bot;",
        ]
    )
