"""Fused CUDA WMMA FlashAttention lowering and preamble emitter.

Relocated out of generic :mod:`loopty.backend` and :mod:`loopty.cuda.wmma` so
core backend lowering and generic WMMA primitives remain free of workload-
specific attention logic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "_classify_fused_attention_domain",
    "_infer_gqa_group_from_isl",
    "lower_cuda_fused_wmma_stages",
    "wmma_fused_attention_preamble",
]


def wmma_fused_attention_preamble(
    dtype: str = "float16",
    *,
    head_dim: int = 64,
    use_cp_async: bool = True,
    mask: str = "dense",
    window: int | None = None,
) -> tuple[str, str]:
    """Return a Loopy ``(key, source)`` preamble for fused WMMA FlashAttention.

    Executes ``Q @ K^T`` (16x16x16 WMMA) -> online softmax (``exp2f``) ->
    ``P @ V`` (16x16x16 WMMA) inside a single fused warp-level CUDA helper
    with 128-bit ``float4`` vectorized global loads and optional ``sm_80+``
    ``cp.async.cg.shared.global`` double-buffered shared-memory staging.
    """
    if head_dim % 16 != 0 or head_dim < 16 or head_dim > 256:
        raise ValueError(
            f"fused WMMA attention requires head_dim a multiple of 16 in [16, 256], "
            f"got {head_dim}"
        )
    if dtype == "float16":
        type_header = "#include <cuda_fp16.h>"
        elem_type = "half"
        to_elem = "__float2half_rn"
        fn_suffix = "f16"
    elif dtype == "bfloat16":
        type_header = "#include <cuda_bf16.h>"
        elem_type = "__nv_bfloat16"
        to_elem = "__float2bfloat16"
        fn_suffix = "bf16"
    else:
        raise ValueError(
            f"unsupported WMMA dtype {dtype!r}; expected 'float16' or 'bfloat16'"
        )

    if mask == "dense":
        if window is not None:
            raise ValueError(f"mask='dense' does not accept window={window!r}")
        mask_tag = "dense"
        blk_bounds = (
            "    int n_blocks = n_kv / 16;\n"
            "    int blk_start = 0;\n"
            "    int blk_end = n_blocks;"
        )
        valid_expr: str | None = None
    elif mask == "causal":
        if window is not None:
            raise ValueError(f"mask='causal' does not accept window={window!r}")
        mask_tag = "causal"
        blk_bounds = (
            "    int n_blocks = n_kv / 16;\n"
            "    int blk_start = 0;\n"
            "    int blk_end = (q_row_base + 15) / 16 + 1;\n"
            "    if (blk_end > n_blocks) blk_end = n_blocks;"
        )
        valid_expr = "(c_global <= r_global)"
    elif mask == "sliding_window":
        if not isinstance(window, int) or isinstance(window, bool) or window < 1:
            raise ValueError(
                f"mask='sliding_window' requires a positive integer window, "
                f"got {window!r}"
            )
        mask_tag = f"win{window}"
        blk_bounds = (
            f"    constexpr int WINDOW = {window};\n"
            "    int n_blocks = n_kv / 16;\n"
            "    int min_col = q_row_base - WINDOW + 1;\n"
            "    int blk_start = (min_col > 0) ? (min_col / 16) : 0;\n"
            "    int blk_end = (q_row_base + 15) / 16 + 1;\n"
            "    if (blk_end > n_blocks) blk_end = n_blocks;"
        )
        valid_expr = "(c_global <= r_global) && (c_global > r_global - WINDOW)"
    else:
        raise ValueError(
            f"unsupported fused WMMA attention mask {mask!r}; expected "
            "'dense', 'causal', or 'sliding_window'"
        )

    from loopty.cuda.target import cp_async_preamble, vector_load_preamble

    d_tiles = head_dim // 16
    vec_code = vector_load_preamble()[1]
    cp_code = cp_async_preamble()[1] if use_cp_async else ""
    fn_name = f"_loopty_wmma_fused_attn_{fn_suffix}_d{head_dim}_{mask_tag}"
    key = f"06_loopty_wmma_fused_attn_{fn_suffix}_d{head_dim}_{mask_tag}"
    # Keep total static __shared__ strictly below 48 KB for all d <= 128.
    dbuf = use_cp_async and head_dim <= 64
    n_stages = 2 if dbuf else 1

    if valid_expr is None:
        softmax_phase = f"""        // Phase 2: Online softmax (dense)
        if (lane < 16) {{
            int r = lane;
            float m_old = m_row[r];
            float m_new = m_old;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {{
                float sc = s_smem[r * 16 + c] * scale;
                s_smem[r * 16 + c] = sc;
                m_new = fmaxf(m_new, sc);
            }}
            float alpha = (m_new > m_old) ? exp2f((m_old - m_new) * LOG2E) : 1.0f;
            float l_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {{
                float pv = exp2f((s_smem[r * 16 + c] - m_new) * LOG2E);
                p_smem[r * 16 + c] = {to_elem}(pv);
                l_sum += pv;
            }}
            m_row[r] = m_new;
            l_row[r] = l_row[r] * alpha + l_sum;
            alpha_row[r] = alpha;
        }}"""
    else:
        softmax_phase = f"""        // Phase 2: Online softmax ({mask})
        if (lane < 16) {{
            int r = lane;
            int r_global = q_row_base + r;
            int kv_start = blk * 16;
            float m_old = m_row[r];
            float m_new = m_old;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {{
                int c_global = kv_start + c;
                bool valid = {valid_expr};
                float sc = valid ? (s_smem[r * 16 + c] * scale) : (-INFINITY);
                s_smem[r * 16 + c] = sc;
                if (valid) {{
                    m_new = fmaxf(m_new, sc);
                }}
            }}
            float alpha = (m_new > m_old) ? exp2f((m_old - m_new) * LOG2E) : 1.0f;
            float l_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {{
                int c_global = kv_start + c;
                bool valid = {valid_expr};
                float pv = valid ? exp2f((s_smem[r * 16 + c] - m_new) * LOG2E) : 0.0f;
                p_smem[r * 16 + c] = {to_elem}(pv);
                l_sum += pv;
            }}
            m_row[r] = m_new;
            l_row[r] = l_row[r] * alpha + l_sum;
            alpha_row[r] = alpha;
        }}"""

    if use_cp_async:
        stage_kv_decl = f"""
__device__ __forceinline__ void {fn_name}_stage_kv(
    float *__restrict__ k_f32, float *__restrict__ v_f32,
    const float *__restrict__ k_gmem, const float *__restrict__ v_gmem,
    int lane)
{{
    constexpr int VEC_ELEMS = (16 * {head_dim}) / 4;
    for (int v = lane; v < VEC_ELEMS; v += 32) {{
        _loopty_cp_async_cg_16(k_f32 + v * 4, k_gmem + v * 4);
        _loopty_cp_async_cg_16(v_f32 + v * 4, v_gmem + v * 4);
    }}
    _loopty_cp_async_commit_group();
}}"""
        if dbuf:
            prefetch_init = f"""
    if (blk_start < blk_end) {{
        {fn_name}_stage_kv(
            k_f32_buf[0], v_f32_buf[0],
            k_base + blk_start * 16 * D,
            v_base + blk_start * 16 * D,
            lane);
    }}"""
            prefetch_next = f"""
        int cur = (blk - blk_start) & 1;
        int nxt = cur ^ 1;
        if (blk + 1 < blk_end) {{
            {fn_name}_stage_kv(
                k_f32_buf[nxt], v_f32_buf[nxt],
                k_base + (blk + 1) * 16 * {head_dim},
                v_base + (blk + 1) * 16 * {head_dim},
                lane);
            _loopty_cp_async_wait_group<1>();
        }} else {{
            _loopty_cp_async_wait_all();
        }}
        __syncwarp();"""
        else:
            prefetch_init = ""
            prefetch_next = f"""
        int cur = 0;
        {fn_name}_stage_kv(
            k_f32_buf[0], v_f32_buf[0],
            k_base + blk * 16 * {head_dim},
            v_base + blk * 16 * {head_dim},
            lane);
        _loopty_cp_async_wait_all();
        __syncwarp();"""
    else:
        stage_kv_decl = f"""
__device__ __forceinline__ void {fn_name}_stage_kv(
    float *__restrict__ k_f32, float *__restrict__ v_f32,
    const float *__restrict__ k_gmem, const float *__restrict__ v_gmem,
    int lane)
{{
    constexpr int VEC_ELEMS = (16 * {head_dim}) / 4;
    for (int v = lane; v < VEC_ELEMS; v += 32) {{
        *reinterpret_cast<float4 *>(k_f32 + v * 4) = _loopty_ldg_f4(k_gmem + v * 4);
        *reinterpret_cast<float4 *>(v_f32 + v * 4) = _loopty_ldg_f4(v_gmem + v * 4);
    }}
}}"""
        prefetch_init = ""
        prefetch_next = f"""
        int cur = 0;
        {fn_name}_stage_kv(
            k_f32_buf[0], v_f32_buf[0],
            k_base + blk * 16 * {head_dim},
            v_base + blk * 16 * {head_dim},
            lane);
        __syncwarp();"""

    code = f"""{type_header}
#include <mma.h>
{vec_code}
{cp_code}
{stage_kv_decl}

__device__ __forceinline__ void {fn_name}(
    float *__restrict__ o_tile,
    const float *__restrict__ q_tile,
    const float *__restrict__ k_base,
    const float *__restrict__ v_base,
    float sink_val,
    float scale,
    int n_kv,
    int q_row_base,
    int lane)
{{
    using namespace nvcuda;
    constexpr int D = {head_dim};
    constexpr int D_TILES = {d_tiles};
    constexpr float LOG2E = 1.4426950408889634f;
    __shared__ {elem_type} q_smem[16 * D];
    __shared__ float k_f32_buf[{n_stages}][16 * D];
    __shared__ float v_f32_buf[{n_stages}][16 * D];
    __shared__ {elem_type} kv_smem[16 * D];
    __shared__ float s_smem[256];
    __shared__ {elem_type} p_smem[256];
    __shared__ float o_smem[16 * D];
    __shared__ float m_row[16];
    __shared__ float l_row[16];
    __shared__ float alpha_row[16];

    for (int v = lane; v < (16 * D) / 4; v += 32) {{
        float4 qv = _loopty_ldg_f4(q_tile + v * 4);
        q_smem[v * 4 + 0] = {to_elem}(qv.x);
        q_smem[v * 4 + 1] = {to_elem}(qv.y);
        q_smem[v * 4 + 2] = {to_elem}(qv.z);
        q_smem[v * 4 + 3] = {to_elem}(qv.w);
        o_smem[v * 4 + 0] = 0.0f;
        o_smem[v * 4 + 1] = 0.0f;
        o_smem[v * 4 + 2] = 0.0f;
        o_smem[v * 4 + 3] = 0.0f;
    }}
    if (lane < 16) {{
        m_row[lane] = sink_val;
        l_row[lane] = (isinf(sink_val) && sink_val < 0.0f) ? 0.0f : 1.0f;
    }}
    __syncwarp();

{blk_bounds}{prefetch_init}
    for (int blk = blk_start; blk < blk_end; ++blk) {{{prefetch_next}
        for (int idx = lane; idx < 16 * D; idx += 32) {{
            kv_smem[idx] = {to_elem}(k_f32_buf[cur][idx]);
        }}
        __syncwarp();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {{
            wmma::fragment<wmma::matrix_a, 16, 16, 16,
                           {elem_type}, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16,
                           {elem_type}, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, q_smem + dt * 16, D);
            wmma::load_matrix_sync(k_frag, kv_smem + dt * 16, D);
            wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
        }}
        wmma::store_matrix_sync(s_smem, s_frag, 16, wmma::mem_row_major);
        __syncwarp();

{softmax_phase}
        __syncwarp();

        for (int idx = lane; idx < 16 * D; idx += 32) {{
            int r = idx / D;
            kv_smem[idx] = {to_elem}(v_f32_buf[cur][idx]);
            o_smem[idx] *= alpha_row[r];
        }}
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, {elem_type}, wmma::row_major> p_frag;
        wmma::load_matrix_sync(p_frag, p_smem, 16);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {{
            wmma::fragment<wmma::matrix_b, 16, 16, 16,
                           {elem_type}, wmma::row_major> v_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
            wmma::load_matrix_sync(o_frag, o_smem + dt * 16, D, wmma::mem_row_major);
            wmma::load_matrix_sync(v_frag, kv_smem + dt * 16, D);
            wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
            wmma::store_matrix_sync(o_smem + dt * 16, o_frag, D, wmma::mem_row_major);
        }}
        __syncwarp();
    }}

    for (int v = lane; v < (16 * D) / 4; v += 32) {{
        int base = v * 4;
        float inv_l = 1.0f / l_row[base / D];
        float4 out_v;
        out_v.x = o_smem[base + 0] * inv_l;
        out_v.y = o_smem[base + 1] * inv_l;
        out_v.z = o_smem[base + 2] * inv_l;
        out_v.w = o_smem[base + 3] * inv_l;
        *reinterpret_cast<float4 *>(o_tile + base) = out_v;
    }}
}}"""
    return (key, code)


def _infer_gqa_group_from_isl(
    nh_expr: str,
    nkv_expr: str,
    param_names: Sequence[str],
    group: int | None,
) -> int:
    """Validate or infer the positive integer GQA head ratio ``nh / nkv`` via ISL."""
    import islpy as isl

    param_str = ", ".join(param_names)
    pos_conds = " and ".join(f"{pn} >= 1" for pn in param_names) or "1 = 1"
    h_actual = isl.Set(
        f"[{param_str}] -> {{ [_h] : {pos_conds} and 0 <= _h < {nh_expr} }}"
    )
    if group is not None:
        if not isinstance(group, int) or isinstance(group, bool) or group < 1:
            raise ValueError(f"GQA group must be a positive integer, got {group!r}")
        h_expected = isl.Set(
            f"[{param_str}] -> {{ [_h] : {pos_conds} and "
            f"0 <= _h < {group} * ({nkv_expr}) }}"
        )
        if not h_actual.is_equal(h_expected):
            raise ValueError(
                f"GQA group={group} does not match kernel head shapes "
                f"q.shape[1]={nh_expr}, k.shape[1]={nkv_expr}"
            )
        return group

    for cand in range(1, 129):
        h_expected = isl.Set(
            f"[{param_str}] -> {{ [_h] : {pos_conds} and "
            f"0 <= _h < {cand} * ({nkv_expr}) }}"
        )
        if h_actual.is_equal(h_expected):
            return cand
    raise ValueError(
        f"cannot infer positive integer GQA group from q.shape[1]={nh_expr} "
        f"and k.shape[1]={nkv_expr}"
    )


@dataclass(frozen=True)
class _FusedAttnStmtView:
    """Minimal statement view for ``tcb_gate.verify_template_domain_contract``."""

    id: str
    domain: Any
    loop_domain: Any
    inames: tuple[str, ...]
    expr: Any = None
    guard: Any = None
    path: tuple[Any, ...] = ()
    unnarrowed: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _FusedAttnTermView:
    """Minimal term view delegating score-domain classification to ``tcb_gate``."""

    name: str
    stmts: tuple[_FusedAttnStmtView, ...]
    array_types: Mapping[str, Any] = field(default_factory=dict)
    reflected: tuple[Any, ...] = ()
    set_aside: tuple[str, ...] = ()


def _classify_fused_attention_domain(
    entry: Any,
    *,
    group: int | None,
) -> tuple[str, int | None, int, dict[str, Any]]:
    """Classify a fused WMMA attention kernel's ``s`` domain via ``tcb_gate``."""
    import islpy as isl
    import pymbolic.primitives as p

    from loopty.isl_reading import declining
    from loopty.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    args_by_name = {a.name: a for a in entry.args}
    for req in ("q", "k", "v", "sink", "o"):
        if req not in args_by_name:
            raise ValueError(
                f"lower_cuda_fused_wmma_stages requires kernel argument {req!r}"
            )
    q_arg, k_arg, v_arg, o_arg, sink_arg = (
        args_by_name[n] for n in ("q", "k", "v", "o", "sink")
    )
    for name, arg, rank in (
        ("q", q_arg, 4),
        ("k", k_arg, 4),
        ("v", v_arg, 4),
        ("o", o_arg, 4),
        ("sink", sink_arg, 1),
    ):
        if arg.shape is None or len(arg.shape) != rank:
            raise ValueError(
                f"lower_cuda_fused_wmma_stages requires rank-{rank} array {name!r}, "
                f"got shape {arg.shape!r}"
            )

    nb_expr, nh_expr, n_expr, d_expr = (str(x) for x in q_arg.shape)
    nkv_expr = str(k_arg.shape[1])

    if any(str(a.shape[0]) != nb_expr for a in (k_arg, v_arg, o_arg)):
        raise ValueError("q, k, v, o must share batch dimension")
    if any(str(a.shape[2]) != n_expr for a in (k_arg, v_arg, o_arg)):
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires square prefill sequence "
            f"dimensions (q={q_arg.shape[2]}, k={k_arg.shape[2]}, "
            f"v={v_arg.shape[2]}, o={o_arg.shape[2]})"
        )
    if any(str(a.shape[3]) != d_expr for a in (k_arg, v_arg, o_arg)):
        raise ValueError("q, k, v, o must share head dimension")
    if str(v_arg.shape[1]) != nkv_expr:
        raise ValueError(
            f"k and v must share KV head dimension ({nkv_expr} vs {v_arg.shape[1]})"
        )
    if str(o_arg.shape[1]) != nh_expr or str(sink_arg.shape[0]) != nh_expr:
        raise ValueError(
            f"q, o, and sink must share query head dimension "
            f"(q={nh_expr}, o={o_arg.shape[1]}, sink={sink_arg.shape[0]})"
        )

    s_insns = [
        insn for insn in entry.instructions if "s" in insn.assignee_var_names()
    ]
    if len(s_insns) != 1:
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires exactly one score instruction "
            f"writing 's', found {len(s_insns)}"
        )
    s_insn = s_insns[0]
    if s_insn.predicates:
        preds = ", ".join(sorted(str(pr) for pr in s_insn.predicates))
        raise ValueError(
            f"lower_cuda_fused_wmma_stages refuses unsupported runtime "
            f"predicate(s) on score instruction 's': {preds}"
        )
    assignee = getattr(s_insn, "assignee", None)
    if (
        not isinstance(assignee, p.Subscript)
        or not isinstance(assignee.aggregate, p.Variable)
        or assignee.aggregate.name != "s"
        or len(assignee.index_tuple) != 4
        or not all(isinstance(idx, p.Variable) for idx in assignee.index_tuple)
    ):
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires score assignment "
            f"s[b, h, i, j], got {assignee!r}"
        )
    b_name, h_name, i_name, j_name = (idx.name for idx in assignee.index_tuple)
    if s_insn.within_inames != frozenset({b_name, h_name, i_name, j_name}):
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires score instruction 's' to "
            f"iterate over ({b_name}, {h_name}, {i_name}, {j_name}), got "
            f"{sorted(s_insn.within_inames)}"
        )

    with declining():
        s_dom = entry.get_inames_domain(s_insn.within_inames)
        s_set = (
            isl.Set.from_basic_set(s_dom)
            if isinstance(s_dom, isl.BasicSet)
            else s_dom
        )
        dim_names = [
            s_set.get_dim_name(isl.dim_type.set, idx)
            for idx in range(s_set.dim(isl.dim_type.set))
        ]
        param_names = [
            s_set.get_dim_name(isl.dim_type.param, idx)
            for idx in range(s_set.dim(isl.dim_type.param))
        ]
        if set(dim_names) != {b_name, h_name, i_name, j_name} or len(dim_names) != 4:
            raise ValueError(
                f"unexpected ISL domain dimensions for 's': {dim_names!r}"
            )

        resolved_group = _infer_gqa_group_from_isl(
            nh_expr, nkv_expr, param_names, group
        )
        param_str = ", ".join(param_names)
        ordered_dims = (b_name, h_name, i_name, j_name)
        ordered_dim_str = ", ".join(ordered_dims)
        pos_conds = " and ".join(f"{pn} >= 1" for pn in param_names) or "1 = 1"

        if tuple(dim_names) != ordered_dims:
            src_dims = ", ".join(dim_names)
            perm = isl.Map(
                f"[{param_str}] -> {{ [{src_dims}] -> [{ordered_dim_str}] }}"
            )
            s_set = s_set.apply(perm)

        pos_ctx = isl.Set(
            f"[{param_str}] -> {{ [{ordered_dim_str}] : {pos_conds} }}"
        )
        actual = s_set.intersect(pos_ctx).coalesce()
        dense_set = isl.Set(
            f"[{param_str}] -> {{ [{ordered_dim_str}] : {pos_conds} and "
            f"0 <= {b_name} < {nb_expr} and "
            f"0 <= {h_name} < {nh_expr} and "
            f"0 <= {i_name} < {n_expr} and "
            f"0 <= {j_name} < {n_expr} }}"
        ).coalesce()

        shapes = {
            "nb": nb_expr,
            "nh": nh_expr,
            "nkv": nkv_expr,
            "n": n_expr,
            "d": d_expr,
            "params": tuple(param_names),
        }
        term_view = _FusedAttnTermView(
            name=getattr(entry, "name", "fused_wmma_attn"),
            stmts=(
                _FusedAttnStmtView(
                    id=s_insn.id,
                    domain=actual,
                    loop_domain=dense_set,
                    inames=ordered_dims,
                ),
            ),
        )
        try:
            cert = verify_template_domain_contract(
                term_view,
                template_name="cuda_fused_wmma_stages",
                supported_masks=("dense", "causal", "sliding_window"),
                reduction_axes=(j_name,),
            )
        except UnsupportedTemplateLowering as exc:
            raise UnsupportedTemplateLowering(
                "lower_cuda_fused_wmma_stages only supports dense, causal (j <= i), "
                "or causal sliding-window (i - W < j <= i) attention score domains; "
                f"refusing unsupported score domain: {s_dom} ({exc})",
                template_name=exc.template_name,
                stmt_id=exc.stmt_id,
                constraint=exc.constraint,
            ) from exc

    mask = cert.matched_mask
    mask_meta = cert.details.get("mask_meta", {})
    window: int | None = None
    if mask == "sliding_window":
        raw_win = mask_meta.get("window")
        if not isinstance(raw_win, int) or isinstance(raw_win, bool) or raw_win < 1:
            raise UnsupportedTemplateLowering(
                "lower_cuda_fused_wmma_stages requires a constant integer "
                f"sliding-window width; refusing unsupported score domain: {s_dom}",
                template_name="cuda_fused_wmma_stages",
                stmt_id=f"statement {s_insn.id}",
                constraint=str(s_dom),
            )
        window = raw_win
    return (mask, window, resolved_group, shapes)


def lower_cuda_fused_wmma_stages(
    sched: Any,
    *,
    head_dim: int = 64,
    group: int | None = None,
    dtype: str = "float16",
    use_cp_async: bool = True,
) -> Any:
    """Lower a verified CUDA streaming online-softmax schedule to fused WMMA."""
    import islpy as isl
    import numpy as np
    import pymbolic.primitives as p
    from loopy.kernel.data import CInstruction, GroupInameTag, Iname, LocalInameTag

    from loopty.backend import _clone_schedule_with_code
    from loopty.cuda.wmma import check_wmma_contract
    from loopty.isl_reading import declining
    from loopty.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    if getattr(sched, "target", None) != "cuda":
        raise ValueError("lower_cuda_fused_wmma_stages requires target='cuda'")
    t_unit = sched._code
    arch = getattr(t_unit.target, "arch", "sm_80")
    check_wmma_contract(
        m=16, n=16, k=16, dtype=dtype, arch=arch, acc_dtype=np.float32
    )
    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    if non_deriv_refuted:
        raise ValueError(
            f"cannot lower schedule with refuted obligations: {non_deriv_refuted[0]}"
        )

    traced_term = getattr(sched, "traced", None)
    if traced_term is not None:
        try:
            verify_template_domain_contract(
                traced_term,
                template_name="cuda_fused_wmma_stages",
                supported_masks=("dense", "causal", "sliding_window"),
                reduction_axes=("j",),
            )
        except UnsupportedTemplateLowering as exc:
            raise UnsupportedTemplateLowering(
                "lower_cuda_fused_wmma_stages refusing unsupported score domain: "
                f"{exc}",
                template_name=exc.template_name,
                stmt_id=exc.stmt_id,
                constraint=exc.constraint,
            ) from exc

    entry = t_unit.default_entrypoint
    mask, window, resolved_group, shapes = _classify_fused_attention_domain(
        entry, group=group
    )

    fn_suffix = "f16" if dtype == "float16" else "bf16"
    mask_tag = f"win{window}" if mask == "sliding_window" else mask
    fn_name = f"_loopty_wmma_fused_attn_{fn_suffix}_d{head_dim}_{mask_tag}"
    preamble = wmma_fused_attention_preamble(
        dtype=dtype,
        head_dim=head_dim,
        use_cp_async=use_cp_async,
        mask=mask,
        window=window,
    )

    nb_expr = shapes["nb"]
    nh_expr = shapes["nh"]
    nkv_expr = shapes["nkv"]
    n_expr = shapes["n"]
    d_expr = shapes["d"]
    c_code = (
        f"const int _kv_h = wmma_h / {resolved_group};\n"
        f"const int _q_row_base = wmma_i_blk * 16;\n"
        f"const int _q_off = ((wmma_b * ({nh_expr}) + wmma_h) * {n_expr} "
        f"+ _q_row_base) * {d_expr};\n"
        f"const int _kv_off = (wmma_b * ({nkv_expr}) + _kv_h) * {n_expr} * {d_expr};\n"
        f"{fn_name}(o + _q_off, q + _q_off, k + _kv_off, v + _kv_off, "
        f"sink[wmma_h], scale, {n_expr}, _q_row_base, wmma_lane);"
    )

    with declining():
        dom_params = list(shapes["params"])
        for sym in (nb_expr, nkv_expr, n_expr, d_expr):
            if sym.isidentifier() and sym not in dom_params:
                dom_params.append(sym)
        dom_param_str = ", ".join(dom_params)
        dom = isl.BasicSet(
            f"[{dom_param_str}] -> {{ "
            f"[wmma_b, wmma_h, wmma_i_blk, wmma_lane] : "
            f"0 <= wmma_b < {nb_expr} and 0 <= wmma_h < {nh_expr} and "
            f"0 <= wmma_i_blk and 16 * wmma_i_blk < {n_expr} and "
            f"0 <= wmma_lane < 32 }}"
        )
        read_vars = {"q", "k", "v", "sink", "scale"}
        for sym in (n_expr, nkv_expr, d_expr):
            if sym.isidentifier():
                read_vars.add(sym)
        insn = CInstruction(
            iname_exprs=(
                ("wmma_b", p.Variable("wmma_b")),
                ("wmma_h", p.Variable("wmma_h")),
                ("wmma_i_blk", p.Variable("wmma_i_blk")),
                ("wmma_lane", p.Variable("wmma_lane")),
            ),
            code=c_code,
            read_variables=frozenset(read_vars),
            assignees=(p.Variable("o"),),
            id="wmma_fused_attn",
            within_inames=frozenset({"wmma_b", "wmma_h", "wmma_i_blk", "wmma_lane"}),
            depends_on=frozenset(),
        )
        new_inames = {
            "wmma_b": Iname("wmma_b", frozenset({GroupInameTag(2)})),
            "wmma_h": Iname("wmma_h", frozenset({GroupInameTag(1)})),
            "wmma_i_blk": Iname("wmma_i_blk", frozenset({GroupInameTag(0)})),
            "wmma_lane": Iname("wmma_lane", frozenset({LocalInameTag(0)})),
        }
        preambles = [k for k in entry.preambles if k[0] != preamble[0]]
        preambles.append(preamble)
        new_entry = entry.copy(
            domains=[dom],
            instructions=[insn],
            inames=new_inames,
            temporary_variables={},
            preambles=tuple(preambles),
            loop_priority=frozenset(),
            silenced_warnings=[
                *entry.silenced_warnings,
                "write_race(wmma_fused_attn)",
            ],
        )
        new_unit = t_unit.with_kernel(new_entry)
    return _clone_schedule_with_code(sched, new_unit)
