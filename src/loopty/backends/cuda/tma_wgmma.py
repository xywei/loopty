"""Hopper ``sm_90a`` Warpgroup ``WGMMA`` (``m64n64k16``) + ``mbarrier`` Ring Emitter.

Zero heavy top-level imports.
"""

from __future__ import annotations

from typing import Any

from loopty.backends.cuda._ptx_common import (
    attention_mask_bounds,
    emit_pair_epilogue_store,
    emit_warp_quad_softmax,
    reconcile_mask_and_window,
    resolve_half_dtype,
    resolve_out_dtype,
    validate_in,
)
from loopty.backends.cuda._template_match import match_attention
from loopty.backends.cuda.arch import resolve_cuda_arch
from loopty.backends.cuda.build import supports_wgmma_arch
from loopty.backends.cuda.mma_ptx import EmittedCudaKernel, emit_fa2_mma_sync_cuda
from loopty.backends.cuda.swizzle import SwizzleLayout
from loopty.verify import mbarrier
from loopty.verify.tcb_gate import verify_template_domain_contract

__all__ = [
    "decode_smem_desc",
    "emit_fa3_wgmma_cuda",
    "encode_smem_desc",
    "fa3_protocol",
    "supports_wgmma_arch",
    "verify_mbarrier_ring_protocol",
    "wgmma_m64n64k16_c_coords",
    "wgmma_ptx_preamble",
]


def encode_smem_desc(
    smem_addr: int,
    *,
    lbo_bytes: int = 16,
    sbo_bytes: int = 1024,
    base_offset: int = 0,
    swizzle_mode: int = 1,
) -> int:
    """Encode a Hopper ``sm_90a`` 64-bit WGMMA shared-memory matrix descriptor."""
    for name, val in (
        ("smem_addr", smem_addr),
        ("lbo_bytes", lbo_bytes),
        ("sbo_bytes", sbo_bytes),
    ):
        if val < 0 or val % 16 != 0:
            raise ValueError(
                f"{name} must be non-negative and 16-byte aligned, got {val}"
            )
    if not 0 <= base_offset <= 7:
        raise ValueError(f"base_offset must be in [0, 7], got {base_offset}")
    validate_in("swizzle_mode", swizzle_mode, (0, 1, 2, 3))

    return (
        ((smem_addr & 0x3FFFF) >> 4)
        | (((lbo_bytes & 0x3FFFF) >> 4) << 16)
        | (((sbo_bytes & 0x3FFFF) >> 4) << 32)
        | ((base_offset & 0x7) << 49)
        | ((swizzle_mode & 0x3) << 62)
    )


def decode_smem_desc(desc: int) -> dict[str, int]:
    """Decode a 64-bit Hopper WGMMA matrix descriptor into its PTX bitfields."""
    if desc < 0 or desc >= (1 << 64):
        raise ValueError(f"descriptor must be a 64-bit unsigned int, got {desc}")
    start, lbo, sbo = desc & 0x3FFF, (desc >> 16) & 0x3FFF, (desc >> 32) & 0x3FFF
    return {
        "start_addr_shr4": start,
        "start_addr_bytes": start << 4,
        "lbo_shr4": lbo,
        "lbo_bytes": lbo << 4,
        "sbo_shr4": sbo,
        "sbo_bytes": sbo << 4,
        "base_offset": (desc >> 49) & 0x7,
        "swizzle_mode": (desc >> 62) & 0x3,
    }


def wgmma_m64n64k16_c_coords(tid_in_wg: int) -> tuple[tuple[int, int], ...]:
    """Exact ``(row, col)`` for the 32 FP32 accumulators of ``wgmma.m64n64k16``."""
    from loopty.backends.cuda import hw_layout

    if not 0 <= tid_in_wg < 128:
        raise ValueError(f"tid_in_wg must be in [0, 128), got {tid_in_wg}")
    return hw_layout.lane_coords(
        hw_layout.WGMMA_M64N64K16_F16, tid_in_wg, operand="D"
    )


def verify_mbarrier_ring_protocol(
    stages: int,
    n_blocks: int,
    *,
    n_consumer_wg: int = 1,
    pending_wgmma: int = 0,
) -> dict[str, Any]:
    """Verify the plan of a ring via :mod:`loopty.backends.cuda.hw_layout`.

    This is about a plan with ideal barriers. It says nothing about CUDA that is
    emitted for it: :mod:`loopty.verify.mbarrier` checks that.
    """
    from loopty.backends.cuda import hw_layout

    validate_in("stages", stages, (2, 3))
    if n_blocks < 0:
        raise ValueError(f"n_blocks must be >= 0, got {n_blocks}")
    validate_in("n_consumer_wg", n_consumer_wg, (1, 2))

    states_explored = 0
    if n_blocks > 0:
        proof = hw_layout.verify_tma_ring_protocol(
            hw_layout.WarpGroupRingSpec(
                stages=stages,
                producer_warps=1,
                consumer_warps=4 * n_consumer_wg,
                pending=pending_wgmma,
                n_tiles=n_blocks,
            )
        )
        if not proof.safe:
            raise RuntimeError(
                f"mbarrier ring protocol {proof.violation_kind} detected "
                f"(stages={stages}, n_blocks={n_blocks}): {proof.counterexample}"
            )
        states_explored = proof.states_explored

    return {
        "stages": stages,
        "n_blocks": n_blocks,
        "n_consumer_wg": n_consumer_wg,
        "verified": True,
        "raw_hazards": 0,
        "war_hazards": 0,
        "deadlocks": 0,
        "states_explored": states_explored,
    }


def wgmma_ptx_preamble(
    dtype: str = "float16",
    *,
    wait_limit: int | None = None,
    arch: str | None = None,
) -> tuple[str, str]:
    """Return ``(key, cuda_source)`` defining Hopper ``sm_90a`` WGMMA & ``mbarrier``.

    With ``wait_limit`` a wait at a barrier stops the kernel with an error after so
    many clock cycles. When ``arch`` is provided, verifies WGMMA support via
    :func:`~loopty.backends.cuda.arch.resolve_cuda_arch`.
    """
    if arch is not None:
        resolve_cuda_arch(arch).require("wgmma", context="wgmma_ptx_preamble")
    spec = resolve_half_dtype(dtype, context="FA3 WGMMA")
    key = f"06_loopty_sm90a_wgmma_{spec.ptx_tag}"
    d_decl = ", ".join(f"float &d{i}" for i in range(32))
    d_out_ptx = ", ".join(f"%{i}" for i in range(32))
    d_ops = ", ".join(f'"+f"(d{i})' for i in range(32))

    barrier_helpers = "\n\n".join(mbarrier.helpers(wait_limit).values())

    code = f"""{spec.header}
#include <cstdint>

__device__ __forceinline__ uint64_t make_smem_desc_128b(
    const void *smem_ptr, uint32_t lbo_bytes = 16u,
    uint32_t sbo_bytes = 1024u, uint32_t base_offset = 0u)
{{
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4)
         | (static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4) << 16)
         | (static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4) << 32)
         | (static_cast<uint64_t>(base_offset & 0x7u) << 49)
         | (static_cast<uint64_t>(1u) << 62);
}}

{barrier_helpers}

template <int TNSP_A, int TNSP_B>
__device__ __forceinline__ void wgmma_m64n64k16_{spec.ptx_tag}_ss(
    {d_decl}, uint64_t desc_a, uint64_t desc_b)
{{
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.{spec.ptx_tag}.{spec.ptx_tag} "
        "{{{d_out_ptx}}}, %32, %33, 1, 1, 1, %34, %35;\\n"
        : {d_ops} : "l"(desc_a), "l"(desc_b), "n"(TNSP_A), "n"(TNSP_B));
}}

template <int TNSP_B>
__device__ __forceinline__ void wgmma_m64n64k16_{spec.ptx_tag}_rs(
    {d_decl}, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{{
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.{spec.ptx_tag}.{spec.ptx_tag} "
        "{{{d_out_ptx}}}, {{%32, %33, %34, %35}}, %36, 1, 1, 1, %37;\\n"
        : {d_ops} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(TNSP_B));
}}"""
    return (key, code)


def fa3_protocol(
    stages: int,
    n_consumer_wg: int = 1,
    *,
    load_kv: str = "",
    start: str = "",
    scores: str = "",
    softmax: str = "",
    values: str = "",
) -> mbarrier.Protocol:
    """Who waits for whom in the FA3 kernel: one warp loads, warpgroups multiply.

    The arguments are the CUDA statements between the waits. Tiles of ``K`` and ``V``
    go through a ring of ``stages`` slots. ``bar_full[st]`` says that slot ``st`` is
    loaded, and ``bar_empty[st]`` that nobody reads it any more.
    """
    consumers = 128 * n_consumer_wg
    producer = (
        mbarrier.wait("bar_empty", when="iter >= STAGES", parity="(epoch - 1) & 1"),
        # Rows past the end of K and V are zeros, written by ordinary stores.
        mbarrier.run(load_kv, copies=("k_smem", "v_smem"), stores=("k_smem", "v_smem")),
        # The first call makes the phase wait for the copies. It is no arrival. The
        # second one is, and it also hands over the zeros.
        mbarrier.arrive_after_copies("bar_full"),
        mbarrier.arrive("bar_full"),
    )
    consumer = (
        mbarrier.wait("bar_full", parity="epoch & 1"),
        # cp.async and stores write through the generic proxy, wgmma reads through
        # the async one. The first round's fence covers Q as well.
        mbarrier.fence_shared_memory(),
        mbarrier.run(start),
        mbarrier.fence_registers(),
        mbarrier.run(scores, multiplies=("k_smem",)),
        mbarrier.commit_group(),
        mbarrier.wait_group(0),
        mbarrier.run(softmax),
        mbarrier.fence_registers(),
        mbarrier.run(values, multiplies=("v_smem",)),
        mbarrier.commit_group(),
        mbarrier.wait_group(0),
        mbarrier.arrive("bar_empty"),
    )
    return mbarrier.Protocol(
        name=f"fa3_wgmma, {stages} stages, {n_consumer_wg} consumer warpgroup"
        + "s" * (n_consumer_wg != 1),
        stages=stages,
        barriers=(
            mbarrier.Barrier("bar_full", 32),
            mbarrier.Barrier("bar_empty", consumers),
        ),
        roles=(
            mbarrier.Role("producer", consumers, 32, producer),
            mbarrier.Role("consumer", 0, consumers, consumer),
        ),
    )


def emit_fa3_wgmma_cuda(
    term_or_sched: Any,
    *,
    dtype: str = "float16",
    out_dtype: str = "float32",
    head_dim: int = 64,
    block_c: int = 64,
    n_consumer_wg: int = 1,
    stages: int = 2,
    mask: str | None = None,
    window: int | None = None,
    arch: str = "sm_90a",
    kernel_name: str | None = None,
    verify: bool = True,
    wait_limit: int | None = None,
    allow_fallback: bool = True,
) -> EmittedCudaKernel:
    """Emit a Hopper ``sm_90a`` warp-specialized ``WGMMA`` + ``mbarrier`` FA3 kernel.

    The loops come from :func:`fa3_protocol`, which is checked for hangs and races
    before anything is returned. The kernel has not run on a Hopper device since the
    check found the hang of its first version. ``wait_limit`` makes a wait that lasts
    longer than so many clock cycles stop the kernel with an error.
    """
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="fa3_wgmma",
        supported_masks=("dense", "causal", "sliding_window"),
        allow_guards=False,
    )
    eff_mask, eff_window = reconcile_mask_and_window(
        cert, template_name="fa3_wgmma", mask=mask, window=window
    )
    given = match_attention(
        term_or_sched,
        template_name="fa3_wgmma",
        mask=eff_mask,
        window=eff_window,
        head_dim=head_dim,
    )

    validate_in("n_consumer_wg", n_consumer_wg, (1, 2))
    validate_in("head_dim", head_dim, (64, 128))
    if block_c != 64:
        raise ValueError(f"WGMMA m64n64k16 FA3 requires block_c=64, got {block_c}")
    validate_in("stages", stages, (2, 3))

    arch_spec = resolve_cuda_arch(arch)
    if not arch_spec.supports("wgmma"):
        if not allow_fallback:
            arch_spec.require("wgmma", context="emit_fa3_wgmma_cuda")
        try:
            arch_spec.require("wgmma", context="emit_fa3_wgmma_cuda")
            fallback_reason = f"arch={arch!r} does not support sm_90a WGMMA"
        except ValueError as exc:
            fallback_reason = str(exc)
        fb = emit_fa2_mma_sync_cuda(
            term_or_sched,
            dtype=dtype,
            out_dtype=out_dtype,
            head_dim=head_dim,
            block_r=64 * n_consumer_wg,
            block_c=block_c,
            n_warps=4 * n_consumer_wg,
            stages=stages,
            mask=eff_mask,
            window=eff_window,
            arch=arch_spec.arch,
            kernel_name=kernel_name,
            verify=True,
        )
        return EmittedCudaKernel(
            name=fb.name,
            source=fb.source,
            arch=fb.arch,
            certificate=cert,
            block_dim=fb.block_dim,
            smem_bytes=fb.smem_bytes,
            metadata={
                **fb.metadata,
                "requested_template": "fa3_wgmma",
                "fallback": "fa2_mma_sync",
                "fallback_reason": fallback_reason,
            },
        )

    in_spec = resolve_half_dtype(dtype, context="FA3 WGMMA")
    arch_spec.require(
        "bf16" if in_spec.name == "bfloat16" else "fp16",
        context=f"fa3_wgmma ({in_spec.name})",
    )
    out_spec = resolve_out_dtype(out_dtype)
    if out_spec.name in ("float16", "bfloat16"):
        arch_spec.require(
            "bf16" if out_spec.name == "bfloat16" else "fp16",
            context=f"fa3_wgmma (out_dtype={out_spec.name})",
        )
    extra_hdr = (
        f"{out_spec.header}\n"
        if out_spec.header and out_spec.header != in_spec.header
        else ""
    )

    swizzle = SwizzleLayout.smem_128b_f16(cols=64)
    assert swizzle.check_bijection(64)
    assert swizzle.check_bank_conflicts(rows=64)["conflict_free"]
    _, wgmma_code = wgmma_ptx_preamble(in_spec.name, wait_limit=wait_limit)

    block_r = 64 * n_consumer_wg
    n_consumer_threads = 128 * n_consumer_wg
    n_threads = n_consumer_threads + 32
    d_blocks_64 = head_dim // 64

    atom_elems = 64 * 64
    q_elems = n_consumer_wg * d_blocks_64 * atom_elems
    kv_stage_elems = d_blocks_64 * atom_elems
    smem_bytes = (q_elems + 2 * stages * kv_stage_elems) * 2 + 2 * stages * 8

    mask_tag, blk_bounds, valid_expr = attention_mask_bounds(
        eff_mask, eff_window, block_r=block_r, block_c=64, clamp_n_kv=True
    )
    fn_name = kernel_name or (
        f"loopty_fa3_wgmma_{in_spec.ptx_tag}_wg{n_consumer_wg}_d{head_dim}"
        f"_s{stages}_{mask_tag}"
    )

    s_args = ", ".join(f"s_reg[{i}]" for i in range(32))
    o_args = ", ".join(f"o_reg[db][{i}]" for i in range(32))
    o_rescale = (
        "            #pragma unroll\n"
        "            for (int db = 0; db < D_BLOCKS; ++db)\n"
        "                #pragma unroll\n"
        "                for (int nb = 0; nb < 8; ++nb) {\n"
        "                    o_reg[db][4 * nb + 0] *= alpha_top;\n"
        "                    o_reg[db][4 * nb + 1] *= alpha_top;\n"
        "                    o_reg[db][4 * nb + 2] *= alpha_bot;\n"
        "                    o_reg[db][4 * nb + 3] *= alpha_bot;\n"
        "                }\n"
        "            uint32_t p_reg[4][4];"
    )
    softmax_body = emit_warp_quad_softmax(
        valid_expr=valid_expr,
        pack_fn=f"_loopty_fa3_pack_{in_spec.ptx_tag}",
        n_tiles_8="8",
        n_tiles_16="4",
        s_elem=lambda nt, k: f"s_reg[4 * ({nt}) + {k}]",
        p_elem=lambda ks, k: f"p_reg[{ks}][{k}]",
        m_top="m_top",
        m_bot="m_bot",
        l_top="l_top",
        l_bot="l_bot",
        o_rescale_code=o_rescale,
        indent=" " * 12,
    )
    epilogue_store = emit_pair_epilogue_store(
        out_spec,
        "o_reg[db][4 * nb + 0]",
        "o_reg[db][4 * nb + 1]",
        "o_reg[db][4 * nb + 2]",
        "o_reg[db][4 * nb + 3]",
    )

    protocol = fa3_protocol(
        stages,
        n_consumer_wg,
        load_kv="""            const int kv_row = blk * 64, valid_kv = n_kv - kv_row;
            _load_64xD_swizzled_128b(
                k_smem + st * KV_STAGE_ELEMS, k_head + (size_t)kv_row * D,
                valid_kv, prod_lane, 32);
            _load_64xD_swizzled_128b(
                v_smem + st * KV_STAGE_ELEMS, v_head + (size_t)kv_row * D,
                valid_kv, prod_lane, 32);""",
        start=f"""            const {in_spec.c_type} *k_cur =
                k_smem + st * KV_STAGE_ELEMS;
            const {in_spec.c_type} *v_cur = v_smem + st * KV_STAGE_ELEMS;

            float s_reg[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) s_reg[i] = 0.0f;""",
        scores=f"""            #pragma unroll
            for (int db = 0; db < D_BLOCKS; ++db) {{
                const uint64_t desc_q_base =
                    make_smem_desc_128b(q_wg_smem + db * ATOM_ELEMS);
                const uint64_t desc_k_base =
                    make_smem_desc_128b(k_cur + db * ATOM_ELEMS);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {{
                    const uint64_t k_off_shr4 = static_cast<uint64_t>(ks * 2);
                    wgmma_m64n64k16_{in_spec.ptx_tag}_ss<0, 0>(
                        {s_args}, desc_q_base + k_off_shr4, desc_k_base + k_off_shr4);
                }}
            }}""",
        softmax=f"""            const int kv_col_base = blk * 64;
{softmax_body}""",
        values=f"""            #pragma unroll
            for (int db = 0; db < D_BLOCKS; ++db) {{
                const uint64_t desc_v_base =
                    make_smem_desc_128b(v_cur + db * ATOM_ELEMS);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {{
                    const uint64_t v_off_shr4 = static_cast<uint64_t>(ks * 128);
                    wgmma_m64n64k16_{in_spec.ptx_tag}_rs<1>(
                        {o_args},
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        desc_v_base + v_off_shr4);
                }}
            }}""",
    )
    report = mbarrier.require(protocol)

    source = f"""{wgmma_code}
{extra_hdr}#include <math.h>

{swizzle.emit_cuda_helper()}

__device__ __forceinline__ void _loopty_cp_async_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}}

__device__ __forceinline__ uint32_t _loopty_fa3_pack_{in_spec.ptx_tag}(float a, float b)
{{
    {in_spec.vec2_type} h2 = {in_spec.pack_f32x2}(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}}

static __device__ __forceinline__ void _load_64xD_swizzled_128b(
    {in_spec.c_type} *__restrict__ smem_blocks,
    const {in_spec.c_type} *__restrict__ gmem_base,
    int valid_rows, int tid_local, int n_threads_local)
{{
    constexpr int D = {head_dim}, ATOM_ELEMS = 64 * 64, TOTAL_VECS = 64 * (D / 8);
    for (int v = tid_local; v < TOTAL_VECS; v += n_threads_local) {{
        const int r = v / (D / 8), col = (v % (D / 8)) * 8;
        {in_spec.c_type} *dst =
            smem_blocks + (col >> 6) * ATOM_ELEMS + swizzle_offset_3_3_3(r, col & 63);
        if (r < valid_rows) _loopty_cp_async_16(dst, gmem_base + r * D + col);
        else *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }}
}}

extern "C" __global__ __launch_bounds__({n_threads}) void {fn_name}(
    {out_spec.c_type} *__restrict__ O,
    const {in_spec.c_type} *__restrict__ Q,
    const {in_spec.c_type} *__restrict__ K,
    const {in_spec.c_type} *__restrict__ V,
    const float *__restrict__ sink,
    float scale, int n_q_heads, int group_size, int n_q, int n_kv)
{{
    constexpr int B_R = {block_r}, D = {head_dim};
    constexpr int D_BLOCKS = {d_blocks_64}, ATOM_ELEMS = 64 * 64;
    constexpr int N_CONS_WG = {n_consumer_wg};
    constexpr int N_CONS_THREADS = {n_consumer_threads}, N_THREADS = {n_threads};
    constexpr int STAGES = {stages}, Q_ELEMS = {q_elems};
    constexpr int KV_STAGE_ELEMS = {kv_stage_elems};
    constexpr float LOG2E = 1.4426950408889634f;

    const int tid = static_cast<int>(threadIdx.x);
    const int q_block = static_cast<int>(blockIdx.x);
    const int bh_q = static_cast<int>(blockIdx.y);
    const int bh_kv = bh_q / group_size, q_row_base = q_block * B_R;

    const {in_spec.c_type} *q_head = Q + static_cast<size_t>(bh_q) * n_q * D;
    const {in_spec.c_type} *k_head = K + static_cast<size_t>(bh_kv) * n_kv * D;
    const {in_spec.c_type} *v_head = V + static_cast<size_t>(bh_kv) * n_kv * D;
    {out_spec.c_type} *o_head = O + static_cast<size_t>(bh_q) * n_q * D;

    extern __shared__ unsigned char smem_raw[];
    {in_spec.c_type} *q_smem = reinterpret_cast<{in_spec.c_type} *>(smem_raw);
    {in_spec.c_type} *k_smem = q_smem + Q_ELEMS;
    {in_spec.c_type} *v_smem = k_smem + STAGES * KV_STAGE_ELEMS;
    uint64_t *bar_full = reinterpret_cast<uint64_t *>(v_smem + STAGES * KV_STAGE_ELEMS);
    uint64_t *bar_empty = bar_full + STAGES;

{protocol.setup_code()}

    #pragma unroll
    for (int wg = 0; wg < N_CONS_WG; ++wg) {{
        const int qr_base = q_row_base + wg * 64;
        _load_64xD_swizzled_128b(
            q_smem + wg * D_BLOCKS * ATOM_ELEMS,
            q_head + (size_t)qr_base * D,
            n_q - qr_base, tid, N_THREADS);
    }}
    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");
    __syncthreads();

{blk_bounds}

    if (tid >= N_CONS_THREADS) {{
        const int prod_lane = tid - N_CONS_THREADS;
{protocol.role_code("producer", " " * 8)}
    }} else {{
        const int wg_id = tid >> 7, tid_in_wg = tid & 127;
        const int warp_in_wg = tid_in_wg >> 5, lane = tid_in_wg & 31;
        const int group_id = lane >> 2, tid_in_group = lane & 3;
        const {in_spec.c_type} *q_wg_smem = q_smem + wg_id * D_BLOCKS * ATOM_ELEMS;
        const int r_top = q_row_base + wg_id * 64 + warp_in_wg * 16 + group_id;
        const int r_bot = r_top + 8;

        float o_reg[D_BLOCKS][32];
        #pragma unroll
        for (int db = 0; db < D_BLOCKS; ++db)
            #pragma unroll
            for (int i = 0; i < 32; ++i) o_reg[db][i] = 0.0f;

        const float sink_val = (sink != nullptr) ? sink[bh_q % n_q_heads] : (-INFINITY);
        float m_top = sink_val, m_bot = sink_val;
        float l_top = (isinf(sink_val) && sink_val < 0.0f) ? 0.0f : 1.0f, l_bot = l_top;

{protocol.role_code("consumer", " " * 8)}

        const float inv_l_top = (l_top > 0.0f) ? (1.0f / l_top) : 0.0f;
        const float inv_l_bot = (l_bot > 0.0f) ? (1.0f / l_bot) : 0.0f;
        #pragma unroll
        for (int db = 0; db < D_BLOCKS; ++db) {{
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {{
                const int col_off = db * 64 + nb * 8 + tid_in_group * 2;
{epilogue_store}
            }}
        }}
    }}
}}
"""
    mbarrier.check_source(source, protocol, fn_name, wait_limit)
    return EmittedCudaKernel(
        name=fn_name,
        source=source,
        arch=arch,
        certificate=cert,
        block_dim=(n_threads, 1, 1),
        smem_bytes=smem_bytes,
        metadata={
            "template": "fa3_wgmma",
            "sink": given.sink is not None,
            "dtype": in_spec.name,
            "out_dtype": out_spec.name,
            "head_dim": head_dim,
            "block_r": block_r,
            "block_c": block_c,
            "n_consumer_wg": n_consumer_wg,
            "stages": stages,
            "mask": eff_mask,
            "window": eff_window,
            "ring_protocol": {
                "verified": report.ok,
                "rounds_until_repeat": report.rounds,
                "fact": report.fact,
            },
            "fallback": None,
        },
    )
