# ruff: noqa: F821
# mypy: disable-error-code="type-arg,valid-type"
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportUnboundVariable=false, reportAttributeAccessIssue=false
"""Textbook, shape- and dtype-polymorphic LLM inference kernel primitives.

Every kernel uses symbolic ``Dim`` axes, dtype polymorphism over
``T = DType("T", default=Real, kind="floating")`` (pure mathematical ``Real``
by default, lowerable via ``Schedule.precision(...)`` or ``knl[np.float32]``),
body-local ``Arr[...]`` temporaries only (zero ``Scratch`` params),
``0 REFUTED`` obligations under ``IslOracle()``, ``0`` ``lint_numerics``
cancellation findings, and lazy ``@lru_cache`` construction with zero heavy
top-level imports.

Primitives:
- ``rms_norm``: Row-wise RMSNorm.
- ``fused_residual_rms_norm``: Fused residual add + RMSNorm returning both
  the updated residual stream and normalized activations in a single pass.
- ``rope_apply``: Interleaved rotary positional embedding indexed by
  ``pos_ids[t]``.
- ``swiglu``: Fused gated MLP activation ``silu(gate) * up``.
- ``paged_gqa_decode``: Single-token grouped-query decode attention over a
  paged KV cache using numerically stable 2-pass max-subtracted softmax.
- ``moe_grouped_gemm``: Routed Mixture-of-Experts projection indexed by
  ``expert_ids[t]``.
- ``splitk_gemv``: Decode batched GEMV ready for split-K and GPU tiling.

Checked schedule factories (supporting ``target="c"``, ``"wasm"``, ``"opencl"``,
``"cuda"``, ``"cuda:sm_80"`` / ``"cuda:sm_90a"`` / ``"cuda:sm_100a"``, and
:class:`loopty.backends.cuda.CudaTarget` instances):
- ``schedule_rms_norm`` (works on ``rms_norm`` and ``fused_residual_rms_norm``)
- ``schedule_rope_apply``
- ``schedule_swiglu``
- ``schedule_paged_gqa_decode``
- ``schedule_moe_grouped_gemm``
- ``schedule_splitk_gemv``
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, no_type_check

if TYPE_CHECKING:
    fused_residual_rms_norm: Any
    moe_grouped_gemm: Any
    paged_gqa_decode: Any
    rms_norm: Any
    rope_apply: Any
    splitk_gemv: Any
    swiglu: Any

__all__ = [
    "fused_residual_rms_norm",
    "moe_grouped_gemm",
    "paged_gqa_decode",
    "rms_norm",
    "rope_apply",
    "schedule_moe_grouped_gemm",
    "schedule_paged_gqa_decode",
    "schedule_rms_norm",
    "schedule_rope_apply",
    "schedule_splitk_gemv",
    "schedule_swiglu",
    "splitk_gemv",
    "swiglu",
]

_SCHEDULE_FACTORIES: frozenset[str] = frozenset(
    {
        "schedule_moe_grouped_gemm",
        "schedule_paged_gqa_decode",
        "schedule_rms_norm",
        "schedule_rope_apply",
        "schedule_splitk_gemv",
        "schedule_swiglu",
    }
)

_LAZY_LLM_KERNELS: frozenset[str] = frozenset(__all__) - _SCHEDULE_FACTORIES


def _normalize_schedule_target(target: Any) -> str:
    """Normalize string or ``CudaTarget``-like objects without eager imports."""
    if isinstance(target, str):
        return target
    if getattr(target, "language", None) == "cuda":
        arch = getattr(target, "arch", None)
        if isinstance(arch, str) and arch:
            return f"cuda:{arch}"
        return "cuda"
    return str(target)


def _is_gpu_target(target_name: str) -> bool:
    low = target_name.strip().lower()
    return low == "opencl" or low == "cuda" or low.startswith("cuda:")


@lru_cache(maxsize=1)
@no_type_check
def _llm_kernels() -> dict[str, Any]:
    """Lazily define and cache the LLM inference ``@kernel`` specifications."""
    import numpy as np

    from loopty import Arr, DType, Fin, Real, dims, kernel, reduce_max, reduce_sum
    from loopty.math import exp, sqrt, where

    T = DType("T", default=Real, kind="floating")
    (
        nt,
        d,
        nh,
        hd_half,
        max_pos,
        bs,
        n_kv,
        g,
        num_blks,
        max_blks,
        blk_sz,
        hd,
        n_exp,
        m,
        k,
    ) = dims(
        "nt d nh hd_half max_pos bs n_kv g num_blks max_blks blk_sz hd n_exp m k"
    )

    @kernel
    def rms_norm(
        x: Arr[Fin[nt], Fin[d], T],
        weight: Arr[Fin[d], T],
        eps: T,
        out: Arr[Fin[nt], Fin[d], T],
    ):
        """Row-wise RMSNorm ``x * weight / sqrt(mean(x^2) + eps)``."""
        inv_rms: Arr[Fin[nt], T]
        for t in inv_rms.dom:
            if x.dom[t].size > 0:
                inv_rms[t] = 1.0 / sqrt(
                    reduce_sum(x[t, j1] * x[t, j1] for j1 in x.dom[t])
                    / x.dom[t].size
                    + eps
                )
            else:
                inv_rms[t] = 0.0
        for t2, j2 in out.dom:
            out[t2, j2] = x[t2, j2] * inv_rms[t2] * weight[j2]

    @kernel
    def fused_residual_rms_norm(
        x: Arr[Fin[nt], Fin[d], T],
        residual: Arr[Fin[nt], Fin[d], T],
        weight: Arr[Fin[d], T],
        eps: T,
        h_out: Arr[Fin[nt], Fin[d], T],
        out: Arr[Fin[nt], Fin[d], T],
    ):
        """Fused residual add + RMSNorm emitting ``h_out`` and normalized ``out``."""
        inv_rms: Arr[Fin[nt], T]
        for t in out.dom:
            for j0 in h_out.dom[t]:
                h_out[t, j0] = x[t, j0] + residual[t, j0]
            if h_out.dom[t].size > 0:
                inv_rms[t] = 1.0 / sqrt(
                    reduce_sum(h_out[t, j1] * h_out[t, j1] for j1 in h_out.dom[t])
                    / h_out.dom[t].size
                    + eps
                )
                for j2 in out.dom[t]:
                    out[t, j2] = h_out[t, j2] * inv_rms[t] * weight[j2]

    @kernel
    def rope_apply(
        x: Arr[Fin[nt], Fin[nh], Fin[2 * hd_half], T],
        cos_cache: Arr[Fin[max_pos], Fin[hd_half], T],
        sin_cache: Arr[Fin[max_pos], Fin[hd_half], T],
        pos_ids: Arr[Fin[nt], Fin[max_pos]],
        out: Arr[Fin[nt], Fin[nh], Fin[2 * hd_half], T],
    ):
        """Interleaved rotary positional embedding indexed by ``pos_ids[t]``."""
        for t in x.dom:
            for h in x.dom[t]:
                for j in cos_cache.dom[pos_ids[t]]:
                    out[t, h, 2 * j] = (
                        x[t, h, 2 * j] * cos_cache[pos_ids[t], j]
                        - x[t, h, 2 * j + 1] * sin_cache[pos_ids[t], j]
                    )
                    out[t, h, 2 * j + 1] = (
                        x[t, h, 2 * j] * sin_cache[pos_ids[t], j]
                        + x[t, h, 2 * j + 1] * cos_cache[pos_ids[t], j]
                    )

    @kernel
    def swiglu(
        gate: Arr[Fin[nt], Fin[d], T],
        up: Arr[Fin[nt], Fin[d], T],
        out: Arr[Fin[nt], Fin[d], T],
    ):
        """Fused SwiGLU gated MLP activation ``(gate / (1 + exp(-gate))) * up``."""
        for t, j in out.dom:
            out[t, j] = (gate[t, j] / (1.0 + exp(-gate[t, j]))) * up[t, j]

    @kernel
    def paged_gqa_decode(
        q: Arr[Fin[bs], Fin[n_kv], Fin[g], Fin[hd], T],
        k_cache: Arr[Fin[num_blks], Fin[n_kv], Fin[blk_sz], Fin[hd], T],
        v_cache: Arr[Fin[num_blks], Fin[n_kv], Fin[blk_sz], Fin[hd], T],
        block_tables: Arr[Fin[bs], Fin[max_blks], Fin[num_blks]],
        seq_lens: Arr[Fin[bs], np.int32],
        inv_sqrt_d: T,
        out: Arr[Fin[bs], Fin[n_kv], Fin[g], Fin[hd], T],
    ):
        """Single-token GQA decode attention over a paged KV cache.

        Query/output tensors use the natural GQA head grouping
        ``[bs, n_kv, g, hd]`` (zero-copy view of ``[bs, n_kv * g, hd]``),
        KV caches use ``[num_blks, n_kv, blk_sz, hd]``, and softmax is
        computed via a numerically stable 2-pass max-subtracted formulation
        with exact zero masking past ``seq_lens[b]``.
        """
        scores: Arr[Fin[bs], Fin[n_kv], Fin[g], Fin[max_blks], Fin[blk_sz], T]
        m_buf: Arr[Fin[bs], Fin[n_kv], Fin[g], T]
        exps: Arr[Fin[bs], Fin[n_kv], Fin[g], Fin[max_blks], Fin[blk_sz], T]
        inv_l: Arr[Fin[bs], Fin[n_kv], Fin[g], T]
        for b, kv_h, gh, lb, off in scores.dom:
            scores[b, kv_h, gh, lb, off] = where(
                lb * scores.dom[b, kv_h, gh, lb].size + off < seq_lens[b],
                inv_sqrt_d
                * reduce_sum(
                    q[b, kv_h, gh, e1] * k_cache[block_tables[b, lb], kv_h, off, e1]
                    for e1 in q.dom[b, kv_h, gh]
                ),
                -1e30,
            )
        for b2, kv_h2, gh2 in m_buf.dom:
            if block_tables.dom[b2].size > 0:
                if scores.dom[b2, kv_h2, gh2, 0].size > 0:
                    m_buf[b2, kv_h2, gh2] = reduce_max(
                        scores[b2, kv_h2, gh2, lb2, off2]
                        for lb2 in scores.dom[b2, kv_h2, gh2]
                        for off2 in scores.dom[b2, kv_h2, gh2, lb2]
                    )
                    for lb3, off3 in exps.dom[b2, kv_h2, gh2]:
                        exps[b2, kv_h2, gh2, lb3, off3] = where(
                            lb3 * exps.dom[b2, kv_h2, gh2, lb3].size + off3
                            < seq_lens[b2],
                            exp(
                                scores[b2, kv_h2, gh2, lb3, off3]
                                - m_buf[b2, kv_h2, gh2]
                            ),
                            0.0,
                        )
                    sum_exp = reduce_sum(
                        exps[b2, kv_h2, gh2, lb4, off4]
                        for lb4 in exps.dom[b2, kv_h2, gh2]
                        for off4 in exps.dom[b2, kv_h2, gh2, lb4]
                    )
                    inv_l[b2, kv_h2, gh2] = where(
                        sum_exp > 0.0,
                        1.0 / where(sum_exp > 0.0, sum_exp, 1.0),
                        0.0,
                    )
        for b3, kv_h3, gh3, e2 in out.dom:
            if block_tables.dom[b3].size > 0:
                if exps.dom[b3, kv_h3, gh3, 0].size > 0:
                    out[b3, kv_h3, gh3, e2] = inv_l[b3, kv_h3, gh3] * reduce_sum(
                        exps[b3, kv_h3, gh3, lb5, off5]
                        * v_cache[block_tables[b3, lb5], kv_h3, off5, e2]
                        for lb5 in exps.dom[b3, kv_h3, gh3]
                        for off5 in exps.dom[b3, kv_h3, gh3, lb5]
                    )
                else:
                    out[b3, kv_h3, gh3, e2] = 0.0
            else:
                out[b3, kv_h3, gh3, e2] = 0.0

    @kernel
    def moe_grouped_gemm(
        x: Arr[Fin[nt], Fin[k], T],
        w: Arr[Fin[n_exp], Fin[m], Fin[k], T],
        expert_ids: Arr[Fin[nt], Fin[n_exp]],
        out: Arr[Fin[nt], Fin[m], T],
    ):
        """Routed MoE projection ``sum_j x[t, j] * w[expert_ids[t], o, j]``."""
        for t, o in out.dom:
            out[t, o] = reduce_sum(
                x[t, j] * w[expert_ids[t], o, j] for j in x.dom[t]
            )

    @kernel
    def splitk_gemv(
        x: Arr[Fin[bs], Fin[k], T],
        w: Arr[Fin[m], Fin[k], T],
        out: Arr[Fin[bs], Fin[m], T],
    ):
        """Decode batched GEMV ``sum_j x[b, j] * w[o, j]`` for split-K/tiling."""
        for b, o in out.dom:
            out[b, o] = reduce_sum(x[b, j] * w[o, j] for j in x.dom[b])

    return {
        "fused_residual_rms_norm": fused_residual_rms_norm,
        "moe_grouped_gemm": moe_grouped_gemm,
        "paged_gqa_decode": paged_gqa_decode,
        "rms_norm": rms_norm,
        "rope_apply": rope_apply,
        "splitk_gemv": splitk_gemv,
        "swiglu": swiglu,
    }


def schedule_rms_norm(
    kernel: Any = None,
    target: Any = "c",
    *,
    vector_width: int | None = None,
    block_size: int = 64,
) -> Any:
    """Build a checked ``Schedule`` for ``rms_norm`` or ``fused_residual_rms_norm``."""
    from loopty import Schedule

    knl = _llm_kernels()["rms_norm"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if "t2" in set(sched.order):
        sched = sched.fuse(knl.t, knl.t2)
    if _is_gpu_target(tgt):
        return sched.contract(knl.inv_rms).parallel_for(knl.t, local_size=block_size)
    return sched.contract(knl.inv_rms).vectorize(knl.j2, vector_width)


def schedule_rope_apply(
    kernel: Any = None,
    target: Any = "c",
    *,
    vector_width: int | None = None,
    local_size: tuple[int, int] = (4, 32),
) -> Any:
    """Build a checked ``Schedule`` for ``rope_apply``."""
    from loopty import Schedule

    knl = _llm_kernels()["rope_apply"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if _is_gpu_target(tgt):
        return sched.parallel_for((knl.t, knl.j), local_size=local_size)
    return sched.vectorize(knl.j, vector_width)


def schedule_swiglu(
    kernel: Any = None,
    target: Any = "c",
    *,
    vector_width: int | None = None,
    local_size: tuple[int, int] = (16, 16),
) -> Any:
    """Build a checked ``Schedule`` for ``swiglu``."""
    from loopty import Schedule

    knl = _llm_kernels()["swiglu"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if _is_gpu_target(tgt):
        return sched.parallel_for((knl.t, knl.j), local_size=local_size)
    return sched.vectorize(knl.j, vector_width)


def schedule_paged_gqa_decode(
    kernel: Any = None,
    target: Any = "c",
    *,
    vector_width: int | None = None,
) -> Any:
    """Build a checked fused ``Schedule`` for ``paged_gqa_decode``."""
    from loopty import Schedule

    knl = _llm_kernels()["paged_gqa_decode"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = (
        Schedule(knl, target=tgt)
        .fuse(knl.b, knl.b2, knl.b3)
        .fuse(knl.kv_h, knl.kv_h2, knl.kv_h3)
        .fuse(knl.gh, knl.gh2, knl.gh3)
    )
    if _is_gpu_target(tgt):
        return (
            sched.contract(knl.m_buf)
            .contract(knl.inv_l)
            .parallel_for((knl.b, knl.kv_h), local_size=(1, 1))
        )
    return (
        sched.contract(knl.scores)
        .contract(knl.m_buf)
        .contract(knl.exps)
        .contract(knl.inv_l)
        .vectorize(knl.e2, vector_width)
    )


def schedule_moe_grouped_gemm(
    kernel: Any = None,
    target: Any = "c",
    *,
    tile_t: int = 16,
    tile_o: int = 16,
    vector_width: int | None = None,
    local_size: tuple[int, int] = (16, 16),
) -> Any:
    """Build a checked tiled/GPU ``Schedule`` for ``moe_grouped_gemm``."""
    from loopty import Schedule

    knl = _llm_kernels()["moe_grouped_gemm"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if _is_gpu_target(tgt):
        return sched.parallel_for((knl.t, knl.o), local_size=local_size)
    return sched.tile(knl.t, knl.o, tile_t, tile_o).vectorize(
        knl.o.inner, vector_width
    )


def schedule_splitk_gemv(
    kernel: Any = None,
    target: Any = "c",
    *,
    tile_o: int = 16,
    tile_k: int | None = None,
    vector_width: int | None = None,
    local_size: tuple[int, int] = (1, 64),
) -> Any:
    """Build a checked tiled/GPU ``Schedule`` for ``splitk_gemv``."""
    from loopty import Schedule

    knl = _llm_kernels()["splitk_gemv"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if tile_k is not None and tile_k > 1:
        sched = sched.split(knl.j, tile_k)
    if _is_gpu_target(tgt):
        return sched.parallel_for((knl.b, knl.o), local_size=local_size)
    return sched.split(knl.o, tile_o).vectorize(knl.o.inner, vector_width)


def __getattr__(name: str) -> Any:
    if name in _LAZY_LLM_KERNELS:
        return _llm_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
