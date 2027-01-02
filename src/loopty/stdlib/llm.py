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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, no_type_check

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
    "schedule_llm_cuda",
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
        "schedule_llm_cuda",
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


@dataclass(frozen=True)
class _LLMOpSpec:
    """Declarative metadata for one verified LLM inference primitive."""

    name: str
    schedule_factory: str
    floating_inputs: tuple[str, ...]
    default_cond_factor: float
    default_reduction_length: int
    default_shapes: Mapping[str, int]
    default_launch_bounds: tuple[int, int]
    fp16_native_codegen: bool = True
    fp16_mixed_map: Mapping[str, str] | None = None


_LLM_OP_SPECS: Mapping[str, _LLMOpSpec] = MappingProxyType(
    {
        "rms_norm": _LLMOpSpec(
            name="rms_norm",
            schedule_factory="schedule_rms_norm",
            floating_inputs=("x", "weight"),
            default_cond_factor=2.0,
            default_reduction_length=4096,
            default_shapes=MappingProxyType({"nt": 128, "d": 4096}),
            default_launch_bounds=(64, 2),
            fp16_native_codegen=False,
            fp16_mixed_map=MappingProxyType(
                {"x": "fp16", "weight": "fp16", "eps": "fp32", "out": "fp32"}
            ),
        ),
        "fused_residual_rms_norm": _LLMOpSpec(
            name="fused_residual_rms_norm",
            schedule_factory="schedule_rms_norm",
            floating_inputs=("x", "residual", "weight"),
            default_cond_factor=2.0,
            default_reduction_length=4096,
            default_shapes=MappingProxyType({"nt": 128, "d": 4096}),
            default_launch_bounds=(64, 2),
            fp16_native_codegen=False,
            fp16_mixed_map=MappingProxyType(
                {
                    "x": "fp16",
                    "residual": "fp16",
                    "weight": "fp16",
                    "eps": "fp32",
                    "h_out": "fp32",
                    "out": "fp32",
                }
            ),
        ),
        "rope_apply": _LLMOpSpec(
            name="rope_apply",
            schedule_factory="schedule_rope_apply",
            floating_inputs=("x", "cos_cache", "sin_cache"),
            default_cond_factor=1.0,
            default_reduction_length=1,
            default_shapes=MappingProxyType(
                {"nt": 128, "nh": 32, "hd_half": 64, "max_pos": 4096}
            ),
            default_launch_bounds=(128, 2),
            fp16_native_codegen=True,
        ),
        "swiglu": _LLMOpSpec(
            name="swiglu",
            schedule_factory="schedule_swiglu",
            floating_inputs=("gate", "up"),
            default_cond_factor=1.0,
            default_reduction_length=1,
            default_shapes=MappingProxyType({"nt": 128, "d": 11008}),
            default_launch_bounds=(256, 2),
            fp16_native_codegen=False,
        ),
        "paged_gqa_decode": _LLMOpSpec(
            name="paged_gqa_decode",
            schedule_factory="schedule_paged_gqa_decode",
            floating_inputs=("q", "k_cache", "v_cache"),
            default_cond_factor=4.0,
            default_reduction_length=128,
            default_shapes=MappingProxyType(
                {
                    "bs": 8,
                    "n_kv": 8,
                    "g": 4,
                    "num_blks": 64,
                    "max_blks": 16,
                    "blk_sz": 16,
                    "hd": 128,
                }
            ),
            default_launch_bounds=(1, 1),
            fp16_native_codegen=False,
            fp16_mixed_map=MappingProxyType(
                {
                    "q": "fp16",
                    "k_cache": "fp16",
                    "v_cache": "fp16",
                    "inv_sqrt_d": "fp32",
                    "out": "fp32",
                }
            ),
        ),
        "moe_grouped_gemm": _LLMOpSpec(
            name="moe_grouped_gemm",
            schedule_factory="schedule_moe_grouped_gemm",
            floating_inputs=("x", "w"),
            default_cond_factor=4.0,
            default_reduction_length=4096,
            default_shapes=MappingProxyType(
                {"nt": 128, "n_exp": 8, "m": 4096, "k": 4096}
            ),
            default_launch_bounds=(256, 2),
            fp16_native_codegen=True,
        ),
        "splitk_gemv": _LLMOpSpec(
            name="splitk_gemv",
            schedule_factory="schedule_splitk_gemv",
            floating_inputs=("x", "w"),
            default_cond_factor=4.0,
            default_reduction_length=4096,
            default_shapes=MappingProxyType({"bs": 1, "m": 4096, "k": 4096}),
            default_launch_bounds=(64, 2),
            fp16_native_codegen=True,
        ),
    }
)

#: Canonical dtype aliases -> ``(precision_spec_name, storage_fmt, required_cuda_cap)``.
_LLM_DTYPE_SPECS: Mapping[str, tuple[str, str, str | None]] = MappingProxyType(
    {
        "fp64": ("fp64", "fp64", None),
        "float64": ("fp64", "fp64", None),
        "f64": ("fp64", "fp64", None),
        "double": ("fp64", "fp64", None),
        "fp32": ("fp32", "fp32", None),
        "float32": ("fp32", "fp32", None),
        "f32": ("fp32", "fp32", None),
        "float": ("fp32", "fp32", None),
        "tf32": ("tf32", "tf32", "tf32"),
        "fp16": ("fp16_fp32acc", "fp16", "fp16"),
        "float16": ("fp16_fp32acc", "fp16", "fp16"),
        "f16": ("fp16_fp32acc", "fp16", "fp16"),
        "half": ("fp16_fp32acc", "fp16", "fp16"),
        "fp16_fp32acc": ("fp16_fp32acc", "fp16", "fp16"),
        "bf16": ("bf16_fp32acc", "bf16", "bf16"),
        "bfloat16": ("bf16_fp32acc", "bf16", "bf16"),
        "bf16_fp32acc": ("bf16_fp32acc", "bf16", "bf16"),
        "fp8": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e4m3"),
        "fp8_e4m3": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e4m3"),
        "fp8_e4m3fn": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e4m3"),
        "float8_e4m3fn": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e4m3"),
        "fp8_e4m3_scaled": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e4m3"),
        "fp8_e5m2": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e5m2"),
        "float8_e5m2": ("fp8_e4m3_scaled", "fp8_e4m3", "fp8_e5m2"),
        "fp4": ("nvfp4_scaled", "nvfp4", "fp4_e2m1"),
        "nvfp4": ("nvfp4_scaled", "nvfp4", "fp4_e2m1"),
        "fp4_e2m1": ("nvfp4_scaled", "nvfp4", "fp4_e2m1"),
        "float4_e2m1fn": ("nvfp4_scaled", "nvfp4", "fp4_e2m1"),
        "nvfp4_scaled": ("nvfp4_scaled", "nvfp4", "fp4_e2m1"),
    }
)


def _resolve_llm_op(op_name: str) -> _LLMOpSpec:
    """Resolve one of the 7 verified LLM op names to its declarative metadata."""
    key = op_name.strip() if isinstance(op_name, str) else ""
    spec = _LLM_OP_SPECS.get(key)
    if spec is None:
        known = ", ".join(sorted(_LLM_OP_SPECS))
        raise ValueError(f"unknown LLM op {op_name!r}; expected one of: {known}")
    return spec


def _normalize_llm_dtype(dtype: Any) -> tuple[str, str, str | None]:
    """Normalize a dtype name, NumPy dtype/scalar type, or ``PrecisionSpec``."""
    if isinstance(dtype, str):
        key = dtype.strip().lower()
    elif dtype is float:
        key = "fp64"
    elif hasattr(dtype, "storage_fmt") and hasattr(dtype, "name"):
        key = str(dtype.name).strip().lower()
    elif isinstance(dtype, type) and hasattr(dtype, "__name__"):
        key = str(dtype.__name__).strip().lower()
    elif hasattr(dtype, "name") and isinstance(dtype.name, str):
        key = dtype.name.strip().lower()
    else:
        key = str(dtype).strip().lower()
    resolved = _LLM_DTYPE_SPECS.get(key)
    if resolved is None:
        known = ", ".join(
            ("fp64", "fp32", "tf32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "nvfp4")
        )
        raise ValueError(
            f"unsupported LLM dtype {dtype!r}; expected one of: {known}"
        )
    return resolved


def _resolve_cuda_arch_arg(arch: Any) -> Any:
    """Resolve ``'sm_90a'``, ``'cuda:sm_90a'``, ``CudaTarget``, or ``CudaArchSpec``."""
    from loopty.backends.cuda.arch import resolve_cuda_arch

    if isinstance(arch, str):
        text = arch.strip()
        if text.lower().startswith("cuda:"):
            text = text.split(":", 1)[1].strip()
        return resolve_cuda_arch(text)
    if getattr(arch, "language", None) == "cuda" and getattr(arch, "arch", None):
        return resolve_cuda_arch(arch.arch)
    return resolve_cuda_arch(arch)


def llm_precision_budget(
    op_name: str,
    *,
    dtype: Any = "bf16_fp32acc",
    target_tol: float | None = None,
    cond_factor: float | None = None,
    reduction_length: int | None = None,
    sizes: Mapping[str, int] | None = None,
    error_model: Literal["worst_case", "rms"] = "worst_case",
    strict: bool = True,
) -> Any:
    """Build a declarative :class:`loopty.PrecisionBudget` for an LLM primitive.

    Wires input storage rounding floors, per-op condition factors, and reduction
    lengths into a single checked :class:`~loopty.PrecisionBudget`.
    """
    from loopty.verify.precision import PrecisionBudget

    op = _resolve_llm_op(op_name)
    _precision_fmt, storage_fmt, _cap = _normalize_llm_dtype(dtype)
    eff_cond = (
        op.default_cond_factor if cond_factor is None else float(cond_factor)
    )
    eff_red = (
        op.default_reduction_length
        if reduction_length is None
        else int(reduction_length)
    )
    return PrecisionBudget(
        target_tol=target_tol,
        input_formats={name: storage_fmt for name in op.floating_inputs},
        cond_factors={op.name: eff_cond},
        reduction_lengths={op.name: eff_red},
        sizes=dict(sizes) if sizes is not None else {},
        error_model=error_model,
        strict=strict,
    )


def llm_cuda_schedule(
    op_name: str,
    *,
    arch: Any = "sm_90a",
    dtype: Any = "float32",
    precision_budget: Any = None,
    target_tol: float | None = None,
    cond_factor: float | None = None,
    reduction_length: int | None = None,
    compiler_hint: Any = None,
    compiler_hints: Sequence[Any] = (),
    allow_fp_relaxed: bool = False,
    strict_precision: bool = False,
    **schedule_kwargs: Any,
) -> Any:
    """Build a checked CUDA ``Schedule`` with ``CudaArchSpec``, budget, and hints.

    Validates ``dtype`` against the declarative
    :class:`~loopty.backends.cuda.CudaArchSpec` for ``arch`` (e.g. ``sm_80``,
    ``sm_89``, ``sm_90a``, ``sm_100a``, ``sm_120a``), lowers precision cleanly
    (preserving FP32 accumulation/transcendentals for mixed FP16/BF16/FP8/FP4),
    optionally validates a :class:`~loopty.PrecisionBudget`, and attaches any
    opt-in :class:`~loopty.ir.compiler_hints.CompilerQuirkSpec` hints.
    """
    op = _resolve_llm_op(op_name)
    arch_spec = _resolve_cuda_arch_arg(arch)
    precision_fmt, _storage_fmt, required_cap = _normalize_llm_dtype(dtype)
    if required_cap is not None:
        arch_spec.require(
            required_cap,
            context=f"llm_cuda_schedule({op.name!r}, dtype={dtype!r})",
        )

    knl = _llm_kernels()[op.name]
    factory = globals()[op.schedule_factory]
    sched = factory(knl, target=f"cuda:{arch_spec.arch}", **schedule_kwargs)

    if precision_fmt == "fp16_fp32acc":
        if op.fp16_mixed_map is not None:
            sched = sched.precision(
                dict(op.fp16_mixed_map), strict=strict_precision
            )
        elif op.fp16_native_codegen:
            sched = sched.precision("fp16_fp32acc", strict=strict_precision)
        else:
            sched = sched.precision("fp32", strict=strict_precision)
    else:
        sched = sched.precision(precision_fmt, strict=strict_precision)

    if precision_budget is not None or target_tol is not None:
        from loopty.verify.precision import propagate_precision_budget

        budget = (
            precision_budget
            if precision_budget is not None
            else llm_precision_budget(
                op.name,
                dtype=dtype,
                target_tol=target_tol,
                cond_factor=cond_factor,
                reduction_length=reduction_length,
                strict=True,
            )
        )
        propagate_precision_budget({op.name: sched}, budget)

    raw_hints: list[Any] = []
    if compiler_hint is not None:
        if isinstance(compiler_hint, Sequence) and not isinstance(
            compiler_hint, (str, bytes)
        ):
            raw_hints.extend(compiler_hint)
        else:
            raw_hints.append(compiler_hint)
    if compiler_hints:
        raw_hints.extend(compiler_hints)
    if raw_hints:
        sched = sched.with_compiler_hint(
            *raw_hints, allow_fp_relaxed=allow_fp_relaxed
        )
    return sched


#: Canonical ``schedule_*`` alias for :func:`llm_cuda_schedule`.
schedule_llm_cuda = llm_cuda_schedule


def llm_roofline(
    op_name: str,
    *,
    arch: Any = "sm_90a",
    dtype: Any = "float32",
    shapes: Mapping[str, int] | None = None,
    compiler_hint: Any = None,
    compiler_hints: Sequence[Any] = (),
    allow_fp_relaxed: bool = False,
    **schedule_kwargs: Any,
) -> Any:
    """Compute a declarative CUDA roofline report for an LLM primitive on ``arch``."""
    from loopty.perf.roofline import resolve_hardware_profile

    op = _resolve_llm_op(op_name)
    sched = llm_cuda_schedule(
        op.name,
        arch=arch,
        dtype=dtype,
        compiler_hint=compiler_hint,
        compiler_hints=compiler_hints,
        allow_fp_relaxed=allow_fp_relaxed,
        **schedule_kwargs,
    )
    arch_name = sched.kernel.target.arch
    profile = resolve_hardware_profile(None, target=f"cuda:{arch_name}")
    eff_shapes = dict(op.default_shapes)
    if shapes:
        eff_shapes.update({str(k): int(v) for k, v in shapes.items()})
    return sched.roofline(profile=profile, shapes=eff_shapes)


def __getattr__(name: str) -> Any:
    if name in _LAZY_LLM_KERNELS:
        return _llm_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
