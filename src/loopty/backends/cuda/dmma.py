"""Reusable FP64 Tensor-Core DMMA (``dmma.sync.aligned.m8n8k4``) schedule helpers.

Allows downstream scientific/HPC solvers (e.g. batched M2L/L2P/box-code GEMMs)
to lower any dense 2D ``(M, N)`` or batched 3D ``(B, M, N)`` FP64 contraction
onto Ampere/Hopper/Blackwell FP64 Tensor Cores (``sm_80+`` / ``sm_90a``) in a
single verified call.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from loopty.backends.cuda.arch import resolve_cuda_arch

__all__ = ["fp64_dmma_gemm_schedule"]


def fp64_dmma_gemm_schedule(
    kernel_or_schedule: Any,
    *,
    output: str | None = None,
    target: str | None = None,
    arch: str | None = None,
    trans_b: bool = False,
    assume_divisible: bool = True,
) -> Any:
    """Build a verified CUDA FP64 ``8x8x4`` DMMA schedule for a dense/batched GEMM."""
    import islpy as isl

    from loopty.ir.expr import (
        PRODUCT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction
    from loopty.schedule import Schedule
    from loopty.verify.isl_bridge import as_isl_set, find_dim_by_name, pw_aff_to_expr

    if isinstance(kernel_or_schedule, Schedule):
        sched = kernel_or_schedule
        src = sched._source
        eff_arch = getattr(getattr(sched, "_code", None), "target", None)
        resolved_arch = getattr(eff_arch, "arch", None)
    else:
        src = kernel_or_schedule
        eff_target = target or (f"cuda:{arch}" if arch else "cuda")
        if eff_target.startswith("cuda:"):
            resolved_arch = eff_target.split(":", 1)[1]
            resolve_cuda_arch(resolved_arch).require(
                "dmma", context="fp64_dmma_gemm_schedule"
            )
        else:
            resolved_arch = None
        sched = Schedule(src, target=eff_target)
    if resolved_arch is not None:
        resolve_cuda_arch(resolved_arch).require(
            "dmma", context="fp64_dmma_gemm_schedule"
        )

    term = sched.term
    if output is not None:
        cands = [s for s in term.stmts if s.assignee.array == output]
        if len(cands) != 1:
            raise ValueError(
                f"fp64_dmma_gemm_schedule: expected 1 statement writing {output!r}, "
                f"found {len(cands)}"
            )
        stmt = cands[0]
    else:
        red_stmts = [
            s
            for s in term.stmts
            if isinstance(s.expr, Reduction)
            or (
                isinstance(s.expr, PRODUCT_TYPES)
                and any(isinstance(ch, Reduction) for ch in s.expr.children)
            )
        ]
        if len(red_stmts) != 1:
            raise ValueError(
                "fp64_dmma_gemm_schedule: expected 1 contraction statement "
                f"(pass output=...), found {len(red_stmts)}"
            )
        stmt = red_stmts[0]

    red_node = (
        stmt.expr
        if isinstance(stmt.expr, Reduction)
        else next(ch for ch in stmt.expr.children if isinstance(ch, Reduction))
    )
    out_array = stmt.assignee.array

    if assume_divisible:
        m_iname, n_iname = stmt.inames[-2], stmt.inames[-1]
        k_iname = red_node.inames[0]
        seen_assm: set[tuple[str, int]] = set()
        for dom_src, iname, tile_sz in (
            (stmt.domain, m_iname, 8),
            (stmt.domain, n_iname, 8),
            (red_node.domain, k_iname, 4),
        ):
            dset = as_isl_set(dom_src)
            pos = find_dim_by_name(dset, isl.dim_type.set, iname)
            if pos < 0:
                continue
            size_pw = dset.dim_max(pos).sub(dset.dim_min(pos)).add_constant_val(1)
            if size_pw.n_piece() == 1:
                ext_expr = pw_aff_to_expr(size_pw)
                if isinstance(ext_expr, VAR_TYPES):
                    key = (ext_expr.name, tile_sz)
                    if key not in seen_assm and hasattr(src, ext_expr.name):
                        seen_assm.add(key)
                        sched = sched.assume(getattr(src, ext_expr.name) % tile_sz == 0)

    out_handle = getattr(src, out_array)
    return sched.mma_tile(
        out_handle, m=8, n=8, k=4, dtype=np.float64, trans_b=trans_b
    )
