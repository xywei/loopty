"""Reusable FP64 Tensor-Core DMMA (``dmma.sync.aligned.m8n8k4``) schedule helpers.

Allows downstream scientific/HPC solvers (e.g. batched M2L/L2P/box-code GEMMs)
to lower any dense 2D ``(M, N)`` or batched 3D ``(B, M, N)`` FP64 contraction
onto Ampere/Hopper/Blackwell FP64 Tensor Cores (``sm_80+`` / ``sm_90a``) in a
single verified call.
"""

from __future__ import annotations

from typing import Any

import numpy as np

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
    """Build a verified CUDA FP64 ``8x8x4`` DMMA schedule for a dense/batched GEMM.

    Parameters
    ----------
    kernel_or_schedule:
        A 2D ``C[i, j] = sum_k A[i, k] * B[k, j]`` or 3D batched
        ``C[b, i, j] = sum_k A[b, i, k] * B[b, k, j]`` ``@kernel`` (or an
        existing ``Schedule`` targeting CUDA).
    output:
        Optional output array name; inferred automatically from the single
        contraction statement when omitted.
    target:
        CUDA target string (default ``f"cuda:{arch}"`` when ``arch`` is given,
        else ``"cuda"``).
    arch:
        Optional SM architecture override (e.g. ``"sm_90a"`` or ``"sm_80"``).
    trans_b:
        Set ``True`` when the right-hand matrix is stored transposed ``B[j, k]``.
    assume_divisible:
        Automatically attach ISL divisibility assumptions ``M % 8 == 0``,
        ``N % 8 == 0``, ``K % 4 == 0`` for symbolic extents (default ``True``).
    """
    import islpy as isl
    from loopy.symbolic import pw_aff_to_expr
    from pymbolic import primitives as prim

    from loopty.named import as_isl_set
    from loopty.schedule import Schedule
    from loopty.term import Reduction

    if isinstance(kernel_or_schedule, Schedule):
        sched = kernel_or_schedule
        src = sched._source
    else:
        src = kernel_or_schedule
        eff_target = target or (f"cuda:{arch}" if arch else "cuda")
        sched = Schedule(src, target=eff_target)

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
                isinstance(s.expr, prim.Product)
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
            pos = dset.find_dim_by_name(isl.dim_type.set, iname)
            if pos < 0:
                continue
            size_pw = dset.dim_max(pos).sub(dset.dim_min(pos)).add_constant_val(1)
            if size_pw.n_piece() == 1:
                ext_expr = pw_aff_to_expr(size_pw)
                if isinstance(ext_expr, prim.Variable):
                    key = (ext_expr.name, tile_sz)
                    if key not in seen_assm and hasattr(src, ext_expr.name):
                        seen_assm.add(key)
                        sched = sched.assume(getattr(src, ext_expr.name) % tile_sz == 0)

    out_handle = getattr(src, out_array)
    return sched.mma_tile(
        out_handle, m=8, n=8, k=4, dtype=np.float64, trans_b=trans_b
    )
