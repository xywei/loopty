# ruff: noqa: F821
"""Singularity subtraction and branchless binary search derivations."""

from __future__ import annotations

from typing import Any

import numpy as np
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Kernel, kernel, reduce_sum
from loopty.math import abs as l_abs
from loopty.math import fmax, log, sqrt, where
from loopty.math import pow as l_pow
from loopty.schedule.batch_lift import TermKernel

from .core import (
    DerivedKernel,
    SoundnessTier,
    TransformEvidence,
    _isl_facts_checked,
    _make_fact,
    _unwrap_kernel,
)

# ---------------------------------------------------------------------------
# 6b. singularity_subtract (NR Ch. 19 §19.3, Tier: Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


@kernel
def _singular_sub_log_kernel(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    a_lo: Real,
    b_hi: Real,
    eps_d: Real,
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        xi = x[i]
        ui = u[i]
        smooth_int = reduce_sum(
            where(
                l_abs(xi - x[j]) <= eps_d,
                0.0,
                log(where(l_abs(xi - x[j]) <= eps_d, 1.0, l_abs(xi - x[j])))
                * (u[j] - ui)
                * w[j],
            )
            for j in x.dom
        )
        dl = fmax(xi - a_lo, 0.0)
        dr = fmax(b_hi - xi, 0.0)
        left_term = where(dl > 0.0, dl * (log(where(dl > 0.0, dl, 1.0)) - 1.0), 0.0)
        right_term = where(dr > 0.0, dr * (log(where(dr > 0.0, dr, 1.0)) - 1.0), 0.0)
        out[i] = smooth_int + ui * (left_term + right_term)


@kernel
def _singular_sub_inv_sqrt_kernel(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    a_lo: Real,
    b_hi: Real,
    eps_d: Real,
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        xi = x[i]
        ui = u[i]
        smooth_int = reduce_sum(
            where(
                l_abs(xi - x[j]) <= eps_d,
                0.0,
                (
                    (u[j] - ui)
                    / sqrt(where(l_abs(xi - x[j]) <= eps_d, 1.0, l_abs(xi - x[j])))
                )
                * w[j],
            )
            for j in x.dom
        )
        dl = fmax(xi - a_lo, 0.0)
        dr = fmax(b_hi - xi, 0.0)
        moment = 2.0 * (sqrt(dl) + sqrt(dr))
        out[i] = smooth_int + ui * moment


@kernel
def _singular_sub_power_kernel(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    a_lo: Real,
    b_hi: Real,
    alpha_p: Real,
    eps_d: Real,
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        xi = x[i]
        ui = u[i]
        smooth_int = reduce_sum(
            where(
                l_abs(xi - x[j]) <= eps_d,
                0.0,
                l_pow(
                    where(l_abs(xi - x[j]) <= eps_d, 1.0, l_abs(xi - x[j])),
                    -alpha_p,
                )
                * (u[j] - ui)
                * w[j],
            )
            for j in x.dom
        )
        dl = fmax(xi - a_lo, 0.0)
        dr = fmax(b_hi - xi, 0.0)
        exp_p = 1.0 - alpha_p
        left_term = where(dl > 0.0, l_pow(where(dl > 0.0, dl, 1.0), exp_p), 0.0)
        right_term = where(dr > 0.0, l_pow(where(dr > 0.0, dr, 1.0), exp_p), 0.0)
        out[i] = smooth_int + ui * ((left_term + right_term) / exp_p)


@kernel
def _singular_sub_custom_kernel(
    k_mat: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    moment: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        ui = u[i]
        smooth_int = reduce_sum(
            where(i == j, 0.0, k_mat[i, j] * (u[j] - ui) * w[j])
            for j in w.dom
        )
        out[i] = smooth_int + ui * moment[i]


def singularity_subtract(
    target: Kernel | TermKernel | None = None,
    *,
    kernel_kind: str = "log",
    interval: tuple[float, float] = (-1.0, 1.0),
    power_alpha: float = 0.5,
    diag_eps: float = 1e-14,
) -> DerivedKernel:
    """Rewrite weakly singular integral ``int K(x,y) u(y) dy`` via exact
    singularity subtraction:

        ``int_a^b K(x,y) u(y) dy = int_a^b K(x,y) (u(y) - u(x)) dy + u(x) * I_K(x)``
    """
    src_kernel = _unwrap_kernel(target) if target is not None else None
    kind = kernel_kind.strip().lower()
    a_lo, b_hi = float(interval[0]), float(interval[1])
    if a_lo >= b_hi:
        raise ValueError(f"interval must satisfy a < b; got {interval}")
    if kind == "power" and not (0.0 < power_alpha < 1.0):
        raise ValueError(
            f"power_alpha must satisfy 0 < alpha < 1 for weak singularity; "
            f"got {power_alpha}"
        )
    eps_d = float(diag_eps)
    alpha_p = float(power_alpha)

    if kind == "log":
        derived_knl: Kernel = _singular_sub_log_kernel
        bound_args: dict[str, Any] = {"a_lo": a_lo, "b_hi": b_hi, "eps_d": eps_d}
    elif kind == "inv_sqrt":
        derived_knl = _singular_sub_inv_sqrt_kernel
        bound_args = {"a_lo": a_lo, "b_hi": b_hi, "eps_d": eps_d}
    elif kind == "power":
        derived_knl = _singular_sub_power_kernel
        bound_args = {
            "a_lo": a_lo,
            "b_hi": b_hi,
            "alpha_p": alpha_p,
            "eps_d": eps_d,
        }
    elif kind == "custom":
        derived_knl = _singular_sub_custom_kernel
        bound_args = {}
    else:
        raise ValueError(
            f"Unsupported singularity_subtract kernel_kind {kernel_kind!r}; "
            "expected 'log', 'inv_sqrt', 'power', or 'custom'."
        )

    isl_facts = _isl_facts_checked(derived_knl)
    sub_fact = _make_fact(
        "singularity-subtraction-identity",
        f"singularity_subtract_{kind}",
        f"the kernel adds back u(x) times the exact integral of the {kind} "
        f"singularity over [{a_lo}, {b_hi}] that it subtracts",
        provenance={
            "kernel_kind": kind,
            "interval": (a_lo, b_hi),
            "power_alpha": (
                alpha_p
                if kind == "power"
                else (0.5 if kind == "inv_sqrt" else None)
            ),
            "identity": (
                "int K(x,y) u(y) dy == int K(x,y) (u(y) - u(x)) dy + u(x) int K(x,y) dy"
            ),
        },
    )
    evidence = TransformEvidence(
        name="singularity_subtract",
        tier=SoundnessTier.EXACT_ACCURACY_RESCUE.value,
        max_error_bound=0.0,
        ledger_facts=(*isl_facts, sub_fact),
        summary=f"Exact singularity subtraction for {kind} kernel on [{a_lo}, {b_hi}]",
        metadata={"kernel_kind": kind, "interval": (a_lo, b_hi), "diag_eps": eps_d},
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={"kernel_kind": kind, "interval": (a_lo, b_hi)},
        bound_args=bound_args,
    )


# ---------------------------------------------------------------------------
# 6c. branchless_bsearch (NR Ch. 3, Tier: Exact)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _branchless_bsearch_le_kernel(
    table: Arr[Fin[n], Real],  # noqa: F821
    steps: Arr[Fin[d], Int],  # noqa: F821
    rem: Int,
    queries: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[m], Int],  # noqa: F821
):
    lo: Arr[Fin[m], Int]  # noqa: F821
    mid: Arr[Fin[m], Int]  # noqa: F821
    for i in queries.dom:
        if table.dom.size > 0:
            r_idx = where(rem >= 0, where(rem < table.dom.size, rem, 0), 0)
            lo[i] = where(table[r_idx] <= queries[i], r_idx, 0)
            for s in steps.dom:
                cand = lo[i] + steps[s]
                mid[i] = where(
                    cand >= 0,
                    where(cand < table.dom.size, cand, table.dom.size - 1),
                    0,
                )
                lo[i] = lo[i] + where(table[mid[i]] <= queries[i], steps[s], 0)
            out[i] = lo[i]
        else:
            out[i] = 0


@kernel(non_polyhedral=True)
def _branchless_bsearch_lt_kernel(
    table: Arr[Fin[n], Real],  # noqa: F821
    steps: Arr[Fin[d], Int],  # noqa: F821
    rem: Int,
    queries: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[m], Int],  # noqa: F821
):
    lo: Arr[Fin[m], Int]  # noqa: F821
    mid: Arr[Fin[m], Int]  # noqa: F821
    for i in queries.dom:
        if table.dom.size > 0:
            r_idx = where(rem >= 0, where(rem < table.dom.size, rem, 0), 0)
            lo[i] = where(table[r_idx] < queries[i], r_idx, 0)
            for s in steps.dom:
                cand = lo[i] + steps[s]
                mid[i] = where(
                    cand >= 0,
                    where(cand < table.dom.size, cand, table.dom.size - 1),
                    0,
                )
                lo[i] = lo[i] + where(table[mid[i]] < queries[i], steps[s], 0)
            out[i] = lo[i]
        else:
            out[i] = 0


def branchless_bsearch(
    target: Kernel | TermKernel | int | None = None,
    *,
    size: int | None = None,
    side: str = "right",
) -> DerivedKernel:
    """Lower sorted-table lookup into a fixed-depth branchless binary search.

    For any table size ``N >= 1`` (power-of-2 or arbitrary non-power-of-2),
    emits a 100% SIMD/GPU-uniform loop using Shar's branchless algorithm:
    - Initial step reduces arbitrary ``N`` to exact power-of-2
      ``p = 2^{floor(log2 N)}`` via ``lo = where(table[N - p] <= x, N - p, 0)``.
    - Fixed-depth ``floor(log2 N)`` loop executes
      ``lo += where(table[mid] <= x, step, 0)`` with zero warp divergence.
    """
    src_kernel = (
        _unwrap_kernel(target) if isinstance(target, (Kernel, TermKernel)) else None
    )
    if size is None:
        if isinstance(target, int) and not isinstance(target, bool):
            size = target
        else:
            size = 1024
    n_tbl = int(size)
    if n_tbl < 1:
        raise ValueError(f"Table size must be >= 1; got {n_tbl}")
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left'; got {side!r}")

    p = 1 << (n_tbl.bit_length() - 1)
    rem = n_tbl - p
    depth = p.bit_length() - 1
    steps_arr = np.array(
        [1 << (depth - 1 - d) for d in range(depth)], dtype=np.int64
    )

    derived_knl = (
        _branchless_bsearch_le_kernel
        if side == "right"
        else _branchless_bsearch_lt_kernel
    )
    isl_facts = _isl_facts_checked(derived_knl)
    total_steps = depth + (1 if rem > 0 else 0)
    bs_fact = _make_fact(
        "branchless-bsearch-depth",
        f"branchless_bsearch_N{n_tbl}_{side}",
        f"{total_steps} halvings find the place of a key in a sorted table of {n_tbl} "
        f"entries (side={side!r})",
        provenance={
            "size": n_tbl,
            "depth": total_steps,
            "power_of_two": p,
            "remainder": rem,
            "side": side,
            "warp_uniform": True,
        },
    )
    evidence = TransformEvidence(
        name="branchless_bsearch",
        tier=SoundnessTier.EXACT.value,
        max_error_bound=0.0,
        ledger_facts=(*isl_facts, bs_fact),
        summary=(
            f"Fixed-depth ({total_steps} steps) branchless binary search "
            f"for sorted table of size {n_tbl} (side={side!r})"
        ),
        metadata={
            "size": n_tbl,
            "depth": total_steps,
            "power_of_two": p,
            "remainder": rem,
            "side": side,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "size": n_tbl,
            "depth": total_steps,
            "side": side,
            "steps": steps_arr,
            "rem": rem,
        },
        bound_args={"steps": steps_arr, "rem": np.int64(rem)},
    )
