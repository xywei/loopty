"""Unified private-axis shrinking pass for ``AddressSpace.PRIVATE`` temporaries.

Combines what used to be two separate walks/rewrites in ``schedule.py``
(``_collapse_private_hw_axes`` and ``_shrink_private_local_axes``) into ONE
cohesive pass (:func:`shrink_private_axes`):

1. **Work-item-constant hardware-axis collapse**: Every iname tagged with
   ``LocalInameTag`` or ``GroupInameTag`` is constant within one work item.
   When every access along a ``PRIVATE`` temporary axis uses the same
   work-item-constant expression, that axis touches only one cell per thread
   and collapses to index ``0`` with extent ``1``.
2. **Bijective per-thread local-axis projection**: When every access along a
   ``PRIVATE`` temporary axis slices by a local work-item axis (e.g.,
   ``R_r * lid(1) + r`` or ``wg_x * c + lid(0)``, optionally modulo a tile
   size), that axis shrinks to the per-thread slice extent ``R_r`` and drops
   the dead ``wg_size`` register multiplier.

Both legacy helper names (:func:`_collapse_private_hw_axes` and
:func:`_shrink_private_local_axes`) remain available as thin wrappers over
:func:`shrink_private_axes`.
"""

from __future__ import annotations

from typing import Any

import loopy as lp
import numpy as np
import pymbolic.primitives as prim

__all__ = [
    "_collapse_private_hw_axes",
    "_linear_terms",
    "_shrink_private_local_axes",
    "shrink_private_axes",
]


def _linear_terms(expr: Any) -> tuple[dict[str, int], int] | None:
    """Decompose an integer linear expression into ``({var: coeff}, const)``."""
    if isinstance(expr, int | np.integer) and not isinstance(expr, bool):
        return {}, int(expr)
    if isinstance(expr, prim.Variable):
        return {expr.name: 1}, 0
    if isinstance(expr, prim.Sum):
        terms: dict[str, int] = {}
        const = 0
        for child in expr.children:
            sub = _linear_terms(child)
            if sub is None:
                return None
            c_terms, c_const = sub
            const += c_const
            for k, v in c_terms.items():
                nv = terms.get(k, 0) + v
                if nv:
                    terms[k] = nv
                else:
                    terms.pop(k, None)
        return terms, const
    if isinstance(expr, prim.Product):
        scale = 1
        lin_child = None
        for child in expr.children:
            if isinstance(child, int | np.integer) and not isinstance(child, bool):
                scale *= int(child)
            elif lin_child is None:
                lin_child = child
            else:
                return None
        if lin_child is None:
            return {}, scale
        sub = _linear_terms(lin_child)
        if sub is None:
            return None
        c_terms, c_const = sub
        return (
            {k: v * scale for k, v in c_terms.items() if v * scale},
            c_const * scale,
        )
    return None


def shrink_private_axes(kernel: Any, *, mode: str = "both") -> Any:
    """Shrink dead hardware/local axes of ``AddressSpace.PRIVATE`` temporaries.

    Parameters
    ----------
    kernel:
        Loopy translation unit (returned unchanged if ``None``).
    mode:
        ``"both"`` (default — single unified pass), ``"hw"`` (work-item-constant
        collapse only), or ``"local"`` (bijective local-axis projection only).
    """
    if kernel is None:
        return None
    if mode not in ("both", "hw", "local"):
        raise ValueError(f"mode must be 'both', 'hw', or 'local', got {mode!r}")

    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff
    from loopy.kernel.data import GroupInameTag, LocalInameTag, ValueArg
    from loopy.symbolic import IdentityMapper, WalkMapper, get_dependencies

    from loopty.named import as_isl

    entry = kernel.default_entrypoint
    use_hw = mode in ("both", "hw")
    use_local = mode in ("both", "local")

    hw_inames: set[str] = set()
    local_axes: dict[str, int] = {}
    for iname in entry.all_inames():
        if entry.iname_tags_of_type(iname, (LocalInameTag, GroupInameTag)):
            hw_inames.add(iname)
        ltags = entry.iname_tags_of_type(iname, LocalInameTag)
        if ltags:
            local_axes[iname] = next(iter(ltags)).axis

    if not ((use_hw and hw_inames) or (use_local and local_axes)):
        return kernel

    param_names = {arg.name for arg in entry.args if isinstance(arg, ValueArg)}
    allowed_hw_vars = hw_inames | param_names

    bounds_cache: dict[str, tuple[int, int] | None] = {}

    def _const_bounds(iname: str) -> tuple[int, int] | None:
        if iname in bounds_cache:
            return bounds_cache[iname]
        try:
            bnds = entry.get_iname_bounds(iname)
            lo_aff = as_isl(
                static_min_of_pw_aff(bnds.lower_bound_pw_aff, constants_only=True)
            )
            lo_val = lo_aff.get_constant_val()
            if not lo_val.is_int():
                bounds_cache[iname] = None
                return None
            lo = int(lo_val.to_python())
            try:
                width = entry.get_constant_iname_length(iname)
            except StaticValueFindingError:
                hi_aff = as_isl(
                    static_max_of_pw_aff(bnds.size, constants_only=True)
                )
                hi_val = hi_aff.get_constant_val()
                if not hi_val.is_int():
                    bounds_cache[iname] = None
                    return None
                width = int(hi_val.to_python())
            res = (lo, width) if (isinstance(width, int) and width >= 1) else None
        except Exception:  # noqa: BLE001
            res = None
        bounds_cache[iname] = res
        return res

    wg_size: dict[int, int] = {}
    local_ready = use_local and bool(local_axes)
    if local_ready:
        for iname, ax in local_axes.items():
            bnds = _const_bounds(iname)
            if bnds is None or bnds[0] != 0:
                local_ready = False
                break
            wg_size[ax] = max(wg_size.get(ax, 0), bnds[1])

    def _project_local_index(expr: Any) -> tuple[tuple[Any, ...], Any, int] | None:
        """Return ``(signature, projected_index, new_extent)`` if local-sliced."""
        if (
            isinstance(expr, prim.Remainder)
            and isinstance(expr.denominator, int | np.integer)
            and not isinstance(expr.denominator, bool)
            and int(expr.denominator) > 0
        ):
            mod = int(expr.denominator)
            lin = _linear_terms(expr.numerator)
            if lin is None:
                return None
            raw_terms, const = lin
            if const % mod != 0:
                return None
            terms = {k: v % mod for k, v in raw_terms.items() if v % mod != 0}
            max_sum = 0
            for var_name, coeff in terms.items():
                vb = _const_bounds(var_name)
                if vb is None or vb[0] < 0 or coeff < 0:
                    return None
                max_sum += coeff * (vb[0] + vb[1] - 1)
            if max_sum >= mod:
                return None
        else:
            lin = _linear_terms(expr)
            if lin is None:
                return None
            terms, const = lin
            if const != 0:
                return None

        loc_vars = [v for v in terms if v in local_axes]
        if len(loc_vars) != 1:
            return None
        loc = loc_vars[0]
        loc_ax = local_axes[loc]
        c_loc = terms[loc]
        loc_len = wg_size[loc_ax]
        others = {v: k for v, k in terms.items() if v != loc}
        if not others:
            if c_loc == 1:
                return ("single", loc_ax, 1), 0, 1
            return None
        if len(others) != 1:
            return None
        ((other_v, c_other),) = others.items()
        ob = _const_bounds(other_v)
        if ob is None or ob[0] != 0:
            return None
        r_ext = ob[1]
        if c_other == 1 and c_loc == r_ext:
            return ("block", loc_ax, r_ext), prim.Variable(other_v), r_ext
        if c_loc == 1 and c_other >= loc_len:
            return ("cyclic", loc_ax, r_ext, c_other), prim.Variable(other_v), r_ext
        return None

    # Candidate PRIVATE temporaries with at least one axis of extent != 1
    candidates = {
        tname: tv
        for tname, tv in entry.temporary_variables.items()
        if tv.address_space == lp.AddressSpace.PRIVATE
        and tv.base_storage is None
        and isinstance(tv.shape, tuple)
        and len(tv.shape) >= 1
        and any(ext != 1 for ext in tv.shape)
    }
    if not candidates:
        return kernel

    accesses: dict[str, list[tuple[Any, ...]]] = {name: [] for name in candidates}

    class _CollectSubs(WalkMapper):
        def map_subscript(self, expr: Any) -> None:
            if (
                isinstance(expr.aggregate, prim.Variable)
                and expr.aggregate.name in accesses
            ):
                accesses[expr.aggregate.name].append(expr.index_tuple)
            super().map_subscript(expr)

    collector = _CollectSubs()
    for insn in entry.instructions:
        if isinstance(insn, lp.Assignment):
            collector(insn.assignee)
            collector(insn.expression)
        for pred in insn.predicates:
            collector(pred)

    # Plan per-axis actions: action is either ("const_zero", 1) or ("project", new_ext)
    plan: dict[str, dict[int, tuple[str, int]]] = {}
    for tname, tv in candidates.items():
        subs = accesses[tname]
        ndim = len(tv.shape)
        if not subs or any(len(ix_t) != ndim for ix_t in subs):
            continue
        ax_actions: dict[int, tuple[str, int]] = {}
        int_shape = all(isinstance(s, int) for s in tv.shape)

        for ax_i in range(ndim):
            ext = tv.shape[ax_i]
            if ext == 1:
                continue

            # 1. Work-item-constant hardware-axis collapse -> index 0, extent 1
            if use_hw and tv.initializer is None:
                first_ix = subs[0][ax_i]
                if all(ix_t[ax_i] == first_ix for ix_t in subs[1:]):
                    deps = get_dependencies(first_ix)
                    if deps and deps <= allowed_hw_vars and (deps & hw_inames):
                        ax_actions[ax_i] = ("const_zero", 1)
                        continue

            # 2. Bijective per-thread local-axis projection -> extent r_ext < ext
            if local_ready and int_shape and isinstance(ext, int) and ext > 1:
                sigs: set[tuple[Any, ...]] = set()
                new_ext: int | None = None
                ok_ax = True
                for ix_t in subs:
                    proj = _project_local_index(ix_t[ax_i])
                    if proj is None:
                        ok_ax = False
                        break
                    sig, _new_idx, p_ext = proj
                    sigs.add(sig)
                    new_ext = p_ext
                if (
                    ok_ax
                    and len(sigs) == 1
                    and new_ext is not None
                    and new_ext < ext
                ):
                    ax_actions[ax_i] = ("project", new_ext)

        if ax_actions:
            plan[tname] = ax_actions

    if not plan:
        return kernel

    class _RewriteSubs(IdentityMapper):
        def map_subscript(self, expr: Any) -> Any:
            agg = self.rec(expr.aggregate)
            if isinstance(expr.aggregate, prim.Variable):
                ax_map = plan.get(expr.aggregate.name)
                if ax_map is not None:
                    is_tup = isinstance(expr.index, tuple)
                    idx_list = list(expr.index if is_tup else (expr.index,))
                    for ax_i, (kind, _new_ext) in ax_map.items():
                        if kind == "const_zero":
                            idx_list[ax_i] = 0
                        else:
                            proj = _project_local_index(idx_list[ax_i])
                            assert proj is not None
                            idx_list[ax_i] = proj[1]
                    new_idx = tuple(self.rec(x) for x in idx_list)
                    return prim.Subscript(agg, new_idx if is_tup else new_idx[0])
            return prim.Subscript(agg, self.rec(expr.index))

    rewriter = _RewriteSubs()
    new_insns = [
        insn.with_transformed_expressions(rewriter) for insn in entry.instructions
    ]
    new_temps = dict(entry.temporary_variables)
    for tname, ax_map in plan.items():
        tv = new_temps[tname]
        new_shape = tuple(
            ax_map[i][1] if i in ax_map else ext for i, ext in enumerate(tv.shape)
        )
        new_temps[tname] = tv.copy(shape=new_shape, dim_tags=None)

    new_entry = entry.copy(instructions=new_insns, temporary_variables=new_temps)
    return kernel.with_kernel(new_entry)


def _collapse_private_hw_axes(kernel: Any) -> Any:
    """Backward-compatible wrapper for work-item-constant private-axis collapse."""
    return shrink_private_axes(kernel, mode="hw")


def _shrink_private_local_axes(kernel: Any) -> Any:
    """Backward-compatible wrapper for bijective local private-axis projection."""
    return shrink_private_axes(kernel, mode="local")
