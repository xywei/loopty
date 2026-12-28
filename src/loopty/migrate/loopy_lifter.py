"""Tier 1 deterministic lifter: legacy Loopy ``TranslationUnit`` -> Loopty.

Inspects a :class:`loopy.TranslationUnit` (or :class:`loopy.LoopKernel`),
strips hardware/scheduling tags into a reconstructed :class:`loopty.Schedule`,
and emits clean idiomatic Python ``@kernel`` + ``schedule()`` source code.

All ``loopy``, ``islpy``, and ``pymbolic`` imports stay strictly lazy inside
functions so importing this module pays zero eager dependency cost.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty.migrate._common import (
    LOOPY_MATH_FUNCS,
    assemble_draft,
    nonempty_guard_for_dom,
    pick_domain_expr,
    resolve_loopty_dtype,
    safe_ident,
)
from loopty.migrate.types import MigrationDraft

__all__ = ["from_loopy"]


# {{{ Small dtype and ISL helpers


def _is_integer_dtype(dtype: Any) -> bool:
    if dtype is None:
        return True
    np_dt = getattr(dtype, "numpy_dtype", None)
    if np_dt is None:
        try:
            np_dt = np.dtype(dtype)
        except Exception:  # noqa: BLE001
            return False
    return np.dtype(np_dt).kind in ("i", "u")


def _const_int(expr: Any) -> int | None:
    if isinstance(expr, bool):
        return None
    return int(expr) if isinstance(expr, int | np.integer) else None


def _as_isl_set(dom: Any) -> Any:
    import islpy as isl

    return isl.Set.from_basic_set(dom) if isinstance(dom, isl.BasicSet) else dom


def _isl_dim_names(dset: Any, dim_kind: Any) -> list[str]:
    return [dset.get_dim_name(dim_kind, i) for i in range(dset.dim(dim_kind))]


@dataclass(frozen=True)
class _SplitInfo:
    base: str
    outer: str
    inner: str
    factor: int


@dataclass(frozen=True)
class _InameBound:
    name: str
    lower: Any
    upper: Any
    is_simple_zero_based: bool
    extra_guards: tuple[str, ...] = ()


def _expr_vars(expr: Any) -> set[str]:
    import pymbolic.primitives as prim
    from pymbolic.mapper import WalkMapper

    from loopty.ir.expr import EXPR_NODE_TYPES

    found: set[str] = set()

    class _VarCollector(WalkMapper):
        def map_variable(self, node: prim.Variable) -> None:
            found.add(node.name)

        def map_reduction(self, node: Any) -> None:
            self.rec(node.expr)

    if isinstance(expr, EXPR_NODE_TYPES):
        _VarCollector()(expr)
    return found


def _collect_reductions(expr: Any) -> list[Any]:
    """Return all ``loopy.Reduction`` nodes inside ``expr`` in pre-order."""
    import loopy as lp
    from pymbolic.mapper import WalkMapper

    from loopty.ir.expr import EXPR_NODE_TYPES

    found: list[Any] = []

    class _RedCollector(WalkMapper):
        def map_reduction(self, node: lp.Reduction) -> None:
            found.append(node)
            self.rec(node.expr)

    if isinstance(expr, EXPR_NODE_TYPES):
        _RedCollector()(expr)
    return found


def _pw_aff_to_pymbolic(pw_aff: Any) -> Any:
    """Convert an islpy ``PwAff`` to a pymbolic expression when single-piece affine."""
    import islpy as isl
    import pymbolic.primitives as prim

    pieces: list[tuple[Any, Any]] = []
    pw_aff.foreach_piece(lambda s, a: pieces.append((s, a)))
    if len(pieces) != 1:
        return None
    _dom, aff = pieces[0]
    den = aff.get_denominator_val().to_python()
    const_val = aff.get_constant_val().to_python()
    terms: list[Any] = [const_val] if const_val != 0 else []

    for dt in (isl.dim_type.param, isl.dim_type.in_):
        for idx in range(aff.dim(dt)):
            coeff = aff.get_coefficient_val(dt, idx).to_python()
            if coeff == 0:
                continue
            dname = aff.get_dim_name(dt, idx)
            if not dname:
                return None
            var = prim.Variable(dname)
            terms.append(var if coeff == 1 else prim.Product((coeff, var)))

    if not terms:
        expr: Any = 0
    elif len(terms) == 1:
        expr = terms[0]
    else:
        expr = prim.Sum(tuple(terms))
    return prim.FloorDiv(expr, den) if den != 1 else expr


def _project_single_set_dim(dset: Any, keep_idx: int) -> Any:
    import islpy as isl

    proj = dset
    for other in range(dset.dim(isl.dim_type.set) - 1, -1, -1):
        if other != keep_idx:
            proj = proj.project_out(isl.dim_type.set, other, 1)
    return proj


def _add_one_pymbolic(expr: Any) -> Any:
    import pymbolic.primitives as prim

    from loopty.ir.expr import ADD_TYPES

    if isinstance(expr, int):
        return expr + 1
    if isinstance(expr, ADD_TYPES):
        children: list[Any] = []
        const_acc = 1
        for ch in expr.children:
            if (ci := _const_int(ch)) is not None:
                const_acc += ci
            else:
                children.append(ch)
        if const_acc != 0:
            children.append(const_acc)
        if not children:
            return 0
        return children[0] if len(children) == 1 else prim.Sum(tuple(children))
    return prim.Sum((expr, 1))


def _extract_iname_bounds_from_isl(
    domains: Sequence[Any], inames: Sequence[str]
) -> dict[str, _InameBound]:
    """Extract lower/upper bounds for every iname from ISL domains."""
    import islpy as isl

    bounds: dict[str, _InameBound] = {}
    for dom in domains:
        dset = _as_isl_set(dom)
        for idx, name in enumerate(_isl_dim_names(dset, isl.dim_type.set)):
            if not name or name in bounds or (inames and name not in inames):
                continue
            proj = _project_single_set_dim(dset, idx)
            if proj.is_empty():
                bounds[name] = _InameBound(name, 0, 0, True)
                continue
            try:
                lo_expr = _pw_aff_to_pymbolic(proj.dim_min(0))
                hi_expr = _pw_aff_to_pymbolic(proj.dim_max(0))
            except Exception:  # noqa: BLE001
                continue
            if lo_expr is None or hi_expr is None:
                continue
            bounds[name] = _InameBound(
                name, lo_expr, _add_one_pymbolic(hi_expr), lo_expr == 0
            )
    return bounds


def _extract_constant_upper(dom: Any, dim_idx: int) -> int | None:
    proj = _project_single_set_dim(_as_isl_set(dom), dim_idx)
    if proj.is_empty():
        return None
    pieces: list[tuple[Any, Any]] = []
    proj.dim_max(0).foreach_piece(lambda s, a: pieces.append((s, a)))
    vals = [int(a.get_constant_val().to_python()) for _s, a in pieces if a.is_cst()]
    return (max(vals) + 1) if vals else None


def _detect_splits(
    knl: Any, domains: list[Any], raw_bounds: Mapping[str, _InameBound]
) -> tuple[list[_SplitInfo], list[Any]]:
    """Detect ``lp.split_iname`` pairs ``(outer, inner)`` and un-split domains."""
    import islpy as isl

    inames = set(knl.inames)
    splits: list[_SplitInfo] = []
    used: set[str] = set()

    for name in sorted(inames):
        if not name.endswith("_inner"):
            continue
        base = name[:-6]
        outer = f"{base}_outer"
        if outer not in inames or base in inames or outer in used or name in used:
            continue
        inner_b = raw_bounds.get(name)
        factor = (
            _const_int(inner_b.upper)
            if inner_b is not None and inner_b.is_simple_zero_based
            else None
        )
        if factor is None:
            for dom in domains:
                dset = _as_isl_set(dom)
                dim_names = _isl_dim_names(dset, isl.dim_type.set)
                if name in dim_names and outer in dim_names:
                    factor = _extract_constant_upper(dset, dim_names.index(name))
                    if factor is not None:
                        break
        if factor is None or factor <= 1:
            continue
        splits.append(_SplitInfo(base=base, outer=outer, inner=name, factor=factor))
        used.update({outer, name})

    if not splits:
        return [], list(domains)

    new_domains: list[Any] = []
    for dom in domains:
        dset = _as_isl_set(dom)
        for sp in splits:
            dim_names = _isl_dim_names(dset, isl.dim_type.set)
            if sp.outer not in dim_names or sp.inner not in dim_names:
                continue
            p_names = _isl_dim_names(dset, isl.dim_type.param)
            p_pref = f"[{', '.join(p_names)}] -> " if p_names else ""
            kept = [d for d in dim_names if d not in (sp.outer, sp.inner)]
            src_s, dst_s = ", ".join(dim_names), ", ".join([*kept, sp.base])
            proj_map = isl.Map.read_from_str(
                isl.DEFAULT_CONTEXT,
                f"{p_pref}{{ [{src_s}] -> [{dst_s}] : "
                f"{sp.base} = {sp.factor} * {sp.outer} + {sp.inner} }}",
            )
            dset = dset.apply(proj_map).coalesce()
        new_domains.append(dset)
    return splits, new_domains


def _unsplit_expr(expr: Any, splits: Sequence[_SplitInfo]) -> Any:
    """Rewrite ``inner + factor * outer`` back to ``Variable(base)`` in pymbolic."""
    if not splits:
        return expr
    import pymbolic.primitives as prim
    from pymbolic.mapper import IdentityMapper

    from loopty.ir.expr import (
        PRODUCT_TYPES,
        VAR_TYPES,
    )

    split_by_inner = {sp.inner: sp for sp in splits}

    def _scaled_var(node: Any) -> tuple[str, int] | None:
        if isinstance(node, VAR_TYPES):
            return node.name, 1
        if isinstance(node, PRODUCT_TYPES) and len(node.children) == 2:
            a, b = node.children
            if (ca := _const_int(a)) is not None and isinstance(b, VAR_TYPES):
                return b.name, ca
            if (cb := _const_int(b)) is not None and isinstance(a, VAR_TYPES):
                return a.name, cb
        return None

    class _UnsplitMapper(IdentityMapper):
        def map_sum(self, node: prim.Sum) -> Any:
            children = [self.rec(c) for c in node.children]
            changed = True
            while changed:
                changed = False
                for i, ch in enumerate(children):
                    if isinstance(ch, VAR_TYPES) and ch.name in split_by_inner:
                        sp = split_by_inner[ch.name]
                        for j, other in enumerate(children):
                            if i != j and _scaled_var(other) == (sp.outer, sp.factor):
                                hi_i, lo_i = max(i, j), min(i, j)
                                children.pop(hi_i)
                                children.pop(lo_i)
                                children.insert(lo_i, prim.Variable(sp.base))
                                changed = True
                                break
                        if changed:
                            break
            return children[0] if len(children) == 1 else prim.Sum(tuple(children))

    return _UnsplitMapper()(expr)


# }}}


# {{{ Pymbolic -> Python expression emitter


def _emit_py_expr(
    expr: Any,
    *,
    math_imports: set[str],
    reduction_dom_fn: Any,
    warnings: list[str],
    prec: int = 0,
) -> str:
    """Render a pymbolic / Loopy expression as clean Python source."""
    import loopy as lp
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        IF_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    bin_ops: tuple[tuple[type, str, int, int], ...] = (
        (prim.Quotient, "/", 30, 35),
        (prim.FloorDiv, "//", 30, 35),
        (prim.Remainder, "%", 30, 35),
        (prim.Power, "**", 50, 50),
    )
    bit_ops: tuple[tuple[type, str], ...] = (
        (prim.BitwiseAnd, "bit_and"),
        (prim.BitwiseOr, "bit_or"),
        (prim.BitwiseXor, "bit_xor"),
    )
    red_ops = {
        "sumreductionoperation": "reduce_sum",
        "maxreductionoperation": "reduce_max",
        "minreductionoperation": "reduce_min",
    }

    def rec(node: Any, p: int = 0) -> str:
        if isinstance(node, bool):
            return "True" if node else "False"
        if isinstance(node, int | np.integer):
            return str(int(node))
        if isinstance(node, float | np.floating):
            return repr(float(node))
        if isinstance(node, complex | np.complexfloating):
            return repr(complex(node))
        if isinstance(node, VAR_TYPES):
            return node.name
        if isinstance(node, SUBSCRIPT_TYPES):
            agg, idx = rec(node.aggregate, 100), node.index
            idx_s = (
                ", ".join(rec(it) for it in idx) if isinstance(idx, tuple) else rec(idx)
            )
            return f"{agg}[{idx_s}]"

        if isinstance(node, ADD_TYPES):
            parts: list[str] = []
            for i, ch in enumerate(node.children):
                if (
                    i > 0
                    and isinstance(ch, PRODUCT_TYPES)
                    and len(ch.children) >= 2
                    and _const_int(ch.children[0]) == -1
                ):
                    rest = (
                        ch.children[1]
                        if len(ch.children) == 2
                        else prim.Product(ch.children[1:])
                    )
                    parts.append(f" - {rec(rest, 30)}")
                elif i > 0 and isinstance(ch, int | float) and ch < 0:
                    neg = repr(-ch) if isinstance(ch, float) else int(-ch)
                    parts.append(f" - {neg}")
                else:
                    s = rec(ch, 20)
                    parts.append(s if i == 0 else f" + {s}")
            out = "".join(parts)
            return f"({out})" if p > 20 else out

        if isinstance(node, PRODUCT_TYPES):
            if len(node.children) >= 2 and _const_int(node.children[0]) == -1:
                rest = (
                    node.children[1]
                    if len(node.children) == 2
                    else prim.Product(node.children[1:])
                )
                out = f"-{rec(rest, 40)}"
                return f"({out})" if p > 40 else out
            out = " * ".join(rec(ch, 30) for ch in node.children)
            return f"({out})" if p > 30 else out

        for cls, sym, lprec, rprec in bin_ops:
            if isinstance(node, cls):
                lhs = node.base if cls is prim.Power else node.numerator
                rhs = node.exponent if cls is prim.Power else node.denominator
                out = f"{rec(lhs, lprec)} {sym} {rec(rhs, rprec)}"
                return f"({out})" if p > lprec else out

        if isinstance(node, COMPARISON_TYPES):
            out = f"{rec(node.left, 10)} {node.operator} {rec(node.right, 10)}"
            return f"({out})" if p > 10 else out
        if isinstance(node, LOGICAL_AND_TYPES):
            out = " and ".join(rec(c, 5) for c in node.children)
            return f"({out})" if p > 5 else out
        if isinstance(node, LOGICAL_OR_TYPES):
            out = " or ".join(rec(c, 3) for c in node.children)
            return f"({out})" if p > 3 else out
        if isinstance(node, LOGICAL_NOT_TYPES):
            out = f"not {rec(node.child, 8)}"
            return f"({out})" if p > 8 else out
        if isinstance(node, IF_TYPES):
            math_imports.add("where")
            return f"where({rec(node.condition)}, {rec(node.then)}, {rec(node.else_)})"

        if isinstance(node, lp.Reduction):
            red_fn = red_ops.get(type(node.operation).__name__.lower())
            if red_fn is None:
                warnings.append(
                    f"Unsupported Loopy reduction operation "
                    f"{type(node.operation).__name__}; "
                    "lifted using reduce_sum placeholder — manual review required."
                )
                red_fn = "reduce_sum"
            clauses = " ".join(
                f"for {ri} in {reduction_dom_fn(ri)}" for ri in node.inames
            )
            return f"{red_fn}({rec(node.expr)} {clauses})"

        if isinstance(node, CALL_TYPES):
            fn_name = (
                node.function.name
                if isinstance(node.function, VAR_TYPES)
                else str(node.function)
            )
            if (mapped := LOOPY_MATH_FUNCS.get(fn_name)) is not None:
                if mapped != "abs":
                    math_imports.add(mapped)
                emit_name = mapped
            else:
                warnings.append(
                    f"Call to non-standard function {fn_name!r} preserved verbatim; "
                    "verify Loopty math/library support."
                )
                emit_name = fn_name
            return f"{emit_name}({', '.join(rec(a) for a in node.parameters)})"

        for cls, bit_fn in bit_ops:
            if isinstance(node, cls):
                math_imports.add(bit_fn)
                return f"{bit_fn}({', '.join(rec(c) for c in node.children)})"

        warnings.append(
            f"Fallback stringification used for expression node "
            f"{type(node).__name__}: {node!r}"
        )
        return str(node)

    return rec(expr, prec)


# }}}


# {{{ Hardware tag extraction, toposort, domain selection, and schedule builder


def _classify_tag(tag: Any) -> tuple[str, Any] | None:
    import loopy.kernel.data as lp_data

    if isinstance(tag, lp_data.GroupInameTag):
        return ("group", int(tag.axis))
    if isinstance(tag, lp_data.LocalInameTag):
        return ("local", int(tag.axis))
    if isinstance(tag, lp_data.UnrollTag) or "Unroll" in type(tag).__name__:
        return ("unroll", None)
    if isinstance(tag, lp_data.VectorizeTag) or "Vectorize" in type(tag).__name__:
        return ("vec", None)
    if isinstance(tag, lp_data.ForceSequentialTag):
        return ("seq", None)
    return None


def _toposort_instructions(instructions: Sequence[Any]) -> list[Any]:
    """Stable topological sort of Loopy instructions respecting ``depends_on``."""
    by_id = {ins.id: ins for ins in instructions}
    order_index = {ins.id: idx for idx, ins in enumerate(instructions)}
    in_deg = {ins.id: 0 for ins in instructions}
    dependents: dict[str, list[str]] = {ins.id: [] for ins in instructions}

    for ins in instructions:
        for dep in getattr(ins, "depends_on", ()):
            if dep in by_id and dep != ins.id:
                in_deg[ins.id] += 1
                dependents[dep].append(ins.id)

    ready = sorted(
        (i for i, d in in_deg.items() if d == 0), key=order_index.__getitem__
    )
    result: list[Any] = []
    while ready:
        cur = ready.pop(0)
        result.append(by_id[cur])
        for nxt in dependents[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=order_index.__getitem__)

    if len(result) < len(instructions):
        seen = {ins.id for ins in result}
        result.extend(ins for ins in instructions if ins.id not in seen)
    return result


def _choose_domain_expr(
    bound: _InameBound | None,
    *,
    array_shapes: Mapping[str, tuple[Any, ...]],
    written_arrays: set[str],
    in_scope_bounds: Mapping[str, Any],
    scalar_params: set[str],
    warnings: list[str],
    iname: str,
) -> tuple[str, str | None]:
    if bound is None:
        warnings.append(
            f"Could not statically infer ISL bounds for iname {iname!r}; "
            "using Fin[n] placeholder."
        )
        return "Fin[n]", None
    extra_guard = None if bound.is_simple_zero_based else f"{iname} >= {bound.lower}"
    dom_s, matched = pick_domain_expr(
        bound.upper,
        array_shapes,
        written_arrays,
        in_scope_bounds,
        scalar_params=scalar_params,
    )
    if not matched:
        warnings.append(
            f"Loop bound {bound.upper!r} for iname {iname!r} did not match any array "
            f"axis; using Fin[{bound.upper}] directly."
        )
    return dom_s, extra_guard


def _format_shape_dim(dim: Any) -> str:
    from loopty.ir.expr import VAR_TYPES

    if isinstance(dim, int | np.integer):
        return str(int(dim))
    return dim.name if isinstance(dim, VAR_TYPES) else str(dim)


def _reconstruct_loopy_schedule(
    knl: Any,
    kname: str,
    splits: Sequence[_SplitInfo],
    reduction_inames: set[str],
    temp_memory: Mapping[str, str],
    target: str | None,
    warnings: list[str],
) -> str:
    split_by_outer = {sp.outer: sp for sp in splits}
    split_by_inner = {sp.inner: sp for sp in splits}
    has_gpu_tags = False
    tag_actions: list[tuple[str, str, Any]] = []
    split_handled_vec = {
        sp.base
        for sp in splits
        if sp.factor in (2, 4, 8, 16)
        and any(
            (ct := _classify_tag(t)) is not None and ct[0] == "vec"
            for t in knl.inames[sp.inner].tags
        )
    }

    for iname, iname_obj in knl.inames.items():
        for tag in iname_obj.tags:
            if (cls_tag := _classify_tag(tag)) is None:
                continue
            kind, detail = cls_tag
            has_gpu_tags |= kind in ("group", "local")
            if iname in split_by_outer:
                handle = f"{kname}.{split_by_outer[iname].base}.outer"
            elif iname in split_by_inner:
                sp = split_by_inner[iname]
                if sp.base in split_handled_vec and kind == "vec":
                    continue
                handle = f"{kname}.{sp.base}.inner"
            elif iname in reduction_inames:
                if kind == "unroll":
                    warnings.append(
                        f"Unroll tag on reduction iname {iname!r} noted; "
                        "apply via Schedule.split_reduce / unroll if desired."
                    )
                continue
            else:
                handle = f"{kname}.{iname}"
            tag_actions.append((kind, handle, detail))

    if target is None:
        knl_t = type(knl.target).__name__.lower()
        is_gpu = has_gpu_tags or "local" in temp_memory.values() or "cuda" in knl_t
        resolved_target = "opencl" if is_gpu else "c"
    else:
        resolved_target = target

    sched_lines = [
        "def schedule() -> Schedule:",
        f"    sched = Schedule({kname}, target={resolved_target!r})",
    ]
    for sp in splits:
        if sp.base in split_handled_vec:
            sched_lines.append(
                f"    sched = sched.vectorize({kname}.{sp.base}, width={sp.factor})"
            )
        else:
            sched_lines.append(
                f"    sched = sched.split({kname}.{sp.base}, {sp.factor})"
            )

    priority = {"group": 0, "local": 1, "unroll": 2, "vec": 3, "seq": 4}
    tag_actions.sort(key=lambda it: (priority.get(it[0], 9), it[1], str(it[2])))
    for kind, handle, detail in tag_actions:
        if kind in ("group", "local"):
            method = "on_groups" if kind == "group" else "on_items"
            axis_s = "" if detail == 0 else f", axis={detail}"
            sched_lines.append(f"    sched = sched.{method}({handle}{axis_s})")
        elif kind == "unroll":
            sched_lines.append(f"    sched = sched.unroll({handle})")
        elif kind == "vec":
            sched_lines.append(f"    sched = sched.vectorize({handle})")

    for tname, mem in sorted(temp_memory.items()):
        sched_lines.append(f"    sched = sched.set_memory({kname}.{tname}, {mem!r})")
    sched_lines.append("    return sched")
    return "\n".join(sched_lines)


# }}}


# {{{ Main Loopy lifter (`from_loopy`)


def from_loopy(
    tunit: Any,
    *,
    kernel_name: str | None = None,
    target: str | None = None,
) -> MigrationDraft:
    """Deterministically lift a Loopy ``TranslationUnit`` into a ``MigrationDraft``."""
    import islpy as isl
    import loopy as lp
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.verify.named import domains_of

    if isinstance(tunit, lp.TranslationUnit):
        knl = tunit[kernel_name] if kernel_name else tunit.default_entrypoint
    elif isinstance(tunit, lp.LoopKernel):
        knl = tunit
    else:
        raise TypeError(
            f"from_loopy() expected a loopy.TranslationUnit or LoopKernel, "
            f"got {type(tunit).__name__}"
        )

    kname = safe_ident(kernel_name or knl.name)
    warnings: list[str] = []
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    raw_domains = list(domains_of(knl))
    raw_bounds = _extract_iname_bounds_from_isl(raw_domains, list(knl.inames))
    splits, unsplit_domains = _detect_splits(knl, raw_domains, raw_bounds)
    split_map = {sp.outer: sp.base for sp in splits} | {
        sp.inner: sp.base for sp in splits
    }
    bounds = _extract_iname_bounds_from_isl(unsplit_domains, [])

    array_args: list[Any] = []
    value_args: list[Any] = []
    shape_size_names: set[str] = set()
    array_shapes: dict[str, tuple[Any, ...]] = {}
    for arg in knl.args:
        if isinstance(arg, lp.ArrayArg):
            array_args.append(arg)
            raw_shape = getattr(arg, "shape", None)
            if raw_shape is None or raw_shape is lp.auto:
                warnings.append(
                    f"Array argument {arg.name!r} has unknown/auto shape; "
                    "inferred 1D shape (n,) — please review."
                )
                shape_tuple: tuple[Any, ...] = (prim.Variable("n"),)
            elif isinstance(raw_shape, tuple):
                shape_tuple = raw_shape
            else:
                shape_tuple = (raw_shape,)
            array_shapes[arg.name] = shape_tuple
            for dim in shape_tuple:
                shape_size_names.update(_expr_vars(dim))
        elif isinstance(arg, lp.ValueArg):
            value_args.append(arg)
        else:
            warnings.append(
                f"Unrecognized Loopy argument {arg.name!r} "
                f"({type(arg).__name__}); skipped."
            )

    domain_params = {
        p for d in unsplit_domains for p in _isl_dim_names(d, isl.dim_type.param) if p
    }
    extracted_sizes: list[str] = []
    scalar_args: list[Any] = []
    scalar_param_names: set[str] = set()
    for varg in value_args:
        if varg.name in shape_size_names and _is_integer_dtype(varg.dtype):
            extracted_sizes.append(varg.name)
        else:
            scalar_args.append(varg)
            scalar_param_names.add(varg.name)
    extracted_sizes.extend(
        s for s in sorted(shape_size_names) if s not in extracted_sizes
    )

    reduction_inames: set[str] = set()
    written_arrays: set[str] = set()
    processed_insns: list[tuple[Any, Any, Any]] = []
    for ins in _toposort_instructions(knl.instructions):
        if isinstance(ins, lp.Assignment):
            if getattr(ins, "atomicity", ()):
                warnings.append(
                    f"Instruction {ins.id!r} uses atomic operations ({ins.atomicity}); "
                    "lifted as standard assignment — verify Loopty atomic_* usage."
                )
            assignee = _unsplit_expr(ins.assignee, splits)
            expr = _unsplit_expr(ins.expression, splits)
            for red in _collect_reductions(expr):
                reduction_inames.update(red.inames)
            if isinstance(assignee, SUBSCRIPT_TYPES) and isinstance(
                assignee.aggregate, VAR_TYPES
            ):
                written_arrays.add(assignee.aggregate.name)
            elif isinstance(assignee, VAR_TYPES):
                written_arrays.add(assignee.name)
            processed_insns.append((ins, assignee, expr))
        elif isinstance(ins, lp.BarrierInstruction):
            warnings.append(
                f"Explicit barrier instruction {ins.id!r} omitted from @kernel spec; "
                "Loopty inserts barriers automatically for local memory schedules."
            )
        elif not isinstance(ins, lp.NoOpInstruction):
            warnings.append(
                f"Unsupported Loopy instruction {ins.id!r} ({type(ins).__name__}); "
                "cannot lift automatically — manual review required."
            )
            processed_insns.append((ins, None, None))

    temp_arrays: dict[str, Any] = {}
    temp_memory: dict[str, str] = {}
    for tname, tv in knl.temporary_variables.items():
        tshape = getattr(tv, "shape", None)
        if tshape and tshape is not lp.auto and len(tshape) > 0:
            temp_arrays[tname] = tv
            array_shapes[tname] = tuple(tshape)
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.LOCAL:
                temp_memory[tname] = "local"
            elif addr == lp.AddressSpace.PRIVATE:
                temp_memory[tname] = "private"
            loopty_imports.add("scratch")

    param_lines: list[str] = []
    extracted_args: list[str] = []
    for arg in array_args:
        extracted_args.append(arg.name)
        axes_s = ", ".join(
            f"Fin[{_format_shape_dim(d)}]" for d in array_shapes[arg.name]
        )
        dt_s = resolve_loopty_dtype(
            arg.dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
        )
        param_lines.append(f"    {arg.name}: Arr[{axes_s}, {dt_s}],")
    for varg in scalar_args:
        extracted_args.append(varg.name)
        if varg.name in domain_params and _is_integer_dtype(varg.dtype):
            loopty_imports.add("Nat")
            dt_s = "Nat"
        else:
            dt_s = resolve_loopty_dtype(
                varg.dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
            )
        param_lines.append(f"    {varg.name}: {dt_s},")

    def _unsplit_inames(raw_inames: Iterable[str]) -> list[str]:
        mapped: list[str] = []
        for iname in raw_inames:
            b = split_map.get(iname, iname)
            if b not in mapped and b not in reduction_inames:
                mapped.append(b)
        return mapped

    def _order_inames(inames_list: list[str], assignee: Any) -> list[str]:
        ordered: list[str] = []
        if isinstance(assignee, SUBSCRIPT_TYPES):
            idx = assignee.index
            for item in idx if isinstance(idx, tuple) else (idx,):
                for v in sorted(_expr_vars(item)):
                    if v in inames_list and v not in ordered:
                        ordered.append(v)
        ordered.extend(n for n in sorted(inames_list) if n not in ordered)
        return ordered

    temp_enclosing: dict[str, tuple[str, ...]] = {}
    for tname in temp_arrays:
        scopes = [
            set(_unsplit_inames(ins.within_inames))
            for ins, assignee, expr in processed_insns
            if assignee is not None
            and tname in (_expr_vars(assignee) | _expr_vars(expr))
        ]
        if not scopes:
            temp_enclosing[tname] = ()
            continue
        temp_idx_vars: set[str] = set()
        for _ins, assignee, _expr in processed_insns:
            if (
                isinstance(assignee, SUBSCRIPT_TYPES)
                and isinstance(assignee.aggregate, VAR_TYPES)
                and assignee.aggregate.name == tname
            ):
                idx = assignee.index
                for it in idx if isinstance(idx, tuple) else (idx,):
                    temp_idx_vars.update(_expr_vars(it))
        temp_enclosing[tname] = tuple(sorted(set.intersection(*scopes) - temp_idx_vars))

    body_lines: list[str] = []
    declared_temps: set[str] = set()

    def _choose(
        b: _InameBound | None,
        scope: Mapping[str, Any],
        iname: str,
        shapes_map: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> tuple[str, str | None]:
        return _choose_domain_expr(
            b,
            array_shapes=array_shapes if shapes_map is None else shapes_map,
            written_arrays=written_arrays,
            in_scope_bounds=scope,
            scalar_params=scalar_param_names,
            warnings=warnings,
            iname=iname,
        )

    def _emit_scratch_decl(
        tname: str, indent: str, in_scope_bounds: Mapping[str, Any]
    ) -> None:
        if tname in declared_temps:
            return
        declared_temps.add(tname)
        tv = temp_arrays[tname]
        dt_s = resolve_loopty_dtype(
            tv.dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
        )
        tshape = tuple(tv.shape)
        if len(tshape) == 1:
            if (ci := _const_int(tshape[0])) is not None:
                shape_arg = f"({ci},)"
            else:
                non_temp = {
                    k: v for k, v in array_shapes.items() if k not in temp_arrays
                }
                shape_arg, _ = _choose(
                    _InameBound("_t", 0, tshape[0], True),
                    in_scope_bounds,
                    tname,
                    non_temp,
                )
        else:
            shape_arg = f"({', '.join(_format_shape_dim(d) for d in tshape)})"
        body_lines.append(f"{indent}{tname} = scratch({shape_arg}, dtype={dt_s})")

    for tname, scope in temp_enclosing.items():
        if not scope:
            _emit_scratch_decl(tname, "    ", {})

    groups: list[tuple[tuple[str, ...], list[tuple[Any, Any, Any]]]] = []
    for ins, assignee, expr in processed_insns:
        if assignee is None:
            groups.append(((), [(ins, None, None)]))
            continue
        ordered = tuple(_order_inames(_unsplit_inames(ins.within_inames), assignee))
        for tname, scope in temp_enclosing.items():
            if scope and tname in (_expr_vars(assignee) | _expr_vars(expr)):
                prefix = tuple(s for s in scope if s in ordered)
                ordered = prefix + tuple(s for s in ordered if s not in prefix)
        if groups and groups[-1][0] == ordered and groups[-1][1][0][1] is not None:
            groups[-1][1].append((ins, assignee, expr))
        else:
            groups.append((ordered, [(ins, assignee, expr)]))

    for loop_nest, insn_group in groups:
        if insn_group[0][1] is None:
            ins = insn_group[0][0]
            body_lines.append(
                f"    # TODO: unsupported Loopy instruction {ins.id!r} "
                f"({type(ins).__name__})"
            )
            continue

        in_scope_bounds: dict[str, Any] = {}
        guards: list[str] = []
        indent_level = 1
        for iname in loop_nest:
            b = bounds.get(iname)
            dom_s, extra_guard = _choose(b, in_scope_bounds, iname)
            body_lines.append(f"{'    ' * indent_level}for {iname} in {dom_s}:")
            if b is not None:
                in_scope_bounds[iname] = b.upper
            if extra_guard:
                guards.append(extra_guard)
            indent_level += 1
            cur_prefix = set(in_scope_bounds)
            for tname, scope in temp_enclosing.items():
                if scope and set(scope) == cur_prefix:
                    _emit_scratch_decl(tname, "    " * indent_level, in_scope_bounds)

        if guards:
            body_lines.append(f"{'    ' * indent_level}if {' and '.join(guards)}:")
            indent_level += 1

        def _red_dom(
            red_iname: str, _scope: Mapping[str, Any] = in_scope_bounds
        ) -> str:
            return _choose(bounds.get(red_iname), _scope, red_iname)[0]

        def _emit_e(node: Any) -> str:
            return _emit_py_expr(
                node,
                math_imports=math_imports,
                reduction_dom_fn=_red_dom,
                warnings=warnings,
            )

        for ins, assignee, expr in insn_group:
            stmt_indent = "    " * indent_level
            guard_parts = [
                _emit_e(_unsplit_expr(p, splits))
                for p in sorted(getattr(ins, "predicates", frozenset()), key=str)
            ]
            for red in _collect_reductions(expr):
                if type(red.operation).__name__.lower() in (
                    "maxreductionoperation",
                    "minreductionoperation",
                ):
                    for ri in red.inames:
                        g = nonempty_guard_for_dom(_red_dom(ri))
                        if g and g not in guard_parts:
                            guard_parts.append(g)
            if guard_parts:
                body_lines.append(f"{stmt_indent}if {' and '.join(guard_parts)}:")
                stmt_indent += "    "

            lhs, rhs = _emit_e(assignee), _emit_e(expr)
            for fn in ("reduce_sum", "reduce_max", "reduce_min"):
                if f"{fn}(" in rhs:
                    loopty_imports.add(fn)
            body_lines.append(f"{stmt_indent}{lhs} = {rhs}")

    if not body_lines:
        body_lines.append("    pass")

    return assemble_draft(
        kname=kname,
        source_kind="loopy",
        param_lines=param_lines,
        body_lines=body_lines,
        schedule_source=_reconstruct_loopy_schedule(
            knl, kname, splits, reduction_inames, temp_memory, target, warnings
        ),
        loopty_imports=loopty_imports,
        math_imports=math_imports,
        need_numpy=need_numpy,
        warnings=warnings,
        extracted_args=extracted_args,
        extracted_sizes=extracted_sizes,
    )


# }}}
