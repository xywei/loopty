"""Term AST pattern matchers, ISL domain builders, and IR helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from loopty.derive._core import DerivationRefusal

from .families import (
    AssocLegendreP,
    ChebyshevT,
    ChebyshevU,
    FourierCosSin,
    LegendreP,
    LegendreQ,
    MonomialPower,
    RecurrenceFamily,
    SphericalBesselI,
    SphericalBesselK,
    _add,
    _mul,
)

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term


def _fresh_name(base: str, taken: set[str]) -> str:
    cand = base
    n = 0
    while cand in taken:
        n += 1
        cand = f"{base}_{n}"
    taken.add(cand)
    return cand


def _resolve_name(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    for attr in ("made", "name", "array"):
        val = getattr(obj, attr, None)
        if isinstance(val, str):
            return val
    binder = getattr(obj, "binder", None)
    if binder is not None and isinstance(getattr(binder, "name", None), str):
        return binder.name
    return str(obj)


# ---------------------------------------------------------------------------
# Term AST pattern matchers & ISL domain builders
# ---------------------------------------------------------------------------


def _call_name_and_args(node: Any) -> tuple[str | None, tuple[Any, ...]]:
    from lanky.terms import Call as LankyCall
    from lanky.terms import Elementary

    from loopty.ir.expr import (
        CALL_TYPES,
        VAR_TYPES,
    )

    if isinstance(node, CALL_TYPES):
        fn = (
            node.function.name
            if isinstance(node.function, VAR_TYPES)
            else str(node.function)
        )
        return (fn, tuple(node.parameters))
    if isinstance(node, LankyCall):
        fn = (
            node.function.name
            if isinstance(node.function, VAR_TYPES)
            else str(node.function)
        )
        return (fn, tuple(node.arguments))
    if isinstance(node, Elementary):
        return (node.function, tuple(node.arguments))
    return (None, ())


def _expr_free_vars(expr: Any) -> set[str]:
    from lanky.terms import init_args

    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    names: set[str] = set()

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return
        if isinstance(node, tuple | list):
            for item in node:
                _walk(item)
            return
        if isinstance(node, VAR_TYPES):
            names.add(node.name)
            return
        if isinstance(node, SUBSCRIPT_TYPES):
            _walk(node.index)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                _walk(arg)

    _walk(expr)
    return names


def _substitute_var(expr: Any, var_name: str, replacement: Any) -> Any:
    from lanky.terms import init_args

    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    def _walk(node: Any) -> Any:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return node
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        if isinstance(node, VAR_TYPES):
            return replacement if node.name == var_name else node
        if isinstance(node, Reduction):
            if var_name in node.inames:
                return node
            return dataclasses.replace(node, body=_walk(node.body))
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            new_args = tuple(_walk(a) for a in args)
            if all(a is b for a, b in zip(new_args, args, strict=True)):
                return node
            return type(node)(*new_args)
        return node

    return _walk(expr)


def _flatten_product(expr: Any) -> list[Any]:
    from lanky.terms import Product

    from loopty.ir.expr import PRODUCT_TYPES
    from loopty.ir.term import ExplicitProduct

    if isinstance(expr, PRODUCT_TYPES | Product | ExplicitProduct):
        out: list[Any] = []
        for c in expr.children:
            out.extend(_flatten_product(c))
        return out
    return [expr]


def _flatten_sum(expr: Any) -> list[Any]:
    from lanky.terms import Add

    from loopty.ir.expr import ADD_TYPES
    from loopty.ir.term import Difference

    if isinstance(expr, Difference):
        out: list[Any] = []
        for idx, c in enumerate(expr.children):
            # Difference already carries Product((-1, b)) on the subtracted child
            out.extend(_flatten_sum(c))
        return out
    if isinstance(expr, ADD_TYPES | Add):
        out = []
        for c in expr.children:
            out.extend(_flatten_sum(c))
        return out
    return [expr]


def _match_power_of_axis(node: Any, axis: str) -> Any | None:
    """If ``node`` is ``x ** axis`` / ``pow(x, axis)`` / ``ipow``, return ``x``."""
    from loopty.ir.expr import (
        POWER_TYPES,
        VAR_TYPES,
    )

    if isinstance(node, POWER_TYPES):
        if isinstance(node.exponent, VAR_TYPES) and node.exponent.name == axis:
            if axis not in _expr_free_vars(node.base):
                return node.base
    fn, args = _call_name_and_args(node)
    if fn in ("pow", "ipow", "monomial_power") and len(args) == 2:
        base, exp = args
        if isinstance(exp, VAR_TYPES) and exp.name == axis:
            if axis not in _expr_free_vars(base):
                return base
        # Also allow (axis, x) for monomial_power(k, x)
        if (
            fn == "monomial_power"
            and isinstance(base, VAR_TYPES)
            and base.name == axis
        ):
            if axis not in _expr_free_vars(exp):
                return exp
    return None


def _match_linear_multiple(expr: Any, axis: str) -> Any | None:
    """If ``expr`` is ``axis * phi`` with ``phi`` free of ``axis``, return ``phi``."""
    from loopty.ir.expr import VAR_TYPES

    factors = _flatten_product(expr)
    axis_pos = None
    for i, f in enumerate(factors):
        if isinstance(f, VAR_TYPES) and f.name == axis:
            axis_pos = i
            break
    if axis_pos is None:
        return None
    rest = [f for i, f in enumerate(factors) if i != axis_pos]
    if not rest:
        return 1.0
    phi = _mul(*rest)
    if axis in _expr_free_vars(phi):
        return None
    return phi


def _match_cos_or_sin_multiple(node: Any, axis: str) -> tuple[str, Any] | None:
    """Match ``cos(axis * phi)`` or ``sin(axis * phi)``, returning ``(kind, phi)``."""
    fn, args = _call_name_and_args(node)
    if fn in ("cos", "sin") and len(args) == 1:
        phi = _match_linear_multiple(args[0], axis)
        if phi is not None:
            # Exclude cos(k * arccos(x)) which is ChebyshevT!
            inner_fn, _ = _call_name_and_args(phi)
            if inner_fn in ("arccos", "acos"):
                return None
            return (fn, phi)
    return None


def _match_chebyshev_t(node: Any, axis: str) -> Any | None:
    """Match ``cos(axis * arccos(x))`` or ``chebyshev_t(axis, x)``, returning ``x``."""
    from loopty.ir.expr import VAR_TYPES

    fn, args = _call_name_and_args(node)
    if fn == "cos" and len(args) == 1:
        phi = _match_linear_multiple(args[0], axis)
        if phi is not None:
            inner_fn, inner_args = _call_name_and_args(phi)
            if inner_fn in ("arccos", "acos") and len(inner_args) == 1:
                if axis not in _expr_free_vars(inner_args[0]):
                    return inner_args[0]
    if fn in ("chebyshev_t", "cheb_t") and len(args) == 2:
        if isinstance(args[0], VAR_TYPES) and args[0].name == axis:
            if axis not in _expr_free_vars(args[1]):
                return args[1]
    return None


def _match_chebyshev_u(node: Any, axis: str) -> Any | None:
    """Match ``sin((axis + 1) * arccos(x)) / sin(arccos(x))`` or ``chebyshev_u``."""
    from loopty.ir.expr import (
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    fn, args = _call_name_and_args(node)
    if fn in ("chebyshev_u", "cheb_u") and len(args) == 2:
        if isinstance(args[0], VAR_TYPES) and args[0].name == axis:
            if axis not in _expr_free_vars(args[1]):
                return args[1]
    if isinstance(node, QUOTIENT_TYPES):
        n_fn, n_args = _call_name_and_args(node.numerator)
        d_fn, d_args = _call_name_and_args(node.denominator)
        if n_fn == "sin" and d_fn == "sin" and len(n_args) == 1 and len(d_args) == 1:
            inner_fn, inner_args = _call_name_and_args(d_args[0])
            if inner_fn in ("arccos", "acos") and len(inner_args) == 1:
                if axis not in _expr_free_vars(inner_args[0]):
                    return inner_args[0]
    return None


def _match_family_call(
    node: Any, axis: str, family: RecurrenceFamily
) -> tuple[Any, Any | None] | None:
    """Match a closed-form node for ``family``, returning ``(x_expr, extra_m)``."""
    from loopty.ir.expr import VAR_TYPES

    if family.name == "MonomialPower":
        x = _match_power_of_axis(node, axis)
        return (x, None) if x is not None else None
    if family.name == "ChebyshevT":
        x = _match_chebyshev_t(node, axis)
        return (x, None) if x is not None else None
    if family.name == "ChebyshevU":
        x = _match_chebyshev_u(node, axis)
        return (x, None) if x is not None else None
    if family.name == "FourierCosSin":
        matched = _match_cos_or_sin_multiple(node, axis)
        return (matched[1], matched[0]) if matched is not None else None

    fn, args = _call_name_and_args(node)
    if fn is not None and fn in family.closed_form_names:
        if (
            len(args) == 2
            and isinstance(args[0], VAR_TYPES)
            and args[0].name == axis
        ):
            if axis not in _expr_free_vars(args[1]):
                return (args[1], None)
        if (
            len(args) == 3
            and isinstance(args[0], VAR_TYPES)
            and args[0].name == axis
        ):
            if axis not in _expr_free_vars(args[2]):
                return (args[2], args[1])
    return None


def _auto_detect_family(
    expr: Any, axis: str
) -> tuple[RecurrenceFamily, Any, Any | None] | None:
    """Auto-detect which built-in :class:`RecurrenceFamily` matches ``expr``."""
    for fam in (
        ChebyshevT,
        ChebyshevU,
        FourierCosSin,
        MonomialPower,
        LegendreP,
        LegendreQ,
        AssocLegendreP,
        SphericalBesselK,
        SphericalBesselI,
    ):
        m = _match_family_call(expr, axis, fam)
        if m is not None:
            return (fam, m[0], m[1])
    return None


def _extract_polynomial_terms(body: Any, axis: str) -> tuple[Any, Any]:
    """Extract ``(coeff_expr, x_expr)`` from ``c_d * x**d`` (summand over ``axis``)."""
    factors = _flatten_product(body)
    x_expr = None
    pow_idx = None
    for i, f in enumerate(factors):
        cand = _match_power_of_axis(f, axis)
        if cand is not None:
            x_expr = cand
            pow_idx = i
            break
    if x_expr is None or pow_idx is None:
        raise DerivationRefusal(
            f"expected polynomial summand of the form c[{axis}] * (x ** {axis}), "
            f"got {body!r}"
        )
    rest = [f for i, f in enumerate(factors) if i != pow_idx]
    coeff = _mul(*rest) if rest else 1.0
    return (coeff, x_expr)


def _extract_fourier_terms(body: Any, axis: str) -> tuple[Any | None, Any | None, Any]:
    """Extract ``(cos_c, sin_c, phi)`` from ``a_m cos(m*phi) + b_m sin(m*phi)``."""
    terms = _flatten_sum(body)
    cos_parts: list[Any] = []
    sin_parts: list[Any] = []
    phi_expr: Any = None
    phi_str: str | None = None

    for term in terms:
        factors = _flatten_product(term)
        matched_idx = None
        matched_kind = None
        matched_phi = None
        for i, f in enumerate(factors):
            m = _match_cos_or_sin_multiple(f, axis)
            if m is not None:
                matched_idx = i
                matched_kind, matched_phi = m
                break
        if matched_idx is None or matched_kind is None:
            raise DerivationRefusal(
                f"expected Fourier summand terms of the form a[{axis}]*cos({axis}*phi) "
                f"+ b[{axis}]*sin({axis}*phi), could not match term {term!r}"
            )
        cur_phi_str = str(matched_phi)
        if phi_str is None:
            phi_str = cur_phi_str
            phi_expr = matched_phi
        elif cur_phi_str != phi_str:
            raise DerivationRefusal(
                f"Fourier summand mixes distinct angles {phi_expr!r} "
                f"and {matched_phi!r}"
            )
        rest = [f for i, f in enumerate(factors) if i != matched_idx]
        coeff = _mul(*rest) if rest else 1.0
        if matched_kind == "cos":
            cos_parts.append(coeff)
        else:
            sin_parts.append(coeff)

    if phi_expr is None:
        raise DerivationRefusal(
            f"could not find any cos({axis}*phi) or sin({axis}*phi) term in {body!r}"
        )
    cos_c = _add(*cos_parts) if cos_parts else None
    sin_c = _add(*sin_parts) if sin_parts else None
    return (cos_c, sin_c, phi_expr)


def _extract_basis_product(
    body: Any, axis: str, family: RecurrenceFamily
) -> tuple[Any, Any]:
    """Extract ``(coeff_expr, x_expr)`` from ``c_k * phi_k(x)``."""
    factors = _flatten_product(body)
    for i, f in enumerate(factors):
        m = _match_family_call(f, axis, family)
        if m is not None:
            rest = [g for j, g in enumerate(factors) if j != i]
            coeff = _mul(*rest) if rest else 1.0
            return (coeff, m[0])
    raise DerivationRefusal(
        f"expected summand of the form c[{axis}] * {family.name}({axis}, x), "
        f"got {body!r}"
    )


# ---------------------------------------------------------------------------
# ISL domain helpers (strictly via islpy + loopty.verify.isl_bridge)
# ---------------------------------------------------------------------------


def _extract_axis_bound(domain: Any, axis: str) -> tuple[Any, int | None]:
    """Extract upper bound ``P`` of ``0 <= axis < P`` from ``domain``."""
    import islpy as isl

    from loopty.ir.expr import VAR_TYPES
    from loopty.verify.isl_bridge import aff_to_expr, as_isl_set, find_dim_by_name

    dom = as_isl_set(domain).coalesce()
    pos = find_dim_by_name(dom, isl.dim_type.set, axis)
    if pos < 0:
        raise DerivationRefusal(f"axis {axis!r} not found in domain {dom}")

    # Move all other set dims to params so dim_max(0) gives upper bound of axis.
    work = dom
    other_names = [
        work.get_dim_name(isl.dim_type.set, i)
        for i in range(work.dim(isl.dim_type.set))
        if i != pos
    ]
    for oname in other_names:
        idx_o = find_dim_by_name(work, isl.dim_type.set, oname)
        if idx_o >= 0:
            n_p = work.dim(isl.dim_type.param)
            work = work.move_dims(isl.dim_type.param, n_p, isl.dim_type.set, idx_o, 1)
    work = work.coalesce()
    pw_max = work.dim_max(0).coalesce()
    pieces = pw_max.get_pieces()
    if len(pieces) != 1:
        raise DerivationRefusal(
            f"axis {axis!r} does not have a single affine upper bound in {dom}"
        )
    _, max_aff = pieces[0]
    p_aff = max_aff.add_constant_val(1)
    p_expr = aff_to_expr(p_aff)
    if isinstance(p_expr, int):
        return (p_expr, p_expr)
    if p_aff.is_cst():
        cval = p_aff.get_constant_val()
        if cval.is_int():
            iv = int(cval.to_python())
            return (iv, iv)
    # Normalize pymbolic Variable to lanky Var for consistency in Term IR.
    if isinstance(p_expr, VAR_TYPES):
        from lanky.terms import Var

        return (Var(p_expr.name), None)
    return (p_expr, None)


def _extend_domain_with_axis(
    outer_dom: Any,
    axis_name: str,
    lo_expr: Any,
    hi_excl_expr: Any,
) -> Any:
    """Append set dim ``axis_name`` with ``lo_expr <= axis_name < hi_excl_expr``."""
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.verify.isl_bridge import aff_from_expr, as_isl_set, find_dim_by_name

    dom = as_isl_set(outer_dom)
    # Ensure any free parameter in lo_expr / hi_excl_expr exists in dom's params
    for expr in (lo_expr, hi_excl_expr):
        for vname in sorted(_expr_free_vars(expr)):
            if (
                find_dim_by_name(dom, isl.dim_type.set, vname) < 0
                and find_dim_by_name(dom, isl.dim_type.param, vname) < 0
            ):
                n_p = dom.dim(isl.dim_type.param)
                dom = dom.insert_dims(isl.dim_type.param, n_p, 1).set_dim_name(
                    isl.dim_type.param, n_p, vname
                )
    n_set = dom.dim(isl.dim_type.set)
    dom = dom.insert_dims(isl.dim_type.set, n_set, 1).set_dim_name(
        isl.dim_type.set, n_set, axis_name
    )
    space = dom.get_space()
    var_aff = aff_from_expr(space, prim.Variable(axis_name))
    lo_aff = aff_from_expr(space, lo_expr)
    hi_aff = aff_from_expr(space, hi_excl_expr)
    # axis - lo >= 0
    c_lo = isl.Constraint.inequality_from_aff(var_aff.sub(lo_aff))
    # (hi - 1) - axis >= 0
    c_hi = isl.Constraint.inequality_from_aff(hi_aff.add_constant_val(-1).sub(var_aff))
    return dom.add_constraint(c_lo).add_constraint(c_hi).coalesce()


def _constrain_domain(
    dom: Any,
    lhs_expr: Any,
    op: Literal["==", ">=", "<=", "<", ">"],
    rhs_expr: Any,
) -> Any:
    """Intersect ``dom`` with affine constraint ``lhs_expr <op> rhs_expr``."""
    import islpy as isl

    from loopty.verify.isl_bridge import aff_from_expr, as_isl_set, find_dim_by_name

    d = as_isl_set(dom)
    for expr in (lhs_expr, rhs_expr):
        for vname in sorted(_expr_free_vars(expr)):
            if (
                find_dim_by_name(d, isl.dim_type.set, vname) < 0
                and find_dim_by_name(d, isl.dim_type.param, vname) < 0
            ):
                n_p = d.dim(isl.dim_type.param)
                d = d.insert_dims(isl.dim_type.param, n_p, 1).set_dim_name(
                    isl.dim_type.param, n_p, vname
                )
    space = d.get_space()
    lhs = aff_from_expr(space, lhs_expr)
    rhs = aff_from_expr(space, rhs_expr)
    if op == "==":
        c = isl.Constraint.equality_from_aff(lhs.sub(rhs))
    elif op == ">=":
        c = isl.Constraint.inequality_from_aff(lhs.sub(rhs))
    elif op == "<=":
        c = isl.Constraint.inequality_from_aff(rhs.sub(lhs))
    elif op == ">":
        c = isl.Constraint.inequality_from_aff(lhs.sub(rhs).add_constant_val(-1))
    else:  # "<"
        c = isl.Constraint.inequality_from_aff(rhs.sub(lhs).add_constant_val(-1))
    return d.add_constraint(c).coalesce()


def _find_target_stmt_and_reduction(
    term: Term,
    target: str,
    axis: str,
    *,
    require_reduction: bool,
) -> tuple[int, Stmt, Any | None]:
    """Locate the statement writing ``target`` and (optionally) its sum."""
    from loopty.ir.term import Reduction

    matches = [
        (idx, s) for idx, s in enumerate(term.stmts) if s.assignee.array == target
    ]
    if not matches:
        raise DerivationRefusal(
            f"target array {target!r} is never assigned in kernel {term.name!r}"
        )
    if len(matches) != 1:
        raise DerivationRefusal(
            f"expected a single statement assigning {target!r}, found {len(matches)}"
        )
    idx, stmt = matches[0]
    if require_reduction:
        if not (
            isinstance(stmt.expr, Reduction)
            and stmt.expr.op == "sum"
            and axis in stmt.expr.inames
        ):
            raise DerivationRefusal(
                f"statement {stmt.id!r} writing {target!r} is not a reduce_sum "
                f"over axis {axis!r}"
            )
        if len(stmt.expr.inames) != 1:
            raise DerivationRefusal(
                f"expected 1D reduce_sum over {axis!r} for {target!r}, "
                f"got reduction inames {stmt.expr.inames!r}"
            )
        return (idx, stmt, stmt.expr)
    # Non-reduction or reduction
    if (
        isinstance(stmt.expr, Reduction)
        and stmt.expr.op == "sum"
        and axis in stmt.expr.inames
    ):
        return (idx, stmt, stmt.expr)
    if axis not in stmt.inames:
        raise DerivationRefusal(
            f"axis {axis!r} is neither a loop nor a reduction axis of statement "
            f"{stmt.id!r} writing {target!r}"
        )
    return (idx, stmt, None)


def _target_dtype(term: Term, target: str) -> Any:
    at = term.array_types.get(target)
    return at.dtype if at is not None else float


def _build_derived_term(
    term: Term,
    *,
    suffix: str,
    replace_idx: int,
    new_stmts_for_target: Sequence[Stmt],
    extra_temps: Sequence[tuple[str, Any]] = (),
    extra_scoped: Sequence[Any] = (),
) -> Term:
    from loopty.ir.term import Term as TermCls
    from loopty.ir.term import placed

    before = term.stmts[:replace_idx]
    after = term.stmts[replace_idx + 1 :]
    all_stmts = (*before, *new_stmts_for_target, *after)
    return TermCls(
        name=f"{term.name}_{suffix}",
        params=term.params,
        sizes=term.sizes,
        stmts=placed(all_stmts, term.stmts),
        post=None,
        reflected=term.reflected,
        temporaries=(*term.temporaries, *extra_temps),
        # the new ones are the kernel's own arrays, as those of its body are
        scratch=(*term.scratch, *(made for made, _ in extra_temps)),
        scoped_temporaries=(*term.scoped_temporaries, *extra_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )


def _make_fact(
    *,
    fact_id: str,
    kind: str,
    statement: str,
    status_str: str,
    decided_by: str | None,
    provenance: Mapping[str, Any],
    where: str,
    owner: str,
) -> Any:
    from lanky.ledger import Fact, Status

    if "lean_note" in provenance:
        statement = f"{statement}. {provenance['lean_note']}"
    return Fact(
        id=fact_id,
        kind=kind,
        statement=statement,
        term=None,
        status=Status(status_str),
        decided_by=decided_by,
        provenance=dict(provenance),
        where=where or "<loopty.derive>",
        owner=owner,
    )
