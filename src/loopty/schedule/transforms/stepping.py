"""Lattice stepping, zero-base unrolling, and domain counting transforms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module

from .domains import _as_set, domains_of, with_domains

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")


def _ranked(names: Sequence[str], order: Sequence[str]) -> list[str]:
    """``names`` outermost first: in ``order``, then the rest as they come."""
    rank = {name: k for k, name in enumerate(order)}
    return sorted(
        names, key=lambda name: (rank.get(name, len(order)), names.index(name))
    )


def _stride_of(domain: Any, name: str, inner: Sequence[str]) -> tuple[int, Any]:
    """The stride of ``name`` in ``domain`` given its outer loops, and its offset."""
    projected = _as_set(domain)
    for other in inner:
        dims = projected.get_var_names(isl.dim_type.set)
        if other in dims:
            projected = projected.project_out(
                isl.dim_type.set, dims.index(other), 1
            )
    info = projected.get_stride_info(
        projected.get_var_names(isl.dim_type.set).index(name)
    )
    return info.get_stride().to_python(), info.get_offset()


def _stepped(
    kernel: Any, order: Sequence[str], tags: Mapping[str, str]
) -> tuple[Any, dict[str, str]]:
    """``kernel`` with each loop over a lattice written as a count of steps."""
    if kernel is None:
        return None, {}
    from loopy.match import parse_stack_match
    from loopy.symbolic import (
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
        get_dependencies,
    )
    from pymbolic.mapper.substitutor import make_subst_func

    from loopty.verify.isl_bridge import aff_to_expr

    entry = kernel.default_entrypoint
    within: dict[str, set[str]] = {}
    folded: set[str] = set()
    for insn in entry.instructions:
        for name in insn.within_inames:
            within.setdefault(name, set()).add(insn.id)
        folded |= set(insn.reduction_inames())
    domains = domains_of(entry)
    nested: set[str] = set()
    for domain in domains:
        nested |= set(domain.get_var_names(isl.dim_type.param))
    fresh = entry.get_var_name_generator()
    substitution: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    shown: dict[str, str] = {}
    for position, domain in enumerate(domains):
        # A single convex BasicSet with no existential divs and no equalities
        # contains every integer point between its bounds (stride is always 1).
        if isinstance(domain, isl.BasicSet):
            if domain.dim(isl.dim_type.div) == 0 and not any(
                c.is_equality() for c in domain.get_constraints()
            ):
                continue
        elif domain.n_basic_set() == 1:
            (bset,) = domain.get_basic_sets()
            if bset.dim(isl.dim_type.div) == 0 and not any(
                c.is_equality() for c in bset.get_constraints()
            ):
                continue
        params = set(domain.get_var_names(isl.dim_type.param))
        ranked = _ranked(list(domain.get_var_names(isl.dim_type.set)), order)
        for k, name in enumerate(ranked):
            if name in tags or name not in within or name in folded | nested:
                continue
            try:
                stride, offset = _stride_of(domain, name, ranked[k + 1 :])
            except isl.Error:  # pragma: no cover - isl finds no stride
                continue
            if stride <= 1:
                continue
            around = {
                renamed.get(outer, outer)
                for outer in ranked[:k]
                if within[name] <= within.get(outer, set())
            }
            value = aff_to_expr(offset)
            if not set(get_dependencies(value)) - params <= around:
                continue
            counter = fresh(f"{name}_step")
            value = stride * prim.Variable(counter) + value
            counted = _counted(domain, name, counter, value)
            if counted is None:
                continue
            domain = counted
            substitution[name] = value
            renamed[name] = counter
            shown[name] = _stepped_text(stride, counter, offset, order)
        domains[position] = domain
    if renamed:
        insns = [
            insn.copy(
                within_inames=frozenset(renamed.get(n, n) for n in insn.within_inames)
            )
            if insn.within_inames & set(renamed)
            else insn
            for insn in entry.instructions
        ]
        priority = frozenset(
            tuple(renamed.get(name, name) for name in nest)
            for nest in entry.loop_priority
        )
        entry = with_domains(
            entry, domains, instructions=insns, loop_priority=priority
        )
        context = SubstitutionRuleMappingContext(
            entry.substitutions, entry.get_var_name_generator()
        )
        mapper = RuleAwareSubstitutionMapper(
            context, make_subst_func(substitution), within=parse_stack_match(None)
        )
        entry = context.finish_kernel(
            mapper.map_kernel(entry, map_args=False, map_tvs=False)
        )
        kernel = kernel.with_kernel(entry)
    return _zero_base_unrolled(kernel), shown


def _zero_base_unrolled(kernel: Any) -> Any:
    from loopty.schedule import _constant_width_offset
    """Zero-base unrolled/vectorized loops that have parametric affine lower bounds.

    When a loop tagged ``unr``/``ilp``/``vec`` has domain
    ``L(outer) <= j < L(outer) + W`` for constant ``W``, substitute
    ``j = L(outer) + j_unr`` (``0 <= j_unr < W``) so Loopy's unroller or
    vectorizer sees constant bounds ``[0, W)``.
    """
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.kernel.data import UnrolledIlpTag, UnrollTag, VectorizeTag
    from loopy.match import parse_stack_match
    from loopy.symbolic import (
        IdentityMapper,
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
    )
    from pymbolic.mapper.substitutor import make_subst_func

    from loopty.verify.isl_bridge import static_max_of_pw_aff

    entry = kernel.default_entrypoint
    unroll_types = (UnrollTag, UnrolledIlpTag, VectorizeTag)
    targets: list[tuple[str, Any, frozenset[Any]]] = []
    for name in sorted(entry.all_inames()):
        itags = entry.inames[name].tags if name in entry.inames else frozenset()
        if not any(isinstance(t, unroll_types) for t in itags):
            continue
        try:
            size = entry.get_iname_bounds(name, constants_only=True).size
            static_max_of_pw_aff(size, constants_only=True)
            continue
        except (isl.Error, StaticValueFindingError):
            pass
        found = _constant_width_offset(entry, name)
        if found is None:
            continue
        lo_expr, _width = found
        targets.append((name, lo_expr, itags))

    if not targets:
        return kernel

    fresh = entry.get_var_name_generator()
    domains = list(domains_of(entry))
    substitution: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    new_tags: dict[str, frozenset[Any]] = {}
    for name, lo_expr, itags in targets:
        off = fresh(f"{name}_unr")
        val = lo_expr + prim.Variable(off)
        updated_doms = list(domains)
        applied = False
        for pos, dom in enumerate(domains):
            if _as_set(dom).find_dim_by_name(isl.dim_type.set, name) >= 0:
                counted = _counted(dom, name, off, val)
                if counted is None:
                    applied = False
                    break
                updated_doms[pos] = counted
                applied = True
        if not applied:
            continue
        domains = updated_doms
        substitution[name] = val
        renamed[name] = off
        new_tags[off] = itags

    if not renamed:
        return kernel

    class _RenameRedInames(IdentityMapper):
        def map_reduction(self, expr: Any) -> Any:
            new_inames = tuple(renamed.get(n, n) for n in expr.inames)
            return type(expr)(
                expr.operation,
                new_inames,
                self.rec(expr.expr),
                allow_simultaneous=expr.allow_simultaneous,
            )

    renamer = _RenameRedInames()
    insns = []
    for insn in entry.instructions:
        if insn.within_inames & set(renamed):
            insn = insn.copy(
                within_inames=frozenset(renamed.get(n, n) for n in insn.within_inames)
            )
        if insn.reduction_inames() & set(renamed):
            insn = insn.with_transformed_expressions(renamer)
        insns.append(insn)

    priority = frozenset(
        tuple(renamed.get(name, name) for name in nest)
        for nest in entry.loop_priority
    )
    entry = with_domains(
        entry, domains, instructions=insns, loop_priority=priority
    )
    context = SubstitutionRuleMappingContext(
        entry.substitutions, entry.get_var_name_generator()
    )
    mapper = RuleAwareSubstitutionMapper(
        context, make_subst_func(substitution), within=parse_stack_match(None)
    )
    entry = context.finish_kernel(
        mapper.map_kernel(entry, map_args=False, map_tvs=False)
    )
    out = kernel.with_kernel(entry)
    for off, itags in new_tags.items():
        for tag in itags:
            out = lp.tag_inames(out, {off: tag})
    return out


def _counted(domain: Any, name: str, counter: str, value: Any) -> Any:
    """``domain`` over ``counter`` in place of ``name``, where ``name = value``."""
    from loopty.verify.named import aff_from_expr

    before = _as_set(domain)
    names = list(before.get_var_names(isl.dim_type.set))
    space = before.get_space().set_dim_name(
        isl.dim_type.set, names.index(name), counter
    )
    try:
        listed = isl.AffList.alloc(space.get_ctx(), len(names))
        for other in names:
            listed = listed.add(
                aff_from_expr(space, value if other == name else prim.Variable(other))
            )
        function = isl.MultiAff.from_aff_list(
            space.map_from_domain_and_range(before.get_space()), listed
        )
        after = before.preimage_multi_aff(function).coalesce()
        if not after.apply(isl.Map.from_multi_aff(function)).is_equal(before):
            return None  # pragma: no cover - isl's stride holds by construction
    except isl.Error:  # pragma: no cover - defensive against isl declining
        return None
    if after.n_basic_set() != 1:  # pragma: no cover - a preimage of a basic set
        return None
    (out,) = after.get_basic_sets()
    if out.dim(isl.dim_type.div):
        # Reindexing a tiled lattice can leave redundant existential integer
        simpler = out.remove_divs()
        if out.is_equal(simpler):
            return simpler
    return out


def _stepped_text(
    stride: int, counter: str, offset: Any, order: Sequence[str] = ()
) -> str:
    """``2*b_step - a``: a loop as its counter, the way a reader writes it."""
    from loopty.verify.isl_bridge import aff_to_expr

    if offset.dim(isl.dim_type.div) or offset.get_denominator_val().to_python() != 1:
        return f"{stride}*{counter} + {aff_to_expr(offset)}"
    terms = [(stride, counter)]
    for kind in (isl.dim_type.in_, isl.dim_type.param):
        found = []
        for k in range(offset.dim(kind)):
            coefficient = offset.get_coefficient_val(kind, k).to_python()
            if coefficient:
                found.append((coefficient, offset.get_dim_name(kind, k)))
        if kind == isl.dim_type.in_:
            ranked = _ranked([name for _, name in found], order)
            found.sort(key=lambda term: ranked.index(term[1]))
        terms.extend(found)
    out = ""
    for coefficient, name in terms:
        magnitude = "" if abs(coefficient) == 1 else f"{abs(coefficient)}*"
        if not out:
            out = f"{'-' if coefficient < 0 else ''}{magnitude}{name}"
        else:
            out += f" {'-' if coefficient < 0 else '+'} {magnitude}{name}"
    constant = offset.get_constant_val().to_python()
    if constant:
        out += f" {'-' if constant < 0 else '+'} {abs(constant)}"
    return out
