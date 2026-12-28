"""Loopy kernel rewriting, domain planning, OpenCL local prep, and lattice steps."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.schedule.helpers import _dim_names, _loopy_dtype, _widens
from loopty.schedule.private_axes import shrink_private_axes

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
from loopty.ir.expr import (
    CALL_TYPES,
    FLOORDIV_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


def as_isl(obj: Any) -> Any:
    return _named.as_isl(obj)


def domains_of(entry: Any) -> Any:
    return _named.domains_of(entry)


def with_domains(entry: Any, domains: Any, **kwargs: Any) -> Any:
    return _named.with_domains(entry, domains, **kwargs)


def _unconverted_in_subscripts(kernel: Any, rules: Mapping[str, Any]) -> Any:
    """``kernel``, each rule of ``rules`` read in a subscript without its cast."""
    from loopy.kernel.data import SubstitutionRule
    from loopy.symbolic import UncachedIdentityMapper

    entry = kernel.default_entrypoint
    substitutions = dict(entry.substitutions)
    for name, index_name in rules.items():
        rule = substitutions[name]
        substitutions[index_name] = SubstitutionRule(
            name=index_name, arguments=rule.arguments, expression=rule.expression.child
        )

    class _InSubscripts(UncachedIdentityMapper):
        def __init__(self) -> None:
            super().__init__()
            self.depth = 0

        def map_subscript(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            aggregate = self.rec(expr.aggregate, *args, **kwargs)
            self.depth += 1
            try:
                index = self.rec(expr.index, *args, **kwargs)
            finally:
                self.depth -= 1
            return type(expr)(aggregate, index)

        def map_call(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            function = expr.function
            parameters = tuple(self.rec(p, *args, **kwargs) for p in expr.parameters)
            if (
                self.depth
                and isinstance(function, VAR_TYPES)
                and function.name in rules
            ):
                function = prim.Variable(rules[function.name])
            return type(expr)(function, parameters)

    mapper = _InSubscripts()
    entry = entry.copy(
        substitutions=substitutions,
        instructions=[
            insn.with_transformed_expressions(mapper) for insn in entry.instructions
        ],
    )
    return kernel.with_kernel(entry)


def _substituted_kernel(
    kernel: Any,
    array: str,
    removed: Sequence[str],
    producer: str,
    computed: Any = None,
) -> tuple[Any, str | None]:
    """``kernel`` with ``array`` computed where it is read, or why not."""
    from loopy.symbolic import TypeCast

    value = computed
    try:
        entry = kernel.default_entrypoint
        dtype = entry.temporary_variables[array].dtype
        stored = None if dtype is None or dtype is lp.auto else dtype.numpy_dtype
        if value is None:
            value = _loopy_dtype(kernel, producer)
        converts = stored is not None and value != stored
        if converts:
            entry = entry.copy(
                instructions=[
                    insn.copy(expression=TypeCast(dtype, insn.expression))
                    if insn.id == producer
                    else insn
                    for insn in entry.instructions
                ]
            )
            kernel = kernel.with_kernel(entry)
        if removed:
            loops = {
                name
                for insn in entry.instructions
                if insn.id in removed
                for name in insn.within_inames
            }
            kernel = lp.remove_instructions(kernel, set(removed))
            kernel = lp.remove_unused_inames(kernel, loops)
        before = set(kernel.default_entrypoint.substitutions)
        kernel = lp.assignment_to_subst(kernel, array)
        if converts and _widens(value, stored):
            entry = kernel.default_entrypoint
            taken = set(entry.substitutions) | entry.all_variable_names()
            rules: dict[str, str] = {}
            for name in sorted(set(entry.substitutions) - before):
                if not isinstance(entry.substitutions[name].expression, TypeCast):
                    continue
                index_name = f"{name}_index"
                while index_name in taken:
                    index_name = f"{index_name}_"
                taken.add(index_name)
                rules[name] = index_name
            kernel = _unconverted_in_subscripts(kernel, rules)
    except Exception as exc:  # noqa: BLE001 - loopy's refusals are of many kinds
        return None, (
            f"loopy could not compute {array} where it is read: "
            f"{type(exc).__name__}: {exc}"
        )
    return kernel, None


def _shifts(shift: int | tuple[int, ...], depth: int, text: str) -> tuple[int, ...]:
    """The shift of each loop :meth:`Schedule.fuse` fuses, as it was given."""
    if isinstance(shift, bool):
        raise TypeError(f"{text}: a shift is a whole number, not {shift!r}")
    if isinstance(shift, int):
        if depth == 1 or shift == 0:
            return (shift,) * depth
        raise ValueError(
            f"{text}: the fusion fuses {depth} loops, so it takes one shift per "
            f"loop, outermost first, such as shift=({shift}, 0)"
        )
    values = tuple(shift)
    if len(values) != depth or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in values
    ):
        raise ValueError(
            f"{text}: the fusion fuses {depth} loop{'s' if depth > 1 else ''}, "
            f"so it takes {depth} whole number{'s' if depth > 1 else ''} as its "
            f"shift, outermost first, not {shift!r}"
        )
    return values


def _check_factor(factor: int) -> None:
    """A split or tile factor has to be a positive integer."""
    if factor < 1:
        raise ValueError(f"a split factor must be positive, not {factor}")


class _Inexpressible(ValueError):
    """A reindexing the kernel rewrite cannot write for loopy, and why."""


def _nested_domain_maps(
    entry: Any, mapping: isl.Map
) -> tuple[isl.Map, isl.Map] | None:
    """Factor a total two-coordinate map along an actual loopy domain nest."""
    source = _dim_names(mapping, isl.dim_type.in_)
    target = _dim_names(mapping, isl.dim_type.out)
    if len(source) != 2 or len(target) != 2 or not set(source) <= entry.all_inames():
        return None
    # An intermediate rewrite must not capture the other source coordinate.
    if target[1] == source[0] or target[0] == source[1]:
        return None
    row_home, fiber_home = (entry.get_home_domain_index(name) for name in source)
    if row_home == fiber_home:
        return None
    if row_home not in entry.all_parents_per_domain()[fiber_home]:
        return None
    row = mapping.project_out(isl.dim_type.in_, 1, 1).project_out(
        isl.dim_type.out, 1, 1
    )
    fiber = mapping.project_out(isl.dim_type.out, 0, 1).move_dims(
        isl.dim_type.param, mapping.dim(isl.dim_type.param), isl.dim_type.in_, 0, 1
    )
    if not row.is_bijective() or not fiber.is_bijective():
        return None

    def covers(names: Sequence[str], domain: isl.Set) -> bool:
        if domain.plain_is_universe():
            return True
        actual = _as_set(as_isl(entry.get_inames_domain(frozenset(names))))
        dims = actual.get_var_names(isl.dim_type.set)
        axes = _picking(len(dims), [dims.index(name) for name in names])
        return actual.apply(axes).is_subset(domain)

    if not covers(source, mapping.domain()) or not covers(source[:1], row.domain()):
        return None
    return fiber, row


def _affine_kernel(
    kernel: Any,
    mapping: isl.Map,
    pieces: Mapping[str, isl.Map] | None = None,
    sizes: Sequence[str] = (),
) -> tuple[Any, str | None]:
    """The loopy kernel reindexed along ``mapping``, or why it cannot be."""
    from loopy.match import Id, parse_stack_match
    from loopy.symbolic import (
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
    )
    from pymbolic.mapper.substitutor import make_subst_func

    entry = kernel.default_entrypoint
    uniform = pieces is None or all(
        piece.is_equal(mapping) for piece in pieces.values()
    )
    nested = _nested_domain_maps(entry, mapping) if uniform else None
    if nested is not None:
        # Move the fiber while its row still has the source name. Then move
        # the row, including the fiber domain's parameter and length lookup.
        moved = kernel
        for part in nested:
            moved, reason = _affine_kernel(moved, part, sizes=sizes)
            if reason is not None:
                return kernel, reason
        return moved, None
    taken = (
        set()
        if pieces is None
        else {_dim_names(piece, isl.dim_type.in_) for piece in pieces.values()}
    )
    try:
        if len(taken) > 1:
            assert pieces is not None
            domains, insns, substitutions, predicates = _fused_plan(
                entry, pieces, sizes
            )
        else:
            domains, insns, substitutions, predicates = _shared_plan(
                entry, mapping, pieces, sizes
            )
    except _Inexpressible as exc:
        return kernel, str(exc)
    except isl.Error as exc:
        return kernel, f"isl could not rewrite the kernel along the map: {exc}"

    # loopy's own transforms refuse to remap an iname a loop priority
    entry = with_domains(
        entry, domains, instructions=insns, loop_priority=frozenset()
    )
    for key, substitution in substitutions.items():
        context = SubstitutionRuleMappingContext(
            entry.substitutions, entry.get_var_name_generator()
        )
        mapper = RuleAwareSubstitutionMapper(
            context,
            make_subst_func(substitution),
            within=parse_stack_match(None if key is None else Id(key)),
        )
        entry = context.finish_kernel(
            mapper.map_kernel(entry, map_args=False, map_tvs=False)
        )
    if predicates:
        # Added after the substitution, because they are written in the new
        # loops already, and a new loop may keep the name of an old one.
        entry = entry.copy(
            instructions=[
                insn.copy(predicates=_first(predicates[insn.id], insn.predicates))
                if insn.id in predicates
                else insn
                for insn in entry.instructions
            ]
        )
    return kernel.with_kernel(entry), None


#: What a plan of :func:`_affine_kernel` gives: the new domains, the
_Plan = tuple[list[Any], list[Any], dict[Any, dict[str, Any]], dict[str, Any]]


def _shared_plan(
    entry: Any,
    mapping: isl.Map,
    pieces: Mapping[str, isl.Map] | None,
    sizes: Sequence[str] = (),
) -> _Plan:
    """The rewrite along one map, or maps per statement over the same loops."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    mapped = set(inputs)
    loops = ", ".join(inputs)

    current = domains_of(entry)
    homes = [
        k
        for k, domain in enumerate(current)
        if mapped & set(domain.get_var_names(isl.dim_type.set))
    ]
    if len(homes) != 1 or not mapped <= set(
        current[homes[0]].get_var_names(isl.dim_type.set)
    ):
        raise _Inexpressible(
            f"the loops {loops} are not all defined by one loopy domain, and "
            "the map does not factor into separate bijections covering a row "
            "and its nested fiber"
        )
    home = homes[0]
    before = current[home]
    if pieces is not None:
        first = next(iter(pieces.values()))
        if all(piece.is_equal(first) for piece in pieces.values()):
            mapping, pieces = first, None

    insns = []
    for insn in entry.instructions:
        inside = mapped & insn.within_inames
        if inside and inside != mapped:
            raise _Inexpressible(
                f"instruction {insn.id} runs in {', '.join(sorted(inside))} "
                f"and not in all of {loops}"
            )
        if inside:
            insn = insn.copy(
                within_inames=(insn.within_inames - mapped) | set(outputs)
            )
        insns.append(insn)

    if pieces is not None:
        pieces = _with_bound_maps(entry, mapped, pieces)
    domains = list(current)
    predicates: dict[str, Any] = {}
    substitutions: dict[Any, dict[str, Any]]
    if pieces is None:
        domains[home] = _image(before, mapping)
        substitutions = {None: _substitution(mapping, before)}
    else:
        images = {key: _image_set(before, piece) for key, piece in pieces.items()}
        domains[home], predicates = _shared_image(images, before, sizes)
        substitutions = {
            key: _substitution(piece, before) for key, piece in pieces.items()
        }
    for k, domain in enumerate(current):
        if k != home and mapped & set(domain.get_var_names(isl.dim_type.param)):
            moved = mapping if pieces is None else _governing(entry, domain, pieces)
            domains[k] = _image_of_params(domain, moved)
    return domains, insns, substitutions, predicates


def _fused_plan(
    entry: Any, pieces: Mapping[str, isl.Map], sizes: Sequence[str] = ()
) -> _Plan:
    """The rewrite along maps per statement that fuse loops of two domains."""
    from loopty.backends.lower import _nest_domains

    outputs = _dim_names(next(iter(pieces.values())), isl.dim_type.out)
    groups: dict[tuple[str, ...], list[str]] = {}
    for key, piece in pieces.items():
        groups.setdefault(_dim_names(piece, isl.dim_type.in_), []).append(key)
    mapped = {name for inputs in groups for name in inputs}
    current = _cut_for(domains_of(entry), groups)
    entry = with_domains(entry, current)
    homes: dict[tuple[str, ...], int] = {}
    for inputs in groups:
        defining = [
            k
            for k, domain in enumerate(current)
            if set(inputs) & set(domain.get_var_names(isl.dim_type.set))
        ]
        names = (
            set(current[defining[0]].get_var_names(isl.dim_type.set))
            if len(defining) == 1
            else set()
        )
        if names != set(inputs):
            raise _Inexpressible(
                f"the loops {', '.join(inputs)} are not a loopy domain of their "
                "own, and maps that fuse loops rewrite the kernel only where "
                "each statement's loops are one domain with no other loop in it"
            )
        homes[inputs] = defining[0]

    pieces = _with_bound_maps(entry, mapped, pieces)
    home_of = {
        key: homes[_dim_names(piece, isl.dim_type.in_)] for key, piece in pieces.items()
    }
    insns = []
    for insn in entry.instructions:
        inside = mapped & insn.within_inames
        if not inside:
            insns.append(insn)
            continue
        piece = pieces.get(insn.id)
        if piece is None or inside != set(_dim_names(piece, isl.dim_type.in_)):
            raise _Inexpressible(
                f"instruction {insn.id} runs in {', '.join(sorted(inside))}, "
                "which no one map of the step takes"
            )
        insns.append(
            insn.copy(within_inames=(insn.within_inames - inside) | set(outputs))
        )

    images = {
        key: _image_set(current[home_of[key]], piece)
        for key, piece in pieces.items()
    }
    common = next(iter(images.values()))
    for image in images.values():
        common = common.align_params(image.get_space())
    images = {
        key: image.align_params(common.get_space()) for key, image in images.items()
    }
    first = min(homes.values())
    shared, predicates = _shared_image(images, current[first], sizes)
    substitutions: dict[Any, dict[str, Any]] = {
        key: _substitution(piece, current[home_of[key]])
        for key, piece in pieces.items()
    }
    domains: list[Any] = []
    for k, domain in enumerate(current):
        if k in homes.values():
            if k == first:
                domains.append(shared)
            continue
        if mapped & set(domain.get_var_names(isl.dim_type.param)):
            domain = _image_of_params(domain, _governing(entry, domain, pieces))
        domains.append(domain)
    return _nest_domains(domains), insns, substitutions, predicates


def _cut_for(domains: Sequence[Any], groups: Iterable[Sequence[str]]) -> list[Any]:
    """``domains``, with each one whose outer loops a map takes cut after them."""
    from loopty.backends.lower import _outer_part

    out = list(domains)
    for inputs in groups:
        defining = [
            k
            for k, domain in enumerate(out)
            if set(inputs) & set(domain.get_var_names(isl.dim_type.set))
        ]
        if len(defining) != 1:
            continue
        (k,) = defining
        names = list(out[k].get_var_names(isl.dim_type.set))
        keep = len(inputs)
        if len(names) <= keep or not set(inputs) <= set(names):
            continue
        domain = _leading(out[k], inputs)
        outer = _outer_part(domain, keep)
        inner = domain.move_dims(
            isl.dim_type.param,
            domain.dim(isl.dim_type.param),
            isl.dim_type.set,
            0,
            keep,
        )
        out[k : k + 1] = [outer, inner]
    return out


def _leading(domain: Any, first: Sequence[str]) -> Any:
    """``domain`` with the loops ``first`` as its first dimensions, in that order."""
    names = list(domain.get_var_names(isl.dim_type.set))
    order = [*first, *(name for name in names if name not in first)]
    if order == names:
        return domain
    out = _as_set(domain).apply(
        _picking(len(names), [names.index(name) for name in order])
    )
    for k, name in enumerate(order):
        out = out.set_dim_name(isl.dim_type.set, k, name)
    if isinstance(domain, isl.BasicSet):
        return _one_basic_set(out, domain)
    return out


def _first(own: Any, others: frozenset[Any]) -> frozenset[Any]:
    """The predicates ``own`` and ``others``, with ``own`` evaluated first."""
    from loopty.backends.lower import walk

    def could_fault(node: Any) -> bool:
        if isinstance(node, SUBSCRIPT_TYPES | CALL_TYPES):
            return True
        return isinstance(
            node, FLOORDIV_TYPES | QUOTIENT_TYPES | REMAINDER_TYPES
        ) and not isinstance(node.denominator, int)

    return frozenset(
        [
            own,
            *(
                prim.LogicalAnd((own, other))
                if any(could_fault(node) for node in walk(other))
                else other
                for other in others
            ),
        ]
    )


def _substitution(mapping: isl.Map, domain: Any) -> dict[str, Any]:
    """Each old loop as the expression of the new ones that ``mapping`` gives."""
    from loopty.verify.isl_bridge import pw_aff_to_expr

    inverse = _inverse(mapping, domain)
    out = {}
    for k, name in enumerate(_dim_names(mapping, isl.dim_type.in_)):
        piece = inverse.get_pw_aff(k).coalesce()
        if piece.n_piece() != 1:
            raise _Inexpressible(
                f"the inverse of the map is piecewise in {name} ({piece}), "
                "and a loop variable is replaced by one expression"
            )
        out[name] = pw_aff_to_expr(piece)
    return out


def _common_strides(images: isl.Set, hull: isl.BasicSet) -> isl.BasicSet:
    """Keep each lattice shared by all images at a fixed outer-loop prefix."""
    from math import gcd

    kind = isl.dim_type.set
    rank = images.dim(kind)
    for axis in range(rank):
        # Inner coordinates cannot establish a stride of an outer loop.
        inner = rank - axis - 1
        prefix = images.project_out(kind, axis + 1, inner) if inner else images
        pieces = [
            part.to_set().get_stride_info(axis) for part in prefix.get_basic_sets()
        ]
        stride = gcd(*(piece.get_stride().to_python() for piece in pieces))
        if stride <= 1:
            continue
        space = isl.LocalSpace.from_space(prefix.get_space())
        offset = pieces[0].get_offset()
        difference = isl.Aff.var_on_domain(space, kind, axis) - offset
        while stride > 1:
            # Different pieces may be cosets of one larger stride. A point
            lattice = difference.mod_val(stride).zero_basic_set()
            missed = prefix.subtract(lattice.to_set())
            if missed.is_empty():
                shared = lattice.add_dims(kind, inner) if inner else lattice
                hull = hull.intersect(shared)
                break
            delta = difference.eval(missed.sample_point())
            stride = gcd(stride, delta.to_python()) if delta.is_int() else 1
    return hull


def _shared_image(
    images: Mapping[str, isl.Set], before: Any, sizes: Sequence[str] = ()
) -> tuple[isl.BasicSet, dict[str, Any]]:
    """One domain for loops whose statements move by maps of their own."""
    from loopty.verify.isl_bridge import set_to_cond_expr

    union: isl.Set | None = None
    for image in images.values():
        union = image if union is None else union.union(image)
    assert union is not None
    union = union.coalesce()
    if union.n_basic_set() == 1:
        (shared,) = union.get_basic_sets()
    else:
        shared = union.polyhedral_hull()
        known = [
            name
            for name in sizes
            if name in union.get_var_names(isl.dim_type.param)
        ]
        if not shared.is_bounded() and known:
            context = isl.Set(
                f"[{', '.join(known)}] -> "
                f"{{ : {' and '.join(f'{name} >= 0' for name in known)} }}"
            )
            union = union.intersect_params(context.align_params(union.get_space()))
            shared = union.polyhedral_hull()
        if not shared.is_bounded():
            raise _Inexpressible(
                f"the new loops run over every point of the images, {union}, "
                "and no one loopy domain bounds them: their hull is unbounded"
            )
        shared = _common_strides(union, shared)
    wide = _as_set(shared)
    predicates: dict[str, Any] = {}
    for key, image in images.items():
        narrow = image.align_params(wide.get_space())
        if narrow.is_equal(wide.align_params(narrow.get_space())):
            continue
        extra = narrow.gist(wide.align_params(narrow.get_space()))
        try:
            predicates[key] = set_to_cond_expr(extra)
        except Exception as exc:  # noqa: BLE001 - loopy's words for it vary
            raise _Inexpressible(
                f"the image of the domain {before} for {key} is {image}, "
                f"narrower than the domain its loops share, {shared}, and the "
                f"difference cannot be written as a condition ({exc})"
            ) from exc
    return shared, predicates


def _with_bound_maps(
    entry: Any, mapped: set[str], pieces: Mapping[str, isl.Map]
) -> dict[str, isl.Map]:
    """``pieces``, with a map for every other instruction in the mapped loops."""
    out = dict(pieces)
    for insn in entry.instructions:
        if insn.id in out or not mapped & insn.within_inames:
            continue
        # a statement's sum held once in a private temporary, ``m_step_sum0``
        owners = [key for key in pieces if insn.id.startswith(f"{key}_sum")]
        if owners:
            out[insn.id] = pieces[max(owners, key=len)]
            continue
        written = set(insn.assignee_var_names())
        bounded = [
            domain
            for domain in domains_of(entry)
            if written & set(domain.get_var_names(isl.dim_type.param))
        ]
        if not bounded:
            raise _Inexpressible(
                f"instruction {insn.id} runs in {', '.join(sorted(mapped))} "
                "and belongs to no statement, so it has no map of its own, "
                "and the statements in those loops move by different maps"
            )
        maps = [_governing(entry, domain, pieces) for domain in bounded]
        if not all(m.is_equal(maps[0]) for m in maps):
            # Two fibers of one row, whose statements move apart.
            raise _Inexpressible(
                f"instruction {insn.id} bounds loops whose statements move by "
                "different maps, and it runs once per row"
            )
        out[insn.id] = maps[0]
    return out


def _governing(entry: Any, domain: Any, pieces: Mapping[str, isl.Map]) -> isl.Map:
    """The map a domain nested in the mapped loops moves along."""
    names = set(domain.get_var_names(isl.dim_type.set))
    users = [
        insn.id
        for insn in entry.instructions
        if names & (set(insn.within_inames) | set(insn.reduction_inames()))
    ]
    if not users:  # pragma: no cover - a domain holds a loop some instruction runs in
        return next(iter(pieces.values()))
    maps = [pieces[user] for user in users if user in pieces]
    if len(maps) != len(users) or not all(m.is_equal(maps[0]) for m in maps):
        raise _Inexpressible(
            f"the domain {domain} is nested in the mapped loops and holds "
            f"{', '.join(users)}, which move by different maps, and loopy "
            "gives the loops it defines one domain"
        )
    return maps[0]


def _picking(count: int, positions: Sequence[int]) -> isl.Map:
    """The map that keeps the dimensions at ``positions`` of a ``count``-tuple."""
    source = ", ".join(f"d{k}" for k in range(count))
    target = ", ".join(f"d{k}" for k in positions)
    return isl.Map(f"{{ [{source}] -> [{target}] }}")


def _alongside(mapping: isl.Map, count: int) -> isl.Map:
    """``mapping`` on the first dimensions, the identity on ``count`` more."""
    if not count:
        return mapping
    rest = ", ".join(f"r{k}" for k in range(count))
    return mapping.flat_product(isl.Map(f"{{ [{rest}] -> [{rest}] }}"))


def _one_basic_set(image: isl.Set, before: Any) -> isl.BasicSet:
    """``image`` as the basic set loopy wants a domain to be."""
    pieces = image.coalesce().get_basic_sets()
    if len(pieces) != 1:
        raise _Inexpressible(
            f"the image of the domain {before} is {image}, which is not one "
            "basic set, and loopy wants each domain to be one"
        )
    return pieces[0]


def _image(domain: Any, mapping: isl.Map) -> isl.BasicSet:
    """The domain that defines the mapped loops, moved along ``mapping``."""
    return _one_basic_set(_image_set(domain, mapping), domain)


def _image_set(domain: Any, mapping: isl.Map) -> isl.Set:
    """:func:`_image`, as the set isl computes, one basic set or not."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    names = list(domain.get_var_names(isl.dim_type.set))
    rest = [name for name in names if name not in inputs]
    positions = [names.index(name) for name in (*inputs, *rest)]
    image = (
        _as_set(domain)
        .apply(_picking(len(names), positions))
        .apply(_alongside(mapping, len(rest)))
    )
    for k, name in enumerate((*outputs, *rest)):
        image = image.set_dim_name(isl.dim_type.set, k, name)
    return image


def _image_of_params(domain: Any, mapping: isl.Map) -> isl.BasicSet:
    """A domain nested in the mapped loops, with the new loops as parameters."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    own = list(domain.get_var_names(isl.dim_type.set))
    moved = _as_set(domain)
    for name in inputs:
        if name not in moved.get_var_names(isl.dim_type.param):
            moved = moved.add_dims(isl.dim_type.param, 1)
            moved = moved.set_dim_name(
                isl.dim_type.param, moved.dim(isl.dim_type.param) - 1, name
            )
    for k, name in enumerate(inputs):
        position = moved.get_var_names(isl.dim_type.param).index(name)
        moved = moved.move_dims(isl.dim_type.set, k, isl.dim_type.param, position, 1)
    image = moved.apply(_alongside(mapping, len(own)))
    for name in outputs:
        last = image.dim(isl.dim_type.param)
        image = image.move_dims(isl.dim_type.param, last, isl.dim_type.set, 0, 1)
        image = image.set_dim_name(isl.dim_type.param, last, name)
    for k, name in enumerate(own):
        image = image.set_dim_name(isl.dim_type.set, k, name)
    return _one_basic_set(image, domain)


def _inverse(mapping: isl.Map, domain: Any) -> isl.PwMultiAff:
    """The old loops as functions of the new ones, on the loops that exist."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    names = list(domain.get_var_names(isl.dim_type.set))
    reached = _as_set(domain).apply(
        _picking(len(names), [names.index(name) for name in inputs])
    )
    return isl.PwMultiAff.from_map(mapping.intersect_domain(reached).reverse())


def _as_set(domain: Any) -> isl.Set:
    """A loopy domain, which is a basic set, as a set."""
    if isinstance(domain, isl.BasicSet):
        return isl.Set.from_basic_set(domain)
    return domain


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


def _prepare_opencl_local(kernel: Any) -> Any:
    """Normalize local-tagged domains and replicate private-only instructions."""
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.kernel.data import GroupInameTag, LocalInameTag
    from loopy.symbolic import get_dependencies

    from loopty.verify.isl_bridge import (
        as_isl,
        as_isl_set,
        constraint_to_cond_expr,
        find_dim_by_name,
        static_max_of_pw_aff,
        static_min_of_pw_aff,
    )

    entry = kernel.default_entrypoint
    local_axes: dict[str, int] = {}
    hw_inames: set[str] = set()
    for iname in entry.all_inames():
        ltags = entry.iname_tags_of_type(iname, LocalInameTag)
        if ltags:
            local_axes[iname] = next(iter(ltags)).axis
            hw_inames.add(iname)
        elif entry.iname_tags_of_type(iname, GroupInameTag):
            hw_inames.add(iname)
    if not local_axes:
        return kernel

    def _const_local_bounds(iname: str) -> tuple[int, int] | None:
        try:
            bnds = entry.get_iname_bounds(iname)
            lo_aff = static_min_of_pw_aff(
                bnds.lower_bound_pw_aff, constants_only=True
            )
            lo_val = lo_aff.get_constant_val()
            if not lo_val.is_int():
                return None
            lo = int(lo_val.to_python())
            try:
                width = entry.get_constant_iname_length(iname)
            except StaticValueFindingError:
                hi_aff = static_max_of_pw_aff(bnds.size, constants_only=True)
                hi_val = hi_aff.get_constant_val()
                if not hi_val.is_int():
                    return None
                width = int(hi_val.to_python())
            if isinstance(width, int) and width >= 1:
                return lo, width
        except Exception:
            return None
        return None

    # Pass 1: detach local-tagged inames nested under sequential loops when
    has_local_temps = any(
        tv.address_space == lp.AddressSpace.LOCAL
        for tv in entry.temporary_variables.values()
    )
    axis_members: dict[int, list[str]] = {}
    for iname, ax in local_axes.items():
        axis_members.setdefault(ax, []).append(iname)
    multi_local = {
        iname
        for members in axis_members.values()
        if len(members) > 1
        for iname in members
    }
    if multi_local or (has_local_temps and local_axes):
        parents = entry.parents_per_domain()
        assumptions = as_isl_set(entry.assumptions)
        domains = [as_isl(d) for d in entry.domains]
        insns = list(entry.instructions)
        changed = False
        new_root_domains: list[Any] = []
        extra_preds: dict[str, list[Any]] = {}

        def _has_seq_ancestor(dom_idx: int) -> bool:
            cur = parents[dom_idx]
            while cur is not None:
                anc_inames = set(domains[cur].get_var_names(isl.dim_type.set))
                if any(n not in hw_inames for n in anc_inames):
                    return True
                cur = parents[cur]
            return False

        def _has_seq_descendant(dom_idx: int) -> bool:
            if any(
                n not in hw_inames
                for n in domains[dom_idx].get_var_names(isl.dim_type.set)
            ):
                return True
            for d_j in range(len(domains)):
                cur = parents[d_j]
                while cur is not None:
                    if cur == dom_idx:
                        d_inames = set(domains[d_j].get_var_names(isl.dim_type.set))
                        if any(n not in hw_inames for n in d_inames):
                            return True
                        break
                    cur = parents[cur]
            return False

        updated_domains: list[Any] = []
        for dom_i, dom in enumerate(domains):
            set_names = list(dom.get_var_names(isl.dim_type.set))
            candidates = [n for n in set_names if n in local_axes]
            seq_anc = _has_seq_ancestor(dom_i)
            seq_desc = has_local_temps and _has_seq_descendant(dom_i)
            detach = [
                n
                for n in candidates
                if (n in multi_local and seq_anc) or seq_desc
            ]
            if not detach:
                updated_domains.append(dom)
                continue
            remaining = dom
            detached_here: list[str] = []
            for loc in detach:
                bnds = _const_local_bounds(loc)
                if bnds is None:
                    continue
                lo, width = bnds
                hi = lo + width - 1
                try:
                    full_ctx = as_isl_set(
                        entry.get_inames_domain(frozenset({loc}))
                    )
                    full_ctx, assumed = isl.align_two(full_ctx, assumptions)
                    full_ctx = full_ctx.intersect_params(assumed).coalesce()
                    loc_pos = full_ctx.find_dim_by_name(isl.dim_type.set, loc)
                    if loc_pos < 0:
                        continue
                    box_set = isl.BasicSet(
                        f"{{ [{loc}] : {lo} <= {loc} <= {hi} }}"
                    )
                    without_loc = full_ctx.project_out(
                        isl.dim_type.set, loc_pos, 1
                    )
                    box_full = (
                        without_loc.insert_dims(isl.dim_type.set, loc_pos, 1)
                        .set_dim_name(isl.dim_type.set, loc_pos, loc)
                        .lower_bound_val(isl.dim_type.set, loc_pos, lo)
                        .upper_bound_val(isl.dim_type.set, loc_pos, hi)
                    )
                    extra = full_ctx.gist(box_full).coalesce()
                    if (
                        not (loc in multi_local and seq_anc)
                        and extra.plain_is_universe()
                    ):
                        continue
                    conds: list[Any] = []
                    if not extra.plain_is_universe():
                        bsets = extra.get_basic_sets()
                        if len(bsets) != 1:
                            continue
                        (ebset,) = bsets
                        if ebset.dim(isl.dim_type.div) > 0:
                            continue
                        ok_conds = True
                        for c in ebset.get_constraints():
                            if not c.involves_dims(
                                isl.dim_type.set, loc_pos, 1
                            ):
                                continue
                            cond_expr = constraint_to_cond_expr(c)
                            conds.append(cond_expr)
                        if not ok_conds:
                            continue
                    # Ensure every instruction in `loc` has all predicate vars
                    # in scope.
                    arg_names = set(entry.arg_dict)
                    preds_ok = True
                    for insn in insns:
                        if loc not in insn.within_inames:
                            continue
                        avail = set(insn.within_inames) | arg_names
                        for cond_expr in conds:
                            if not (get_dependencies(cond_expr) <= avail):
                                preds_ok = False
                                break
                        if not preds_ok:
                            break
                    if not preds_ok:
                        continue
                    rem_pos = remaining.find_dim_by_name(isl.dim_type.set, loc)
                    if rem_pos < 0:
                        continue
                    remaining = remaining.project_out(
                        isl.dim_type.set, rem_pos, 1
                    )
                    new_root_domains.append(box_set)
                    if conds:
                        extra_preds.setdefault(loc, []).extend(conds)
                    detached_here.append(loc)
                    changed = True
                except Exception:
                    continue
            if not detached_here:
                updated_domains.append(dom)
            elif remaining.dim(isl.dim_type.set) > 0:
                updated_domains.append(remaining)
        if changed:
            if extra_preds:
                new_insns = []
                for insn in insns:
                    add_c = [
                        c
                        for loc, conds in extra_preds.items()
                        if loc in insn.within_inames
                        for c in conds
                    ]
                    if add_c:
                        insn = insn.copy(
                            predicates=insn.predicates | frozenset(add_c)
                        )
                    new_insns.append(insn)
                insns = new_insns
            entry = with_domains(
                entry,
                [*new_root_domains, *updated_domains],
                instructions=insns,
            )
            kernel = kernel.with_kernel(entry)

    # Pass 1.5: widen sequential loop domains whose bounds depend on a local
    has_local_temps = any(
        tv.address_space == lp.AddressSpace.LOCAL
        for tv in entry.temporary_variables.values()
    )
    if has_local_temps and local_axes:
        wg_bounds: dict[str, tuple[int, int]] = {}
        for lname in local_axes:
            bnds = _const_local_bounds(lname)
            if bnds is not None:
                wg_bounds[lname] = bnds
        # Also include constant-extent inner sequential loops (e.g. a register
        red_inames_pre: set[str] = set()
        for insn in entry.instructions:
            red_inames_pre |= set(insn.reduction_inames())
        reordered_inner: set[str] = set()
        for prio in entry.loop_priority:
            for idx_p, name_p in enumerate(prio):
                if name_p not in hw_inames and name_p not in red_inames_pre:
                    reordered_inner.update(prio[idx_p + 1 :])
        for sname in reordered_inner:
            if (
                sname not in wg_bounds
                and sname not in hw_inames
                and sname not in red_inames_pre
            ):
                bnds = _const_local_bounds(sname)
                if bnds is not None:
                    wg_bounds[sname] = bnds
        if wg_bounds:
            assumptions = as_isl_set(entry.assumptions)
            domains = [as_isl(d) for d in entry.domains]
            insns = list(entry.instructions)
            red_inames: set[str] = set()
            for insn in insns:
                red_inames |= set(insn.reduction_inames())
            arg_names = set(entry.arg_dict)
            seq_changed = False
            widened_domains: list[Any] = []
            seq_extra_preds: dict[str, list[Any]] = {}
            for dom in domains:
                set_names = list(dom.get_var_names(isl.dim_type.set))
                param_names = list(dom.get_var_names(isl.dim_type.param))
                seq_inames = [
                    n
                    for n in set_names
                    if n not in hw_inames and n not in red_inames
                ]
                dep_param_locs = [
                    p
                    for p in param_names
                    if p in wg_bounds
                    and dom.involves_dims(
                        isl.dim_type.param,
                        find_dim_by_name(dom, isl.dim_type.param, p),
                        1,
                    )
                ]
                if not seq_inames or not dep_param_locs:
                    widened_domains.append(dom)
                    continue
                try:
                    # Move dependent local params to set dims, intersect with
                    full = as_isl_set(dom)
                    for loc in dep_param_locs:
                        p_pos = full.find_dim_by_name(isl.dim_type.param, loc)
                        if p_pos >= 0:
                            end = full.dim(isl.dim_type.set)
                            full = full.move_dims(
                                isl.dim_type.set, end, isl.dim_type.param, p_pos, 1
                            )
                        l_pos = full.find_dim_by_name(isl.dim_type.set, loc)
                        lo, width = wg_bounds[loc]
                        full = (
                            full.lower_bound_val(isl.dim_type.set, l_pos, lo)
                            .upper_bound_val(isl.dim_type.set, l_pos, lo + width - 1)
                        )
                    full = full.coalesce()
                    proj = full
                    for loc in dep_param_locs:
                        l_pos = proj.find_dim_by_name(isl.dim_type.set, loc)
                        if l_pos >= 0:
                            proj = proj.project_out(isl.dim_type.set, l_pos, 1)
                    proj = proj.coalesce()
                    widened_bset = proj.simple_hull()
                    if widened_bset.dim(isl.dim_type.div) > 0:
                        widened_domains.append(dom)
                        continue
                    # Re-lift widened_bset with the work-group box on dep_param_locs
                    # to extract the exact per-row residual predicates.
                    w_full = isl.Set.from_basic_set(widened_bset)
                    for loc in dep_param_locs:
                        lo, width = wg_bounds[loc]
                        end = w_full.dim(isl.dim_type.set)
                        w_full = (
                            w_full.add_dims(isl.dim_type.set, 1)
                            .set_dim_name(isl.dim_type.set, end, loc)
                            .lower_bound_val(isl.dim_type.set, end, lo)
                            .upper_bound_val(isl.dim_type.set, end, lo + width - 1)
                        )
                    extra = full.gist(
                        w_full.align_params(full.get_space())
                    ).coalesce()
                    conds: list[Any] = []
                    if not extra.plain_is_universe():
                        bsets = extra.get_basic_sets()
                        if len(bsets) != 1 or bsets[0].dim(isl.dim_type.div) > 0:
                            widened_domains.append(dom)
                            continue
                        (ebset,) = bsets
                        loc_positions = [
                            find_dim_by_name(ebset, isl.dim_type.set, loc)
                            for loc in dep_param_locs
                        ]
                        for c in ebset.get_constraints():
                            if any(
                                pos >= 0
                                and c.involves_dims(isl.dim_type.set, pos, 1)
                                for pos in loc_positions
                            ):
                                conds.append(constraint_to_cond_expr(c))
                    # Verify every instruction running inside seq_inames that
                    # depends on dep_param_locs has all predicate vars in scope.
                    preds_ok = True
                    for insn in insns:
                        if not (set(seq_inames) & set(insn.within_inames)):
                            continue
                        if not (set(dep_param_locs) & set(insn.within_inames)):
                            continue
                        avail = set(insn.within_inames) | arg_names
                        if not all(get_dependencies(c) <= avail for c in conds):
                            preds_ok = False
                            break
                    if not preds_ok:
                        widened_domains.append(dom)
                        continue
                    # Drop any unused parameters that are not in dom's original params
                    # except keep all non-loc original params.
                    widened_domains.append(widened_bset)
                    if conds:
                        for s_iname in seq_inames:
                            seq_extra_preds.setdefault(s_iname, []).extend(conds)
                    seq_changed = True
                except Exception:
                    widened_domains.append(dom)
            if seq_changed:
                if seq_extra_preds:
                    new_insns = []
                    for insn in insns:
                        add_c = [
                            c
                            for s_iname, conds in seq_extra_preds.items()
                            if s_iname in insn.within_inames
                            for c in conds
                            if get_dependencies(c)
                            <= (set(insn.within_inames) | arg_names)
                        ]
                        if add_c:
                            insn = insn.copy(
                                predicates=insn.predicates | frozenset(add_c)
                            )
                        new_insns.append(insn)
                    insns = new_insns
                entry = with_domains(
                    entry, widened_domains, instructions=insns
                )
                kernel = kernel.with_kernel(entry)

    # Pass 2: replicate private-only instructions onto missing local axes.
    wg_size: dict[int, int] = {}
    can_replicate = True
    for iname, ax in local_axes.items():
        bnds = _const_local_bounds(iname)
        if bnds is None or bnds[0] != 0:
            can_replicate = False
            break
        wg_size[ax] = max(wg_size.get(ax, 0), bnds[1])

    private_temps = {
        name
        for name, tv in entry.temporary_variables.items()
        if tv.address_space == lp.AddressSpace.PRIVATE
    }

    def _priv_only(insn: Any) -> bool:
        assignees = insn.assignee_var_names()
        if not assignees:
            return False
        return all(v in private_temps for v in assignees)

    def _replicated_global_commit(insn: Any) -> bool:
        if not has_local_temps or not (insn.read_dependency_names() & private_temps):
            return False
        assignees = insn.assignee_var_names()
        if not assignees:
            return False
        return all(
            (v in entry.arg_dict and isinstance(entry.arg_dict[v], lp.ArrayArg))
            or (
                v in entry.temporary_variables
                and entry.temporary_variables[v].address_space
                == lp.AddressSpace.GLOBAL
            )
            for v in assignees
        )

    need_rep: list[tuple[int, set[int], bool]] = []
    if can_replicate and wg_size:
        for idx_i, insn in enumerate(entry.instructions):
            used = {
                local_axes[n]
                for n in (set(insn.within_inames) | set(insn.reduction_inames()))
                if n in local_axes
            }
            missing_ax = set(wg_size) - used
            if not missing_ax:
                continue
            if _priv_only(insn):
                need_rep.append((idx_i, missing_ax, False))
            elif _replicated_global_commit(insn):
                need_rep.append((idx_i, missing_ax, True))
            else:
                need_rep = []
                break
    if need_rep:
        vng = entry.get_var_name_generator()
        rep_inames: dict[int, str] = {}
        rep_domains: list[Any] = []
        for ax in sorted({ax for _, axes, _ in need_rep for ax in axes}):
            rname = vng(f"_rep_l{ax}")
            rep_inames[ax] = rname
            rep_domains.append(
                isl.BasicSet(f"{{ [{rname}] : 0 <= {rname} < {wg_size[ax]} }}")
            )
        rep_map = {
            idx_i: (axes, lane0_only) for idx_i, axes, lane0_only in need_rep
        }
        new_insns = []
        extra_silenced: set[str] = set()
        for idx_i, insn in enumerate(entry.instructions):
            entry_rep = rep_map.get(idx_i)
            if entry_rep is not None:
                missing_ax, lane0_only = entry_rep
                extra_inames = frozenset(rep_inames[ax] for ax in missing_ax)
                if lane0_only:
                    lane0_preds = frozenset(
                        prim.Comparison(prim.Variable(rep_inames[ax]), "==", 0)
                        for ax in sorted(missing_ax)
                    )
                    insn = insn.copy(
                        within_inames=insn.within_inames | extra_inames,
                        predicates=insn.predicates | lane0_preds,
                    )
                    extra_silenced.add(f"write_race({insn.id})")
                else:
                    insn = insn.copy(within_inames=insn.within_inames | extra_inames)
            new_insns.append(insn)
        entry = with_domains(
            entry,
            [*domains_of(entry), *rep_domains],
            instructions=new_insns,
            silenced_warnings=entry.silenced_warnings | frozenset(extra_silenced),
        )
        kernel = kernel.with_kernel(entry)
        kernel = lp.tag_inames(
            kernel, {rname: f"l.{ax}" for ax, rname in rep_inames.items()}
        )

    # Detach any independent sibling domains whose shared ancestor would
    # otherwise branch Loopy's domain tree after split/tag/local-prep.
    from loopty.backends.lower import _detach_branching_domains

    entry = kernel.default_entrypoint
    raw_doms = [as_isl_set(d) for d in entry.domains]
    detached = _detach_branching_domains(raw_doms, entry.instructions)
    if detached is not raw_doms:
        bdoms = [
            d.get_basic_sets()[0] if d.n_basic_set() == 1 else d.simple_hull()
            for d in detached
        ]
        kernel = kernel.with_kernel(with_domains(entry, bdoms))

    return shrink_private_axes(kernel)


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
