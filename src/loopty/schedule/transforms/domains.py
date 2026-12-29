"""ISL domain planning, shared-image algebra, and substitution helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.ir.expr import (
    VAR_TYPES,
)
from loopty.schedule.helpers import _dim_names, _loopy_dtype, _widens

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")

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
