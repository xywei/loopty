"""Loopy kernel rewriting, domain planning, OpenCL local prep, and lattice steps.

Extracted from :mod:`loopty.schedule` for modularity; every symbol remains
re-exported from :mod:`loopty.schedule` for full backward compatibility.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as prim

from loopty._schedule.helpers import _dim_names, _loopy_dtype, _widens
from loopty._schedule.private_axes import shrink_private_axes
from loopty.named import as_isl, domains_of, to_named, with_domains


def _unconverted_in_subscripts(kernel: Any, rules: Mapping[str, Any]) -> Any:
    """``kernel``, each rule of ``rules`` read in a subscript without its cast.

    ``rules`` maps the name of a substitution rule whose body is a widening
    (loopy's ``TypeCast`` to a wider integer) to the name of a rule with the
    same arguments and the body inside the cast. An invocation of the first
    inside a subscript becomes one of the second; a read used as a value
    keeps the conversion. The walk is loopy's uncached mapper: its cached
    one keys a result by the expression alone, so a read used as a value
    after the same read in a subscript, ``x[q[i]] + q[i] * q[i]``, was given
    the subscript's rule, and ``q[i] * q[i]`` of a 32-bit ``t[i]`` stored in
    64 bits was computed in 32.
    """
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
                and isinstance(function, prim.Variable)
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
    """``kernel`` with ``array`` computed where it is read, or why not.

    The instructions ``removed`` go first: they zero the array where the
    program made it, and loopy's ``assignment_to_subst`` takes an array
    whose every read has one writer before it. That writer, the instruction
    ``producer``, becomes a substitution rule, and loopy drops it, the
    temporary and the loops it leaves empty once no read is left; the loops
    the zeros leave empty go too, which loopy would otherwise warn of.

    A store converts the value to the array's element type: ``u[j] * 0.1``
    of a ``Real`` ``u`` is a double, which a ``float32`` cell rounds, and a
    ``Real`` stored in a ``Nat`` cell is truncated. The rule would hand
    every read the value unconverted. So where the dtype the value is
    computed in (``computed``, from :func:`_computed_in`, or loopy's own
    reading of the instruction where that is not known) is not the array's,
    the producer's value is cast to the array's dtype first (loopy's
    ``TypeCast``), which C converts exactly as it converts a store. A read
    in a subscript gets it too, and loopy generates the subscript with the
    cast, since its isl reader declines one (:mod:`loopty.isl_reading`):
    ``x[(int16_t) (t[i])]`` of a 32-bit value stored in sixteen bits. But a
    widening, an integer stored in a wider integer, keeps the value it
    converts, and is the last thing done to it, so a read in a subscript
    reads the value inside it (#145): ``x[t[i]]`` of a ``Fin[n]`` entry
    stored in a ``Nat`` array, and ``x[n - 1 - i]`` of an index computed in
    32 bits, which loopy reads as affine. A conversion inside the value
    (``(t[j] + 1) % n`` of a ``Fin[n]`` entry is computed in 64 bits, with
    ``t[j]`` cast) widens the arithmetic, not the value, and is kept
    everywhere. Returns the kernel, or ``None`` and the reason in words.
    """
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
    """The shift of each loop :meth:`Schedule.fuse` fuses, as it was given.

    A number shifts the one loop of a fusion of one loop, and ``0`` every
    loop of any fusion; otherwise there is one number per loop, outermost
    first.
    """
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
    """Factor a total two-coordinate map along an actual loopy domain nest.

    The new row must depend on the old row alone. At a fixed old row, the
    new fiber coordinate can depend on both; the old row is a parameter of
    that map. Separate bijectivity makes each inverse available to loopy.
    Coverage of the backend row domain keeps its length lookup even when
    the fiber is empty.
    """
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
    """The loopy kernel reindexed along ``mapping``, or why it cannot be.

    ``lp.map_domain`` would be the obvious call, and it is what the skew used
    to make. It solves the map for each old iname and accepts only an equation
    with a unit coefficient, so it refuses every map that is not unimodular,
    the diamond among them ("No suitable equation for 't' found"), and some
    that are, depending on the order in which isl eliminates. The same rewrite
    is done here from what isl says about the map directly:

    * the domain that defines the mapped loops becomes its image under the
      map (the identity on its other loops), which isl states exactly, with an
      existentially quantified constraint where the image has holes;
    * a domain nested in it, which names mapped loops as parameters (the fiber
      of a ragged loop, the domain of a reduction), becomes its image too, with
      the new loops as its parameters;
    * each old loop variable is replaced, in every instruction, by the
      quasi-affine expression of the new ones that isl gives for the inverse on
      that domain, such as ``floor((a + b)/2)``, which is exact on the image.

    ``pieces``, when given, maps each instruction in the mapped loops to a
    map of its own, all of them over the loops ``mapping`` names on both
    sides. Maps that are all one map are that map. Otherwise loopy still
    gives the new loops one domain, since the statements share them, and the
    rewrite gives each instruction back its own part of it (see
    :func:`_shared_image`): the domain is the union of the images, or the
    polyhedral hull of the union when that is not one basic set, and in each
    instruction the old loops are replaced by its own inverse, and it is
    predicated on its own image, such as ``(1 + a + b) mod 2 = 0`` for a
    statement moved half a step along the diamond. A domain nested in the
    loops moves along the map of the instructions that run in it, and has to
    have one, and so does the instruction that computes a ragged row's length
    for the fiber of those instructions (see :func:`_with_bound_maps`).

    A total two-coordinate map over a row and a nested fiber may factor
    into one bijection on the row and one on each fiber, parameterized by
    its row. Both steps then rewrite actual loopy domains, including the
    instruction that reads the fiber length (see :func:`_nested_domain_maps`).

    Maps per statement that take different loops to the same new ones fuse
    those loops (see :meth:`Schedule.fuse`), and each statement's loops are
    then a domain of their own: two loops in sequence. The new loops get one
    domain all the same, the union of every statement's image as above, in
    place of the domains the maps take, and a domain nested in one of those
    moves along the map of the statements in it (see :func:`_fused_plan`).

    The map is the same object the checker reasons about, so the two cannot
    drift apart. What cannot be written this way comes back as the reason, and
    the kernel unchanged: loops that no one domain defines, an image that is
    not one basic set, an inverse that is piecewise, an instruction in some of
    the mapped loops and not the others, and, with maps per statement, a
    nested domain whose instructions move by different maps, a row's length
    that bounds fibers whose statements do, or an instruction in the loops
    that is no statement's and bounds none of their loops; and, for maps
    that fuse, loops that share a domain with a loop no map takes, and that
    are not its outer ones (see :func:`_cut_for`).
    """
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
    # mentions, and the old priority names loops that no longer exist. The
    # caller sets the priority to the nest it has just checked.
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
#: instructions in their new loops, each instruction's substitution of its old
#: loops (``None`` for every instruction), and the predicate of each that runs
#: at fewer points than the loops it shares.
_Plan = tuple[list[Any], list[Any], dict[Any, dict[str, Any]], dict[str, Any]]


def _shared_plan(
    entry: Any,
    mapping: isl.Map,
    pieces: Mapping[str, isl.Map] | None,
    sizes: Sequence[str] = (),
) -> _Plan:
    """The rewrite along one map, or maps per statement over the same loops.

    One domain defines every loop the map takes, and the new loops replace
    them there; see :func:`_affine_kernel`. Raises :class:`_Inexpressible`
    with what cannot be written.
    """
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
    """The rewrite along maps per statement that fuse loops of two domains.

    The maps take different loops to the same new ones, and the statements
    of each take loops that one domain defines and no other loop: two loops
    the lowering wrote one after the other, ``{ [j] }`` and ``{ [i] }``, or
    the outer loops of a domain, which is cut after them first
    (:func:`_cut_for`).
    Each such domain goes, and the new loops get one domain in place of the
    first of them, the union of every statement's image under its own map,
    or its polyhedral hull, with each statement predicated on its own image
    and given its own inverse, as for maps per statement over one domain
    (see :func:`_shared_image`). A domain nested in the loops a map takes
    moves along that map; the list is then nested again, since a domain
    nested in the second loop now hangs from the first
    (:func:`loopty.lower._nest_domains`). Raises :class:`_Inexpressible`
    with what cannot be written.
    """
    from loopty.lower import _nest_domains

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
    """``domains``, with each one whose outer loops a map takes cut after them.

    A fusion of the outer loop of a nest, ``{ [i, j] }``, with a loop of one
    level, ``{ [w] }``, takes ``i`` and not ``j``, and the two share one
    domain because no statement of the kernel left the nest between them.
    The domain is cut as the lowering cuts it when one does
    (:func:`loopty.lower._statement_domains`): ``{ [i] }`` over the loops the
    map takes, and ``[i] -> { [j] }``, nested in it, with every constraint of
    the domain. The loops a map takes are the outer ones of its statements'
    nest, and are found in the domain by name: a domain's order of loops is
    not the nest's (loopy main keeps a domain's loops in namedisl's order, so
    a tile of ``r`` and ``c`` gives ``[r_inner, r_outer, c_outer, c_inner]``,
    and loopy 2025.2 puts the two loops of a split after the others,
    ``[j, i_outer, i_inner]``), so they are put first (:func:`_leading`)
    before the cut. A domain that does not have every loop a map takes is
    left as it is, and refused by :func:`_fused_plan`.
    """
    from loopty.lower import _outer_part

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
    """``domain`` with the loops ``first`` as its first dimensions, in that order.

    The other loops follow in the order the domain has them. Only the order
    of the dimensions changes, not the points, and a basic set stays one.
    """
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
    """The predicates ``own`` and ``others``, with ``own`` evaluated first.

    loopy joins an instruction's predicates with ``&&`` in no particular
    order, and a condition of an ``if`` among them may read an array. At a point of
    the shared loops that is another statement's, this instruction's inverse
    names a loop value it does not have, so each other predicate that could
    fault there, by reading an array, calling a function or dividing by
    something that is not a number, becomes ``own and it``, which C
    evaluates left to right; one that only compares loop variables and sizes
    is safe anywhere and stays as it is. ``own`` stays a predicate of its
    own: loopy's bounds check reads the instruction's domain off the
    predicates it can turn into sets, and skips one it cannot, such as a
    conjunction with a guard that reads an array.
    """
    from loopty.lower import walk

    def could_fault(node: Any) -> bool:
        if isinstance(node, prim.Subscript | prim.Call):
            return True
        return isinstance(
            node, prim.FloorDiv | prim.Quotient | prim.Remainder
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
    from loopy.symbolic import pw_aff_to_expr

    inverse = _inverse(mapping, domain)
    out = {}
    for k, name in enumerate(_dim_names(mapping, isl.dim_type.in_)):
        piece = inverse.get_pw_aff(k).coalesce()
        if piece.n_piece() != 1:
            raise _Inexpressible(
                f"the inverse of the map is piecewise in {name} ({piece}), "
                "and a loop variable is replaced by one expression"
            )
        out[name] = pw_aff_to_expr(to_named(piece))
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
            # excluded by that candidate gives an actual displacement that
            # every common stride must divide. Each retry strictly reduces it.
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
    """One domain for loops whose statements move by maps of their own.

    loopy gives a loop one domain, and a statement one set of loops, so two
    statements that interleave in the new loops have to share them, and the
    loops have to run over every point either statement has. The domain is
    the union of the images when isl coalesces it into one basic set, which
    keeps a lattice both images lie on (the diamond's parity, say) for
    :func:`_stepped` to step over. Otherwise the polyhedral hull is
    intersected with each stride shared by every image at a fixed prefix.
    Each instruction whose image is less than that domain gets it back as
    a predicate, the gist of its image
    in the domain as loopy writes a condition, as the lowering cuts back a
    statement an ``if`` narrows; a gist loopy cannot write is refused rather
    than dropped, since the instruction would then run at points it does not
    have.

    The hull of two loops that run to two sizes, ``{ [j] : 0 <= j < n }``
    and ``{ [j] : 0 <= j < m }`` fused, has no upper bound where a size may
    be negative, and loopy can write no loop over it. ``sizes``, the
    program's sizes, are never negative (the contract refuses an argument
    that would make one so, :func:`loopty.contract.sizes_not_negative`), and
    the hull is taken where they are not: ``j < n + m``, the statements
    predicated on their own images within it. A hull that is unbounded all
    the same is refused, with the union.

    Returns the domain and the predicate of each instruction that needs one.
    """
    from loopy.symbolic import set_to_cond_expr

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
            predicates[key] = set_to_cond_expr(to_named(extra))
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
    """``pieces``, with a map for every other instruction in the mapped loops.

    Such an instruction is no statement's: it computes the length of a
    ragged row, which bounds the fiber of the statements inside it, in the
    row's loop, once per row. It moves along the map of the statements whose
    loops it bounds, which is where the checker counts its read, as part of
    each statement over the loops up to the row, and it has to have one. An
    instruction that bounds nothing is refused, and so is one whose
    statements move by different maps.
    """
    out = dict(pieces)
    for insn in entry.instructions:
        if insn.id in out or not mapped & insn.within_inames:
            continue
        # a statement's sum held once in a private temporary, ``m_step_sum0``
        # (loopty.lower), is computed at the statement's instance and moves
        # with it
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
    """The map a domain nested in the mapped loops moves along.

    The one map of the instructions that run in it, as loops or as the loops
    of a reduction; a domain that holds instructions moving by different maps
    would have to be two domains, one per map, which is refused.
    """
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
    """The map that keeps the dimensions at ``positions`` of a ``count``-tuple.

    Placeholder names, so that a loop variable spelled like an isl keyword
    never reaches the parser; isl matches the tuple by its length.
    """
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
    """A domain nested in the mapped loops, with the new loops as parameters.

    The mapped loops are moved from its parameters to the front of its own
    dimensions (a mapped loop it does not name is added, unconstrained), the
    map is applied to them, and the loops that replace them are moved back to
    the parameters, which is where loopy reads the nesting from.
    """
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
    """The old loops as functions of the new ones, on the loops that exist.

    Restricted to the domain first, because a map need only be one for one
    on the instances: ``(i, j) -> 10 i + j`` merges points, and is invertible
    wherever ``j`` stays below 10.
    """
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


# {{{ loops over a lattice


def _ranked(names: Sequence[str], order: Sequence[str]) -> list[str]:
    """``names`` outermost first: in ``order``, then the rest as they come."""
    rank = {name: k for k, name in enumerate(order)}
    return sorted(
        names, key=lambda name: (rank.get(name, len(order)), names.index(name))
    )


def _stride_of(domain: Any, name: str, inner: Sequence[str]) -> tuple[int, Any]:
    """The stride of ``name`` in ``domain`` given its outer loops, and its offset.

    The loops inside it are projected out first, so that the offset is an
    affine function of the parameters and the loops outside it only; isl's
    ``get_stride_info`` would otherwise express it in any of the others.
    """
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
    """``kernel`` with each loop over a lattice written as a count of steps.

    The image of a map that is not unimodular has holes: the diamond's is the
    points where ``a + b`` is even, which isl states as an existentially
    quantified constraint. loopy loops over such a domain's bounding box and
    tests the constraint with an ``if`` in the innermost loop, so that half
    the iterations of that loop do nothing (note 13 of
    ``docs/loopy-notes.md``). Here every loop is asked, outermost first,
    whether isl finds a stride for it given the loops outside it: ``b`` steps
    by 2 from ``-a``. Such a loop is replaced by a counter, ``b = 2*b_step -
    a``, in the domain (whose preimage has no holes left) and in every
    instruction, and the new loop runs over the counter. For fixed values of
    the loops outside it, the counter and the loop it replaces increase
    together and meet the same points, so the kernel runs the same instances
    in the same order: the change of variables is the one the order the
    checker approved already fixes, and isl confirms, for each loop, that the
    new domain maps back onto the old one exactly.

    Done last, on the kernel code is generated from, and not in the kernel
    later steps transform: a tile of ``b`` splits the loop the checker knows,
    not the counter. A loop is left as loopy has it when it carries a tag
    (a hardware axis is not a loop loopy steps through), is the loop of a
    reduction, is named by another domain as a parameter (a fiber nested in
    it), or has a stride whose offset involves a loop that does not run
    around every instruction in it.

    Returns the kernel, and for each loop replaced the expression it became,
    as text: ``{"b": "2*b_step - a"}``.
    """
    if kernel is None:
        return None, {}
    from loopy.match import parse_stack_match
    from loopy.symbolic import (
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
        aff_to_expr,
        get_dependencies,
    )
    from pymbolic.mapper.substitutor import make_subst_func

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
            value = aff_to_expr(to_named(offset))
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
    from loopy.isl_helpers import static_max_of_pw_aff
    from loopy.kernel.data import UnrolledIlpTag, UnrollTag, VectorizeTag
    from loopy.match import parse_stack_match
    from loopy.symbolic import (
        IdentityMapper,
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
    )
    from pymbolic.mapper.substitutor import make_subst_func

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
    """Normalize local-tagged domains and replicate private-only instructions.

    On OpenCL kernels with ``LocalInameTag`` axes:
    1. Detach any local-tagged inner iname whose domain sits under a sequential
       ancestor into its own root bounding-box domain ``0 <= loc < width``,
       moving any remaining data- or outer-loop-dependent constraints (such as
       causal/window masks) onto predicates of instructions running in ``loc``.
       This prevents ``CannotBranchDomainTree`` when multiple sibling stages
       inside a sequential loop share a local axis.
    2. When every non-private instruction already covers every local axis and
       each local axis has a positive constant extent, replicate any
       private-temporary-only instruction missing a local axis onto a fresh
       root domain for that axis so every work item maintains its own private
       copy without data races.
    """
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff
    from loopy.kernel.data import GroupInameTag, LocalInameTag
    from loopy.symbolic import constraint_to_cond_expr, get_dependencies

    from loopty.named import as_isl, as_isl_set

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
            lo_aff = as_isl(
                static_min_of_pw_aff(bnds.lower_bound_pw_aff, constants_only=True)
            )
            lo_val = lo_aff.get_constant_val()
            if not lo_val.is_int():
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
                    return None
                width = int(hi_val.to_python())
            if isinstance(width, int) and width >= 1:
                return lo, width
        except Exception:
            return None
        return None

    # Pass 1: detach local-tagged inames nested under sequential loops when
    # multiple inames share that local axis, or partial-tile local inames above
    # a sequential loop in a kernel with __local memory so every work-item
    # reaches barriers uniformly.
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
                [*updated_domains, *new_root_domains],
                instructions=insns,
            )
            kernel = kernel.with_kernel(entry)

    # Pass 1.5: widen sequential loop domains whose bounds depend on a local
    # work-item axis (e.g. sliding_window / causal j_outer depending on i_inner)
    # to the work-group union range and move per-row bounds onto instruction
    # predicates so local barriers inside the sequential loop are uniform.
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
        # tile loop `i_inner_inner` of extent R_r) that loop_priority orders
        # inside a sequential outer loop (`j_outer`) whose domain mentions them
        # (such as banded sliding-window / causal masks).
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
                        dom.find_dim_by_name(isl.dim_type.param, p),
                        1,
                    )
                ]
                if not seq_inames or not dep_param_locs:
                    widened_domains.append(dom)
                    continue
                try:
                    # Move dependent local params to set dims, intersect with
                    # work-group box bounds, then project them out. Avoid
                    # intersect_params(assumptions) before simple_hull() so
                    # divisibility assumptions (e.g. n % B == 0) do not inject
                    # existential divs into the widened domain.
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
                            ebset.find_dim_by_name(isl.dim_type.set, loc)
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
    from loopty.lower import _detach_branching_domains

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
    """``domain`` over ``counter`` in place of ``name``, where ``name = value``.

    The preimage of the domain under the change of variables, which isl
    confirms maps back onto the domain exactly. ``None`` when it does not, or
    is not one basic set.
    """
    from loopty.named import aff_from_expr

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
        # variables. Loopy's scheduler explores them even though they exclude
        # no integer points. Compare full sets at every parameter value before
        # giving it the simpler domain.
        simpler = out.remove_divs()
        if out.is_equal(simpler):
            return simpler
    return out


def _stepped_text(
    stride: int, counter: str, offset: Any, order: Sequence[str] = ()
) -> str:
    """``2*b_step - a``: a loop as its counter, the way a reader writes it.

    The loops in the offset come outermost first, in ``order``, and the
    sizes after them: loopy main keeps a domain's loops in an order of
    namedisl's, sorted by name after a split, and the text does not follow
    it.
    """
    from loopy.symbolic import aff_to_expr

    if offset.dim(isl.dim_type.div) or offset.get_denominator_val().to_python() != 1:
        return f"{stride}*{counter} + {aff_to_expr(to_named(offset))}"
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


# }}}
