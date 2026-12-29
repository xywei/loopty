"""Main rewrite checker validating all 4 soundness conditions on a Rewrite."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var
from lanky.terms import structurally_equal

from loopty.ir.expr import ADD_TYPES, EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.flow import (
    NonAffine,
    expr_text,
    holds_over,
    statement_accesses,
)
from loopty.ir.term import ArrType, Reduction, Stmt, Term
from loopty.schedule.helpers import IllegalCast, _set_over
from loopty.schedule.nest import settled_nest_of
from loopty.schedule.rewrites.check_ops import _CheckOpsMixin
from loopty.schedule.rewrites.helpers import (
    _another_dtype,
    _array_of,
    _both_nan,
    _dims,
    _equal_index,
    _extracted,
    _indices_of,
    _integral,
    _is_index,
    _params,
    _parts,
    _same_field,
    _same_number,
    _same_subscript,
    _same_type,
    _substituted,
    _text,
    _with_loops,
)
from loopty.schedule.rewrites.types import (
    _ANOTHER,
    SAME,
    Added,
    Origin,
    Rewrite,
    _loops_map,
    _refuse,
    _restated,
)

if TYPE_CHECKING:
    from loopty.schedule import Schedule


class _Check(_CheckOpsMixin):
    """One record, checked against the term it takes and the term it makes."""

    def __init__(
        self,
        old: Term,
        new: Term,
        record: Rewrite,
        schedule: Schedule | None,
        recipe: tuple[str, tuple, dict] | None,
    ) -> None:
        self.old = old = _restated(old, record)
        self.new = new
        self.record = record
        self.step = record.step
        self.schedule = schedule
        self.recipe = recipe or (record.step, (), {})
        self.before = {stmt.id: stmt for stmt in old.stmts}
        self.after = {stmt.id: stmt for stmt in new.stmts}
        self.said = dict(record.stmts)
        self.origins = {
            name: said
            for name, said in self.said.items()
            if not isinstance(said, Added)
        }
        self.lanes = dict(record.lanes)
        #: Where each old array went, and each new one came from.
        self.names: dict[str, tuple[str, ...]] = {
            **dict(record.split),
            **dict(record.contracted),
            **dict(record.renamed),
        }
        self.source_of = {
            name: old_name for old_name, made in self.names.items() for name in made
        }
        self.contracted = {
            name for _old, made in record.contracted for name in made
        }
        self.renamed = {
            name for _old, made in record.renamed for name in made
        }
        self.renamed_old = {old for old, _made in record.renamed}
        self.made = {name for name, _why in record.arrays}
        #: Each origin of a new statement, with the map to its instances.
        self.pieces: list[tuple[str, Origin, isl.Map]] = []
        #: The steps of each sum: the statement, its law, the sum, the loops and
        #: binders that say which term, the terms, and the old instances.
        self.added: dict[str, list[tuple[Any, ...]]] = {}
        #: The old statement that a new one is being compared with.
        self.source: Stmt = old.stmts[0]
        #: The reads of contracted arrays: the new statement and the old one, the
        #: old loops and binders in the new ones, the new loops and binders, and
        #: the two reads.
        self.moved: list[
            tuple[str, Stmt, dict[str, Any], tuple[str, ...], Any, Any]
        ] = []
        #: The reads of renamed arrays, checked by exact value flow.
        self.moved_renamed: list[
            tuple[str, Stmt, dict[str, Any], tuple[str, ...], Any, Any]
        ] = []

    def refuse(self, why: str) -> IllegalCast:
        return _refuse(self.step, why)

    def run(self) -> None:
        self.complete()
        self.arrays()
        self.statements()
        self.coverage()
        self.order()
        self.contraction()
        self.renaming()

    # the record names everything

    def complete(self) -> None:
        for name in self.after:
            if name not in self.said:
                raise self.refuse(f"its record does not say where {name} comes from")
        for name in self.said:
            if name not in self.after:
                raise self.refuse(f"its record has {name}, which it did not make")
        for name, origins in self.origins.items():
            if not origins:
                raise self.refuse(f"its record does not say where {name} comes from")
            for origin in origins:
                if origin.stmt not in self.before:
                    raise self.refuse(
                        f"{name} is said to come from {origin.stmt}, which there is not"
                    )
        removed = dict(self.record.removed)
        run = {origin.stmt for origins in self.origins.values() for origin in origins}
        own = {name for name, _typ in self.old.temporaries}
        for name, stmt in self.before.items():
            if name in run:
                if name in removed:
                    raise self.refuse(f"{name} is both removed and kept")
                continue
            if not removed.get(name):
                raise self.refuse(
                    f"{stmt.text or name} no longer runs, and its record does not "
                    "say why it may be removed"
                )
            array = stmt.assignee.array
            if array not in self.record.dropped or array not in own:
                raise self.refuse(
                    f"{stmt.text or name} is removed, and {array} is still there to "
                    "be read"
                )

    def arrays(self) -> None:
        """Every array is accounted for, and has the type it had."""

        def listed(term: Term) -> dict[str, Any]:
            return dict((*term.params, *term.temporaries, *term.tables))

        old, new = listed(self.old), listed(self.new)
        own = {name for name, _typ in self.old.temporaries}
        gone = set(self.record.dropped) | set(self.names)
        for name in old:
            if name not in new and name not in gone:
                raise self.refuse(f"its record does not say what became of {name}")
        for name in self.contracted_old - own:
            raise self.refuse(f"{name} is not the kernel's own, to be contracted")
        new_params = dict(self.new.params)
        new_temps = dict(self.new.temporaries)
        for old_name, made_names in self.record.renamed:
            if old_name not in old:
                raise self.refuse(f"{old_name} is not an array of the old kernel")
            old_typ = old[old_name]
            for made in made_names:
                if made not in new:
                    raise self.refuse(
                        f"renamed array {made} of {old_name} is missing in new kernel"
                    )
                if not _same_field(old_typ.dtype, new[made].dtype):
                    raise self.refuse(
                        f"{made} changed the element type of {old_name}"
                    )
            if old_name not in own:
                if old_name not in made_names or old_name not in new_params:
                    raise self.refuse(
                        f"caller parameter {old_name} must remain in the kernel"
                    )
                if not _same_type(old_typ, new_params[old_name]):
                    raise self.refuse(
                        f"caller parameter {old_name} changed its type"
                    )
                for made in made_names:
                    if made != old_name and made not in new_temps:
                        raise self.refuse(
                            f"renamed copy {made} of parameter {old_name} "
                            "must be a temporary"
                        )
        for name in new:
            if name in self.made or name in self.source_of:
                continue
            if name not in old or name in gone:
                raise self.refuse(f"its record does not say why there is {name}")
            if name in self.record.retyped or name in self.record.widened:
                continue
            if any(name == array for array, _names, _read in self.record.laid):
                self.relaid(name, old[name], new[name])
                continue
            if not _same_type(old[name], new[name]):
                raise self.refuse(f"{name} changed its type, which is not recorded")

    def relaid(self, name: str, old: ArrType, new: ArrType) -> None:
        """Each cell of ``old`` has one of its own in ``new``, of the same type."""
        names, read = next(
            (names, read) for array, names, read in self.record.laid if array == name
        )
        if not _same_field(old.dtype, new.dtype) or _array_of(read) != name:
            raise self.refuse(f"{name} changed its type, which is not recorded")

        def cells(typ: ArrType) -> isl.Set:
            loops = [f"_at{k}" for k in range(typ.ndim)]
            within = " and ".join(
                f"0 <= {loop} < {expr_text(axis, None, None)}"
                for loop, axis in zip(loops, typ.axes, strict=True)
            )
            sizes = ", ".join(self.new.sizes)
            return isl.Set(f"[{sizes}] -> {{ [{', '.join(loops)}] : {within} }}")

        was = cells(old)
        loops = {n: _lanky_Var(f"_at{k}") for k, n in enumerate(names)}
        at = [_substituted(index, loops) for index in _indices_of(read)]
        place = _loops_map([v.name for v in loops.values()], was, at)
        if not place.is_injective():
            raise self.refuse(f"two cells of {name} are one cell in the new layout")
        if not place.range().is_subset(cells(new)):
            raise self.refuse(f"{name} has cells that its new layout has no room for")

    @property
    def contracted_old(self) -> set[str]:
        return {name for name, _made in self.record.contracted}

    # each statement stores what the one it comes from stored

    def statements(self) -> None:
        for name, stmt in self.after.items():
            origins = self.origins.get(name)
            if origins is None:
                self.addition(stmt)
                continue
            placed = self.placed(stmt, origins)
            for origin, mapping in zip(origins, placed, strict=True):
                if len(origins) > 1 and mapping.is_empty():
                    continue  # no instance runs this one
                source = self.source = self.before[origin.stmt]
                self.pieces.append((name, origin, mapping))
                if stmt is source and origin.law == SAME:
                    continue
                env = dict(origin.at)
                if not self.same_cell(source, stmt, env):
                    raise self.refuse(
                        f"{name} stores into {stmt.assignee}, and {origin.stmt}, "
                        f"which it runs, into {source.assignee}"
                    )
                self.guarded(source, stmt, env, origin)
                self.lawful(source, stmt, env, origin, mapping)
        self.every_term()

    def addition(self, stmt: Stmt) -> None:
        said = self.said[stmt.id]
        assert isinstance(said, Added)
        if not said.why:
            raise self.refuse(f"its record does not say why it added {stmt.id}")
        if stmt.assignee.array not in self.made | self.contracted:
            raise self.refuse(
                f"it added {stmt.id}, which stores into {stmt.assignee.array}, an "
                "array it did not make"
            )
        if said.copy and not isinstance(stmt.expr, SUBSCRIPT_TYPES):
            raise self.refuse(f"{stmt.id} is no copy: it stores {stmt.expr}")

    def placed(self, stmt: Stmt, origins: Sequence[Origin]) -> list[isl.Map]:
        """The old instance of each new one, over the loops of both, by origin."""
        domain = _set_over(stmt)
        left = domain
        out: list[isl.Map] = []
        for origin in origins:
            source = self.before[origin.stmt]
            at = dict(origin.at)
            for loop in at:
                if loop not in source.inames:
                    raise self.refuse(f"{origin.stmt} has no loop {loop}")
            given = [loop for loop in source.inames if loop in at]
            try:
                here = _loops_map(stmt.inames, domain, [at[loop] for loop in given])
            except NonAffine as exc:
                raise self.refuse(f"where {stmt.id} comes from is not affine") from exc
            there = _loops_map(
                source.inames, _set_over(source), [_lanky_Var(i) for i in given]
            )
            mapping = here.apply_range(there.reverse()).coalesce()
            if not mapping.is_single_valued():
                raise self.refuse(
                    f"its record leaves open which instance of {origin.stmt} each "
                    f"instance of {stmt.id} runs"
                )
            if not mapping.domain().is_subset(left):
                raise self.refuse(f"{stmt.id} runs two statements at one instance")
            left = left.subtract(mapping.domain())
            out.append(mapping)
        if not left.is_empty():
            names = " or ".join(origin.stmt for origin in origins)
            raise self.refuse(
                f"{stmt.id} runs an instance that {names} does not have"
            )
        return out

    def same_cell(self, source: Stmt, stmt: Stmt, env: Mapping[str, Any]) -> bool:
        array = source.assignee.array
        name = stmt.assignee.array
        if name not in self.names.get(array, (array,)):
            return False
        if name in self.contracted or name in self.renamed:
            return True
        indices = self.unwidened(array, stmt.id, stmt.assignee.indices)
        if indices is None or len(indices) != len(source.assignee.indices):
            return False
        return all(
            self.same(a, b, env, stmt, stmt.inames)
            for a, b in zip(source.assignee.indices, indices, strict=True)
        )

    def unwidened(self, array: str, stmt: str, indices: Any) -> tuple | None:
        """``indices`` without the lane's, or ``None`` if that is another lane."""
        indices = tuple(indices) if isinstance(indices, tuple) else (indices,)
        if array not in self.record.widened:
            return indices
        if not indices:
            return None
        lane = indices[self.record.lane_axis]
        if not isinstance(lane, VAR_TYPES) or lane.name != self.lanes.get(stmt):
            return None
        return indices[1:] if self.record.lane_axis == 0 else indices[:-1]

    def guarded(
        self, source: Stmt, stmt: Stmt, env: Mapping[str, Any], origin: Origin
    ) -> None:
        """A statement runs where the one it comes from ran."""
        if self.same(source.guard, stmt.guard, env, stmt, stmt.inames):
            return
        if source.guard is None and self.always(stmt, stmt.guard):
            return
        # ``i % 2 == 0`` holds wherever ``i`` is ``4 * g``, and is left out there
        if stmt.guard is None and self.always(stmt, _substituted(source.guard, env)):
            return
        if origin.guard.kind == "decided" and not (
            source.guard is None or stmt.guard is None
        ):
            return
        raise self.refuse(
            f"{stmt.id} runs where {stmt.guard}, and {origin.stmt} where {source.guard}"
        )

    def always(self, stmt: Stmt, guard: Any) -> bool:
        """Whether the domain of ``stmt`` already implies ``guard``."""
        return holds_over(guard, stmt.inames, _set_over(stmt))

    def lawful(
        self,
        source: Stmt,
        stmt: Stmt,
        env: dict[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """The expression differs from the old one by no more than the law allows."""
        if origin.part == "step":
            self.steps(source, stmt, env, origin, mapping)
            return
        # Another expression for the value may read the cell that it is stored in.
        if (
            stmt.kind == "accumulate"
            and source.kind != "accumulate"
            and origin.law.kind != "decided"
        ):
            raise self.refuse(f"{stmt.id} adds to a cell that {origin.stmt} stored")
        if origin.law.kind in _ANOTHER:
            if any(
                access[0] in self.contracted
                for access in statement_accesses(stmt, self.new)
                if access[2] == "read"
            ):
                raise self.refuse(
                    f"{stmt.id} reads a contracted array in another expression, "
                    "where its reads cannot be followed"
                )
            return
        old = source.expr
        if origin.part == "start":
            if source.kind == "accumulate":
                raise self.refuse(f"{origin.stmt} starts from the cell it adds to")
            old = _extracted(source, self)[2]
        elif origin.law.kind != "same":
            raise self.refuse(f"{stmt.id} is no step of a sum to be reordered")
        elif stmt.kind != source.kind:
            raise self.refuse(f"{stmt.id} stores in another way than {origin.stmt}")
        if not (
            self.same(old, stmt.expr, env, stmt, stmt.inames)
            or _same_number(old, stmt.expr)
        ):
            raise self.refuse(
                f"{stmt.id} is said to compute what {origin.stmt} does, {_text(old)}, "
                f"and it computes {_text(stmt.expr)}"
            )

    def steps(
        self,
        source: Stmt,
        stmt: Stmt,
        env: dict[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """A step adds one term of the sum it comes from to the cell."""
        at = stmt.assignee
        cell = _lanky_Subscript(_lanky_Var(at.array), at.indices)
        parts = stmt.expr.children if isinstance(stmt.expr, ADD_TYPES) else ()
        if (
            stmt.kind != "accumulate"
            or len(parts) != 2
            or not _same_subscript(cell, parts[0])
        ):
            raise self.refuse(f"{stmt.id} is no step that adds to {cell}")
        from loopty.ir.trace import accesses_in

        if any(
            read.array == at.array and structurally_equal(read.indices, at.indices)
            for read in accesses_in(parts[1])
        ):
            raise self.refuse(f"{stmt.id} adds what it reads of its own sum")
        if origin.law.kind in _ANOTHER:
            return
        reduction = _extracted(source, self)[0]
        held = getattr(self.new.array_types.get(at.array), "dtype", None)
        if reduction.dtype is not None and _another_dtype(reduction.dtype, held):
            raise self.refuse(
                f"{origin.stmt} adds in {np.dtype(reduction.dtype)}, and the steps "
                f"would add in {at.array}, which is {np.dtype(held)}; store the sum "
                "in an array of the sort it adds in"
            )
        over = dict(origin.over)
        if not over or any(name not in reduction.inames for name in over):
            raise self.refuse(
                f"its record does not say which term of the sum {stmt.id} adds"
            )
        left = tuple(name for name in reduction.inames if name not in over)
        body = {**env, **over}
        if left:
            inner = parts[1]
            matches = (
                isinstance(inner, Reduction)
                and inner.op == reduction.op
                and inner.exactness == reduction.exactness
                and inner.dtype == reduction.dtype
                and len(inner.inames) == len(left)
            )
            if matches:
                body.update(
                    (name, _lanky_Var(made))
                    for name, made in zip(left, inner.inames, strict=True)
                )
                names = (*stmt.inames, *inner.inames)
                matches = self.same(
                    reduction.body, inner.body, body, stmt, names
                ) and self.same_points(reduction, inner, body, stmt, names)
        else:
            matches = self.same(reduction.body, parts[1], body, stmt, stmt.inames)
        if not matches:
            raise self.refuse(
                f"{stmt.id} adds {_text(parts[1])}, no term of {_text(reduction)}"
            )
        self.term_of(source, stmt, reduction, {**env, **over}, origin, mapping)
        self.reordered(source, stmt, reduction, over, origin, mapping)

    def term_of(
        self,
        source: Stmt,
        stmt: Stmt,
        reduction: Reduction,
        at: Mapping[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """Each step is another term of the sum; :meth:`every_term` has them all."""
        names = _dims(reduction.domain)
        kept = tuple(name for name in names if name in at)
        try:
            terms = _loops_map(
                stmt.inames, _set_over(stmt), [at[name] for name in kept]
            )
        except NonAffine as exc:
            raise self.refuse(f"which term {stmt.id} adds is not affine") from exc
        if not terms.is_injective():
            raise self.refuse(f"{stmt.id} adds a term of {origin.stmt} twice")
        self.added.setdefault(source.id, []).append(
            (stmt.id, origin.law, reduction, kept, terms.range(), mapping.range())
        )

    def every_term(self) -> None:
        """The steps of a sum are its terms, each of them once."""
        for name, steps in self.added.items():
            reduction, kept = steps[0][2:4]
            names = _dims(reduction.domain)
            left = reduction.domain
            for k in reversed(range(len(names))):
                if names[k] not in kept:
                    left = left.project_out(isl.dim_type.set, k, 1)
            left = left.intersect_params(_set_over(self.before[name]).params())
            for made, _law, _red, loops, terms, _runs in steps:
                if loops != kept or not terms.is_subset(left):
                    raise self.refuse(
                        f"{made} adds what is no term of {name}, or one that was added"
                    )
                left = left.subtract(terms)
            if not self.sized(left).is_empty():
                who = " and ".join(step[0] for step in steps)
                raise self.refuse(f"the steps of {who} are not the terms of {name}")
            for one, other in itertools.combinations(steps, 2):
                if one[1] == SAME and not one[5].is_disjoint(other[5]):
                    raise self.refuse(
                        f"{one[0]} and {other[0]} add to one sum in another order"
                    )

    def reordered(
        self,
        source: Stmt,
        stmt: Stmt,
        reduction: Reduction,
        over: Mapping[str, Any],
        origin: Origin,
        mapping: isl.Map,
    ) -> None:
        """The order of the steps is one the law of the sum allows."""
        law = origin.law.kind
        if law == "integer":
            typ = self.new.array_types.get(stmt.assignee.array)
            if not _integral(getattr(typ, "dtype", None)):
                raise self.refuse(f"{origin.stmt} does not add integers")
            return
        if law == "reassociated":
            if reduction.exactness == "exact":
                raise self.refuse(f"it reassociates {origin.stmt}, an exact sum")
            return
        binders = [name for name in reduction.inames if name in over]
        if source.kind == "accumulate" or tuple(over) != tuple(
            reduction.inames[: len(over)]
        ):
            raise self.refuse(f"it adds the terms of {origin.stmt} in another order")
        nest = settled_nest_of(self.new)
        embed = nest.embed(stmt.id)
        terms = embed.reverse().apply_range(
            _loops_map(stmt.inames, _set_over(stmt), [over[name] for name in binders])
        )
        one = embed.reverse().apply_range(mapping)
        pairs = nest.before.intersect(one.apply_range(one.reverse()))
        placed = pairs.apply_domain(terms).apply_range(terms)
        lex = isl.Map.lex_lt(placed.get_space().domain())
        if not placed.is_subset(lex):
            raise self.refuse(f"it adds the terms of {origin.stmt} in another order")

    # expressions

    def same(
        self,
        old: Any,
        new: Any,
        env: Mapping[str, Any],
        stmt: Stmt,
        names: Sequence[str],
    ) -> bool:
        """Whether ``new`` is ``old`` with its loops read from ``env``."""
        if isinstance(old, VAR_TYPES):
            if old.name in env:
                return _equal_index(env[old.name], new)
            if isinstance(new, VAR_TYPES) and new.name == old.name:
                return old.name not in self.names and old.name not in self.made
            return (
                isinstance(new, VAR_TYPES)
                and new.name in self.names.get(old.name, ())
                and new.name not in self.contracted
            )
        if isinstance(old, Reduction):
            if (
                not isinstance(new, Reduction)
                or (old.op, old.exactness) != (new.op, new.exactness)
                or old.dtype is not new.dtype and old.dtype != new.dtype
                or len(old.inames) != len(new.inames)
            ):
                return False
            inside = {
                **env,
                **{
                    a: _lanky_Var(b)
                    for a, b in zip(old.inames, new.inames, strict=True)
                },
            }
            names = (*names, *new.inames)
            return self.same_points(
                old, new, inside, stmt, names
            ) and self.same(old.body, new.body, inside, stmt, names)
        array = _array_of(old)
        if array is not None:
            made = _array_of(new)
            if made is None or made not in self.names.get(array, (array,)):
                return False
            if array not in self.names and made in self.made:
                return False
            before, after = _indices_of(old), _indices_of(new)
            if made in self.contracted:
                self.moved.append(
                    (stmt.id, self.source, dict(env), tuple(names), old, new)
                )
                return True
            if made in self.renamed:
                self.moved_renamed.append(
                    (stmt.id, self.source, dict(env), tuple(names), old, new)
                )
                return True
            cut = self.unwidened(array, stmt.id, after)
            return (
                cut is not None
                and len(cut) == len(before)
                and all(
                    self.same(a, b, env, stmt, names)
                    for a, b in zip(before, cut, strict=True)
                )
            )
        if isinstance(old, tuple):
            return (
                isinstance(new, tuple)
                and len(old) == len(new)
                and all(
                    self.same(a, b, env, stmt, names)
                    for a, b in zip(old, new, strict=True)
                )
            )
        if isinstance(old, EXPR_NODE_TYPES):
            from loopty.ir.expr import node_kind

            if (
                isinstance(new, EXPR_NODE_TYPES)
                and node_kind(old) == node_kind(new)
                and self.same(_parts(old), _parts(new), env, stmt, names)
            ):
                return True
            return _is_index(old, env) and _equal_index(_substituted(old, env), new)
        return type(old) is type(new) and bool(old == new) or _both_nan(old, new)

    def same_points(
        self,
        old: Reduction,
        new: Reduction,
        env: Mapping[str, Any],
        stmt: Stmt,
        names: Sequence[str],
    ) -> bool:
        """Whether two sums have the same terms, one read in the other's loops."""
        # What a sum around it binds is a parameter of a domain, and it is a loop of
        # the domain where that sum is written out.
        was = _with_loops(
            old.domain,
            [name for name in _params(old.domain) if name in env],
        )
        seen = [env[name] for name in _dims(was)[len(_dims(old.domain)):]]
        now = _with_loops(new.domain, [
            *(name for name in _params(new.domain) if name in names),
            *(at.name for at in seen if isinstance(at, VAR_TYPES)),
        ])
        dims, made = _dims(was), _dims(now)
        if old.domain is new.domain and all(
            isinstance(env.get(name), VAR_TYPES) and env[name].name == name
            for name in dims
        ):
            return True
        if any(name not in env for name in dims) or set(made) - set(names):
            return False
        everywhere = isl.Set.universe(now.get_space())
        try:
            back = _loops_map(made, everywhere, [env[name] for name in dims])
        except NonAffine:
            return False
        old_points = was.apply(back.reverse())
        # Only the instances that run matter, and a domain need not repeat them.
        running = _loops_map(
            made,
            everywhere,
            [_lanky_Var(name) for name in stmt.inames if name in made],
        )
        keep = [name in made for name in stmt.inames]
        domain = _set_over(stmt)
        for k in reversed(range(len(keep))):
            if not keep[k]:
                domain = domain.project_out(isl.dim_type.set, k, 1)
        running = running.intersect_range(domain).domain()
        return bool(
            old_points.intersect(running).is_equal(now.intersect(running))
        )

