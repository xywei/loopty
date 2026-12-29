"""Coverage, order, contraction, and renaming checks for _Check."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
from lanky.ir import Var as _lanky_Var
from lanky.terms import structurally_equal

from loopty.ir.flow import NonAffine, expr_text, free_names, statement_accesses
from loopty.ir.term import Stmt
from loopty.schedule.dependences import _Dep, _union
from loopty.schedule.helpers import IllegalCast, _set_over
from loopty.schedule.nest import Nest, settled_nest_of
from loopty.schedule.rewrites.helpers import (
    _array_of,
    _covers,
    _indices_of,
)
from loopty.schedule.rewrites.types import _LANE, Added, Origin, _loops_map

if TYPE_CHECKING:
    from loopty.schedule import Schedule


class _CheckOpsMixin:
    """Coverage, dependence order, contraction, and renaming verification methods."""

    # check 1

    def coverage(self) -> None:
        """Each old instance runs once, for each array it stores into now."""
        split = dict(self.record.split)
        for name, source in self.before.items():
            mine = [piece for piece in self.pieces if piece[1].stmt == name]
            if not mine:
                if name not in dict(self.record.removed) and not self.sized(
                    _set_over(source)
                ).is_empty():
                    raise self.refuse(f"instances of {source.text or name} do not run")
                continue
            stored = {self.after[made].assignee.array for made, _o, _m in mine}
            missing = set(split.get(source.assignee.array, ())) - stored
            if missing:
                raise self.refuse(
                    f"nothing stores what {name} did into {', '.join(sorted(missing))}"
                )
            whole = [
                (made, mapping)
                for made, origin, mapping in mine
                if origin.part != "step"
            ]
            if not whole:
                if source.kind != "accumulate":
                    raise self.refuse(
                        f"it adds the terms of {name} to a cell that nothing starts"
                    )
                continue
            every = self.in_all_lanes(self.sized(_set_over(source)))
            done: dict[str, list[isl.Set]] = {array: [] for array in stored}
            for made, mapping in whole:
                array = self.after[made].assignee.array
                mapping = self.in_one_lane(made, mapping)
                if not mapping.is_injective():
                    raise self.refuse(f"{made} runs an instance of {name} twice")
                runs = self.sized(mapping.range())
                if not all(runs.is_disjoint(others) for others in done[array]):
                    raise self.refuse(f"{made} runs instances of {name} again")
                done[array].append(runs)
            # Many strips are quick to join, and slow to take away one by one.
            if not all(_covers(parts, every) for parts in done.values()):
                raise self.refuse(f"instances of {source.text or name} do not run")

    def sized(self, points: isl.Set) -> isl.Set:
        """``points`` for the sizes the new kernel takes, none of them negative.

        A call with sizes that break a condition of it is refused, so there is
        nothing it has to run for them.
        """
        needs = self.new.size_conditions
        names = {*self.old.sizes, *self.new.sizes}
        if not names:
            return points
        said = [f"{name} >= 0" for name in sorted(names)]
        said += [f"({need.constraint()})" for need in needs]
        names.update(name for need in needs for name in need.names)
        sizes = ", ".join(sorted(names))
        context = isl.Set(f"[{sizes}] -> {{ : {' and '.join(said)} }}")
        return points.intersect_params(context.params())

    def in_one_lane(self, made: str, mapping: isl.Map) -> isl.Map:
        """``mapping`` where the lane's loop has one value, any of them."""
        lane = self.lanes.get(made)
        if lane is None:
            return mapping
        last = mapping.dim(isl.dim_type.param)
        mapping = mapping.add_dims(isl.dim_type.param, 1).set_dim_name(
            isl.dim_type.param, last, _LANE
        )
        at = self.after[made].inames.index(lane)
        return mapping.equate(isl.dim_type.in_, at, isl.dim_type.param, last)

    def in_all_lanes(self, points: isl.Set) -> isl.Set:
        """``points`` where the lane is one of those the record counts."""
        if not self.lanes:
            return points
        count = self.record.lane_count
        try:
            text = expr_text(count, None, None)
        except (NonAffine, ValueError, TypeError) as exc:
            raise self.refuse(f"it has {count} lanes, which is not affine") from exc
        names = ", ".join(sorted({_LANE, *free_names(text)}))
        lanes = isl.Set(f"[{names}] -> {{ : 0 <= {_LANE} < {text} }}")
        return points.intersect_params(lanes.params())

    # check 2, and 3 for the arrays that keep their cells

    def order(self) -> None:
        if len(self.old.stmts) == len(self.new.stmts) and all(
            a is b for a, b in zip(self.old.stmts, self.new.stmts, strict=True)
        ):
            return
        old, new = settled_nest_of(self.old), settled_nest_of(self.new)
        self.filled(old, new)
        aside = self.made | self.contracted
        deps = [dep for dep in new.deps if dep.array not in aside]
        extra = new.unnamed
        acts = self.acts_for(old, new)
        mine = [(dep, dep.relation) for dep in deps]
        relations = [relation for _dep, relation in mine]
        if extra is not None:
            relations.append(extra)
        total = _union(relations)
        if total is None:
            return
        same = isl.Map.identity(old.instances.get_space().map_from_set())
        allowed = old.before.union(same)
        lanes = self.lane_pairs(new)
        if lanes is not None and not total.is_subset(lanes):
            raise self.refuse("two of its lanes share a cell that one of them stores")

        def backwards(relation: isl.Map) -> isl.Map:
            pairs = relation.apply_domain(acts).apply_range(acts)
            return pairs.subtract(allowed).reverse().coalesce()

        wrong = backwards(total)
        if not wrong.is_empty():
            self.reordered_pairs(old, mine, wrong, backwards)
        self.one_instance(deps, acts, old)
        self.inlined(old, mine, extra, acts)

    def filled(self, old: Nest, new: Nest) -> None:
        """No array the step made is read before it is stored."""
        for stmt in self.new.stmts:
            for access in statement_accesses(stmt, self.new):
                if access[0] not in self.made or access[2] == "write":
                    continue
                late = new.unfilled(stmt, access)
                if late is None:
                    continue
                # Say why it could not be stored earlier, if that is it.
                acts = self.runs(old, new)
                through = _union(
                    dep.relation
                    for dep in new.deps
                    if dep.kind == "raw" and dep.array not in self.made
                )
                if through is not None:
                    pairs = (
                        through.apply_range(late.reverse())
                        .apply_domain(acts)
                        .apply_range(acts)
                    )
                    self.name_pair(
                        (dep, dep.relation.intersect(pairs)) for dep in old.deps
                    )
                raise self.refuse(f"{stmt.id} reads {access[0]} before it is stored")

    def acts_for(self, old: Nest, new: Nest) -> isl.Map:
        """Each new instance to the old ones it runs, or stores something for."""
        acts = self.runs(old, new)
        stored = {stmt.assignee.array for stmt in self.new.stmts} - self.made
        helpers = {
            name
            for name, said in self.said.items()
            if isinstance(said, Added)
            and self.after[name].assignee.array in self.made
        }
        if not any(
            access[0] in stored
            for name in helpers
            for access in statement_accesses(self.after[name], self.new)
        ):
            return acts
        # A statement that was added stores for whoever reads it, at first hand
        # or through others that were added.
        flow = _union(
            source
            for stmt in self.new.stmts
            for access in statement_accesses(stmt, self.new)
            if access[0] in self.made and access[2] != "write"
            for source in (new.flow(stmt, access),)
            if source is not None
        )
        if flow is None:
            return acts
        for _ in helpers:
            more = flow.reverse().apply_range(acts)
            if more.is_subset(acts):
                break
            acts = acts.union(more).coalesce()
        return acts

    def runs(self, old: Nest, new: Nest) -> isl.Map:
        """Each instance with an origin to the old instance it runs."""
        found = _union(
            new.embed(name)
            .reverse()
            .apply_range(mapping)
            .apply_range(old.embed(origin.stmt))
            for name, origin, mapping in self.pieces
        )
        assert found is not None  # a kernel runs something of the one before it
        return found

    def lane_pairs(self, new: Nest) -> isl.Map | None:
        if not self.lanes:
            return None
        lane = _union(
            new.embed(name)
            .reverse()
            .apply_range(
                _loops_map(
                    self.after[name].inames,
                    _set_over(self.after[name]),
                    [_lanky_Var(loop)],
                )
            )
            for name, loop in self.lanes.items()
        )
        assert lane is not None
        return lane.apply_range(lane.reverse())

    def one_instance(self, deps: Sequence[_Dep], acts: isl.Map, old: Nest) -> None:
        """What was one instance reads before it writes, and writes a cell once."""
        shared = acts.apply_range(acts.reverse())
        for dep in deps:
            if dep.kind == "war":
                continue
            sink = self.after[dep.sink]
            # A step reads the sum so far, and stores the next one.
            if (
                dep.array == sink.assignee.array
                and any(o.part == "step" for o in self.origins.get(sink.id, ()))
                and structurally_equal(dep.sink_indices, sink.assignee.indices)
            ):
                continue
            if dep.relation.is_disjoint(shared):
                continue
            if dep.kind == "raw":
                again = dep.relation.intersect(shared)
                self.partial_sum(old, again.apply_domain(acts).apply_range(acts))
            how = (
                f"{dep.sink} stores into it again"
                if dep.kind == "waw"
                else f"{dep.sink} reads the new value"
            )
            raise self.refuse(
                f"{dep.source} stores into {dep.array} for an instance that is not "
                f"done with it: {how}"
            )

    def partial_sum(self, old: Nest, again: isl.Map) -> None:
        """Refuse a sum that reads the cell its steps now store into."""
        for inner in old.within:
            pairs = inner.relation.intersect(again)
            if pairs.is_empty():
                continue
            plan = self.plan()
            witness = plan._pair_in(pairs.wrap().lexmin().unwrap())
            first, _second = plan._named(*witness[:2])
            cell, at, _note = plan._cell_and_sizes(
                inner, witness[0][1], witness[2], None
            )
            message = (
                f"{self.step} illegal: {first} reads {cell} in its sum and stores "
                f"the sum there, and the steps store the partial sums{at}"
            )
            raise IllegalCast(
                message,
                witness=witness,
                fact=plan._order_fact(self.step, self.recipe, message, witness),
                instances=plan._witnessed(witness),
            )

    def inlined(
        self,
        old: Nest,
        mine: Sequence[tuple[_Dep, isl.Map]],
        extra: isl.Map | None,
        acts: isl.Map,
    ) -> None:
        """What a removed statement read is read where it is still the same."""
        removed = {name for name, _why in self.record.removed}
        gone = set(self.record.dropped)
        turned = [
            dep
            for dep in old.deps
            if dep.array not in gone and (dep.source in removed or dep.sink in removed)
        ]
        shared = {dep.array for dep in turned}
        total = _union(
            [
                relation
                for dep, relation in mine
                if self.source_of.get(dep.array, dep.array) in shared
            ]
            + ([] if extra is None else [extra])
        )
        if not turned or total is None:
            return
        flow = _union(
            source
            for stmt in self.old.stmts
            for access in statement_accesses(stmt, self.old)
            if access[0] in gone and access[2] != "write"
            for source in (old.flow(stmt, access),)
            if source is not None
        )
        if flow is None:
            return
        every = acts
        through = acts
        for _ in range(len(removed) + 1):
            through = through.apply_range(flow).coalesce()
            if through.is_empty():
                break
            every = every.union(through)
        pairs = total.apply_domain(every).apply_range(every).reverse()

        def moved() -> Iterator[tuple[_Dep, isl.Map]]:
            for dep in turned:
                yield dep, dep.relation.intersect(pairs)

        self.name_pair(moved())

    # check 3 for contracted arrays

    def contraction(self) -> None:
        if not self.record.contracted:
            return
        old, new = settled_nest_of(self.old), settled_nest_of(self.new)
        copies = _union(
            source
            for stmt in self.new.stmts
            if isinstance(self.said[stmt.id], Added) and self.said[stmt.id].copy
            for access in statement_accesses(stmt, self.new)
            if access[0] in self.contracted and access[2] == "read"
            for source in (new.flow(stmt, access),)
            if source is not None
        )
        acts = self.runs(old, new)
        for name, origin, _mapping in self.pieces:
            source = self.before[origin.stmt]
            if (
                source.assignee.array in self.contracted_old
                and source.kind == "accumulate"
            ):
                self.moved.append(self.own_read(self.after[name], source, origin))
        for name, source, env, names, before, after in self.moved:
            was = self.found(old, source, before)
            if was is None:
                continue  # no statement had stored a value to be read
            then, _domain, loops = was
            reading = self.found(new, self.after[name], after, names)
            if reading is None:
                raise self.refuse(f"no statement stores what {name} reads, {after}")
            now, domain, _loops = reading
            if copies is not None:
                for _ in self.new.stmts:
                    through = now.apply_range(copies)
                    if through.is_empty():
                        break
                    stored = now.range().subtract(copies.domain())
                    now = now.intersect_range(stored).union(through)
            # b[0] is b[p] only where p is 0, and never b[p + 1]: no size is negative
            place = _loops_map(names, self.sized(domain), [env[loop] for loop in loops])
            if not place.apply_range(then).is_subset(now.apply_range(acts)):
                raise self.refuse(
                    f"{name} reads {after}, where another value has replaced the one "
                    f"that {source.id} read from {before}"
                )

    def renaming(self) -> None:
        """Check that renamed arrays preserve every read's value and final outputs."""
        if not self.record.renamed:
            return
        old, new = settled_nest_of(self.old), settled_nest_of(self.new)
        acts = self.runs(old, new)
        moved = list(self.moved_renamed)
        for name, origin, _mapping in self.pieces:
            source = self.before[origin.stmt]
            if (
                source.assignee.array in self.renamed_old
                and source.kind == "accumulate"
            ):
                moved.append(self.own_read(self.after[name], source, origin))
        for name, source, env, names, before, after in moved:
            old_arr = _array_of(before)
            new_arr = _array_of(after)
            was = self.found(old, source, before)
            reading = self.found(new, self.after[name], after, names)
            if was is None:
                if new_arr != old_arr:
                    raise self.refuse(
                        f"{name} reads {after}, which has no store in the new kernel "
                        f"(original {source.id} read initial {before})"
                    )
                if reading is not None:
                    raise self.refuse(
                        f"{name} reads {after} after a store, where {source.id} read "
                        f"initial {before}"
                    )
                continue
            then, old_domain, loops = was
            if reading is None:
                raise self.refuse(f"no statement stores what {name} reads, {after}")
            now, new_domain, _loops = reading
            place = _loops_map(
                names, self.sized(new_domain), [env[loop] for loop in loops]
            )
            if not place.apply_range(then).is_subset(now.apply_range(acts)):
                raise self.refuse(
                    f"{name} reads {after}, which sees a different store than "
                    f"{source.id} read from {before}"
                )
            # Any point that read initial caller memory in `old` must still read
            # initial memory on the original parameter in `new`.
            unwritten = old_domain.subtract(then.domain())
            if not unwritten.is_empty():
                if new_arr != old_arr:
                    raise self.refuse(
                        f"{name} reads {after}, missing initial values of {before}"
                    )
                new_unwritten = new_domain.subtract(now.domain())
                if not place.intersect_range(unwritten).domain().is_subset(
                    new_unwritten
                ):
                    raise self.refuse(
                        f"{name} reads {after} after an extra store on points that "
                        f"read initial {before}"
                    )

        # Caller-visible parameters must keep their exact final values at every cell.
        own = {n for n, _ in self.old.temporaries} - {self.old.result}
        for old_name in self.renamed_old - own:
            old_stores = old.stores(old_name)
            if old_stores is None or old_stores.is_empty():
                continue
            if not all(
                old._told(s.assignee.indices)
                for s in self.old.stmts
                if s.assignee.array == old_name and s.kind != "evaluate"
            ):
                raise self.refuse(
                    f"cannot verify final values of caller parameter {old_name} "
                    "(non-affine subscripts)"
                )
            new_stores = new.stores(old_name)
            if new_stores is None or new_stores.is_empty():
                raise self.refuse(
                    f"caller parameter {old_name} lost its final stores after rename"
                )
            last_old = (
                old_stores.reverse()
                .apply_range(old.time)
                .lexmax()
                .apply_range(old.time.reverse())
                .intersect_range(old.instances)
                .coalesce()
            )
            last_new = (
                new_stores.reverse()
                .apply_range(new.time)
                .lexmax()
                .apply_range(new.time.reverse())
                .intersect_range(new.instances)
                .coalesce()
            )
            mapped_new = last_new.apply_range(acts).coalesce()
            if not mapped_new.is_equal(last_old):
                raise self.refuse(
                    f"caller parameter {old_name} does not keep its final values "
                    "after rename"
                )

    @staticmethod
    def own_read(stmt: Stmt, source: Stmt, origin: Origin) -> tuple:
        """The read of the cell an update adds to, as :attr:`moved` has it."""
        return (
            stmt.id,
            source,
            dict(origin.at),
            tuple(stmt.inames),
            source.assignee,
            stmt.assignee,
        )

    @staticmethod
    def found(
        nest: Nest, stmt: Stmt, read: Any, names: Sequence[str] | None = None
    ) -> tuple[isl.Map, isl.Set, tuple[str, ...]] | None:
        """What stored each value ``read`` has, over the loops it is made in."""
        for access in statement_accesses(stmt, nest.term):
            array, indices, kind, inames, domain = access
            if (
                array == _array_of(read)
                and kind != "write"
                and structurally_equal(tuple(indices), _indices_of(read))
                and (names is None or tuple(names) == tuple(inames))
            ):
                source = nest.sources(stmt, access)
                return None if source is None else (source, domain, tuple(inames))
        return None

    # what a refusal names

    def plan(self) -> Schedule:
        """A schedule of the old term, which names its instances in a refusal."""
        if self.schedule is None:
            from loopty.schedule import Schedule as ScheduleCls
            from loopty.schedule.batch_lift import TermKernel

            self.schedule = ScheduleCls(TermKernel(self.old), target="c")
        return self.schedule

    def reordered_pairs(
        self,
        old: Nest,
        mine: Sequence[tuple[_Dep, isl.Map]],
        wrong: isl.Map,
        backwards: Callable[[isl.Map], isl.Map],
    ) -> None:
        """Refuse the pairs of ``wrong``, which the new order turned around."""

        def turned() -> Iterator[tuple[_Dep, isl.Map]]:
            for dep, relation in mine:
                pairs = backwards(relation)
                if pairs.is_empty():
                    continue
                array = self.source_of.get(dep.array, dep.array)
                for was in old.deps:
                    if was.array == array:
                        yield was, was.relation.intersect(pairs)

        self.name_pair(turned())
        plan = self.plan()
        witness = plan._pair_in(wrong)
        first, second = plan._named(*witness[:2])
        message = f"{self.step} illegal: it runs {second} before {first}"
        raise IllegalCast(
            message,
            witness=witness,
            fact=plan._order_fact(self.step, self.recipe, message, witness),
            instances=plan._witnessed(witness),
        )

    def name_pair(self, pairs: Iterable[tuple[_Dep, isl.Map]]) -> None:
        """Refuse the first of ``pairs`` there is, by the cell the two share."""

        def named() -> Iterator[tuple[_Dep, isl.Map, str]]:
            for dep, relation in pairs:
                same = isl.Map.identity(relation.get_space().domain().map_from_set())
                relation = relation.subtract(same)
                if not relation.is_empty():
                    earliest = relation.wrap().lexmin().unwrap()
                    yield dep, earliest, f"{dep.kind} on {dep.array}"

        found = named()
        first = next(found, None)
        if first is None:
            return
        plan = self.plan()
        bad = plan._first_named(itertools.chain((first,), found))
        assert bad is not None
        message = plan._render_violation(self.step, *bad, step=self.recipe[0])
        raise IllegalCast(
            message,
            witness=bad[1],
            fact=plan._order_fact(self.step, self.recipe, message, bad[1]),
            instances=plan._witnessed(bad[1]),
        )

