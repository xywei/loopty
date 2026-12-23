"""Math rewrite, streaming, caching, precompute, and tabulate methods on Schedule."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.backends.lower import (
    _reduction_nesting,
)
from loopty.ir.handles import (
    Array,
    Expression,
    Kept,
    Loop,
    Statement,
    _Several,
    binders_of,
)
from loopty.ir.term import Stmt, Term
from loopty.ir.validate import validate
from loopty.schedule.helpers import (
    _REPLAYED_AT,
    IllegalCast,
    _call_text,
    _called_at,
    _joined,
    _replaying,
)
from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)
from loopty.schedule.transforms import (
    _prepare_opencl_local,
    _stepped,
)
from loopty.verify.isl_reading import declining_methods
from loopty.verify.named import domains_of, with_domains
from loopty.verify.obligations import IslOnly

if TYPE_CHECKING:
    pass

from loopty.schedule.buildable import (
    _GPU_TARGETS,
    _sum_priorities,
)
from loopty.schedule.dependences import (
    _Dep,
    _grid_axis,
    _origin_map,
)
from loopty.schedule.records import (
    Step,
    Window,
    _Gone,
    _keep_text,
    _names_index,
    _one_first_cell,
    _streaming_project,
    _streaming_shown,
    _streaming_top,
    _transformed,
    _with_priority,
)

if TYPE_CHECKING:
    from loopty.schedule import Schedule
from loopty.schedule.space import (
    _codegen_nests,
    _Layout,
)


@declining_methods
class _ScheduleTermMixin:

    def rewrite(
        self,
        where: Any,
        by: Any,
        *,
        keep: Any = None,
        into: Any = None,
        equal_reads: bool = False,
    ) -> Schedule:
        """Compute what ``where`` stores by a theorem: its left side becomes its r..."""
        from loopty.verify.rewriting import (
            IllegalRewrite,
            Rows,
            identity_of,
            rewrite_term,
        )

        theorems = tuple(by) if isinstance(by, tuple | list) else (by,)
        kwargs: dict[str, Any] = {"by": by}
        if equal_reads:
            if keep is not None or into is not None:
                raise IllegalRewrite("equal_reads requires a scalar rewrite")
            kwargs["equal_reads"] = True
        if keep is not None:
            kwargs["keep"] = keep
        if into is not None:
            kwargs["into"] = into
        recipe = ("rewrite", (where,), kwargs)
        text = _call_text(recipe)
        array = self._array(where, text)
        shown = self._shown_array(array)
        taken = list(self._history[self.__dict__.get("_term_steps", 0) :])
        if taken:
            raise IllegalRewrite(
                f"{text} comes after {taken[0]}: a math step changes what the "
                "instances compute, and the steps after it are checked on what it "
                f"leaves, so it comes before the loops; put rewrite({shown}, ...) "
                f"before {taken[0]}"
            )
        if not theorems:
            raise IllegalRewrite(f"{text}: by= names no claim")
        from loopty.verify.tolerance import output_class

        was = output_class(self._term, array, self._reassoc)
        if was == "exact":
            raise IllegalRewrite(
                f"{text}: {shown} is compared exact, bit for bit, and a claim "
                "rewrites it into another expression, which rounds otherwise; a "
                "math step is for an output whose class allows it, approx, as "
                "realize(...) is for one whose sum may be reordered"
            )
        cite = into is not None
        identities = [identity_of(theorem, text, cite=cite) for theorem in theorems]
        rewritten = rewrite_term(
            self._term,
            array,
            identities,
            text,
            shown,
            equal_reads=equal_reads,
            cite=cite,
        )
        if keep is not None or into is not None:
            from loopty.verify.rewriting import kept_reads, structural

            rewritten = structural(
                rewritten,
                self._source,
                keep=keep,
                into=into,
                text=text,
                shown=shown,
                at=_called_at(),
            )
            if rewritten.into is None:
                self._refuse_early_reads(
                    kept_reads(self._term, rewritten), text, recipe
                )
        if rewritten.into is None:
            from loopty.verify.rewriting import set_aside

            rewritten = dataclasses.replace(
                rewritten, after=set_aside(self._term, rewritten.after)
            )
        out = type(self)(
            self._source,
            target=self._target,
            sizes=dict(self._sizes),
            _layouts=dict(self._layouts),
            _term=rewritten.after,
            _names_from=(
                rewritten.into
                if rewritten.into is not None
                else self.__dict__.get("_names_from")
            ),
        )
        out._traced = self.traced
        out._made_at = self._made_at
        out._examples = self._examples
        out._history = (*self._history, text)
        out._steps = (*self._steps, recipe)
        at = _called_at()
        out._steps_at = (*self._steps_at, at)
        out._precomputes = self.__dict__.get("_precomputes", ())
        out._tabulates = self.__dict__.get("_tabulates", ())
        out._implementations = self.__dict__.get("_implementations", ())
        out._term_steps = len(out._steps)
        for name in ("_blocks", "_walk", "_made_by", "_expanded_aliases"):
            if name in self.__dict__:
                out.__dict__[name] = self.__dict__[name]
        for orig_binder, loop_name in out.__dict__.get("_expanded_aliases", ()):
            if loop_name in out._order:
                out._loops.setdefault((orig_binder, None, ()), (loop_name,))
        if out.__dict__.get("_blocks") is not None:
            out._sums_loops(out._blocks, out.__dict__.get("_walk"))
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("math", steps, detail, target=False)

        rows = Rows(
            rewritten,
            out,
            self._source,
            at or self._kernel_where(),
            identifier,
            out._fact_id("math", steps, "compared"),
        )
        out._rewrites = (*self.__dict__.get("_rewrites", ()), rows)
        return out

    @property
    def rewrites(self) -> tuple[Any, ...]:
        """The math steps taken, each a :class:`loopty.verify.rewriting.Rewritten`."""
        return tuple(rows.rewritten for rows in self.__dict__.get("_rewrites", ()))


    def _term_step_refused(self, text: str, put: str) -> None:
        """Refuse a term step taken after any other step, saying where to put it."""
        from loopty.schedule.precompute import IllegalPrecompute

        taken = self._history[self.__dict__.get("_term_steps", 0) :]
        if taken:
            raise IllegalPrecompute(
                f"{text} comes after {taken[0]}: a term step changes what the "
                "instances compute or which arrays there are, and the steps after "
                "it are checked on what it leaves, so it comes before the loops; "
                f"put {put} before {taken[0]}"
            )

    def implement(self, where: Any, *, using: Any, inputs: tuple[Any, ...]) -> Schedule:
        """Implement a final assignment or one expression in it by a library call."""
        from loopty.schedule.implementation import implement

        return implement(self, where, using, inputs)

    def _from_term(
        self, after: Term, text: str, recipe: tuple[str, tuple, dict]
    ) -> Schedule:
        """The schedule built again from the term a term step left, as :meth:`rewr..."""
        validate(after)
        out = type(self)(
            self._source,
            target=self.__dict__.get("_raw_target", self._target),
            sizes=dict(self._sizes),
            _layouts=dict(self._layouts),
            _term=after,
            _names_from=self.__dict__.get("_names_from"),
        )
        out._traced = self.traced
        out._made_at = self._made_at
        out._examples = self._examples
        out._history = (*self._history, text)
        out._steps = (*self._steps, recipe)
        out._steps_at = (*self._steps_at, _called_at())
        out._rewrites = self.__dict__.get("_rewrites", ())
        out._precomputes = self.__dict__.get("_precomputes", ())
        out._tabulates = self.__dict__.get("_tabulates", ())
        out._implementations = self.__dict__.get("_implementations", ())
        out._term_steps = len(out._steps)
        out._reassoc = frozenset(self._reassoc)
        out._facts = tuple(self._facts)
        for name in ("_blocks", "_walk", "_made_by", "_expanded_aliases"):
            if name in self.__dict__:
                out.__dict__[name] = self.__dict__[name]
        for orig_binder, loop_name in out.__dict__.get("_expanded_aliases", ()):
            if loop_name in out._order:
                out._loops.setdefault((orig_binder, None, ()), (loop_name,))
        return out

    def _source_order_kept(
        self,
        out: Schedule,
        origins: Sequence[tuple[str, tuple[int, ...]]],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> Any:
        """The fact that ``out``, made by splitting statements, keeps the order.

        Two instances of ``out`` that touch one cell, one of them writing it,
        have to run as the statements they came from did. Raises
        :class:`IllegalCast` with the first pair that does not.
        """
        kept = self._before.union(
            isl.Map.identity(self._instances.get_space().map_from_set())
        )
        origin = _origin_map(out._layout, self._layout, origins)

        def backwards(relation: isl.Map) -> isl.Map:
            """The pairs of ``relation`` as this schedule ran them, if it did."""
            pairs = relation.apply_domain(origin).apply_range(origin)
            return pairs.subtract(kept).reverse().coalesce()

        kinds = {"raw": "war", "war": "raw", "waw": "waw", "update": "update"}
        old = dict(zip(out._layout.stmt_ids, origins, strict=True))

        def reordered() -> Iterator[tuple[_Dep, isl.Map]]:
            for dep in out._deps:
                pairs = backwards(dep.relation)
                if pairs.is_empty():
                    continue
                for mine in self._deps:
                    if (mine.array, mine.kind, mine.source, mine.sink) == (
                        dep.array,
                        kinds[dep.kind],
                        old[dep.sink][0],
                        old[dep.source][0],
                    ):
                        yield mine, mine.relation.intersect(pairs)

        total = out._deps_total
        wrong = None if total is None else backwards(total)
        if wrong is not None and not wrong.is_empty():
            self._refuse_reordered(reordered(), text, recipe)
            # a pair the statements name no dependence for
            witness = self._pair_in(wrong)
            first, second = self._named(*witness[:2])
            message = f"{text} illegal: it runs {second} before {first}"
            raise IllegalCast(
                message,
                witness=witness,
                fact=self._order_fact(text, recipe, message, witness),
                instances=self._witnessed(witness),
            )
        return out._order_fact(text, recipe)

    def _order_fact(
        self,
        text: str,
        recipe: tuple[str, tuple, dict],
        message: str = "",
        witness: Any = None,
    ) -> Any:
        """Whether the term a step left runs the dependences of the one it took."""
        return self._fact(
            "monotone",
            f"the order after {text} runs every dependence of "
            f"{self._term.name} forward",
            status="refuted" if message else "decided",
            witness=witness,
            detail=(
                "a pair that shares a cell runs in the opposite order"
                if message
                else "every pair that shares a cell runs in the order of the source"
            ),
            step=recipe,
            reason=message,
            term=IslOnly("statements of two terms"),
        )

    def _refuse_reordered(
        self,
        pairs: Iterable[tuple[_Dep, isl.Map]],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> None:
        """Raise :class:`IllegalCast` if any of these ``pairs`` is one a step turns."""

        def reordered() -> Iterator[tuple[_Dep, isl.Map, str]]:
            for dep, relation in pairs:
                same = isl.Map.identity(
                    relation.get_space().domain().map_from_set()
                )
                relation = relation.subtract(same)
                if not relation.is_empty():
                    yield dep, relation, f"{dep.kind} on {dep.array}"

        bad = self._first_named(reordered())
        if bad is None:
            return
        message = self._render_violation(text, *bad, step=recipe[0])
        raise IllegalCast(
            message,
            witness=bad[1],
            fact=self._order_fact(text, recipe, message, bad[1]),
            instances=self._witnessed(bad[1]),
        )

    def _refuse_early_reads(
        self,
        early: Mapping[str, Collection[str]],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> None:
        """Refuse a step that reads arrays before a nest which writes them first.

        ``early`` has the arrays the step reads before the nest of each
        statement, by the statement's id.
        """
        nest = {stmt.id: stmt.order[:1] or stmt.id for stmt in self._term.stmts}
        self._refuse_reordered(
            (
                (dep, dep.relation)
                for dep in self._deps
                if dep.kind == "raw"
                and dep.array in early.get(dep.sink, ())
                and nest[dep.source] == nest[dep.sink]
            ),
            text,
            recipe,
        )

    def _axis_items(
        self, over: Any, text: str
    ) -> tuple[tuple[str, str, str, str], ...]:
        """``over=`` as ``(kind, name, spelled, shown)``: loops and index arrays."""
        items = tuple(over) if isinstance(over, tuple | list) else (over,)
        out = []
        for item in items:
            if isinstance(item, _Several):
                raise ValueError(f"{text}: {item.message}")
            if isinstance(item, Loop):
                self._own(item, text)
                binder = item.binder
                if binder is None or item.part or item.made is not None:
                    raise ValueError(
                        f"{text}: over= takes loops of the source, and {item!r} is "
                        "one a step made"
                    )
                out.append(("loop", binder.name, binder.binder, repr(item)))
            elif isinstance(item, Array | Kept):
                name = self._array(item, text)
                out.append(("array", name, name, repr(item)))
            else:
                raise TypeError(
                    self._wanted(item, text, "loop", "loop or index array")
                )
        return tuple(out)

    def _part_array(self, where: Any, text: str) -> str:
        array = where.array if isinstance(where, Expression) else where
        return self._array(array, text)


    def _array_sums(self, key: Any) -> tuple[str, ...]:
        """The loops of the sums ``f.o.j`` names, before a step made others of them."""

        arrays = self._handles.arrays(key.labels)
        array = arrays.get(key.array, key.array)
        spelled = {
            binder.name: binder.binder
            for binder in binders_of(self._term)
            if binder.sum
        }
        found: list[str] = []
        for stmt in self._term.stmts:
            if stmt.assignee.array != array:
                continue
            for position, (reduction, _enclosing) in enumerate(
                _reduction_nesting(stmt.expr)
            ):
                lowered = self._lowering.reduction_inames.get(
                    f"{stmt.id}:{position}", reduction.inames
                )
                for name, low in zip(reduction.inames, lowered, strict=False):
                    if spelled.get(name, name) == key.binder and low not in found:
                        found.append(low)
        return tuple(found)

    def _derivation_order(self, text: str, put: str) -> None:
        """Refuse a derivation step after a cast, as a math step is refused."""
        from loopty.schedule.streaming import IllegalStreaming

        taken = self._history[self.__dict__.get("_term_steps", 0) :]
        if taken:
            raise IllegalStreaming(
                f"{text} comes after {taken[0]}: a math step changes what the "
                "instances compute, and the steps after it are checked on what it "
                f"leaves, so it comes before the loops; put {put} before {taken[0]}"
            )

    def _derive(
        self,
        after: Term,
        text: str,
        recipe: tuple[str, tuple, dict],
        array: str,
        step: Any,
        kept: tuple[Any, ...] = (),
    ) -> Schedule:
        """The schedule built again from the term a derivation step left, rows too."""
        from loopty.schedule.streaming import Derived
        from loopty.verify.rewriting import Rewritten

        out = self._from_term(after, text, recipe)
        rewritten = Rewritten(
            array=array,
            shown=self._shown_array(array),
            text=text,
            before=self._term,
            after=after,
            steps=(),
            kept=tuple(kept),
        )
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("math", steps, detail, target=False)

        rows = Derived(
            rewritten,
            step,
            out,
            self._source,
            out._steps_at[-1] or self._kernel_where(),
            identifier,
            out._fact_id("math", steps, "compared"),
        )
        out._rewrites = (*out._rewrites, rows)
        return out

    def _sums_loops(self, blocks: Any, walk: Any) -> None:
        """Name the loops the derivation made by the sums' handle: ``f.o.j.outer``."""
        from loopty.ir.handles import SumsKey

        key = SumsKey((), blocks.array, blocks.spelled)
        outer: list[str] = []
        inner: list[str] = []
        for stmt in self._term.stmts:
            for position, (reduction, _enclosing) in enumerate(
                _reduction_nesting(stmt.expr)
            ):
                lowered = self._lowering.reduction_inames.get(
                    f"{stmt.id}:{position}", reduction.inames
                )
                for name, low in zip(reduction.inames, lowered, strict=False):
                    if name == blocks.t and low not in outer:
                        outer.append(low)
                    if name in blocks.j and low not in inner:
                        inner.append(low)
        if walk is not None:
            outer = [walk.t]
        root = Loop(self._handles, key)
        self._loops[(key, None, ())] = _Gone(
            f"split({root!r}, {blocks.factor})", (root.outer, root.inner)
        )
        if outer:
            self._loops[(key, None, ("outer",))] = tuple(outer)
        if inner:
            self._loops[(key, None, ("inner",))] = tuple(inner)

    def _split_sums(self, loop: Loop, factor: int) -> Schedule:
        """``split(f.o.j, 4)``: o's sums over j, a block at a time, in the math."""
        from loopty.schedule.streaming import IllegalStreaming, Step, split_sums
        from loopty.verify.tolerance import output_class

        text = f"split({loop!r}, {factor})"
        recipe = ("split", (loop, factor), {})
        self._own(loop, text)
        key = loop.binder
        array = self._handles.arrays(key.labels).get(key.array, key.array)
        self._derivation_order(text, text)
        if self.__dict__.get("_blocks") is not None:
            raise IllegalStreaming(
                f"{text}: {self.__dict__['_blocks'].array}'s sums are split already; "
                "a schedule derives one walk"
            )
        was = output_class(self._term, array, self._reassoc)
        shown = self._shown_array(array)
        if was == "exact":
            raise IllegalStreaming(
                f"{text}: {shown} is compared exact, bit for bit, and splitting its "
                "sums into block sums adds them in another order; a split in the "
                "math is for an output whose class allows it, approx, as "
                "realize(...) is for one whose sum may be reordered"
            )
        after, blocks = split_sums(self._term, array, key.binder, factor, text)
        stmt = after.stmt(blocks.stmt)
        reductions = [
            node
            for node in _reduction_nesting(stmt.expr)
            if node[0].inames == (blocks.t,)
        ]
        decided = []
        for reduction, _enclosing in reductions:
            inner = reduction.body
            seen = _streaming_project(inner.domain, blocks.t, inner.inames)
            decided.append(
                (
                    f"{text}: every block t of {shown}'s sums over {key.binder} "
                    f"has a key, {key.binder} // {factor} == t",
                    reduction.domain.subtract(
                        seen.align_params(reduction.domain.get_space())
                    ),
                )
            )
        step = Step(
            kind="split",
            words=(
                f"{text}: over the reals, each of {shown}'s sums over {key.binder} is "
                f"the sum over its blocks t of the sum over the {key.binder} of "
                f"block t, {key.binder} // {factor} == t; each {key.binder} is in "
                "one block (fiber_exchange)"
            ),
            reason="lanky.known.fiber_exchange",
            decided=tuple(decided[:1]),
            blocks=blocks,
        )
        out = self._derive(after, text, recipe, array, step)
        out._blocks = blocks
        out._walk = None
        out._made_by = {blocks.stmt: "split"}
        out._sums_loops(blocks, None)
        return out

    def running(
        self, sums: Any, *, keep: Any, dtype: Any | None = None
    ) -> Schedule:
        """Keep each sum ``sums`` names running, one cell per block, in ``keep``."""
        from loopty.schedule.streaming import IllegalStreaming, Step, running_term

        names = (keep,) if isinstance(keep, str) else tuple(keep)
        options = [f"keep={_keep_text(names)}"]
        kwargs: dict[str, Any] = {"keep": keep}
        if dtype is not None:
            options.append(f"dtype={dtype!r}")
            kwargs["dtype"] = dtype
        text = f"running({sums!r}, {', '.join(options)})"
        recipe = ("running", (sums,), kwargs)
        if not isinstance(sums, Loop) or not sums.sums:
            raise IllegalStreaming(
                f"{text}: running keeps an array's sums running, named through the "
                "array, f.o.j, or after a split, the sums over its blocks, "
                f"f.o.j.outer; {sums!r} is no array's sums"
            )
        self._own(sums, text)
        self._derivation_order(text, text)
        key = sums.binder
        array = self._handles.arrays(key.labels).get(key.array, key.array)
        blocks = self.__dict__.get("_blocks")
        if self.__dict__.get("_walk") is not None:
            raise IllegalStreaming(
                f"{text}: {array}'s sums are kept running already; a schedule "
                "derives one walk"
            )
        if sums.part == ("outer",):
            if blocks is None or blocks.spelled != key.binder:
                raise IllegalStreaming(
                    f"{text}: {sums!r} is the sums over the blocks a split makes, and "
                    f"{key.binder} is not split; split it first, "
                    f"split({Loop(self._handles, key)!r}, ...)"
                )
            wanted = blocks.t

            def targets(stmt: Stmt) -> list[Any]:
                return [
                    reduction
                    for reduction in _streaming_top(stmt.expr)
                    if reduction.inames == (wanted,)
                ]

        elif not sums.part:
            if blocks is not None and blocks.spelled == key.binder:
                raise IllegalStreaming(
                    f"{text}: {sums!r} is split into blocks; keep the sums over the "
                    f"blocks running, running({sums!r}.outer, ...)"
                )
            from loopty.ir.handles import binders_of

            spelled = {
                binder.name: binder.binder
                for binder in binders_of(self._term)
                if binder.sum
            }

            def targets(stmt: Stmt) -> list[Any]:
                return [
                    reduction
                    for reduction in _streaming_top(stmt.expr)
                    if len(reduction.inames) == 1
                    and spelled.get(reduction.inames[0], reduction.inames[0])
                    == key.binder
                ]

        else:
            raise IllegalStreaming(
                f"{text}: running keeps the sums over the blocks running, "
                f"{Loop(self._handles, key)!r}.outer, and not {sums!r}"
            )
        from loopty.verify.tolerance import output_class

        if output_class(self._term, array, self._reassoc) == "exact":
            raise IllegalStreaming(
                f"{text}: {self._shown_array(array)} is compared exact, bit for "
                "bit, and a running sum adds its start and its terms in another "
                "order; running is for an output whose class allows it, approx, "
                "as realize(...) is for one whose sum may be reordered"
            )
        at = _called_at() or self._kernel_where()
        after, walk, kept = running_term(
            self._term, array, targets, names, text, at, "running", dtype=dtype
        )
        shown = self._shown_array(array)
        loops = walk.loops
        spelled_rows = ", ".join(
            dict(zip(after.stmt(walk.stmts[0]).inames,
                     after.stmt(walk.stmts[0]).spelled, strict=False)).get(n, n)
            for n in walk.rows
        )
        made = dict(self.__dict__.get("_made_by", {}))
        made.update(dict(walk.made))
        for identifier in walk.stmts:
            made[identifier] = "split, running" if blocks is not None else "running"
        output = after.stmt(walk.stmts[0])
        named = dict(zip(output.inames, output.spelled, strict=False))
        starts = ", ".join(
            f"{state.name} from "
            + (
                "0"
                if state.start_value is None
                else _streaming_shown(state.start_value, named)
            )
            for state in walk.states
        )
        step = Step(
            kind="running",
            words=(
                f"{text}: over the reals, after a row's last block each state holds "
                f"its start and the sum over the row's blocks, {starts}, as "
                f"{shown}'s statement adds them (running_sum_between)"
            ),
            reason="lanky.known.running_sum_between",
            walk=walk,
            decided=(
                (
                    f"{text}: the blocks of each row ({spelled_rows}) are one after "
                    "another, so every cell but the first is stored by the block "
                    "before it",
                    None,
                ),
                (
                    (
                        f"{text}: every instance of {shown}'s statement has a block, "
                        "so a running state reaches it"
                    )
                    if not walk.empty
                    else (
                        f"{text}: an instance of {shown}'s statement with no block "
                        "stores what is added beside its sums, a sum over nothing "
                        "being 0, and every other has a block"
                    ),
                    None,
                ),
                _one_first_cell(text, shown, after, walk),
            ),
            needs=(2,),
            kept=kept,
            stmts=tuple(
                identifier
                for state in walk.states
                for identifier in (*state.start, state.step)
            )
            + walk.stmts,
        )
        del loops
        out = self._derive(after, text, recipe, array, step, kept)
        out._blocks = blocks
        out._walk = walk
        out._made_by = made
        if blocks is not None:
            out._sums_loops(blocks, walk)
        return out

    def offset(
        self,
        where: Any,
        *,
        by: Any,
        keep: Any,
        weights: str | None = None,
        rescale: str | None = None,
        dtype: Any | None = None,
    ) -> Schedule:
        """Take an offset of ``where`` out of every exponential of the running sta..."""
        from loopty.schedule.streaming import (
            IllegalStreaming,
            RunningMax,
            Step,
            offset_term,
        )

        options = [f"by={by!r}", f"keep={keep!r}"]
        kwargs: dict[str, Any] = {"by": by, "keep": keep}
        if weights is not None:
            options.append(f"weights={weights!r}")
            kwargs["weights"] = weights
        if rescale is not None:
            options.append(f"rescale={rescale!r}")
            kwargs["rescale"] = rescale
        if dtype is not None:
            options.append(f"dtype={dtype!r}")
            kwargs["dtype"] = dtype
        text = f"offset({where!r}, {', '.join(options)})"
        recipe = ("offset", (where,), kwargs)
        x_array = self._array(where, text)
        self._derivation_order(text, text)
        if not isinstance(by, RunningMax):
            raise IllegalStreaming(
                f"{text}: by= is the offset to take, and the one loopty takes is the "
                "running maximum, by=running_max (from loopty import running_max)"
            )
        walk = self.__dict__.get("_walk")
        if walk is None:
            raise IllegalStreaming(
                f"{text}: no running sum holds exp({self._shown_array(x_array)}) yet; "
                "keep the sums running first, running(...)"
            )
        at = _called_at() or self._kernel_where()
        after, walk2, kept = offset_term(
            self._term,
            walk,
            x_array,
            keep,
            text,
            at,
            "offset",
            weights=weights,
            rescale=rescale,
            dtype=dtype,
        )
        made = dict(self.__dict__.get("_made_by", {}))
        made.update(dict(walk2.made))
        for state in walk2.states:
            made[state.step] = f"{made.get(state.step, '')}, offset".strip(", ")
            for identifier in state.start:
                made[identifier] = f"{made.get(identifier, '')}, offset".strip(", ")
        shown = self._shown_array(walk.array)
        states = " and ".join(state.name for state in walk.states)
        kept_as = "is" if len(walk.states) == 1 else "are"
        if walk2.read_as == "log":
            logs = (
                f"log({states}) is read as {keep} + log({states})"
                if len(walk.states) == 1
                else f"a log of them is read as {keep} + the log"
            )
            through = (
                f"log({states})" if len(walk.states) == 1 else "a log, or as a ratio"
            )
            words = (
                f"{text}: over the reals, {shown} after the last block is unchanged "
                f"when {states} {kept_as} kept scaled by exp(-{keep}[t]), whatever "
                f"{keep} holds, and {logs} "
                "(rescaled_running_sum_between, exp_of_a_sum, distribute, "
                "log_of_a_product)"
            )
            how = (
                f"{text}: {shown} reads {states} through {through}, so the "
                f"factor exp(-{keep}) comes out of the log as + {keep}"
            )
        else:
            words = (
                f"{text}: over the reals, {shown} after the last block is unchanged "
                f"when {states} {kept_as} kept scaled by exp(-{keep}[t]), whatever "
                f"{keep} holds (rescaled_running_sum_between, exp_of_a_sum, distribute)"
            )
            how = (
                f"{text}: {shown} reads {states} as a ratio, so the factor "
                f"exp(-{keep}) cancels"
            )
        step = Step(
            kind="offset",
            words=words,
            reason="lanky.known.rescaled_running_sum_between",
            decided=(
                _one_first_cell(text, shown, after, walk2),
                (how, None, "structure"),
            ),
            needs=(0,),
            walk=walk2,
            walk_before=walk,
            kept=kept,
            stmts=(
                *walk2.offset.start,
                *walk2.offset.copies,
                walk2.offset.step,
                *((walk2.weights_stmt,) if walk2.weights_stmt is not None else ()),
                *((walk2.rescale_stmt,) if walk2.rescale_stmt is not None else ()),
                *(
                    identifier
                    for state in walk2.states
                    for identifier in (*state.start, state.step)
                ),
                *walk2.stmts,
            ),
        )
        out = self._derive(after, text, recipe, walk.array, step, kept)
        out._blocks = self.__dict__.get("_blocks")
        out._walk = walk2
        out._made_by = made
        if out._blocks is not None:
            out._sums_loops(out._blocks, walk2)
        return out

    def split_reduce(
        self,
        walk_loop: Any,
        *,
        parts: int,
        keep: Any = None,
    ) -> Schedule:
        """Split a streaming walk into ``parts`` parallel slices plus an associati..."""
        from loopty.schedule.streaming import (
            IllegalStreaming,
            Step,
            _over,
            split_reduce_term,
        )

        options = [f"parts={parts!r}"]
        kwargs: dict[str, Any] = {"parts": parts}
        if keep is not None:
            options.append(f"keep={keep!r}")
            kwargs["keep"] = keep
        text = f"split_reduce({walk_loop!r}, {', '.join(options)})"
        recipe = ("split_reduce", (walk_loop,), kwargs)
        if not isinstance(walk_loop, Loop):
            raise IllegalStreaming(
                f"{text}: split_reduce expects a streaming walk loop handle "
                f"(such as o.j.outer), got {walk_loop!r}"
            )
        self._own(walk_loop, text)
        self._derivation_order(text, text)
        if self.__dict__.get("_split_reduce") is not None:
            raise IllegalStreaming(
                f"{text}: the streaming walk has already been split by split_reduce"
            )
        walk = self.__dict__.get("_walk")
        if walk is None:
            raise IllegalStreaming(
                f"{text}: no streaming walk to split yet; derive a walk with "
                "running(...) (and optionally offset(...)) first"
            )
        walk_iname = self._loop(walk_loop, text)
        if walk_iname != walk.t:
            raise IllegalStreaming(
                f"{text}: {walk_loop!r} resolves to loop {walk_iname}, not the "
                f"streaming walk loop {walk.t}"
            )
        at = _called_at() or self._kernel_where()
        after, sr, kept = split_reduce_term(
            self._term, walk, parts, keep, text, at, "split_reduce"
        )
        made = dict(self.__dict__.get("_made_by", {}))
        made.update(dict(sr.made))

        # ISL check: mapping slice_blocks back via t = parts * q + p covers
        # walk.blocks exactly.
        s_dims = list(sr.slice_blocks.get_var_names(isl.dim_type.set))
        s_params = ", ".join(sr.slice_blocks.get_var_names(isl.dim_type.param))
        t_name = walk.t
        img_dims = [d for d in s_dims if d not in (sr.p, sr.q)]
        # Reconstruct walk.loops order: (*rows, t, *rest)
        target_dims = [*sr.rows, t_name, *sr.rest]
        eqs = [
            f"{d}_ = {d}" for d in img_dims
        ] + [f"{t_name}_ = {parts} * {sr.q} + {sr.p}"]
        target_str = ", ".join(f"{d}_" for d in target_dims)
        back_map = isl.Map(
            f"[{s_params}] -> {{ [{', '.join(s_dims)}] -> [{target_str}] : "
            f"{' and '.join(eqs)} }}"
        )
        reconstructed = sr.slice_blocks.apply(
            back_map.align_params(sr.slice_blocks.get_space())
        )
        for idx_d, dname in enumerate(target_dims):
            reconstructed = reconstructed.set_dim_name(isl.dim_type.set, idx_d, dname)
        orig_blocks = _over(walk.blocks, target_dims)
        reconstructed = reconstructed.align_params(orig_blocks.get_space())
        orig_blocks = orig_blocks.align_params(reconstructed.get_space())
        cover_diff = orig_blocks.subtract(reconstructed).union(
            reconstructed.subtract(orig_blocks)
        ).coalesce()

        # Verify zero shared loops between Stage 1 and Stage 2.
        s1_inames = {
            iname
            for sid in sr.stage1_stmts
            for iname in after.stmt(sid).inames
        }
        s2_inames = {
            iname
            for sid in sr.stage2_stmts
            for iname in after.stmt(sid).inames
        }
        if s1_inames & s2_inames:
            raise IllegalStreaming(
                f"{text}: internal error: Stage 1 and Stage 2 share loops "
                f"{sorted(s1_inames & s2_inames)}"
            )

        shown = self._shown_array(walk.array)
        partials_shown = ", ".join(sr.partial_names)
        if walk.offset is not None:
            if sr.has_sink:
                cited: tuple[str | tuple[str, str], ...] = (
                    ("loopty.stdlib.attention", "merged_parts"),
                    ("loopty.stdlib.attention", "sink_merge"),
                )
                reason = (
                    "loopty.stdlib.attention.merged_parts, "
                    "loopty.stdlib.attention.sink_merge"
                )
                words = (
                    f"{text}: over the reals, merging {parts} disjoint partial "
                    f"states ({partials_shown}) with the start/sink term leaves "
                    f"{shown} unchanged (merged_parts, sink_merge)"
                )
            else:
                cited = (("loopty.stdlib.attention", "merged_parts"),)
                reason = "loopty.stdlib.attention.merged_parts"
                words = (
                    f"{text}: over the reals, merging {parts} disjoint partial "
                    f"states ({partials_shown}) leaves {shown} unchanged "
                    "(merged_parts)"
                )
        else:
            cited = ()
            reason = "associative sum over disjoint slices"
            words = (
                f"{text}: over the reals, summing {parts} disjoint partial "
                f"accumulators ({partials_shown}) leaves {shown} unchanged"
            )

        step = Step(
            kind="split_reduce",
            words=words,
            reason=reason,
            decided=(
                (
                    f"{text}: the {parts} slices partition every row's blocks "
                    "disjointly and exhaustively (t = parts * q + p)",
                    cover_diff,
                ),
                (
                    f"{text}: each non-empty slice's blocks are consecutive and "
                    "every output row has at least one non-empty slice",
                    None,
                ),
                (
                    f"{text}: Stage 1 ({partials_shown}) and Stage 2 ({shown}) "
                    "share no loop, separating into two independent phases",
                    None,
                    "structure",
                ),
            ),
            kept=kept,
            stmts=(*sr.stage1_stmts, *sr.stage2_stmts),
            cited=cited,
            split_reduce=sr,
        )
        out = self._derive(after, text, recipe, walk.array, step, kept)
        out._blocks = self.__dict__.get("_blocks")
        out._walk = None
        out._split_reduce = sr
        out._made_by = made
        return out

    def listing(self) -> str:
        """The program the schedule compiles, as loops and statements."""
        from loopty.schedule.streaming import FIRST_BLOCK, listing

        roles: dict[str, str] = {}
        walk = self.__dict__.get("_walk")
        if walk is not None:
            states = [*walk.states, *([walk.offset] if walk.offset else [])]
            for state in states:
                for identifier in state.start:
                    roles[identifier] = "the cell before the row's first block"
                for identifier in state.copies:
                    roles[identifier] = FIRST_BLOCK.format(keep=state.name)
                roles[state.step] = "each block of the row, after the one before"
            if walk.weights_stmt is not None:
                roles[walk.weights_stmt] = "each block of the row, after the one before"
            if walk.rescale_stmt is not None:
                roles[walk.rescale_stmt] = "each block of the row, after the one before"
            for identifier in walk.stmts:
                roles[identifier] = "after the row's last block"
        return listing(
            self._term, self.__dict__.get("_made_by", {}), repr(self), roles
        )


    def expand_reduction(
        self,
        stmt_or_out: Any,
        *,
        over: Any = None,
    ) -> Schedule:
        """Expand a ``reduce_sum`` statement into explicit accumulation loops."""
        from loopty.ir.term import Reduction, expand_reduction_term

        kwargs: dict[str, Any] = {}
        if over is not None:
            kwargs["over"] = over
        recipe = ("expand_reduction", (stmt_or_out,), kwargs)
        text = _call_text(recipe)
        self._term_step_refused(text, text)

        # Resolve target statement id.
        if isinstance(stmt_or_out, Statement):
            self._own(stmt_or_out, text)
            stmt_id = stmt_or_out.id
        elif isinstance(stmt_or_out, Loop):
            iname = self._loop(stmt_or_out, text)
            if iname not in self._reductions:
                raise ValueError(
                    f"{text}: {stmt_or_out!r} is not a reduction binder loop"
                )
            key = self._reductions[iname]
            if key in self._nested_in:
                raise ValueError(
                    f"{text}: {stmt_or_out!r} belongs to a nested reduction; "
                    "only outermost reduce_sum statements can be expanded"
                )
            stmt_id = key.rsplit(":", 1)[0]
        elif isinstance(stmt_or_out, Array | Kept):
            array = self._array(stmt_or_out, text)
            candidates = [
                s
                for s in self._term.stmts
                if s.assignee.array == array
                and (
                    (isinstance(s.expr, Reduction) and s.expr.op == "sum")
                    or (
                        isinstance(s.expr, prim.Sum)
                        and len(s.expr.children) == 2
                        and any(
                            isinstance(c, Reduction) and c.op == "sum"
                            for c in s.expr.children
                        )
                    )
                )
            ]
            if not candidates:
                raise ValueError(
                    f"{text}: no statement writing {stmt_or_out!r} has a "
                    "top-level reduce_sum(...)"
                )
            if len(candidates) > 1:
                raise ValueError(
                    f"{text}: multiple statements write {stmt_or_out!r} with "
                    "reduce_sum(...); pass a statement handle such as "
                    f"{stmt_or_out!r}.writes[0]"
                )
            stmt_id = candidates[0].id
        else:
            raise TypeError(
                f"{text}: expected an output array, statement, or reduction "
                f"loop handle, not {stmt_or_out!r}"
            )

        stmt = self._term.stmt(stmt_id)
        inner_loops: tuple[str, ...] | None = None
        binders: tuple[str, ...] | None = None
        if over is not None:
            raw_over = tuple(over) if isinstance(over, tuple | list) else (over,)
            if not raw_over:
                raise ValueError(f"{text}: over= cannot be empty")
            resolved_over = tuple(self._loop(h, text) for h in raw_over)
            in_stmt = [n for n in resolved_over if n in stmt.inames]
            in_red = [
                n
                for n in resolved_over
                if self._reductions.get(n) == f"{stmt_id}:0"
            ]
            if len(in_stmt) == len(resolved_over):
                inner_loops = resolved_over
            elif len(in_red) == len(resolved_over):
                # Map lowered reduction inames back to term reduction binder names.
                red_map: dict[str, str] = {}
                key0 = f"{stmt_id}:0"
                lowered_names = self._lowering.reduction_inames.get(key0)
                red_node = (
                    stmt.expr
                    if isinstance(stmt.expr, Reduction)
                    else next(
                        c
                        for c in stmt.expr.children
                        if isinstance(c, Reduction) and c.op == "sum"
                    )
                )
                if lowered_names is not None:
                    for orig, low in zip(
                        red_node.inames, lowered_names, strict=True
                    ):
                        red_map[low] = orig
                binders = tuple(red_map.get(n, n) for n in resolved_over)
            else:
                raise ValueError(
                    f"{text}: over= must name either statement loops of "
                    f"{self._stmt_shown(stmt_id)} or reduction binders of its "
                    "reduce_sum, not a mix or unrelated loops"
                )

        expanded = expand_reduction_term(
            self._term,
            stmt_id,
            inner_loops=inner_loops,
            binders=binders,
        )

        # Apply the exactness gate when expanding reassociates floating-point sums.
        if expanded.reassociates and not expanded.is_integer:
            if expanded.exactness == "exact":
                shown = self._shown_array(expanded.array)
                message = (
                    f"{text} illegal: expanding the reduction into {shown} "
                    "changes its accumulation order, which reassociates an "
                    "exact reduction"
                )
                raise IllegalCast(
                    message,
                    witness=None,
                    fact=self._fact(
                        "exactness",
                        f"the accumulation into {shown} may be reassociated",
                        status="refuted",
                        witness=None,
                        detail=f"the accumulation into {expanded.array} is exact",
                        step=recipe,
                        reason=message,
                        about=expanded.array,
                    ),
                )

        out = self._from_term(expanded.after, text, recipe)
        before = self
        if expanded.held is not None:
            # Two steps: the sum stored on its own, and then written out.
            before = self._from_term(expanded.held, text, recipe)
            self._source_order_kept(
                before,
                [
                    (stmt_id if s.id == expanded.stmt_id else s.id,
                     tuple(range(len(s.inames))))
                    for s in expanded.held.stmts
                ],
                text,
                recipe,
            )
        out._facts = (
            *out._facts,
            before._source_order_kept(out, expanded.origins, text, recipe),
        )
        valid_names = set(out._order) | set(out._reductions)
        for key, names in self._loops.items():
            if isinstance(names, tuple) and names and all(
                n in valid_names for n in names
            ):
                out._loops.setdefault(key, names)
        aliases = (
            *self.__dict__.get("_expanded_aliases", ()),
            *expanded.aliased_binders,
        )
        out._expanded_aliases = aliases
        for orig_binder, loop_name in aliases:
            if loop_name in out._order:
                out._loops.setdefault((orig_binder, None, ()), (loop_name,))
        for loop_name in out._order:
            if loop_name not in self._order:
                out._loops.setdefault((None, loop_name, ()), (loop_name,))
        if expanded.reassociates and not expanded.is_integer:
            if expanded.array not in out._reassoc:
                out._reassoc = frozenset((*out._reassoc, expanded.array))
                shown = self._shown_array(expanded.array)
                out._facts = (
                    *out._facts,
                    out._fact(
                        "exactness",
                        f"the accumulation into {shown} is reassociated by "
                        f"{text}, so its result is compared at 'reassoc'",
                        status="decided",
                        witness=None,
                        detail=f"exactness of {expanded.array} lowered to reassoc",
                        step=recipe,
                        about=expanded.array,
                    ),
                )
        return out

    def cache_local(
        self,
        handle: Any,
        *,
        at: Any = None,
        axes: Any = None,
        name: str | None = None,
        placement: Any = None,
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        """Cache ``handle`` in OpenCL ``__local`` memory scoped to ``at``."""
        return self._cache(
            handle, "local", at=at, axes=axes, name=name, placement=placement, pad=pad
        )

    def cache_private(
        self,
        handle: Any,
        *,
        at: Any = None,
        axes: Any = None,
        name: str | None = None,
        placement: Any = None,
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        """Cache ``handle`` in per-work-item / thread-private memory scoped to ``a..."""
        return self._cache(
            handle, "private", at=at, axes=axes, name=name, placement=placement, pad=pad
        )

    def _fresh_cache_name(self, stem: str) -> str:
        taken = {
            *(n for n, _ in self._term.params),
            *(n for n, _ in self._term.temporaries),
            *self._term.sizes,
            *(n for n, _ in self._term.reflected),
            *vars(self),
            *dir(type(self)),
        }
        candidate = stem
        suffix = 0
        while (
            not candidate.isidentifier()
            or candidate.startswith("_")
            or candidate in taken
        ):
            candidate = f"{stem}_{suffix}"
            suffix += 1
        return candidate

    def _cache(
        self,
        handle: Any,
        memory: str,
        *,
        at: Any = None,
        axes: Any = None,
        name: str | None = None,
        placement: Any = None,
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        from loopty.ir.term import _expr_var_names
        from loopty.ir.trace import accesses_in
        from loopty.schedule.precompute import Part, statement_of
        from loopty.schedule.storage import UnsupportedStoragePlan

        method = "cache_local" if memory == "local" else "cache_private"
        text = f"{method}({handle!r})"
        if memory == "local":
            if self._target not in _GPU_TARGETS:
                raise UnsupportedStoragePlan(
                    "work-group local storage requires OpenCL or CUDA"
                )
            if any(
                (_grid_axis(tag, lname) or "").startswith("l.")
                for lname, tag in self._tags.items()
            ):
                raise UnsupportedStoragePlan(
                    "place the scratchpad before mapping work items"
                )
        if name is not None and (not isinstance(name, str) or not name.isidentifier()):
            raise ValueError(f"{text}: name must be a Python identifier")

        at_tuple: tuple[Any, ...] = (
            ()
            if at is None
            else (at,)
            if isinstance(at, Loop)
            else tuple(at)
        )

        # Case A1: Part handle -> ergonomic wrapper over storage() + materialize().
        if isinstance(handle, Part):
            if handle.schedule is not self:
                raise ValueError(
                    "the part belongs to a different schedule snapshot; take it "
                    "again with schedule.part(...)"
                )
            if axes is not None:
                raise ValueError(
                    f"{text}: axes= is already specified by the Part's over="
                )
            arr_hint = self._part_array(handle.where, text)
            stage_name = name or self._fresh_cache_name(f"{arr_hint}_{memory}")
            token = _REPLAYED_AT.set(_called_at())
            try:
                plan = self.storage(handle)
                if (
                    isinstance(handle.where, Expression)
                    and handle.where.function is None
                    and handle.where.reading.name in dict(self._term.params)
                ):
                    src = plan.stage(
                        name=self._fresh_cache_name(f"{stage_name}_src"),
                        memory="global",
                    )
                    plan.stage(
                        name=stage_name,
                        source=src,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                else:
                    plan.stage(
                        name=stage_name,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                return self.materialize(plan)
            finally:
                _REPLAYED_AT.reset(token)

        # Case A2: Intermediate / program-local array -> fuse at= + materialize.
        if isinstance(handle, Array | Kept):
            arr_name = self._array(handle, text)
            if arr_name in dict(self._term.temporaries):
                if axes is not None:
                    raise ValueError(
                        f"{text}: axes= applies when caching a read-only input, "
                        "not an intermediate array"
                    )
                token = _REPLAYED_AT.set(_called_at())
                try:
                    sched = self
                    if len(at_tuple) >= 2:
                        resolved = [sched._loop(h, text) for h in at_tuple]
                        if len(set(resolved)) > 1:
                            sched = sched.fuse(*at_tuple)
                    elif len(at_tuple) == 1:
                        sched._loop(at_tuple[0], text)
                    stage_name = name or sched._fresh_cache_name(
                        f"{arr_name}_{memory}"
                    )
                    plan = sched.storage(handle)
                    plan.stage(
                        name=stage_name, memory=memory, placement=placement, pad=pad
                    )
                    return sched.materialize(plan)
                finally:
                    _REPLAYED_AT.reset(token)

        # Case B: Read-only input Array or Expression (e.g. out.read(M)).
        if not at_tuple:
            raise ValueError(
                f"{text}: caching a read-only input requires at= naming the "
                "enclosing loop(s)"
            )
        at_inames = tuple(self._loop(h, text) for h in at_tuple)
        if isinstance(handle, Expression):
            where = handle
            consumer_array = self._part_array(handle, text)
            input_name = (
                handle.reading.name
                if getattr(handle, "reading", None) is not None
                else consumer_array
            )
            reader_stmt = statement_of(self._term, consumer_array, text, repr(handle))
        elif isinstance(handle, Array):
            input_name = self._array(handle, text)
            written = {s.assignee.array for s in self._term.stmts}
            if input_name in written or input_name not in dict(self._term.params):
                raise ValueError(
                    f"{text}: {handle!r} is written by the kernel; only read-only "
                    "inputs or intermediate arrays can be cached"
                )
            readers = [
                s
                for s in self._term.stmts
                if any(a.array == input_name for a in accesses_in(s.expr))
                and all(an in self._layout.coords.get(s.id, ()) for an in at_inames)
            ]
            if not readers:
                raise ValueError(
                    f"{text}: no statement inside "
                    f"{', '.join(repr(h) for h in at_tuple)} reads {handle!r}"
                )
            if len(readers) > 1:
                raise ValueError(
                    f"{text}: multiple statements read {handle!r} inside "
                    f"{', '.join(repr(h) for h in at_tuple)}; pass an explicit "
                    f"read handle such as <out>.read({handle!r})"
                )
            (reader_stmt,) = readers
            arr_out = reader_stmt.assignee.array
            out_handle = Array(self._handles, (), arr_out, arr_out)
            where = Expression(out_handle, None, handle)
        else:
            raise TypeError(
                f"{text}: expected an array, read expression, or Part handle, "
                f"not {handle!r}"
            )

        # Build over= axes: at_tuple prefix followed by tile axes.
        term_steps = self.__dict__.get("_term_steps", 0)
        use_post_split = False
        if len(self._steps) > term_steps:
            # Check if any at_tuple handle was created by split/running or
            if any(
                isinstance(h, Loop) and (bool(h.part) or h.made is not None)
                for h in at_tuple
            ):
                use_post_split = True
            else:
                writers_of_reader = [
                    s
                    for s in self._term.stmts
                    if s.assignee.array == reader_stmt.assignee.array
                    and s.id != f"{reader_stmt.assignee.array}.zeros"
                ]
                if len(writers_of_reader) > 1:
                    use_post_split = True

        cache_name = name or self._fresh_cache_name(f"{input_name}_{memory}")
        if not use_post_split:
            if axes is not None:
                raw_axes = (
                    (axes,)
                    if isinstance(axes, Loop | Array | Kept)
                    else tuple(axes)
                )
                over_handles = (
                    *at_tuple,
                    *(a for a in raw_axes if a not in at_tuple),
                )
            else:
                used_vars: set[str] = set()
                for acc in accesses_in(reader_stmt.expr):
                    if acc.array == input_name:
                        for ix in acc.indices:
                            used_vars |= _expr_var_names(ix)
                # Order candidate axes by statement loops then reduction binders.
                stmt_red_inames: list[str] = []
                for red, _enc in _reduction_nesting(reader_stmt.expr):
                    for b in red.inames:
                        if b not in stmt_red_inames:
                            stmt_red_inames.append(b)
                at_source_names = {
                    h.binder.name
                    for h in at_tuple
                    if isinstance(h, Loop) and h.binder is not None
                }
                candidate_names = [
                    n
                    for n in (*reader_stmt.inames, *stmt_red_inames)
                    if n in used_vars and n not in at_source_names
                ]
                # Resolve source handles for each candidate loop.
                inner_handles: list[Any] = []
                for cname in candidate_names:
                    try:
                        inner_handles.append(self._handle_of(cname))
                    except ValueError:
                        # Fallback for reduction binders renamed during lowering.
                        low_names = [
                            low
                            for low, key in self._reductions.items()
                            if key.startswith(f"{reader_stmt.id}:")
                        ]
                        matched = None
                        for low in low_names:
                            h = self._handle_of(low)
                            if h.binder is not None and h.binder.name == cname:
                                matched = h
                                break
                        if matched is None:
                            if len(self._steps) > term_steps:
                                use_post_split = True
                                break
                            raise
                        inner_handles.append(matched)
                if not use_post_split:
                    over_handles = (*at_tuple, *inner_handles)

        if use_post_split:
            return self._cache_post_split(
                handle,
                input_name,
                reader_stmt,
                memory,
                at_tuple,
                at_inames,
                axes=axes,
                cache_name=cache_name,
                placement=placement,
                pad=pad,
                text=text,
            )

        token = _REPLAYED_AT.set(_called_at())
        try:
            if term_steps == len(self._steps):
                part = Part(self, where, over_handles, allow_redundant=True)
                plan = self.storage(part)
                if (
                    isinstance(where, Expression)
                    and where.function is None
                    and where.reading.name in dict(self._term.params)
                ):
                    src = plan.stage(
                        name=self._fresh_cache_name(f"{cache_name}_src"),
                        memory="global",
                    )
                    plan.stage(
                        name=cache_name,
                        source=src,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                else:
                    plan.stage(
                        name=cache_name,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                return self.materialize(plan)

            # Cast steps have already been taken (e.g. chaining cache_local calls).
            base = type(self)(
                self._source,
                target=self._target,
                sizes=dict(self._sizes),
                _layouts=dict(self._layouts),
            )
            base = _replaying(
                base, self._steps[:term_steps], self._steps_at[:term_steps]
            )
            staged = base.precompute(
                where,
                over=over_handles,
                name=cache_name,
                _allow_redundant=True,
            )
            staged = _replaying(
                staged, self._steps[term_steps:], self._steps_at[term_steps:]
            )
            kept = getattr(staged, cache_name)
            inner = at_tuple[-1]
            fill = getattr(kept.loops, inner.binder.binder)
            staged = staged.fuse(fill, inner)
            return staged.contract(kept, placement, memory=memory, pad=pad)
        finally:
            _REPLAYED_AT.reset(token)

    def _cache_post_split(
        self,
        handle: Any,
        input_name: str,
        reader_stmt: Any,
        memory: str,
        at_tuple: tuple[Any, ...],
        at_inames: tuple[str, ...],
        *,
        axes: Any,
        cache_name: str,
        placement: Any,
        pad: int | Sequence[int],
        text: str,
    ) -> Schedule:
        """Stage a read-only input tile into local/private memory after split/fuse."""
        from loopy.symbolic import SubstitutionMapper, get_dependencies
        from pymbolic.mapper.substitutor import make_subst_func

        from loopty.ir.term import Access, Binder, Callsite, Stmt
        from loopty.schedule.storage import UnsupportedStoragePlan
        from loopty.verify.isl_bridge import (
            as_isl_set,
            pw_aff_to_expr,
            static_max_of_pw_aff,
        )
        from loopty.verify.window import normalize_pad, placement_of

        if self._kernel is None:
            raise UnsupportedStoragePlan(
                f"{text}: caching a read-only input requires a lowered kernel"
            )
        entry = self._kernel.default_entrypoint
        reader_insn_id = self._lowering.insn_ids.get(reader_stmt.id)
        if reader_insn_id is None or reader_insn_id not in entry.id_to_insn:
            raise ValueError(
                f"{text}: consumer statement {reader_stmt.id} is not in the kernel"
            )
        reader_insn = entry.id_to_insn[reader_insn_id]

        # Scope loops: enclosing loops of reader_stmt up to and including at_inames.
        stmt_coords = self._layout.coords[reader_stmt.id]
        ordered = [n for n in self._order if n in set(stmt_coords)]
        for n in stmt_coords:
            if n not in ordered:
                ordered.append(n)
        at_pos = max(ordered.index(an) for an in at_inames)
        scope_loops = tuple(ordered[: at_pos + 1])
        inner_candidates = set(ordered[at_pos + 1 :]) | set(
            reader_insn.reduction_inames()
        )

        # Find all subscripts of input_name in reader_insn.expression.
        found_subs: list[prim.Subscript] = []

        def _collect_subs(node: Any) -> None:
            if isinstance(node, prim.Subscript):
                if (
                    isinstance(node.aggregate, prim.Variable)
                    and node.aggregate.name == input_name
                ):
                    found_subs.append(node)
                for ix in node.index_tuple:
                    _collect_subs(ix)
                return
            if isinstance(node, lp.Reduction):
                _collect_subs(node.expr)
                return
            if isinstance(node, prim.ExpressionNode):
                for f in dataclasses.fields(node):
                    _collect_subs(getattr(node, f.name))
            elif isinstance(node, tuple | list):
                for item in node:
                    _collect_subs(item)

        _collect_subs(reader_insn.expression)
        if not found_subs:
            raise ValueError(
                f"{text}: instruction {reader_insn_id} does not read {input_name}"
            )
        first_sub = found_subs[0]
        if any(s != first_sub for s in found_subs[1:]):
            raise ValueError(
                f"{text}: {reader_stmt.id} reads {input_name} at multiple distinct "
                "subscripts; stage a single subscript pattern"
            )
        sub_indices = first_sub.index_tuple

        # Determine tile axes in subscript order.
        if axes is not None:
            raw_axes = (
                (axes,)
                if isinstance(axes, Loop | Array | Kept)
                else tuple(axes)
            )
            tile_inames: list[str] = []
            for ax_h in raw_axes:
                ax_name = self._loop(ax_h, text)
                if ax_name not in scope_loops and ax_name not in tile_inames:
                    tile_inames.append(ax_name)
        else:
            tile_inames = []
            for ix in sub_indices:
                deps = get_dependencies(ix)
                for cand in (
                    *ordered[at_pos + 1 :],
                    *sorted(reader_insn.reduction_inames()),
                ):
                    if (
                        cand in deps
                        and cand in inner_candidates
                        and cand not in tile_inames
                    ):
                        tile_inames.append(cand)
        if not tile_inames:
            raise ValueError(
                f"{text}: {input_name} has no varying axes inside "
                f"{', '.join(repr(h) for h in at_tuple)}"
            )

        # Resolve per-axis lower bound (affine in scope_loops), constant extent,
        # and human-readable stem name.
        assumptions = as_isl_set(entry.assumptions)
        scope_set = set(scope_loops)
        axis_lbs: list[Any] = []
        axis_extents: list[int] = []
        axis_local_exprs: list[Any] = []
        axis_stems: list[str] = []
        for v in tile_inames:
            dom_v = as_isl_set(entry.get_inames_domain(v)).coalesce()
            dom_v, assumed = isl.align_two(dom_v, assumptions)
            dom_v = dom_v.intersect_params(assumed).coalesce()
            # Project out any dims that are neither v nor in scope_loops.
            for d_name in list(dom_v.get_var_names(isl.dim_type.set)):
                if d_name != v and d_name not in scope_set:
                    pos = dom_v.find_dim_by_name(isl.dim_type.set, d_name)
                    if pos >= 0:
                        dom_v = dom_v.project_out(isl.dim_type.set, pos, 1)
            # Move scope_loops dims to params so dom_v is 1D over [v].
            for d_name in list(dom_v.get_var_names(isl.dim_type.set)):
                if d_name != v:
                    pos = dom_v.find_dim_by_name(isl.dim_type.set, d_name)
                    if pos >= 0:
                        end = dom_v.dim(isl.dim_type.param)
                        dom_v = dom_v.move_dims(
                            isl.dim_type.param, end, isl.dim_type.set, pos, 1
                        )
            dom_v = dom_v.coalesce()
            lb_pw = dom_v.dim_min(0)
            ub_pw = dom_v.dim_max(0)
            pieces = lb_pw.get_pieces()
            lb_aff: Any = None
            if len(pieces) == 1:
                lb_aff = pieces[0][1]
            else:
                # Choose an affine piece that lower-bounds v with constant width.
                for _pset, aff in pieces:
                    cand_pw = isl.PwAff.from_aff(aff)
                    try:
                        diff_pw = ub_pw.align_params(cand_pw.get_space()).sub(
                            cand_pw.align_params(ub_pw.get_space())
                        )
                        max_d = static_max_of_pw_aff(
                            diff_pw, constants_only=True
                        ).get_constant_val()
                        if max_d.is_int() and int(max_d.to_python()) >= 0:
                            lb_aff = aff
                            break
                    except Exception:
                        continue
            if lb_aff is None:
                raise UnsupportedStoragePlan(
                    f"{text}: cannot determine affine tile origin for axis {v}"
                )
            lb_pw_const = isl.PwAff.from_aff(lb_aff)
            span_pw = ub_pw.align_params(lb_pw_const.get_space()).sub(
                lb_pw_const.align_params(ub_pw.get_space())
            )
            try:
                max_off_val = static_max_of_pw_aff(
                    span_pw, constants_only=True
                ).get_constant_val()
                if not max_off_val.is_int():
                    raise ValueError("non-integer tile extent")
                extent = int(max_off_val.to_python()) + 1
            except Exception as exc:
                raise UnsupportedStoragePlan(
                    f"{text}: tile axis {v} of {input_name} needs a constant "
                    "extent (add schedule.assume(...) for symbolic dimensions)"
                ) from exc
            lb_expr = pw_aff_to_expr(lb_pw_const)
            axis_lbs.append(lb_expr)
            axis_extents.append(extent)
            local_expr = (
                prim.Variable(v)
                if lb_expr == 0
                else prim.Sum((prim.Variable(v), prim.Product((-1, lb_expr))))
            )
            axis_local_exprs.append(local_expr)
            # Determine readable stem name (e.g. 'j' from 'j_inner', 'e' from 'e_0').
            stem = v
            try:
                h_v = self._handle_of(v)
                if h_v.binder is not None:
                    stem = h_v.binder.binder
            except ValueError:
                orig_v = self._iname_origin.get(v, v)
                stem = orig_v.split("_", 1)[0] if "_" in orig_v else orig_v
            if stem in axis_stems:
                stem = f"{stem}_{len(axis_stems)}"
            axis_stems.append(stem)

        extents = tuple(axis_extents)
        norm_pad = normalize_pad(pad, len(extents), text)
        padded_extents = tuple(
            ext + p_val for ext, p_val in zip(extents, norm_pad, strict=True)
        )

        # Create fill inames, root bounding-box domain, temporary, and fill insn.
        vng = entry.get_var_name_generator()
        temp_name = vng(f"{cache_name}_window")
        fill_inames = tuple(vng(f"{cache_name}_{stem}") for stem in axis_stems)
        fill_insn_id = vng(f"{cache_name}_fill")
        fill_stmt_id = fill_insn_id

        fill_box_constraints = " and ".join(
            f"0 <= {fn} < {ext}"
            for fn, ext in zip(fill_inames, extents, strict=True)
        )
        fill_root_dom = isl.BasicSet(
            f"{{ [{', '.join(fill_inames)}] : {fill_box_constraints} }}"
        )

        subst_map = {
            v: (prim.Variable(fn) if lb == 0 else prim.Sum((lb, prim.Variable(fn))))
            for v, lb, fn in zip(tile_inames, axis_lbs, fill_inames, strict=True)
        }
        fill_expr = SubstitutionMapper(make_subst_func(subst_map))(first_sub)

        # Check in-bounds of fill_expr against input array shape; add predicates
        # only when ISL cannot prove the fill is already within bounds.
        fill_preds: list[Any] = []
        inp_arg = entry.arg_dict.get(input_name)
        if inp_arg is not None and isinstance(fill_expr, prim.Subscript):
            arr_shape = inp_arg.shape or ()
            scope_dom = as_isl_set(
                entry.get_inames_domain(frozenset(scope_loops))
            ).coalesce()
            scope_dom, assumed_sc = isl.align_two(scope_dom, assumptions)
            scope_dom = scope_dom.intersect_params(assumed_sc).coalesce()
            # Keep only scope_loops as set dims.
            for d_name in list(scope_dom.get_var_names(isl.dim_type.set)):
                if d_name not in scope_set:
                    pos = scope_dom.find_dim_by_name(isl.dim_type.set, d_name)
                    if pos >= 0:
                        scope_dom = scope_dom.project_out(isl.dim_type.set, pos, 1)
            fill_check_dom = scope_dom.product(
                isl.Set.from_basic_set(fill_root_dom)
            ).unwrap() if False else None
            # Build combined domain over (*scope_loops, *fill_inames)
            sc_names = list(scope_dom.get_var_names(isl.dim_type.set))
            sc_params = list(scope_dom.get_var_names(isl.dim_type.param))
            box_dims = ", ".join([*sc_names, *fill_inames])
            box_aligned = isl.Set(
                f"[{', '.join(sc_params)}] -> {{ [{box_dims}] : "
                f"{fill_box_constraints} }}"
            )
            lifted_sc = scope_dom.add_dims(isl.dim_type.set, len(fill_inames))
            for k_idx, fn in enumerate(fill_inames):
                lifted_sc = lifted_sc.set_dim_name(
                    isl.dim_type.set, len(sc_names) + k_idx, fn
                )
            fill_check_dom = lifted_sc.intersect(
                box_aligned.align_params(lifted_sc.get_space())
            ).coalesce()
            for ax_idx, (f_idx_expr, dim_len) in enumerate(
                zip(fill_expr.index_tuple, arr_shape, strict=False)
            ):
                if dim_len is None:
                    continue
                # Check if 0 <= f_idx_expr < dim_len holds everywhere on fill_check_dom.
                try:
                    from loopty.verify.named import aff_from_expr

                    sp = fill_check_dom.get_space()
                    local_sp = isl.LocalSpace.from_space(sp)
                    idx_aff = aff_from_expr(sp, f_idx_expr)
                    lo_set = idx_aff.ge_set(isl.Aff.zero_on_domain(local_sp))
                    hi_aff = aff_from_expr(sp, dim_len)
                    hi_set = idx_aff.lt_set(hi_aff)
                    inb = lo_set.intersect(hi_set)
                    if not fill_check_dom.is_subset(inb):
                        if not fill_check_dom.is_subset(lo_set):
                            fill_preds.append(prim.Comparison(f_idx_expr, ">=", 0))
                        if not fill_check_dom.is_subset(hi_set):
                            fill_preds.append(prim.Comparison(f_idx_expr, "<", dim_len))
                except Exception:
                    # Non-affine index (e.g. h // GROUP): guaranteed in bounds
                    # when h is in bounds of the kernel.
                    continue

        addr_space = (
            lp.AddressSpace.LOCAL if memory == "local" else lp.AddressSpace.PRIVATE
        )
        temp_dtype = inp_arg.dtype if inp_arg is not None else np.dtype(np.float32)
        new_temp = lp.TemporaryVariable(
            temp_name,
            dtype=temp_dtype,
            shape=padded_extents,
            address_space=addr_space,
        )
        fill_insn = lp.Assignment(
            assignee=prim.Subscript(
                prim.Variable(temp_name),
                tuple(prim.Variable(fn) for fn in fill_inames),
            ),
            expression=fill_expr,
            id=fill_insn_id,
            within_inames=frozenset((*scope_loops, *fill_inames)),
            predicates=frozenset(fill_preds),
        )

        # Rewrite consumer read from input_name[...] to temp_name[local_idx...].
        cached_read = prim.Subscript(
            prim.Variable(temp_name), tuple(axis_local_exprs)
        )

        class _ReplaceSub(SubstitutionMapper):
            def map_subscript(self, expr: Any) -> Any:
                if expr == first_sub:
                    return cached_read
                return super().map_subscript(expr)

        new_reader_expr = _ReplaceSub(make_subst_func({}))(reader_insn.expression)
        new_reader_insn = reader_insn.copy(
            expression=new_reader_expr,
            depends_on=reader_insn.depends_on | frozenset({fill_insn_id}),
        )
        new_insns: list[Any] = []
        for insn in entry.instructions:
            if insn.id == reader_insn_id:
                new_insns.append(fill_insn)
                new_insns.append(new_reader_insn)
            else:
                new_insns.append(insn)
        new_temps = dict(entry.temporary_variables)
        new_temps[temp_name] = new_temp
        new_entry = with_domains(
            entry,
            [*domains_of(entry), fill_root_dom],
            instructions=new_insns,
            temporary_variables=new_temps,
        )
        new_kernel = self._kernel.with_kernel(new_entry)

        # Update Schedule polyhedral layout, instances, reindex, deps, windows, handles.
        fill_coords = (*scope_loops, *fill_inames)
        old_stmt_ids = self._layout.stmt_ids
        new_stmt_ids = (*old_stmt_ids, fill_stmt_id)
        old_order_ids = list(self._layout.ordered_stmt_ids)
        # Place the read-only tile fill at the beginning of the scope_loops
        scope_prefix = tuple(scope_loops)
        insert_pos = old_order_ids.index(reader_stmt.id)
        for idx_ord, sid_ord in enumerate(old_order_ids):
            cset = set(self._layout.coords[sid_ord])
            ord_loops = tuple(n for n in self._order if n in cset)
            if ord_loops[: len(scope_prefix)] == scope_prefix:
                insert_pos = idx_ord
                break
        old_order_ids.insert(insert_pos, fill_stmt_id)
        new_coords = {**self._layout.coords, fill_stmt_id: fill_coords}
        old_cur_width = self._layout.width
        old_orig_width = self._origin_layout.width
        new_layout = _Layout(
            stmt_ids=new_stmt_ids,
            coords=new_coords,
            order_ids=tuple(old_order_ids),
        )
        new_origin_layout = _Layout(
            stmt_ids=(*self._origin_layout.stmt_ids, fill_stmt_id),
            coords={**self._origin_layout.coords, fill_stmt_id: fill_coords},
            order_ids=tuple(old_order_ids),
        )
        new_cur_width = new_layout.width
        new_orig_width = new_origin_layout.width

        def _widen_set(s: isl.Set, extra: int) -> isl.Set:
            if extra <= 0:
                return s
            base_n = s.dim(isl.dim_type.set)
            out_s = s.add_dims(isl.dim_type.set, extra)
            for k_i in range(extra):
                out_s = out_s.fix_val(
                    isl.dim_type.set, base_n + k_i, isl.Val.zero(s.get_ctx())
                )
            return out_s

        def _widen_map(m: isl.Map, extra_in: int, extra_out: int) -> isl.Map:
            if extra_in <= 0 and extra_out <= 0:
                return m
            out_m = m
            zero = isl.Val.zero(m.get_ctx())
            if extra_in > 0:
                d_n = out_m.dim(isl.dim_type.in_)
                out_m = out_m.add_dims(isl.dim_type.in_, extra_in)
                for k_i in range(extra_in):
                    out_m = out_m.fix_val(isl.dim_type.in_, d_n + k_i, zero)
            if extra_out > 0:
                r_n = out_m.dim(isl.dim_type.out)
                out_m = out_m.add_dims(isl.dim_type.out, extra_out)
                for k_i in range(extra_out):
                    out_m = out_m.fix_val(isl.dim_type.out, r_n + k_i, zero)
            return out_m

        extra_cur = new_cur_width - old_cur_width
        extra_orig = new_orig_width - old_orig_width
        instances = _widen_set(self._instances, extra_cur)
        origin = _widen_set(self._origin, extra_orig)
        reindex = _widen_map(self._reindex, extra_orig, extra_cur)
        before = _widen_map(self._before, extra_orig, extra_orig)

        # Build fill_stmt_id's ISL domain over fill_coords (using scope_loops
        # projection of reader_stmt's current instances).
        reader_idx = self._layout.index(reader_stmt.id)
        reader_set = isl.Set(
            f"{{ [{self._layout.dims('x')}] : s = {reader_idx} }}"
        )
        reader_cur = self._instances.intersect(
            reader_set.align_params(self._instances.get_space())
        ).coalesce()
        r_coords = self._layout.coords[reader_stmt.id]
        params_str = ", ".join(reader_cur.get_var_names(isl.dim_type.param))
        r_src = self._layout.dims("x")
        f_idx = new_layout.index(fill_stmt_id)

        def _embed_fill(target_width: int) -> isl.Set:
            dst_names = [f"y{k}" for k in range(target_width)]
            scope_eqs = [
                f"y{k} = x{r_coords.index(sl)}" for k, sl in enumerate(scope_loops)
            ]
            fill_bnds = [
                f"0 <= y{len(scope_loops) + k} < {ext}"
                for k, ext in enumerate(extents)
            ]
            zero_pad = [
                f"y{k} = 0" for k in range(len(fill_coords), target_width)
            ]
            to_fill = isl.Map(
                f"[{params_str}] -> {{ [{r_src}] -> [s_f, {', '.join(dst_names)}] : "
                f"s = {reader_idx} and s_f = {f_idx} and "
                f"{' and '.join([*scope_eqs, *fill_bnds, *zero_pad])} }}"
            )
            emb = reader_cur.apply(
                to_fill.align_params(reader_cur.get_space())
            ).coalesce()
            for pos_i in range(emb.dim(isl.dim_type.set)):
                emb = emb.set_dim_name(isl.dim_type.set, pos_i, "")
            return emb

        fill_embedded_cur = _embed_fill(new_cur_width).align_params(
            instances.get_space()
        )
        fill_embedded_orig = _embed_fill(new_orig_width).align_params(
            origin.get_space()
        )
        instances = (
            instances.align_params(fill_embedded_cur.get_space())
            .union(fill_embedded_cur)
            .coalesce()
        )
        origin = (
            origin.align_params(fill_embedded_orig.get_space())
            .union(fill_embedded_orig)
            .coalesce()
        )
        # Reindex map for fill_stmt: origin space -> current space (identity on coords).
        orig_dims = new_origin_layout.dims("a")
        common_k = min(new_orig_width, new_cur_width)
        id_eqs = ["s = s_", *(f"a{k} = b{k}" for k in range(common_k))]
        id_eqs += [f"a{k} = 0" for k in range(common_k, new_orig_width)]
        id_eqs += [f"b{k} = 0" for k in range(common_k, new_cur_width)]
        fill_reindex = (
            isl.Map(
                f"[{params_str}] -> {{ [{orig_dims}] -> "
                f"[{new_layout.dims('b', suffix='_')}] : "
                f"s = {f_idx} and {' and '.join(id_eqs)} }}"
            )
            .align_params(fill_embedded_orig.get_space())
            .intersect_domain(fill_embedded_orig)
            .intersect_range(fill_embedded_cur.align_params(fill_embedded_orig.get_space()))
            .coalesce()
        )
        reindex = (
            reindex.align_params(fill_reindex.get_space())
            .union(fill_reindex.align_params(reindex.get_space()))
            .coalesce()
        )

        # Build RAW dependence: fill_stmt_id -> reader_stmt.id (in origin space).
        raw_eqs = [
            f"x{k} = y{r_coords.index(sl)}" for k, sl in enumerate(scope_loops)
        ]
        for k, (v, lb_expr) in enumerate(zip(tile_inames, axis_lbs, strict=True)):
            if v in r_coords and lb_expr == 0:
                raw_eqs.append(f"x{len(scope_loops) + k} = y{r_coords.index(v)}")
        raw_cur = isl.Map(
            f"[{params_str}] -> {{ [{new_layout.dims('x')}] -> "
            f"[{new_layout.dims('y', suffix='_')}] : "
            f"s = {f_idx} and s_ = {reader_idx} and {' and '.join(raw_eqs)} }}"
        )
        raw_cur = (
            raw_cur.align_params(instances.get_space())
            .intersect_domain(fill_embedded_cur)
            .intersect_range(instances)
            .coalesce()
        )
        raw_origin = (
            raw_cur.apply_domain(
                reindex.reverse().align_params(raw_cur.get_space())
            )
            .apply_range(reindex.reverse().align_params(raw_cur.get_space()))
            .coalesce()
        )

        # Build WAR dependence across later iterations of the tile loop
        war_origin: isl.Map | None = None
        if scope_loops:
            div_lvl = len(scope_loops) - 1
            cmp_eqs = [
                f"x{r_coords.index(scope_loops[j])} = y{j}" for j in range(div_lvl)
            ]
            cmp_eqs.append(
                f"x{r_coords.index(scope_loops[div_lvl])} < y{div_lvl}"
            )
            for k, (v, lb_expr) in enumerate(zip(tile_inames, axis_lbs, strict=True)):
                if v in r_coords and lb_expr == 0:
                    cmp_eqs.append(
                        f"y{len(scope_loops) + k} = x{r_coords.index(v)}"
                    )
            piece = isl.Map(
                f"[{params_str}] -> {{ [{new_layout.dims('x')}] -> "
                f"[{new_layout.dims('y', suffix='_')}] : "
                f"s = {reader_idx} and s_ = {f_idx} and {' and '.join(cmp_eqs)} }}"
            )
            piece = (
                piece.align_params(instances.get_space())
                .intersect_domain(instances)
                .intersect_range(fill_embedded_cur)
                .coalesce()
            )
            if not piece.is_empty():
                war_origin = (
                    piece.apply_domain(
                        reindex.reverse().align_params(piece.get_space())
                    )
                    .apply_range(reindex.reverse().align_params(piece.get_space()))
                    .coalesce()
                )

        # Update loop order: insert fill_inames immediately after scope_loops[-1].
        new_order = list(self._order)
        insert_pos = new_order.index(scope_loops[-1]) + 1
        for offset_i, fn in enumerate(fill_inames):
            if fn not in new_order:
                new_order.insert(insert_pos + offset_i, fn)

        # Build placement & Window record.
        at_where = _called_at() or self._kernel_where()
        # Project fill_embedded_cur to a named ISL set over fill_coords for
        # _domains and Stmt metadata.
        unembed_src = new_layout.dims("u")
        unembed_eqs = [
            f"u{k} = {cname}" for k, cname in enumerate(fill_coords)
        ]
        unembed_map = isl.Map(
            f"[{params_str}] -> {{ [{unembed_src}] -> [{', '.join(fill_coords)}] : "
            f"s = {f_idx} and {' and '.join(unembed_eqs)} }}"
        )
        fill_named_dom = fill_embedded_cur.apply(
            unembed_map.align_params(fill_embedded_cur.get_space())
        ).coalesce()
        fill_stmt_stub = Stmt(
            id=fill_stmt_id,
            inames=fill_coords,
            domain=fill_named_dom,
            assignee=Access(
                cache_name, tuple(prim.Variable(fn) for fn in fill_inames)
            ),
            expr=fill_expr,
            kind="assign",
            guard=None,
            where=at_where,
            text=f"{cache_name}[{', '.join(axis_stems)}] = {input_name}[...]",
            spelled=(*scope_loops, *axis_stems),
        )
        p_fn = eval(
            f"lambda {', '.join(axis_stems)}: ({', '.join(axis_stems)},)"
            if len(axis_stems) == 1
            else f"lambda {', '.join(axis_stems)}: ({', '.join(axis_stems)})"
        )
        win_placement = placement_of(
            p_fn, len(axis_stems), cache_name, text, pad=norm_pad
        )
        win = Window(
            array=cache_name,
            placement=win_placement,
            extents=extents,
            producers=(fill_stmt_stub,),
            readers=(reader_stmt,),
            schedule=self,
            steps=self._records,
            private=(memory == "private"),
            scratchpad=(memory == "local"),
            pad=norm_pad,
        )

        # Add RAW/WAR deps.
        widened_deps = [
            dataclasses.replace(
                d, relation=_widen_map(d.relation, extra_orig, extra_orig)
            )
            if extra_orig > 0
            else d
            for d in self._deps
        ]
        raw_dep = _Dep(
            kind="raw",
            array=cache_name,
            source=fill_stmt_id,
            sink=reader_stmt.id,
            source_indices=tuple(prim.Variable(fn) for fn in fill_inames),
            sink_indices=tuple(axis_local_exprs),
            relation=raw_origin,
            window=win_placement,
        )
        widened_deps.append(raw_dep)
        new_total = (
            _widen_map(self._deps_total, extra_orig, extra_orig)
            if self._deps_total is not None
            else None
        )
        new_total = (
            raw_origin
            if new_total is None
            else new_total.align_params(raw_origin.get_space()).union(
                raw_origin.align_params(new_total.get_space())
            ).coalesce()
        )
        if war_origin is not None and not war_origin.is_empty():
            war_dep = _Dep(
                kind="war",
                array=cache_name,
                source=reader_stmt.id,
                sink=fill_stmt_id,
                source_indices=tuple(axis_local_exprs),
                sink_indices=tuple(prim.Variable(fn) for fn in fill_inames),
                relation=war_origin,
                window=win_placement,
            )
            widened_deps.append(war_dep)
            new_total = new_total.align_params(war_origin.get_space()).union(
                war_origin.align_params(new_total.get_space())
            ).coalesce()

        # Expose fill loops via Kept handle schedule.<cache_name>.<stem>.
        extra_binders = tuple(
            Binder(fn, stem, at_where, scope=(cache_name,))
            for fn, stem in zip(fill_inames, axis_stems, strict=True)
        )
        extra_callsite = Callsite((cache_name,), cache_name, at_where)
        new_term = dataclasses.replace(
            self._term,
            binders=(*self._term.binders, *extra_binders),
            callsites=(*self._term.callsites, extra_callsite),
        )
        named = self._source if self._names_from is None else self._names_from
        new_handles = _names_index(named, new_term)
        new_loops = dict(self._loops)
        for binder_obj, fn in zip(extra_binders, fill_inames, strict=True):
            new_loops[(binder_obj, None, ())] = (fn,)

        method = "cache_local" if memory == "local" else "cache_private"
        kwargs: dict[str, Any] = {"at": at_tuple[0] if len(at_tuple) == 1 else at_tuple}
        if axes is not None:
            kwargs["axes"] = axes
        if cache_name is not None:
            kwargs["name"] = cache_name
        if placement is not None:
            kwargs["placement"] = placement
        if pad:
            kwargs["pad"] = pad
        recipe = (method, (handle,), kwargs)

        draft = self._draft()
        draft.coords = new_coords
        draft.order = new_order
        draft.kernel = new_kernel

        other = self._clone()
        other._term = new_term
        other._handles = new_handles
        other._loops = new_loops
        other._layout = new_layout
        other._origin_layout = new_origin_layout
        other._domains = {**self._domains, fill_stmt_id: fill_named_dom}
        other._instances = instances
        other._origin = origin
        other._reindex = reindex
        other._before = before
        other._order = new_order
        other._deps = tuple(widened_deps)
        other._deps_total = new_total
        if extra_orig > 0 and self._updates:
            other._updates = tuple(
                dataclasses.replace(
                    d, relation=_widen_map(d.relation, extra_orig, extra_orig)
                )
                for d in self._updates
            )
        other._windows = {**self._windows, cache_name: win}
        other._lowering = dataclasses.replace(
            self._lowering,
            insn_ids={**self._lowering.insn_ids, fill_stmt_id: fill_insn_id},
        )
        other._cached_inputs = (
            *self.__dict__.get("_cached_inputs", ()),
            cache_name,
        )
        other._kernel = _transformed(
            draft.kernel,
            _with_priority,
            [
                *_codegen_nests(new_layout, draft).values(),
                *_sum_priorities(draft),
            ],
        )
        other._code, other._strides = _stepped(
            other._kernel, draft.order, draft.tags
        )
        if self._target in _GPU_TARGETS:
            other._code = _prepare_opencl_local(other._code)
        storage_fact = self._fact(
            "storage",
            f"{cache_name} stages read-only {input_name} in {memory} memory "
            f"with tile shape {extents} (padded {padded_extents})",
            status="decided",
            witness=None,
            detail=f"read-only input {input_name} copied into {temp_name} inside "
            f"{', '.join(scope_loops)}",
            step=recipe,
            about=cache_name,
        )
        facts: list[Any] = [storage_fact]
        prev_record = self._records[-1] if self._records else None
        record = Step(
            text=text,
            recipe=recipe,
            old=dict(self._layout.coords),
            new=dict(new_coords),
            maps={},
            isl_maps={},
            order=tuple(new_order),
            tags=dict(draft.tags),
            parent=self,
            assumptions=self._assumptions,
            window=win,
            exchange=prev_record.exchange if prev_record is not None else (),
            work=prev_record.work if prev_record is not None else None,
            unordered=frozenset().union(*draft.outside.values()),
        )
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, at_where)
        other._records = (*self._records, record)
        other._facts = (*self._facts, *facts)
        other._buildable_pending = (self, draft, text, recipe, tuple(facts), len(facts))
        other._bind_exchange(unchanged_order_from=self)
        return other

    def precompute(
        self,
        where: Any,
        *,
        over: Any,
        name: Any = None,
        _allow_redundant: bool = False,
    ) -> Schedule:
        """Store a part of what ``where`` stores in a table over ``over``, once."""
        from loopty.schedule.precompute import PrecomputeRows, precompute_term

        kwargs: dict[str, Any] = {"over": over}
        if name is not None:
            kwargs["name"] = name
        if _allow_redundant:
            kwargs["_allow_redundant"] = True
        recipe = ("precompute", (where,), kwargs)
        text = _call_text(recipe)
        array = self._part_array(where, text)
        selector = where if isinstance(where, Expression) else None
        shown = self._shown_array(array)
        self._term_step_refused(text, f"precompute({shown}, ...)")
        items = self._axis_items(over, text)
        names = (
            None
            if name is None
            else (name,)
            if isinstance(name, str)
            else tuple(name)
        )
        at = _called_at()
        done = precompute_term(
            self._term,
            array,
            items,
            names,
            text,
            shown,
            at,
            selector=selector,
            allow_redundant=_allow_redundant,
        )
        out = self._from_term(done.after, text, recipe)
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("precompute", steps, detail, target=False)

        rows = PrecomputeRows(done, self, identifier, at or self._kernel_where())
        out._precomputes = (*out._precomputes, rows)
        return out

    def part(self, where: Any, *, over: Any) -> Any:
        """The part of what ``where`` stores over ``over``, as a value stored nowh..."""
        from loopty.schedule.precompute import Part, precompute_term

        text = _call_text(("part", (where,), {"over": over}))
        array = self._part_array(where, text)
        selector = where if isinstance(where, Expression) else None
        shown = self._shown_array(array)
        items = self._axis_items(over, text)
        precompute_term(self._term, array, items, None, text, shown, selector=selector)
        axes = tuple(over) if isinstance(over, tuple | list) else (over,)
        return Part(self, where, axes)

    @property
    def precomputed(self) -> tuple[Any, ...]:
        """The tables :meth:`precompute` stores, while they are stored."""
        stored = {name for name, _typ in self._term.temporaries}
        return tuple(
            table
            for rows in self.__dict__.get("_precomputes", ())
            for table in getattr(getattr(rows, "done", None), "tables", ())
            if table.name in stored
        )

    def _precomputed(self, handle: Any) -> tuple[Any, Any] | None:
        """The precompute that made the table ``handle`` names, while it is stored."""
        from loopty.schedule.precompute import PrecomputeRows

        if not isinstance(handle, Kept):
            return None
        stored = {name for name, _typ in self._term.temporaries}
        if handle.name not in stored:
            return None
        for rows in self.__dict__.get("_precomputes", ()):
            if not isinstance(rows, PrecomputeRows):
                continue
            for table in rows.tables:
                if table.name == handle.name:
                    return rows, table
        return None

    def _recompute(self, handle: Any, rows: Any, table: Any) -> Schedule:
        """:meth:`substitute` of a table :meth:`precompute` made: the converse step."""
        from loopty.schedule.precompute import RecomputeRows, inline_term

        text = f"substitute({handle!r})"
        recipe = ("substitute", (handle,), {})
        self._term_step_refused(text, text)
        after = inline_term(self._term, (table,))
        out = self._from_term(after, text, recipe)
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("recompute", steps, detail, target=False)

        support = tuple(
            rows.identifier(f"{kind}:{table.name}")
            for kind in ("single-assignment", "definedness", "monotone")
        )
        at = _called_at() or self._kernel_where()
        recomputed = RecomputeRows(
            self._term, after, (table,), text, support, identifier, at
        )
        out._precomputes = (*out._precomputes, recomputed)
        return out

    def tabulate(
        self,
        where: Any,
        function: Any,
        *,
        domain: tuple[float, float],
        degree: int = 10,
        panels: int | None = None,
        within: float | None = None,
    ) -> Schedule:
        """Read ``function`` in what ``where`` stores from a piecewise polynomial..."""
        from loopty.schedule.tabulate import (
            IllegalTabulate,
            TabulateRows,
            function_name,
            reached_from,
            tabulate_term,
        )
        from loopty.verify.tolerance import output_class

        named = function_name(function)
        kwargs: dict[str, Any] = {"domain": tuple(domain), "degree": degree}
        if panels is not None:
            kwargs["panels"] = panels
        if within is not None:
            kwargs["within"] = within
        recipe = ("tabulate", (where, named), kwargs)
        text = _call_text(recipe)
        array = self._array(where, text)
        shown = self._shown_array(array)
        self._term_step_refused(text, f"tabulate({shown}, ...)")
        reached = tuple(
            (name, output_class(self._term, name, self._reassoc, self.rewritten))
            for name in reached_from(self._term, array)
        )
        was = reached[0][1]
        if was == "exact":
            raise IllegalTabulate(
                f"{text}: {shown} is compared exact, bit for bit, and a table "
                "approximates; tabulate is for an output whose class is approx, "
                "as rewrite is"
            )
        exact = [name for name, of in reached[1:] if of == "exact"]
        if exact:
            readers = _joined([self._shown_array(name) for name in exact])
            raise IllegalTabulate(
                f"{text}: {readers} {'reads' if len(exact) == 1 else 'read'} "
                f"{shown} and {'is' if len(exact) == 1 else 'are'} compared exact, "
                "bit for bit, and a table approximates what reaches "
                f"{'it' if len(exact) == 1 else 'them'}; tabulate where every "
                "array the table reaches is approx"
            )
        from loopty.backends.lower import allows_contraction

        at = _called_at()
        done = tabulate_term(
            self._term,
            array,
            named,
            tuple(domain),
            degree,
            panels,
            within,
            text,
            shown,
            contraction=allows_contraction(self._term),
        )
        out = self._from_term(done.after, text, recipe)
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("tabulate", steps, detail, target=False)

        rows = TabulateRows(
            done, identifier, at or self._kernel_where(), was, reached
        )
        out._tabulates = (*out._tabulates, rows)
        return out


    def _bound_name(self) -> str:
        """The name the kernel's file binds this schedule to, or ``""``."""
        fn = getattr(self.__dict__.get("_source"), "fn", None)
        for name, value in list((getattr(fn, "__globals__", None) or {}).items()):
            if value is self and not name.startswith("_"):
                return name
        return ""

    def _kept_path(self, name: str) -> str:
        """``streamed.m``: an array a math step keeps, by the schedule the file na..."""
        rewrites = self.__dict__.get("_rewrites", ())
        kept_names = {kept.name for rows in rewrites for kept in rows.rewritten.kept}
        if name not in kept_names:
            return ""
        fn = getattr(self.__dict__.get("_source"), "fn", None)
        for bound, value in list((getattr(fn, "__globals__", None) or {}).items()):
            if bound.startswith("_") or not isinstance(value, type(self)):
                continue
            steps = value.__dict__.get("_steps", ())
            math = ("rewrite", "split", "running", "offset")
            if not steps or steps[-1][0] not in math:
                continue
            if value.__dict__.get("_source") is not self.__dict__.get("_source"):
                continue
            held = value.__dict__.get("_rewrites", ())
            if any(kept.name == name for rows in held for kept in rows.rewritten.kept):
                return f"{bound}.{name}"
        return ""
