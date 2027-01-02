"""Term rewrite, implement, derivation, and sum-splitting methods on Schedule."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.ir.handles import (
    Array,
    Expression,
    Kept,
    Loop,
    _Several,
    binders_of,
)
from loopty.schedule.helpers import (
    _call_text,
    _called_at,
)
from loopty.schedule.records import (
    _Gone,
    _reduction_nesting_of,
    _streaming_project,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Term
    from loopty.schedule import Schedule, rewrites
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    rewrites: Any = _lazy_module("loopty.schedule.rewrites", globals(), "rewrites")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


def _theorem_names(by: Any) -> str:
    """The claims ``by=`` names, as a record of the step names them."""
    theorems = by if isinstance(by, tuple | list) else (by,)
    return ", ".join(getattr(one, "__name__", str(one)) for one in theorems)


def _expansion(term: Term, expanded: Any, step: str) -> rewrites.Rewrite:
    """What ``expand_reduction`` made of ``term``: a start and the steps of a sum."""
    old = {stmt.id: stmt for stmt in term.stmts}
    if expanded.is_integer:
        law = rewrites.INTEGER
    elif expanded.reassociates:
        law = rewrites.reassociated(f"the sum of {expanded.stmt_id}")
    else:
        law = rewrites.SAME
    origins: dict[str, rewrites.Origin] = {}
    for stmt, (source, places) in zip(
        expanded.after.stmts, expanded.origins, strict=True
    ):
        at = tuple(
            (loop, prim.Variable(stmt.inames[place]))
            for loop, place in zip(old[source].inames, places, strict=True)
        )
        if stmt.id == expanded.zero_id:
            origins[stmt.id] = rewrites.Origin(source, at, part="start")
        elif stmt.id == expanded.stmt_id:
            over = zip(expanded.binders, expanded.expanded_binders, strict=True)
            origins[stmt.id] = rewrites.Origin(
                source,
                at,
                law,
                "step",
                tuple((name, prim.Variable(made)) for name, made in over),
            )
        else:
            origins[stmt.id] = rewrites.Origin(source, at)
    return rewrites.kept(term, expanded.after, step, origins)



@declining_methods
class _ScheduleRewriteMixin:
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
            from loopty.verify.rewriting import structural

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
            from loopty.verify.rewriting import set_aside

            rewritten = dataclasses.replace(
                rewritten, after=set_aside(self._term, rewritten.after)
            )
            self._checked_step(rewritten.after, text, recipe, by=_theorem_names(by))
        else:
            made_by = f"{text}, by {_theorem_names(by)}"
            rewrites.derived(rewritten.after, self._term, made_by)
        out = rewrites.rescheduled(
            self, rewritten.after, text, recipe, names_from=rewritten.into
        )
        if out.__dict__.get("_blocks") is not None:
            out._sums_loops(out._blocks, out.__dict__.get("_walk"))
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("math", steps, detail, target=False)

        rows = Rows(
            rewritten,
            out,
            self._source,
            out._steps_at[-1] or self._kernel_where(),
            identifier,
            out._fact_id("math", steps, "compared"),
        )
        out._rewrites = (*self.__dict__.get("_rewrites", ()), rows)
        return self._kept_within(out, text)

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

    def scale_output(
        self,
        scale: Any = None,
        *,
        output: Any = None,
        axis: Any = None,
        accumulate: bool = False,
        beta: Any = None,
        cast: Any = None,
    ) -> Schedule:
        """Fuse a pointwise post-scale, accumulate, or cast onto an output array."""
        from loopty.schedule.epilogue import scale_output_schedule

        return scale_output_schedule(
            self,
            scale,
            output=output,
            axis=axis,
            accumulate=accumulate,
            beta=beta,
            cast=cast,
        )

    def with_epilogue(
        self,
        epilogue: Any,
        *,
        output: Any = None,
        extra_params: Any = None,
        accumulate: bool = False,
        cast: Any = None,
    ) -> Schedule:
        """Fuse a pointwise callable or ``@kernel`` epilogue into this schedule.

        When to use / Gotchas:
            - Use instead of cloning a ``@kernel`` to bolt on bias adds,
              activations, scaling, casts, or ``y += alpha * out`` accumulation
              (``accumulate=True``) — eliminates intermediate HBM traffic.
            - ``epilogue`` must be pointwise over the target ``output``; for
              multi-kernel reduction chains use :func:`~loopty.fuse_kernels`.

        Example::

            sched = Schedule(matmul, target="c").with_epilogue(
                lambda val, alpha: alpha * val,
                extra_params=("alpha",),
                accumulate=True,
            )

        Evidence:
            ``ISL-decided`` (fused access/domain equivalence checked by ISL;
            ``readback-checked`` on compiled C99).
        """
        from loopty.schedule.epilogue import with_epilogue_schedule

        return with_epilogue_schedule(
            self,
            epilogue,
            output=output,
            extra_params=extra_params,
            accumulate=accumulate,
            cast=cast,
        )

    def with_prologue(
        self,
        input_name: Any,
        prologue: Any = None,
        *,
        extra_params: Any = None,
        cast: Any = None,
    ) -> Schedule:
        """Fuse a pointwise pre-scale / transform / storage-cast view onto an input."""
        from loopty.schedule.epilogue import with_prologue_schedule

        return with_prologue_schedule(
            self,
            input_name,
            prologue,
            extra_params=extra_params,
            cast=cast,
        )

    def _checked_step(
        self,
        after: Term,
        text: str,
        recipe: tuple[str, tuple, dict],
        record: Any = None,
        **said: Any,
    ) -> Term:
        """``after``, checked against this schedule's term as a step says it follows.

        Without a ``record`` the step stores the same values from other
        expressions, and ``said`` is what :func:`rewrites.replaced` asks of it.
        """
        if record is None:
            record = rewrites.replaced(self._term, after, text, **said)
        return rewrites.rewritten(
            self._term, after, record, schedule=self, recipe=recipe
        )

    def _order_fact(
        self,
        text: str,
        recipe: tuple[str, tuple, dict],
        message: str = "",
        witness: Any = None,
    ) -> Any:
        """Whether the term a step left runs the dependences of the one it took."""
        from loopty.verify.obligations import IslOnly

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
                _reduction_nesting_of(stmt.expr)
            ):
                lowered = (
                    self._lowering.reduction_inames.get(
                        f"{stmt.id}:{position}", reduction.inames
                    )
                    if self._lowering is not None
                    else reduction.inames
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

    def _derive_term(
        self,
        after: Term,
        text: str,
        recipe: tuple[str, tuple, dict],
        array: str,
        step: Any,
        kept: tuple[Any, ...] = (),
        **said: Any,
    ) -> Schedule:
        """The schedule built again from the term a derivation step left, rows too."""
        from loopty.schedule.streaming import Derived
        from loopty.verify.rewriting import Rewritten

        self._checked_step(after, text, recipe, by=step.reason, **said)
        out = rewrites.rescheduled(self, after, text, recipe)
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
                _reduction_nesting_of(stmt.expr)
            ):
                lowered = (
                    self._lowering.reduction_inames.get(
                        f"{stmt.id}:{position}", reduction.inames
                    )
                    if self._lowering is not None
                    else reduction.inames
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
            for node in _reduction_nesting_of(stmt.expr)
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
        out = self._derive_term(after, text, recipe, array, step)
        out._blocks = blocks
        out._walk = None
        out._made_by = {blocks.stmt: "split"}
        out._sums_loops(blocks, None)
        return out

