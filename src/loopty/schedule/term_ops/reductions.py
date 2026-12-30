"""Streaming running/offset, split_reduce, listing, and expand_reduction methods."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.expr import (
    ADD_TYPES,
)
from loopty.ir.handles import (
    Array,
    Kept,
    Loop,
    Statement,
)
from loopty.schedule.helpers import (
    IllegalCast,
    _call_text,
    _called_at,
)
from loopty.schedule.records import (
    _keep_text,
    _one_first_cell,
    _streaming_shown,
    _streaming_top,
)
from loopty.schedule.term_ops.rewrite import _expansion
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Stmt
    from loopty.schedule import Schedule, rewrites
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    rewrites: Any = _lazy_module("loopty.schedule.rewrites", globals(), "rewrites")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


@declining_methods
class _ScheduleReductionMixin:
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
        out = self._derive_term(after, text, recipe, array, step, kept)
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
        states = {state.name for state in walk.states}
        out = self._derive_term(
            after, text, recipe, walk.array, step, kept, remade=states
        )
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
        states = {state.name for state in walk.states}
        states |= {walk.offset.name} if walk.offset is not None else set()
        states |= {name for name in (walk.weights, walk.rescale) if name is not None}
        merged = zip(
            (*sr.rows, *sr.rest), (*sr.stage2_rows, *sr.stage2_rest), strict=True
        )
        out = self._derive_term(
            after,
            text,
            recipe,
            walk.array,
            step,
            kept,
            remade=states,
            loops=dict(merged),
        )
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
        into: str | None = None,
    ) -> Schedule:
        """Expand a ``reduce_sum`` statement into explicit accumulation loops.

        ``into="acc"`` adds up in an array of that name, ``schedule.acc``, and not in
        the output's own cells. The sum may then stand inside an expression, as in
        ``y[i] = 2 * reduce_sum(...)``; of several, the first is taken.
        """
        from loopty.ir.term import Reduction, expand_reduction_term, plain_sums

        kwargs: dict[str, Any] = {}
        if over is not None:
            kwargs["over"] = over
        if into is not None:
            if not isinstance(into, str) or not into.isidentifier():
                raise ValueError(
                    f"expand_reduction: into= is the name of the new array, such as "
                    f"into='acc', not {into!r}"
                )
            kwargs["into"] = into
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
                    (into is not None and plain_sums(s.expr))
                    or (isinstance(s.expr, Reduction) and s.expr.op == "sum")
                    or (
                        isinstance(s.expr, ADD_TYPES)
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
                lowered_names = (
                    self._lowering.reduction_inames.get(key0)
                    if self._lowering is not None
                    else None
                )
                red_node = (
                    plain_sums(stmt.expr)[0]
                    if into is not None
                    else stmt.expr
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
            into=into,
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

        before = self._term
        if expanded.held is not None:
            # Two steps: the sum stored on its own, and then written out.
            by = "the sum in an array of its own, in the sort it adds in"
            if into is not None:
                by = f"the sum in {into}, an array of its own"
            before = self._checked_step(expanded.held, text, recipe, by=by)
        rewrites.rewritten(
            before,
            expanded.after,
            _expansion(before, expanded, text),
            schedule=self if before is self._term else None,
            recipe=recipe,
        )
        out = rewrites.rescheduled(self, expanded.after, text, recipe)
        out._facts = (*out._facts, out._order_fact(text, recipe))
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

