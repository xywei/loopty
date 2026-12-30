"""Loop-nest transformation passes on Schedule (split, tile, reorder, skew, affine)."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from loopty import _lazy_module
from loopty.ir.description import describe, map_text_of
from loopty.ir.handles import Loop, LoopExpression, SizeExpression, _Several
from loopty.schedule.buildable import _detach_independent_params, _hardware_axis
from loopty.schedule.dependences import _zeros_ids
from loopty.schedule.helpers import (
    _REPLAYED_AT,
    IllegalCast,
    _call_text,
    _called_at,
    _dim_names,
)
from loopty.schedule.records import (
    _C_TARGETS,
    _GPU_TARGETS,
    _as_maps,
    _Draft,
    _inherited,
    _is_reserved_name,
    _part,
    _reindexing,
    _taken_loops,
    _transformed,
)
from loopty.schedule.space import _coefficients, _embed, _Layout, _nests
from loopty.schedule.transforms import _check_factor
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.schedule.schedule import Schedule
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


def _check_tail(tail: Any, text: str) -> Literal["guard", "peel"]:
    if tail not in ("guard", "peel"):
        raise ValueError(
            f"{text}: tail must be 'guard' or 'peel', got {tail!r}"
        )
    return tail


@declining_methods
class _ScheduleLoopMixin:
    def unroll(self, loop: Any, factor: int | None = None) -> Schedule:
        """Unroll ``loop`` completely (``factor=None``) or by ``factor``."""
        if isinstance(loop, Mapping):
            raise TypeError("unroll() takes one loop handle")
        if factor is None:
            return self._tag(
                loop, "unr", text=f"unroll({loop!r})", recipe=("unroll", (loop,), {})
            )
        _check_factor(factor)
        token = _REPLAYED_AT.set(_called_at())
        try:
            split_sched = self.split(loop, factor)
            return split_sched.tag(loop.inner, "unr")
        finally:
            _REPLAYED_AT.reset(token)

    def tile_sums(self, loop: Any, width: int) -> Schedule:
        """Run ``width`` iterations of ``loop`` side by side, inside their sums.

        ``tile_sums(k.i, 8)`` keeps the ``reduce_sum`` of each of eight iterations
        in a lane of a small array, ``double y_sum[8]``, and runs the loops of the sum
        around the lanes. Nothing is added up across lanes, and each sum adds its terms
        in the order of the source. It is short for :meth:`expand_reduction` with
        ``into``, :meth:`split`, :meth:`interchange`, :meth:`fuse`, :meth:`contract`
        and :meth:`simd`. Take it before :meth:`parallel`.
        """
        from loopty.schedule.tile_sums import tile_sums

        text = f"tile_sums({loop!r}, {width!r})"
        if isinstance(width, bool) or not isinstance(width, int) or width < 2:
            raise ValueError(
                f"{text}: the width is a number of lanes, 2 or more, such as 8"
            )
        if self._target not in _C_TARGETS:
            raise ValueError(
                f"{text}: the lanes are those of a processor, and this schedule is for "
                f"{self._target!r}. Make it with target='c'"
            )
        token = _REPLAYED_AT.set(_called_at())
        try:
            return tile_sums(self, loop, width, text)
        finally:
            _REPLAYED_AT.reset(token)

    def _last_tile_apart(self, tiles: Any) -> Schedule:
        """Write the code of the last iteration of ``tiles`` on its own.

        The tiles before it are full, so their loops over lanes have a fixed number of
        iterations. It changes how loopy writes the loop, and not what runs.
        """
        from loopty.schedule.buildable import _last_iteration_apart

        text = f"_last_tile_apart({tiles!r})"
        name = self._loop(tiles, text)
        draft = self._draft()
        if draft.kernel is not None:
            apart = _last_iteration_apart(draft.kernel, name)
            if apart is None:
                return self
            draft.kernel = apart
        return self._commit(draft, text, ("_last_tile_apart", (tiles,), {}), cast=False)

    def split(
        self,
        loop: Any,
        factor: int,
        *,
        tail: Literal["guard", "peel"] = "guard",
        **names: Any,
    ) -> Schedule:
        """Split a loop by ``factor`` into two: ``loop.outer`` and ``loop.inner``.

        ``tail="guard"`` (default) guards the inner tile loop against the
        domain bound. ``tail="peel"`` splits off the final partial tile so the
        main bulk loop runs unguarded full tiles of width ``factor`` followed
        by a peeled remainder loop.
        """
        if names:
            shown = (
                [repr(loop)]
                if isinstance(loop, Loop)
                else self._named_like(loop, "loop")
                if isinstance(loop, str)
                else []
            )
            path = shown[0] if len(shown) == 1 else "loop"
            given = ", ".join(f"{name}=" for name in names)
            raise TypeError(
                f"split() takes no {given}: the loops a split makes are the "
                f"handle's, {path}.outer and {path}.inner"
            )
        _check_tail(tail, f"split({loop!r}, {factor}, tail={tail!r})")
        if isinstance(loop, Loop) and loop.sums and not loop.part:
            if tail == "peel":
                raise ValueError(
                    f"split({loop!r}, {factor}, tail='peel'): tail='peel' applies to "
                    "statement loops, not split_sums over a reduction handle"
                )
            return self._split_sums(loop, factor)
        if isinstance(loop, _Several) and loop.lanes:
            out = self
            for one in self._lane_handles(loop):
                out = out.split(one, factor, tail=tail)
            return out
        text = (
            f"split({loop!r}, {factor}, tail='peel')"
            if tail == "peel"
            else f"split({loop!r}, {factor})"
        )
        recipe: tuple[str, tuple, dict[str, Any]] = (
            ("split", (loop, factor), {"tail": "peel"})
            if tail == "peel"
            else ("split", (loop, factor), {})
        )
        iname = self._loop(loop, text)
        inner = f"{iname}_inner"
        outer = f"{iname}_outer"
        self._refuse_tagged(
            (iname,), text, "split it before tagging the loops it makes"
        )
        if iname in self._reductions:
            return self._split_reduction(
                iname, factor, inner, outer, text, recipe, tail=tail
            )
        _check_factor(factor)
        mapping = _reindexing(
            (iname,),
            (outer, inner),
            [f"a0 = {factor} * b0 + b1", f"0 <= b1 < {factor}"],
        )
        shared = self._move_visible_zeros(
            mapping, text, recipe, {iname: (outer, inner)}
        )
        if shared is not None:
            if tail == "peel":
                return shared._last_tile_apart(loop.outer)
            return shared
        draft = self._draft()
        self._check_new_names(draft, (outer, inner), (iname,), text)
        self._reindex_into(draft, mapping, text)
        position = draft.order.index(iname)
        draft.order[position : position + 1] = [outer, inner]
        draft.children[iname] = (outer, inner)
        if draft.kernel is not None:
            draft.kernel = _transformed(
                draft.kernel,
                lp.split_iname,
                iname,
                factor,
                inner_iname=inner,
                outer_iname=outer,
            )
            if tail == "peel":
                from loopty.schedule.buildable import _last_iteration_apart

                apart = _last_iteration_apart(draft.kernel, outer)
                if apart is not None:
                    draft.kernel = apart
        return self._commit(draft, text, recipe)

    def _reindex_into(
        self,
        draft: _Draft,
        mapping: isl.Map,
        text: str,
        pieces: Mapping[str, isl.Map] | None = None,
        *,
        fusion: bool = False,
    ) -> None:
        """Record ``mapping`` as the draft's reindexing, and rename its loops."""
        inputs = _dim_names(mapping, isl.dim_type.in_)
        outputs = _dim_names(mapping, isl.dim_type.out)
        if pieces is not None:
            inputs = _taken_loops(pieces.values(), draft.order)
            self._check_pieces(draft, pieces, inputs, outputs, text, fusion=fusion)
        if not inputs:
            raise ValueError(f"{text}: the map names no loop to replace")
        every = [mapping] if pieces is None else list(pieces.values())
        for piece in every:
            for side, kind in (
                ("input", isl.dim_type.in_),
                ("output", isl.dim_type.out),
            ):
                names = _dim_names(piece, kind)
                doubled = sorted({name for name in names if names.count(name) > 1})
                if doubled:
                    raise ValueError(
                        f"{text}: {', '.join(doubled)} is named twice among the "
                        f"map's {side}s"
                    )
        folded = [name for name in inputs if name in draft.reductions]
        if folded:
            raise ValueError(
                f"{text}: {', '.join(folded)} is the loop of a reduction, which "
                "runs inside one statement instance and has no instances to "
                "rename; split it instead"
            )
        unknown = [name for name in inputs if name not in draft.order]
        if unknown:
            raise ValueError(
                f"{text}: not loops of {self._term.name}: {', '.join(unknown)}"
            )
        self._check_new_names(draft, outputs, inputs, text)
        foreign = sorted(
            {
                name
                for piece in every
                for name in piece.get_var_names(isl.dim_type.param)
            }
            - set(self._params)
            - set(self._term.sizes)
        )
        if foreign:
            raise ValueError(
                f"{text}: the map's parameters {', '.join(foreign)} are not "
                f"sizes of {self._term.name}"
            )
        mappings: dict[str, isl.Map] = {}
        for stmt_id, coords in list(draft.coords.items()):
            inside = [name for name in inputs if name in coords]
            if not inside or stmt_id in self._gone:
                # A statement a substitution took out has no instances, and
                # keeps the loops it had, which are no loops of the kernel.
                continue
            own = mapping if pieces is None else pieces[stmt_id]
            own_inputs = _dim_names(own, isl.dim_type.in_)
            if (pieces is None or fusion) and len(inside) != len(own_inputs):
                # A preceding fusion may have put a third call in just the
                # outer loops. Move its instances along those coordinates.
                part = _part(own, inside)
                if part is None:
                    outside = [name for name in own_inputs if name not in coords]
                    raise ValueError(
                        f"{text}: {self._stmt_shown(stmt_id)} runs in "
                        f"{', '.join(inside)} but not in {', '.join(outside)}, "
                        "and the map mixes them, so it has no part that moves "
                        "the loops of that statement alone"
                    )
                own = part
            first = min(coords.index(name) for name in inside)
            kept = [name for name in coords if name not in inside]
            new = _dim_names(own, isl.dim_type.out)
            draft.coords[stmt_id] = (*kept[:first], *new, *kept[first:])
            mappings[stmt_id] = own
        for name, placed in list(draft.outside.items()):
            # A loop a sum runs outside of is replaced by the loops that
            # replace it, and the sum runs outside those.
            if placed & set(inputs):
                draft.outside[name] = (placed - set(inputs)) | set(outputs)
        dependent = draft.data_dependent & set(inputs)
        if dependent:
            inherited = {name: set() for name in outputs}
            for piece in every:
                for name, olds in _inherited(piece).items():
                    inherited[name] |= olds
            draft.data_dependent -= set(inputs)
            draft.data_dependent |= {
                name for name in outputs if inherited[name] & dependent
            }
        draft.mappings = mappings

    def _check_pieces(
        self,
        draft: _Draft,
        pieces: Mapping[str, isl.Map],
        inputs: Sequence[str],
        outputs: Sequence[str],
        text: str,
        *,
        fusion: bool,
    ) -> None:
        """Refuse maps per statement that the statements' loops cannot take."""
        unknown = sorted(set(pieces) - set(draft.coords))
        if unknown:
            verb = "is not a statement" if len(unknown) == 1 else "are not statements"
            raise ValueError(
                f"{text}: {', '.join(unknown)} {verb} of {self._term.name}"
            )
        gone = sorted(set(pieces) & self._gone)
        if gone:
            raise ValueError(
                f"{text}: {', '.join(gone)} runs no more: a substitution took it "
                "out of the kernel"
            )
        first = next(iter(pieces))
        first_ins = _dim_names(pieces[first], isl.dim_type.in_)
        taken: dict[str, tuple[str, tuple[str, ...]]] = {}
        for stmt_id, piece in pieces.items():
            ins = _dim_names(piece, isl.dim_type.in_)
            outs = _dim_names(piece, isl.dim_type.out)
            shared = next((taken[name] for name in ins if name in taken), None)
            if outs != tuple(outputs) or (shared is not None and shared[1] != ins):
                other, other_ins = shared if shared is not None else (first, first_ins)
                other_outs = _dim_names(pieces[other], isl.dim_type.out)
                why = (
                    "the statements of one loop share their loops in the kernel, "
                    "so their maps have to take the same loops to the same new "
                    "ones"
                    if set(ins) & set(other_ins)
                    else "the statements the maps fuse share the loops the maps "
                    "make, so their maps have to make the same new ones"
                )
                raise ValueError(
                    f"{text}: the map of {self._mapped_shown(stmt_id)} takes "
                    f"[{', '.join(ins)}] to [{', '.join(outs)}] and the map of "
                    f"{self._mapped_shown(other)} takes [{', '.join(other_ins)}] "
                    f"to [{', '.join(other_outs)}]; {why}"
                )
            for name in ins:
                taken.setdefault(name, (stmt_id, ins))
        for stmt_id, coords in draft.coords.items():
            if stmt_id in self._gone:
                continue
            inside = [name for name in inputs if name in coords]
            piece = pieces.get(stmt_id)
            ins = () if piece is None else _dim_names(piece, isl.dim_type.in_)
            if not inside:
                if piece is not None:
                    raise ValueError(
                        f"{text}: {self._mapped_shown(stmt_id)} does not run in "
                        f"{', '.join(ins)}, so its map has no loop of it to move"
                    )
                continue
            if piece is None:
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(inside)} and is given no map; with a map per "
                    "statement, every statement in the loops the maps name "
                    "needs one"
                )
            outside = [name for name in ins if name not in coords]
            if outside and not fusion:
                mine = [name for name in ins if name in coords]
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(mine)} but not in {', '.join(outside)}, and a "
                    "map per statement moves statements that run in every loop "
                    "it names"
                )
            extra = [name for name in inside if name not in ins]
            if extra:
                owner = taken[extra[0]][0]
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(extra)} as well, which the map of "
                    f"{self._mapped_shown(owner)} moves and its own does not; a "
                    "statement's map moves every loop of the step it runs in"
                )

    def _check_new_names(
        self,
        draft: _Draft,
        names: Sequence[str],
        replaced: Sequence[str],
        text: str,
    ) -> None:
        """Refuse a new loop name that generated code cannot use as one."""
        extra_vars: set[str] = set()
        if self._lowering is not None:
            entry = self._lowering.kernel.default_entrypoint
            extra_vars = set(entry.all_variable_names()) - set(entry.all_inames())
        else:
            extra_vars = {name for name, _ in self._term.temporaries}
        taken = (
            set(draft.order)
            | set(draft.reductions)
            | set(self._params)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
            | extra_vars
        ) - set(replaced)
        for name in names:
            if not name.isidentifier() or _is_reserved_name(name):
                raise ValueError(
                    f"{text}: {name!r} cannot name a loop in generated code"
                )
            if name in taken:
                raise ValueError(
                    f"{text}: the new loop {name!r} would share its name with "
                    f"a loop, a size, an array or another name of "
                    f"{self._term.name}"
                )

    def _refuse_tagged(self, inames: Sequence[str], text: str, fix: str) -> None:
        """Refuse a step that replaces a loop carrying a tag, naming ``fix``."""
        tagged = [name for name in inames if name in self._tags]
        if not tagged:
            return
        carried = " and ".join(
            f"{self._shown(name)} carries the tag {self._tags[name]!r}"
            for name in tagged
        )
        raise ValueError(f"{text}: {carried}; {fix}")

    def _split_reduction(
        self,
        iname: str,
        factor: int,
        inner: str,
        outer: str,
        text: str,
        recipe: tuple[str, tuple, dict],
        *,
        tail: Literal["guard", "peel"] = "guard",
    ) -> Schedule:
        """Split a reduction iname: the instances are untouched, the sum is not."""
        _check_factor(factor)
        draft = self._draft()
        self._check_new_names(draft, (outer, inner), (iname,), text)
        draft.children[iname] = (outer, inner)
        key = draft.reductions.pop(iname)
        draft.reductions[inner] = key
        draft.reductions[outer] = key
        position = draft.sums[key].index(iname)
        draft.sums[key] = (
            *draft.sums[key][:position],
            outer,
            inner,
            *draft.sums[key][position + 1 :],
        )
        if iname in draft.outside:
            placed = draft.outside.pop(iname)
            draft.outside[outer] = draft.outside[inner] = placed
        if iname in draft.data_dependent:
            draft.data_dependent.discard(iname)
            draft.data_dependent.update((inner, outer))
        if draft.kernel is not None:
            draft.kernel = _transformed(
                draft.kernel,
                lp.split_iname,
                iname,
                factor,
                inner_iname=inner,
                outer_iname=outer,
            )
            if tail == "peel":
                from loopty.schedule.buildable import _last_iteration_apart

                apart = _last_iteration_apart(draft.kernel, outer)
                if apart is not None:
                    draft.kernel = apart
        return self._commit(draft, text, recipe)

    def interchange(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Reorder the named loops into the order given: ``interchange(k.b, k.a)``."""
        return self._reorder(loops, "interchange", accumulate=accumulate)

    def reorder(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Ergonomic alias of :meth:`interchange`."""
        return self._reorder(loops, "reorder", accumulate=accumulate)

    def prioritize(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Alias of :meth:`interchange`, in loopy's vocabulary."""
        return self._reorder(loops, "prioritize", accumulate=accumulate)

    def _maybe_expand_for_interchange(
        self, handles: Sequence[Any], inames: Sequence[str], method: str
    ) -> Schedule | None:
        """Expand reductions when ``accumulate=True`` moves a binder outside a loop."""
        keys: list[str] = []
        for pos, iname in enumerate(inames):
            if iname not in self._reductions:
                continue
            key = self._reductions[iname]
            if key in keys or key in self._nested_in:
                continue
            stmt_id = key.rsplit(":", 1)[0]
            nest = [n for n in self._order if n in self._layout.coords[stmt_id]]
            after = [n for n in inames[pos + 1 :] if n in nest]
            seq_after = [
                n
                for n in after
                if not _hardware_axis(self._tags.get(n) or "for")
                and self._tags.get(n) not in ("ilp", "ilp.seq")
            ]
            if seq_after:
                keys.append(key)
        if not keys:
            return None

        token = _REPLAYED_AT.set(_called_at())
        try:
            sched = self
            for key in keys:
                stmt_id = key.rsplit(":", 1)[0]
                nest = [
                    n for n in sched._order if n in sched._layout.coords[stmt_id]
                ]
                red_positions = [
                    i
                    for i, n in enumerate(inames)
                    if sched._reductions.get(n) == key
                ]
                first_red = min(red_positions)
                after = [n for n in inames[first_red + 1 :] if n in nest]
                first = min(nest.index(n) for n in after)
                inner_names = tuple(nest[first:])
                inner_handles = tuple(sched._handle_of(n) for n in inner_names)
                red_handle = handles[first_red]
                sched = sched.expand_reduction(red_handle, over=inner_handles)
            resolved = [
                sched._loop(h, f"{method}(...)")
                for h in handles
            ]
            current = [n for n in sched._order if n in resolved]
            if current != resolved:
                sched = sched._reorder(handles, method, accumulate=False)
            return sched
        finally:
            _REPLAYED_AT.reset(token)

    def _reorder(
        self, handles: Sequence[Any], method: str, *, accumulate: bool = False
    ) -> Schedule:
        if not isinstance(accumulate, bool):
            raise TypeError(f"{method}(): accumulate must be a bool")
        kwargs = {"accumulate": True} if accumulate else {}
        text = (
            _call_text((method, tuple(handles), kwargs))
            if accumulate
            else f"{method}({', '.join(repr(handle) for handle in handles)})"
        )
        recipe = (method, tuple(handles), kwargs)
        inames = [self._loop(handle, text) for handle in handles]
        twice = [name for name in dict.fromkeys(inames) if inames.count(name) > 1]
        if twice:
            raise ValueError(
                f"{text}: {', '.join(self._shown(name) for name in twice)} is "
                "named twice"
            )
        if accumulate:
            expanded = self._maybe_expand_for_interchange(handles, inames, method)
            if expanded is not None:
                return expanded
        loops = [iname for iname in inames if iname in self._order]
        draft = self._draft()
        positions = sorted(draft.order.index(iname) for iname in loops)
        for position, iname in zip(positions, loops, strict=True):
            draft.order[position] = iname
        if len(loops) < len(inames):
            self._place_sums(draft, inames, text, recipe)
        if (
            method == "interchange"
            and draft.order == list(self._order)
            and draft.sums == self._sums
            and draft.outside == self._outside
        ):
            import warnings

            shown = ", ".join(self._shown(name) for name in inames)
            if len(inames) == 2:
                rev = ", ".join(self._shown(name) for name in reversed(inames))
                hint = (
                    f"pass interchange({rev}) to swap them, or use reorder({shown})"
                )
            else:
                hint = (
                    "pass loops in the desired target order to interchange(...), "
                    f"or use reorder({shown}) if keeping the current order is "
                    "intentional"
                )
            warnings.warn(
                f"{text}: loops are already in order ({shown}); {hint}",
                UserWarning,
                stacklevel=4,
            )
        if draft.kernel is not None:
            draft.kernel = _detach_independent_params(draft.kernel, draft.order)
        return self._commit(draft, text, recipe)

    def _place_sums(
        self,
        draft: _Draft,
        inames: Sequence[str],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> None:
        """Record where each loop of a sum in ``inames`` runs; see :meth:`intercha..."""
        show = self._shown
        reordered_keys: set[str] = set()
        for iname in inames:
            if iname not in draft.reductions:
                continue
            key = draft.reductions[iname]
            stmt_id = key.rsplit(":", 1)[0]
            stmt = self._stmt_shown(stmt_id)
            binders = ", ".join(show(name) for name in draft.sums[key])
            if key in draft.nested_in:
                raise ValueError(
                    f"{text}: {show(iname)} is a loop of a sum nested in another "
                    f"sum of {stmt}, which runs inside that sum's loops; only "
                    "the loops of an outermost sum are ordered against the "
                    "loops of their statement"
                )
            named = [name for name in inames if draft.reductions.get(name) == key]
            if (
                key not in reordered_keys
                and named != [name for name in draft.sums[key] if name in named]
            ):
                if key not in self._term.integer_accumulations:
                    accumulated, exactness = draft.reduction_info[key]
                    if exactness == "exact":
                        shown_arr = self._shown_array(accumulated)
                        named_text = ", ".join(show(name) for name in named)
                        message = (
                            f"{text} illegal: {named_text} "
                            f"are loops of one sum of {stmt}, which adds its terms "
                            f"outermost first ({binders}); reordering them "
                            f"reassociates an exact reduction into {shown_arr}"
                        )
                        stmt_text = (
                            f"the accumulation into {shown_arr} may be reassociated"
                        )
                        raise IllegalCast(
                            message,
                            witness=None,
                            fact=self._fact(
                                "exactness",
                                stmt_text,
                                status="refuted",
                                witness=None,
                                detail=f"the accumulation into {accumulated} is exact",
                                step=recipe,
                                reason=message,
                                about=accumulated,
                            ),
                        )
                    draft.reassoc.add(accumulated)
                updated = list(draft.sums[key])
                pos = sorted(updated.index(name) for name in named)
                for p, name in zip(pos, named, strict=True):
                    updated[p] = name
                draft.sums[key] = tuple(updated)
                reordered_keys.add(key)
            after = [
                name
                for name in inames[inames.index(iname) + 1 :]
                if name in draft.order
            ]
            nest = [name for name in draft.order if name in draft.coords[stmt_id]]
            foreign = [name for name in after if name not in nest]
            if foreign:
                raise ValueError(
                    f"{text}: {show(iname)} is a loop of the sum over {binders} "
                    f"in {stmt}, which does not run in "
                    f"{', '.join(show(name) for name in foreign)}"
                )
            if after:
                first = min(nest.index(name) for name in after)
                draft.outside[iname] = frozenset(nest[first:])
            else:
                draft.outside.pop(iname, None)
        for key, loops in draft.sums.items():
            for outer, inner in itertools.pairwise(loops):
                missing = draft.outside.get(inner, frozenset()) - draft.outside.get(
                    outer, frozenset()
                )
                if missing:
                    stmt = self._stmt_shown(key.rsplit(":", 1)[0])
                    raise ValueError(
                        f"{text}: {show(inner)} runs inside {show(outer)} in the "
                        f"sum over {', '.join(show(name) for name in loops)} in "
                        f"{stmt}, so it can run outside "
                        f"{', '.join(show(name) for name in sorted(missing))} only "
                        f"where {show(outer)} does; name {show(outer)} first"
                    )

    def tile(
        self,
        first: Any,
        second: Any,
        first_factor: int | None = None,
        second_factor: int | None = None,
        *,
        tail: Literal["guard", "peel"] = "guard",
    ) -> Schedule:
        """Tile one loop (``tile(i, ti)``) or two loops (``tile(i, j, ti, tj)``).

        When to use / Gotchas:
            - Never hand-tile inside ``@kernel``; write the untiled domain and
              call ``tile(...)`` here so ISL proves dependence legality.
            - ``tail="guard"`` (default): keeps one compact loop nest with
              bounds guards inside inner tiles.
            - ``tail="peel"``: splits off remainder loops so bulk tiles run
              with unguarded, constant trip counts (clean AVX/NEON SIMD without
              per-iteration branch masks or cloning a ``_tail`` kernel).
            - Call ``tile`` *before* tagging the generated inner/outer loops
              with ``parallelize`` / ``vectorize``.

        Example::

            sched = Schedule(matmul, target="c").tile(
                matmul.i, matmul.j, 16, 16, tail="peel"
            )

        Evidence:
            ``ISL-decided`` (dependence legality and tile/peel partitioning
            discharged by ISL; ``readback-checked`` on compiled C99).
        """
        _check_tail(tail, f"tile({first!r}, {second!r}, ..., tail={tail!r})")
        if first_factor is None and second_factor is None:
            if isinstance(second, int) and not isinstance(second, bool):
                token = _REPLAYED_AT.set(_called_at())
                try:
                    return self.split(first, second, tail=tail)
                finally:
                    _REPLAYED_AT.reset(token)
            raise TypeError(
                "tile() takes either (loop, factor) for 1D tiling or "
                "(first, second, first_factor, second_factor) for 2D tiling"
            )
        if first_factor is None or second_factor is None:
            raise TypeError(
                "2D tile() requires both first_factor and second_factor"
            )
        text = (
            f"tile({first!r}, {second!r}, {first_factor}, {second_factor}, tail='peel')"
            if tail == "peel"
            else f"tile({first!r}, {second!r}, {first_factor}, {second_factor})"
        )
        recipe: tuple[str, tuple, dict[str, Any]] = (
            ("tile", (first, second, first_factor, second_factor), {"tail": "peel"})
            if tail == "peel"
            else ("tile", (first, second, first_factor, second_factor), {})
        )
        names = [self._loop(first, text), self._loop(second, text)]
        for name in names:
            if name not in self._order:
                raise ValueError(
                    f"{text}: {self._shown(name)} is a loop of a sum, which runs "
                    "inside one instance of its statement; a tiling takes two loops "
                    "of the statements"
                )
        if names[0] == names[1]:
            raise ValueError(
                f"{text}: a tiling needs two different loops, and "
                f"{first!r} and {second!r} are one loop"
            )
        first_name, second_name = names
        for factor in (first_factor, second_factor):
            _check_factor(factor)
        self._refuse_tagged(
            (first_name, second_name),
            text,
            "tile before tagging the loops the tiling makes",
        )
        draft = self._draft()
        outer_first, inner_first = f"{first_name}_outer", f"{first_name}_inner"
        outer_second, inner_second = f"{second_name}_outer", f"{second_name}_inner"
        if self._has_device_zeros():
            mapping = _reindexing(
                (first_name, second_name),
                (outer_first, outer_second, inner_first, inner_second),
                [
                    f"a0 = {first_factor} * b0 + b2",
                    f"0 <= b2 < {first_factor}",
                    f"a1 = {second_factor} * b1 + b3",
                    f"0 <= b3 < {second_factor}",
                ],
            )
            shared = self._move_visible_zeros(
                mapping,
                text,
                recipe,
                {
                    first_name: (outer_first, inner_first),
                    second_name: (outer_second, inner_second),
                },
            )
            if shared is not None:
                if tail == "peel":
                    return shared._last_tile_apart(first.outer)._last_tile_apart(
                        second.outer
                    )
                return shared
        self._reindex_into(
            draft,
            _reindexing(
                (first_name, second_name),
                (outer_first, inner_first, outer_second, inner_second),
                [
                    f"a0 = {first_factor} * b0 + b1",
                    f"0 <= b1 < {first_factor}",
                    f"a1 = {second_factor} * b2 + b3",
                    f"0 <= b3 < {second_factor}",
                ],
            ),
            text,
        )
        for iname, factor, outer, inner in (
            (first_name, first_factor, outer_first, inner_first),
            (second_name, second_factor, outer_second, inner_second),
        ):
            position = draft.order.index(iname)
            draft.order[position : position + 1] = [outer, inner]
            draft.children[iname] = (outer, inner)
            if draft.kernel is not None:
                draft.kernel = _transformed(
                    draft.kernel,
                    lp.split_iname,
                    iname,
                    factor,
                    inner_iname=inner,
                    outer_iname=outer,
                )
                if tail == "peel":
                    from loopty.schedule.buildable import _last_iteration_apart

                    apart = _last_iteration_apart(draft.kernel, outer)
                    if apart is not None:
                        draft.kernel = apart
        wanted = [outer_first, outer_second, inner_first, inner_second]
        positions = sorted(draft.order.index(iname) for iname in wanted)
        for position, iname in zip(positions, wanted, strict=True):
            draft.order[position] = iname
        return self._commit(draft, text, recipe)

    def tile_image(
        self, coordinates: Mapping, factors: Mapping, *, within: Sequence[Loop]
    ) -> Schedule:
        """Tile transformed coordinates and visit each tile in source coordinates."""
        from loopty.schedule.affine_handles import scoped_map

        if not isinstance(coordinates, Mapping) or not isinstance(factors, Mapping):
            raise TypeError("tile_image takes coordinate and tile-size mappings")
        inner = tuple(within)
        coords = {
            k: dict(v) if isinstance(v, Mapping) else v for k, v in coordinates.items()
        }
        sizes = dict(factors)
        text = f"tile_image({coords!r}, {sizes!r}, within={inner!r})"
        names = [self._loop(loop, text) for loop in inner]
        if not names or names != [name for name in self.order if name in names]:
            raise ValueError(f"{text}: within needs distinct loops in nest order")
        if not sizes or any(not isinstance(key, Loop) for key in sizes):
            raise ValueError(f"{text}: tile sizes must name the new tile loops")
        for size in sizes.values():
            if not isinstance(size, int) or isinstance(size, bool):
                raise TypeError(f"{text}: a tile size must be a positive integer")
            _check_factor(size)

        def tiled(axes: Mapping) -> dict:
            if not isinstance(axes, Mapping) or axes.keys() != sizes.keys():
                raise ValueError(f"{text}: each coordinate needs a matching tile size")
            if axes.keys() & set(inner):
                raise ValueError(f"{text}: tile and within coordinates share a name")
            for value in axes.values():
                if isinstance(value, bool) or not isinstance(
                    value, (int, Loop, LoopExpression, SizeExpression)
                ):
                    raise TypeError(f"{text}: a tile coordinate needs an index")
            return {k: axes[k] // size for k, size in sizes.items()} | {
                k: k for k in inner
            }

        if any(isinstance(v, Mapping) for v in coords.values()):
            combined = {key: tiled(axes) for key, axes in coords.items()}
        else:
            combined = tiled(coords)
        recorded, pieces, _, _ = scoped_map(self, combined)
        recipe = ("tile_image", (coords, sizes), {"within": inner})
        return self._moved(recorded, pieces, text, recipe)

    def skew(self, loop: Any, by: Any, factor: int = 1) -> Schedule:
        """Skew a loop by ``factor`` times another, making tiling legal."""
        text = f"skew({loop!r}, by={by!r}" + (
            f", factor={factor})" if factor != 1 else ")"
        )
        recipe = ("skew", (loop,), {"by": by, "factor": factor})
        iname = self._loop(loop, text)
        other = self._loop(by, text)
        for name in (iname, other):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {self._shown(name)} is a loop of a sum, which runs "
                    "inside one instance of its statement; a skew takes loops of "
                    "the statements"
                )
        if iname == other:
            raise ValueError(
                f"{text}: a skew needs two different loops, and {loop!r} and "
                f"{by!r} are one loop"
            )
        draft = self._draft()
        mapping = _reindexing(
            (other, iname), (other, iname), ["b0 = a0", f"b1 = a1 + {factor} * a0"]
        )
        self._reindex_into(draft, mapping, text)
        self._affine_into(draft, mapping)
        return self._commit(draft, text, recipe)

    def affine(self, mapping: Any) -> Schedule:
        """Reindex loops along an injective affine map, checked like every cast."""
        if isinstance(mapping, Mapping):
            from loopty.schedule.affine_handles import scoped_map

            recorded, pieces, text, recipe = scoped_map(self, mapping)
            return self._moved(recorded, pieces, text, ("affine", (recipe,), {}))
        try:
            recorded, pieces = _as_maps(mapping)
        except ValueError as exc:
            hint = self._spelling_hint(mapping)
            if hint is None:
                raise
            raise ValueError(f"{exc}\n{hint}") from exc
        text = f"affine({recorded})"
        if pieces is not None:
            pieces = self._statements_named(pieces)
        return self._moved(recorded, pieces, text, ("affine", (recorded,), {}))

    def _moved(
        self,
        recorded: Any,
        pieces: Mapping[str, isl.Map] | None,
        text: str,
        recipe: tuple[str, tuple, dict],
        renamed: Mapping[str, str] | None = None,
        children: Mapping[str, tuple[str, str]] | None = None,
    ) -> Schedule:
        """The step that moves loops along one map, or a map per statement."""
        mapping = recorded if pieces is None else next(iter(pieces.values()))
        if pieces is None and self._has_device_zeros():
            shared = self._move_visible_zeros(mapping, text, recipe)
            if shared is not None:
                return shared
        draft = self._draft()
        self._reindex_into(draft, mapping, text, pieces, fusion=recipe[0] == "fuse")
        inputs = (
            _dim_names(mapping, isl.dim_type.in_)
            if pieces is None
            else _taken_loops(pieces.values(), draft.order)
        )
        outputs = _dim_names(mapping, isl.dim_type.out)
        tagged = sorted(name for name in inputs if name in draft.tags)
        if tagged:
            raise ValueError(
                f"{text}: {', '.join(self._shown(name) for name in tagged)} "
                "carries a tag; apply the map before tagging the loops it makes"
            )
        if children:
            draft.children.update(children)
        elif renamed is not None:
            draft.renamed.update(renamed)
        else:
            draft.made.extend(name for name in outputs if name not in inputs)
        positions = sorted(draft.order.index(name) for name in inputs)
        if len(outputs) == len(inputs):
            for position, name in zip(positions, outputs, strict=True):
                draft.order[position] = name
        else:
            kept = [name for name in draft.order if name not in inputs]
            first = positions[0]
            draft.order = [*kept[:first], *outputs, *kept[first:]]
        self._affine_into(draft, mapping, pieces)
        if (
            pieces is not None
            and len({_dim_names(piece, isl.dim_type.in_) for piece in pieces.values()})
            > 1
        ):
            if draft.kernel is not None:
                draft.kernel = self._ordered_by_dependences(draft)
        return self._commit(draft, text, recipe)

    def _has_device_zeros(self) -> bool:
        return (
            self._target in _GPU_TARGETS
            and self._kernel is not None
            and bool(set(_zeros_ids(self._term)) - self._gone)
        )

    def _move_visible_zeros(
        self,
        mapping: isl.Map,
        text: str,
        recipe: tuple,
        children: Mapping[str, tuple[str, str]] | None = None,
    ) -> Schedule | None:
        """Apply the same coordinate map to visible padding and its actual writers."""
        if not self._has_device_zeros():
            return None
        entry = self._kernel.default_entrypoint
        inputs = _dim_names(mapping, isl.dim_type.in_)
        description = map_text_of(mapping)
        if description is None:
            return None
        pieces = {}
        for sid, coords in self._layout.coords.items():
            if sid in self._gone or not set(inputs).intersection(coords):
                continue
            if not set(inputs).issubset(coords):
                return None
            pieces[sid] = mapping

        def positions(insn):
            assignee = getattr(insn, "assignee", None)
            if not isinstance(assignee, SUBSCRIPT_TYPES):
                return ()
            index = assignee.index_tuple
            # Require each transformed input loop to appear uniquely as a
            direct: dict[str, list[int]] = {}
            for pos, expr in enumerate(index):
                if isinstance(expr, VAR_TYPES):
                    direct.setdefault(expr.name, []).append(pos)
            slots: list[int] = []
            for inp in inputs:
                found = direct.get(inp)
                if not found or len(found) != 1:
                    return ()
                slots.append(found[0])
            return tuple(slots)

        changed = False
        for sid, array in _zeros_ids(self._term).items():
            if sid in self._gone or sid in pieces:
                continue
            zero = entry.id_to_insn.get(self._lowering.insn_ids[sid])
            if not isinstance(getattr(zero, "assignee", None), SUBSCRIPT_TYPES):
                continue
            writers = [
                insn
                for insn in entry.instructions
                if insn.id != zero.id and array in insn.assignee_var_names()
            ]
            axes = {positions(writer) for writer in writers}
            if len(axes) != 1 or () in axes:
                continue
            slots = axes.pop()
            index = zero.assignee.index_tuple
            if max(slots) >= len(index) or any(
                not isinstance(index[i], VAR_TYPES) for i in slots
            ):
                continue
            own = tuple(index[i].name for i in slots)
            if len(set(own)) != len(own) or not set(own) <= zero.within_inames:
                continue
            piece = mapping
            for k, name in enumerate(own):
                piece = piece.set_dim_name(isl.dim_type.in_, k, name)
            pieces[sid] = describe(piece, dataclasses.replace(description, inputs=own))
            changed = True
        if not changed:
            return None
        try:
            result = self._moved(mapping, pieces, text, recipe, children=children)
        except (IllegalCast, ValueError):
            return None
        return result if result._kernel is not None else None

    def _ordered_by_dependences(self, draft: _Draft) -> Any:
        """The draft's kernel, its statements ordered as the dependences order them."""
        kernel = draft.kernel
        if kernel is None:
            return None
        total = self._deps_total
        statement_of = {insn: stmt for stmt, insn in self._lowering.insn_ids.items()}
        layout = self._origin_layout
        instances = {
            stmt_id: _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            for stmt_id in layout.stmt_ids
        }
        joined: set[frozenset[str]] = set()
        if total is not None:
            for first in layout.stmt_ids:
                for second in layout.stmt_ids:
                    if first == second:
                        continue
                    pairs = total.intersect_domain(
                        instances[first].align_params(total.get_space().domain())
                    ).intersect_range(
                        instances[second].align_params(total.get_space().range())
                    )
                    if not pairs.is_empty():
                        joined.add(frozenset((first, second)))
        current = _Layout(
            stmt_ids=self._layout.stmt_ids,
            coords=dict(draft.coords),
            order_ids=self._layout.order_ids,
        )
        position = _coefficients(
            current.ordered_stmt_ids, _nests(current, draft.order, {})
        )
        entry = kernel.default_entrypoint
        present = {
            statement_of[insn.id]: insn
            for insn in entry.instructions
            if insn.id in statement_of
        }
        touched = {
            stmt_id: (
                set(insn.assignee_var_names()),
                set(insn.assignee_var_names()) | set(insn.read_dependency_names()),
            )
            for stmt_id, insn in present.items()
        }
        insns = []
        for insn in entry.instructions:
            mine = statement_of.get(insn.id)
            if mine is None:
                insns.append(insn)
                continue
            kept = {other for other in insn.depends_on if other not in statement_of}
            free: set[str] = set()
            for theirs, other in present.items():
                if theirs == mine:
                    continue
                if frozenset((mine, theirs)) in joined:
                    if position[theirs] < position[mine]:
                        kept.add(other.id)
                    continue
                writes, reads = touched[mine]
                their_writes, their_reads = touched[theirs]
                if writes & their_reads or their_writes & reads:
                    free.add(other.id)
            insns.append(
                insn.copy(
                    depends_on=frozenset(kept),
                    no_sync_with=frozenset(
                        item for item in insn.no_sync_with if item[0] not in free
                    )
                    | frozenset((other, "any") for other in free),
                )
            )
        return kernel.with_kernel(entry.copy(instructions=insns))
