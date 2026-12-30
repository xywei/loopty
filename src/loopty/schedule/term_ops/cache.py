"""OpenCL local/private cache staging methods on Schedule."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.handles import (
    Array,
    Expression,
    Kept,
    Loop,
)
from loopty.schedule.buildable import (
    _GPU_TARGETS,
)
from loopty.schedule.dependences import (
    _grid_axis,
)
from loopty.schedule.helpers import (
    _REPLAYED_AT,
    _called_at,
    _replaying,
)
from loopty.schedule.records import (
    _reduction_nesting_of,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.schedule import Schedule, rewrites
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    rewrites: Any = _lazy_module("loopty.schedule.rewrites", globals(), "rewrites")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


@declining_methods
class _ScheduleCacheMixin:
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
                for red, _enc in _reduction_nesting_of(reader_stmt.expr):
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
            base = self._rebuild(
                self._first_source,
                target=self._target,
                sizes=dict(self._sizes),
                layouts=dict(self._layouts),
                replay_steps=self._steps[:term_steps],
                replay_at=self._steps_at[:term_steps],
                preserve_made_at=True,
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
            out = staged.contract(kept, placement, memory=memory, pad=pad)
            return self._transfer_soundness_to(out)
        finally:
            _REPLAYED_AT.reset(token)

