"""Handle resolution, display formatting, and dynamic attribute lookup on Schedule."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from typing import Any

from loopty.ir.handles import (
    Array,
    Handle,
    Kept,
    Loop,
    _Several,
    statement_names,
)
from loopty.ir.source import Named
from loopty.schedule.helpers import _joined
from loopty.schedule.records import (
    _article,
    _defined_at,
    _Draft,
    _Gone,
    _MadeLoops,
    _term_of,
)
from loopty.verify.isl_reading import declining_methods


@declining_methods
class _ScheduleIntrospectionMixin:
    """Handle ownership, name resolution, and statement/loop display helpers."""

    @property
    def loops(self) -> Any:
        """The loops a map of :meth:`affine` named, by name: ``diamond.loops.a``."""
        return _MadeLoops(self)

    def _loop_names(self, handle: Any, text: str, what: str = "loop") -> tuple:
        """The loops of the kernel a loop handle names now, by the steps so far."""
        if isinstance(handle, _Several):
            if handle.lanes:
                found = [
                    self._loop_names(item, text, what)
                    for item in self._lane_handles(handle)
                ]
                return tuple(dict.fromkeys(itertools.chain.from_iterable(found)))
            raise ValueError(f"{text}: {handle.message}")
        if not isinstance(handle, Loop):
            raise TypeError(self._wanted(handle, text, "loop", what))
        self._own(handle, text)
        key = (handle.binder, handle.made, handle.part)
        found = self._loops.get(key)
        if found is None and handle.sums and not handle.part:
            found = self._array_sums(handle.binder) or None
        if isinstance(found, tuple):
            return found
        if isinstance(found, _Gone):
            raise ValueError(f"{text}: {self._gone_text(handle, found)}")
        # a child of a loop no split made, or of one a step replaced
        for depth in range(len(handle.part) - 1, -1, -1):
            parent = (handle.binder, handle.made, handle.part[:depth])
            above = self._loops.get(parent)
            shown = Loop(self._handles, handle.binder, handle.part[:depth], handle.made)
            if isinstance(above, _Gone):
                raise ValueError(f"{text}: {self._gone_text(shown, above)}")
            if isinstance(above, tuple):
                raise ValueError(
                    f"{text}: {handle!r} is a loop a split of {shown!r} makes, and "
                    f"{shown!r} is not split; split it first, split({shown!r}, ...)"
                )
        if handle.made is not None:
            index = self._handles
            raise ValueError(
                f"{text}: {index.name} has no loop {handle.made}, "
                f"{index.contents(())}, and no map of affine(...) in {self!r} "
                "named one"
            )
        raise ValueError(
            f"{text}: {handle!r} runs no statement of {self._handles.name}, so "
            "it is no loop of its kernel"
        )

    def _lane_handles(self, handle: _Several) -> list[Loop]:
        """The loops over the axis of a ``batch`` that still run something."""
        live = {*self._order, *self._reductions}

        def runs(item: Loop) -> bool:
            whole = self._loops.get((item.binder, item.made, ()))
            if isinstance(whole, _Gone):
                return bool(whole.made)
            return whole is None or not live.isdisjoint(whole)

        return [item for item in handle if runs(item)] or list(handle)

    def _loop(self, handle: Any, text: str, what: str = "loop") -> str:
        """The one loop of the kernel a loop handle names now; see :meth:`_loop_na..."""
        names = self._loop_names(handle, text, what)
        if len(names) > 1 and isinstance(handle, _Several):
            raise ValueError(f"{text}: {handle.message}")
        if len(names) > 1:
            raise ValueError(
                f"{text}: {handle!r} binds a sum that {len(names)} statements "
                "compute, each in a loop of its own, and the step takes one loop"
            )
        return names[0]

    def _array(self, handle: Any, text: str) -> str:
        """The term's array an array handle names: a string is refused naming it."""
        if isinstance(handle, _Several):
            raise ValueError(f"{text}: {handle.message}")
        if isinstance(handle, Kept):
            self._own(handle, text)
            return handle.name
        if not isinstance(handle, Array):
            raise TypeError(self._wanted(handle, text, "array", "array"))
        self._own(handle, text)
        return handle.name

    def _own(self, handle: Handle, text: str) -> None:
        """Refuse a handle of another kernel, naming this schedule's own."""
        root = handle.root
        if root is self._source or _term_of(root) is self._term:
            return
        # Accept handles from the unspecialized origin kernel/program, or from
        # an enclosing LaunchPlan's source program.
        source_origin = getattr(self._source, "_origin", None)
        root_origin = getattr(root, "_origin", None)
        if (
            (source_origin is not None and root is source_origin)
            or (root_origin is not None and root_origin is self._source)
            or (
                source_origin is not None
                and root_origin is not None
                and source_origin is root_origin
            )
        ):
            return
        parent = getattr(self, "_parent_source", None)
        if parent is not None:
            parent_origin = getattr(parent, "_origin", None)
            if (
                root is parent
                or (parent_origin is not None and root is parent_origin)
                or (root_origin is not None and root_origin is parent)
                or (
                    parent_origin is not None
                    and root_origin is not None
                    and parent_origin is root_origin
                )
            ):
                return
        mine = self._handles.name
        suggestion = ""
        if isinstance(handle, Loop) and handle.binder is not None:
            same = [
                Loop(self._handles, binder).path
                for binder in self._handles.binders
                if binder.binder == handle.binder.binder
            ]
            if same:
                suggestion = f"; write {_joined(same, 'or')}"
        elif isinstance(handle, Array):
            same = [
                self._handles.array_path((), name)
                for name in self._handles.root_arrays
                if name == handle.name
            ]
            if same:
                suggestion = f"; write {same[0]}"
        theirs = getattr(root, "__name__", None) or _term_of(root).name
        if theirs == mine:
            # two kernels of one name: a file loaded twice, or a factory's
            theirs = f"another {theirs}{_defined_at(root)}"
            mine = f"the {mine}{_defined_at(self._source)}"
        raise ValueError(
            f"{text}: {handle!r} names something of {theirs}, and this "
            f"schedule is of {mine}: a handle is a path from what is scheduled"
            f"{suggestion}"
        )

    def _wanted(self, value: Any, text: str, kind: str, what: str) -> str:
        """Why ``value`` is refused where a handle of ``kind`` is taken, with one."""
        method = text.split("(", 1)[0]
        if isinstance(value, str):
            found = self._named_like(value, kind)
            example = _joined(found, "or") if found else self._an_example(kind, method)
            given = f"the string {value!r}"
        else:
            found = []
            example = self._an_example(kind, method)
            given = (
                f"the {type(value).__name__.lower()} {value!r}"
                if isinstance(value, Handle)
                else f"{type(value).__name__} {value!r}"
            )
        if not example:
            return f"{method}() takes {_article(what)} {what} handle, not {given}"
        return (
            f"{method}() takes {_article(what)} {what} handle such as {example}, "
            f"not {given}"
        )

    def _named_like(self, name: str, kind: str) -> list[str]:
        """The handles of this schedule a string names: the loops or arrays called..."""
        if kind == "array":
            # the term's own array by that name, or else each call's
            index = self._handles
            if name in index.root_arrays:
                return [index.array_path((), name)]
            out = [
                index.array_path(labels, param)
                for labels, site in index.sites.items()
                for param, _array in site.arrays
                if param == name
            ]
            return list(dict.fromkeys(out))
        out: dict[tuple[str, ...], str] = {}
        for key, names in self._loops.items():
            if not isinstance(names, tuple):
                continue
            binder, made, part = key
            spelled = made if binder is None else binder.binder
            if (
                name in names
                or (not part and spelled == name)
                or (part and name == f"{spelled}_{'_'.join(part)}")
            ):
                # one loop, after a fusion, is named once, as it is printed
                out.setdefault(names, self._shown(names[0]))
        return list(dict.fromkeys(out.values()))

    def _an_example(self, kind: str, method: str = "") -> str:
        """A handle of ``kind`` this schedule has, to name in a refusal."""
        if kind == "array":
            index = self._handles
            names = list(index.root_arrays)
            if method in ("contract", "substitute"):
                made = {name for name, _typ in self._term.temporaries}
                names.sort(key=lambda name: name not in made)
            for name in names:
                return index.array_path((), name)
            return ""
        for key, names in self._loops.items():
            if isinstance(names, tuple):
                return Loop(self._handles, key[0], key[2], key[1]).path
        return ""

    def _gone_text(self, handle: Loop, gone: _Gone) -> str:
        """``split(h, 16) replaced l2p.reconstruct.a by ...``: why a loop is gone."""
        if gone.made:
            made = _joined([repr(child) for child in gone.made])
            return f"{gone.step} replaced {handle!r} by {made}"
        return f"{handle!r} is no loop after {gone.step}: {gone.why}"

    def _shown(self, name: str, loops: Mapping[tuple, Any] | None = None) -> str:
        """A loop of the kernel by its path, as everything printed names it."""
        loops = self._loops if loops is None else loops
        best = None
        for key, names in loops.items():
            if not isinstance(names, tuple) or name not in names:
                continue
            binder, made, part = key
            own = (made if binder is None else binder.name) == name and not part
            if best is None or (own and not best[0]):
                best = (own, key)
        if best is not None:
            key = best[1]
            cache = self.__dict__.get("_path_cache")
            if cache is not None:
                cached = cache.get(key)
                if cached is not None:
                    return cached
                binder, made, part = key
                path = Loop(self._handles, binder, part, made).path
                cache[key] = path
                return path
            binder, made, part = key
            return Loop(self._handles, binder, part, made).path
        for stmt in self._term.stmts:
            if stmt.id.endswith(".zeros") and name in stmt.inames:
                array = stmt.assignee.array
                path = f"{self._handles.array_path((), array)}.zeros"
                if len(stmt.inames) > 1:
                    path += f"[{stmt.inames.index(name)}]"
                return path
        for prefix in ("_outer", "_inner"):
            if name.endswith(prefix):
                return f"{self._shown(name[: -len(prefix)], loops)}.{prefix[1:]}"
        return name

    def _statement_names(self) -> Named:
        """The term's statements as a message names them, by the schedule's paths."""
        return statement_names(self._term, self._handles)

    def _stmt_shown(self, stmt_id: str) -> str:
        """A statement as the source writes it, with its line, or its id."""
        return self._statement_names()(stmt_id)

    def _mapped_shown(self, stmt_id: str) -> str:
        """A statement a map names by its id, with its text: ``S0 (u[t + 1, i] = ...."""
        shown = self._stmt_shown(stmt_id)
        if shown == stmt_id or not shown.endswith(")"):
            return stmt_id
        text, _, where = shown[:-1].rpartition(" (")
        return f"{stmt_id} ({text}, {where})"

    def _stmts_shown(self, stmt_ids: Iterable[str], word: str = "or") -> str:
        """Statements as a reader knows them: by their call, or as written."""
        calls: dict[str, tuple[str, ...]] = {}
        for scope in self._term.scopes:
            for stmt_id in scope.statements:
                calls[stmt_id] = (scope.call,)
        for call in self._term.calls:
            for stmt_id in call.statements:
                calls.setdefault(stmt_id, (*call.within, call.label))
        out: list[str] = []
        for stmt_id in stmt_ids:
            if stmt_id in calls:
                out.append(self._handles.scope_path(calls[stmt_id]))
            else:
                out.append(self._stmt_shown(stmt_id))
        return _joined(list(dict.fromkeys(out)), word)

    def _shown_array(self, name: str) -> str:
        """An array of the term by its path: ``l2p.R``."""
        kept = self._kept_path(name)
        if kept:
            return kept
        if name in self._handles.root_arrays:
            return self._handles.array_path((), name)
        if any(flag == name for flag, _message in self._term.checks):
            return "the check's flag"
        return name

    def _moved_loops(self, draft: _Draft, text: str) -> dict[tuple, Any]:
        """The loops each loop of the source is after a step, from the draft."""
        live = set(draft.order) | set(draft.reductions)
        out: dict[tuple, Any] = {}
        for key, names in self._loops.items():
            if not isinstance(names, tuple):
                out[key] = names
                continue
            binder, made, part = key
            handle = Loop(self._handles, binder, part, made)
            moved = tuple(dict.fromkeys(draft.renamed.get(n, n) for n in names))
            split = [name for name in moved if name in draft.children]
            if split:
                out[key] = _Gone(text, (handle.outer, handle.inner))
                for side, position in (("outer", 0), ("inner", 1)):
                    out[(binder, made, (*part, side))] = tuple(
                        draft.children[name][position] for name in split
                    )
                continue
            kept = tuple(name for name in moved if name in live)
            if kept:
                out[key] = kept
            elif any(name in draft.renamed or name not in live for name in moved):
                replaced = [
                    Loop(self._handles, None, (), name)
                    for name in draft.made
                ]
                out[key] = (
                    _Gone(text, tuple(replaced))
                    if replaced and text.startswith("affine(")
                    else _Gone(text, why="no statement that still runs runs in it")
                )
        for name in draft.made:
            out.setdefault((None, name, ()), (name,))
        return out

    def __getattr__(self, name: str) -> Any:
        """An array a math step kept, and its nest: ``factored.r_pass``, ``.r_pass..."""
        if name.startswith("_"):
            raise AttributeError(name)
        steps = self.__dict__.get("_rewrites", ())
        kept = [kept.name for rows in steps for kept in rows.rewritten.kept]
        term = self.__dict__.get("_term")
        stored = {held for held, _typ in getattr(term, "temporaries", ())}
        kept += [
            table.name
            for rows in self.__dict__.get("_precomputes", ())
            for table in getattr(getattr(rows, "done", None), "tables", ())
            if table.name in stored
        ]
        kept += list(self.__dict__.get("_cached_inputs", ()))
        if term is not None:
            param_and_temp = {n for n, _ in (*term.params, *term.temporaries)}
            seen_kept = set(kept)
            for cs in getattr(term, "callsites", ()):
                if (
                    len(cs.labels) == 1
                    and cs.labels[0] in param_and_temp
                    and cs.labels[0] not in seen_kept
                ):
                    kept.append(cs.labels[0])
                    seen_kept.add(cs.labels[0])
            for stmt in getattr(term, "stmts", ()):
                arr = stmt.assignee.array
                if arr in stored and arr not in seen_kept:
                    kept.append(arr)
                    seen_kept.add(arr)
        if name in kept:
            path = self._kept_path(name)
            shown = path.rsplit(".", 1)[0] if path else self._bound_name()
            return Kept(self.__dict__["_handles"], (name,), name, shown)
        hint = f"; the arrays its math steps keep are {_joined(kept)}" if kept else ""
        raise AttributeError(f"'Schedule' object has no attribute {name!r}{hint}")

