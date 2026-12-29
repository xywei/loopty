"""Precompute, part, recompute, and tabulate methods on Schedule."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.handles import (
    Expression,
    Kept,
)
from loopty.schedule.helpers import (
    _call_text,
    _called_at,
    _joined,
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
class _SchedulePrecomputeMixin:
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
        self._checked_step(
            done.after, text, recipe, by="reading the tables gives the statement back"
        )
        out = rewrites.rescheduled(self, done.after, text, recipe)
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
        self._checked_step(after, text, recipe, by=f"what fills {table.name}")
        out = rewrites.rescheduled(self, after, text, recipe)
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
        self._checked_step(
            done.after, text, recipe, by=f"the error bound of the table of {named}"
        )
        out = rewrites.rescheduled(self, done.after, text, recipe)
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
