"""Program composer class and stopped-at-call helper."""

from __future__ import annotations

import dataclasses
from typing import Any

from lanky.prelude import Nat

from loopty.ir.compose.hypotheses import _ComposerHypothesesMixin
from loopty.ir.compose.recorder import (
    _Call,
    _Done,
    _Made,
    _Recorder,
)
from loopty.ir.compose.renaming import _NON_WORD_RE
from loopty.ir.compose.unification import _ComposerUnificationMixin
from loopty.ir.term import ArrType, Fiber, Hypothesis, ScopedTemp, Term


class _Composer(_ComposerUnificationMixin, _ComposerHypothesesMixin):
    """The program's term, built one recorded event at a time."""

    def __init__(self, recorder: _Recorder, program: Any = None) -> None:
        self.recorder = recorder
        self.program = recorder.name
        self.declared = program
        self.owner = {
            "owner": getattr(program, "qualname", recorder.name),
            "module": getattr(program, "module", None),
            "line": getattr(program, "line", None),
        }
        self.citations = {
            t.fact_id: t
            for ev in recorder.events
            if isinstance(ev, _Call)
            for t in ev.uses
        }
        self.postconditions: dict[str, Any] = {}
        self.faithfuls: dict[str, Any] = {}
        self.standings: dict[str, str | None] = {}
        self.preserved: dict[str, Hypothesis] = {}
        self.last_writer: dict[str, str] = {}
        self.read_through: set[str] = set()
        self.deferred: list[str] = []
        self.seen_counts: set[str] = set()
        self.deferred_counts: list[str] = []
        self.stored_counts: dict[str, str] = {}
        self.taken: set[str] = set(recorder.taken)
        self.kinds: dict[str, str] = {}
        self.types: dict[str, Any] = {}
        self.origin: dict[str, str] = {}
        self.sizes: list[str] = []
        self.resolved: dict[str, Any] = {}
        self.layout: dict[str, str | None] = {}
        self.layout_origin: dict[str, str] = {}
        self.slots: list[_Done | tuple[_Made, int]] = []
        self.reflected: list[tuple[str, Any]] = []
        self.made: dict[str, _Made] = {}
        self.kernel_locals: list[str] = []
        self.scoped_temporaries: list[ScopedTemp] = []
        self.writers: dict[str, str] = {}
        self.inherits: list[tuple[str, str]] = []
        self.blocks = 0
        self.fibers: list[Fiber] = []
        self.labels: set[str] = set()
        self.calls: dict[str, int] = {}
        self.tables: dict[str, Any] = {}
        #: What each kernel called requires, in the program's sizes.
        self.size_conditions: list[tuple[Any, str]] = []




# {{{ a program stopped at a call


def stopped_at(term: Term, statement: str) -> tuple[Term, str]:
    """``term``, stopped where it reaches the call ``statement`` is in."""
    scope = next((s for s in term.scopes if statement in s.statements), None)
    ids = set(scope.statements) if scope is not None else {statement}
    start = min(stmt.order[0] for stmt in term.stmts if stmt.id in ids)
    taken = {
        *term.param_names, *term.sizes,
        *(n for n, _ in term.temporaries),
        *(n for n, _ in term.tables),
        *(n for n, _ in term.reflected),
        *(i for stmt in term.stmts for i in stmt.inames),
    }
    base = scope.call if scope is not None else term.name
    flag = _NON_WORD_RE.sub("_", base) + "_refused"
    while flag in taken:
        flag = f"{flag}_"
    stmts = tuple(
        _Composer.guarded(stmt, [flag]) if stmt.order[0] >= start else stmt
        for stmt in term.stmts
    )
    typ = ArrType(axes=(1,), dtype=Nat, ragged=(False,))
    return (
        dataclasses.replace(term, params=(*term.params, (flag, typ)), stmts=stmts),
        flag,
    )


# }}}
