"""Verification facts, theorem application, and postcondition decisions."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module

if TYPE_CHECKING:
    from lanky.ledger import Fact

    from loopty.ir.term import Term

rules: Any = _lazy_module("loopty.verify.typing", globals(), "rules")
_lanky_ledger: Any = _lazy_module("lanky.ledger", globals(), "_lanky_ledger")
_lanky_terms: Any = _lazy_module("lanky.terms", globals(), "_lanky_terms")


def _verify_substitute(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """Apply capture-avoiding symbolic substitution via ``loopty.verify.hypotheses``."""
    from loopty.verify.hypotheses import substitute

    return substitute(expr, dict(mapping))


def _is_verify_fact_owner(obj: Any) -> bool:
    """Whether ``obj`` is a verified ``Tested`` or ``Upstream`` fact owner."""
    from loopty.verify.tested import Tested
    from loopty.verify.upstream import Upstream

    return isinstance(obj, Tested | Upstream)


class _KernelFactsMixin:
    """Verification fact collection and postcondition methods for ``Kernel``."""

    def facts(self) -> tuple[Fact, ...]:
        """The obligations this kernel owes, from the typing rules."""
        known = self._facts
        if known is not None:
            return known
        if self._is_composition:
            return self._composition_facts()
        if self._non_polyhedral and self.requires_lir_frontend:
            try:
                lowered = self.to_lir()
            except Exception as exc:  # noqa: BLE001 - reported as a fact, not raised
                error = f"{type(exc).__name__}: {exc}"
                self._facts = known = (
                    _lanky_ledger.Fact(
                        id=_lanky_ledger.fact_id(
                            "trace", self.qualname, module=self.module, line=self.line
                        ),
                        kind="trace",
                        statement=f"{self.qualname} can be lowered to LIR",
                        term=None,
                        status=_lanky_ledger.Status.REFUTED,
                        decided_by="lir",
                        provenance={
                            "error": error,
                            "reason": error,
                            "non_polyhedral": True,
                        },
                        where=self.where,
                        owner=self.qualname,
                    ),
                )
                return known
            self._facts = known = (
                _lanky_ledger.Fact(
                    id=_lanky_ledger.fact_id(
                        "non-polyhedral",
                        self.qualname,
                        module=self.module,
                        line=self.line,
                    ),
                    kind="non-polyhedral",
                    statement=(
                        f"{self.qualname} explicitly opted in via "
                        "@kernel(non_polyhedral=True) and lowered to verified LIR"
                    ),
                    term=None,
                    status=_lanky_ledger.Status.DECIDED,
                    decided_by="lir",
                    provenance={
                        "non_polyhedral": True,
                        "callees": [c.name for c in lowered.callees],
                    },
                    where=self.where,
                    owner=self.qualname,
                ),
            )
            return known
        try:
            term = self.term
        except Exception as exc:  # noqa: BLE001 - reported as a fact, not raised
            error = f"{type(exc).__name__}: {exc}"
            self._facts = known = (
                _lanky_ledger.Fact(
                    id=_lanky_ledger.fact_id(
                        "trace", self.qualname, module=self.module, line=self.line
                    ),
                    kind="trace",
                    statement=f"{self.qualname} can be traced",
                    term=None,
                    status=_lanky_ledger.Status.REFUTED,
                    decided_by="trace",
                    provenance={"error": error, "reason": error},
                    where=self.where,
                    owner=self.qualname,
                ),
            )
            return known
        from loopty.verify.faithful import (
            LayoutRuns,
            collision_fact,
            faithfulness_fact,
            layout_fact,
            postcondition_fact,
        )

        key = {"module": self.module, "line": self.line}
        claims = rules.facts_for(term, owner=self.qualname, where=self.where, **key)
        # the ledger rows, which lanky's oracles decide
        stated = [claim.row for claim in claims]
        # A write through a subscript read from an array is decided on the
        # runs, from the cells the interpreted term wrote (collision_fact).
        native = any(
            fact.kind == "disjoint-writes" and fact.provenance.get("native")
            for fact in stated
        )
        observed: list[Any] = []
        touched: list[Any] | None = [] if native else None
        layouts = LayoutRuns(term, stated)
        faithful = faithfulness_fact(
            self,
            term,
            owner=self.qualname,
            where=self.where,
            observed=observed,
            touched=touched,
            layouts=layouts,
            **key,
        )
        tested = [
            postcondition_fact(
                self, term, observed, owner=self.qualname, where=self.where, **key
            )
            if fact.kind == "postcondition"
            else layout_fact(term, fact, observed, layouts)
            if fact.kind == "layout"
            else collision_fact(term, fact, touched or ())
            if fact.kind == "disjoint-writes" and fact.provenance.get("native")
            else fact
            for fact in stated
        ]
        assembled = (
            *self._applied(term, self._decided(term, tested)),
            faithful,
            *self._tolerance_facts(),
        )
        if self._non_polyhedral:
            assembled = tuple(
                dataclasses.replace(
                    f, provenance={**f.provenance, "non_polyhedral": True}
                )
                for f in assembled
            )
        self._facts = known = assembled
        return known

    def _tolerance_facts(self) -> tuple[Fact, ...]:
        """What the kernel claims of its rounding, as it is written."""
        if self._tolerance is None:
            return ()
        from loopty.verify.tolerance_claim import claim_facts

        return claim_facts(self)

    def _applied(self, term: Term, facts: list[Fact]) -> list[Fact]:
        """``facts`` with what each cited theorem gives, after the postcondition."""
        from lanky.ledger import Status

        from loopty.verify.dataflow import application_facts, unapplied_facts
        from loopty.verify.summands import series_facts

        if not self.uses:
            return facts
        key = {"module": self.module, "line": self.line}
        raised: dict[int, str] = {}
        try:
            series = series_facts(term, self.uses, self.qualname, **key)
        except Exception as exc:  # noqa: BLE001 - said in the theorems' rows
            series = []
            for theorem in self.uses:
                raised[id(theorem)] = (
                    f"reading the terms {term.name} adds raised "
                    f"{type(exc).__name__}: {exc}"
                )
        real = next(
            (k for k, fact in enumerate(facts) if fact.kind == "real-postcondition"),
            None,
        )
        at = real if real is not None else next(
            (k for k, fact in enumerate(facts) if fact.kind == "postcondition"), None
        )
        post = None if at is None else facts[at]
        applied: list[Fact] = []
        if post is not None and post.status is not Status.REFUTED:
            for theorem in self.uses:
                try:
                    applied.extend(
                        application_facts(term, [theorem], post, self.qualname, **key)
                    )
                except Exception as exc:  # noqa: BLE001 - said in its row
                    raised[id(theorem)] = (
                        f"applying it raised {type(exc).__name__}: {exc}"
                    )
        given = {
            entry for fact in (*facts, *applied, *series) for entry in fact.rests_on
        }
        nothing = [
            theorem
            for theorem in self.uses
            if getattr(theorem, "fact_id", None) not in given
        ]
        rows = unapplied_facts(
            term,
            nothing,
            post,
            self.qualname,
            raised=raised,
            where=self.where,
            **key,
        )
        if at is None:
            return [*facts, *series, *rows]
        return [*facts[: at + 1], *applied, *rows, *facts[at + 1 :], *series]

    def _decided(self, term: Term, facts: list[Fact]) -> list[Fact]:
        """``facts`` with the postcondition decided from the term, where it can be."""
        from lanky.ledger import Status

        from loopty.verify.dataflow import (
            decide_postcondition,
            scoped_real_postcondition,
            stores,
        )

        at = next(
            (k for k, fact in enumerate(facts) if fact.kind == "postcondition"), None
        )
        if at is None:
            return facts
        post = facts[at]
        if post.status is Status.REFUTED:
            return facts
        key = {"module": self.module, "line": self.line}
        stored = None
        try:
            stored = stores(term, self.qualname, **key)
            decision = decide_postcondition(term, stored.equations, theorems=self.uses)
        except Exception as exc:  # noqa: BLE001 - the runs' verdict stands, with why
            decision = f"{type(exc).__name__}: {exc}"
        if isinstance(decision, str):
            reason = decision
            if stored is not None and stored.why:
                reason += "; " + "; ".join(
                    f"{array}: {why}" for array, why in stored.why.items()
                )
            facts[at] = post.with_status(post.status, undecided=reason)
            # an equation of reals at its class, which Lean proves over the
            # reals from what the statements store (loopty.verify.reals)
            from loopty.verify.faithful import KIND as FAITHFUL
            from loopty.verify.reals import proved_over_the_reals

            found = None
            if stored is not None:
                from loopty.verify.roundoff import bounded_postcondition

                bounded = bounded_postcondition(
                    term, facts[at], stored,
                    _lanky_ledger.fact_id(
                        "binary64-postcondition", self.qualname, **key
                    ),
                )
                # Retain the separate reading of the original Python body.
                # The extra fact is a statement about the traced operations.
                if bounded is not None:
                    facts = [*facts[: at + 1], bounded, *facts[at + 1 :]]
                faithful = _lanky_ledger.fact_id(FAITHFUL, self.qualname, **key)
                # concluded by a theorem the kernel cites, under conditions on
                # its tables (loopty.verify.reals.cited_over_the_reals)
                cited = None
                if self.uses:
                    from loopty.verify.reals import cited_over_the_reals

                    def identifier(detail: str) -> str:
                        return _lanky_ledger.fact_id(detail, self.qualname, **key)

                    try:
                        cited = cited_over_the_reals(
                            term,
                            facts[at],
                            stored,
                            faithful,
                            self.uses,
                            self.qualname,
                            identifier,
                        )
                    except Exception:  # noqa: BLE001 - the runs' verdict stands
                        cited = None
                if cited is not None:
                    over, needed, conditions = cited
                    return [
                        *facts[:at],
                        *needed,
                        *conditions,
                        over,
                        *facts[at + 1 :],
                    ]
                try:
                    found = proved_over_the_reals(term, facts[at], stored, faithful)
                except Exception:  # noqa: BLE001 - the runs' verdict stands
                    found = None
            if found is not None:
                over, needed = found
                return [*facts[:at], *needed, over, *facts[at + 1 :]]
            return facts
        assert stored is not None
        needed = [
            fact for fact in stored.facts.values() if fact.id in decision.rests_on
        ]
        decided = _lanky_ledger.Fact(
            id=post.id,
            kind=post.kind,
            # what isl decided is the claim as written, exactly, which says
            # more than the runs' comparison at its class (loopty.verify.reals)
            statement=_lanky_terms.render(term.post),
            term=decision.question,
            status=Status.DECIDED,
            decided_by="isl",
            provenance={
                **post.provenance,
                "native": post.status.value,
                "used": [hypothesis.source for hypothesis in decision.used],
                "rule": (
                    "decided from the source versions selected for the stores and reads"
                    if any(f.kind in ("last-writer", "read-version") for f in needed)
                    else "decided under what the statements store: no cell of "
                    + ", ".join(fact.provenance["array"] for fact in needed)
                    + " is stored twice, or read before its store"
                    if needed
                    else "decided under what the statements store"
                ),
            },
            where=post.where,
            owner=post.owner,
            rests_on=decision.rests_on,
        )
        verdicts = scoped_real_postcondition(term, post, decided, self.uses)
        return [*facts[:at], *needed, *verdicts, *facts[at + 1 :]]

    def _composition_facts(self) -> tuple[Fact, ...]:
        """Restatements, requirements, postcondition, and ``trace-faithful`` fact."""
        out: list[Fact] = []
        for callee in self.callees():
            try:
                post = callee.term.post
            except Exception:  # noqa: BLE001 - the callee reports its own failure
                continue
            if post is None:
                continue
            out.append(
                _lanky_ledger.Fact(
                    id=rules.restatement_id(
                        self.qualname,
                        callee.definition,
                        module=self.module,
                        line=self.line,
                    ),
                    kind="postcondition-in-scope",
                    statement=(
                        f"after {callee.__name__}(...) in {self.__name__}: "
                        f"{rules.postcondition_statement(callee.term, post)}"
                    ),
                    term=rules.RestatedPostcondition(callee.__name__, post),
                    status=_lanky_ledger.Status.DECIDED,
                    decided_by="call",
                    provenance={
                        "callee": callee.qualname,
                        "rule": (
                            f"every call of {callee.__name__} leaves its "
                            "postcondition true of what it was passed, so it "
                            "holds after each call the kernel makes"
                        ),
                    },
                    where=self.where,
                    owner=self.qualname,
                    rests_on=(
                        rules.postcondition_id(
                            callee.qualname, module=callee.module, line=callee.line
                        ),
                    ),
                )
            )
        from loopty.verify.faithful import (
            LayoutRuns,
            faithfulness_fact,
            layout_fact,
            no_term_fact,
        )

        key = {"module": self.module, "line": self.line}
        try:
            term = self.term
        except Exception as exc:  # noqa: BLE001 - reported as a fact, not raised
            out.append(
                no_term_fact(
                    self.qualname,
                    self.where,
                    f"the term of {self.__name__} cannot be built: "
                    f"{type(exc).__name__}: {exc}",
                    **key,
                )
            )
        else:
            out.extend(rules.requirement_facts(term, self.qualname, **key))
            out.extend(rules.scoped_in_bounds_facts(term, self.qualname, **key))
            out.extend(rules.evaluation_bounds(term, self.qualname, **key))
            stated_layouts = rules.layout_facts(term, self.qualname, **key)
            layouts = LayoutRuns(term, stated_layouts)
            observed: list[Any] | None = None if term.post is None else []
            faithful = faithfulness_fact(
                self,
                term,
                owner=self.qualname,
                where=self.where,
                observed=observed,
                layouts=layouts,
                **key,
            )
            out.extend(layout_fact(term, fact, (), layouts) for fact in stated_layouts)
            out.extend(rules.definedness_facts(term, self.qualname, **key))
            out.extend(self._composition_postcondition(term, observed or []))
            out.append(faithful)
        self._facts = known = tuple(out)
        return known

    def _composition_postcondition(
        self, term: Term, observed: list[Any]
    ) -> list[Fact]:
        """The composite kernel's postcondition: tested, decided, or stated for Lean."""
        from lanky.terms import render

        from loopty.verify.dataflow import (
            decide_postcondition,
            program_stores,
            scoped_real_postcondition,
        )
        from loopty.verify.faithful import postcondition_fact
        from loopty.verify.hypotheses import free_in
        from loopty.verify.unfolding import unfolded

        if term.post is None:
            return []
        key = {"module": self.module, "line": self.line}
        known = (
            {name for name, _ in term.params}
            | set(term.sizes)
            | {name for name, _ in term.reflected}
            | {name for name, _ in term.tables}
        )
        unknown = sorted(free_in(term.post) - known)
        if unknown:
            sizes = " and ".join(term.sizes) if term.sizes else "none"
            return [
                _lanky_ledger.Fact(
                    id=rules.postcondition_id(self.qualname, **key),
                    kind="postcondition",
                    statement=render(term.post),
                    term=rules.AfterCall(term.name, term.post),
                    status=_lanky_ledger.Status.ASSUMED,
                    provenance={
                        "kernel": term.name,
                        "reason": (
                            f"the postcondition of {self.__name__} names "
                            f"{', '.join(unknown)}, which is none of its "
                            f"parameters and none of its sizes ({sizes}, as the "
                            "kernels it calls name them)"
                        ),
                    },
                    where=self.where,
                    owner=self.qualname,
                )
            ]
        tested = postcondition_fact(
            self,
            term,
            observed,
            owner=self.qualname,
            where=self.where,
            **key,
        )
        if tested.status is _lanky_ledger.Status.REFUTED:
            return [tested]
        try:
            stored = program_stores(term, self.qualname, **key)
        except Exception as exc:  # noqa: BLE001 - the runs' verdict stands, with why
            return [tested.with_status(tested.status, undecided=f"{exc}")]
        from loopty.verify.dataflow import exact, real_names

        reals = real_names(term)
        retained = tuple(h for h in term.exit_hypotheses if exact(h.claim, reals))
        try:
            decision = decide_postcondition(term, stored.equations, theorems=self.uses)
            if isinstance(decision, str) and retained:
                decision = decide_postcondition(
                    term, (*stored.equations, *retained), theorems=self.uses
                )
        except Exception as exc:  # noqa: BLE001 - stated for Lean instead, below
            decision = f"{type(exc).__name__}: {exc}"
        if not isinstance(decision, str):
            needed = [
                fact for fact in stored.facts.values() if fact.id in decision.rests_on
            ]
            decided = _lanky_ledger.Fact(
                id=tested.id,
                kind=tested.kind,
                statement=tested.statement,
                term=decision.question,
                status=_lanky_ledger.Status.DECIDED,
                decided_by="isl",
                provenance={
                    **tested.provenance,
                    "native": tested.status.value,
                    "used": [hypothesis.source for hypothesis in decision.used],
                    "rule": "decided under what the calls store",
                },
                where=tested.where,
                owner=tested.owner,
                rests_on=decision.rests_on,
            )
            verdicts = scoped_real_postcondition(term, tested, decided, self.uses)
            return [*needed, *verdicts]
        try:
            found = unfolded(term, stored.equations, self.uses, retained)
        except Exception as exc:  # noqa: BLE001 - the runs' verdict stands, with why
            found = f"{type(exc).__name__}: {exc}"
        if isinstance(found, str):
            return [tested.with_status(tested.status, undecided=f"{decision}; {found}")]
        stated, used, words = found
        needed = [fact for fact in stored.facts.values() if fact.id in stated.rests_on]
        return [
            *needed,
            dataclasses.replace(
                tested,
                term=stated,
                provenance={
                    **tested.provenance,
                    "undecided": decision,
                    "lean": words,
                    "used": [hypothesis.source for hypothesis in used],
                },
            ),
        ]
