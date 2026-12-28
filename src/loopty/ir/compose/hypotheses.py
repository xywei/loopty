"""Hypothesis travel, standing resolution, and term finalization for composition."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import islpy as isl
from lanky.prelude import FinType, Nat, Refined
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    LogicalOr,
    Subscript,
    Var,
    render,
    structurally_equal,
)

from loopty import _lazy_module
from loopty.ir.compose.recorder import _Done, _Made, _Want
from loopty.ir.compose.renaming import (
    _NON_WORD_RE,
    _plus,
    _rename_type,
    _same,
    _shown,
    rename_expr,
    rename_set,
)
from loopty.ir.compose.unification import (
    _NOT_AFFINE,
    _fin_bound,
    _theorem_standing,
)
from loopty.ir.contract import integral_sort
from loopty.ir.description import conjunction
from loopty.ir.expr import VAR_TYPES
from loopty.ir.flow import domain_set
from loopty.ir.idx import Reflections
from loopty.ir.size_conditions import SizeCondition, check_size_conditions
from loopty.ir.term import (
    Access,
    ArrType,
    Hypothesis,
    Requirement,
    Scope,
    Stmt,
    Term,
)
from loopty.ir.trace import TraceError
from loopty.ir.validate import validate

_hypotheses: Any = _lazy_module("loopty.verify.hypotheses", globals(), "_hypotheses")
_typing: Any = _lazy_module("loopty.verify.typing", globals(), "_typing")
_faithful: Any = _lazy_module("loopty.verify.faithful", globals(), "_faithful")


class _ComposerHypothesesMixin:
    def finish(self) -> Term:
        params: list[tuple[str, Any]] = []
        for value in self.recorder.params:
            if value.name not in self.types:
                raise TraceError(
                    f"the program {self.program} never passes its parameter "
                    f"{value.name} to a kernel, so its term has nothing to say "
                    "about it and no type to give it. Pass it to the kernel "
                    "that uses it, or drop it"
                )
            params.append((value.name, self.types[value.name]))
        temporaries = [
            (n, self.types[n]) for n in self.made if n in self.types
        ] + [(n, self.types[n]) for n in self.kernel_locals]
        if not any(v.name in self.writers for v in self.recorder.params):
            raise TraceError(
                f"the program {self.program} writes none of its parameters. Its "
                "term lowers to one kernel, whose results are what it writes "
                "into its parameters, so the compiled program would compute "
                "nothing anybody sees, and comparing it with the native one "
                "would compare nothing; write the result into a parameter"
            )
        post = self.postcondition()
        stmts, requirements, scopes, flags, exit_hypotheses = self.travel(
            post is not None
        )
        for req in requirements:
            if req.flag is not None and req.array in self.made:
                self.stored_wide(req.array, self.made[req.array])
        resolved = self.resolved
        packed: set[str] = set()
        for name, made in self.made.items():
            src = made.value.like
            if made.storage == "packed" or (src is not None and src.name in packed):
                packed.add(name)
        done_slots = [s for s in self.slots if isinstance(s, _Done)]
        term = Term(
            name=self.program,
            params=tuple((n, _rename_type(t, {}, resolved)) for n, t in params),
            sizes=tuple(sorted(self.sizes)),
            stmts=tuple(self.resolved_stmt(s) for s in stmts if s.kind != "evaluate"),
            evaluations=tuple(
                self.resolved_stmt(s) for s in stmts if s.kind == "evaluate"
            ),
            post=post,
            reflected=tuple((n, self.resolve(e)) for n, e in self.reflected),
            temporaries=(
                *((n, _rename_type(t, {}, resolved)) for n, t in temporaries),
                *flags,
            ),
            scoped_temporaries=tuple(
                dataclasses.replace(st, typ=_rename_type(st.typ, {}, resolved))
                for st in self.scoped_temporaries
            ),
            offsets=tuple(self.layout.items()),
            where=self.recorder.where,
            temporaries_like=tuple(self.inherits),
            temporary_storage=tuple(
                (n, "packed") for n, _ in temporaries if n in packed
            ),
            requirements=tuple(requirements),
            scopes=tuple(scopes),
            exit_hypotheses=exit_hypotheses,
            deferred_offsets=tuple(self.deferred),
            stored_counts=tuple((n, o) for o, n in self.stored_counts.items()),
            deferred_counts=tuple(self.deferred_counts),
            fibers=tuple(
                dataclasses.replace(
                    f, extents=tuple(self.resolve(e) for e in f.extents)
                )
                for f in self.fibers
            ),
            tables=tuple(self.tables.items()),
            binders=tuple(b for s in done_slots for b in s.binders),
            callsites=tuple(c for s in done_slots for c in s.callsites),
            size_conditions=self.required(),
        )
        for name in term.checked_arrays & self.made.keys():
            self.stored_wide(name, self.made[name])
        validate(term, written=False)
        return term

    def required(self) -> tuple[SizeCondition, ...]:
        """What the kernels called require of the program's sizes, each once."""
        out: list[SizeCondition] = []
        for expr, where in self.size_conditions:
            condition = SizeCondition.of(self.resolve(expr), where)
            if not condition.names:
                check_size_conditions(self.program, [condition], {})
            elif not any(structurally_equal(condition, existing) for existing in out):
                out.append(condition)
        return tuple(out)

    def table_name(self, name: str, values: Any) -> str:
        for known, held in self.tables.items():
            if held is values:
                return known
        mine = self.fresh(name)
        self.tables[mine] = values
        return mine

    def postcondition(self) -> Any:
        claim = (getattr(self.declared, "annotations", None) or {}).get("return")
        if claim is None:
            return None
        renames = {
            name: Var(self.table_name(name, values))
            for name, values in getattr(self.declared, "_annotation_tables", {}).items()
        }
        return self.resolve_claim(
            _hypotheses.substitute(claim, renames) if renames else claim
        )

    def travel(
        self, keep_exit: bool
    ) -> tuple[
        list[Stmt], list[Requirement], list[Scope], list[tuple[str, ArrType]],
        tuple[Hypothesis, ...],
    ]:
        valid: list[Hypothesis] = []
        written: set[str] = set()
        flags: list[str] = []
        flag_types: list[tuple[str, ArrType]] = []
        shift = 0
        stmts: list[Stmt] = []
        requirements: list[Requirement] = []
        scopes: list[Scope] = []
        downstream = {
            w.array
            for c in self.slots
            if isinstance(c, _Done)
            for w in c.wants
            if w.kind in ("element", "nat")
        }
        for slot in self.slots:
            if not isinstance(slot, _Done):
                made, block = slot
                name = made.value.name
                if name in self.types:
                    zeros = self.zeros(name, self.types[name], made, block + shift)
                    stmts.append(self.guarded(zeros, flags))
                    valid = [h for h in valid if name not in h.mentions]
                    zeros_held = self.zeros_hypothesis(name, made)
                    if zeros_held is not None:
                        valid.append(zeros_held)
                    written.add(name)
                continue
            offered, notes = self.offered(valid, written, slot.uses)
            types_here: list[Hypothesis] = []
            for want in slot.wants:
                req, checks = self.requirement(slot, want, offered, notes)
                requirements.append(req)
                for check in checks:
                    order = (slot.start + shift, *(0,) * len(check.inames))
                    stmts.append(
                        self.guarded(dataclasses.replace(check, order=order), flags)
                    )
                    shift += 1
                if req.flag is not None:
                    flags.append(req.flag)
                    flag_types.append(
                        (req.flag, ArrType(axes=(1,), dtype=Nat, ragged=(False,)))
                    )
                types_here.append(
                    Hypothesis(
                        claim=req.claim,
                        source=f"the requirement on {want.array} where {slot.label} "
                        "is called",
                        rests_on=(
                            self.requirement_id(slot.label, want.kind, want.param),
                        ),
                        mentions=frozenset({
                            want.array,
                            *([want.counts] if want.counts else []),
                            *self.arrays_in(req.claim),
                        }),
                    )
                )
            ids = []
            for stmt in slot.stmts:
                moved = dataclasses.replace(
                    stmt, order=(stmt.order[0] + shift, *stmt.order[1:])
                )
                stmts.append(self.guarded(moved, flags))
                if stmt.kind != "evaluate":
                    ids.append(stmt.id)
            scopes.append(
                Scope(
                    call=slot.label, kernel=slot.kernel.__name__, where=slot.where,
                    statements=tuple(ids),
                    hypotheses=tuple(
                        h for h in (*offered, *types_here)
                        if not (h.mentions & slot.written)
                    ),
                )
            )
            written |= slot.written
            valid = [h for h in valid if not (h.mentions & slot.written)]
            self.preserved = {
                n: h for n, h in self.preserved.items()
                if not (h.mentions & slot.written)
            }
            for param, name in slot.arrays.items():
                if name in slot.written and (name in downstream or self.citations):
                    self.preserve_element_sort(slot, param, name)
            if slot.post is not None:
                identifier = self.restatement_id(slot.kernel)
                self.postconditions[identifier] = slot.kernel
                faithful = self.faithful_id(slot.kernel)
                self.faithfuls[faithful] = slot.kernel
                claim = self.resolve_claim(slot.post)
                valid.append(
                    Hypothesis(
                        claim=claim,
                        source=f"the postcondition of {slot.kernel.__name__}, "
                        f"after {slot.label} at {slot.where}",
                        rests_on=(identifier, faithful),
                        mentions=frozenset(self.arrays_in(claim)),
                    )
                )
        exit_hypotheses = (
            tuple(h for h in valid if not self.weakly_supported([h]))
            if keep_exit
            else ()
        )
        return stmts, requirements, scopes, flag_types, exit_hypotheses

    def preserve_element_sort(self, slot: _Done, param: str, name: str) -> None:
        typ = self.program_type(name)
        bound = _fin_bound(typ.dtype)
        if bound is None and typ.dtype is not Nat:
            return
        mutable = self.arrays_in(bound) if bound is not None else set()
        for axis, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged and isinstance(axis, VAR_TYPES):
                mutable.add(axis.name)
                offsets = self.layout.get(axis.name)
                if offsets is not None:
                    mutable.add(offsets)
        if mutable & slot.written:
            return
        stores = _typing.established_element_writes(slot.kernel, param)
        if not stores:
            return
        arrays = {f.provenance["array"] for f in stores}
        if not arrays <= slot.arrays.keys():
            return
        storage = tuple(sorted(slot.arrays[a] for a in arrays))
        facts = tuple(f.id for f in stores)

        def inside(cell: Any) -> Any:
            lower = Comparison(0, "<=", cell)
            return (
                lower
                if bound is None
                else LogicalAnd((lower, Comparison(cell, "<", bound)))
            )

        found = self.cells_hypothesis(
            name, inside, f"the established element-sort facts of {slot.label} "
            f"for every write into {name}", mutable,
        )
        if found is not None:
            faithful = self.faithful_id(slot.kernel)
            self.faithfuls[faithful] = slot.kernel
            entered = tuple(
                self.requirement_id(slot.label, w.kind, w.param) for w in slot.wants
            )
            self.standings.update(dict.fromkeys((*facts, *entered)))
            self.preserved[name] = dataclasses.replace(
                found, rests_on=(*facts, faithful, *entered), stored_arrays=storage,
            )

    def weakly_supported(self, used: Sequence[Hypothesis]) -> list[str]:
        out: list[str] = []
        for hypothesis in used:
            for identifier in hypothesis.rests_on:
                why = self.standing(identifier)
                if why is not None and why not in out:
                    out.append(why)
        return out

    def standing(self, identifier: str) -> str | None:
        if identifier in self.standings:
            return self.standings[identifier]
        why = self.look_up(identifier)
        self.standings[identifier] = why
        return why

    def look_up(self, identifier: str) -> str | None:
        from lanky.ledger import STATUS_STRENGTH

        FAITHFUL = _faithful.KIND

        for table, kind in (
            (self.postconditions, "postcondition"),
            (self.faithfuls, FAITHFUL),
        ):
            kernel = table.get(identifier)
            if kernel is None:
                continue
            try:
                facts = kernel.facts()
            except Exception as exc:  # noqa: BLE001
                return (
                    f"the facts of {kernel.__name__} could not be established: "
                    f"{type(exc).__name__}: {exc}"
                )
            fact = next((f for f in facts if f.kind == kind), None)
            if fact is not None and STATUS_STRENGTH[fact.status] >= 1:
                return None
            status = fact.status.value if fact is not None else "assumed"
            if kind == FAITHFUL:
                return (
                    f"that the term of {kernel.__name__} computes what its body "
                    f"computes, on which its postcondition was tested, is {status}"
                )
            return f"the postcondition of {kernel.__name__} is {status}"
        if identifier in self.citations:
            return _theorem_standing(self.citations[identifier])
        return f"{identifier} is a fact whose status the program does not know"

    @staticmethod
    def faithful_id(kernel: Any) -> str:
        from lanky.ledger import fact_id

        FAITHFUL = _faithful.KIND

        return fact_id(
            FAITHFUL, getattr(kernel, "qualname", kernel.__name__),
            module=getattr(kernel, "module", None),
            line=getattr(kernel, "line", None),
        )

    def restatement_id(self, kernel: Any) -> str:
        return _typing.restatement_id(
            self.owner["owner"], kernel.definition,
            module=self.owner["module"], line=self.owner["line"],
        )

    def requirement_id(self, label: str, kind: str, param: str) -> str:
        return _typing.requirement_id(
            self.owner["owner"], label, kind, param,
            module=self.owner["module"], line=self.owner["line"],
        )

    def resolve_claim(self, claim: Any) -> Any:
        return _hypotheses.substitute(claim, self.resolved) if self.resolved else claim

    def program_type(self, name: str) -> Any:
        return _rename_type(self.types[name], {}, self.resolved)

    def arrays_in(self, claim: Any) -> set[str]:
        return {
            n for n in _hypotheses.mentioned(claim) if self.kinds.get(n) == "array"
        }

    def integral_arrays(self) -> set[str]:
        return {
            n for n, t in self.types.items()
            if isinstance(t, ArrType) and integral_sort(t.dtype)
        }

    def known_names(self) -> set[str]:
        return set(self.sizes) | {
            n for n, t in self.types.items()
            if not isinstance(t, ArrType) and integral_sort(t)
        }

    def cells_hypothesis(
        self, array: str, body: Any, source: str, mentions: set[str]
    ) -> Hypothesis | None:
        typ = self.program_type(array)
        if not isinstance(typ, ArrType):
            return None
        if typ.domain is not None:
            from loopty.ir.domain import Union, dimension_names

            shape = typ.domain
            pieces = shape.pieces if isinstance(shape, Union) else (shape,)
            clauses = []
            for position, piece in enumerate(pieces):
                names = dimension_names(
                    piece.ndim, self.taken | set(piece.size_names())
                )
                coords = tuple(Var(n) for n in names)
                binders = tuple(
                    (c, FinType(piece.axis_bound(coords[:k])))
                    for k, c in enumerate(coords)
                )
                mapping = dict(zip(piece.names, coords, strict=True))
                constraints = tuple(
                    _hypotheses.substitute(c, mapping) for c in piece.constraints
                )
                guard = conjunction(constraints) if constraints else None
                at = (
                    shape.padded((position, *coords))
                    if isinstance(shape, Union)
                    else coords
                )
                cell = Subscript(Var(array), at[0] if len(at) == 1 else at)
                clauses.append(Forall(binders, body(cell), guard))
            return Hypothesis(
                conjunction(clauses), source=source,
                mentions=frozenset({array, *mentions}),
            )
        names = [f"c{k}" for k in range(len(typ.axes))]
        binders = []
        for k, (axis, ragged) in enumerate(zip(typ.axes, typ.ragged, strict=True)):
            if ragged:
                if k == 0 or not isinstance(axis, VAR_TYPES):
                    return None
                bound = Subscript(Var(axis.name), Var(names[k - 1]))
                mentions = {*mentions, axis.name}
            else:
                bound = axis
            binders.append((Var(names[k]), FinType(bound)))
        index = tuple(Var(n) for n in names)
        cell = Subscript(Var(array), index[0] if len(index) == 1 else index)
        return Hypothesis(
            claim=Forall(tuple(binders), body(cell)),
            source=source, mentions=frozenset({array, *mentions}),
        )

    def entry_types(self, written: set[str]) -> list[Hypothesis]:
        out: list[Hypothesis] = []
        for value in self.recorder.params:
            name = value.name
            if name not in self.types or name in written:
                continue
            typ = self.program_type(name)
            sort = typ.dtype if isinstance(typ, ArrType) else typ
            bound = _fin_bound(sort)
            base = sort.base if isinstance(sort, Refined) else sort
            if bound is not None:

                def body(cell: Any, bound: Any = bound) -> Any:
                    return LogicalAnd(
                        (Comparison(0, "<=", cell), Comparison(cell, "<", bound))
                    )

            elif getattr(base, "name", None) == "Nat":

                def body(cell: Any) -> Any:
                    return Comparison(cell, ">=", 0)

            else:
                continue
            source = (
                f"the type of {name}, which the contract of {self.program} "
                "checks when it starts"
            )
            if isinstance(typ, ArrType):
                found = self.cells_hypothesis(name, body, source, set())
                if found is not None:
                    out.append(found)
            else:
                out.append(Hypothesis(body(Var(name)), source))
        return out

    def zeros_hypothesis(self, name: str, made: _Made) -> Hypothesis | None:
        return self.cells_hypothesis(
            name,
            lambda cell: Comparison(cell, "==", 0),
            f"the zeros the Arr.zeros_like at {made.where} starts {name} with",
            set(),
        )

    def offered(
        self, valid: Sequence[Hypothesis], written: set[str], uses: Sequence[Any]
    ) -> tuple[list[Hypothesis], list[str]]:
        base = [*valid, *self.entry_types(written)]
        out = list(base)
        notes: list[str] = []

        def applicable(
            array: str, domains: tuple[Any, ...], codomain: Any
        ) -> str | Hypothesis | None:
            typ = self.program_type(array) if array in self.types else None
            if (
                not isinstance(typ, ArrType)
                or typ.domain is not None
                or len(typ.axes) != len(domains)
                or any(typ.ragged)
            ):
                if len(domains) == 1:
                    return f"{array} is no array of one dense axis"
                return f"{array} does not have the family's {len(domains)} dense axes"
            for axis, domain in zip(typ.axes, domains, strict=True):
                if not isinstance(domain, FinType) or not _same(
                    self.resolve(domain.bound), axis
                ):
                    return (
                        f"{array} has {_shown(axis)} cells along an axis, and the "
                        f"family it would stand for ranges over {domain}"
                    )
            element = typ.dtype.base if isinstance(typ.dtype, Refined) else typ.dtype
            if not integral_sort(element):
                return f"the elements of {array} are not integers"
            wanted = getattr(codomain, "name", None)
            if wanted == "Int":
                return None
            natural = wanted == "Nat" and (
                isinstance(element, FinType) or getattr(element, "name", None) == "Nat"
            )
            finite = (
                isinstance(codomain, FinType)
                and isinstance(element, FinType)
                and _same(self.resolve(element.bound), codomain.bound)
            )
            if array in written:
                preserved = self.preserved.get(array)
                if (natural or finite) and preserved is not None:
                    return preserved
                return (
                    f"{array} is written before the call, and nothing establishes "
                    f"that its cells are points of {codomain}, which the family "
                    "it would stand for ranges over"
                )
            if natural or finite:
                return None
            return (
                f"the elements of {array} are points of {typ.dtype}, and the family "
                f"it would stand for ranges over {codomain}"
            )

        def nonnegative(expr: Any) -> bool:
            form = _hypotheses.linear(expr)
            if form is None:
                return False
            names, constant = form
            return constant >= 0 and all(
                c >= 0 and n in self.sizes for n, c in names.items()
            )

        integers = set(self.sizes) | {
            n for n, k in self.kinds.items()
            if k == "scalar" and integral_sort(self.program_type(n))
        }

        def integer(expr: Any) -> bool:
            form = _hypotheses.linear(expr)
            return form is not None and set(form[0]) <= integers

        for theorem in uses:
            instances, reasons = _hypotheses.theorem_instances(
                theorem, base, applicable, nonnegative, integer=integer
            )
            out.extend(instances)
            if not instances:
                notes.extend(reasons)
        return out, notes

    def requirement(
        self,
        slot: _Done,
        want: _Want,
        offered: Sequence[Hypothesis],
        notes: Sequence[str],
    ) -> tuple[Requirement, list[Stmt]]:
        kernel, array, where = slot.kernel.__name__, want.array, slot.where
        typ = self.program_type(array)
        checks: list[tuple[str, tuple[str, ...], isl.Set, Any]] = []
        reflected: dict[str, Any] = {}
        table: Reflections | None = None
        if want.kind in ("element", "nat"):
            from loopty.ir.domain import Union

            dims = tuple(self.fresh("i") for _ in range(typ.ndim))
            table = self.reflections(dims)
            if typ.domain is not None:
                domain = typ.domain.isl_set(dims)
            else:
                bounds = [
                    Subscript(Var(ax.name), Var(dims[k - 1])) if r else ax
                    for k, (ax, r) in enumerate(zip(typ.axes, typ.ragged, strict=True))
                ]
                domain = domain_set(dims, bounds, reflections=table)
            index = tuple(Var(d) for d in dims)
            cell = Subscript(Var(array), index[0] if len(index) == 1 else index)
            if want.kind == "element":
                sort = _rename_type(slot.types[want.param].dtype, {}, self.resolved)
                bound = _fin_bound(sort)

                def holds(c: Any, b: Any = bound) -> Any:
                    return LogicalAnd((Comparison(0, "<=", c), Comparison(c, "<", b)))

                breaks = LogicalOr(
                    (Comparison(cell, "<", 0), Comparison(cell, ">=", bound))
                )
                what = f"the elements of {array} are points of {sort}"
                failure = f"an element of {array} is not a point of {sort}"
            else:

                def holds(c: Any) -> Any:
                    return Comparison(c, ">=", 0)

                breaks = Comparison(cell, "<", 0)
                what = f"the elements of {array} are naturals"
                failure = f"an element of {array} is not a natural"
            goal = holds(cell)
            stem = f"{slot.label}.check.{want.param}"
            if isinstance(typ.domain, Union):
                for pos, piece in enumerate(typ.domain.pieces):
                    names = tuple(self.fresh("i") for _ in range(piece.ndim))
                    point = typ.domain.padded((pos, *(Var(k) for k in names)))
                    checks.append((
                        f"{stem}.piece{pos}", names, piece.isl_set(names),
                        _hypotheses.substitute(
                            breaks, dict(zip(dims, point, strict=True))
                        ),
                    ))
            else:
                checks.append((stem, dims, domain, breaks))
            found = self.cells_hypothesis(array, holds, "", set())
            claimed = found.claim if found is not None else goal
            used_p = set(domain.get_var_names(isl.dim_type.param))
            reflected = {n: e for n, e in table.items() if n in used_p}
        elif want.kind == "counts":
            row = self.fresh("r")
            rows = self.program_type(want.owner).axes[0]
            domain = domain_set((row,), (rows,))
            at = Var(row)
            actual, stored = Subscript(Var(array), at), Subscript(Var(want.counts), at)
            goal = Comparison(actual, "==", stored)
            claimed = Forall(((at, FinType(rows)),), goal)
            checks.append((
                f"{slot.label}.check.{want.param}.counts", (row,), domain,
                Comparison(actual, "!=", stored),
            ))
            what = f"{array} gives the stored row lengths of {want.owner}"
            failure = f"{array} disagrees with the stored row lengths of {want.owner}"
        else:
            counts = want.counts
            rows = self.program_type(want.owner).axes[0]
            q = self.fresh("q")
            domain = domain_set((q,), (_plus(rows, 1),))
            at, before = Var(q), _plus(Var(q), -1)
            arr_v, cnt_v = Var(array), Var(counts)
            arr0 = Subscript(arr_v, 0)
            goal = LogicalAnd((
                LogicalOr((Comparison(at, ">", 0), Comparison(arr0, "==", 0))),
                LogicalOr((
                    Comparison(at, "==", 0),
                    Comparison(
                        Subscript(arr_v, at), "==",
                        Subscript(arr_v, before) + Subscript(cnt_v, before),
                    ),
                )),
            ))
            r = self.fresh("r")
            rv = Var(r)
            stem = f"{slot.label}.check.{want.param}"
            checks.extend((
                (f"{stem}.start", (), isl.Set("{ [] }"), Comparison(arr0, "!=", 0)),
                (
                    f"{stem}.rows", (r,), domain_set((r,), (rows,)),
                    Comparison(
                        Subscript(arr_v, _plus(rv, 1)), "!=",
                        Subscript(arr_v, rv) + Subscript(cnt_v, rv),
                    ),
                ),
            ))
            what = (
                f"{array} holds the offsets the counts in {counts} give the rows "
                f"of {want.owner} ({array}[0] == 0 and {array}[r + 1] == "
                f"{array}[r] + {counts}[r])"
            )
            rr = Var("r")
            claimed = LogicalAnd((
                Comparison(Subscript(arr_v, 0), "==", 0),
                Forall(
                    ((rr, FinType(rows)),),
                    Comparison(
                        Subscript(arr_v, _plus(rr, 1)), "==",
                        Subscript(arr_v, rr) + Subscript(cnt_v, rr),
                    ),
                ),
            ))
            failure = (
                f"{array} does not hold the offsets the counts in {counts} give "
                f"the rows of {want.owner}"
            )

        statement = (
            f"{what} where {slot.label} is called at {where}, after {want.writer} "
            f"wrote {array}"
        )

        def decide(hyps: Sequence[Hypothesis]) -> Any:
            return _hypotheses.discharge(
                domain, goal, hyps, integral=self.integral_arrays(),
                known=self.known_names(), nonneg=set(self.sizes), reflected=reflected,
                description=(
                    f"points at which a cell of {array} breaks the requirement of "
                    f"{slot.label} where the hypotheses used hold"
                ),
            )

        outcome = decide(offered)
        preserved = (
            self.preserved.get(array) if want.kind in ("element", "nat") else None
        )
        if not outcome.decided and preserved is not None:
            offered = (*offered, preserved)
            outcome = decide(offered)
        common: dict[str, Any] = {
            "call": slot.label, "kernel": kernel, "definition": slot.kernel.definition,
            "where": where, "param": want.param, "array": array, "kind": want.kind,
            "writer": want.writer, "statement": statement, "claim": claimed,
            "offered": tuple(offered),
        }
        weak = self.weakly_supported(outcome.used) if outcome.decided else []
        if outcome.decided and not weak:
            return (
                Requirement(**common, used=outcome.used, question=outcome.question),
                [],
            )
        if weak:
            reason = (
                "decided under "
                + "; ".join(h.source for h in outcome.used)
                + ", and checked all the same, since "
                + "; ".join(weak)
            )
            common["used"], common["question"] = outcome.used, outcome.question
        elif outcome.contradicting:
            reason = outcome.reason
        elif offered:
            reason = (
                "the hypotheses that held at the call leave room for a cell that "
                f"breaks it: {outcome.reason}"
            )
        else:
            reason = (
                f"nothing that held at the call says what {want.writer} left in {array}"
            )
        if outcome.unstated:
            shown = list(outcome.unstated[:3])
            more = len(outcome.unstated) - len(shown)
            reason += (
                "; isl cannot state " + "; ".join(shown)
                + (f"; and {more} more" if more else "")
                + ", which is read as saying nothing"
            )
        if notes and not weak:
            reason += "; " + "; ".join(notes)
        flag = self.fresh(f"{_NON_WORD_RE.sub('_', slot.label)}_{want.param}_ok")
        why = (
            f"what decided it rests on facts no run bore out ({'; '.join(weak)})"
            if weak
            else "nothing decided what it left there"
        )
        message = (
            f"the compiled program {self.program} stops before {slot.label} at "
            f"{where}: {failure}, which the contract of {kernel} checks when it "
            f"is called. {want.writer} wrote {array} before the call, and {why}, "
            f"so the program checks it where the native {kernel} is refused"
        )
        statements = []
        for check_id, inames, check_domain, breaks in checks:
            self.register(check_domain)
            statements.append(
                Stmt(
                    id=check_id, inames=tuple(inames), domain=check_domain,
                    assignee=Access(flag, (0,)), expr=1, kind="assign",
                    guard=breaks, where=where, order=(0, *(0,) * len(inames)),
                    unnarrowed=((render(breaks), _NOT_AFFINE),),
                )
            )
        if table is not None:
            self.adopt(table)
        return (
            Requirement(**common, reason=reason, flag=flag, message=message),
            statements,
        )

    def reflections(self, dims: Sequence[str]) -> Reflections:
        table = Reflections()
        table.reserve(self.taken)
        table.reserve(dims)
        table.reserve(self.sizes)
        for name, expr in self.reflected:
            table.adopt(name, expr)
        return table

    def adopt(self, table: Reflections) -> None:
        known = {n for n, _ in self.reflected}
        for name, expr in table.items():
            if name not in known:
                self.reflected.append((name, expr))
                self.taken.add(name)

    def register(self, domain: isl.Set) -> None:
        for name in domain.get_var_names(isl.dim_type.set):
            self.taken.add(name)

    @staticmethod
    def guarded(stmt: Stmt, flags: Sequence[str]) -> Stmt:
        if not flags:
            return stmt
        oks = [Comparison(Subscript(Var(f), 0), "==", 0) for f in flags]
        parts = [*oks, *([stmt.guard] if stmt.guard is not None else [])]
        guard = parts[0] if len(parts) == 1 else LogicalAnd(tuple(parts))
        loops = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
        return dataclasses.replace(
            stmt, guard=guard,
            unnarrowed=(*((render(ok), _NOT_AFFINE) for ok in oks), *stmt.unnarrowed),
            path=((*( (ok, loops) for ok in oks), *stmt.path) if stmt.path else ()),
        )

    def zeros(self, name: str, typ: ArrType, made: _Made, block: int) -> Stmt:
        typ = _rename_type(typ, {}, self.resolved)
        if any(typ.ragged):
            raise TraceError(
                f"{self.program} makes {name} at {made.where}, and the kernels "
                f"it is passed to read it as a ragged array. An array a "
                "program makes is a temporary of the lowered kernel, which has "
                "no offsets for its rows; make it a parameter of the program"
            )
        if typ.domain is not None:
            inames = tuple(self.fresh("i") for _ in range(typ.domain.ndim))
            domain = typ.domain.isl_set(inames)
        else:
            inames = tuple(self.fresh("i") for _ in typ.axes)
            domain = domain_set(inames, typ.axes)
        return Stmt(
            id=f"{name}.zeros", inames=inames, domain=domain,
            assignee=Access(name, tuple(Var(i) for i in inames)),
            expr=0, kind="assign", guard=None, where=made.where,
            order=(block, *(0,) * len(inames)),
        )

    def resolved_stmt(self, stmt: Stmt) -> Stmt:
        if not self.resolved:
            return stmt
        exprs = self.resolved
        return dataclasses.replace(
            stmt,
            domain=rename_set(stmt.domain, {}, exprs),
            assignee=rename_expr(stmt.assignee, {}, exprs),
            expr=rename_expr(stmt.expr, {}, exprs),
            guard=None if stmt.guard is None else rename_expr(stmt.guard, {}, exprs),
            loop_domain=(
                None
                if stmt.loop_domain is None
                else rename_set(stmt.loop_domain, {}, exprs)
            ),
            path=tuple(
                (rename_expr(c, {}, exprs), rename_set(pts, {}, exprs))
                for c, pts in stmt.path
            ),
        )

