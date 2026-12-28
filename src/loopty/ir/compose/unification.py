"""Size/shape/type unification and call-binding methods for :class:`_Composer`."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, NoReturn

import islpy as isl
import numpy as np
from lanky.prelude import FinType, Refined
from lanky.terms import (
    Var,
    init_args,
    structurally_equal,
)

from loopty import _lazy_module
from loopty.ir.compose.recorder import (
    _SHAPE_OF,
    _SIZE_OF,
    ProgramValue,
    _Call,
    _Done,
    _Made,
    _Want,
)
from loopty.ir.compose.renaming import (
    _NON_WORD_RE,
    _is_int_leaf,
    _names_in,
    _plus,
    _ragged_axes,
    _rename_domain,
    _rename_type,
    _same,
    _same_domain,
    _scaled,
    _shape_text,
    _shifted,
    _shown,
    _tidy,
    rename_expr,
    rename_set,
)
from loopty.ir.contract import (
    CHECKED_STORAGE,
    holds_natively,
    integral_sort,
    native_storage,
    sort_bound,
    storage_wanted,
)
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.table import Table, passed_message
from loopty.ir.term import (
    Access,
    ArrType,
    Binder,
    Callsite,
    Fiber,
    Reduction,
    ScopedTemp,
    Stmt,
    Term,
    declared_layout,
)
from loopty.ir.trace import TraceError

_hypotheses: Any = _lazy_module("loopty.verify.hypotheses", globals(), "_hypotheses")

# {{{ composing


_CALLEE = "@"
_NOT_AFFINE = "reads an array or is not affine"


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float | complex | np.number | np.bool_)


def _order(stmt: Stmt) -> tuple[int, ...]:
    return tuple(stmt.order) if stmt.order else (0,) * (len(stmt.inames) + 1)


def _own_names(term: Term) -> list[str]:
    out: list[str] = []

    def add(name: str) -> None:
        if name not in out:
            out.append(name)

    def collect_reductions(node: Any, sets: list[Any]) -> None:
        if isinstance(node, Reduction):
            for iname in node.inames:
                add(iname)
            sets.append(node.domain)
            collect_reductions(node.body, sets)
        elif isinstance(node, Access):
            collect_reductions(node.indices, sets)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                collect_reductions(arg, sets)
        elif isinstance(node, tuple | list):
            for item in node:
                collect_reductions(item, sets)

    sets: list[Any] = []
    for stmt in (*term.stmts, *term.evaluations):
        for iname in stmt.inames:
            add(iname)
        sets.append(stmt.domain)
        if stmt.loop_domain is not None:
            sets.append(stmt.loop_domain)
        for source in (stmt.expr, stmt.guard, stmt.assignee):
            collect_reductions(source, sets)
    known = set(term.param_names) | set(term.sizes) | {s for s, _ in term.reflected}
    for obj in sets:
        for kind in (isl.dim_type.set, isl.dim_type.param):
            for name in obj.get_var_names(kind):
                if name not in known:
                    add(name)
    return out


def _binders(term: Term) -> tuple[Binder, ...]:
    from loopty.ir.handles import binders_of

    return binders_of(term)


def _fin_bound(sort: Any) -> Any:
    base = sort.base if isinstance(sort, Refined) else sort
    return base.bound if isinstance(base, FinType) else None


def _through(offsets: str | None) -> str:
    return "through its own offsets" if offsets is None else f"through {offsets}"


_THEOREM_STANDINGS: dict[int, tuple[Any, str | None]] = {}


def _theorem_standing(theorem: Any) -> str | None:
    found = _THEOREM_STANDINGS.get(id(theorem))
    if found is not None and found[0] is theorem:
        return found[1]
    name = getattr(theorem, "__name__", None) or getattr(theorem, "qualname", "theorem")
    try:
        from lanky.ledger import STATUS_STRENGTH
        from lanky.oracles.test import TestOracle

        fact = theorem.fact()
        if fact.is_cited:
            why: str | None = f"the cited claim {name} is assumed on its source"
        elif fact.rests_on:
            why = (
                f"{name} rests on {', '.join(fact.rests_on)}, whose status the "
                "program does not know"
            )
        else:
            tested = TestOracle().establish(fact) or fact
            if STATUS_STRENGTH[tested.status] < 1:
                reason = tested.provenance.get("untested") or tested.provenance.get(
                    "reason"
                )
                why = f"{name} is {tested.status.value}" + (
                    f" ({reason})" if reason else ""
                )
            elif tested.provenance.get("goal_reached") == 0:
                why = f"{name} passed no draw at which its goal's guard held"
            else:
                why = None
    except Exception as exc:  # noqa: BLE001
        why = f"{name} could not be tested: {type(exc).__name__}: {exc}"
    _THEOREM_STANDINGS[id(theorem)] = (theorem, why)
    return why


def _reflected_spelling(expr: Any) -> str | None:
    if not isinstance(expr, SUBSCRIPT_TYPES) or not isinstance(
        expr.aggregate, VAR_TYPES
    ):
        return None
    index = expr.index
    if isinstance(index, tuple):
        if len(index) != 1:
            return None
        index = index[0]
    if not isinstance(index, VAR_TYPES):
        return None
    return f"nl_{expr.aggregate.name}_{index.name}"


def _laid_out(term: Term, typ: ArrType, read_through: Any) -> bool:
    if read_through is None or len(typ.axes) != 1:
        return False
    owner, counts = read_through
    if not _same(typ.axes[0], _plus(term.array_types[owner].axes[0], 1)):
        return False
    counts_type = term.array_types.get(counts)
    if not isinstance(counts_type, ArrType):
        return False
    sort = counts_type.dtype
    sort = sort.base if isinstance(sort, Refined) else sort
    return isinstance(sort, FinType) or getattr(sort, "name", None) == "Nat"



class _ComposerUnificationMixin:
    def fresh(self, stem: str) -> str:
        name, suffix = stem, 0
        while name in self.taken:
            name = f"{stem}_{suffix}"
            suffix += 1
        self.taken.add(name)
        return name

    def label(self, kernel: str) -> str:
        count = self.calls.get(kernel, 0)
        while True:
            count += 1
            label = kernel if count == 1 else f"{kernel}@{count}"
            spelled = _NON_WORD_RE.sub("_", label)
            if spelled not in self.labels:
                break
        self.calls[kernel] = count
        self.labels.add(spelled)
        return label

    def resolve(self, expr: Any) -> Any:
        return rename_expr(expr, {}, self.resolved) if self.resolved else expr

    def equate(self, first: Any, second: Any) -> bool:
        candidates = [
            (self.sizes.index(alone.name), alone.name, other)
            for alone, other in ((first, second), (second, first))
            if isinstance(alone, VAR_TYPES)
            and alone.name in self.sizes
            and alone.name not in _names_in(other)
        ]
        if not candidates:
            return self.equate_shifted(first, second) or self.equate_scaled(
                first, second
            )
        _, size, value = max(candidates, key=lambda c: c[0])
        self.eliminate(size, value)
        return True

    def equate_shifted(self, first: Any, second: Any) -> bool:
        one, other = _shifted(first), _shifted(second)
        if one is None or other is None:
            return False
        (a, c), (b, d) = one, other
        if a == b or a not in self.sizes or b not in self.sizes:
            return False
        if c == d:
            younger, older = sorted((a, b), key=self.sizes.index, reverse=True)
            self.eliminate(younger, Var(older))
        elif c < d:
            self.eliminate(a, _plus(Var(b), d - c))
        else:
            self.eliminate(b, _plus(Var(a), c - d))
        return True

    def equate_scaled(self, first: Any, second: Any) -> bool:
        one, other = _scaled(first), _scaled(second)
        if one is None or other is None:
            return False
        (a, c), (b, d) = one, other
        if a == b or c != d or a not in self.sizes or b not in self.sizes:
            return False
        younger, older = sorted((a, b), key=self.sizes.index, reverse=True)
        self.eliminate(younger, Var(older))
        return True

    def eliminate(self, size: str, value: Any) -> None:
        value = self.resolve(value)
        self.resolved = {
            name: rename_expr(expr, {}, {size: value})
            for name, expr in self.resolved.items()
        }
        self.resolved[size] = value
        self.sizes.remove(size)

    def term(self) -> Term:
        for event in self.recorder.events:
            if isinstance(event, _Made):
                self.made[event.value.name] = event
                maker = "Arr.zeros" if event.declared is not None else "Arr.zeros_like"
                who = f"the {maker} at {event.where}"
                self.writers.setdefault(event.value.name, who)
                self.last_writer[event.value.name] = who
                self.slots.append((event, self.blocks))
                self.blocks += 1
            else:
                self.slots.append(self.call(event))
        for name, made in self.made.items():
            if name not in self.types:
                continue
            like = made.value.like
            while like is not None and like.name not in self.types:
                like = like.like
            if like is not None:
                self.shaped_like(name, like.name, made.where)
            if made.declared is not None:
                self.shaped_declared(name, made)
            self.stored_like(name, made)
        return self.finish()

    def shaped_declared(self, name: str, made: _Made) -> None:
        mine = self.types[name]
        sizes = {k: self.size_value(v, made) for k, v in (made.sizes or {}).items()}
        if isinstance(made.declared, tuple):
            axes = tuple(self.size_value(axis, made) for axis in made.declared)
            if mine.domain is not None or any(mine.ragged) or len(mine.axes) != len(
                axes
            ):
                raise TraceError(
                    f"{self.program} makes {name} at {made.where} of "
                    f"{len(axes)} axes, and {self.origin[name]} wants it "
                    f"{_shape_text(mine)} of {len(mine.axes)}"
                )
            for k, (first, second) in enumerate(zip(mine.axes, axes, strict=True)):
                first, second = self.resolve(first), self.resolve(second)
                if _same(first, second) or self.equate(first, second):
                    continue
                raise TraceError(
                    f"{self.program} makes {name} at {made.where} with an axis {k} "
                    f"of length {_shown(second)}, and {self.origin[name]} wants "
                    f"it of length {_shown(first)}; nothing says the two agree"
                )
            return
        theirs = ArrType(
            axes=(), dtype=mine.dtype, ragged=(),
            domain=_rename_domain(made.declared, {}, sizes),
        )
        self.shaped_over(name, mine, theirs, "with Arr.zeros", made.where)

    def size_value(self, value: Any, made: _Made) -> Any:
        if _is_int_leaf(value):
            return int(value)
        if not isinstance(value, EXPR_NODE_TYPES):
            raise TraceError(
                f"{self.program} gives Arr.zeros at {made.where} the size "
                f"{value!r}, which is neither a number nor a size of its arrays "
                "(x.dom.size)"
            )
        exprs = {}
        for found in _names_in(value):
            if found.startswith(_SHAPE_OF + ":"):
                _tag, array, axis = found.split(":")
                exprs[found] = self.shape_axis(array, int(axis), made)
                continue
            if not found.startswith(_SIZE_OF + ":"):
                raise TraceError(
                    f"{self.program} gives Arr.zeros at {made.where} a size "
                    f"that names {found}, which is no size of its arrays; write "
                    "x.dom.size for the length of an array x"
                )
            _tag, array, fixed = found.split(":")
            index = tuple(int(k) for k in fixed.split(",") if k)
            exprs[found] = self.axis_size(array, index, made)
        return self.resolve(_tidy(rename_expr(value, {}, exprs)))

    def shape_axis(self, array: str, axis: int, made: _Made) -> Any:
        typ = self.types.get(array)
        spelled = f"{array}.shape[{axis}]"
        if not isinstance(typ, ArrType):
            raise TraceError(
                f"{self.program} sizes the array it makes at {made.where} by "
                f"{spelled}, and {array} is passed to no kernel, which would "
                "give it a type to read the size off"
            )
        if typ.domain is not None or any(typ.ragged):
            raise TraceError(
                f"{self.program} reads {spelled} at {made.where}, and only a dense "
                f"array has a shape; {array} is {_shape_text(typ)}"
            )
        axes = _rename_type(typ, {}, self.resolved).axes
        if not -len(axes) <= axis < len(axes):
            raise TraceError(
                f"{self.program} reads {spelled} at {made.where}, and {array} has "
                f"{len(axes)} axes: natively it raises IndexError at every size"
            )
        return axes[axis]

    def axis_size(self, array: str, index: tuple[int, ...], made: _Made) -> Any:
        axis = len(index)
        typ = self.types.get(array)
        if not isinstance(typ, ArrType):
            raise TraceError(
                f"{self.program} sizes the array it makes at {made.where} by "
                f"{array}.dom, and {array} is passed to no kernel, which would "
                "give it a type to read the size off"
            )
        typ = _rename_type(typ, {}, self.resolved)
        if typ.domain is not None:
            if axis != 0 or not hasattr(typ.domain, "binders"):
                raise TraceError(
                    f"{self.program} reads the size of axis {axis} of {array}, an "
                    f"array over {typ.domain}, at {made.where}; read the first "
                    "axis of a domain, or the axes of a dense array"
                )
            return typ.domain.binders[0][1]
        if axis >= len(typ.axes) or typ.ragged[axis]:
            why = (
                "it does not have"
                if axis >= len(typ.axes)
                else "is ragged: its length is a row's"
            )
            raise TraceError(
                f"{self.program} reads the size of axis {axis} of {array} at "
                f"{made.where}, which {why}"
            )
        if index:
            fiber = Fiber(
                made=made.value.name, where=made.where, array=array,
                index=index, extents=typ.axes[:axis],
            )
            for position, (k, extent) in enumerate(
                zip(index, fiber.extents, strict=True)
            ):
                if isinstance(extent, int | np.integer) and k >= extent:
                    raise TraceError(
                        f"{self.program} makes {made.value.name} at "
                        f"{made.where} with {fiber.spelled}.size, and axis "
                        f"{position} of {array} has {int(extent)} cells as "
                        f"{self.origin[array]}, so {fiber.spelled} is no fiber "
                        "of it: natively it raises IndexError at every size"
                    )
            self.fibers.append(fiber)
        return typ.axes[axis]

    def refuse(self, call: _Call, message: str) -> NoReturn:
        raise TraceError(
            f"{self.program} calls {call.kernel.__name__} at {call.where}: {message}"
        )

    def call(self, call: _Call) -> _Done:
        kernel = call.kernel
        try:
            term = kernel.term
        except Exception as exc:
            raise TraceError(
                f"{self.program} calls {kernel.__name__} at {call.where}, whose "
                f"body cannot be traced: {type(exc).__name__}: {exc}"
            ) from exc
        if term.result is not None:
            self.refuse(
                call,
                f"{kernel.__name__} is a rule, which returns its value "
                f"({term.result} of its term) and writes none of its "
                "arguments, and a program's term is what its kernels write into "
                "the arrays it passes them. Call it inside a kernel, where its "
                f"call is a value: y[i] = {kernel.__name__}(...)",
            )
        label = self.label(getattr(kernel, "_base_name", kernel.__name__))
        names: dict[str, str] = {}
        exprs: dict[str, Any] = {}
        arrays: dict[str, str] = {}
        literals: list[tuple[str, Any]] = []
        written = {stmt.assignee.array for stmt in term.stmts}
        for param, typ in term.params:
            value = call.bound[param]
            mine = isinstance(value, ProgramValue) and value._recorder is self.recorder
            if isinstance(typ, ArrType):
                if isinstance(value, Table):
                    self.refuse(call, passed_message(param, value))
                if not mine:
                    self.refuse(
                        call,
                        f"its argument {param} is {type(value).__name__} "
                        f"{value!r}, which is neither a parameter of "
                        f"{self.program} nor an array it made with "
                        "Arr.zeros_like(...). A program's term has no other "
                        "arrays; pass it in, or make it with Arr.zeros_like",
                    )
                if value.name in arrays.values():
                    other = next(p for p, v in arrays.items() if v == value.name)
                    writes = [p for p in (other, param) if p in written]
                    if writes:
                        self.refuse(
                            call,
                            f"it is given {value.name} as both {other} and "
                            f"{param}, and it writes {' and '.join(writes)}: two "
                            "array parameters of a kernel may not share storage "
                            "where it writes either, which its contract checks "
                            "at every call",
                        )
                self.claim(value.name, "array", call, param)
                arrays[param] = names[param] = value.name
            elif mine:
                if value.made:
                    self.refuse(
                        call,
                        f"it is given the array {value.name} for its scalar "
                        f"parameter {param}",
                    )
                self.claim(value.name, "scalar", call, param)
                names[param] = value.name
            elif _is_number(value):
                number = value.item() if isinstance(value, np.generic) else value
                self.integral_literal(call, param, typ, number)
                literals.append((param, typ))
                exprs[param] = number
            else:
                self.refuse(
                    call,
                    f"its scalar argument {param} is {value!r}, which is "
                    f"neither a parameter of {self.program} nor a number",
                )
        exprs.update(self.unify(call, term, names, exprs))
        for param, typ in term.params:
            if not isinstance(typ, ArrType) and param in names:
                self.settle_type(
                    names[param], _rename_type(typ, names, exprs), call, param
                )
        for param, typ in literals:
            renamed = _rename_type(_rename_type(typ, names, exprs), {}, self.resolved)
            self.literal(call, term, param, renamed, exprs[param])
        self.settle_layout(call, term, arrays)
        wants = self.requirements_of(call, term, arrays)
        claimed: dict[str, Any] = {
            param: Var(names[param]) for param, _ in term.params if param in names
        }
        claimed.update(exprs)
        for name, values in term.tables:
            names[name] = self.table_name(name, values)
            claimed[name] = Var(names[name])
        if term.post is not None:
            for name in sorted(_hypotheses.free_in(term.post) - set(claimed)):
                claimed[name] = Var(f"{name}@{label}")
        post = None if term.post is None else _hypotheses.substitute(term.post, claimed)
        types = {p: _rename_type(t, names, exprs) for p, t in term.params}

        call_origin = f"{kernel.__name__} at {call.where}"
        for name, typ in term.temporaries:
            local = names[name] = self.fresh(name)
            self.kernel_locals.append(local)
            self.types[local] = _rename_type(typ, names, exprs)
            self.origin[local] = call_origin
        for name, source in term.temporaries_like:
            origin = names[source]
            if origin in self.made:
                self.stored_like(names[name], self.made[origin])
            else:
                self.inherits.append((names[name], origin))
        for name in _own_names(term):
            if name not in names and name not in exprs:
                names[name] = self.fresh(name)
        for st in term.scoped_temporaries:
            self.scoped_temporaries.append(
                ScopedTemp(
                    name=names[st.name], typ=_rename_type(st.typ, names, exprs),
                    scope=tuple(names[i] for i in st.scope), memory=st.memory,
                )
            )
        for symbol, expr in term.reflected:
            renamed_e = rename_expr(expr, names, exprs)
            names[symbol] = self.fresh(_reflected_spelling(renamed_e) or symbol)
            self.reflected.append((names[symbol], renamed_e))

        for condition in term.size_conditions:
            self.size_conditions.append(
                (rename_expr(condition.expr, names, exprs), condition.where)
            )

        start = self.blocks
        stmts: list[Stmt] = []
        top = 0
        for stmt in (*term.stmts, *term.evaluations):
            order = _order(stmt)
            top = max(top, order[0] + 1)
            stmts.append(
                Stmt(
                    id=(
                        f"{names[stmt.assignee.array]}.zeros"
                        if stmt.id.endswith(".zeros")
                        else f"{label}.{stmt.id}"
                    ),
                    inames=tuple(names[i] for i in stmt.inames),
                    domain=rename_set(stmt.domain, names, exprs),
                    assignee=rename_expr(stmt.assignee, names, exprs),
                    expr=rename_expr(stmt.expr, names, exprs),
                    kind=stmt.kind,
                    guard=(
                        None
                        if stmt.guard is None
                        else rename_expr(stmt.guard, names, exprs)
                    ),
                    where=stmt.where,
                    order=(order[0] + self.blocks, *order[1:]),
                    loop_domain=(
                        None
                        if stmt.loop_domain is None
                        else rename_set(stmt.loop_domain, names, exprs)
                    ),
                    unnarrowed=stmt.unnarrowed,
                    exactness=stmt.exactness,
                    text=stmt.text,
                    spelled=stmt.spelled or stmt.inames,
                    unrolled=stmt.unrolled,
                    path=tuple(
                        (
                            rename_expr(c, names, exprs),
                            rename_set(pts, names, exprs),
                        )
                        for c, pts in stmt.path
                    ),
                    lets=tuple(rename_expr(item, names, exprs) for item in stmt.lets),
                )
            )
        self.blocks += top
        for stmt in stmts:
            self.writers.setdefault(stmt.assignee.array, call_origin)
            self.last_writer[stmt.assignee.array] = call_origin
        binders = tuple(
            dataclasses.replace(
                b, name=names[b.name], scope=(label, *b.scope)
            )
            for b in _binders(term)
            if b.name in names
        )
        callsites = (
            Callsite(
                (label,), getattr(kernel, "_base_name", kernel.__name__), call.where,
                (*arrays.items(), *((n, names[n]) for n, _ in term.temporaries)),
            ),
            *(
                dataclasses.replace(
                    site, labels=(label, *site.labels),
                    arrays=tuple((p, names.get(a, a)) for p, a in site.arrays),
                )
                for site in term.callsites
            ),
        )
        return _Done(
            label=label, kernel=kernel, where=call.where, start=start,
            stmts=stmts, post=post, types=types, arrays=dict(arrays),
            written={s.assignee.array for s in stmts}, wants=wants,
            uses=call.uses, binders=binders, callsites=callsites,
        )

    def claim(self, name: str, kind: str, call: _Call, param: str) -> None:
        known = self.kinds.setdefault(name, kind)
        if known != kind:
            self.refuse(
                call,
                f"it is given {name} for its {kind} parameter {param}, and "
                f"{name} is {'an' if known == 'array' else 'a'} {known} where "
                f"{self.origin.get(name, 'another parameter of this call')} is "
                "given it",
            )

    def integral_literal(
        self, call: _Call, param: str, sort: Any, value: Any
    ) -> None:
        if not integral_sort(sort):
            return
        if isinstance(value, bool) or not isinstance(value, int):
            hint = (
                f", so pass int({value!r}) if that is what is meant"
                if isinstance(value, float) and value.is_integer()
                else ""
            )
            self.refuse(
                call,
                f"its scalar parameter {param} is declared {sort}, and it is "
                f"given {value!r}, which is not an integer; a value of an "
                f"integral sort has to be passed as one{hint}",
            )

    def literal(
        self, call: _Call, term: Term, param: str, sort: Any, value: Any
    ) -> None:
        if not integral_sort(sort):
            return
        base = sort.base if isinstance(sort, Refined) else sort
        if isinstance(base, FinType) and not isinstance(base.bound, int | np.integer):
            self.refuse(
                call,
                f"its scalar parameter {param} is declared {sort}, and it is "
                f"given the number {value}. Whether {value} is a point of "
                f"{sort} depends on {_shown(base.bound)}, which is known only "
                "when the call is made, and the compiled program is one call, "
                "whose contract checks its own parameters and nothing else. "
                f"Pass {value} as a parameter of {self.program}",
            )
        low, high = sort_bound(sort, {}) or (None, None)
        if low is not None and (value < low or (high is not None and value >= high)):
            allowed = f"{low} <= {param}" + ("" if high is None else f" < {high}")
            self.refuse(
                call,
                f"its scalar parameter {param} is given {value}, which is not "
                f"a value of {sort}: {param} has to satisfy {allowed}, as the "
                f"contract of {term.name} would say at the call",
            )

    def requirements_of(
        self, call: _Call, term: Term, arrays: Mapping[str, str]
    ) -> list[_Want]:
        from loopty.ir.idx import Distinct

        counts: dict[str, str] = {}
        offsets_of: dict[str, tuple[str, str]] = {}
        for owner, typ in term.params:
            if not isinstance(typ, ArrType):
                continue
            for size, ragged in zip(typ.axes, typ.ragged, strict=True):
                if not ragged or not isinstance(size, VAR_TYPES):
                    continue
                if size.name in arrays:
                    counts.setdefault(size.name, owner)
                offsets = term.offsets_of(size.name)
                if offsets is not None and offsets in arrays:
                    offsets_of.setdefault(offsets, (owner, size.name))

        wants: list[_Want] = []
        for param, typ in term.params:
            if not isinstance(typ, ArrType):
                continue
            name = arrays[param]
            writer = self.last_writer.get(name)
            if param in counts:
                if name not in self.seen_counts and writer is not None:
                    self.deferred_counts.append(name)
                self.seen_counts.add(name)
            if isinstance(typ.dtype, Distinct):
                layout = declared_layout(term.params, term.offsets).get(param, ())
                origins = [name, *(arrays[i] for i in layout if i in arrays)]
                if any(i in self.last_writer for i in origins) or name in self.made:
                    self.refuse(
                        call,
                        f"{param} requires distinct indices from {name}, whose "
                        "values or layout come from an earlier write. Make the calls "
                        "separately so the contract checks uniqueness at entry",
                    )
            if writer is None:
                if param in offsets_of:
                    self.read_through.add(name)
                continue
            element = typ.dtype.base if isinstance(typ.dtype, Refined) else typ.dtype
            if param in counts:
                owner = arrays[counts[param]]
                if owner not in self.stored_counts:
                    self.stored_counts[owner] = self.fresh(f"stored_{name}")
                wants.append(
                    _Want(
                        "counts", param, name, writer, owner=owner,
                        counts=self.stored_counts[owner],
                    )
                )
            if isinstance(element, FinType):
                wants.append(_Want("element", param, name, writer))
            elif (
                getattr(element, "name", None) == "Nat"
                and param not in counts
                and not _laid_out(term, typ, offsets_of.get(param))
            ):
                wants.append(_Want("nat", param, name, writer))
            if param in offsets_of:
                owner, family = offsets_of[param]
                if name not in self.read_through and name not in self.deferred:
                    self.deferred.append(name)
                wants.append(
                    _Want(
                        "layout", param, name, writer,
                        owner=arrays[owner], counts=arrays.get(family, family),
                    )
                )
                self.read_through.add(name)
        once: dict[tuple[str, str, str, str], _Want] = {}
        for want in wants:
            once.setdefault((want.kind, want.array, want.owner, want.counts), want)
        order = {"counts": 0, "layout": 1}
        return sorted(once.values(), key=lambda w: order.get(w.kind, 2))

    def settle_type(self, name: str, typ: Any, call: _Call, param: str) -> None:
        here = f"{call.kernel.__name__}'s {param}"
        known = self.types.get(name)
        if known is None:
            self.types[name] = typ
            self.origin[name] = here
            return
        mine = _rename_type(typ, {}, self.resolved)
        theirs = _rename_type(known, {}, self.resolved)
        if isinstance(mine, ArrType) and isinstance(theirs, ArrType) and (
            mine.domain is not None or theirs.domain is not None
        ):
            if (
                mine.domain is None
                or theirs.domain is None
                or not _same_domain(mine.domain, theirs.domain)
            ):
                self.refuse(
                    call,
                    f"its {param} is {_shape_text(mine)}, and {name}, which it "
                    f"is given there, is {_shape_text(theirs)} as "
                    f"{self.origin[name]}; nothing says the two have the same points",
                )
            if mine.layout is not None:
                if theirs.layout is not None and mine.layout is not theirs.layout:
                    self.refuse(
                        call,
                        f"{name} is passed through two declared layouts, "
                        f"{mine.layout.name} and {theirs.layout.name}",
                    )
                if theirs.layout is None:
                    self.types[name] = dataclasses.replace(known, layout=mine.layout)
        first = mine.dtype if isinstance(mine, ArrType) else mine
        second = theirs.dtype if isinstance(theirs, ArrType) else theirs
        if str(first) != str(second):
            what = "the elements of " if isinstance(mine, ArrType) else ""
            self.refuse(
                call,
                f"it declares {what}{param} as {first}, and {what}{name}, which "
                f"it is given there, {'are' if what else 'is'} {second} as "
                f"{self.origin[name]}. The lowered program declares {name} once, "
                "so the kernels it is passed to have to declare it alike",
            )

    def unify(
        self,
        call: _Call,
        term: Term,
        names: Mapping[str, str],
        exprs: Mapping[str, Any],
    ) -> dict[str, Any]:
        params = dict(term.params)
        arrays = {p: names[p] for p, t in term.params if isinstance(t, ArrType)}
        fresh = {n for n in arrays.values() if n not in self.types}
        sizes = [n for n in term.sizes if n not in params]

        def add_sizes(cand_names: Any) -> None:
            for n in cand_names:
                if n not in params and n not in sizes:
                    sizes.append(n)

        for _, typ in term.params:
            sort = typ.dtype if isinstance(typ, ArrType) else typ
            add_sizes(_names_in(_fin_bound(sort)))
            if not isinstance(typ, ArrType):
                continue
            if typ.domain is not None:
                add_sizes(sorted(typ.domain.size_names()))
                continue
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True):
                if not ragged:
                    add_sizes(_names_in(axis))

        marks = {name: _CALLEE + name for name in sizes}
        marked = {**marks, **names}
        bound: dict[str, Any] = {}
        pending: list[tuple[str, int | None, Any, bool, Any, bool]] = []
        for param, typ in term.params:
            if not isinstance(typ, ArrType) or arrays[param] not in self.types:
                continue
            known = self.types[arrays[param]]
            if typ.domain is not None or known.domain is not None:
                pending.extend(
                    self.domain_equations(
                        call, param, arrays[param], typ, known, marked, exprs
                    )
                )
                continue
            if len(known.axes) != len(typ.axes):
                self.refuse(
                    call,
                    f"its {param} has {len(typ.axes)} axes, and "
                    f"{arrays[param]}, which it is given there, has "
                    f"{len(known.axes)} as {self.origin[arrays[param]]}",
                )
            for k, (axis, ragged) in enumerate(zip(typ.axes, typ.ragged, strict=True)):
                pending.append((
                    param, k, rename_expr(axis, marked, exprs),
                    ragged, known.axes[k], known.ragged[k],
                ))
            mine_b, theirs_b = _fin_bound(typ.dtype), _fin_bound(known.dtype)
            if mine_b is not None and theirs_b is not None:
                pending.append((
                    param, None, rename_expr(mine_b, marked, exprs),
                    False, theirs_b, False,
                ))
        while pending:
            waiting = [
                item for item in pending if not self.settle(call, arrays, item, bound)
            ]
            progressed = len(waiting) < len(pending)
            pending = waiting
            if progressed or not pending:
                continue
            loose = next(
                name
                for item in pending
                for name in _names_in(rename_expr(item[2], {}, bound))
                if name.startswith(_CALLEE)
            )
            bound[loose] = Var(self.new_size(loose[len(_CALLEE) :]))
        for name in sizes:
            if marks[name] not in bound:
                bound[marks[name]] = Var(self.new_size(name))
        out = {name: bound[marks[name]] for name in sizes}
        first: dict[str, str] = {}
        for param, typ in term.params:
            if isinstance(typ, ArrType):
                renamed = _rename_type(typ, names, {**exprs, **out})
                given = first.setdefault(arrays[param], param)
                if given != param and arrays[param] in fresh:
                    self.same_shape(call, given, param, arrays[param], renamed)
                self.settle_type(arrays[param], renamed, call, param)
        return out

    def same_shape(
        self, call: _Call, first: str, param: str, name: str, typ: ArrType
    ) -> None:
        from loopty.ir.domain import Union

        known = _rename_type(self.types[name], {}, self.resolved)
        mine = _rename_type(typ, {}, self.resolved)
        refused = f"it is given {name} for both {first} and {param}"
        pairs: list[tuple[Any, Any]] = []
        if mine.domain is not None or known.domain is not None:
            if (
                mine.domain is None
                or known.domain is None
                or type(mine.domain) is not type(known.domain)
                or mine.domain.ndim != known.domain.ndim
                or (
                    isinstance(mine.domain, Union)
                    and mine.domain.piece_ranks != known.domain.piece_ranks
                )
            ):
                self.refuse(
                    call,
                    f"{refused}, which it declares {_shape_text(known)} and "
                    f"{_shape_text(mine)}; the two are not one domain",
                )
            pieces = (
                list(zip(mine.domain.pieces, known.domain.pieces, strict=True))
                if isinstance(mine.domain, Union)
                else [(mine.domain, known.domain)]
            )
            for one, other in pieces:
                renamed = dict(zip(one.names, other.names, strict=True))
                pairs.extend(
                    (rename_expr(b, renamed, {}), t)
                    for (_a, b), (_b, t) in zip(
                        one.binders, other.binders, strict=True
                    )
                )
        else:
            if len(mine.axes) != len(known.axes):
                self.refuse(
                    call,
                    f"{refused}, which it declares of {len(known.axes)} and "
                    f"{len(mine.axes)} axes: one array has one shape",
                )
            if mine.ragged != known.ragged:
                self.refuse(
                    call,
                    f"{refused}, which it declares ragged at {_ragged_axes(known)} "
                    f"and at {_ragged_axes(mine)}: one array has one shape",
                )
            pairs.extend(zip(mine.axes, known.axes, strict=True))
        bounds = _fin_bound(mine.dtype), _fin_bound(known.dtype)
        if bounds[0] is not None and bounds[1] is not None:
            pairs.append(bounds)
        for left, right in pairs:
            left, right = self.resolve(left), self.resolve(right)
            if _same(left, right) or self.equate(left, right):
                continue
            self.refuse(
                call,
                f"{refused}, which it declares {_shown(right)} and "
                f"{_shown(left)} long where one array has one length, and "
                "nothing says the two agree",
            )

    def domain_equations(
        self,
        call: _Call,
        param: str,
        name: str,
        typ: ArrType,
        known: ArrType,
        marked: Mapping[str, str],
        exprs: Mapping[str, Any],
    ) -> list[tuple[str, int | None, Any, bool, Any, bool]]:
        from loopty.ir.domain import Union

        mine, theirs = typ.domain, known.domain
        if mine is None or theirs is None:
            self.refuse(
                call,
                f"its {param} is {_shape_text(typ)}, and {name}, which it is "
                f"given there, is {_shape_text(known)} as {self.origin[name]}",
            )
        if type(mine) is not type(theirs) or mine.ndim != theirs.ndim or (
            isinstance(mine, Union) and mine.piece_ranks != theirs.piece_ranks
        ):
            self.refuse(
                call,
                f"its {param} is over {mine}, and {name}, which it is given "
                f"there, is over {theirs} as {self.origin[name]}; the two are "
                "not one domain",
            )
        pairs = (
            list(zip(mine.pieces, theirs.pieces, strict=True))
            if isinstance(mine, Union)
            else [(mine, theirs)]
        )
        out = []
        for first, second in pairs:
            renamed = {**marked, **dict(zip(first.names, second.names, strict=True))}
            for k, ((_, bound), (_, other)) in enumerate(
                zip(first.binders, second.binders, strict=True)
            ):
                if bool(set(first.names).intersection(_names_in(bound))) != bool(
                    set(second.names).intersection(_names_in(other))
                ):
                    continue
                out.append((
                    param, k, rename_expr(bound, renamed, exprs), False, other, False
                ))
        return out

    def new_size(self, stem: str) -> str:
        name = self.fresh(stem)
        self.sizes.append(name)
        return name

    def settle(
        self,
        call: _Call,
        arrays: Mapping[str, str],
        item: tuple[str, int | None, Any, bool, Any, bool],
        bound: dict[str, Any],
    ) -> bool:
        param, k, mine, ragged, theirs, known_ragged = item
        name = arrays[param]
        theirs = self.resolve(theirs)
        if ragged != known_ragged:
            self.refuse(
                call,
                f"axis {k} of its {param} is {'ragged' if ragged else 'dense'}, "
                f"and that axis of {name}, which it is given there, is "
                f"{'ragged' if known_ragged else 'dense'} as {self.origin[name]}",
            )
        if ragged:
            if structurally_equal(mine, theirs):
                return True
            self.refuse(
                call,
                f"the rows of its {param} are counted by {_shown(mine)}, and "
                f"those of {name}, which it is given there, by "
                f"{_shown(theirs)} as {self.origin[name]}",
            )
        mine = self.resolve(rename_expr(mine, {}, bound))
        loose = [f for f in _names_in(mine) if f.startswith(_CALLEE)]
        if isinstance(mine, VAR_TYPES) and loose:
            bound[mine.name] = theirs
            return True
        if loose:
            return False
        if _same(mine, theirs) or self.equate(mine, theirs):
            return True
        if k is None:
            self.refuse(
                call,
                f"it declares the elements of its {param} points of "
                f"Fin({_shown(mine)}), and the elements of {name}, which it is "
                f"given there, are points of Fin({_shown(theirs)}) as "
                f"{self.origin[name]}; nothing says the two agree",
            )
        self.refuse(
            call,
            f"axis {k} of its {param} is {_shown(mine)} long, and that axis of "
            f"{name}, which it is given there, is {_shown(theirs)} long as "
            f"{self.origin[name]}; nothing says the two agree",
        )

    def settle_layout(self, call: _Call, term: Term, arrays: Mapping[str, str]) -> None:
        param_names = {v.name for v in self.recorder.params}
        for param, typ in term.params:
            if not isinstance(typ, ArrType):
                continue
            for size, ragged in zip(typ.axes, typ.ragged, strict=True):
                if not ragged or not isinstance(size, VAR_TYPES):
                    continue
                counts = arrays.get(size.name)
                if counts is None:
                    continue
                if counts not in param_names:
                    self.refuse(
                        call,
                        f"the rows of its {param} are counted by {counts}, an "
                        f"array {self.program} makes; the row lengths of a "
                        "ragged array have to be a parameter of the program, "
                        "so that the call can check the array against them",
                    )
                offsets = term.offsets_of(size.name)
                mine = None if offsets is None else arrays.get(offsets)
                here = f"{call.kernel.__name__} at {call.where}"
                if counts in self.layout and self.layout[counts] != mine:
                    self.refuse(
                        call,
                        f"it reads the rows of {arrays[param]} {_through(mine)}, "
                        f"and {self.layout_origin[counts]} reads the rows counted "
                        f"by {counts} {_through(self.layout[counts])}. "
                        "The lowered program reads them one way, so pass every "
                        "kernel that declares the offsets the same array, and "
                        "declare them in all of them or in none",
                    )
                self.layout[counts] = mine
                self.layout_origin.setdefault(counts, here)

    def shaped_like(self, name: str, like: str, where: str) -> None:
        mine, theirs = self.types[name], self.types[like]
        if not isinstance(theirs, ArrType):
            raise TraceError(
                f"{self.program} makes {name} like {like} at {where}, and "
                f"{like} is a scalar, which has no shape to copy"
            )
        if mine.domain is not None or theirs.domain is not None:
            self.shaped_over(
                name, mine, _rename_type(theirs, {}, self.resolved),
                f"like {like}", where,
            )
            return
        if len(mine.axes) != len(theirs.axes) or mine.ragged != theirs.ragged:
            raise TraceError(
                f"{self.program} makes {name} like {like} at {where}, and "
                f"{self.origin[name]} gives it another shape than {like} has"
            )
        for k, (first, second) in enumerate(zip(mine.axes, theirs.axes, strict=True)):
            first, second = self.resolve(first), self.resolve(second)
            if _same(first, second) or self.equate(first, second):
                continue
            raise TraceError(
                f"{self.program} makes {name} like {like} at {where}, so its "
                f"axis {k} is {_shown(second)} long, and {self.origin[name]} "
                f"wants it {_shown(first)} long; nothing says the two agree"
            )

    def shaped_over(
        self, name: str, mine: ArrType, theirs: ArrType, how: str, where: str
    ) -> None:
        from loopty.ir.domain import Union

        mine = _rename_type(mine, {}, self.resolved)
        if (
            mine.domain is None
            or theirs.domain is None
            or mine.domain.ndim != theirs.domain.ndim
        ):
            raise TraceError(
                f"{self.program} makes {name} {how} at {where}, "
                f"{_shape_text(theirs)}, and {self.origin[name]} wants it "
                f"{_shape_text(mine)}"
            )
        lefts = mine.domain.pieces if isinstance(mine.domain, Union) else (mine.domain,)
        rights = (
            theirs.domain.pieces
            if isinstance(theirs.domain, Union)
            else (theirs.domain,)
        )
        if type(mine.domain) is type(theirs.domain) and len(lefts) == len(rights):
            for left, right in zip(lefts, rights, strict=True):
                renamed = dict(zip(left.names, right.names, strict=True))
                for (_a, first), (_b, second) in zip(
                    left.binders, right.binders, strict=True
                ):
                    first = self.resolve(rename_expr(first, renamed, {}))
                    second = self.resolve(second)
                    if not (set(_names_in((first, second))) & set(right.names)):
                        if not _same(first, second):
                            self.equate(first, second)
            mine = _rename_type(mine, {}, self.resolved)
            theirs = _rename_type(theirs, {}, self.resolved)
        if not _same_domain(mine.domain, theirs.domain):
            raise TraceError(
                f"{self.program} makes {name} {how} at {where}, over "
                f"{theirs.domain}, and {self.origin[name]} wants it over "
                f"{mine.domain}; nothing says the two have the same points"
            )

    def _made_dtype_origin(self, made: _Made) -> tuple[Any, ProgramValue | None]:
        value: ProgramValue | None = made.value
        while value is not None and value.made:
            here = self.made.get(value.name)
            if here is not None and here.dtype is not None:
                return here.dtype, None
            value = value.like
        return None, value

    def stored_like(self, name: str, made: _Made) -> None:
        sort = self.types[name].dtype
        want = native_storage(sort)
        if want is None:
            return
        raw_dt, root = self._made_dtype_origin(made)
        if raw_dt is not None:
            try:
                got = np.dtype(raw_dt)
            except TypeError:
                got = None
            if got is not None and holds_natively(sort, got):
                return
            raise TraceError(
                f"{self.program} makes {name} at {made.where} as an array of "
                f"{got if got is not None else raw_dt!r}, and "
                f"{self.origin[name]} declares its elements {_shown(sort)}, "
                f"which the native run has to store as {storage_wanted(sort)} "
                f"to hold them as the compiled program does: the native run "
                f"would compute {name} otherwise than the compiled one. "
                f"Pass Arr.zeros_like dtype={want}"
            )
        if root is not None and root.name in self.types:
            self.inherits.append((name, root.name))

    def stored_wide(self, name: str, made: _Made) -> None:
        if not integral_sort(self.types[name].dtype):
            return
        raw_dt, _ = self._made_dtype_origin(made)
        if raw_dt is None:
            return
        try:
            got = np.dtype(raw_dt)
        except TypeError:
            return
        if got.kind == "i" and got.itemsize >= CHECKED_STORAGE.itemsize:
            return
        raise TraceError(
            f"{self.program} makes {name} at {made.where} as an array of "
            f"{got}, and a checked point of the program reads {name} "
            "between two calls: the compiled program stores it in 64 "
            "bits, so that the check reads what the earlier call wrote, "
            "and the native array would narrow what is written into it, "
            "so the two runs would check two values. Pass "
            f"Arr.zeros_like dtype={CHECKED_STORAGE}"
        )

