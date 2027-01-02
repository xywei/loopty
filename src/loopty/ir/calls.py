"""A kernel called inside another kernel's loops: inlined, with fresh binders."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NoReturn

import islpy as isl
import numpy as np
from lanky.prelude import FinType, FnType, Refined
from lanky.terms import Var, current_trace, render

from loopty.ir.compose import _names_in, _plus, _same, _shifted, rename_expr
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import domain_set
from loopty.ir.term import Argument, ArrType, Call
from loopty.ir.trace import (
    SymArr,
    SymDom,
    TraceError,
    Tracer,
    _binder_bound,
    _conjuncts,
    _conversion_dtype,
    _domain_texts,
    _GatherView,
    _location,
    _RowView,
    _shown,
    _unstated,
    constraints_of,
)
from loopty.ir.trace.messages import _TRACERS

__all__ = ["inline", "takes_a_function"]

#: How deep calls inside calls are inlined before the nest is refused as one
#: that would not end (see :meth:`_Inlining.refuse_recursion`).
_NESTING = 64


def takes_a_function(kernel: Any) -> str | None:
    """The first parameter of ``kernel`` of a function sort, or ``None``."""
    for name, sort in kernel.arg_types.items():
        if _function_sort(sort):
            return name
    return None


def _function_sort(sort: Any) -> bool:
    """Whether ``sort`` is a function sort, ``Fn[A, B]``, refined or not."""
    base = sort.base if isinstance(sort, Refined) else sort
    return isinstance(base, FnType)


#: A call's points under a guard: the domain, the loop nest before the guard
#: narrowed it (or ``None``), and the conjuncts isl does not state.
_Points = tuple[Any, Any, tuple[tuple[str, str], ...]]


class _Refused(Exception):
    """A name of the callee's claim that the caller's names cannot say."""


def inline(kernel: Any, tracer: Tracer, args: tuple, kwargs: dict, frame: Any) -> Any:
    """Trace a call of ``kernel`` inside the body ``tracer`` traces, in place."""
    return _Inlining(kernel, tracer, frame).run(args, kwargs)


class _Inlining:
    """One call being inlined: the callee, the caller's trace, and where."""

    def __init__(self, kernel: Any, tracer: Tracer, frame: Any) -> None:
        self.kernel = kernel
        self.tracer = tracer
        self.where = _location(frame)
        self.callee = kernel.__name__
        self.caller = tracer.name
        #: The arrays over a domain passed, as ``(param, callee's domain,
        #: caller's domain, the array)``, compared once the sizes are settled.
        self.domains: list[tuple[str, Any, Any, str]] = []

    def refuse(self, message: str) -> NoReturn:
        raise TraceError(
            f"{self.caller} calls {self.callee} at {self.where}: {message}"
        )

    # {{{ the call

    def run(self, args: tuple, kwargs: dict) -> Any:
        kernel, tracer = self.kernel, self.tracer
        bound = self.bind(args, kwargs)
        key = self.reentry_key(bound)
        self.refuse_recursion(key)
        try:
            term = kernel.term
        except TraceError as exc:
            self.refuse(f"the body of {self.callee} cannot be traced: {exc}")
        declared = kernel.arg_types
        label = tracer.call_label(self.callee)
        inames, points = self.points()
        domain, loop_domain, unnarrowed = points(tracer.guard())
        unknown = self.unseen_binders()
        values: dict[str, Any] = {}
        proxies: dict[str, Any] = {}
        arguments: dict[str, Argument] = {}
        written = {stmt.assignee.array for stmt in term.stmts}
        if term.result is not None:
            written.discard(term.result)
        for param, sort in declared.items():
            if not isinstance(sort, ArrType):
                proxies[param] = self.scalar(param, sort, bound[param], values)
        pending: list[tuple[str, Any, Any, str]] = []
        for param, typ in declared.items():
            if isinstance(typ, ArrType):
                proxy = self.array(param, typ, bound[param], bound, values, pending)
                proxies[param] = proxy
        self.settle_all(pending, values)
        for param, sort in declared.items():
            value = proxies[param]
            if isinstance(sort, ArrType):
                arguments[param] = self.array_argument(param, value, param in written)
            elif _function_sort(sort):
                arguments[param] = Argument(
                    param,
                    "function",
                    getattr(value, "__name__", repr(value)),
                    value=_captured(value),
                )
            else:
                # What the caller passed, which the call's facts are about; the
                # body is given it converted into the sort (converted).
                given = bound[param]
                spelled = _shown(given)
                if isinstance(given, np.integer):
                    # A number, which isl reads as a Python int.
                    given = given.item()
                unfixed = _unknown(_fin_bound(sort) or 0, values, self.sizes())
                arguments[param] = Argument(
                    param,
                    "scalar",
                    spelled,
                    value=given,
                    sort=self.in_caller(sort, values),
                    unfixed=tuple(sorted(unfixed)),
                )
        self.refuse_shared(arguments, written)
        self.refuse_by_name(arguments, written)
        self.refuse_sizes(term, values, points)
        before = len(tracer.stmts)
        tracer.inlining.append((label, key))
        const_vals = self._const_values()
        try:
            # In the order of its parameters, as trace calls it: a parameter
            # may be positional-only (#233).
            value = kernel.fn(
                *(
                    const_vals[name] if name in const_vals else proxies[name]
                    for name in self.parameters()
                )
            )
        finally:
            tracer.inlining.pop()
        statements = tuple(stmt.id for stmt in tracer.stmts[before:])
        if term.result is not None:
            if value is None:
                self.refuse(f"{self.callee} returned nothing where it was called")
            from lanky.terms import Call as ScalarCall

            from loopty.ir.contract import conversion_name, native_storage

            # A rule's caller observes the value after the same conversion
            # as the rule's one-cell result. Skip a redundant conversion to
            # keep a sum in its own dtype visible as a reduction.
            dtype = native_storage(kernel.returns)
            if dtype is not None and self.kinds(value) != {(dtype, False)}:
                value = ScalarCall(Var(conversion_name(dtype)), (value,))
        elif value is not None:
            self.refuse(
                f"{self.callee} returned {_shown(value)}, and declares no sort for "
                "it; a kernel that returns its value declares the sort after ->"
            )
        post = self.postcondition(term, proxies, values, value)
        tracer.note_call(
            Call(
                callee=self.callee,
                definition=kernel.definition,
                label=label,
                where=self.where,
                inames=inames,
                domain=domain,
                arguments=tuple(arguments.values()),
                statements=statements,
                post=post,
                postcondition=self.postcondition_id(term),
                returns=term.result is not None,
                loop_domain=loop_domain,
                unnarrowed=unnarrowed,
                unknown=unknown,
                within=tuple(label for label, _key in tracer.inlining),
            ),
            points,
        )
        return value

    def _const_values(self) -> dict[str, Any]:
        fn = getattr(self.kernel, "_effective_const_values", None)
        out = dict(fn()) if callable(fn) else {}
        opt_fn = getattr(self.kernel, "_effective_optional_arrays", None)
        if callable(opt_fn):
            for oname, is_present in opt_fn().items():
                if not is_present:
                    out[oname] = None
        return out

    def parameters(self) -> tuple[str, ...]:
        """The callee's parameters, in the order of its signature."""
        code = self.kernel.fn.__code__
        return code.co_varnames[: code.co_argcount]

    def bind(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """The call's arguments by the callee's parameter names."""
        const_vals = self._const_values()
        names = tuple(n for n in self.parameters() if n not in const_vals)
        positional = self.parameters()[: self.kernel.fn.__code__.co_posonlyargcount]
        if len(args) > len(names):
            self.refuse(f"it is given {len(args)} arguments; it takes {len(names)}")
        bound = dict(zip(names, args, strict=False))
        for key, value in kwargs.items():
            if key in const_vals:
                if const_vals[key] is None and value is None:
                    continue
                if value == const_vals[key]:
                    continue
                self.refuse(
                    f"the argument {key} is specialized to {const_vals[key]!r}, "
                    f"got {value!r}"
                )
            if key not in names or key in bound:
                self.refuse(
                    f"the argument {key} is given "
                    + ("twice" if key in bound else "and is no parameter of it")
                )
            if key in positional:
                self.refuse(
                    f"its parameter {key} is positional-only (before the / of its "
                    f"signature), and it is given by name, which Python refuses "
                    f"natively; pass it by position"
                )
            bound[key] = value
        missing = [name for name in names if name not in bound]
        if missing:
            self.refuse(f"it is not given {', '.join(missing)}")
        return bound

    def reentry_key(self, bound: Mapping[str, Any]) -> tuple[Any, tuple[int, ...]]:
        """The callee and the code of each function it is passed, by identity."""
        codes = []
        for name, sort in self.kernel.arg_types.items():
            if _function_sort(sort):
                value = bound.get(name)
                code = getattr(value, "__code__", None)
                if code is None:
                    code = getattr(getattr(value, "fn", None), "__code__", value)
                codes.append(id(code))
        return self.kernel, tuple(codes)

    def refuse_recursion(self, key: tuple[Any, tuple[int, ...]]) -> None:
        """Refuse a call that would inline its kernel into itself without end."""
        kernel, codes = key
        repeated = any(
            entry[0] is kernel and entry[1] == codes
            for _label, entry in self.tracer.inlining
        )
        if repeated or any(open_.kernel is kernel for open_ in _TRACERS):
            given = " with the same functions" if codes else ""
            self.refuse(
                f"{self.callee} is already being called there{given}, so the call "
                "would inline it into itself without end; a kernel does not call "
                "itself, directly or through the functions it is passed"
            )
        if len(self.tracer.inlining) >= _NESTING:
            self.refuse(
                f"calls are nested {_NESTING} deep there, "
                f"{' in '.join(label for label, _key in self.tracer.inlining)}; "
                "a kernel's calls are inlined, and a nest that deep is taken for "
                "one that does not end"
            )

    def postcondition_id(self, term: Any) -> str | None:
        """The id of the callee's postcondition fact, when it has one."""
        if term.post is None:
            return None
        from loopty.verify.typing import postcondition_id

        kernel = self.kernel
        return postcondition_id(kernel.qualname, module=kernel.module, line=kernel.line)

    # }}}

    # {{{ where the call is made

    def refuse_sizes(self, term: Any, values: dict[str, Any], points: Any) -> None:
        """Refuse a call that may break what the callee requires of its sizes."""
        for condition in term.size_conditions:
            here = _tidy(rename_expr(condition.expr, {}, values))
            loose = _unknown(here, values, self.sizes())
            guard = self.tracer.path_guard()
            from lanky.ir import LogicalAnd

            both = here if guard is None else LogicalAnd((guard, here))
            if not loose and not _unstated(here, self.tracer, self._binders()):
                now, then = isl.align_two(points(guard)[0], points(both)[0])
                if now.is_subset(then):
                    continue
            told = _shown(here)
            self.refuse(
                f"{self.callee} needs {condition.text} ({condition.where}), which "
                f"is {told} here, and nothing in {self.caller} says so. Write "
                f"require({told}) at the top of {self.caller}, or make the call "
                f"under an if"
            )

    def _binders(self) -> tuple[str, ...]:
        return tuple(var.name for _it, var, _dom, _tr in self.tracer.open_binders)

    def points(self) -> tuple[tuple[str, ...], Callable[[Any], _Points]]:
        """The caller's loops and binders around the call, and the points of them."""
        tracer = self.tracer
        names = list(tracer.inames)
        bounds = list(tracer.bounds)
        loops = list(tracer.loop_constraints())
        binders: list[str] = []
        fibers: list[str] = []
        clauses: list[str] = []
        unstated: list[tuple[str, str]] = []
        for _iterator, var, dom, binder_trace in tracer.open_binders:
            binders.append(var.name)
            names.append(var.name)
            bounds.append(_binder_bound(dom))
            if isinstance(dom, SymDom):
                fibers.extend(
                    _domain_texts(
                        dom.constraints_for(var),
                        tracer,
                        binders,
                        f"the domain of the sum over {var.name}",
                    )
                )
        seen: set[int] = set()
        for _iterator, _var, _dom, binder_trace in tracer.open_binders:
            if id(binder_trace) in seen:
                continue
            seen.add(id(binder_trace))
            for clause in binder_trace.guards:
                for part, text, why in _conjuncts(clause, tracer, binders):
                    if text is None:
                        unstated.append((_shown(part), why))
                    else:
                        clauses.append(text)
        names_now = tuple(names)
        bound_names = tuple(binders)

        def under(guard: Any) -> _Points:
            guards = constraints_of(guard, tracer, bound_names)
            left = [
                *unstated,
                *((_shown(part), why) for part, why in _unstated(guard, tracer)),
            ]
            domain = domain_set(
                names_now,
                bounds,
                constraints=(*loops, *fibers, *clauses, *guards),
                reflections=tracer.reflections,
            )
            loop_domain = None
            if guards or clauses:
                loop_domain = domain_set(
                    names_now,
                    bounds,
                    constraints=(*loops, *fibers),
                    reflections=tracer.reflections,
                )
            return domain, loop_domain, tuple(left)

        return names_now, under

    def unseen_binders(self) -> str:
        """Why the points of the call cannot be stated, or ``""`` when they can."""
        innermost = current_trace()
        if innermost is None:
            return ""
        seen = {id(var) for _it, var, _dom, _trace in self.tracer.open_binders}
        unseen = [var.name for var, _domain in innermost.binders if id(var) not in seen]
        if not unseen:
            return ""
        return (
            f"the call is made inside a sum over {', '.join(unseen)}, a binder "
            "the trace does not bind itself, so the points it is made at are not "
            "known; sum over an array's .dom"
        )

    # }}}

    # {{{ the arguments

    def scalar(self, param: str, sort: Any, value: Any, values: dict[str, Any]) -> Any:
        """What the callee's body is given for a scalar or a function parameter."""
        from loopty.ir.contract import integral_sort

        if _function_sort(sort):
            if isinstance(value, EXPR_NODE_TYPES | SymArr | SymDom) or not callable(
                value
            ):
                self.refuse(
                    f"its {param} is a function, {sort}, and it is given "
                    f"{_shown(value)}; pass a function of the point, as "
                    "lambda q: ..., or a rule"
                )
            return value
        if isinstance(value, SymArr | SymDom | np.ndarray) or value is None:
            self.refuse(
                f"its scalar parameter {param} is given {_shown(value)}, which is "
                "not a value: pass a number, a loop variable, or an expression of "
                "them"
            )
        if not isinstance(
            value,
            bool | int | float | complex | np.number | np.bool_ | EXPR_NODE_TYPES,
        ):
            self.refuse(
                f"its scalar parameter {param} is given {value!r}, which is neither "
                "a number nor a value the body computed"
            )
        if integral_sort(sort):
            if isinstance(value, bool | np.bool_) or (
                isinstance(value, float | complex | np.floating | np.complexfloating)
            ):
                self.refuse(
                    f"its scalar parameter {param} is declared {sort}, and it is "
                    f"given {value!r}, which is not an integer; a value of an "
                    "integral sort is passed as one"
                )
            values[param] = value.item() if isinstance(value, np.generic) else value
        return self.converted(param, sort, value)

    def converted(self, param: str, sort: Any, value: Any) -> Any:
        """``value`` as the callee's body computes with it: in its sort's storage."""
        from lanky.terms import Call

        from loopty.ir.contract import CONVERSIONS, conversion_name, native_storage

        want = native_storage(sort)
        if want is None:
            return value
        name = conversion_name(want)
        if name not in CONVERSIONS:
            self.refuse(
                f"its scalar parameter {param} is declared {_sort_text(sort)}, which "
                f"natively is a {want}, and the compiled kernel has no {want}; "
                f"declare {param} np.float32 or Real"
            )
        if not isinstance(value, EXPR_NODE_TYPES):
            self.literal(param, sort, value, want)
            # Put there as a call, so that the callee computes with it as
            # with a numpy scalar of the type: a numpy scalar left of a term
            # in the callee's body would be made a Python number by numpy.
            return Call(Var(name), (value,))
        kinds = self.kinds(value)
        if kinds is None:
            return Call(Var(name), (value,))
        if all(dtype == want and not weak for dtype, weak in kinds):
            return value
        self.refuse_unconverted(param, sort, value, want, kinds)
        return Call(Var(name), (value,))

    def kinds(self, value: Any) -> set[tuple[np.dtype, bool]] | None:
        """The types the native run may give ``value``, each with whether it is weak."""
        from loopty.ir.promotion import Promotion, _kind

        tracer = self.tracer
        promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
        native = promotion.types(value)[0]
        if not native:
            return None
        kinds = {_kind(sample) for sample in native}
        return None if None in kinds else kinds  # type: ignore[return-value]

    def literal(self, param: str, sort: Any, value: Any, want: np.dtype) -> None:
        """Refuse a literal the callee's contract refuses natively, or numpy does."""
        from loopty.ir.contract import (
            _integral_range_message,
            _scalar_value,
            integral_range,
            integral_sort,
            native_scalar,
        )

        if integral_sort(sort):
            low, high = integral_range(sort)
            if not low <= int(value) < high:
                self.refuse(
                    _integral_range_message(
                        f"its scalar parameter {param}", value, sort, param
                    )
                )
            return
        try:
            _scalar_value(param, sort, value)
        except ValueError as exc:
            self.refuse(f"natively its contract refuses the call: {exc}")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                native_scalar(sort, value)
        except (ArithmeticError, ValueError, TypeError) as exc:
            self.refuse(
                f"its scalar parameter {param} is declared {_sort_text(sort)}, and "
                f"it is given {value!r}, which natively its contract converts into "
                f"{_a(want.name)}, and numpy refuses that ({exc}). Pass a value "
                f"{_a(want.name)} holds, or declare {param} a sort that holds "
                f"{value!r}"
            )

    def refuse_unconverted(
        self,
        param: str,
        sort: Any,
        value: Any,
        want: np.dtype,
        kinds: set[tuple[np.dtype, bool]],
    ) -> None:
        """Refuse a value of the caller's that the callee's contract may refuse."""
        from loopty.ir.contract import integral_sort, truth_sort

        letters = {dtype.kind for dtype, _weak in kinds}
        shown = _shown(value)
        given = (
            f"its scalar parameter {param} is declared {_sort_text(sort)}, and it "
            f"is given {shown}, {_typed(kinds)}"
        )
        cannot = "which the compiled kernel cannot ask of a value it computes"
        if integral_sort(sort):
            if letters & set("fc"):
                self.refuse(
                    f"{given}, which is not an integer: natively the contract of "
                    f"{self.callee} refuses it at every call, since a value of an "
                    f"integral sort is passed as an integer. Pass an integer, or "
                    f"declare {param} Real"
                )
            if "b" in letters:
                self.refuse(
                    f"{given}, a truth value, which natively the contract of "
                    f"{self.callee} refuses for an integral sort at every call. "
                    f"Pass an integer, or declare {param} Bool"
                )
            if any(dtype == np.uint64 for dtype, _weak in kinds):
                self.refuse(
                    f"{given}: natively the contract of {self.callee} refuses one "
                    f"past the int64 a value of {sort} is stored in, {cannot}, "
                    "and would wrap round. Pass a value of a signed integer sort, "
                    "such as an element of an array of Int or Nat"
                )
        elif truth_sort(sort) and letters != {"b"}:
            self.refuse(
                f"{given}: natively the contract of {self.callee} takes a number "
                f"for {_sort_text(sort)} only when it is 0 or 1, {cannot}. Pass a "
                f"truth value, such as {shown} != 0"
            )
        if "c" in letters and want.kind != "c":
            self.refuse(
                f"{given}: natively the contract of {self.callee} takes a complex "
                "value for it only when its imaginary part is zero, "
                f"{cannot}. Pass real({shown}) (loopty.math.real), or declare "
                f"{param} complex"
            )

    def array(
        self,
        param: str,
        typ: ArrType,
        value: Any,
        bound: Mapping[str, Any],
        values: dict[str, Any],
        pending: list[tuple[str, Any, Any, str]],
    ) -> SymArr:
        """The array the callee's body is given for ``param``, its shape unified."""
        from loopty.ir.table import Table, passed_message

        if isinstance(value, Table):
            self.refuse(passed_message(param, value))
        if not isinstance(value, SymArr):
            self.refuse(
                f"its {param} is an array, and it is given {_shown(value)}; pass "
                f"an array of {self.caller}, a row of one (A[i]), or the cells an "
                "array of indices picks (u[cell[c]])"
            )
        from loopty.ir.idx import Distinct

        if isinstance(typ.dtype, Distinct):
            if not isinstance(value.type.dtype, Distinct) or isinstance(
                value, _GatherView
            ):
                self.refuse(
                    f"{param} requires distinct indices and {value.name} has no "
                    "such evidence. Pass a Distinct[Fin[n]] array or one of its rows"
                )
            self.tracer.called_with_distinct.add(_root(value))
        given = value.type
        if typ.domain is not None or given.domain is not None:
            return self.over_a_domain(param, typ, value, pending)
        if len(typ.axes) != len(given.axes):
            self.refuse(
                f"its {param} has {len(typ.axes)} axes, and {value.name}, which it "
                f"is given there, has {len(given.axes)}"
            )
        if any(typ.ragged):
            self.ragged(param, typ, value, bound)
        elif any(given.ragged):
            self.refuse(
                f"its {param} is dense, and it is given {value.name}, a ragged "
                f"array; pass a row of it, {value.name}[r], or declare {param} "
                "ragged"
            )
        for k, (mine, theirs, ragged) in enumerate(
            zip(typ.axes, given.axes, typ.ragged, strict=True)
        ):
            if not ragged:
                pending.append((f"axis {k} of its {param}", mine, theirs, value.name))
        mine_bound = _fin_bound(typ.dtype)
        theirs_bound = _fin_bound(given.dtype)
        if mine_bound is not None and theirs_bound is not None:
            pending.append(
                (
                    f"the sort of the elements of its {param}",
                    mine_bound,
                    theirs_bound,
                    value.name,
                )
            )
        elif not _same_sort(typ.dtype, given.dtype):
            self.refuse(
                f"it declares the elements of its {param} {_sort_text(typ.dtype)}, "
                f"and the elements of {value.name}, which it is given there, are "
                f"{_sort_text(given.dtype)}; the two have to be one sort"
            )
        return value

    def over_a_domain(
        self,
        param: str,
        typ: ArrType,
        value: SymArr,
        pending: list[tuple[str, Any, Any, str]],
    ) -> SymArr:
        """An array over a domain, passed whole: its sizes unified, its points one."""
        from loopty.ir.domain import Union

        mine, theirs = typ.domain, value.type.domain
        if (
            mine is None
            or theirs is None
            or isinstance(value, _GatherView)
            or type(mine) is not type(theirs)
            or mine.ndim != theirs.ndim
            or (isinstance(mine, Union) and len(mine.pieces) != len(theirs.pieces))
        ):
            self.refuse(
                f"its {param} is {_shape_text(typ)}, and it is given "
                f"{value.name}, {_shape_text(value.type)}; an array over a "
                "domain is passed whole, to a parameter over the same domain"
            )
        pairs = (
            list(zip(mine.pieces, theirs.pieces, strict=True))
            if isinstance(mine, Union)
            else [(mine, theirs)]
        )
        for first, second in pairs:
            renamed = dict(zip(first.names, second.names, strict=True))
            for k, ((_binder, bound), (_other, other)) in enumerate(
                zip(first.binders, second.binders, strict=True)
            ):
                pending.append(
                    (
                        f"the bound of axis {k} of the domain of its {param}",
                        rename_expr(bound, renamed, {}),
                        other,
                        value.name,
                    )
                )
        self.domains.append((param, mine, theirs, value.name))
        mine_bound = _fin_bound(typ.dtype)
        theirs_bound = _fin_bound(value.type.dtype)
        if mine_bound is not None and theirs_bound is not None:
            # Fin[n] against Fin[m]: equal once the domain's sizes are settled
            pending.append(
                (
                    f"the sort of the elements of its {param}",
                    mine_bound,
                    theirs_bound,
                    value.name,
                )
            )
        elif not _same_sort(typ.dtype, value.type.dtype):
            self.refuse(
                f"it declares the elements of its {param} {_sort_text(typ.dtype)}, "
                f"and the elements of {value.name}, which it is given there, are "
                f"{_sort_text(value.type.dtype)}; the two have to be one sort"
            )
        return value

    def ragged(
        self, param: str, typ: ArrType, value: SymArr, bound: Mapping[str, Any]
    ) -> None:
        """Check a ragged argument: the caller's ragged array, counted alike."""
        given = value.type
        if isinstance(value, _RowView | _GatherView) or given.ragged != typ.ragged:
            self.refuse(
                f"its {param} is a ragged array, and it is given {value.name}; pass "
                "the caller's ragged array itself, and its counts for the counts "
                "it names"
            )
        counts = typ.axes[1].name
        passed = bound.get(counts)
        mine = getattr(passed, "name", None)
        theirs = getattr(given.axes[1], "name", None)
        if not isinstance(passed, SymArr) or isinstance(passed, _RowView | _GatherView):
            self.refuse(
                f"the rows of its {param} are counted by its {counts}, and it is "
                f"given {_shown(passed)} for {counts}; pass the array that counts "
                f"the rows of {value.name}, {theirs}"
            )
        if mine != theirs:
            self.refuse(
                f"the rows of its {param} are counted by its {counts}, which it is "
                f"given {mine} for, and the rows of {value.name} are counted by "
                f"{theirs}"
            )
        callee_offsets = self.kernel.term.offsets_of(counts)
        caller_offsets = self.caller_offsets(theirs)
        given_offsets = (
            getattr(bound.get(callee_offsets), "name", None) if callee_offsets else None
        )
        if given_offsets != caller_offsets:
            self.refuse(
                f"it reads the rows of its {param} through "
                f"{given_offsets or 'their own offsets'}, and {self.caller} reads "
                f"the rows of {value.name} through "
                f"{caller_offsets or 'their own offsets'}; the compiled kernel "
                "reads them one way, so pass the offsets the caller declares, or "
                "declare none in either"
            )

    def caller_offsets(self, counts: str) -> str | None:
        """The offsets the caller's rows counted by ``counts`` are read through."""
        from loopty.ir.term import declared_offsets

        return declared_offsets(self.tracer.params.items(), counts)

    def settle_all(
        self, pending: list[tuple[str, Any, Any, str]], values: dict[str, Any]
    ) -> None:
        """Solve the callee's sizes from the axes of what it was given."""
        sizes = self.sizes()
        while pending:
            waiting = []
            for item in pending:
                outcome = self.settle(item, values, sizes)
                if outcome == "wait":
                    waiting.append(item)
            if len(waiting) == len(pending):
                what, mine, _theirs, name = waiting[0]
                self.refuse(
                    f"{what} is {render(mine)} long, and nothing it is given says "
                    f"what {', '.join(sorted(_unknown(mine, values, sizes)))} is "
                    f"there; {name} has to fix it"
                )
            pending[:] = waiting
        from loopty.ir.compose import _rename_domain, _same_domain

        for param, mine, theirs, name in self.domains:
            if not _same_domain(_rename_domain(mine, {}, values), theirs):
                self.refuse(
                    f"its {param} is over {mine}, and {name}, which it is given "
                    f"there, is over {theirs}; nothing says the two have the same "
                    "points"
                )

    def sizes(self) -> set[str]:
        """The callee's own sizes, which a call solves."""
        term = self.kernel.term
        out = set(term.sizes)
        for name, typ in term.params:
            sort = typ.dtype if isinstance(typ, ArrType) else typ
            bound = _fin_bound(sort)
            if bound is not None:
                out |= set(_names_in(bound))
            if isinstance(typ, ArrType):
                for axis, ragged in zip(typ.axes, typ.ragged, strict=True):
                    if not ragged:
                        out |= set(_names_in(axis))
        return out - set(self.kernel.arg_types)

    def settle(
        self,
        item: tuple[str, Any, Any, str],
        values: dict[str, Any],
        sizes: set[str],
    ) -> str:
        """``"ok"`` when an axis equation is settled, ``"wait"`` when it has to."""
        what, mine, theirs, name = item
        expr = _tidy(rename_expr(mine, {}, values))
        loose = _unknown(expr, values, sizes)
        if not loose:
            if _same(expr, theirs):
                return "ok"
            self.refuse(
                f"{what} is {render(expr)} long there, and {name}, which it is "
                f"given, has {_shown(theirs)}; nothing says the two agree"
            )
        if isinstance(expr, VAR_TYPES):
            values[expr.name] = theirs
            return "ok"
        shifted = _shifted(expr)
        if shifted is not None:
            size, constant = shifted
            values[size] = _plus(theirs, -constant)
            return "ok"
        return "wait"

    def in_caller(self, sort: Any, values: Mapping[str, Any]) -> Any:
        """A sort whose bound names the callee's sizes, in the caller's names."""
        import dataclasses

        if isinstance(sort, FinType):
            return dataclasses.replace(
                sort, bound=_tidy(rename_expr(sort.bound, {}, values))
            )
        if isinstance(sort, Refined):
            return dataclasses.replace(
                sort,
                base=self.in_caller(sort.base, values),
                props=tuple(rename_expr(p, {}, values) for p in sort.props),
            )
        return sort

    def array_argument(self, param: str, value: SymArr, written: bool) -> Argument:
        """What the call passed for an array parameter, as the facts read it."""
        if isinstance(value, _RowView) and isinstance(value.base, _GatherView):
            gather = value.base
            depth = gather.index.ndim
            picked = gather.index._read(tuple(value.prefix[:depth]), self.where)
            rest = ", ".join(_shown(part) for part in value.prefix[depth:])
            row = f"{gather.source.name}[{_shown(picked)}{', ' + rest if rest else ''}]"
            self.refuse(
                f"its {param} is given {value.name}, a part of the cells "
                f"{gather.name} picks, which natively is a copy of them; pass "
                f"{row}, the row of {gather.source.name} the indices pick"
            )
        if isinstance(value, _RowView):
            return Argument(
                param,
                "row",
                value.name,
                array=value.base.name,
                prefix=value.prefix,
                written=written,
            )
        if isinstance(value, _GatherView):
            source, index = value.source, value.index
            if isinstance(source, _RowView | _GatherView):
                self.refuse(
                    f"its {param} is given {value.name}, the cells a row of "
                    f"{source.name} picks; pass the array and the indices"
                )
            if isinstance(index, _GatherView):
                self.refuse(
                    f"its {param} is given {value.name}, whose indices are "
                    "gathered in turn; gather once, or pass the arrays"
                )
            return Argument(
                param,
                "gather",
                value.name,
                array=source.name,
                index=self.array_argument("", index, False),
                written=written,
            )
        return Argument(param, "array", value.name, array=value.name, written=written)

    def refuse_shared(
        self, arguments: Mapping[str, Argument], written: set[str]
    ) -> None:
        """Refuse two arguments that share storage the way no fact can tell apart."""
        rows: dict[str, list[Argument]] = {}
        for argument in arguments.values():
            if argument.kind in ("array", "row"):
                rows.setdefault(argument.array, []).append(argument)
        for array, sharing in rows.items():
            whole = [a for a in sharing if a.kind == "array"]
            writing = [a for a in sharing if a.param in written]
            if not whole or not writing or len(sharing) < 2:
                continue
            first = writing[0]
            second = next(a for a in sharing if a is not first)
            self.refuse(
                f"it is given {first.spelled} for {first.param}, which it writes, "
                f"and {second.spelled} for {second.param}, which share the cells "
                f"of {array}: two array parameters of a kernel may not share "
                "storage where it writes either, which its contract checks at "
                "every call"
            )

    def refuse_by_name(
        self, arguments: Mapping[str, Argument], written: set[str]
    ) -> None:
        """Refuse an argument whose value reads an array the callee writes."""
        writes = {
            argument.array: argument
            for argument in arguments.values()
            if argument.param in written and argument.kind in ("array", "row")
        }
        if not writes:
            return
        for argument in arguments.values():
            for array in sorted(_read_when_passed(argument)):
                other = writes.get(array)
                if other is None:
                    continue
                if argument.kind == "function":
                    held = _shown(
                        next(v for v in argument.value if array in _held_reads(v))
                    )
                    self.refuse(
                        f"it is given {argument.spelled} for {argument.param}, which "
                        f"holds {held}, a value it captured that reads {array}, and "
                        f"it writes {array} through its {other.param} "
                        f"({other.spelled}): natively the function holds the value "
                        f"{held} had when it was made, and inlined {held} is read "
                        f"again wherever {self.callee} calls {argument.param}, after "
                        f"its own writes into {array}. Capture something that does "
                        f"not read {array}, or read {array} inside the function, "
                        f"where {self.callee} calls it"
                    )
                if argument.kind == "scalar":
                    natively = (
                        f"natively {argument.param} is the value "
                        f"{argument.spelled} has when the call is made"
                    )
                elif argument.kind == "gather":
                    natively = (
                        f"natively {argument.spelled} is a copy of the cells, "
                        "taken when the call is made"
                    )
                else:
                    natively = (
                        f"natively {argument.spelled} is the row its indices "
                        "name when the call is made"
                    )
                self.refuse(
                    f"it is given {argument.spelled} for {argument.param}, which "
                    f"reads {array}, and it writes {array} through its "
                    f"{other.param} ({other.spelled}): {natively}, and inlined "
                    f"{argument.spelled} is read again wherever {self.callee} "
                    f"uses {argument.param}, after its own writes into {array}. "
                    f"For {argument.param}, pass something that does not read "
                    f"{array}, or have {self.callee} read {array} itself"
                )

    # }}}

    # {{{ the postcondition, after the call

    def postcondition(
        self, term: Any, proxies: Mapping[str, Any], values: Mapping[str, Any],
        returned: Any,
    ) -> Any:
        """The callee's postcondition in the caller's names, or ``None``."""
        if term.post is None:
            return None
        arrays = {
            name: proxy for name, proxy in proxies.items() if isinstance(proxy, SymArr)
        }
        functions = {
            name
            for name, sort in self.kernel.arg_types.items()
            if not isinstance(sort, ArrType) and _function_sort(sort)
        }
        scalars = {
            name: proxy
            for name, proxy in proxies.items()
            if name not in arrays and name not in functions
        }
        mapping = {**values, **scalars}
        # Every name of the caller's a restated claim may mention: its loops
        # and binders, its parameters and sizes, and the indices of the views
        # passed, M[j] for a scalar j, which a binder j of the claim would
        # capture.
        tracer = self.tracer
        avoid = (
            set(tracer._inames)
            | set(tracer.binders)
            | set(tracer.params)
            | set(tracer.integers)
            | set(tracer.array_types)
            | set(tracer.tables)
        )
        for value in mapping.values():
            avoid |= set(_names_in(value))
        for proxy in arrays.values():
            avoid |= _view_names(proxy)
        reads = {name: proxy._read for name, proxy in arrays.items()}
        if term.result is not None:
            # The callee's sole result cell is the converted scalar expression
            # the caller actually receives. Keep its free variables free under
            # any quantifiers of the callee's claim.
            avoid |= set(_names_in(returned))
            reads[term.result] = lambda _indices, _where: returned
        try:
            restated = _restated(
                term.post, reads, mapping, functions, avoid, self.where
            )
        except _Refused:
            return None
        return exact(restated, tracer, truth=True)

    # }}}


# {{{ the conversions an index or a comparison does not need


#: The integer arithmetic through which :func:`exact` leaves out a conversion
#: into int64.
_INTEGER_ARITHMETIC = (
    ADD_TYPES | PRODUCT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES
)

_INT64 = np.dtype(np.int64)


def _conversion(node: Any, name: str | None = None) -> bool:
    """Whether ``node`` is a scalar's conversion into its sort, ``np.int64(j)``."""
    return _conversion_dtype(node) is not None and (
        name is None or node.function.name == name
    )


def _has_conversion(expr: Any) -> bool:
    """Whether ``expr`` holds a conversion anywhere, the indices of its reads too."""
    if _conversion(expr):
        return True
    if isinstance(expr, tuple | list):
        return any(_has_conversion(item) for item in expr)
    if hasattr(expr, "binders") and isinstance(expr, EXPR_NODE_TYPES):
        return _has_conversion(expr.body) or _has_conversion(
            getattr(expr, "guard", None)
        )
    if isinstance(expr, EXPR_NODE_TYPES):
        return any(_has_conversion(arg) for arg in init_args(expr))
    return False


def exact(expr: Any, tracer: Any, *, truth: bool = False) -> Any:
    """``expr`` without the conversions an index or a comparison of it does not need."""
    if tracer is None or not _has_conversion(expr):
        return expr
    from loopty.ir.promotion import Promotion

    promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
    return _exact(expr, promotion, truth)


def exact_key(key: Any, tracer: Any) -> Any:
    """A subscript key, or a fiber's, with :func:`exact` of each index in it."""
    if tracer is None or not _has_conversion(key):
        return key
    from loopty.ir.promotion import Promotion

    promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
    if isinstance(key, tuple):
        return tuple(_exact_index(part, promotion) for part in key)
    return _exact_index(key, promotion)


def _exact_index(part: Any, promotion: Any) -> Any:
    """One index of a subscript, with the conversions it does not need left out."""
    if not isinstance(part, EXPR_NODE_TYPES):
        return part
    return _exact_unit(_exact(part, promotion, False), promotion)


def _exact(node: Any, promotion: Any, truth: bool) -> Any:
    """See :func:`exact`; ``truth`` says whether a guard reads ``node``."""
    if not _has_conversion(node):
        return node
    if isinstance(node, tuple | list):
        return type(node)(_exact(item, promotion, truth) for item in node)
    if truth and _conversion(node, "np.bool"):
        (operand,) = node.parameters
        kinds = promotion.types(operand)[0]
        if kinds and all(isinstance(k, bool | np.bool_) for k in kinds):
            return _exact(operand, promotion, truth)
        return node
    if isinstance(node, SUBSCRIPT_TYPES):
        index = node.index if isinstance(node.index, tuple) else (node.index,)
        parts = tuple(_exact_index(part, promotion) for part in index)
        return type(node)(node.aggregate, parts[0] if len(parts) == 1 else parts)
    if isinstance(node, COMPARISON_TYPES):
        compared = type(node)(
            _exact(node.left, promotion, False),
            node.operator,
            _exact(node.right, promotion, False),
        )
        return _exact_unit(compared, promotion)
    if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        return type(node)(tuple(_exact(c, promotion, truth) for c in node.children))
    if isinstance(node, LOGICAL_NOT_TYPES):
        return type(node)(_exact(node.child, promotion, truth))
    if isinstance(node, IF_TYPES):
        return type(node)(
            _exact(node.condition, promotion, True),
            _exact(node.then, promotion, truth),
            _exact(node.else_, promotion, truth),
        )
    if hasattr(node, "binders") and isinstance(node, EXPR_NODE_TYPES):
        guard = getattr(node, "guard", None)
        return type(node)(
            node.binders,
            _exact(node.body, promotion, truth),
            None if guard is None else _exact(guard, promotion, True),
        )
    if isinstance(node, EXPR_NODE_TYPES):
        return type(node)(*(_exact(arg, promotion, False) for arg in init_args(node)))
    return node


def _exact_unit(node: Any, promotion: Any) -> Any:
    """``node``, an index or a comparison, without its conversions into int64."""
    if not _has_conversion(node):
        return node
    stripped = _without_int64(node)
    leaves = _integer_leaves(stripped)
    for leaf in leaves:
        native = promotion.types(leaf)[0]
        if not native or not all(_int64(sample) for sample in native):
            return node
    return stripped


def _int64(sample: Any) -> bool:
    """Whether a native sample is an int64 or a Python int (not a truth value)."""
    from loopty.ir.promotion import _kind

    if isinstance(sample, bool | np.bool_):
        return False
    kind = _kind(sample)
    return kind is not None and kind[0] == _INT64


def _without_int64(node: Any) -> Any:
    """``node`` with each conversion into int64 its arithmetic reaches left out."""
    if _conversion(node, "np.int64"):
        return _without_int64(node.parameters[0])
    if isinstance(node, COMPARISON_TYPES):
        return type(node)(
            _without_int64(node.left), node.operator, _without_int64(node.right)
        )
    if isinstance(node, _INTEGER_ARITHMETIC):
        return type(node)(*(_without_int64(arg) for arg in init_args(node)))
    if isinstance(node, tuple):
        return tuple(_without_int64(item) for item in node)
    return node


def _integer_leaves(node: Any) -> list[Any]:
    """The operands of the integer arithmetic of ``node``, which :func:`exact` asks."""
    if isinstance(node, COMPARISON_TYPES):
        return _integer_leaves(node.left) + _integer_leaves(node.right)
    if isinstance(node, _INTEGER_ARITHMETIC):
        out: list[Any] = []
        for arg in init_args(node):
            out.extend(_integer_leaves(arg))
        return out
    if isinstance(node, tuple):
        return [leaf for item in node for leaf in _integer_leaves(item)]
    return [node]


def _typed(kinds: set[tuple[np.dtype, bool]]) -> str:
    """``a float64``, ``a Python int``: the types a native value may have, in words."""
    python = {"b": "bool", "i": "int", "u": "int", "f": "float", "c": "complex"}
    names = sorted(
        {
            f"Python {python[dtype.kind]}" if weak else dtype.name
            for dtype, weak in kinds
        }
    )
    return " or ".join(_a(name) for name in names)


def _a(name: str) -> str:
    """``an int8``, ``a uint64``, ``a Python int``: a type's name with its article."""
    return f"an {name}" if name.startswith(("int", "a", "e", "i", "o")) else f"a {name}"


# }}}


def _restated(
    expr: Any,
    arrays: Mapping[str, Callable[[tuple[Any, ...], str], Any]],
    values: Mapping[str, Any],
    functions: set[str],
    avoid: set[str],
    where: str,
) -> Any:
    """``expr`` with the callee's names replaced by the caller's."""
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        name = expr.aggregate.name
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        indices = tuple(
            _restated(part, arrays, values, functions, avoid, where) for part in index
        )
        if name in arrays:
            return arrays[name](indices, where)
        if name in functions or name in values:
            raise _Refused(name)
        return type(expr)(expr.aggregate, indices[0] if len(indices) == 1 else indices)
    if isinstance(expr, VAR_TYPES):
        if expr.name in arrays or expr.name in functions:
            raise _Refused(expr.name)
        return values.get(expr.name, expr)
    if hasattr(expr, "binders") and isinstance(expr, EXPR_NODE_TYPES):
        inner = dict(values)
        binders = []
        for var, domain in expr.binders:
            new_domain = _restated_domain(
                domain, arrays, inner, functions, avoid, where
            )
            name = var.name
            if name in avoid:
                stem, suffix = name, 0
                while f"{stem}_{suffix}" in avoid:
                    suffix += 1
                name = f"{stem}_{suffix}"
            avoid = avoid | {name}
            new_var = Var(name)
            inner[var.name] = new_var
            binders.append((new_var, new_domain))
        body = _restated(expr.body, arrays, inner, functions, avoid, where)
        guard = (
            None
            if expr.guard is None
            else _restated(expr.guard, arrays, inner, functions, avoid, where)
        )
        return type(expr)(tuple(binders), body, guard)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        return type(expr)(
            *(_restated(arg, arrays, values, functions, avoid, where) for arg in args)
        )
    if isinstance(expr, tuple):
        return tuple(
            _restated(item, arrays, values, functions, avoid, where) for item in expr
        )
    return expr


def _restated_domain(
    domain: Any,
    arrays: Mapping[str, Callable[[tuple[Any, ...], str], Any]],
    values: Mapping[str, Any],
    functions: set[str],
    avoid: set[str],
    where: str,
) -> Any:
    """A binder's domain in the caller's names: a ``Fin`` with its bound replaced."""
    import dataclasses

    if isinstance(domain, FinType):
        return dataclasses.replace(
            domain,
            bound=_tidy(
                _restated(domain.bound, arrays, values, functions, avoid, where)
            ),
        )
    if isinstance(domain, Refined):
        return dataclasses.replace(
            domain,
            base=_restated_domain(domain.base, arrays, values, functions, avoid, where),
            props=tuple(
                _restated(p, arrays, values, functions, avoid, where)
                for p in domain.props
            ),
        )
    return domain


def _read_when_passed(argument: Argument) -> set[str]:
    """The arrays a native call reads to evaluate ``argument`` as it is made."""
    if argument.kind == "scalar":
        return _arrays_read(argument.value)
    if argument.kind == "row":
        return _arrays_read(argument.prefix)
    if argument.kind == "function":
        return set().union(*(_held_reads(value) for value in argument.value))
    if argument.kind == "gather":
        out = {argument.array} if argument.array is not None else set()
        index = argument.index
        if index is not None:
            if index.array is not None:
                out.add(index.array)
            out |= _read_when_passed(index)
        return out
    return set()


def _captured(function: Any, seen: set[int] | None = None) -> tuple[Any, ...]:
    """The values ``function`` captured when it was made, which a call holds."""
    import functools
    import types

    seen = set() if seen is None else seen
    if id(function) in seen:
        return ()
    seen.add(id(function))
    if isinstance(function, functools.partial):
        values = [*function.args, *function.keywords.values()]
        inner = function.func
    elif isinstance(function, types.FunctionType):
        values = [
            *(function.__defaults__ or ()),
            *(function.__kwdefaults__ or {}).values(),
        ]
        for cell in function.__closure__ or ():
            try:
                values.append(cell.cell_contents)
            except ValueError:  # a name not bound yet
                continue
        inner = None
    else:
        return ()
    out: list[Any] = []
    for value in values:
        if isinstance(value, functools.partial | types.FunctionType):
            out.extend(_captured(value, seen))
        else:
            out.append(value)
    if inner is not None:
        out.extend(_captured(inner, seen))
    return tuple(out)


def _held_reads(value: Any) -> set[str]:
    """The arrays a value a function captured was read from when it was made."""
    if isinstance(value, _RowView):
        return _arrays_read(value.prefix) | _held_reads(value.base)
    if isinstance(value, _GatherView):
        return (
            {_root(value.source), _root(value.index)}
            | _held_reads(value.source)
            | _held_reads(value.index)
        )
    if isinstance(value, SymArr | SymDom):
        return set()
    return _arrays_read(value)


def _root(view: SymArr) -> str:
    """The array of the trace a view's cells are in: ``A`` of ``A[i]``."""
    while isinstance(view, _RowView | _GatherView):
        view = view.base if isinstance(view, _RowView) else view.source
    return view.name


def _arrays_read(expr: Any) -> set[str]:
    """The arrays ``expr`` reads a cell of, ``A`` for ``A[i, 0]``, sums included."""
    out: set[str] = set()

    def walk(node: Any) -> None:
        aggregate = getattr(node, "aggregate", None)
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(aggregate, VAR_TYPES):
            out.add(aggregate.name)
            walk(node.index)
        elif hasattr(node, "binders") and isinstance(node, EXPR_NODE_TYPES):
            walk(node.body)
            walk(getattr(node, "guard", None))
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return out


def _view_names(proxy: Any) -> set[str]:
    """The caller's names the indices of a view mention: ``i`` of ``A[i]``."""
    if isinstance(proxy, _RowView):
        return set(_names_in(proxy.prefix)) | _view_names(proxy.base)
    if isinstance(proxy, _GatherView):
        return _view_names(proxy.index) | _view_names(proxy.source)
    return set()


def _fin_bound(sort: Any) -> Any:
    """The bound of a ``Fin`` sort, a refinement's included, or ``None``."""
    base = sort.base if isinstance(sort, Refined) else sort
    return base.bound if isinstance(base, FinType) else None


def _unknown(expr: Any, values: Mapping[str, Any], sizes: set[str]) -> set[str]:
    """The callee's sizes ``expr`` names that no argument has fixed yet."""
    return {name for name in _names_in(expr) if name in sizes and name not in values}


def _tidy(expr: Any) -> Any:
    """``expr`` with the integers of a sum of names added up (see compose)."""
    from loopty.ir.compose import _tidy as tidy

    return tidy(expr)


def _same_sort(mine: Any, theirs: Any) -> bool:
    """Whether an array of ``theirs`` may stand for a parameter of ``mine``."""
    from loopty.ir.contract import integral_sort, native_storage

    if str(mine) == str(theirs):
        return True
    if integral_sort(mine) or integral_sort(theirs):
        return False
    stored = native_storage(mine)
    return stored is not None and stored == native_storage(theirs)


def _sort_text(sort: Any) -> str:
    """A sort as a message writes it, a numpy scalar type by its dtype's name."""
    if isinstance(sort, type) and issubclass(sort, np.generic):
        return np.dtype(sort).name
    return str(sort)


def _shape_text(typ: ArrType) -> str:
    """``an array over Where[...]``, or ``a dense or ragged array``."""
    if typ.domain is not None:
        return f"an array over {typ.domain}"
    return "a dense or ragged array"
