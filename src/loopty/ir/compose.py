"""A program's term: its kernel calls, composed in call order.

Composes recorded ``@program`` kernel calls and ``Arr.zeros``/``Arr.zeros_like``
temporaries into a single :class:`~loopty.ir.term.Term`, unifying sizes and
discharging or guarding inter-call requirements under ISL hypotheses.
"""

from __future__ import annotations

import dataclasses
import dis
import inspect
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

import islpy as isl
import numpy as np
from lanky.prelude import FinType, Nat, Refined
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    LogicalOr,
    Subscript,
    Var,
    init_args,
    render,
    structurally_equal,
)

from loopty import _lazy_module
from loopty.ir.contract import (
    CHECKED_STORAGE,
    holds_natively,
    integral_sort,
    native_storage,
    sort_bound,
    storage_wanted,
)
from loopty.ir.description import conjunction, describe, description_of
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import NonAffine, domain_set, expr_text, free_names
from loopty.ir.idx import Reflections
from loopty.ir.names import rename
from loopty.ir.per_thread import Stack
from loopty.ir.size_conditions import SizeCondition, check_size_conditions
from loopty.ir.table import Table, passed_message
from loopty.ir.term import (
    Access,
    ArrType,
    Binder,
    Callsite,
    Fiber,
    Hypothesis,
    Reduction,
    Requirement,
    Scope,
    ScopedTemp,
    Stmt,
    Term,
    declared_layout,
)
from loopty.ir.trace import TraceError
from loopty.ir.validate import validate

_hypotheses: Any = _lazy_module("loopty.verify.hypotheses", globals(), "_hypotheses")

__all__ = [
    "ProgramValue",
    "current_recorder",
    "rename_expr",
    "rename_set",
    "stopped_at",
    "trace_program",
]

_NON_WORD_RE = re.compile(r"\W")


# {{{ renaming a term's names


def rename_expr(expr: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    """Simultaneously rename names in ``names`` and substitute ``exprs`` in ``expr``."""
    import sys

    if sys.modules.get("loopy") is not None:
        from loopy.symbolic import TypeCast

        if isinstance(expr, TypeCast):
            child = rename_expr(expr.child, names, exprs)
            return expr if child is expr.child else TypeCast(expr.type, child)
    if isinstance(expr, Access):
        return Access(
            names.get(expr.array, expr.array),
            tuple(rename_expr(index, names, exprs) for index in expr.indices),
        )
    if isinstance(expr, Reduction):
        return Reduction(
            op=expr.op,
            inames=tuple(names.get(name, name) for name in expr.inames),
            domain=rename_set(expr.domain, names, exprs),
            body=rename_expr(expr.body, names, exprs),
            exactness=expr.exactness,
            loop_domain=(
                None
                if expr.loop_domain is None
                else rename_set(expr.loop_domain, names, exprs)
            ),
            unnarrowed=expr.unnarrowed,
            outer=(
                None if expr.outer is None else rename_set(expr.outer, names, exprs)
            ),
            clause=(
                None if expr.clause is None else rename_expr(expr.clause, names, exprs)
            ),
            dtype=expr.dtype,
        )
    if isinstance(expr, VAR_TYPES):
        if expr.name in exprs:
            return exprs[expr.name]
        return type(expr)(names[expr.name]) if expr.name in names else expr
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new = tuple(rename_expr(arg, names, exprs) for arg in args)
        if all(old is changed for old, changed in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        return tuple(rename_expr(item, names, exprs) for item in expr)
    return expr


def rename_set(obj: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    """An isl set with its dimensions renamed and its parameters replaced."""
    out = rename(obj, names, exprs, what="a callee's domain in its caller's names")
    described = description_of(obj)
    if described is not None:
        describe(out, described.renamed(names, exprs))
    return out


def _isl_text(value: Any) -> str:
    if isinstance(value, bool | np.bool_):
        return "1" if value else "0"
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        if float(value).is_integer():
            return str(int(value))
        raise TraceError(
            f"the number {value} would have to stand in an iteration domain, "
            "which holds integers only; pass an integer, or pass it as a "
            "parameter of the program"
        )
    try:
        return expr_text(value)
    except NonAffine as exc:
        raise TraceError(
            f"{render(value)} would have to stand in an iteration domain, and "
            "isl can state only an affine expression of integers there"
        ) from exc


def _rename_sort(sort: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    if isinstance(sort, FinType):
        return dataclasses.replace(
            sort, bound=_tidy(rename_expr(sort.bound, names, exprs))
        )
    if isinstance(sort, Refined) and dataclasses.is_dataclass(sort):
        return dataclasses.replace(
            sort,
            base=_rename_sort(sort.base, names, exprs),
            props=tuple(rename_expr(prop, names, exprs) for prop in sort.props),
        )
    return sort


def _rename_type(typ: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    if isinstance(typ, ArrType):
        return ArrType(
            axes=tuple(_tidy(rename_expr(axis, names, exprs)) for axis in typ.axes),
            dtype=_rename_sort(typ.dtype, names, exprs),
            ragged=typ.ragged,
            layout=typ.layout,
            domain=(
                None if typ.domain is None else _rename_domain(typ.domain, names, exprs)
            ),
        )
    return _rename_sort(typ, names, exprs)


def _rename_domain(
    domain: Any, names: Mapping[str, str], exprs: Mapping[str, Any]
) -> Any:
    from loopty.ir.domain import Polyhedron, Union

    if isinstance(domain, Union):
        return Union(tuple(_rename_domain(p, names, exprs) for p in domain.pieces))
    sizes = domain.size_names()
    own_names = {k: v for k, v in names.items() if k in sizes}
    own_exprs = {k: v for k, v in exprs.items() if k in sizes}
    if not own_names and not own_exprs:
        return domain
    meant = set(own_names.values())
    for value in own_exprs.values():
        meant |= set(_names_in(value))
    if meant & set(domain.names):
        raise TraceError(
            f"the domain {domain} would be read in names one of its binders has "
            f"({', '.join(sorted(meant & set(domain.names)))}); rename the binder "
            "in the kernel's annotation"
        )
    assert isinstance(domain, Polyhedron)
    return Polyhedron(
        binders=tuple(
            (n, _tidy(rename_expr(b, own_names, own_exprs)))
            for n, b in domain.binders
        ),
        constraints=tuple(
            rename_expr(prop, own_names, own_exprs) for prop in domain.constraints
        ),
        spelling=domain.spelling,
        shown=domain.shown,
    )


def _shape_text(typ: Any) -> str:
    if isinstance(typ, ArrType) and typ.domain is not None:
        return f"an array over {typ.domain}"
    return "a dense or ragged array"


def _ragged_axes(typ: ArrType) -> str:
    axes = [str(k) for k, ragged in enumerate(typ.ragged) if ragged]
    if not axes:
        return "no axis"
    return f"axis {axes[0]}" if len(axes) == 1 else f"axes {', '.join(axes)}"


def _same_domain(first: Any, second: Any) -> bool:
    from loopty.ir.domain import compatible_ranks, dimension_names

    if not compatible_ranks(first, second):
        return False
    names = dimension_names(first.ndim, first.size_names() | second.size_names())
    left, right = first.isl_set(names), second.isl_set(names)
    left = left.align_params(right.get_space())
    right = right.align_params(left.get_space())
    return bool(left.is_equal(right))


def _is_int_leaf(node: Any) -> bool:
    return isinstance(node, int | np.integer) and not isinstance(node, bool)


def _tidy(expr: Any) -> Any:
    if not isinstance(expr, ADD_TYPES):
        return expr
    leaves: list[Any] = []

    def flatten(node: Any) -> None:
        if isinstance(node, ADD_TYPES):
            for child in node.children:
                flatten(child)
        else:
            leaves.append(node)

    flatten(expr)
    others = [leaf for leaf in leaves if not _is_int_leaf(leaf)]
    constant = sum(int(leaf) for leaf in leaves if _is_int_leaf(leaf))
    if not all(isinstance(leaf, VAR_TYPES) for leaf in others):
        return expr
    if not others:
        return constant
    out = others[0]
    for leaf in others[1:]:
        out = out + leaf
    return out + constant if constant else out


def _variables(expr: Any) -> list[Any]:
    out: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, VAR_TYPES):
            out.append(node)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)
    return out


def _names_in(expr: Any) -> list[str]:
    return list(dict.fromkeys(node.name for node in _variables(expr)))


def _same(left: Any, right: Any) -> bool:
    if structurally_equal(left, right):
        return True
    try:
        first, second = expr_text(left), expr_text(right)
    except NonAffine:
        return False
    params = sorted(free_names(first) | free_names(second))
    head = f"[{', '.join(params)}] -> " if params else ""
    return bool(
        isl.Set(f"{head}{{ : {first} < {second} or {first} > {second} }}").is_empty()
    )


def _scaled(expr: Any) -> tuple[str, int] | None:
    if not isinstance(expr, PRODUCT_TYPES) or len(expr.children) != 2:
        return None
    left, right = expr.children
    if isinstance(right, int) and not isinstance(right, bool):
        left, right = right, left
    if (
        isinstance(left, int)
        and not isinstance(left, bool)
        and left > 0
        and isinstance(right, VAR_TYPES)
    ):
        return right.name, left
    return None


def _shifted(expr: Any) -> tuple[str, int] | None:
    if isinstance(expr, VAR_TYPES):
        return expr.name, 0
    if not isinstance(expr, ADD_TYPES):
        return None
    names = [c for c in expr.children if isinstance(c, VAR_TYPES)]
    constants = [c for c in expr.children if _is_int_leaf(c)]
    if len(names) != 1 or len(names) + len(constants) != len(expr.children):
        return None
    return names[0].name, int(sum(constants))


def _plus(expr: Any, constant: int) -> Any:
    if not constant:
        return expr
    shifted = _shifted(expr)
    if shifted is None:
        return expr + constant
    name, known = shifted
    total = known + constant
    variable = next(node for node in _variables(expr) if node.name == name)
    return variable + total if total else variable


def _shown(value: Any) -> str:
    if isinstance(value, EXPR_NODE_TYPES):
        return render(value)
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    return str(value)


# }}}


# {{{ the placeholders and the recorder


def _where(frame: Any) -> str:
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"


def _stored_name(frame: Any) -> str | None:
    try:
        for instruction in dis.get_instructions(frame.f_code):
            if instruction.offset <= frame.f_lasti:
                continue
            if not instruction.opname.startswith("STORE_"):
                return None
            name = instruction.argval
            if isinstance(name, tuple) and name:
                name = name[0]
            return name if isinstance(name, str) and name.isidentifier() else None
    except Exception:  # noqa: BLE001
        return None
    return None


class ProgramValue:
    """Placeholder held by a program's body while its term is built."""

    __slots__ = ("_recorder", "like", "made", "name")

    def __init__(
        self,
        recorder: _Recorder,
        name: str,
        like: ProgramValue | None = None,
        made: bool = False,
    ) -> None:
        self._recorder = recorder
        self.name = name
        self.like = like
        self.made = made

    def _loopty_zeros_like(self, frame: Any, dtype: Any = None) -> ProgramValue:
        return self._recorder.make(self, frame, dtype)

    def _refuse(self, what: str) -> NoReturn:
        which = (
            f"the array {self.name} it made"
            if self.made
            else f"its parameter {self.name}"
        )
        raise TraceError(
            f"the body of the program {self._recorder.name} {what} {which}. A "
            "program's term is the kernels it calls, in the order it calls them, "
            "and the arrays it makes with Arr.zeros_like(...), so its body may "
            "pass its arguments to kernels and nothing else: whatever else it did "
            "to them would not be in the term, and the compiled program would "
            "compute something the native one does not. Do the work in a kernel "
            "and pass it the arrays; a loop whose trip count is an argument is a "
            "host loop, which a program's term does not have."
        )

    def __getattr__(self, attribute: str) -> Any:
        if attribute.startswith("__") and attribute.endswith("__"):
            raise AttributeError(attribute)
        if attribute == "dom":
            return _ProgramDom(self, ())
        if attribute == "shape":
            return _ProgramShape(self)
        self._refuse(f"asks for .{attribute} of")

    def __repr__(self) -> str:
        return f"<{self.name} of the program {self._recorder.name}>"


_SIZE_OF = "@size"


def size_of(name: str, index: tuple[int, ...] = ()) -> Var:
    return Var(f"{_SIZE_OF}:{name}:{','.join(str(k) for k in index)}")


class _ProgramDom:
    """``x.dom`` of a program's placeholder: exposes ``.size`` for ``Arr.zeros``."""

    __slots__ = ("prefix", "value")

    def __init__(self, value: ProgramValue, prefix: tuple[Any, ...]) -> None:
        self.value = value
        self.prefix = prefix

    @property
    def size(self) -> Any:
        return size_of(self.value.name, self.prefix)

    def __getitem__(self, index: Any) -> _ProgramDom:
        if not _is_int_leaf(index):
            self.value._refuse("takes a fiber at a value that is no number of")
        if index < 0:
            spelled = f"{self.value.name}.dom" + "".join(
                f"[{k}]" for k in (*self.prefix, int(index))
            )
            raise TraceError(
                f"the body of the program {self.value._recorder.name} takes "
                f"{spelled}, a fiber at a negative index, which no axis has: "
                f"natively {spelled} raises IndexError at every size. Index "
                "a fiber from 0"
            )
        return _ProgramDom(self.value, (*self.prefix, int(index)))

    def __iter__(self) -> Any:
        self.value._refuse("iterates over the domain of")

    def __len__(self) -> int:
        self.value._refuse("asks for the length of the domain of")

    def __bool__(self) -> bool:
        self.value._refuse("branches on the domain of")


#: ``u.shape[1]`` in a program's body, before the type of ``u`` is known.
_SHAPE_OF = "@shape"


class _ProgramShape:
    """``x.shape`` of a program's placeholder: ``x.shape[k]`` sizes an ``Arr.zeros``.

    It has a value where an outer axis is empty, and ``x.dom[0].size`` has none.
    """

    __slots__ = ("value",)

    def __init__(self, value: ProgramValue) -> None:
        self.value = value

    def __getitem__(self, axis: Any) -> Var:
        if not _is_int_leaf(axis):
            self.value._refuse("takes more than one axis of the shape of")
        return Var(f"{_SHAPE_OF}:{self.value.name}:{int(axis)}")

    def __iter__(self) -> Any:
        self.value._refuse("iterates over the shape of")

    def __len__(self) -> int:
        self.value._refuse("asks for the length of the shape of")


def _refusing(what: str) -> Any:
    def method(self: ProgramValue, *_args: Any, **_kwargs: Any) -> Any:
        self._refuse(what)

    return method


_REFUSED_DUNDERS = (
    ("getitem", "reads a cell of"),
    ("setitem", "writes a cell of"),
    ("delitem", "deletes a cell of"),
    ("iter", "iterates over"),
    ("contains", "searches"),
    ("len", "asks for the length of"),
    ("bool", "branches on"),
    ("index", "uses as an integer (a loop count, say)"),
    ("int", "uses as an integer"),
    ("float", "uses as a number"),
    ("complex", "uses as a number"),
    ("array", "hands numpy"),
    ("array_ufunc", "hands numpy"),
    ("array_function", "hands numpy"),
)
for _dunder, _reason in _REFUSED_DUNDERS:
    setattr(ProgramValue, f"__{_dunder}__", _refusing(_reason))

_BINARY = "add sub mul truediv floordiv mod pow matmul and or xor lshift rshift"
_UNREFLECTED = "neg pos abs invert lt le gt ge"
for _op in _BINARY.split():
    setattr(ProgramValue, f"__{_op}__", _refusing("computes with"))
    setattr(ProgramValue, f"__r{_op}__", _refusing("computes with"))
for _op in _UNREFLECTED.split():
    setattr(ProgramValue, f"__{_op}__", _refusing("computes with"))


@dataclass
class _Call:
    kernel: Any
    bound: dict[str, Any]
    where: str
    uses: tuple[Any, ...]


@dataclass
class _Made:
    value: ProgramValue
    where: str
    dtype: Any = None
    declared: Any = None
    sizes: dict[str, Any] | None = None
    storage: str = "box"


@dataclass
class _Want:
    kind: str
    param: str
    array: str
    writer: str
    owner: str = ""
    counts: str = ""


@dataclass
class _Done:
    label: str
    kernel: Any
    where: str
    start: int
    stmts: list[Stmt]
    post: Any
    types: dict[str, Any]
    arrays: dict[str, str]
    written: set[str]
    wants: list[_Want]
    uses: tuple[Any, ...]
    binders: tuple[Binder, ...] = ()
    callsites: tuple[Callsite, ...] = ()


_POS_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


class _Recorder:
    """What one run of a program's body against placeholders did, in order."""

    def __init__(self, program: Any, names: Sequence[str]) -> None:
        self.name = program.__name__
        self.where = program.where
        self.params = tuple(ProgramValue(self, name) for name in names)
        self.events: list[_Call | _Made] = []
        self.taken: set[str] = set(names)
        self.uses = program.uses

    def nested(self, program: Any, args: tuple, kwargs: dict) -> Any:
        from loopty.ir.specialize import push_specialization

        enclosing = self.uses
        inherited = {t.fact_id for t in enclosing}
        self.uses = (
            *enclosing, *(t for t in program.uses if t.fact_id not in inherited)
        )
        own_consts = getattr(program, "_own_const_params", {})
        call_kwargs = dict(kwargs)
        effective_consts = dict(getattr(program, "_const_values", {}))
        if own_consts:
            sig = inspect.signature(program.fn)
            pos_names = [
                p.name for p in sig.parameters.values() if p.kind in _POS_KINDS
            ]
            for cname, (spec, _default) in own_consts.items():
                if cname in call_kwargs:
                    val = spec.check(call_kwargs[cname], cname)
                    call_kwargs[cname] = effective_consts[cname] = val
                elif cname in effective_consts and cname not in pos_names[: len(args)]:
                    call_kwargs[cname] = effective_consts[cname]
        try:
            with push_specialization(
                getattr(program, "_type_bindings", {}), effective_consts
            ):
                return program.fn(*args, **call_kwargs)
        finally:
            self.uses = enclosing

    def call(self, kernel: Any, args: tuple, kwargs: dict, frame: Any) -> None:
        from loopty.ir.specialize import active_specialization

        sig = inspect.signature(kernel.fn)
        consts = getattr(kernel, "const_params", {})
        all_names = list(sig.parameters)
        pos_names = [p.name for p in sig.parameters.values() if p.kind in _POS_KINDS]
        runtime_names = [n for n in all_names if n not in consts]
        runtime_pos = [n for n in pos_names if n not in consts]
        where = _where(frame)

        bound_const_vals = getattr(kernel, "_const_values", {})
        use_runtime_pos = (
            bound_const_vals
            and len(args) <= len(runtime_pos)
            and any(name in consts for name in pos_names[: len(args)])
        )
        target_pos = runtime_pos if use_runtime_pos else pos_names
        if len(args) > len(target_pos):
            raise TraceError(
                f"{self.name} calls {kernel.__name__} at {where} with "
                f"{len(args)} arguments; it takes {len(target_pos)}"
            )
        bound = dict(zip(target_pos, args, strict=False))
        for key, value in kwargs.items():
            if key not in all_names or key in bound:
                raise TraceError(
                    f"{self.name} calls {kernel.__name__} at {where} with the "
                    f"argument {key} {'twice' if key in bound else 'it does not take'}"
                )
            bound[key] = value

        passed_consts: dict[str, Any] = {}
        runtime_bound: dict[str, Any] = {}
        for key, value in bound.items():
            if key in consts:
                passed_consts[key] = consts[key][0].check(value, key)
            else:
                runtime_bound[key] = value

        missing = [n for n in runtime_names if n not in runtime_bound]
        if missing:
            raise TraceError(
                f"{self.name} calls {kernel.__name__} at {where} without "
                f"{', '.join(missing)}"
            )

        active_types, active_consts = active_specialization()
        spec_types: dict[Any, Any] = {}
        spec_consts: dict[str, Any] = dict(passed_consts)
        for dt in getattr(kernel, "unbound_type_params", ()):
            if dt in active_types:
                spec_types[dt] = active_types[dt]
            else:
                matched = next(
                    (v for k, v in active_types.items() if k.name == dt.name), None
                )
                if matched is not None:
                    spec_types[dt] = matched
        for cname in getattr(kernel, "unbound_const_params", {}):
            if cname not in spec_consts and cname in active_consts:
                spec_consts[cname] = active_consts[cname]
        if spec_types or spec_consts:
            kernel = kernel.specialize(spec_types, **spec_consts)
        self.events.append(_Call(kernel, runtime_bound, where, self.uses))

    def declare(
        self, shape: Any, frame: Any, dtype: Any, storage: str, sizes: dict[str, Any]
    ) -> ProgramValue:
        from loopty.ir.domain import index_domain

        where = _where(frame)
        domain = index_domain(shape)
        if domain is not None:
            from loopty.ir.arr import _storage

            _storage(storage)
            declared: Any = domain
            missing = sorted(domain.size_names() - set(sizes))
            if missing:
                raise TraceError(
                    f"the program {self.name} makes an array over {domain} at "
                    f"{where} and gives no {', '.join(missing)}: give each size, "
                    f"{missing[0]}=x.dom.size for an array x of that length"
                )
        else:
            parts = shape if isinstance(shape, tuple) else (shape,)
            declared = tuple(
                part.bound if isinstance(part, FinType) else part for part in parts
            )
            if sizes:
                raise TraceError(
                    f"the program {self.name} gives sizes to Arr.zeros at {where}, "
                    "whose shape is no domain; write them in the shape, "
                    "Arr.zeros((x.dom.size, 3))"
                )
        value = self.make(None, frame, dtype)
        made = self.events[-1]
        assert isinstance(made, _Made) and made.value is value
        made.declared = declared
        made.storage = storage if domain is not None else "box"
        made.sizes = dict(sizes)
        return value

    def make(
        self, like: ProgramValue | None, frame: Any, dtype: Any = None
    ) -> ProgramValue:
        stem = _stored_name(frame) or "tmp"
        name, suffix = stem, 0
        while name in self.taken:
            name = f"{stem}_{suffix}"
            suffix += 1
        self.taken.add(name)
        value = ProgramValue(self, name, like=like, made=True)
        self.events.append(_Made(value, _where(frame), dtype))
        return value


#: The recorders of this thread's programs, innermost last.
_RECORDERS = Stack()


def current_recorder() -> _Recorder | None:
    """The recorder of the program being traced, or ``None``."""
    open_ = _RECORDERS.items
    return open_[-1] if open_ else None


def _record_program_body(program: Any) -> tuple[_Recorder, Any]:
    function = program.fn
    own_consts = getattr(program, "_own_const_params", {})
    bound_consts = getattr(program, "_const_values", {})
    names: list[str] = []
    const_vals: dict[str, Any] = {}
    sig = inspect.signature(function)
    for parameter in sig.parameters.values():
        if parameter.name in own_consts:
            if parameter.kind not in (*_POS_KINDS, inspect.Parameter.KEYWORD_ONLY):
                raise TraceError(
                    f"the program {program.__name__} takes {parameter}, and a "
                    "Const parameter must be a named parameter"
                )
            spec, default = own_consts[parameter.name]
            if parameter.name in bound_consts:
                const_vals[parameter.name] = bound_consts[parameter.name]
            elif default is not inspect.Parameter.empty:
                const_vals[parameter.name] = spec.check(default, parameter.name)
            else:
                raise TraceError(
                    f"the program {program.__name__} has Const parameter "
                    f"{parameter.name} with no default; specialize it with "
                    f".specialize({parameter.name}=...)"
                )
            continue
        if parameter.kind not in _POS_KINDS:
            raise TraceError(
                f"the program {program.__name__} takes {parameter}, and a "
                "program's term has one argument per named parameter; name each one"
            )
        if parameter.default is not inspect.Parameter.empty:
            raise TraceError(
                f"the program {program.__name__} gives its parameter "
                f"{parameter.name} the default {parameter.default!r}. Its term "
                "is one kernel, which is passed every argument, so a call that "
                "leaves it out natively has no value for it compiled; drop the "
                "default, or pass the value to the kernel inside the body"
            )
        names.append(parameter.name)
    recorder = _Recorder(program, names)
    param_by_name = dict(zip(names, recorder.params, strict=True))
    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    for parameter in sig.parameters.values():
        val = (
            const_vals[parameter.name]
            if parameter.name in const_vals
            else param_by_name[parameter.name]
        )
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            kw_args[parameter.name] = val
        else:
            pos_args.append(val)
    _RECORDERS.append(recorder)
    try:
        returned = function(*pos_args, **kw_args)
    finally:
        _RECORDERS.pop()
    return recorder, returned


def record_program_param_dtypes(program: Any) -> dict[str, Any]:
    """Infer ``{program_param: DType}`` by recording calls against placeholders."""
    from loopty.ir.specialize import push_specialization

    out: dict[str, Any] = {}
    try:
        with push_specialization(
            program._type_bindings, program._effective_const_values()
        ):
            recorder, _ = _record_program_body(program)
    except Exception:  # noqa: BLE001
        return out
    param_names = {p.name for p in recorder.params}
    for event in recorder.events:
        if not isinstance(event, _Call):
            continue
        callee = getattr(event.kernel, "_origin", None) or event.kernel
        for cparam, dt in getattr(callee, "_param_dtypes", {}).items():
            arg = event.bound.get(cparam)
            if isinstance(arg, ProgramValue) and arg.name in param_names:
                out.setdefault(arg.name, dt)
    return out


def trace_program(program: Any) -> Term:
    """Run ``program``'s body against placeholders and compose its calls."""
    recorder, returned = _record_program_body(program)
    made = _made_in(returned)
    if made is not None:
        raise TraceError(
            f"the program {program.__name__} returns {made!r}. Its term "
            "lowers to one kernel, whose results are what it writes into its "
            f"parameters, and {made.name} is a temporary of that kernel, which "
            "the compiled program keeps to itself; write the result into a "
            "parameter instead"
        )
    return _Composer(recorder, program).term()


def _made_in(value: Any) -> ProgramValue | None:
    if isinstance(value, ProgramValue):
        return value if value.made else None
    if isinstance(value, dict):
        value = tuple(value.values())
    if isinstance(value, tuple | list):
        for item in value:
            found = _made_in(item)
            if found is not None:
                return found
    return None


# }}}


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


class _Composer:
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
        from loopty.verify.typing import established_element_writes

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
        stores = established_element_writes(slot.kernel, param)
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

        from loopty.verify.faithful import KIND as FAITHFUL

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

        from loopty.verify.faithful import KIND as FAITHFUL

        return fact_id(
            FAITHFUL, getattr(kernel, "qualname", kernel.__name__),
            module=getattr(kernel, "module", None),
            line=getattr(kernel, "line", None),
        )

    def restatement_id(self, kernel: Any) -> str:
        from loopty.verify.typing import restatement_id

        return restatement_id(
            self.owner["owner"], kernel.definition,
            module=self.owner["module"], line=self.owner["line"],
        )

    def requirement_id(self, label: str, kind: str, param: str) -> str:
        from loopty.verify.typing import requirement_id

        return requirement_id(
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


# }}}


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
