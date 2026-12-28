"""Program placeholders, call records, and body recorder for composition."""

from __future__ import annotations

import dis
import inspect
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from lanky.prelude import FinType
from lanky.terms import Var

from loopty.ir.compose.renaming import (
    _is_int_leaf,
)
from loopty.ir.per_thread import Stack
from loopty.ir.term import Binder, Callsite, Stmt, Term
from loopty.ir.trace import TraceError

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
    from loopty.ir.compose.composer import _Composer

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

