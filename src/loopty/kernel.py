"""The ``@kernel`` and ``@program`` decorators, and the theory they belong to.

A decorated kernel stays callable: the decorator is inert in the mypy sense, so
``python file.py`` runs the body on numpy as the reference implementation. What
the decorator adds is registration (the object joins ``lanky.registry`` in
import order, so ``lanky check FILE`` finds it) and a lazily traced
:class:`~loopty.term.Term`.

Outputs are parameters, loopy style: a kernel takes its output arrays as
arguments, and the return annotation is not a result type but a proposition
about the parameters, the postcondition. Sizes are not parameters at all; they
come from the arrays, which is why the body iterates ``y.dom`` and never a name
out of the annotations, and why the very same body runs on real data.

Annotations are evaluated rather than parsed, so a kernel file wants
``from __future__ import annotations``: the sizes in ``Arr[Fin[n], Real]`` have
no binding anywhere, and lanky's :class:`~lanky.terms.Scope` invents them while
evaluating the annotation string. (ruff will want ``F821`` ignored for such a
file, the same as for a file carrying theorem statements.)

``KernelTheory`` is what lanky asks for the facts of such an object; it runs the
typing rules in :mod:`loopty.typing` over the traced term. Tracing is done once
and cached, because every fact about a kernel is a fact about the same term.

Every fact a kernel or a program claims is keyed by its definition, through
:func:`lanky.ledger.fact_id`: the kind, then the module the file's path gives
it under its source root (:func:`lanky.check.module_name`), the qualified name
and the line, then what the fact is about. ``scan``'s postcondition in
``spmv.py`` is ``postcondition:spmv.scan@69`` in that file's ledger and in the
``rests_on`` of any program that calls it, from that file or from another, and
a kernel of the same name defined somewhere else has an id of its own.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import copy
import dataclasses
import functools
import inspect
import os
import sys
import textwrap
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from types import FunctionType, ModuleType
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.check import module_name
from lanky.ledger import Fact, Status, fact_id
from lanky.plugins import registry
from lanky.terms import evaluate_annotations, render

from loopty import typing as rules
from loopty.arr import (
    SCRATCH_DEPRECATION_MESSAGE,
    Arr,
    ArrSpec,
    Scratch,
    _suppress_scratch_deprecation,
    _user_warning_stacklevel,
)
from loopty.compose import current_recorder, trace_program
from loopty.contract import (
    check_arguments,
    native_copy,
    native_scalar,
    read_storage,
    written_storage,
)
from loopty.specialize import (
    ConstSpec,
    DType,
    active_specialization,
    extract_const_params,
    extract_type_params,
    format_specialization,
    infer_type_bindings,
    push_specialization,
    substitute_annotations,
)
from loopty.term import (
    ArrType,
    Term,
    declared_layout,
    free_name_sorts,
    free_name_sorts_message,
)
from loopty.trace import (
    TraceError,
    array_type,
    current_tracer,
    explicit_ragged_offsets,
    mask_writes,
    read_elements_as,
    result_name,
    returned_sort,
    trace,
)

__all__ = [
    "Kernel",
    "KernelTheory",
    "Program",
    "ensure_registered",
    "kernel",
    "program",
    "schedule_facts",
]


def _annotations(fn: Any) -> dict[str, Any]:
    """Retain finite binders in the postcondition when reading annotations."""
    if "quantified" in inspect.signature(evaluate_annotations).parameters:
        return evaluate_annotations(fn, quantified=("return",))
    # The 0.6 reader binds literal domains through a context manager.
    # Give each annotation to that reader once and keep the author's globals.
    from lanky.terms import _binding_literals

    annotations = inspect.get_annotations(fn, eval_str=False)
    if "return" not in annotations or not isinstance(annotations["return"], str):
        return evaluate_annotations(fn)
    view = FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    view.__qualname__ = fn.__qualname__
    view.__kwdefaults__ = fn.__kwdefaults__
    view.__annotations__ = {
        name: a for name, a in annotations.items() if name != "return"
    }
    found = evaluate_annotations(view)
    view.__annotations__ = {"return": annotations["return"]}
    with _binding_literals():
        found.update(evaluate_annotations(view))
    return found


def _is_annotation_token(value: Any) -> bool:
    """Whether a local variable holds an immutable annotation token value."""
    from lanky.prelude import FinType, LankyType, SumType
    from lanky.terms import Dim, Var

    from loopty.arr import Ragged, RaggedSpec
    from loopty.domain import Polyhedron, Union, Where
    from loopty.idx import Fin
    from loopty.layout import Layout
    from loopty.specialize import Const

    if any(
        value is tok
        for tok in (Arr, Scratch, Fin, Where, Ragged, Const, Dim, DType)
    ):
        return True
    if isinstance(
        value,
        (
            ModuleType,
            Var,
            RaggedSpec,
            DType,
            ConstSpec,
            ArrSpec,
            FinType,
            LankyType,
            SumType,
            Polyhedron,
            Union,
            Layout,
        ),
    ):
        return True
    return isinstance(value, type) and issubclass(value, np.generic)


def _capture_annotation_locals(fn: Any, frame: Any) -> dict[str, Any]:
    """Capture annotation-level locals from ``frame`` when ``fn`` is defined locally.

    Under ``from __future__ import annotations``, tokens such as local
    ``Dim("n")``, ``Ragged("pairs")``, or
    ``DType("T")`` are not in ``fn.__globals__`` or ``fn.__closure__`` because
    annotations are strings. Capturing only immutable annotation tokens avoids
    retaining runtime data while letting postponed annotations resolve local
    declarations identically to eager annotations.
    """
    if frame is None:
        return {}
    fn_globals = getattr(fn, "__globals__", None)
    f_locals = frame.f_locals
    if f_locals is fn_globals:
        return {}
    return {
        name: value
        for name, value in f_locals.items()
        if _is_annotation_token(value)
    }


def _annotation_view(fn: Any, extra_locals: dict[str, Any]) -> Any:
    """Return ``fn`` (or a shallow FunctionType view with ``extra_locals`` merged)."""
    if not extra_locals or not isinstance(fn, FunctionType):
        return fn
    merged = {**fn.__globals__, **extra_locals}
    view = FunctionType(
        fn.__code__, merged, fn.__name__, fn.__defaults__, fn.__closure__
    )
    view.__qualname__ = fn.__qualname__
    view.__kwdefaults__ = fn.__kwdefaults__
    view.__annotations__ = inspect.get_annotations(fn, eval_str=False)
    return view


# {{{ body-level local array declarations (name: Arr[...])


_BODY_LOCALS: contextvars.ContextVar[Mapping[str, Any] | None] = contextvars.ContextVar(
    "loopty_body_locals", default=None
)


def _resolve_body_local(name: str) -> Any:
    """Return the active native or symbolic local array bound to ``name``."""
    locals_map = _BODY_LOCALS.get()
    if locals_map is None or name not in locals_map:
        raise RuntimeError(
            f"loopty internal error: body-local array {name!r} is not bound"
        )
    return locals_map[name]


@contextlib.contextmanager
def _push_body_locals(locals_map: Mapping[str, Any]) -> Iterator[None]:
    """Bind ``locals_map`` for top-level ``name: Arr[...]`` body declarations."""
    if not locals_map:
        yield
        return
    token = _BODY_LOCALS.set(locals_map)
    try:
        yield
    finally:
        _BODY_LOCALS.reset(token)


def _make_cell(value: Any) -> Any:
    """Create a CPython closure cell holding ``value``."""
    closure = (lambda: value).__closure__
    assert closure is not None
    return closure[0]


def _has_postponed_scratch(fn: Any) -> bool:
    """Whether ``fn`` has a postponed string parameter annotation naming ``Scratch``."""
    raw = inspect.get_annotations(fn, eval_str=False)
    for name, ann in raw.items():
        if name == "return" or not isinstance(ann, str) or "Scratch" not in ann:
            continue
        try:
            tree = ast.parse(ann.lstrip(" \t"), mode="eval")
        except SyntaxError:
            continue
        if any(
            isinstance(node, ast.Name) and node.id == "Scratch"
            for node in ast.walk(tree)
        ):
            return True
    return False


def _parse_body_ann_assigns(
    fn: Any,
) -> tuple[ast.FunctionDef, int, int, list[tuple[str, ast.AnnAssign]]] | None:
    """Parse ``fn`` and collect top-level bare ``name: T`` annotations in its body."""
    try:
        lines, start_lineno = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return None
    raw_source = "".join(lines)
    dedented = textwrap.dedent(raw_source)
    indent = 0
    for raw_line, ded_line in zip(
        lines, dedented.splitlines(keepends=True), strict=False
    ):
        if raw_line.strip():
            indent = len(raw_line) - len(ded_line)
            break
    try:
        tree = ast.parse(dedented, filename=fn.__code__.co_filename)
    except (SyntaxError, IndentationError):
        return None
    if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    func_node = tree.body[0]
    candidates = [
        (stmt.target.id, stmt)
        for stmt in func_node.body
        if isinstance(stmt, ast.AnnAssign)
        and stmt.value is None
        and stmt.simple
        and isinstance(stmt.target, ast.Name)
    ]
    if not candidates:
        return None
    return func_node, start_lineno, indent, candidates


def _annotation_uses_arr_or_scratch(
    node: ast.expr, namespace: Mapping[str, Any]
) -> bool:
    """Whether ``node`` syntactically references ``Arr`` or ``Scratch``."""
    if isinstance(node, ast.Name) and isinstance(namespace.get(node.id), ArrSpec):
        return True
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            base_name = child.value.id
            if base_name in ("Arr", "Scratch") or namespace.get(base_name) in (
                Arr,
                Scratch,
            ):
                return True
    return False


def _eval_body_arr_specs(
    fn: Any, extra_locals: Mapping[str, Any], qualname: str
) -> tuple[dict[str, ArrSpec], tuple[ast.FunctionDef, int, int] | None]:
    """Evaluate top-level bare ``name: Arr[...]`` declarations in ``fn``'s body."""
    parsed = _parse_body_ann_assigns(fn)
    if parsed is None:
        return {}, None
    func_node, start_lineno, indent, candidates = parsed
    sig_params = set(inspect.signature(fn).parameters)
    eval_fn = _annotation_view(fn, dict(extra_locals))
    merged_ns = {**getattr(fn, "__globals__", {}), **extra_locals}
    specs: dict[str, ArrSpec] = {}
    for name, stmt in candidates:
        expr_str = ast.unparse(stmt.annotation)
        probe = FunctionType(
            eval_fn.__code__,
            eval_fn.__globals__,
            eval_fn.__name__,
            eval_fn.__defaults__,
            eval_fn.__closure__,
        )
        probe.__qualname__ = eval_fn.__qualname__
        probe.__kwdefaults__ = eval_fn.__kwdefaults__
        probe.__annotations__ = {name: expr_str}
        try:
            evaluated = evaluate_annotations(probe)
        except AttributeError as exc:
            if _annotation_uses_arr_or_scratch(stmt.annotation, merged_ns):
                raise TraceError(
                    f"in {qualname}: failed to evaluate local array annotation "
                    f"`{name}: {expr_str}`: {exc}"
                ) from exc
            continue
        except Exception:
            if _annotation_uses_arr_or_scratch(stmt.annotation, merged_ns):
                raise
            continue
        val = evaluated.get(name)
        if not isinstance(val, ArrSpec):
            if (
                isinstance(val, prim.Subscript)
                and isinstance(val.aggregate, prim.Variable)
                and val.aggregate.name in ("Arr", "Scratch")
                and val.aggregate.name not in merged_ns
            ):
                raise TraceError(
                    f"the annotation of {name} in {qualname} uses "
                    f"{val.aggregate.name}, which is undefined in the module. "
                    f"Import {val.aggregate.name} at module level"
                )
            continue
        if name in sig_params:
            raise TypeError(
                f"local array {name!r} in {qualname} shadows parameter {name!r}; "
                "choose a different name for the local array"
            )
        if name in specs:
            raise TypeError(
                f"local array {name!r} is declared more than once in {qualname}"
            )
        specs[name] = dataclasses.replace(val, scratch=True)
    if not specs:
        return {}, None
    return specs, (func_node, start_lineno, indent)


def _compile_body_locals_fn(
    fn: Any,
    parsed: tuple[ast.FunctionDef, int, int],
    local_names: frozenset[str],
) -> FunctionType:
    """Compile a clone of ``fn`` that binds top-level ``name: Arr[...]`` locals."""
    func_node, start_lineno, indent = parsed
    func_copy = copy.deepcopy(func_node)
    ast.increment_lineno(func_copy, start_lineno - 1)
    if indent:
        for child in ast.walk(func_copy):
            if getattr(child, "col_offset", None) is not None:
                child.col_offset += indent
            if getattr(child, "end_col_offset", None) is not None:
                child.end_col_offset += indent

    orig_freevars = fn.__code__.co_freevars
    used_ids = (
        {node.id for node in ast.walk(func_copy) if isinstance(node, ast.Name)}
        | set(orig_freevars)
        | {
            arg.arg
            for arg in ast.walk(func_copy.args)
            if isinstance(arg, ast.arg)
        }
    )
    helper_name = "__loopty_local__"
    suffix = 0
    while helper_name in used_ids:
        helper_name = f"__loopty_local_{suffix}__"
        suffix += 1

    # Strip decorators, annotations, and default expressions; runtime defaults
    # and closures are re-attached directly from ``fn`` below.
    func_copy.decorator_list = []
    func_copy.returns = None
    for arg in (
        *func_copy.args.posonlyargs,
        *func_copy.args.args,
        *func_copy.args.kwonlyargs,
    ):
        arg.annotation = None
    if func_copy.args.vararg is not None:
        func_copy.args.vararg.annotation = None
    if func_copy.args.kwarg is not None:
        func_copy.args.kwarg.annotation = None
    func_copy.args.defaults = []
    func_copy.args.kw_defaults = [None] * len(func_copy.args.kwonlyargs)

    new_body: list[ast.stmt] = []
    for stmt in func_copy.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and stmt.value is None
            and stmt.simple
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in local_names
        ):
            assign = ast.Assign(
                targets=[ast.Name(id=stmt.target.id, ctx=ast.Store())],
                value=ast.Call(
                    func=ast.Name(id=helper_name, ctx=ast.Load()),
                    args=[ast.Constant(value=stmt.target.id)],
                    keywords=[],
                ),
            )
            ast.copy_location(assign, stmt)
            ast.fix_missing_locations(assign)
            new_body.append(assign)
        else:
            new_body.append(stmt)
    func_copy.body = new_body

    builder_args = [
        ast.arg(
            arg=name,
            lineno=func_copy.lineno,
            end_lineno=func_copy.lineno,
            col_offset=0,
            end_col_offset=0,
        )
        for name in (helper_name, *orig_freevars)
    ]
    ret_line = func_copy.end_lineno or func_copy.lineno
    ret_node = ast.Return(
        value=ast.Name(
            id=func_copy.name,
            ctx=ast.Load(),
            lineno=ret_line,
            end_lineno=ret_line,
            col_offset=0,
            end_col_offset=0,
        ),
        lineno=ret_line,
        end_lineno=ret_line,
        col_offset=0,
        end_col_offset=0,
    )
    builder = ast.FunctionDef(
        name="__loopty_body_builder__",
        args=ast.arguments(
            posonlyargs=[],
            args=builder_args,
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[func_copy, ret_node],
        decorator_list=[],
        returns=None,
        lineno=func_copy.lineno,
        end_lineno=ret_line,
        col_offset=0,
        end_col_offset=0,
    )
    module = ast.Module(body=[builder], type_ignores=[])
    ast.fix_missing_locations(module)
    compiled = compile(module, fn.__code__.co_filename, "exec")
    ns: dict[str, Any] = {}
    exec(compiled, ns)
    built_fn = ns["__loopty_body_builder__"](
        _resolve_body_local, *(None for _ in orig_freevars)
    )
    new_code = built_fn.__code__
    orig_cells = dict(zip(orig_freevars, fn.__closure__ or (), strict=True))
    helper_cell = _make_cell(_resolve_body_local)
    new_closure = tuple(
        helper_cell if fv == helper_name else orig_cells[fv]
        for fv in new_code.co_freevars
    )
    exec_fn = FunctionType(
        new_code,
        fn.__globals__,
        fn.__name__,
        fn.__defaults__,
        new_closure,
    )
    exec_fn.__kwdefaults__ = fn.__kwdefaults__
    exec_fn.__qualname__ = fn.__qualname__
    exec_fn.__module__ = fn.__module__
    return exec_fn


def _allocate_scratch_array(
    name: str,
    typ: ArrType,
    sizes: Mapping[str, int],
    bound: Mapping[str, Any],
    param_types: Mapping[str, Any],
    explicit_offsets: Sequence[tuple[str, str]],
    qualname: str,
) -> Arr:
    """Allocate a concrete native ``Arr`` for a kernel-local or scratch array."""
    from lanky.terms import evaluate

    from loopty.contract import native_storage
    from loopty.trace import _free_size_names

    dtype = native_storage(typ.dtype) or typ.dtype
    if typ.domain is not None:
        needed_names = sorted(typ.domain.size_names())
        missing = [s for s in needed_names if s not in sizes]
        if missing:
            missing_str = ", ".join(missing)
            raise TypeError(
                f"local array {name!r} in {qualname} uses unresolved size "
                f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
                "every dimension must come from a constant or a kernel parameter"
            )
        needed = {size: sizes[size] for size in needed_names}
        return Arr.zeros(typ.domain, dtype, storage=typ.layout or "box", **needed)
    if any(typ.ragged):
        missing = sorted(_free_size_names(typ.shape_terms) - set(sizes))
        if missing:
            missing_str = ", ".join(missing)
            raise TypeError(
                f"local array {name!r} in {qualname} uses unresolved size "
                f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
                "every dimension must come from a constant or a kernel parameter"
            )
        rag_axis = typ.axes[1]
        rag_name = getattr(rag_axis, "name", None)
        offsets_map = dict(explicit_offsets)
        if isinstance(rag_name, str) and rag_name in bound:
            cnt_val = bound[rag_name]
            cnt_arr = (
                cnt_val.numpy() if isinstance(cnt_val, Arr) else np.asarray(cnt_val)
            )
            return Arr.ragged(cnt_arr, dtype=dtype)
        if isinstance(rag_name, str) and rag_name in offsets_map:
            off_param = offsets_map[rag_name]
            if off_param in bound:
                off_val = bound[off_param]
                off_arr = (
                    off_val.numpy()
                    if isinstance(off_val, Arr)
                    else np.asarray(off_val)
                )
                return Arr.ragged(offsets=off_arr, dtype=dtype)
        for pname, ptyp in param_types.items():
            if (
                isinstance(ptyp, ArrType)
                and any(ptyp.ragged)
                and len(ptyp.axes) == 2
                and getattr(ptyp.axes[1], "name", None) == rag_name
                and pname in bound
                and isinstance(bound[pname], Arr)
                and bound[pname].is_ragged
            ):
                return Arr.ragged(offsets=bound[pname].offsets, dtype=dtype)
        raise TypeError(
            f"local ragged array {name!r} in {qualname} has no counts or offsets "
            "parameter to determine its row lengths"
        )
    missing = sorted(_free_size_names(typ.shape_terms) - set(sizes))
    if missing:
        missing_str = ", ".join(missing)
        raise TypeError(
            f"local array {name!r} in {qualname} uses unresolved size "
            f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
            "every dimension must come from a constant or a kernel parameter"
        )
    shape = tuple(int(evaluate(term, sizes)) for term in typ.shape_terms)
    return Arr.zeros(shape, dtype)


# }}}


class _Decorated:
    """What ``@kernel`` and ``@program`` have in common: a wrapped function.

    Both keep the original function callable and remember where it was written,
    because a fact's value depends on being able to point at the source line
    that owes it.

    ``module`` is the module name the file's path gives it under its source
    root (:func:`lanky.check.module_name`), and ``__module__`` only for a
    function with no file behind it. It is what the facts' ids are keyed by,
    with ``qualname`` and ``line``, rather than the name the module was
    imported under, which differs between ``lanky check`` of the file and an
    import of it from another.
    """

    def __init__(
        self, fn: Any, *, _annotation_locals: dict[str, Any] | None = None
    ) -> None:
        sig = inspect.signature(fn)
        for pname in sig.parameters:
            if pname in ("queue", "wait_for"):
                raise TypeError(
                    f"{fn.__name__} has a parameter called {pname!r}, which Loopty "
                    "reserves for compiled/OpenCL launch calls (queue, wait_for). "
                    "Rename the parameter"
                )
        self.fn = fn
        functools.update_wrapper(self, fn)
        code = fn.__code__
        self._base_name = fn.__name__
        self.path = code.co_filename
        self.line = code.co_firstlineno
        self.where = f"{os.path.basename(code.co_filename)}:{code.co_firstlineno}"
        self.qualname = getattr(fn, "__qualname__", fn.__name__)
        self.module = (
            module_name(code.co_filename) or getattr(fn, "__module__", "") or ""
        )
        self._annotation_locals: dict[str, Any] = dict(_annotation_locals or {})
        self._raw_annotations_cache: dict[str, Any] | None = None

    # {{{ handles

    def __getattr__(self, name: str) -> Any:
        """A loop, an array, a call or a size of the source, by its short form.

        ``reconstruct.i``, ``l2p.R``, ``l2p.unpack``: a handle a schedule
        names it by (:mod:`loopty.handles`). Only a name that is no
        attribute comes here, so the API keeps every name it has, and a
        loop named like one is reached through :attr:`loops`.
        """
        if name.startswith("_") or "fn" not in self.__dict__:
            raise AttributeError(name)
        from loopty.handles import short_name

        return short_name(self, name)

    def __dir__(self) -> list[str]:
        names: list[str] = []
        try:
            from loopty.handles import scope

            names = dir(scope(self))
        except Exception:  # noqa: BLE001 - a body that cannot be traced lists none
            names = []
        return sorted({*object.__dir__(self), *names})

    @property
    def loops(self) -> Any:
        """The loops of the source by name, the long form: ``reconstruct.loops.i``."""
        from loopty.handles import scope

        return scope(self).loops

    @property
    def arrays(self) -> Any:
        """The arrays by name, the long form: ``l2p.arrays.R``."""
        from loopty.handles import scope

        return scope(self).arrays

    @property
    def calls(self) -> Any:
        """The calls by the callee's name, the long form: ``l2p.calls.unpack``."""
        from loopty.handles import scope

        return scope(self).calls

    @property
    def sizes(self) -> Any:
        """The sizes by name, the long form: ``mass_action.sizes.nc``."""
        from loopty.handles import scope

        return scope(self).sizes

    # }}}

    @property
    def definition(self) -> str:
        """``spmv.scan@69``: the module, the qualified name and the line.

        It is the part of every fact id that names this object, as
        :func:`lanky.ledger.fact_id` writes it.
        """
        name = f"{self.module}.{self.qualname}" if self.module else self.qualname
        return f"{name}@{self.line}"

    @property
    def _raw_annotations(self) -> dict[str, Any]:
        """The raw evaluated annotations before ``DType`` / ``Const`` resolution."""
        if self._raw_annotations_cache is not None:
            return dict(self._raw_annotations_cache)
        from loopty.math import as_traced
        from loopty.table import annotation_tables

        eval_fn = _annotation_view(self.fn, self._annotation_locals)
        suppress = (
            _suppress_scratch_deprecation()
            if getattr(self, "_scratch_warned", False)
            else contextlib.nullcontext()
        )
        with suppress, annotation_tables() as tables:
            # The finite proof-by-enumeration path instantiates literal conjuncts.
            evaluated = (
                evaluate_annotations(eval_fn) if self.uses else _annotations(eval_fn)
            )
        self._annotation_tables = tables
        for name, annotation in evaluated.items():
            if name == "return" or not isinstance(annotation, prim.Subscript):
                continue
            constructor = annotation.aggregate
            if (
                isinstance(constructor, prim.Variable)
                and constructor.name not in evaluated
                and constructor.name not in self.fn.__globals__
                and constructor.name not in self._annotation_locals
            ):
                raise TraceError(
                    f"the annotation of {name} in {self.qualname} uses "
                    f"{constructor.name}, which is undefined in the module. "
                    f"Import {constructor.name} at module level"
                )
        if "return" in evaluated:
            evaluated["return"] = as_traced(evaluated["return"])
        self._raw_annotations_cache = dict(evaluated)
        return dict(evaluated)

    @property
    def annotations(self) -> dict[str, Any]:
        """The annotations, evaluated and specialized for any ``DType`` / ``Const``.

        The return annotation, the postcondition, is in the spelling of the
        body's trace: a call of :mod:`loopty.math` in it is the call the body
        makes (:func:`loopty.math.as_traced`).
        """
        raw = self._raw_annotations
        type_bindings = getattr(self, "_type_bindings", {})
        const_values = self._effective_const_values_for_annotations()
        return substitute_annotations(raw, type_bindings, const_values)

    def _effective_const_values_for_annotations(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        own_consts = getattr(self, "_const_values", {})
        const_params = getattr(self, "const_params", {})
        for cname, (_spec, default) in const_params.items():
            if cname in own_consts:
                out[cname] = own_consts[cname]
            elif default is not inspect.Parameter.empty:
                out[cname] = default
        return out

    @property
    def term(self) -> Term:
        """The traced term, built once and kept. A trace error names its source."""
        if self._term is None:
            try:
                self.trace()
            except AttributeError as exc:
                # An AttributeError escaping a property invokes handle lookup,
                # which needs this very term. Keep the original body error.
                message = f"{self.qualname}: {type(exc).__name__}: {exc}"
                raise TraceError(message) from exc
        assert self._term is not None
        return self._term


class Kernel(_Decorated):
    """A decorated kernel: callable natively, traceable, registered.

    Attributes:
        term: The traced :class:`~loopty.term.Term`, built on first use.
        fn: The original function, which is the reference implementation.
    """

    def __init__(
        self,
        fn: Any,
        *,
        uses: Any = (),
        _origin: Kernel | None = None,
        _type_bindings: dict[DType, Any] | None = None,
        _const_values: dict[str, Any] | None = None,
        _warn: bool = True,
        _annotation_locals: dict[str, Any] | None = None,
    ) -> None:
        if _annotation_locals is None:
            if _origin is not None:
                _annotation_locals = _origin._annotation_locals
            else:
                _annotation_locals = _capture_annotation_locals(fn, sys._getframe(1))
        super().__init__(fn, _annotation_locals=_annotation_locals)
        self._origin: Kernel | None = _origin
        self._type_bindings: dict[DType, Any] = dict(_type_bindings or {})
        self._const_values: dict[str, Any] = dict(_const_values or {})
        self._specializations: dict[tuple[Any, ...], Kernel] = {}
        self._type_params_cache: tuple[DType, ...] | None = None
        self._const_params_cache: dict[str, tuple[ConstSpec, Any]] | None = None
        self._term: Term | None = None
        self._facts: tuple[Fact, ...] | None = None
        self._arg_types: dict[str, Any] | None = None
        self._raw_body_annotations_cache: dict[str, ArrSpec] | None = None
        self._body_parsed_cache: tuple[ast.FunctionDef, int, int] | None = None
        self._exec_fn_cache: Any = None
        self._local_types_cache: dict[str, ArrType] | None = None
        self._scratch_warned: bool = False
        if self._type_bindings or self._const_values:
            base = _origin if _origin is not None else self
            label, suffix = format_specialization(
                self._type_bindings, self._const_values
            )
            self.__name__ = f"{base._base_name}__{suffix}"
            self.qualname = f"{base.qualname}[{label}]"
        #: The theorems the kernel cites (``@kernel(uses=[...])``), offered as
        #: hypotheses where its postcondition is decided, and applied to it
        #: (:mod:`loopty.dataflow`).
        self.uses = _theorems(uses, self.qualname) if _origin is None else _origin.uses
        if _warn:
            if _origin is None and _has_postponed_scratch(fn):
                warnings.warn(
                    SCRATCH_DEPRECATION_MESSAGE,
                    DeprecationWarning,
                    stacklevel=_user_warning_stacklevel(),
                )
                self._scratch_warned = True
            _warn_shadowed(self)

    # {{{ body-level local array declarations

    @property
    def _raw_body_annotations(self) -> dict[str, ArrSpec]:
        """Raw evaluated top-level body ``name: Arr[...]`` declarations."""
        if self._origin is not None:
            return self._origin._raw_body_annotations
        if self._raw_body_annotations_cache is None:
            specs, parsed = _eval_body_arr_specs(
                self.fn, self._annotation_locals, self.qualname
            )
            self._raw_body_annotations_cache = specs
            self._body_parsed_cache = parsed
        return dict(self._raw_body_annotations_cache)

    @property
    def body_annotations(self) -> dict[str, ArrSpec]:
        """Top-level body ``name: Arr[...]`` declarations, specialized."""
        raw = self._raw_body_annotations
        if not raw:
            return {}
        const_values = self._effective_const_values_for_annotations()
        return substitute_annotations(raw, self._type_bindings, const_values)

    @property
    def local_types(self) -> dict[str, ArrType]:
        """Resolved :class:`~loopty.term.ArrType` for each body ``name: Arr[...]``."""
        if self._local_types_cache is None:
            body_ann = self.body_annotations
            if not body_ann:
                self._local_types_cache = {}
            else:
                param_ann = dict(self.annotations)
                param_ann.pop("return", None)
                all_ann = {**param_ann, **body_ann}
                self._local_types_cache = {
                    name: array_type(spec, all_ann, name)
                    for name, spec in body_ann.items()
                }
        return self._local_types_cache

    def _exec_function(self) -> Any:
        """Callable body, injecting top-level ``name: Arr[...]`` bindings if any."""
        if self._origin is not None:
            return self._origin._exec_function()
        if self._exec_fn_cache is None:
            raw = self._raw_body_annotations
            if not raw or self._body_parsed_cache is None:
                self._exec_fn_cache = self.fn
            else:
                self._exec_fn_cache = _compile_body_locals_fn(
                    self.fn, self._body_parsed_cache, frozenset(raw)
                )
        return self._exec_fn_cache

    # }}}

    # {{{ specialization: DType & Const

    @property
    def type_params(self) -> tuple[DType, ...]:
        """The ``DType`` parameters declared on this kernel, in order of appearance."""
        if self._type_params_cache is None:
            if self._origin is not None:
                self._type_params_cache = self._origin.type_params
            else:
                combined = {**self._raw_annotations, **self._raw_body_annotations}
                self._type_params_cache = extract_type_params(combined)
        return self._type_params_cache

    @property
    def const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``{name: (ConstSpec, default)}`` for every ``Const[...]`` parameter."""
        if self._const_params_cache is None:
            if self._origin is not None:
                self._const_params_cache = dict(self._origin.const_params)
            else:
                self._const_params_cache = extract_const_params(
                    self.fn, self._raw_annotations
                )
        return dict(self._const_params_cache)

    @property
    def unbound_type_params(self) -> tuple[DType, ...]:
        """``DType`` parameters not yet bound by :meth:`specialize`."""
        return tuple(dt for dt in self.type_params if dt not in self._type_bindings)

    @property
    def unbound_const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``Const[...]`` parameters not yet bound by :meth:`specialize`."""
        return {
            name: entry
            for name, entry in self.const_params.items()
            if name not in self._const_values
        }

    @property
    def is_generic(self) -> bool:
        """Whether this kernel still has unbound ``DType`` or ``Const`` parameters."""
        return bool(self.unbound_type_params or self.unbound_const_params)

    @property
    def is_specialized(self) -> bool:
        """Whether any ``DType`` or ``Const`` binding has been applied."""
        return bool(self._type_bindings or self._const_values)

    @property
    def _param_dtypes(self) -> dict[str, DType]:
        """Map each parameter whose annotation uses a ``DType`` to that ``DType``."""
        out: dict[str, DType] = {}
        for name, ann in self._raw_annotations.items():
            if name == "return":
                continue
            if isinstance(ann, DType):
                out[name] = ann
            elif isinstance(ann, ArrSpec) and isinstance(ann.dtype, DType):
                out[name] = ann.dtype
        return out

    def _effective_const_values(self) -> dict[str, Any]:
        """Concrete values for all ``Const`` parameters (bound values + defaults)."""
        out: dict[str, Any] = {}
        for name, (_spec, default) in self.const_params.items():
            if name in self._const_values:
                out[name] = self._const_values[name]
            elif default is not inspect.Parameter.empty:
                out[name] = default
            else:
                raise TraceError(
                    f"{self.qualname}: Const parameter {name} has no default; "
                    f"bind it with .specialize({name}=...)"
                )
        return out

    def specialize(
        self, mapping: dict[Any, Any] | None = None, /, **bindings: Any
    ) -> Kernel:
        """Return a cached specialized ``Kernel`` with concrete bindings.

        Accepts ``DType`` names or ``DType`` instances (via a mapping) and
        ``Const`` parameter names as keyword arguments. Specialized kernels are
        cached on the original kernel and are NOT re-registered in
        ``lanky.registry``.
        """
        combined: list[tuple[Any, Any]] = []
        if mapping is not None:
            if not hasattr(mapping, "items"):
                raise TypeError(
                    "specialize() positional argument must be a mapping, "
                    f"got {type(mapping).__name__}"
                )
            combined.extend(mapping.items())
        combined.extend(bindings.items())
        if not combined:
            return self

        origin = self._origin if self._origin is not None else self
        by_name: dict[str, DType] = {dt.name: dt for dt in origin.type_params}
        consts = origin.const_params
        merged_types = dict(self._type_bindings)
        merged_consts = dict(self._const_values)

        for key, value in combined:
            if isinstance(key, DType):
                dt = by_name.get(key.name)
                if dt is None or dt != key:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType parameter {key!r}; "
                        f"specializable parameters are: {known}"
                    )
                merged_types[dt] = dt.check(value)
            elif isinstance(key, str):
                if key in by_name:
                    dt = by_name[key]
                    merged_types[dt] = dt.check(value)
                elif key in consts:
                    spec, _default = consts[key]
                    merged_consts[key] = spec.check(value, key)
                else:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType or Const parameter {key!r}; "
                        f"specializable parameters are: {known}"
                    )
            else:
                raise TypeError(
                    f"specialize() keys must be DType or str, got {key!r}"
                )

        if (
            merged_types == self._type_bindings
            and merged_consts == self._const_values
        ):
            return self

        ordered_types = {
            dt: merged_types[dt] for dt in origin.type_params if dt in merged_types
        }
        ordered_consts = {
            name: merged_consts[name] for name in consts if name in merged_consts
        }
        cache_key = (tuple(ordered_types.items()), tuple(ordered_consts.items()))
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached
        specialized = Kernel(
            origin.fn,
            uses=origin.uses,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values=ordered_consts,
            _warn=False,
        )
        origin._specializations[cache_key] = specialized
        return specialized

    def __getitem__(self, item: Any) -> Kernel:
        """Positional specialization of unbound ``DType``s: ``kern[np.complex128]``."""
        items = item if isinstance(item, tuple) else (item,)
        unbound = self.unbound_type_params
        if not unbound:
            raise TypeError(
                f"{self.qualname} has no unbound DType parameters to specialize"
            )
        if len(items) > len(unbound):
            names = ", ".join(dt.name for dt in unbound)
            raise TypeError(
                f"{self.qualname} takes at most {len(unbound)} DType binding(s) "
                f"({names}), got {len(items)}"
            )
        return self.specialize(
            {dt: val for dt, val in zip(unbound, items, strict=False)}
        )

    # }}}

    # {{{ running

    @property
    def arg_types(self) -> dict[str, Any]:
        """Each parameter's type, read off the annotations without tracing.

        The same types :func:`loopty.trace.trace` gives the term, built here so
        that a native call can check its arguments against them without paying
        for a trace, and without loopty's native path depending on loopy.
        """
        if self._arg_types is None:
            annotations = dict(self.annotations)
            annotations.pop("return", None)
            out: dict[str, Any] = {}
            for name, annotation in annotations.items():
                if isinstance(annotation, ArrSpec):
                    out[name] = array_type(annotation, annotations, name)
                else:
                    out[name] = annotation
            self._arg_types = out
        return self._arg_types

    def _bound(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """The non-``Const`` arguments of one call, by parameter name."""
        consts = self.const_params
        if not consts:
            sig = inspect.signature(self.fn)
            names = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            bound = dict(zip(names, args, strict=False))
            bound.update(kwargs)
            return bound
        non_const, _ = self._split_call_args(args, kwargs)
        return non_const

    def _split_call_args(
        self, args: tuple, kwargs: dict
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Bind ``(args, kwargs)`` via signature, splitting runtime vs ``Const``."""
        sig = inspect.signature(self.fn)
        consts = self.const_params
        pos_names = [
            p.name
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        # On a specialized kernel with positional Const params, callers may omit
        # already-bound positional Const params.
        non_const_pos = [name for name in pos_names if name not in consts]
        if (
            self._const_values
            and len(args) <= len(non_const_pos)
            and any(name in consts for name in pos_names[: len(args)])
        ):
            bound: dict[str, Any] = dict(zip(non_const_pos, args, strict=False))
        else:
            bound = dict(zip(pos_names, args, strict=False))
        bound.update(kwargs)

        runtime: dict[str, Any] = {}
        const_bound: dict[str, Any] = {}
        for name, value in bound.items():
            if name in consts:
                spec, _default = consts[name]
                checked = spec.check(value, name)
                if name in self._const_values and self._const_values[name] != checked:
                    raise TypeError(
                        f"{self.qualname}: Const parameter {name} is already "
                        f"specialized to {self._const_values[name]!r}, got {value!r}"
                    )
                const_bound[name] = checked
            else:
                runtime[name] = value
        return runtime, const_bound

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the body on real arrays: the reference implementation.

        The arguments are checked against the kernel's declared types first, by
        :mod:`loopty.contract`: two array parameters may not share storage
        where the body writes either (``dot(x, x)`` may), a
        ragged argument has to agree with the counts array its type names and
        with the offsets the kernel declares beside it, if it declares them,
        and an element of a refined sort such as ``Fin[m]`` has to be one.
        These are the assumptions the typing rules make about a *call*, and the
        native run is a call, so it makes the same promise the compiled run
        does rather than a weaker one.

        Every array argument is then wrapped in the native view of
        :func:`loopty.trace.mask_writes`, which shares the caller's buffer, so
        the writes still land where the caller is looking. The body's ``if``
        statements run as Python runs them, so a branch not taken computes
        nothing, as the compiled kernel computes nothing under a false guard.

        *A bare ``ndarray`` has a ``.dom``.* Sizes come from the arrays, so a
        body asks its arguments for their domains, and an ndarray has none; the
        view is an :class:`~loopty.arr.Arr` over the same buffer, so a caller
        may pass either. A ragged argument still has to be built with
        :meth:`~loopty.arr.Arr.ragged`, because nothing in an ndarray says where
        its rows end.

        The cost is one Python-level ``__getitem__`` per element access on the
        reference run, which is the slow path by construction; the demos are
        unchanged to the tenth of a second.

        *A ragged array is read through the layout the kernel declares.* The
        counts array its type names bounds a row, and a declared offsets
        parameter (:func:`loopty.term.declared_offsets`) says where a row
        starts, read as the body has left them (:meth:`loopty.arr.Arr.through`,
        :func:`loopty.term.declared_layout`). Those are the arrays the lowered
        kernel is handed and indexes through, so a kernel that writes them
        means the same thing natively as compiled, where following the
        array's own offsets gave it a second meaning. On entry the two layouts
        agree, which is what the contract checked above.

        *An array is read as its sort is stored.* The compiled run converts
        every array into the dtype its element sort is stored in on the way in,
        so an array the body only reads is read natively through a copy in
        :func:`loopty.contract.native_storage`'s dtype too. The contract
        accepts ``col = [1.0, 0.0]`` for ``col: Arr[..., Fin[m]]``, because
        being a point of ``Fin[m]`` is a property of the value, and numpy
        refuses a float as an index, so the native run used to raise on the
        very input the contract had just accepted; an integer ``x`` of a
        ``Real`` parameter used to overflow at ``x[i] * x[i]``, where the
        compiled run squares a double. An array the body writes cannot be read
        through a copy, since its writes have to land in the caller's array,
        and is refused unless it is stored as its sort is. See
        :meth:`_storage_copies` for which arrays are copied and why only those.
        The one written array that may be stored otherwise is an ``int32``
        array of ``Fin[m]``, which the compiled run stores in 32 bits too: its
        elements are read as ``int64``, which the compiled run computes
        integer arithmetic in, through the masking view and not through a
        copy (#121). ``p[i] * p[i]`` wrapped round at ``p[i] = 46341``
        natively before, where the compiled run computes it in 64 bits.
        A scalar is passed by value and is converted whatever the body does
        (:func:`loopty.contract.native_scalar`): ``np.int64(2**32)`` for a
        ``Real`` is a double, and Python's ``True`` for a ``Bool`` a numpy
        bool, on which ``~`` is ``not`` as it is compiled.

        *An array over a domain is run over the declared domain.* The contract
        asks an argument for the declared points, which another spelling can
        have, and a spelling is more than its points: ``L.dom`` runs binder by
        binder, and ``L.dom[i].size`` is the binder's bound. Over
        ``Sigma[a: Fin[n], Fin[a]]`` that size is ``i``, and over the declared
        ``Where[i: Fin[n], j: Fin[n], j < i]`` it is ``n``, which is what the
        trace and the compiled run say. Such an argument is copied into an
        array over the declared domain for the call and copied back after it
        (:meth:`_over_declared_domains`).

        *Inside a program whose term is being built, nothing runs.* The call is
        recorded, with what it was given, and the program's term is composed
        from the calls afterwards; see :mod:`loopty.compose`.

        *Inside a kernel whose body is being traced, the call is inlined*: the
        body runs in place, against views of what it was given, and a rule's
        call is the value it returns, in the caller's names; see
        :mod:`loopty.calls`.

        *A rule fills a result array when it is given one.* Called natively
        it returns its value; given its term's result array by name too
        (:attr:`loopty.term.Term.result`), as a run that compares the compiled
        rule with it gives it, it also writes the value into its one cell.
        """
        recorder = current_recorder()
        if recorder is not None:
            return recorder.call(self, args, kwargs, sys._getframe(1))
        tracer = current_tracer()
        if tracer is not None:
            from loopty.calls import inline

            target = self
            call_args, call_kwargs = args, kwargs
            if self.is_generic:
                active_types, active_consts = active_specialization()
                spec_types: dict[DType, Any] = {}
                spec_consts: dict[str, Any] = {}
                if self.const_params:
                    runtime, passed_consts = self._split_call_args(args, kwargs)
                    spec_consts.update(passed_consts)
                    for cname in self.unbound_const_params:
                        if cname not in spec_consts and cname in active_consts:
                            spec_consts[cname] = active_consts[cname]
                    call_args = ()
                    call_kwargs = runtime
                for dt in self.unbound_type_params:
                    if dt in active_types:
                        spec_types[dt] = active_types[dt]
                    else:
                        matched = next(
                            (v for k, v in active_types.items() if k.name == dt.name),
                            None,
                        )
                        if matched is not None:
                            spec_types[dt] = matched
                if spec_types or spec_consts:
                    target = self.specialize(spec_types, **spec_consts)
            elif self.const_params:
                runtime, _passed = self._split_call_args(args, kwargs)
                call_args = ()
                call_kwargs = runtime
            return inline(target, tracer, call_args, call_kwargs, sys._getframe(1))
        if self.is_generic:
            active_types, active_consts = active_specialization()
            runtime, passed_consts = self._split_call_args(args, kwargs)
            const_bindings: dict[str, Any] = {}
            for cname, (_spec, default) in self.unbound_const_params.items():
                if cname in passed_consts:
                    const_bindings[cname] = passed_consts[cname]
                elif cname in active_consts:
                    const_bindings[cname] = active_consts[cname]
                elif default is not inspect.Parameter.empty:
                    const_bindings[cname] = default
                else:
                    raise TypeError(
                        f"{self.qualname} requires Const argument {cname}"
                    )
            type_bindings = infer_type_bindings(
                self.unbound_type_params,
                self._param_dtypes,
                runtime,
                active_types=active_types,
            )
            specialized = self.specialize(type_bindings, **const_bindings)
            return specialized(**runtime)
        filled = None
        if self.returns is not None:
            name = result_name(self.arg_types)
            if name in kwargs:
                kwargs = dict(kwargs)
                filled = kwargs.pop(name)
        value = self._native(args, kwargs)
        if self.returns is not None:
            value = native_scalar(self.returns, value)
        if filled is not None:
            buffer = filled.numpy() if isinstance(filled, Arr) else filled
            buffer.reshape(-1)[0] = value
        return value

    @property
    def returns(self) -> Any:
        """The sort a rule returns (``-> Real``), or ``None`` for a kernel.

        A rule returns its value and writes none of its parameters, so a call
        of it inside another kernel is a value (:mod:`loopty.calls`).
        """
        if not hasattr(self, "_returns"):
            self._returns = returned_sort(self.annotations.get("return"))
        return self._returns

    @property
    def _param_scratch(self) -> tuple[str, ...]:
        """Legacy parameters written ``Scratch[...]``."""
        return tuple(
            name
            for name, annotation in self.annotations.items()
            if isinstance(annotation, ArrSpec) and annotation.scratch
        )

    @property
    def scratch(self) -> tuple[str, ...]:
        """The kernel's local/scratch arrays (body ``x: Arr[...]`` and ``Scratch``)."""
        return (*self._param_scratch, *self.body_annotations)

    def _with_scratch(self, args: tuple, kwargs: dict) -> dict:
        """``kwargs`` with an array made for each scratch parameter not given.

        Over its declared domain, at the sizes the other arguments give, and
        zero, as ``Arr.zeros`` makes it: the body stores each cell before it
        reads it, which the kernel's definedness fact says.
        """
        scratch = self._param_scratch
        if not scratch:
            return kwargs
        bound = self._bound(args, kwargs)
        missing = [name for name in scratch if name not in bound]
        if not missing:
            return kwargs
        from loopty.contract import resolve_sizes

        param_types = {k: v for k, v in self.arg_types.items() if k not in missing}
        sizes = resolve_sizes(param_types, bound)
        explicit_offsets = explicit_ragged_offsets(self.annotations)
        out = dict(kwargs)
        for name in missing:
            typ = self.arg_types[name]
            out[name] = _allocate_scratch_array(
                name, typ, sizes, bound, param_types, explicit_offsets, self.qualname
            )
        return out

    def _native(self, args: tuple, kwargs: dict) -> Any:
        """The native run of the body: the contract, the copies, the call."""
        kwargs = self._with_scratch(args, kwargs)
        if self.const_params:
            bound, passed_consts = self._split_call_args(args, kwargs)
            const_vals = {**self._effective_const_values(), **passed_consts}
        else:
            bound = self._bound(args, kwargs)
            const_vals = {}
        explicit_offsets = explicit_ragged_offsets(self.annotations)
        layout = declared_layout(tuple(self.arg_types.items()), explicit_offsets)
        check_arguments(
            self.arg_types,
            bound,
            {name: offsets for name, (_, offsets) in layout.items() if offsets},
            writes=self._written_parameters,
        )
        stored, widened = self._storage_copies(bound)
        declared = self._over_declared_domains(bound, stored)
        written = self._written_parameters() if declared else set()
        copies = {**stored, **declared, **self._scalar_copies(bound)}
        if self.const_params:
            sig = inspect.signature(self.fn)
            prepared: dict[str, Any] = {}
            for pname in sig.parameters:
                if pname in const_vals:
                    prepared[pname] = const_vals[pname]
                elif pname in bound:
                    prepared[pname] = self._prepare(copies.get(pname, bound[pname]))
            for name, (counts, offsets) in layout.items():
                value = prepared.get(name)
                if not (isinstance(value, Arr) and value.is_ragged):
                    continue
                prepared[name] = value.through(
                    prepared.get(counts) if counts else None,
                    prepared.get(offsets) if offsets else None,
                    name,
                )
            for name, dtype in widened.items():
                if name in prepared:
                    read_elements_as(prepared[name], dtype)
            positional = []
            keywords = {}
            for pname, sparam in sig.parameters.items():
                if pname not in prepared:
                    continue
                if sparam.kind is inspect.Parameter.KEYWORD_ONLY:
                    keywords[pname] = prepared[pname]
                else:
                    positional.append(prepared[pname])
        else:
            code = self.fn.__code__
            names = code.co_varnames[: code.co_argcount]
            positional = [
                self._prepare(copies.get(names[k], arg) if k < len(names) else arg)
                for k, arg in enumerate(args)
            ]
            keywords = {
                name: self._prepare(copies.get(name, value))
                for name, value in kwargs.items()
            }
            prepared = {**dict(zip(names, positional, strict=False)), **keywords}
            for name, (counts, offsets) in layout.items():
                value = prepared.get(name)
                if not (isinstance(value, Arr) and value.is_ragged):
                    continue
                view = value.through(
                    prepared.get(counts) if counts else None,
                    prepared.get(offsets) if offsets else None,
                    name,
                )
                if name in keywords:
                    keywords[name] = view
                else:
                    positional[names.index(name)] = view
            for name, dtype in widened.items():
                if name in keywords:
                    read_elements_as(keywords[name], dtype)
                elif name in names[: len(positional)]:
                    read_elements_as(positional[names.index(name)], dtype)
        body_locals: dict[str, Any] = {}
        local_types = self.local_types
        if local_types:
            from loopty.contract import resolve_sizes

            sizes = resolve_sizes(self.arg_types, bound)
            all_ann = {**self.annotations, **self.body_annotations}
            all_offsets = explicit_ragged_offsets(all_ann)
            local_layout = declared_layout(
                (*self.arg_types.items(), *local_types.items()), all_offsets
            )
            for lname, ltyp in local_types.items():
                arr = _allocate_scratch_array(
                    lname,
                    ltyp,
                    sizes,
                    bound,
                    self.arg_types,
                    all_offsets,
                    self.qualname,
                )
                view = self._prepare(arr)
                if isinstance(view, Arr) and view.is_ragged and lname in local_layout:
                    counts_name, offsets_name = local_layout[lname]
                    view = view.through(
                        prepared.get(counts_name) if counts_name else None,
                        prepared.get(offsets_name) if offsets_name else None,
                        lname,
                    )
                body_locals[lname] = view
        exec_fn = self._exec_function()
        try:
            with (
                push_specialization(self._type_bindings, const_vals),
                _push_body_locals(body_locals),
            ):
                return exec_fn(*positional, **keywords)
        finally:
            for name, copy in declared.items():
                # A storage copy is of an array the body only reads.
                if (
                    name not in stored and (written is None or name in written)
                    and copy.numpy() is not bound[name].numpy()
                ):
                    bound[name].load(copy.storage, copy.numpy(), copy.domain)

    def _written_parameters(self) -> set[str] | None:
        """The parameters the body writes, from its term, or ``None``.

        Asked by the contract only when two arguments share storage, which
        is legal where the body writes neither, ``dot(x, x)``; a body that
        cannot be traced answers ``None``, and the call is refused as before.
        """
        try:
            term = self.term
        except Exception:  # noqa: BLE001 - an untraceable body shares nothing
            return None
        written = {stmt.assignee.array for stmt in term.stmts}
        written.discard(term.result)
        return written

    def _over_declared_domains(
        self, bound: dict[str, Any], stored: dict[str, Any]
    ) -> dict[str, Arr]:
        """Run the declared binders on arrays constructed over equivalent points.

        The boundary checked the points. When their physical layouts agree, a
        view shares the argument's buffer, including any storage conversion in
        ``stored``. A different layout needs a copy and writeback.
        """
        from loopty.contract import resolve_sizes

        out: dict[str, Arr] = {}
        sizes: dict[str, int] | None = None
        for name, typ in self.arg_types.items():
            if not isinstance(typ, ArrType) or typ.domain is None:
                continue
            value = stored.get(name, bound.get(name))
            if not (isinstance(value, Arr) and value.domain is not None):
                continue
            if sizes is None:
                sizes = resolve_sizes(self.arg_types, bound)
            needed = {size: sizes[size] for size in typ.domain.size_names()}
            given = value.domain
            storage = typ.layout or value.storage or "box"
            if (
                given.domain == typ.domain
                and given.sizes == needed
                and value.storage == storage
            ):
                continue
            fixed = typ.domain.fixed(needed)
            # Run the declared binders even when the physical buffer is shared.
            out[name] = Arr._over(fixed, storage, value.stored(storage, fixed))
        return out

    def _storage_copies(
        self, bound: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, np.dtype]]:
        """Copies of the arrays the body only reads, in the dtype of their sort.

        Returned with the dtype each written array that is not copied has its
        elements read in, which is ``int64`` for an ``int32`` array of
        ``Fin[m]`` (see below).

        An array is a candidate when its dtype does not hold its declared
        element sort as the compiled run holds it
        (:func:`loopty.contract.read_storage`): an integer or ``float32`` array
        of ``Real``, a float or ``int32`` one of ``Fin``, ``Nat`` or ``Int``, an
        ``int8`` one of ``Bool``. :func:`loopty.contract.check_arguments` has
        already required every entry of those to be a value of the sort (a
        finite whole number inside :func:`loopty.contract.integral_range`, no
        imaginary part, ``0`` or ``1``), so the copy changes no value, except by
        rounding to a narrower sort (a ``float64`` array of ``np.float32``),
        which the compiled run's conversion rounds the same way. An integral
        sort is copied as ``int64``, which the lowering stores ``Nat`` and
        ``Int`` in too, and in which both runs compute integer arithmetic; it
        stores ``Fin[m]`` in ``int32``, and the contract keeps a ``Fin[m]``
        value inside that range, so both hold it.

        An array the body *writes* is not copied. A copy is a new buffer, and
        the native run's promise is that writes land in the caller's array; an
        array that is only read can be copied without anybody being able to
        tell. So a written candidate is refused
        (:func:`loopty.contract.written_storage`), naming the dtype to pass.
        Which arrays are written is a fact about the term, so it is asked of
        the term, and only when there is a candidate at all: a call whose
        arrays are all stored as their sorts are never traces. A body that
        cannot be traced still runs natively, with its arguments as given.

        A written candidate that holds its sort as the compiled run does is
        accepted: an ``int32`` array of ``Fin[m]``, whose values ``m`` bounds,
        which the compiled run stores in 32 bits as well. The compiled run
        computes integer arithmetic on its elements in 64 bits, as on every
        integer's (:mod:`loopty.promotion`), so the native run reads each of
        them as an ``int64``, through the masking view
        (:func:`loopty.trace.read_elements_as`), and writes into the array as
        it is (#121).
        """
        candidates: dict[str, tuple[Any, np.dtype]] = {}
        for name, typ in self.arg_types.items():
            if not isinstance(typ, ArrType):
                continue
            value = bound.get(name)
            buffer = value.numpy() if isinstance(value, Arr) else value
            if not isinstance(buffer, np.ndarray):
                continue
            want = read_storage(typ.dtype, buffer.dtype)
            if want is not None:
                candidates[name] = (value, want)
        if not candidates:
            return {}, {}
        try:
            written = {stmt.assignee.array for stmt in self.term.stmts}
        except Exception:  # noqa: BLE001 - reported by facts(), not by a native run
            return {}, {}
        written_storage(self.arg_types, bound, written & candidates.keys())
        copies = {
            name: native_copy(value, want)
            for name, (value, want) in candidates.items()
            if name not in written
        }
        widened = {
            name: want
            for name, (_value, want) in candidates.items()
            if name in written
        }
        return copies, widened

    def _scalar_copies(self, bound: dict[str, Any]) -> dict[str, Any]:
        """The scalar arguments in the dtype of their sort, where they are not.

        :func:`loopty.contract.native_scalar` says which and why. A scalar is
        passed by value, so unlike an array it is converted whether or not
        the body assigns to its name, and without a trace.
        """
        out: dict[str, Any] = {}
        for name, sort in self.arg_types.items():
            if isinstance(sort, ArrType) or name not in bound:
                continue
            value = native_scalar(sort, bound[name])
            if value is not bound[name]:
                out[name] = value
        return out

    def _prepare(self, value: Any) -> Any:
        """One argument, as the body needs to see it: the native view of it."""
        if isinstance(value, np.ndarray) and not isinstance(value, Arr):
            value = Arr(value)
        return mask_writes(value)

    # }}}

    # {{{ the term

    def trace(self) -> Term:
        """Trace the body against a generic point and return its term.

        A signature with a sort that is a free name (``a: float`` under
        postponed annotations gives ``Var("float")``) is refused first, with
        a :class:`~loopty.trace.TraceError` naming the sort to write instead;
        see :func:`loopty.term.free_name_sorts`. The native run does not need
        a sort and is not refused.
        """
        params = (*self.arg_types.items(), *self.local_types.items())
        found = free_name_sorts(params)
        if found:
            raise TraceError(free_name_sorts_message(self.qualname, params, found))
        effective_consts = self._effective_const_values()
        effective_types = {
            dt: self._type_bindings.get(dt, dt.default) for dt in self.type_params
        }
        # A body that calls this kernel is refused, not traced without end
        # (loopty.calls).
        self._tracing = True
        try:
            with push_specialization(effective_types, effective_consts):
                self._term = trace(
                    self, self.annotations, const_values=effective_consts
                )
        finally:
            self._tracing = False
        self._facts = None
        return self._term

    # }}}

    def facts(self) -> tuple[Fact, ...]:
        """The obligations this kernel owes, from the typing rules.

        The last one is the ``trace-faithful`` fact: the traced term,
        interpreted, against the native run of the body, on the module's
        example inputs and on inputs drawn from the declared types. Every other
        fact is about the term, and this one is about whether the term is the
        body; see :mod:`loopty.faithful`. The postcondition is tested on the
        same native runs: it is evaluated at what each of them left in the
        arguments, and is ``tested`` when it held after every one
        (:func:`loopty.faithful.postcondition_fact`), which is what a program
        that calls the kernel counts it as. So is a ``layout`` fact no isl
        question decides, which a run that moves a row off its buffer or onto
        another refutes (:func:`loopty.faithful.layout_fact`), and a write
        through a cell read from an array, whose distinct writes isl cannot
        decide: refuted by two instances that write one cell on an input, or
        ``tested`` (:func:`loopty.faithful.collision_fact`).

        A body that cannot be traced is itself reported as a fact rather than as
        a crash, so that ``lanky check`` on a file with one broken kernel still
        prints the ledger of the others.

        The error is also the fact's ``reason``, which lanky prints under the
        fact's ``REFUTED`` line (``lanky.cli.refutation_lines``, which ``loopty
        run`` prints too): the error of a :class:`~loopty.trace.TraceError`
        names the fix, and it belongs on the screen rather than only in the
        JSON ledger. There is no ``counterexample``, because the claim is not
        refuted at any assignment in particular, and lanky needs none to print
        the reason.
        """
        if self._facts is not None:
            return self._facts
        try:
            term = self.term
        except Exception as exc:  # noqa: BLE001 - reported as a fact, not raised
            error = f"{type(exc).__name__}: {exc}"
            self._facts = (
                Fact(
                    id=fact_id(
                        "trace", self.qualname, module=self.module, line=self.line
                    ),
                    kind="trace",
                    statement=f"{self.qualname} can be traced",
                    term=None,
                    status=Status.REFUTED,
                    decided_by="trace",
                    provenance={"error": error, "reason": error},
                    where=self.where,
                    owner=self.qualname,
                ),
            )
            return self._facts
        from loopty.faithful import (
            LayoutRuns,
            collision_fact,
            faithfulness_fact,
            layout_fact,
            postcondition_fact,
        )

        key = {"module": self.module, "line": self.line}
        stated = rules.facts_for(term, owner=self.qualname, where=self.where, **key)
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
        self._facts = (*self._applied(term, self._decided(term, tested)), faithful)
        return self._facts

    def _applied(self, term: Term, facts: list[Fact]) -> list[Fact]:
        """``facts`` with what each cited theorem gives, after the postcondition.

        A theorem the kernel cites whose hypotheses are conjuncts of the
        postcondition gives its conclusion at the kernel's arrays, a fact of
        kind ``by-theorem`` resting on the theorem and the postcondition
        (:func:`loopty.dataflow.application_facts`). A refuted postcondition
        gives nothing.

        A theorem about a series whose terms the kernel adds gives a row of
        the same kind after the others, the terms it adds read as the
        theorem's, with the identities the kernel cites to read them so
        (:mod:`loopty.summands`).

        A theorem that gives nothing, one no fact of the kernel rests on, has
        a row too, ``assumed``, that says why
        (:func:`loopty.dataflow.unapplied_facts`): before, it was not in the
        ledger at all, and a recurrence off by one looked the same as a
        theorem never cited (#234). So does one whose matching raised, with
        the exception.
        """
        from lanky.ledger import Status

        from loopty.dataflow import application_facts, unapplied_facts
        from loopty.summands import series_facts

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
        """``facts`` with the postcondition decided from the term, where it can be.

        Under what the kernel's statements store (:mod:`loopty.dataflow`):
        where every cell of an array it writes is stored once at most and
        read after its store, each statement is an equation about what the
        kernel leaves, and isl decides the postcondition under them, with
        the theorems the kernel cites. The decided fact keeps what the native
        runs found in its provenance (``native``), and is preceded by the
        ``single-assignment`` facts it rests on. A postcondition a native run
        refuted stays refuted, and one the equations do not decide stays as
        the runs left it, with the reason (``undecided``).
        """
        from lanky.ledger import Status

        from loopty.dataflow import (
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
            # reals from what the statements store (loopty.reals)
            from loopty.faithful import KIND as FAITHFUL
            from loopty.reals import proved_over_the_reals

            found = None
            if stored is not None:
                from loopty.roundoff import bounded_postcondition

                bounded = bounded_postcondition(
                    term, facts[at], stored,
                    fact_id("binary64-postcondition", self.qualname, **key),
                )
                # Retain the separate reading of the original Python body.
                # The extra fact is a statement about the traced operations.
                if bounded is not None:
                    facts = [*facts[: at + 1], bounded, *facts[at + 1 :]]
                faithful = fact_id(FAITHFUL, self.qualname, **key)
                # concluded by a theorem the kernel cites, under conditions on
                # its tables (loopty.reals.cited_over_the_reals)
                cited = None
                if self.uses:
                    from loopty.reals import cited_over_the_reals

                    def identifier(detail: str) -> str:
                        return fact_id(detail, self.qualname, **key)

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
        decided = Fact(
            id=post.id,
            kind=post.kind,
            # what isl decided is the claim as written, exactly, which says
            # more than the runs' comparison at its class (loopty.reals)
            statement=render(term.post),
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

    def __repr__(self) -> str:
        return f"<kernel {self.__name__} at {self.where}>"


class Program(_Decorated):
    """A sequence of kernel calls: run natively, traced, lowered as one kernel.

    ``python file.py`` runs the body, which calls kernels, which run natively,
    so a program works end to end without loopy.

    Its :attr:`term` is the kernels it calls, in call order, composed into one
    term in the program's names (:mod:`loopty.compose`): an array one call
    writes and the next reads is one array of that term, an array the body
    makes with :meth:`~loopty.arr.Arr.zeros_like` is a temporary, and the
    dependences between the calls are in the footprints, as between two
    statements of one kernel. That term lowers into one loopy kernel whose
    statements run in call order, so a program can be run compiled
    (``LoopyExecutor().run(solve, ...)``), scheduled (``Schedule(solve)``)
    and compared with its native run, which is what ``loopty run`` does with
    every program in a file. Fusing two calls' loops is a cast over this
    term (:meth:`~loopty.schedule.Schedule.fuse`), and computing an array
    the program makes where it is read, instead of storing it, is a step of
    a schedule too (:meth:`~loopty.schedule.Schedule.substitute`).

    The postcondition of every kernel it calls is restated as a fact *in the
    scope of the program*: after the call, the callee's claim holds of what
    the call passed it. The restatement is ``decided`` by the call, and rests
    on the callee's own fact (lanky's ``rests_on``), so the ledger counts that
    fact in what the restatement is worth: ``tested`` when the callee's
    postcondition was tested against its native runs. The id names the
    callee's definition, so a callee imported from another module under
    another name is named by its own fact there, and never by a kernel of the
    same name in the program's file.

    The postconditions are hypotheses as well. A call whose contract checks
    the cells of an array an earlier call wrote (a ``Fin[m]`` element sort,
    the offsets a ragged family is read through) has that check as a
    requirement of the program, decided by isl under the postconditions that
    held at the call and the theorems the program cites
    (``@program(uses=[scan_monotone])``), or checked by the compiled program
    between the two calls where it is not, or where what decided it is not at
    least ``tested`` (:mod:`loopty.compose`). Each is a ``requirement`` fact,
    resting on the facts it used. A callee's in-bounds
    fact its own term leaves ``assumed``, a flat ``val[off[r] + j]``, is
    decided under the same hypotheses where they decide it
    (:func:`loopty.typing.scoped_in_bounds_facts`).

    The program's own return annotation is its postcondition, a claim about
    what it leaves in its parameters, written in their names and the sizes
    its kernels name::

        @program(uses=[two_passes])
        def dense(A, B, g, out) -> all(
            out[q, k, j]
            == sum(A[q, k, b] * B[q, j, a] * g[q, b, a] for b in Fin[n] for a in Fin[n])
            for q in Fin[nq] for k in Fin[n] for j in Fin[n]
        ):

    It is tested on the program's native runs, at the class of the outputs it
    reads, and decided by isl from what each call stores where that decides
    it; otherwise Lean is asked, with Mathlib for reals, to prove it from the
    same and from the theorems the program cites (:meth:`_postcondition`,
    :mod:`loopty.unfolding`).

    The last fact is the program's ``trace-faithful`` fact, as a kernel's is:
    its term, interpreted, against its body run natively, on the module's
    example inputs for it and on inputs drawn from the term's parameters
    (:mod:`loopty.faithful`). The term is built from what the body does with
    placeholders, and a body can look at what it was given in ways no
    placeholder sees (``isinstance(x, Arr)``, say), so this is the fact that
    catches a term that is not what the body computes.

    ``uses`` are the theorems the program cites, lanky's
    :class:`~lanky.theory.Theorem` objects (an axiom is one): a theorem is
    offered as a hypothesis by its statement, so an id or a fact, which name
    a claim without stating it, is refused.
    """

    def __init__(
        self,
        fn: Any,
        *,
        uses: Any = (),
        _origin: Program | None = None,
        _type_bindings: dict[DType, Any] | None = None,
        _const_values: dict[str, Any] | None = None,
        _warn: bool = True,
        _annotation_locals: dict[str, Any] | None = None,
    ) -> None:
        if _annotation_locals is None:
            if _origin is not None:
                _annotation_locals = _origin._annotation_locals
            else:
                _annotation_locals = _capture_annotation_locals(fn, sys._getframe(1))
        super().__init__(fn, _annotation_locals=_annotation_locals)
        self._origin: Program | None = _origin
        self._type_bindings: dict[DType, Any] = dict(_type_bindings or {})
        self._const_values: dict[str, Any] = dict(_const_values or {})
        self._specializations: dict[tuple[Any, ...], Program] = {}
        self._type_params_cache: tuple[DType, ...] | None = None
        self._const_params_cache: dict[str, tuple[ConstSpec, Any]] | None = None
        self._param_dtypes_cache: dict[str, DType] | None = None
        self._term: Term | None = None
        self._facts: tuple[Fact, ...] | None = None
        if self._type_bindings or self._const_values:
            base = _origin if _origin is not None else self
            label, suffix = format_specialization(
                self._type_bindings, self._const_values
            )
            self.__name__ = f"{base._base_name}__{suffix}"
            self.qualname = f"{base.qualname}[{label}]"
        self.uses = _theorems(uses, self.qualname) if _origin is None else _origin.uses
        if _warn:
            _warn_shadowed(self)

    @property
    def type_params(self) -> tuple[DType, ...]:
        """The ``DType`` parameters of this program and its polymorphic callees."""
        if self._type_params_cache is None:
            if self._origin is not None:
                self._type_params_cache = self._origin.type_params
            else:
                found: list[DType] = []
                by_name: dict[str, DType] = {}

                def add(dt: DType) -> None:
                    existing = by_name.get(dt.name)
                    if existing is None:
                        by_name[dt.name] = dt
                        found.append(dt)

                try:
                    raw = self._raw_annotations
                except Exception:  # noqa: BLE001
                    raw = {}
                for dt in extract_type_params(raw):
                    add(dt)
                for callee in self.callees():
                    for dt in callee.unbound_type_params:
                        add(dt)
                self._type_params_cache = tuple(found)
        return self._type_params_cache

    @property
    def _own_const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``Const[...]`` parameters declared directly on this program's signature."""
        try:
            raw = self._raw_annotations
        except Exception:  # noqa: BLE001
            raw = {}
        return extract_const_params(self.fn, raw)

    @property
    def const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``{name: (ConstSpec, default)}`` for this program's ``Const`` parameters."""
        if self._const_params_cache is None:
            if self._origin is not None:
                self._const_params_cache = dict(self._origin.const_params)
            else:
                out = self._own_const_params
                sig_names = set(inspect.signature(self.fn).parameters)
                for callee in self.callees():
                    for cname, entry in callee.unbound_const_params.items():
                        if cname not in out and cname not in sig_names:
                            out[cname] = entry
                self._const_params_cache = out
        return dict(self._const_params_cache)

    @property
    def unbound_type_params(self) -> tuple[DType, ...]:
        return tuple(dt for dt in self.type_params if dt not in self._type_bindings)

    @property
    def unbound_const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        return {
            name: entry
            for name, entry in self.const_params.items()
            if name not in self._const_values
        }

    @property
    def is_generic(self) -> bool:
        return bool(self.unbound_type_params or self.unbound_const_params)

    @property
    def is_specialized(self) -> bool:
        return bool(self._type_bindings or self._const_values)

    @property
    def _param_dtypes(self) -> dict[str, DType]:
        """Infer which program parameters carry which ``DType``."""
        if self._param_dtypes_cache is not None:
            return dict(self._param_dtypes_cache)
        out: dict[str, DType] = {}
        try:
            raw = self._raw_annotations
        except Exception:  # noqa: BLE001
            raw = {}
        for pname, ann in raw.items():
            if pname == "return":
                continue
            if isinstance(ann, DType):
                out[pname] = ann
            elif isinstance(ann, ArrSpec) and isinstance(ann.dtype, DType):
                out[pname] = ann.dtype
        if self.type_params:
            from loopty.compose import record_program_param_dtypes

            inferred = record_program_param_dtypes(self)
            for pname, dt in inferred.items():
                out.setdefault(pname, dt)
        self._param_dtypes_cache = out
        return dict(out)

    def _effective_const_values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, (_spec, default) in self.const_params.items():
            if name in self._const_values:
                out[name] = self._const_values[name]
            elif default is not inspect.Parameter.empty:
                out[name] = default
            elif name in self._own_const_params:
                raise TraceError(
                    f"{self.qualname}: Const parameter {name} has no default; "
                    f"bind it with .specialize({name}=...)"
                )
        return out

    def specialize(
        self, mapping: dict[Any, Any] | None = None, /, **bindings: Any
    ) -> Program:
        """Return a cached specialized ``Program`` with concrete bindings."""
        combined: list[tuple[Any, Any]] = []
        if mapping is not None:
            if not hasattr(mapping, "items"):
                raise TypeError(
                    "specialize() positional argument must be a mapping, "
                    f"got {type(mapping).__name__}"
                )
            combined.extend(mapping.items())
        combined.extend(bindings.items())
        if not combined:
            return self

        origin = self._origin if self._origin is not None else self
        by_name: dict[str, DType] = {dt.name: dt for dt in origin.type_params}
        consts = origin.const_params
        merged_types = dict(self._type_bindings)
        merged_consts = dict(self._const_values)

        for key, value in combined:
            if isinstance(key, DType):
                dt = by_name.get(key.name)
                if dt is None or dt != key:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType parameter {key!r}; "
                        f"specializable parameters are: {known}"
                    )
                merged_types[dt] = dt.check(value)
            elif isinstance(key, str):
                if key in by_name:
                    dt = by_name[key]
                    merged_types[dt] = dt.check(value)
                elif key in consts:
                    spec, _default = consts[key]
                    merged_consts[key] = spec.check(value, key)
                else:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType or Const parameter {key!r}; "
                        f"specializable parameters are: {known}"
                    )
            else:
                raise TypeError(
                    f"specialize() keys must be DType or str, got {key!r}"
                )

        if (
            merged_types == self._type_bindings
            and merged_consts == self._const_values
        ):
            return self

        ordered_types = {
            dt: merged_types[dt] for dt in origin.type_params if dt in merged_types
        }
        ordered_consts = {
            name: merged_consts[name] for name in consts if name in merged_consts
        }
        cache_key = (tuple(ordered_types.items()), tuple(ordered_consts.items()))
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached
        specialized = Program(
            origin.fn,
            uses=origin.uses,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values=ordered_consts,
            _warn=False,
        )
        origin._specializations[cache_key] = specialized
        return specialized

    def __getitem__(self, item: Any) -> Program:
        """Positional specialization of unbound ``DType``s: ``prog[np.complex128]``."""
        items = item if isinstance(item, tuple) else (item,)
        unbound = self.unbound_type_params
        if not unbound:
            raise TypeError(
                f"{self.qualname} has no unbound DType parameters to specialize"
            )
        if len(items) > len(unbound):
            names = ", ".join(dt.name for dt in unbound)
            raise TypeError(
                f"{self.qualname} takes at most {len(unbound)} DType binding(s) "
                f"({names}), got {len(items)}"
            )
        return self.specialize(
            {dt: val for dt, val in zip(unbound, items, strict=False)}
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the body natively; its kernel calls run natively too.

        Inside another program whose term is being built, the body runs
        against that program's placeholders, so its calls are recorded there,
        in place. Inside a kernel's body being traced it is refused: a kernel
        calls kernels, whose calls are inlined (:mod:`loopty.calls`), and a
        program is a sequence of kernels with arrays of its own, which a
        kernel's loops have no place for.
        """
        tracer = current_tracer()
        recorder = current_recorder()
        if recorder is not None:
            return recorder.nested(self, args, kwargs)
        if tracer is not None:
            raise TraceError(
                f"the kernel {tracer.name} calls the program {self.__name__} at "
                f"{_where_of(sys._getframe(1))}. A kernel calls kernels, each "
                "inlined where it is called; call the kernels of "
                f"{self.__name__} instead, or call {self.__name__} from a program"
            )
        own_consts = self._own_const_params
        effective_consts = dict(self._const_values)
        call_args = args
        call_kwargs = dict(kwargs)
        if own_consts:
            sig = inspect.signature(self.fn)
            pos_names = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            for cname, (spec, default) in own_consts.items():
                if cname in call_kwargs:
                    val = spec.check(call_kwargs[cname], cname)
                    if cname in self._const_values and self._const_values[cname] != val:
                        raise TypeError(
                            f"{self.qualname}: Const parameter {cname} is already "
                            f"specialized to {self._const_values[cname]!r}, got {val!r}"
                        )
                    call_kwargs[cname] = val
                    effective_consts[cname] = val
                elif cname in self._const_values:
                    # Only inject if not passed positionally
                    if cname not in pos_names[: len(call_args)]:
                        call_kwargs[cname] = self._const_values[cname]
                elif default is not inspect.Parameter.empty:
                    effective_consts.setdefault(cname, default)
        effective_types = dict(self._type_bindings)
        if self.unbound_type_params:
            sig = inspect.signature(self.fn)
            pos_names = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            bound_for_infer = dict(zip(pos_names, call_args, strict=False))
            bound_for_infer.update(call_kwargs)
            active_types, _ = active_specialization()
            inferred = infer_type_bindings(
                self.unbound_type_params,
                self._param_dtypes,
                bound_for_infer,
                active_types=active_types,
            )
            effective_types.update(inferred)
        with push_specialization(effective_types, effective_consts):
            return self.fn(*call_args, **call_kwargs)

    def trace(self) -> Term:
        """Run the body against placeholders and compose the calls it makes.

        See :func:`loopty.compose.trace_program`. A body the composition
        refuses raises :class:`~loopty.trace.TraceError` naming the fix; the
        native run does not need a term and is not refused.
        """
        effective_consts = self._effective_const_values()
        with push_specialization(self._type_bindings, effective_consts):
            self._term = trace_program(self)
        self._facts = None
        return self._term

    def callees(self) -> tuple[Kernel, ...]:
        """The kernels this program's body names, and those of the programs it names.

        Read off the code object's global references (and closure cells if
        nested), which is enough for the straight-line composition a program is,
        and needs no AST pass. A program the body calls has its calls recorded
        in place in this program's term (:mod:`loopty.compose`), so its kernels
        are this program's callees too, and their postconditions are restated here.
        """
        out: list[Kernel] = []
        seen = {id(self)}

        def visit(program: Program) -> None:
            globals_ = getattr(program.fn, "__globals__", {})
            candidates: list[Any] = [
                globals_.get(name) for name in program.fn.__code__.co_names
            ]
            for cell in program.fn.__closure__ or ():
                try:
                    candidates.append(cell.cell_contents)
                except ValueError:
                    pass
            for value in candidates:
                if isinstance(value, Kernel) and value not in out:
                    out.append(value)
                elif isinstance(value, Program) and id(value) not in seen:
                    seen.add(id(value))
                    visit(value)

        visit(self)
        return tuple(out)

    def facts(self) -> tuple[Fact, ...]:
        """The restatements, the requirements, then the ``trace-faithful`` fact.

        One restatement per callee postcondition, ``decided`` by the call
        (see :class:`Program`). Each rests on the callee's postcondition fact,
        named by the id the callee's own facts give it
        (:func:`loopty.typing.postcondition_id`),
        which is keyed by the callee's definition: the module its file's path
        gives it, its qualified name and its line. When the callee is checked
        in the same file, that fact is in the same ledger, and the
        restatement is worth no more than it; when it is not, lanky counts the
        id it cannot find as an assumption and names it under the table, and
        it is the id the callee's own file's ledger holds. A kernel of the
        program's file that has the callee's name, as in ``from helpers import
        scan as helper_scan`` beside a ``scan`` of its own, has an id of its
        own, and cannot stand in for the callee.

        The restatement's own id names the program and then the callee's
        definition, so two callees of one name get a restatement each.

        Then one ``requirement`` fact per requirement of the term
        (:func:`loopty.typing.requirement_facts`), each resting on the
        restatements and theorems it was decided by, or ``assumed`` and
        checked when the program runs; and the in-bounds facts its calls'
        hypotheses decide (:func:`loopty.typing.scoped_in_bounds_facts`).

        The ``trace-faithful`` fact compares the program's term, interpreted,
        with its body, run natively, as a kernel's does
        (:func:`loopty.faithful.faithfulness_fact`), keyed by the program's
        definition. A program whose term cannot be built has no term to
        compare, and the fact is ``assumed`` with the reason; ``loopty run``
        reports the same program as one it cannot schedule. Before it come
        the ``layout`` facts of the term (:func:`loopty.typing.layout_facts`),
        when a call rewrites the counts or the offsets a ragged array of the
        term is read through: a ``Schedule`` of the program rests its
        ``monotone`` casts on them, as one of a kernel does. And before it
        too, a ``definedness`` fact for each array the program makes and
        each call that reads it after another call wrote it
        (:func:`loopty.typing.definedness_facts`): whether each cell it
        reads is one a call before it stored or one of the zeros the array
        was made with, and, where it reads zeros no call stored, which.

        After them, where the program states a postcondition, its
        ``single-assignment`` facts and the postcondition itself
        (:meth:`_postcondition`), tested on the same native runs as the
        ``trace-faithful`` fact compares.
        """
        if self._facts is not None:
            return self._facts
        out: list[Fact] = []
        for callee in self.callees():
            try:
                post = callee.term.post
            except Exception:  # noqa: BLE001 - the callee reports its own failure
                continue
            if post is None:
                continue
            out.append(
                Fact(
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
                    status=Status.DECIDED,
                    decided_by="call",
                    provenance={
                        "callee": callee.qualname,
                        "rule": (
                            f"every call of {callee.__name__} leaves its "
                            "postcondition true of what it was passed, so it "
                            "holds after each call the program makes"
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
        from loopty.faithful import (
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
            out.extend(self._postcondition(term, observed or []))
            out.append(faithful)
        self._facts = tuple(out)
        return self._facts

    def _postcondition(self, term: Term, observed: list[Any]) -> list[Fact]:
        """The program's postcondition: tested on its runs, decided or stated for Lean.

        The return annotation is a claim about what the program leaves in its
        parameters, ``weak_grad``'s that ``grad`` is the weak gradient of
        ``u`` as the dense operators compute it. A fact of kind
        ``postcondition``, keyed as a kernel's is:

        - ``tested`` on the program's native runs, the runs its
          ``trace-faithful`` fact makes, an equation that reads an output
          compared at that output's class (``approx`` for reals), since the
          calls sum in an order of their own
          (:func:`loopty.faithful.postcondition_fact`); ``refuted`` where a
          run leaves it false;
        - ``decided`` by isl where what the calls store decides it, as a
          kernel's postcondition is decided under what its statements store,
          with the theorems the program cites (:func:`loopty.dataflow.program_stores`,
          :func:`loopty.dataflow.decide_postcondition`), each equation an atom;
        - otherwise stated for Lean from the same equations and theorems,
          unfolded a call at a time (:mod:`loopty.unfolding`), and left as the
          runs found it: Lean, with Mathlib for a claim about reals, proves
          it, and the proof rests on the ``single-assignment`` facts the
          equations need and on the theorems it takes.

        The ``single-assignment`` facts come first, the program's own, one for
        each array a call stores that the claim needs. A claim that names
        anything but the program's parameters and the sizes its kernels name
        is ``assumed``, and says so.
        """
        import dataclasses

        from lanky.terms import render

        from loopty.dataflow import (
            decide_postcondition,
            program_stores,
            scoped_real_postcondition,
        )
        from loopty.faithful import postcondition_fact
        from loopty.hypotheses import free_in
        from loopty.unfolding import unfolded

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
                Fact(
                    id=rules.postcondition_id(self.qualname, **key),
                    kind="postcondition",
                    statement=render(term.post),
                    term=rules.AfterCall(term.name, term.post),
                    status=Status.ASSUMED,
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
        if tested.status is Status.REFUTED:
            return [tested]
        try:
            stored = program_stores(term, self.qualname, **key)
        except Exception as exc:  # noqa: BLE001 - the runs' verdict stands, with why
            return [tested.with_status(tested.status, undecided=f"{exc}")]
        from loopty.dataflow import exact, real_names

        # A callee equality compared at a rounding tolerance cannot be assumed
        # as an exact equality of stored floats at the end of the program.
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
            decided = Fact(
                id=tested.id,
                kind=tested.kind,
                statement=tested.statement,
                term=decision.question,
                status=Status.DECIDED,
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

    def __repr__(self) -> str:
        return f"<program {self.__name__} at {self.where}>"


class KernelTheory:
    """The theory loopty registers with lanky, under ``lanky.theories``.

    ``facts(obj)`` traces a registered kernel and runs :mod:`loopty.typing` over
    the resulting term, returning the obligations: in-bounds per access, write
    disjointness, the ordering the dependences impose, the exactness class of
    each reduction, and the postcondition; then the ``trace-faithful`` fact,
    that the term computes what the body computes (:mod:`loopty.faithful`). A
    program's are its callees' postconditions restated, and its own
    ``trace-faithful`` fact. A layout's are its own (:mod:`loopty.layout`), and
    so are the agreement of a kernel with the code it mirrors
    (:mod:`loopty.upstream`) and a claim settled by running it
    (:mod:`loopty.tested`). An object this theory does not own gives an empty
    tuple, which is how several theories share one ledger.

    After a kernel's or a program's facts come the casts of its schedules
    that its file holds at module level, as ``loopty run`` finds them
    (:func:`loopty.cli.collect`): each step's facts, decided by isl as the
    step was taken (:func:`schedule_facts`), so that ``lanky check`` has
    Lean prove a schedule's legality as ``loopty run`` does (#191).
    """

    name = "kernel"

    _instance: KernelTheory | None = None

    def __new__(cls) -> KernelTheory:
        """One theory per process, so that registering twice is detectable."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __call__(self, obj: Any, /) -> Kernel:
        """Decorate ``obj``; the same thing :func:`kernel` does."""
        return registry.register_object(Kernel(obj))

    def facts(self, obj: Any, /) -> tuple:
        """The facts of a kernel or program, schedules' last, a layout or a claim."""
        if isinstance(obj, Kernel | Program):
            own = obj.facts()
            casts = schedule_facts(obj, {fact.id for fact in own})
            taken = {fact.id for fact in (*own, *casts)}
            return (*own, *casts, *cited_claim_facts(obj, taken))
        from loopty.layout import Layout, SameLayout
        from loopty.tested import Tested
        from loopty.upstream import Upstream

        if isinstance(obj, Layout | SameLayout | Tested | Upstream):
            return obj.facts()
        return ()


    def module_facts(self, module: Any) -> tuple:
        """The casts written here for kernels or terms from another module."""
        namespace = vars(module)
        return _cast_facts(
            (source, schedule)
            for source, schedule in _public_schedules(namespace)
            if schedule._author_namespace is namespace
            and getattr(getattr(source, "fn", None), "__globals__", None)
            is not namespace
        )


def schedule_facts(obj: Kernel | Program, taken: set[str] = frozenset()) -> tuple:
    """The casts of every schedule of ``obj`` its file holds at module level, each once.

    A schedule is found where ``loopty run`` finds it, among the names the
    module binds (:func:`loopty.cli.collect`), and is of ``obj`` when its
    source is, through any schedule of a schedule. Its facts are the ones its
    steps made, decided by isl as each was taken, and a buildable fact a
    target refused; the runs are ``loopty run``'s. Two schedules that share
    their first steps share the facts about them, which name the same claim
    by the same id (:meth:`loopty.schedule.Schedule.fact_id`), and each id
    is given once, after the ids in ``taken``, the object's own.
    """
    namespace = getattr(obj.fn, "__globals__", None) or {}
    return _cast_facts(
        ((source, schedule) for source, schedule in _public_schedules(namespace)
         if source is obj),
        {(id(obj), fact_id) for fact_id in taken},
    )


def cited_claim_facts(obj: Kernel | Program, taken: set[str] = frozenset()) -> tuple:
    """The rows of each claim of another module a schedule of ``obj`` rewrites by.

    A rewrite rests on the claims ``by=`` names, and a ledger counts an id it
    does not hold as an assumption. A claim of the kernel's own file is in
    its ledger already; one imported from another module, such as
    ``loopty.stdlib.identities.exp_as_exp2``, is put in it here, with its reading,
    marked with its module, as lanky puts a theorem a written proof cites
    (the design's foreign facts). ``lanky check`` then establishes it like
    any row, and the rewrite's row is worth what the claim is. A claim a
    rewrite ``into=`` a program only cites is put in the ledger the same way,
    to be read, and the row does not rest on it.
    """
    from pathlib import Path

    here = getattr(getattr(obj.fn, "__code__", None), "co_filename", None)
    here = Path(here).resolve() if here else None
    namespace = getattr(obj.fn, "__globals__", None) or {}
    seen = set(taken)
    out: list[Fact] = []
    for source, schedule in _public_schedules(namespace):
        if source is not obj:
            continue
        theorems = []
        for rewritten in schedule.rewrites:
            identities = [step.identity for step in rewritten.steps]
            identities += list(getattr(rewritten, "cited", ()))
            theorems += [identity.theorem for identity in identities]
        # the library fact(s) a derivation step's row applies (loopty.streaming)
        from loopty.streaming import cited_facts_for

        for rows in schedule.__dict__.get("_rewrites", ()):
            step = getattr(rows, "step", None)
            theorems.extend(cited_facts_for(step))
        for theorem in theorems:
            path = getattr(theorem, "path", None)
            if path is None or here is None or Path(path).resolve() == here:
                continue
            if theorem.fact_id in seen or not hasattr(theorem, "faithful_fact"):
                continue
            module = getattr(theorem, "module", None) or ""
            reading = theorem.faithful_fact()
            for fact in (reading, theorem.fact(reading)):
                if fact.id in seen:
                    continue
                seen.add(fact.id)
                marked = fact.with_status(fact.status, module=module)
                where = module or marked.where
                out.append(dataclasses.replace(marked, where=where))
    return tuple(out)


def _public_schedules(namespace: dict) -> Iterator[tuple[Any, Any]]:
    """The source of each publicly bound schedule, including rebuilt schedules."""
    from loopty.schedule import Schedule

    for name, schedule in list(namespace.items()):
        if name.startswith("_") or not isinstance(schedule, Schedule):
            continue
        source = schedule.source
        while isinstance(source, Schedule):
            source = source.source
        yield source, schedule


def _cast_facts(
    schedules: Iterable[tuple[Any, Any]], taken: Iterable[tuple[int, str]] = (),
) -> tuple:
    """Preserve genuine id collisions between distinct kernel instances."""
    seen = set(taken)
    out: list[Fact] = []
    for source, schedule in schedules:
        for fact in schedule.facts():
            key = id(source), fact.id
            if key not in seen:
                seen.add(key)
                out.append(fact)
    return tuple(out)


#: The theory itself, also usable as the ``@kernel`` decorator. There is exactly
#: one, because :meth:`KernelTheory.__new__` hands the same object back.
kernel_theory = KernelTheory()


def ensure_registered() -> KernelTheory:
    """Put the kernel theory in lanky's registry, once.

    Registration cannot happen at import time. ``lanky check`` loads plugins
    through the entry points, which imports :mod:`loopty.plugin`, which imports
    this module; if importing also registered, the theory would be in the
    registry twice, once from the import and once from the entry point, and
    every kernel's facts would be asked for twice. So the import is inert and
    the theory is registered on demand: by the entry point when lanky loads
    plugins, and by the first ``@kernel`` in a file when nothing loaded them.
    Either way the registry holds it once, and the check is by identity rather
    than by name so that a different ``Theory`` also called ``kernel`` is not
    silently swallowed.
    """
    if not any(theory is kernel_theory for theory in registry.theories):
        registry.register_theory(kernel_theory)
    return kernel_theory


def kernel(fn: Any = None, /, *, uses: Any = ()) -> Any:
    """Decorate ``fn`` as a loopty kernel and register it with lanky.

    ``@kernel`` alone, or ``@kernel(uses=[scan_monotone])`` to cite
    theorems: each is offered as a hypothesis where the kernel's
    postcondition is decided from its term, and applied to the postcondition
    where its hypotheses are conjuncts of it (:mod:`loopty.dataflow`).
    """
    ensure_registered()
    if fn is None:
        theorems = _theorems(uses, "the kernel")

        def decorate(function: Any) -> Kernel:
            locals_map = _capture_annotation_locals(function, sys._getframe(1))
            return registry.register_object(
                Kernel(function, uses=theorems, _annotation_locals=locals_map)
            )

        return decorate
    if not callable(fn) or getattr(fn, "__code__", None) is None:
        raise TypeError(
            f"@kernel decorates a function, and was given {fn!r}; the claims a "
            "kernel cites go in uses=[...]"
        )
    locals_map = _capture_annotation_locals(fn, sys._getframe(1))
    return registry.register_object(
        Kernel(fn, uses=uses, _annotation_locals=locals_map)
    )


def program(fn: Any = None, /, *, uses: Any = ()) -> Any:
    """Decorate ``fn`` as a sequence of kernel calls and register it.

    ``@program`` alone, or ``@program(uses=[scan_monotone])`` to cite
    theorems, which are offered as hypotheses wherever the program's
    requirements are decided (see :class:`Program`).
    """
    ensure_registered()
    if fn is None:
        theorems = _theorems(uses, "the program")

        def decorate(function: Any) -> Program:
            locals_map = _capture_annotation_locals(function, sys._getframe(1))
            return registry.register_object(
                Program(function, uses=theorems, _annotation_locals=locals_map)
            )

        return decorate
    if not callable(fn) or getattr(fn, "__code__", None) is None:
        raise TypeError(
            f"@program decorates a function, and was given {fn!r}; the claims "
            "a program cites go in uses=[...]"
        )
    locals_map = _capture_annotation_locals(fn, sys._getframe(1))
    return registry.register_object(
        Program(fn, uses=uses, _annotation_locals=locals_map)
    )


def _theorems(uses: Any, owner: str) -> tuple[Any, ...]:
    """The theorems a ``uses=`` argument names, checked to be statements.

    A theorem is offered to a program's requirements as a hypothesis, which
    takes its statement: its variables, its hypotheses and its goal. An id
    or a :class:`~lanky.ledger.Fact` names a claim without stating it in
    that form, so it is refused, naming the fix.
    """
    if uses is None:
        raise TypeError(
            f"uses=None names no claim for {owner}; a program that cites none "
            "leaves uses= out"
        )
    entries = [uses] if _is_statement(uses) or isinstance(uses, str) else list(uses)
    out: list[Any] = []
    for entry in entries:
        if not _is_statement(entry):
            raise TypeError(
                f"uses= of {owner} names claims, which are offered as "
                f"hypotheses by their statements, and {entry!r} states nothing a "
                "program can instantiate; pass the claim itself, as "
                "uses=[scan_monotone]"
            )
        if not any(entry is seen for seen in out):
            out.append(entry)
    return tuple(out)


def _is_statement(entry: Any) -> bool:
    """Whether ``entry`` is a theorem a program can instantiate."""
    return (
        hasattr(entry, "variables")
        and hasattr(entry, "hypotheses")
        and hasattr(entry, "goal")
        and isinstance(getattr(entry, "fact_id", None), str)
    )


def _warn_shadowed(obj: Any) -> None:
    """Warn of a loop or a parameter named like an attribute of the API.

    See :class:`loopty.handles.ShadowedName`; the warning names the long
    form that reaches it.
    """
    from loopty.handles import warn_shadowed

    warn_shadowed(obj)


def _where_of(frame: Any) -> str:
    """``file:line`` of a frame."""
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"
