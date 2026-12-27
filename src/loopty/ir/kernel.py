"""The ``@kernel`` and ``@program`` decorators, and the theory they belong to."""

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
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import CodeType, FunctionType, ModuleType
from typing import TYPE_CHECKING, Annotated, Any, overload

from loopty import _lazy_module
from loopty.ir.quiet import ignored_warnings
from loopty.ir.size_conditions import check_size_conditions, sizes_of_call

if TYPE_CHECKING:
    import numpy as np
    import pymbolic.primitives as prim
    from lanky.ledger import Fact

    from loopty.backends.native_c import NativeCKernel
    from loopty.ir.arr import Arr, ArrSpec
    from loopty.ir.specialize import ConstSpec, DType
    from loopty.ir.term import ArrType, Term
    from loopty.schedule import Schedule
else:
    np: Any = _lazy_module("numpy", globals(), "np")
    prim: Any = _lazy_module("pymbolic.primitives", globals(), "prim")

rules: Any = _lazy_module("loopty.verify.typing", globals(), "rules")
_arr: Any = _lazy_module("loopty.ir.arr", globals(), "_arr")
_compose: Any = _lazy_module("loopty.ir.compose", globals(), "_compose")
_contract: Any = _lazy_module("loopty.ir.contract", globals(), "_contract")
_domain: Any = _lazy_module("loopty.ir.domain", globals(), "_domain")
_idx: Any = _lazy_module("loopty.ir.idx", globals(), "_idx")
_specialize: Any = _lazy_module("loopty.ir.specialize", globals(), "_specialize")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_trace: Any = _lazy_module("loopty.ir.trace", globals(), "_trace")
_lanky_check: Any = _lazy_module("lanky.check", globals(), "_lanky_check")
_lanky_ledger: Any = _lazy_module("lanky.ledger", globals(), "_lanky_ledger")
_lanky_plugins: Any = _lazy_module("lanky.plugins", globals(), "_lanky_plugins")
_lanky_terms: Any = _lazy_module("lanky.terms", globals(), "_lanky_terms")

__all__ = [
    "Kernel",
    "KernelTheory",
    "Program",
    "ensure_registered",
    "kernel",
    "program",
    "schedule_facts",
]


#: Guards the choice of the one term a kernel keeps (:meth:`_Decorated._keep`).
_KEEPING = threading.Lock()


def _quiet_hashes() -> Any:
    """Ignore what pymbolic 2025.1 says of itself where typing hashes a lanky name.

    ``typing.Annotated`` keeps its arguments by their hash.
    """
    return ignored_warnings(
        r"Attribute 'init_arg_names' of .* is deprecated", DeprecationWarning
    )


def _annotations(fn: Any) -> dict[str, Any]:
    """Retain finite binders in the postcondition when reading annotations."""
    with _quiet_hashes():
        if (
            "quantified"
            in inspect.signature(_lanky_terms.evaluate_annotations).parameters
        ):
            found = _lanky_terms.evaluate_annotations(fn, quantified=("return",))
        else:
            # The 0.6 reader binds literal domains through a context manager.
            # Give each annotation to that reader once and keep the author's globals.
            from lanky.terms import _binding_literals

            annotations = inspect.get_annotations(fn, eval_str=False)
            if "return" not in annotations or not isinstance(
                annotations["return"], str
            ):
                found = _lanky_terms.evaluate_annotations(fn)
            else:
                view = FunctionType(
                    fn.__code__,
                    fn.__globals__,
                    fn.__name__,
                    fn.__defaults__,
                    fn.__closure__,
                )
                view.__qualname__ = fn.__qualname__
                view.__kwdefaults__ = fn.__kwdefaults__
                view.__annotations__ = {
                    name: a for name, a in annotations.items() if name != "return"
                }
                found = _lanky_terms.evaluate_annotations(view)
                view.__annotations__ = {"return": annotations["return"]}
                with _binding_literals():
                    found.update(_lanky_terms.evaluate_annotations(view))
    return {
        k: (v if k == "return" else _arr.normalize_annotation(v))
        for k, v in found.items()
    }


def _is_annotation_token(value: Any) -> bool:
    """Whether a local variable holds an immutable annotation token value."""
    from lanky.prelude import FinType, LankyType, SumType
    from lanky.terms import Dim, Var

    from loopty.ir.arr import Ragged, RaggedSpec
    from loopty.ir.domain import Polyhedron, Union, Where
    from loopty.ir.idx import Fin
    from loopty.ir.layout import Layout
    from loopty.ir.specialize import Const

    tokens = (
        Annotated,
        _arr.Arr,
        _arr.Scratch,
        Fin,
        Where,
        Ragged,
        Const,
        Dim,
        _specialize.DType,
    )
    if any(value is tok for tok in tokens):
        return True
    if isinstance(
        value,
        (
            ModuleType,
            Var,
            RaggedSpec,
            _specialize.DType,
            _specialize.ConstSpec,
            _arr.ArrSpec,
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
    """Capture annotation-level locals from ``frame`` when ``fn`` is defined locally."""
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
    if isinstance(node, ast.Name) and isinstance(namespace.get(node.id), _arr.ArrSpec):
        return True
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            base_name = child.value.id
            if base_name in ("Arr", "Scratch") or namespace.get(base_name) in (
                _arr.Arr,
                _arr.Scratch,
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
            with _quiet_hashes():
                evaluated = _lanky_terms.evaluate_annotations(probe)
        except AttributeError as exc:
            if _annotation_uses_arr_or_scratch(stmt.annotation, merged_ns):
                raise _trace.TraceError(
                    f"in {qualname}: failed to evaluate local array annotation "
                    f"`{name}: {expr_str}`: {exc}"
                ) from exc
            continue
        except Exception:
            if _annotation_uses_arr_or_scratch(stmt.annotation, merged_ns):
                raise
            continue
        val = _arr.normalize_annotation(evaluated.get(name))
        if not isinstance(val, _arr.ArrSpec):
            if (
                isinstance(val, prim.Subscript)
                and isinstance(val.aggregate, prim.Variable)
                and val.aggregate.name in ("Arr", "Scratch")
                and val.aggregate.name not in merged_ns
            ):
                raise _trace.TraceError(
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


def _is_integer_scalar_ann(ann: Any) -> bool:
    """Whether ``ann`` denotes an integer scalar parameter (not bool/float/array)."""
    if isinstance(ann, _arr.ArrSpec):
        return False
    if ann is bool or ann is np.bool_:
        return False
    if ann is int:
        return True
    if isinstance(ann, type) and issubclass(ann, np.integer):
        return True
    if isinstance(ann, np.dtype) and ann.kind in "iu":
        return True
    if isinstance(ann, _idx.FinType):
        return True
    name = getattr(ann, "name", None)
    if isinstance(name, str) and name in ("Nat", "Int"):
        return True
    # Refined integer sort (e.g. Refined(Nat, ...))
    base = getattr(ann, "sort", None)
    if base is not None and base is not ann:
        return _is_integer_scalar_ann(base)
    return False


def _extract_spec_axes(
    spec: ArrSpec, all_specs: Mapping[str, Any]
) -> tuple[Any | None, ...]:
    """Extract dense axis extents for ``spec`` (``None`` for ragged/constrained)."""
    if len(spec.axes) == 1 and isinstance(spec.axes[0], _domain.Polyhedron):
        poly = spec.axes[0]
        if poly.constraints:
            return (None,) * len(poly.binders)
        return tuple(bound for _name, bound in poly.binders)
    out: list[Any | None] = []
    for axis in spec.axes:
        if isinstance(axis, _arr.RaggedSpec):
            out.append(None)
        elif isinstance(axis, _idx.FinType):
            bound = axis.bound
            if (
                isinstance(bound, prim.Variable)
                and bound.name in all_specs
                and isinstance(all_specs[bound.name], _arr.ArrSpec)
            ):
                out.append(None)
            else:
                out.append(bound)
        else:
            out.append(axis)
    return tuple(out)


def _subst_body_size_term(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """Substitute body-computed size symbols in a symbolic term."""
    if not mapping:
        return expr
    if isinstance(expr, prim.Variable) and expr.name in mapping:
        return mapping[expr.name]
    if isinstance(expr, prim.ExpressionNode):
        from loopty.verify.hypotheses import substitute

        return substitute(expr, dict(mapping))
    return expr


def _subst_arr_spec_sizes(spec: ArrSpec, mapping: Mapping[str, Any]) -> ArrSpec:
    """Substitute body-computed size expressions into ``spec.axes``."""
    if not mapping:
        return spec
    new_axes: list[Any] = []
    changed = False
    for axis in spec.axes:
        if isinstance(axis, _idx.FinType):
            new_bound = _subst_body_size_term(axis.bound, mapping)
            if new_bound is not axis.bound:
                new_axes.append(type(axis)(new_bound))
                changed = True
            else:
                new_axes.append(axis)
        elif isinstance(axis, _domain.Polyhedron):
            new_axes.append(axis.at_sizes(mapping))
            changed = changed or new_axes[-1] is not axis
        elif isinstance(axis, prim.ExpressionNode):
            na = _subst_body_size_term(axis, mapping)
            if na is not axis:
                changed = True
            new_axes.append(na)
        else:
            new_axes.append(axis)
    if not changed:
        return spec
    return dataclasses.replace(spec, axes=tuple(new_axes))


def _spec_free_size_names(spec: ArrSpec) -> set[str]:
    """Return free size symbol names referenced in ``spec.axes``."""
    from loopty.ir.trace import _free_size_names

    terms: list[Any] = []
    for axis in spec.axes:
        if isinstance(axis, _idx.FinType):
            terms.append(axis.bound)
        elif isinstance(axis, _domain.Polyhedron):
            terms.extend(bound for _name, bound in axis.binders)
            terms.extend(axis.constraints)
        elif isinstance(axis, prim.ExpressionNode):
            terms.append(axis)
    return _free_size_names(terms)


def _parse_dom_axis(node: ast.AST) -> tuple[str, int] | None:
    """Parse ``arr.dom``, ``arr.dom[i]``, ``arr.dom[i, j]`` into ``(arr, axis)``."""
    depth = 0
    cur = node
    while isinstance(cur, ast.Subscript):
        if isinstance(cur.slice, ast.Tuple):
            depth += len(cur.slice.elts)
        else:
            depth += 1
        cur = cur.value
    if (
        isinstance(cur, ast.Attribute)
        and cur.attr == "dom"
        and isinstance(cur.value, ast.Name)
    ):
        return cur.value.id, depth
    return None


def _const_int_node(node: ast.AST) -> int | None:
    """Evaluate a literal signed integer AST node, or return ``None``."""
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        inner = _const_int_node(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _eval_affine_extent_ast(
    node: ast.AST,
    *,
    array_axes: Mapping[str, tuple[Any | None, ...]],
    int_params: frozenset[str],
    non_int_params: frozenset[str],
    size_syms: frozenset[str],
    consts: Mapping[str, int],
    local_bindings: Mapping[str, Any],
    bad_bindings: Mapping[str, str],
) -> tuple[Any, str | None]:
    """Evaluate a body scalar RHS into an affine/quasi-affine integer term."""
    from lanky.terms import Var

    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value), None
        return None, f"is a non-integer constant ({node.value!r})"

    if isinstance(node, ast.Name):
        name = node.id
        if name in local_bindings:
            return local_bindings[name], None
        if name in bad_bindings:
            return None, bad_bindings[name]
        if name in consts:
            return consts[name], None
        if name in int_params or name in size_syms:
            return Var(name), None
        if name in non_int_params:
            return None, f"depends on non-integer parameter {name!r}"
        if name in array_axes:
            return None, f"uses array {name!r} directly instead of an integer extent"
        return None, f"references unresolved name {name!r}"

    if isinstance(node, ast.Attribute):
        if node.attr == "size":
            parsed = _parse_dom_axis(node.value)
            if parsed is not None:
                arr_name, axis_idx = parsed
                axes = array_axes.get(arr_name)
                if axes is None:
                    return None, f"references unknown array {arr_name!r}"
                if axis_idx >= len(axes):
                    return (
                        None,
                        f"indexes axis {axis_idx} of {len(axes)}-D array {arr_name!r}",
                    )
                extent = axes[axis_idx]
                if extent is None:
                    return (
                        None,
                        f"depends on ragged or constrained extent of {arr_name!r}",
                    )
                return extent, None
        return None, f"uses unsupported attribute `{ast.unparse(node)}`"

    if isinstance(node, ast.Subscript):
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
        ):
            arr_name = node.value.value.id
            axes = array_axes.get(arr_name)
            idx = _const_int_node(node.slice)
            if axes is not None and idx is not None:
                if -len(axes) <= idx < len(axes):
                    extent = axes[idx]
                    if extent is None:
                        return (
                            None,
                            f"depends on ragged or constrained extent of {arr_name!r}",
                        )
                    return extent, None
                return (
                    None,
                    f"indexes axis {idx} of {len(axes)}-D array {arr_name!r}",
                )
        return None, f"depends on array data (`{ast.unparse(node)}`)"

    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and not node.keywords
        ):
            arg = node.args[0]
            if isinstance(arg, ast.Name) and arg.id in array_axes:
                axes = array_axes[arg.id]
                if axes and axes[0] is not None:
                    return axes[0], None
                return None, f"depends on ragged or constrained extent of {arg.id!r}"
            parsed = _parse_dom_axis(arg)
            if parsed is not None:
                arr_name, axis_idx = parsed
                axes = array_axes.get(arr_name)
                if axes is not None and axis_idx < len(axes):
                    if axes[axis_idx] is not None:
                        return axes[axis_idx], None
                    return (
                        None,
                        f"depends on ragged or constrained extent of {arr_name!r}",
                    )
        return (
            None,
            f"calls `{ast.unparse(node.func)}(...)`, which is not an affine "
            "integer expression",
        )

    if isinstance(node, ast.UnaryOp):
        val, err = _eval_affine_extent_ast(
            node.operand,
            array_axes=array_axes,
            int_params=int_params,
            non_int_params=non_int_params,
            size_syms=size_syms,
            consts=consts,
            local_bindings=local_bindings,
            bad_bindings=bad_bindings,
        )
        if err is not None:
            return None, err
        if isinstance(node.op, ast.UAdd):
            return val, None
        if isinstance(node.op, ast.USub):
            return -val, None
        return None, f"uses unsupported unary operator in `{ast.unparse(node)}`"

    if isinstance(node, ast.BinOp):
        lval, lerr = _eval_affine_extent_ast(
            node.left,
            array_axes=array_axes,
            int_params=int_params,
            non_int_params=non_int_params,
            size_syms=size_syms,
            consts=consts,
            local_bindings=local_bindings,
            bad_bindings=bad_bindings,
        )
        if lerr is not None:
            return None, lerr
        rval, rerr = _eval_affine_extent_ast(
            node.right,
            array_axes=array_axes,
            int_params=int_params,
            non_int_params=non_int_params,
            size_syms=size_syms,
            consts=consts,
            local_bindings=local_bindings,
            bad_bindings=bad_bindings,
        )
        if rerr is not None:
            return None, rerr
        if isinstance(node.op, ast.Add):
            return lval + rval, None
        if isinstance(node.op, ast.Sub):
            return lval - rval, None
        if isinstance(node.op, ast.Mult):
            if isinstance(lval, int) or isinstance(rval, int):
                return lval * rval, None
            return (
                None,
                f"multiplies two non-constant quantities in `{ast.unparse(node)}` "
                "(not affine)",
            )
        if isinstance(node.op, ast.FloorDiv):
            if not isinstance(rval, int):
                return (
                    None,
                    f"divides by non-constant `{ast.unparse(node.right)}` "
                    "(not quasi-affine)",
                )
            if rval <= 0:
                return None, f"divides by non-positive integer {rval}"
            return lval // rval, None
        if isinstance(node.op, ast.Mod):
            if not isinstance(rval, int):
                return (
                    None,
                    f"takes modulo by non-constant `{ast.unparse(node.right)}` "
                    "(not quasi-affine)",
                )
            if rval <= 0:
                return None, f"takes modulo by non-positive integer {rval}"
            return lval % rval, None
        if isinstance(node.op, ast.Div):
            return (
                None,
                f"uses floating-point division `/` in `{ast.unparse(node)}` "
                "(use integer floor division `//`)",
            )
        return None, f"uses non-affine operator in `{ast.unparse(node)}`"

    return None, f"is not an affine integer expression (`{ast.unparse(node)}`)"


def _assigned_names_in_stmt(stmt: ast.stmt) -> set[str]:
    """Return every local variable name stored inside ``stmt``."""
    return {
        child.id
        for child in ast.walk(stmt)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    }


def _resolve_body_size_bindings(
    fn: Any,
    func_node: ast.FunctionDef,
    body_specs: Mapping[str, ArrSpec],
    param_annotations: Mapping[str, Any],
    const_values: Mapping[str, Any],
    extra_locals: Mapping[str, Any],
) -> tuple[dict[str, ArrSpec], dict[tuple[str, str], str]]:
    """Resolve top-level affine/quasi-affine scalar bindings used in ``Arr[...]``."""
    from loopty.ir.trace import _free_size_names

    sig_params = set(inspect.signature(fn).parameters)
    array_axes: dict[str, tuple[Any | None, ...]] = {}
    int_params: set[str] = set()
    non_int_params: set[str] = set()
    size_syms: set[str] = set()
    for pname, ann in param_annotations.items():
        if pname == "return":
            continue
        if isinstance(ann, _arr.ArrSpec):
            axes = _extract_spec_axes(ann, param_annotations)
            array_axes[pname] = axes
            size_syms |= _free_size_names([a for a in axes if a is not None])
            size_syms |= _spec_free_size_names(ann)
        elif _is_integer_scalar_ann(ann):
            int_params.add(pname)
        else:
            non_int_params.add(pname)

    # Integer constants from Const[int] params + closure/globals not shadowed by params.
    consts: dict[str, int] = {}
    merged_ns = {**getattr(fn, "__globals__", {}), **extra_locals}
    if fn.__closure__:
        for fv, cell in zip(fn.__code__.co_freevars, fn.__closure__, strict=True):
            try:
                merged_ns[fv] = cell.cell_contents
            except ValueError:
                pass
    for k, v in merged_ns.items():
        if (
            k not in sig_params
            and k not in size_syms
            and isinstance(v, int | np.integer)
            and not isinstance(v, bool | np.bool_)
        ):
            consts[k] = int(v)
    for k, v in const_values.items():
        if isinstance(v, int | np.integer) and not isinstance(v, bool | np.bool_):
            consts[k] = int(v)

    public_sizes = size_syms | int_params
    local_bindings: dict[str, Any] = {}
    bad_bindings: dict[str, str] = {}
    resolved: dict[str, ArrSpec] = dict(body_specs)
    size_errors: dict[tuple[str, str], str] = {}

    int_params_fs = frozenset(int_params)
    non_int_params_fs = frozenset(non_int_params)
    size_syms_fs = frozenset(size_syms)

    for stmt in func_node.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and stmt.value is None
            and stmt.simple
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in resolved
        ):
            local_name = stmt.target.id
            spec = resolved[local_name]
            needed = _spec_free_size_names(spec) - public_sizes
            subst_map: dict[str, Any] = {}
            for sym in sorted(needed):
                if sym in local_bindings:
                    subst_map[sym] = local_bindings[sym]
                elif sym in bad_bindings:
                    size_errors[local_name, sym] = bad_bindings[sym]
            if subst_map:
                spec = _subst_arr_spec_sizes(spec, subst_map)
                resolved[local_name] = spec
            array_axes[local_name] = _extract_spec_axes(
                spec, {**param_annotations, **resolved}
            )
            continue

        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            var = stmt.targets[0].id
            val, err = _eval_affine_extent_ast(
                stmt.value,
                array_axes=array_axes,
                int_params=int_params_fs,
                non_int_params=non_int_params_fs,
                size_syms=size_syms_fs,
                consts=consts,
                local_bindings=local_bindings,
                bad_bindings=bad_bindings,
            )
            if err is None:
                local_bindings[var] = val
                bad_bindings.pop(var, None)
            else:
                local_bindings.pop(var, None)
                bad_bindings[var] = err
            continue

        if (
            isinstance(stmt, ast.AnnAssign)
            and stmt.value is not None
            and stmt.simple
            and isinstance(stmt.target, ast.Name)
        ):
            var = stmt.target.id
            val, err = _eval_affine_extent_ast(
                stmt.value,
                array_axes=array_axes,
                int_params=int_params_fs,
                non_int_params=non_int_params_fs,
                size_syms=size_syms_fs,
                consts=consts,
                local_bindings=local_bindings,
                bad_bindings=bad_bindings,
            )
            if err is None:
                local_bindings[var] = val
                bad_bindings.pop(var, None)
            else:
                local_bindings.pop(var, None)
                bad_bindings[var] = err
            continue

        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            var = stmt.target.id
            synth = ast.BinOp(
                left=ast.Name(id=var, ctx=ast.Load()),
                op=stmt.op,
                right=stmt.value,
            )
            ast.copy_location(synth, stmt)
            val, err = _eval_affine_extent_ast(
                synth,
                array_axes=array_axes,
                int_params=int_params_fs,
                non_int_params=non_int_params_fs,
                size_syms=size_syms_fs,
                consts=consts,
                local_bindings=local_bindings,
                bad_bindings=bad_bindings,
            )
            if err is None:
                local_bindings[var] = val
                bad_bindings.pop(var, None)
            else:
                local_bindings.pop(var, None)
                bad_bindings[var] = err
            continue

        if isinstance(stmt, ast.For | ast.If | ast.While | ast.With | ast.Try):
            for assigned in _assigned_names_in_stmt(stmt):
                local_bindings.pop(assigned, None)
                bad_bindings[assigned] = (
                    "is assigned conditionally or inside a loop before the "
                    "local array declaration"
                )

    return resolved, size_errors


def _bare_body_size_symbols(
    fn: Any,
    func_node: ast.FunctionDef,
    raw_param_annotations: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return annotation size symbols loaded bare in ``func_node.body``."""
    size_syms: set[str] = set()
    for pname, ann in raw_param_annotations.items():
        if pname != "return" and isinstance(ann, _arr.ArrSpec):
            size_syms |= _spec_free_size_names(ann)
    if not size_syms:
        return ()
    sig_params = set(inspect.signature(fn).parameters)
    globals_set = set(getattr(fn, "__globals__", ()))
    freevars_set = set(fn.__code__.co_freevars)
    stored: set[str] = set()
    loaded: set[str] = set()
    for stmt in func_node.body:
        for child in ast.walk(stmt):
            if isinstance(child, ast.Name):
                if isinstance(child.ctx, ast.Store):
                    stored.add(child.id)
                elif isinstance(child.ctx, ast.Load):
                    loaded.add(child.id)
    bare = (
        (size_syms & loaded) - sig_params - globals_set - freevars_set - stored
    )
    return tuple(sorted(bare))


def _is_while_bounded_call(node: ast.AST) -> bool:
    """Whether ``node`` is a call to ``while_bounded(...)`` (bare or attribute)."""
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id == "while_bounded":
        return True
    return isinstance(fn, ast.Attribute) and fn.attr == "while_bounded"


def _needs_while_bounded_rewrite(func_node: ast.FunctionDef) -> bool:
    """Whether ``func_node`` calls ``while_bounded`` with a non-lambda condition."""
    for node in ast.walk(func_node):
        if not _is_while_bounded_call(node):
            continue
        if len(node.args) >= 2 and not isinstance(node.args[1], ast.Lambda):
            return True
        for kw in node.keywords:
            if kw.arg == "cond" and not isinstance(kw.value, ast.Lambda):
                return True
    return False


def _rewrite_while_bounded_ast(func_node: ast.FunctionDef) -> None:
    """Wrap non-lambda ``while_bounded(max_steps, cond)`` conditions in ``lambda:``."""

    class _Rewriter(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if not _is_while_bounded_call(node):
                return node
            if len(node.args) >= 2 and not isinstance(node.args[1], ast.Lambda):
                cond_expr = node.args[1]
                lam = ast.Lambda(
                    args=ast.arguments(
                        posonlyargs=[],
                        args=[],
                        kwonlyargs=[],
                        kw_defaults=[],
                        defaults=[],
                    ),
                    body=cond_expr,
                )
                ast.copy_location(lam, cond_expr)
                ast.fix_missing_locations(lam)
                node.args[1] = lam
            for kw in node.keywords:
                if kw.arg == "cond" and not isinstance(kw.value, ast.Lambda):
                    cond_expr = kw.value
                    lam = ast.Lambda(
                        args=ast.arguments(
                            posonlyargs=[],
                            args=[],
                            kwonlyargs=[],
                            kw_defaults=[],
                            defaults=[],
                        ),
                        body=cond_expr,
                    )
                    ast.copy_location(lam, cond_expr)
                    ast.fix_missing_locations(lam)
                    kw.value = lam
            return node

    _Rewriter().visit(func_node)


def _parse_kernel_def_ast(fn: Any) -> tuple[ast.FunctionDef, int, int] | None:
    """Parse ``fn``'s ``def`` AST with ``(func_node, start_lineno, indent)``."""
    try:
        raw_src, start_lineno = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return None
    source = "".join(raw_src)
    dedented = textwrap.dedent(source)
    first_raw = next((ln for ln in raw_src if ln.strip()), "")
    indent = len(first_raw) - len(first_raw.lstrip())
    try:
        tree = ast.parse(dedented)
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    return tree.body[0], start_lineno, indent


def _compile_body_locals_fn(
    fn: Any,
    parsed: tuple[ast.FunctionDef, int, int],
    local_names: frozenset[str],
    size_names: tuple[str, ...] = (),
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
    body_stmts = list(func_copy.body)
    # Keep any leading docstring first, then inject bare size-symbol bindings
    # (e.g. `n_bt = (nb + 15) // 16`) so native Python and tracing both resolve them.
    if (
        size_names
        and body_stmts
        and isinstance(body_stmts[0], ast.Expr)
        and isinstance(body_stmts[0].value, ast.Constant)
        and isinstance(body_stmts[0].value.value, str)
    ):
        new_body.append(body_stmts.pop(0))
    for sname in size_names:
        s_assign = ast.Assign(
            targets=[ast.Name(id=sname, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Name(id=helper_name, ctx=ast.Load()),
                args=[ast.Constant(value=f"__size__:{sname}")],
                keywords=[],
            ),
        )
        ast.copy_location(s_assign, func_copy)
        ast.fix_missing_locations(s_assign)
        new_body.append(s_assign)
    for stmt in body_stmts:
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
    _rewrite_while_bounded_ast(func_copy)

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
    *,
    size_errors: Mapping[tuple[str, str], str] | None = None,
) -> Arr:
    """Allocate a concrete native ``Arr`` for a kernel-local or scratch array."""
    from lanky.terms import evaluate

    from loopty.ir.contract import native_storage
    from loopty.ir.trace import _free_size_names

    def _unresolved_error(missing: Sequence[str]) -> TypeError:
        if size_errors:
            for sym in missing:
                reason = size_errors.get((name, sym))
                if reason is not None:
                    return TypeError(
                        f"local array {name!r} in {qualname} uses size symbol "
                        f"{sym!r} which {reason}; every dimension must be an "
                        "affine integer expression of constants or kernel "
                        "parameters"
                    )
        missing_str = ", ".join(missing)
        return TypeError(
            f"local array {name!r} in {qualname} uses unresolved size "
            f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
            "every dimension must come from a constant or a kernel parameter"
        )

    dtype = native_storage(typ.dtype) or typ.dtype
    if typ.domain is not None:
        needed_names = sorted(typ.domain.size_names())
        missing = [s for s in needed_names if s not in sizes]
        if missing:
            raise _unresolved_error(missing)
        needed = {size: sizes[size] for size in needed_names}
        return _arr.Arr.zeros(typ.domain, dtype, storage=typ.layout or "box", **needed)
    if any(typ.ragged):
        missing = sorted(_free_size_names(typ.shape_terms) - set(sizes))
        if missing:
            raise _unresolved_error(missing)
        rag_axis = typ.axes[1]
        rag_name = getattr(rag_axis, "name", None)
        offsets_map = dict(explicit_offsets)
        if isinstance(rag_name, str) and rag_name in bound:
            cnt_val = bound[rag_name]
            cnt_arr = (
                cnt_val.numpy()
                if isinstance(cnt_val, _arr.Arr)
                else np.asarray(cnt_val)
            )
            return _arr.Arr.ragged(cnt_arr, dtype=dtype)
        if isinstance(rag_name, str) and rag_name in offsets_map:
            off_param = offsets_map[rag_name]
            if off_param in bound:
                off_val = bound[off_param]
                off_arr = (
                    off_val.numpy()
                    if isinstance(off_val, _arr.Arr)
                    else np.asarray(off_val)
                )
                return _arr.Arr.ragged(offsets=off_arr, dtype=dtype)
        for pname, ptyp in param_types.items():
            if (
                isinstance(ptyp, _term.ArrType)
                and any(ptyp.ragged)
                and len(ptyp.axes) == 2
                and getattr(ptyp.axes[1], "name", None) == rag_name
                and pname in bound
                and isinstance(bound[pname], _arr.Arr)
                and bound[pname].is_ragged
            ):
                return _arr.Arr.ragged(offsets=bound[pname].offsets, dtype=dtype)
        raise TypeError(
            f"local ragged array {name!r} in {qualname} has no counts or offsets "
            "parameter to determine its row lengths"
        )
    missing = sorted(_free_size_names(typ.shape_terms) - set(sizes))
    if missing:
        raise _unresolved_error(missing)
    shape = tuple(int(evaluate(term, sizes)) for term in typ.shape_terms)
    return _arr.Arr.zeros(shape, dtype)


# }}}


class _Decorated:
    """What ``@kernel`` and ``@program`` have in common: a wrapped function."""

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
            _lanky_check.module_name(code.co_filename)
            or getattr(fn, "__module__", "")
            or ""
        )
        self._annotation_locals: dict[str, Any] = dict(_annotation_locals or {})
        self._raw_annotations_cache: dict[str, Any] | None = None
        #: The digest of what the object was first read from (:meth:`_first_read`).
        self._seen_as: str | None = None

    def _first_read(self) -> None:
        """Note what the source is made of before anything read from it is kept."""

    # {{{ handles

    def __getattr__(self, name: str) -> Any:
        """A loop, an array, a call or a size of the source, by its short form."""
        if name.startswith("__") or "fn" not in self.__dict__:
            raise AttributeError(name)
        from loopty.ir.handles import short_name, underscored

        if name.startswith("_"):
            raise AttributeError(underscored(self, name))

        return short_name(self, name)

    def __dir__(self) -> list[str]:
        names: list[str] = []
        try:
            from loopty.ir.handles import scope

            names = dir(scope(self))
        except Exception:  # noqa: BLE001 - a body that cannot be traced lists none
            names = []
        return sorted({*object.__dir__(self), *names})

    @property
    def loops(self) -> Any:
        """The loops of the source by name, the long form: ``reconstruct.loops.i``."""
        from loopty.ir.handles import scope

        return scope(self).loops

    @property
    def arrays(self) -> Any:
        """The arrays by name, the long form: ``l2p.arrays.R``."""
        from loopty.ir.handles import scope

        return scope(self).arrays

    @property
    def calls(self) -> Any:
        """The calls by the callee's name, the long form: ``l2p.calls.unpack``."""
        from loopty.ir.handles import scope

        return scope(self).calls

    @property
    def sizes(self) -> Any:
        """The sizes by name, the long form: ``mass_action.sizes.nc``."""
        from loopty.ir.handles import scope

        return scope(self).sizes

    # }}}

    @property
    def definition(self) -> str:
        """``spmv.scan@69``: the module, the qualified name and the line."""
        name = f"{self.module}.{self.qualname}" if self.module else self.qualname
        return f"{name}@{self.line}"

    @property
    def _raw_annotations(self) -> dict[str, Any]:
        """The raw evaluated annotations before ``DType`` / ``Const`` resolution."""
        if self._raw_annotations_cache is not None:
            return dict(self._raw_annotations_cache)
        self._first_read()
        from loopty.ir.table import annotation_tables
        from loopty.math import as_traced

        eval_fn = _annotation_view(self.fn, self._annotation_locals)
        suppress = (
            _arr._suppress_scratch_deprecation()
            if getattr(self, "_scratch_warned", False)
            else contextlib.nullcontext()
        )
        with suppress, annotation_tables() as tables:
            # The finite proof-by-enumeration path instantiates literal conjuncts.
            evaluated = (
                _lanky_terms.evaluate_annotations(eval_fn)
                if self.uses
                else _annotations(eval_fn)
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
                raise _trace.TraceError(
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
        """The annotations, evaluated and specialized for any ``DType`` / ``Const``."""
        raw = self._raw_annotations
        type_bindings = getattr(self, "_type_bindings", {})
        const_values = self._effective_const_values_for_annotations()
        out = _specialize.substitute_annotations(raw, type_bindings, const_values)
        precision_overrides = getattr(self, "_precision_overrides", None)
        if precision_overrides:
            out = _apply_precision_overrides(out, precision_overrides, self.qualname)
        return out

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
                self._keep(self._traced(), again=False)
            except AttributeError as exc:
                # An AttributeError escaping a property invokes handle lookup,
                # which needs this very term. Keep the original body error.
                message = f"{self.qualname}: {type(exc).__name__}: {exc}"
                raise _trace.TraceError(message) from exc
        assert self._term is not None
        return self._term

    def _traced(self) -> Term:
        raise NotImplementedError

    def trace(self) -> Term:
        """Trace the body against a generic point, keep its term and return it."""
        return self._keep(self._traced(), again=True)

    def _keep(self, traced: Term, *, again: bool) -> Term:
        """Keep a term. Of several threads that trace at once, all get the first's."""
        with _KEEPING:
            if again or self._term is None:
                self._facts = None
                self._term = traced
            return self._term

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
        """Whether unbound ``DType`` or ``Const`` parameters remain."""
        return bool(self.unbound_type_params or self.unbound_const_params)

    @property
    def is_specialized(self) -> bool:
        """Whether any ``DType`` or ``Const`` binding has been applied."""
        return bool(self._type_bindings or self._const_values)

    def specialize(
        self, mapping: dict[Any, Any] | None = None, /, **bindings: Any
    ) -> Any:
        """Return a cached specialized object with ``DType``/``Const`` bindings."""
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
            if isinstance(key, _specialize.DType):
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
        prec_overrides = getattr(self, "_precision_overrides", None) or {}
        accum_dtype = getattr(self, "_accum_dtype", None)
        cache_key = (
            tuple(ordered_types.items()),
            tuple(ordered_consts.items()),
            tuple(sorted(prec_overrides.items())),
            accum_dtype,
        )
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached
        extra_kw: dict[str, Any] = {}
        if isinstance(self, Kernel):
            extra_kw["_precision_overrides"] = prec_overrides or None
            extra_kw["_accum_dtype"] = accum_dtype
        specialized = type(self)(
            origin.fn,
            uses=origin.uses,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values=ordered_consts,
            _warn=False,
            **extra_kw,
        )
        origin._specializations[cache_key] = specialized
        return specialized

    def __getitem__(self, item: Any) -> Any:
        """Positional specialization of unbound ``DType``s: ``obj[np.complex128]``."""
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


def _is_real_sort(sort: Any) -> bool:
    """Whether ``sort`` is the exact mathematical ``Real`` sort (not ``Real.exact``)."""
    return getattr(sort, "name", None) == "Real"


def _is_refinable_sort(sort: Any) -> bool:
    """Whether precision lowering refines ``sort``: a real or a complex number."""
    if _specialize.is_complex_sort(sort):
        return True
    if isinstance(sort, _specialize.DType):
        return sort.kind in (None, "floating", "inexact", "signed")
    name = getattr(sort, "name", None)
    if name in ("Real", "Real.exact"):
        return True
    if sort is float:
        return True
    if isinstance(sort, np.dtype):
        return sort.kind == "f"
    if isinstance(sort, type) and issubclass(sort, np.floating):
        return True
    return False


def _apply_precision_overrides(
    annotations: Mapping[str, Any],
    overrides: Mapping[str, Any],
    qualname: str,
) -> dict[str, Any]:
    """Apply per-name or wildcard (``'*'``) precision overrides to annotations."""
    wildcard = overrides.get("*")
    out: dict[str, Any] = {}
    for name, ann in annotations.items():
        if name == "return":
            out[name] = ann
            continue
        explicit = overrides.get(name)
        if isinstance(ann, _arr.ArrSpec):
            if explicit is not None:
                if not _is_refinable_sort(ann.dtype):
                    raise TypeError(
                        f"{qualname}: cannot override non-floating array "
                        f"{name!r} (dtype={ann.dtype!r}) to {explicit!r}"
                    )
                out[name] = dataclasses.replace(
                    ann, dtype=_specialize.in_precision(ann.dtype, explicit, name)
                )
            elif wildcard is not None and _is_refinable_sort(ann.dtype):
                out[name] = dataclasses.replace(
                    ann, dtype=_specialize.in_precision(ann.dtype, wildcard, name)
                )
            else:
                out[name] = ann
        else:
            if explicit is not None:
                if not _is_refinable_sort(ann):
                    raise TypeError(
                        f"{qualname}: cannot override non-floating scalar "
                        f"{name!r} (sort={ann!r}) to {explicit!r}"
                    )
                out[name] = _specialize.in_precision(ann, explicit, name)
            elif wildcard is not None and _is_refinable_sort(ann):
                out[name] = _specialize.in_precision(ann, wildcard, name)
            else:
                out[name] = ann
    return out


def _normalize_precision_dtype(spec: Any) -> Any:
    """Resolve a precision name, PrecisionSpec, or NumPy dtype to a scalar type."""
    if isinstance(spec, str):
        norm = spec.strip().lower()
        alias_map: dict[str, Any] = {
            "fp64": np.float64,
            "float64": np.float64,
            "f64": np.float64,
            "double": np.float64,
            "fp32": np.float32,
            "float32": np.float32,
            "f32": np.float32,
            "float": np.float32,
            "single": np.float32,
            "fp16": np.float16,
            "float16": np.float16,
            "f16": np.float16,
            "half": np.float16,
            "fp16_fp32acc": np.float16,
            "bf16": np.float32,
            "bfloat16": np.float32,
            "bf16_fp32acc": np.float32,
            "tf32": np.float32,
            "complex64": np.complex64,
            "c64": np.complex64,
            "complex128": np.complex128,
            "c128": np.complex128,
        }
        if norm in alias_map:
            return alias_map[norm]
    if hasattr(spec, "storage_fmt") and hasattr(spec, "accum_fmt"):
        return _normalize_precision_dtype(spec.storage_fmt)
    return _specialize.normalize_dtype(spec)


def _rewrite_term_accum_dtype(term: Term, accum_dtype: Any) -> Term:
    """Attach explicit ``accum_dtype`` to floating-point sum reductions in ``term``.

    A sum of complex numbers gets the complex dtype of that precision.
    """
    from pymbolic.mapper import IdentityMapper

    from loopty.ir.promotion import Promotion

    promotion = Promotion(term)

    def _sum_dtype(body: Any, assignee_name: str) -> Any | None:
        _native, compiled = promotion.types(body)
        if compiled is not None and compiled.kind == "c":
            return _specialize.in_precision(np.complex128, accum_dtype, "the sum")
        return accum_dtype if _body_is_floating(body, assignee_name) else None

    arr_sorts = {
        name: typ.dtype
        for name, typ in (*term.params, *term.temporaries)
        if isinstance(typ, _term.ArrType)
    }
    scalar_sorts = {
        name: typ
        for name, typ in term.params
        if not isinstance(typ, _term.ArrType)
    }

    def _is_float_sort(sort: Any) -> bool:
        # abs(z[i]) of a complex z is floating too
        st = _contract.compiled_storage(sort)
        return st is not None and st.kind in "fc"

    def _body_is_floating(expr: Any, assignee_name: str) -> bool:
        has_float = False
        has_any = False
        stack = [expr]
        while stack:
            node = stack.pop()
            if isinstance(node, _term.Access):
                has_any = True
                if _is_float_sort(arr_sorts.get(node.array)):
                    has_float = True
            elif isinstance(node, prim.Subscript) and isinstance(
                node.aggregate, prim.Variable
            ):
                has_any = True
                if _is_float_sort(arr_sorts.get(node.aggregate.name)):
                    has_float = True
            elif isinstance(node, _term.Reduction):
                stack.append(node.body)
            elif isinstance(node, prim.Variable):
                if node.name in scalar_sorts:
                    has_any = True
                    if _is_float_sort(scalar_sorts[node.name]):
                        has_float = True
            elif isinstance(node, float | np.floating):
                has_any = True
                has_float = True
            elif isinstance(node, tuple | list):
                stack.extend(node)
            elif isinstance(node, prim.ExpressionNode):
                from loopty.ir.description import fast_init_args

                stack.extend(fast_init_args(node))
        if has_float:
            return True
        if not has_any:
            return _is_float_sort(arr_sorts.get(assignee_name))
        return False

    class _AccumRewriter(IdentityMapper):
        def __init__(self, assignee_name: str) -> None:
            super().__init__()
            self._assignee = assignee_name

        def rec_arith(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            return self.rec(expr, *args, **kwargs)

        def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(expr, _term.Access):
                return expr
            if isinstance(expr, _term.Reduction):
                new_body = self.rec(expr.body)
                kept = (
                    _sum_dtype(expr.body, self._assignee)
                    if expr.op == "sum" and expr.dtype is None
                    else None
                )
                if kept is not None:
                    return dataclasses.replace(expr, body=new_body, dtype=kept)
                if new_body is not expr.body:
                    return dataclasses.replace(expr, body=new_body)
                return expr
            if isinstance(expr, tuple):
                return tuple(self.rec(c) for c in expr)
            cls_name = type(expr).__name__
            if cls_name == "Abs":
                operand = getattr(expr, "operand", getattr(expr, "child", None))
                new_op = self.rec(operand)
                return expr if new_op is operand else type(expr)(new_op)
            if cls_name == "Extremum":
                new_ch = tuple(self.rec(c) for c in expr.children)
                return (
                    expr
                    if all(a is b for a, b in zip(new_ch, expr.children, strict=True))
                    else type(expr)(expr.function, new_ch)
                )
            if isinstance(expr, prim.Sum):
                new_ch = tuple(self.rec(c) for c in expr.children)
                return (
                    expr
                    if all(a is b for a, b in zip(new_ch, expr.children, strict=True))
                    else type(expr)(new_ch)
                )
            if isinstance(expr, prim.Product):
                new_ch = tuple(self.rec(c) for c in expr.children)
                return (
                    expr
                    if all(a is b for a, b in zip(new_ch, expr.children, strict=True))
                    else type(expr)(new_ch)
                )
            if isinstance(expr, prim.Quotient):
                num = self.rec(expr.numerator)
                den = self.rec(expr.denominator)
                return (
                    expr
                    if (num is expr.numerator and den is expr.denominator)
                    else type(expr)(num, den)
                )
            if isinstance(expr, prim.If):
                c = self.rec(expr.condition)
                t = self.rec(expr.then)
                e = self.rec(expr.else_)
                return (
                    expr
                    if (c is expr.condition and t is expr.then and e is expr.else_)
                    else type(expr)(c, t, e)
                )
            if isinstance(expr, prim.Call):
                params = tuple(self.rec(p) for p in expr.parameters)
                return (
                    expr
                    if all(a is b for a, b in zip(params, expr.parameters, strict=True))
                    else type(expr)(expr.function, params)
                )
            return super().rec(expr, *args, **kwargs)

    changed = False
    new_stmts = []
    for stmt in term.stmts:
        mapper = _AccumRewriter(stmt.assignee.array)
        new_expr = mapper.rec(stmt.expr)
        if new_expr is not stmt.expr:
            changed = True
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))
        else:
            new_stmts.append(stmt)
    if not changed:
        return term
    return dataclasses.replace(term, stmts=tuple(new_stmts))


class Kernel(_Decorated):
    """A decorated kernel: callable natively, traceable, registered."""

    def __init__(
        self,
        fn: Any,
        *,
        uses: Any = (),
        _origin: Kernel | None = None,
        _type_bindings: dict[DType, Any] | None = None,
        _const_values: dict[str, Any] | None = None,
        _precision_overrides: Mapping[str, Any] | None = None,
        _accum_dtype: Any = None,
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
        self._precision_overrides: dict[str, Any] = dict(_precision_overrides or {})
        self._accum_dtype: Any = _accum_dtype
        self._specializations: dict[tuple[Any, ...], Kernel] = {}
        self._type_params_cache: tuple[DType, ...] | None = None
        self._const_params_cache: dict[str, tuple[ConstSpec, Any]] | None = None
        self._term: Term | None = None
        self._facts: tuple[Fact, ...] | None = None
        self._arg_types: dict[str, Any] | None = None
        self._raw_body_annotations_cache: dict[str, ArrSpec] | None = None
        self._body_parsed_cache: tuple[ast.FunctionDef, int, int] | None = None
        self._body_annotations_cache: dict[str, ArrSpec] | None = None
        self._body_size_errors_cache: dict[tuple[str, str], str] | None = None
        self._bare_size_symbols_cache: tuple[str, ...] | None = None
        self._exec_fn_cache: Any = None
        self._local_types_cache: dict[str, ArrType] | None = None
        self._anchors_cache: Any = None
        self._lir_lowered_cache: Any = None
        self._scratch_warned: bool = False
        if (
            self._type_bindings
            or self._const_values
            or self._precision_overrides
            or self._accum_dtype is not None
        ):
            base = _origin if _origin is not None else self
            label_parts: list[str] = []
            suffix_parts: list[str] = []
            if self._type_bindings or self._const_values:
                lbl, sfx = _specialize.format_specialization(
                    self._type_bindings, self._const_values
                )
                if lbl:
                    label_parts.append(lbl)
                if sfx:
                    suffix_parts.append(sfx)
            if self._precision_overrides:
                for k, v in sorted(self._precision_overrides.items()):
                    vname = _specialize._dtype_label(v)
                    if k == "*":
                        label_parts.append(f"precision={vname}")
                        suffix_parts.append(vname)
                    else:
                        label_parts.append(f"{k}={vname}")
                        suffix_parts.append(f"{k}_{vname}")
            if self._accum_dtype is not None:
                aname = _specialize._dtype_label(self._accum_dtype)
                label_parts.append(f"accum={aname}")
                suffix_parts.append(f"{aname}acc")
            self.__name__ = f"{base._base_name}__{'__'.join(suffix_parts)}"
            self.qualname = f"{base.qualname}[{', '.join(label_parts)}]"
        #: The theorems the kernel cites (``@kernel(uses=[...])``), offered as
        #: hypotheses where its postcondition is decided, and applied to it
        #: (:mod:`loopty.verify.dataflow`).
        self.uses = _theorems(uses, self.qualname) if _origin is None else _origin.uses
        if _warn:
            if _origin is None and _has_postponed_scratch(fn):
                warnings.warn(
                    _arr.SCRATCH_DEPRECATION_MESSAGE,
                    DeprecationWarning,
                    stacklevel=_arr._user_warning_stacklevel(),
                )
                self._scratch_warned = True
            _warn_shadowed(self)

    def _first_read(self) -> None:
        if self._seen_as is None:
            from loopty.backends.kernel_key import seen_as

            self._seen_as = seen_as(self)

    # {{{ body-level local array declarations

    @property
    def _raw_body_annotations(self) -> dict[str, ArrSpec]:
        """Raw evaluated top-level body ``name: Arr[...]`` declarations."""
        if self._origin is not None:
            return self._origin._raw_body_annotations
        if self._raw_body_annotations_cache is None:
            self._first_read()
            specs, parsed = _eval_body_arr_specs(
                self.fn, self._annotation_locals, self.qualname
            )
            # In this order: another thread that finds the first needs the second.
            self._body_parsed_cache = parsed
            self._raw_body_annotations_cache = specs
        return dict(self._raw_body_annotations_cache)

    @property
    def body_annotations(self) -> dict[str, ArrSpec]:
        """Top-level body ``name: Arr[...]`` declarations, specialized."""
        if self._body_annotations_cache is not None:
            return dict(self._body_annotations_cache)
        raw = self._raw_body_annotations
        if not raw:
            self._body_size_errors_cache = {}
            self._body_annotations_cache = {}
            return {}
        const_values = self._effective_const_values_for_annotations()
        out = _specialize.substitute_annotations(
            raw, self._type_bindings, const_values
        )
        if self._precision_overrides:
            out = _apply_precision_overrides(
                out, self._precision_overrides, self.qualname
            )
        origin = self._origin if self._origin is not None else self
        parsed = origin._body_parsed_cache
        size_errors: dict[tuple[str, str], str] = {}
        if parsed is not None:
            func_node, _start_lineno, _indent = parsed
            out, size_errors = _resolve_body_size_bindings(
                origin.fn,
                func_node,
                out,
                self.annotations,
                const_values,
                origin._annotation_locals,
            )
        self._body_size_errors_cache = size_errors
        self._body_annotations_cache = out
        return dict(out)

    @property
    def _body_size_errors(self) -> dict[tuple[str, str], str]:
        """Validation errors for invalid body-computed local size symbols."""
        if self._body_size_errors_cache is None:
            _ = self.body_annotations
        return dict(self._body_size_errors_cache or {})

    @property
    def _bare_size_symbols(self) -> tuple[str, ...]:
        """Annotation size symbols referenced bare in the body of this kernel."""
        if self._origin is not None:
            return self._origin._bare_size_symbols
        if self._bare_size_symbols_cache is None:
            raw = self._raw_body_annotations
            if not raw or self._body_parsed_cache is None:
                self._bare_size_symbols_cache = ()
            else:
                func_node, _start_lineno, _indent = self._body_parsed_cache
                self._bare_size_symbols_cache = _bare_body_size_symbols(
                    self.fn, func_node, self._raw_annotations
                )
        return self._bare_size_symbols_cache

    def refine_precision(
        self,
        precision: Any = None,
        *,
        accum: Any = None,
    ) -> Kernel:
        """Return a cached kernel with ``Real`` / floating types refined.

        Supports both ``DType(..., default=Real)`` kernels and plain ``Real``
        kernels, uniform precision (e.g. ``"fp32"``, ``"fp16"``, ``np.float32``),
        per-array mixed-precision mappings (e.g. ``{"x": "fp16", "out": "fp32"}``),
        and explicit reduction accumulator dtypes (e.g. ``accum="fp32"``).
        """
        origin = self._origin if self._origin is not None else self
        all_names = (
            set(origin._raw_annotations) - {"return"}
        ) | set(origin._raw_body_annotations)

        overrides: dict[str, Any] = dict(self._precision_overrides)
        merged_types = dict(self._type_bindings)
        accum_dt = (
            _normalize_precision_dtype(accum)
            if accum is not None
            else self._accum_dtype
        )

        if precision is not None:
            if isinstance(precision, Mapping):
                for key, val in precision.items():
                    if key in ("*", "default"):
                        overrides["*"] = _normalize_precision_dtype(val)
                    else:
                        if key not in all_names:
                            known = ", ".join(sorted(all_names)) or "none"
                            raise KeyError(
                                f"{origin.qualname} has no parameter or local array "
                                f"{key!r}; known names: {known}"
                            )
                        overrides[key] = _normalize_precision_dtype(val)
                if "*" in overrides:
                    for dt in origin.type_params:
                        if dt.kind in (None, "floating", "inexact", "signed"):
                            merged_types[dt] = dt.check(overrides["*"])
            else:
                norm_dt = _normalize_precision_dtype(precision)
                # Bind floating DType params when present AND set wildcard for Real
                bound_any_dt = False
                for dt in origin.type_params:
                    if dt.kind in (None, "floating", "inexact", "signed"):
                        merged_types[dt] = dt.check(norm_dt)
                        bound_any_dt = True
                if not bound_any_dt or any(
                    _is_real_sort(sort) or _specialize.is_complex_sort(sort)
                    for k, sort in (
                        (k, ann.dtype if isinstance(ann, _arr.ArrSpec) else ann)
                        for k, ann in (
                            *origin._raw_annotations.items(),
                            *origin._raw_body_annotations.items(),
                        )
                    )
                    if k != "return"
                ):
                    overrides["*"] = norm_dt

        # Validate overrides eagerly so non-floating params fail immediately
        if overrides:
            probe_params = _specialize.substitute_annotations(
                origin._raw_annotations,
                merged_types,
                self._effective_const_values_for_annotations(),
            )
            _apply_precision_overrides(probe_params, overrides, origin.qualname)
            if origin._raw_body_annotations:
                probe_body = _specialize.substitute_annotations(
                    origin._raw_body_annotations,
                    merged_types,
                    self._effective_const_values_for_annotations(),
                )
                _apply_precision_overrides(probe_body, overrides, origin.qualname)

        if (
            merged_types == self._type_bindings
            and overrides == self._precision_overrides
            and accum_dt == self._accum_dtype
        ):
            return self

        ordered_types = {
            dt: merged_types[dt] for dt in origin.type_params if dt in merged_types
        }
        ordered_consts = {
            name: self._const_values[name]
            for name in origin.const_params
            if name in self._const_values
        }
        cache_key = (
            tuple(ordered_types.items()),
            tuple(ordered_consts.items()),
            tuple(sorted(overrides.items())),
            accum_dt,
        )
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached
        refined = Kernel(
            origin.fn,
            uses=origin.uses,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values=ordered_consts,
            _precision_overrides=overrides or None,
            _accum_dtype=accum_dt,
            _warn=False,
        )
        origin._specializations[cache_key] = refined
        return refined

    @property
    def local_types(self) -> dict[str, ArrType]:
        """Resolved :class:`~loopty.ir.term.ArrType` for each body ``name: Arr[...]``.
        """
        if self._local_types_cache is None:
            body_ann = self.body_annotations
            if not body_ann:
                self._local_types_cache = {}
            else:
                param_ann = dict(self.annotations)
                param_ann.pop("return", None)
                all_ann = {**param_ann, **body_ann}
                self._local_types_cache = {
                    name: _trace.array_type(spec, all_ann, name)
                    for name, spec in body_ann.items()
                }
        return self._local_types_cache

    def _exec_function(self) -> Any:
        """Callable body, injecting body locals and ``while_bounded`` lambdas."""
        if self._origin is not None:
            return self._origin._exec_function()
        if self._exec_fn_cache is None:
            raw = self._raw_body_annotations
            parsed = self._body_parsed_cache
            need_wb = False
            if (
                "while_bounded" in self.fn.__code__.co_names
                or "while_bounded" in self.fn.__code__.co_freevars
            ):
                if parsed is None:
                    parsed = _parse_kernel_def_ast(self.fn)
                    if parsed is not None:
                        self._body_parsed_cache = parsed
                if parsed is not None:
                    need_wb = _needs_while_bounded_rewrite(parsed[0])
            if (not raw and not need_wb) or parsed is None:
                self._exec_fn_cache = self.fn
            else:
                self._exec_fn_cache = _compile_body_locals_fn(
                    self.fn,
                    parsed,
                    frozenset(raw),
                    self._bare_size_symbols if raw else (),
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
                self._type_params_cache = _specialize.extract_type_params(combined)
        return self._type_params_cache

    @property
    def const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``{name: (ConstSpec, default)}`` for every ``Const[...]`` parameter."""
        if self._const_params_cache is None:
            if self._origin is not None:
                self._const_params_cache = dict(self._origin.const_params)
            else:
                self._const_params_cache = _specialize.extract_const_params(
                    self.fn, self._raw_annotations
                )
        return dict(self._const_params_cache)

    @property
    def _param_dtypes(self) -> dict[str, DType]:
        """Map each parameter whose annotation uses a ``DType`` to that ``DType``."""
        out: dict[str, DType] = {}
        for name, ann in self._raw_annotations.items():
            if name == "return":
                continue
            if isinstance(ann, _specialize.DType):
                out[name] = ann
            elif isinstance(ann, _arr.ArrSpec) and isinstance(
                ann.dtype, _specialize.DType
            ):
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
                raise _trace.TraceError(
                    f"{self.qualname}: Const parameter {name} has no default; "
                    f"bind it with .specialize({name}=...)"
                )
        return out

    # }}}

    # {{{ running

    @property
    def arg_types(self) -> dict[str, Any]:
        """Each parameter's type, read off the annotations without tracing."""
        if self._arg_types is None:
            annotations = dict(self.annotations)
            annotations.pop("return", None)
            out: dict[str, Any] = {}
            for name, annotation in annotations.items():
                if isinstance(annotation, _arr.ArrSpec):
                    out[name] = _trace.array_type(annotation, annotations, name)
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
        """Run the body on real arrays: the reference implementation."""
        recorder = _compose.current_recorder()
        if recorder is not None:
            return recorder.call(self, args, kwargs, sys._getframe(1))
        tracer = _trace.current_tracer()
        if tracer is not None:
            from loopty.ir.calls import inline

            target = self
            call_args, call_kwargs = args, kwargs
            if self.is_generic:
                active_types, active_consts = _specialize.active_specialization()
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
            active_types, active_consts = _specialize.active_specialization()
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
            type_bindings = _specialize.infer_type_bindings(
                self.unbound_type_params,
                self._param_dtypes,
                runtime,
                active_types=active_types,
            )
            specialized = self.specialize(type_bindings, **const_bindings)
            return specialized(**runtime)
        if (
            not self._precision_overrides
            and self.returns is None
            and any(
                isinstance(ann, _arr.ArrSpec) and _is_real_sort(ann.dtype)
                for k, ann in self.annotations.items()
                if k != "return"
            )
        ):
            # Polymorphic native dispatch for bare-Real kernels on float32/float16:
            # trigger only when every Real array shares one narrower IEEE float dtype.
            bound_probe = self._bound(args, kwargs)
            real_arr_dtypes: set[np.dtype] = set()
            all_floating = True
            for pname, ann in self.annotations.items():
                if pname == "return" or not (
                    isinstance(ann, _arr.ArrSpec) and _is_real_sort(ann.dtype)
                ):
                    continue
                if pname not in bound_probe:
                    continue
                val = bound_probe[pname]
                buf = val.numpy() if isinstance(val, _arr.Arr) else val
                if not isinstance(buf, np.ndarray):
                    continue
                if buf.dtype.kind != "f":
                    all_floating = False
                    break
                real_arr_dtypes.add(buf.dtype)
            if (
                all_floating
                and len(real_arr_dtypes) == 1
                and next(iter(real_arr_dtypes)).type in (np.float16, np.float32)
            ):
                chosen_dt = next(iter(real_arr_dtypes)).type
                every = {**self._raw_annotations, **self._raw_body_annotations}
                refined = {
                    name: chosen_dt
                    for name, ann in every.items()
                    if name != "return"
                    and _is_refinable_sort(sort := getattr(ann, "dtype", ann))
                    and not _specialize.is_complex_sort(sort)
                }
                if any(
                    _specialize.is_complex_sort(getattr(ann, "dtype", ann))
                    for ann in every.values()
                ):
                    return self.refine_precision(refined)(*args, **kwargs)
                return self.refine_precision(chosen_dt)(*args, **kwargs)
        filled = None
        if self.returns is not None:
            name = _trace.result_name(self.arg_types)
            if name in kwargs:
                kwargs = dict(kwargs)
                filled = kwargs.pop(name)
        value = self._native(args, kwargs)
        if self.returns is not None:
            value = _contract.native_scalar(self.returns, value)
        elif isinstance(value, (_trace._MaskedArr, _trace._MaskedArray)):
            inner = getattr(value, "_array", None)
            if isinstance(inner, _arr.Arr):
                value = inner.numpy()
            elif inner is not None:
                value = inner
        if filled is not None:
            buffer = filled.numpy() if isinstance(filled, _arr.Arr) else filled
            buffer.reshape(-1)[0] = value
        return value

    @property
    def returns(self) -> Any:
        """The sort a rule returns (``-> Real``), or ``None`` for a kernel."""
        if not hasattr(self, "_returns"):
            self._returns = _trace.returned_sort(self.annotations.get("return"))
        return self._returns

    @property
    def _param_scratch(self) -> tuple[str, ...]:
        """Legacy parameters written ``Scratch[...]``."""
        return tuple(
            name
            for name, annotation in self.annotations.items()
            if isinstance(annotation, _arr.ArrSpec) and annotation.scratch
        )

    @property
    def scratch(self) -> tuple[str, ...]:
        """The kernel's local/scratch arrays (body ``x: Arr[...]`` and ``Scratch``)."""
        return (*self._param_scratch, *self.body_annotations)

    def _extract_extra_size_kwargs(
        self, kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Split extra local-only size kwargs (e.g. ``D=4``) from call kwargs."""
        if not kwargs:
            return kwargs, {}
        sig_params = set(inspect.signature(self.fn).parameters)
        extra_keys = [k for k in kwargs if k not in sig_params]
        if not extra_keys:
            return kwargs, {}
        known_sizes: set[str] = set()
        for typ in (*self.arg_types.values(), *self.local_types.values()):
            if isinstance(typ, _term.ArrType):
                known_sizes |= _trace._free_size_names(typ.shape_terms)
        if any(k not in known_sizes for k in extra_keys):
            try:
                known_sizes |= set(self.term.sizes)
            except Exception:  # noqa: BLE001 - untraceable body falls back to Python
                pass
        matched = [k for k in extra_keys if k in known_sizes]
        if not matched:
            return kwargs, {}
        cleaned = dict(kwargs)
        extra_sizes: dict[str, int] = {}
        for k in matched:
            val = cleaned.pop(k)
            if isinstance(val, bool | np.bool_) or not isinstance(
                val, int | np.integer
            ):
                raise TypeError(
                    f"{self.qualname}: size argument {k!r} must be an integer, "
                    f"got {type(val).__name__}"
                )
            ival = int(val)
            if ival < 0:
                raise ValueError(
                    f"{self.qualname}: size argument {k!r} must be non-negative, "
                    f"got {ival}"
                )
            extra_sizes[k] = ival
        return cleaned, extra_sizes

    def _with_scratch(
        self,
        args: tuple,
        kwargs: dict,
        extra_sizes: Mapping[str, int] = (),  # type: ignore[assignment]
    ) -> dict:
        """``kwargs`` with an array made for each scratch parameter not given."""
        scratch = self._param_scratch
        if not scratch:
            return kwargs
        bound = self._bound(args, kwargs)
        missing = [name for name in scratch if name not in bound]
        if not missing:
            return kwargs
        from loopty.ir.contract import resolve_sizes

        param_types = {k: v for k, v in self.arg_types.items() if k not in missing}
        sizes = resolve_sizes(param_types, bound)
        if extra_sizes:
            sizes.update(extra_sizes)
        explicit_offsets = _trace.explicit_ragged_offsets(self.annotations)
        out = dict(kwargs)
        for name in missing:
            typ = self.arg_types[name]
            out[name] = _allocate_scratch_array(
                name, typ, sizes, bound, param_types, explicit_offsets, self.qualname
            )
        return out

    def _native(self, args: tuple, kwargs: dict) -> Any:
        """The native run of the body: the contract, the copies, the call."""
        kwargs, extra_sizes = self._extract_extra_size_kwargs(kwargs)
        kwargs = self._with_scratch(args, kwargs, extra_sizes)
        if self.const_params:
            bound, passed_consts = self._split_call_args(args, kwargs)
            const_vals = {**self._effective_const_values(), **passed_consts}
        else:
            bound = self._bound(args, kwargs)
            const_vals = {}
        explicit_offsets = _trace.explicit_ragged_offsets(self.annotations)
        layout = _term.declared_layout(tuple(self.arg_types.items()), explicit_offsets)
        _contract.check_arguments(
            self.arg_types,
            bound,
            {name: offsets for name, (_, offsets) in layout.items() if offsets},
            writes=self._written_parameters,
            consts=const_vals,
        )

        def call_sizes() -> dict[str, int]:
            resolved = _contract.resolve_sizes(self.arg_types, bound)
            for sname, sval in extra_sizes.items():
                if sname in resolved and resolved[sname] != sval:
                    raise ValueError(
                        f"{self.qualname}: size {sname}={sval} disagrees with "
                        f"argument-inferred {sname}={resolved[sname]}"
                    )
                resolved[sname] = sval
            return resolved

        if "require" in self.fn.__code__.co_names:
            # Before any array is made at these sizes.
            check_size_conditions(
                self.__name__, self._size_conditions(), call_sizes()
            )

        def _code_mentions_subgroup(code: CodeType) -> bool:
            names = set(code.co_names) | set(code.co_freevars)
            if "subgroup_ballot" in names or "subgroup_lane_id" in names:
                return True
            return any(
                isinstance(c, CodeType) and _code_mentions_subgroup(c)
                for c in code.co_consts
            )

        if self.returns is None and _code_mentions_subgroup(self.fn.__code__):
            from loopty.ir.subgroup import uses_subgroup

            if uses_subgroup(self.term):
                from loopty.ir.interpret import interpret

                written = self._written_parameters()
                out = interpret(self.term, bound)
                for pname in written:
                    if pname in out and pname in bound:
                        dst = bound[pname]
                        src_val = out[pname]
                        src_arr = (
                            src_val.numpy()
                            if isinstance(src_val, _arr.Arr)
                            else src_val
                        )
                        if isinstance(dst, _arr.Arr):
                            dst.numpy()[...] = src_arr
                        elif isinstance(dst, np.ndarray):
                            dst[...] = src_arr
                return None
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
                if not (isinstance(value, _arr.Arr) and value.is_ragged):
                    continue
                prepared[name] = value.through(
                    prepared.get(counts) if counts else None,
                    prepared.get(offsets) if offsets else None,
                    name,
                )
            for name, dtype in widened.items():
                if name in prepared:
                    _trace.read_elements_as(prepared[name], dtype)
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
                if not (isinstance(value, _arr.Arr) and value.is_ragged):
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
                    _trace.read_elements_as(keywords[name], dtype)
                elif name in names[: len(positional)]:
                    _trace.read_elements_as(positional[names.index(name)], dtype)
        body_locals: dict[str, Any] = {}
        local_types = self.local_types
        if local_types:
            sizes = call_sizes()
            for sname in self._bare_size_symbols:
                if sname in sizes:
                    body_locals[f"__size__:{sname}"] = int(sizes[sname])
            all_ann = {**self.annotations, **self.body_annotations}
            all_offsets = _trace.explicit_ragged_offsets(all_ann)
            local_layout = _term.declared_layout(
                (*self.arg_types.items(), *local_types.items()), all_offsets
            )
            size_errors = self._body_size_errors
            for lname, ltyp in local_types.items():
                arr = _allocate_scratch_array(
                    lname,
                    ltyp,
                    sizes,
                    bound,
                    self.arg_types,
                    all_offsets,
                    self.qualname,
                    size_errors=size_errors,
                )
                view = self._prepare(arr)
                if (
                    isinstance(view, _arr.Arr)
                    and view.is_ragged
                    and lname in local_layout
                ):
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
                _specialize.push_specialization(self._type_bindings, const_vals),
                _push_body_locals(body_locals),
                sizes_of_call(call_sizes),
            ):
                return exec_fn(*positional, **keywords)
        finally:
            for name, arr_copy in declared.items():
                # A storage copy is of an array the body only reads.
                if (
                    name not in stored and (written is None or name in written)
                    and arr_copy.numpy() is not bound[name].numpy()
                ):
                    bound[name].load(
                        arr_copy.storage, arr_copy.numpy(), arr_copy.domain
                    )

    def _size_conditions(self) -> tuple[Any, ...]:
        """What the body requires of its sizes, or nothing where it has no term."""
        try:
            return self.term.size_conditions
        except Exception:  # noqa: BLE001 - the body's own require() checks it
            return ()

    def _written_parameters(self) -> set[str] | None:
        """The parameters the body writes, from its term, or ``None``."""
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
        """Run the declared binders on arrays constructed over equivalent points."""
        from loopty.ir.contract import resolve_sizes

        out: dict[str, Arr] = {}
        sizes: dict[str, int] | None = None
        for name, typ in self.arg_types.items():
            if not isinstance(typ, _term.ArrType) or typ.domain is None:
                continue
            value = stored.get(name, bound.get(name))
            if not (isinstance(value, _arr.Arr) and value.domain is not None):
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
            out[name] = _arr.Arr._over(fixed, storage, value.stored(storage, fixed))
        return out

    def _storage_copies(
        self, bound: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, np.dtype]]:
        """Copies of the arrays the body only reads, in the dtype of their sort."""
        candidates: dict[str, tuple[Any, np.dtype]] = {}
        for name, typ in self.arg_types.items():
            if not isinstance(typ, _term.ArrType):
                continue
            value = bound.get(name)
            buffer = value.numpy() if isinstance(value, _arr.Arr) else value
            if not isinstance(buffer, np.ndarray):
                continue
            want = _contract.read_storage(typ.dtype, buffer.dtype)
            if want is not None:
                candidates[name] = (value, want)
        if not candidates:
            return {}, {}
        try:
            written = {stmt.assignee.array for stmt in self.term.stmts}
        except Exception:  # noqa: BLE001 - reported by facts(), not by a native run
            return {}, {}
        _contract.written_storage(self.arg_types, bound, written & candidates.keys())
        copies = {
            name: _contract.native_copy(value, want)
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
        """The scalar arguments in the dtype of their sort, where they are not."""
        out: dict[str, Any] = {}
        for name, sort in self.arg_types.items():
            if isinstance(sort, _term.ArrType) or name not in bound:
                continue
            value = _contract.native_scalar(sort, bound[name])
            if value is not bound[name]:
                out[name] = value
        return out

    def _prepare(self, value: Any) -> Any:
        """One argument, as the body needs to see it: the native view of it."""
        if isinstance(value, np.ndarray) and not isinstance(value, _arr.Arr):
            value = _arr.Arr(value)
        return _trace.mask_writes(value)

    # }}}

    def compile(
        self,
        target: str = "c",
        *,
        preset: Any = "cpu_fast",
        cache: bool = True,
        **overrides: Any,
    ) -> Any:
        """Schedule and compile this kernel (defaulting to zero-``loopy`` cached C99).

        Applies ``preset`` (default ``"cpu_fast"`` for ``target="c"``; pass
        ``preset=None`` for an identity schedule, or ``"aot_native"`` /
        ``"aot_wasm"`` / ``"cpu_tensor_sweep"`` / ``"cpu_recurrence"`` /
        ``"gpu_opencl"`` / ``"gpu_cuda"``) and compiles via
        :meth:`loopty.Schedule.compile`.
        """
        from loopty.schedule.schedule import Schedule

        init_target = (
            "c" if target in ("aot_native", "aot_wasm") else target
        )
        eff_preset = preset
        if target in ("aot_native", "aot_wasm") and preset == "cpu_fast":
            eff_preset = target
        elif target == "opencl" and preset == "cpu_fast":
            eff_preset = "gpu_opencl"
        elif target == "cuda" and preset == "cpu_fast":
            eff_preset = "gpu_cuda"
        sched = Schedule(
            self,
            target=init_target,
            strict_soundness=overrides.get("strict_soundness"),
        )
        return sched.compile(
            target=target,
            preset=eff_preset,
            cache=cache,
            **overrides,
        )

    def compile_c(
        self,
        schedule: Callable[[Schedule], Schedule] | None = None,
        *,
        kept_only: bool = False,
        **options: Any,
    ) -> NativeCKernel:
        """Compile the kernel for the host's processor, starting fast the next time.

        ``schedule`` is a function that takes the kernel's schedule and returns
        the one to build; without it the loops run as written::

            fast = smooth.compile_c()
            fast = smooth.compile_c(lambda s: s.tile(smooth.i, smooth.j, 64, 64))

        The first process checks and compiles. A later process that gives the
        same kernel and the same schedule loads the result, and neither traces
        nor checks again. The key covers the kernel's source, the functions and
        constants it uses, the schedule's function, the options, and the
        versions of loopty and its dependencies; when any of them changes, or
        when one cannot be read, the kernel is checked again. ``fast.startup``
        says which of the two happened, and why.

        When ``kept_only=True``, only the kept kernel is loaded; if none is
        available, :class:`~loopty.NotKept` is raised immediately with the
        reason ``startup`` would have given, without tracing, checking, or
        compiling anything.

        ``options`` are those of :meth:`loopty.Schedule.compile_c`.
        """
        from loopty.backends.native_c import compile_kernel

        return compile_kernel(self, schedule, options, kept_only=kept_only)

    def kept_c(
        self,
        schedule: Callable[[Schedule], Schedule] | None = None,
        **options: Any,
    ) -> NativeCKernel | None:
        """Return the kept compiled kernel if available, or ``None``.

        Computes the exact same cache key as :meth:`compile_c` and loads the
        kept shared library and checked metadata without tracing, checking, or
        compiling. Returns ``None`` whenever
        ``compile_c(schedule=schedule, kept_only=True, **options)`` would raise
        :class:`~loopty.NotKept`.
        """
        from loopty.backends.native_c import NotKept

        try:
            return self.compile_c(schedule=schedule, kept_only=True, **options)
        except NotKept:
            return None

    # {{{ anchors, callees, and unified internal LIR lowering

    @property
    def anchors(self) -> Any:
        """Explicit ``with region(...)`` and ``# @label:`` anchors in this kernel."""
        if self._anchors_cache is None:
            from loopty.ir.anchors import extract_source_anchors

            self._anchors_cache = extract_source_anchors(self)
        return self._anchors_cache

    @property
    def requires_lir_frontend(self) -> bool:
        """Whether this kernel uses non-affine LIR constructs (while/ragged/carry)."""
        from loopty.ir.lir_frontend import kernel_requires_lir_frontend

        return kernel_requires_lir_frontend(self)

    def to_lir(self) -> Any:
        """Lower this ``@kernel`` directly to internal ``LIRLoweredKernel``."""
        if self._lir_lowered_cache is None:
            from loopty.ir.lir_frontend import lower_kernel_ast_to_lir

            self._lir_lowered_cache = lower_kernel_ast_to_lir(self)
        return self._lir_lowered_cache

    def callees(self) -> tuple[Kernel, ...]:
        """Sub-``@kernel``s referenced by this kernel's body (transitively)."""
        out: list[Kernel] = []
        seen = {id(self)}

        def visit(knl: Kernel) -> None:
            globals_ = getattr(knl.fn, "__globals__", {})
            candidates: list[Any] = [
                globals_.get(name) for name in knl.fn.__code__.co_names
            ]
            for cell in knl.fn.__closure__ or ():
                try:
                    candidates.append(cell.cell_contents)
                except ValueError:
                    pass
            for value in candidates:
                if isinstance(value, Kernel) and id(value) not in seen:
                    seen.add(id(value))
                    out.append(value)
                    visit(value)

        visit(self)
        return tuple(out)

    # }}}

    # {{{ the term

    def _traced(self) -> Term:
        self._first_read()
        params = (*self.arg_types.items(), *self.local_types.items())
        found = _term.free_name_sorts(params)
        if found:
            raise _trace.TraceError(
                _term.free_name_sorts_message(self.qualname, params, found)
            )
        effective_consts = self._effective_const_values()
        effective_types = {
            dt: self._type_bindings.get(dt, dt.default) for dt in self.type_params
        }
        with _specialize.push_specialization(effective_types, effective_consts):
            traced = _trace.trace(self, self.annotations, const_values=effective_consts)
            if self._accum_dtype is not None:
                traced = _rewrite_term_accum_dtype(traced, self._accum_dtype)
        return traced

    # }}}

    def facts(self) -> tuple[Fact, ...]:
        """The obligations this kernel owes, from the typing rules."""
        known = self._facts
        if known is not None:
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
        self._facts = known = (
            *self._applied(term, self._decided(term, tested)), faithful
        )
        return known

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

    def batch(
        self,
        axis_name: str,
        size_sym: Any,
        *,
        layout: str = "trailing",
        shared_arrays: Iterable[Any] | None = None,
    ) -> Any:
        """This kernel for ``size_sym`` right-hand sides at once.

        The arrays in ``shared_arrays`` keep their shape, and every other one gets
        the axis ``axis_name``, last or, with ``layout="leading"``, first. Without
        ``shared_arrays`` the index arrays, the row lengths and the operators are
        shared, and ``shared_arrays`` of the result says which those are.
        """
        from loopty.schedule.batch_lift import batch_kernel

        return batch_kernel(
            self,
            axis_name,
            size_sym,
            layout=layout,
            shared_arrays=shared_arrays,
        )

    def __repr__(self) -> str:
        return f"<kernel {self.__name__} at {self.where}>"


class Program(_Decorated):
    """A sequence of kernel calls: run natively, traced, lowered as one kernel."""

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
            label, suffix = _specialize.format_specialization(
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
                for dt in _specialize.extract_type_params(raw):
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
        return _specialize.extract_const_params(self.fn, raw)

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
            if isinstance(ann, _specialize.DType):
                out[pname] = ann
            elif isinstance(ann, _arr.ArrSpec) and isinstance(
                ann.dtype, _specialize.DType
            ):
                out[pname] = ann.dtype
        if self.type_params:
            from loopty.ir.compose import record_program_param_dtypes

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
                raise _trace.TraceError(
                    f"{self.qualname}: Const parameter {name} has no default; "
                    f"bind it with .specialize({name}=...)"
                )
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the body natively; its kernel calls run natively too."""
        tracer = _trace.current_tracer()
        recorder = _compose.current_recorder()
        if recorder is not None:
            return recorder.nested(self, args, kwargs)
        if tracer is not None:
            raise _trace.TraceError(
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
            active_types, _ = _specialize.active_specialization()
            inferred = _specialize.infer_type_bindings(
                self.unbound_type_params,
                self._param_dtypes,
                bound_for_infer,
                active_types=active_types,
            )
            effective_types.update(inferred)
        with _specialize.push_specialization(effective_types, effective_consts):
            return self.fn(*call_args, **call_kwargs)

    def _traced(self) -> Term:
        """Run the body against placeholders and compose the calls it makes."""
        effective_consts = self._effective_const_values()
        with _specialize.push_specialization(self._type_bindings, effective_consts):
            return _compose.trace_program(self)

    def callees(self) -> tuple[Kernel, ...]:
        """The kernels this program's body names, and those of the programs it names."""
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
        """The restatements, the requirements, then the ``trace-faithful`` fact."""
        known = self._facts
        if known is not None:
            return known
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
            out.extend(self._postcondition(term, observed or []))
            out.append(faithful)
        self._facts = known = tuple(out)
        return known

    def _postcondition(self, term: Term, observed: list[Any]) -> list[Fact]:
        """The program's postcondition: tested on its runs, decided or stated for Lean.
        """
        import dataclasses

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

    def __repr__(self) -> str:
        return f"<program {self.__name__} at {self.where}>"


class KernelTheory:
    """The theory loopty registers with lanky, under ``lanky.theories``."""

    name = "kernel"

    _instance: KernelTheory | None = None

    def __new__(cls) -> KernelTheory:
        """One theory per process, so that registering twice is detectable."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __call__(self, obj: Any, /) -> Kernel:
        """Decorate ``obj``; the same thing :func:`kernel` does."""
        return _lanky_plugins.registry.register_object(Kernel(obj))

    def facts(self, obj: Any, /) -> tuple:
        """The facts of a kernel or program, schedules' last, a layout or a claim."""
        if isinstance(obj, Kernel | Program):
            own = obj.facts()
            casts = schedule_facts(obj, {fact.id for fact in own})
            taken = {fact.id for fact in (*own, *casts)}
            return (*own, *casts, *cited_claim_facts(obj, taken))
        from loopty.ir.layout import Layout, SameLayout
        from loopty.verify.tested import Tested
        from loopty.verify.upstream import Upstream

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
    """
    namespace = getattr(obj.fn, "__globals__", None) or {}
    return _cast_facts(
        ((source, schedule) for source, schedule in _public_schedules(namespace)
         if source is obj),
        {(id(obj), fact_id) for fact_id in taken},
    )


def cited_claim_facts(obj: Kernel | Program, taken: set[str] = frozenset()) -> tuple:
    """The rows of each claim of another module a schedule of ``obj`` rewrites by."""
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
        # the library fact(s) a derivation step's row applies
        # (loopty.schedule.streaming)
        from loopty.schedule.streaming import cited_facts_for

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
    """Put the kernel theory in lanky's registry, once."""
    if not any(theory is kernel_theory for theory in _lanky_plugins.registry.theories):
        _lanky_plugins.registry.register_theory(kernel_theory)
    return kernel_theory


@overload
def kernel(fn: Callable[..., Any], /, *, uses: Any = ()) -> Kernel: ...


@overload
def kernel(
    fn: None = None, /, *, uses: Any = ()
) -> Callable[[Callable[..., Any]], Kernel]: ...


def kernel(fn: Any = None, /, *, uses: Any = ()) -> Any:
    """Decorate ``fn`` as a loopty kernel and register it with lanky."""
    ensure_registered()
    if fn is None:
        theorems = _theorems(uses, "the kernel")

        def decorate(function: Any) -> Kernel:
            locals_map = _capture_annotation_locals(function, sys._getframe(1))
            return _lanky_plugins.registry.register_object(
                Kernel(function, uses=theorems, _annotation_locals=locals_map)
            )

        return decorate
    if not callable(fn) or getattr(fn, "__code__", None) is None:
        raise TypeError(
            f"@kernel decorates a function, and was given {fn!r}; the claims a "
            "kernel cites go in uses=[...]"
        )
    locals_map = _capture_annotation_locals(fn, sys._getframe(1))
    return _lanky_plugins.registry.register_object(
        Kernel(fn, uses=uses, _annotation_locals=locals_map)
    )


def program(fn: Any = None, /, *, uses: Any = ()) -> Any:
    """Decorate ``fn`` as a sequence of kernel calls and register it."""
    ensure_registered()
    if fn is None:
        theorems = _theorems(uses, "the program")

        def decorate(function: Any) -> Program:
            locals_map = _capture_annotation_locals(function, sys._getframe(1))
            return _lanky_plugins.registry.register_object(
                Program(function, uses=theorems, _annotation_locals=locals_map)
            )

        return decorate
    if not callable(fn) or getattr(fn, "__code__", None) is None:
        raise TypeError(
            f"@program decorates a function, and was given {fn!r}; the claims "
            "a program cites go in uses=[...]"
        )
    locals_map = _capture_annotation_locals(fn, sys._getframe(1))
    return _lanky_plugins.registry.register_object(
        Program(fn, uses=uses, _annotation_locals=locals_map)
    )


def _theorems(uses: Any, owner: str) -> tuple[Any, ...]:
    """The theorems a ``uses=`` argument names, checked to be statements."""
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
    """Warn of a loop or a parameter named like an attribute of the API."""
    from loopty.ir.handles import warn_shadowed

    warn_shadowed(obj)


def _where_of(frame: Any) -> str:
    """``file:line`` of a frame."""
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"
