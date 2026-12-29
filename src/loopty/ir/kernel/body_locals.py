"""Body-level local array declarations (``name: Arr[...]``) and AST rewriting."""

from __future__ import annotations

import ast
import contextlib
import contextvars
import copy
import dataclasses
import inspect
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from types import FunctionType
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.kernel.annotations import _annotation_view, _quiet_hashes
from loopty.ir.kernel.facts import _verify_substitute

if TYPE_CHECKING:
    import numpy as np

    from loopty.ir.arr import Arr, ArrSpec
    from loopty.ir.term import ArrType
else:
    np: Any = _lazy_module("numpy", globals(), "np")

_arr: Any = _lazy_module("loopty.ir.arr", globals(), "_arr")
_domain: Any = _lazy_module("loopty.ir.domain", globals(), "_domain")
_idx: Any = _lazy_module("loopty.ir.idx", globals(), "_idx")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_trace: Any = _lazy_module("loopty.ir.trace", globals(), "_trace")
_lanky_terms: Any = _lazy_module("lanky.terms", globals(), "_lanky_terms")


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
    for raw_line, dedented_line in zip(
        lines, dedented.splitlines(keepends=True), strict=False
    ):
        if raw_line.strip():
            indent = len(raw_line) - len(dedented_line)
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


def _annotation_uses_arr(
    node: ast.expr, namespace: Mapping[str, Any]
) -> bool:
    """Whether ``node`` syntactically references ``Arr``."""
    if isinstance(node, ast.Name) and isinstance(namespace.get(node.id), _arr.ArrSpec):
        return True
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            base_name = child.value.id
            if base_name == "Arr" or namespace.get(base_name) is _arr.Arr:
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
            if _annotation_uses_arr(stmt.annotation, merged_ns):
                raise _trace.TraceError(
                    f"in {qualname}: failed to evaluate local array annotation "
                    f"`{name}: {expr_str}`: {exc}"
                ) from exc
            continue
        except Exception:
            if _annotation_uses_arr(stmt.annotation, merged_ns):
                raise
            continue
        val = _arr.normalize_annotation(evaluated.get(name))
        if not isinstance(val, _arr.ArrSpec):
            if (
                isinstance(val, SUBSCRIPT_TYPES)
                and isinstance(val.aggregate, VAR_TYPES)
                and val.aggregate.name == "Arr"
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
                isinstance(bound, VAR_TYPES)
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
    if isinstance(expr, VAR_TYPES) and expr.name in mapping:
        return mapping[expr.name]
    if isinstance(expr, EXPR_NODE_TYPES):
        return _verify_substitute(expr, mapping)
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
        elif isinstance(axis, EXPR_NODE_TYPES):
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
        elif isinstance(axis, EXPR_NODE_TYPES):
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
