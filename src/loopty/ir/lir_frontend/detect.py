# SPDX-License-Identifier: MIT
"""Structural detection and safe-by-default polyhedral checks for ``@kernel``."""

from __future__ import annotations

import ast
import inspect
import textwrap
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.ir.anchors import SourceAnchors, extract_source_anchors
from loopty.ir.lir import LIRKernel


@dataclass(frozen=True)
class LIRLoweredKernel:
    """Result of lowering a ``@kernel`` directly to internal LIR."""

    kernel: LIRKernel
    callees: tuple[LIRKernel, ...] = ()
    anchors: SourceAnchors = SourceAnchors()
    stage_callees: tuple[tuple[str, str], ...] = ()
    body_locals: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Quick Structural Detector: Does a @kernel Need Direct LIR Lowering?
# ---------------------------------------------------------------------------


_FUNC_AST_CACHE: weakref.WeakKeyDictionary[
    Any, tuple[ast.FunctionDef, SourceAnchors, str] | None
] = weakref.WeakKeyDictionary()


def _get_func_ast_and_anchors(
    kernel_obj: Any,
) -> tuple[ast.FunctionDef, SourceAnchors, str] | None:
    fn = getattr(kernel_obj, "fn", kernel_obj)
    try:
        if fn in _FUNC_AST_CACHE:
            return _FUNC_AST_CACHE[fn]
    except TypeError:
        fn_cacheable = False
    else:
        fn_cacheable = True
    try:
        lines, start_lineno = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        if fn_cacheable:
            _FUNC_AST_CACHE[fn] = None
        return None
    raw = "".join(lines)
    dedented = textwrap.dedent(raw)
    try:
        tree = ast.parse(dedented)
    except (SyntaxError, IndentationError):
        if fn_cacheable:
            _FUNC_AST_CACHE[fn] = None
        return None
    if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
        if fn_cacheable:
            _FUNC_AST_CACHE[fn] = None
        return None
    anchors = extract_source_anchors(dedented, start_lineno=start_lineno)
    result = (tree.body[0], anchors, dedented)
    if fn_cacheable:
        _FUNC_AST_CACHE[fn] = result
    return result


def _format_non_polyhedral_error(
    *,
    construct: str,
    headline: str,
    detail: str,
    kernel_name: str,
    filename: str,
    lineno: int,
    snippet: str = "",
) -> Any:
    """Format a Rust-style diagnostic :class:`NonPolyhedralError`."""
    from loopty.ir.trace.messages import NonPolyhedralError

    short_file = filename.rsplit("/", 1)[-1] if filename else "<unknown>"
    where = f"{short_file}:{lineno}"
    lines = [
        f"error[non-polyhedral]: {headline}",
        f"  --> {where} in `{kernel_name}`",
        "   |",
    ]
    if snippet:
        lines.append(f"   |   {snippet}")
    lines.append(f"   |   {detail}")
    lines.append("   |")
    lines.append(
        "note: plain `@kernel` stays strictly inside the ISL-decidable "
        "quasi-affine (Presburger) fragment lowered by `loopy`."
    )
    lines.append(
        f"help: opt in explicitly with `@kernel(non_polyhedral=True)` on "
        f"`{kernel_name}` (and keep inner affine work in plain `@kernel` helpers)."
    )
    return NonPolyhedralError(
        "\n".join(lines),
        construct=construct,
        kernel_name=kernel_name,
        where=where,
        lineno=lineno,
    )


def _classify_untyped_array_params(
    kernel_obj: Any, func_node: ast.FunctionDef
) -> tuple[set[str], set[str]]:
    """Return ``(all_array_names, untyped_index_array_names)`` for a kernel.

    An array is classified as a typed bounded index array (allowed in plain
    ``@kernel``) when its element sort is ``Fin[...]`` or ``Distinct[...]``;
    arrays with unbounded integer element sorts (``Int``, ``Nat``, ``int64``,
    ``int32``, ``int8``, etc.) are placed in ``untyped_index_array_names``.
    """
    from lanky.prelude import FinType

    from loopty.ir.arr import ArrSpec
    from loopty.ir.term import ArrType

    all_arrays: set[str] = set()
    untyped_arrays: set[str] = set()

    def _inspect_ann(name: str, ann: Any) -> None:
        if isinstance(ann, (ArrSpec, ArrType)):
            all_arrays.add(name)
            elem = getattr(ann, "dtype", None)
            if not isinstance(elem, FinType):
                untyped_arrays.add(name)

    anns: dict[str, Any] = {}
    try:
        raw_anns = getattr(kernel_obj, "annotations", None)
        if isinstance(raw_anns, Mapping):
            anns.update(raw_anns)
    except Exception:  # noqa: BLE001
        pass
    try:
        body_anns = getattr(kernel_obj, "body_annotations", None)
        if isinstance(body_anns, Mapping):
            anns.update(body_anns)
    except Exception:  # noqa: BLE001
        pass

    for pname, ann in anns.items():
        if pname != "return":
            _inspect_ann(pname, ann)

    # Fallback AST scan for local `name: Arr[...]` or generic/unspecialized params
    # when annotations were not yet evaluated.
    if not all_arrays:
        for arg in func_node.args.args:
            if arg.annotation is None:
                continue
            ann_str = ast.unparse(arg.annotation)
            if ann_str.startswith("Arr[") or "Arr[" in ann_str:
                all_arrays.add(arg.arg)
                tail = ann_str.rsplit(",", 1)[-1]
                if "Fin[" not in tail and "Distinct[" not in tail:
                    untyped_arrays.add(arg.arg)
        for st in func_node.body:
            if (
                isinstance(st, ast.AnnAssign)
                and st.value is None
                and isinstance(st.target, ast.Name)
            ):
                ann_str = ast.unparse(st.annotation)
                if ann_str.startswith("Arr[") or "Arr[" in ann_str:
                    all_arrays.add(st.target.id)
                    tail = ann_str.rsplit(",", 1)[-1]
                    if "Fin[" not in tail and "Distinct[" not in tail:
                        untyped_arrays.add(st.target.id)

    return all_arrays, untyped_arrays


def _is_non_data_subscript(sub: ast.Subscript) -> bool:
    """Whether ``sub`` is a type/domain/shape subscript rather than an array read."""
    if isinstance(sub.value, ast.Name) and sub.value.id in (
        "Arr",
        "Fin",
        "Where",
        "Sigma",
        "Ragged",
        "Distinct",
        "Const",
        "Annotated",
    ):
        return True
    if isinstance(sub.value, ast.Attribute) and sub.value.attr in ("dom", "shape"):
        return True
    return False


def _first_loop_carried_scalar_line(
    func_node: ast.FunctionDef,
) -> tuple[str, int] | None:
    """Return ``(var_name, rel_lineno)`` for the first loop-carried scalar mutation."""
    outer_assigned: set[str] = set()

    def _target_names(target: ast.AST) -> set[str]:
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            out: set[str] = set()
            for elt in target.elts:
                out.update(_target_names(elt))
            return out
        return set()

    def _scan_loop(
        stmts: Sequence[ast.stmt], visible_scalars: set[str]
    ) -> tuple[str, int] | None:
        inner_scalars = set(visible_scalars)
        for st in stmts:
            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    names = _target_names(tgt)
                    overlap = sorted(names & visible_scalars)
                    if overlap:
                        return overlap[0], int(getattr(st, "lineno", 1) or 1)
                    inner_scalars.update(names)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name) and st.target.id in visible_scalars:
                    return st.target.id, int(getattr(st, "lineno", 1) or 1)
            elif isinstance(st, (ast.For, ast.While)):
                hit = _scan_loop(st.body, inner_scalars)
                if hit is not None:
                    return hit
            elif isinstance(st, ast.If):
                hit = _scan_loop(st.body, visible_scalars) or _scan_loop(
                    st.orelse, visible_scalars
                )
                if hit is not None:
                    return hit
            elif isinstance(st, ast.With):
                hit = _scan_loop(st.body, visible_scalars)
                if hit is not None:
                    return hit
        return None

    for st in func_node.body:
        if isinstance(st, ast.Assign):
            for tgt in st.targets:
                outer_assigned.update(_target_names(tgt))
        elif isinstance(st, (ast.For, ast.While)):
            hit = _scan_loop(st.body, outer_assigned)
            if hit is not None:
                return hit
        elif isinstance(st, ast.If):
            hit = _scan_loop(st.body, outer_assigned) or _scan_loop(
                st.orelse, outer_assigned
            )
            if hit is not None:
                return hit
        elif isinstance(st, ast.With):
            hit = _scan_loop(st.body, outer_assigned)
            if hit is not None:
                return hit
    return None


def check_non_polyhedral_constructs(kernel_obj: Any) -> None:
    """Enforce the safe-by-default strictly polyhedral contract on ``@kernel``.

    When ``kernel_obj.non_polyhedral`` is ``True``, this check is a no-op.
    Otherwise, raises :class:`~loopty.ir.trace.NonPolyhedralError` on any
    genuinely non-polyhedral construct:

    1. ``while`` loops (data-dependent trip count)
    2. Data-dependent CSR/ragged loop bounds (``range(rowptr[i], rowptr[i+1])``)
    3. Indirect data-dependent array indexing (``a[idx[i]]`` with untyped index)
    4. Loop-carried scalar recurrences outside ``.dom`` kernels
    5. Calling a ``@kernel(non_polyhedral=True)`` callee without opting in
    """
    if getattr(kernel_obj, "non_polyhedral", False):
        return

    fn = getattr(kernel_obj, "fn", kernel_obj)
    kname = getattr(kernel_obj, "__name__", getattr(fn, "__name__", "<kernel>"))
    filename = getattr(getattr(fn, "__code__", None), "co_filename", "<unknown>")
    parsed = _get_func_ast_and_anchors(kernel_obj)
    ns = _resolve_closure_and_globals(fn)

    if parsed is None:
        # Still check direct callees even when source is unavailable.
        callees_fn = getattr(kernel_obj, "callees", None)
        if callable(callees_fn):
            for callee in callees_fn():
                if getattr(callee, "non_polyhedral", False):
                    raise _format_non_polyhedral_error(
                        construct="non_polyhedral_callee",
                        headline=(
                            f"calling `@kernel(non_polyhedral=True)` callee "
                            f"`{callee.__name__}` requires explicit opt-in"
                        ),
                        detail=(
                            f"`{kname}` calls non-polyhedral kernel "
                            f"`{callee.__name__}` without "
                            "`@kernel(non_polyhedral=True)`"
                        ),
                        kernel_name=kname,
                        filename=filename,
                        lineno=int(getattr(kernel_obj, "line", 1) or 1),
                    )
        return

    func_node, anchors, _src = parsed
    base_line = anchors.source_start_lineno

    def _file_line(node: ast.AST) -> int:
        rel = int(getattr(node, "lineno", 1) or 1)
        return base_line + rel - 1

    # 1. Check calls to `@kernel(non_polyhedral=True)` callees.
    def _resolve_callee(func_expr: ast.AST) -> Any | None:
        obj: Any = None
        if isinstance(func_expr, ast.Name):
            obj = ns.get(func_expr.id)
        elif isinstance(func_expr, ast.Attribute) and isinstance(
            func_expr.value, ast.Name
        ):
            base = ns.get(func_expr.value.id)
            if base is not None:
                obj = getattr(base, func_expr.attr, None)
        if obj is not None and type(obj).__name__ == "Kernel" and hasattr(obj, "fn"):
            return obj
        return None

    for stmt in func_node.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                callee = _resolve_callee(node.func)
                if callee is not None and getattr(callee, "non_polyhedral", False):
                    ln = _file_line(node)
                    raise _format_non_polyhedral_error(
                        construct="non_polyhedral_callee",
                        headline=(
                            f"calling `@kernel(non_polyhedral=True)` callee "
                            f"`{callee.__name__}` requires explicit opt-in"
                        ),
                        detail=(
                            f"call to non-polyhedral kernel `{callee.__name__}` "
                            f"at {filename.rsplit('/', 1)[-1]}:{ln}"
                        ),
                        kernel_name=kname,
                        filename=filename,
                        lineno=ln,
                        snippet=ast.unparse(node),
                    )
                fobj: Any = None
                if isinstance(node.func, ast.Name):
                    fobj = ns.get(node.func.id)
                elif isinstance(node.func, ast.Attribute) and isinstance(
                    node.func.value, ast.Name
                ):
                    base = ns.get(node.func.value.id)
                    if base is not None:
                        fobj = (
                            base
                            if node.func.attr == "call"
                            and type(base).__name__ == "ForeignFunc"
                            else getattr(base, node.func.attr, None)
                        )
                if fobj is not None and type(fobj).__name__ == "ForeignFunc":
                    ln = _file_line(node)
                    raise _format_non_polyhedral_error(
                        construct="foreign_ffi_call",
                        headline=(
                            f"calling `@foreign` routine `{fobj.symbol}` "
                            "requires `@kernel(non_polyhedral=True)` opt-in"
                        ),
                        detail=(
                            f"external FFI call `{fobj.symbol}` at "
                            f"{filename.rsplit('/', 1)[-1]}:{ln} is outside ISL"
                        ),
                        kernel_name=kname,
                        filename=filename,
                        lineno=ln,
                        snippet=ast.unparse(node),
                    )
                csr_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (
                        node.func.attr if isinstance(node.func, ast.Attribute) else None
                    )
                )
                if csr_name in ("csr_find", "csr_segment_for"):
                    ln = _file_line(node)
                    raise _format_non_polyhedral_error(
                        construct=csr_name,
                        headline=(
                            f"`{csr_name}` ragged/CSR helper is outside the "
                            "quasi-affine (Presburger) fragment"
                        ),
                        detail=(
                            f"`{csr_name}` at {filename.rsplit('/', 1)[-1]}:{ln} "
                            "requires LIR lowering"
                        ),
                        kernel_name=kname,
                        filename=filename,
                        lineno=ln,
                        snippet=ast.unparse(node),
                    )

    # 2. Check for `while` loops, `break`, `continue`, and `local_scratch`.
    for stmt in func_node.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.While):
                ln = _file_line(node)
                short_file = filename.rsplit("/", 1)[-1]
                raise _format_non_polyhedral_error(
                    construct="while",
                    headline=(
                        "`while` loop is outside the quasi-affine (Presburger) fragment"
                    ),
                    detail=(
                        f"the while loop at {short_file}:{ln} has a data-dependent "
                        "trip count that ISL cannot bound statically"
                    ),
                    kernel_name=kname,
                    filename=filename,
                    lineno=ln,
                    snippet=f"while {ast.unparse(node.test)}:",
                )
            if isinstance(node, (ast.Break, ast.Continue)):
                kw_name = "break" if isinstance(node, ast.Break) else "continue"
                ln = _file_line(node)
                short_file = filename.rsplit("/", 1)[-1]
                raise _format_non_polyhedral_error(
                    construct=kw_name,
                    headline=(
                        f"`{kw_name}` control flow is outside the quasi-affine "
                        "(Presburger) fragment"
                    ),
                    detail=(
                        f"`{kw_name}` at {short_file}:{ln} requires LIR lowering"
                    ),
                    kernel_name=kname,
                    filename=filename,
                    lineno=ln,
                    snippet=kw_name,
                )

    all_arrays, untyped_arrays = _classify_untyped_array_params(kernel_obj, func_node)

    # Collect local variables derived from reading an array element (excluding
    # `.dom[...].size` and `.shape[...]`), distinguishing untyped index reads.
    array_derived_vars: dict[str, str] = {}
    untyped_derived_vars: dict[str, str] = {}

    def _expr_reads_array(expr: ast.AST, *, untyped_only: bool) -> str | None:
        pool = untyped_arrays if untyped_only else all_arrays
        derived = untyped_derived_vars if untyped_only else array_derived_vars
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Subscript) and not _is_non_data_subscript(sub):
                if isinstance(sub.value, ast.Name) and sub.value.id in pool:
                    return ast.unparse(sub)
            elif isinstance(sub, ast.Name) and sub.id in derived:
                return derived[sub.id]
        return None

    def _body_stmts_walk(stmts: Sequence[ast.stmt]) -> None:
        for st in stmts:
            # Skip bare `tmp: Arr[...]` declarations.
            if isinstance(st, ast.AnnAssign) and st.value is None:
                continue

            # Track `var = arr[...]` or `var = expr_using_arr_read`.
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                tname = st.targets[0].id
                # Ignore `.dom[...].size` (Loopty's typed ragged row length).
                is_dom_size = (
                    isinstance(st.value, ast.Attribute)
                    and st.value.attr == "size"
                    and isinstance(st.value.value, ast.Subscript)
                    and isinstance(st.value.value.value, ast.Attribute)
                    and st.value.value.value.attr == "dom"
                )
                if not is_dom_size:
                    src_any = _expr_reads_array(st.value, untyped_only=False)
                    if src_any is not None:
                        array_derived_vars[tname] = src_any
                    src_untyped = _expr_reads_array(st.value, untyped_only=True)
                    if src_untyped is not None:
                        untyped_derived_vars[tname] = src_untyped

            # 3. Check data-dependent CSR/ragged loop bounds in `for ... in range(...)`
            #    or `for ... in Fin[...]`.
            if isinstance(st, ast.For):
                bound_exprs: list[ast.AST] = []
                if (
                    isinstance(st.iter, ast.Call)
                    and isinstance(st.iter.func, ast.Name)
                    and st.iter.func.id == "range"
                ):
                    bound_exprs.extend(st.iter.args)
                elif (
                    isinstance(st.iter, ast.Subscript)
                    and isinstance(st.iter.value, ast.Name)
                    and st.iter.value.id == "Fin"
                ):
                    bound_exprs.append(st.iter.slice)

                for bexpr in bound_exprs:
                    bad_src = _expr_reads_array(bexpr, untyped_only=False)
                    if bad_src is not None:
                        ln = _file_line(st)
                        raise _format_non_polyhedral_error(
                            construct="ragged_bound",
                            headline=(
                                "data-dependent CSR/ragged loop bound is outside "
                                "the quasi-affine (Presburger) fragment"
                            ),
                            detail=(
                                f"loop bound `{ast.unparse(bexpr)}` depends on "
                                f"array data (`{bad_src}`), not a static affine bound"
                            ),
                            kernel_name=kname,
                            filename=filename,
                            lineno=ln,
                            snippet=(
                                f"for {ast.unparse(st.target)} in "
                                f"{ast.unparse(st.iter)}:"
                            ),
                        )

            # 4. Check indirect data-dependent array indexing `a[idx[i]]` on
            #    expressions inside this statement (not recursing into child blocks
            #    before checking the statement header/expressions).
            expr_roots: list[ast.AST] = []
            if isinstance(st, ast.Assign):
                expr_roots.extend(st.targets)
                expr_roots.append(st.value)
            elif isinstance(st, ast.AugAssign):
                expr_roots.append(st.target)
                expr_roots.append(st.value)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                expr_roots.append(st.target)
                expr_roots.append(st.value)
            elif isinstance(st, ast.Expr):
                expr_roots.append(st.value)
            elif isinstance(st, ast.Return) and st.value is not None:
                expr_roots.append(st.value)
            elif isinstance(st, ast.If):
                expr_roots.append(st.test)

            for root in expr_roots:
                for node in ast.walk(root):
                    if not isinstance(node, ast.Subscript):
                        continue
                    if _is_non_data_subscript(node):
                        continue
                    if not (
                        isinstance(node.value, ast.Name)
                        and node.value.id in all_arrays
                    ):
                        continue
                    bad_idx = _expr_reads_array(node.slice, untyped_only=True)
                    if bad_idx is not None:
                        ln = _file_line(node)
                        raise _format_non_polyhedral_error(
                            construct="indirect_index",
                            headline=(
                                "indirect data-dependent array index is outside "
                                "the quasi-affine (Presburger) fragment"
                            ),
                            detail=(
                                f"subscript `{ast.unparse(node)}` indexes array "
                                f"`{node.value.id}` through data-dependent value "
                                f"`{bad_idx}` (not an affine index or bounded Fin[...])"
                            ),
                            kernel_name=kname,
                            filename=filename,
                            lineno=ln,
                            snippet=ast.unparse(node),
                        )

            # Recurse into nested statement blocks.
            if isinstance(st, (ast.For, ast.With)):
                _body_stmts_walk(st.body)
                if isinstance(st, ast.For) and st.orelse:
                    _body_stmts_walk(st.orelse)
            elif isinstance(st, ast.If):
                _body_stmts_walk(st.body)
                if st.orelse:
                    _body_stmts_walk(st.orelse)

    _body_stmts_walk(func_node.body)

    # 5. Loop-carried scalar recurrences in non-`.dom` kernels (which would
    #    otherwise require the LIR frontend).
    uses_dom = any(
        isinstance(n, ast.For)
        and isinstance(
            n.iter.value if isinstance(n.iter, ast.Subscript) else n.iter,
            ast.Attribute,
        )
        and (
            n.iter.value if isinstance(n.iter, ast.Subscript) else n.iter
        ).attr
        == "dom"
        for n in ast.walk(func_node)
    )
    if not uses_dom:
        carry = _first_loop_carried_scalar_line(func_node)
        if carry is not None:
            vname, rel_ln = carry
            ln = base_line + rel_ln - 1
            raise _format_non_polyhedral_error(
                construct="loop_carried_scalar",
                headline=(
                    "loop-carried scalar recurrence requires explicit "
                    "`@kernel(non_polyhedral=True)` opt-in"
                ),
                detail=(
                    f"scalar `{vname}` is mutated across loop iterations at "
                    f"{filename.rsplit('/', 1)[-1]}:{ln}, requiring LIR lowering"
                ),
                kernel_name=kname,
                filename=filename,
                lineno=ln,
            )


def _resolve_closure_and_globals(fn: Any) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    g = getattr(fn, "__globals__", None)
    if isinstance(g, Mapping):
        ns.update(g)
    freevars = getattr(getattr(fn, "__code__", None), "co_freevars", ())
    closure = getattr(fn, "__closure__", None) or ()
    for name, cell in zip(freevars, closure, strict=False):
        try:
            ns[name] = cell.cell_contents
        except ValueError:
            pass
    return ns


def kernel_requires_lir_frontend(kernel_obj: Any) -> bool:
    """Heuristically detect whether a ``@kernel`` uses non-affine LIR constructs.

    Returns ``True`` for ``while`` loops, explicit complex128/complex64 array
    or scalar types when paired with non-affine/complex ops, non-affine
    ``range(...)`` bounds (e.g. ``range(row_ptr[row], row_ptr[row + 1])``),
    indirect subscripts (``a[idx[i]]``), or loop-carried scalar recurrences.
    Pure affine ``@kernel``s return ``False`` so they continue taking the exact
    ``Term -> Schedule`` (ISL + Lean L2) path unchanged!
    """
    parsed = _get_func_ast_and_anchors(kernel_obj)
    if parsed is None:
        return False
    func_node, _anchors, _src = parsed

    # 0. Kernels iterating over `.dom` / `.dom[...]` belong to the polyhedral
    # Term frontend (`lir_frontend` only lowers `Fin[N]` / `range(...)` loops).
    for node in ast.walk(func_node):
        if isinstance(node, ast.For):
            it = node.iter
            if isinstance(it, ast.Subscript):
                it = it.value
            if isinstance(it, ast.Attribute) and it.attr == "dom":
                return False

    # 1. Any `while`, `break`, `continue`, or `local_scratch(...)` requires LIR.
    for node in ast.walk(func_node):
        if isinstance(node, (ast.While, ast.Break, ast.Continue)):
            return True
        if isinstance(node, ast.Call):
            cname = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            )
            if cname in ("local_scratch", "csr_find", "csr_segment_for"):
                return True

    # 2. Any `for ... in range(...)` whose bounds index into an array (ragged CSR),
    #    either directly (`range(row_ptr[r], row_ptr[r+1])`) or through a local
    #    loaded from an array (`rs = row_ptr[r]; for p in range(rs, re):`).
    arr_loaded_vars: set[str] = set()
    for node in ast.walk(func_node):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            if any(
                isinstance(sub, ast.Subscript) and not _is_non_data_subscript(sub)
                for sub in ast.walk(node.value)
            ):
                arr_loaded_vars.add(node.targets[0].id)
    for node in ast.walk(func_node):
        if isinstance(node, ast.For):
            if (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
            ):
                for arg in node.iter.args:
                    if any(
                        (
                            isinstance(sub, ast.Subscript)
                            and not _is_non_data_subscript(sub)
                        )
                        or (isinstance(sub, ast.Name) and sub.id in arr_loaded_vars)
                        for sub in ast.walk(arg)
                    ):
                        return True

    # 3. Check for scalar-carry recurrences (scalar mutated inside a loop).
    if _has_loop_carried_scalar(func_node):
        return True

    # 4. Calls to `@loopty.foreign` routines always require LIR lowering.
    fn = getattr(kernel_obj, "fn", kernel_obj)
    ns = _resolve_closure_and_globals(fn)
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call):
            fobj: Any = None
            if isinstance(node.func, ast.Name):
                fobj = ns.get(node.func.id)
            elif isinstance(node.func, ast.Attribute) and isinstance(
                node.func.value, ast.Name
            ):
                base = ns.get(node.func.value.id)
                if base is not None:
                    fobj = (
                        base
                        if node.func.attr == "call"
                        and type(base).__name__ == "ForeignFunc"
                        else getattr(base, node.func.attr, None)
                    )
            if fobj is not None and type(fobj).__name__ == "ForeignFunc":
                return True

    return False


def _has_loop_carried_scalar(func_node: ast.FunctionDef) -> bool:
    """Return True if a scalar local defined outside a loop is reassigned inside it."""
    outer_assigned: set[str] = set()

    def _target_names(target: ast.AST) -> set[str]:
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            out: set[str] = set()
            for elt in target.elts:
                out.update(_target_names(elt))
            return out
        return set()

    def _scan_loop(stmts: Sequence[ast.stmt], visible_scalars: set[str]) -> bool:
        inner_scalars = set(visible_scalars)
        for st in stmts:
            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    names = _target_names(tgt)
                    if names & visible_scalars:
                        return True
                    inner_scalars.update(names)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name) and st.target.id in visible_scalars:
                    return True
            elif isinstance(st, (ast.For, ast.While)):
                if _scan_loop(st.body, inner_scalars):
                    return True
            elif isinstance(st, ast.If):
                if _scan_loop(st.body, visible_scalars) or _scan_loop(
                    st.orelse, visible_scalars
                ):
                    return True
            elif isinstance(st, ast.With):
                if _scan_loop(st.body, visible_scalars):
                    return True
        return False

    for st in func_node.body:
        if isinstance(st, ast.Assign):
            for tgt in st.targets:
                outer_assigned.update(_target_names(tgt))
        elif isinstance(st, (ast.For, ast.While)):
            if _scan_loop(st.body, outer_assigned):
                return True
        elif isinstance(st, ast.If):
            if _scan_loop(st.body, outer_assigned) or _scan_loop(
                st.orelse, outer_assigned
            ):
                return True
        elif isinstance(st, ast.With):
            if _scan_loop(st.body, outer_assigned):
                return True
    return False
