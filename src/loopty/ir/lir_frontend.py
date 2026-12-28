# SPDX-License-Identifier: MIT
"""Unified Python-AST to internal ``LIRKernel`` lowering behind ``@kernel``.

Lowers ``@kernel`` functions that contain non-affine or imperative features
beyond the strictly quasi-affine ``Term`` path directly into verified
:class:`~loopty.ir.lir.LIRKernel` + helper callees:

- ``while`` loops (and ``while_bounded``)
- Ragged / indirect CSR loops (``for p in range(row_ptr[row], row_ptr[row + 1]):``)
  and indirect gathers/scatters (``b_mat[col_idx[p], j]``, ``out[idx[i]] += ...``)
- ``complex64`` / ``complex128`` arrays, scalars, literals, arithmetic,
  ``.real``, ``.imag``, ``conj``, ``abs``, ``exp``
- Scalar-carry recurrences (reassigned scalar state across loop iterations,
  including simultaneous tuple updates ``p0, p1 = p1, p2``)
- Scoped ``with region("name"):`` blocks and ``# @label: name`` point anchors
- Sub-``@kernel`` calls inside ``@kernel`` (both top-level multi-stage calls
  with body-local intermediates and inner-loop subroutine calls)

Design invariants:
- Layer L0 (``loopty.ir``): zero ``loopy``, ``islpy``, or higher-layer imports.
- Strictly internal behind ``@kernel`` and ``Schedule`` (no ``@lir_kernel``).
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.ir.anchors import (
    SourceAnchors,
    extract_source_anchors,
    is_region_with_stmt,
)
from loopty.ir.lir import (
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I32,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    verify_lir,
)

__all__ = [
    "LIRLoweredKernel",
    "check_non_polyhedral_constructs",
    "kernel_requires_lir_frontend",
    "lower_kernel_ast_to_lir",
]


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


def _get_func_ast_and_anchors(
    kernel_obj: Any,
) -> tuple[ast.FunctionDef, SourceAnchors, str] | None:
    fn = getattr(kernel_obj, "fn", kernel_obj)
    try:
        lines, _start = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return None
    raw = "".join(lines)
    dedented = textwrap.dedent(raw)
    try:
        tree = ast.parse(dedented)
    except (SyntaxError, IndentationError):
        return None
    if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    anchors = extract_source_anchors(fn)
    return tree.body[0], anchors, dedented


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

    # 2. Check for `while` loops.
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

    # 1. Any `while` loop requires LIR.
    for node in ast.walk(func_node):
        if isinstance(node, ast.While):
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


# ---------------------------------------------------------------------------
# Annotation -> LIRType & Shape Conversion
# ---------------------------------------------------------------------------


def _sort_to_lir_type(sort: Any) -> LIRType:
    """Convert a Loopty/Lanky sort, NumPy dtype, or Python type to ``LIRType``."""
    if isinstance(sort, LIRType):
        return sort
    # Handle Refined(base, ...) / FinType / etc.
    base = getattr(sort, "base", None)
    if base is not None and base is not sort:
        return _sort_to_lir_type(base)
    cls_name = type(sort).__name__
    if cls_name in ("FinType", "Fin", "Distinct", "IndexSort"):
        return I64
    name = getattr(sort, "name", None)
    if isinstance(name, str):
        low = name.lower()
        if low == "real":
            return F64
        if low == "complex":
            return C128
        if low in ("int", "nat", "fin"):
            return I64
        if low == "bool":
            return BOOL
        if low in ("float32", "f32"):
            return F32
        if low in ("float64", "f64"):
            return F64
        if low in ("int32", "i32"):
            return I32
        if low in ("int64", "i64"):
            return I64
        if low in ("complex64", "c64"):
            return C64
        if low in ("complex128", "c128"):
            return C128
    return LIRType.from_dtype(sort)


def _axis_expr_to_lir(axis: Any, scalar_vars: set[str]) -> LIRExpr:
    """Convert an ``ArrType``/``ArrSpec`` symbolic axis expression to ``LIRExpr``."""
    if isinstance(axis, (int, bool)):
        return LIRConst(int(axis), I64)
    # Lanky FinType(bound)
    if hasattr(axis, "bound") and getattr(axis, "bound") is not None:
        return _axis_expr_to_lir(axis.bound, scalar_vars)
    # Pymbolic / Lanky Var
    cls_name = type(axis).__name__
    if cls_name in ("Var", "Variable", "Dim"):
        vname = str(getattr(axis, "name", axis))
        scalar_vars.add(vname)
        return LIRVar(vname, I64)
    if cls_name in ("Sum", "Add", "Difference"):
        children = tuple(getattr(axis, "children", ()))
        if not children:
            return LIRConst(0, I64)
        acc = _axis_expr_to_lir(children[0], scalar_vars)
        for ch in children[1:]:
            acc = LIRBinary("+", acc, _axis_expr_to_lir(ch, scalar_vars), I64)
        return acc
    if cls_name in ("Product", "ExplicitProduct"):
        children = tuple(getattr(axis, "children", ()))
        if not children:
            return LIRConst(1, I64)
        acc = _axis_expr_to_lir(children[0], scalar_vars)
        for ch in children[1:]:
            acc = LIRBinary("*", acc, _axis_expr_to_lir(ch, scalar_vars), I64)
        return acc
    if cls_name in ("Quotient", "FloorDiv"):
        num = getattr(axis, "numerator", None)
        den = getattr(axis, "denominator", None)
        if num is not None and den is not None:
            return LIRBinary(
                "//",
                _axis_expr_to_lir(num, scalar_vars),
                _axis_expr_to_lir(den, scalar_vars),
                I64,
            )
    # Fallback: parse rendered expression as Python AST!
    text = str(axis).strip()
    try:
        node = ast.parse(text, mode="eval").body
        return _ast_int_expr_to_lir(node, scalar_vars)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Cannot lower array axis expression {axis!r} to LIR: {exc}"
        ) from exc


def _ast_int_expr_to_lir(node: ast.AST, scalar_vars: set[str]) -> LIRExpr:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return LIRConst(int(node.value), I64)
    if isinstance(node, ast.Name):
        scalar_vars.add(node.id)
        return LIRVar(node.id, I64)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return LIRUnary("-", _ast_int_expr_to_lir(node.operand, scalar_vars), I64)
    if isinstance(node, ast.BinOp):
        left = _ast_int_expr_to_lir(node.left, scalar_vars)
        right = _ast_int_expr_to_lir(node.right, scalar_vars)
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.FloorDiv: "//",
            ast.Mod: "%",
        }
        op = op_map.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported integer shape operator {type(node.op)}")
        return LIRBinary(op, left, right, I64)
    raise ValueError(f"Unsupported shape AST node: {ast.dump(node)}")


# ---------------------------------------------------------------------------
# AST -> LIR Lowering Context
# ---------------------------------------------------------------------------


@dataclass
class _BufMeta:
    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...]
    address_space: AddressSpace
    readonly: bool = False


class _ASTToLIRLowerer:
    """Stateful AST walker lowering one ``@kernel`` into an ``LIRKernel``."""

    def __init__(
        self,
        kernel_obj: Any,
        func_node: ast.FunctionDef,
        anchors: SourceAnchors,
        *,
        out_param_for_array_return: tuple[str, LIRType, tuple[LIRExpr, ...]]
        | None = None,
    ) -> None:
        self.kernel_obj = kernel_obj
        self.fn = getattr(kernel_obj, "fn", kernel_obj)
        self.func_node = func_node
        self.anchors = anchors
        self.ns = _resolve_closure_and_globals(self.fn)
        extra_locals = getattr(kernel_obj, "_annotation_locals", None)
        if isinstance(extra_locals, Mapping):
            self.ns.update(extra_locals)
        self.out_param_for_array_return = out_param_for_array_return

        self.vars_scope: dict[str, LIRType] = {}
        self.bufs_scope: dict[str, _BufMeta] = {}
        self.scalar_allocs: set[str] = set()
        self.mutable_scalars: set[str] = set()
        self.callees: dict[str, LIRKernel] = {}
        self.stage_callees: list[tuple[str, str]] = []
        self.body_local_names: list[str] = []
        self._tmp_counter = 0
        self.return_type: LIRType | None = None
        self.returns_array: bool = False
        self.array_return_spec: tuple[LIRType, tuple[LIRExpr, ...]] | None = None

    def _fresh(self, stem: str) -> str:
        while True:
            cand = f"__{stem}_{self._tmp_counter}"
            self._tmp_counter += 1
            if (
                cand not in self.vars_scope
                and cand not in self.bufs_scope
                and cand not in self.scalar_allocs
            ):
                return cand

    def _collect_mutated_buffers(
        self, stmts: Sequence[ast.stmt]
    ) -> set[str]:
        """Conservatively collect buffer names written anywhere in ``stmts``."""
        written: set[str] = set()
        for node in ast.walk(self.func_node):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(
                        tgt.value, ast.Name
                    ):
                        written.add(tgt.value.id)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Subscript) and isinstance(
                    node.target.value, ast.Name
                ):
                    written.add(node.target.value.id)
            elif isinstance(node, ast.Call):
                callee = self._resolve_callee_kernel(node.func)
                if callee is not None:
                    # Any buffer passed to a mutable param of callee is written.
                    callee_written = self._callee_written_params(callee)
                    callee_sig = inspect.signature(callee.fn)
                    param_names = list(callee_sig.parameters.keys())
                    for pos, arg in enumerate(node.args):
                        if (
                            isinstance(arg, ast.Name)
                            and pos < len(param_names)
                            and param_names[pos] in callee_written
                        ):
                            written.add(arg.id)
                    for kw in node.keywords:
                        if (
                            kw.arg in callee_written
                            and isinstance(kw.value, ast.Name)
                        ):
                            written.add(kw.value.id)
        return written

    def _callee_written_params(self, callee: Any) -> set[str]:
        parsed = _get_func_ast_and_anchors(callee)
        if parsed is None:
            return set(getattr(callee, "arg_types", {}).keys())
        fnode, _, _ = parsed
        written: set[str] = set()
        for node in ast.walk(fnode):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(
                        tgt.value, ast.Name
                    ):
                        written.add(tgt.value.id)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Subscript) and isinstance(
                    node.target.value, ast.Name
                ):
                    written.add(node.target.value.id)
        return written

    def _collect_mutable_scalars(
        self, stmts: Sequence[ast.stmt], param_scalars: set[str]
    ) -> set[str]:
        """Identify scalar locals that are reassigned or conditionally/loop-assigned."""
        assign_counts: dict[str, int] = {p: 1 for p in param_scalars}
        mutable: set[str] = set()

        def _record_target(tgt: ast.AST, in_cf: bool) -> None:
            if isinstance(tgt, ast.Name):
                name = tgt.id
                assign_counts[name] = assign_counts.get(name, 0) + 1
                if in_cf or assign_counts[name] > 1:
                    mutable.add(name)
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                for elt in tgt.elts:
                    _record_target(elt, in_cf)

        def _walk(block: Sequence[ast.stmt], in_cf: bool) -> None:
            for st in block:
                if isinstance(st, ast.Assign):
                    for tgt in st.targets:
                        _record_target(tgt, in_cf)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name):
                        mutable.add(st.target.id)
                        assign_counts[st.target.id] = (
                            assign_counts.get(st.target.id, 0) + 1
                        )
                elif isinstance(st, ast.AnnAssign) and st.value is not None:
                    _record_target(st.target, in_cf)
                elif isinstance(st, ast.For):
                    _walk(st.body, in_cf=True)
                    if st.orelse:
                        _walk(st.orelse, in_cf=True)
                elif isinstance(st, ast.While):
                    _walk(st.body, in_cf=True)
                    if st.orelse:
                        _walk(st.orelse, in_cf=True)
                elif isinstance(st, ast.If):
                    _walk(st.body, in_cf=True)
                    if st.orelse:
                        _walk(st.orelse, in_cf=True)
                elif isinstance(st, ast.With):
                    _walk(st.body, in_cf=in_cf)

        _walk(stmts, in_cf=False)
        return mutable

    def _resolve_callee_kernel(self, func_expr: ast.AST) -> Any | None:
        """If ``func_expr`` refers to a Loopty ``Kernel``, return it."""
        obj: Any = None
        if isinstance(func_expr, ast.Name):
            obj = self.ns.get(func_expr.id)
        elif isinstance(func_expr, ast.Attribute) and isinstance(
            func_expr.value, ast.Name
        ):
            base = self.ns.get(func_expr.value.id)
            if base is not None:
                obj = getattr(base, func_expr.attr, None)
        if obj is not None and type(obj).__name__ == "Kernel" and hasattr(obj, "fn"):
            return obj
        return None

    def lower(self) -> LIRLoweredKernel:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        arg_types = dict(getattr(self.kernel_obj, "arg_types", {}))
        raw_anns = dict(getattr(self.kernel_obj, "annotations", {}))
        written_bufs = self._collect_mutated_buffers(self.func_node.body)

        # Check return annotation.
        ret_ann = raw_anns.get("return")
        if ret_ann is not None:
            if isinstance(ret_ann, (ArrSpec, ArrType)):
                self.returns_array = True
                ret_scalar_refs: set[str] = set()
                ret_axes = tuple(
                    _axis_expr_to_lir(ax, ret_scalar_refs)
                    for ax in getattr(ret_ann, "axes", ())
                )
                ret_dt = _sort_to_lir_type(ret_ann.dtype)
                self.array_return_spec = (ret_dt, ret_axes)
            else:
                try:
                    self.return_type = _sort_to_lir_type(ret_ann)
                except Exception:  # noqa: BLE001
                    self.return_type = None

        # Build LIRParams from kernel signature + inferred shape size params.
        sig = inspect.signature(self.fn)
        lir_params: list[LIRParam] = []
        referenced_size_vars: set[str] = set()
        declared_param_names: set[str] = set()
        param_scalars: set[str] = set()

        for pname in sig.parameters:
            declared_param_names.add(pname)
            typ = arg_types.get(pname, raw_anns.get(pname))
            if isinstance(typ, (ArrType, ArrSpec)):
                dt = _sort_to_lir_type(typ.dtype)
                shape = tuple(
                    _axis_expr_to_lir(ax, referenced_size_vars) for ax in typ.axes
                )
                ro = pname not in written_bufs
                p = LIRParam(
                    name=pname,
                    dtype=dt,
                    shape=shape,
                    address_space=AddressSpace.GLOBAL,
                    readonly=ro,
                )
                lir_params.append(p)
                self.bufs_scope[pname] = _BufMeta(
                    name=pname,
                    dtype=dt,
                    shape=shape,
                    address_space=AddressSpace.GLOBAL,
                    readonly=ro,
                )
            else:
                dt = _sort_to_lir_type(typ) if typ is not None else F64
                p = LIRParam(name=pname, dtype=dt, shape=())
                lir_params.append(p)
                self.vars_scope[pname] = dt
                param_scalars.add(pname)

        # Add optional output buffer param when lowering an array-returning callee.
        if self.out_param_for_array_return is not None:
            oname, odt, oshape = self.out_param_for_array_return
            p = LIRParam(
                name=oname,
                dtype=odt,
                shape=oshape,
                address_space=AddressSpace.GLOBAL,
                readonly=False,
            )
            lir_params.append(p)
            self.bufs_scope[oname] = _BufMeta(
                name=oname,
                dtype=odt,
                shape=oshape,
                address_space=AddressSpace.GLOBAL,
                readonly=False,
            )
            self.return_type = None

        # Collect body-local `name: Arr[...]` declarations.
        body_anns: dict[str, Any] = {}
        try:
            body_anns = dict(getattr(self.kernel_obj, "local_types", {}))
        except Exception:  # noqa: BLE001
            try:
                body_anns = dict(getattr(self.kernel_obj, "body_annotations", {}))
            except Exception:  # noqa: BLE001
                body_anns = {}

        body_local_allocs: list[LIRStmt] = []
        for lname, ltyp in body_anns.items():
            if isinstance(ltyp, (ArrType, ArrSpec)):
                dt = _sort_to_lir_type(ltyp.dtype)
                shape = tuple(
                    _axis_expr_to_lir(ax, referenced_size_vars) for ax in ltyp.axes
                )
                self.bufs_scope[lname] = _BufMeta(
                    name=lname,
                    dtype=dt,
                    shape=shape,
                    address_space=AddressSpace.PRIVATE,
                    readonly=False,
                )
                self.body_local_names.append(lname)
                body_local_allocs.append(
                    LIRAlloc(
                        name=lname,
                        dtype=dt,
                        shape=shape,
                        address_space=AddressSpace.PRIVATE,
                    )
                )

        # Append any implicit size symbols referenced in shapes but not declared.
        for sname in sorted(referenced_size_vars):
            if sname not in declared_param_names and sname not in self.vars_scope:
                lir_params.append(LIRParam(name=sname, dtype=I64, shape=()))
                self.vars_scope[sname] = I64
                param_scalars.add(sname)

        self.mutable_scalars = self._collect_mutable_scalars(
            self.func_node.body, param_scalars
        )
        # Never mark array-buffer names as mutable scalars.
        self.mutable_scalars -= set(self.bufs_scope)

        # If function returns a real/int/bool scalar, allocate `__return__`.
        preamble: list[LIRStmt] = list(body_local_allocs)
        if self.return_type is not None and not self.return_type.is_complex:
            zero_val: Any = (
                False
                if self.return_type.is_bool
                else (0 if self.return_type.is_int else 0.0)
            )
            preamble.append(
                LIRAlloc(
                    name="__return__",
                    dtype=self.return_type,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=LIRConst(zero_val, self.return_type),
                )
            )
            self.vars_scope["__return__"] = self.return_type
            self.scalar_allocs.add("__return__")

        body_stmts = self._lower_block(self.func_node.body, top_level=True)

        kname = getattr(self.kernel_obj, "__name__", self.func_node.name)
        knl = LIRKernel(
            name=kname,
            params=tuple(lir_params),
            body=(*preamble, *body_stmts),
            return_type=self.return_type,
        )
        errors = verify_lir(knl)
        if errors:
            raise ValueError(
                f"Unified @kernel LIR lowering for {kname!r} failed verify_lir: "
                + "; ".join(errors)
            )
        return LIRLoweredKernel(
            kernel=knl,
            callees=tuple(self.callees.values()),
            anchors=self.anchors,
            stage_callees=tuple(self.stage_callees),
            body_locals=tuple(self.body_local_names),
        )

    # -------------------------------------------------------------------
    # Statement Lowering
    # -------------------------------------------------------------------

    def _lower_block(
        self, stmts: Sequence[ast.stmt], *, top_level: bool = False
    ) -> tuple[LIRStmt, ...]:
        out: list[LIRStmt] = []
        for stmt in stmts:
            labels = self.anchors.labels_for_stmt(stmt)
            lowered = self._lower_stmt(stmt, top_level=top_level)
            if not lowered:
                continue
            if labels:
                # Attach Fortran-77 `# @label: name` anchors outermost-first.
                wrapped: tuple[LIRStmt, ...] = tuple(lowered)
                for lbl in reversed(labels):
                    wrapped = (
                        LIRAffineRegion(
                            name=lbl,
                            body=wrapped,
                            anchor_kind="label",
                        ),
                    )
                out.extend(wrapped)
            else:
                out.extend(lowered)
        return tuple(out)

    def _lower_stmt(
        self, stmt: ast.stmt, *, top_level: bool = False
    ) -> list[LIRStmt]:
        # Ignore docstrings and `pass`.
        if isinstance(stmt, ast.Pass):
            return []
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            return []

        # Bare type annotation `tmp: Arr[...]` (already allocated in preamble).
        if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            return []

        # Scoped `with region("name"):` block.
        rname = is_region_with_stmt(stmt)
        if rname is not None:
            assert isinstance(stmt, ast.With)
            inner = self._lower_block(stmt.body, top_level=top_level)
            if not inner:
                return []
            return [
                LIRAffineRegion(
                    name=rname,
                    body=inner,
                    anchor_kind="region",
                )
            ]

        if isinstance(stmt, ast.For):
            return [self._lower_for(stmt)]

        if isinstance(stmt, ast.While):
            return [self._lower_while(stmt)]

        if isinstance(stmt, ast.If):
            return self._lower_if(stmt)

        if isinstance(stmt, ast.Assign):
            return self._lower_assign(stmt, top_level=top_level)

        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            return self._lower_assign(
                ast.Assign(targets=[stmt.target], value=stmt.value),
                top_level=top_level,
            )

        if isinstance(stmt, ast.AugAssign):
            return self._lower_aug_assign(stmt)

        if isinstance(stmt, ast.Expr):
            return self._lower_expr_stmt(stmt.value, top_level=top_level)

        if isinstance(stmt, ast.Return):
            return self._lower_return(stmt)

        raise ValueError(
            f"Unsupported statement in @kernel LIR lowering: "
            f"{type(stmt).__name__} (line {getattr(stmt, 'lineno', '?')})"
        )

    def _lower_for(self, stmt: ast.For) -> LIRFor:
        if not isinstance(stmt.target, ast.Name):
            raise ValueError(
                f"Expected simple loop variable in for-loop (line {stmt.lineno})"
            )
        var = stmt.target.id
        pre: list[LIRStmt] = []
        start, stop, step = self._parse_for_bounds(stmt.iter, pre)
        if pre:
            raise ValueError(
                f"Loop bounds for {var!r} cannot require side-effecting calls"
            )
        saved_var = self.vars_scope.get(var)
        self.vars_scope[var] = I64
        try:
            body = self._lower_block(stmt.body, top_level=False)
        finally:
            if saved_var is None:
                self.vars_scope.pop(var, None)
            else:
                self.vars_scope[var] = saved_var
        return LIRFor(var=var, start=start, stop=stop, step=step, body=body)

    def _parse_for_bounds(
        self, iter_expr: ast.AST, pre: list[LIRStmt]
    ) -> tuple[LIRExpr, LIRExpr, LIRExpr]:
        # `Fin[n]` -> 0 .. n
        if (
            isinstance(iter_expr, ast.Subscript)
            and isinstance(iter_expr.value, ast.Name)
            and iter_expr.value.id == "Fin"
        ):
            stop = self._coerce_int(self._lower_expr(iter_expr.slice, pre))
            return LIRConst(0, I64), stop, LIRConst(1, I64)

        # `range(stop)` / `range(start, stop)` / `range(start, stop, step)`
        if (
            isinstance(iter_expr, ast.Call)
            and isinstance(iter_expr.func, ast.Name)
            and iter_expr.func.id == "range"
        ):
            args = [self._coerce_int(self._lower_expr(a, pre)) for a in iter_expr.args]
            if len(args) == 1:
                return LIRConst(0, I64), args[0], LIRConst(1, I64)
            if len(args) == 2:
                return args[0], args[1], LIRConst(1, I64)
            if len(args) == 3:
                return args[0], args[1], args[2]

        raise ValueError(
            f"Unsupported for-loop iterator {ast.dump(iter_expr)}; "
            "expected Fin[N] or range(...)"
        )

    def _lower_while(self, stmt: ast.While) -> LIRWhile:
        pre: list[LIRStmt] = []
        cond = self._coerce_bool(self._lower_expr(stmt.test, pre))
        if pre:
            raise ValueError("while condition cannot contain sub-kernel calls")
        body = self._lower_block(stmt.body, top_level=False)
        return LIRWhile(cond=cond, body=body)

    def _lower_if(self, stmt: ast.If) -> list[LIRStmt]:
        pre: list[LIRStmt] = []
        cond = self._coerce_bool(self._lower_expr(stmt.test, pre))
        then_body = self._lower_block(stmt.body, top_level=False)
        else_body = (
            self._lower_block(stmt.orelse, top_level=False) if stmt.orelse else ()
        )
        return [*pre, LIRIf(cond=cond, then_body=then_body, else_body=else_body)]

    def _lower_assign(
        self, stmt: ast.Assign, *, top_level: bool = False
    ) -> list[LIRStmt]:
        if len(stmt.targets) != 1:
            raise ValueError("Chained assignments `a = b = ...` are not supported")
        target = stmt.targets[0]
        pre: list[LIRStmt] = []

        # 1. Buffer element write: `out[i] = val` or `out[i, j] = val`
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            bname = target.value.id
            bmeta = self.bufs_scope.get(bname)
            if bmeta is None:
                raise ValueError(f"Assignment to undefined buffer {bname!r}")
            indices = self._lower_indices(target.slice, pre)
            val = self._coerce_to(self._lower_expr(stmt.value, pre), bmeta.dtype)
            return [
                *pre,
                LIRStore(
                    buffer=bname,
                    indices=indices,
                    value=val,
                    address_space=bmeta.address_space,
                ),
            ]

        # 2. Tuple simultaneous update: `p0, p1 = p1, p2` (scalar-carry recurrence!)
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(
            stmt.value, (ast.Tuple, ast.List)
        ):
            if len(target.elts) != len(stmt.value.elts):
                raise ValueError("Mismatched tuple unpacking assignment lengths")
            vals = [self._lower_expr(e, pre) for e in stmt.value.elts]
            # Evaluate all RHS values into immutable LIRLets first so swaps work.
            tmp_vars: list[LIRExpr] = []
            stmts_out: list[LIRStmt] = list(pre)
            for idx_e, v in enumerate(vals):
                tname = self._fresh(f"swap_{idx_e}")
                stmts_out.append(LIRLet(tname, v, v.dtype))
                self.vars_scope[tname] = v.dtype
                tmp_vars.append(LIRVar(tname, v.dtype))
            for elt, tv in zip(target.elts, tmp_vars, strict=True):
                if not isinstance(elt, ast.Name):
                    raise ValueError("Tuple unpacking only supports scalar targets")
                stmts_out.extend(self._bind_scalar(elt.id, tv))
            return stmts_out

        # 3. Single Name target: array allocation, whole-array callee call, or scalar!
        if isinstance(target, ast.Name):
            name = target.id
            # 3a. `tmp = Arr.zeros(...)` / `np.zeros(...)` / `np.zeros_like(x)`
            alloc_res = self._try_lower_array_alloc(name, stmt.value, pre)
            if alloc_res is not None:
                return [*pre, alloc_res]

            # 3b. `tmp = sub_kernel(...)` where `sub_kernel` returns an array!
            if isinstance(stmt.value, ast.Call):
                callee = self._resolve_callee_kernel(stmt.value.func)
                if callee is not None and self._callee_returns_array(callee):
                    return self._lower_array_returning_call(
                        name, callee, stmt.value, top_level=top_level
                    )

            # 3c. Scalar binding / mutation.
            val = self._lower_expr(stmt.value, pre)
            return [*pre, *self._bind_scalar(name, val)]

        raise ValueError(f"Unsupported assignment target: {ast.dump(target)}")

    def _bind_scalar(self, name: str, val: LIRExpr) -> list[LIRStmt]:
        if name in self.scalar_allocs:
            declared = self.vars_scope[name]
            coerced = self._coerce_to(val, declared)
            return [
                LIRStore(
                    buffer=name,
                    indices=(),
                    value=coerced,
                    address_space=AddressSpace.PRIVATE,
                )
            ]
        if name in self.mutable_scalars:
            self.vars_scope[name] = val.dtype
            self.scalar_allocs.add(name)
            return [
                LIRAlloc(
                    name=name,
                    dtype=val.dtype,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=val,
                )
            ]
        self.vars_scope[name] = val.dtype
        return [LIRLet(name=name, value=val, dtype=val.dtype)]

    def _lower_aug_assign(self, stmt: ast.AugAssign) -> list[LIRStmt]:
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
        }
        op = op_map.get(type(stmt.op))
        if op is None:
            raise ValueError(f"Unsupported augmented assignment op: {type(stmt.op)}")
        pre: list[LIRStmt] = []
        if isinstance(stmt.target, ast.Subscript) and isinstance(
            stmt.target.value, ast.Name
        ):
            bname = stmt.target.value.id
            bmeta = self.bufs_scope.get(bname)
            if bmeta is None:
                raise ValueError(f"Augmented assignment to undefined buffer {bname!r}")
            indices = self._lower_indices(stmt.target.slice, pre)
            val = self._coerce_to(self._lower_expr(stmt.value, pre), bmeta.dtype)
            return [
                *pre,
                LIRStore(
                    buffer=bname,
                    indices=indices,
                    value=val,
                    address_space=bmeta.address_space,
                    op=op,
                ),
            ]
        if isinstance(stmt.target, ast.Name):
            sname = stmt.target.id
            if sname not in self.scalar_allocs:
                raise ValueError(
                    f"Augmented assignment to immutable/undefined scalar {sname!r}"
                )
            s_ty = self.vars_scope[sname]
            val = self._coerce_to(self._lower_expr(stmt.value, pre), s_ty)
            return [
                *pre,
                LIRStore(
                    buffer=sname,
                    indices=(),
                    value=val,
                    address_space=AddressSpace.PRIVATE,
                    op=op,
                ),
            ]
        raise ValueError(
            f"Unsupported augmented assignment target: {ast.dump(stmt.target)}"
        )

    def _lower_expr_stmt(
        self, expr: ast.AST, *, top_level: bool = False
    ) -> list[LIRStmt]:
        if isinstance(expr, ast.Call):
            # Ignore `require(...)` runtime size assertions in LIR body.
            if isinstance(expr.func, ast.Name) and expr.func.id == "require":
                return []
            callee = self._resolve_callee_kernel(expr.func)
            if callee is not None:
                return self._lower_void_subkernel_call(
                    callee, expr, top_level=top_level
                )
        raise ValueError(
            f"Unsupported standalone expression statement: {ast.dump(expr)}"
        )

    def _lower_return(self, stmt: ast.Return) -> list[LIRStmt]:
        if stmt.value is None:
            return []
        if self.out_param_for_array_return is not None:
            # Array-returning callee lowered with out-param: if returning the
            # local buffer name that was already written, copy if needed.
            oname, odt, oshape = self.out_param_for_array_return
            if isinstance(stmt.value, ast.Name) and stmt.value.id == oname:
                return []
            if isinstance(stmt.value, ast.Name) and stmt.value.id in self.bufs_scope:
                src = stmt.value.id
                src_meta = self.bufs_scope[src]
                # Emit elementwise copy loop from `src` into `oname`.
                ivars = [self._fresh(f"ret_{ax}") for ax in range(len(oshape))]
                idx_exprs = tuple(LIRVar(v, I64) for v in ivars)
                body: tuple[LIRStmt, ...] = (
                    LIRStore(
                        buffer=oname,
                        indices=idx_exprs,
                        value=self._coerce_to(
                            LIRLoad(
                                src,
                                idx_exprs,
                                src_meta.dtype,
                                src_meta.address_space,
                            ),
                            odt,
                        ),
                        address_space=AddressSpace.GLOBAL,
                    ),
                )
                for v, dim in reversed(list(zip(ivars, oshape, strict=True))):
                    body = (LIRFor(var=v, start=0, stop=dim, step=1, body=body),)
                return list(body)
        if self.return_type is None:
            return []
        pre: list[LIRStmt] = []
        val = self._coerce_to(self._lower_expr(stmt.value, pre), self.return_type)
        return [
            *pre,
            LIRStore(
                buffer="__return__",
                indices=(),
                value=val,
                address_space=AddressSpace.PRIVATE,
            ),
        ]

    # -------------------------------------------------------------------
    # Sub-@kernel Call Lowering
    # -------------------------------------------------------------------

    def _callee_returns_array(self, callee: Any) -> bool:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        ret = getattr(callee, "annotations", {}).get("return")
        return isinstance(ret, (ArrSpec, ArrType))

    def _lower_callee(
        self,
        callee: Any,
        *,
        out_param: tuple[str, LIRType, tuple[LIRExpr, ...]] | None = None,
    ) -> LIRLoweredKernel:
        lowered = lower_kernel_ast_to_lir(
            callee, out_param_for_array_return=out_param
        )
        for sub in lowered.callees:
            self.callees.setdefault(sub.name, sub)
        self.callees[lowered.kernel.name] = lowered.kernel
        return lowered

    def _bind_callee_args(
        self,
        callee: Any,
        callee_lir: LIRKernel,
        call_node: ast.Call,
        pre: list[LIRStmt],
        *,
        extra_out_buf: str | None = None,
    ) -> tuple[LIRExpr | str, ...]:
        sig = inspect.signature(callee.fn)
        py_param_names = list(sig.parameters.keys())
        bound_ast: dict[str, ast.AST] = {}
        for pos, arg in enumerate(call_node.args):
            if pos < len(py_param_names):
                bound_ast[py_param_names[pos]] = arg
        for kw in call_node.keywords:
            if kw.arg is not None:
                bound_ast[kw.arg] = kw.value

        # Collect passed buffer shapes to infer implicit size parameters.
        inferred_sizes: dict[str, LIRExpr] = {}
        passed_bufs: dict[str, _BufMeta] = {}
        for p in callee_lir.params:
            if not p.is_buffer:
                continue
            if p.name in bound_ast and isinstance(bound_ast[p.name], ast.Name):
                bname = bound_ast[p.name].id
                if bname in self.bufs_scope:
                    passed_bufs[p.name] = self.bufs_scope[bname]
                    for ax, dim_expr in enumerate(p.shape):
                        if (
                            isinstance(dim_expr, LIRVar)
                            and ax < len(self.bufs_scope[bname].shape)
                        ):
                            inferred_sizes.setdefault(
                                dim_expr.name, self.bufs_scope[bname].shape[ax]
                            )

        args_out: list[LIRExpr | str] = []
        for p in callee_lir.params:
            if extra_out_buf is not None and p.name == "__out":
                args_out.append(extra_out_buf)
                continue
            if p.is_buffer:
                node = bound_ast.get(p.name)
                if not isinstance(node, ast.Name) or node.id not in self.bufs_scope:
                    raise ValueError(
                        f"Sub-kernel {callee_lir.name!r} buffer parameter {p.name!r} "
                        f"must be passed a buffer name, got {node!r}"
                    )
                args_out.append(node.id)
            else:
                if p.name in bound_ast:
                    expr = self._coerce_to(
                        self._lower_expr(bound_ast[p.name], pre), p.dtype
                    )
                    args_out.append(expr)
                elif p.name in inferred_sizes:
                    args_out.append(self._coerce_to(inferred_sizes[p.name], p.dtype))
                elif p.name in self.vars_scope:
                    var_e = LIRVar(p.name, self.vars_scope[p.name])
                    args_out.append(self._coerce_to(var_e, p.dtype))
                else:
                    raise ValueError(
                        f"Sub-kernel {callee_lir.name!r} missing argument {p.name!r}"
                    )
        return tuple(args_out)

    def _lower_void_subkernel_call(
        self,
        callee: Any,
        call_node: ast.Call,
        *,
        top_level: bool,
    ) -> list[LIRStmt]:
        lowered = self._lower_callee(callee)
        pre: list[LIRStmt] = []
        call_args = self._bind_callee_args(callee, lowered.kernel, call_node, pre)
        call_stmt = LIRKernelCall(
            callee=lowered.kernel.name,
            args=call_args,
            is_outlined_region=False,
        )
        if top_level:
            stage_name = self._unique_stage_name(lowered.kernel.name)
            self.stage_callees.append((stage_name, lowered.kernel.name))
            return [
                *pre,
                LIRAffineRegion(
                    name=stage_name,
                    body=(call_stmt,),
                    anchor_kind="callee",
                ),
            ]
        return [*pre, call_stmt]

    def _lower_array_returning_call(
        self,
        target_name: str,
        callee: Any,
        call_node: ast.Call,
        *,
        top_level: bool,
    ) -> list[LIRStmt]:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        ret_ann = getattr(callee, "annotations", {}).get("return")
        assert isinstance(ret_ann, (ArrSpec, ArrType))
        ret_dt = _sort_to_lir_type(ret_ann.dtype)
        ret_size_refs: set[str] = set()
        ret_shape_callee = tuple(
            _axis_expr_to_lir(ax, ret_size_refs) for ax in ret_ann.axes
        )
        lowered = self._lower_callee(
            callee, out_param=("__out", ret_dt, ret_shape_callee)
        )
        pre: list[LIRStmt] = []

        # Map callee shape vars to caller expressions via passed arguments.
        sig = inspect.signature(callee.fn)
        py_params = list(sig.parameters.keys())
        callee_arg_types = dict(getattr(callee, "arg_types", {}))
        subst_map: dict[str, LIRExpr] = {}
        for pos, arg in enumerate(call_node.args):
            if pos >= len(py_params):
                break
            pname = py_params[pos]
            if isinstance(arg, ast.Name) and arg.id in self.bufs_scope:
                caller_shape = self.bufs_scope[arg.id].shape
                ctyp = callee_arg_types.get(pname)
                if isinstance(ctyp, (ArrType, ArrSpec)):
                    for ax, cax in enumerate(ctyp.axes):
                        sv: set[str] = set()
                        cexpr = _axis_expr_to_lir(cax, sv)
                        if isinstance(cexpr, LIRVar) and ax < len(caller_shape):
                            subst_map[cexpr.name] = caller_shape[ax]
            else:
                subst_map[pname] = self._coerce_int(self._lower_expr(arg, pre))

        caller_shape = tuple(
            subst_map.get(d.name, d) if isinstance(d, LIRVar) else d
            for d in ret_shape_callee
        )

        out_stmts: list[LIRStmt] = list(pre)
        if target_name not in self.bufs_scope:
            self.bufs_scope[target_name] = _BufMeta(
                name=target_name,
                dtype=ret_dt,
                shape=caller_shape,
                address_space=AddressSpace.PRIVATE,
                readonly=False,
            )
            self.body_local_names.append(target_name)
            out_stmts.append(
                LIRAlloc(
                    name=target_name,
                    dtype=ret_dt,
                    shape=caller_shape,
                    address_space=AddressSpace.PRIVATE,
                )
            )

        call_args = self._bind_callee_args(
            callee, lowered.kernel, call_node, out_stmts, extra_out_buf=target_name
        )
        call_stmt = LIRKernelCall(
            callee=lowered.kernel.name,
            args=call_args,
            is_outlined_region=False,
        )
        if top_level:
            stage_name = self._unique_stage_name(lowered.kernel.name)
            self.stage_callees.append((stage_name, lowered.kernel.name))
            out_stmts.append(
                LIRAffineRegion(
                    name=stage_name,
                    body=(call_stmt,),
                    anchor_kind="callee",
                )
            )
        else:
            out_stmts.append(call_stmt)
        return out_stmts

    def _unique_stage_name(self, base: str) -> str:
        existing = {s for s, _ in self.stage_callees}
        if base not in existing:
            return base
        idx = 2
        while f"{base}_{idx}" in existing:
            idx += 1
        return f"{base}_{idx}"

    def _try_lower_array_alloc(
        self, name: str, value: ast.AST, pre: list[LIRStmt]
    ) -> LIRAlloc | None:
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute):
            return None
        attr = value.func.attr
        if attr not in ("zeros", "empty", "zeros_like"):
            return None
        if attr == "zeros_like" and len(value.args) == 1 and isinstance(
            value.args[0], ast.Name
        ):
            src = self.bufs_scope.get(value.args[0].id)
            if src is None:
                return None
            shape = src.shape
            dtype = src.dtype
        elif attr in ("zeros", "empty") and value.args:
            shape_node = value.args[0]
            if isinstance(shape_node, (ast.Tuple, ast.List)):
                shape = tuple(
                    self._coerce_int(self._lower_expr(e, pre))
                    for e in shape_node.elts
                )
            else:
                shape = (self._coerce_int(self._lower_expr(shape_node, pre)),)
            dtype = F64
            for kw in value.keywords:
                if kw.arg == "dtype":
                    dtype = self._resolve_dtype_ast(kw.value)
        else:
            return None

        init_val: LIRExpr | None = None
        if attr in ("zeros", "zeros_like"):
            if dtype.is_complex:
                init_val = LIRConst(0j, dtype)
            elif dtype.is_int:
                init_val = LIRConst(0, dtype)
            elif dtype.is_bool:
                init_val = LIRConst(False, dtype)
            else:
                init_val = LIRConst(0.0, dtype)

        self.bufs_scope[name] = _BufMeta(
            name=name,
            dtype=dtype,
            shape=shape,
            address_space=AddressSpace.PRIVATE,
            readonly=False,
        )
        self.body_local_names.append(name)
        return LIRAlloc(
            name=name,
            dtype=dtype,
            shape=shape,
            address_space=AddressSpace.PRIVATE,
            init=init_val,
        )

    def _resolve_dtype_ast(self, node: ast.AST) -> LIRType:
        if isinstance(node, ast.Name) and node.id in self.ns:
            return _sort_to_lir_type(self.ns[node.id])
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = self.ns.get(node.value.id)
            if base is not None and hasattr(base, node.attr):
                return _sort_to_lir_type(getattr(base, node.attr))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return LIRType.from_dtype(node.value)
        return F64

    # -------------------------------------------------------------------
    # Expression Lowering
    # -------------------------------------------------------------------

    def _lower_indices(
        self, slice_node: ast.AST, pre: list[LIRStmt]
    ) -> tuple[LIRExpr, ...]:
        if isinstance(slice_node, ast.Tuple):
            return tuple(
                self._coerce_int(self._lower_expr(elt, pre)) for elt in slice_node.elts
            )
        return (self._coerce_int(self._lower_expr(slice_node, pre)),)

    def _lower_expr(self, node: ast.AST, pre: list[LIRStmt]) -> LIRExpr:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return LIRConst(v, BOOL)
            if isinstance(v, int):
                return LIRConst(v, I64)
            if isinstance(v, float):
                return LIRConst(v, F64)
            if isinstance(v, complex):
                return LIRConst(v, C128)
            raise ValueError(f"Unsupported constant literal {v!r} in @kernel")

        if isinstance(node, ast.Name):
            if node.id in self.vars_scope:
                return LIRVar(node.id, self.vars_scope[node.id])
            if node.id in self.ns:
                val = self.ns[node.id]
                if isinstance(val, bool):
                    return LIRConst(val, BOOL)
                if isinstance(val, int):
                    return LIRConst(val, I64)
                if isinstance(val, float):
                    return LIRConst(val, F64)
                if isinstance(val, complex):
                    return LIRConst(val, C128)
            raise ValueError(f"Undefined variable {node.id!r} in @kernel")

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            bname = node.value.id
            bmeta = self.bufs_scope.get(bname)
            if bmeta is None:
                raise ValueError(f"Subscript of undefined buffer {bname!r}")
            indices = self._lower_indices(node.slice, pre)
            return LIRLoad(
                buffer=bname,
                indices=indices,
                dtype=bmeta.dtype,
                address_space=bmeta.address_space,
            )

        if isinstance(node, ast.Attribute):
            if node.attr in ("real", "imag"):
                inner = self._lower_expr(node.value, pre)
                if inner.dtype.is_complex:
                    return LIRUnary(node.attr, inner, inner.dtype.component_type)
                return inner if node.attr == "real" else LIRConst(0.0, inner.dtype)
            # Captured module constant like `math.pi` or `np.pi`.
            if isinstance(node.value, ast.Name) and node.value.id in self.ns:
                val = getattr(self.ns[node.value.id], node.attr, None)
                if isinstance(val, (int, float, complex, bool)):
                    return self._lower_expr(ast.Constant(value=val), pre)
            raise ValueError(f"Unsupported attribute access: {ast.dump(node)}")

        if isinstance(node, ast.UnaryOp):
            operand = self._lower_expr(node.operand, pre)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return LIRUnary("-", operand, operand.dtype)
            if isinstance(node.op, ast.Not):
                return LIRUnary("!", self._coerce_bool(operand), BOOL)
            raise ValueError(f"Unsupported unary op: {type(node.op)}")

        if isinstance(node, ast.BinOp):
            return self._lower_binop(node, pre)

        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            acc = self._coerce_bool(self._lower_expr(node.values[0], pre))
            for v in node.values[1:]:
                rhs_b = self._coerce_bool(self._lower_expr(v, pre))
                acc = LIRBinary(op, acc, rhs_b, BOOL)
            return acc

        if isinstance(node, ast.Compare):
            return self._lower_compare(node, pre)

        if isinstance(node, ast.IfExp):
            cond = self._coerce_bool(self._lower_expr(node.test, pre))
            tval = self._lower_expr(node.body, pre)
            eval_ = self._lower_expr(node.orelse, pre)
            common = self._promote_type(tval.dtype, eval_.dtype)
            return LIRSelect(
                cond,
                self._coerce_to(tval, common),
                self._coerce_to(eval_, common),
                common,
            )

        if isinstance(node, ast.Call):
            return self._lower_call_expr(node, pre)

        raise ValueError(
            f"Unsupported expression in @kernel LIR lowering: {ast.dump(node)}"
        )

    def _lower_binop(self, node: ast.BinOp, pre: list[LIRStmt]) -> LIRExpr:
        left = self._lower_expr(node.left, pre)
        right = self._lower_expr(node.right, pre)

        if isinstance(node.op, ast.Pow):
            if isinstance(right, LIRConst) and right.dtype.is_int and right.value == 2:
                return LIRBinary("*", left, left, left.dtype)
            dt = self._promote_float_type(left.dtype, right.dtype)
            return LIRCall(
                "pow",
                (self._coerce_to(left, dt), self._coerce_to(right, dt)),
                dt,
            )

        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
        }
        op = op_map.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported binary op: {type(node.op)}")

        if op == "/":
            if left.dtype.is_complex or right.dtype.is_complex:
                common = self._promote_type(left.dtype, right.dtype)
                return LIRBinary(
                    "/",
                    self._coerce_for_complex_op(left, common),
                    self._coerce_for_complex_op(right, common),
                    common,
                )
            dt = self._promote_float_type(left.dtype, right.dtype)
            return LIRBinary(
                "/", self._coerce_to(left, dt), self._coerce_to(right, dt), dt
            )

        if op in ("//", "%"):
            return LIRBinary(op, self._coerce_int(left), self._coerce_int(right), I64)

        common = self._promote_type(left.dtype, right.dtype)
        if common.is_complex:
            return LIRBinary(
                op,
                self._coerce_for_complex_op(left, common),
                self._coerce_for_complex_op(right, common),
                common,
            )
        return LIRBinary(
            op,
            self._coerce_to(left, common),
            self._coerce_to(right, common),
            common,
        )

    def _lower_compare(self, node: ast.Compare, pre: list[LIRStmt]) -> LIRExpr:
        cmp_map = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        cur_left = self._lower_expr(node.left, pre)
        clauses: list[LIRExpr] = []
        for op_node, comp_node in zip(node.ops, node.comparators, strict=True):
            op = cmp_map.get(type(op_node))
            if op is None:
                raise ValueError(f"Unsupported comparison op: {type(op_node)}")
            cur_right = self._lower_expr(comp_node, pre)
            common = self._promote_type(cur_left.dtype, cur_right.dtype)
            clauses.append(
                LIRBinary(
                    op,
                    self._coerce_to(cur_left, common),
                    self._coerce_to(cur_right, common),
                    BOOL,
                )
            )
            cur_left = cur_right
        acc = clauses[0]
        for cl in clauses[1:]:
            acc = LIRBinary("&&", acc, cl, BOOL)
        return acc

    def _lower_call_expr(self, node: ast.Call, pre: list[LIRStmt]) -> LIRExpr:
        # 1. Method call `z.conjugate()`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "conjugate":
            val = self._lower_expr(node.func.value, pre)
            if val.dtype.is_complex:
                return LIRUnary("conj", val, val.dtype)
            return val

        # 2. Sub-`@kernel` scalar-returning call (inner-loop subroutine!).
        callee = self._resolve_callee_kernel(node.func)
        if callee is not None:
            lowered = self._lower_callee(callee)
            if lowered.kernel.return_type is None:
                raise ValueError(
                    f"Sub-kernel {callee.__name__!r} has no return value and cannot "
                    "be used inside an expression"
                )
            call_args = self._bind_callee_args(callee, lowered.kernel, node, pre)
            res_var = self._fresh(f"call_{lowered.kernel.name}")
            ret_dt = lowered.kernel.return_type
            pre.append(
                LIRKernelCall(
                    callee=lowered.kernel.name,
                    args=call_args,
                    result=res_var,
                    result_dtype=ret_dt,
                )
            )
            self.vars_scope[res_var] = ret_dt
            return LIRVar(res_var, ret_dt)

        # 3. Builtin / math / numpy intrinsics.
        fname: str | None = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = node.func.attr

        args = [self._lower_expr(a, pre) for a in node.args]

        if fname in ("float", "float64"):
            return self._coerce_to(args[0], F64)
        if fname == "float32":
            return self._coerce_to(args[0], F32)
        if fname in ("int", "int64"):
            return self._coerce_to(args[0], I64)
        if fname == "int32":
            return self._coerce_to(args[0], I32)
        if fname in ("complex", "cmplx", "complex128"):
            re_e = self._coerce_to(args[0], F64)
            im_e = (
                self._coerce_to(args[1], F64)
                if len(args) > 1
                else LIRConst(0.0, F64)
            )
            return LIRCall("cmplx", (re_e, im_e), C128)
        if fname == "complex64":
            re_e = self._coerce_to(args[0], F32)
            im_e = (
                self._coerce_to(args[1], F32)
                if len(args) > 1
                else LIRConst(0.0, F32)
            )
            return LIRCall("cmplx", (re_e, im_e), C64)
        if fname == "conj":
            return (
                LIRUnary("conj", args[0], args[0].dtype)
                if args[0].dtype.is_complex
                else args[0]
            )
        if fname in ("real", "creal"):
            return (
                LIRUnary("real", args[0], args[0].dtype.component_type)
                if args[0].dtype.is_complex
                else args[0]
            )
        if fname in ("imag", "cimag"):
            return (
                LIRUnary("imag", args[0], args[0].dtype.component_type)
                if args[0].dtype.is_complex
                else LIRConst(0.0, args[0].dtype)
            )
        if fname in ("abs", "fabs", "cabs"):
            if args[0].dtype.is_complex:
                return LIRUnary("cabs", args[0], args[0].dtype.component_type)
            return LIRCall("abs", (args[0],), args[0].dtype)
        if fname in ("exp", "cexp"):
            if args[0].dtype.is_complex:
                return LIRUnary("cexp", args[0], args[0].dtype)
            dt = F32 if args[0].dtype == F32 else F64
            return LIRCall("exp", (self._coerce_to(args[0], dt),), dt)
        if fname == "cexp_i":
            dt = C64 if args[0].dtype in (F32, C64) else C128
            return LIRUnary("cexp_i", args[0], dt)
        if fname in ("min", "max") and len(args) == 2:
            common = self._promote_type(args[0].dtype, args[1].dtype)
            return LIRBinary(
                fname,
                self._coerce_to(args[0], common),
                self._coerce_to(args[1], common),
                common,
            )
        if fname in (
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "atan2",
            "sinh",
            "cosh",
            "tanh",
            "sqrt",
            "log",
            "log2",
            "log10",
            "floor",
            "ceil",
            "fma",
            "hypot",
            "copysign",
            "pow",
        ):
            dt = (
                F32
                if all(a.dtype == F32 for a in args) and args
                else F64
            )
            return LIRCall(fname, tuple(self._coerce_to(a, dt) for a in args), dt)

        raise ValueError(
            f"Unsupported function call {fname!r} in @kernel LIR lowering"
        )

    # -------------------------------------------------------------------
    # Type Coercion Helpers
    # -------------------------------------------------------------------

    def _promote_type(self, a: LIRType, b: LIRType) -> LIRType:
        if a == b:
            return a
        if a.is_complex or b.is_complex:
            if a == C128 or b == C128 or a == F64 or b == F64 or a == I64 or b == I64:
                return C128
            return C64
        if a.is_float or b.is_float:
            return F64 if (a == F64 or b == F64 or a == I64 or b == I64) else F32
        if a.is_int and b.is_int:
            return I64
        return a

    def _promote_float_type(self, a: LIRType, b: LIRType) -> LIRType:
        if a == F32 and b == F32:
            return F32
        return F64

    def _coerce_int(self, expr: LIRExpr) -> LIRExpr:
        if expr.dtype == I64:
            return expr
        if isinstance(expr, LIRConst) and isinstance(expr.value, int):
            return LIRConst(int(expr.value), I64)
        return LIRCast(expr, I64)

    def _coerce_bool(self, expr: LIRExpr) -> LIRExpr:
        if expr.dtype == BOOL:
            return expr
        return LIRBinary("!=", expr, LIRConst(0, expr.dtype), BOOL)

    def _coerce_for_complex_op(self, expr: LIRExpr, target: LIRType) -> LIRExpr:
        if expr.dtype == target:
            return expr
        comp = target.component_type
        if expr.dtype == comp:
            return expr
        if expr.dtype.is_complex:
            # Cast complex64 <-> complex128 via component casts.
            re_e = LIRCast(LIRUnary("real", expr, expr.dtype.component_type), comp)
            im_e = LIRCast(LIRUnary("imag", expr, expr.dtype.component_type), comp)
            return LIRCall("cmplx", (re_e, im_e), target)
        return self._coerce_to(expr, comp)

    def _coerce_to(self, expr: LIRExpr, target: LIRType) -> LIRExpr:
        if expr.dtype == target:
            return expr
        if isinstance(expr, LIRConst):
            if target.is_complex and isinstance(expr.value, (int, float, complex)):
                return LIRConst(complex(expr.value), target)
            if target.is_float and isinstance(expr.value, (int, float)):
                return LIRConst(float(expr.value), target)
            if target.is_int and isinstance(expr.value, (int, float)):
                return LIRConst(int(expr.value), target)
            if target.is_bool:
                return LIRConst(bool(expr.value), target)
        if target.is_complex:
            comp = target.component_type
            if expr.dtype.is_complex:
                re_e = LIRCast(LIRUnary("real", expr, expr.dtype.component_type), comp)
                im_e = LIRCast(LIRUnary("imag", expr, expr.dtype.component_type), comp)
                return LIRCall("cmplx", (re_e, im_e), target)
            return LIRCall(
                "cmplx",
                (self._coerce_to(expr, comp), LIRConst(0.0, comp)),
                target,
            )
        return LIRCast(expr, target)


def lower_kernel_ast_to_lir(
    kernel_obj: Any,
    *,
    out_param_for_array_return: tuple[str, LIRType, tuple[LIRExpr, ...]] | None = None,
) -> LIRLoweredKernel:
    """Lower a ``@kernel`` function directly from Python AST to internal LIR."""
    parsed = _get_func_ast_and_anchors(kernel_obj)
    if parsed is None:
        kname = getattr(kernel_obj, "__name__", kernel_obj)
        raise ValueError(f"Cannot read Python source for @kernel {kname!r}")
    func_node, anchors, _src = parsed
    lowerer = _ASTToLIRLowerer(
        kernel_obj,
        func_node,
        anchors,
        out_param_for_array_return=out_param_for_array_return,
    )
    return lowerer.lower()


# Keep math referenced cleanly if needed for future constant folding.
_ = math
