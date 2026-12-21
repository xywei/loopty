"""Deterministic Python AST lifter: NumPy, SciPy, JAX, Numba, and Cython -> Loopty.

Uses only the Python standard library (:mod:`ast`, :mod:`inspect`, :mod:`re`)
so importing this module pays zero startup cost and requires none of JAX,
Numba, Cython, or SciPy to be installed at lift time.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.migrate._common import (
    CYTHON_TYPE_TO_CANONICAL,
    PY_MATH_FUNCS,
    PY_SCALAR_HINT_NAMES,
    REDUCTION_OP_TO_LOOPTY,
    assemble_draft,
    build_cpu_schedule,
    build_gpu_schedule,
    emit_dom_loops,
    pick_domain_expr,
    resolve_loopty_dtype,
    safe_ident,
    select_named_item,
    split_top_level,
    unify_array_shapes,
)
from loopty.migrate.types import MigrationDraft, SourceKind

__all__ = ["from_cython", "from_jax", "from_numba", "from_numpy", "from_scipy"]

_AST_BINOPS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}
_AST_CMPOPS: dict[type, str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_AST_AUGOPS: dict[type, str] = {
    ast.Add: "+=",
    ast.Sub: "-=",
    ast.Mult: "*=",
    ast.Div: "/=",
}


def _attr_tail(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


# {{{ Cython `.pyx` preprocessor -> clean Python + extracted types


@dataclass(frozen=True)
class _CythonParamInfo:
    name: str
    c_type: str
    rank: int


def _preprocess_cython(
    src: str, warnings: list[str]
) -> tuple[str, dict[str, _CythonParamInfo], bool]:
    param_info: dict[str, _CythonParamInfo] = {}
    used_prange = False
    lines = textwrap.dedent(src).splitlines()
    out_lines: list[str] = []
    nogil_stack: list[int] = []
    fn_pat = (
        r"^(?:cpdef|cdef|def)\s+(?:(?:void|int|long|double|float|Py_ssize_t|"
        r"bint|object|np\.\w+)\s+)?([A-Za-z_]\w*)\s*\((.*)"
    )

    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))
        while nogil_stack and stripped and indent <= nogil_stack[-1]:
            nogil_stack.pop()
        pad = " " * max(0, indent - 4 * len(nogil_stack))

        if re.match(r"^(?:from\s+\S+\s+)?cimport\b", stripped):
            used_prange |= "prange" in stripped
            i += 1
            continue
        if re.match(r"^@cython\.", stripped):
            i += 1
            continue
        if re.match(r"^with\s+(?:cython\.)?nogil\s*:\s*$", stripped):
            nogil_stack.append(indent)
            i += 1
            continue

        if re.match(fn_pat + "$", stripped) and (
            stripped.startswith(("cdef ", "cpdef "))
            or re.search(r"\[\s*:", stripped)
            or stripped.rstrip().endswith("nogil:")
        ):
            sig_buf = stripped
            while not re.search(
                r"\)\s*(?:nogil)?\s*(?:except\s+\S+)?\s*:\s*$", sig_buf
            ):
                i += 1
                if i >= len(lines):
                    break
                sig_buf += " " + lines[i].strip()
            hm = re.match(
                fn_pat + r"\)\s*(?:nogil)?\s*(?:except\s+\S+)?\s*:\s*$", sig_buf
            )
            if hm:
                clean_params: list[str] = []
                raw_ps = split_top_level(
                    hm.group(2).strip(), openers="[(", closers="])"
                )
                for p in raw_ps:
                    if mv_m := re.match(
                        r"^(?:const\s+)?([\w.\s]+?)\s*\[([^\]]+)\]\s+([A-Za-z_]\w*)$",
                        p,
                    ):
                        ctype, slices, pname = (
                            mv_m.group(1).strip(),
                            mv_m.group(2),
                            mv_m.group(3),
                        )
                        if ndim_m := re.search(r"ndim\s*=\s*(\d+)", slices):
                            rank = int(ndim_m.group(1))
                            ctype = slices.split(",")[0].strip()
                        else:
                            rank = slices.count(",") + 1
                        param_info[pname] = _CythonParamInfo(pname, ctype, rank)
                        clean_params.append(pname)
                    elif sc_m := re.match(
                        r"^(?:const\s+)?([\w.\s]+?)\s+([A-Za-z_]\w*)(?:\s*=\s*.+)?$",
                        p,
                    ):
                        pname = sc_m.group(2)
                        param_info[pname] = _CythonParamInfo(
                            pname, sc_m.group(1).strip(), 0
                        )
                        clean_params.append(pname)
                    else:
                        clean_params.append(p)
                out_lines.append(f"{pad}def {hm.group(1)}({', '.join(clean_params)}):")
                i += 1
                continue

        if stripped.startswith("cdef "):
            init_m = re.match(
                r"^(?:const\s+)?(?:unsigned\s+)?(?:Py_ssize_t|ssize_t|size_t|"
                r"long\s+long|double\s+complex|float\s+complex|double|float|"
                r"int|long|bint|np\.\w+)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
                stripped[5:].strip(),
            )
            if init_m:
                rhs = re.sub(r"<\s*[\w.\s]+\s*>", "", init_m.group(2))
                out_lines.append(f"{pad}{init_m.group(1)} = {rhs}")
            i += 1
            continue

        cleaned = re.sub(
            r"\bprange\s*\(([^,)]+)(?:\s*,\s*[^)]*)?\)", r"prange(\1)", stripped
        )
        used_prange |= "prange(" in cleaned
        cleaned = re.sub(r"<\s*(?:double|float|int|long|Py_ssize_t)\s*>", "", cleaned)
        out_lines.append(f"{pad}{cleaned}" if cleaned else "")
        i += 1

    return "\n".join(out_lines), param_info, used_prange


# }}}


# {{{ AST expression emitter


def _emit_ast_expr(
    node: ast.AST,
    *,
    math_imports: set[str],
    warnings: list[str],
    var_subst: Mapping[str, str] | None = None,
) -> str:
    subs = var_subst or {}

    def rec(n: ast.AST) -> str:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool):
                return "True" if n.value else "False"
            return repr(n.value)
        if isinstance(n, ast.Name):
            return subs.get(n.id, n.id)
        if isinstance(n, ast.Subscript):
            sl = n.slice
            idx_s = (
                ", ".join(rec(e) for e in sl.elts)
                if isinstance(sl, ast.Tuple)
                else rec(sl)
            )
            return f"{rec(n.value)}[{idx_s}]"
        if isinstance(n, ast.UnaryOp):
            op_s = rec(n.operand)
            if isinstance(n.op, ast.USub):
                return f"(-{op_s})"
            if isinstance(n.op, ast.UAdd):
                return op_s
            if isinstance(n.op, ast.Not):
                return f"(not {op_s})"
        if isinstance(n, ast.BinOp) and (sym := _AST_BINOPS.get(type(n.op))):
            return f"({rec(n.left)} {sym} {rec(n.right)})"
        if isinstance(n, ast.BoolOp):
            joiner = " and " if isinstance(n.op, ast.And) else " or "
            return f"({joiner.join(rec(v) for v in n.values)})"
        if isinstance(n, ast.Compare):
            parts = [rec(n.left)]
            for op, comp in zip(n.ops, n.comparators, strict=True):
                parts.extend((_AST_CMPOPS.get(type(op), "=="), rec(comp)))
            return f"({' '.join(parts)})"
        if isinstance(n, ast.IfExp):
            math_imports.add("where")
            return f"where({rec(n.test)}, {rec(n.body)}, {rec(n.orelse)})"
        if isinstance(n, ast.Call):
            tail = _attr_tail(n.func)
            args = [rec(a) for a in n.args]
            if tail == "expit" and len(args) == 1:
                math_imports.add("exp")
                return f"(1.0 / (1.0 + exp(-({args[0]}))))"
            if tail == "square" and len(args) == 1:
                return f"({args[0]} * {args[0]})"
            if tail == "reciprocal" and len(args) == 1:
                return f"(1.0 / {args[0]})"
            if tail == "clip" and len(args) == 3:
                math_imports.update({"fmax", "fmin"})
                return f"fmin(fmax({args[0]}, {args[1]}), {args[2]})"
            if tail in PY_MATH_FUNCS:
                mapped = PY_MATH_FUNCS[tail]
                if mapped != "abs":
                    math_imports.add(mapped)
                return f"{mapped}({', '.join(args)})"
            warnings.append(
                f"Call to {ast.unparse(n.func)!r} preserved verbatim; "
                "verify Loopty support."
            )
            return f"{ast.unparse(n.func)}({', '.join(args)})"
        return ast.unparse(n)

    return rec(node)


# }}}


# {{{ Loop-based kernel lifter (Numba @njit / @cuda.jit, Cython, explicit loops)


def _is_range_call(node: ast.AST) -> tuple[bool, list[ast.AST]] | None:
    if isinstance(node, ast.Call) and (tail := _attr_tail(node.func)) in (
        "range",
        "prange",
    ):
        return tail == "prange", list(node.args)
    return None


def _is_cuda_grid_call(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Call)
        and (
            _dotted_name(node.func).endswith("cuda.grid")
            or _dotted_name(node.func) == "grid"
        )
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, int)
    ):
        return int(node.args[0].value)
    return None


def _is_cuda_thread_expr(node: ast.AST) -> int | None:
    src = ast.unparse(node).replace(" ", "")
    for axis, ch in enumerate(("x", "y", "z")):
        if f"blockIdx.{ch}" in src and f"threadIdx.{ch}" in src:
            return axis
    return None


def _shape_ref(node: ast.AST) -> tuple[str, int] | None:
    if (
        isinstance(node, ast.Call)
        and _attr_tail(node.func) == "len"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
    ):
        return node.args[0].id, 0
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "shape"
        and isinstance(node.value.value, ast.Name)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        return node.value.value.id, int(node.slice.value)
    return None


def _bound_token(rhs: ast.AST) -> str:
    if (sr := _shape_ref(rhs)) is not None:
        return f"{sr[0]}_d{sr[1]}"
    return rhs.id if isinstance(rhs, ast.Name) else ast.unparse(rhs)


def _extract_grid_cmp_bounds(
    test: ast.AST, grid_names: set[str], *, negated: bool
) -> tuple[dict[str, str], list[ast.AST]]:
    bool_op, cmp_op = (ast.Or, ast.GtE) if negated else (ast.And, ast.Lt)
    clauses = (
        list(test.values)
        if isinstance(test, ast.BoolOp) and isinstance(test.op, bool_op)
        else [test]
    )
    bounds: dict[str, str] = {}
    leftover: list[ast.AST] = []
    for cl in clauses:
        if (
            isinstance(cl, ast.Compare)
            and len(cl.ops) == 1
            and isinstance(cl.ops[0], cmp_op)
            and isinstance(cl.left, ast.Name)
            and cl.left.id in grid_names
        ):
            bounds[cl.left.id] = _bound_token(cl.comparators[0])
        else:
            leftover.append(cl)
    return bounds, leftover


def _match_py_sum_reduction(
    st: ast.stmt, nxt: ast.stmt
) -> tuple[str, str, ast.AST] | None:
    """Match ``acc = 0.0; for k in range(...): acc += expr`` -> ``(acc, k, expr)``."""
    if not (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and isinstance(st.value, ast.Constant)
        and st.value.value in (0, 0.0)
        and isinstance(nxt, ast.For)
        and _is_range_call(nxt.iter) is not None
        and isinstance(nxt.target, ast.Name)
        and len(nxt.body) == 1
    ):
        return None
    acc_var, inner_st = st.targets[0].id, nxt.body[0]
    if (
        isinstance(inner_st, ast.AugAssign)
        and isinstance(inner_st.op, ast.Add)
        and isinstance(inner_st.target, ast.Name)
        and inner_st.target.id == acc_var
    ):
        return acc_var, nxt.target.id, inner_st.value
    if (
        isinstance(inner_st, ast.Assign)
        and len(inner_st.targets) == 1
        and isinstance(inner_st.targets[0], ast.Name)
        and inner_st.targets[0].id == acc_var
        and isinstance(inner_st.value, ast.BinOp)
        and isinstance(inner_st.value.op, ast.Add)
        and isinstance(inner_st.value.left, ast.Name)
        and inner_st.value.left.id == acc_var
    ):
        return acc_var, nxt.target.id, inner_st.value.right
    return None


def _lift_loop_function(
    fn_node: ast.FunctionDef,
    *,
    source_kind: SourceKind,
    kname: str,
    shapes: Mapping[str, Sequence[str | int]] | None,
    dtype: Any,
    cython_info: Mapping[str, _CythonParamInfo],
    used_prange: bool,
    warnings: list[str],
) -> MigrationDraft:
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()
    param_names = [a.arg for a in fn_node.args.args]
    param_set = set(param_names)

    is_cuda_jit = False
    is_parallel_dec = used_prange
    for dec in fn_node.decorator_list:
        dtxt = ast.unparse(dec).replace(" ", "")
        is_cuda_jit |= "cuda.jit" in dtxt
        is_parallel_dec |= "parallel=True" in dtxt
        if "fastmath=True" in dtxt:
            warnings.append(
                "Legacy decorator enabled fastmath=True; Loopty preserves exact/IEEE "
                "semantics by default (use Schedule.with_host_isa() for FMA)."
            )

    size_aliases: dict[str, tuple[str, int]] = {}
    grid_vars: list[tuple[str, int]] = []
    grid_bounds: dict[str, str] = {}
    parallel_loops: set[str] = set()
    body_stmts: list[ast.stmt] = []
    extra_guards: list[ast.AST] = []

    def _preprocess_stmts(stmts: list[ast.stmt]) -> None:
        gnames = {g for g, _ in grid_vars}
        for st in stmts:
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                tgt = st.targets[0]
                if isinstance(tgt, ast.Name):
                    if (sr := _shape_ref(st.value)) is not None:
                        size_aliases[tgt.id] = sr
                        continue
                    if _is_cuda_grid_call(st.value) == 1:
                        grid_vars.append((tgt.id, 0))
                        gnames.add(tgt.id)
                        continue
                    if (cax := _is_cuda_thread_expr(st.value)) is not None:
                        grid_vars.append((tgt.id, cax))
                        gnames.add(tgt.id)
                        continue
                elif isinstance(tgt, ast.Tuple):
                    if (
                        isinstance(st.value, ast.Attribute)
                        and st.value.attr == "shape"
                        and isinstance(st.value.value, ast.Name)
                    ):
                        for ax_i, elt in enumerate(tgt.elts):
                            if isinstance(elt, ast.Name):
                                size_aliases[elt.id] = (st.value.value.id, ax_i)
                        continue
                    if _is_cuda_grid_call(st.value) == len(tgt.elts):
                        for ax_i, elt in enumerate(tgt.elts):
                            if isinstance(elt, ast.Name):
                                grid_vars.append((elt.id, ax_i))
                                gnames.add(elt.id)
                        continue
            if isinstance(st, ast.If) and not st.orelse and gnames:
                if len(st.body) == 1 and isinstance(st.body[0], ast.Return):
                    fb, leftover = _extract_grid_cmp_bounds(
                        st.test, gnames, negated=True
                    )
                    if fb and not leftover:
                        grid_bounds.update(fb)
                        continue
                fb, leftover = _extract_grid_cmp_bounds(st.test, gnames, negated=False)
                if fb:
                    grid_bounds.update(fb)
                    extra_guards.extend(leftover)
                    _preprocess_stmts(st.body)
                    continue
            body_stmts.append(st)

    _preprocess_stmts(list(fn_node.body))

    written_arrays: set[str] = set()
    array_ranks = {p: info.rank for p, info in cython_info.items() if info.rank > 0}
    if shapes:
        array_ranks.update({p: len(sh) for p, sh in shapes.items() if sh})
    array_axis_vars: dict[tuple[str, int], set[str]] = {}
    var_bounds = {g: grid_bounds[g] for g, _ in grid_vars if g in grid_bounds}

    body_mod = ast.Module(body=body_stmts, type_ignores=[])
    for node in ast.walk(body_mod):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if (rc := _is_range_call(node.iter)) is not None:
                is_par, rargs = rc
                if is_par:
                    parallel_loops.add(node.target.id)
                var_bounds[node.target.id] = _bound_token(
                    rargs[0] if len(rargs) == 1 else rargs[1]
                )
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Subscript)
                    and isinstance(t.value, ast.Name)
                    and t.value.id in param_set
                ):
                    written_arrays.add(t.value.id)
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Subscript)
            and isinstance(node.target.value, ast.Name)
            and node.target.value.id in param_set
        ):
            written_arrays.add(node.target.value.id)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in param_set
        ):
            aname = node.value.id
            sl = node.slice
            elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
            array_ranks[aname] = max(array_ranks.get(aname, 0), len(elts))
            for ax_i, elt in enumerate(elts):
                if isinstance(elt, ast.Name):
                    array_axis_vars.setdefault((aname, ax_i), set()).add(elt.id)

    array_shapes, shape_sizes, resolved_bounds, unifier = unify_array_shapes(
        param_names,
        array_ranks,
        size_aliases,
        array_axis_vars,
        var_bounds,
        explicit_shapes=shapes,
    )

    internal_out: str | None = None
    filtered: list[ast.stmt] = []
    for st in body_stmts:
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.Call)
            and _attr_tail(st.value.func)
            in ("zeros", "empty", "zeros_like", "empty_like")
        ):
            out_v = st.targets[0].id
            internal_out = out_v
            written_arrays.add(out_v)
            if out_v not in array_shapes:
                for sub_n in ast.walk(body_mod):
                    if (
                        isinstance(sub_n, ast.Subscript)
                        and isinstance(sub_n.value, ast.Name)
                        and sub_n.value.id == out_v
                    ):
                        sl = sub_n.slice
                        elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
                        dims = tuple(
                            resolved_bounds[e.id]
                            if isinstance(e, ast.Name) and e.id in resolved_bounds
                            else unifier.clean_dim(f"{out_v}_d{ax_i}")
                            for ax_i, e in enumerate(elts)
                        )
                        array_shapes[out_v] = dims
                        shape_sizes.update(d for d in dims if d.isidentifier())
                        break
            continue
        if (
            isinstance(st, ast.Return)
            and isinstance(st.value, ast.Name)
            and st.value.id == internal_out
        ):
            continue
        filtered.append(st)
    body_stmts = filtered

    def _param_dtype(pname: str) -> str:
        if pname in cython_info:
            return resolve_loopty_dtype(
                cython_info[pname].c_type,
                need_numpy=need_numpy,
                loopty_imports=loopty_imports,
                aliases=CYTHON_TYPE_TO_CANONICAL,
            )
        return resolve_loopty_dtype(
            dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
        )

    param_lines: list[str] = []
    extracted_args: list[str] = []
    extracted_sizes: list[str] = []
    for pname in param_names:
        if pname not in array_shapes and pname in shape_sizes:
            extracted_sizes.append(pname)
            continue
        extracted_args.append(pname)
        if pname in array_shapes:
            axes_s = ", ".join(f"Fin[{d}]" for d in array_shapes[pname])
            param_lines.append(f"    {pname}: Arr[{axes_s}, {_param_dtype(pname)}],")
        else:
            param_lines.append(f"    {pname}: {_param_dtype(pname)},")
    if internal_out is not None and internal_out not in param_set:
        extracted_args.append(internal_out)
        axes_s = ", ".join(f"Fin[{d}]" for d in array_shapes.get(internal_out, ("n",)))
        dt_s = resolve_loopty_dtype(
            dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
        )
        param_lines.append(f"    {internal_out}: Arr[{axes_s}, {dt_s}],")
    extracted_sizes.extend(s for s in sorted(shape_sizes) if s not in extracted_sizes)

    def emit(n: ast.AST) -> str:
        return _emit_ast_expr(n, math_imports=math_imports, warnings=warnings)

    def dom(dim_name: str, scope: Mapping[str, str]) -> str:
        return pick_domain_expr(dim_name, array_shapes, written_arrays, scope)[0]

    body_lines: list[str] = []
    indent_level = 1
    in_scope: dict[str, str] = {}
    for gname, _ax in grid_vars:
        dim_b = resolved_bounds.get(gname)
        if dim_b is None and written_arrays:
            dim_b = array_shapes[min(written_arrays)][0]
        dim_b = dim_b or "n"
        pad = "    " * indent_level
        body_lines.append(f"{pad}for {gname} in {dom(dim_b, in_scope)}:")
        in_scope[gname] = dim_b
        indent_level += 1
    if extra_guards:
        cond_s = " and ".join(emit(g) for g in extra_guards)
        body_lines.append(f"{'    ' * indent_level}if {cond_s}:")
        indent_level += 1

    def _emit_body(stmts: list[ast.stmt], level: int, scope: dict[str, str]) -> None:
        idx = 0
        while idx < len(stmts):
            st, pad = stmts[idx], "    " * level
            if idx + 1 < len(stmts) and (
                red := _match_py_sum_reduction(st, stmts[idx + 1])
            ):
                acc_var, kvar, red_rhs = red
                loopty_imports.add("reduce_sum")
                kdom = dom(resolved_bounds.get(kvar, "n"), scope)
                rcall = f"reduce_sum({emit(red_rhs)} for {kvar} in {kdom})"
                if (
                    idx + 2 < len(stmts)
                    and isinstance(stmts[idx + 2], ast.Assign)
                    and len(stmts[idx + 2].targets) == 1
                    and isinstance(stmts[idx + 2].value, ast.Name)
                    and stmts[idx + 2].value.id == acc_var
                ):
                    lhs_s = emit(stmts[idx + 2].targets[0])
                    body_lines.append(f"{pad}{lhs_s} = {rcall}")
                    idx += 3
                    continue
                body_lines.append(f"{pad}{acc_var} = {rcall}")
                idx += 2
                continue

            if (
                isinstance(st, ast.For)
                and isinstance(st.target, ast.Name)
                and (rc := _is_range_call(st.iter)) is not None
            ):
                is_par, rargs = rc
                ivar = st.target.id
                if is_par:
                    parallel_loops.add(ivar)
                ibound = resolved_bounds.get(ivar, "n")
                body_lines.append(f"{pad}for {ivar} in {dom(ibound, scope)}:")
                clvl = level + 1
                if len(rargs) >= 2 and not (
                    isinstance(rargs[0], ast.Constant) and rargs[0].value == 0
                ):
                    body_lines.append(f"{'    ' * clvl}if {ivar} >= {emit(rargs[0])}:")
                    clvl += 1
                _emit_body(st.body, clvl, {**scope, ivar: ibound})
            elif isinstance(st, ast.If):
                body_lines.append(f"{pad}if {emit(st.test)}:")
                _emit_body(st.body, level + 1, scope)
                if st.orelse:
                    body_lines.append(f"{pad}else:")
                    _emit_body(st.orelse, level + 1, scope)
            elif isinstance(st, ast.Assign) and len(st.targets) == 1:
                body_lines.append(f"{pad}{emit(st.targets[0])} = {emit(st.value)}")
            elif isinstance(st, ast.AugAssign):
                op_s = _AST_AUGOPS.get(type(st.op), "+=")
                body_lines.append(f"{pad}{emit(st.target)} {op_s} {emit(st.value)}")
            elif not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant)):
                warnings.append(
                    f"Unrecognized statement in {kname!r} preserved as comment: "
                    f"{ast.unparse(st)!r}"
                )
                body_lines.append(f"{pad}# TODO: {ast.unparse(st)}")
            idx += 1

    _emit_body(body_stmts, indent_level, in_scope)
    if not body_lines:
        body_lines.append("    pass")

    if is_cuda_jit or grid_vars:
        schedule_source = build_gpu_schedule(kname, [g for g, _ in grid_vars])
    else:
        if not parallel_loops and is_parallel_dec:
            warnings.append(
                "Legacy kernel specified parallel=True; apply Schedule.parallel(...) "
                "on the outermost independent loop."
            )
        schedule_source = build_cpu_schedule(
            kname, parallel_var=min(parallel_loops) if parallel_loops else None
        )

    return assemble_draft(
        kname=kname,
        source_kind=source_kind,
        param_lines=param_lines,
        body_lines=body_lines,
        schedule_source=schedule_source,
        loopty_imports=loopty_imports,
        math_imports=math_imports,
        need_numpy=need_numpy,
        warnings=warnings,
        extracted_args=extracted_args,
        extracted_sizes=extracted_sizes,
    )


# }}}


# {{{ Vectorized Array-Expression Lifter (NumPy / SciPy / JAX)


def _parse_einsum_subscripts(spec: str) -> tuple[list[str], str]:
    clean = spec.replace(" ", "")
    if "->" in clean:
        lhs, rhs = clean.split("->", 1)
        return lhs.split(","), rhs
    in_subs = clean.split(",")
    counts: dict[str, int] = {}
    for sub in in_subs:
        for ch in sub:
            counts[ch] = counts.get(ch, 0) + 1
    return in_subs, "".join(sorted(ch for ch, ct in counts.items() if ct == 1))


def _eval_int_ast(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return -int(node.operand.value)
    return None


def _extract_stencil_slices(
    node: ast.AST, param_set: set[str]
) -> dict[str, list[tuple[tuple[int, int], ...]]]:
    found: dict[str, list[tuple[tuple[int, int], ...]]] = {}
    for sub in ast.walk(node):
        if (
            not isinstance(sub, ast.Subscript)
            or not isinstance(sub.value, ast.Name)
            or sub.value.id not in param_set
        ):
            continue
        sl = sub.slice
        elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        if not any(isinstance(e, ast.Slice) for e in elts):
            continue
        sl_tuple: list[tuple[int, int]] = []
        for e in elts:
            if not (isinstance(e, ast.Slice) and e.step is None):
                break
            lo, hi = _eval_int_ast(e.lower) or 0, _eval_int_ast(e.upper) or 0
            if lo < 0 or hi > 0:
                break
            sl_tuple.append((lo, hi))
        else:
            found.setdefault(sub.value.id, []).append(tuple(sl_tuple))
    return found


def _get_kw_int(call: ast.Call, name: str) -> int | None:
    return next(
        (_eval_int_ast(kw.value) for kw in call.keywords if kw.arg == name), None
    )


def _get_kw_bool(call: ast.Call, name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant):
            return bool(kw.value.value)
    return False


def _match_reduction_call(
    node: ast.AST, param_set: set[str]
) -> tuple[str, ast.AST, int | None, bool] | None:
    if not isinstance(node, ast.Call):
        return None
    tail = _attr_tail(node.func)
    if tail not in ("sum", "max", "amax", "min", "amin", "mean"):
        return None
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in param_set
    ):
        target_expr: ast.AST = node.func.value
        axis = _get_kw_int(node, "axis")
        if axis is None and node.args:
            axis = _eval_int_ast(node.args[0])
    elif node.args:
        target_expr = node.args[0]
        axis = _get_kw_int(node, "axis")
        if axis is None and len(node.args) >= 2:
            axis = _eval_int_ast(node.args[1])
    else:
        return None
    return (
        {"amax": "max", "amin": "min"}.get(tail, tail),
        target_expr,
        axis,
        _get_kw_bool(node, "keepdims"),
    )


def _emit_guarded_reduction(
    rop: str,
    lhs: str,
    red_s: str,
    guard_expr: str,
    *,
    outer_line: str | None = None,
    mean_denom: str | None = None,
) -> list[str]:
    rhs = f"{red_s} / {mean_denom}" if (rop == "mean" and mean_denom) else red_s
    lines: list[str] = []
    lvl = 1
    if outer_line is not None:
        lines.append(f"    {outer_line}")
        lvl = 2
    if rop in ("max", "min", "mean"):
        lines.append(f"{'    ' * lvl}if {guard_expr}:")
        lvl += 1
    lines.append(f"{'    ' * lvl}{lhs} = {rhs}")
    return lines


def _lift_array_function(
    fn_node: ast.FunctionDef,
    *,
    source_kind: SourceKind,
    kname: str,
    shapes: Mapping[str, Sequence[str | int]] | None,
    dtype: Any,
    warnings: list[str],
) -> MigrationDraft:
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()
    dt_s = resolve_loopty_dtype(
        dtype, need_numpy=need_numpy, loopty_imports=loopty_imports
    )

    param_names = [a.arg for a in fn_node.args.args]
    param_set = set(param_names)
    n_def = len(fn_node.args.defaults)
    default_params = set(param_names[len(param_names) - n_def :]) if n_def else set()
    scalar_anns = {
        "float",
        "int",
        "bool",
        "real",
        "complex",
        "np.float32",
        "np.float64",
    }

    scalar_params: set[str] = set()
    for a in fn_node.args.args:
        if shapes and a.arg in shapes:
            if not shapes[a.arg]:
                scalar_params.add(a.arg)
            continue
        ann_s = ast.unparse(a.annotation).lower() if a.annotation is not None else ""
        if (
            ann_s in scalar_anns
            or a.arg in default_params
            or a.arg in PY_SCALAR_HINT_NAMES
        ):
            scalar_params.add(a.arg)

    assigns: list[tuple[str, ast.AST]] = []
    ret_expr: ast.AST | None = None
    for st in fn_node.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        ):
            assigns.append((st.targets[0].id, st.value))
        elif isinstance(st, ast.Return) and st.value is not None:
            ret_expr = st.value
        else:
            warnings.append(
                f"Statement {ast.unparse(st)!r} in vectorized function {kname!r} "
                "was not directly lowered; review output."
            )
    if ret_expr is None:
        raise ValueError(
            f"Vectorized function {kname!r} has no return expression to lift."
        )

    out_name = "out" if "out" not in param_set else "result"

    def _shape_or(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
        if shapes and name in shapes:
            return tuple(str(d) for d in shapes[name])
        return default

    def _build_draft(
        array_shapes: Mapping[str, tuple[str, ...]],
        out_shape: tuple[str, ...],
        body_lines: list[str],
        explicit_scalars: set[str],
    ) -> MigrationDraft:
        param_lines: list[str] = []
        extracted_args: list[str] = []
        extracted_sizes: list[str] = []

        def _rec_dims(sh: tuple[str, ...]) -> str:
            for d in sh:
                for tok in re.findall(r"[A-Za-z_]\w*", d):
                    if tok not in extracted_sizes:
                        extracted_sizes.append(tok)
            return ", ".join(f"Fin[{d}]" for d in sh)

        for pname in param_names:
            extracted_args.append(pname)
            if pname in explicit_scalars:
                param_lines.append(f"    {pname}: {dt_s},")
            else:
                param_lines.append(
                    f"    {pname}: Arr[{_rec_dims(array_shapes[pname])}, {dt_s}],"
                )
        extracted_args.append(out_name)
        param_lines.append(f"    {out_name}: Arr[{_rec_dims(out_shape)}, {dt_s}],")
        return assemble_draft(
            kname=kname,
            source_kind=source_kind,
            param_lines=param_lines,
            body_lines=body_lines,
            schedule_source=build_cpu_schedule(kname),
            loopty_imports=loopty_imports,
            math_imports=math_imports,
            need_numpy=need_numpy,
            warnings=warnings,
            extracted_args=extracted_args,
            extracted_sizes=extracted_sizes,
        )

    # 1. `np.einsum` / `jnp.einsum`
    if (
        not assigns
        and isinstance(ret_expr, ast.Call)
        and _attr_tail(ret_expr.func) == "einsum"
        and len(ret_expr.args) >= 2
        and isinstance(ret_expr.args[0], ast.Constant)
        and isinstance(ret_expr.args[0].value, str)
    ):
        in_subs, out_sub = _parse_einsum_subscripts(ret_expr.args[0].value)
        operands = ret_expr.args[1:]
        if len(in_subs) == len(operands) and all(
            isinstance(o, ast.Name) for o in operands
        ):
            op_names = [o.id for o in operands if isinstance(o, ast.Name)]
            idx_to_dim: dict[str, str] = {}
            for sub in (*in_subs, out_sub):
                for ch in sub:
                    idx_to_dim.setdefault(ch, f"n_{ch}")
            if shapes:
                for oname, sub in zip(op_names, in_subs, strict=True):
                    if oname in shapes and len(shapes[oname]) == len(sub):
                        for ch, d in zip(sub, shapes[oname], strict=True):
                            idx_to_dim[ch] = str(d)

            array_shapes = {
                oname: tuple(idx_to_dim[ch] for ch in sub)
                for oname, sub in zip(op_names, in_subs, strict=True)
            }
            out_indices = list(out_sub)
            red_indices = list(
                dict.fromkeys(
                    ch for sub in in_subs for ch in sub if ch not in out_indices
                )
            )
            out_shape = (
                tuple(idx_to_dim[ch] for ch in out_indices) if out_indices else ("1",)
            )
            prod_expr = " * ".join(
                f"{oname}[{', '.join(sub)}]"
                for oname, sub in zip(op_names, in_subs, strict=True)
            )
            body_lines = emit_dom_loops(out_name, out_indices)
            in_scope = {ch: idx_to_dim[ch] for ch in out_indices}
            lhs = (
                f"{out_name}[{', '.join(out_indices)}]"
                if out_indices
                else f"{out_name}[0]"
            )
            if red_indices:
                loopty_imports.add("reduce_sum")
                all_shapes = {**array_shapes, out_name: out_shape}
                clauses: list[str] = []
                red_scope = dict(in_scope)
                for rch in red_indices:
                    rdom, _ = pick_domain_expr(
                        idx_to_dim[rch], all_shapes, {out_name}, red_scope
                    )
                    clauses.append(f"for {rch} in {rdom}")
                    red_scope[rch] = idx_to_dim[rch]
                rhs = f"reduce_sum({prod_expr} {' '.join(clauses)})"
            else:
                rhs = prod_expr
            body_lines.append(f"{'    ' * (len(out_indices) + 1)}{lhs} = {rhs}")
            return _build_draft(
                array_shapes,
                out_shape,
                body_lines,
                {p for p in param_names if p not in array_shapes},
            )

    # 2. Matrix multiply (`A @ B`, `matmul`, `dot`, `outer`)
    if not assigns:
        mm_pair: tuple[str, str, str] | None = None
        if (
            isinstance(ret_expr, ast.BinOp)
            and isinstance(ret_expr.op, ast.MatMult)
            and isinstance(ret_expr.left, ast.Name)
            and isinstance(ret_expr.right, ast.Name)
        ):
            mm_pair = ("matmul", ret_expr.left.id, ret_expr.right.id)
        elif (
            isinstance(ret_expr, ast.Call)
            and (tail := _attr_tail(ret_expr.func)) in ("matmul", "dot", "outer")
            and len(ret_expr.args) == 2
            and isinstance(ret_expr.args[0], ast.Name)
            and isinstance(ret_expr.args[1], ast.Name)
        ):
            mm_pair = (tail, ret_expr.args[0].id, ret_expr.args[1].id)

        if mm_pair is not None:
            kind_mm, lhs_n, rhs_n = mm_pair
            scalars_mm = {p for p in param_names if p not in (lhs_n, rhs_n)}
            if kind_mm == "outer":
                sh_a, sh_b = _shape_or(lhs_n, ("m",)), _shape_or(rhs_n, ("n",))
                body_lines = [
                    *emit_dom_loops(out_name, ("i", "j")),
                    f"            {out_name}[i, j] = {lhs_n}[i] * {rhs_n}[j]",
                ]
                return _build_draft(
                    {lhs_n: sh_a, rhs_n: sh_b},
                    (sh_a[0], sh_b[0]),
                    body_lines,
                    scalars_mm,
                )
            rank_a = len(shapes[lhs_n]) if shapes and lhs_n in shapes else 2
            rank_b = len(shapes[rhs_n]) if shapes and rhs_n in shapes else 2
            if rank_a == 2 and rank_b in (1, 2):
                loopty_imports.add("reduce_sum")
                sh_a = _shape_or(lhs_n, ("m", "k"))
                if rank_b == 2:
                    sh_b = _shape_or(rhs_n, (sh_a[1], "n"))
                    out_sh: tuple[str, ...] = (sh_a[0], sh_b[1])
                    body_lines = [
                        *emit_dom_loops(out_name, ("i", "j")),
                        f"            {out_name}[i, j] = reduce_sum("
                        f"{lhs_n}[i, t] * {rhs_n}[t, j] for t in {rhs_n}.dom)",
                    ]
                else:
                    sh_b = _shape_or(rhs_n, (sh_a[1],))
                    out_sh = (sh_a[0],)
                    body_lines = [
                        f"    for i in {out_name}.dom:",
                        f"        {out_name}[i] = reduce_sum("
                        f"{lhs_n}[i, t] * {rhs_n}[t] for t in {rhs_n}.dom)",
                    ]
                return _build_draft(
                    {lhs_n: sh_a, rhs_n: sh_b}, out_sh, body_lines, scalars_mm
                )

    # 3. `scipy.special.softmax(x, axis=-1)`
    if (
        not assigns
        and isinstance(ret_expr, ast.Call)
        and _attr_tail(ret_expr.func) == "softmax"
        and len(ret_expr.args) == 1
        and isinstance(ret_expr.args[0], ast.Name)
    ):
        x_name = ret_expr.args[0].id
        sh_x = _shape_or(x_name, ("m", "n"))
        if len(sh_x) == 2:
            loopty_imports.update({"reduce_max", "reduce_sum"})
            math_imports.add("exp")
            m_red = f"reduce_max({x_name}[i, t_m] for t_m in {x_name}.dom[i])"
            s_red = (
                f"reduce_sum(exp({x_name}[i, t_s] - m_val) for t_s in {x_name}.dom[i])"
            )
            body_lines = [
                f"    for i in {out_name}.dom:",
                f"        if {x_name}.dom[i].size > 0:",
                f"            m_val = {m_red}",
                f"            s_val = {s_red}",
                f"            for j in {out_name}.dom[i]:",
                f"                {out_name}[i, j] = "
                f"exp({x_name}[i, j] - m_val) / s_val",
            ]
            return _build_draft(
                {x_name: sh_x},
                sh_x,
                body_lines,
                {p for p in param_names if p != x_name},
            )

    # 4. 1D / 2D Slice Stencils
    if not assigns and (stencil_map := _extract_stencil_slices(ret_expr, param_set)):
        rank = len(next(iter(stencil_map.values()))[0])
        out_dims = tuple(["n", "m", "p"][:rank])
        idx_vars = ["i", "j", "k"][:rank]
        array_shapes = {}
        for aname, sls in stencil_map.items():
            dims_s = []
            for ax in range(rank):
                halo = max(sl[ax][0] - sl[ax][1] for sl in sls)
                dims_s.append(f"{out_dims[ax]} + {halo}" if halo > 0 else out_dims[ax])
            array_shapes[aname] = tuple(dims_s)

        class _StencilRewriter(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                if isinstance(node.value, ast.Name) and node.value.id in stencil_map:
                    sl = node.slice
                    elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
                    new_idx: list[ast.expr] = []
                    for ax_i, e in enumerate(elts):
                        assert isinstance(e, ast.Slice)
                        lo = _eval_int_ast(e.lower) or 0
                        ivar: ast.expr = ast.Name(id=idx_vars[ax_i], ctx=ast.Load())
                        if lo != 0:
                            ivar = ast.BinOp(
                                left=ivar, op=ast.Add(), right=ast.Constant(value=lo)
                            )
                        new_idx.append(ivar)
                    new_sl: ast.expr = (
                        ast.Tuple(elts=new_idx, ctx=ast.Load())
                        if len(new_idx) > 1
                        else new_idx[0]
                    )
                    return ast.Subscript(value=node.value, slice=new_sl, ctx=ast.Load())
                return self.generic_visit(node)

        rewritten = _StencilRewriter().visit(
            ast.parse(ast.unparse(ret_expr), mode="eval").body
        )
        rhs_s = _emit_ast_expr(rewritten, math_imports=math_imports, warnings=warnings)
        body_lines = [
            *emit_dom_loops(out_name, idx_vars),
            f"{'    ' * (rank + 1)}{out_name}[{', '.join(idx_vars)}] = {rhs_s}",
        ]
        return _build_draft(
            array_shapes,
            out_dims,
            body_lines,
            {p for p in param_names if p not in array_shapes},
        )

    # 5. Axis reductions (`np.sum`, `np.max`, `np.min`, `np.mean`)
    red_match = _match_reduction_call(ret_expr, param_set) if not assigns else None
    if red_match is not None and isinstance(red_match[1], ast.Name):
        rop, target_node, axis, keepdims = red_match
        arr_n = target_node.id
        sh = _shape_or(arr_n, ("m", "n") if axis is not None else ("n",))
        rank = len(sh)
        explicit_scalars = {p for p in param_names if p != arr_n}
        op_fn = REDUCTION_OP_TO_LOOPTY[rop]
        loopty_imports.add(op_fn)

        if axis is None:
            idx_vars = ["i", "j", "k"][:rank]
            clauses = " ".join(
                f"for {iv} in {arr_n}.dom"
                if ax_i == 0
                else f"for {iv} in {arr_n}.dom[{', '.join(idx_vars[:ax_i])}]"
                for ax_i, iv in enumerate(idx_vars)
            )
            call_s = f"{op_fn}({arr_n}[{', '.join(idx_vars)}] {clauses})"
            size_expr = " * ".join(
                f"{arr_n}.dom.size" if ax_i == 0 else f"{arr_n}.dom[0].size"
                for ax_i in range(rank)
            )
            body_lines = _emit_guarded_reduction(
                rop,
                f"{out_name}[0]",
                call_s,
                f"{arr_n}.dom.size > 0",
                mean_denom=f"({size_expr})",
            )
            return _build_draft({arr_n: sh}, ("1",), body_lines, explicit_scalars)

        eff_ax = axis if axis >= 0 else rank + axis
        if rank == 2 and eff_ax in (0, 1):
            if eff_ax == 1:
                out_sh = (sh[0], "1") if keepdims else (sh[0],)
                lhs = f"{out_name}[i, 0]" if keepdims else f"{out_name}[i]"
                body_lines = _emit_guarded_reduction(
                    rop,
                    lhs,
                    f"{op_fn}({arr_n}[i, j] for j in {arr_n}.dom[i])",
                    f"{arr_n}.dom[i].size > 0",
                    outer_line=f"for i in {out_name}.dom:",
                    mean_denom=f"{arr_n}.dom[i].size",
                )
            else:
                out_sh = ("1", sh[1]) if keepdims else (sh[1],)
                lhs = f"{out_name}[0, j]" if keepdims else f"{out_name}[j]"
                outer_dom = f"{out_name}.dom[0]" if keepdims else f"{out_name}.dom"
                body_lines = _emit_guarded_reduction(
                    rop,
                    lhs,
                    f"{op_fn}({arr_n}[i, j] for i in {arr_n}.dom)",
                    f"{arr_n}.dom.size > 0",
                    outer_line=f"for j in {outer_dom}:",
                    mean_denom=f"{arr_n}.dom.size",
                )
            return _build_draft({arr_n: sh}, out_sh, body_lines, explicit_scalars)

    # 6. General path: elementwise + fused row reductions
    has_row_keepdims = any(
        (m := _match_reduction_call(rhs, param_set)) is not None and m[3]
        for _, rhs in assigns
    )
    out_rank = (
        max(1, max((len(v) for v in shapes.values()), default=1))
        if shapes
        else (2 if has_row_keepdims else 1)
    )
    out_shape = ("n",) if out_rank == 1 else tuple(["m", "n", "p"][:out_rank])
    if shapes:
        out_shape = next(
            (
                tuple(str(d) for d in sh)
                for sh in shapes.values()
                if len(sh) == out_rank
            ),
            out_shape,
        )

    array_shapes = {}
    explicit_scalars = set()
    for pname in param_names:
        if shapes and pname in shapes:
            if not shapes[pname]:
                explicit_scalars.add(pname)
            else:
                array_shapes[pname] = tuple(str(d) for d in shapes[pname])
        elif pname in scalar_params:
            explicit_scalars.add(pname)
        else:
            array_shapes[pname] = out_shape

    idx_vars = ["i", "j", "k"][:out_rank]

    def _index_for_param(pname: str, cur_idx: Sequence[str]) -> str:
        if pname in explicit_scalars:
            return pname
        sh = array_shapes[pname]
        if len(sh) == len(cur_idx):
            return f"{pname}[{', '.join(cur_idx)}]"
        if len(sh) == 1:
            for ax_i, od in enumerate(out_shape):
                if od == sh[0]:
                    return f"{pname}[{cur_idx[ax_i]}]"
            return f"{pname}[{cur_idx[-1]}]"
        return f"{pname}[{', '.join(cur_idx[: len(sh)])}]"

    row_scalars: dict[str, str] = {}
    elem_local_asts: dict[str, ast.AST] = {}
    row_scalar_lines: list[str] = []
    need_row_nonempty = False
    red_counter = 0

    def _emit_vec_expr(node: ast.AST, cur_idx: Sequence[str]) -> str:
        class _Inliner(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if n.id in elem_local_asts:
                    src_e = ast.unparse(elem_local_asts[n.id])
                    return self.visit(ast.parse(src_e, mode="eval").body)
                return n

        inlined = _Inliner().visit(ast.parse(ast.unparse(node), mode="eval").body)
        subs = {p: _index_for_param(p, cur_idx) for p in param_names}
        subs.update({rv: rv for rv in row_scalars})
        return _emit_ast_expr(
            inlined, math_imports=math_imports, warnings=warnings, var_subst=subs
        )

    def _hoist_row_reduction(lname: str, rop: str, target_ast: ast.AST) -> str:
        nonlocal need_row_nonempty, red_counter
        op_fn = REDUCTION_OP_TO_LOOPTY[rop]
        loopty_imports.add(op_fn)
        need_row_nonempty |= rop in ("max", "min", "mean")
        r_var = f"t_r{red_counter}"
        red_counter += 1
        inner = _emit_vec_expr(target_ast, ("i", r_var))
        red_s = f"{op_fn}({inner} for {r_var} in {out_name}.dom[i])"
        if rop == "mean":
            red_s = f"({red_s}) / {out_name}.dom[i].size"
        row_scalars[lname] = red_s
        row_scalar_lines.append(f"{lname} = {red_s}")
        return lname

    for lname, rhs_node in assigns:
        if (
            out_rank == 2
            and (rm := _match_reduction_call(rhs_node, param_set)) is not None
            and rm[2] in (1, -1)
        ):
            _hoist_row_reduction(lname, rm[0], rm[1])
        else:
            elem_local_asts[lname] = rhs_node

    if out_rank == 2:

        class _RetReductionHoister(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                rm_in = _match_reduction_call(node, param_set)
                if rm_in is not None and rm_in[2] in (1, -1):
                    tmp_name = f"_row_red_{red_counter}"
                    _hoist_row_reduction(tmp_name, rm_in[0], rm_in[1])
                    return ast.Name(id=tmp_name, ctx=ast.Load())
                return self.generic_visit(node)

        ret_expr = _RetReductionHoister().visit(
            ast.parse(ast.unparse(ret_expr), mode="eval").body
        )

    final_rhs = _emit_vec_expr(ret_expr, idx_vars)
    if out_rank == 2 and (need_row_nonempty or row_scalar_lines):
        body_lines = [f"    for i in {out_name}.dom:"]
        lvl = 2
        if need_row_nonempty:
            body_lines.append(f"        if {out_name}.dom[i].size > 0:")
            lvl = 3
        body_lines.extend(f"{'    ' * lvl}{rl}" for rl in row_scalar_lines)
        body_lines.append(f"{'    ' * lvl}for j in {out_name}.dom[i]:")
        body_lines.append(f"{'    ' * (lvl + 1)}{out_name}[i, j] = {final_rhs}")
    else:
        body_lines = [
            *emit_dom_loops(out_name, idx_vars),
            f"{'    ' * (out_rank + 1)}{out_name}[{', '.join(idx_vars)}] = {final_rhs}",
        ]
    return _build_draft(array_shapes, out_shape, body_lines, explicit_scalars)


# }}}


# {{{ Public Frontend Entrypoints


def _extract_python_source(
    fn_or_src: Callable[..., Any] | str,
) -> tuple[str, str | None]:
    if isinstance(fn_or_src, str):
        return textwrap.dedent(fn_or_src), None
    if callable(fn_or_src):
        return textwrap.dedent(inspect.getsource(fn_or_src)), getattr(
            fn_or_src, "__name__", None
        )
    raise TypeError(
        f"Expected a Python source string or callable, got {type(fn_or_src).__name__}"
    )


def _has_loop_or_cuda_body(fn_node: ast.FunctionDef) -> bool:
    if any("cuda.jit" in ast.unparse(d) for d in fn_node.decorator_list):
        return True
    return any(
        isinstance(n, ast.For)
        or (isinstance(n, ast.Call) and _is_cuda_grid_call(n) is not None)
        for n in ast.walk(fn_node)
    )


def _lift_python_frontend(
    fn_or_src: Callable[..., Any] | str,
    *,
    source_kind: SourceKind,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
    is_cython: bool = False,
) -> MigrationDraft:
    warnings: list[str] = []
    raw_src, inferred_name = _extract_python_source(fn_or_src)
    cython_info: dict[str, _CythonParamInfo] = {}
    used_prange = False
    if is_cython:
        py_src, cython_info, used_prange = _preprocess_cython(raw_src, warnings)
    else:
        py_src = raw_src

    funcs = [n for n in ast.parse(py_src).body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        raise ValueError("No Python function definition (`def ...`) found in source")
    fn_node = select_named_item(
        funcs,
        kernel_name or inferred_name,
        get_name=lambda f: f.name,
        kind_label="Function",
        warnings=warnings,
    )
    kname = safe_ident(kernel_name or fn_node.name)

    if _has_loop_or_cuda_body(fn_node) or is_cython:
        return _lift_loop_function(
            fn_node,
            source_kind=source_kind,
            kname=kname,
            shapes=shapes,
            dtype=dtype,
            cython_info=cython_info,
            used_prange=used_prange,
            warnings=warnings,
        )
    return _lift_array_function(
        fn_node,
        source_kind=source_kind,
        kname=kname,
        shapes=shapes,
        dtype=dtype,
        warnings=warnings,
    )


def from_numpy(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a NumPy function or source string into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="numpy",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_scipy(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a SciPy function or source string into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="scipy",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_jax(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a JAX ``@jit`` / ``jnp.*`` function into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="jax",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_numba(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a Numba ``@njit`` / ``@cuda.jit`` kernel into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="numba",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_cython(
    src: str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a Cython ``.pyx`` / ``.pxd`` kernel into Loopty."""
    return _lift_python_frontend(
        src,
        source_kind="cython",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
        is_cython=True,
    )


# }}}
