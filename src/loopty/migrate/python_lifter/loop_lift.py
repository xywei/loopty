"""Explicit Python loop, Numba, Cython, and CUDA grid function lifter."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from typing import Any

from loopty.migrate._common import (
    CYTHON_TYPE_TO_CANONICAL,
    assemble_draft,
    build_cpu_schedule,
    build_gpu_schedule,
    pick_domain_expr,
    resolve_loopty_dtype,
    unify_array_shapes,
)
from loopty.migrate.types import MigrationDraft, SourceKind

from .ast_utils import (
    _AST_AUGOPS,
    _attr_tail,
    _CythonParamInfo,
    _dotted_name,
    _emit_ast_expr,
)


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


