"""Vectorized NumPy, SciPy, and JAX array-expression function lifter."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

from loopty.migrate._common import (
    PY_SCALAR_HINT_NAMES,
    REDUCTION_OP_TO_LOOPTY,
    assemble_draft,
    build_cpu_schedule,
    emit_dom_loops,
    pick_domain_expr,
    resolve_loopty_dtype,
)
from loopty.migrate.types import MigrationDraft, SourceKind

from .ast_utils import (
    _attr_tail,
    _emit_ast_expr,
)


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


