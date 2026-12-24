"""Checked CUDA Tensor-Core WMMA lowering extracted from :mod:`loopty.schedule`."""

from __future__ import annotations

from typing import Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.handles import Statement
from loopty.verify.isl_bridge import (
    as_isl_set,
    find_dim_by_name,
    pw_aff_to_expr,
    with_domains,
)

__all__ = ["apply_mma_tile"]


def _tile_operands(
    schedule: Any,
    stmt: Any,
    red_node: Any,
    extents: dict[str, Any],
    trans_b: bool,
    text: str,
) -> tuple[Any, Any]:
    """The factors ``A[m, k]`` and ``B[k, n]`` of the sum, in this order.

    The template below reads whole matrices at the strides of the loops, so
    every index has to be the loop it is taken for, and every array as large as
    its loops.
    """
    from loopty.schedule.helpers import IllegalCast

    m_name, n_name = stmt.inames[-2:]
    (k_name,) = red_node.inames
    batch = tuple(stmt.inames[:-2])

    def is_at(array: str, indices: Any, loops: tuple[str, ...]) -> bool:
        plain = tuple(
            index.name if isinstance(index, prim.Variable) else None
            for index in indices
        )
        axes = getattr(schedule._term.array_types.get(array), "axes", ())
        return (
            plain == loops
            and len(axes) == len(loops)
            and all(
                str(axis) == str(extents[loop])
                for axis, loop in zip(axes, loops, strict=True)
            )
        )

    def factor_at(factor: Any, *loops: str) -> bool:
        name, indices = factor.aggregate.name, factor.index_tuple
        return is_at(name, indices, loops) or bool(
            batch and is_at(name, indices, (*batch, *loops))
        )

    b_loops = (n_name, k_name) if trans_b else (k_name, n_name)
    out = stmt.assignee
    if stmt.expr is red_node and is_at(out.array, out.indices, stmt.inames):
        first, second = red_node.body.children
        for a, b in ((first, second), (second, first)):
            if factor_at(a, m_name, k_name) and factor_at(b, *b_loops):
                return a, b
    raise IllegalCast(
        f"{text} illegal: {schedule._stmt_shown(stmt.id)} is not the plain product "
        f"of a matrix over ({m_name}, {k_name}) and one over ({', '.join(b_loops)}) "
        f"with trans_b={trans_b}, each as large as its loops"
    )


def apply_mma_tile(
    schedule: Any,
    handle: Any,
    *,
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    dtype: Any = "float16",
    trans_b: bool = False,
    level: str = "wmma",
    warps: int | None = None,
    stages: int = 2,
) -> Any:
    """Lower a checked matrix-multiply contraction onto CUDA Tensor Cores."""
    from loopty.backends.cuda.wmma import (
        WMMA_DEFAULT_SHAPE,
        WMMATileSpec,
        check_wmma_contract,
        normalize_wmma_dtype,
        parse_cuda_sm,
        wmma_function_name,
        wmma_helper_preamble,
    )
    from loopty.backends.lower import cuda_arch_of
    from loopty.backends.widths import within_int
    from loopty.ir.term import Reduction
    from loopty.schedule.helpers import IllegalCast, _call_text, _called_at
    from loopty.schedule.storage import UnsupportedStoragePlan

    if level not in ("wmma", "mma_sync", "wgmma"):
        raise ValueError(
            f"mma_tile level must be 'wmma', 'mma_sync', or 'wgmma', got {level!r}"
        )
    if type(stages) is not int or stages not in (2, 3):
        raise ValueError(f"mma_tile stages must be 2 or 3, got {stages!r}")
    if warps is not None and (type(warps) is not int or warps not in (1, 4, 8)):
        raise ValueError(
            f"mma_tile warps must be None or one of (1, 4, 8), got {warps!r}"
        )

    norm_dtype = normalize_wmma_dtype(dtype)
    if level == "wgmma":
        def_m, def_n, def_k = (64, 64, 16)
    elif level == "mma_sync":
        def_m, def_n, def_k = (8, 8, 4) if norm_dtype == "float64" else (16, 8, 16)
    else:
        def_m, def_n, def_k = WMMA_DEFAULT_SHAPE.get(norm_dtype, (16, 16, 16))
    m_val = def_m if m is None else int(m)
    n_val = def_n if n is None else int(n)
    k_val = def_k if k is None else int(k)
    m, n, k = m_val, n_val, k_val

    recipe_kw: dict[str, Any] = {
        "m": m,
        "n": n,
        "k": k,
        "dtype": norm_dtype,
        "trans_b": trans_b,
    }
    if level != "wmma":
        recipe_kw["level"] = level
    if warps is not None:
        recipe_kw["warps"] = warps
    if stages != 2:
        recipe_kw["stages"] = stages
    recipe = ("mma_tile", (handle,), recipe_kw)
    text = _call_text(recipe)
    if schedule._target != "cuda":
        raise UnsupportedStoragePlan(
            f"{text}: Tensor-Core mma_tile requires target='cuda'"
        )
    arch = cuda_arch_of(schedule.__dict__.get("_raw_target", "cuda"))

    # Resolve target contraction statement and output array.
    if isinstance(handle, Statement):
        schedule._own(handle, text)
        stmt = schedule._term.stmt(handle.id)
    else:
        array = schedule._array(handle, text)
        cands = [
            s
            for s in schedule._term.stmts
            if s.assignee.array == array and s.id not in schedule._gone
        ]
        if len(cands) != 1:
            raise ValueError(
                f"{text}: expected one statement writing {handle!r}, "
                f"found {len(cands)}"
            )
        stmt = cands[0]

    # Locate top-level sum reduction inside stmt.expr.
    red_node: Reduction | None = None
    if isinstance(stmt.expr, Reduction) and stmt.expr.op == "sum":
        red_node = stmt.expr
    elif isinstance(stmt.expr, prim.Product):
        for ch in stmt.expr.children:
            if isinstance(ch, Reduction) and ch.op == "sum":
                red_node = ch
                break
    if red_node is None or len(red_node.inames) != 1:
        raise ValueError(
            f"{text}: {schedule._stmt_shown(stmt.id)} is not a 1-binder "
            "reduce_sum contraction"
        )
    if len(stmt.inames) < 2:
        raise ValueError(
            f"{text}: {schedule._stmt_shown(stmt.id)} needs at least 2 spatial "
            "loops (M, N) for a 2D WMMA tile"
        )

    out_array = stmt.assignee.array
    out_arr_type = schedule._term.array_types.get(out_array)
    acc_dtype = None
    if schedule._kernel is not None:
        e0 = schedule._kernel.default_entrypoint
        if out_array in e0.arg_dict:
            acc_dtype = e0.arg_dict[out_array].dtype.numpy_dtype
        elif out_array in e0.temporary_variables:
            acc_dtype = e0.temporary_variables[out_array].dtype.numpy_dtype
    if acc_dtype is None and out_arr_type is not None:
        acc_dtype = getattr(out_arr_type.dtype, "numpy_dtype", None)

    if level == "wmma":
        check_wmma_contract(
            m=m, n=n, k=k, dtype=norm_dtype, arch=arch, acc_dtype=acc_dtype
        )
    elif level == "mma_sync":
        sm = parse_cuda_sm(arch)
        if sm < 80:
            raise ValueError(
                f"mma_tile(level='mma_sync') requires sm_80 or newer, got {arch!r}"
            )
        if norm_dtype in ("float16", "bfloat16"):
            if (m, n, k) not in ((16, 8, 16), (16, 16, 16)):
                raise ValueError(
                    f"mma_sync {norm_dtype} requires (m, n, k) in "
                    f"((16, 8, 16), (16, 16, 16)), got {(m, n, k)}"
                )
            expected_acc = np.dtype(np.float32)
        elif norm_dtype == "float64":
            if (m, n, k) != (8, 8, 4):
                raise ValueError(
                    f"mma_sync float64 requires (m, n, k) == (8, 8, 4), got {(m, n, k)}"
                )
            expected_acc = np.dtype(np.float64)
        else:
            raise ValueError(
                f"unsupported mma_sync dtype {norm_dtype!r}; expected "
                "'float16', 'bfloat16', or 'float64'"
            )
        if acc_dtype is not None and np.dtype(acc_dtype) != expected_acc:
            raise ValueError(
                f"mma_sync {norm_dtype} accumulator must be {expected_acc}, "
                f"got {np.dtype(acc_dtype)}"
            )
    else:
        from loopty.backends.cuda.tma_wgmma import (
            supports_wgmma_arch,
            verify_mbarrier_ring_protocol,
        )

        if not supports_wgmma_arch(arch):
            raise ValueError(
                f"mma_tile(level='wgmma') requires Hopper sm_90a, got {arch!r}"
            )
        if norm_dtype not in ("float16", "bfloat16"):
            raise ValueError(
                f"mma_tile(level='wgmma') supports 'float16' or 'bfloat16', "
                f"got {norm_dtype!r}"
            )
        if (m, n, k) != (64, 64, 16):
            raise ValueError(
                f"wgmma {norm_dtype} requires (m, n, k) == (64, 64, 16), "
                f"got {(m, n, k)}"
            )
        if acc_dtype is not None and np.dtype(acc_dtype) != np.dtype(np.float32):
            raise ValueError(
                f"wgmma {norm_dtype} accumulator must be float32, "
                f"got {np.dtype(acc_dtype)}"
            )
        n_cons_wg = 2 if (warps or 4) >= 8 else 1
        verify_mbarrier_ring_protocol(
            stages=stages, n_blocks=max(8, stages * 4), n_consumer_wg=n_cons_wg
        )

    # Permanent TCB default-deny domain-contract gate: Tensor-Core WMMA/DMMA/WGMMA
    # templates compute dense rectangular tiles only; refuse any Where mask,
    # ragged Sigma bound, or statement/reduction guard before lowering.
    from loopty.verify.tcb_gate import verify_template_domain_contract

    verify_template_domain_contract(
        schedule,
        template_name=(
            f"mma_tile:{norm_dtype}_{m}x{n}x{k}"
            if level == "wmma"
            else f"mma_tile:{level}:{norm_dtype}_{m}x{n}x{k}"
        ),
        supported_masks=("dense",),
        reduction_axes=(red_node.inames[0],),
        allow_guards=False,
    )

    # Exactness gate: Tensor-Core accumulation reassociates floating sums.
    red_key = f"{stmt.id}:0"
    if (
        red_key not in schedule._term.integer_accumulations
        and red_node.exactness == "exact"
    ):
        shown = schedule._shown_array(out_array)
        message = (
            f"{text} illegal: Tensor-Core WMMA into {shown} reassociates "
            "an exact floating-point reduction"
        )
        raise IllegalCast(
            message,
            witness=None,
            fact=schedule._fact(
                "exactness",
                f"the accumulation into {shown} may be reassociated by WMMA",
                status="refuted",
                witness=None,
                detail=f"exactness of {out_array} is exact",
                step=recipe,
                reason=message,
                about=out_array,
            ),
        )

    # Verify divisibility of M, N, K loop extents under current assumptions.
    m_iname, n_iname = stmt.inames[-2], stmt.inames[-1]
    k_iname = red_node.inames[0]
    check_assumptions = (
        as_isl_set(schedule._kernel.default_entrypoint.assumptions)
        if schedule._kernel is not None
        else isl.Set("{ : }")
    )
    m_ext_expr: Any = None
    n_ext_expr: Any = None
    k_ext_expr: Any = None
    for dim_label, dom_src, iname, tile_sz in (
        ("M", stmt.domain, m_iname, m),
        ("N", stmt.domain, n_iname, n),
        ("K", red_node.domain, k_iname, k),
    ):
        dset = as_isl_set(dom_src)
        pos = find_dim_by_name(dset, isl.dim_type.set, iname)
        if pos < 0:
            raise ValueError(f"{text}: cannot resolve {dim_label} loop {iname!r}")
        dset, assm = isl.align_two(dset, check_assumptions)
        dset = dset.intersect_params(assm).coalesce()
        hi_pw = dset.dim_max(pos)
        lo_pw = dset.dim_min(pos)
        size_pw = hi_pw.sub(lo_pw).add_constant_val(1)
        size_div = size_pw.mod_val(isl.Val.int_from_si(dset.get_ctx(), tile_sz))
        zero_ok = True

        def _check_zero(_s: Any, aff: Any) -> None:
            nonlocal zero_ok
            if not aff.is_cst() or int(aff.get_constant_val().to_python()) != 0:
                zero_ok = False

        size_div.foreach_piece(_check_zero)
        if not zero_ok:
            message = (
                f"{text} illegal: {dim_label} extent of {iname} is not proved "
                f"divisible by {tile_sz}; add assume(... % {tile_sz} == 0)"
            )
            raise IllegalCast(
                message,
                witness=None,
                fact=schedule._fact(
                    "wmma-contract",
                    f"{dim_label} extent of {schedule._shown_array(out_array)} "
                    f"is divisible by {tile_sz}",
                    status="refuted",
                    witness=None,
                    detail=f"extent of {iname} mod {tile_sz} != 0",
                    step=recipe,
                    reason=message,
                    about=out_array,
                ),
            )
        ext_val: Any = None
        if size_pw.n_piece() == 1:
            ext_val = pw_aff_to_expr(size_pw)
        if dim_label == "M":
            m_ext_expr = ext_val
        elif dim_label == "N":
            n_ext_expr = ext_val
        else:
            k_ext_expr = ext_val

    # Attach Tensor-Core preamble and lower standalone 2D or batched 3D GEMM directly.
    draft = schedule._draft()
    draft.reassoc.add(out_array)
    eff_warps = (
        warps
        if warps is not None
        else (1 if level == "wmma" else 4)
    )
    spec = WMMATileSpec(
        stmt_id=stmt.id,
        array=out_array,
        m=m,
        n=n,
        k=k,
        dtype=norm_dtype,
        arch=arch,
        trans_b=trans_b,
        level=level,
        warps=eff_warps,
        stages=stages,
    )
    if level == "wgmma":
        from loopty.backends.cuda.tma_wgmma import wgmma_ptx_preamble

        preamble = wgmma_ptx_preamble(dtype=norm_dtype)
    else:
        preamble = wmma_helper_preamble(norm_dtype, trans_b=trans_b)
    if draft.kernel is not None:
        entry = draft.kernel.default_entrypoint
        existing_pre = list(entry.preambles)
        if not any(tag == preamble[0] for tag, _ in existing_pre):
            existing_pre.append(preamble)
        lowered_direct = False
        is_batched = len(stmt.inames) == 3
        batch_ext_expr: Any = None
        if is_batched:
            b_iname = stmt.inames[0]
            b_dset = as_isl_set(stmt.domain)
            b_pos = find_dim_by_name(b_dset, isl.dim_type.set, b_iname)
            if b_pos >= 0:
                b_dset, b_assm = isl.align_two(b_dset, check_assumptions)
                b_dset = b_dset.intersect_params(b_assm).coalesce()
                b_size = (
                    b_dset.dim_max(b_pos)
                    .sub(b_dset.dim_min(b_pos))
                    .add_constant_val(1)
                )
                if b_size.n_piece() == 1:
                    batch_ext_expr = pw_aff_to_expr(b_size)
        if (
            level == "wmma"
            and len(schedule._term.stmts) == 1
            and (len(stmt.inames) == 2 or (is_batched and batch_ext_expr is not None))
            and isinstance(red_node.body, prim.Product)
            and len(red_node.body.children) == 2
            and m_ext_expr is not None
            and n_ext_expr is not None
            and k_ext_expr is not None
        ):
            lhs_a, lhs_b = red_node.body.children
            if (
                isinstance(lhs_a, prim.Subscript)
                and isinstance(lhs_b, prim.Subscript)
                and isinstance(lhs_a.aggregate, prim.Variable)
                and isinstance(lhs_b.aggregate, prim.Variable)
            ):
                lhs_a, lhs_b = _tile_operands(
                    schedule,
                    stmt,
                    red_node,
                    {m_iname: m_ext_expr, n_iname: n_ext_expr, k_iname: k_ext_expr}
                    | ({b_iname: batch_ext_expr} if is_batched else {}),
                    trans_b,
                    text,
                )
                a_name = lhs_a.aggregate.name
                b_name = lhs_b.aggregate.name
                if a_name in entry.arg_dict and b_name in entry.arg_dict:
                    a_dt = entry.arg_dict[a_name].dtype.numpy_dtype
                    b_dt = entry.arg_dict[b_name].dtype.numpy_dtype
                    fn_name = wmma_function_name(norm_dtype, trans_b=trans_b)
                    m_str = str(m_ext_expr)
                    n_str = str(n_ext_expr)
                    k_str = str(k_ext_expr)
                    ldb = k_str if trans_b else n_str
                    new_temps = dict(entry.temporary_variables)
                    read_vars = frozenset({a_name, b_name, out_array})

                    if norm_dtype == "float64":
                        # Register-resident double-buffered cp.async FP64 DMMA K-loop.
                        a_has_b = is_batched and len(lhs_a.index_tuple) == 3
                        b_has_b = is_batched and len(lhs_b.index_tuple) == 3
                        c_b_off = (
                            f"((size_t)wmma_batch * ({m_str}) * ({n_str})) + "
                            if is_batched
                            else ""
                        )
                        a_b_off = (
                            f"((size_t)wmma_batch * ({m_str}) * ({k_str})) + "
                            if a_has_b
                            else ""
                        )
                        b_b_off = (
                            f"((size_t)wmma_batch * ({k_str}) * ({n_str})) + "
                            if b_has_b
                            else ""
                        )
                        c_ptr = (
                            f"{out_array} + {c_b_off}"
                            f"((size_t)wmma_bm * {m}) * ({n_str}) + (wmma_bn * {n})"
                        )
                        a_ptr = (
                            f"{a_name} + {a_b_off}((size_t)wmma_bm * {m}) * ({k_str})"
                        )
                        b_ptr = (
                            f"{b_name} + {b_b_off}((size_t)wmma_bn * {n}) * ({k_str})"
                            if trans_b
                            else f"{b_name} + {b_b_off}(wmma_bn * {n})"
                        )
                        c_code = (
                            f"{fn_name}_kloop("
                            f"{c_ptr}, {n_str}, {a_ptr}, {k_str}, "
                            f"{b_ptr}, {ldb}, {k_str}, wmma_lane);"
                        )
                        dim_exprs = [m_ext_expr, n_ext_expr, k_ext_expr]
                        if is_batched:
                            dim_exprs.append(batch_ext_expr)
                        params_decl = ", ".join(
                            sorted(
                                {
                                    expr_p.name
                                    for expr_p in dim_exprs
                                    if isinstance(expr_p, prim.Variable)
                                }
                            )
                        )
                        p_prefix = f"[{params_decl}] -> " if params_decl else ""
                        if is_batched:
                            b_str = str(batch_ext_expr)
                            dom_outer = isl.BasicSet(
                                f"{p_prefix}{{ "
                                "[wmma_batch, wmma_bm, wmma_bn, wmma_lane] : "
                                f"0 <= wmma_batch < {b_str} and "
                                f"0 <= wmma_bm and {m}*wmma_bm < {m_str} and "
                                f"0 <= wmma_bn and {n}*wmma_bn < {n_str} and "
                                "0 <= wmma_lane < 32 }"
                            )
                            iname_exprs = (
                                ("wmma_batch", prim.Variable("wmma_batch")),
                                ("wmma_bm", prim.Variable("wmma_bm")),
                                ("wmma_bn", prim.Variable("wmma_bn")),
                                ("wmma_lane", prim.Variable("wmma_lane")),
                            )
                            within = frozenset(
                                {"wmma_batch", "wmma_bm", "wmma_bn", "wmma_lane"}
                            )
                            tag_map = {
                                "wmma_batch": "g.2",
                                "wmma_bm": "g.1",
                                "wmma_bn": "g.0",
                                "wmma_lane": "l.0",
                            }
                        else:
                            dom_outer = isl.BasicSet(
                                f"{p_prefix}{{ [wmma_bm, wmma_bn, wmma_lane] : "
                                f"0 <= wmma_bm and {m}*wmma_bm < {m_str} and "
                                f"0 <= wmma_bn and {n}*wmma_bn < {n_str} and "
                                "0 <= wmma_lane < 32 }"
                            )
                            iname_exprs = (
                                ("wmma_bm", prim.Variable("wmma_bm")),
                                ("wmma_bn", prim.Variable("wmma_bn")),
                                ("wmma_lane", prim.Variable("wmma_lane")),
                            )
                            within = frozenset({"wmma_bm", "wmma_bn", "wmma_lane"})
                            tag_map = {
                                "wmma_bm": "g.1",
                                "wmma_bn": "g.0",
                                "wmma_lane": "l.0",
                            }
                        # Ensure K size variable is listed as read if symbolic.
                        if isinstance(k_ext_expr, prim.Variable):
                            read_vars = read_vars | frozenset({k_ext_expr.name})
                        if isinstance(n_ext_expr, prim.Variable):
                            read_vars = read_vars | frozenset({n_ext_expr.name})
                        if isinstance(m_ext_expr, prim.Variable) and is_batched:
                            read_vars = read_vars | frozenset({m_ext_expr.name})
                        wmma_insn = lp.CInstruction(
                            iname_exprs=iname_exprs,
                            code=c_code,
                            read_variables=read_vars,
                            assignees=(prim.Variable(out_array),),
                            id=f"{stmt.id}_wmma",
                            within_inames=within,
                            within_inames_is_final=True,
                            depends_on=frozenset(),
                            depends_on_is_final=True,
                        )
                        new_entry = with_domains(
                            entry,
                            [dom_outer],
                            instructions=[wmma_insn],
                            temporary_variables=new_temps,
                            preambles=tuple(existing_pre),
                            loop_priority=frozenset(),
                            silenced_warnings=entry.silenced_warnings
                            | frozenset({f"write_race({wmma_insn.id})"}),
                        )
                        # the helper takes rows and columns as int, and steps up to
                        # one tile past them
                        new_entry = within_int(
                            new_entry, (m_ext_expr, n_ext_expr, k_ext_expr),
                            2**31 - 4096,
                        )
                        draft.kernel = lp.tag_inames(
                            draft.kernel.with_kernel(new_entry), tag_map
                        )
                        lowered_direct = True
                    elif not is_batched:
                        needs_cast = a_dt == np.float32 or b_dt == np.float32
                        b_ptr = (
                            f"{b_name} + ((size_t)wmma_bn * {n}) * {k_str} "
                            f"+ (wmma_bk * {k})"
                            if trans_b
                            else (
                                f"{b_name} + ((size_t)wmma_bk * {k}) * {n_str} "
                                f"+ (wmma_bn * {n})"
                            )
                        )
                        c_ptr = (
                            f"{out_array} + ((size_t)wmma_bm * {m}) * {n_str} "
                            f"+ (wmma_bn * {n})"
                        )
                        a_ptr = (
                            f"{a_name} + ((size_t)wmma_bm * {m}) * {k_str} "
                            f"+ (wmma_bk * {k})"
                        )
                        if needs_cast:
                            elem_np = np.float16 if norm_dtype == "float16" else a_dt
                            new_temps["_wmma_a"] = lp.TemporaryVariable(
                                "_wmma_a",
                                dtype=elem_np,
                                shape=(256,),
                                address_space=lp.AddressSpace.LOCAL,
                            )
                            new_temps["_wmma_b"] = lp.TemporaryVariable(
                                "_wmma_b",
                                dtype=elem_np,
                                shape=(256,),
                                address_space=lp.AddressSpace.LOCAL,
                            )
                            c_code = (
                                f"{fn_name}_f32cast("
                                f"{c_ptr}, {n_str}, {a_ptr}, {k_str}, {b_ptr}, {ldb}, "
                                "_wmma_a, _wmma_b, wmma_lane, wmma_bk > 0);"
                            )
                            read_vars = read_vars | frozenset({"_wmma_a", "_wmma_b"})
                        else:
                            c_code = (
                                f"{fn_name}("
                                f"{c_ptr}, {n_str}, {a_ptr}, {k_str}, "
                                f"{b_ptr}, {ldb}, wmma_bk > 0);"
                            )
                        params_decl = ", ".join(
                            sorted(
                                {
                                    v.name
                                    for expr_p in (m_ext_expr, n_ext_expr, k_ext_expr)
                                    for v in [expr_p]
                                    if isinstance(v, prim.Variable)
                                }
                            )
                        )
                        p_prefix = f"[{params_decl}] -> " if params_decl else ""
                        dom_outer = isl.BasicSet(
                            f"{p_prefix}{{ [wmma_bm, wmma_bn, wmma_lane] : "
                            f"0 <= wmma_bm and {m}*wmma_bm < {m_str} and "
                            f"0 <= wmma_bn and {n}*wmma_bn < {n_str} and "
                            "0 <= wmma_lane < 32 }"
                        )
                        dom_k = isl.BasicSet(
                            f"{p_prefix}{{ [wmma_bk] : "
                            f"0 <= wmma_bk and {k}*wmma_bk < {k_str} }}"
                        )
                        wmma_insn = lp.CInstruction(
                            iname_exprs=(
                                ("wmma_bm", prim.Variable("wmma_bm")),
                                ("wmma_bn", prim.Variable("wmma_bn")),
                                ("wmma_lane", prim.Variable("wmma_lane")),
                                ("wmma_bk", prim.Variable("wmma_bk")),
                            ),
                            code=c_code,
                            read_variables=read_vars,
                            assignees=(prim.Variable(out_array),),
                            id=f"{stmt.id}_wmma",
                            within_inames=frozenset(
                                {"wmma_bm", "wmma_bn", "wmma_lane", "wmma_bk"}
                            ),
                            within_inames_is_final=True,
                            depends_on=frozenset(),
                            depends_on_is_final=True,
                        )
                        new_entry = with_domains(
                            entry,
                            [dom_outer, dom_k],
                            instructions=[wmma_insn],
                            temporary_variables=new_temps,
                            preambles=tuple(existing_pre),
                            loop_priority=frozenset(),
                            silenced_warnings=entry.silenced_warnings
                            | frozenset({f"write_race({wmma_insn.id})"}),
                        )
                        # the helper takes rows and columns as int, and steps up to
                        # one tile past them
                        new_entry = within_int(
                            new_entry, (m_ext_expr, n_ext_expr, k_ext_expr),
                            2**31 - 4096,
                        )
                        draft.kernel = lp.tag_inames(
                            draft.kernel.with_kernel(new_entry),
                            {
                                "wmma_bm": "g.1",
                                "wmma_bn": "g.0",
                                "wmma_lane": "l.0",
                            },
                        )
                        lowered_direct = True
        if not lowered_direct:
            draft.kernel = draft.kernel.with_kernel(
                entry.copy(preambles=tuple(existing_pre))
            )

    acc_label = "float64" if norm_dtype == "float64" else "float32"
    fact_kind = (
        "wmma-contract"
        if level == "wmma"
        else ("mma-contract" if level == "mma_sync" else "wgmma-contract")
    )
    wmma_fact = schedule._fact(
        fact_kind,
        f"{schedule._shown_array(out_array)} satisfies CUDA {level.upper()} "
        f"{m}x{n}x{k} ({norm_dtype}->{acc_label} on {arch})",
        status="decided",
        witness=None,
        detail=(
            f"M%{m}==0, N%{n}==0, K%{k}==0 verified on {arch} "
            f"(level={level}, warps={eff_warps}, stages={stages}, trans_b={trans_b})"
        ),
        step=recipe,
        oracle="isl",
        rests_on=schedule._assumption_ids,
        about=out_array,
    )
    schedule._ensure_buildable()
    other = schedule._clone()
    other._kernel = draft.kernel
    other._code = draft.kernel
    other._reassoc = frozenset(draft.reassoc)
    other._wmma_specs = (*schedule.__dict__.get("_wmma_specs", ()), spec)
    other._history = (*schedule._history, text)
    other._steps = (*schedule._steps, recipe)
    other._step_texts = (*schedule._step_texts, schedule._call_text_cached(recipe))
    other._steps_at = (*schedule._steps_at, _called_at())
    exact_fact = schedule._fact(
        "exactness",
        f"the accumulation into {schedule._shown_array(out_array)} is "
        f"reassociated by {text}, so its result is compared at 'reassoc'",
        status="decided",
        witness=None,
        detail=f"exactness of {out_array} lowered to reassoc for WMMA",
        step=recipe,
        about=out_array,
    )
    other._facts = (*schedule._facts, wmma_fact, exact_fact)
    return other
