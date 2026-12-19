"""Checked CUDA Tensor-Core WMMA lowering extracted from :mod:`loopty.schedule`."""

from __future__ import annotations

from typing import Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.handles import Statement
from loopty.named import as_isl_set, with_domains

__all__ = ["apply_mma_tile"]


def apply_mma_tile(
    schedule: Any,
    handle: Any,
    *,
    m: int = 16,
    n: int = 16,
    k: int = 16,
    dtype: str = "float16",
    trans_b: bool = False,
) -> Any:
    """Lower a checked matrix-multiply contraction onto CUDA Tensor Cores (WMMA)."""
    from loopty._schedule.helpers import IllegalCast, _call_text, _called_at
    from loopty.cuda.wmma import (
        WMMATileSpec,
        check_wmma_contract,
        wmma_function_name,
        wmma_helper_preamble,
    )
    from loopty.lower import cuda_arch_of
    from loopty.storage import UnsupportedStoragePlan
    from loopty.term import Reduction

    recipe = (
        "mma_tile",
        (handle,),
        {"m": m, "n": n, "k": k, "dtype": dtype, "trans_b": trans_b},
    )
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

    check_wmma_contract(
        m=m, n=n, k=k, dtype=dtype, arch=arch, acc_dtype=acc_dtype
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
        pos = dset.find_dim_by_name(isl.dim_type.set, iname)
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
            from loopy.symbolic import pw_aff_to_expr

            ext_val = pw_aff_to_expr(size_pw)
        if dim_label == "M":
            m_ext_expr = ext_val
        elif dim_label == "N":
            n_ext_expr = ext_val
        else:
            k_ext_expr = ext_val

    # Attach WMMA preamble and lower standalone 2D GEMM directly to WMMA CInsn.
    draft = schedule._draft()
    draft.reassoc.add(out_array)
    spec = WMMATileSpec(
        stmt_id=stmt.id,
        array=out_array,
        m=m,
        n=n,
        k=k,
        dtype=dtype,
        arch=arch,
        trans_b=trans_b,
    )
    preamble = wmma_helper_preamble(dtype, trans_b=trans_b)
    if draft.kernel is not None:
        entry = draft.kernel.default_entrypoint
        existing_pre = list(entry.preambles)
        if not any(tag == preamble[0] for tag, _ in existing_pre):
            existing_pre.append(preamble)
        lowered_direct = False
        if (
            len(schedule._term.stmts) == 1
            and len(stmt.inames) == 2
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
                a_name = lhs_a.aggregate.name
                b_name = lhs_b.aggregate.name
                if a_name in entry.arg_dict and b_name in entry.arg_dict:
                    a_dt = entry.arg_dict[a_name].dtype.numpy_dtype
                    b_dt = entry.arg_dict[b_name].dtype.numpy_dtype
                    fn_name = wmma_function_name(dtype, trans_b=trans_b)
                    needs_cast = a_dt == np.float32 or b_dt == np.float32
                    m_str = str(m_ext_expr)
                    n_str = str(n_ext_expr)
                    k_str = str(k_ext_expr)
                    b_ptr = (
                        f"{b_name} + (wmma_bn * {n}) * {k_str} + (wmma_bk * {k})"
                        if trans_b
                        else (
                            f"{b_name} + (wmma_bk * {k}) * {n_str} "
                            f"+ (wmma_bn * {n})"
                        )
                    )
                    ldb = k_str if trans_b else n_str
                    c_ptr = (
                        f"{out_array} + (wmma_bm * {m}) * {n_str} "
                        f"+ (wmma_bn * {n})"
                    )
                    a_ptr = (
                        f"{a_name} + (wmma_bm * {m}) * {k_str} "
                        f"+ (wmma_bk * {k})"
                    )
                    new_temps = dict(entry.temporary_variables)
                    read_vars = frozenset({a_name, b_name, out_array})
                    if needs_cast:
                        elem_np = np.float16 if dtype == "float16" else a_dt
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

    wmma_fact = schedule._fact(
        "wmma-contract",
        f"{schedule._shown_array(out_array)} satisfies CUDA WMMA "
        f"{m}x{n}x{k} ({dtype}->float32 on {arch})",
        status="decided",
        witness=None,
        detail=(
            f"M%{m}==0, N%{n}==0, K%{k}==0 verified on {arch} "
            f"(trans_b={trans_b})"
        ),
        step=recipe,
        oracle="isl",
        rests_on=schedule._assumption_ids,
        about=out_array,
    )
    other = schedule._clone()
    other._kernel = draft.kernel
    other._code = draft.kernel
    other._reassoc = frozenset(draft.reassoc)
    other._wmma_specs = (*schedule.__dict__.get("_wmma_specs", ()), spec)
    other._history = (*schedule._history, text)
    other._steps = (*schedule._steps, recipe)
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
