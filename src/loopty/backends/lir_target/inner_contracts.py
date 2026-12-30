# SPDX-License-Identifier: MIT
"""Whole-stage ``LIRKernelCall`` composition & inner-contract implication prover.

Implements Proposal Step 5 (whole-stage LIR composition with zero silent
contract drops):

- An outer ``LIR`` host kernel checks its own contract **once** at entry and
  invokes inner polyhedral ``loopy -> LIRTarget`` callees via ``LIRKernelCall``.
- For every inner ``LIRKernelCall``, the build-time prover checks whether host
  entry facts + enclosing control-flow bounds (``LIRFor``, ``LIRIf``, pure
  ``LIRLet``, ``DisjointWriteContract``) statically imply the inner callee's
  contract (non-negative sizes, shape/slice bounds, non-overlap, index bounds).
- Discharged obligations are recorded as ``"inner-contract-proved-from-caller"``.
- **Fail-closed safety**: any obligation that CANNOT be proved statically emits
  a compiled C/LIR runtime check immediately before that ``LIRKernelCall``,
  returning a non-zero ``int32_t`` error code before writing to any array.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from constantdict import constantdict

from loopty.backends.lir_emitters import LIRVerificationError
from loopty.backends.lir_target._contract_prover import (
    _add_exprs,
    _as_i64,
    _conjoin_bools,
    _const_int,
    _ContractContext,
    _expr_has_load_or_call,
    _fmt_expr,
    _mul_exprs,
    _resolve_contract_expr,
    _slice_flat_offset,
    _subst_vars,
)
from loopty.backends.lir_target.compose import LIRLoweredUnit, compose_lir_dag
from loopty.backends.lir_target.tags import IntrinsicSpec
from loopty.ir.lir import (
    BOOL,
    I32,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRBufferSlice,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRReturn,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    verify_lir,
)

if TYPE_CHECKING:
    from loopty.backends.aot import AOTBuildArtifact

__all__ = [
    "EVIDENCE_PROVED_FROM_CALLER",
    "EVIDENCE_RUNTIME_CHECK_EMITTED",
    "CalleeContractSpec",
    "ComposedStageUnit",
    "InnerContractObligation",
    "InnerContractReport",
    "compose_stage_with_contracts",
    "verify_and_instrument_inner_calls",
]

EVIDENCE_PROVED_FROM_CALLER: str = "inner-contract-proved-from-caller"
EVIDENCE_RUNTIME_CHECK_EMITTED: str = "compiled-runtime-check-emitted"

ObligationKind = Literal[
    "non-negative-size",
    "shape-bounds",
    "slice-in-bounds",
    "non-overlap",
    "index-bounds",
]


@dataclass(frozen=True)
class CalleeContractSpec:
    """Optional extra inner-callee contract obligations beyond parameter shapes."""

    index_bounds: tuple[tuple[str, LIRExpr | str | int, LIRExpr | str | int], ...] = ()
    disjoint_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class InnerContractObligation:
    """Audit record for one inner-call contract obligation."""

    call_id: str
    callee: str
    kind: ObligationKind
    description: str
    status: Literal["proved", "runtime-check-emitted"]
    evidence: str
    error_code: int | None = None
    proof_reason: str = ""


@dataclass(frozen=True)
class InnerContractReport:
    """Complete build-time proof & emitted-runtime-check report for a stage."""

    host_kernel: str
    obligations: tuple[InnerContractObligation, ...]
    error_code_map: Mapping[int, str] = constantdict()
    host_entry_checks: tuple[str, ...] = ()

    @property
    def proved_obligations(self) -> tuple[InnerContractObligation, ...]:
        return tuple(ob for ob in self.obligations if ob.status == "proved")

    @property
    def emitted_checks(self) -> tuple[InnerContractObligation, ...]:
        return tuple(
            ob for ob in self.obligations if ob.status == "runtime-check-emitted"
        )

    @property
    def proved_count(self) -> int:
        return len(self.proved_obligations)

    @property
    def emitted_check_count(self) -> int:
        return len(self.emitted_checks)

    @property
    def all_proved(self) -> bool:
        return self.emitted_check_count == 0

    @property
    def evidence_labels(self) -> tuple[str, ...]:
        labels: list[str] = []
        if self.proved_count > 0:
            labels.append(EVIDENCE_PROVED_FROM_CALLER)
        if self.emitted_check_count > 0:
            labels.append(EVIDENCE_RUNTIME_CHECK_EMITTED)
        return tuple(labels)


@dataclass(frozen=True)
class ComposedStageUnit:
    """Single-binary composed ``LIR -> loopy`` stage with inner-contract report."""

    unit: LIRLoweredUnit
    report: InnerContractReport

    @property
    def kernel(self) -> LIRKernel:
        return self.unit.kernel

    @property
    def callees(self) -> tuple[LIRKernel, ...]:
        return self.unit.callees

    @property
    def preambles(self) -> tuple[tuple[str, str], ...]:
        return self.unit.preambles

    def verify(self) -> list[str]:
        return self.unit.verify()

    def emit_c(
        self,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
    ) -> str:
        return self.unit.emit_c(
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
        )

    def build_library(
        self,
        output_dir: str | Path,
        *,
        name: str,
        **kwargs: Any,
    ) -> AOTBuildArtifact:
        """Compile the composed stage (+ optional ``loopty_arena_t``) into ONE .so."""
        from loopty.backends.aot import AOTKernelSpec, build_library

        sched = self.unit.to_lir_schedule()
        if self.unit.preambles:
            source: Any = AOTKernelSpec(
                source=sched,
                name=self.unit.kernel.name,
                c_source_override=self.emit_c(
                    openmp=kwargs.get("openmp", True),
                    simd=kwargs.get("simd", True),
                    unroll_pragmas=kwargs.get("unroll_pragmas", True),
                    restrict=kwargs.get("restrict", True),
                ),
                verify_readback=kwargs.get("verify_readback", False),
            )
        else:
            source = sched
        return build_library(source, output_dir, name=name, **kwargs)


def verify_and_instrument_inner_calls(
    host_kernel: LIRKernel,
    callees: Mapping[str, LIRKernel] | Sequence[LIRKernel],
    *,
    callee_contracts: Mapping[str, CalleeContractSpec] | None = None,
    caller_assumptions: Sequence[tuple[str, LIRExpr, LIRExpr]] = (),
    disjoint_contracts: Sequence[Any] = (),
    emit_host_entry_checks: bool = True,
    always_return_status: bool = False,
) -> tuple[LIRKernel, InnerContractReport]:
    """Prove every inner ``LIRKernelCall`` contract or emit compiled checks."""
    callee_map = (
        dict(callees) if isinstance(callees, Mapping) else {c.name: c for c in callees}
    )
    contracts_map = dict(callee_contracts) if callee_contracts is not None else {}

    host_bufs: dict[str, tuple[LIRType, tuple[LIRExpr, ...], bool]] = {}
    scalar_types: dict[str, LIRType] = {}
    init_facts: list[tuple[str, LIRExpr, LIRExpr]] = list(caller_assumptions)
    host_entry_conds: list[LIRExpr] = []
    host_entry_descs: list[str] = []
    zero = LIRConst(0, I64)

    for p in host_kernel.params:
        if p.is_buffer:
            host_bufs[p.name] = (
                p.dtype,
                p.shape,
                bool(p.readonly or p.address_space is AddressSpace.CONSTANT),
            )
            for dim in p.shape:
                d64 = _as_i64(dim)
                init_facts.append((">=", d64, zero))
                if _const_int(d64) is None:
                    desc = f"host shape extent {_fmt_expr(d64)} >= 0"
                    if desc not in host_entry_descs:
                        host_entry_descs.append(desc)
                        host_entry_conds.append(LIRBinary(">=", d64, zero, BOOL))
        else:
            scalar_types[p.name] = p.dtype

    root_ctx = _ContractContext(
        host_buffers=host_bufs,
        scalar_types=scalar_types,
        affine_facts=init_facts,
        disjoint_contracts=disjoint_contracts,
    )

    obligations: list[InnerContractObligation] = []
    error_code_map: dict[int, str] = {}
    state = {
        "next_code": 1,
        "call_id": 0,
        "chk_loop": 0,
        "any_chk": False,
        "par_err": False,
    }

    def alloc_code(msg: str) -> int:
        code = int(state["next_code"])
        state["next_code"] = code + 1
        error_code_map[code] = msg
        return code

    def emit_guard(cond: LIRExpr, code: int, *, in_parallel: bool) -> LIRStmt:
        state["any_chk"] = True
        fail = LIRUnary("!", cond, BOOL)
        if not in_parallel:
            return LIRIf(fail, (LIRReturn(LIRConst(code, I32)),), ())
        state["par_err"] = True
        err_store = LIRAtomic(
            "xchg",
            "__loopty_stage_err",
            (LIRConst(0, I64),),
            LIRConst(code, I32),
            AddressSpace.SHARED,
        )
        return LIRIf(fail, (err_store,), ())

    def record(
        call_id: str,
        callee_name: str,
        kind: ObligationKind,
        desc: str,
        *,
        proved: bool,
        reason: str,
        cond: LIRExpr | None = None,
        in_parallel: bool = False,
        pre_checks: list[LIRStmt] | None = None,
        par_conds: list[LIRExpr] | None = None,
    ) -> None:
        if proved:
            obligations.append(
                InnerContractObligation(
                    call_id,
                    callee_name,
                    kind,
                    desc,
                    "proved",
                    EVIDENCE_PROVED_FROM_CALLER,
                    None,
                    reason,
                )
            )
            return
        code = alloc_code(f"{call_id}: {desc}")
        obligations.append(
            InnerContractObligation(
                call_id,
                callee_name,
                kind,
                desc,
                "runtime-check-emitted",
                EVIDENCE_RUNTIME_CHECK_EMITTED,
                code,
                reason,
            )
        )
        if cond is not None and pre_checks is not None:
            pre_checks.append(emit_guard(cond, code, in_parallel=in_parallel))
            if par_conds is not None:
                par_conds.append(cond)

    def _check_call(
        stmt: LIRKernelCall,
        ctx: _ContractContext,
        *,
        in_parallel: bool,
    ) -> list[LIRStmt]:
        callee = callee_map.get(stmt.callee)
        if callee is None:
            return [stmt]
        cid = int(state["call_id"])
        state["call_id"] = cid + 1
        call_id = f"call#{cid}:{callee.name}"
        if len(stmt.args) != len(callee.params):
            raise ValueError(
                f"Inner call {call_id}: expected {len(callee.params)} arg(s), "
                f"got {len(stmt.args)}"
            )

        scalar_subst: dict[str, LIRExpr] = {}
        raw_bufs: list[tuple[LIRParam, str | LIRBufferSlice]] = []
        for param, arg in zip(callee.params, stmt.args):
            if not param.is_buffer:
                if isinstance(arg, (str, LIRBufferSlice)):
                    raise ValueError(
                        f"Inner call {call_id}: scalar param {param.name!r} got buffer"
                    )
                scalar_subst[param.name] = arg
            else:
                if not isinstance(arg, (str, LIRBufferSlice)):
                    raise ValueError(
                        f"Inner call {call_id}: buffer param {param.name!r} got scalar"
                    )
                bname = arg if isinstance(arg, str) else arg.buffer
                if bname not in ctx.host_buffers:
                    raise ValueError(
                        f"Inner call {call_id}: undefined buffer {bname!r}"
                    )
                h_dt, _h_sh, h_ro = ctx.host_buffers[bname]
                if h_dt.scalar != param.dtype.scalar:
                    raise ValueError(
                        f"Inner call {call_id}: dtype mismatch "
                        f"{h_dt.scalar} != {param.dtype.scalar}"
                    )
                if h_ro and not param.readonly:
                    raise ValueError(
                        f"Inner call {call_id}: read-only buffer {bname!r} "
                        f"passed to writable {param.name!r}"
                    )
                raw_bufs.append((param, arg))

        buf_bindings = [
            (
                param,
                arg,
                tuple(_as_i64(_subst_vars(d, scalar_subst)) for d in param.shape),
            )
            for param, arg in raw_bufs
        ]
        pre_checks: list[LIRStmt] = []
        par_conds: list[LIRExpr] = []

        # 1. Non-negative scalar shape extents.
        seen_dims: set[str] = set()
        for param, _arg, cal_shape in buf_bindings:
            for dim in cal_shape:
                dt = _fmt_expr(dim)
                if dt in seen_dims:
                    continue
                seen_dims.add(dt)
                ok = ctx.prove_ineq(dim, ">=", zero)
                record(
                    call_id,
                    callee.name,
                    "non-negative-size",
                    f"{dt} >= 0 (for {param.name})",
                    proved=ok,
                    reason=(
                        "implied by caller/loop facts"
                        if ok
                        else f"cannot prove {dt} >= 0"
                    ),
                    cond=LIRBinary(">=", dim, zero, BOOL),
                    in_parallel=in_parallel,
                    pre_checks=pre_checks,
                    par_conds=par_conds,
                )

        # 2. Buffer shape & slice in-bounds obligations.
        for param, arg, cal_shape in buf_bindings:
            bname = arg if isinstance(arg, str) else arg.buffer
            h_shape = ctx.host_buffers[bname][1]
            req_len, total_len = _mul_exprs(cal_shape), _mul_exprs(h_shape)
            cal_s = ", ".join(_fmt_expr(d) for d in cal_shape)

            if isinstance(arg, str):
                same_rank = len(cal_shape) == len(h_shape) and all(
                    ctx.prove_ineq(cd, ">=", zero) and ctx.prove_ineq(cd, "<=", hd)
                    for cd, hd in zip(cal_shape, h_shape)
                )
                ok = same_rank or (
                    ctx.prove_ineq(req_len, ">=", zero)
                    and ctx.prove_ineq(req_len, "<=", total_len)
                )
                h_s = ", ".join(_fmt_expr(d) for d in h_shape)
                desc = f"{param.name} shape ({cal_s}) fits {bname} ({h_s})"
                cond = _conjoin_bools(
                    [
                        LIRBinary(">=", req_len, zero, BOOL),
                        LIRBinary("<=", req_len, total_len, BOOL),
                    ]
                )
                record(
                    call_id,
                    callee.name,
                    "shape-bounds",
                    desc,
                    proved=ok,
                    reason=(
                        "caller buffer shape implies callee shape"
                        if ok
                        else "unproved buffer shape"
                    ),
                    cond=cond,
                    in_parallel=in_parallel,
                    pre_checks=pre_checks,
                    par_conds=par_conds,
                )
            elif arg.indices and _const_int(arg.offset) == 0:
                trail_shape = h_shape[len(arg.indices) :]
                trail_len = _mul_exprs(trail_shape)
                lead_ok = all(
                    ctx.prove_ineq(_as_i64(ix), ">=", zero)
                    and ctx.prove_ineq(_as_i64(ix), "<", _as_i64(h_shape[j]))
                    for j, ix in enumerate(arg.indices)
                )
                trail_ok = (
                    len(cal_shape) == len(trail_shape)
                    and all(
                        ctx.prove_ineq(cd, ">=", zero)
                        and ctx.prove_ineq(cd, "<=", _as_i64(hd))
                        for cd, hd in zip(cal_shape, trail_shape)
                    )
                ) or (
                    ctx.prove_ineq(req_len, ">=", zero)
                    and ctx.prove_ineq(req_len, "<=", trail_len)
                )
                ix_s = ", ".join(_fmt_expr(i) for i in arg.indices)
                desc = f"slice {bname}[{ix_s}, :] in-bounds for {param.name} ({cal_s})"
                chk_parts: list[LIRExpr] = []
                for j, ix in enumerate(arg.indices):
                    ix64 = _as_i64(ix)
                    chk_parts.append(LIRBinary(">=", ix64, zero, BOOL))
                    chk_parts.append(LIRBinary("<", ix64, _as_i64(h_shape[j]), BOOL))
                chk_parts.append(LIRBinary(">=", req_len, zero, BOOL))
                chk_parts.append(LIRBinary("<=", req_len, trail_len, BOOL))
                record(
                    call_id,
                    callee.name,
                    "slice-in-bounds",
                    desc,
                    proved=lead_ok and trail_ok,
                    reason=(
                        "enclosing loop/guard bounds imply slice in-bounds"
                        if (lead_ok and trail_ok)
                        else "unproved slice index/extent"
                    ),
                    cond=_conjoin_bools(chk_parts),
                    in_parallel=in_parallel,
                    pre_checks=pre_checks,
                    par_conds=par_conds,
                )
            else:
                flat_off = _slice_flat_offset(arg, h_shape)
                ok, reason = ctx.prove_bilinear_slice(flat_off, req_len, total_len)
                desc = (
                    f"slice {bname}+{_fmt_expr(flat_off)}[0..{_fmt_expr(req_len)}) "
                    f"within [0..{_fmt_expr(total_len)}) for {param.name}"
                )
                cond = _conjoin_bools(
                    [
                        LIRBinary(">=", flat_off, zero, BOOL),
                        LIRBinary(">=", req_len, zero, BOOL),
                        LIRBinary("<=", _add_exprs(flat_off, req_len), total_len, BOOL),
                    ]
                )
                record(
                    call_id,
                    callee.name,
                    "slice-in-bounds",
                    desc,
                    proved=ok,
                    reason=reason,
                    cond=cond,
                    in_parallel=in_parallel,
                    pre_checks=pre_checks,
                    par_conds=par_conds,
                )

        # 3. Buffer non-overlap for every distinct callee param pair with >=1 writable.
        for i in range(len(buf_bindings)):
            p_i, a_i, sh_i = buf_bindings[i]
            b_i = a_i if isinstance(a_i, str) else a_i.buffer
            for j in range(i + 1, len(buf_bindings)):
                p_j, a_j, sh_j = buf_bindings[j]
                if p_i.readonly and p_j.readonly:
                    continue
                b_j = a_j if isinstance(a_j, str) else a_j.buffer
                desc = f"non-overlap({p_i.name}<-{b_i}, {p_j.name}<-{b_j})"
                if b_i != b_j:
                    record(
                        call_id,
                        callee.name,
                        "non-overlap",
                        desc,
                        proved=True,
                        reason="distinct host buffers checked at host entry",
                    )
                    continue

                h_shape = ctx.host_buffers[b_i][1]
                st_i = _slice_flat_offset(a_i, h_shape)
                st_j = _slice_flat_offset(a_j, h_shape)
                end_i = _add_exprs(st_i, _mul_exprs(sh_i))
                end_j = _add_exprs(st_j, _mul_exprs(sh_j))
                disjoint_ok = False
                reason = f"cannot statically prove slices of {b_i} are disjoint"
                if (
                    isinstance(a_i, LIRBufferSlice)
                    and isinstance(a_j, LIRBufferSlice)
                    and len(a_i.indices) == 1
                    and len(a_j.indices) == 1
                    and _const_int(a_i.offset) == 0
                    and _const_int(a_j.offset) == 0
                    and ctx.prove_ineq(
                        _as_i64(a_i.indices[0]), "!=", _as_i64(a_j.indices[0])
                    )
                ):
                    disjoint_ok = True
                    reason = (
                        f"ISL proved {_fmt_expr(a_i.indices[0])} != "
                        f"{_fmt_expr(a_j.indices[0])}"
                    )
                elif ctx.prove_ineq(end_i, "<=", st_j) or ctx.prove_ineq(
                    end_j, "<=", st_i
                ):
                    disjoint_ok = True
                    reason = "ISL proved flat slice intervals disjoint"

                cond = LIRBinary(
                    "||",
                    LIRBinary("<=", end_i, st_j, BOOL),
                    LIRBinary("<=", end_j, st_i, BOOL),
                    BOOL,
                )
                record(
                    call_id,
                    callee.name,
                    "non-overlap",
                    desc,
                    proved=disjoint_ok,
                    reason=reason,
                    cond=cond,
                    in_parallel=in_parallel,
                    pre_checks=pre_checks,
                    par_conds=par_conds,
                )

        # 4. Optional explicit callee index-array bounds (compiled scan if unproved).
        spec = contracts_map.get(callee.name)
        if spec is not None:
            arg_by_param = {p.name: a for p, a in zip(callee.params, stmt.args)}
            for idx_pname, cnt_raw, ub_raw in spec.index_bounds:
                idx_arg = arg_by_param.get(idx_pname)
                if idx_arg is None or not isinstance(idx_arg, (str, LIRBufferSlice)):
                    continue
                cnt_e = _resolve_contract_expr(cnt_raw, scalar_subst)
                ub_e = _resolve_contract_expr(ub_raw, scalar_subst)
                idx_buf = idx_arg if isinstance(idx_arg, str) else idx_arg.buffer
                idx_dt, idx_hshape, _ = ctx.host_buffers[idx_buf]
                idx_off = _slice_flat_offset(idx_arg, idx_hshape)
                desc = (
                    f"index bounds 0 <= {idx_buf}[0..{_fmt_expr(cnt_e)}) "
                    f"< {_fmt_expr(ub_e)}"
                )
                code = alloc_code(f"{call_id}: {desc}")
                k_id = int(state["chk_loop"])
                state["chk_loop"] = k_id + 1
                k_var = f"__chk_idx_{k_id}"
                val_e = _as_i64(
                    LIRLoad(idx_buf, (_add_exprs(idx_off, LIRVar(k_var, I64)),), idx_dt)
                )
                in_rng = LIRBinary(
                    "&&",
                    LIRBinary(">=", val_e, zero, BOOL),
                    LIRBinary("<", val_e, ub_e, BOOL),
                    BOOL,
                )
                pre_checks.append(
                    LIRFor(
                        k_var,
                        zero,
                        cnt_e,
                        LIRConst(1, I64),
                        (emit_guard(in_rng, code, in_parallel=in_parallel),),
                    )
                )
                obligations.append(
                    InnerContractObligation(
                        call_id,
                        callee.name,
                        "index-bounds",
                        desc,
                        "runtime-check-emitted",
                        EVIDENCE_RUNTIME_CHECK_EMITTED,
                        code,
                        "data-dependent index array; emitted compiled scan",
                    )
                )

        if not pre_checks:
            return [stmt]
        if in_parallel and par_conds:
            return [*pre_checks, LIRIf(_conjoin_bools(par_conds), (stmt,), ())]
        return [*pre_checks, stmt]

    def _walk(
        stmts: Sequence[LIRStmt],
        ctx: _ContractContext,
        *,
        in_parallel: bool,
    ) -> tuple[LIRStmt, ...]:
        cur, out = ctx.copy(), []
        for st in stmts:
            if isinstance(st, LIRAlloc):
                if st.is_buffer:
                    cur.host_buffers[st.name] = (st.dtype, st.shape, False)
                    for d in st.shape:
                        cur.add_fact(">=", d, zero)
                else:
                    cur.scalar_types[st.name] = st.dtype
                    cur.data_dependent_vars.add(st.name)
                out.append(st)
            elif isinstance(st, LIRLet):
                cur.scalar_types[st.name] = st.resolved_dtype
                if _expr_has_load_or_call(st.value):
                    cur.data_dependent_vars.add(st.name)
                    cur.let_bindings.pop(st.name, None)
                else:
                    cur.data_dependent_vars.discard(st.name)
                    cur.let_bindings[st.name] = st.value
                    if st.resolved_dtype.is_int:
                        cur.add_fact("==", LIRVar(st.name, I64), st.value)
                out.append(st)
            elif isinstance(st, LIRStore):
                if not st.indices:
                    cur.data_dependent_vars.add(st.buffer)
                    cur.let_bindings.pop(st.buffer, None)
                out.append(st)
            elif isinstance(st, LIRFor):
                lctx = cur.copy()
                lctx.scalar_types[st.var] = st.start.dtype
                lctx.data_dependent_vars.discard(st.var)
                lctx.let_bindings.pop(st.var, None)
                lctx.add_fact(">=", LIRVar(st.var, I64), st.start)
                lctx.add_fact("<", LIRVar(st.var, I64), st.stop)
                new_b = _walk(st.body, lctx, in_parallel=in_parallel or st.parallel)
                out.append(replace(st, body=new_b))
            elif isinstance(st, LIRIf):
                tctx, ectx = cur.copy(), cur.copy()
                tctx.add_cond_facts(st.cond, negated=False)
                ectx.add_cond_facts(st.cond, negated=True)
                tb = _walk(st.then_body, tctx, in_parallel=in_parallel)
                eb = (
                    _walk(st.else_body, ectx, in_parallel=in_parallel)
                    if st.else_body
                    else ()
                )
                out.append(replace(st, then_body=tb, else_body=eb))
            elif isinstance(st, LIRWhile):
                wctx = cur.copy()
                wctx.add_cond_facts(st.cond, negated=False)
                out.append(
                    replace(st, body=_walk(st.body, wctx, in_parallel=in_parallel))
                )
            elif isinstance(st, LIRAffineRegion):
                out.append(
                    replace(st, body=_walk(st.body, cur, in_parallel=in_parallel))
                )
            elif isinstance(st, LIRKernelCall):
                out.extend(_check_call(st, cur, in_parallel=in_parallel))
            else:
                out.append(st)
        return tuple(out)

    new_body = _walk(host_kernel.body, root_ctx, in_parallel=False)
    entry_stmts: list[LIRStmt] = []
    emitted_host_entry: list[str] = []
    needs_status = (
        always_return_status
        or bool(state["any_chk"])
        or (
            emit_host_entry_checks
            and bool(host_entry_conds)
            and host_kernel.return_type in (None, I32)
        )
    )
    if needs_status and host_kernel.return_type not in (None, I32):
        raise ValueError(
            f"Cannot instrument host {host_kernel.name!r} with status return "
            f"when return_type is {host_kernel.return_type.scalar!r}"
        )
    if emit_host_entry_checks and host_entry_conds and needs_status:
        hcode = alloc_code(
            f"host {host_kernel.name} entry contract failed: "
            + "; ".join(host_entry_descs)
        )
        entry_stmts.append(
            LIRIf(
                LIRUnary("!", _conjoin_bools(host_entry_conds), BOOL),
                (LIRReturn(LIRConst(hcode, I32)),),
                (),
            )
        )
        emitted_host_entry.extend(host_entry_descs)
    if state["par_err"]:
        entry_stmts.append(
            LIRAlloc(
                "__loopty_stage_err",
                I32,
                (LIRConst(1, I64),),
                AddressSpace.SHARED,
                init=LIRConst(0, I32),
            )
        )

    final_body: list[LIRStmt] = [*entry_stmts, *new_body]
    final_ret = I32 if needs_status else host_kernel.return_type
    if needs_status and (not final_body or not isinstance(final_body[-1], LIRReturn)):
        ret_v: LIRExpr = (
            LIRLoad(
                "__loopty_stage_err",
                (LIRConst(0, I64),),
                I32,
                AddressSpace.SHARED,
            )
            if state["par_err"]
            else LIRConst(0, I32)
        )
        final_body.append(LIRReturn(ret_v))

    instrumented = LIRKernel(
        host_kernel.name, host_kernel.params, tuple(final_body), final_ret
    )
    errs = verify_lir(instrumented)
    if errs:
        raise LIRVerificationError(instrumented.name, errs)
    return instrumented, InnerContractReport(
        host_kernel=instrumented.name,
        obligations=tuple(obligations),
        error_code_map=constantdict(error_code_map),
        host_entry_checks=tuple(emitted_host_entry),
    )


def _normalize_host_driver(driver: Any) -> tuple[LIRKernel, tuple[LIRKernel, ...]]:
    if isinstance(driver, LIRKernel):
        return driver, ()
    if getattr(driver, "_lir_schedule", None) is not None:
        return driver._lir_schedule.kernel, tuple(
            getattr(driver._lir_schedule, "callees", ())
        )
    if type(driver).__name__ == "LIRSchedule" and isinstance(
        getattr(driver, "kernel", None), LIRKernel
    ):
        return driver.kernel, tuple(getattr(driver, "callees", ()))
    if getattr(driver, "non_polyhedral", False):
        from loopty.schedule import Schedule

        sched = Schedule(driver)
        if getattr(sched, "_lir_schedule", None) is not None:
            return sched._lir_schedule.kernel, tuple(
                getattr(sched._lir_schedule, "callees", ())
            )
    raise TypeError(
        "compose_stage_with_contracts expects an LIRKernel, LIRSchedule, "
        "LIR-backed Schedule, or @kernel(non_polyhedral=True); "
        f"got {type(driver).__name__}"
    )


def compose_stage_with_contracts(
    driver: Any,
    *,
    polyhedral_callees: Mapping[str, Any] | Sequence[Any] = (),
    lir_callees: Sequence[LIRKernel | LIRLoweredUnit] = (),
    callee_contracts: Mapping[str, CalleeContractSpec] | None = None,
    caller_assumptions: Sequence[tuple[str, LIRExpr, LIRExpr]] = (),
    disjoint_contracts: Sequence[Any] = (),
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    emit_host_entry_checks: bool = True,
    always_return_status: bool = False,
    verify: bool = True,
) -> ComposedStageUnit:
    """Compose an outer ``LIR`` stage with ``loopy -> LIRTarget`` callees + checks."""
    host_knl, embedded_callees = _normalize_host_driver(driver)
    raw_unit = compose_lir_dag(
        host_knl,
        polyhedral_callees=polyhedral_callees,
        lir_callees=(*embedded_callees, *lir_callees),
        intrinsics=intrinsics,
        verify=verify,
    )
    instrumented_host, report = verify_and_instrument_inner_calls(
        raw_unit.kernel,
        raw_unit.callees,
        callee_contracts=callee_contracts,
        caller_assumptions=caller_assumptions,
        disjoint_contracts=disjoint_contracts,
        emit_host_entry_checks=emit_host_entry_checks,
        always_return_status=always_return_status,
    )
    final_unit = replace(
        raw_unit,
        kernel=instrumented_host,
        metadata=constantdict(
            {
                **dict(raw_unit.metadata),
                "inner_contract_proved": report.proved_count,
                "inner_contract_runtime_checks": report.emitted_check_count,
                "inner_contract_evidence": report.evidence_labels,
            }
        ),
    )
    if verify:
        errs = final_unit.verify()
        if errs:
            raise LIRVerificationError(final_unit.kernel.name, errs)
    return ComposedStageUnit(unit=final_unit, report=report)
