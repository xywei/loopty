"""Core generic lowering (``lower_generic``), arguments, tables, and temporaries."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from constantdict import constantdict
from loopy.kernel.function_interface import CallableKernel, ScalarCallable
from loopy.kernel.tools import CallablesIDCollector
from loopy.types import NumpyType

from loopty.backends.exprs import (
    _arrays_read_in_loopy_expr,
    _converted,
    _distinguish_scalars,
    _hoist_lets,
    _Keys,
    _names_in,
    _share_scalars,
    _shared_sums,
    _SumsByName,
    expr_children,
    reductions_of,
    walk,
)
from loopty.backends.lower.builder import (
    Lowering,
    _Builder,
    _called_functions,
    _kernel_name,
    _reads_assignee,
    _refuse_bounds_over_reduction_binders,
    _refuse_colliding_ids,
    _refuse_free_name_sorts,
    _refuse_packed_without_interval_rows,
    _render,
    _sanitize,
    _written_arrays,
    box_is_shape,
)
from loopty.backends.lower.domains import (
    _backend_domain,
    _bounded,
    _count_inits,
    _depth_cuts,
    _detach_branching_domains,
    _domain_over,
    _domain_params,
    _loops_before_fiber,
    _merge_domains,
    _nest_domains,
    _no_assumptions,
    _plain,
    _refuse_bounds_rewritten_in_a_loop,
    _refuse_redefined_inames,
    _restore_narrower_domains,
    _said,
    _scalar_assumptions,
    _single_basic_set_hull,
    _statement_domains,
    _widen_outer_guarded_domains,
    guarded_on_its_loops,
)
from loopty.backends.lower.targets import (
    _COMPLEX_INCLUDE,
    _LANG_VERSION,
    _NO_CONTRACTION_TAG,
    _POWER_TAG,
    NO_CONTRACTION_FLAG,
    NO_CONTRACTION_PRAGMAS,
    POWER_INCLUDES,
    target_for,
)
from loopty.backends.names import (
    language_of,
)
from loopty.backends.targets import (
    _GPU_TARGETS,
    LoweringError,
    ScalarArg,
    _CudaFastExp2,
    _NativeExp2,
    _RealExp2,
    _RealLog2,
    array_dtype,
    is_cuda_target,
    numpy_dtype,
)
from loopty.backends.toolchain import C_FLAGS
from loopty.ir.contract import compiled_storage
from loopty.ir.domain import Union
from loopty.ir.expr import (
    CALL_TYPES,
    POWER_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import NonAffine, expr_text, statement_accesses
from loopty.ir.library import register_callables
from loopty.ir.promotion import MATH_FUNCTIONS
from loopty.ir.term import ArrType, Stmt, Term
from loopty.verify.isl_reading import declining
from loopty.verify.named import to_named_set

if TYPE_CHECKING:
    from loopty.ir.layout import Layout

@declining()
def lower_generic(
    term: Term,
    target: str = "c",
    layouts: Mapping[str, str | Layout] | None = None,
    *,
    fast_math: bool = False,
    math_policy: Any = None,
) -> Lowering:
    """Lower ``term``, keeping the map from term statements to instructions."""
    _refuse_free_name_sorts(term)
    _refuse_colliding_ids(term)
    if term.evaluations:
        from lanky.ledger import Status

        from loopty.verify.oracle import IslOracle
        from loopty.verify.typing import evaluation_bounds

        oracle = IslOracle()
        for fact in evaluation_bounds(term):
            answer = oracle.establish(fact) or fact
            if answer.status not in (Status.DECIDED, Status.PROVED):
                raise LoweringError(
                    f"the unused condition at {fact.where} still evaluates its "
                    f"array reads. {fact.statement} is {answer.status.value}. "
                    "Guard the index before reading it"
                )
    from loopty.backends.fast_math import (
        MathPolicy,
        c_compiler_flags,
        fp_contract_pragma,
        math_policy_for,
    )

    base_contraction = allows_contraction(term)
    base_policy = math_policy_for(term, target=target or "c")
    explicit_policy: MathPolicy | None = None
    if math_policy is not None or fast_math:
        if math_policy is not None:
            if not isinstance(math_policy, MathPolicy):
                raise TypeError(
                    "math_policy must be a MathPolicy or None, "
                    f"got {type(math_policy).__name__}"
                )
            # Exact outputs never enable unsafe FMA or fast-math lowering.
            if base_policy.exactness == "exact":
                explicit_policy = base_policy
            else:
                explicit_policy = math_policy_for(math_policy, target=target or "c")
        else:
            explicit_policy = base_policy
    effective_fast_math = (
        explicit_policy.fast_transcendentals if explicit_policy is not None else False
    )

    builder = _Builder(term, target, layouts, fast_math=effective_fast_math)
    _refuse_packed_without_interval_rows(term, builder)
    _refuse_bounds_over_reduction_binders(term, builder)
    builder.plan_reductions()
    expr = builder.expr
    ragged_bounds = {
        **builder.ragged_bound_params,
        **{name: ("", sites[0].inames[-1])
           for name, sites in builder.direct_bounds.items() if sites[0].inames},
    }

    domains: list[isl.Set] = []
    insns: list[Any] = []
    insn_ids: dict[str, str] = {}
    writes_before: dict[str, list[str]] = {}
    reads_before: dict[str, list[str]] = {}

    #: The domains each statement contributed, kept so that a statement whose
    own_domains: dict[str, list[isl.Set]] = {}
    #: Unguarded loop-nest stretches per tuple of inames, when ``stmt.loop_domain``
    #: is available (used by :func:`_widen_outer_guarded_domains`, #924).
    unguarded_domains: dict[tuple[str, ...], list[isl.Set]] = {}
    #: The same loops with every bound their statements give them.
    exact_domains: list[isl.Set] = []
    #: Each instruction that computes a sum of a statement once, before it
    sum_statements: dict[str, str] = {}
    #: Instruction id that computes each hoisted shared reduction temporary.
    sum_insn_of_temp: dict[str, str] = {}
    lower_pkg = sys.modules.get("loopty.backends.lower")
    depth_cuts_fn = (
        getattr(lower_pkg, "_depth_cuts", _depth_cuts)
        if lower_pkg is not None
        else _depth_cuts
    )
    cuts = depth_cuts_fn(term, ragged_bounds)

    for stmt in term.stmts:
        if not isinstance(stmt, Stmt):  # pragma: no cover - defensive
            raise LoweringError(f"not a statement: {stmt!r}")
        # A scalar introduced by a guard can be far outside the array's
        loop_stmt = stmt
        # So is a guard on a row's length (val.dom[r].size > 0), which the
        if guarded_on_its_loops(stmt, {*builder.scalar_types, *builder.row_lengths}):
            loop_stmt = dataclasses.replace(stmt, domain=stmt.loop_domain)
        mine = _statement_domains(loop_stmt, ragged_bounds, cuts[stmt.id])
        target_name = stmt.assignee.array
        target_type = builder.arr_types.get(target_name)
        zeroes_union = (
            stmt.id == f"{target_name}.zeros" and target_type is not None
            and isinstance(target_type.domain, Union)
        )
        own_domains[_sanitize(stmt.id)] = list(mine)
        if stmt.guard is not None and stmt.loop_domain is not None and cuts[stmt.id]:
            unguarded_stretches = _statement_domains(
                dataclasses.replace(stmt, domain=stmt.loop_domain),
                ragged_bounds,
                cuts[stmt.id],
            )
        else:
            unguarded_stretches = mine
        for stretch in unguarded_stretches:
            unguarded_domains.setdefault(
                tuple(stretch.get_var_names(isl.dim_type.set)), []
            ).append(stretch)
        exact_domains += _statement_domains(
            loop_stmt, ragged_bounds, cuts[stmt.id], exactly=True
        )
        if zeroes_union:
            # Independently sized pieces need not form one convex loop.
            for points in mine:
                loop = points
                if points.n_basic_set() > 1:
                    for size in target_type.domain.extent_names():
                        pos = loop.find_dim_by_name(isl.dim_type.param, size)
                        if pos >= 0:
                            loop = loop.lower_bound_val(isl.dim_type.param, pos, 0)
                    loop = _single_basic_set_hull(loop)
                domains.append(loop)
        else:
            domains.extend(mine)

        if stmt.kind not in ("assign", "accumulate"):
            raise LoweringError(
                f"statement {stmt.id} has kind {stmt.kind!r}; "
                "expected 'assign' or 'accumulate'"
            )
        if stmt.kind == "accumulate" and not _reads_assignee(stmt):
            raise LoweringError(
                f"statement {stmt.id} has kind 'accumulate' but its expression "
                f"does not read {_render(stmt.assignee)}. An accumulating "
                "statement records the complete right-hand side, so "
                "'y[r] += t' is Stmt(assignee=y[r], expr=y[r] + t); see "
                "loopty.ir.term.Stmt. Write the whole right-hand side, or use "
                "kind='assign'."
            )
        # A reduction's plan is looked up by the statement it is lowered in;
        # see _Builder.plan_reductions.
        builder.statement = stmt.id
        builder.used_shared_reductions.clear()
        builder.forced_loopy_sums.clear()
        builder.pending_argexts.clear()
        builder.argext_inames.clear()
        if zeroes_union:
            # The compiler-generated initialization visits all pieces in one
            # logical statement. Each piece has its own base and row table.
            piece, *rest = (expr(index) for index in stmt.assignee.indices)
            addresses = [
                builder.domain_access(
                    target_name, target_type, (p, *rest)
                ).index_tuple[0]
                for p in range(len(target_type.domain.pieces))
            ]
            address = addresses[-1]
            for p in reversed(range(len(addresses) - 1)):
                address = prim.If(
                    prim.Comparison(piece, "==", p), addresses[p], address
                )
            assignee = prim.Subscript(prim.Variable(target_name), address)
        else:
            assignee = expr(stmt.assignee)
        if stmt.lets:
            let_term_key = _Keys()
            let_keys: dict[int, int] = {}
            for idx, item in enumerate(stmt.lets):
                let_keys.setdefault(let_term_key(item), idx)
            expr.start_lets(let_term_key, let_keys)
            try:
                body = expr(stmt.expr)
            finally:
                captured_lets = expr.finish_lets()
        else:
            captured_lets = []
            body = expr(stmt.expr)

        # What this statement reads, from the one collector every rule uses:
        read_arrays = {
            array
            for array, _indices, kind, _inames, _domain in statement_accesses(
                stmt, term
            )
            if kind in ("read", "acc")
        }
        written = stmt.assignee.array

        # Order the statements by their data: a statement runs after every
        depends: set[str] = set()
        for array in read_arrays:
            depends.update(writes_before.get(array, ()))
        depends.update(writes_before.get(written, ()))
        depends.update(reads_before.get(written, ()))

        insn_id = _sanitize(stmt.id)
        insn_ids[stmt.id] = insn_id
        predicates = frozenset()
        if stmt.guard is not None:
            condition = expr.condition(stmt.guard)
            if written in _names_in(condition):
                from lanky.ir import Subscript, Var
                from lanky.terms import render

                cell = render(Subscript(Var(written), stmt.assignee.indices))
                text = stmt.text or f"{cell} = {render(stmt.expr)}"
                raise LoweringError(
                    f"{text} at {stmt.where}: its guard {render(stmt.guard)} "
                    f"reads {written}, the array this statement writes. "
                    f"For an in-bounds cell, write {cell} = "
                    f"({render(stmt.expr)} if {render(stmt.guard)} else {cell}). "
                    "For a conditional address, save the guard in a separate array"
                )
            predicates = frozenset([condition])
        for temp_name in builder.used_shared_reductions:
            owner_sum_id = sum_insn_of_temp.get(temp_name)
            if owner_sum_id is not None:
                depends.add(owner_sum_id)
        sums, body = _shared_sums(
            body,
            f"sum_{insn_id}",
            builder,
            forced=builder.forced_loopy_sums or None,
        )
        if captured_lets:
            if sums:
                sum_key = _Keys()
                sum_names = {
                    sum_key(reduction): name for name, reduction, _where in sums
                }
                sum_mapper = _SumsByName(sum_names, sum_key)
                captured_lets = [sum_mapper(item) for item in captured_lets]
            builder.statement_lets[insn_id] = captured_lets
        # The sums wait for what the statement waits for, and not for one
        before = frozenset(depends)
        argext_done: dict[str, str] = {}
        for position, (
            arg_op,
            j_name,
            nested_outer,
            arg_body,
            val_dtype,
            best_idx_name,
            best_val_name,
            cur_val_name,
            take_name,
        ) in enumerate(builder.pending_argexts):
            outer_set = frozenset((*stmt.inames, *nested_outer))
            inner_set = frozenset((*outer_set, j_name))
            prefix = f"{insn_id}_arg{position}"
            init_idx_id = f"{prefix}_init_idx"
            init_val_id = f"{prefix}_init_val"
            eval_id = f"{prefix}_eval"
            cmp_id = f"{prefix}_cmp"
            upd_val_id = f"{prefix}_upd_val"
            upd_idx_id = f"{prefix}_upd_idx"
            inner_deps = set(before)
            for name in _names_in(arg_body):
                if name in argext_done:
                    inner_deps.add(argext_done[name])
            op_cmp = "<" if arg_op == "argmin" else ">"
            arg_insns = [
                lp.Assignment(
                    assignee=prim.Variable(best_idx_name),
                    expression=np.int64(-1),
                    id=init_idx_id,
                    within_inames=outer_set,
                    within_inames_is_final=True,
                    depends_on=before,
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(best_val_name),
                    expression=val_dtype.type(0),
                    id=init_val_id,
                    within_inames=outer_set,
                    within_inames_is_final=True,
                    depends_on=before,
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(cur_val_name),
                    expression=arg_body,
                    id=eval_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset(inner_deps | {init_idx_id, init_val_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(take_name),
                    expression=prim.If(
                        prim.LogicalOr(
                            (
                                prim.Comparison(
                                    prim.Variable(best_idx_name), "<", np.int64(0)
                                ),
                                prim.Comparison(
                                    prim.Variable(cur_val_name),
                                    op_cmp,
                                    prim.Variable(best_val_name),
                                ),
                            )
                        ),
                        np.int32(1),
                        np.int32(0),
                    ),
                    id=cmp_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset({eval_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(best_val_name),
                    expression=prim.If(
                        prim.Comparison(prim.Variable(take_name), "!=", np.int32(0)),
                        prim.Variable(cur_val_name),
                        prim.Variable(best_val_name),
                    ),
                    id=upd_val_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset({cmp_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(best_idx_name),
                    expression=prim.If(
                        prim.Comparison(prim.Variable(take_name), "!=", np.int32(0)),
                        _converted(prim.Variable(j_name), np.dtype(np.int64)),
                        prim.Variable(best_idx_name),
                    ),
                    id=upd_idx_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset({cmp_id, upd_val_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
            ]
            insns.extend(arg_insns)
            for arg_insn in arg_insns:
                own_domains[arg_insn.id] = own_domains[_sanitize(stmt.id)]
                sum_statements[arg_insn.id] = stmt.id
            for array in _arrays_read_in_loopy_expr(arg_body, builder):
                reads_before.setdefault(array, []).append(eval_id)
            argext_done[best_idx_name] = upd_idx_id
            depends.add(upd_idx_id)
        for position, (name, reduction, where) in enumerate(sums):
            sum_id = f"{insn_id}_sum{position}"
            insns.append(
                lp.Assignment(
                    assignee=prim.Variable(name),
                    expression=reduction,
                    id=sum_id,
                    within_inames=frozenset(stmt.inames),
                    within_inames_is_final=True,
                    depends_on=before,
                    depends_on_is_final=True,
                    predicates=(
                        predicates if where is None else predicates | {where}
                    ),
                )
            )
            own_domains[sum_id] = own_domains[_sanitize(stmt.id)]
            sum_statements[sum_id] = stmt.id
            sum_insn_of_temp[name] = sum_id
            for array in _arrays_read_in_loopy_expr(reduction, builder):
                reads_before.setdefault(array, []).append(sum_id)
            depends.add(sum_id)
        insns.append(
            lp.Assignment(
                assignee=assignee,
                expression=body,
                id=insn_id,
                within_inames=frozenset(stmt.inames),
                # Final too: these are every loop around the statement, and no
                within_inames_is_final=True,
                depends_on=frozenset(depends),
                # Final, so that loopy adds nothing to it. Its single-writer
                depends_on_is_final=True,
                predicates=predicates,
            )
        )
        for array in read_arrays:
            reads_before.setdefault(array, []).append(insn_id)
        writes_before.setdefault(written, []).append(insn_id)

    domains.extend(builder.extra_domains)

    count_insns, count_ids, count_reads = _count_inits(term, builder, domains)
    statement_of = {insn_id: stmt_id for stmt_id, insn_id in insn_ids.items()}
    for param, count_id in count_ids.items():
        if count_id in statement_of:
            raise LoweringError(
                f"statement {statement_of[count_id]!r} of {term.name} is "
                f"lowered as the instruction {count_id!r}, which is the id of "
                f"the instruction that computes the row length {param}, and "
                "loopy needs one instruction per id: give the statement "
                "another id"
            )
    if count_insns:
        # A bound's instruction is ordered by the same rule as the statements,
        by_id = {insn.id: insn for insn in insns}
        count_params = {count_id: param for param, count_id in count_ids.items()}
        count_depends: dict[str, frozenset[str]] = {}
        first_use: dict[str, str] = {}
        rewritten: dict[str, str] = {}
        writers: dict[str, list[str]] = {}
        uses: dict[str, list[tuple[Stmt, int]]] = {}
        for stmt in term.stmts:
            insn = by_id[insn_ids[stmt.id]]
            loops = _domain_over(stmt.domain, stmt.inames)
            nest = (
                loops
                if stmt.loop_domain is None
                else _domain_over(stmt.loop_domain, stmt.inames)
            )
            needed = {
                count_ids[param]
                for param in _domain_params(loops)
                if param in count_ids
            }
            for count_id in needed:
                uses.setdefault(count_id, []).append(
                    (stmt, _loops_before_fiber(nest, count_params[count_id]))
                )
            for reduction in reductions_of(stmt.expr):
                for param in _domain_params(reduction.domain):
                    if param in count_ids:
                        needed.add(count_ids[param])
                        # A sum is evaluated inside every loop of its statement.
                        uses.setdefault(count_ids[param], []).append(
                            (stmt, len(stmt.inames))
                        )
            stale = sorted(needed & rewritten.keys())
            if stale:
                count_id = stale[0]
                source = next(
                    stmt.assignee.array for stmt in term.stmts
                    if stmt.id == rewritten[count_id]
                )
                raise LoweringError(
                    f"the statement {_said(term, stmt.id)} is bounded by the row "
                    f"length {count_params[count_id]}, which is computed from "
                    f"{source} once, where {_said(term, first_use[count_id])} first "
                    f"needs it; {_said(term, rewritten[count_id])} rewrites {source} "
                    "before it runs, so it would see the old length. Rewrite "
                    f"{source} after the last statement bounded by it, or in a "
                    "kernel of its own."
                )
            for count_id in needed - count_depends.keys():
                count_depends[count_id] = frozenset(
                    writer for name in count_reads[count_id]
                    for writer in writers.get(name, ())
                )
                first_use[count_id] = stmt.id
            written = stmt.assignee.array
            overwrites = {
                count_id
                for count_id in count_depends
                if written in count_reads[count_id]
            }
            for count_id in overwrites:
                rewritten.setdefault(count_id, stmt.id)
            needed |= overwrites
            if needed:
                by_id[insn.id] = insn.copy(depends_on=insn.depends_on | needed)
                for sum_id, owner_id in sum_statements.items():
                    if owner_id == stmt.id and sum_id in by_id:
                        by_id[sum_id] = by_id[sum_id].copy(
                            depends_on=by_id[sum_id].depends_on | needed
                        )
            writers.setdefault(written, []).append(insn.id)
        _refuse_bounds_rewritten_in_a_loop(
            term, count_insns, count_params, count_reads, uses, builder.direct_bounds
        )
        insns = [by_id[insn.id] for insn in insns]
        # A bound no statement needs keeps the heuristic, as before.
        count_insns = [
            insn.copy(depends_on=count_depends[insn.id], depends_on_is_final=True)
            if insn.id in count_depends
            else insn
            for insn in count_insns
        ]
        insns = count_insns + insns

    insns = _hoist_lets(insns, term, builder, insn_ids, own_domains, sum_statements)
    merged = _nest_domains(_bounded(_merge_domains(domains), exact_domains))
    merged = _detach_branching_domains(merged, insns, set(ragged_bounds))
    merged = _widen_outer_guarded_domains(
        merged, insns, own_domains, unguarded_domains, set(ragged_bounds)
    )
    _refuse_redefined_inames(merged, term)
    insns = _restore_narrower_domains(insns, own_domains, merged)
    called = _called_functions(term)
    insns = _share_scalars(
        insns, builder, statement_of, sum_statements,
        math_calls=bool(called & MATH_FUNCTIONS),
    )

    args, array_args, value_args, outputs = _arguments(
        term, builder, domains, count_ids, insns
    )

    contraction = (
        base_contraction and explicit_policy.allow_fma
        if explicit_policy is not None
        else base_contraction
    )
    if explicit_policy is not None:
        pragma = fp_contract_pragma(explicit_policy)
        preambles = () if pragma is None else ((_NO_CONTRACTION_TAG, pragma),)
    else:
        preambles = () if contraction else _no_contraction_preambles(target)
    lower_pkg = sys.modules.get("loopty.backends.lower")
    target_for_fn = (
        getattr(lower_pkg, "target_for", target_for)
        if lower_pkg is not None
        else target_for
    )
    made_for = target_for_fn(target)
    kernel = lp.make_kernel(
        [_backend_domain(domain) for domain in merged],
        _distinguish_scalars(insns),
        args,
        target=made_for,
        lang_version=_LANG_VERSION,
        name=_kernel_name(
            term.name, [arg.name for arg in args], language_of(made_for)
        ),
        preambles=(*preambles, *_power_preambles(term, target)),
        assumptions=to_named_set(_no_assumptions(merged)),
    )
    for dtype in sorted(set(builder.bit_tables.values()), key=lambda d: d.name):
        name = f"loopty_table_{dtype.name}"
        decoder, _ = _TableValue(name).with_types({}, None)
        kernel = lp.register_callable(kernel, name, decoder)
    if builder.bit_tables:
        entry = kernel.default_entrypoint
        kernel = kernel.copy(callables_table=kernel.callables_table.set(
            entry.name, _TableKernel(entry)
        ))
    if target in ("c", None):
        if explicit_policy is not None:
            flags = [*C_FLAGS, *c_compiler_flags(explicit_policy)]
        else:
            flags = [*C_FLAGS] if contraction else [*C_FLAGS, NO_CONTRACTION_FLAG]
        kernel = lp.set_options(kernel, build_options=flags)
    cuda_fast_exp2 = (
        effective_fast_math and is_cuda_target(target) and "exp2" in called
    )
    for function, callable_type in (("log2", _RealLog2), ("exp2", _RealExp2)):
        if function in called:
            for name in (function, f"{function}f"):
                if name == "exp2f" and cuda_fast_exp2:
                    continue
                kernel = lp.register_callable(kernel, name, callable_type(name))
    if effective_fast_math and target == "opencl" and "exp2" in called:
        kernel = lp.register_callable(kernel, "native_exp2", _NativeExp2("native_exp2"))
    if cuda_fast_exp2:
        kernel = lp.register_callable(kernel, "exp2f", _CudaFastExp2("exp2f"))
    kernel = register_callables(kernel, term, target)
    assumptions = _scalar_assumptions(term, {arg.name for arg in args}, builder)
    if assumptions is not None:
        # Not ``if assumptions:``: truthiness on an isl set is ``__len__``,
        # which islpy deprecates for a BasicSet.
        kernel = lp.assume(kernel, to_named_set(assumptions))
    # Pin the loop nest to the order the body was written in. loopy is free to
    for stmt in term.stmts:
        if len(stmt.inames) > 1:
            kernel = lp.prioritize_loops(kernel, ",".join(stmt.inames))
    return Lowering(
        term=term,
        kernel=kernel,
        insn_ids=insn_ids,
        array_args=array_args,
        value_args=value_args,
        outputs=outputs,
        ragged=dict(builder.ragged),
        target=target,
        reduction_inames=_reduction_inames(term, builder),
        contraction=contraction,
        temporaries=tuple(
            name for name, _ in term.temporaries if name not in dict(term.checks)
        ),
        storage=dict(builder.storage),
        tables=dict(builder.tables),
        bases=dict(builder.bases),
        temporary_sizes=dict(builder.temporary_sizes),
        checks=dict(term.checks),
        row_length_inits=count_ids,
        sum_statements=sum_statements,
        math_policy=explicit_policy or base_policy,
    )


def _reduction_inames(term: Term, builder: _Builder) -> dict[str, tuple[str, ...]]:
    """Each reduction's inames in the generated kernel; see :class:`Lowering`."""
    out: dict[str, tuple[str, ...]] = {}
    for stmt in term.stmts:
        for position, reduction in enumerate(reductions_of(stmt.expr)):
            renaming = builder.reduction_rename(reduction, stmt.id)
            out[f"{stmt.id}:{position}"] = tuple(
                renaming.get(name, name) for name in reduction.inames
            )
    return out


def allows_contraction(term: Term) -> bool:
    """Whether the compiled code may fuse ``a * b + c`` into one multiply-add."""
    from loopty.backends.executor import exactness_of_output

    return not any(
        exactness_of_output(term, None, name) == "exact"
        for name in _written_arrays(term)
    )


def _no_contraction_preambles(target: str | None) -> tuple[tuple[str, str], ...]:
    """The preamble that asks the target's compiler not to contract, if any."""
    pragma = NO_CONTRACTION_PRAGMAS.get((target or "c").partition(":")[0])
    return () if pragma is None else ((_NO_CONTRACTION_TAG, pragma),)


def _power_preambles(term: Term, target: str | None) -> tuple[tuple[str, str], ...]:
    """The headers a power needs on the C targets, when the term has one."""
    if (target or "c") not in ("c", "c-source", "wasm"):
        return ()
    nodes = [
        node
        for stmt in term.stmts
        for node in walk((stmt.assignee, stmt.expr, stmt.guard))
    ]
    if not any(
        isinstance(node, POWER_TYPES)
        and not _written_as_product(node)
        or _integer_power_call(node)
        for node in nodes
    ):
        return ()
    sorts = [typ.dtype for typ in term.array_types.values()]
    sorts += [sort for _, sort in term.params if not isinstance(sort, ArrType)]
    stored = [compiled_storage(sort) for sort in sorts]
    complex_term = any(dtype is not None and dtype.kind == "c" for dtype in stored)
    complex_term = complex_term or any(
        isinstance(node, complex | np.complexfloating) for node in nodes
    )
    if complex_term:
        return ((_POWER_TAG, f"{POWER_INCLUDES}\n{_COMPLEX_INCLUDE}"),)
    return ((_POWER_TAG, POWER_INCLUDES),)


def _integer_power_call(node: Any) -> bool:
    """Whether ``node`` is ``ipow(x, n)``, which loopy writes as its own power."""
    return (
        isinstance(node, CALL_TYPES)
        and isinstance(node.function, VAR_TYPES)
        and node.function.name in ("ipow", "pow")
        and not (
            len(node.parameters) == 2
            and isinstance(node.parameters[1], int | np.integer)
            and node.parameters[1] in (0, 1, 2)
        )
    )


def _written_as_product(power: prim.Power) -> bool:
    """Whether loopy writes a power without a call: exponent ``0``, ``1`` or ``2``."""
    exponent = power.exponent
    return isinstance(exponent, int | float | np.number) and exponent in (0, 1, 2)



def _used_names(domains: Sequence[isl.Set], insns: Sequence[Any]) -> set[str]:
    """Names the generated code itself mentions: domain parameters and variables."""
    names: set[str] = set()
    for domain in domains:
        names.update(_domain_params(domain))
    stack: list[Any] = []
    for insn in insns:
        stack += (insn.assignee, insn.expression, *getattr(insn, "predicates", ()))
    while stack:
        node = stack.pop()
        if isinstance(node, VAR_TYPES):
            names.add(node.name)
        elif isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
            # The callee is a function the target provides, whatever array has
            # the same name.
            stack += node.parameters
        else:
            stack += expr_children(node)
    return names


def _arguments(
    term: Term,
    builder: _Builder,
    domains: Sequence[isl.Set],
    count_ids: dict[str, str],
    insns: Sequence[Any],
) -> tuple[list[Any], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The loopy arguments of a term, in signature order."""
    used = _used_names(domains, insns)
    # An array the generated code never mentions cannot be passed: loopy's C
    aside = term.omittable_inputs
    untouched = [
        name
        for name, typ in term.params
        if isinstance(typ, ArrType) and name not in used and name not in aside
    ]
    if untouched:
        plural = "s" if len(untouched) > 1 else ""
        raise LoweringError(
            f"the array parameter{plural} {', '.join(untouched)} of {term.name} "
            f"{'are' if plural else 'is'} never read or written by the body, and "
            "loopy's C target cannot pass such an argument: the device function's "
            "signature lists only the arrays the body touches while the host "
            "wrapper passes every argument, so every later argument would land in "
            "the wrong register. Read the array somewhere, or drop the parameter "
            "and take the size it determines from an array that is used "
            "(docs/loopy-notes.md, note 1)"
        )
    provided = {arg.name for arg in builder.extra_args} | set(builder.ragged.values())
    provided |= set(builder.bases) | set(dict(term.stored_counts))
    known_inames = {iname for stmt in term.stmts for iname in stmt.inames}
    for stmt in term.stmts:
        for reduction in reductions_of(stmt.expr):
            known_inames.update(reduction.inames)
    # A reduction binder that had to be renamed is an iname of the generated
    # kernel and not a size the caller passes; see _Builder.plan_reductions.
    known_inames |= builder.extra_inames
    temporaries = dict(term.temporaries)
    tables = dict(term.tables)
    sizes = [
        name
        for name in used
        if name not in count_ids
        and name not in known_inames
        and name not in provided
        and name not in dict(term.params)
        and name not in temporaries
        and name not in tables
        and name not in builder.shared_sums
        and name not in builder.shared_scalars
        and name not in builder.argext_temps
    ]
    scalars = {name for name, typ in term.params if not isinstance(typ, ArrType)}

    args: list[Any] = []
    array_args: list[str] = []
    value_args: list[str] = []
    outputs: list[str] = []
    declared: set[str] = set()

    def declare_value(name: str, dtype: np.dtype, kind: Any = lp.ValueArg) -> None:
        if name in declared:
            return
        args.append(kind(name, dtype))
        value_args.append(name)
        declared.add(name)

    # Sizes first: an array's shape may only mention names that are arguments.
    for name in sorted(sizes):
        declare_value(name, np.dtype(np.int32))
    # Then where a piece of a union starts, where that is not a term of them.
    for name in sorted(builder.bases):
        declare_value(name, np.dtype(np.int32))

    def shape_of(typ: ArrType, ragged: bool, name: str) -> tuple[Any, ...] | None:
        if ragged:
            return None
        if typ.layout is not None:
            from loopty.ir.layout import components

            shape = tuple(_plain(extent) for extent in components(typ.layout.buffer))
        elif typ.domain is not None:
            # Only a single domain in a box has a shape, and only when no
            if builder.storage[name] != "box" or not box_is_shape(typ.domain):
                return None
            shape = tuple(_plain(extent) for extent in typ.domain.box())
        else:
            shape = tuple(_plain(size) for size in typ.axes)
        # Retain every extent the source bounds reader can express, including
        dimensions = []
        for size in shape:
            try:
                expr_text(size)
            except NonAffine:
                bound = term.reflections.symbol(size)
                if bound not in declared or bound not in dict(term.reflected):
                    return None
                dimensions.append(prim.Variable(bound))
            else:
                dimensions.append(size)
        shape = tuple(dimensions)
        free: set[str] = set()
        for size in shape:
            free |= {name for name in _names_in(size)}
        return shape if free <= declared | scalars else None

    def strides_of(typ: ArrType, ragged: bool) -> str | None:
        """Row-major strides for an array whose shape cannot be declared."""
        if typ.layout is not None:
            from loopty.ir.layout import components

            axes = components(typ.layout.buffer)
        else:
            axes = typ.axes
        if ragged or len(axes) < 2:
            return None
        trailing = [_plain(size) for size in axes[1:]]
        strides: list[Any] = [1]
        for size in reversed(trailing):
            strides.insert(0, size * strides[0] if strides[0] != 1 else size)
        return ",".join(
            f"stride:{stride}"
            if _names_in(stride) <= declared | scalars
            else "stride:auto"
            for stride in strides
        )

    for name, typ in term.params:
        if not isinstance(typ, ArrType):
            declare_value(name, numpy_dtype(typ), ScalarArg)
            continue
        if name in aside and name not in used:
            continue
        is_output = name in builder.written
        ragged = builder.ragged_axis(name) is not None
        if ragged:
            builder.offsets_for(name)  # make sure the offsets argument exists
        shape = shape_of(typ, ragged, name)
        strides = strides_of(typ, ragged) if shape is None else None
        args.append(
            lp.GlobalArg(
                name,
                array_dtype(term, name, typ.dtype),
                shape=shape,
                dim_tags=strides,
                is_input=True,
                is_output=is_output,
            )
        )
        array_args.append(name)
        declared.add(name)
        if is_output:
            outputs.append(name)

    for name, owner in term.stored_counts:
        if name not in used:
            continue
        typ = builder.arr_types[owner]
        args.append(lp.GlobalArg(
            name, np.int64, shape=(_plain(typ.axes[0]),), is_input=True, is_output=False
        ))
        array_args.append(name)
        declared.add(name)
    for extra in builder.extra_args:
        if extra.name in declared:
            continue
        args.append(extra)
        array_args.append(extra.name)
        declared.add(extra.name)

    flags = dict(term.checks)
    for name, typ in term.temporaries:
        if name in flags:
            # A checked point's flag is the program's own, and an argument all
            args.append(
                lp.GlobalArg(
                    name,
                    numpy_dtype(typ.dtype),
                    shape=(1,),
                    is_input=True,
                    is_output=True,
                )
            )
            array_args.append(name)
            outputs.append(name)
            declared.add(name)
            continue
        length = None
        if typ.layout is None and typ.domain is not None and (
            builder.storage[name] == "packed" or not box_is_shape(typ.domain)
        ):
            length = builder.fresh_argument(f"size_{name}")
            builder.temporary_sizes[name] = length
            declare_value(length, np.dtype(np.int64))
        args.append(_temporary(
            term, name, typ, builder.target, declared | scalars, length
        ))
        declared.add(name)
    for name, values in term.tables:
        args.append(_table(name, values, builder.target))
        declared.add(name)
    for name in sorted(builder.shared_sums | builder.shared_scalars):
        args.append(
            lp.TemporaryVariable(
                name, None, shape=(), address_space=lp.AddressSpace.PRIVATE
            )
        )
        declared.add(name)
    for name, temp_dtype in sorted(builder.argext_temps.items()):
        args.append(
            lp.TemporaryVariable(
                name, temp_dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
            )
        )
        declared.add(name)

    return args, tuple(array_args), tuple(value_args), tuple(outputs)



class _TableKernel(CallableKernel):
    """Keep table decoders reached only from Loopy instruction predicates."""

    def _predicate_decoders(self, callables: Mapping) -> set:
        collect = CallablesIDCollector()
        return {
            name for insn in self.subkernel.instructions for pred in insn.predicates
            for name in collect(pred) if isinstance(callables.get(name), _TableValue)
        }

    def get_called_callables(self, callables_table: Mapping, recursive=True):
        return super().get_called_callables(callables_table, recursive) | (
            self._predicate_decoders(callables_table)
        )

    def with_types(self, arg_id_to_dtype: Mapping, clbl_inf_ctx: Any):
        kernel, ctx = super().with_types(arg_id_to_dtype, clbl_inf_ctx)
        for name in kernel._predicate_decoders(ctx.callables):
            ctx, _ = ctx.with_callable(name, ctx.callables[name])
        return kernel, ctx


class _TableValue(ScalarCallable):
    """Reinterpret immutable integer words as the table's NumPy scalar."""

    def with_types(self, arg_id_to_dtype: Mapping, clbl_inf_ctx: Any) -> tuple:
        dtype = np.dtype(self.name.removeprefix("loopty_table_"))
        parts = 2 if dtype.kind == "c" else 1
        word = NumpyType(np.dtype(f"u{dtype.itemsize // parts}"))
        args = {0: word, -1: NumpyType(dtype)}
        if parts == 2:
            args[1] = word
        return self.copy(
            arg_id_to_dtype=constantdict(args), name_in_target=self.name
        ), clbl_inf_ctx

    def generate_preambles(self, target: Any) -> Iterator[tuple[str, str]]:
        dtype = self.arg_id_to_dtype[-1].dtype
        word = self.arg_id_to_dtype[0].dtype
        floating = "float" if word.itemsize == 4 else "double"
        if isinstance(target, lp.OpenCLTarget):
            unsigned = "uint" if word.itemsize == 4 else "ulong"
            result = floating
            returned = f"as_{floating}(r)"
            args = f"{unsigned} r"
            if dtype.kind == "c":
                result = f"c{floating}_t"
                args += f", {unsigned} i"
                returned = f"c{floating}_new(as_{floating}(r), as_{floating}(i))"
            code = f"inline {result} {self.name}({args}) {{ return {returned}; }}"
        else:
            result = floating + (" complex" if dtype.kind == "c" else "")
            unsigned = f"uint{8 * word.itemsize}_t"
            args = f"{unsigned} r"
            words = "r"
            if dtype.kind == "c":
                args += f", {unsigned} i"
                words = "r, i"
            code = (
                "#include <stdint.h>\n#include <string.h>\n"
                + ("#include <complex.h>\n" if dtype.kind == "c" else "")
                + f"static inline {result} {self.name}({args}) {{\n"
                f"  const {unsigned} words[] = {{{words}}};\n"
                f"  {result} value;\n  memcpy(&value, words, sizeof(value));\n"
                "  return value;\n}"
            )
        yield f"40_{self.name}", code


def _table(name: str, values: Any, target: str | None) -> Any:
    """The loopy temporary for a constant table (:class:`loopty.ir.table.Table`)."""
    initializer = values.values if values.words is None else values.words
    private = target == "opencl" and initializer.dtype.kind == "c"
    return lp.TemporaryVariable(
        name,
        initializer.dtype,
        shape=initializer.shape,
        initializer=initializer,
        read_only=True,
        address_space=(
            lp.AddressSpace.PRIVATE if private else lp.AddressSpace.GLOBAL
        ),
    )


def _temporary(
    term: Term, name: str, typ: ArrType, target: str | None, declared: set[str],
    flat_length: str | None = None,
) -> Any:
    """The loopy temporary for one of a program's own arrays."""
    if any(typ.ragged):
        raise LoweringError(
            f"{name} is an array {term.name} makes for itself, and it is ragged; "
            "a temporary has no offsets for its rows to be found by, so make "
            "it a parameter of the program instead"
        )
    if typ.layout is not None:
        from loopty.ir.layout import components

        axes = components(typ.layout.buffer)
    elif flat_length is not None:
        axes = (prim.Variable(flat_length),)
    else:
        axes = typ.axes if typ.domain is None else typ.domain.box()
    shape = tuple(_plain(size) for size in axes)
    missing = sorted(
        {found for size in shape for found in _names_in(size)} - declared
    )
    if missing:
        raise LoweringError(
            f"the temporary {name} of {term.name} is sized by "
            f"{', '.join(missing)}, which nothing else in the kernel names, so "
            "loopy would have no value for it"
        )
    scoped = term.scoped_temp(name)
    if scoped is not None:
        if target in _GPU_TARGETS or is_cuda_target(target):
            space = (
                lp.AddressSpace.LOCAL
                if scoped.memory == "local"
                else lp.AddressSpace.PRIVATE
            )
            # GPU C dialects forbid zero-sized private/local arrays.
            shape = tuple(
                max(1, int(size)) if isinstance(size, int) else size
                for size in shape
            )
        else:
            space = lp.AddressSpace.PRIVATE
    else:
        space = (
            lp.AddressSpace.GLOBAL
            if (target in _GPU_TARGETS or is_cuda_target(target))
            else lp.AddressSpace.PRIVATE
        )
    return lp.TemporaryVariable(
        name, array_dtype(term, name, typ.dtype), shape=shape, address_space=space
    )

