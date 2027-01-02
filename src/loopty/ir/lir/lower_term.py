# SPDX-License-Identifier: MIT
"""Arena expression bridge and direct Term -> LIR lowering (zero loopy imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.ir.lir.affine import _build_affine_expr, _conjoin
from loopty.ir.lir.nodes import (
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
)
from loopty.ir.lir.types import (
    BOOL,
    F32,
    F64,
    I32,
    I64,
    U64,
    AddressSpace,
    LIRType,
)

if TYPE_CHECKING:
    from loopty.ir.arena import NodeId, TermArena
    from loopty.ir.term import Term

# ---------------------------------------------------------------------------
# Arena -> LIR Expression Bridge
# ---------------------------------------------------------------------------

def _promote_numeric(lhs: LIRExpr, rhs: LIRExpr) -> tuple[LIRExpr, LIRExpr, LIRType]:
    """Promote two numeric LIR expressions to their exact NumPy common type."""
    import numpy as np

    lt, rt = lhs.dtype, rhs.dtype
    if lt.scalar == rt.scalar:
        return lhs, rhs, lt
    scalar_to_np = {
        "bool": np.dtype(np.bool_),
        "i8": np.dtype(np.int8),
        "i16": np.dtype(np.int16),
        "i32": np.dtype(np.int32),
        "i64": np.dtype(np.int64),
        "u8": np.dtype(np.uint8),
        "u16": np.dtype(np.uint16),
        "u32": np.dtype(np.uint32),
        "u64": np.dtype(np.uint64),
        "f32": np.dtype(np.float32),
        "f64": np.dtype(np.float64),
        "complex64": np.dtype(np.complex64),
        "complex128": np.dtype(np.complex128),
    }
    na = scalar_to_np.get(lt.scalar)
    nb = scalar_to_np.get(rt.scalar)
    if na is not None and nb is not None:
        target = LIRType.from_dtype(np.result_type(na, nb))
        if lt.scalar != target.scalar:
            lhs = LIRCast(lhs, target)
        if rt.scalar != target.scalar:
            rhs = LIRCast(rhs, target)
        return lhs, rhs, target
    return lhs, rhs, lt


def arena_expr_to_lir(
    arena: TermArena,
    node_id: NodeId,
    *,
    var_types: Mapping[str, LIRType] | None = None,
    buffer_types: Mapping[str, tuple[LIRType, AddressSpace]] | None = None,
) -> LIRExpr:
    """Lower a pure :class:`~loopty.ir.arena.TermArena` DAG to :class:`LIRExpr`."""
    from loopty.ir.arena import OpTag

    vtypes = dict(var_types) if var_types else {}
    btypes = dict(buffer_types) if buffer_types else {}
    memo: dict[int, LIRExpr] = {}

    for nid in arena.topological_order(node_id):
        op = arena.op_tags[nid]
        kids = [memo[c] for c in arena.children[nid]]
        lit = arena.literals[nid]

        if op is OpTag.CONST:
            if isinstance(lit, bool):
                memo[nid] = LIRConst(lit, BOOL)
            elif isinstance(lit, int):
                memo[nid] = LIRConst(lit, I64)
            else:
                memo[nid] = LIRConst(float(lit), F64)
        elif op is OpTag.VAR:
            memo[nid] = LIRVar(lit, vtypes.get(lit, I64))
        elif op is OpTag.NEG:
            memo[nid] = LIRUnary("-", kids[0], kids[0].dtype)
        elif op is OpTag.NOT:
            memo[nid] = LIRUnary("!", kids[0], BOOL)
        elif op in (OpTag.ADD, OpTag.MUL, OpTag.MIN, OpTag.MAX):
            sym = {
                OpTag.ADD: "+",
                OpTag.MUL: "*",
                OpTag.MIN: "min",
                OpTag.MAX: "max",
            }[op]
            acc = kids[0]
            for nxt in kids[1:]:
                a, b, ty = _promote_numeric(acc, nxt)
                acc = LIRBinary(sym, a, b, ty)
            memo[nid] = acc
        elif op in (OpTag.AND, OpTag.OR):
            sym = "&&" if op is OpTag.AND else "||"
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary(sym, acc, nxt, BOOL)
            memo[nid] = acc
        elif op in (OpTag.SUB, OpTag.DIV, OpTag.FLOORDIV, OpTag.MOD, OpTag.POW):
            sym = {
                OpTag.SUB: "-",
                OpTag.DIV: "/",
                OpTag.FLOORDIV: "//",
                OpTag.MOD: "%",
                OpTag.POW: "pow",
            }[op]
            a, b, ty = _promote_numeric(kids[0], kids[1])
            if op is OpTag.DIV and ty.is_int:
                a = LIRCast(a, F64)
                b = LIRCast(b, F64)
                ty = F64
            memo[nid] = LIRBinary(sym, a, b, ty)
        elif op is OpTag.CMP:
            a, b, _ = _promote_numeric(kids[0], kids[1])
            memo[nid] = LIRBinary(lit, a, b, BOOL)
        elif op is OpTag.SELECT:
            t_val, e_val, ty = _promote_numeric(kids[1], kids[2])
            memo[nid] = LIRSelect(kids[0], t_val, e_val, ty)
        elif op is OpTag.LOAD:
            bty, space = btypes.get(lit, (F64, AddressSpace.GLOBAL))
            idx_exprs = tuple(k if k.dtype.is_int else LIRCast(k, I64) for k in kids)
            memo[nid] = LIRLoad(lit, idx_exprs, bty, space)
        elif op is OpTag.CALL:
            ret_ty = kids[0].dtype if kids else F64
            if lit in (
                "sqrt",
                "exp",
                "exp2",
                "log",
                "log2",
                "log10",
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
                "erf",
                "erfc",
                "floor",
                "ceil",
            ):
                ret_ty = F32 if ret_ty == F32 else F64
                kids = [
                    k if k.dtype.scalar == ret_ty.scalar else LIRCast(k, ret_ty)
                    for k in kids
                ]
            memo[nid] = LIRCall(lit, tuple(kids), ret_ty)
        else:
            raise NotImplementedError(
                f"arena_expr_to_lir does not lower {op.name} directly"
            )

    return memo[node_id]


# ---------------------------------------------------------------------------
# Direct Term -> LIR Lowering (ZERO loopy imports!)
# ---------------------------------------------------------------------------

def _aff_to_components(
    aff: Any,
    p_names: Sequence[str],
    s_names: Sequence[str],
    *,
    skip_set_dim: int | None = None,
) -> tuple[int, list[tuple[int, str]]]:
    """Extract constant and ``(coeff, name)`` terms from an ``isl.Aff``."""
    import islpy as isl

    cst = int(aff.get_constant_val().to_python())
    terms: list[tuple[int, str]] = []
    for p_idx, pname in enumerate(p_names):
        c = int(aff.get_coefficient_val(isl.dim_type.param, p_idx).to_python())
        if c != 0:
            terms.append((c, pname))
    for d_idx, sname in enumerate(s_names):
        if d_idx == skip_set_dim:
            continue
        c = int(aff.get_coefficient_val(isl.dim_type.in_, d_idx).to_python())
        if c != 0:
            terms.append((c, sname))
    return cst, terms


def _aff_constraint_to_cond(
    aff: Any,
    is_eq: bool,
    p_names: Sequence[str],
    s_names: Sequence[str],
) -> LIRExpr | None:
    """Convert an ``isl.Aff`` constraint (``== 0`` or ``>= 0``) to a bool LIRExpr."""
    cst, terms = _aff_to_components(aff, p_names, s_names)
    if not terms:
        # Constant constraint.
        ok = (cst == 0) if is_eq else (cst >= 0)
        return None if ok else LIRConst(False, BOOL)
    # Put positive terms on LHS and negated negative terms on RHS for readability.
    lhs_terms = [(c, n) for c, n in terms if c > 0]
    rhs_terms = [(-c, n) for c, n in terms if c < 0]
    lhs_cst = cst if cst > 0 else 0
    rhs_cst = -cst if cst < 0 else 0
    lhs = _build_affine_expr(lhs_cst, lhs_terms)
    rhs = _build_affine_expr(rhs_cst, rhs_terms)
    op = "==" if is_eq else ">="
    return LIRBinary(op, lhs, rhs, BOOL)


def _wrap_in_isl_loops(
    domain: Any,
    inames: Sequence[str],
    inner_stmts: Sequence[LIRStmt],
    *,
    already_bound: Sequence[str] = (),
) -> tuple[LIRStmt, ...]:
    """Wrap ``inner_stmts`` in structured ``LIRFor``/``LIRIf`` from an ``isl.Set``."""
    import islpy as isl

    if type(domain).__module__.split(".")[0] == "namedisl":
        domain = domain.as_isl()

    if domain.is_empty():
        return ()

    disjoint = domain.make_disjoint().coalesce()
    basic_sets = disjoint.get_basic_sets()
    if not basic_sets:
        return ()

    results: list[LIRStmt] = []
    bound_set = set(already_bound)

    for bs in basic_sets:
        n_param = bs.dim(isl.dim_type.param)
        n_set = bs.dim(isl.dim_type.set)
        p_names = [bs.get_dim_name(isl.dim_type.param, p) for p in range(n_param)]
        s_names = [bs.get_dim_name(isl.dim_type.set, d) for d in range(n_set)]

        # Determine which set dimensions need new loops (in order of appearance).
        loop_dims: list[int] = []
        for idx, name in enumerate(s_names):
            if name in inames and name not in bound_set:
                loop_dims.append(idx)

        # Build from innermost to outermost.
        cur_body: tuple[LIRStmt, ...] = tuple(inner_stmts)

        for dim_idx in reversed(loop_dims):
            iname = s_names[dim_idx]
            tail = n_set - 1 - dim_idx
            level_bs = (
                bs.project_out(isl.dim_type.set, dim_idx + 1, tail) if tail > 0 else bs
            )
            level_s_names = s_names[: dim_idx + 1]

            lbs: list[LIRExpr] = []
            ubs_excl: list[LIRExpr] = []
            extra_guards: list[LIRExpr] = []

            for c in level_bs.get_constraints():
                aff = c.get_aff()
                if aff.dim(isl.dim_type.div) > 0:
                    raise NotImplementedError(
                        f"Div/strided ISL constraints are not yet lowered: {c}"
                    )
                ck = int(aff.get_coefficient_val(isl.dim_type.in_, dim_idx).to_python())
                if ck == 0:
                    continue

                cst, rest_terms = _aff_to_components(
                    aff, p_names, level_s_names, skip_set_dim=dim_idx
                )
                if c.is_equality():
                    # ck * i + rest == 0  =>  i = (-rest) / ck
                    if ck > 0:
                        num_cst = -cst
                        num_terms = [(-coeff, nm) for coeff, nm in rest_terms]
                        denom = ck
                    else:
                        num_cst = cst
                        num_terms = rest_terms
                        denom = -ck
                    if denom == 1:
                        lb = _build_affine_expr(num_cst, num_terms)
                        ub = _build_affine_expr(num_cst + 1, num_terms)
                        lbs.append(lb)
                        ubs_excl.append(ub)
                    else:
                        num_expr = _build_affine_expr(num_cst, num_terms)
                        lb = LIRBinary("//", num_expr, LIRConst(denom, I64), I64)
                        ub = LIRBinary("+", lb, LIRConst(1, I64), I64)
                        lbs.append(lb)
                        ubs_excl.append(ub)
                        extra_guards.append(
                            LIRBinary(
                                "==",
                                LIRBinary("%", num_expr, LIRConst(denom, I64), I64),
                                LIRConst(0, I64),
                                BOOL,
                            )
                        )
                else:
                    # ck * i + rest >= 0
                    if ck > 0:
                        # i >= ceil((-rest) / ck) = (-rest + ck - 1) // ck
                        neg_cst = -cst
                        neg_terms = [(-coeff, nm) for coeff, nm in rest_terms]
                        if ck == 1:
                            lbs.append(_build_affine_expr(neg_cst, neg_terms))
                        else:
                            num_expr = _build_affine_expr(neg_cst + ck - 1, neg_terms)
                            lbs.append(
                                LIRBinary("//", num_expr, LIRConst(ck, I64), I64)
                            )
                    else:
                        # (-ck) * i <= rest => stop = floor(rest / d) + 1
                        d = -ck
                        if d == 1:
                            ubs_excl.append(_build_affine_expr(cst + 1, rest_terms))
                        else:
                            num_expr = _build_affine_expr(cst, rest_terms)
                            ubs_excl.append(
                                LIRBinary(
                                    "+",
                                    LIRBinary("//", num_expr, LIRConst(d, I64), I64),
                                    LIRConst(1, I64),
                                    I64,
                                )
                            )

            if not lbs or not ubs_excl:
                raise ValueError(
                    f"Unbounded loop dimension {iname!r} in ISL domain: {bs}"
                )

            start_expr = lbs[0]
            for lb in lbs[1:]:
                start_expr = LIRBinary("max", start_expr, lb, I64)

            stop_expr = ubs_excl[0]
            for ub in ubs_excl[1:]:
                stop_expr = LIRBinary("min", stop_expr, ub, I64)

            loop_body = cur_body
            guard = _conjoin(extra_guards)
            if guard is not None:
                loop_body = (LIRIf(guard, loop_body, uniform=False),)

            cur_body = (
                LIRFor(
                    var=iname,
                    start=start_expr,
                    stop=stop_expr,
                    step=LIRConst(1, I64),
                    body=loop_body,
                ),
            )

        # Extract outer/parameter constraints that aren't tied to any new loop dim.
        if not already_bound:
            param_bs = bs.project_out(isl.dim_type.set, 0, n_set) if n_set > 0 else bs
            param_conds: list[LIRExpr] = []
            for c in param_bs.get_constraints():
                aff = c.get_aff()
                if aff.dim(isl.dim_type.div) > 0:
                    continue
                cond = _aff_constraint_to_cond(aff, c.is_equality(), p_names, ())
                if cond is not None:
                    param_conds.append(cond)
            param_guard = _conjoin(param_conds)
            if param_guard is not None:
                cur_body = (LIRIf(param_guard, cur_body, uniform=True),)
        else:
            # For reductions nested inside outer loops, check constraints on outer dims.
            first_new = min(loop_dims) if loop_dims else n_set
            outer_bs = (
                bs.project_out(isl.dim_type.set, first_new, n_set - first_new)
                if first_new < n_set
                else bs
            )
            outer_s_names = s_names[:first_new]
            outer_conds: list[LIRExpr] = []
            for c in outer_bs.get_constraints():
                aff = c.get_aff()
                if aff.dim(isl.dim_type.div) > 0:
                    continue
                cond = _aff_constraint_to_cond(
                    aff, c.is_equality(), p_names, outer_s_names
                )
                if cond is not None:
                    outer_conds.append(cond)
            outer_guard = _conjoin(outer_conds)
            if outer_guard is not None:
                cur_body = (LIRIf(outer_guard, cur_body, uniform=False),)

        results.extend(cur_body)

    return tuple(results)


def _reduction_identity(op: str, dtype: LIRType) -> LIRConst:
    """Identity element for a monoid reduction."""
    if op == "sum":
        if dtype.is_complex:
            return LIRConst(0.0j, dtype)
        return LIRConst(0.0 if dtype.is_float else 0, dtype)
    if op == "prod":
        if dtype.is_complex:
            return LIRConst(1.0 + 0.0j, dtype)
        return LIRConst(1.0 if dtype.is_float else 1, dtype)
    if op == "max":
        if dtype.is_float:
            return LIRConst(float("-inf"), dtype)
        if dtype.is_int:
            bits = dtype.byte_width * 8
            return LIRConst(-(1 << (bits - 1)) if dtype.is_signed else 0, dtype)
        return LIRConst(0, dtype)
    if op == "min":
        if dtype.is_float:
            return LIRConst(float("inf"), dtype)
        if dtype.is_int:
            bits = dtype.byte_width * 8
            val = (1 << (bits - 1)) - 1 if dtype.is_signed else (1 << bits) - 1
            return LIRConst(val, dtype)
        return LIRConst((1 << 64) - 1 if dtype == U64 else (1 << 32) - 1, dtype)
    if op == "any":
        return LIRConst(False, BOOL)
    if op == "all":
        return LIRConst(True, BOOL)
    raise ValueError(f"Unsupported reduction op: {op!r}")


_REDUCTION_COMBINE_OP: dict[str, str] = {
    "sum": "+",
    "prod": "*",
    "max": "max",
    "min": "min",
    "any": "||",
    "all": "&&",
}


class _TermLowerer:
    """Stateful lowerer translating a :class:`Term` into an :class:`LIRKernel`."""

    def __init__(self, term: Term) -> None:
        self.term = term
        self._fresh_counter = 0
        self.var_types: dict[str, LIRType] = {}
        self.buffer_info: dict[str, tuple[LIRType, AddressSpace]] = {}
        self.written_arrays: set[str] = {s.assignee.array for s in term.stmts}

    def _fresh(self, prefix: str) -> str:
        name = f"__{prefix}_{self._fresh_counter}"
        self._fresh_counter += 1
        return name

    def _build_params_and_allocs(self) -> tuple[list[LIRParam], list[LIRStmt]]:
        from loopty.ir.term import ArrType

        params: list[LIRParam] = []
        param_names: set[str] = set()

        # First record scalar params and sizes so shapes can reference them.
        for name, typ in self.term.params:
            param_names.add(name)
            if not isinstance(typ, ArrType):
                self.var_types[name] = LIRType.from_dtype(typ)
        for sz in self.term.sizes:
            if sz not in self.var_types:
                self.var_types[sz] = I64

        # Build LIRParam list in signature order, then implicit size params.
        for name, typ in self.term.params:
            if isinstance(typ, ArrType):
                if any(typ.ragged) or typ.domain is not None:
                    raise NotImplementedError(
                        f"Ragged/domain array {name!r} is not yet lowered to LIR"
                    )
                elem_ty = LIRType.from_dtype(typ.dtype)
                shape = tuple(
                    self._lower_pure_expr(ax, target_type=I64) for ax in typ.axes
                )
                readonly = name not in self.written_arrays
                self.buffer_info[name] = (elem_ty, AddressSpace.GLOBAL)
                params.append(
                    LIRParam(
                        name=name,
                        dtype=elem_ty,
                        shape=shape,
                        address_space=AddressSpace.GLOBAL,
                        readonly=readonly,
                    )
                )
            else:
                sty = self.var_types[name]
                params.append(
                    LIRParam(
                        name=name,
                        dtype=sty,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                    )
                )

        for sz in self.term.sizes:
            if sz not in param_names:
                params.append(
                    LIRParam(
                        name=sz,
                        dtype=I64,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                    )
                )

        allocs: list[LIRStmt] = []

        # Lower kernel temporaries to LIRAlloc statements.
        scoped_mem = {st.name: st.memory for st in self.term.scoped_temporaries}
        for temp_name, arr_type in self.term.temporaries:
            if any(arr_type.ragged) or arr_type.domain is not None:
                raise NotImplementedError(
                    f"Ragged/domain temporary {temp_name!r} is not yet lowered to LIR"
                )
            elem_ty = LIRType.from_dtype(arr_type.dtype)
            shape = tuple(
                self._lower_pure_expr(ax, target_type=I64) for ax in arr_type.axes
            )
            space = (
                AddressSpace.SHARED
                if scoped_mem.get(temp_name) == "local"
                else AddressSpace.PRIVATE
            )
            self.buffer_info[temp_name] = (elem_ty, space)
            allocs.append(
                LIRAlloc(
                    name=temp_name,
                    dtype=elem_ty,
                    shape=shape,
                    address_space=space,
                )
            )
        return params, allocs

    def lower(self) -> LIRKernel:
        params, body = self._build_params_and_allocs()

        # Sort statements by schedule order when present.
        stmts = list(self.term.stmts)
        if all(s.order for s in stmts):
            stmts.sort(key=lambda s: s.order)

        for stmt in stmts:
            body.extend(self._lower_stmt(stmt))

        return LIRKernel(
            name=self.term.name,
            params=tuple(params),
            body=tuple(body),
            return_type=None,
        )

    def _lower_stmt_body(
        self, stmt: Any, active_inames: Sequence[str] | None = None
    ) -> tuple[LIRStmt, ...]:
        inames = tuple(stmt.inames) if active_inames is None else tuple(active_inames)
        prelude: list[LIRStmt] = []
        rhs = self._lower_expr(stmt.expr, inames, prelude)

        target_arr = stmt.assignee.array
        target_ty, target_space = self.buffer_info[target_arr]
        indices = tuple(
            self._lower_expr(idx, inames, prelude, target_type=I64)
            for idx in stmt.assignee.indices
        )
        if rhs.dtype.scalar != target_ty.scalar:
            rhs = LIRCast(rhs, target_ty)

        store = LIRStore(
            buffer=target_arr,
            indices=indices,
            value=rhs,
            address_space=target_space,
        )
        leaf_stmts: tuple[LIRStmt, ...] = (*prelude, store)

        if stmt.guard is not None:
            guard_prelude: list[LIRStmt] = []
            guard_expr = self._lower_expr(stmt.guard, inames, guard_prelude)
            leaf_stmts = (
                *guard_prelude,
                LIRIf(guard_expr, leaf_stmts, uniform=False),
            )
        return leaf_stmts

    def _lower_stmt(self, stmt: Any) -> tuple[LIRStmt, ...]:
        saved_vars = dict(self.var_types)
        for iname in stmt.inames:
            self.var_types[iname] = I64

        try:
            leaf_stmts = self._lower_stmt_body(stmt)

            if stmt.inames:
                return _wrap_in_isl_loops(stmt.domain, stmt.inames, leaf_stmts)

            # Scalar (0-D) statement: still honor any parameter guard on domain.
            return _wrap_in_isl_loops(stmt.domain, (), leaf_stmts)
        finally:
            self.var_types = saved_vars

    def _lower_pure_expr(
        self, expr: Any, *, target_type: LIRType | None = None
    ) -> LIRExpr:
        prelude: list[LIRStmt] = []
        out = self._lower_expr(expr, (), prelude, target_type=target_type)
        if prelude:
            raise ValueError(
                f"Expected pure expression without reductions, got {expr!r}"
            )
        return out

    def _lower_expr(
        self,
        expr: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
        *,
        target_type: LIRType | None = None,
    ) -> LIRExpr:
        import lanky.terms as lt

        from loopty.ir.expr import (
            ADD_TYPES,
            CALL_TYPES,
            COMPARISON_TYPES,
            FLOORDIV_TYPES,
            IF_TYPES,
            LOGICAL_AND_TYPES,
            LOGICAL_NOT_TYPES,
            LOGICAL_OR_TYPES,
            POWER_TYPES,
            PRODUCT_TYPES,
            QUOTIENT_TYPES,
            REMAINDER_TYPES,
            SUBSCRIPT_TYPES,
            VAR_TYPES,
        )
        from loopty.ir.term import Reduction, subtracted

        # Constants (Python or NumPy scalars).
        if isinstance(expr, bool):
            res: LIRExpr = LIRConst(expr, BOOL)
        elif isinstance(expr, int):
            res = LIRConst(expr, I64)
        elif isinstance(expr, float):
            res = LIRConst(expr, F64)
        elif hasattr(expr, "item") and hasattr(expr, "dtype"):
            item = expr.item()
            ty = LIRType.from_dtype(expr.dtype)
            res = LIRConst(item, ty)
        elif isinstance(expr, Reduction):
            res = self._lower_reduction(expr, outer_inames, prelude)
        elif isinstance(expr, VAR_TYPES):
            res = LIRVar(expr.name, self.var_types.get(expr.name, I64))
        elif isinstance(expr, ADD_TYPES):
            # Covers both lanky.terms.Add and loopty.ir.term.Difference.
            # Lower subtracted children (`-1 * sub`) as binary subtraction AFTER
            # numeric promotion so unsigned/signed subtrahends never wrap or UB
            # via pre-promotion unary negation (e.g. `int64 - uint64` or
            # `uint64 - INT64_MIN`).
            acc = self._lower_expr(expr.children[0], outer_inames, prelude)
            for idx, child in enumerate(expr.children[1:], start=1):
                if (
                    subtracted(expr, idx)
                    and isinstance(child, PRODUCT_TYPES)
                    and len(child.children) == 2
                    and type(child.children[0]) is int
                    and child.children[0] == -1
                ):
                    sub_rhs = self._lower_expr(child.children[1], outer_inames, prelude)
                    a, b, ty = _promote_numeric(acc, sub_rhs)
                    acc = LIRBinary("-", a, b, ty)
                else:
                    nxt = self._lower_expr(child, outer_inames, prelude)
                    a, b, ty = _promote_numeric(acc, nxt)
                    acc = LIRBinary("+", a, b, ty)
            res = acc
        elif isinstance(expr, PRODUCT_TYPES):
            kids = expr.children
            if len(kids) == 2 and type(kids[0]) is int and kids[0] == -1:
                inner = self._lower_expr(kids[1], outer_inames, prelude)
                res = LIRUnary("-", inner, inner.dtype)
            else:
                l_kids = [self._lower_expr(c, outer_inames, prelude) for c in kids]
                acc = l_kids[0]
                for nxt in l_kids[1:]:
                    a, b, ty = _promote_numeric(acc, nxt)
                    acc = LIRBinary("*", a, b, ty)
                res = acc
        elif isinstance(expr, QUOTIENT_TYPES):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            if ty.is_int:
                a = LIRCast(a, F64)
                b = LIRCast(b, F64)
                ty = F64
            res = LIRBinary("/", a, b, ty)
        elif isinstance(expr, FLOORDIV_TYPES):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            res = LIRBinary("//", a, b, ty)
        elif isinstance(expr, REMAINDER_TYPES):
            num = self._lower_expr(expr.numerator, outer_inames, prelude)
            den = self._lower_expr(expr.denominator, outer_inames, prelude)
            a, b, ty = _promote_numeric(num, den)
            res = LIRBinary("%", a, b, ty)
        elif isinstance(expr, POWER_TYPES):
            base = self._lower_expr(expr.base, outer_inames, prelude)
            exp = self._lower_expr(expr.exponent, outer_inames, prelude)
            a, b, ty = _promote_numeric(base, exp)
            res = LIRBinary("pow", a, b, ty)
        elif isinstance(expr, COMPARISON_TYPES):
            lhs = self._lower_expr(expr.left, outer_inames, prelude)
            rhs = self._lower_expr(expr.right, outer_inames, prelude)
            a, b, _ = _promote_numeric(lhs, rhs)
            res = LIRBinary(expr.operator, a, b, BOOL)
        elif isinstance(expr, LOGICAL_AND_TYPES):
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary("&&", acc, nxt, BOOL)
            res = acc
        elif isinstance(expr, LOGICAL_OR_TYPES):
            kids = [self._lower_expr(c, outer_inames, prelude) for c in expr.children]
            acc = kids[0]
            for nxt in kids[1:]:
                acc = LIRBinary("||", acc, nxt, BOOL)
            res = acc
        elif isinstance(expr, LOGICAL_NOT_TYPES):
            child = self._lower_expr(expr.child, outer_inames, prelude)
            res = LIRUnary("!", child, BOOL)
        elif isinstance(expr, IF_TYPES):
            cond = self._lower_expr(expr.condition, outer_inames, prelude)
            tv = self._lower_expr(expr.then, outer_inames, prelude)
            ev = self._lower_expr(expr.else_, outer_inames, prelude)
            t_val, e_val, ty = _promote_numeric(tv, ev)
            res = LIRSelect(cond, t_val, e_val, ty)
        elif isinstance(expr, SUBSCRIPT_TYPES):
            agg = expr.aggregate
            if not isinstance(agg, VAR_TYPES):
                raise TypeError(
                    f"Expected Variable in Subscript, got {type(agg).__name__}"
                )
            arr_name = agg.name
            elem_ty, space = self.buffer_info[arr_name]
            raw_idx = expr.index
            idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
            indices = tuple(
                self._lower_expr(i, outer_inames, prelude, target_type=I64)
                for i in idx_tuple
            )
            res = LIRLoad(arr_name, indices, elem_ty, space)
        elif isinstance(expr, lt.Abs):
            inner = self._lower_expr(expr.operand, outer_inames, prelude)
            res = LIRCall("abs", (inner,), inner.dtype)
        elif isinstance(expr, lt.Elementary):
            inner = self._lower_expr(expr.argument, outer_inames, prelude)
            ret_ty = F32 if inner.dtype == F32 else F64
            if inner.dtype.scalar != ret_ty.scalar:
                inner = LIRCast(inner, ret_ty)
            res = LIRCall(expr.function, (inner,), ret_ty)
        elif isinstance(expr, lt.Extremum):
            kids = [self._lower_expr(a, outer_inames, prelude) for a in expr.arguments]
            acc = kids[0]
            for nxt in kids[1:]:
                a, b, ty = _promote_numeric(acc, nxt)
                acc = LIRBinary(expr.function, a, b, ty)
            res = acc
        elif isinstance(expr, CALL_TYPES):
            fn_name = (
                expr.function.name
                if isinstance(expr.function, VAR_TYPES)
                else str(expr.function)
            )
            args = tuple(
                self._lower_expr(p, outer_inames, prelude) for p in expr.parameters
            )
            if fn_name in ("rshift", "lshift") and len(args) == 2:
                op = ">>" if fn_name == "rshift" else "<<"
                raw_lhs, raw_rhs = expr.parameters[0], expr.parameters[1]
                weak_lhs = isinstance(raw_lhs, int) and not isinstance(raw_lhs, bool)
                weak_rhs = isinstance(raw_rhs, int) and not isinstance(raw_rhs, bool)
                if weak_rhs and not weak_lhs:
                    res = LIRBinary(op, args[0], args[1], args[0].dtype)
                elif weak_lhs and not weak_rhs and args[1].dtype.is_int:
                    res = LIRBinary(
                        op, LIRCast(args[0], args[1].dtype), args[1], args[1].dtype
                    )
                else:
                    a, b, ty = _promote_numeric(args[0], args[1])
                    if ty.is_int:
                        res = LIRBinary(op, a, b, ty)
                    else:
                        res = LIRBinary(op, args[0], args[1], args[0].dtype)
            elif fn_name in ("bit_and", "bit_or", "bit_xor") and len(args) == 2:
                op = {"bit_and": "&", "bit_or": "|", "bit_xor": "^"}[fn_name]
                a, b, ty = _promote_numeric(args[0], args[1])
                res = LIRBinary(op, a, b, ty)
            elif fn_name == "bit_not" and len(args) == 1:
                res = LIRUnary("~", args[0], args[0].dtype)
            elif fn_name in (
                "popcount",
                "popcount32",
                "popcount64",
                "clz",
                "clz32",
                "clz64",
            ) and len(args) == 1:
                res = LIRCall(fn_name, args, I32)
            else:
                ret_ty = args[0].dtype if args else F64
                res = LIRCall(fn_name, args, ret_ty)
        else:
            raise NotImplementedError(
                f"Cannot lower {type(expr).__name__} to LIR: {expr!r}"
            )

        if target_type is not None and res.dtype.scalar != target_type.scalar:
            res = LIRCast(res, target_type)
        return res

    def _lower_reduction(
        self,
        red: Any,
        outer_inames: Sequence[str],
        prelude: list[LIRStmt],
    ) -> LIRExpr:
        saved_vars = dict(self.var_types)
        for iname in red.inames:
            self.var_types[iname] = I64

        try:
            body_prelude: list[LIRStmt] = []
            body_expr = self._lower_expr(
                red.body, (*outer_inames, *red.inames), body_prelude
            )
            acc_ty = (
                LIRType.from_dtype(red.dtype)
                if red.dtype is not None
                else (BOOL if red.op in ("any", "all") else body_expr.dtype)
            )
            if body_expr.dtype.scalar != acc_ty.scalar:
                body_expr = LIRCast(body_expr, acc_ty)

            acc_name = self._fresh(f"red_{red.op}")
            init_val = _reduction_identity(red.op, acc_ty)
            prelude.append(
                LIRAlloc(
                    name=acc_name,
                    dtype=acc_ty,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=init_val,
                )
            )

            combine = _REDUCTION_COMBINE_OP[red.op]
            update = LIRStore(
                buffer=acc_name,
                indices=(),
                value=LIRBinary(combine, LIRVar(acc_name, acc_ty), body_expr, acc_ty),
                address_space=AddressSpace.PRIVATE,
            )
            inner_stmts: tuple[LIRStmt, ...] = (*body_prelude, update)

            if red.clause is not None:
                clause_prelude: list[LIRStmt] = []
                clause_expr = self._lower_expr(
                    red.clause, (*outer_inames, *red.inames), clause_prelude
                )
                inner_stmts = (
                    *clause_prelude,
                    LIRIf(clause_expr, inner_stmts, uniform=False),
                )

            loop_stmts = _wrap_in_isl_loops(
                red.domain,
                red.inames,
                inner_stmts,
                already_bound=outer_inames,
            )
            prelude.extend(loop_stmts)
            return LIRVar(acc_name, acc_ty)
        finally:
            self.var_types = saved_vars


def lower_term_to_lir(term: Term) -> LIRKernel:
    """Lower an affine/dense :class:`~loopty.ir.term.Term` to an :class:`LIRKernel`.

    This lowering operates directly on ``Term`` and ``isl.Set`` domains with
    **zero** ``loopy`` imports.
    """
    return _TermLowerer(term).lower()
