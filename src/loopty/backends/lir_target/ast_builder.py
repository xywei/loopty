# SPDX-License-Identifier: MIT
"""``LIRASTBuilder``: ``loopy`` AST builder emitting :mod:`loopty.ir.lir` directly.

Hooks directly into ``loopy.generate_code_v2`` so ``loopy``'s polyhedral
scheduler, substitution expansion, reduction expansion, and ISL domain guard
synthesis construct :class:`~loopty.ir.lir.LIRKernel` / :class:`LIRStmt` /
:class:`LIRExpr` nodes directly with zero C string parsing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import pymbolic.primitives as p
from loopy.target import ASTBuilderBase
from loopy.target.c import c_symbol_mangler, get_c_callables
from pymbolic.mapper.stringifier import PREC_NONE

from loopty.backends.lir_target._ast_passes import (
    prune_unused_pure_lets as _prune_unused_pure_lets,
)
from loopty.backends.lir_target._ast_passes import (
    sink_private_allocs_into_parallel_loops as _sink_private_allocs_into_parallel_loops,
)
from loopty.backends.lir_target.expr_mapper import (
    ExpressionToLIRExprMapper,
    coerce_expr,
    is_standard_c_contiguous,
    loopy_aspace_to_lir,
    loopy_dtype_to_lir,
)
from loopty.backends.lir_target.tags import (
    LooptyIntrinsicTag,
    LooptyNoAliasTag,
    LooptyOmpSimdTag,
    LooptyOmpTag,
    LooptyPrefetchTag,
    LooptySimdTag,
    LooptyUnrollTag,
)
from loopty.ir.lir import (
    BOOL,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRBreak,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRContinue,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    _affine_linear_form,
    emit_c,
)

if TYPE_CHECKING:
    from loopy.codegen import CodeGenerationState
    from loopy.codegen.result import CodeGenerationResult
    from loopy.kernel.instruction import Assignment, MultiAssignmentBase
    from loopy.types import LoopyType
    from loopy.typing import InameStr

__all__ = [
    "LIRASTBuilder",
    "LIRBlock",
    "LIRCollection",
    "LIRFunctionDecl",
    "LIRFunctionDef",
    "LIRScopingBlock",
]


# ---------------------------------------------------------------------------
# Picklable AST Container Nodes for loopy.codegen
# ---------------------------------------------------------------------------


@dataclass
class LIRBlock:
    """Mutable-list statement block satisfying ``loopy.codegen.result`` protocol."""

    contents: list[Any]

    def __init__(self, contents: Any = ()) -> None:
        if isinstance(contents, LIRBlock) and not isinstance(contents, LIRScopingBlock):
            self.contents = list(contents.contents)
        elif isinstance(contents, (list, tuple)):
            self.contents = list(contents)
        elif contents is None:
            self.contents = []
        else:
            self.contents = [contents]

    def __str__(self) -> str:
        return "\n".join(str(item) for item in self.contents if item is not None)


class LIRScopingBlock(LIRBlock):
    """Scoped statement block (analogous to ``cgen.ScopingBlock``)."""


@dataclass(frozen=True)
class LIRComment:
    """Informational comment marker (stripped when flattening to ``LIRStmt``)."""

    text: str

    def __str__(self) -> str:
        return f"/* {self.text} */"


@dataclass(frozen=True)
class LIRBlankLine:
    """Blank line marker (stripped when flattening to ``LIRStmt``)."""

    def __str__(self) -> str:
        return ""


@dataclass(frozen=True)
class LIRHint:
    """Loop optimization hint (e.g. unroll factor from ``UnrollHintTag``)."""

    kind: str
    value: Any = None

    def __str__(self) -> str:
        return f"/* hint: {self.kind}={self.value} */"


@dataclass(frozen=True)
class LIRFunctionDecl:
    """Function signature built by ``LIRASTBuilder.get_function_declaration``."""

    name: str
    params: tuple[LIRParam, ...]
    return_type: LIRType | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        params_s = ", ".join(p.name for p in self.params)
        return f"/* decl {self.name}({params_s}) */"


@dataclass(frozen=True)
class LIRFunctionDef:
    """Structured function definition wrapping a verified :class:`LIRKernel`."""

    kernel: LIRKernel
    fdecl: LIRFunctionDecl
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return emit_c(self.kernel)


@dataclass(frozen=True)
class LIRCollection:
    """Top-level collection returned by ``ast_module.Collection(...)``."""

    contents: tuple[Any, ...]

    def __init__(self, contents: Iterable[Any]) -> None:
        object.__setattr__(self, "contents", tuple(contents))

    def __str__(self) -> str:
        return "\n\n".join(str(item) for item in self.contents if item is not None)


class _LIRASTModule:
    """Minimal ``ast_module`` namespace required by ``loopy.codegen``."""

    Collection = LIRCollection
    Block = LIRBlock


# ---------------------------------------------------------------------------
# Helpers: Expression Folding, Alpha-Renaming, and Block Flattening
# ---------------------------------------------------------------------------


def _add_one(expr: LIRExpr, idx_dt: LIRType) -> LIRExpr:
    """Compute ``expr + 1`` for inclusive->half-open loop bound conversion.

    Canonicalizes ISL ``loopy`` ternary min bounds like
    ``(((expr - C) >= 0) ? (C - 1) : (expr - 1)) + 1`` directly into
    ``min(C, expr)`` so downstream LIR passes (full-tile specialization,
    register-accumulator promotion) match cleanly.
    """
    raw = expr.expr if isinstance(expr, LIRCast) else expr
    if isinstance(raw, LIRSelect):
        t1 = _add_one(raw.then_val, idx_dt)
        e1 = _add_one(raw.else_val, idx_dt)
        if (
            isinstance(raw.cond, LIRBinary)
            and raw.cond.op == ">="
            and isinstance(raw.cond.right, LIRConst)
            and raw.cond.right.dtype.is_int
            and not isinstance(raw.cond.right.value, bool)
            and int(raw.cond.right.value) == 0
        ):
            cf = _affine_linear_form(raw.cond.left)
            tf = _affine_linear_form(t1)
            ef = _affine_linear_form(e1)
            if cf is not None and tf is not None and ef is not None:
                if (
                    not tf[1]
                    and tf[0] > 0
                    and cf[1] == ef[1]
                    and cf[0] == ef[0] - tf[0]
                ):
                    return LIRBinary("min", LIRConst(tf[0], idx_dt), e1, idx_dt)
                if (
                    not ef[1]
                    and ef[0] > 0
                    and {k: -v for k, v in cf[1].items()} == tf[1]
                    and cf[0] == ef[0] - tf[0]
                ):
                    return LIRBinary("min", LIRConst(ef[0], idx_dt), t1, idx_dt)
        return LIRSelect(raw.cond, t1, e1, idx_dt)
    # Simplify common (-1 + x) + 1 -> x patterns before casting to idx_dt.
    if isinstance(raw, LIRBinary):
        if raw.op == "-" and isinstance(raw.right, LIRConst) and raw.right.value == 1:
            return coerce_expr(raw.left, idx_dt)
        if raw.op == "+" and isinstance(raw.right, LIRConst) and raw.right.value == -1:
            return coerce_expr(raw.left, idx_dt)
        if raw.op == "+" and isinstance(raw.left, LIRConst) and raw.left.value == -1:
            return coerce_expr(raw.right, idx_dt)
        if (
            raw.op == "+"
            and isinstance(raw.left, LIRBinary)
            and raw.left.op == "+"
            and isinstance(raw.left.left, LIRConst)
            and raw.left.left.value == -1
        ):
            # ((-1 + x) + y) + 1 -> x + y
            return coerce_expr(
                LIRBinary("+", raw.left.right, raw.right, raw.dtype), idx_dt
            )
    e = coerce_expr(expr, idx_dt)
    if (
        isinstance(e, LIRConst)
        and isinstance(e.value, int)
        and not isinstance(e.value, bool)
    ):
        return LIRConst(e.value + 1, idx_dt)
    return LIRBinary("+", e, LIRConst(1, idx_dt), idx_dt)


def _rename_expr(expr: LIRExpr, mapping: Mapping[str, str]) -> LIRExpr:
    if not mapping:
        return expr
    if isinstance(expr, LIRVar):
        new_name = mapping.get(expr.name)
        return LIRVar(new_name, expr.dtype) if new_name is not None else expr
    if isinstance(expr, LIRConst):
        return expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(expr.op, _rename_expr(expr.operand, mapping), expr.dtype)
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _rename_expr(expr.left, mapping),
            _rename_expr(expr.right, mapping),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _rename_expr(expr.cond, mapping),
            _rename_expr(expr.then_val, mapping),
            _rename_expr(expr.else_val, mapping),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_rename_expr(idx, mapping) for idx in expr.indices),
            expr.dtype,
            expr.address_space,
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_rename_expr(arg, mapping) for arg in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_rename_expr(expr.expr, mapping), expr.dtype)
    return expr


def _rename_stmts(
    stmts: Sequence[LIRStmt], mapping: Mapping[str, str]
) -> tuple[LIRStmt, ...]:
    if not mapping:
        return tuple(stmts)
    cur = dict(mapping)
    out: list[LIRStmt] = []
    for stmt in stmts:
        if isinstance(stmt, LIRAlloc):
            new_shape = tuple(_rename_expr(s, cur) for s in stmt.shape)
            new_init = _rename_expr(stmt.init, cur) if stmt.init is not None else None
            cur.pop(stmt.name, None)
            out.append(replace(stmt, shape=new_shape, init=new_init))
        elif isinstance(stmt, LIRLet):
            new_val = _rename_expr(stmt.value, cur)
            cur.pop(stmt.name, None)
            out.append(replace(stmt, value=new_val))
        elif isinstance(stmt, LIRStore):
            out.append(
                replace(
                    stmt,
                    indices=tuple(_rename_expr(i, cur) for i in stmt.indices),
                    value=_rename_expr(stmt.value, cur),
                )
            )
        elif isinstance(stmt, LIRAtomic):
            out.append(
                replace(
                    stmt,
                    indices=tuple(_rename_expr(i, cur) for i in stmt.indices),
                    value=_rename_expr(stmt.value, cur),
                )
            )
        elif isinstance(stmt, LIRFor):
            inner_map = {k: v for k, v in cur.items() if k != stmt.var}
            out.append(
                replace(
                    stmt,
                    start=_rename_expr(stmt.start, cur),
                    stop=_rename_expr(stmt.stop, cur),
                    step=_rename_expr(stmt.step, cur),
                    body=_rename_stmts(stmt.body, inner_map),
                )
            )
        elif isinstance(stmt, LIRIf):
            out.append(
                replace(
                    stmt,
                    cond=_rename_expr(stmt.cond, cur),
                    then_body=_rename_stmts(stmt.then_body, cur),
                    else_body=_rename_stmts(stmt.else_body, cur),
                )
            )
        elif isinstance(stmt, LIRWhile):
            out.append(
                replace(
                    stmt,
                    cond=_rename_expr(stmt.cond, cur),
                    max_iters=(
                        _rename_expr(stmt.max_iters, cur)
                        if stmt.max_iters is not None
                        else None
                    ),
                    body=_rename_stmts(stmt.body, cur),
                )
            )
        elif isinstance(stmt, LIRKernelCall):
            new_args = tuple(
                (
                    cur.get(a, a)
                    if isinstance(a, str)
                    else (
                        LIRBufferSlice(
                            buffer=a.buffer,
                            offset=_rename_expr(a.offset, cur),
                            indices=tuple(_rename_expr(ix, cur) for ix in a.indices),
                            extent=tuple(_rename_expr(ex, cur) for ex in a.extent),
                        )
                        if isinstance(a, LIRBufferSlice)
                        else _rename_expr(a, cur)
                    )
                )
                for a in stmt.args
            )
            out.append(replace(stmt, args=new_args))
        elif isinstance(stmt, LIRAffineRegion):
            out.append(replace(stmt, body=_rename_stmts(stmt.body, cur)))
        elif isinstance(stmt, LIRReturn):
            out.append(
                LIRReturn(_rename_expr(stmt.value, cur))
                if stmt.value is not None
                else stmt
            )
        else:
            out.append(stmt)
    return tuple(out)


def _flatten_to_lir_stmts(
    node: Any,
    *,
    declared_in_scope: set[str] | None = None,
    counter: list[int] | None = None,
) -> tuple[LIRStmt, ...]:
    """Flatten nested :class:`LIRBlock` / :class:`LIRScopingBlock` trees."""
    if declared_in_scope is None:
        declared_in_scope = set()
    if counter is None:
        counter = [0]

    out: list[LIRStmt] = []

    def _visit(item: Any) -> None:
        if item is None or isinstance(item, (LIRComment, LIRBlankLine, LIRHint)):
            return
        if isinstance(item, LIRScopingBlock):
            # Flatten scoped block while alpha-renaming any LIRLet that would
            # collide with an already-declared binding in the enclosing C block.
            sub_stmts = _flatten_to_lir_stmts(
                LIRBlock(item.contents),
                declared_in_scope=set(declared_in_scope),
                counter=counter,
            )
            rename_map: dict[str, str] = {}
            rewritten: list[LIRStmt] = []
            for st in sub_stmts:
                if isinstance(st, LIRLet) and st.name in declared_in_scope:
                    new_val = _rename_expr(st.value, rename_map)
                    counter[0] += 1
                    fresh = f"{st.name}__s{counter[0]}"
                    while fresh in declared_in_scope:
                        counter[0] += 1
                        fresh = f"{st.name}__s{counter[0]}"
                    rename_map[st.name] = fresh
                    declared_in_scope.add(fresh)
                    rewritten.append(LIRLet(fresh, new_val, st.dtype))
                else:
                    if rename_map:
                        st = _rename_stmts((st,), rename_map)[0]
                    if isinstance(st, (LIRLet, LIRAlloc)):
                        declared_in_scope.add(st.name)
                    rewritten.append(st)
            out.extend(rewritten)
            return
        if isinstance(item, (LIRBlock, LIRCollection)):
            for child in item.contents:
                _visit(child)
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                _visit(child)
            return
        if isinstance(
            item,
            (
                LIRAlloc,
                LIRLet,
                LIRStore,
                LIRAtomic,
                LIRFor,
                LIRWhile,
                LIRIf,
                LIRBarrier,
                LIRKernelCall,
                LIRAffineRegion,
                LIRReturn,
                LIRBreak,
                LIRContinue,
            ),
        ):
            if isinstance(item, (LIRLet, LIRAlloc)):
                declared_in_scope.add(item.name)
            out.append(item)
            return
        raise TypeError(
            f"Unexpected AST node in LIRASTBuilder: {type(item).__name__} ({item!r})"
        )

    _visit(node)
    return tuple(out)


def _infer_iname_lane_width(kernel: Any, iname: str, default: int = 4) -> int:
    """Infer a constant SIMD lane width for ``iname`` from ISL domains."""
    try:
        from loopty.verify.named import as_isl

        bounds = kernel.get_iname_bounds(iname)
        lo_pieces = as_isl(bounds.lower_bound_pw_aff).coalesce().get_pieces()
        hi_pieces = as_isl(bounds.upper_bound_pw_aff).coalesce().get_pieces()
        if len(lo_pieces) == 1 and len(hi_pieces) == 1:
            lo_aff, hi_aff = lo_pieces[0][1], hi_pieces[0][1]
            if lo_aff.is_cst() and hi_aff.is_cst():
                lo_val = lo_aff.get_constant_val()
                hi_val = hi_aff.get_constant_val()
                if lo_val.is_int() and hi_val.is_int():
                    trip = int(hi_val.to_python()) - int(lo_val.to_python()) + 1
                    if 2 <= trip <= 64:
                        return trip
    except Exception:  # noqa: BLE001
        pass
    return default


def _extract_loop_tag_metadata(
    kernel: Any,
    iname: str,
    hints: Sequence[Any],
) -> tuple[bool, int | None, int, dict[str, Any]]:
    """Extract ``(parallel, unroll, vector_lanes, extra_meta)`` from iname tags."""
    from loopy.kernel.data import UnrollHintTag

    parallel = False
    unroll: int | None = None
    vector_lanes = 1
    meta: dict[str, Any] = {}

    iname_obj = kernel.inames.get(iname)
    tags = (
        getattr(iname_obj, "tags", frozenset())
        if iname_obj is not None
        else frozenset()
    )

    for tag in tags:
        tname = type(tag).__name__
        if isinstance(tag, LooptyOmpTag):
            parallel = True
            meta["omp_schedule"] = tag.schedule
            if tag.chunk is not None:
                meta["omp_chunk"] = tag.chunk
        elif tname == "HostThreads":
            parallel = True
            tag_sched = getattr(tag, "schedule", None)
            tag_chunk = getattr(tag, "chunk_size", None)
            meta["omp_schedule"] = tag_sched if tag_sched is not None else "static"
            if tag_chunk is not None:
                meta["omp_chunk"] = tag_chunk
        elif isinstance(tag, LooptyOmpSimdTag):
            vector_lanes = max(vector_lanes, tag.width)
            meta["simd_width"] = tag.width
            meta["simd_kind"] = "omp_simd"
            if tag.safelen is not None:
                meta["simd_safelen"] = tag.safelen
        elif isinstance(tag, LooptySimdTag):
            vector_lanes = max(vector_lanes, tag.width)
            meta["simd_width"] = tag.width
            meta.setdefault("simd_kind", "c_vec")
        elif tname == "HostLanes":
            inferred = _infer_iname_lane_width(kernel, iname, default=4)
            vector_lanes = max(vector_lanes, inferred)
            meta.setdefault("simd_width", inferred)
            meta.setdefault("simd_kind", "omp_simd")
        elif tname == "HostCVec":
            inferred = _infer_iname_lane_width(kernel, iname, default=4)
            vector_lanes = max(vector_lanes, inferred)
            meta.setdefault("simd_width", inferred)
            meta.setdefault("simd_kind", "c_vec")
        elif isinstance(tag, LooptyUnrollTag):
            unroll = tag.factor
            meta["unroll_factor"] = tag.factor
        elif isinstance(tag, UnrollHintTag):
            unroll = int(tag.value) if tag.value else 4
            meta["unroll_factor"] = unroll
        elif isinstance(tag, LooptyPrefetchTag):
            meta["prefetch"] = {
                "locality": tag.locality,
                "rw": tag.rw,
                "distance": tag.distance,
            }

    for hint in hints:
        if isinstance(hint, LIRHint) and hint.kind == "unroll":
            unroll = int(hint.value) if hint.value else 4
            meta["unroll_factor"] = unroll

    return parallel, unroll, vector_lanes, meta


def _collect_kernel_metadata(kernel: Any) -> dict[str, Any]:
    """Collect Loopty custom tag metadata across inames, arguments, and insns."""
    inames_meta: dict[str, dict[str, Any]] = {}
    for iname, iname_obj in kernel.inames.items():
        info: dict[str, Any] = {}
        for tag in getattr(iname_obj, "tags", ()):
            tname = type(tag).__name__
            if isinstance(tag, LooptyOmpTag):
                info["omp"] = {"schedule": tag.schedule, "chunk": tag.chunk}
            elif tname == "HostThreads":
                info["omp"] = {
                    "schedule": getattr(tag, "schedule", None) or "static",
                    "chunk": getattr(tag, "chunk_size", None),
                }
            elif isinstance(tag, LooptyOmpSimdTag):
                info["omp_simd"] = {"width": tag.width, "safelen": tag.safelen}
                info.setdefault("simd", {"width": tag.width})
            elif isinstance(tag, LooptySimdTag):
                info["simd"] = {"width": tag.width}
            elif tname == "HostLanes":
                width = _infer_iname_lane_width(kernel, iname, default=4)
                info.setdefault("omp_simd", {"width": width, "safelen": None})
                info.setdefault("simd", {"width": width})
            elif tname == "HostCVec":
                width = _infer_iname_lane_width(kernel, iname, default=4)
                info.setdefault("c_vec", {"width": width})
                info.setdefault("simd", {"width": width})
            elif isinstance(tag, LooptyUnrollTag):
                info["unroll"] = {"factor": tag.factor}
            elif isinstance(tag, LooptyPrefetchTag):
                info["prefetch"] = {
                    "locality": tag.locality,
                    "rw": tag.rw,
                    "distance": tag.distance,
                }
        if info:
            inames_meta[iname] = info

    no_alias_args: list[str] = []
    for arg in kernel.args:
        if any(isinstance(t, LooptyNoAliasTag) for t in getattr(arg, "tags", ())):
            no_alias_args.append(arg.name)

    intrinsics_used: list[dict[str, Any]] = []
    for insn in kernel.instructions:
        for tag in getattr(insn, "tags", ()):
            if isinstance(tag, LooptyIntrinsicTag):
                intrinsics_used.append(
                    {
                        "insn_id": insn.id,
                        "name": tag.name,
                        "target_name": tag.target_name or tag.name,
                        "preamble": tag.preamble,
                    }
                )

    return {
        "inames": inames_meta,
        "no_alias_args": tuple(no_alias_args),
        "intrinsic_tags": tuple(intrinsics_used),
    }



# ---------------------------------------------------------------------------
# LIRASTBuilder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LIRASTBuilder(ASTBuilderBase[Any]):
    """``loopy`` AST builder that constructs :class:`LIRKernel` AST nodes directly."""

    target: Any

    # {{{ library hooks

    @property
    def known_callables(self) -> dict[str, Any]:
        from loopty.ir.operations import intrinsic_callables

        callables: dict[str, Any] = dict(get_c_callables())
        callables.update(intrinsic_callables(opencl=False))
        for spec in getattr(self.target, "intrinsics", ()):
            callables[spec.name] = spec.to_callable()
        for clbl in getattr(self.target, "lir_callees", ()):
            callables[clbl.name] = clbl
        return callables

    def symbol_manglers(self) -> list[Any]:
        return [*super().symbol_manglers(), c_symbol_mangler]

    def preamble_generators(self) -> Sequence[Any]:
        return tuple(getattr(self.target, "extra_preamble_generators", ()))

    # }}}

    # {{{ AST container classes & expression mapper

    @property
    def ast_module(self) -> Any:
        return _LIRASTModule

    @property
    def ast_block_class(self) -> type[LIRBlock]:
        return LIRBlock

    @property
    def ast_block_scope_class(self) -> type[LIRScopingBlock]:
        return LIRScopingBlock

    @property
    def can_implement_conditionals(self) -> bool:
        return True

    def get_expression_to_code_mapper(
        self, codegen_state: CodeGenerationState
    ) -> ExpressionToLIRExprMapper:
        return ExpressionToLIRExprMapper(codegen_state)

    # }}}

    # {{{ declarations & function assembly

    def _build_lir_shape(
        self,
        codegen_state: CodeGenerationState,
        ary: Any,
        *,
        is_param: bool,
    ) -> tuple[LIRExpr, ...]:
        from loopy.kernel.array import drop_vec_dims
        from loopy.kernel.data import auto

        ecm = self.get_expression_to_code_mapper(codegen_state)
        idx_lp_dt = codegen_state.kernel.index_dtype
        idx_lir_dt = loopy_dtype_to_lir(idx_lp_dt)

        raw_shape = getattr(ary, "storage_shape", None) or ary.shape
        if raw_shape is None or raw_shape is auto or raw_shape == ():
            return (LIRConst(1, idx_lir_dt),) if is_param else ()

        dim_tags = getattr(ary, "dim_tags", None)
        if dim_tags is not None and len(dim_tags) == len(raw_shape):
            unvec_shape = drop_vec_dims(dim_tags, raw_shape)
        else:
            unvec_shape = raw_shape

        if not unvec_shape:
            return (LIRConst(1, idx_lir_dt),) if is_param else ()

        if any(dim is None or dim is auto for dim in unvec_shape):
            return (LIRConst(1, idx_lir_dt),)

        if is_standard_c_contiguous(ary):
            return tuple(ecm(dim, PREC_NONE, "i") for dim in unvec_shape)

        flat_prod = p.flattened_product(unvec_shape)
        return (ecm(flat_prod, PREC_NONE, "i"),)

    def _arg_to_lir_param(
        self,
        codegen_state: CodeGenerationState,
        passed_name: str,
        *,
        is_written: bool,
    ) -> LIRParam:
        from loopy.kernel.data import (
            ArrayArg,
            ConstantArg,
            TemporaryVariable,
            ValueArg,
        )

        kernel = codegen_state.kernel
        if passed_name in kernel.all_inames():
            return LIRParam(
                name=passed_name,
                dtype=loopy_dtype_to_lir(kernel.index_dtype),
                shape=(),
                readonly=True,
            )

        var_descr = kernel.get_var_descriptor(passed_name)
        lir_dt = loopy_dtype_to_lir(var_descr.dtype)

        if isinstance(var_descr, ValueArg):
            return LIRParam(
                name=var_descr.name,
                dtype=lir_dt,
                shape=(),
                readonly=not is_written,
            )

        if isinstance(var_descr, ConstantArg):
            return LIRParam(
                name=var_descr.name,
                dtype=lir_dt,
                shape=self._build_lir_shape(codegen_state, var_descr, is_param=True),
                address_space=AddressSpace.CONSTANT,
                readonly=True,
            )

        if isinstance(var_descr, (ArrayArg, TemporaryVariable)):
            aspace = loopy_aspace_to_lir(var_descr.address_space)
            return LIRParam(
                name=var_descr.name,
                dtype=lir_dt,
                shape=self._build_lir_shape(codegen_state, var_descr, is_param=True),
                address_space=aspace,
                readonly=not is_written,
            )

        raise TypeError(
            f"Unsupported kernel argument descriptor for {passed_name!r}: "
            f"{type(var_descr).__name__}"
        )

    def get_function_declaration(
        self,
        codegen_state: CodeGenerationState,
        codegen_result: CodeGenerationResult[Any],
        schedule_index: int,
    ) -> tuple[Sequence[tuple[str, str]], LIRFunctionDecl]:
        from loopy.schedule import CallKernel
        from loopy.schedule.tools import get_subkernel_arg_info

        kernel = codegen_state.kernel
        assert kernel.linearization is not None

        name_str = codegen_result.current_program(codegen_state).name
        if codegen_state.is_entrypoint:
            subkernel_name = cast(
                "CallKernel", kernel.linearization[schedule_index]
            ).kernel_name
            skai = get_subkernel_arg_info(kernel, subkernel_name)
            passed_names = skai.passed_names
            written_names = skai.written_names
        else:
            passed_names = [arg.name for arg in kernel.args]
            written_names = kernel.get_written_variables()

        params_list = [
            self._arg_to_lir_param(
                codegen_state,
                arg_name,
                is_written=(arg_name in written_names),
            )
            for arg_name in passed_names
        ]
        # Ensure any symbolic size variable referenced in a buffer param's shape
        # (e.g. `m` in `src: Arr[Fin[m], Real]` for an indirect gather kernel) is
        # included in `params` so verify_lir and C99 signatures stay well-scoped.
        declared_names = {p.name for p in params_list}
        idx_dt = loopy_dtype_to_lir(kernel.index_dtype)

        def _collect_shape_vars(expr: LIRExpr, out_vars: list[str]) -> None:
            if isinstance(expr, LIRVar):
                if expr.name not in declared_names and expr.name not in out_vars:
                    out_vars.append(expr.name)
            elif isinstance(expr, LIRUnary):
                _collect_shape_vars(expr.operand, out_vars)
            elif isinstance(expr, LIRBinary):
                _collect_shape_vars(expr.left, out_vars)
                _collect_shape_vars(expr.right, out_vars)
            elif isinstance(expr, LIRCast):
                _collect_shape_vars(expr.expr, out_vars)

        missing_shape_vars: list[str] = []
        for param in params_list:
            for dim in param.shape:
                _collect_shape_vars(dim, missing_shape_vars)
        for vname in missing_shape_vars:
            arg_descr = kernel.arg_dict.get(vname)
            has_dt = (
                arg_descr is not None
                and getattr(arg_descr, "dtype", None) is not None
            )
            v_dt = loopy_dtype_to_lir(arg_descr.dtype) if has_dt else idx_dt
            params_list.append(
                LIRParam(name=vname, dtype=v_dt, shape=(), readonly=True)
            )
            declared_names.add(vname)

        params = tuple(params_list)
        meta = _collect_kernel_metadata(kernel)
        return (), LIRFunctionDecl(name=name_str, params=params, metadata=meta)

    def get_function_definition(
        self,
        codegen_state: CodeGenerationState,
        codegen_result: CodeGenerationResult[Any],
        schedule_index: int,
        function_decl: LIRFunctionDecl,
        function_body: Any,
    ) -> LIRFunctionDef:
        del codegen_state, codegen_result, schedule_index
        declared = {p.name for p in function_decl.params}
        param_scalars = frozenset(
            p.name for p in function_decl.params if not p.is_buffer
        )
        body_stmts = _flatten_to_lir_stmts(function_body, declared_in_scope=declared)
        body_stmts = _sink_private_allocs_into_parallel_loops(
            body_stmts, outer_vars=param_scalars
        )
        body_stmts = _prune_unused_pure_lets(body_stmts)
        lir_kernel = LIRKernel(
            name=function_decl.name,
            params=function_decl.params,
            body=body_stmts,
            return_type=function_decl.return_type,
        )
        return LIRFunctionDef(
            kernel=lir_kernel,
            fdecl=function_decl,
            metadata=dict(function_decl.metadata),
        )

    def get_temporary_decls(
        self,
        codegen_state: CodeGenerationState,
        schedule_index: int,
    ) -> list[LIRStmt]:
        from loopy.kernel.data import AddressSpace as LpAddressSpace
        from loopy.schedule.tools import (
            supporting_temporary_names,
            temporaries_read_in_subkernel,
            temporaries_written_in_subkernel,
        )

        kernel = codegen_state.kernel
        assert kernel.linearization is not None

        subkernel_name = kernel.linearization[schedule_index].kernel_name
        sub_knl_temps = temporaries_read_in_subkernel(
            kernel, subkernel_name
        ) | temporaries_written_in_subkernel(kernel, subkernel_name)
        sub_knl_temps = sub_knl_temps | supporting_temporary_names(
            kernel, sub_knl_temps
        )

        idx_lir_dt = loopy_dtype_to_lir(kernel.index_dtype)
        decls: list[LIRStmt] = []

        for tv_name in sorted(sub_knl_temps):
            tv = kernel.temporary_variables[tv_name]
            if tv.base_storage:
                # Base-storage aliasing is resolved via 1D indexing on base buffer.
                continue
            if tv.address_space == LpAddressSpace.GLOBAL and tv.initializer is None:
                continue

            lir_dt = loopy_dtype_to_lir(tv.dtype)
            aspace = (
                AddressSpace.PRIVATE
                if tv.address_space == LpAddressSpace.GLOBAL
                else loopy_aspace_to_lir(tv.address_space)
            )
            shape = self._build_lir_shape(codegen_state, tv, is_param=False)

            if tv.initializer is not None:
                arr = tv.initializer
                if not shape:
                    init_val = coerce_expr(
                        LIRConst(arr.item() if hasattr(arr, "item") else arr, lir_dt),
                        lir_dt,
                    )
                    decls.append(
                        LIRAlloc(
                            name=tv.name,
                            dtype=lir_dt,
                            shape=(),
                            address_space=aspace,
                            init=init_val,
                        )
                    )
                else:
                    decls.append(
                        LIRAlloc(
                            name=tv.name,
                            dtype=lir_dt,
                            shape=shape,
                            address_space=aspace,
                        )
                    )
                    import numpy as np

                    arr_np = np.asarray(arr)
                    for idx_tuple in np.ndindex(arr_np.shape):
                        val_c = coerce_expr(
                            LIRConst(arr_np[idx_tuple].item(), lir_dt), lir_dt
                        )
                        if len(shape) == len(idx_tuple):
                            lir_idxs = tuple(LIRConst(i, idx_lir_dt) for i in idx_tuple)
                        else:
                            flat_i = int(np.ravel_multi_index(idx_tuple, arr_np.shape))
                            lir_idxs = (LIRConst(flat_i, idx_lir_dt),)
                        decls.append(
                            LIRStore(
                                buffer=tv.name,
                                indices=lir_idxs,
                                value=val_c,
                                address_space=aspace,
                            )
                        )
            else:
                decls.append(
                    LIRAlloc(
                        name=tv.name,
                        dtype=lir_dt,
                        shape=shape,
                        address_space=aspace,
                    )
                )

        return decls

    def get_kernel_call(
        self,
        codegen_state: CodeGenerationState,
        subkernel_name: str,
        gsize: tuple[Any, ...],
        lsize: tuple[Any, ...],
    ) -> Any:
        del codegen_state, subkernel_name, gsize, lsize
        return None

    # }}}

    # {{{ statement & control-flow emitters

    def emit_sequential_loop(
        self,
        codegen_state: CodeGenerationState,
        iname: InameStr,
        iname_dtype: LoopyType,
        lbound: Any,
        ubound: Any,
        inner: Any,
        hints: Sequence[Any],
    ) -> LIRFor:
        ecm = codegen_state.expression_to_code_mapper
        idx_dt = loopy_dtype_to_lir(iname_dtype)

        start = coerce_expr(ecm(lbound, PREC_NONE, "i", iname_dtype), idx_dt)
        ub_expr = coerce_expr(ecm(ubound, PREC_NONE, "i", iname_dtype), idx_dt)
        stop = _add_one(ub_expr, idx_dt)

        parallel, unroll, vector_lanes, meta = _extract_loop_tag_metadata(
            codegen_state.kernel, iname, hints
        )
        body = _flatten_to_lir_stmts(inner, declared_in_scope={iname})

        raw_policy = meta.get("omp_schedule") if parallel else None
        schedule_policy = (
            raw_policy
            if raw_policy in ("static", "dynamic", "guided", "worksteal")
            else None
        )
        schedule_chunk = meta.get("omp_chunk") if parallel else None

        return LIRFor(
            var=iname,
            start=start,
            stop=stop,
            step=LIRConst(1, idx_dt),
            body=body,
            parallel=parallel,
            unroll=unroll,
            vector_lanes=vector_lanes,
            schedule_policy=schedule_policy,
            schedule_chunk=schedule_chunk,
        )

    def emit_unroll_hint(self, value: Any) -> LIRHint:
        return LIRHint("unroll", value)

    def emit_if(self, condition_expr: Any, ast: Any) -> LIRIf:
        cond = coerce_expr(condition_expr, BOOL)
        then_body = _flatten_to_lir_stmts(ast)
        return LIRIf(cond=cond, then_body=then_body, else_body=(), uniform=False)

    def emit_initializer(
        self,
        codegen_state: CodeGenerationState,
        dtype: LoopyType,
        name: str,
        val_expr: Any,
        is_const: bool,
    ) -> LIRStmt:
        del codegen_state
        lir_dt = loopy_dtype_to_lir(dtype)
        val = coerce_expr(val_expr, lir_dt)
        if is_const:
            return LIRLet(name=name, value=val, dtype=lir_dt)
        return LIRAlloc(
            name=name,
            dtype=lir_dt,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=val,
        )

    def emit_barrier(
        self,
        synchronization_kind: str,
        mem_kind: str,
        comment: str,
    ) -> LIRBarrier:
        del synchronization_kind, comment
        scope = AddressSpace.SHARED if mem_kind == "local" else AddressSpace.GLOBAL
        return LIRBarrier(scope=scope)

    def _resolve_assignee(
        self,
        codegen_state: CodeGenerationState,
        assignee: Any,
    ) -> tuple[str, tuple[LIRExpr, ...], LIRType, AddressSpace, Any]:
        from loopy.kernel.data import ConstantArg, TemporaryVariable
        from loopy.symbolic import LinearSubscript, SubArrayRef

        if isinstance(assignee, SubArrayRef) and not assignee.swept_inames:
            assignee = assignee.subscript

        ecm = codegen_state.expression_to_code_mapper
        kernel = codegen_state.kernel
        idx_dt = loopy_dtype_to_lir(kernel.index_dtype)

        if isinstance(assignee, p.Variable):
            var_descr = kernel.get_var_descriptor(assignee.name)
            lir_dt = loopy_dtype_to_lir(var_descr.dtype)
            if (
                isinstance(var_descr, TemporaryVariable)
                and var_descr.shape == ()
                and not var_descr.base_storage
            ):
                return (
                    assignee.name,
                    (),
                    lir_dt,
                    AddressSpace.PRIVATE,
                    var_descr.dtype,
                )
            aspace = (
                AddressSpace.CONSTANT
                if isinstance(var_descr, ConstantArg)
                else loopy_aspace_to_lir(var_descr.address_space)
            )
            return (
                assignee.name,
                (LIRConst(0, idx_dt),),
                lir_dt,
                aspace,
                var_descr.dtype,
            )

        if isinstance(assignee, (p.Subscript, LinearSubscript)):
            buf_name, indices, lir_dt, aspace = ecm.map_subscript_parts(assignee)
            var_descr = kernel.get_var_descriptor(buf_name)
            return buf_name, indices, lir_dt, aspace, var_descr.dtype

        raise TypeError(f"Unsupported assignment LHS in LIRASTBuilder: {assignee!r}")

    def emit_assignment(
        self,
        codegen_state: CodeGenerationState,
        insn: Assignment,
    ) -> LIRStmt:
        from loopy.expression import dtype_to_type_context
        from loopy.kernel.data import AtomicUpdate

        ecm = codegen_state.expression_to_code_mapper
        buf_name, indices, lhs_lir_dt, aspace, lhs_lp_dt = self._resolve_assignee(
            codegen_state, insn.assignee
        )
        rhs_tc = dtype_to_type_context(codegen_state.kernel.target, lhs_lp_dt)
        rhs = coerce_expr(
            ecm(insn.expression, PREC_NONE, rhs_tc, lhs_lp_dt),
            lhs_lir_dt,
        )

        # Handle atomic updates if requested on this instruction.
        if insn.atomicity:
            for atom in insn.atomicity:
                if atom.var_name == buf_name and isinstance(atom, AtomicUpdate):
                    if (
                        isinstance(rhs, LIRBinary)
                        and rhs.op == "+"
                        and isinstance(rhs.left, LIRLoad)
                        and rhs.left.buffer == buf_name
                    ):
                        return LIRAtomic(
                            op="add",
                            buffer=buf_name,
                            indices=indices,
                            value=rhs.right,
                            address_space=aspace,
                        )
                    return LIRAtomic(
                        op="xchg",
                        buffer=buf_name,
                        indices=indices,
                        value=rhs,
                        address_space=aspace,
                    )

        return LIRStore(
            buffer=buf_name,
            indices=indices,
            value=rhs,
            address_space=aspace,
        )

    def _resolve_call_arg(
        self,
        codegen_state: CodeGenerationState,
        arg_expr: Any,
        tgt_lp_dt: Any | None,
    ) -> LIRExpr | str:
        from loopy.expression import dtype_to_type_context
        from loopy.symbolic import SubArrayRef

        ecm = codegen_state.expression_to_code_mapper

        if isinstance(arg_expr, SubArrayRef):
            # Pass buffer name directly when SubArrayRef starts at base offset 0.
            return arg_expr.subscript.aggregate.name

        if isinstance(arg_expr, p.Variable):
            arg_descr = codegen_state.kernel.arg_dict.get(
                arg_expr.name
            ) or codegen_state.kernel.temporary_variables.get(arg_expr.name)
            if arg_descr is not None and getattr(arg_descr, "shape", ()) not in (
                (),
                None,
            ):
                return arg_expr.name

        if tgt_lp_dt is not None:
            tc = dtype_to_type_context(codegen_state.kernel.target, tgt_lp_dt)
            return ecm(arg_expr, PREC_NONE, tc, tgt_lp_dt)
        return ecm(arg_expr, PREC_NONE)

    def emit_multiple_assignment(
        self,
        codegen_state: CodeGenerationState,
        insn: MultiAssignmentBase,
    ) -> Any:
        from loopy.expression import dtype_to_type_context
        from loopy.kernel.function_interface import CallableKernel, ScalarCallable

        ecm = codegen_state.expression_to_code_mapper
        func_id = insn.expression.function.name
        clbl = codegen_state.callables_table[func_id]

        # Handle loopy's built-in tuple assignment.
        if (
            isinstance(clbl, ScalarCallable)
            and getattr(clbl, "name_in_target", None) == "loopy_make_tuple"
        ):
            stmts: list[LIRStmt] = []
            for assignee, par in zip(insn.assignees, insn.expression.parameters):
                buf_name, indices, lhs_lir_dt, aspace, lhs_lp_dt = (
                    self._resolve_assignee(codegen_state, assignee)
                )
                rhs_tc = dtype_to_type_context(codegen_state.kernel.target, lhs_lp_dt)
                rhs = coerce_expr(
                    ecm(par, PREC_NONE, rhs_tc, lhs_lp_dt),
                    lhs_lir_dt,
                )
                stmts.append(LIRStore(buf_name, indices, rhs, aspace))
            return LIRBlock(stmts)

        # Handle LIRCalleeCallable (loopy -> LIR bridge) and CallableKernel.
        lir_callee = getattr(clbl, "lir_kernel", None)
        if lir_callee is not None or isinstance(clbl, CallableKernel):
            return self._emit_kernel_call_insn(codegen_state, insn, clbl, lir_callee)

        # Handle scalar callables invoked as CallInstruction (e.g. y = fma(a, b, c)).
        call_expr = ecm.map_call(insn.expression)
        if len(insn.assignees) == 1:
            buf_name, indices, lhs_lir_dt, aspace, _ = self._resolve_assignee(
                codegen_state, insn.assignees[0]
            )
            return LIRStore(
                buffer=buf_name,
                indices=indices,
                value=coerce_expr(call_expr, lhs_lir_dt),
                address_space=aspace,
            )

        if len(insn.assignees) == 0:
            callee_name = getattr(clbl, "name_in_target", None) or clbl.name
            arg_dtypes = getattr(clbl, "arg_id_to_dtype", None) or {}
            args = tuple(
                self._resolve_call_arg(codegen_state, par, arg_dtypes.get(i))
                for i, par in enumerate(insn.expression.parameters)
            )
            return LIRKernelCall(callee=callee_name, args=args)

        raise NotImplementedError(
            f"Multi-output scalar CallInstruction {func_id!r} with "
            f"{len(insn.assignees)} assignees is not yet supported in LIRASTBuilder"
        )

    def _emit_kernel_call_insn(
        self,
        codegen_state: CodeGenerationState,
        insn: MultiAssignmentBase,
        clbl: Any,
        lir_callee: LIRKernel | None,
    ) -> LIRStmt | LIRBlock:
        """Emit an :class:`LIRKernelCall` for a ``loopy -> LIR`` or subkernel call."""
        arg_dtypes = getattr(clbl, "arg_id_to_dtype", None) or {}
        callee_name = (
            lir_callee.name
            if lir_callee is not None
            else (getattr(clbl, "name_in_target", None) or clbl.name)
        )

        # Drop any auto-threaded symbolic shape args appended by loopy's
        # infer_arg_descr (LIRKernel signature only expects its declared params).
        n_extra = int(getattr(clbl, "n_extra_shape_args", 0) or 0)
        raw_params = (
            insn.expression.parameters[:-n_extra]
            if n_extra > 0
            else insn.expression.parameters
        )

        # Build argument list: inputs from parameters, plus output buffer args if void.
        call_args: list[LIRExpr | str] = [
            self._resolve_call_arg(codegen_state, par, arg_dtypes.get(i))
            for i, par in enumerate(raw_params)
        ]

        returns_scalar = (
            lir_callee is not None and lir_callee.return_type is not None
        ) or (
            lir_callee is None
            and len(insn.assignees) == 1
            and not getattr(insn.assignees[0], "swept_inames", ())
        )

        if returns_scalar and len(insn.assignees) == 1:
            buf_name, indices, lhs_lir_dt, aspace, _ = self._resolve_assignee(
                codegen_state, insn.assignees[0]
            )
            ret_dt = (
                lir_callee.return_type
                if (lir_callee is not None and lir_callee.return_type is not None)
                else lhs_lir_dt
            )
            if not indices:
                # Direct assignment to scalar alloc.
                return LIRKernelCall(
                    callee=callee_name,
                    args=tuple(call_args),
                    result=buf_name,
                    result_dtype=ret_dt,
                    is_outlined_region=True,
                )
            # Scalar return stored into indexed array -> bind fresh let, then store.
            tmp_name = codegen_state.var_name_generator(f"_call_{callee_name}")
            return LIRBlock(
                [
                    LIRKernelCall(
                        callee=callee_name,
                        args=tuple(call_args),
                        result=tmp_name,
                        result_dtype=ret_dt,
                        is_outlined_region=True,
                    ),
                    LIRStore(
                        buffer=buf_name,
                        indices=indices,
                        value=coerce_expr(LIRVar(tmp_name, ret_dt), lhs_lir_dt),
                        address_space=aspace,
                    ),
                ]
            )

        # Void callee: append any SubArrayRef assignees as output buffer arguments.
        for a_idx, assignee in enumerate(insn.assignees):
            tgt_dt = arg_dtypes.get(-(a_idx + 1))
            call_args.append(self._resolve_call_arg(codegen_state, assignee, tgt_dt))

        # Reorder arguments if the LIRCalleeCallable recorded an explicit param order.
        arg_order = getattr(clbl, "param_order", None)
        if arg_order is not None:
            reordered: list[LIRExpr | str] = []
            in_count = len(insn.expression.parameters)
            for slot in arg_order:
                if slot >= 0:
                    reordered.append(call_args[slot])
                else:
                    reordered.append(call_args[in_count + (-slot - 1)])
            call_args = reordered

        return LIRKernelCall(
            callee=callee_name,
            args=tuple(call_args),
            is_outlined_region=True,
        )

    def emit_blank_line(self) -> LIRBlankLine:
        return LIRBlankLine()

    def emit_comment(self, s: str) -> LIRComment:
        return LIRComment(s)

    def emit_noop_with_comment(self, s: str) -> LIRComment:
        return LIRComment(f"noop: {s}")

    # }}}
