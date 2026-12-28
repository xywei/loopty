"""Subgroup / warp lane and ballot primitives across Python, C, OpenCL, and CUDA.

Provides 32-lane warp-cooperative primitives (:func:`subgroup_size`,
:func:`subgroup_lane_id`, :func:`subgroup_ballot`) that lower cleanly across:

- **CUDA**: ``threadIdx.x & 31`` and ``__ballot_sync(0xFFFFFFFFu, (int)(pred))``
- **OpenCL**: ``sub_group_ballot`` when ``cl_khr_subgroup_ballot`` is available
  with an automatic portable ``__local`` 32-lane barrier reduction fallback for
  OpenCL 1.2 / PoCL / devices without subgroup extensions
- **Native-C**: clean 32-lane scalar/SIMD bitmask emulation over ``lane in 0..31``
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Call, Var

from loopty.ir.expr import (
    CALL_TYPES,
    COMPARISON_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Term
from loopty.ir.visitor import walk_expr

__all__ = [
    "SUBGROUP_SIZE",
    "lower_subgroup_ops",
    "subgroup_ballot",
    "subgroup_lane_id",
    "subgroup_size",
    "uses_subgroup",
]

#: Fixed logical subgroup / warp width shared across all backends.
SUBGROUP_SIZE: int = 32


def subgroup_size() -> int:
    """Return the logical subgroup / warp width (``32``)."""
    return SUBGROUP_SIZE


def subgroup_lane_id(lane: Any = None) -> Any:
    """Return the calling thread's lane index in ``0..31`` (``int32``).

    When called with no arguments inside a ``@kernel``, lowers to
    ``threadIdx.x & 31`` on CUDA, ``get_local_id(0) & 31`` on OpenCL, and
    ``lane & 31`` on Native-C (and Python reference execution). When passed an
    explicit integer index ``lane``, returns ``cast(bit_and(lane, 31), np.int32)``.
    """
    if lane is not None:
        from loopty.math import bit_and, cast

        return cast(bit_and(lane, 31), np.int32)
    from loopty.ir.trace import current_tracer

    if current_tracer() is not None:
        return Call(Var("subgroup_lane_id"), ())
    return np.int32(0)


def subgroup_ballot(pred: Any) -> Any:
    """Return a 32-bit ``uint32`` bitmask with bit ``l`` set where lane ``l``'s
    ``pred`` is non-zero.

    Accepts either a scalar / symbolic predicate inside a ``@kernel`` or an
    iterable of up to 32 lane predicates in plain Python.
    """
    from loopty.ir.trace import current_tracer

    if current_tracer() is not None:
        from loopty.math import _holds_cells

        if _holds_cells(pred):
            raise TypeError(
                "subgroup_ballot takes a scalar predicate per lane, such as "
                "subgroup_ballot(flags[w, lane] != 0), not an array"
            )
        return Call(Var("subgroup_ballot"), (pred,))
    if isinstance(pred, Iterable) and not isinstance(
        pred, str | bytes | np.ndarray
    ):
        mask = 0
        for lane, val in enumerate(pred):
            if lane >= SUBGROUP_SIZE:
                break
            if bool(val):
                mask |= 1 << lane
        return np.uint32(mask)
    if isinstance(pred, np.ndarray) and pred.ndim > 0:
        flat = pred.reshape(-1)
        mask = 0
        for lane in range(min(SUBGROUP_SIZE, len(flat))):
            if bool(flat[lane]):
                mask |= 1 << lane
        return np.uint32(mask)
    return np.uint32(1 if bool(pred) else 0)


def _expr_uses_subgroup(expr: Any) -> bool:
    """Whether ``expr`` contains a ``subgroup_ballot`` or ``subgroup_lane_id`` call."""
    if expr is None:
        return False
    for node in walk_expr(expr):
        if (
            isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name in ("subgroup_ballot", "subgroup_lane_id")
        ):
            return True
    return False


def uses_subgroup(term: Term) -> bool:
    """Return True if any statement in ``term`` invokes subgroup lane/ballot ops."""
    for stmt in term.stmts:
        if (
            _expr_uses_subgroup(stmt.expr)
            or _expr_uses_subgroup(stmt.guard)
            or any(_expr_uses_subgroup(idx) for idx in stmt.assignee.indices)
        ):
            return True
    return False


# {{{ Loopy IR lowering pass for subgroup intrinsics


_SUBGROUP_IR_NAMES = frozenset(
    {"loopty_subgroup_lane_id", "loopty_subgroup_ballot"}
)


def _call_name(fn: Any) -> str | None:
    """Return the callable name from a pymbolic Variable or Loopy ResolvedFunction."""
    from loopy.symbolic import ResolvedFunction

    if isinstance(fn, ResolvedFunction):
        fn = fn.function
    if isinstance(fn, VAR_TYPES):
        return fn.name
    return None


def _expr_uses_subgroup_ir(expr: Any) -> bool:
    for node in walk_expr(expr):
        if (
            isinstance(node, CALL_TYPES)
            and _call_name(node.function) in _SUBGROUP_IR_NAMES
        ):
            return True
    return False


def _insn_uses_subgroup_ir(insn: Any) -> bool:
    if _expr_uses_subgroup_ir(getattr(insn, "assignee", None)):
        return True
    if _expr_uses_subgroup_ir(getattr(insn, "expression", None)):
        return True
    return any(_expr_uses_subgroup_ir(p) for p in getattr(insn, "predicates", ()))


def _predicate_cond(pred: Any) -> Any:
    """Convert ``pred`` to a boolean condition expression suitable for Loopy."""
    if isinstance(
        pred,
        COMPARISON_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES | LOGICAL_NOT_TYPES,
    ):
        return pred
    return prim.Comparison(pred, "!=", 0)


def _predicate_as_int32(pred: Any) -> Any:
    """Convert ``pred`` to an ``int32`` 0/1 expression for CUDA/OpenCL ballot."""
    return prim.If(_predicate_cond(pred), np.int32(1), np.int32(0))


def _as_isl(dom: Any) -> Any:
    """Unwrap a ``namedisl`` domain to its underlying ``islpy`` object."""
    if type(dom).__module__.split(".")[0] == "namedisl":
        return dom.as_isl()
    return dom


def _static_upper_bound(kernel: Any, iname: str) -> int | None:
    """Return the static integer extent of ``iname`` if constant, else ``None``."""
    try:
        dom = _as_isl(kernel.get_inames_domain(frozenset({iname})))
        pos = dom.get_var_dict()[iname][1]
        lo = dom.dim_min_val(pos)
        hi = dom.dim_max_val(pos)
        if lo.is_int() and hi.is_int() and lo.to_python() >= 0:
            return int(hi.to_python()) - int(lo.to_python()) + 1
    except Exception:  # noqa: BLE001 - symbolic or unbounded domain
        pass
    return None


def _pick_lane_iname(kernel: Any, within_inames: frozenset[str]) -> str | None:
    """Choose the subgroup lane iname for an instruction on CPU/untagged backends."""
    if not within_inames:
        return None
    # Preserve domain nesting order: outermost domains appear first.
    ordered: list[str] = []
    for raw_dom in kernel.domains:
        dom = _as_isl(raw_dom)
        for name in dom.get_var_names(isl.dim_type.set):
            if name in within_inames and name not in ordered:
                ordered.append(name)
    for name in sorted(within_inames):
        if name not in ordered:
            ordered.append(name)
    # Prefer an innermost loop whose static extent is exactly 32 (or <= 32).
    for name in reversed(ordered):
        ext = _static_upper_bound(kernel, name)
        if ext is not None and ext == SUBGROUP_SIZE:
            return name
    for name in reversed(ordered):
        ext = _static_upper_bound(kernel, name)
        if ext is not None and 1 <= ext <= SUBGROUP_SIZE:
            return name
    return ordered[-1]


def _make_subgroup_replacer(lane_expr: Any, ballot_handler: Any) -> Any:
    """Build a Loopy mapper rewriting ``loopty_subgroup_*`` calls."""
    from loopy.symbolic import IdentityMapper

    class _SubgroupReplacer(IdentityMapper):
        def map_call(self, expr: Any) -> Any:
            name = _call_name(expr.function)
            if name == "loopty_subgroup_lane_id" and not expr.parameters:
                return lane_expr
            if name == "loopty_subgroup_ballot" and len(expr.parameters) == 1:
                arg = self.rec(expr.parameters[0])
                return ballot_handler(arg)
            return super().map_call(expr)

    return _SubgroupReplacer()


def lower_subgroup_ops(kernel: Any) -> Any:
    """Lower ``loopty_subgroup_lane_id`` / ``loopty_subgroup_ballot`` on ``kernel``.

    Runs inside ``_ReadDeclining.preprocess`` after schedule tags (``l.0``,
    ``g.0``, splits, etc.) are finalized:
    - CUDA with ``l.0``: lowers to ``__ballot_sync`` / ``threadIdx.x & 31``.
    - OpenCL with ``l.0``: lowers to ``sub_group_ballot`` (when available) with
      portable ``__local`` 32-lane barrier reduction fallback and
      ``get_local_id(0) & 31``.
    - Native-C (or untagged OpenCL/CUDA): splits any lane axis wider than 32
      into 32-lane chunks and lowers each ballot to a 32-lane bitmask
      accumulation loop before its consumer.
    """
    import loopy as lp
    from loopy.kernel.data import AddressSpace, LocalInameTag, TemporaryVariable
    from loopy.symbolic import TypeCast, get_dependencies
    from loopy.target.cuda import CudaTarget
    from loopy.target.opencl import OpenCLTarget
    from loopy.types import NumpyType

    if not any(_insn_uses_subgroup_ir(insn) for insn in kernel.instructions):
        return kernel

    is_cuda = isinstance(kernel.target, CudaTarget)
    is_opencl = isinstance(kernel.target, OpenCLTarget)

    def _has_local0(within_inames: frozenset[str]) -> bool:
        return any(
            isinstance(tag, LocalInameTag) and tag.axis == 0
            for iname in within_inames
            if iname in kernel.inames
            for tag in kernel.inames[iname].tags
        )

    # First, on CPU / untagged GPU paths, ensure any lane axis with extent > 32
    # (or symbolic extent) is split into 32-lane subgroup chunks so the 32-bit
    # mask matches GPU warp partitioning even for arbitrary N.
    split_map: dict[str, str] = {}
    to_split: list[str] = []
    for insn in kernel.instructions:
        if not _insn_uses_subgroup_ir(insn):
            continue
        if (is_cuda or is_opencl) and _has_local0(insn.within_inames):
            continue
        lane = _pick_lane_iname(kernel, insn.within_inames)
        if lane is None or lane in to_split:
            continue
        ext = _static_upper_bound(kernel, lane)
        if ext is None or ext > SUBGROUP_SIZE:
            to_split.append(lane)

    for lane in to_split:
        outer = f"{lane}_sg_outer"
        inner = f"{lane}_sg_lane"
        existing = set(kernel.all_inames())
        suffix = 0
        while outer in existing or inner in existing:
            suffix += 1
            outer = f"{lane}_sg_outer_{suffix}"
            inner = f"{lane}_sg_lane_{suffix}"
        kernel = lp.split_iname(
            kernel,
            lane,
            SUBGROUP_SIZE,
            outer_iname=outer,
            inner_iname=inner,
            slabs=(0, 0),
        )
        split_map[lane] = inner

    new_instructions: list[Any] = []
    new_temps: dict[str, Any] = dict(kernel.temporary_variables)
    taken_names = set(kernel.all_variable_names())
    taken_ids = {insn.id for insn in kernel.instructions}
    dup_acc_tasks: list[tuple[str, str]] = []
    mask_counter = 0

    def _fresh_var(prefix: str) -> str:
        nonlocal mask_counter
        while True:
            cand = f"{prefix}_{mask_counter}"
            mask_counter += 1
            if cand not in taken_names:
                taken_names.add(cand)
                return cand

    def _fresh_id(prefix: str) -> str:
        idx = 0
        while True:
            cand = f"{prefix}_{idx}"
            idx += 1
            if cand not in taken_ids:
                taken_ids.add(cand)
                return cand

    for insn in kernel.instructions:
        if not _insn_uses_subgroup_ir(insn):
            new_instructions.append(insn)
            continue

        if (is_cuda or is_opencl) and _has_local0(insn.within_inames):
            # Already resolved to loopty_subgroup_lane_id / loopty_subgroup_ballot;
            # keep resolved functions intact and normalize ballot predicates to int32.
            from loopy.symbolic import IdentityMapper

            class _NormalizePred(IdentityMapper):
                def map_call(self, expr: Any) -> Any:
                    if _call_name(expr.function) == "loopty_subgroup_ballot" and len(
                        expr.parameters
                    ) == 1:
                        return prim.Call(
                            expr.function,
                            (_predicate_as_int32(self.rec(expr.parameters[0])),),
                        )
                    return super().map_call(expr)

            norm = _NormalizePred()
            copy_kwargs: dict[str, Any] = {
                "expression": norm(insn.expression),
                "predicates": frozenset(norm(p) for p in insn.predicates),
            }
            if hasattr(insn, "assignee"):
                copy_kwargs["assignee"] = norm(insn.assignee)
            new_instructions.append(insn.copy(**copy_kwargs))
            continue

        # Native-C (or untagged sequential GPU) 32-lane emulation.
        lane_iname = _pick_lane_iname(kernel, insn.within_inames)
        if lane_iname is None:
            zero_lane: Any = np.int32(0)
            replacer = _make_subgroup_replacer(
                zero_lane,
                lambda pred: prim.If(
                    _predicate_cond(pred), np.uint32(1), np.uint32(0)
                ),
            )
            copy_kwargs = {
                "expression": replacer(insn.expression),
                "predicates": frozenset(replacer(p) for p in insn.predicates),
            }
            if hasattr(insn, "assignee"):
                copy_kwargs["assignee"] = replacer(insn.assignee)
            new_instructions.append(insn.copy(**copy_kwargs))
            continue

        lane_name: str = lane_iname
        lane_var = prim.Variable(lane_name)
        lane_expr: Any = TypeCast(
            NumpyType(np.int32), prim.BitwiseAnd((lane_var, 31))
        )
        lane_bit = prim.LeftShift(
            np.uint32(1),
            TypeCast(NumpyType(np.uint32), prim.BitwiseAnd((lane_var, 31))),
        )
        outer_inames = insn.within_inames - frozenset({lane_name})
        outer_preds = frozenset(
            p for p in insn.predicates if lane_name not in get_dependencies(p)
        )
        added_dep_ids: list[str] = []

        def _make_cpu_ballot(
            pred: Any,
            *,
            _insn: Any = insn,
            _lane_iname: str = lane_name,
            _outer_inames: frozenset[str] = outer_inames,
            _outer_preds: frozenset[Any] = outer_preds,
            _lane_bit: Any = lane_bit,
            _added: list[str] = added_dep_ids,
        ) -> prim.Variable:
            mask_name = _fresh_var("_loopty_sg_mask")
            new_temps[mask_name] = TemporaryVariable(
                mask_name,
                NumpyType(np.uint32),
                shape=(),
                address_space=AddressSpace.PRIVATE,
            )
            init_id = _fresh_id(f"{_insn.id}_sg_init")
            acc_id = _fresh_id(f"{_insn.id}_sg_acc")
            init_insn = lp.Assignment(
                prim.Variable(mask_name),
                np.uint32(0),
                id=init_id,
                within_inames=_outer_inames,
                predicates=_outer_preds,
                depends_on=_insn.depends_on,
                depends_on_is_final=True,
            )
            acc_insn = lp.Assignment(
                prim.Variable(mask_name),
                prim.BitwiseOr((prim.Variable(mask_name), _lane_bit)),
                id=acc_id,
                within_inames=_insn.within_inames,
                predicates=_insn.predicates | frozenset({_predicate_cond(pred)}),
                depends_on=frozenset({init_id}),
                depends_on_is_final=True,
            )
            new_instructions.append(init_insn)
            new_instructions.append(acc_insn)
            dup_acc_tasks.append((_lane_iname, acc_id))
            _added.append(acc_id)
            return prim.Variable(mask_name)

        replacer = _make_subgroup_replacer(lane_expr, _make_cpu_ballot)
        new_expr = replacer(insn.expression)
        new_preds = frozenset(replacer(p) for p in insn.predicates)
        new_deps = insn.depends_on | frozenset(added_dep_ids)
        copy_kwargs = {
            "expression": new_expr,
            "predicates": new_preds,
            "depends_on": new_deps,
        }
        if hasattr(insn, "assignee"):
            copy_kwargs["assignee"] = replacer(insn.assignee)
        new_instructions.append(insn.copy(**copy_kwargs))

    out_kernel = kernel.copy(
        instructions=new_instructions,
        temporary_variables=new_temps,
    )
    # Give each ballot accumulation its own duplicated lane iname so Loopy
    # finishes the 32-lane mask pass completely before the consumer loop reads it.
    if dup_acc_tasks:
        existing_inames = set(out_kernel.all_inames())
        dup_counter = 0
        for lane_iname, acc_id in dup_acc_tasks:
            while True:
                sg_lane = f"{lane_iname}_sg_{dup_counter}"
                dup_counter += 1
                if sg_lane not in existing_inames:
                    existing_inames.add(sg_lane)
                    break
            out_kernel = lp.duplicate_inames(
                out_kernel,
                lane_iname,
                within=f"id:{acc_id}",
                new_inames=[sg_lane],
            )
    return out_kernel


# }}}
