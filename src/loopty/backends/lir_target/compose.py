# SPDX-License-Identifier: MIT
"""``loopy -> LIRTarget`` lowering and arbitrary-depth ``loopy <-> LIR`` composition.

Provides:
- :func:`lower_loopy_to_lir` and :func:`lower_loopy_to_lir_unit`: lower a
  ``loopy.TranslationUnit``, ``loopy.LoopKernel``, Loopty ``Schedule``, or
  ``@kernel`` directly through ``loopy.generate_code_v2`` + :class:`LIRTarget`
  into verified :class:`~loopty.ir.lir.LIRKernel` AST nodes.
- :class:`LIRCalleeCallable` & :func:`register_lir_callee`: ``loopy -> LIR``
  bridge letting an outer ``loopy``-scheduled parallel loop invoke an inner
  non-polyhedral :class:`LIRKernel` (e.g., per-panel ``while`` Newton solver or
  CSR gather helper, which may itself call an inner ``loopy``-lowered kernel!).
- :func:`compose_lir_dag` & :func:`lower_affine_regions_via_loopy`:
  ``LIR -> loopy`` bridge lowering polyhedral callees or :class:`LIRAffineRegion`
  blocks via ``loopy -> LIRTarget`` and bundling the entire arbitrary-depth DAG
  into a single :class:`LIRLoweredUnit` / single ``loopty.aot`` binary.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from constantdict import constantdict

from loopty.backends.lir_emitters import LIRVerificationError
from loopty.backends.lir_target.ast_builder import LIRCollection, LIRFunctionDef
from loopty.backends.lir_target.tags import (
    IntrinsicSpec,
    LooptyOmpSimdTag,
    LooptyOmpTag,
    LooptySimdTag,
    LooptyUnrollTag,
    normalize_intrinsics,
)
from loopty.backends.lir_target.target import LIRTarget
from loopty.ir.lir import (
    LIRAffineRegion,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRWhile,
    emit_c,
    verify_lir,
)
from loopty.ir.lir_schedule import LIRSchedule

if TYPE_CHECKING:
    import loopy as lp

    from loopty.backends.aot import AOTBuildArtifact

__all__ = [
    "LIRCalleeCallable",
    "LIRLoweredUnit",
    "compose_lir_dag",
    "lower_affine_regions_via_loopy",
    "lower_loopy_to_lir",
    "lower_loopy_to_lir_unit",
    "register_lir_callee",
]


# ---------------------------------------------------------------------------
# Helpers: LIRType -> loopy dtype & Topological Callee Ordering
# ---------------------------------------------------------------------------

_LIR_SCALAR_TO_NP: dict[str, Any] = {
    "f32": np.float32,
    "f64": np.float64,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
    "bool": np.bool_,
    "complex64": np.complex64,
    "complex128": np.complex128,
}

_REDUNDANT_STD_INCLUDES: frozenset[str] = frozenset(
    {
        "#include <stdint.h>",
        "#include <stdbool.h>",
        "#include <math.h>",
        "#include <limits.h>",
        "#include <stdlib.h>",
        "#include <stddef.h>",
    }
)


def _lir_type_to_loopy(dt: LIRType) -> Any:
    from loopy.types import to_loopy_type

    return to_loopy_type(np.dtype(_LIR_SCALAR_TO_NP[dt.scalar]))


def _filter_custom_preambles(
    raw_preambles: Sequence[tuple[Any, str]],
) -> tuple[tuple[str, str], ...]:
    """Deduplicate preambles and drop std headers ``emit_c`` already emits."""
    seen_keys: set[str] = set()
    seen_bodies: set[str] = set()
    out: list[tuple[str, str]] = []
    for key, code in sorted(raw_preambles, key=lambda kv: str(kv[0])):
        skey = str(key)
        lines = [
            ln
            for ln in code.strip().splitlines()
            if ln.strip() and ln.strip() not in _REDUNDANT_STD_INCLUDES
        ]
        cleaned = "\n".join(lines).strip()
        if not cleaned:
            continue
        if skey in seen_keys or cleaned in seen_bodies:
            continue
        seen_keys.add(skey)
        seen_bodies.add(cleaned)
        out.append((skey, cleaned))
    return tuple(out)


def _collect_called_names(kernel: LIRKernel) -> set[str]:
    """Return all callee names referenced via ``LIRKernelCall`` or ``LIRCall``."""
    called: set[str] = set()

    def walk_expr(expr: LIRExpr) -> None:
        if isinstance(expr, LIRCall):
            called.add(expr.func)
            for a in expr.args:
                walk_expr(a)
        elif isinstance(expr, LIRUnary):
            walk_expr(expr.operand)
        elif isinstance(expr, LIRBinary):
            walk_expr(expr.left)
            walk_expr(expr.right)
        elif isinstance(expr, LIRSelect):
            walk_expr(expr.cond)
            walk_expr(expr.then_val)
            walk_expr(expr.else_val)
        elif isinstance(expr, LIRLoad):
            for idx in expr.indices:
                walk_expr(idx)
        elif isinstance(expr, LIRCast):
            walk_expr(expr.expr)

    def walk_stmts(stmts: Sequence[LIRStmt]) -> None:
        for st in stmts:
            if isinstance(st, LIRKernelCall):
                called.add(st.callee)
                for a in st.args:
                    if isinstance(a, LIRBufferSlice):
                        walk_expr(a.offset)
                        for ix in a.indices:
                            walk_expr(ix)
                        for ex in a.extent:
                            walk_expr(ex)
                    elif not isinstance(a, str):
                        walk_expr(a)
            elif isinstance(st, LIRStore):
                for idx in st.indices:
                    walk_expr(idx)
                walk_expr(st.value)
            elif isinstance(st, LIRLet):
                walk_expr(st.value)
            elif isinstance(st, LIRFor):
                walk_expr(st.start)
                walk_expr(st.stop)
                walk_expr(st.step)
                walk_stmts(st.body)
            elif isinstance(st, LIRWhile):
                walk_expr(st.cond)
                walk_stmts(st.body)
            elif isinstance(st, LIRIf):
                walk_expr(st.cond)
                walk_stmts(st.then_body)
                walk_stmts(st.else_body)
            elif isinstance(st, LIRAffineRegion):
                walk_stmts(st.body)
            elif isinstance(st, LIRReturn):
                if st.value is not None:
                    walk_expr(st.value)

    walk_stmts(kernel.body)
    return called


def _toposort_callees(
    entry: LIRKernel,
    callees: Sequence[LIRKernel],
) -> tuple[LIRKernel, ...]:
    """Order ``callees`` bottom-up (innermost callee first) so C99 defs precede uses."""
    by_name: dict[str, LIRKernel] = {}
    for c in callees:
        if c.name != entry.name and c.name not in by_name:
            by_name[c.name] = c

    ordered: list[LIRKernel] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def dfs(name: str) -> None:
        if name in visited or name not in by_name:
            return
        if name in visiting:
            raise ValueError(f"Cyclic callee dependency involving {name!r}")
        visiting.add(name)
        knl = by_name[name]
        for dep in sorted(_collect_called_names(knl)):
            if dep in by_name:
                dfs(dep)
        visiting.remove(name)
        visited.add(name)
        ordered.append(knl)

    for dep in sorted(_collect_called_names(entry)):
        if dep in by_name:
            dfs(dep)
    for name in by_name:
        dfs(name)

    return tuple(ordered)


# ---------------------------------------------------------------------------
# LIRLoweredUnit: Unified Output Container for Multi-Layer DAGs & AOT
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LIRLoweredUnit:
    """Self-contained verified LIR unit (entrypoint + callees + preambles)."""

    kernel: LIRKernel
    callees: tuple[LIRKernel, ...] = ()
    preambles: tuple[tuple[str, str], ...] = ()
    metadata: Mapping[str, Any] = constantdict()

    def verify(self) -> list[str]:
        """Run :func:`~loopty.ir.lir.verify_lir` on the entrypoint and every callee."""
        errs: list[str] = []
        for c in self.callees:
            for e in verify_lir(c):
                errs.append(f"[callee {c.name}] {e}")
        errs.extend(verify_lir(self.kernel))
        return errs

    def emit_c(
        self,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
    ) -> str:
        """Emit standalone C99 with custom preambles and ``static`` callees."""
        base_c = emit_c(
            self.kernel,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            callees=self.callees,
            emit_callee_defs=bool(self.callees),
        )
        if not self.preambles:
            return base_c

        preamble_block = "\n\n".join(code for _key, code in self.preambles)
        anchor = "#include <stdlib.h>\n"
        if anchor in base_c:
            return base_c.replace(
                anchor,
                f"{anchor}\n/* Loopty LIRTarget preambles */\n{preamble_block}\n",
                1,
            )
        return f"{preamble_block}\n\n{base_c}"

    def to_lir_schedule(self) -> LIRSchedule:
        """Wrap ``kernel`` + ``callees`` in an :class:`LIRSchedule`."""
        return LIRSchedule(self.kernel, _callees=self.callees)

    def build_library(
        self,
        output_dir: str | Path,
        *,
        name: str,
        target: Literal["c", "wasm"] = "c",
        openmp: bool = True,
        opt_level: int = 3,
        march_native: bool = True,
        verify_readback: bool | Literal["strict"] = False,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        build_shared: bool = True,
        build_static: bool = False,
        extra_flags: Sequence[str] = (),
        explicit_cc: str | None = None,
    ) -> AOTBuildArtifact:
        """Compile this entire multi-layer unit into ONE ``loopty.aot`` binary."""
        from loopty.backends.aot import AOTKernelSpec, build_library

        sched = self.to_lir_schedule()
        if self.preambles:
            source: Any = AOTKernelSpec(
                source=sched,
                name=self.kernel.name,
                c_source_override=self.emit_c(
                    openmp=openmp,
                    simd=simd,
                    unroll_pragmas=unroll_pragmas,
                    restrict=restrict,
                ),
                verify_readback=verify_readback,
            )
        else:
            source = sched

        return build_library(
            source,
            output_dir,
            name=name,
            target=target,
            openmp=openmp,
            opt_level=opt_level,
            march_native=march_native,
            verify_readback=verify_readback,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            build_shared=build_shared,
            build_static=build_static,
            extra_flags=extra_flags,
            explicit_cc=explicit_cc,
        )


# ---------------------------------------------------------------------------
# LIRCalleeCallable: loopy -> LIR Bridge (Picklable ScalarCallable Subclass)
# ---------------------------------------------------------------------------


def _infer_callee_slot_maps(
    lir_kernel: LIRKernel,
    output_params: Sequence[str] | None = None,
) -> tuple[dict[int, LIRType], tuple[int, ...]]:
    """Compute ``(slot_to_lir_type, param_order)`` for a ``LIRKernel`` callee.

    - Scalar-returning ``LIRKernel`` (``return_type is not None``):
      all parameters are input slots ``0, 1, ...`` and return slot is ``-1``.
    - Void ``LIRKernel`` (``return_type is None``):
      parameters in ``output_params`` (or non-readonly buffers by default) are
      output slots ``-1, -2, ...``; remaining parameters are input slots ``0, 1, ...``.
      ``param_order`` records the slot ID for each parameter in ``lir_kernel.params``
      so call arguments are emitted in the callee's exact C signature order.
    """
    slot_to_ty: dict[int, LIRType] = {}
    if lir_kernel.return_type is not None:
        param_order: list[int] = []
        for idx, p in enumerate(lir_kernel.params):
            slot_to_ty[idx] = p.dtype
            param_order.append(idx)
        slot_to_ty[-1] = lir_kernel.return_type
        return slot_to_ty, tuple(param_order)

    out_set = (
        set(output_params)
        if output_params is not None
        else {p.name for p in lir_kernel.params if p.is_buffer and not p.readonly}
    )
    in_slot = 0
    out_slot = -1
    param_order = []
    for p in lir_kernel.params:
        if p.name in out_set:
            slot_to_ty[out_slot] = p.dtype
            param_order.append(out_slot)
            out_slot -= 1
        else:
            slot_to_ty[in_slot] = p.dtype
            param_order.append(in_slot)
            in_slot += 1
    return slot_to_ty, tuple(param_order)


def _make_lir_callee_callable_class() -> type:
    from loopy.kernel.function_interface import ScalarCallable, ValueArgDescriptor

    @dataclass(frozen=True, init=False)
    class _LIRCalleeCallable(ScalarCallable):
        lir_kernel: LIRKernel
        nested_callees: tuple[LIRKernel, ...]
        nested_preambles: tuple[tuple[str, str], ...]
        param_order: tuple[int, ...]
        output_params: tuple[str, ...] | None
        n_extra_shape_args: int

        def __init__(
            self,
            lir_kernel: LIRKernel,
            *,
            name: str | None = None,
            nested_callees: Sequence[LIRKernel] = (),
            nested_preambles: Sequence[tuple[str, str]] = (),
            output_params: Sequence[str] | None = None,
            param_order: tuple[int, ...] | None = None,
            n_extra_shape_args: int = 0,
            arg_id_to_dtype: Mapping[int | str, Any] | None = None,
            arg_id_to_descr: Mapping[int | str, Any] | None = None,
            name_in_target: str | None = None,
        ) -> None:
            slot_to_lir, inferred_order = _infer_callee_slot_maps(
                lir_kernel, output_params=output_params
            )
            if arg_id_to_dtype is None:
                arg_id_to_dtype = constantdict(
                    {slot: _lir_type_to_loopy(dt) for slot, dt in slot_to_lir.items()}
                )
            else:
                arg_id_to_dtype = constantdict(arg_id_to_dtype)
            if arg_id_to_descr is not None:
                arg_id_to_descr = constantdict(arg_id_to_descr)

            super().__init__(
                name=name or lir_kernel.name,
                arg_id_to_dtype=arg_id_to_dtype,
                arg_id_to_descr=arg_id_to_descr,
                name_in_target=name_in_target or lir_kernel.name,
            )
            object.__setattr__(self, "lir_kernel", lir_kernel)
            object.__setattr__(self, "nested_callees", tuple(nested_callees))
            object.__setattr__(self, "nested_preambles", tuple(nested_preambles))
            object.__setattr__(
                self,
                "param_order",
                param_order if param_order is not None else inferred_order,
            )
            object.__setattr__(
                self,
                "output_params",
                tuple(output_params) if output_params is not None else None,
            )
            object.__setattr__(self, "n_extra_shape_args", int(n_extra_shape_args))

        def copy(self, **kwargs: Any) -> _LIRCalleeCallable:
            return replace(self, **kwargs)

        def with_types(
            self,
            arg_id_to_dtype: Mapping[int | str, Any],
            clbl_inf_ctx: Any,
        ) -> tuple[_LIRCalleeCallable, Any]:
            slot_to_lir, _ = _infer_callee_slot_maps(
                self.lir_kernel, output_params=self.output_params
            )
            merged = dict(arg_id_to_dtype)
            for slot, dt in slot_to_lir.items():
                merged[slot] = _lir_type_to_loopy(dt)
            return self.copy(arg_id_to_dtype=constantdict(merged)), clbl_inf_ctx

        def with_descrs(
            self,
            arg_id_to_descr: Mapping[int, Any],
            clbl_inf_ctx: Any,
        ) -> tuple[_LIRCalleeCallable, Any]:
            descrs = dict(arg_id_to_descr)
            if self.lir_kernel.return_type is not None:
                descrs.setdefault(-1, ValueArgDescriptor())
            return self.copy(arg_id_to_descr=constantdict(descrs)), clbl_inf_ctx

        def with_added_arg(
            self, arg_dtype: Any, arg_descr: Any
        ) -> tuple[_LIRCalleeCallable, str]:
            # Support symbolic SubArrayRef shape dependencies threaded by loopy.
            cur_dtypes = (
                dict(self.arg_id_to_dtype) if self.arg_id_to_dtype is not None else {}
            )
            cur_descrs = (
                dict(self.arg_id_to_descr) if self.arg_id_to_descr is not None else {}
            )
            pos_keys = [k for k in cur_dtypes if isinstance(k, int) and k >= 0]
            next_slot = (max(pos_keys) + 1) if pos_keys else 0
            cur_dtypes[next_slot] = arg_dtype
            cur_descrs[next_slot] = arg_descr
            extra_idx = self.n_extra_shape_args
            updated = self.copy(
                arg_id_to_dtype=constantdict(cur_dtypes),
                arg_id_to_descr=constantdict(cur_descrs),
                n_extra_shape_args=extra_idx + 1,
            )
            return updated, f"_lpy_shape_arg_{extra_idx}"

        def generate_preambles(self, target: Any) -> Any:
            del target
            yield from self.nested_preambles

        def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
            return (
                _reconstruct_lir_callee_callable,
                (
                    self.lir_kernel,
                    self.name,
                    self.nested_callees,
                    self.nested_preambles,
                    self.output_params,
                    self.param_order,
                    self.n_extra_shape_args,
                    (
                        dict(self.arg_id_to_dtype)
                        if self.arg_id_to_dtype is not None
                        else None
                    ),
                    (
                        dict(self.arg_id_to_descr)
                        if self.arg_id_to_descr is not None
                        else None
                    ),
                    self.name_in_target,
                ),
            )

    return _LIRCalleeCallable


_LIR_CALLEE_CLS: type | None = None


def _get_lir_callee_cls() -> type:
    global _LIR_CALLEE_CLS
    if _LIR_CALLEE_CLS is None:
        _LIR_CALLEE_CLS = _make_lir_callee_callable_class()
    return _LIR_CALLEE_CLS


def _reconstruct_lir_callee_callable(
    lir_kernel: LIRKernel,
    name: str,
    nested_callees: tuple[LIRKernel, ...],
    nested_preambles: tuple[tuple[str, str], ...],
    output_params: tuple[str, ...] | None,
    param_order: tuple[int, ...] | None,
    n_extra_shape_args: int,
    arg_id_to_dtype: Mapping[int | str, Any] | None,
    arg_id_to_descr: Mapping[int | str, Any] | None,
    name_in_target: str | None,
) -> Any:
    return _get_lir_callee_cls()(
        lir_kernel,
        name=name,
        nested_callees=nested_callees,
        nested_preambles=nested_preambles,
        output_params=output_params,
        param_order=param_order,
        n_extra_shape_args=n_extra_shape_args,
        arg_id_to_dtype=arg_id_to_dtype,
        arg_id_to_descr=arg_id_to_descr,
        name_in_target=name_in_target,
    )


def LIRCalleeCallable(
    callee: LIRKernel | LIRLoweredUnit,
    *,
    name: str | None = None,
    nested_callees: Sequence[LIRKernel] = (),
    nested_preambles: Sequence[tuple[str, str]] = (),
    output_params: Sequence[str] | None = None,
) -> Any:
    """Wrap an :class:`LIRKernel` or :class:`LIRLoweredUnit` for ``loopy -> LIR``."""
    if isinstance(callee, LIRLoweredUnit):
        knl = callee.kernel
        all_nested = (*callee.callees, *nested_callees)
        all_preambles = (*callee.preambles, *nested_preambles)
    elif isinstance(callee, LIRKernel):
        knl = callee
        all_nested = tuple(nested_callees)
        all_preambles = tuple(nested_preambles)
    else:
        raise TypeError(
            f"LIRCalleeCallable expects LIRKernel or LIRLoweredUnit, "
            f"got {type(callee).__name__}"
        )
    return _get_lir_callee_cls()(
        knl,
        name=name,
        nested_callees=all_nested,
        nested_preambles=all_preambles,
        output_params=output_params,
    )


def register_lir_callee(
    t_unit: lp.TranslationUnit,
    callee: LIRKernel | LIRLoweredUnit,
    *,
    name: str | None = None,
    nested_callees: Sequence[LIRKernel] = (),
    output_params: Sequence[str] | None = None,
    redefining_not_ok: bool = False,
) -> tuple[lp.TranslationUnit, Any]:
    """Register an inner :class:`LIRKernel` on ``t_unit`` for ``loopy -> LIR``.

    Returns ``(updated_t_unit, lir_callee_callable)``.
    """
    import loopy as lp

    clbl = LIRCalleeCallable(
        callee,
        name=name,
        nested_callees=nested_callees,
        output_params=output_params,
    )
    updated = lp.register_callable(
        t_unit,
        clbl.name,
        clbl,
        redefining_not_ok=redefining_not_ok,
    )
    return updated, clbl


# ---------------------------------------------------------------------------
# Core Lowering Entrypoints: lower_loopy_to_lir_unit & lower_loopy_to_lir
# ---------------------------------------------------------------------------


def _infer_iname_unroll_factor(entry: Any, iname: str, default: int = 4) -> int:
    """Infer a constant trip-count bound for ``iname`` from ISL domains."""
    try:
        from loopty.verify.named import as_isl

        bounds = entry.get_iname_bounds(iname)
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


def _upgrade_schedule_t_unit_for_lir(
    tu: lp.TranslationUnit, schedule: Any
) -> lp.TranslationUnit:
    """Normalize a Loopty ``Schedule``'s ``TranslationUnit`` for ``LIRTarget``:

    1. Promote ``index_dtype`` and implicit size ``ValueArg``s to ``int64``.
    2. Forward ``Schedule`` tags (``threads``/``lanes``/``unr``/``unroll:N``) as
       Loopty custom tags, converting ``UnrollTag`` -> ``LooptyUnrollTag(factor)``
       so structured ``LIRFor(..., unroll=factor)`` loops are preserved for C99
       unroll pragmas and downstream LIR register-accumulator promotion.
    """
    from loopy.kernel.array import ArrayBase
    from loopy.kernel.data import UnrollTag, ValueArg
    from loopy.types import to_loopy_type

    from loopty.backends.lir_target._compose_shapes import (
        restore_c_contiguous_loopy_arg,
    )

    entry = tu.default_entrypoint
    term = getattr(schedule, "_term", None)
    term_sizes = frozenset(getattr(term, "sizes", ()) or ())
    term_param_types = dict(getattr(term, "params", ()) or ())
    sched_layouts = getattr(schedule, "_layouts", None) or {}

    # 1. Promote index_dtype & implicit size ValueArgs to int64, and restore
    #    known C-contiguous shapes (and `stride:auto` tags) from Term on
    #    ArrayArgs whose shape loopy left unknown.
    i64_lp = to_loopy_type(np.int64)
    existing_arg_names = {a.name for a in entry.args}
    extra_value_args: list[Any] = []
    new_args = []
    args_changed = False
    for arg in entry.args:
        if (
            isinstance(arg, ValueArg)
            and arg.name in term_sizes
            and arg.name not in term_param_types
            and arg.dtype != i64_lp
        ):
            new_args.append(arg.copy(dtype=i64_lp))
            args_changed = True
        elif isinstance(arg, ArrayBase):
            restored = restore_c_contiguous_loopy_arg(
                arg,
                term_param_types.get(arg.name),
                sched_layouts=sched_layouts,
                i64_lp=i64_lp,
                existing_arg_names=existing_arg_names,
                term_axis_to_lir=_term_axis_expr_to_lir,
                collect_lir_vars=_collect_lir_expr_vars,
            )
            if restored is not None:
                cand, extras = restored
                new_args.append(cand)
                extra_value_args.extend(extras)
                args_changed = True
                continue
            new_args.append(arg)
        else:
            new_args.append(arg)
    if extra_value_args:
        new_args.extend(extra_value_args)
    if entry.index_dtype != i64_lp or args_changed:
        entry = entry.copy(index_dtype=i64_lp, args=new_args)
        tu = tu.with_kernel(entry)

    # 2. Convert UnrollTag -> LooptyUnrollTag and forward Schedule tags.
    sched_tags = dict(getattr(schedule, "tags", {}) or {})
    new_inames = dict(entry.inames)
    inames_changed = False
    for iname, iname_obj in entry.inames.items():
        existing = frozenset(iname_obj.tags)
        tag_val = sched_tags.get(iname)
        updated = set(existing)
        has_unroll_tag = any(isinstance(t, UnrollTag) for t in existing)

        if tag_val in ("threads", "parallel", "omp") and not any(
            isinstance(t, LooptyOmpTag) for t in existing
        ):
            updated.add(LooptyOmpTag())
        elif (
            isinstance(tag_val, str)
            and tag_val.startswith("threads:")
            and not any(isinstance(t, LooptyOmpTag) for t in existing)
        ):
            parts = tag_val.split(":")
            if len(parts) in (2, 3) and parts[1] in (
                "static",
                "dynamic",
                "guided",
                "worksteal",
            ):
                chunk_v = (
                    int(parts[2])
                    if len(parts) == 3 and parts[2].isdigit()
                    else None
                )
                updated.add(LooptyOmpTag(schedule=parts[1], chunk=chunk_v))
        elif tag_val == "omp_simd" and not any(
            isinstance(t, LooptyOmpSimdTag) for t in existing
        ):
            width = _infer_iname_unroll_factor(entry, iname, default=4)
            updated.add(LooptyOmpSimdTag(width))
        elif tag_val in ("c_vec", "lanes", "simd", "vectorize", "vec") and not any(
            isinstance(t, LooptySimdTag) for t in existing
        ):
            width = _infer_iname_unroll_factor(entry, iname, default=4)
            updated.add(LooptySimdTag(width))

        if has_unroll_tag or tag_val == "unr" or (
            isinstance(tag_val, str) and tag_val.startswith("unroll:")
        ):
            updated = {t for t in updated if not isinstance(t, UnrollTag)}
            if not any(isinstance(t, LooptyUnrollTag) for t in updated):
                if isinstance(tag_val, str) and tag_val.startswith("unroll:"):
                    factor = int(tag_val.split(":", 1)[1])
                else:
                    factor = _infer_iname_unroll_factor(entry, iname, default=4)
                updated.add(LooptyUnrollTag(factor))

        if updated != existing:
            new_inames[iname] = iname_obj.copy(tags=frozenset(updated))
            inames_changed = True

    if inames_changed:
        tu = tu.with_kernel(entry.copy(inames=constantdict(new_inames)))

    return tu


def _rename_buffer_in_kernel(
    kernel: LIRKernel, mapping: Mapping[str, str]
) -> LIRKernel:
    """Alpha-rename local buffer names (e.g. ``b_panel_window`` -> ``b_panel``)."""
    if not mapping:
        return kernel

    from loopty.ir.lir import LIRAlloc, LIRAtomic

    def rw_expr(expr: LIRExpr) -> LIRExpr:
        if isinstance(expr, LIRLoad):
            return LIRLoad(
                mapping.get(expr.buffer, expr.buffer),
                tuple(rw_expr(ix) for ix in expr.indices),
                expr.dtype,
                expr.address_space,
            )
        if isinstance(expr, LIRUnary):
            return LIRUnary(expr.op, rw_expr(expr.operand), expr.dtype)
        if isinstance(expr, LIRBinary):
            return LIRBinary(
                expr.op, rw_expr(expr.left), rw_expr(expr.right), expr.dtype
            )
        if isinstance(expr, LIRSelect):
            return LIRSelect(
                rw_expr(expr.cond),
                rw_expr(expr.then_val),
                rw_expr(expr.else_val),
                expr.dtype,
            )
        if isinstance(expr, LIRCall):
            return LIRCall(
                expr.func, tuple(rw_expr(a) for a in expr.args), expr.dtype
            )
        if isinstance(expr, LIRCast):
            return LIRCast(rw_expr(expr.expr), expr.dtype)
        return expr

    def rw_stmts(stmts: Sequence[LIRStmt]) -> tuple[LIRStmt, ...]:
        out: list[LIRStmt] = []
        for st in stmts:
            if isinstance(st, LIRAlloc):
                out.append(
                    replace(
                        st,
                        name=mapping.get(st.name, st.name),
                        shape=tuple(rw_expr(s) for s in st.shape),
                        init=rw_expr(st.init) if st.init is not None else None,
                    )
                )
            elif isinstance(st, LIRLet):
                out.append(replace(st, value=rw_expr(st.value)))
            elif isinstance(st, LIRStore):
                out.append(
                    replace(
                        st,
                        buffer=mapping.get(st.buffer, st.buffer),
                        indices=tuple(rw_expr(ix) for ix in st.indices),
                        value=rw_expr(st.value),
                    )
                )
            elif isinstance(st, LIRAtomic):
                out.append(
                    replace(
                        st,
                        buffer=mapping.get(st.buffer, st.buffer),
                        indices=tuple(rw_expr(ix) for ix in st.indices),
                        value=rw_expr(st.value),
                    )
                )
            elif isinstance(st, LIRFor):
                out.append(
                    replace(
                        st,
                        start=rw_expr(st.start),
                        stop=rw_expr(st.stop),
                        step=rw_expr(st.step),
                        body=rw_stmts(st.body),
                    )
                )
            elif isinstance(st, LIRIf):
                out.append(
                    replace(
                        st,
                        cond=rw_expr(st.cond),
                        then_body=rw_stmts(st.then_body),
                        else_body=rw_stmts(st.else_body),
                    )
                )
            elif isinstance(st, LIRWhile):
                out.append(
                    replace(
                        st,
                        cond=rw_expr(st.cond),
                        max_iters=(
                            rw_expr(st.max_iters) if st.max_iters is not None else None
                        ),
                        body=rw_stmts(st.body),
                    )
                )
            elif isinstance(st, LIRKernelCall):
                new_args = tuple(
                    (
                        mapping.get(a, a)
                        if isinstance(a, str)
                        else (
                            LIRBufferSlice(
                                buffer=mapping.get(a.buffer, a.buffer),
                                offset=rw_expr(a.offset),
                                indices=tuple(rw_expr(ix) for ix in a.indices),
                                extent=tuple(rw_expr(ex) for ex in a.extent),
                            )
                            if isinstance(a, LIRBufferSlice)
                            else rw_expr(a)
                        )
                    )
                    for a in st.args
                )
                out.append(replace(st, args=new_args))
            elif isinstance(st, LIRAffineRegion):
                out.append(
                    replace(
                        st,
                        inputs=tuple(mapping.get(i, i) for i in st.inputs),
                        outputs=tuple(mapping.get(o, o) for o in st.outputs),
                        body=rw_stmts(st.body),
                    )
                )
            elif isinstance(st, LIRReturn):
                out.append(
                    LIRReturn(rw_expr(st.value)) if st.value is not None else st
                )
            else:
                out.append(st)
        return tuple(out)

    return replace(kernel, body=rw_stmts(kernel.body))


def _term_axis_expr_to_lir(expr: Any) -> LIRExpr:
    """Convert a pure Term/pymbolic symbolic shape axis expression to ``LIRExpr``."""
    from loopty.ir.lir import I64, LIRBinary, LIRConst, LIRUnary, LIRVar

    if isinstance(expr, (int, np.integer)) and not isinstance(expr, bool):
        return LIRConst(int(expr), I64)
    # pymbolic Variable / lanky Var (both expose `.name` without children)
    cls_name = type(expr).__name__
    if cls_name in ("Variable", "Var") and hasattr(expr, "name"):
        return LIRVar(str(expr.name), I64)
    if cls_name in ("Sum", "Add") and hasattr(expr, "children"):
        kids = [_term_axis_expr_to_lir(c) for c in expr.children]
        acc = kids[0]
        for k in kids[1:]:
            acc = LIRBinary("+", acc, k, I64)
        return acc
    if cls_name in ("Product", "Mul") and hasattr(expr, "children"):
        kids = [_term_axis_expr_to_lir(c) for c in expr.children]
        acc = kids[0]
        for k in kids[1:]:
            acc = LIRBinary("*", acc, k, I64)
        return acc
    if cls_name == "FloorDiv" and hasattr(expr, "numerator"):
        return LIRBinary(
            "//",
            _term_axis_expr_to_lir(expr.numerator),
            _term_axis_expr_to_lir(expr.denominator),
            I64,
        )
    if cls_name == "Remainder" and hasattr(expr, "numerator"):
        return LIRBinary(
            "%",
            _term_axis_expr_to_lir(expr.numerator),
            _term_axis_expr_to_lir(expr.denominator),
            I64,
        )
    if cls_name == "Min" and hasattr(expr, "children"):
        kids = [_term_axis_expr_to_lir(c) for c in expr.children]
        acc = kids[0]
        for k in kids[1:]:
            acc = LIRBinary("min", acc, k, I64)
        return acc
    if cls_name == "Max" and hasattr(expr, "children"):
        kids = [_term_axis_expr_to_lir(c) for c in expr.children]
        acc = kids[0]
        for k in kids[1:]:
            acc = LIRBinary("max", acc, k, I64)
        return acc
    if cls_name == "Neg" and hasattr(expr, "child"):
        return LIRUnary("-", _term_axis_expr_to_lir(expr.child), I64)
    raise TypeError(f"Unsupported symbolic axis expression {expr!r} ({cls_name})")


def _collect_lir_expr_vars(expr: LIRExpr) -> list[str]:
    """Return variable names referenced inside ``expr`` in encounter order."""
    from loopty.ir.lir import LIRBinary, LIRUnary, LIRVar

    seen: set[str] = set()
    out: list[str] = []

    def walk(e: LIRExpr) -> None:
        if isinstance(e, LIRVar):
            if e.name not in seen:
                seen.add(e.name)
                out.append(e.name)
        elif isinstance(e, LIRBinary):
            walk(e.left)
            walk(e.right)
        elif isinstance(e, LIRUnary):
            walk(e.operand)

    walk(expr)
    return out


def _postprocess_schedule_lir_kernel(kernel: LIRKernel, schedule: Any) -> LIRKernel:
    """Align lowered ``Schedule`` parameter order, symbolic shapes & window names."""
    term = getattr(schedule, "_term", None) or getattr(schedule, "term", None)
    if term is not None:
        from loopty.backends.lir_target._compose_shapes import buffer_access_ranks
        from loopty.ir.lir import I64, LIRConst, LIRParam
        from loopty.ir.term import ArrType

        by_name: dict[str, LIRParam] = {p.name: p for p in kernel.params}
        term_param_map = dict(getattr(term, "params", ()) or ())
        access_ranks = buffer_access_ranks(kernel)

        # Restore exact symbolic buffer shapes from Term when loopy erased an
        # unused extent (e.g. `src: Arr[Fin[n], Real]` in an indirect gather
        # where loopy had `shape=None` -> fallback `(1,)`), while never
        # clobbering a buffer whose body accesses were linearized to 1D.
        extra_size_vars: list[str] = []
        for pname, ptyp in term_param_map.items():
            if not isinstance(ptyp, ArrType) or pname not in by_name:
                continue
            if any(ptyp.ragged) or ptyp.domain is not None:
                continue
            cur_p = by_name[pname]
            is_placeholder_one = (
                len(cur_p.shape) == 1
                and isinstance(cur_p.shape[0], LIRConst)
                and cur_p.shape[0].value == 1
            )
            if is_placeholder_one or len(cur_p.shape) != len(ptyp.axes):
                observed = access_ranks.get(pname)
                if observed and observed != {len(ptyp.axes)}:
                    continue
                try:
                    restored = tuple(_term_axis_expr_to_lir(ax) for ax in ptyp.axes)
                except Exception:  # noqa: BLE001
                    continue
                by_name[pname] = replace(cur_p, shape=restored)
                for ax_e in restored:
                    for vname in _collect_lir_expr_vars(ax_e):
                        if vname not in by_name and vname not in extra_size_vars:
                            extra_size_vars.append(vname)

        for sz in extra_size_vars:
            by_name[sz] = LIRParam(name=sz, dtype=I64, shape=(), readonly=True)

        ordered: list[LIRParam] = []
        seen: set[str] = set()
        for nm in getattr(term, "param_names", ()):
            if nm in by_name and nm not in seen:
                ordered.append(by_name[nm])
                seen.add(nm)
        for nm in getattr(term, "sizes", ()):
            if nm in by_name and nm not in seen:
                ordered.append(by_name[nm])
                seen.add(nm)
        for p in kernel.params:
            if p.name not in seen:
                ordered.append(by_name[p.name])
                seen.add(p.name)
        for sz in extra_size_vars:
            if sz not in seen:
                ordered.append(by_name[sz])
                seen.add(sz)
        kernel = replace(kernel, params=tuple(ordered))

    windows = getattr(schedule, "_windows", None)
    if windows:
        used_names = {p.name for p in kernel.params}
        rename_map: dict[str, str] = {}
        for arr_name in windows:
            win_name = f"{arr_name}_window"
            if arr_name not in used_names:
                rename_map[win_name] = arr_name
        if rename_map:
            kernel = _rename_buffer_in_kernel(kernel, rename_map)
    return kernel


def _extract_t_unit_from_input(t_unit_or_schedule: Any) -> lp.TranslationUnit:
    """Normalize a ``TranslationUnit``, ``LoopKernel``, ``Schedule``, or ``@kernel``."""
    import loopy as lp

    if isinstance(t_unit_or_schedule, lp.TranslationUnit):
        return t_unit_or_schedule
    if isinstance(t_unit_or_schedule, lp.LoopKernel):
        return lp.make_program(t_unit_or_schedule)

    # Loopty Schedule (duck-typed to avoid eager backends -> schedule import!).
    if hasattr(t_unit_or_schedule, "kernel") and hasattr(t_unit_or_schedule, "tags"):
        tu = t_unit_or_schedule.kernel
        if isinstance(tu, lp.TranslationUnit):
            return _upgrade_schedule_t_unit_for_lir(tu, t_unit_or_schedule)

    # Loopty @kernel (lazy import of Schedule only when needed).
    if hasattr(t_unit_or_schedule, "term"):
        from loopty.schedule import Schedule

        return _extract_t_unit_from_input(Schedule(t_unit_or_schedule, target="c"))

    raise TypeError(
        "lower_loopy_to_lir expects a loopy.TranslationUnit, loopy.LoopKernel, "
        f"Loopty Schedule, or @kernel; got {type(t_unit_or_schedule).__name__}"
    )


def _extract_lir_defs(ast: Any) -> list[LIRFunctionDef]:
    """Extract all :class:`LIRFunctionDef` nodes from a codegen program AST."""
    if isinstance(ast, LIRFunctionDef):
        return [ast]
    if isinstance(ast, LIRCollection):
        out: list[LIRFunctionDef] = []
        for item in ast.contents:
            out.extend(_extract_lir_defs(item))
        return out
    return []


_DEFAULT_LIR_TARGET: LIRTarget | None = None
_LOWER_UNIT_CACHE_LOCK = threading.Lock()
_LOWER_UNIT_CACHE: OrderedDict[Any, tuple[Any, LIRLoweredUnit]] = OrderedDict()
_LOWER_UNIT_CACHE_MAX = 128


def _get_default_lir_target() -> LIRTarget:
    global _DEFAULT_LIR_TARGET
    tgt = _DEFAULT_LIR_TARGET
    if tgt is None:
        tgt = LIRTarget()
        _DEFAULT_LIR_TARGET = tgt
    return tgt


def lower_loopy_to_lir_unit(
    t_unit_or_schedule: Any,
    *,
    target: LIRTarget | None = None,
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    include_builtin_intrinsics: bool = True,
    lir_callees: Sequence[Any] = (),
    verify: bool = True,
) -> LIRLoweredUnit:
    """Lower ``t_unit_or_schedule`` via ``loopy -> LIRTarget`` to ``LIRLoweredUnit``."""
    import loopy as lp

    t_unit = _extract_t_unit_from_input(t_unit_or_schedule)

    # Collect any LIRCalleeCallables already registered in callables_table
    # as well as those explicitly passed via lir_callees.
    collected_callees: dict[str, Any] = {}
    for clbl in t_unit.callables_table.values():
        if hasattr(clbl, "lir_kernel"):
            collected_callees[clbl.name] = clbl
    for item in lir_callees:
        clbl = item if hasattr(item, "lir_kernel") else LIRCalleeCallable(item)
        collected_callees[clbl.name] = clbl
        t_unit = lp.register_callable(t_unit, clbl.name, clbl, redefining_not_ok=False)

    # Build or augment LIRTarget.
    if target is None:
        if isinstance(t_unit.target, LIRTarget):
            lir_target = t_unit.target
            if intrinsics:
                lir_target = lir_target.with_intrinsics(intrinsics)
            if collected_callees:
                lir_target = lir_target.with_lir_callees(
                    tuple(collected_callees.values())
                )
        elif not intrinsics and include_builtin_intrinsics and not collected_callees:
            lir_target = _get_default_lir_target()
        else:
            lir_target = LIRTarget(
                intrinsics=intrinsics,
                include_builtin_intrinsics=include_builtin_intrinsics,
                lir_callees=tuple(collected_callees.values()),
            )
    else:
        lir_target = target
        if intrinsics:
            lir_target = lir_target.with_intrinsics(intrinsics)
        if collected_callees:
            lir_target = lir_target.with_lir_callees(tuple(collected_callees.values()))

    # Register any custom intrinsics on the TranslationUnit as well so type inference
    # resolves them uniformly across loopy versions.
    if intrinsics:
        for spec in normalize_intrinsics(intrinsics, include_builtins=False):
            t_unit = lp.register_callable(
                t_unit, spec.name, spec.to_callable(), redefining_not_ok=False
            )

    sched_term = (
        getattr(t_unit_or_schedule, "_term", None)
        or getattr(t_unit_or_schedule, "term", None)
    )
    sched_windows = getattr(t_unit_or_schedule, "_windows", None)
    win_key = tuple(sorted(sched_windows.keys())) if sched_windows else ()
    cache_key: Any = None
    try:
        cand = (t_unit, lir_target, id(sched_term), win_key, bool(verify))
        hash(cand)
        cache_key = cand
    except TypeError:
        cache_key = None

    if cache_key is not None:
        with _LOWER_UNIT_CACHE_LOCK:
            hit = _LOWER_UNIT_CACHE.get(cache_key)
            if hit is not None and hit[0] is sched_term:
                _LOWER_UNIT_CACHE.move_to_end(cache_key)
                return hit[1]

    t_unit = t_unit.copy(target=lir_target)

    # Run loopy's full polyhedral pipeline -> LIRASTBuilder!
    from loopty.verify.isl_reading import declining

    with declining():
        cgr = lp.generate_code_v2(t_unit)

    entry_name = next(iter(t_unit.entrypoints))
    entry_def: LIRFunctionDef | None = None
    all_defs: list[LIRFunctionDef] = []
    for dp in cgr.device_programs:
        for fdef in _extract_lir_defs(dp.ast):
            all_defs.append(fdef)
            if fdef.kernel.name == entry_name:
                entry_def = fdef

    if entry_def is None:
        if not all_defs:
            raise RuntimeError(
                f"loopy.generate_code_v2 produced no LIRFunctionDef for {entry_name!r}"
            )
        entry_def = all_defs[-1]

    # Gather all sub-callees: loopy subkernels, LIR callees, and transitive callees.
    callee_kernels: list[LIRKernel] = [
        fdef.kernel for fdef in all_defs if fdef.kernel.name != entry_def.kernel.name
    ]
    raw_preambles: list[tuple[Any, str]] = list(cgr.device_preambles)

    for clbl in collected_callees.values():
        callee_kernels.append(clbl.lir_kernel)
        callee_kernels.extend(clbl.nested_callees)
        raw_preambles.extend(clbl.nested_preambles)

    # Also harvest any preamble embedded in LooptyIntrinsicTag on instructions.
    for tag_info in entry_def.metadata.get("intrinsic_tags", ()):
        if tag_info.get("preamble"):
            raw_preambles.append((f"46_tag_{tag_info['name']}", tag_info["preamble"]))

    entry_kernel = _postprocess_schedule_lir_kernel(
        entry_def.kernel, t_unit_or_schedule
    )
    ordered_callees = _toposort_callees(entry_kernel, callee_kernels)
    clean_preambles = _filter_custom_preambles(raw_preambles)

    unit = LIRLoweredUnit(
        kernel=entry_kernel,
        callees=ordered_callees,
        preambles=clean_preambles,
        metadata=constantdict(entry_def.metadata),
    )

    if verify:
        errors = unit.verify()
        if errors:
            raise LIRVerificationError(unit.kernel.name, errors)

    if cache_key is not None:
        with _LOWER_UNIT_CACHE_LOCK:
            _LOWER_UNIT_CACHE[cache_key] = (sched_term, unit)
            _LOWER_UNIT_CACHE.move_to_end(cache_key)
            while len(_LOWER_UNIT_CACHE) > _LOWER_UNIT_CACHE_MAX:
                _LOWER_UNIT_CACHE.popitem(last=False)

    return unit


def lower_loopy_to_lir(
    t_unit_or_schedule: Any,
    *,
    target: LIRTarget | None = None,
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    include_builtin_intrinsics: bool = True,
    lir_callees: Sequence[Any] = (),
    verify: bool = True,
) -> LIRKernel:
    """Lower a ``TranslationUnit``, ``Schedule``, or ``@kernel`` to ``LIRKernel``."""
    return lower_loopy_to_lir_unit(
        t_unit_or_schedule,
        target=target,
        intrinsics=intrinsics,
        include_builtin_intrinsics=include_builtin_intrinsics,
        lir_callees=lir_callees,
        verify=verify,
    ).kernel


# ---------------------------------------------------------------------------
# LIR -> loopy Multi-Layer Composition Helpers
# ---------------------------------------------------------------------------


def compose_lir_dag(
    driver: LIRKernel,
    *,
    polyhedral_callees: Mapping[str, Any] | Sequence[Any] = (),
    lir_callees: Sequence[LIRKernel | LIRLoweredUnit] = (),
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    verify: bool = True,
) -> LIRLoweredUnit:
    """Compose an outer ``LIRKernel`` driver with ``loopy``-lowered polyhedral callees.

    Lowers each entry in ``polyhedral_callees`` via ``loopy -> LIRTarget``,
    merges any additional ``lir_callees`` (or nested :class:`LIRLoweredUnit`s),
    topologically orders the callee graph, verifies every kernel, and returns
    a single :class:`LIRLoweredUnit` ready for :meth:`LIRLoweredUnit.emit_c`
    or single-binary :meth:`LIRLoweredUnit.build_library`.
    """
    callee_kernels: list[LIRKernel] = []
    preambles: list[tuple[str, str]] = []

    poly_items: list[tuple[str | None, Any]] = []
    if isinstance(polyhedral_callees, Mapping):
        for kname, src in polyhedral_callees.items():
            poly_items.append((kname, src))
    else:
        for src in polyhedral_callees:
            poly_items.append((None, src))

    for explicit_name, src in poly_items:
        sub_unit = lower_loopy_to_lir_unit(src, intrinsics=intrinsics, verify=verify)
        sub_knl = sub_unit.kernel
        if explicit_name is not None and sub_knl.name != explicit_name:
            sub_knl = replace(sub_knl, name=explicit_name)
        callee_kernels.extend(sub_unit.callees)
        callee_kernels.append(sub_knl)
        preambles.extend(sub_unit.preambles)

    for item in lir_callees:
        if isinstance(item, LIRLoweredUnit):
            callee_kernels.extend(item.callees)
            callee_kernels.append(item.kernel)
            preambles.extend(item.preambles)
        elif isinstance(item, LIRKernel):
            callee_kernels.append(item)
        else:
            raise TypeError(
                f"Expected LIRKernel or LIRLoweredUnit in lir_callees, "
                f"got {type(item).__name__}"
            )

    ordered = _toposort_callees(driver, callee_kernels)
    unit = LIRLoweredUnit(
        kernel=driver,
        callees=ordered,
        preambles=_filter_custom_preambles(preambles),
    )
    if verify:
        errs = unit.verify()
        if errs:
            raise LIRVerificationError(driver.name, errs)
    return unit


def lower_affine_regions_via_loopy(
    kernel: LIRKernel,
    *,
    region_transforms: Mapping[str, Callable[[Any], Any]] = (),
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    verify: bool = True,
) -> LIRLoweredUnit:
    """Outline ``LIRAffineRegion`` blocks, lower via ``LIRTarget``, and compose.

    Enables the RFC ``LIR -> loopy`` flow: enclosing non-polyhedral control flow
    (``while``, CSR ragged bounds, multi-stage DAGs) stays in ``LIR`` while each
    embedded quasi-affine :class:`LIRAffineRegion` is lowered and optionally
    scheduled by ``loopy`` (tiling, skewing, tagging) and re-embedded as a
    verified ``static`` callee in one unified :class:`LIRLoweredUnit`.
    """
    from loopty.backends.loopy_outline import (
        lir_to_loopy,
        outline_affine_regions,
    )

    outlined = outline_affine_regions(kernel)
    callee_units: list[LIRLoweredUnit] = []
    region_items = (
        outlined.regions.values()
        if isinstance(outlined.regions, Mapping)
        else outlined.regions
    )
    for region in region_items:
        tu = lir_to_loopy(region.kernel)
        transform = region_transforms.get(region.name) or region_transforms.get(
            region.kernel.name
        )
        if transform is not None:
            tu = transform(tu)
        sub_unit = lower_loopy_to_lir_unit(tu, intrinsics=intrinsics, verify=verify)
        # Ensure callee name matches the LIRKernelCall site in outlined.host_kernel.
        if sub_unit.kernel.name != region.kernel.name:
            sub_unit = replace(
                sub_unit,
                kernel=replace(sub_unit.kernel, name=region.kernel.name),
            )
        callee_units.append(sub_unit)

    return compose_lir_dag(
        outlined.host_kernel,
        lir_callees=callee_units,
        verify=verify,
    )
