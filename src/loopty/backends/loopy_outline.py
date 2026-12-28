# SPDX-License-Identifier: MIT
"""Affine-region detection, outlining, and peer ``LoopyBackend`` specialization.

Establishes Loopty's two-level compilation architecture (RFC #971):

- **``LIR`` as the ``scf``-style superset** (:mod:`loopty.ir.lir`): expresses
  both affine loop nests and enclosing non-affine control flow (``LIRWhile``,
  indirect CSR bounds/subscripts, dynamic branches, scoped allocations, and
  ``LIRKernelCall``) with **zero** ``loopy`` imports.
- **``LoopyBackend`` as a specialized affine-region peer backend** (this
  module): automatically detects strictly quasi-affine sub-regions inside
  arbitrary non-affine :class:`~loopty.ir.lir.LIRKernel` programs, outlines
  each selected region into a standalone affine :class:`LIRKernel` invoked via
  :class:`~loopty.ir.lir.LIRKernelCall`, translates ONLY the outlined affine
  sub-kernel into a real ``loopy.TranslationUnit`` (preserving ``loopy``'s
  strengths: OpenCL/CUDA GPU codegen, ``split_iname``, ``tag_inames``,
  ``add_prefetch``, local memory, and ``sumpy``/``pytential`` interop), and
  executes hybrid LIR + Loopy programs end-to-end.

All ``loopy``, ``pymbolic``, and ``numpy`` imports in this module are strictly
lazy (function-local) so importing :mod:`loopty.backends.loopy_outline` never
pulls heavy optional dependencies into pure-LIR/C99/AOT/WASM processes.
"""

from __future__ import annotations

import ctypes
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopty.backends.protocol import (
    DEFAULT_REGISTRY,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    emit_c,
    is_affine_expr,
    is_affine_region,
    verify_lir,
)

__all__ = [
    "LOOPY_CAPS",
    "AffineRegionCandidate",
    "HybridExecutionResult",
    "LoopyBackend",
    "OutlinedLIRProgram",
    "OutlinedRegion",
    "SpecializedLoopyRegion",
    "execute_hybrid_lir_loopy",
    "execute_lir_c",
    "find_affine_regions",
    "lir_to_loopy",
    "outline_affine_region",
    "outline_affine_regions",
    "register_loopy_backend",
    "specialize_region_with_loopy",
]


# ---------------------------------------------------------------------------
# Peer Backend Descriptor & Protocol Implementation (ZERO eager loopy import)
# ---------------------------------------------------------------------------

LOOPY_CAPS = TargetCaps(
    name="loopy",
    kind="gpu",
    host_callable=True,
    requires_queue=False,
    address_spaces=frozenset({"global", "local", "shared", "private", "constant"}),
    supports_shared_mem=True,
    supports_subgroups=True,
    supports_simd=True,
    simd_widths=(2, 4, 8, 16),
    supports_relaxed_simd=False,
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=False,
    supports_tensor_cores=False,
    supports_openmp=False,
    supports_mpi=False,
    c_flags_applicable=True,
    needs_constant_local_bounds=True,
    aliases=("loopy-affine",),
)


class LoopyBackend:
    """Peer :class:`~loopty.backends.protocol.Backend` for affine-region specialization.

    Complements Loopty's zero-``loopy`` LIR backends (``c``, ``c-source``,
    ``opencl``, ``cuda``, ``wasm``) by specializing strictly quasi-affine
    outlined :class:`~loopty.ir.lir.LIRKernel` sub-regions (or full polyhedral
    schedules) via ``loopy``. Never imports ``loopy`` until compilation or
    specialization is invoked.
    """

    def __init__(self, *, default_target: str = "c") -> None:
        self._default_target = default_target

    @property
    def name(self) -> str:
        return LOOPY_CAPS.name

    @property
    def caps(self) -> TargetCaps:
        return LOOPY_CAPS

    @property
    def default_target(self) -> str:
        return self._default_target

    def is_available(self) -> tuple[bool, str]:
        """Return ``(available, reason)`` without eagerly importing ``loopy``."""
        if importlib.util.find_spec("loopy") is None:
            return False, "loopy is not installed"
        return True, "loopy affine-region specialization backend available"

    def specialize_region(
        self,
        outlined_region: OutlinedRegion | LIRKernel,
        *,
        transforms: Sequence[Callable[[Any], Any] | tuple[Any, ...]] = (),
        target: str | Any | None = None,
    ) -> SpecializedLoopyRegion:
        """Translate and specialize an outlined affine region via ``loopy``."""
        resolved_target = self._default_target if target is None else target
        return specialize_region_with_loopy(
            outlined_region,
            transforms=transforms,
            target=resolved_target,
        )

    def compile_schedule(self, schedule: Any, *args: Any, **kwargs: Any) -> Any:
        """Compile a ``Schedule``, ``OutlinedRegion``, or affine ``LIRKernel``."""
        if isinstance(schedule, (OutlinedRegion, LIRKernel)):
            transforms = kwargs.pop("transforms", ())
            target = kwargs.pop("target", self._default_target)
            return self.specialize_region(
                schedule, transforms=transforms, target=target
            )
        if hasattr(schedule, "compiled") and callable(schedule.compiled):
            return schedule.compiled(*args, **kwargs)
        raise TypeError(
            "LoopyBackend.compile_schedule expects an OutlinedRegion, LIRKernel, "
            f"or Schedule; got {type(schedule).__name__}"
        )

    def hardware_profile(self, device: Any = None) -> Any:
        return None

    def __repr__(self) -> str:
        return (
            f"LoopyBackend(name={self.name!r}, "
            f"default_target={self._default_target!r})"
        )


def register_loopy_backend(
    registry: BackendRegistry | None = None,
    *,
    default_target: str = "c",
    replace: bool = True,
) -> LoopyBackend:
    """Register :class:`LoopyBackend` in ``registry`` (or ``DEFAULT_REGISTRY``)."""
    reg = DEFAULT_REGISTRY if registry is None else registry
    backend = LoopyBackend(default_target=default_target)
    reg.register(backend, replace=replace)
    return backend


# ---------------------------------------------------------------------------
# Data Structures for Affine Region Discovery, Outlining & Specialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufferSpec:
    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...]
    address_space: AddressSpace
    readonly: bool
    is_scalar_alloc: bool = False


@dataclass(frozen=True)
class AffineRegionCandidate:
    """A maximal strictly quasi-affine sub-region found inside an :class:`LIRKernel`."""

    region_id: str
    path: tuple[int | str, ...]
    stmt_slice: tuple[int, int]
    stmts: tuple[LIRStmt, ...]
    explicit: bool
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    read_write: tuple[str, ...]
    scalar_params: tuple[str, ...]
    loop_vars: tuple[str, ...]


@dataclass(frozen=True)
class OutlinedRegion:
    """Standalone affine :class:`LIRKernel` outlined from an enclosing kernel."""

    name: str
    kernel: LIRKernel
    candidate: AffineRegionCandidate
    call_args: tuple[LIRExpr | str, ...]
    input_buffers: tuple[str, ...]
    output_buffers: tuple[str, ...]
    scalar_params: tuple[str, ...]


@dataclass(frozen=True)
class OutlinedLIRProgram:
    """Hybrid program: enclosing ``host_kernel`` + outlined affine sub-regions."""

    host_kernel: LIRKernel
    regions: Mapping[str, OutlinedRegion]
    original_kernel: LIRKernel

    def emit_c_combined(
        self,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
    ) -> str:
        """Emit pure-LIR C99 (zero ``loopy``) with outlined static helpers."""
        return emit_c(
            self.host_kernel,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            callees=tuple(r.kernel for r in self.regions.values()),
            emit_callee_defs=True,
        )


@dataclass(frozen=True)
class SpecializedLoopyRegion:
    """An outlined affine region lowered to and specialized by ``loopy``."""

    name: str
    lir_kernel: LIRKernel
    loopy_tunit: Any
    loopy_kernel: Any
    target: str
    code: str
    arg_order: tuple[str, ...]
    transforms_applied: tuple[str, ...]


@dataclass(frozen=True)
class HybridExecutionResult:
    """Result of executing an enclosing LIR host kernel with Loopy inner kernels."""

    outputs: Mapping[str, Any]
    host_c_code: str
    specialized_codes: Mapping[str, str]
    backend_kind: str


# ---------------------------------------------------------------------------
# AST Live-Variable / Buffer / Loop Analysis Helpers (ZERO loopy imports)
# ---------------------------------------------------------------------------


def _collect_expr_refs(
    expr: LIRExpr,
    vars_used: set[str],
    bufs_read: set[str],
) -> None:
    if isinstance(expr, LIRVar):
        vars_used.add(expr.name)
    elif isinstance(expr, LIRUnary):
        _collect_expr_refs(expr.operand, vars_used, bufs_read)
    elif isinstance(expr, LIRBinary):
        _collect_expr_refs(expr.left, vars_used, bufs_read)
        _collect_expr_refs(expr.right, vars_used, bufs_read)
    elif isinstance(expr, LIRSelect):
        _collect_expr_refs(expr.cond, vars_used, bufs_read)
        _collect_expr_refs(expr.then_val, vars_used, bufs_read)
        _collect_expr_refs(expr.else_val, vars_used, bufs_read)
    elif isinstance(expr, LIRLoad):
        bufs_read.add(expr.buffer)
        for idx in expr.indices:
            _collect_expr_refs(idx, vars_used, bufs_read)
    elif isinstance(expr, LIRCall):
        for arg in expr.args:
            _collect_expr_refs(arg, vars_used, bufs_read)
    elif isinstance(expr, LIRCast):
        _collect_expr_refs(expr.expr, vars_used, bufs_read)


def _analyze_stmts_io(
    stmts: Sequence[LIRStmt],
) -> tuple[
    set[str],  # live_in_vars (referenced before local definition)
    set[str],  # live_in_bufs_read
    set[str],  # live_in_bufs_written
    set[str],  # live_in_scalar_allocs_written
    set[str],  # locally_defined_names (top-level lets/allocs in stmts)
    list[str],  # loop_vars (in discovery order)
    bool,  # has_loop
]:
    """Compute live-in/live-out buffers, scalars, and local defs for ``stmts``."""
    live_vars: set[str] = set()
    bufs_read: set[str] = set()
    bufs_written: set[str] = set()
    outer_scalar_writes: set[str] = set()
    top_defs: set[str] = set()
    loop_vars: list[str] = []
    has_loop = False

    def _walk(
        block: Sequence[LIRStmt],
        bound_vars: set[str],
        bound_bufs: set[str],
        *,
        is_top: bool,
    ) -> None:
        nonlocal has_loop
        local_vars = set(bound_vars)
        local_bufs = set(bound_bufs)

        for stmt in block:
            if isinstance(stmt, LIRAlloc):
                ev: set[str] = set()
                eb: set[str] = set()
                for dim in stmt.shape:
                    _collect_expr_refs(dim, ev, eb)
                if stmt.init is not None:
                    _collect_expr_refs(stmt.init, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                local_bufs.add(stmt.name)
                if not stmt.is_buffer:
                    local_vars.add(stmt.name)
                if is_top:
                    top_defs.add(stmt.name)

            elif isinstance(stmt, LIRLet):
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.value, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                local_vars.add(stmt.name)
                if is_top:
                    top_defs.add(stmt.name)

            elif isinstance(stmt, LIRStore):
                ev = set()
                eb = set()
                for idx in stmt.indices:
                    _collect_expr_refs(idx, ev, eb)
                _collect_expr_refs(stmt.value, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                if not stmt.indices:
                    if stmt.buffer not in local_bufs:
                        outer_scalar_writes.add(stmt.buffer)
                else:
                    if stmt.buffer not in local_bufs:
                        bufs_written.add(stmt.buffer)
                        if stmt.op is not None:
                            bufs_read.add(stmt.buffer)

            elif isinstance(stmt, LIRAtomic):
                ev = set()
                eb = set()
                for idx in stmt.indices:
                    _collect_expr_refs(idx, ev, eb)
                _collect_expr_refs(stmt.value, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                if stmt.buffer not in local_bufs:
                    bufs_written.add(stmt.buffer)
                    bufs_read.add(stmt.buffer)
                if stmt.result_var is not None:
                    local_vars.add(stmt.result_var)
                    if is_top:
                        top_defs.add(stmt.result_var)

            elif isinstance(stmt, LIRFor):
                has_loop = True
                if stmt.var not in loop_vars:
                    loop_vars.append(stmt.var)
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.start, ev, eb)
                _collect_expr_refs(stmt.stop, ev, eb)
                _collect_expr_refs(stmt.step, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                _walk(stmt.body, local_vars | {stmt.var}, local_bufs, is_top=False)

            elif isinstance(stmt, LIRWhile):
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.cond, ev, eb)
                if stmt.max_iters is not None:
                    _collect_expr_refs(stmt.max_iters, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                _walk(stmt.body, local_vars, local_bufs, is_top=False)

            elif isinstance(stmt, LIRIf):
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.cond, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                _walk(stmt.then_body, local_vars, local_bufs, is_top=False)
                if stmt.else_body:
                    _walk(stmt.else_body, local_vars, local_bufs, is_top=False)

            elif isinstance(stmt, LIRKernelCall):
                ev = set()
                eb = set()
                for arg in stmt.args:
                    if isinstance(arg, str):
                        if arg not in local_bufs and arg not in local_vars:
                            bufs_read.add(arg)
                            bufs_written.add(arg)
                    else:
                        _collect_expr_refs(arg, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                if stmt.result is not None:
                    local_vars.add(stmt.result)
                    if is_top:
                        top_defs.add(stmt.result)

            elif isinstance(stmt, LIRAffineRegion):
                _walk(stmt.body, local_vars, local_bufs, is_top=False)

            elif isinstance(stmt, LIRBarrier):
                continue

    _walk(stmts, set(), set(), is_top=True)
    return (
        live_vars,
        bufs_read,
        bufs_written,
        outer_scalar_writes,
        top_defs,
        loop_vars,
        has_loop,
    )


def _stmts_contain_for(stmts: Sequence[LIRStmt]) -> bool:
    for s in stmts:
        if isinstance(s, LIRFor):
            return True
        if isinstance(s, LIRIf) and (
            _stmts_contain_for(s.then_body) or _stmts_contain_for(s.else_body)
        ):
            return True
        if isinstance(s, LIRAffineRegion) and _stmts_contain_for(s.body):
            return True
    return False


def _stmts_contain_unsupported_loopy_ops(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if ``stmts`` contains ``LIRAtomic`` (unsupported in affine loopy)."""
    for s in stmts:
        if isinstance(s, LIRAtomic):
            return True
        if isinstance(s, LIRFor) and _stmts_contain_unsupported_loopy_ops(s.body):
            return True
        if isinstance(s, LIRIf) and (
            _stmts_contain_unsupported_loopy_ops(s.then_body)
            or _stmts_contain_unsupported_loopy_ops(s.else_body)
        ):
            return True
        if isinstance(s, LIRAffineRegion) and _stmts_contain_unsupported_loopy_ops(
            s.body
        ):
            return True
    return False


def _build_candidate(
    region_id: str,
    path: tuple[int | str, ...],
    stmt_slice: tuple[int, int],
    stmts: tuple[LIRStmt, ...],
    explicit: bool,
    bufs_scope: Mapping[str, _BufferSpec],
    vars_scope: Mapping[str, LIRType],
    *,
    param_order: Sequence[str],
) -> AffineRegionCandidate | None:
    """Validate and package an affine region candidate with live-in/out metadata."""
    inner_stmts = (
        stmts[0].body
        if explicit and len(stmts) == 1 and isinstance(stmts[0], LIRAffineRegion)
        else stmts
    )
    (
        live_vars,
        bufs_read,
        bufs_written,
        outer_scalar_writes,
        _top_defs,
        loop_vars,
        _has_loop,
    ) = _analyze_stmts_io(inner_stmts)

    # Cannot soundly outline a void sub-kernel that mutates an enclosing scalar alloc.
    if outer_scalar_writes:
        return None
    if _stmts_contain_unsupported_loopy_ops(inner_stmts):
        return None

    # Exclude scalar allocs from buffer lists (reads are tracked in live_vars).
    real_bufs_read = {
        b for b in bufs_read if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    real_bufs_written = {
        b
        for b in bufs_written
        if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    all_live_bufs = real_bufs_read | real_bufs_written

    # Transitive closure of scalar variables referenced inside live buffer shapes.
    scalar_needed = set(live_vars)
    for bname in all_live_bufs:
        spec = bufs_scope[bname]
        for dim in spec.shape:
            _collect_expr_refs(dim, scalar_needed, set())

    # Deterministic ordering: follow enclosing kernel param order first, then sorted.
    order_rank = {nm: idx for idx, nm in enumerate(param_order)}

    def _sort_key(nm: str) -> tuple[int, str]:
        return (order_rank.get(nm, len(order_rank)), nm)

    outputs = tuple(sorted(real_bufs_written, key=_sort_key))
    inputs = tuple(sorted(real_bufs_read - real_bufs_written, key=_sort_key))
    read_write = tuple(sorted(real_bufs_read & real_bufs_written, key=_sort_key))
    scalars = tuple(
        sorted((s for s in scalar_needed if s in vars_scope), key=_sort_key)
    )

    return AffineRegionCandidate(
        region_id=region_id,
        path=path,
        stmt_slice=stmt_slice,
        stmts=stmts,
        explicit=explicit,
        inputs=inputs,
        outputs=outputs,
        read_write=read_write,
        scalar_params=scalars,
        loop_vars=tuple(loop_vars),
    )


# ---------------------------------------------------------------------------
# 1. Automatic Affine Region Detector: find_affine_regions(lir_kernel)
# ---------------------------------------------------------------------------


def find_affine_regions(
    lir_kernel: LIRKernel,
    *,
    require_loop: bool = True,
) -> list[AffineRegionCandidate]:
    """Scan ``lir_kernel`` and locate maximal strictly quasi-affine sub-regions.

    Works on arbitrary non-affine LIR kernels containing :class:`LIRWhile`,
    indirect CSR bounds/subscripts (e.g. ``row_ptr[i]``, ``col_idx[p]``),
    data-dependent :class:`LIRIf` branches, or explicit
    :class:`LIRAffineRegion` blocks. Returns maximal outlineable sub-regions
    whose loop bounds, strides, conditions, and buffer subscripts are strictly
    quasi-affine (suitable for :class:`LoopyBackend`).
    """
    errors = verify_lir(lir_kernel)
    if errors:
        raise ValueError(
            f"Cannot scan invalid LIRKernel {lir_kernel.name!r}: "
            + "; ".join(errors)
        )

    top_vars: dict[str, LIRType] = {}
    top_bufs: dict[str, _BufferSpec] = {}
    param_order = tuple(p.name for p in lir_kernel.params)

    for p in lir_kernel.params:
        if p.is_buffer:
            top_bufs[p.name] = _BufferSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            top_vars[p.name] = p.dtype

    candidates: list[AffineRegionCandidate] = []
    auto_counter = 0

    def _next_region_id() -> str:
        nonlocal auto_counter
        rid = f"affine_region_{auto_counter}"
        auto_counter += 1
        return rid

    def _names_used_in_tail(tail: Sequence[LIRStmt]) -> set[str]:
        if not tail:
            return set()
        lv, br, bw, osw, _td, _lvs, _hl = _analyze_stmts_io(tail)
        return lv | br | bw | osw

    def _scan_block(
        stmts: Sequence[LIRStmt],
        path: tuple[int | str, ...],
        vars_scope: dict[str, LIRType],
        bufs_scope: dict[str, _BufferSpec],
    ) -> None:
        local_vars = dict(vars_scope)
        local_bufs = dict(bufs_scope)
        n = len(stmts)
        idx = 0

        def _register_stmt_defs(s: LIRStmt) -> None:
            if isinstance(s, LIRAlloc):
                local_bufs[s.name] = _BufferSpec(
                    name=s.name,
                    dtype=s.dtype,
                    shape=s.shape,
                    address_space=s.address_space,
                    readonly=False,
                    is_scalar_alloc=not s.is_buffer,
                )
                if not s.is_buffer:
                    local_vars[s.name] = s.dtype
            elif isinstance(s, LIRLet):
                local_vars[s.name] = s.resolved_dtype
            elif isinstance(s, LIRAtomic) and s.result_var is not None:
                info = local_bufs.get(s.buffer)
                local_vars[s.result_var] = (
                    info.dtype if info is not None else s.value.dtype
                )
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result not in local_vars and s.result_dtype is not None:
                    local_vars[s.result] = s.result_dtype

        while idx < n:
            stmt = stmts[idx]
            int_vars = {k for k, v in local_vars.items() if v.is_int}

            # Case 1: Explicit LIRAffineRegion marker.
            if isinstance(stmt, LIRAffineRegion):
                if is_affine_region(stmt.body, affine_vars=int_vars) and (
                    not require_loop or _stmts_contain_for(stmt.body)
                ):
                    cand = _build_candidate(
                        region_id=stmt.name,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        explicit=True,
                        bufs_scope=local_bufs,
                        vars_scope=local_vars,
                        param_order=param_order,
                    )
                    if cand is not None:
                        candidates.append(cand)
                        idx += 1
                        continue
                # Explicit region was not wholly outlineable; scan inside it.
                _scan_block(
                    stmt.body, (*path, idx, "region"), local_vars, local_bufs
                )
                idx += 1
                continue

            # Case 2: Try to form a maximal contiguous affine slice starting at idx.
            if isinstance(stmt, (LIRFor, LIRIf)) and is_affine_region(
                (stmt,), affine_vars=int_vars
            ):
                # Extend greedily over subsequent affine loop/if statements
                # as long as the combined slice remains affine & outlineable.
                end = idx + 1
                while end < n:
                    nxt = stmts[end]
                    if isinstance(nxt, (LIRAffineRegion, LIRWhile, LIRKernelCall)):
                        break
                    if not isinstance(nxt, (LIRFor, LIRIf)):
                        break
                    trial = tuple(stmts[idx : end + 1])
                    if not is_affine_region(trial, affine_vars=int_vars):
                        break
                    _, _, _, osw, top_defs, _, _ = _analyze_stmts_io(trial)
                    if osw or not top_defs.isdisjoint(
                        _names_used_in_tail(stmts[end + 1 :])
                    ):
                        break
                    end += 1

                slice_stmts = tuple(stmts[idx:end])
                if not require_loop or _stmts_contain_for(slice_stmts):
                    cand = _build_candidate(
                        region_id=_next_region_id(),
                        path=path,
                        stmt_slice=(idx, end),
                        stmts=slice_stmts,
                        explicit=False,
                        bufs_scope=local_bufs,
                        vars_scope=local_vars,
                        param_order=param_order,
                    )
                    if cand is not None:
                        candidates.append(cand)
                        idx = end
                        continue

            # Case 3: Non-affine (or non-outlineable) structured statement -> recurse!
            if isinstance(stmt, LIRFor):
                body_vars = dict(local_vars)
                body_vars[stmt.var] = (
                    stmt.start.dtype if stmt.start.dtype.is_int else LIRType("i64")
                )
                _scan_block(stmt.body, (*path, idx, "for"), body_vars, local_bufs)
            elif isinstance(stmt, LIRWhile):
                _scan_block(stmt.body, (*path, idx, "while"), local_vars, local_bufs)
            elif isinstance(stmt, LIRIf):
                _scan_block(
                    stmt.then_body, (*path, idx, "then"), local_vars, local_bufs
                )
                if stmt.else_body:
                    _scan_block(
                        stmt.else_body, (*path, idx, "else"), local_vars, local_bufs
                    )
            else:
                _register_stmt_defs(stmt)

            idx += 1

    _scan_block(lir_kernel.body, (), top_vars, top_bufs)
    return candidates


# ---------------------------------------------------------------------------
# 2. Affine Region Outliner: outline_affine_region(...)
# ---------------------------------------------------------------------------


def _collect_scope_at_path(
    lir_kernel: LIRKernel,
    path: tuple[int | str, ...],
    slice_start: int,
) -> tuple[dict[str, LIRType], dict[str, _BufferSpec]]:
    """Reconstruct exact in-scope scalar vars and buffers at ``(path, slice_start)``."""
    vars_scope: dict[str, LIRType] = {}
    bufs_scope: dict[str, _BufferSpec] = {}
    for p in lir_kernel.params:
        if p.is_buffer:
            bufs_scope[p.name] = _BufferSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            vars_scope[p.name] = p.dtype

    def _apply_prefix(block: Sequence[LIRStmt], stop_idx: int) -> None:
        for s in block[:stop_idx]:
            if isinstance(s, LIRAlloc):
                bufs_scope[s.name] = _BufferSpec(
                    name=s.name,
                    dtype=s.dtype,
                    shape=s.shape,
                    address_space=s.address_space,
                    readonly=False,
                    is_scalar_alloc=not s.is_buffer,
                )
                if not s.is_buffer:
                    vars_scope[s.name] = s.dtype
            elif isinstance(s, LIRLet):
                vars_scope[s.name] = s.resolved_dtype
            elif isinstance(s, LIRAtomic) and s.result_var is not None:
                info = bufs_scope.get(s.buffer)
                vars_scope[s.result_var] = (
                    info.dtype if info is not None else s.value.dtype
                )
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result not in vars_scope and s.result_dtype is not None:
                    vars_scope[s.result] = s.result_dtype

    cur_block: Sequence[LIRStmt] = lir_kernel.body
    i = 0
    while i < len(path):
        stmt_idx = path[i]
        branch = path[i + 1]
        assert isinstance(stmt_idx, int) and isinstance(branch, str)
        _apply_prefix(cur_block, stmt_idx)
        node = cur_block[stmt_idx]
        if branch == "for":
            assert isinstance(node, LIRFor)
            vars_scope[node.var] = (
                node.start.dtype if node.start.dtype.is_int else LIRType("i64")
            )
            cur_block = node.body
        elif branch == "while":
            assert isinstance(node, LIRWhile)
            cur_block = node.body
        elif branch == "then":
            assert isinstance(node, LIRIf)
            cur_block = node.then_body
        elif branch == "else":
            assert isinstance(node, LIRIf)
            cur_block = node.else_body
        elif branch == "region":
            assert isinstance(node, LIRAffineRegion)
            cur_block = node.body
        else:
            raise ValueError(f"Unknown AST path branch {branch!r}")
        i += 2

    _apply_prefix(cur_block, slice_start)
    return vars_scope, bufs_scope


def _rewrite_address_spaces_expr(
    expr: LIRExpr,
    buf_spaces: Mapping[str, AddressSpace],
) -> LIRExpr:
    if isinstance(expr, (LIRConst, LIRVar)):
        return expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op,
            _rewrite_address_spaces_expr(expr.operand, buf_spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _rewrite_address_spaces_expr(expr.left, buf_spaces),
            _rewrite_address_spaces_expr(expr.right, buf_spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _rewrite_address_spaces_expr(expr.cond, buf_spaces),
            _rewrite_address_spaces_expr(expr.then_val, buf_spaces),
            _rewrite_address_spaces_expr(expr.else_val, buf_spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        new_indices = tuple(
            _rewrite_address_spaces_expr(idx, buf_spaces) for idx in expr.indices
        )
        new_space = buf_spaces.get(expr.buffer, expr.address_space)
        return LIRLoad(expr.buffer, new_indices, expr.dtype, new_space)
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_rewrite_address_spaces_expr(a, buf_spaces) for a in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(
            _rewrite_address_spaces_expr(expr.expr, buf_spaces), expr.dtype
        )
    return expr


def _rewrite_address_spaces_stmts(
    stmts: Sequence[LIRStmt],
    buf_spaces: Mapping[str, AddressSpace],
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRAlloc):
            out.append(
                LIRAlloc(
                    name=s.name,
                    dtype=s.dtype,
                    shape=tuple(
                        _rewrite_address_spaces_expr(d, buf_spaces) for d in s.shape
                    ),
                    address_space=s.address_space,
                    init=(
                        None
                        if s.init is None
                        else _rewrite_address_spaces_expr(s.init, buf_spaces)
                    ),
                )
            )
        elif isinstance(s, LIRLet):
            out.append(
                LIRLet(
                    name=s.name,
                    value=_rewrite_address_spaces_expr(s.value, buf_spaces),
                    dtype=s.dtype,
                )
            )
        elif isinstance(s, LIRStore):
            new_space = (
                buf_spaces.get(s.buffer, s.address_space)
                if s.indices
                else s.address_space
            )
            out.append(
                LIRStore(
                    buffer=s.buffer,
                    indices=tuple(
                        _rewrite_address_spaces_expr(idx, buf_spaces)
                        for idx in s.indices
                    ),
                    value=_rewrite_address_spaces_expr(s.value, buf_spaces),
                    address_space=new_space,
                    op=s.op,
                )
            )
        elif isinstance(s, LIRFor):
            out.append(
                LIRFor(
                    var=s.var,
                    start=_rewrite_address_spaces_expr(s.start, buf_spaces),
                    stop=_rewrite_address_spaces_expr(s.stop, buf_spaces),
                    step=_rewrite_address_spaces_expr(s.step, buf_spaces),
                    body=_rewrite_address_spaces_stmts(s.body, buf_spaces),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=_rewrite_address_spaces_expr(s.cond, buf_spaces),
                    then_body=_rewrite_address_spaces_stmts(s.then_body, buf_spaces),
                    else_body=_rewrite_address_spaces_stmts(s.else_body, buf_spaces),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=_rewrite_address_spaces_stmts(s.body, buf_spaces),
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=s.params,
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _replace_at_path(
    stmts: tuple[LIRStmt, ...],
    path: tuple[int | str, ...],
    stmt_slice: tuple[int, int],
    replacement: LIRStmt,
) -> tuple[LIRStmt, ...]:
    """Replace ``stmts[start:stop]`` at ``path`` with ``replacement``."""
    if not path:
        start, stop = stmt_slice
        return (*stmts[:start], replacement, *stmts[stop:])

    stmt_idx = path[0]
    branch = path[1]
    rest = path[2:]
    assert isinstance(stmt_idx, int) and isinstance(branch, str)
    node = stmts[stmt_idx]

    if branch == "for":
        assert isinstance(node, LIRFor)
        new_node: LIRStmt = LIRFor(
            var=node.var,
            start=node.start,
            stop=node.stop,
            step=node.step,
            body=_replace_at_path(node.body, rest, stmt_slice, replacement),
            parallel=node.parallel,
            unroll=node.unroll,
            vector_lanes=node.vector_lanes,
        )
    elif branch == "while":
        assert isinstance(node, LIRWhile)
        new_node = LIRWhile(
            cond=node.cond,
            body=_replace_at_path(node.body, rest, stmt_slice, replacement),
            max_iters=node.max_iters,
            name=node.name,
            uniform=node.uniform,
        )
    elif branch == "then":
        assert isinstance(node, LIRIf)
        new_node = LIRIf(
            cond=node.cond,
            then_body=_replace_at_path(
                node.then_body, rest, stmt_slice, replacement
            ),
            else_body=node.else_body,
            uniform=node.uniform,
        )
    elif branch == "else":
        assert isinstance(node, LIRIf)
        new_node = LIRIf(
            cond=node.cond,
            then_body=node.then_body,
            else_body=_replace_at_path(
                node.else_body, rest, stmt_slice, replacement
            ),
            uniform=node.uniform,
        )
    elif branch == "region":
        assert isinstance(node, LIRAffineRegion)
        new_node = LIRAffineRegion(
            name=node.name,
            body=_replace_at_path(node.body, rest, stmt_slice, replacement),
            inputs=node.inputs,
            outputs=node.outputs,
            params=node.params,
        )
    else:
        raise ValueError(f"Unknown AST path branch {branch!r}")

    return (*stmts[:stmt_idx], new_node, *stmts[stmt_idx + 1 :])


def outline_affine_region(
    lir_kernel: LIRKernel,
    region_or_selector: AffineRegionCandidate | int | str = 0,
    *,
    name: str | None = None,
) -> OutlinedLIRProgram:
    """Outline a selected affine sub-region into a standalone :class:`LIRKernel`.

    Replaces the selected affine sub-region in ``lir_kernel`` with an
    :class:`LIRKernelCall` (``is_outlined_region=True``) and returns an
    :class:`OutlinedLIRProgram` containing both the rewritten enclosing host
    kernel and the standalone verified affine sub-kernel.
    """
    if isinstance(region_or_selector, AffineRegionCandidate):
        candidate = region_or_selector
    else:
        found = find_affine_regions(lir_kernel)
        if not found:
            raise ValueError(
                f"No outlineable affine regions found in kernel {lir_kernel.name!r}"
            )
        if isinstance(region_or_selector, int):
            if not (0 <= region_or_selector < len(found)):
                raise IndexError(
                    f"Affine region index {region_or_selector} out of range "
                    f"(found {len(found)} region(s))"
                )
            candidate = found[region_or_selector]
        elif isinstance(region_or_selector, str):
            matches = [c for c in found if c.region_id == region_or_selector]
            if not matches:
                avail = [c.region_id for c in found]
                raise KeyError(
                    f"Affine region {region_or_selector!r} not found; "
                    f"available: {avail}"
                )
            candidate = matches[0]
        else:
            raise TypeError(
                "region_or_selector must be an AffineRegionCandidate, int, or str; "
                f"got {type(region_or_selector).__name__}"
            )

    vars_scope, bufs_scope = _collect_scope_at_path(
        lir_kernel, candidate.path, candidate.stmt_slice[0]
    )

    callee_name = (
        name
        if name is not None
        else (
            candidate.region_id
            if candidate.explicit
            else f"{lir_kernel.name}_{candidate.region_id}"
        )
    )

    # Unwrap explicit LIRAffineRegion wrapper inside the outlined sub-kernel.
    sub_body = (
        candidate.stmts[0].body
        if candidate.explicit
        and len(candidate.stmts) == 1
        and isinstance(candidate.stmts[0], LIRAffineRegion)
        else candidate.stmts
    )

    params: list[LIRParam] = []
    call_args: list[LIRExpr | str] = []
    promoted_spaces: dict[str, AddressSpace] = {}

    # Outputs (including read-write buffers) first, then read-only inputs.
    for bname in candidate.outputs:
        bspec = bufs_scope[bname]
        # Buffer parameters of a standalone LIRKernel must live in GLOBAL space.
        if bspec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = bspec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=bspec.dtype,
                shape=bspec.shape,
                address_space=aspace,
                readonly=False,
            )
        )
        call_args.append(bname)

    for bname in candidate.inputs:
        bspec = bufs_scope[bname]
        if bspec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = bspec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=bspec.dtype,
                shape=bspec.shape,
                address_space=aspace,
                readonly=True,
            )
        )
        call_args.append(bname)

    for sname in candidate.scalar_params:
        sty = vars_scope[sname]
        params.append(
            LIRParam(
                name=sname,
                dtype=sty,
                shape=(),
                address_space=AddressSpace.PRIVATE,
            )
        )
        call_args.append(LIRVar(sname, sty))

    if promoted_spaces:
        sub_body = _rewrite_address_spaces_stmts(sub_body, promoted_spaces)

    sub_kernel = LIRKernel(
        name=callee_name,
        params=tuple(params),
        body=tuple(sub_body),
        return_type=None,
    )
    sub_errors = verify_lir(sub_kernel)
    if sub_errors:
        raise ValueError(
            f"Outlined affine sub-kernel {callee_name!r} failed verify_lir: "
            + "; ".join(sub_errors)
        )

    call_stmt = LIRKernelCall(
        callee=callee_name,
        args=tuple(call_args),
        result=None,
        is_outlined_region=True,
    )
    new_host_body = _replace_at_path(
        lir_kernel.body, candidate.path, candidate.stmt_slice, call_stmt
    )
    host_kernel = LIRKernel(
        name=lir_kernel.name,
        params=lir_kernel.params,
        body=new_host_body,
        return_type=lir_kernel.return_type,
    )
    host_errors = verify_lir(host_kernel)
    if host_errors:
        raise ValueError(
            f"Rewritten host kernel {host_kernel.name!r} failed verify_lir: "
            + "; ".join(host_errors)
        )

    outlined = OutlinedRegion(
        name=callee_name,
        kernel=sub_kernel,
        candidate=candidate,
        call_args=tuple(call_args),
        input_buffers=candidate.inputs,
        output_buffers=candidate.outputs,
        scalar_params=candidate.scalar_params,
    )
    return OutlinedLIRProgram(
        host_kernel=host_kernel,
        regions={callee_name: outlined},
        original_kernel=lir_kernel,
    )


def outline_affine_regions(
    lir_kernel: LIRKernel,
    selectors: Sequence[int | str] | None = None,
) -> OutlinedLIRProgram:
    """Outline multiple (or all discovered) affine regions from ``lir_kernel``."""
    cur_host = lir_kernel
    regions: dict[str, OutlinedRegion] = {}

    if selectors is None:
        while True:
            found = find_affine_regions(cur_host)
            if not found:
                break
            prog = outline_affine_region(cur_host, found[0])
            cur_host = prog.host_kernel
            regions.update(prog.regions)
    else:
        # Outline by region_id (resolving integer selectors against initial scan).
        initial = find_affine_regions(lir_kernel)
        target_ids: list[str] = []
        for sel in selectors:
            if isinstance(sel, int):
                target_ids.append(initial[sel].region_id)
            else:
                target_ids.append(sel)
        for rid in target_ids:
            prog = outline_affine_region(cur_host, rid)
            cur_host = prog.host_kernel
            regions.update(prog.regions)

    return OutlinedLIRProgram(
        host_kernel=cur_host,
        regions=regions,
        original_kernel=lir_kernel,
    )


# ---------------------------------------------------------------------------
# 3. LIR -> Loopy Translation & Specialization (LAZY loopy import ONLY!)
# ---------------------------------------------------------------------------


def _lir_type_to_numpy(dtype: LIRType) -> Any:
    import numpy as np

    mapping = {
        "f32": np.float32,
        "f64": np.float64,
        "i32": np.int32,
        "i64": np.int64,
        "u32": np.uint32,
        "u64": np.uint64,
        "bool": np.bool_,
    }
    return np.dtype(mapping[dtype.scalar])


def _resolve_loopy_target(target: str | Any) -> tuple[str, Any]:
    import loopy as lp

    if not isinstance(target, str):
        tname = type(target).__name__.lower()
        return tname, target
    key = target.strip().lower()
    if key in ("c", "c-source"):
        return "c", lp.CTarget()
    if key == "opencl":
        return "opencl", lp.OpenCLTarget()
    if key == "cuda":
        return "cuda", lp.CudaTarget()
    raise ValueError(
        f"Unsupported loopy target {target!r}; expected 'c', 'opencl', 'cuda', "
        "or a loopy Target instance"
    )


def _lir_expr_to_isl_str(
    expr: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
) -> str:
    """Format a strictly quasi-affine integer :class:`LIRExpr` as ISL text."""
    if isinstance(expr, LIRConst):
        return str(int(expr.value))
    if isinstance(expr, LIRVar):
        if expr.name in affine_aliases:
            return _lir_expr_to_isl_str(
                affine_aliases[expr.name], var_remap, affine_aliases
            )
        return var_remap.get(expr.name, expr.name)
    if isinstance(expr, LIRCast):
        return _lir_expr_to_isl_str(expr.expr, var_remap, affine_aliases)
    if isinstance(expr, LIRUnary) and expr.op == "-":
        inner = _lir_expr_to_isl_str(expr.operand, var_remap, affine_aliases)
        return f"(-({inner}))"
    if isinstance(expr, LIRBinary):
        lhs = _lir_expr_to_isl_str(expr.left, var_remap, affine_aliases)
        rhs = _lir_expr_to_isl_str(expr.right, var_remap, affine_aliases)
        if expr.op in ("+", "-", "*"):
            return f"({lhs} {expr.op} {rhs})"
        if expr.op == "//":
            return f"floor(({lhs}) / ({rhs}))"
        if expr.op == "%":
            return f"(({lhs}) mod ({rhs}))"
    raise ValueError(f"Expression {expr!r} is not representable as an ISL affine expr")


def _decompose_lower_bound(
    var_name: str,
    bound: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
) -> list[str]:
    """Emit ISL constraints for ``var_name >= bound``, splitting ``max(...)``."""
    if isinstance(bound, LIRBinary) and bound.op == "max":
        return _decompose_lower_bound(
            var_name, bound.left, var_remap, affine_aliases
        ) + _decompose_lower_bound(var_name, bound.right, var_remap, affine_aliases)
    b_str = _lir_expr_to_isl_str(bound, var_remap, affine_aliases)
    return [f"{b_str} <= {var_name}"]


def _decompose_upper_bound(
    var_name: str,
    bound: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
) -> list[str]:
    """Emit ISL constraints for ``var_name < bound``, splitting ``min(...)``."""
    if isinstance(bound, LIRBinary) and bound.op == "min":
        return _decompose_upper_bound(
            var_name, bound.left, var_remap, affine_aliases
        ) + _decompose_upper_bound(var_name, bound.right, var_remap, affine_aliases)
    b_str = _lir_expr_to_isl_str(bound, var_remap, affine_aliases)
    return [f"{var_name} < {b_str}"]


def _lir_expr_to_pymbolic(
    expr: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
    *,
    inline_aliases: bool = False,
) -> Any:
    """Convert an :class:`LIRExpr` into a ``pymbolic`` expression for ``loopy``."""
    import loopy as lp
    import pymbolic.primitives as prim

    if isinstance(expr, LIRConst):
        if expr.dtype.is_bool:
            return bool(expr.value)
        if expr.dtype.is_float:
            return float(expr.value)
        return int(expr.value)

    if isinstance(expr, LIRVar):
        if inline_aliases and expr.name in affine_aliases:
            return _lir_expr_to_pymbolic(
                affine_aliases[expr.name],
                var_remap,
                affine_aliases,
                inline_aliases=True,
            )
        return prim.Variable(var_remap.get(expr.name, expr.name))

    if isinstance(expr, LIRUnary):
        inner = _lir_expr_to_pymbolic(
            expr.operand, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        if expr.op == "-":
            return -inner
        if expr.op == "!":
            return prim.LogicalNot(inner)
        if expr.op == "~":
            return prim.BitwiseNot(inner)
        raise ValueError(f"Unsupported unary op {expr.op!r} in lir_to_loopy")

    if isinstance(expr, LIRBinary):
        lhs = _lir_expr_to_pymbolic(
            expr.left, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        rhs = _lir_expr_to_pymbolic(
            expr.right, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        op = expr.op
        if op == "+":
            return lhs + rhs
        if op == "-":
            return lhs - rhs
        if op == "*":
            return lhs * rhs
        if op == "/":
            return prim.Quotient(lhs, rhs)
        if op == "//":
            return prim.FloorDiv(lhs, rhs)
        if op == "%":
            return prim.Remainder(lhs, rhs)
        if op == "pow":
            return prim.Power(lhs, rhs)
        if op == "min":
            return prim.Min((lhs, rhs))
        if op == "max":
            return prim.Max((lhs, rhs))
        if op in ("==", "!=", "<", "<=", ">", ">="):
            return prim.Comparison(lhs, op, rhs)
        if op == "&&":
            return prim.LogicalAnd((lhs, rhs))
        if op == "||":
            return prim.LogicalOr((lhs, rhs))
        raise ValueError(f"Unsupported binary op {op!r} in lir_to_loopy")

    if isinstance(expr, LIRSelect):
        return prim.If(
            _lir_expr_to_pymbolic(
                expr.cond, var_remap, affine_aliases, inline_aliases=inline_aliases
            ),
            _lir_expr_to_pymbolic(
                expr.then_val,
                var_remap,
                affine_aliases,
                inline_aliases=inline_aliases,
            ),
            _lir_expr_to_pymbolic(
                expr.else_val,
                var_remap,
                affine_aliases,
                inline_aliases=inline_aliases,
            ),
        )

    if isinstance(expr, LIRLoad):
        if not expr.indices:
            return prim.Variable(var_remap.get(expr.buffer, expr.buffer))
        # Inline affine aliases inside subscripts so loopy keeps exact affine access!
        idxs = tuple(
            _lir_expr_to_pymbolic(
                idx, var_remap, affine_aliases, inline_aliases=True
            )
            for idx in expr.indices
        )
        return prim.Subscript(prim.Variable(expr.buffer), idxs)

    if isinstance(expr, LIRCall):
        args_p = tuple(
            _lir_expr_to_pymbolic(
                a, var_remap, affine_aliases, inline_aliases=inline_aliases
            )
            for a in expr.args
        )
        return prim.Call(prim.Variable(expr.func), args_p)

    if isinstance(expr, LIRCast):
        inner = _lir_expr_to_pymbolic(
            expr.expr, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        return lp.TypeCast(_lir_type_to_numpy(expr.dtype), inner)

    raise TypeError(f"Unsupported LIRExpr in lir_to_loopy: {type(expr).__name__}")


def _extract_emitted_c_arg_order(cgr: Any) -> tuple[str, ...]:
    """Extract exact parameter names emitted by ``loopy`` from its codegen AST."""
    if not getattr(cgr, "device_programs", None):
        return ()

    def _decl_name(decl: Any) -> str:
        cur = decl
        while hasattr(cur, "subdecl"):
            cur = cur.subdecl
        return str(cur.name)

    dp = cgr.device_programs[0]
    ast_node = getattr(dp, "ast", None)
    if ast_node is None or not hasattr(ast_node, "contents"):
        return ()
    for item in ast_node.contents:
        if hasattr(item, "fdecl"):
            fd = item.fdecl
            while not hasattr(fd, "arg_decls") and hasattr(fd, "subdecl"):
                fd = fd.subdecl
            if hasattr(fd, "arg_decls"):
                return tuple(_decl_name(d) for d in fd.arg_decls)
    return ()


def _subst_lir_var_simple(expr: LIRExpr, var: str, repl: LIRExpr) -> LIRExpr:
    """Substitute ``LIRVar(var)`` with ``repl`` inside a pure affine ``LIRExpr``."""
    if isinstance(expr, LIRVar):
        return repl if expr.name == var else expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op, _subst_lir_var_simple(expr.operand, var, repl), expr.dtype
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _subst_lir_var_simple(expr.left, var, repl),
            _subst_lir_var_simple(expr.right, var, repl),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_subst_lir_var_simple(expr.expr, var, repl), expr.dtype)
    return expr


def _collect_param_index_assumptions(
    lir_kernel: LIRKernel,
    int_params: set[str],
) -> tuple[list[str], set[str]]:
    """Infer ISL parameter-bound assumptions for parameter-indexed subscripts.

    When an affine region is outlined from an enclosing CSR, chunked-ragged, or
    ``LIRWhile`` loop, outer indices such as ``row``, ``p``, ``p_chunk``, or
    ``node`` become scalar ``ValueArg``s indexing buffer parameters like
    ``vals[p, bi, bj]`` or ``vals[p_chunk + dp]``. Emitting the corresponding
    parameter range assumptions (``0 <= p < nnz``, ``0 <= p_chunk`` and
    ``p_chunk + 3 < nnz``) allows ``loopy``'s static bounds checker (including
    on ``loopy`` main / ``namedisl``) to establish in-bounds accesses cleanly.
    """
    buf_shapes: dict[str, tuple[LIRExpr, ...]] = {
        p.name: p.shape for p in lir_kernel.params if p.is_buffer
    }
    clauses: list[str] = []
    seen_clauses: set[str] = set()
    used_params: set[str] = set()

    def _add_clause(clause: str, params_used: set[str]) -> None:
        if clause not in seen_clauses:
            seen_clauses.add(clause)
            clauses.append(clause)
            used_params.update(params_used)

    def _note_access(
        buf_name: str,
        indices: Sequence[LIRExpr],
        loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]],
    ) -> None:
        shape = buf_shapes.get(buf_name)
        if shape is None or len(indices) != len(shape):
            return
        all_affine = int_params | set(loop_bounds)
        for idx_expr, dim_expr in zip(indices, shape, strict=True):
            if not is_affine_expr(dim_expr, int_params, allow_piecewise=False):
                continue
            dvars: set[str] = set()
            _collect_expr_refs(dim_expr, dvars, set())
            dim_isl = _lir_expr_to_isl_str(dim_expr, {}, {})

            if is_affine_expr(idx_expr, int_params, allow_piecewise=False):
                ivars: set[str] = set()
                _collect_expr_refs(idx_expr, ivars, set())
                if not ivars:
                    continue
                idx_isl = _lir_expr_to_isl_str(idx_expr, {}, {})
                _add_clause(
                    f"0 <= {idx_isl} and {idx_isl} < {dim_isl}",
                    ivars | dvars,
                )
            elif is_affine_expr(idx_expr, all_affine, allow_piecewise=False):
                ivars = set()
                _collect_expr_refs(idx_expr, ivars, set())
                used_p = ivars & int_params
                used_l = ivars & set(loop_bounds)
                if not used_p or len(used_l) != 1:
                    continue
                lv = next(iter(used_l))
                lo_b, hi_b = loop_bounds[lv]
                if not is_affine_expr(
                    lo_b, int_params, allow_piecewise=False
                ) or not is_affine_expr(hi_b, int_params, allow_piecewise=False):
                    continue
                one = LIRConst(1, LIRType("i64"))
                hi_last = LIRBinary("-", hi_b, one, LIRType("i64"))
                lo_e = _subst_lir_var_simple(idx_expr, lv, lo_b)
                hi_e = _subst_lir_var_simple(idx_expr, lv, hi_last)
                if not is_affine_expr(
                    lo_e, int_params, allow_piecewise=False
                ) or not is_affine_expr(hi_e, int_params, allow_piecewise=False):
                    continue
                p_all = set(dvars)
                _collect_expr_refs(lo_e, p_all, set())
                _collect_expr_refs(hi_e, p_all, set())
                lo_isl = _lir_expr_to_isl_str(lo_e, {}, {})
                hi_isl = _lir_expr_to_isl_str(hi_e, {}, {})
                _add_clause(
                    f"0 <= {lo_isl} and {lo_isl} < {dim_isl} "
                    f"and 0 <= {hi_isl} and {hi_isl} < {dim_isl}",
                    p_all & int_params,
                )

    def _walk_expr(
        expr: LIRExpr, loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]]
    ) -> None:
        if isinstance(expr, LIRUnary):
            _walk_expr(expr.operand, loop_bounds)
        elif isinstance(expr, LIRBinary):
            _walk_expr(expr.left, loop_bounds)
            _walk_expr(expr.right, loop_bounds)
        elif isinstance(expr, LIRSelect):
            _walk_expr(expr.cond, loop_bounds)
            _walk_expr(expr.then_val, loop_bounds)
            _walk_expr(expr.else_val, loop_bounds)
        elif isinstance(expr, LIRLoad):
            _note_access(expr.buffer, expr.indices, loop_bounds)
            for idx in expr.indices:
                _walk_expr(idx, loop_bounds)
        elif isinstance(expr, LIRCall):
            for arg in expr.args:
                _walk_expr(arg, loop_bounds)
        elif isinstance(expr, LIRCast):
            _walk_expr(expr.expr, loop_bounds)

    def _walk_stmts(
        stmts: Sequence[LIRStmt], loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]]
    ) -> None:
        for s in stmts:
            if isinstance(s, LIRAlloc):
                if s.init is not None:
                    _walk_expr(s.init, loop_bounds)
            elif isinstance(s, LIRLet):
                _walk_expr(s.value, loop_bounds)
            elif isinstance(s, LIRStore):
                if s.indices:
                    _note_access(s.buffer, s.indices, loop_bounds)
                    for idx in s.indices:
                        _walk_expr(idx, loop_bounds)
                _walk_expr(s.value, loop_bounds)
            elif isinstance(s, LIRFor):
                next_bounds = dict(loop_bounds)
                next_bounds[s.var] = (s.start, s.stop)
                _walk_stmts(s.body, next_bounds)
            elif isinstance(s, LIRIf):
                _walk_expr(s.cond, loop_bounds)
                _walk_stmts(s.then_body, loop_bounds)
                _walk_stmts(s.else_body, loop_bounds)
            elif isinstance(s, LIRAffineRegion):
                _walk_stmts(s.body, loop_bounds)

    _walk_stmts(lir_kernel.body, {})
    return clauses, used_params


def lir_to_loopy(
    lir_kernel: LIRKernel,
    *,
    target: str | Any = "c",
) -> Any:
    """Translate a strictly affine :class:`LIRKernel` to a ``loopy.TranslationUnit``.

    Imports ``loopy`` and ``pymbolic`` lazily on invocation. Raises
    :class:`ValueError` if ``lir_kernel`` fails :func:`verify_lir` or is not
    strictly quasi-affine.
    """
    import loopy as lp
    import pymbolic.primitives as prim

    errors = verify_lir(lir_kernel)
    if errors:
        raise ValueError(
            f"Cannot lower invalid LIRKernel {lir_kernel.name!r} to loopy: "
            + "; ".join(errors)
        )

    int_params = {
        p.name for p in lir_kernel.params if not p.is_buffer and p.dtype.is_int
    }
    if not is_affine_region(lir_kernel.body, affine_vars=int_params):
        raise ValueError(
            f"LIRKernel {lir_kernel.name!r} is not strictly quasi-affine and "
            "cannot be lowered to LoopyBackend directly; outline affine "
            "sub-regions first with find_affine_regions() / outline_affine_region()."
        )

    _tname, lp_target = _resolve_loopy_target(target)

    # Determine which buffer parameters are read / written.
    _lv, bufs_read, bufs_written, _osw, _td, _lvs, _hl = _analyze_stmts_io(
        lir_kernel.body
    )

    kernel_data: list[Any] = []
    used_names: set[str] = set()
    scalar_alloc_names: set[str] = set()

    for p in lir_kernel.params:
        used_names.add(p.name)
        np_dt = _lir_type_to_numpy(p.dtype)
        if p.is_buffer:
            shape_pym = tuple(
                _lir_expr_to_pymbolic(dim, {}, {}, inline_aliases=True)
                for dim in p.shape
            )
            is_out = (p.name in bufs_written) and (not p.readonly)
            is_in = (p.name in bufs_read) or (not is_out)
            kernel_data.append(
                lp.GlobalArg(
                    p.name,
                    dtype=np_dt,
                    shape=shape_pym,
                    is_input=is_in,
                    is_output=is_out,
                )
            )
        else:
            kernel_data.append(lp.ValueArg(p.name, dtype=np_dt))

    domains: list[str] = []
    instructions: list[Any] = []
    used_inames: set[str] = set()
    insn_counter = 0

    def _fresh_insn_id(prefix: str = "insn") -> str:
        nonlocal insn_counter
        iid = f"{prefix}_{insn_counter}"
        insn_counter += 1
        return iid

    def _alloc_iname(base: str) -> str:
        if base not in used_inames and base not in used_names:
            used_inames.add(base)
            return base
        k = 1
        while f"{base}_{k}" in used_inames or f"{base}_{k}" in used_names:
            k += 1
        chosen = f"{base}_{k}"
        used_inames.add(chosen)
        return chosen

    def _alloc_temp_name(base: str) -> str:
        if base not in used_names and base not in used_inames:
            used_names.add(base)
            return base
        k = 1
        while f"{base}_{k}" in used_names or f"{base}_{k}" in used_inames:
            k += 1
        chosen = f"{base}_{k}"
        used_names.add(chosen)
        return chosen

    def _emit_stmts(
        stmts: Sequence[LIRStmt],
        inames: tuple[str, ...],
        constraints: tuple[str, ...],
        predicates: frozenset[Any],
        var_remap: dict[str, str],
        affine_aliases: dict[str, LIRExpr],
        prev_ids: list[str],
    ) -> list[str]:
        cur_prev = list(prev_ids)
        local_remap = dict(var_remap)
        local_aliases = dict(affine_aliases)
        local_int_vars = set(int_params) | set(inames) | set(local_aliases)

        for stmt in stmts:
            if isinstance(stmt, LIRAffineRegion):
                cur_prev = _emit_stmts(
                    stmt.body,
                    inames,
                    constraints,
                    predicates,
                    local_remap,
                    local_aliases,
                    cur_prev,
                )

            elif isinstance(stmt, LIRAlloc):
                tname = _alloc_temp_name(stmt.name)
                local_remap[stmt.name] = tname
                np_dt = _lir_type_to_numpy(stmt.dtype)
                lp_aspace = (
                    lp.AddressSpace.LOCAL
                    if stmt.address_space is AddressSpace.SHARED
                    else lp.AddressSpace.PRIVATE
                )
                if not stmt.is_buffer:
                    scalar_alloc_names.add(tname)
                    kernel_data.append(
                        lp.TemporaryVariable(
                            tname,
                            dtype=np_dt,
                            shape=(),
                            address_space=lp_aspace,
                        )
                    )
                    if stmt.init is not None:
                        iid = _fresh_insn_id(f"init_{tname}")
                        instructions.append(
                            lp.Assignment(
                                prim.Variable(tname),
                                _lir_expr_to_pymbolic(
                                    stmt.init, local_remap, local_aliases
                                ),
                                id=iid,
                                within_inames=frozenset(inames),
                                predicates=predicates,
                                depends_on=frozenset(cur_prev),
                            )
                        )
                        cur_prev = [iid]
                else:
                    shape_pym = tuple(
                        _lir_expr_to_pymbolic(
                            d, local_remap, local_aliases, inline_aliases=True
                        )
                        for d in stmt.shape
                    )
                    kernel_data.append(
                        lp.TemporaryVariable(
                            tname,
                            dtype=np_dt,
                            shape=shape_pym,
                            address_space=lp_aspace,
                        )
                    )
                    if stmt.init is not None:
                        init_inames: list[str] = []
                        init_constraints = list(constraints)
                        for ax, dim in enumerate(stmt.shape):
                            iname = _alloc_iname(f"__init_{tname}_{ax}")
                            init_inames.append(iname)
                            dim_isl = _lir_expr_to_isl_str(
                                dim, local_remap, local_aliases
                            )
                            init_constraints.append(f"0 <= {iname} < {dim_isl}")
                        all_init_inames = (*inames, *init_inames)
                        dom_str = (
                            f"{{ [{', '.join(all_init_inames)}] : "
                            f"{' and '.join(init_constraints)} }}"
                        )
                        domains.append(dom_str)
                        iid = _fresh_insn_id(f"init_{tname}")
                        instructions.append(
                            lp.Assignment(
                                prim.Subscript(
                                    prim.Variable(tname),
                                    tuple(prim.Variable(n) for n in init_inames),
                                ),
                                _lir_expr_to_pymbolic(
                                    stmt.init, local_remap, local_aliases
                                ),
                                id=iid,
                                within_inames=frozenset(all_init_inames),
                                predicates=predicates,
                                depends_on=frozenset(cur_prev),
                            )
                        )
                        cur_prev = [iid]

            elif isinstance(stmt, LIRLet):
                # Track pure affine integer lets as inlined aliases for subscripts.
                if is_affine_expr(
                    stmt.value, local_int_vars, allow_piecewise=False
                ):
                    local_aliases[stmt.name] = stmt.value
                    local_int_vars.add(stmt.name)
                tname = _alloc_temp_name(stmt.name)
                local_remap[stmt.name] = tname
                np_dt = _lir_type_to_numpy(stmt.resolved_dtype)
                kernel_data.append(
                    lp.TemporaryVariable(
                        tname,
                        dtype=np_dt,
                        shape=(),
                        address_space=lp.AddressSpace.PRIVATE,
                    )
                )
                iid = _fresh_insn_id(f"let_{tname}")
                instructions.append(
                    lp.Assignment(
                        prim.Variable(tname),
                        _lir_expr_to_pymbolic(
                            stmt.value, local_remap, local_aliases
                        ),
                        id=iid,
                        within_inames=frozenset(inames),
                        predicates=predicates,
                        depends_on=frozenset(cur_prev),
                    )
                )
                cur_prev = [iid]

            elif isinstance(stmt, LIRStore):
                target_buf = local_remap.get(stmt.buffer, stmt.buffer)
                if not stmt.indices:
                    lhs: Any = prim.Variable(target_buf)
                else:
                    idxs = tuple(
                        _lir_expr_to_pymbolic(
                            idx, local_remap, local_aliases, inline_aliases=True
                        )
                        for idx in stmt.indices
                    )
                    lhs = prim.Subscript(prim.Variable(target_buf), idxs)
                val_p = _lir_expr_to_pymbolic(
                    stmt.value, local_remap, local_aliases
                )
                if stmt.op is None:
                    rhs = val_p
                elif stmt.op == "+":
                    rhs = lhs + val_p
                elif stmt.op == "-":
                    rhs = lhs - val_p
                elif stmt.op == "*":
                    rhs = lhs * val_p
                elif stmt.op == "/":
                    rhs = prim.Quotient(lhs, val_p)
                else:
                    raise ValueError(f"Unsupported store op {stmt.op!r}")
                iid = _fresh_insn_id("store")
                instructions.append(
                    lp.Assignment(
                        lhs,
                        rhs,
                        id=iid,
                        within_inames=frozenset(inames),
                        predicates=predicates,
                        depends_on=frozenset(cur_prev),
                    )
                )
                cur_prev = [iid]

            elif isinstance(stmt, LIRFor):
                lp_iname = _alloc_iname(stmt.var)
                loop_remap = dict(local_remap)
                loop_remap[stmt.var] = lp_iname

                lb_cs = _decompose_lower_bound(
                    lp_iname, stmt.start, local_remap, local_aliases
                )
                ub_cs = _decompose_upper_bound(
                    lp_iname, stmt.stop, local_remap, local_aliases
                )
                step_cs: list[str] = []
                if isinstance(stmt.step, LIRConst) and int(stmt.step.value) > 1:
                    s_val = int(stmt.step.value)
                    start_isl = _lir_expr_to_isl_str(
                        stmt.start, local_remap, local_aliases
                    )
                    step_cs.append(f"({lp_iname} - ({start_isl})) % {s_val} = 0")

                new_inames = (*inames, lp_iname)
                new_constraints = (*constraints, *lb_cs, *ub_cs, *step_cs)

                before_count = len(instructions)
                cur_prev = _emit_stmts(
                    stmt.body,
                    new_inames,
                    new_constraints,
                    predicates,
                    loop_remap,
                    local_aliases,
                    cur_prev,
                )
                if len(instructions) > before_count:
                    dom_str = (
                        f"{{ [{', '.join(new_inames)}] : "
                        f"{' and '.join(new_constraints)} }}"
                    )
                    if dom_str not in domains:
                        domains.append(dom_str)

            elif isinstance(stmt, LIRIf):
                cond_p = _lir_expr_to_pymbolic(
                    stmt.cond, local_remap, local_aliases, inline_aliases=True
                )
                then_prev = _emit_stmts(
                    stmt.then_body,
                    inames,
                    constraints,
                    predicates | {cond_p},
                    local_remap,
                    local_aliases,
                    cur_prev,
                )
                if stmt.else_body:
                    else_prev = _emit_stmts(
                        stmt.else_body,
                        inames,
                        constraints,
                        predicates | {prim.LogicalNot(cond_p)},
                        local_remap,
                        local_aliases,
                        cur_prev,
                    )
                    cur_prev = list(dict.fromkeys([*then_prev, *else_prev]))
                else:
                    cur_prev = then_prev

            elif isinstance(stmt, LIRBarrier):
                iid = _fresh_insn_id("barrier")
                instructions.append(
                    lp.BarrierInstruction(
                        id=iid,
                        synchronization_kind=(
                            "local"
                            if stmt.scope is AddressSpace.SHARED
                            else "global"
                        ),
                        within_inames=frozenset(inames),
                        depends_on=frozenset(cur_prev),
                    )
                )
                cur_prev = [iid]

            else:
                raise ValueError(
                    f"Unsupported statement {type(stmt).__name__} in lir_to_loopy"
                )

        return cur_prev

    _emit_stmts(lir_kernel.body, (), (), frozenset(), {}, {}, [])

    # Prune prefix domains subsumed by deeper child domains with identical prefix.
    pruned_domains: list[str] = []
    if not domains:
        pruned_domains = ["{ : }"]
    else:
        # Keep every distinct domain leaf (loopy accepts domain forests directly).
        # Drop any shorter domain whose iname set is a strict subset of a later
        # domain that already includes all of its constraints.
        seen_sets: list[tuple[frozenset[str], str]] = []
        for dom in domains:
            head = dom.split(":", 1)[0]
            bracket = head[head.find("[") + 1 : head.find("]")]
            in_set = frozenset(x.strip() for x in bracket.split(",") if x.strip())
            seen_sets.append((in_set, dom))
        for idx, (in_set, dom) in enumerate(seen_sets):
            subsumed = False
            for jdx, (other_set, other_dom) in enumerate(seen_sets):
                if idx != jdx and in_set < other_set:
                    # Check all constraints in dom appear in other_dom.
                    c_part = dom.split(":", 1)[1].rstrip(" }").strip()
                    if c_part in other_dom:
                        subsumed = True
                        break
            if not subsumed:
                pruned_domains.append(dom)

    tunit = lp.make_kernel(
        pruned_domains,
        instructions,
        kernel_data,
        name=lir_kernel.name,
        target=lp_target,
        lang_version=(2018, 2),
    )
    assumption_clauses, assumption_params = _collect_param_index_assumptions(
        lir_kernel, int_params
    )
    if assumption_clauses:
        import islpy as isl

        from loopty.verify.named import to_named_set

        param_list = ", ".join(sorted(assumption_params))
        bset = isl.BasicSet(
            f"[{param_list}] -> {{ : {' and '.join(assumption_clauses)} }}"
        )
        tunit = lp.assume(tunit, to_named_set(bset))
    return tunit


def _apply_loopy_transform(tunit: Any, transform: Any) -> tuple[Any, str]:
    """Apply a callable or declarative tuple transform to a ``loopy`` tunit."""
    import loopy as lp

    if callable(transform):
        label = getattr(transform, "__name__", repr(transform))
        return transform(tunit), label
    if isinstance(transform, tuple) and transform and isinstance(transform[0], str):
        op_name = transform[0]
        fn = getattr(lp, op_name, None)
        if not callable(fn):
            raise ValueError(f"Unknown loopy transform {op_name!r}")
        if len(transform) >= 2 and isinstance(transform[-1], Mapping):
            pos_args = transform[1:-1]
            kw_args = dict(transform[-1])
        else:
            pos_args = transform[1:]
            kw_args = {}
        return fn(tunit, *pos_args, **kw_args), f"loopy.{op_name}"
    raise TypeError(
        "Each transform must be a callable(tunit) -> tunit or a tuple "
        f"(loopy_fn_name, *args[, kwargs_dict]); got {transform!r}"
    )


def specialize_region_with_loopy(
    outlined_region: OutlinedRegion | LIRKernel,
    *,
    transforms: Sequence[Callable[[Any], Any] | tuple[Any, ...]] = (),
    target: str | Any = "c",
) -> SpecializedLoopyRegion:
    """Translate an outlined affine region to ``loopy``, transform, and emit code.

    Accepts either an :class:`OutlinedRegion` or a standalone affine
    :class:`LIRKernel`. Lazily imports ``loopy`` only when invoked.
    """
    import loopy as lp

    lir_kernel = (
        outlined_region.kernel
        if isinstance(outlined_region, OutlinedRegion)
        else outlined_region
    )
    target_name, lp_target = _resolve_loopy_target(target)
    tunit = lir_to_loopy(lir_kernel, target=lp_target)

    applied: list[str] = []
    for tf in transforms:
        tunit, label = _apply_loopy_transform(tunit, tf)
        applied.append(label)

    cgr = lp.generate_code_v2(tunit)
    code = cgr.device_code()
    arg_order = _extract_emitted_c_arg_order(cgr)
    if not arg_order:
        arg_order = tuple(a.name for a in tunit.default_entrypoint.args)

    return SpecializedLoopyRegion(
        name=lir_kernel.name,
        lir_kernel=lir_kernel,
        loopy_tunit=tunit,
        loopy_kernel=tunit.default_entrypoint,
        target=target_name,
        code=code,
        arg_order=arg_order,
        transforms_applied=tuple(applied),
    )


# ---------------------------------------------------------------------------
# 4. Pure-LIR C99 & Hybrid LIR + Loopy Native Execution
# ---------------------------------------------------------------------------


def _find_c_compiler() -> str:
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found is not None:
            return found
    raise RuntimeError("No C compiler (cc/gcc/clang) found on PATH")


def _lir_type_to_ctypes(dtype: LIRType) -> Any:
    mapping = {
        "f32": ctypes.c_float,
        "f64": ctypes.c_double,
        "i32": ctypes.c_int32,
        "i64": ctypes.c_int64,
        "u32": ctypes.c_uint32,
        "u64": ctypes.c_uint64,
        "bool": ctypes.c_bool,
    }
    return mapping[dtype.scalar]


def _prepare_ctypes_call(
    kernel: LIRKernel,
    args: Mapping[str, Any],
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Build ctypes ``argtypes``, marshaled call values, and output array dict."""
    import numpy as np

    from loopty.ir._lir_shapes import (
        solve_lir_symbolic_sizes,
        validate_lir_buffer_shapes,
    )

    sizes = solve_lir_symbolic_sizes(kernel.params, args)
    validate_lir_buffer_shapes(kernel.name, kernel.params, args, sizes)

    argtypes: list[Any] = []
    call_vals: list[Any] = []
    outputs: dict[str, Any] = {}

    for p in kernel.params:
        if p.name not in args:
            raise KeyError(
                f"Missing argument {p.name!r} for kernel {kernel.name!r}"
            )
        val = args[p.name]
        c_scalar = _lir_type_to_ctypes(p.dtype)
        if p.is_buffer:
            np_dt = _lir_type_to_numpy(p.dtype)
            arr = np.ascontiguousarray(val, dtype=np_dt)
            if not p.readonly and arr is not val and isinstance(val, np.ndarray):
                # Keep caller array synced if non-contiguous copy was made.
                outputs[p.name] = arr
            elif not p.readonly:
                outputs[p.name] = arr
            argtypes.append(ctypes.POINTER(c_scalar))
            call_vals.append(arr.ctypes.data_as(ctypes.POINTER(c_scalar)))
        else:
            argtypes.append(c_scalar)
            if p.dtype.is_bool:
                call_vals.append(bool(val))
            elif p.dtype.is_float:
                call_vals.append(float(val))
            else:
                call_vals.append(int(val))

    return argtypes, call_vals, outputs


def execute_lir_c(
    kernel: LIRKernel,
    args: Mapping[str, Any],
    *,
    callees: Sequence[LIRKernel] = (),
    extra_cflags: Sequence[str] = (),
) -> tuple[dict[str, Any], str]:
    """Compile and execute a pure-LIR :class:`LIRKernel` as C99 (zero ``loopy``)."""
    errors = verify_lir(kernel)
    if errors:
        raise ValueError(
            f"Invalid LIRKernel {kernel.name!r}: " + "; ".join(errors)
        )
    cc = _find_c_compiler()
    c_source = emit_c(
        kernel,
        openmp=False,
        callees=callees,
        emit_callee_defs=bool(callees),
    )

    with tempfile.TemporaryDirectory(prefix="loopty_lir_c_") as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / f"{kernel.name}.c"
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = tmp / f"lib{kernel.name}{suffix}"
        src_path.write_text(c_source, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Werror",
            "-shared",
            "-fPIC",
            *extra_cflags,
            str(src_path),
            "-o",
            str(lib_path),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"LIR C99 compilation failed ({res.returncode}):\n"
                f"STDERR:\n{res.stderr}\nSOURCE:\n{c_source}"
            )
        lib = ctypes.CDLL(str(lib_path))
        fn = getattr(lib, kernel.name)
        argtypes, call_vals, outputs = _prepare_ctypes_call(kernel, args)
        fn.argtypes = argtypes
        fn.restype = (
            None
            if kernel.return_type is None
            else _lir_type_to_ctypes(kernel.return_type)
        )
        fn(*call_vals)
        return outputs, c_source


def _rewrite_callee_names(
    stmts: tuple[LIRStmt, ...],
    rename_map: Mapping[str, str],
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRKernelCall) and s.callee in rename_map:
            out.append(
                LIRKernelCall(
                    callee=rename_map[s.callee],
                    args=s.args,
                    result=s.result,
                    result_dtype=s.result_dtype,
                    is_outlined_region=s.is_outlined_region,
                )
            )
        elif isinstance(s, LIRFor):
            out.append(
                LIRFor(
                    var=s.var,
                    start=s.start,
                    stop=s.stop,
                    step=s.step,
                    body=_rewrite_callee_names(s.body, rename_map),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                LIRWhile(
                    cond=s.cond,
                    body=_rewrite_callee_names(s.body, rename_map),
                    max_iters=s.max_iters,
                    name=s.name,
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=s.cond,
                    then_body=_rewrite_callee_names(s.then_body, rename_map),
                    else_body=_rewrite_callee_names(s.else_body, rename_map),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=_rewrite_callee_names(s.body, rename_map),
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=s.params,
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _format_c_param(p: LIRParam) -> str:
    if p.is_buffer:
        qual = (
            "const "
            if (p.readonly or p.address_space is AddressSpace.CONSTANT)
            else ""
        )
        return f"{qual}{p.dtype.c_type} *__restrict__ {p.name}"
    return f"{p.dtype.c_type} {p.name}"


def execute_hybrid_lir_loopy(
    outlined_program: OutlinedLIRProgram,
    specializations: Mapping[str, SpecializedLoopyRegion],
    args: Mapping[str, Any],
    *,
    extra_cflags: Sequence[str] = (),
) -> HybridExecutionResult:
    """Compile and execute enclosing non-affine LIR invoking Loopy inner kernels.

    Compiles the enclosing non-affine ``outlined_program.host_kernel`` with
    strict ``-std=c99 -Wall -Wextra -Werror`` and links it natively against
    each ``loopy``-specialized C99 affine inner kernel, automatically bridging
    any unused ``ValueArg`` parameters pruned by ``loopy``.
    """
    missing = set(outlined_program.regions) - set(specializations)
    if missing:
        raise KeyError(
            f"Missing Loopy specialization(s) for outlined region(s): {sorted(missing)}"
        )
    for rname, spec in specializations.items():
        if spec.target != "c":
            raise ValueError(
                f"execute_hybrid_lir_loopy links C-target Loopy specializations; "
                f"region {rname!r} has target {spec.target!r}"
            )

    cc = _find_c_compiler()

    # Build ABI bridges where loopy pruned or reordered parameters.
    rename_map: dict[str, str] = {}
    bridge_lines: list[str] = []
    direct_callees: list[LIRKernel] = []

    for rname, region in outlined_program.regions.items():
        spec = specializations[rname]
        param_by_name = {p.name: p for p in region.kernel.params}
        expected_order = tuple(p.name for p in region.kernel.params)
        if spec.arg_order == expected_order:
            direct_callees.append(region.kernel)
        else:
            bridge_name = f"__loopty_bridge_{rname}"
            rename_map[rname] = bridge_name
            lp_sig = ", ".join(
                _format_c_param(param_by_name[aname]) for aname in spec.arg_order
            )
            full_sig = ", ".join(
                _format_c_param(p) for p in region.kernel.params
            )
            unused = [nm for nm in expected_order if nm not in spec.arg_order]
            void_casts = "".join(f"    (void){nm};\n" for nm in unused)
            fwd_args = ", ".join(spec.arg_order)
            bridge_lines.append(
                f"extern void {rname}({lp_sig or 'void'});\n"
                f"static void {bridge_name}({full_sig or 'void'}) {{\n"
                f"{void_casts}"
                f"    {rname}({fwd_args});\n"
                f"}}\n"
            )

    host_to_emit = (
        LIRKernel(
            name=outlined_program.host_kernel.name,
            params=outlined_program.host_kernel.params,
            body=_rewrite_callee_names(
                outlined_program.host_kernel.body, rename_map
            ),
            return_type=outlined_program.host_kernel.return_type,
        )
        if rename_map
        else outlined_program.host_kernel
    )

    host_c = emit_c(
        host_to_emit,
        openmp=False,
        callees=tuple(direct_callees),
        emit_callee_defs=False,
    )
    if bridge_lines:
        # Insert bridge definitions right before the host kernel function.
        ret_ty = (
            "void"
            if host_to_emit.return_type is None
            else host_to_emit.return_type.c_type
        )
        sig_marker = f"{ret_ty} {host_to_emit.name}("
        idx = host_c.find(sig_marker)
        assert idx >= 0
        host_c = host_c[:idx] + "\n".join(bridge_lines) + "\n" + host_c[idx:]

    with tempfile.TemporaryDirectory(prefix="loopty_hybrid_") as tmpdir:
        tmp = Path(tmpdir)
        obj_files: list[Path] = []

        # 1. Compile enclosing non-affine LIR host kernel with strict warnings.
        host_src = tmp / f"{host_to_emit.name}_host.c"
        host_obj = tmp / f"{host_to_emit.name}_host.o"
        host_src.write_text(host_c, encoding="utf-8")
        res = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Werror",
                "-fPIC",
                "-c",
                *extra_cflags,
                str(host_src),
                "-o",
                str(host_obj),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Hybrid host LIR C99 compilation failed ({res.returncode}):\n"
                f"STDERR:\n{res.stderr}\nSOURCE:\n{host_c}"
            )
        obj_files.append(host_obj)

        # 2. Compile each loopy-specialized affine inner kernel verbatim.
        spec_codes: dict[str, str] = {}
        for rname, spec in specializations.items():
            spec_codes[rname] = spec.code
            reg_src = tmp / f"loopy_{rname}.c"
            reg_obj = tmp / f"loopy_{rname}.o"
            # Ensure math.h is available if loopy emits sqrt/exp/fabs/etc.
            reg_code = "#include <math.h>\n" + spec.code
            reg_src.write_text(reg_code, encoding="utf-8")
            res = subprocess.run(
                [
                    cc,
                    "-std=c99",
                    "-O2",
                    "-fPIC",
                    "-c",
                    *extra_cflags,
                    str(reg_src),
                    "-o",
                    str(reg_obj),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Loopy specialized region {rname!r} compilation failed "
                    f"({res.returncode}):\nSTDERR:\n{res.stderr}\n"
                    f"SOURCE:\n{reg_code}"
                )
            obj_files.append(reg_obj)

        # 3. Link host LIR + Loopy specialized inner kernels into one shared library.
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = tmp / f"lib{host_to_emit.name}_hybrid{suffix}"
        res = subprocess.run(
            [
                cc,
                "-shared",
                "-fPIC",
                *(str(o) for o in obj_files),
                "-o",
                str(lib_path),
                "-lm",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Hybrid LIR+Loopy linking failed ({res.returncode}):\n"
                f"STDERR:\n{res.stderr}"
            )

        lib = ctypes.CDLL(str(lib_path))
        fn = getattr(lib, host_to_emit.name)
        argtypes, call_vals, outputs = _prepare_ctypes_call(host_to_emit, args)
        fn.argtypes = argtypes
        fn.restype = (
            None
            if host_to_emit.return_type is None
            else _lir_type_to_ctypes(host_to_emit.return_type)
        )
        fn(*call_vals)

        return HybridExecutionResult(
            outputs=outputs,
            host_c_code=host_c,
            specialized_codes=spec_codes,
            backend_kind="hybrid-lir-c99+loopy-c",
        )
