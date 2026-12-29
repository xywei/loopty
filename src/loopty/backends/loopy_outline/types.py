# SPDX-License-Identifier: MIT
"""Data structures for LIR affine-region discovery, outlining, and specialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loopty.ir.lir import (
    AddressSpace,
    LIRExpr,
    LIRKernel,
    LIRStmt,
    LIRType,
    emit_c,
)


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
