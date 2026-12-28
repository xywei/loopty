# SPDX-License-Identifier: MIT
"""Structural island-shaping schedules on enclosing non-affine LIR.

Provides :class:`LIRSchedule`, an immutable, history-recording schedule over
:class:`~loopty.ir.lir.LIRKernel` programs that contain enclosing non-affine
control flow (``LIRWhile``, ragged CSR/list bounds, indirect gathers/scatters,
mixed affine/non-affine loops) and shapes them to expose and optimize
strictly quasi-affine :class:`~loopty.ir.lir.LIRAffineRegion` islands:

- **Five checked structural transforms** with explicit static effect/dependence
  analysis and loud refusal (:class:`LIRTransformError`) when unsafe:
  1. :meth:`LIRSchedule.stage_gather` — stages an indirect read ``x[idx[k]]``
     into a contiguous scratch buffer before the compute loop, creating a new
     pure :class:`~loopty.ir.lir.LIRAffineRegion`.
  2. :meth:`LIRSchedule.fission` — splits a mixed ``[affine; non-affine]`` loop
     body across ``split_at`` after checking backward/output dependences,
     isolating affine halves into named :class:`~loopty.ir.lir.LIRAffineRegion`s.
  3. :meth:`LIRSchedule.chunk_ragged` — strip-mines a ragged loop
     ``for p = start; p < end; p += 1`` into a fixed-size ``chunk_size`` inner
     affine tile plus a clean ragged epilogue.
  4. :meth:`LIRSchedule.hoist_invariant` — hoists pure loop-invariant
     :class:`~loopty.ir.lir.LIRLet` bindings out of ``LIRFor`` or ``LIRWhile``
     loops with zero-mutation and safe-execution guards.
  5. :meth:`LIRSchedule.parallelize_disjoint` — marks an outer non-affine loop
     ``parallel=True`` only when justified by an automatic structural
     disjointness proof (``"structural-checked"``), an explicit
     :class:`DisjointWriteContract` (``"Lanky-contract"`` / ``"ISL-decided"`` /
     ``"Lean-proved"``), or an explicit waiver (``"waived"``).
- **Bidirectional ``LIRAffineRegion <-> Schedule`` bridge**:
  :func:`lift_region_to_schedule`, :meth:`LIRSchedule.on_region`, and
  :meth:`LIRSchedule.specialize_region_with_loopy`.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module (eager or lazy); works
  with ``sys.modules["loopy"] = None`` on all pure-LIR paths.
- **Explicit evidence labels**: never uses vague blanket claims; every record
  carries an explicit label from ``"structural-checked"``, ``"Lanky-contract"``,
  ``"ISL-decided"``, ``"Lean-proved"``, ``"readback-checked"``,
  ``"numerically tested"``, or ``"waived"``.
"""

from __future__ import annotations

import ctypes
import importlib
import inspect
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    BOOL,
    I64,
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
    _eval_const_int,
    emit_c,
    is_affine_expr,
    is_affine_region,
    optimize_lir,
    verify_lir,
)
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    RegionHandle,
    RegionLineage,
    RegionLineageEdge,
    build_semantic_path,
    format_region_table,
    resolve_region_selector,
)

if TYPE_CHECKING:
    from loopty.ir.term import Term

__all__ = [
    "EVIDENCE_LABELS",
    "CompiledLIRKernel",
    "DisjointWriteContract",
    "LIRAffineRegionInfo",
    "LIRLiftError",
    "LIRSchedule",
    "LIRTransformError",
    "LIRTransformRecord",
    "lift_region_to_schedule",
]

EVIDENCE_LABELS: frozenset[str] = frozenset(
    {
        "structural-checked",
        "Lanky-contract",
        "ISL-decided",
        "Lean-proved",
        "readback-checked",
        "numerically tested",
        "waived",
    }
)

_LIR_SCALAR_TO_CTYPES: dict[str, Any] = {
    "f64": ctypes.c_double,
    "f32": ctypes.c_float,
    "i64": ctypes.c_int64,
    "i32": ctypes.c_int32,
    "u64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "bool": ctypes.c_bool,
    "complex64": ctypes.c_float,
    "complex128": ctypes.c_double,
}

_LIR_SCALAR_TO_NUMPY_NAME: dict[str, str] = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "u64": "uint64",
    "u32": "uint32",
    "bool": "bool",
    "complex64": "complex64",
    "complex128": "complex128",
}

_VALID_LIR_REGION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.+]*$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LIRTransformError(ValueError):
    """Raised when a structural LIR transform is statically illegal or unsafe."""


class LIRLiftError(ValueError):
    """Raised when an LIR affine region cannot be faithfully lifted to Schedule."""


# ---------------------------------------------------------------------------
# Contracts, Records, Region Descriptors & Compiled Handle
# ---------------------------------------------------------------------------


def _infer_witness_evidence(witness: Any) -> str:
    """Validate an optional witness (e.g. lanky Fact/Claim/Theorem) and classify it."""
    if witness is None:
        return "Lanky-contract"

    status = getattr(witness, "status", None)
    status_name = getattr(status, "name", None)
    status_val = getattr(status, "value", None)
    if status_name == "REFUTED" or status_val == "refuted":
        stmt = getattr(witness, "statement", repr(witness))
        raise LIRTransformError(
            f"Refused DisjointWriteContract: witness has status REFUTED ({stmt})"
        )
    if status_name in ("CERTIFIED", "PROVED") or status_val in ("certified", "proved"):
        decided_by = str(getattr(witness, "decided_by", "") or "").lower()
        if "lean" in decided_by or status_name == "CERTIFIED":
            return "Lean-proved"
        return "Lanky-contract"
    if status_name == "DECIDED" or status_val == "decided":
        decided_by = str(getattr(witness, "decided_by", "") or "").lower()
        if "isl" in decided_by:
            return "ISL-decided"
        return "Lanky-contract"
    return "Lanky-contract"


@dataclass(frozen=True)
class DisjointWriteContract:
    """Explicit disjoint-write contract justifying non-affine loop parallelization.

    Integrates cleanly with ``lanky`` ``Fact``, ``Claim``, ``Theorem``, or
    ``Axiom`` witnesses (without requiring proof execution at schedule time)
    as well as structured injectivity/partition specifications.
    """

    loop_var: str
    buffers: tuple[str, ...] = ()
    statement: str = ""
    kind: str = "injective"
    witness: Any = None
    evidence: str = "Lanky-contract"

    def __post_init__(self) -> None:
        if not self.loop_var or not isinstance(self.loop_var, str):
            raise LIRTransformError(
                f"DisjointWriteContract.loop_var must be a non-empty string, "
                f"got {self.loop_var!r}"
            )
        object.__setattr__(self, "buffers", tuple(self.buffers))
        if self.witness is not None:
            inferred = _infer_witness_evidence(self.witness)
            if self.evidence == "Lanky-contract":
                object.__setattr__(self, "evidence", inferred)
        if self.evidence not in EVIDENCE_LABELS:
            raise LIRTransformError(
                f"Invalid evidence label {self.evidence!r}; expected one of "
                f"{sorted(EVIDENCE_LABELS)}"
            )
        if not self.statement:
            if self.witness is not None and hasattr(self.witness, "statement"):
                object.__setattr__(self, "statement", str(self.witness.statement))
            elif self.witness is not None and hasattr(self.witness, "__name__"):
                object.__setattr__(self, "statement", str(self.witness.__name__))
            else:
                bufs = ", ".join(self.buffers) if self.buffers else "*"
                object.__setattr__(
                    self,
                    "statement",
                    f"disjoint writes across {self.loop_var} on ({bufs})",
                )

    @classmethod
    def from_lanky(
        cls,
        witness: Any,
        *,
        loop_var: str,
        buffers: Sequence[str] = (),
        kind: str = "lanky-fact",
        statement: str | None = None,
    ) -> DisjointWriteContract:
        """Build a :class:`DisjointWriteContract` backed by a ``lanky`` object."""
        if witness is None:
            raise LIRTransformError(
                "DisjointWriteContract.from_lanky requires a non-None witness"
            )
        evidence = _infer_witness_evidence(witness)
        if statement is None:
            if hasattr(witness, "statement") and witness.statement:
                statement = str(witness.statement)
            elif hasattr(witness, "fn") and hasattr(witness.fn, "__name__"):
                statement = f"lanky claim {witness.fn.__name__}"
            elif hasattr(witness, "__name__"):
                statement = str(witness.__name__)
            else:
                statement = repr(witness)
        return cls(
            loop_var=loop_var,
            buffers=tuple(buffers),
            statement=statement,
            kind=kind,
            witness=witness,
            evidence=evidence,
        )

    @classmethod
    def injective(
        cls,
        loop_var: str,
        index_array: str,
        *,
        buffers: Sequence[str] = (),
        witness: Any = None,
    ) -> DisjointWriteContract:
        """Declare that ``index_array[loop_var]`` is injective across iterations."""
        stmt = (
            f"forall {loop_var}_1 != {loop_var}_2, "
            f"{index_array}[{loop_var}_1] != {index_array}[{loop_var}_2]"
        )
        return cls(
            loop_var=loop_var,
            buffers=tuple(buffers),
            statement=stmt,
            kind="injective",
            witness=witness,
        )

    @classmethod
    def partition(
        cls,
        loop_var: str,
        partition_name: str,
        *,
        buffers: Sequence[str] = (),
        witness: Any = None,
    ) -> DisjointWriteContract:
        """Declare that iterations of ``loop_var`` partition ``partition_name``."""
        stmt = f"iterations of {loop_var} partition writes via {partition_name}"
        return cls(
            loop_var=loop_var,
            buffers=tuple(buffers),
            statement=stmt,
            kind="partition",
            witness=witness,
        )


@dataclass(frozen=True)
class LIRTransformRecord:
    """Immutable audit record of one transform applied on :class:`LIRSchedule`."""

    transform: str
    target: str
    evidence: str
    contract: DisjointWriteContract | None = None
    waiver: str | None = None
    details: str = ""
    regions_created: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.evidence not in EVIDENCE_LABELS:
            raise ValueError(
                f"Invalid evidence label {self.evidence!r}; expected one of "
                f"{sorted(EVIDENCE_LABELS)}"
            )
        object.__setattr__(self, "regions_created", tuple(self.regions_created))


@dataclass(frozen=True)
class LIRAffineRegionInfo:
    """Summary of an explicit or auto-discovered region in an LIRKernel."""

    name: str
    explicit: bool
    path: tuple[int | str, ...]
    stmt_slice: tuple[int, int]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    read_write: tuple[str, ...]
    params: tuple[str, ...]
    loop_vars: tuple[str, ...]
    liftable: bool
    region_node: LIRAffineRegion | None
    stmts: tuple[LIRStmt, ...]
    is_affine: bool = True
    semantic_path: str = ""
    enclosing_loops: tuple[str, ...] = ()
    anchor_kind: str = "auto"
    labels: tuple[str, ...] = ()
    hierarchical_path: str = ""
    parent_region: str | None = None

    @property
    def id(self) -> str:
        return self.name

    @property
    def status(self) -> str:
        return AFFINE_STATUS if self.is_affine else NON_AFFINE_STATUS

    @property
    def writes(self) -> tuple[str, ...]:
        return self.outputs

    @property
    def reads(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.inputs, *self.read_write)))

    @property
    def loops(self) -> tuple[str, ...]:
        return self.loop_vars

    def to_handle(self) -> RegionHandle:
        sem = self.semantic_path or build_semantic_path(
            self.enclosing_loops, self.loop_vars, self.outputs, fallback=self.name
        )
        akind: Any = (
            self.anchor_kind
            if self.anchor_kind in ("region", "label", "callee", "transform", "auto")
            else ("region" if self.explicit else "auto")
        )
        return RegionHandle(
            id=self.name,
            semantic_path=sem,
            is_affine=self.is_affine,
            liftable=self.liftable,
            anchor=self.name if self.explicit else None,
            anchor_kind=akind,
            enclosing_loops=self.enclosing_loops,
            loops=self.loop_vars,
            inputs=self.inputs,
            outputs=self.outputs,
            read_write=self.read_write,
            params=self.params,
            labels=self.labels,
            path=self.path,
            stmt_slice=self.stmt_slice,
            hierarchical_path=(
                self.hierarchical_path or (self.name if self.explicit else "")
            ),
            parent_region=self.parent_region,
        )


class CompiledLIRKernel:
    """Compiled pure-LIR C99 shared library callable (zero ``loopy``)."""

    def __init__(
        self,
        kernel: LIRKernel,
        c_source: str,
        lib_path: Path,
        tmpdir: tempfile.TemporaryDirectory[str],
    ) -> None:
        self.kernel = kernel
        self.c_source = c_source
        self.lib_path = lib_path
        self._tmpdir = tmpdir
        self._lib = ctypes.CDLL(str(lib_path))
        self._fn = getattr(self._lib, kernel.name)
        argtypes: list[Any] = []
        for p in kernel.params:
            ct = _LIR_SCALAR_TO_CTYPES[p.dtype.scalar]
            if p.is_buffer:
                argtypes.append(ctypes.POINTER(ct))
            elif p.dtype.is_complex:
                argtypes.extend((ct, ct))
            else:
                argtypes.append(ct)
        self._fn.argtypes = argtypes
        self._fn.restype = (
            None
            if kernel.return_type is None
            else _LIR_SCALAR_TO_CTYPES[kernel.return_type.scalar]
        )

    def execute(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Run the compiled C99 kernel on ``args`` and return buffer outputs."""
        import numpy as np

        unwrapped: dict[str, Any] = {}
        for k, v in args.items():
            if (
                hasattr(v, "numpy")
                and callable(v.numpy)
                and not isinstance(v, np.ndarray)
            ):
                unwrapped[k] = v.numpy()
            else:
                unwrapped[k] = v

        # Infer implicit integer size parameters from passed buffer shapes
        # and validate every buffer's rank & per-axis extents before calling C.
        from loopty.ir._lir_shapes import (
            solve_lir_symbolic_sizes,
            validate_lir_buffer_shapes,
        )

        inferred_sizes = solve_lir_symbolic_sizes(self.kernel.params, unwrapped)
        validate_lir_buffer_shapes(
            self.kernel.name, self.kernel.params, unwrapped, inferred_sizes
        )

        call_vals: list[Any] = []
        outputs: dict[str, Any] = {}
        keepalive: list[Any] = []
        for p in self.kernel.params:
            if p.name in unwrapped:
                val = unwrapped[p.name]
            elif not p.is_buffer and p.name in inferred_sizes:
                val = inferred_sizes[p.name]
            else:
                raise KeyError(
                    f"Missing argument {p.name!r} for LIRKernel {self.kernel.name!r}"
                )
            ct = _LIR_SCALAR_TO_CTYPES[p.dtype.scalar]
            if p.is_buffer:
                expected_dtype = np.dtype(_LIR_SCALAR_TO_NUMPY_NAME[p.dtype.scalar])
                arr = np.ascontiguousarray(val, dtype=expected_dtype)
                if arr is not val and isinstance(val, np.ndarray) and not p.readonly:
                    raise TypeError(
                        f"Mutable buffer argument {p.name!r} must be C-contiguous "
                        f"with dtype {expected_dtype}, got dtype={val.dtype} "
                        f"c_contiguous={val.flags['C_CONTIGUOUS']}"
                    )
                keepalive.append(arr)
                call_vals.append(arr.ctypes.data_as(ctypes.POINTER(ct)))
                if not p.readonly:
                    outputs[p.name] = arr
            else:
                if p.dtype.is_complex:
                    cval = complex(val)
                    call_vals.extend((ct(cval.real), ct(cval.imag)))
                elif p.dtype.is_bool:
                    call_vals.append(ct(bool(val)))
                elif p.dtype.is_int:
                    call_vals.append(ct(int(val)))
                else:
                    call_vals.append(ct(float(val)))

        ret = self._fn(*call_vals)
        if self.kernel.return_type is not None:
            outputs["__return__"] = ret
        return outputs

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if args:
            bound = {
                p.name: v
                for p, v in zip(self.kernel.params, args, strict=False)
            }
            bound.update(kwargs)
            return self.execute(bound)
        return self.execute(kwargs)

    def close(self) -> None:
        self._tmpdir.cleanup()


# ---------------------------------------------------------------------------
# Internal Scope, Effect, Substitution & Path Helpers (ZERO loopy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufSpec:
    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...]
    address_space: AddressSpace
    readonly: bool
    is_scalar_alloc: bool = False


@dataclass
class _BlockEffects:
    vars_read: set[str]
    vars_defined: set[str]
    bufs_read: set[str]
    bufs_written: set[str]
    outer_scalar_writes: set[str]
    local_bufs: set[str]
    local_scalar_allocs: set[str]
    loads: list[LIRLoad]
    stores: list[LIRStore]
    atomics: list[LIRAtomic]
    calls: list[LIRKernelCall]
    has_barrier: bool
    has_while: bool
    loop_vars: list[str]


def _collect_expr_info(
    expr: LIRExpr,
    vars_read: set[str],
    bufs_read: set[str],
    loads: list[LIRLoad],
) -> None:
    if isinstance(expr, LIRVar):
        vars_read.add(expr.name)
    elif isinstance(expr, LIRUnary):
        _collect_expr_info(expr.operand, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRBinary):
        _collect_expr_info(expr.left, vars_read, bufs_read, loads)
        _collect_expr_info(expr.right, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRSelect):
        _collect_expr_info(expr.cond, vars_read, bufs_read, loads)
        _collect_expr_info(expr.then_val, vars_read, bufs_read, loads)
        _collect_expr_info(expr.else_val, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRLoad):
        loads.append(expr)
        bufs_read.add(expr.buffer)
        for idx in expr.indices:
            _collect_expr_info(idx, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRCall):
        for arg in expr.args:
            _collect_expr_info(arg, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRCast):
        _collect_expr_info(expr.expr, vars_read, bufs_read, loads)


def _expr_contains_load_or_div(expr: LIRExpr) -> bool:
    """Return True if ``expr`` performs memory loads or division/modulo."""
    if isinstance(expr, LIRLoad):
        return True
    if isinstance(expr, LIRBinary):
        if expr.op in ("/", "//", "%"):
            return True
        return _expr_contains_load_or_div(expr.left) or _expr_contains_load_or_div(
            expr.right
        )
    if isinstance(expr, LIRUnary):
        return _expr_contains_load_or_div(expr.operand)
    if isinstance(expr, LIRSelect):
        return (
            _expr_contains_load_or_div(expr.cond)
            or _expr_contains_load_or_div(expr.then_val)
            or _expr_contains_load_or_div(expr.else_val)
        )
    if isinstance(expr, LIRCall):
        return any(_expr_contains_load_or_div(a) for a in expr.args)
    if isinstance(expr, LIRCast):
        return _expr_contains_load_or_div(expr.expr)
    return False


def _expr_vars_and_bufs(expr: LIRExpr) -> tuple[set[str], set[str]]:
    vs: set[str] = set()
    bs: set[str] = set()
    _collect_expr_info(expr, vs, bs, [])
    return vs, bs


def _analyze_effects(stmts: Sequence[LIRStmt]) -> _BlockEffects:
    """Compute sound read/write/local-def effects for a sequence of LIRStmts."""
    vars_read: set[str] = set()
    vars_defined: set[str] = set()
    bufs_read: set[str] = set()
    bufs_written: set[str] = set()
    outer_scalar_writes: set[str] = set()
    local_bufs: set[str] = set()
    local_scalar_allocs: set[str] = set()
    loads: list[LIRLoad] = []
    stores: list[LIRStore] = []
    atomics: list[LIRAtomic] = []
    calls: list[LIRKernelCall] = []
    has_barrier = False
    has_while = False
    loop_vars: list[str] = []

    def _walk(
        block: Sequence[LIRStmt],
        bound_vars: set[str],
        bound_bufs: set[str],
        bound_scalars: set[str],
        *,
        is_top: bool,
    ) -> None:
        nonlocal has_barrier, has_while
        lvars = set(bound_vars)
        lbufs = set(bound_bufs)
        lscalars = set(bound_scalars)

        for stmt in block:
            if isinstance(stmt, LIRAlloc):
                ev: set[str] = set()
                eb: set[str] = set()
                el: list[LIRLoad] = []
                for dim in stmt.shape:
                    _collect_expr_info(dim, ev, eb, el)
                if stmt.init is not None:
                    _collect_expr_info(stmt.init, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                lbufs.add(stmt.name)
                if stmt.is_buffer:
                    if is_top:
                        local_bufs.add(stmt.name)
                else:
                    lvars.add(stmt.name)
                    lscalars.add(stmt.name)
                    if is_top:
                        local_scalar_allocs.add(stmt.name)
                        vars_defined.add(stmt.name)

            elif isinstance(stmt, LIRLet):
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.value, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                lvars.add(stmt.name)
                if is_top:
                    vars_defined.add(stmt.name)

            elif isinstance(stmt, LIRStore):
                ev, eb, el = set(), set(), []
                for idx in stmt.indices:
                    _collect_expr_info(idx, ev, eb, el)
                _collect_expr_info(stmt.value, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if not stmt.indices:
                    if stmt.buffer not in lscalars:
                        outer_scalar_writes.add(stmt.buffer)
                        if stmt.op is not None:
                            vars_read.add(stmt.buffer)
                        stores.append(stmt)
                else:
                    if stmt.buffer not in lbufs:
                        bufs_written.add(stmt.buffer)
                        if stmt.op is not None:
                            bufs_read.add(stmt.buffer)
                        stores.append(stmt)

            elif isinstance(stmt, LIRAtomic):
                ev, eb, el = set(), set(), []
                for idx in stmt.indices:
                    _collect_expr_info(idx, ev, eb, el)
                _collect_expr_info(stmt.value, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if stmt.buffer not in lbufs:
                    bufs_written.add(stmt.buffer)
                    bufs_read.add(stmt.buffer)
                    atomics.append(stmt)
                if stmt.result_var is not None:
                    lvars.add(stmt.result_var)
                    if is_top:
                        vars_defined.add(stmt.result_var)

            elif isinstance(stmt, LIRFor):
                if stmt.var not in loop_vars:
                    loop_vars.append(stmt.var)
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.start, ev, eb, el)
                _collect_expr_info(stmt.stop, ev, eb, el)
                _collect_expr_info(stmt.step, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                _walk(
                    stmt.body,
                    lvars | {stmt.var},
                    lbufs,
                    lscalars,
                    is_top=False,
                )

            elif isinstance(stmt, LIRWhile):
                has_while = True
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.cond, ev, eb, el)
                if stmt.max_iters is not None:
                    _collect_expr_info(stmt.max_iters, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                _walk(stmt.body, lvars, lbufs, lscalars, is_top=False)

            elif isinstance(stmt, LIRIf):
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.cond, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                _walk(stmt.then_body, lvars, lbufs, lscalars, is_top=False)
                if stmt.else_body:
                    _walk(stmt.else_body, lvars, lbufs, lscalars, is_top=False)

            elif isinstance(stmt, LIRKernelCall):
                calls.append(stmt)
                ev, eb, el = set(), set(), []
                for arg in stmt.args:
                    if isinstance(arg, str):
                        if arg not in lbufs and arg not in lvars:
                            bufs_read.add(arg)
                            bufs_written.add(arg)
                    else:
                        _collect_expr_info(arg, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if stmt.result is not None:
                    lvars.add(stmt.result)
                    if is_top:
                        vars_defined.add(stmt.result)

            elif isinstance(stmt, LIRAffineRegion):
                _walk(
                    stmt.body,
                    lvars,
                    lbufs,
                    lscalars,
                    is_top=(stmt.anchor_kind == "label" and is_top),
                )

            elif isinstance(stmt, LIRBarrier):
                has_barrier = True

    _walk(stmts, set(), set(), set(), is_top=True)
    return _BlockEffects(
        vars_read=vars_read,
        vars_defined=vars_defined,
        bufs_read=bufs_read,
        bufs_written=bufs_written,
        outer_scalar_writes=outer_scalar_writes,
        local_bufs=local_bufs,
        local_scalar_allocs=local_scalar_allocs,
        loads=loads,
        stores=stores,
        atomics=atomics,
        calls=calls,
        has_barrier=has_barrier,
        has_while=has_while,
        loop_vars=loop_vars,
    )


def _subst_expr(expr: LIRExpr, subst: Mapping[str, LIRExpr]) -> LIRExpr:
    if isinstance(expr, LIRConst):
        return expr
    if isinstance(expr, LIRVar):
        return subst.get(expr.name, expr)
    if isinstance(expr, LIRUnary):
        return LIRUnary(expr.op, _subst_expr(expr.operand, subst), expr.dtype)
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _subst_expr(expr.left, subst),
            _subst_expr(expr.right, subst),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _subst_expr(expr.cond, subst),
            _subst_expr(expr.then_val, subst),
            _subst_expr(expr.else_val, subst),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_subst_expr(i, subst) for i in expr.indices),
            expr.dtype,
            expr.address_space,
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_subst_expr(a, subst) for a in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_subst_expr(expr.expr, subst), expr.dtype)
    return expr


def _subst_stmts(
    stmts: Sequence[LIRStmt], subst: Mapping[str, LIRExpr]
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    active = dict(subst)
    for s in stmts:
        if isinstance(s, LIRAlloc):
            out.append(
                LIRAlloc(
                    name=s.name,
                    dtype=s.dtype,
                    shape=tuple(_subst_expr(d, active) for d in s.shape),
                    address_space=s.address_space,
                    init=None if s.init is None else _subst_expr(s.init, active),
                )
            )
            active.pop(s.name, None)
        elif isinstance(s, LIRLet):
            out.append(
                LIRLet(
                    name=s.name,
                    value=_subst_expr(s.value, active),
                    dtype=s.dtype,
                )
            )
            active.pop(s.name, None)
        elif isinstance(s, LIRStore):
            out.append(
                LIRStore(
                    buffer=s.buffer,
                    indices=tuple(_subst_expr(i, active) for i in s.indices),
                    value=_subst_expr(s.value, active),
                    address_space=s.address_space,
                    op=s.op,
                )
            )
        elif isinstance(s, LIRAtomic):
            out.append(
                LIRAtomic(
                    op=s.op,
                    buffer=s.buffer,
                    indices=tuple(_subst_expr(i, active) for i in s.indices),
                    value=_subst_expr(s.value, active),
                    address_space=s.address_space,
                    result_var=s.result_var,
                )
            )
            if s.result_var:
                active.pop(s.result_var, None)
        elif isinstance(s, LIRFor):
            inner_active = {k: v for k, v in active.items() if k != s.var}
            out.append(
                LIRFor(
                    var=s.var,
                    start=_subst_expr(s.start, active),
                    stop=_subst_expr(s.stop, active),
                    step=_subst_expr(s.step, active),
                    body=_subst_stmts(s.body, inner_active),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                LIRWhile(
                    cond=_subst_expr(s.cond, active),
                    body=_subst_stmts(s.body, active),
                    max_iters=(
                        None
                        if s.max_iters is None
                        else _subst_expr(s.max_iters, active)
                    ),
                    name=s.name,
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=_subst_expr(s.cond, active),
                    then_body=_subst_stmts(s.then_body, active),
                    else_body=_subst_stmts(s.else_body, active),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRKernelCall):
            new_args = tuple(
                a if isinstance(a, str) else _subst_expr(a, active) for a in s.args
            )
            out.append(
                LIRKernelCall(
                    callee=s.callee,
                    args=new_args,
                    result=s.result,
                    result_dtype=s.result_dtype,
                    is_outlined_region=s.is_outlined_region,
                )
            )
            if s.result:
                active.pop(s.result, None)
        elif isinstance(s, LIRAffineRegion):
            new_body = _subst_stmts(s.body, active)
            # Recompute params if any substituted variable disappeared/appeared.
            new_params = list(s.params)
            for k, repl in active.items():
                if k in new_params:
                    new_params.remove(k)
                    rv, _ = _expr_vars_and_bufs(repl)
                    for nm in sorted(rv):
                        if nm not in new_params:
                            new_params.append(nm)
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=new_body,
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=tuple(new_params),
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _rewrite_addr_spaces_expr(
    expr: LIRExpr,
    spaces: Mapping[str, AddressSpace],
) -> LIRExpr:
    if isinstance(expr, (LIRConst, LIRVar)):
        return expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op, _rewrite_addr_spaces_expr(expr.operand, spaces), expr.dtype
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _rewrite_addr_spaces_expr(expr.left, spaces),
            _rewrite_addr_spaces_expr(expr.right, spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _rewrite_addr_spaces_expr(expr.cond, spaces),
            _rewrite_addr_spaces_expr(expr.then_val, spaces),
            _rewrite_addr_spaces_expr(expr.else_val, spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_rewrite_addr_spaces_expr(i, spaces) for i in expr.indices),
            expr.dtype,
            spaces.get(expr.buffer, expr.address_space),
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_rewrite_addr_spaces_expr(a, spaces) for a in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_rewrite_addr_spaces_expr(expr.expr, spaces), expr.dtype)
    return expr


def _rewrite_addr_spaces_stmts(
    stmts: Sequence[LIRStmt],
    spaces: Mapping[str, AddressSpace],
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRAlloc):
            out.append(
                LIRAlloc(
                    name=s.name,
                    dtype=s.dtype,
                    shape=tuple(_rewrite_addr_spaces_expr(d, spaces) for d in s.shape),
                    address_space=s.address_space,
                    init=(
                        None
                        if s.init is None
                        else _rewrite_addr_spaces_expr(s.init, spaces)
                    ),
                )
            )
        elif isinstance(s, LIRLet):
            out.append(
                LIRLet(
                    name=s.name,
                    value=_rewrite_addr_spaces_expr(s.value, spaces),
                    dtype=s.dtype,
                )
            )
        elif isinstance(s, LIRStore):
            new_space = (
                spaces.get(s.buffer, s.address_space) if s.indices else s.address_space
            )
            out.append(
                LIRStore(
                    buffer=s.buffer,
                    indices=tuple(
                        _rewrite_addr_spaces_expr(i, spaces) for i in s.indices
                    ),
                    value=_rewrite_addr_spaces_expr(s.value, spaces),
                    address_space=new_space,
                    op=s.op,
                )
            )
        elif isinstance(s, LIRFor):
            out.append(
                LIRFor(
                    var=s.var,
                    start=_rewrite_addr_spaces_expr(s.start, spaces),
                    stop=_rewrite_addr_spaces_expr(s.stop, spaces),
                    step=_rewrite_addr_spaces_expr(s.step, spaces),
                    body=_rewrite_addr_spaces_stmts(s.body, spaces),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                LIRWhile(
                    cond=_rewrite_addr_spaces_expr(s.cond, spaces),
                    body=_rewrite_addr_spaces_stmts(s.body, spaces),
                    max_iters=(
                        None
                        if s.max_iters is None
                        else _rewrite_addr_spaces_expr(s.max_iters, spaces)
                    ),
                    name=s.name,
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=_rewrite_addr_spaces_expr(s.cond, spaces),
                    then_body=_rewrite_addr_spaces_stmts(s.then_body, spaces),
                    else_body=_rewrite_addr_spaces_stmts(s.else_body, spaces),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=_rewrite_addr_spaces_stmts(s.body, spaces),
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=s.params,
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _collect_scope_at_path(
    kernel: LIRKernel,
    path: tuple[int | str, ...],
    stmt_idx: int,
) -> tuple[dict[str, LIRType], dict[str, _BufSpec]]:
    """Reconstruct exact in-scope scalar vars and buffers at ``(path, stmt_idx)``."""
    vars_scope: dict[str, LIRType] = {}
    bufs_scope: dict[str, _BufSpec] = {}
    for p in kernel.params:
        if p.is_buffer:
            bufs_scope[p.name] = _BufSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            vars_scope[p.name] = p.dtype

    def _register_prefix(block: Sequence[LIRStmt], stop: int) -> None:
        for s in block[:stop]:
            if isinstance(s, LIRAlloc):
                bufs_scope[s.name] = _BufSpec(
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
                vars_scope[s.result_var] = info.dtype if info else s.value.dtype
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result_dtype is not None:
                    vars_scope[s.result] = s.result_dtype

    cur: Sequence[LIRStmt] = kernel.body
    k = 0
    while k < len(path):
        idx = path[k]
        branch = path[k + 1]
        assert isinstance(idx, int) and isinstance(branch, str)
        _register_prefix(cur, idx)
        node = cur[idx]
        if branch == "for":
            assert isinstance(node, LIRFor)
            vars_scope[node.var] = node.start.dtype if node.start.dtype.is_int else I64
            cur = node.body
        elif branch == "while":
            assert isinstance(node, LIRWhile)
            cur = node.body
        elif branch == "then":
            assert isinstance(node, LIRIf)
            cur = node.then_body
        elif branch == "else":
            assert isinstance(node, LIRIf)
            cur = node.else_body
        elif branch == "region":
            assert isinstance(node, LIRAffineRegion)
            cur = node.body
        else:
            raise ValueError(f"Unknown AST branch {branch!r}")
        k += 2

    _register_prefix(cur, stmt_idx)
    return vars_scope, bufs_scope


def _replace_slice_at_path(
    stmts: tuple[LIRStmt, ...],
    path: tuple[int | str, ...],
    stmt_slice: tuple[int, int],
    replacement: Sequence[LIRStmt],
) -> tuple[LIRStmt, ...]:
    """Replace ``stmts[start:stop]`` at ``path`` with zero or more statements."""
    if not path:
        start, stop = stmt_slice
        return (*stmts[:start], *replacement, *stmts[stop:])

    idx = path[0]
    branch = path[1]
    rest = path[2:]
    assert isinstance(idx, int) and isinstance(branch, str)
    node = stmts[idx]

    if branch == "for":
        assert isinstance(node, LIRFor)
        new_node: LIRStmt = replace(
            node, body=_replace_slice_at_path(node.body, rest, stmt_slice, replacement)
        )
    elif branch == "while":
        assert isinstance(node, LIRWhile)
        new_node = replace(
            node, body=_replace_slice_at_path(node.body, rest, stmt_slice, replacement)
        )
    elif branch == "then":
        assert isinstance(node, LIRIf)
        new_node = replace(
            node,
            then_body=_replace_slice_at_path(
                node.then_body, rest, stmt_slice, replacement
            ),
        )
    elif branch == "else":
        assert isinstance(node, LIRIf)
        new_node = replace(
            node,
            else_body=_replace_slice_at_path(
                node.else_body, rest, stmt_slice, replacement
            ),
        )
    elif branch == "region":
        assert isinstance(node, LIRAffineRegion)
        new_node = replace(
            node,
            body=_replace_slice_at_path(node.body, rest, stmt_slice, replacement),
        )
    else:
        raise ValueError(f"Unknown AST branch {branch!r}")

    return (*stmts[:idx], new_node, *stmts[idx + 1 :])


def _collect_all_names(kernel: LIRKernel) -> set[str]:
    names = {p.name for p in kernel.params}

    def _walk(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, (LIRAlloc, LIRLet)):
                names.add(s.name)
            elif isinstance(s, LIRFor):
                names.add(s.var)
                _walk(s.body)
            elif isinstance(s, LIRWhile):
                if s.name:
                    names.add(s.name)
                _walk(s.body)
            elif isinstance(s, LIRIf):
                _walk(s.then_body)
                _walk(s.else_body)
            elif isinstance(s, LIRAffineRegion):
                names.add(s.name)
                _walk(s.body)
            elif isinstance(s, LIRAtomic) and s.result_var:
                names.add(s.result_var)
            elif isinstance(s, LIRKernelCall) and s.result:
                names.add(s.result)

    _walk(kernel.body)
    return names


def _fresh_name(stem: str, used: set[str]) -> str:
    if stem not in used:
        used.add(stem)
        return stem
    k = 0
    while f"{stem}_{k}" in used:
        k += 1
    cand = f"{stem}_{k}"
    used.add(cand)
    return cand


def _find_loops(
    kernel: LIRKernel,
    target: str,
    *,
    allow_while: bool = False,
) -> list[tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, tuple[str, ...]]]:
    """Locate loop(s) matching ``target`` (name or dot-qualified nesting path)."""
    matches: list[
        tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, tuple[str, ...]]
    ] = []
    want_parts = tuple(target.split("."))

    def _walk(
        block: Sequence[LIRStmt],
        path: tuple[int | str, ...],
        enclosing: tuple[str, ...],
    ) -> None:
        for idx, stmt in enumerate(block):
            if isinstance(stmt, LIRFor):
                chain = (*enclosing, stmt.var)
                if (len(want_parts) == 1 and stmt.var == target) or (
                    len(want_parts) > 1 and chain[-len(want_parts) :] == want_parts
                ):
                    matches.append((path, idx, stmt, enclosing))
                _walk(stmt.body, (*path, idx, "for"), chain)
            elif isinstance(stmt, LIRWhile):
                wname = stmt.name or ""
                chain = (*enclosing, wname) if wname else enclosing
                if allow_while and wname:
                    if (len(want_parts) == 1 and wname == target) or (
                        len(want_parts) > 1 and chain[-len(want_parts) :] == want_parts
                    ):
                        matches.append((path, idx, stmt, enclosing))
                _walk(stmt.body, (*path, idx, "while"), chain)
            elif isinstance(stmt, LIRIf):
                _walk(stmt.then_body, (*path, idx, "then"), enclosing)
                if stmt.else_body:
                    _walk(stmt.else_body, (*path, idx, "else"), enclosing)
            elif isinstance(stmt, LIRAffineRegion):
                _walk(stmt.body, (*path, idx, "region"), enclosing)

    _walk(kernel.body, (), ())
    return matches


def _resolve_single_loop(
    kernel: LIRKernel,
    target: str,
    *,
    allow_while: bool = False,
    transform_name: str,
) -> tuple[tuple[int | str, ...], int, LIRFor | LIRWhile]:
    matches = _find_loops(kernel, target, allow_while=allow_while)
    if not matches:
        kind = "LIRFor/LIRWhile" if allow_while else "LIRFor"
        raise LIRTransformError(
            f"{transform_name}: no {kind} loop matching {target!r} found in "
            f"kernel {kernel.name!r}"
        )
    if len(matches) > 1:
        # Prefer loops outside already-explicit regions only if uniquely disambiguated;
        # otherwise refuse loudly with full dot-paths.
        paths_desc = [
            ".".join(
                (*enc, node.var if isinstance(node, LIRFor) else (node.name or ""))
            )
            for _, _, node, enc in matches
        ]
        raise LIRTransformError(
            f"{transform_name}: loop name {target!r} is ambiguous in kernel "
            f"{kernel.name!r}; matches: {paths_desc}. Disambiguate with a "
            f"dot-qualified path such as {paths_desc[0]!r}."
        )
    path, idx, node, _ = matches[0]
    return path, idx, node


def _build_region_wrapper(
    name: str,
    stmts: Sequence[LIRStmt],
    vars_scope: Mapping[str, LIRType],
    bufs_scope: Mapping[str, _BufSpec],
    param_order: Sequence[str],
) -> LIRAffineRegion:
    """Wrap structural-checked affine statements in an explicit ``LIRAffineRegion``."""
    eff = _analyze_effects(stmts)
    real_read = {
        b
        for b in eff.bufs_read
        if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    real_written = {
        b
        for b in eff.bufs_written
        if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    scalar_needed = set(eff.vars_read)
    for bname in real_read | real_written:
        for dim in bufs_scope[bname].shape:
            vs, _ = _expr_vars_and_bufs(dim)
            scalar_needed.update(vs)

    order_rank = {nm: idx for idx, nm in enumerate(param_order)}

    def _skey(nm: str) -> tuple[int, str]:
        return (order_rank.get(nm, len(order_rank)), nm)

    outputs = tuple(sorted(real_written, key=_skey))
    inputs = tuple(sorted(real_read - real_written, key=_skey))
    params = tuple(sorted((s for s in scalar_needed if s in vars_scope), key=_skey))
    return LIRAffineRegion(
        name=name,
        body=tuple(stmts),
        inputs=inputs,
        outputs=outputs,
        params=params,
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


def _stmts_contain_explicit_region(stmts: Sequence[LIRStmt]) -> bool:
    for s in stmts:
        if isinstance(s, LIRAffineRegion):
            return True
        if isinstance(s, LIRFor) and _stmts_contain_explicit_region(s.body):
            return True
        if isinstance(s, LIRWhile) and _stmts_contain_explicit_region(s.body):
            return True
        if isinstance(s, LIRIf) and (
            _stmts_contain_explicit_region(s.then_body)
            or _stmts_contain_explicit_region(s.else_body)
        ):
            return True
    return False


def _enclosing_region_at_path(
    kernel: LIRKernel,
    path: tuple[int | str, ...],
    idx: int,
) -> tuple[tuple[int | str, ...], int, LIRAffineRegion] | None:
    """Return the enclosing ``LIRAffineRegion`` if ``(path, idx)`` is its sole body."""
    if len(path) < 2 or path[-1] != "region":
        return None
    parent_idx = path[-2]
    assert isinstance(parent_idx, int)
    parent_block: Sequence[LIRStmt] = kernel.body
    k = 0
    while k < len(path) - 2:
        p_i = path[k]
        p_b = path[k + 1]
        assert isinstance(p_i, int) and isinstance(p_b, str)
        p_node = parent_block[p_i]
        if p_b == "for":
            assert isinstance(p_node, LIRFor)
            parent_block = p_node.body
        elif p_b == "while":
            assert isinstance(p_node, LIRWhile)
            parent_block = p_node.body
        elif p_b == "then":
            assert isinstance(p_node, LIRIf)
            parent_block = p_node.then_body
        elif p_b == "else":
            assert isinstance(p_node, LIRIf)
            parent_block = p_node.else_body
        elif p_b == "region":
            assert isinstance(p_node, LIRAffineRegion)
            parent_block = p_node.body
        k += 2
    enclosing_reg = parent_block[parent_idx]
    if isinstance(enclosing_reg, LIRAffineRegion) and len(enclosing_reg.body) == 1:
        return path[:-2], parent_idx, enclosing_reg
    return None


def _collect_nested_labels(stmts: Sequence[LIRStmt]) -> tuple[str, ...]:
    out: list[str] = []

    def _walk(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, LIRAffineRegion):
                if s.anchor_kind == "label" and s.name not in out:
                    out.append(s.name)
                _walk(s.body)
            elif isinstance(s, (LIRFor, LIRWhile)):
                _walk(s.body)
            elif isinstance(s, LIRIf):
                _walk(s.then_body)
                if s.else_body:
                    _walk(s.else_body)

    _walk(stmts)
    return tuple(out)


def _discover_regions(
    kernel: LIRKernel,
    *,
    require_loop: bool = True,
    include_non_affine: bool = False,
) -> tuple[LIRAffineRegionInfo, ...]:
    """Discover all explicit ``LIRAffineRegion``s and semantic-addressed islands."""
    top_vars: dict[str, LIRType] = {}
    top_bufs: dict[str, _BufSpec] = {}
    param_order = tuple(p.name for p in kernel.params)
    for p in kernel.params:
        if p.is_buffer:
            top_bufs[p.name] = _BufSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            top_vars[p.name] = p.dtype

    results: list[LIRAffineRegionInfo] = []
    seen_auto_names: dict[str, int] = {}

    def _dedup_auto_name(base: str) -> str:
        cnt = seen_auto_names.get(base, 0) + 1
        seen_auto_names[base] = cnt
        return base if cnt == 1 else f"{base}@{cnt}"

    def _build_info(
        name: str | None,
        explicit: bool,
        path: tuple[int | str, ...],
        stmt_slice: tuple[int, int],
        stmts: tuple[LIRStmt, ...],
        region_node: LIRAffineRegion | None,
        vars_scope: Mapping[str, LIRType],
        bufs_scope: Mapping[str, _BufSpec],
        enclosing_loops: tuple[str, ...],
        *,
        is_affine_flag: bool = True,
        anchor_kind: str = "auto",
        enclosing_regions: tuple[str, ...] = (),
    ) -> LIRAffineRegionInfo | None:
        inner = region_node.body if region_node is not None else stmts
        eff = _analyze_effects(inner)
        if is_affine_flag and (
            eff.outer_scalar_writes or eff.atomics or eff.has_barrier
        ):
            if not include_non_affine:
                return None
            is_affine_flag = False
        real_read = {
            b
            for b in eff.bufs_read
            if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
        }
        real_written = {
            b
            for b in eff.bufs_written
            if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
        }
        scalar_needed = set(eff.vars_read)
        for bname in real_read | real_written:
            for dim in bufs_scope[bname].shape:
                vs, _ = _expr_vars_and_bufs(dim)
                scalar_needed.update(vs)

        rank = {nm: i for i, nm in enumerate(param_order)}

        def _skey(nm: str) -> tuple[int, str]:
            return (rank.get(nm, len(rank)), nm)

        outputs = tuple(sorted(real_written, key=_skey))
        inputs = tuple(sorted(real_read - real_written, key=_skey))
        read_write = tuple(sorted(real_read & real_written, key=_skey))
        params = tuple(sorted((s for s in scalar_needed if s in vars_scope), key=_skey))

        sem_path = build_semantic_path(
            enclosing_loops,
            tuple(eff.loop_vars),
            outputs,
            fallback=name or "region",
        )
        resolved_name = name if name is not None else _dedup_auto_name(sem_path)
        hier_path = (
            "/".join((*enclosing_regions, resolved_name))
            if explicit and enclosing_regions
            else (resolved_name if explicit else "")
        )
        parent_reg = "/".join(enclosing_regions) if enclosing_regions else None
        liftable = is_affine_flag and _can_lift_region_stmts(inner)
        nested_labels = _collect_nested_labels(inner)
        if anchor_kind == "label" and resolved_name not in nested_labels:
            nested_labels = (resolved_name, *nested_labels)

        return LIRAffineRegionInfo(
            name=resolved_name,
            explicit=explicit,
            path=path,
            stmt_slice=stmt_slice,
            inputs=inputs,
            outputs=outputs,
            read_write=read_write,
            params=params,
            loop_vars=tuple(eff.loop_vars),
            liftable=liftable,
            region_node=region_node,
            stmts=stmts,
            is_affine=is_affine_flag,
            semantic_path=sem_path,
            enclosing_loops=enclosing_loops,
            anchor_kind=anchor_kind,
            labels=nested_labels,
            hierarchical_path=hier_path,
            parent_region=parent_reg,
        )

    def _scan(
        block: Sequence[LIRStmt],
        path: tuple[int | str, ...],
        vars_scope: dict[str, LIRType],
        bufs_scope: dict[str, _BufSpec],
        enclosing_loops: tuple[str, ...],
        enclosing_regions: tuple[str, ...] = (),
    ) -> None:
        lvars = dict(vars_scope)
        lbufs = dict(bufs_scope)

        def _reg(s: LIRStmt) -> None:
            if isinstance(s, LIRAlloc):
                lbufs[s.name] = _BufSpec(
                    name=s.name,
                    dtype=s.dtype,
                    shape=s.shape,
                    address_space=s.address_space,
                    readonly=False,
                    is_scalar_alloc=not s.is_buffer,
                )
                if not s.is_buffer:
                    lvars[s.name] = s.dtype
            elif isinstance(s, LIRLet):
                lvars[s.name] = s.resolved_dtype
            elif isinstance(s, LIRAtomic) and s.result_var is not None:
                info = lbufs.get(s.buffer)
                lvars[s.result_var] = info.dtype if info else s.value.dtype
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result_dtype is not None:
                    lvars[s.result] = s.result_dtype

        for idx, stmt in enumerate(block):
            int_vars = {k for k, v in lvars.items() if v.is_int}
            if isinstance(stmt, LIRAffineRegion):
                is_aff = is_affine_region(stmt.body, affine_vars=int_vars)
                child_regions = (*enclosing_regions, stmt.name)
                if is_aff:
                    info = _build_info(
                        name=stmt.name,
                        explicit=True,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=stmt,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=True,
                        anchor_kind=stmt.anchor_kind,
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None and (info.is_affine or include_non_affine):
                        results.append(info)
                        if stmt.anchor_kind == "label":
                            for inner_s in stmt.body:
                                _reg(inner_s)
                        if _stmts_contain_explicit_region(stmt.body):
                            _scan(
                                stmt.body,
                                (*path, idx, "region"),
                                lvars,
                                lbufs,
                                enclosing_loops,
                                child_regions,
                            )
                        continue
                elif include_non_affine:
                    info = _build_info(
                        name=stmt.name,
                        explicit=True,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=stmt,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=False,
                        anchor_kind=stmt.anchor_kind,
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None:
                        results.append(info)
                    if stmt.anchor_kind == "label":
                        for inner_s in stmt.body:
                            _reg(inner_s)
                    if _stmts_contain_explicit_region(stmt.body):
                        _scan(
                            stmt.body,
                            (*path, idx, "region"),
                            lvars,
                            lbufs,
                            enclosing_loops,
                            child_regions,
                        )
                    continue
                _scan(
                    stmt.body,
                    (*path, idx, "region"),
                    lvars,
                    lbufs,
                    enclosing_loops,
                    child_regions,
                )
                if stmt.anchor_kind == "label":
                    for inner_s in stmt.body:
                        _reg(inner_s)
                continue

            if (
                isinstance(stmt, (LIRFor, LIRIf))
                and not _stmts_contain_explicit_region((stmt,))
                and is_affine_region((stmt,), affine_vars=int_vars)
                and (not require_loop or _stmts_contain_for((stmt,)))
            ):
                info = _build_info(
                    name=None,
                    explicit=False,
                    path=path,
                    stmt_slice=(idx, idx + 1),
                    stmts=(stmt,),
                    region_node=None,
                    vars_scope=lvars,
                    bufs_scope=lbufs,
                    enclosing_loops=enclosing_loops,
                    is_affine_flag=True,
                    anchor_kind="auto",
                    enclosing_regions=enclosing_regions,
                )
                if info is not None and (info.is_affine or include_non_affine):
                    results.append(info)
                    continue

            if isinstance(stmt, LIRFor):
                bvars = dict(lvars)
                bvars[stmt.var] = stmt.start.dtype if stmt.start.dtype.is_int else I64
                before_len = len(results)
                _scan(
                    stmt.body,
                    (*path, idx, "for"),
                    bvars,
                    lbufs,
                    (*enclosing_loops, stmt.var),
                    enclosing_regions,
                )
                if include_non_affine and len(results) == before_len:
                    info = _build_info(
                        name=None,
                        explicit=False,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=None,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=False,
                        anchor_kind="auto",
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None:
                        results.append(info)
            elif isinstance(stmt, LIRWhile):
                wlabel = stmt.name or "while"
                before_len = len(results)
                _scan(
                    stmt.body,
                    (*path, idx, "while"),
                    lvars,
                    lbufs,
                    (*enclosing_loops, wlabel),
                    enclosing_regions,
                )
                if include_non_affine and len(results) == before_len:
                    info = _build_info(
                        name=stmt.name,
                        explicit=stmt.name is not None,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=None,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=False,
                        anchor_kind="region" if stmt.name else "auto",
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None:
                        results.append(info)
            elif isinstance(stmt, LIRIf):
                _scan(
                    stmt.then_body,
                    (*path, idx, "then"),
                    lvars,
                    lbufs,
                    enclosing_loops,
                    enclosing_regions,
                )
                if stmt.else_body:
                    _scan(
                        stmt.else_body,
                        (*path, idx, "else"),
                        lvars,
                        lbufs,
                        enclosing_loops,
                        enclosing_regions,
                    )
            else:
                _reg(stmt)

    _scan(kernel.body, (), top_vars, top_bufs, (), ())
    # When multiple explicit nested regions share the same leaf name (e.g.
    # `up/smoother` and `down/smoother`), disambiguate their canonical `name`
    # to their hierarchical path so `RegionHandle.id` is always unique while
    # querying the bare leaf name raises `AmbiguousRegionError`.
    name_counts: dict[str, int] = {}
    for r in results:
        name_counts[r.name] = name_counts.get(r.name, 0) + 1
    disambiguated: list[LIRAffineRegionInfo] = []
    for r in results:
        if name_counts[r.name] > 1 and r.hierarchical_path:
            disambiguated.append(replace(r, name=r.hierarchical_path))
        else:
            disambiguated.append(r)
    return tuple(disambiguated)


# ---------------------------------------------------------------------------
# Affine Injective Form Helper (for parallelize_disjoint)
# ---------------------------------------------------------------------------


def _affine_coeff_in_var(
    expr: LIRExpr,
    var: str,
    invariant_vars: set[str],
) -> tuple[int, bool] | None:
    """Return ``(a, True)`` if ``expr == a * var + c`` with ``c`` invariant.

    Returns ``None`` if ``expr`` contains non-affine ops, loads, or non-invariant vars.
    """
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            return (0, True)
        return None
    if isinstance(expr, LIRVar):
        if expr.name == var:
            return (1, True)
        if expr.name in invariant_vars:
            return (0, True)
        return None
    if isinstance(expr, LIRUnary) and expr.op == "-":
        inner = _affine_coeff_in_var(expr.operand, var, invariant_vars)
        return None if inner is None else (-inner[0], True)
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _affine_coeff_in_var(expr.expr, var, invariant_vars)
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        if expr.op == "+":
            lc = _affine_coeff_in_var(expr.left, var, invariant_vars)
            rc = _affine_coeff_in_var(expr.right, var, invariant_vars)
            if lc is None or rc is None:
                return None
            return (lc[0] + rc[0], True)
        if expr.op == "-":
            lc = _affine_coeff_in_var(expr.left, var, invariant_vars)
            rc = _affine_coeff_in_var(expr.right, var, invariant_vars)
            if lc is None or rc is None:
                return None
            return (lc[0] - rc[0], True)
        if expr.op == "*":
            lconst = _eval_const_int(expr.left)
            rconst = _eval_const_int(expr.right)
            if lconst is not None:
                rc = _affine_coeff_in_var(expr.right, var, invariant_vars)
                return None if rc is None else (lconst * rc[0], True)
            if rconst is not None:
                lc = _affine_coeff_in_var(expr.left, var, invariant_vars)
                return None if lc is None else (lc[0] * rconst, True)
            return None
    return None


def _expr_linear_form(
    expr: LIRExpr,
    var: str,
    invariant_vars: set[str],
) -> tuple[int, LIRExpr] | None:
    """Return ``(coeff, offset_expr)`` if ``expr == coeff * var + offset_expr``."""
    res = _affine_coeff_in_var(expr, var, invariant_vars)
    if res is None:
        return None
    coeff = res[0]
    offset = _subst_expr(expr, {var: LIRConst(0, I64)})
    return (coeff, offset)


def _normalize_zero_offset(expr: LIRExpr) -> LIRExpr:
    """Simplify trivial ``0 + x``, ``x + 0``, ``x - 0``, ``c * 0`` forms."""
    c = _eval_const_int(expr)
    if c is not None:
        return LIRConst(c, expr.dtype)
    if isinstance(expr, LIRBinary):
        left = _normalize_zero_offset(expr.left)
        right = _normalize_zero_offset(expr.right)
        lc = _eval_const_int(left)
        rc = _eval_const_int(right)
        if expr.op == "+":
            if lc == 0:
                return right
            if rc == 0:
                return left
        elif expr.op == "-":
            if rc == 0:
                return left
        elif expr.op == "*":
            if lc == 0 or rc == 0:
                return LIRConst(0, expr.dtype)
            if lc == 1:
                return right
            if rc == 1:
                return left
        return LIRBinary(expr.op, left, right, expr.dtype)
    return expr


# ---------------------------------------------------------------------------
# Bidirectional Bridge: LIRAffineRegion | LIRKernel -> Term -> Schedule
# ---------------------------------------------------------------------------


def _can_lift_region_stmts(stmts: Sequence[LIRStmt]) -> bool:
    """Fast structural check (zero loopy/Schedule) for liftability to Term."""
    if not stmts:
        return False

    def _check(block: Sequence[LIRStmt]) -> bool:
        for s in block:
            if isinstance(s, (LIRWhile, LIRKernelCall, LIRAtomic, LIRBarrier)):
                return False
            if isinstance(s, LIRFor):
                step = _eval_const_int(s.step)
                if step != 1:
                    return False
                if not _check(s.body):
                    return False
            elif isinstance(s, LIRIf):
                if not _check(s.then_body):
                    return False
                if s.else_body and not _check(s.else_body):
                    return False
            elif isinstance(s, LIRAffineRegion):
                if not _check(s.body):
                    return False
        return True

    return _check(stmts)


def _lir_type_to_lanky_sort(ty: LIRType, *, is_size: bool = False) -> Any:
    """Map an :class:`LIRType` to the corresponding lanky/numpy sort."""
    lanky_prelude = importlib.import_module("lanky.prelude")
    np = importlib.import_module("numpy")

    if ty.scalar == "f64":
        return lanky_prelude.Real
    if ty.scalar == "f32":
        return np.float32
    if ty.scalar == "i64":
        return lanky_prelude.Nat if is_size else lanky_prelude.Int
    if ty.scalar == "i32":
        return np.int32
    if ty.scalar == "u64":
        return np.uint64
    if ty.scalar == "u32":
        return np.uint32
    if ty.scalar == "bool":
        return lanky_prelude.Bool
    raise LIRLiftError(
        f"Unsupported LIRType {ty!r} during lift_region_to_schedule; "
        "use optimize_lir() or specialize_region_with_loopy() instead."
    )


def _lir_expr_to_pymbolic(
    expr: LIRExpr,
    *,
    let_env: Mapping[str, Any] = (),
    index_mode: bool = False,
) -> Any:
    """Translate an :class:`LIRExpr` into a pymbolic/lanky expression."""
    lanky_terms = importlib.import_module("lanky.terms")
    term_mod = importlib.import_module("loopty.ir.term")

    env = dict(let_env) if let_env else {}

    def _conv(node: LIRExpr, idx_ctx: bool) -> Any:
        if isinstance(node, LIRConst):
            if node.dtype.is_bool:
                return bool(node.value)
            if node.dtype.is_int:
                return int(node.value)
            return float(node.value)
        if isinstance(node, LIRVar):
            if node.name in env:
                return env[node.name]
            return lanky_terms.Var(node.name)
        if isinstance(node, LIRUnary):
            op_val = _conv(node.operand, idx_ctx)
            if node.op == "-":
                return -op_val if idx_ctx else lanky_terms.Product((-1, op_val))
            if node.op == "!":
                return lanky_terms.LogicalNot(op_val)
            raise LIRLiftError(
                f"Unsupported unary op {node.op!r} in lift_region_to_schedule; "
                "use optimize_lir() or specialize_region_with_loopy()."
            )
        if isinstance(node, LIRBinary):
            lv = _conv(node.left, idx_ctx)
            rv = _conv(node.right, idx_ctx)
            op = node.op
            if op == "+":
                return (lv + rv) if idx_ctx else lanky_terms.Add((lv, rv))
            if op == "-":
                return (lv - rv) if idx_ctx else term_mod.Difference((lv, rv))
            if op == "*":
                return (lv * rv) if idx_ctx else lanky_terms.Product((lv, rv))
            if op == "/":
                return lanky_terms.Quotient(lv, rv)
            if op == "//":
                return lanky_terms.FloorDiv(lv, rv)
            if op == "%":
                return lanky_terms.Remainder(lv, rv)
            if op == "pow":
                return lanky_terms.Power(lv, rv)
            if op in ("==", "!=", "<", "<=", ">", ">="):
                return lanky_terms.Comparison(lv, op, rv)
            if op == "&&":
                return lanky_terms.LogicalAnd((lv, rv))
            if op == "||":
                return lanky_terms.LogicalOr((lv, rv))
            if op in ("min", "max"):
                return lanky_terms.Call(lanky_terms.Var(op), (lv, rv))
            raise LIRLiftError(
                f"Unsupported binary op {op!r} in lift_region_to_schedule; "
                "use optimize_lir() or specialize_region_with_loopy()."
            )
        if isinstance(node, LIRSelect):
            from loopty.ir.expr import Select

            return Select(
                _conv(node.cond, False),
                _conv(node.then_val, idx_ctx),
                _conv(node.else_val, idx_ctx),
            )
        if isinstance(node, LIRLoad):
            if not node.indices:
                if node.buffer in env:
                    return env[node.buffer]
                return lanky_terms.Var(node.buffer)
            idxs = tuple(_conv(i, True) for i in node.indices)
            sub_idx = idxs[0] if len(idxs) == 1 else idxs
            return lanky_terms.Subscript(lanky_terms.Var(node.buffer), sub_idx)
        if isinstance(node, LIRCall):
            args = tuple(_conv(a, False) for a in node.args)
            return lanky_terms.Call(lanky_terms.Var(node.func), args)
        if isinstance(node, LIRCast):
            return _conv(node.expr, idx_ctx)
        raise LIRLiftError(
            f"Unsupported expression {type(node).__name__} in lift_region_to_schedule; "
            "use optimize_lir() or specialize_region_with_loopy()."
        )

    return _conv(expr, index_mode)


def _lir_affine_to_isl_str(expr: LIRExpr) -> str:
    """Format a strictly affine integer :class:`LIRExpr` as an ISL constraint string."""
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            return str(int(expr.value))
        raise LIRLiftError(
            f"Non-integer constant {expr!r} in affine loop bound/condition."
        )
    if isinstance(expr, LIRVar):
        return expr.name
    if isinstance(expr, LIRUnary) and expr.op == "-":
        return f"(-({_lir_affine_to_isl_str(expr.operand)}))"
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _lir_affine_to_isl_str(expr.expr)
    if isinstance(expr, LIRBinary):
        if expr.op in ("+", "-"):
            lhs_s = _lir_affine_to_isl_str(expr.left)
            rhs_s = _lir_affine_to_isl_str(expr.right)
            return f"({lhs_s} {expr.op} {rhs_s})"
        if expr.op == "*":
            lc = _eval_const_int(expr.left)
            rc = _eval_const_int(expr.right)
            if lc is not None:
                return f"({lc} * ({_lir_affine_to_isl_str(expr.right)}))"
            if rc is not None:
                return f"(({_lir_affine_to_isl_str(expr.left)}) * {rc})"
        if expr.op == "//":
            rc = _eval_const_int(expr.right)
            if rc is not None and rc > 0:
                return f"floor(({_lir_affine_to_isl_str(expr.left)}) / {rc})"
        if expr.op == "%":
            rc = _eval_const_int(expr.right)
            if rc is not None and rc > 0:
                return f"(({_lir_affine_to_isl_str(expr.left)}) mod {rc})"
        if expr.op in ("min", "max"):
            lhs_s = _lir_affine_to_isl_str(expr.left)
            rhs_s = _lir_affine_to_isl_str(expr.right)
            return f"{expr.op}({lhs_s}, {rhs_s})"
    raise LIRLiftError(
        f"Non-affine integer expression {expr!r} cannot be lifted to ISL domain; "
        "use optimize_lir() or specialize_region_with_loopy()."
    )


def _lir_cond_to_isl_str(cond: LIRExpr, *, negate: bool = False) -> str:
    """Format an affine boolean :class:`LIRExpr` as an ISL condition string."""
    if isinstance(cond, LIRUnary) and cond.op == "!":
        return _lir_cond_to_isl_str(cond.operand, negate=not negate)
    if isinstance(cond, LIRBinary):
        if cond.op == "&&":
            if not negate:
                return (
                    f"({_lir_cond_to_isl_str(cond.left)} and "
                    f"{_lir_cond_to_isl_str(cond.right)})"
                )
            return (
                f"({_lir_cond_to_isl_str(cond.left, negate=True)} or "
                f"{_lir_cond_to_isl_str(cond.right, negate=True)})"
            )
        if cond.op == "||":
            if not negate:
                return (
                    f"({_lir_cond_to_isl_str(cond.left)} or "
                    f"{_lir_cond_to_isl_str(cond.right)})"
                )
            return (
                f"({_lir_cond_to_isl_str(cond.left, negate=True)} and "
                f"{_lir_cond_to_isl_str(cond.right, negate=True)})"
            )
        flip = {
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
            "==": "!=",
            "!=": "==",
        }
        if cond.op in flip:
            op = flip[cond.op] if negate else cond.op
            lhs = _lir_affine_to_isl_str(cond.left)
            rhs = _lir_affine_to_isl_str(cond.right)
            if op == "==":
                return f"({lhs} = {rhs})"
            if op == "!=":
                return f"({lhs} < {rhs} or {lhs} > {rhs})"
            return f"({lhs} {op} {rhs})"
    raise LIRLiftError(
        f"Condition {cond!r} is not an affine ISL constraint; "
        "use optimize_lir() or specialize_region_with_loopy()."
    )


def _extract_reduction_loop_chain(
    loop: LIRFor,
    acc_name: str,
    acc_dtype: LIRType,
    outer_let_env: Mapping[str, Any],
) -> tuple[list[tuple[str, LIRExpr, LIRExpr]], str, Any] | None:
    """Match a canonical reduction loop nest accumulating into scalar ``acc_name``."""
    loops: list[tuple[str, LIRExpr, LIRExpr]] = []
    cur: LIRFor = loop
    local_lets = dict(outer_let_env)

    while True:
        step_val = _eval_const_int(cur.step)
        if step_val != 1:
            return None
        loops.append((cur.var, cur.start, cur.stop))

        # Peel leading LIRLets inside the loop body.
        idx = 0
        while idx < len(cur.body) and isinstance(cur.body[idx], LIRLet):
            lt = cur.body[idx]
            assert isinstance(lt, LIRLet)
            local_lets[lt.name] = _lir_expr_to_pymbolic(
                lt.value, let_env=local_lets, index_mode=False
            )
            idx += 1

        remaining = cur.body[idx:]
        if len(remaining) != 1:
            return None
        only = remaining[0]
        if isinstance(only, LIRFor):
            cur = only
            continue
        if (
            isinstance(only, LIRStore)
            and only.buffer == acc_name
            and not only.indices
            and only.op == "+"
        ):
            body_expr = _lir_expr_to_pymbolic(
                only.value, let_env=local_lets, index_mode=False
            )
            return loops, "sum", body_expr
        return None


def _make_lifted_schedule(term: Term, *, target: str = "c") -> Any:
    """Build a real :class:`loopty.schedule.Schedule` with handle accessors."""
    sched_mod = importlib.import_module("loopty.schedule")
    handles_mod = importlib.import_module("loopty.ir.handles")

    base_cls = sched_mod.Schedule
    loop_cls = handles_mod.Loop
    array_cls = handles_mod.Array

    class _LiftedSchedule(base_cls):  # type: ignore[misc, valid-type]
        """Real :class:`Schedule` preserving loop/array handles across clones."""

        def _clone(self) -> Any:
            other = object.__new__(type(self))
            other.__dict__.update(self.__dict__)
            other._storage_binding = object()
            other._launch_cache = None
            other._host_launch_cache = None
            other._workgroup_plan = None
            other._waivers = dict(getattr(self, "_waivers", ()))
            return other

        def loop(self, name: str) -> Any:
            """Return the :class:`~loopty.ir.handles.Loop` handle for loop ``name``."""
            for b in self._term.binders:
                if b.binder == name or b.name == name:
                    return loop_cls(self._handles, b)
            # Check loops created by split/tile/affine transforms.
            if name in getattr(self, "_order", ()):
                return loop_cls(self._handles, None, (), name)
            raise AttributeError(
                f"Lifted Schedule {self._term.name!r} has no loop named {name!r}; "
                f"available: {[b.binder for b in self._term.binders]}"
            )

        def array(self, name: str) -> Any:
            """Return the :class:`~loopty.ir.handles.Array` handle for ``name``."""
            arr_names = set(self._handles.root_arrays)
            if name in arr_names:
                return array_cls(self._handles, (), name)
            raise AttributeError(
                f"Lifted Schedule {self._term.name!r} has no array named {name!r}; "
                f"available: {sorted(arr_names)}"
            )

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                pass
            # Resolve source loop binders and array names directly on sched!
            term_obj = self.__dict__.get("_term")
            handles_obj = self.__dict__.get("_handles")
            if term_obj is not None and handles_obj is not None:
                for b in term_obj.binders:
                    if b.binder == name or b.name == name:
                        return loop_cls(handles_obj, b)
                if name in handles_obj.root_arrays:
                    return array_cls(handles_obj, (), name)
            raise AttributeError(
                f"'Schedule' for lifted region {getattr(term_obj, 'name', '')!r} "
                f"has no attribute {name!r}"
            )

    return _LiftedSchedule(term, target=target)


def _synthesize_standalone_kernel_from_region(
    region: LIRAffineRegion,
    *,
    enclosing_kernel: LIRKernel | None = None,
    vars_scope: Mapping[str, LIRType] | None = None,
    bufs_scope: Mapping[str, _BufSpec] | None = None,
    name: str | None = None,
) -> tuple[LIRKernel, dict[str, AddressSpace]]:
    """Build a standalone :class:`LIRKernel` from an :class:`LIRAffineRegion`."""
    reg_name = name or region.name
    promoted_spaces: dict[str, AddressSpace] = {}

    if vars_scope is not None and bufs_scope is not None:
        vscope = dict(vars_scope)
        bscope = dict(bufs_scope)
    elif enclosing_kernel is not None:
        # Locate the region inside enclosing_kernel to reconstruct exact scope.
        regions = _discover_regions(enclosing_kernel, require_loop=False)
        matched = [r for r in regions if r.explicit and r.name == region.name]
        if not matched:
            raise LIRLiftError(
                f"LIRAffineRegion {region.name!r} was not found in enclosing "
                f"kernel {enclosing_kernel.name!r}"
            )
        vscope, bscope = _collect_scope_at_path(
            enclosing_kernel, matched[0].path, matched[0].stmt_slice[0]
        )
    else:
        # Best-effort inference for a bare LIRAffineRegion without enclosing kernel.
        vscope, bscope = _infer_bare_region_scope(region)

    eff = _analyze_effects(region.body)
    if eff.outer_scalar_writes:
        raise LIRLiftError(
            f"LIRAffineRegion {reg_name!r} mutates enclosing scalar(s) "
            f"{sorted(eff.outer_scalar_writes)} and cannot be lifted to Schedule; "
            "use optimize_lir() or specialize_region_with_loopy()."
        )

    all_outputs = tuple(
        dict.fromkeys(
            (
                *region.outputs,
                *(
                    b
                    for b in sorted(eff.bufs_written)
                    if b in bscope and not bscope[b].is_scalar_alloc
                ),
            )
        )
    )
    all_inputs = tuple(
        dict.fromkeys(
            b
            for b in (
                *region.inputs,
                *(
                    b
                    for b in sorted(eff.bufs_read)
                    if b in bscope and not bscope[b].is_scalar_alloc
                ),
            )
            if b not in all_outputs
        )
    )
    scalar_needed: list[str] = list(region.params)
    for sv in sorted(eff.vars_read):
        if sv in vscope and sv not in scalar_needed:
            scalar_needed.append(sv)
    for bname in (*all_outputs, *all_inputs):
        if bname not in bscope:
            raise LIRLiftError(
                f"Buffer {bname!r} referenced by LIRAffineRegion {reg_name!r} has "
                "no shape/dtype metadata; pass enclosing_kernel or lift via "
                "LIRSchedule.on_region()."
            )
        for dim in bscope[bname].shape:
            dvars, _ = _expr_vars_and_bufs(dim)
            for dv in sorted(dvars):
                if dv in vscope and dv not in scalar_needed:
                    scalar_needed.append(dv)

    params: list[LIRParam] = []
    for bname in all_outputs:
        spec = bscope[bname]
        if spec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = spec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=spec.dtype,
                shape=spec.shape,
                address_space=aspace,
                readonly=False,
            )
        )
    for bname in all_inputs:
        spec = bscope[bname]
        if spec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = spec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=spec.dtype,
                shape=spec.shape,
                address_space=aspace,
                readonly=True,
            )
        )
    for sname in scalar_needed:
        if sname not in vscope:
            raise LIRLiftError(
                f"Scalar parameter {sname!r} of LIRAffineRegion {reg_name!r} is "
                "not defined in scope."
            )
        params.append(
            LIRParam(
                name=sname,
                dtype=vscope[sname],
                shape=(),
                address_space=AddressSpace.PRIVATE,
            )
        )

    sub_body = (
        _rewrite_addr_spaces_stmts(region.body, promoted_spaces)
        if promoted_spaces
        else region.body
    )
    c_safe_name = re.sub(r"[^A-Za-z0-9_]", "_", reg_name)
    if not c_safe_name or c_safe_name[0].isdigit():
        c_safe_name = f"r_{c_safe_name}"
    sub_kernel = LIRKernel(
        name=c_safe_name,
        params=tuple(params),
        body=tuple(sub_body),
        return_type=None,
    )
    errs = verify_lir(sub_kernel)
    if errs:
        raise LIRLiftError(
            f"Constructed sub-kernel for region {reg_name!r} failed verify_lir: "
            + "; ".join(errs)
        )
    return sub_kernel, promoted_spaces


def _infer_bare_region_scope(
    region: LIRAffineRegion,
) -> tuple[dict[str, LIRType], dict[str, _BufSpec]]:
    """Best-effort dtype/shape inference when lifting a standalone LIRAffineRegion."""
    vars_scope: dict[str, LIRType] = {p: I64 for p in region.params}
    buf_dtypes: dict[str, LIRType] = {}
    buf_ranks: dict[str, int] = {}
    buf_spaces: dict[str, AddressSpace] = {}
    loop_stops: dict[str, LIRExpr] = {}
    buf_axis_hints: dict[tuple[str, int], LIRExpr] = {}

    def _walk_expr(e: LIRExpr) -> None:
        if isinstance(e, LIRVar):
            if e.name not in loop_stops and e.name not in vars_scope:
                vars_scope[e.name] = e.dtype
        elif isinstance(e, LIRLoad) and e.indices:
            buf_dtypes.setdefault(e.buffer, e.dtype)
            buf_ranks.setdefault(e.buffer, len(e.indices))
            buf_spaces.setdefault(e.buffer, e.address_space)
            for ax, idx in enumerate(e.indices):
                _walk_expr(idx)
                if isinstance(idx, LIRVar) and idx.name in loop_stops:
                    buf_axis_hints.setdefault((e.buffer, ax), loop_stops[idx.name])
        elif isinstance(e, LIRUnary):
            _walk_expr(e.operand)
        elif isinstance(e, LIRBinary):
            _walk_expr(e.left)
            _walk_expr(e.right)
        elif isinstance(e, LIRSelect):
            _walk_expr(e.cond)
            _walk_expr(e.then_val)
            _walk_expr(e.else_val)
        elif isinstance(e, LIRCall):
            for a in e.args:
                _walk_expr(a)
        elif isinstance(e, LIRCast):
            _walk_expr(e.expr)

    def _walk_stmts(block: Sequence[LIRStmt], local_vars: set[str]) -> None:
        lvars = set(local_vars)
        for s in block:
            if isinstance(s, LIRFor):
                _walk_expr(s.start)
                _walk_expr(s.stop)
                loop_stops[s.var] = s.stop
                _walk_stmts(s.body, lvars | {s.var})
            elif isinstance(s, LIRLet):
                _walk_expr(s.value)
                lvars.add(s.name)
            elif isinstance(s, LIRAlloc):
                if s.init is not None:
                    _walk_expr(s.init)
                lvars.add(s.name)
            elif isinstance(s, LIRStore):
                _walk_expr(s.value)
                if s.indices:
                    buf_dtypes.setdefault(s.buffer, s.value.dtype)
                    buf_ranks.setdefault(s.buffer, len(s.indices))
                    buf_spaces.setdefault(s.buffer, s.address_space)
                    for ax, idx in enumerate(s.indices):
                        _walk_expr(idx)
                        if isinstance(idx, LIRVar) and idx.name in loop_stops:
                            buf_axis_hints.setdefault(
                                (s.buffer, ax), loop_stops[idx.name]
                            )
            elif isinstance(s, LIRIf):
                _walk_expr(s.cond)
                _walk_stmts(s.then_body, lvars)
                _walk_stmts(s.else_body, lvars)
            elif isinstance(s, LIRAffineRegion):
                _walk_stmts(s.body, lvars)

    _walk_stmts(region.body, set())

    # Remove loop induction variables from vars_scope.
    for lv in loop_stops:
        vars_scope.pop(lv, None)

    bufs_scope: dict[str, _BufSpec] = {}
    all_buf_names = set(region.inputs) | set(region.outputs) | set(buf_dtypes)
    for bname in sorted(all_buf_names):
        if bname not in buf_dtypes or bname not in buf_ranks:
            raise LIRLiftError(
                f"Cannot infer dtype/rank for buffer {bname!r} in bare "
                f"LIRAffineRegion {region.name!r}; pass enclosing_kernel or use "
                "LIRSchedule.on_region()."
            )
        rank = buf_ranks[bname]
        shape: list[LIRExpr] = []
        for ax in range(rank):
            hint = buf_axis_hints.get((bname, ax))
            if hint is None:
                dim_name = f"__dim_{bname}_{ax}"
                vars_scope[dim_name] = I64
                hint = LIRVar(dim_name, I64)
            shape.append(hint)
        bufs_scope[bname] = _BufSpec(
            name=bname,
            dtype=buf_dtypes[bname],
            shape=tuple(shape),
            address_space=buf_spaces.get(bname, AddressSpace.GLOBAL),
            readonly=bname not in region.outputs,
        )
    return vars_scope, bufs_scope


def _lift_lir_kernel_to_term(kernel: LIRKernel) -> Term:
    """Lift a strictly affine :class:`LIRKernel` into a Loopty :class:`Term`."""
    isl = importlib.import_module("islpy")
    lanky_terms = importlib.import_module("lanky.terms")
    term_mod = importlib.import_module("loopty.ir.term")

    errs = verify_lir(kernel)
    if errs:
        raise LIRLiftError(
            f"Cannot lift invalid LIRKernel {kernel.name!r}: " + "; ".join(errs)
        )

    scalar_params = {p.name: p.dtype for p in kernel.params if not p.is_buffer}
    int_params = {nm for nm, dt in scalar_params.items() if dt.is_int}
    if not is_affine_region(kernel.body, affine_vars=int_params):
        raise LIRLiftError(
            f"Region/kernel {kernel.name!r} is not strictly quasi-affine and "
            "cannot be lifted to a Loopty Schedule; use optimize_lir() or "
            "specialize_region_with_loopy()."
        )

    # Identify scalar params that act as non-negative array sizes or loop extents.
    size_param_names: set[str] = set()
    for p in kernel.params:
        if p.is_buffer:
            for dim in p.shape:
                dvars, _ = _expr_vars_and_bufs(dim)
                size_param_names.update(dvars & int_params)

    # Build Term.params preserving exact names, dtypes, shapes, and symbolic params.
    term_params: list[tuple[str, Any]] = []
    buf_dtypes: dict[str, LIRType] = {}
    for p in kernel.params:
        if p.is_buffer:
            buf_dtypes[p.name] = p.dtype
            axes = tuple(_lir_expr_to_pymbolic(dim, index_mode=True) for dim in p.shape)
            elem_sort = _lir_type_to_lanky_sort(p.dtype)
            arr_ty = term_mod.ArrType(
                axes=axes,
                dtype=elem_sort,
                ragged=(False,) * len(axes),
            )
            term_params.append((p.name, arr_ty))
        else:
            sort = _lir_type_to_lanky_sort(p.dtype, is_size=p.name in size_param_names)
            term_params.append((p.name, sort))

    all_isl_params = sorted(int_params)
    param_header = f"[{', '.join(all_isl_params)}] -> " if all_isl_params else ""
    base_constraints: list[str] = [f"{s} >= 0" for s in sorted(size_param_names)]

    # Infer in-bounds ISL constraints for scalar-parameter buffer indices
    # (e.g. enclosing CSR `row` in `y[row, j]` or chunk base `p_chunk` in
    # `vals[p_chunk + dp]`) so S2 bounds checking decides every access cleanly.
    buf_shapes_map: dict[str, tuple[LIRExpr, ...]] = {
        p.name: p.shape for p in kernel.params if p.is_buffer
    }

    def _collect_param_index_bounds(
        block: Sequence[LIRStmt],
        loop_bounds: dict[str, tuple[LIRExpr, LIRExpr]],
        local_lets: dict[str, LIRExpr],
    ) -> None:
        lets = dict(local_lets)

        def _expand_lir(e: LIRExpr) -> LIRExpr:
            cur = e
            for _ in range(len(lets) + 1):
                vs, _ = _expr_vars_and_bufs(cur)
                sub = {v: lets[v] for v in vs if v in lets}
                if not sub:
                    break
                cur = _subst_expr(cur, sub)
            return cur

        def _check_access(buf: str, indices: Sequence[LIRExpr]) -> None:
            shape = buf_shapes_map.get(buf)
            if shape is None or len(shape) != len(indices):
                return
            for ax_expr, dim_expr in zip(indices, shape, strict=True):
                exp = _expand_lir(ax_expr)
                vs, bs = _expr_vars_and_bufs(exp)
                if bs:
                    continue
                used_params = vs & int_params
                used_loops = vs & set(loop_bounds)
                if not used_params:
                    continue
                if not is_affine_expr(
                    exp, int_params | set(loop_bounds), allow_piecewise=False
                ):
                    continue
                if not is_affine_expr(dim_expr, int_params, allow_piecewise=False):
                    continue
                dim_s = _lir_affine_to_isl_str(dim_expr)
                if not used_loops:
                    # Pure parameter index (e.g. `row` in `y[row, j]`): 0 <= exp < dim.
                    exp_s = _lir_affine_to_isl_str(exp)
                    c_lo = f"0 <= {exp_s}"
                    c_hi = f"{exp_s} < {dim_s}"
                    if c_lo not in base_constraints:
                        base_constraints.append(c_lo)
                    if c_hi not in base_constraints:
                        base_constraints.append(c_hi)
                elif len(used_loops) == 1:
                    lv = next(iter(used_loops))
                    lo_b, hi_b = loop_bounds[lv]
                    lf = _expr_linear_form(exp, lv, int_params)
                    if lf is not None and lf[0] > 0:
                        lo_expr = _subst_expr(exp, {lv: lo_b})
                        hi_expr = _subst_expr(exp, {lv: hi_b})
                        if is_affine_expr(
                            lo_expr, int_params, allow_piecewise=False
                        ) and is_affine_expr(
                            hi_expr, int_params, allow_piecewise=False
                        ):
                            c_lo = f"0 <= {_lir_affine_to_isl_str(lo_expr)}"
                            # For coeff == 1 and lv < hi_b, exp(hi_b) <= dim.
                            if lf[0] == 1:
                                c_hi = f"{_lir_affine_to_isl_str(hi_expr)} <= {dim_s}"
                            else:
                                last_lv = LIRBinary("-", hi_b, LIRConst(1, I64), I64)
                                last_exp = _subst_expr(exp, {lv: last_lv})
                                c_hi = f"{_lir_affine_to_isl_str(last_exp)} < {dim_s}"
                            if c_lo not in base_constraints:
                                base_constraints.append(c_lo)
                            if c_hi not in base_constraints:
                                base_constraints.append(c_hi)

        def _walk_e(e: LIRExpr) -> None:
            if isinstance(e, LIRLoad) and e.indices:
                _check_access(e.buffer, e.indices)
                for ix in e.indices:
                    _walk_e(ix)
            elif isinstance(e, LIRUnary):
                _walk_e(e.operand)
            elif isinstance(e, LIRBinary):
                _walk_e(e.left)
                _walk_e(e.right)
            elif isinstance(e, LIRSelect):
                _walk_e(e.cond)
                _walk_e(e.then_val)
                _walk_e(e.else_val)
            elif isinstance(e, LIRCall):
                for a in e.args:
                    _walk_e(a)
            elif isinstance(e, LIRCast):
                _walk_e(e.expr)

        for s in block:
            if isinstance(s, LIRLet):
                _walk_e(s.value)
                lets[s.name] = s.value
            elif isinstance(s, LIRStore):
                if s.indices:
                    _check_access(s.buffer, s.indices)
                    for ix in s.indices:
                        _walk_e(ix)
                _walk_e(s.value)
            elif isinstance(s, LIRFor):
                _walk_e(s.start)
                _walk_e(s.stop)
                nb = dict(loop_bounds)
                nb[s.var] = (s.start, s.stop)
                _collect_param_index_bounds(s.body, nb, lets)
            elif isinstance(s, LIRIf):
                _walk_e(s.cond)
                _collect_param_index_bounds(s.then_body, loop_bounds, lets)
                _collect_param_index_bounds(s.else_body, loop_bounds, lets)
            elif isinstance(s, LIRAffineRegion):
                _collect_param_index_bounds(s.body, loop_bounds, lets)

    _collect_param_index_bounds(kernel.body, {}, {})

    stmts_out: list[Any] = []
    binders_seen: dict[str, Any] = {}
    temporaries: list[tuple[str, Any]] = []
    scoped_temps: list[Any] = []
    stmt_counter = 0

    def _register_binder(name: str, *, is_sum: bool = False) -> None:
        if name not in binders_seen:
            binders_seen[name] = term_mod.Binder(
                name=name, binder=name, where=f"<lir:{kernel.name}>", sum=is_sum
            )

    def _make_isl_set(
        inames: tuple[str, ...],
        constraints: Sequence[str],
    ) -> Any:
        dims_str = ", ".join(inames)
        all_c = [*base_constraints, *constraints]
        cond_str = f" : {' and '.join(all_c)}" if all_c else ""
        spec = f"{param_header}{{ [{dims_str}]{cond_str} }}"
        try:
            return isl.Set(spec)
        except Exception as exc:
            raise LIRLiftError(
                f"Failed to construct ISL domain {spec!r} for region "
                f"{kernel.name!r}: {exc}; use optimize_lir() or "
                "specialize_region_with_loopy()."
            ) from exc

    def _next_stmt_id() -> str:
        nonlocal stmt_counter
        sid = f"S{stmt_counter}"
        stmt_counter += 1
        return sid

    def _lift_block(
        block: Sequence[LIRStmt],
        inames: tuple[str, ...],
        constraints: tuple[str, ...],
        order_prefix: tuple[int, ...],
        let_env: dict[str, Any],
    ) -> None:
        local_lets = dict(let_env)
        pos = 0
        idx = 0
        n = len(block)

        while idx < n:
            stmt = block[idx]

            if isinstance(stmt, LIRAffineRegion):
                _lift_block(
                    stmt.body,
                    inames,
                    constraints,
                    (*order_prefix, pos),
                    local_lets,
                )
                pos += 1
                idx += 1
                continue

            if isinstance(stmt, LIRLet):
                local_lets[stmt.name] = _lir_expr_to_pymbolic(
                    stmt.value, let_env=local_lets, index_mode=False
                )
                idx += 1
                continue

            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    if stmt.init is not None:
                        raise LIRLiftError(
                            f"Initialized local buffer alloc {stmt.name!r} inside "
                            f"region {kernel.name!r} is not supported by "
                            "lift_region_to_schedule; use optimize_lir() or "
                            "specialize_region_with_loopy()."
                        )
                    axes = tuple(
                        _lir_expr_to_pymbolic(d, let_env=local_lets, index_mode=True)
                        for d in stmt.shape
                    )
                    arr_ty = term_mod.ArrType(
                        axes=axes,
                        dtype=_lir_type_to_lanky_sort(stmt.dtype),
                        ragged=(False,) * len(axes),
                    )
                    buf_dtypes[stmt.name] = stmt.dtype
                    temporaries.append((stmt.name, arr_ty))
                    if inames:
                        mem = (
                            "local"
                            if stmt.address_space is AddressSpace.SHARED
                            else "private"
                        )
                        scoped_temps.append(
                            term_mod.ScopedTemp(
                                name=stmt.name, typ=arr_ty, scope=inames, memory=mem
                            )
                        )
                    idx += 1
                    continue

                # Scalar LIRAlloc: must match canonical reduction accumulator pattern
                # (init=0.0 -> reduction LIRFor(s) -> consuming LIRStore/LIRLet).
                if (
                    stmt.init is not None
                    and isinstance(stmt.init, LIRConst)
                    and float(stmt.init.value) == 0.0
                    and idx + 1 < n
                    and isinstance(block[idx + 1], LIRFor)
                ):
                    red_loop = block[idx + 1]
                    assert isinstance(red_loop, LIRFor)
                    matched = _extract_reduction_loop_chain(
                        red_loop, stmt.name, stmt.dtype, local_lets
                    )
                    if matched is not None:
                        red_loops, red_op, red_body = matched
                        red_inames = tuple(v for v, _, _ in red_loops)
                        red_constraints = list(constraints)
                        for rv, rstart, rstop in red_loops:
                            _register_binder(rv, is_sum=True)
                            red_constraints.append(
                                f"{_lir_affine_to_isl_str(rstart)} <= {rv}"
                            )
                            red_constraints.append(
                                f"{rv} < {_lir_affine_to_isl_str(rstop)}"
                            )
                        red_dom = _make_isl_set((*inames, *red_inames), red_constraints)
                        exactness = "approx" if stmt.dtype.is_float else "exact"
                        red_obj = term_mod.Reduction(
                            op=red_op,
                            inames=red_inames,
                            domain=red_dom,
                            body=red_body,
                            exactness=exactness,
                        )
                        local_lets[stmt.name] = red_obj
                        idx += 2
                        continue

                raise LIRLiftError(
                    f"Mutable scalar allocation {stmt.name!r} in region "
                    f"{kernel.name!r} does not match a canonical reduction pattern; "
                    "use optimize_lir() or specialize_region_with_loopy()."
                )

            if isinstance(stmt, LIRFor):
                step_val = _eval_const_int(stmt.step)
                if step_val != 1:
                    raise LIRLiftError(
                        f"Loop {stmt.var!r} has non-unit step {stmt.step!r}, which "
                        "cannot be lifted directly to Schedule; use optimize_lir() "
                        "or specialize_region_with_loopy()."
                    )
                _register_binder(stmt.var, is_sum=False)
                lo_s = _lir_affine_to_isl_str(stmt.start)
                hi_s = _lir_affine_to_isl_str(stmt.stop)
                new_constraints = (
                    *constraints,
                    f"{lo_s} <= {stmt.var}",
                    f"{stmt.var} < {hi_s}",
                )
                _lift_block(
                    stmt.body,
                    (*inames, stmt.var),
                    new_constraints,
                    (*order_prefix, pos),
                    local_lets,
                )
                pos += 1
                idx += 1
                continue

            if isinstance(stmt, LIRIf):
                then_c = _lir_cond_to_isl_str(stmt.cond, negate=False)
                _lift_block(
                    stmt.then_body,
                    inames,
                    (*constraints, then_c),
                    (*order_prefix, pos),
                    local_lets,
                )
                pos += 1
                if stmt.else_body:
                    else_c = _lir_cond_to_isl_str(stmt.cond, negate=True)
                    _lift_block(
                        stmt.else_body,
                        inames,
                        (*constraints, else_c),
                        (*order_prefix, pos),
                        local_lets,
                    )
                    pos += 1
                idx += 1
                continue

            if isinstance(stmt, LIRStore):
                if not stmt.indices:
                    raise LIRLiftError(
                        f"Scalar store to {stmt.buffer!r} inside region "
                        f"{kernel.name!r} cannot be lifted to Schedule; use "
                        "optimize_lir() or specialize_region_with_loopy()."
                    )
                if not inames:
                    raise LIRLiftError(
                        f"Top-level scalar/non-loop store to {stmt.buffer!r} in "
                        f"region {kernel.name!r} has no enclosing affine loop; "
                        "use optimize_lir() or specialize_region_with_loopy()."
                    )
                idx_exprs = tuple(
                    _lir_expr_to_pymbolic(i, let_env=local_lets, index_mode=True)
                    for i in stmt.indices
                )
                rhs_expr = _lir_expr_to_pymbolic(
                    stmt.value, let_env=local_lets, index_mode=False
                )
                sub_idx = idx_exprs[0] if len(idx_exprs) == 1 else idx_exprs
                lhs_sub = lanky_terms.Subscript(lanky_terms.Var(stmt.buffer), sub_idx)
                b_dtype = buf_dtypes.get(stmt.buffer, stmt.value.dtype)
                exact = "approx" if b_dtype.is_float else "exact"

                if stmt.op is None:
                    kind = "assign"
                    expr = rhs_expr
                    stmt_exactness = None
                elif stmt.op == "+":
                    kind = "accumulate"
                    expr = lanky_terms.Add((lhs_sub, rhs_expr))
                    stmt_exactness = exact
                elif stmt.op == "-":
                    kind = "accumulate"
                    expr = term_mod.Difference((lhs_sub, rhs_expr))
                    stmt_exactness = exact
                elif stmt.op == "*":
                    kind = "assign"
                    expr = lanky_terms.Product((lhs_sub, rhs_expr))
                    stmt_exactness = None
                elif stmt.op == "/":
                    kind = "assign"
                    expr = lanky_terms.Quotient(lhs_sub, rhs_expr)
                    stmt_exactness = None
                else:
                    raise LIRLiftError(
                        f"Unsupported store operator {stmt.op!r} in region "
                        f"{kernel.name!r}; use optimize_lir() or "
                        "specialize_region_with_loopy()."
                    )

                dom = _make_isl_set(inames, constraints)
                stmt_order = (*order_prefix, pos)
                # Ensure order length equals len(inames) + 1.
                if len(stmt_order) < len(inames) + 1:
                    stmt_order = (
                        *stmt_order,
                        *(0,) * (len(inames) + 1 - len(stmt_order)),
                    )
                elif len(stmt_order) > len(inames) + 1:
                    stmt_order = stmt_order[: len(inames) + 1]

                stmts_out.append(
                    term_mod.Stmt(
                        id=_next_stmt_id(),
                        inames=inames,
                        domain=dom,
                        assignee=term_mod.Access(stmt.buffer, idx_exprs),
                        expr=expr,
                        kind=kind,
                        guard=None,
                        where=f"<lir:{kernel.name}>",
                        order=stmt_order,
                        exactness=stmt_exactness,
                        spelled=inames,
                    )
                )
                pos += 1
                idx += 1
                continue

            raise LIRLiftError(
                f"Unsupported statement {type(stmt).__name__} in region "
                f"{kernel.name!r}; use optimize_lir() or "
                "specialize_region_with_loopy()."
            )

    _lift_block(kernel.body, (), (), (), {})

    if not stmts_out:
        raise LIRLiftError(
            f"Region {kernel.name!r} contains no liftable affine array stores; "
            "use optimize_lir() or specialize_region_with_loopy()."
        )

    return term_mod.Term(
        name=kernel.name,
        params=tuple(term_params),
        sizes=(),
        stmts=tuple(stmts_out),
        post=None,
        temporaries=tuple(temporaries),
        scoped_temporaries=tuple(scoped_temps),
        binders=tuple(binders_seen.values()),
    )


def lift_region_to_schedule(
    region: LIRAffineRegion | LIRKernel,
    *,
    enclosing_kernel: LIRKernel | None = None,
    name: str | None = None,
    target: str = "c",
) -> Any:
    """Lift a canonical affine ``LIRAffineRegion`` or ``LIRKernel`` to a ``Schedule``.

    Preserves array names, dtypes, shapes, and symbolic parameters in the lifted
    :class:`~loopty.ir.term.Term` and returns a real :class:`~loopty.schedule.Schedule`
    supporting ``.tile(...)``, ``.split(...)``, ``.interchange(...)``,
    ``.vectorize(...)``, ``.unroll(...)``, ``.cache_private(...)``, S2 ISL checks,
    and optional ``.certify()`` L2 Lean certification.

    Raises :class:`LIRLiftError` (never silently dropping semantics) when the
    region contains unsupported constructs, directing callers to
    :func:`~loopty.ir.lir.optimize_lir` or
    :func:`~loopty.backends.loopy_outline.specialize_region_with_loopy`.
    """
    if isinstance(region, LIRAffineRegion):
        sub_kernel, _ = _synthesize_standalone_kernel_from_region(
            region, enclosing_kernel=enclosing_kernel, name=name
        )
    elif isinstance(region, LIRKernel):
        sub_kernel = replace(region, name=name) if name is not None else region
    else:
        raise LIRLiftError(
            "lift_region_to_schedule expects an LIRAffineRegion or LIRKernel, "
            f"got {type(region).__name__}"
        )

    term = _lift_lir_kernel_to_term(sub_kernel)
    return _make_lifted_schedule(term, target=target)


# ---------------------------------------------------------------------------
# LIRSchedule: Immutable History-Recording Structural Schedule
# ---------------------------------------------------------------------------


class LIRSchedule:
    """Immutable, history-recording structural schedule over an :class:`LIRKernel`.

    Wraps an enclosing (possibly non-affine) :class:`LIRKernel`, enforces
    :func:`~loopty.ir.lir.verify_lir` after every transform, records explicit
    evidence labels in :attr:`history`, exposes affine islands via
    :meth:`regions`, and bridges bidirectionally to Loopty's checked
    :class:`~loopty.schedule.Schedule` and peer ``LoopyBackend``.
    """

    def __init__(
        self,
        kernel: LIRKernel,
        *,
        _history: tuple[LIRTransformRecord, ...] = (),
        _callees: tuple[LIRKernel, ...] = (),
        _preset_report: Any = None,
        _lineage: RegionLineage | None = None,
    ) -> None:
        if not isinstance(kernel, LIRKernel):
            raise TypeError(
                f"LIRSchedule expects an LIRKernel, got {type(kernel).__name__}"
            )
        errors = verify_lir(kernel)
        if errors:
            raise LIRTransformError(
                f"LIRKernel {kernel.name!r} failed verify_lir: " + "; ".join(errors)
            )
        self._kernel = kernel
        self._history = tuple(_history)
        self._callees = tuple(_callees)
        self._preset_report = _preset_report
        if _lineage is None:
            all_regs = _discover_regions(
                kernel, require_loop=False, include_non_affine=True
            )
            self._lineage = RegionLineage(
                edges=(),
                active=tuple(r.to_handle() for r in all_regs),
            )
        else:
            self._lineage = _lineage

    @property
    def preset(self) -> Any:
        """The :class:`~loopty.schedule.presets.PresetReport`, if preset-built."""
        return self._preset_report

    def _with_preset_report(self, report: Any) -> LIRSchedule:
        return LIRSchedule(
            self._kernel,
            _history=self._history,
            _callees=self._callees,
            _preset_report=report,
            _lineage=self._lineage,
        )

    def apply_preset(self, preset: Any, **overrides: Any) -> LIRSchedule:
        """Apply a named checked transform preset to this ``LIRSchedule``."""
        presets_mod = importlib.import_module("loopty.schedule.presets")
        return presets_mod.apply_preset(self, preset, **overrides)

    def explain(self) -> str:
        """Return a human-readable summary of applied transforms and evidence."""
        lines = [
            f"LIRSchedule(kernel={self._kernel.name!r}, "
            f"regions={[r.name for r in self.regions()]})",
            "Transform history:",
        ]
        if self._history:
            for rec in self._history:
                detail = f" -- {rec.details}" if rec.details else ""
                lines.append(
                    f"  - {rec.transform}({rec.target!r}) [{rec.evidence}]{detail}"
                )
        else:
            lines.append("  (identity LIR schedule)")
        if self._lineage.edges:
            lines.append("Region lineage:")
            for edge in self._lineage.edges:
                lines.append(f"  - {edge.format_edge()}")
        if self._preset_report is not None:
            lines.append("")
            lines.append(self._preset_report.explain())
        return "\n".join(lines)

    @property
    def kernel(self) -> LIRKernel:
        """The current structural-checked :class:`LIRKernel`."""
        return self._kernel

    @property
    def history(self) -> tuple[LIRTransformRecord, ...]:
        """Immutable tuple of all transforms, evidence labels, and contracts."""
        return self._history

    @property
    def callees(self) -> tuple[LIRKernel, ...]:
        """Outlined or called helper kernels attached to this schedule."""
        return self._callees

    def _next(
        self,
        new_kernel: LIRKernel,
        record: LIRTransformRecord,
        *,
        callees: tuple[LIRKernel, ...] | None = None,
        lineage_edge: RegionLineageEdge | None = None,
    ) -> LIRSchedule:
        errors = verify_lir(new_kernel)
        if errors:
            raise LIRTransformError(
                f"Internal verification failure after {record.transform} on "
                f"{record.target!r}: " + "; ".join(errors)
            )
        new_all = _discover_regions(
            new_kernel, require_loop=False, include_non_affine=True
        )
        new_handles = tuple(r.to_handle() for r in new_all)
        new_lineage = self._lineage.with_update(
            active=new_handles,
            edge=lineage_edge,
        )
        return LIRSchedule(
            new_kernel,
            _history=(*self._history, record),
            _callees=self._callees if callees is None else callees,
            _lineage=new_lineage,
        )

    # -----------------------------------------------------------------------
    # Region Discovery, First-Class Addressing & Region Lineage DAG
    # -----------------------------------------------------------------------

    def regions(
        self,
        *,
        require_loop: bool = True,
        include_non_affine: bool = False,
    ) -> tuple[LIRAffineRegionInfo, ...]:
        """Re-discover regions (affine by default, or all if ``include_non_affine``)."""
        return _discover_regions(
            self._kernel,
            require_loop=require_loop,
            include_non_affine=include_non_affine,
        )

    def _all_region_infos(self) -> tuple[LIRAffineRegionInfo, ...]:
        return _discover_regions(
            self._kernel, require_loop=False, include_non_affine=True
        )

    def region(
        self,
        name: str | RegionHandle | None = None,
        *,
        writes: str | None = None,
        reads: str | None = None,
        loop: str | None = None,
        affine: bool | None = None,
    ) -> RegionHandle:
        """Address a region by explicit anchor, semantic path, or structural selector.

        Raises :class:`StaleRegionError` if ``name`` was superseded by a prior
        transform, or :class:`AmbiguousRegionError` if >1 active region matches.
        """
        handles = tuple(r.to_handle() for r in self._all_region_infos())
        return resolve_region_selector(
            handles,
            self._lineage,
            name=name,
            writes=writes,
            reads=reads,
            loop=loop,
            affine=affine,
        )

    def show_regions(self) -> str:
        """Render a human-readable summary of active regions and lineage DAG."""
        handles = tuple(r.to_handle() for r in self._all_region_infos())
        return format_region_table(
            handles,
            lineage=self._lineage,
            title=f"Regions of {self._kernel.name}",
        )

    def region_lineage(self) -> RegionLineage:
        """Return the immutable Region Lineage DAG for this schedule."""
        return self._lineage

    def _resolve_loop_or_region(
        self,
        target: str | RegionHandle,
        *,
        allow_while: bool = False,
        transform_name: str,
    ) -> tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, str | None]:
        """Resolve ``target`` as a loop var, dot-path, or active region handle."""
        tname = (
            (target.hierarchical_path or target.id)
            if isinstance(target, RegionHandle)
            else target
        )
        if self._lineage.is_stale(tname):
            raise self._lineage.make_stale_error(tname)

        matches = _find_loops(self._kernel, tname, allow_while=allow_while)
        if len(matches) == 1:
            path, idx, node, _ = matches[0]
            enc = _enclosing_region_at_path(self._kernel, path, idx)
            parent_reg_id = enc[2].name if enc is not None else None
            return path, idx, node, parent_reg_id
        if len(matches) > 1:
            path, idx, node = _resolve_single_loop(
                self._kernel,
                tname,
                allow_while=allow_while,
                transform_name=transform_name,
            )
            enc = _enclosing_region_at_path(self._kernel, path, idx)
            return path, idx, node, (enc[2].name if enc is not None else None)

        # Try resolving as an active region handle (explicit anchor, hierarchical
        # path, or semantic path).
        all_regs = self._all_region_infos()
        exact_regs = [
            r
            for r in all_regs
            if r.name == tname or (r.hierarchical_path and r.hierarchical_path == tname)
        ]
        reg_matches = (
            exact_regs
            if exact_regs
            else [r for r in all_regs if r.to_handle().matches_name(tname)]
        )
        if len(reg_matches) > 1:
            from loopty.ir.region_lineage import AmbiguousRegionError

            raise AmbiguousRegionError(
                f"{transform_name}: region query {tname!r} matched "
                f"{len(reg_matches)} regions:\n  "
                + "\n  ".join(r.to_handle().summary_line() for r in reg_matches),
                matches=[r.to_handle() for r in reg_matches],
                selector={"name": tname},
            )
        if len(reg_matches) == 1:
            reg = reg_matches[0]
            reg_lineage_id = reg.hierarchical_path or reg.name
            inner_block = (
                reg.region_node.body if reg.region_node is not None else reg.stmts
            )
            inner_path = (
                (*reg.path, reg.stmt_slice[0], "region")
                if reg.region_node is not None
                else reg.path
            )
            loop_type: Any = (LIRFor, LIRWhile) if allow_while else LIRFor
            for sub_i, sub_s in enumerate(inner_block):
                if isinstance(sub_s, loop_type):
                    if reg.region_node is not None:
                        return inner_path, sub_i, sub_s, reg_lineage_id
                    return reg.path, reg.stmt_slice[0] + sub_i, sub_s, reg_lineage_id
                if (
                    isinstance(sub_s, LIRAffineRegion)
                    and len(sub_s.body) == 1
                    and isinstance(sub_s.body[0], loop_type)
                ):
                    return (
                        (*inner_path, sub_i, "region"),
                        0,
                        sub_s.body[0],
                        reg_lineage_id,
                    )

        path, idx, node = _resolve_single_loop(
            self._kernel, tname, allow_while=allow_while, transform_name=transform_name
        )
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        return path, idx, node, (enc[2].name if enc is not None else None)

    def _semantic_id_for_loop(
        self,
        path: tuple[int | str, ...],
        idx: int,
        loop_node: LIRFor,
        parent_reg_id: str | None,
    ) -> tuple[str, str]:
        """Return ``(lineage_parent_id, valid_lir_stem)`` for a loop transform."""
        if parent_reg_id is not None:
            leaf = parent_reg_id.rsplit("/", 1)[-1]
            stem = leaf if _VALID_LIR_REGION_NAME_RE.match(leaf) else loop_node.var
            return parent_reg_id, stem
        enc_loops: list[str] = []
        block: Sequence[LIRStmt] = self._kernel.body
        k = 0
        while k < len(path):
            p_i = path[k]
            p_b = path[k + 1]
            assert isinstance(p_i, int) and isinstance(p_b, str)
            node = block[p_i]
            if p_b == "for":
                assert isinstance(node, LIRFor)
                enc_loops.append(node.var)
                block = node.body
            elif p_b == "while":
                assert isinstance(node, LIRWhile)
                enc_loops.append(node.name or "while")
                block = node.body
            elif p_b == "then":
                assert isinstance(node, LIRIf)
                block = node.then_body
            elif p_b == "else":
                assert isinstance(node, LIRIf)
                block = node.else_body
            elif p_b == "region":
                assert isinstance(node, LIRAffineRegion)
                block = node.body
            k += 2
        eff = _analyze_effects((loop_node,))
        sem = build_semantic_path(
            enc_loops, eff.loop_vars, sorted(eff.bufs_written), fallback=loop_node.var
        )
        return sem, loop_node.var

    # -----------------------------------------------------------------------
    # Transform 1: stage_gather
    # -----------------------------------------------------------------------

    def stage_gather(
        self,
        loop: str | RegionHandle,
        array: str,
        *,
        index_expr: LIRExpr | str | None = None,
        into: str | None = None,
        region_name: str | None = None,
    ) -> LIRSchedule:
        """Stage indirect reads ``array[idx[k], ...]`` into a contiguous scratch buffer.

        Hoists a gather preface loop immediately before the compute loop and
        rewrites the compute loop to read contiguously from the scratch buffer,
        turning previously non-affine compute into a brand-new named
        :class:`~loopty.ir.lir.LIRAffineRegion`.

        Refuses loudly (:class:`LIRTransformError`) if ``array`` or any index
        buffer/scalar used by the gather is mutated inside ``loop``.
        """
        path, idx, loop_node, parent_reg_id = self._resolve_loop_or_region(
            loop, allow_while=False, transform_name="stage_gather"
        )
        assert isinstance(loop_node, LIRFor)
        parent_id, region_stem = self._semantic_id_for_loop(
            path, idx, loop_node, parent_reg_id
        )

        step_val = _eval_const_int(loop_node.step)
        if step_val != 1:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): requires unit loop step 1, "
                f"got {loop_node.step!r}"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        if array not in bufs_scope or bufs_scope[array].is_scalar_alloc:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): {array!r} is not a buffer in scope"
            )
        arr_spec = bufs_scope[array]

        eff = _analyze_effects(loop_node.body)
        if array in eff.bufs_written:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): refused because {array!r} is "
                f"mutated inside loop {loop_node.var!r}"
            )

        # Collect top-level LIRLet bindings inside loop_node.body so we recognize
        # both direct `x[idx[k]]` and `c = idx[k]; ... x[c]`.
        top_lets: dict[str, LIRLet] = {}
        for s in loop_node.body:
            if isinstance(s, LIRLet):
                top_lets[s.name] = s

        int_scope_vars = {k for k, v in vars_scope.items() if v.is_int}
        affine_vars_in_loop = int_scope_vars | {loop_node.var} | set(eff.loop_vars)

        def _expand_lets(e: LIRExpr) -> LIRExpr:
            cur = e
            for _ in range(len(top_lets) + 1):
                ev, _ = _expr_vars_and_bufs(cur)
                sub = {k: top_lets[k].value for k in ev if k in top_lets}
                if not sub:
                    break
                cur = _subst_expr(cur, sub)
            return cur

        def _is_indirect_index(axis_expr: LIRExpr) -> bool:
            expanded = _expand_lets(axis_expr)
            return not is_affine_expr(
                expanded, affine_vars_in_loop, allow_piecewise=False
            )

        def _matches_user_index(axis_expr: LIRExpr) -> bool:
            if index_expr is None:
                return True
            if isinstance(index_expr, str):
                ev, eb = _expr_vars_and_bufs(axis_expr)
                if index_expr in ev or index_expr in eb:
                    return True
                ev2, eb2 = _expr_vars_and_bufs(_expand_lets(axis_expr))
                return index_expr in ev2 or index_expr in eb2
            return axis_expr == index_expr or _expand_lets(axis_expr) == index_expr

        # Find all loads of `array` inside `loop_node.body`.
        arr_loads = [ld for ld in eff.loads if ld.buffer == array]
        if not arr_loads:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): no loads from buffer "
                f"{array!r} found inside loop {loop_node.var!r}"
            )

        # Identify which axis carries the indirect gather index.
        gather_axis: int | None = None
        gather_raw_index: LIRExpr | None = None
        gather_expanded_index: LIRExpr | None = None
        for ld in arr_loads:
            for ax, ax_expr in enumerate(ld.indices):
                if _is_indirect_index(ax_expr) and _matches_user_index(ax_expr):
                    exp_idx = _expand_lets(ax_expr)
                    if gather_axis is None:
                        gather_axis = ax
                        gather_raw_index = ax_expr
                        gather_expanded_index = exp_idx
                    elif gather_axis != ax or gather_expanded_index != exp_idx:
                        raise LIRTransformError(
                            f"stage_gather({loop!r}, {array!r}): multiple distinct "
                            f"indirect gather indices on {array!r} in "
                            f"{loop_node.var!r}; "
                            "specify index_expr=... explicitly"
                        )
        if (
            gather_axis is None
            or gather_expanded_index is None
            or gather_raw_index is None
        ):
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): no indirect read of {array!r} "
                f"matching index_expr={index_expr!r} in loop {loop_node.var!r}"
            )

        # Check that no buffer/scalar referenced by the gather index is mutated.
        idx_vars, idx_bufs = _expr_vars_and_bufs(gather_expanded_index)
        mutated_idx_bufs = idx_bufs & eff.bufs_written
        if mutated_idx_bufs:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): refused because index buffer(s) "
                f"{sorted(mutated_idx_bufs)} are mutated inside loop {loop_node.var!r}"
            )
        mutated_idx_scalars = idx_vars & eff.outer_scalar_writes
        if mutated_idx_scalars:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): refused because index scalar(s) "
                f"{sorted(mutated_idx_scalars)} are mutated in loop {loop_node.var!r}"
            )
        # Ensure gather index does not depend on inner loop variables.
        enclosing_and_cur = set(vars_scope) | {loop_node.var}
        illegal_idx_vars = idx_vars - enclosing_and_cur
        if illegal_idx_vars:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): gather index depends on inner "
                f"loop/local variable(s) {sorted(illegal_idx_vars)} not invariant "
                f"within one iteration of {loop_node.var!r}"
            )

        used_names = _collect_all_names(self._kernel)
        buf_name = into if into is not None else _fresh_name(f"{array}_buf", used_names)
        if into is not None and into in used_names:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): scratch buffer name {into!r} "
                "already exists in kernel"
            )
        used_names.add(buf_name)

        # Determine scratch buffer first-axis extent and relative index expression.
        start_c = _eval_const_int(loop_node.start)
        stop_c = _eval_const_int(loop_node.stop)
        preface_stmts: list[LIRStmt] = []
        loop_var_expr = LIRVar(loop_node.var, I64)

        if start_c is not None and stop_c is not None and stop_c > start_c:
            first_dim: LIRExpr = LIRConst(stop_c - start_c, I64)
            rel_idx: LIRExpr = (
                loop_var_expr
                if start_c == 0
                else LIRBinary("-", loop_var_expr, LIRConst(start_c, I64), I64)
            )
        else:
            len_var_name = _fresh_name(f"__{buf_name}_len", used_names)
            raw_len = (
                loop_node.stop
                if start_c == 0
                else LIRBinary("-", loop_node.stop, loop_node.start, I64)
            )
            safe_len = LIRSelect(
                LIRBinary(">", loop_node.stop, loop_node.start, BOOL),
                raw_len,
                LIRConst(1, I64),
                I64,
            )
            preface_stmts.append(LIRLet(len_var_name, safe_len, I64))
            first_dim = LIRVar(len_var_name, I64)
            vars_scope[len_var_name] = I64
            rel_idx = (
                loop_var_expr
                if start_c == 0
                else LIRBinary("-", loop_var_expr, loop_node.start, I64)
            )

        # Build scratch shape: replace gather_axis with first_dim, keep other axes.
        other_axes = [
            (ax, arr_spec.shape[ax])
            for ax in range(len(arr_spec.shape))
            if ax != gather_axis
        ]
        scratch_shape = (first_dim, *(dim for _, dim in other_axes))
        scratch_alloc = LIRAlloc(
            name=buf_name,
            dtype=arr_spec.dtype,
            shape=scratch_shape,
            address_space=AddressSpace.PRIVATE,
        )
        preface_stmts.append(scratch_alloc)
        bufs_scope[buf_name] = _BufSpec(
            name=buf_name,
            dtype=arr_spec.dtype,
            shape=scratch_shape,
            address_space=AddressSpace.PRIVATE,
            readonly=False,
        )

        # Build the gather preface loop using a fresh induction variable so the
        # compute loop uniquely retains `loop_node.var` for downstream transforms
        # such as `chunk_ragged(loop_node.var, ...)`.
        gather_var = _fresh_name(f"__gather_{loop_node.var}", used_names)
        gather_subst = {loop_node.var: LIRVar(gather_var, I64)}
        gather_rel_idx = _subst_expr(rel_idx, gather_subst)
        gather_src_idx = _subst_expr(gather_expanded_index, gather_subst)

        inner_vars: list[str] = []
        for ax, _ in other_axes:
            inner_vars.append(_fresh_name(f"__g_{ax}", used_names))

        src_indices: list[LIRExpr] = []
        dst_indices: list[LIRExpr] = [gather_rel_idx]
        other_pos = 0
        for ax in range(len(arr_spec.shape)):
            if ax == gather_axis:
                src_indices.append(gather_src_idx)
            else:
                vexpr = LIRVar(inner_vars[other_pos], I64)
                src_indices.append(vexpr)
                dst_indices.append(vexpr)
                other_pos += 1

        gather_innermost: LIRStmt = LIRStore(
            buffer=buf_name,
            indices=tuple(dst_indices),
            value=LIRLoad(
                buffer=array,
                indices=tuple(src_indices),
                dtype=arr_spec.dtype,
                address_space=arr_spec.address_space,
            ),
            address_space=AddressSpace.PRIVATE,
        )
        gather_body: tuple[LIRStmt, ...] = (gather_innermost,)
        for vname, (_, dim_expr) in reversed(
            list(zip(inner_vars, other_axes, strict=True))
        ):
            gather_body = (
                LIRFor(var=vname, start=0, stop=dim_expr, step=1, body=gather_body),
            )
        gather_loop = LIRFor(
            var=gather_var,
            start=loop_node.start,
            stop=loop_node.stop,
            step=loop_node.step,
            body=gather_body,
        )
        preface_stmts.append(gather_loop)

        # Rewrite matching indirect loads of `array` inside loop body to `buf_name`.
        def _rewrite_expr(e: LIRExpr) -> LIRExpr:
            if (
                isinstance(e, LIRLoad)
                and e.buffer == array
                and len(e.indices) == len(arr_spec.shape)
            ):
                if _expand_lets(e.indices[gather_axis]) == gather_expanded_index:
                    new_indices = (
                        rel_idx,
                        *(
                            _rewrite_expr(e.indices[ax])
                            for ax in range(len(e.indices))
                            if ax != gather_axis
                        ),
                    )
                    return LIRLoad(
                        buffer=buf_name,
                        indices=new_indices,
                        dtype=e.dtype,
                        address_space=AddressSpace.PRIVATE,
                    )
            if isinstance(e, LIRUnary):
                return LIRUnary(e.op, _rewrite_expr(e.operand), e.dtype)
            if isinstance(e, LIRBinary):
                return LIRBinary(
                    e.op, _rewrite_expr(e.left), _rewrite_expr(e.right), e.dtype
                )
            if isinstance(e, LIRSelect):
                return LIRSelect(
                    _rewrite_expr(e.cond),
                    _rewrite_expr(e.then_val),
                    _rewrite_expr(e.else_val),
                    e.dtype,
                )
            if isinstance(e, LIRLoad):
                return LIRLoad(
                    e.buffer,
                    tuple(_rewrite_expr(i) for i in e.indices),
                    e.dtype,
                    e.address_space,
                )
            if isinstance(e, LIRCall):
                return LIRCall(e.func, tuple(_rewrite_expr(a) for a in e.args), e.dtype)
            if isinstance(e, LIRCast):
                return LIRCast(_rewrite_expr(e.expr), e.dtype)
            return e

        def _rewrite_stmts(block: Sequence[LIRStmt]) -> tuple[LIRStmt, ...]:
            out: list[LIRStmt] = []
            for s in block:
                if isinstance(s, LIRAlloc):
                    out.append(
                        replace(
                            s,
                            shape=tuple(_rewrite_expr(d) for d in s.shape),
                            init=None if s.init is None else _rewrite_expr(s.init),
                        )
                    )
                elif isinstance(s, LIRLet):
                    out.append(replace(s, value=_rewrite_expr(s.value)))
                elif isinstance(s, LIRStore):
                    out.append(
                        replace(
                            s,
                            indices=tuple(_rewrite_expr(i) for i in s.indices),
                            value=_rewrite_expr(s.value),
                        )
                    )
                elif isinstance(s, LIRAtomic):
                    out.append(
                        replace(
                            s,
                            indices=tuple(_rewrite_expr(i) for i in s.indices),
                            value=_rewrite_expr(s.value),
                        )
                    )
                elif isinstance(s, LIRFor):
                    out.append(
                        replace(
                            s,
                            start=_rewrite_expr(s.start),
                            stop=_rewrite_expr(s.stop),
                            step=_rewrite_expr(s.step),
                            body=_rewrite_stmts(s.body),
                        )
                    )
                elif isinstance(s, LIRWhile):
                    out.append(
                        replace(
                            s,
                            cond=_rewrite_expr(s.cond),
                            body=_rewrite_stmts(s.body),
                            max_iters=(
                                None
                                if s.max_iters is None
                                else _rewrite_expr(s.max_iters)
                            ),
                        )
                    )
                elif isinstance(s, LIRIf):
                    out.append(
                        replace(
                            s,
                            cond=_rewrite_expr(s.cond),
                            then_body=_rewrite_stmts(s.then_body),
                            else_body=_rewrite_stmts(s.else_body),
                        )
                    )
                elif isinstance(s, LIRAffineRegion):
                    out.append(replace(s, body=_rewrite_stmts(s.body)))
                else:
                    out.append(s)
            return tuple(out)

        rewritten_body = list(_rewrite_stmts(loop_node.body))
        # Prune top-level dead LIRLets whose bound var is no longer used.
        pruned_body: list[LIRStmt] = []
        for s_idx, s in enumerate(rewritten_body):
            if isinstance(s, LIRLet):
                tail_eff = _analyze_effects(rewritten_body[s_idx + 1 :])
                if s.name not in tail_eff.vars_read:
                    continue
            pruned_body.append(s)

        compute_loop = replace(loop_node, body=tuple(pruned_body))

        # Check if compute_loop is now a pure affine island -> wrap in LIRAffineRegion!
        post_int_vars = {k for k, v in vars_scope.items() if v.is_int}
        compute_eff = _analyze_effects((compute_loop,))
        gather_id = f"{region_stem}.gather"
        compute_id = (
            region_name
            if region_name is not None
            else f"{region_stem}.compute"
        )
        # Wrap gather_loop in a named non-affine region handle for lineage tracking.
        gather_stmt: LIRStmt = LIRAffineRegion(
            name=gather_id,
            body=(gather_loop,),
            anchor_kind="transform",
        )
        preface_stmts[-1] = gather_stmt

        regions_created: tuple[str, ...] = ()
        compute_stmt: LIRStmt = compute_loop
        compute_is_affine = (
            is_affine_region((compute_loop,), affine_vars=post_int_vars)
            and not compute_eff.outer_scalar_writes
            and not compute_eff.atomics
            and not compute_eff.has_barrier
        )
        if compute_is_affine:
            compute_stmt = _build_region_wrapper(
                compute_id,
                (compute_loop,),
                vars_scope,
                bufs_scope,
                tuple(p.name for p in self._kernel.params),
            )
            regions_created = (compute_id,)
        else:
            compute_stmt = LIRAffineRegion(
                name=compute_id,
                body=(compute_loop,),
                anchor_kind="transform",
            )

        # If loop_node was the sole statement inside an explicit region shell
        # (e.g. `with region("core"):`), unwrap the shell so `core` is cleanly
        # replaced by `(core.gather, core.compute)` in the lineage DAG!
        replace_path = path
        replace_slice = (idx, idx + 1)
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        if enc is not None:
            replace_path, enc_idx, _enc_reg = enc
            replace_slice = (enc_idx, enc_idx + 1)

        new_body = _replace_slice_at_path(
            self._kernel.body,
            replace_path,
            replace_slice,
            (*preface_stmts, compute_stmt),
        )
        new_kernel = replace(self._kernel, body=new_body)
        lineage_edge = RegionLineageEdge(
            transform="stage_gather",
            parents=(parent_id,),
            children=(gather_id, compute_id),
            child_statuses=(
                (gather_id, NON_AFFINE_STATUS),
                (compute_id, AFFINE_STATUS if compute_is_affine else NON_AFFINE_STATUS),
            ),
            details=f"staged gather of {array!r} into {buf_name!r}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="stage_gather",
                target=f"{loop}:{array}->{buf_name}",
                evidence="structural-checked",
                details=(
                    f"staged indirect gather of {array!r} into {buf_name!r} "
                    f"for loop {loop_node.var!r}"
                ),
                regions_created=regions_created,
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 2: fission (supports numeric split_at OR label-based at=...)
    # -----------------------------------------------------------------------

    def fission(
        self,
        loop: str | RegionHandle,
        split_at: int | None = None,
        *,
        at: str | None = None,
        names: tuple[str | None, str | None] | None = None,
    ) -> LIRSchedule:
        """Split a loop body at ``split_at`` (index) or ``at`` (``# @label:`` anchor).

        Checks lexical def-use crossing, scalar-alloc mutations, barriers, and
        backward/output array dependences across the split point, refusing
        loudly (:class:`LIRTransformError`) when unsafe. Records deterministic
        region lineage ``r -> (r.0, r.1)`` (or explicit ``names``) and classifies
        every piece as ``affine (ISL-ready)`` vs ``non-affine``.
        """
        if split_at is not None and at is not None:
            raise LIRTransformError(
                f"fission({loop!r}): specify either split_at or at=..., not both"
            )
        if split_at is None and at is None:
            raise LIRTransformError(
                f"fission({loop!r}): requires either split_at=<int> or at=<label>"
            )

        path, idx, loop_node, parent_reg_id = self._resolve_loop_or_region(
            loop, allow_while=False, transform_name="fission"
        )
        assert isinstance(loop_node, LIRFor)
        parent_id, region_stem = self._semantic_id_for_loop(
            path, idx, loop_node, parent_reg_id
        )

        body_len = len(loop_node.body)
        if at is not None:
            found_pos: int | None = None
            avail_labels: list[str] = []
            for s_idx, st in enumerate(loop_node.body):
                if isinstance(st, LIRAffineRegion):
                    avail_labels.append(st.name)
                    if st.name == at:
                        found_pos = s_idx
                        break
                    nested = _collect_nested_labels(st.body)
                    avail_labels.extend(nested)
                    if at in nested:
                        found_pos = s_idx
                        break
            if found_pos is None:
                raise LIRTransformError(
                    f"fission({loop!r}, at={at!r}): anchor/label {at!r} not found "
                    f"in loop {loop_node.var!r}; available anchors: {avail_labels}"
                )
            pos = found_pos
            if not (0 < pos < body_len):
                raise LIRTransformError(
                    f"fission({loop!r}, at={at!r}): anchor {at!r} is at index {pos} "
                    f"of {body_len} statements (cannot produce two non-empty halves)"
                )
        else:
            assert split_at is not None
            pos = split_at + body_len if split_at < 0 else split_at
            if not (0 < pos < body_len):
                raise LIRTransformError(
                    f"fission({loop!r}, {split_at}): split_at must satisfy "
                    f"0 < split_at < {body_len}"
                )

        part1 = loop_node.body[:pos]
        part2 = loop_node.body[pos:]

        eff1 = _analyze_effects(part1)
        eff2 = _analyze_effects(part2)

        if eff1.has_barrier or eff2.has_barrier:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): cannot split loop with LIRBarrier"
            )

        # 1. Check lexical variable/local-buffer crossing from part1 -> part2.
        escaping_vars = (eff1.vars_defined | eff1.local_scalar_allocs) & eff2.vars_read
        if escaping_vars:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): statements after split_at read "
                f"loop-local binding(s) {sorted(escaping_vars)} defined before split_at"
            )
        escaping_bufs = eff1.local_bufs & (eff2.bufs_read | eff2.bufs_written)
        if escaping_bufs:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): statements after split_at access "
                f"loop-local buffer(s) {sorted(escaping_bufs)} from before split_at"
            )

        # 2. Check enclosing scalar alloc writes.
        shared_scalars = (
            eff2.outer_scalar_writes & (eff1.vars_read | eff1.outer_scalar_writes)
        ) | (eff1.outer_scalar_writes & eff2.vars_read)
        if shared_scalars:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to loop-carried "
                f"dependence on scalar allocation(s) {sorted(shared_scalars)}"
            )

        # 3. Check loop bounds not mutated by either half.
        bound_vars: set[str] = set()
        bound_bufs: set[str] = set()
        for be in (loop_node.start, loop_node.stop, loop_node.step):
            bv, bb = _expr_vars_and_bufs(be)
            bound_vars.update(bv)
            bound_bufs.update(bb)
        mutated_bounds = bound_bufs & (eff1.bufs_written | eff2.bufs_written)
        if mutated_bounds:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): loop bounds read buffer(s) "
                f"{sorted(mutated_bounds)} mutated inside the loop"
            )

        # 4. Backward dependence check: W2 ∩ R1 (part2 writes array read by part1).
        backward_deps = eff2.bufs_written & eff1.bufs_read
        if backward_deps:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to backward "
                f"dependence on buffer(s) {sorted(backward_deps)} (written after "
                "split_at and read before split_at)"
            )

        # 5. Output dependence check: W1 ∩ W2 (both halves write the same buffer).
        waw_deps = eff1.bufs_written & eff2.bufs_written
        if waw_deps:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to output (WAW) "
                f"dependence on buffer(s) {sorted(waw_deps)} written on both "
                "sides of split_at"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        int_vars = {k for k, v in vars_scope.items() if v.is_int}
        param_order = tuple(p.name for p in self._kernel.params)

        name1 = names[0] if names is not None and len(names) >= 1 else None
        name2 = names[1] if names is not None and len(names) >= 2 else None

        loop1 = replace(loop_node, body=part1)
        loop2 = replace(loop_node, body=part2)

        out_stmts: list[LIRStmt] = []
        created: list[str] = []
        child_ids: list[str] = []
        child_statuses: list[tuple[str, str]] = []
        for idx_half, (half_loop, half_name) in enumerate(
            ((loop1, name1), (loop2, name2))
        ):
            heff = _analyze_effects((half_loop,))
            is_aff_half = (
                is_affine_region((half_loop,), affine_vars=int_vars)
                and not heff.outer_scalar_writes
                and not heff.atomics
                and not heff.has_barrier
            )
            default_id = f"{region_stem}.{idx_half}"
            if is_aff_half:
                rname = half_name if half_name is not None else default_id
                out_stmts.append(
                    _build_region_wrapper(
                        rname, (half_loop,), vars_scope, bufs_scope, param_order
                    )
                )
                created.append(rname)
                child_ids.append(rname)
                child_statuses.append((rname, AFFINE_STATUS))
            else:
                rname = half_name if half_name is not None else default_id
                if names is None or half_name is not None:
                    out_stmts.append(
                        LIRAffineRegion(
                            name=rname,
                            body=(half_loop,),
                            anchor_kind="transform",
                        )
                    )
                else:
                    out_stmts.append(half_loop)
                child_ids.append(rname)
                child_statuses.append((rname, NON_AFFINE_STATUS))

        replace_path = path
        replace_slice = (idx, idx + 1)
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        if enc is not None:
            replace_path, enc_idx, _enc_reg = enc
            replace_slice = (enc_idx, enc_idx + 1)

        new_body = _replace_slice_at_path(
            self._kernel.body, replace_path, replace_slice, out_stmts
        )
        new_kernel = replace(self._kernel, body=new_body)
        split_label = f"at={at!r}" if at is not None else f"index {pos}"
        lineage_edge = RegionLineageEdge(
            transform="fission",
            parents=(parent_id,),
            children=tuple(child_ids),
            child_statuses=tuple(child_statuses),
            details=f"split {parent_id!r} at {split_label}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="fission",
                target=f"{loop}@{at if at is not None else pos}",
                evidence="structural-checked",
                details=f"split loop {loop_node.var!r} at {split_label}",
                regions_created=tuple(created),
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 2b: fuse (adjacent sibling loops / regions -> a+b)
    # -----------------------------------------------------------------------

    def fuse(
        self,
        first: str | RegionHandle,
        second: str | RegionHandle,
        *,
        name: str | None = None,
    ) -> LIRSchedule:
        """Fuse two adjacent sibling loops/regions with identical bounds.

        Checks backward/WAW array dependences across the fused body and records
        the lineage merge edge ``(a, b) -> a+b`` (or explicit ``name``).
        """
        p1, i1, loop1, reg1 = self._resolve_loop_or_region(
            first, allow_while=False, transform_name="fuse"
        )
        p2, i2, loop2, reg2 = self._resolve_loop_or_region(
            second, allow_while=False, transform_name="fuse"
        )
        assert isinstance(loop1, LIRFor) and isinstance(loop2, LIRFor)

        # Normalize to enclosing region wrappers if each loop is wrapped alone.
        enc1 = _enclosing_region_at_path(self._kernel, p1, i1)
        enc2 = _enclosing_region_at_path(self._kernel, p2, i2)
        rp1, ri1 = (enc1[0], enc1[1]) if enc1 is not None else (p1, i1)
        rp2, ri2 = (enc2[0], enc2[1]) if enc2 is not None else (p2, i2)

        if rp1 != rp2 or ri2 != ri1 + 1:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): loops must be adjacent sibling "
                "statements in the same block"
            )
        if (
            loop1.start != loop2.start
            or loop1.stop != loop2.stop
            or loop1.step != loop2.step
        ):
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): loop bounds do not match "
                f"({loop1.start}..{loop1.stop}:{loop1.step} vs "
                f"{loop2.start}..{loop2.stop}:{loop2.step})"
            )

        body2 = (
            _subst_stmts(loop2.body, {loop2.var: LIRVar(loop1.var, I64)})
            if loop2.var != loop1.var
            else loop2.body
        )
        eff1 = _analyze_effects(loop1.body)
        eff2 = _analyze_effects(body2)
        if eff1.has_barrier or eff2.has_barrier:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): cannot fuse loops containing LIRBarrier"
            )
        # Disallow cross-iteration RAW dependence if second reads a buffer
        # written by first at an index that is not strictly pointwise in loop1.var.
        shared_rw = eff1.bufs_written & eff2.bufs_read
        for bname in shared_rw:
            writes_b = [s for s in eff1.stores if s.buffer == bname]
            reads_b = [ld for ld in eff2.loads if ld.buffer == bname]
            w_idx = {s.indices for s in writes_b}
            r_idx = {ld.indices for ld in reads_b}
            if w_idx != r_idx:
                raise LIRTransformError(
                    f"fuse({first!r}, {second!r}): refused due to non-pointwise "
                    f"dependence on buffer {bname!r}"
                )

        id1, stem1 = self._semantic_id_for_loop(p1, i1, loop1, reg1)
        id2, stem2 = self._semantic_id_for_loop(p2, i2, loop2, reg2)
        fused_id = name if name is not None else f"{stem1}+{stem2}"

        fused_loop = replace(
            loop1,
            body=(*loop1.body, *body2),
            parallel=loop1.parallel and loop2.parallel,
        )
        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, rp1, ri1)
        int_vars = {k for k, v in vars_scope.items() if v.is_int}
        feff = _analyze_effects((fused_loop,))
        fused_is_affine = (
            is_affine_region((fused_loop,), affine_vars=int_vars)
            and not feff.outer_scalar_writes
            and not feff.atomics
            and not feff.has_barrier
        )
        param_order = tuple(p.name for p in self._kernel.params)
        if fused_is_affine:
            fused_stmt: LIRStmt = _build_region_wrapper(
                fused_id, (fused_loop,), vars_scope, bufs_scope, param_order
            )
        else:
            fused_stmt = LIRAffineRegion(
                name=fused_id,
                body=(fused_loop,),
                anchor_kind="transform",
            )

        new_body = _replace_slice_at_path(
            self._kernel.body, rp1, (ri1, ri2 + 1), (fused_stmt,)
        )
        new_kernel = replace(self._kernel, body=new_body)
        lineage_edge = RegionLineageEdge(
            transform="fuse",
            parents=(id1, id2),
            children=(fused_id,),
            child_statuses=(
                (fused_id, AFFINE_STATUS if fused_is_affine else NON_AFFINE_STATUS),
            ),
            details=f"fused ({id1!r}, {id2!r}) into {fused_id!r}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="fuse",
                target=f"{id1}+{id2}",
                evidence="structural-checked",
                details=f"fused adjacent loops into {fused_id!r}",
                regions_created=(fused_id,) if fused_is_affine else (),
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 3: chunk_ragged
    # -----------------------------------------------------------------------

    def chunk_ragged(
        self,
        loop: str,
        chunk_size: int,
        *,
        region_name: str | None = None,
        outer_var: str | None = None,
        inner_var: str | None = None,
    ) -> LIRSchedule:
        """Strip-mine a ragged loop into a fixed-size ``chunk_size`` tile + epilogue.

        Transforms ``for p = start; p < end; p += 1 { body(p) }`` into a
        full-chunk loop ``for p0 = start; p0 < full_end; p0 += chunk_size``
        containing a fixed-shape inner loop ``for dp = 0; dp < chunk_size; dp += 1``
        (wrapped in a named :class:`LIRAffineRegion` whenever strictly affine)
        followed by a clean ragged epilogue ``for p = full_end; p < end; p += 1``.
        """
        if (
            not isinstance(chunk_size, int)
            or isinstance(chunk_size, bool)
            or chunk_size < 2
        ):
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size!r}): chunk_size must be an "
                "integer >= 2"
            )

        path, idx, loop_node, parent_reg_id = self._resolve_loop_or_region(
            loop, allow_while=False, transform_name="chunk_ragged"
        )
        assert isinstance(loop_node, LIRFor)
        parent_id, region_stem = self._semantic_id_for_loop(
            path, idx, loop_node, parent_reg_id
        )

        step_val = _eval_const_int(loop_node.step)
        if step_val != 1:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): requires unit step 1, "
                f"got {loop_node.step!r}"
            )

        eff = _analyze_effects(loop_node.body)
        bound_vars: set[str] = set()
        bound_bufs: set[str] = set()
        for be in (loop_node.start, loop_node.stop):
            bv, bb = _expr_vars_and_bufs(be)
            bound_vars.update(bv)
            bound_bufs.update(bb)
        if bound_bufs & eff.bufs_written:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): loop bounds read buffer(s) "
                f"{sorted(bound_bufs & eff.bufs_written)} mutated in loop body"
            )
        if bound_vars & eff.outer_scalar_writes:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): loop bounds read scalar(s) "
                f"{sorted(bound_vars & eff.outer_scalar_writes)} mutated in loop body"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        used_names = _collect_all_names(self._kernel)

        p_name = loop_node.var
        p0_name = (
            outer_var
            if outer_var is not None
            else _fresh_name(f"{p_name}_chunk", used_names)
        )
        dp_name = (
            inner_var
            if inner_var is not None
            else _fresh_name(f"d{p_name}", used_names)
        )
        if p0_name == dp_name or p0_name == p_name or dp_name == p_name:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): outer_var={p0_name!r}, "
                f"inner_var={dp_name!r}, and loop var {p_name!r} must be distinct"
            )
        used_names.update({p0_name, dp_name})

        start_let_name = _fresh_name(f"__{p_name}_start", used_names)
        stop_let_name = _fresh_name(f"__{p_name}_stop", used_names)
        len_let_name = _fresh_name(f"__{p_name}_len", used_names)
        full_end_name = _fresh_name(f"__{p_name}_full_end", used_names)

        start_v = LIRVar(start_let_name, I64)
        stop_v = LIRVar(stop_let_name, I64)
        len_v = LIRVar(len_let_name, I64)
        full_end_v = LIRVar(full_end_name, I64)
        cs_c = LIRConst(chunk_size, I64)

        preface: list[LIRStmt] = [
            LIRLet(start_let_name, loop_node.start, I64),
            LIRLet(stop_let_name, loop_node.stop, I64),
            LIRLet(
                len_let_name,
                LIRSelect(
                    LIRBinary(">", stop_v, start_v, BOOL),
                    LIRBinary("-", stop_v, start_v, I64),
                    LIRConst(0, I64),
                    I64,
                ),
                I64,
            ),
            LIRLet(
                full_end_name,
                LIRBinary(
                    "+",
                    start_v,
                    LIRBinary("*", LIRBinary("//", len_v, cs_c, I64), cs_c, I64),
                    I64,
                ),
                I64,
            ),
        ]

        # Substitute p -> p0 + dp inside the fixed-size inner tile.
        p_shifted = LIRBinary("+", LIRVar(p0_name, I64), LIRVar(dp_name, I64), I64)
        inner_body = _subst_stmts(loop_node.body, {p_name: p_shifted})
        inner_loop = LIRFor(
            var=dp_name,
            start=0,
            stop=chunk_size,
            step=1,
            body=inner_body,
        )

        # Wrap inner_loop in LIRAffineRegion if it is strictly quasi-affine!
        inner_vars_scope = dict(vars_scope)
        for nm in (start_let_name, stop_let_name, len_let_name, full_end_name, p0_name):
            inner_vars_scope[nm] = I64
        inner_int_vars = {k for k, v in inner_vars_scope.items() if v.is_int}
        inner_eff = _analyze_effects((inner_loop,))

        regions_created: tuple[str, ...] = ()
        main_id = (
            region_name if region_name is not None else f"{region_stem}.main_tile"
        )
        tail_id = f"{region_stem}.tail"
        tile_is_affine = (
            is_affine_region((inner_loop,), affine_vars=inner_int_vars)
            and not inner_eff.outer_scalar_writes
            and not inner_eff.atomics
            and not inner_eff.has_barrier
        )
        tile_stmt: LIRStmt = inner_loop
        if tile_is_affine:
            tile_stmt = _build_region_wrapper(
                main_id,
                (inner_loop,),
                inner_vars_scope,
                bufs_scope,
                tuple(p.name for p in self._kernel.params),
            )
            regions_created = (main_id,)
        elif region_name is None:
            tile_stmt = LIRAffineRegion(
                name=main_id,
                body=(inner_loop,),
                anchor_kind="transform",
            )

        chunk_loop = LIRFor(
            var=p0_name,
            start=start_v,
            stop=full_end_v,
            step=cs_c,
            body=(tile_stmt,),
            parallel=loop_node.parallel,
        )
        epilogue_loop = LIRFor(
            var=p_name,
            start=full_end_v,
            stop=stop_v,
            step=1,
            body=loop_node.body,
        )
        tail_eff = _analyze_effects((epilogue_loop,))
        tail_is_affine = (
            is_affine_region((epilogue_loop,), affine_vars=inner_int_vars)
            and not tail_eff.outer_scalar_writes
            and not tail_eff.atomics
            and not tail_eff.has_barrier
        )
        epilogue_stmt: LIRStmt = epilogue_loop
        if region_name is None:
            if tail_is_affine:
                epilogue_stmt = _build_region_wrapper(
                    tail_id,
                    (epilogue_loop,),
                    inner_vars_scope,
                    bufs_scope,
                    tuple(p.name for p in self._kernel.params),
                )
                regions_created = (*regions_created, tail_id)
            else:
                epilogue_stmt = LIRAffineRegion(
                    name=tail_id,
                    body=(epilogue_loop,),
                    anchor_kind="transform",
                )

        # If loop_node was the sole statement inside an explicit LIRAffineRegion,
        # unwrap that enclosing region so the chunked loop preface (which uses
        # LIRSelect for empty-row safety) does not leave a stale region shell.
        replace_path = path
        replace_slice = (idx, idx + 1)
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        if enc is not None:
            replace_path, enc_idx, _enc_reg = enc
            replace_slice = (enc_idx, enc_idx + 1)

        new_body = _replace_slice_at_path(
            self._kernel.body,
            replace_path,
            replace_slice,
            (*preface, chunk_loop, epilogue_stmt),
        )
        new_kernel = replace(self._kernel, body=new_body)
        lineage_edge = RegionLineageEdge(
            transform="chunk_ragged",
            parents=(parent_id,),
            children=(main_id, tail_id),
            child_statuses=(
                (main_id, AFFINE_STATUS if tile_is_affine else NON_AFFINE_STATUS),
                (tail_id, AFFINE_STATUS if tail_is_affine else NON_AFFINE_STATUS),
            ),
            details=f"chunked {parent_id!r} with chunk_size={chunk_size}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="chunk_ragged",
                target=f"{loop}//{chunk_size}",
                evidence="structural-checked",
                details=(
                    f"chunked ragged loop {p_name!r} with chunk_size={chunk_size} "
                    f"(outer={p0_name!r}, inner={dp_name!r})"
                ),
                regions_created=regions_created,
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 4: hoist_invariant
    # -----------------------------------------------------------------------

    def hoist_invariant(
        self,
        loop: str,
        target: str | Sequence[str] | None = None,
    ) -> LIRSchedule:
        """Hoist pure loop-invariant ``LIRLet`` bindings out of ``LIRFor``/``LIRWhile``.

        Checks that hoisted expressions do not depend on the loop induction
        variable, non-hoisted loop-local definitions, or any buffer/scalar
        mutated anywhere inside the loop body. When a hoisted binding performs a
        memory load or division, automatically wraps the hoisted preface + loop
        in a zero-trip execution guard so 0-iteration loops never speculate.
        """
        path, idx, loop_node = _resolve_single_loop(
            self._kernel, loop, allow_while=True, transform_name="hoist_invariant"
        )
        eff = _analyze_effects(loop_node.body)
        mutated_bufs = eff.bufs_written
        mutated_scalars = eff.outer_scalar_writes | eff.local_scalar_allocs
        loop_iv = {loop_node.var} if isinstance(loop_node, LIRFor) else set()

        wanted: set[str] | None
        if target is None:
            wanted = None
        elif isinstance(target, str):
            wanted = {target}
        else:
            wanted = set(target)
            if not wanted:
                raise LIRTransformError(
                    f"hoist_invariant({loop!r}): target sequence must be non-empty"
                )

        hoisted: list[LIRLet] = []
        hoisted_names: set[str] = set()
        remaining: list[LIRStmt] = []
        non_hoisted_defs: set[str] = set()
        found_wanted: set[str] = set()

        for s in loop_node.body:
            if isinstance(s, LIRLet) and (wanted is None or s.name in wanted):
                if wanted is not None:
                    found_wanted.add(s.name)
                ev, eb = _expr_vars_and_bufs(s.value)
                reasons: list[str] = []
                if ev & loop_iv:
                    reasons.append(
                        f"depends on loop induction var {sorted(ev & loop_iv)}"
                    )
                if ev & non_hoisted_defs:
                    reasons.append(
                        f"depends on loop-local var(s) {sorted(ev & non_hoisted_defs)}"
                    )
                if ev & mutated_scalars:
                    reasons.append(
                        f"reads scalar(s) mutated in loop: "
                        f"{sorted(ev & mutated_scalars)}"
                    )
                if eb & mutated_bufs:
                    reasons.append(
                        f"reads buffer(s) mutated in loop: {sorted(eb & mutated_bufs)}"
                    )
                if eb & eff.local_bufs:
                    reasons.append(
                        f"reads loop-local buffer(s): {sorted(eb & eff.local_bufs)}"
                    )
                if reasons:
                    if wanted is not None:
                        raise LIRTransformError(
                            f"hoist_invariant({loop!r}, {s.name!r}): refused because "
                            + "; ".join(reasons)
                        )
                    non_hoisted_defs.add(s.name)
                    remaining.append(s)
                    continue

                hoisted.append(s)
                hoisted_names.add(s.name)
                continue

            # Track any local definitions that stay inside the loop.
            if isinstance(s, LIRLet):
                non_hoisted_defs.add(s.name)
            elif isinstance(s, LIRAlloc):
                non_hoisted_defs.add(s.name)
            elif isinstance(s, LIRAtomic) and s.result_var:
                non_hoisted_defs.add(s.result_var)
            elif isinstance(s, LIRKernelCall) and s.result:
                non_hoisted_defs.add(s.result)
            remaining.append(s)

        if wanted is not None:
            missing = wanted - found_wanted
            if missing:
                raise LIRTransformError(
                    f"hoist_invariant({loop!r}): top-level LIRLet binding(s) "
                    f"{sorted(missing)} not found inside loop {loop!r}"
                )
        if not hoisted:
            raise LIRTransformError(
                f"hoist_invariant({loop!r}): no legal loop-invariant LIRLet "
                f"bindings found inside loop {loop!r}"
            )

        new_loop: LIRStmt = replace(loop_node, body=tuple(remaining))

        # Speculation safety guard: if any hoisted expression loads memory or divides,
        # guard hoisted_lets + loop so 0-trip execution never runs hoisted loads/divs.
        needs_guard = any(_expr_contains_load_or_div(lt.value) for lt in hoisted)
        replacement: tuple[LIRStmt, ...]
        if needs_guard:
            if isinstance(loop_node, LIRFor):
                lo_c = _eval_const_int(loop_node.start)
                hi_c = _eval_const_int(loop_node.stop)
                if lo_c is not None and hi_c is not None and lo_c < hi_c:
                    replacement = (*hoisted, new_loop)
                else:
                    guard = LIRBinary("<", loop_node.start, loop_node.stop, BOOL)
                    replacement = (
                        LIRIf(
                            cond=guard,
                            then_body=(*hoisted, new_loop),
                            uniform=True,
                        ),
                    )
            else:
                assert isinstance(loop_node, LIRWhile)
                guard = loop_node.cond
                if loop_node.max_iters is not None:
                    guard = LIRBinary(
                        "&&",
                        LIRBinary(">", loop_node.max_iters, LIRConst(0, I64), BOOL),
                        guard,
                        BOOL,
                    )
                replacement = (
                    LIRIf(
                        cond=guard,
                        then_body=(*hoisted, new_loop),
                        uniform=loop_node.uniform,
                    ),
                )
        else:
            replacement = (*hoisted, new_loop)

        new_body = _replace_slice_at_path(
            self._kernel.body, path, (idx, idx + 1), replacement
        )
        new_kernel = replace(self._kernel, body=new_body)
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="hoist_invariant",
                target=f"{loop}:{','.join(sorted(hoisted_names))}",
                evidence="structural-checked",
                details=(
                    f"hoisted invariant binding(s) {sorted(hoisted_names)} out of "
                    f"{loop!r}" + (" (with zero-trip guard)" if needs_guard else "")
                ),
            ),
        )

    # -----------------------------------------------------------------------
    # Transform 5: parallelize_disjoint
    # -----------------------------------------------------------------------

    def parallelize_disjoint(
        self,
        loop: str,
        *,
        contract: DisjointWriteContract | None = None,
        waive_reason: str | None = None,
    ) -> LIRSchedule:
        """Mark an outer non-affine ``LIRFor`` ``parallel=True`` if write-disjoint.

        Accepts three explicit justification paths:
        1. **Automatic structural disjointness proof** (``"structural-checked"``):
           every write targets an enclosing buffer along an axis indexed by an
           injective affine function ``a * loop_var + c`` (``a != 0``, ``c``
           loop-invariant) with no cross-iteration read-write conflict and no
           shared enclosing scalar writes.
        2. **Explicit :class:`DisjointWriteContract`** (``"Lanky-contract"`` /
           ``"ISL-decided"`` / ``"Lean-proved"``).
        3. **Explicit ``waive_reason``** (``"waived"``).

        Refuses loudly (:class:`LIRTransformError`) on indirect scatters, shared
        scalar races, or cross-iteration dependences when uncontracted/unwaived.
        """
        path, idx, loop_node = _resolve_single_loop(
            self._kernel, loop, allow_while=False, transform_name="parallelize_disjoint"
        )
        assert isinstance(loop_node, LIRFor)

        if contract is not None and waive_reason is not None:
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): pass either contract=... or "
                "waive_reason=..., not both"
            )
        if waive_reason is not None and (
            not isinstance(waive_reason, str) or not waive_reason.strip()
        ):
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): waive_reason must be non-empty"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        invariant_vars = set(vars_scope)
        eff = _analyze_effects(loop_node.body)

        # Shared enclosing scalar alloc writes are guaranteed data races unless waived.
        if eff.outer_scalar_writes and waive_reason is None:
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): refused because loop mutates "
                f"enclosing scalar allocation(s) {sorted(eff.outer_scalar_writes)} "
                "across iterations (data race)"
            )

        # Evaluate automatic structural disjointness across every written buffer.
        iv = loop_node.var
        unproved_buffers: dict[str, str] = {}

        # Conservative check for opaque LIRKernelCall buffer arguments.
        for call in eff.calls:
            for arg in call.args:
                if (
                    isinstance(arg, str)
                    and arg in bufs_scope
                    and not bufs_scope[arg].readonly
                ):
                    unproved_buffers[arg] = (
                        f"mutable buffer {arg!r} passed to call {call.callee!r}"
                    )

        # Check every store to an enclosing buffer.
        proved_axis_by_buf: dict[str, tuple[int, int, LIRExpr]] = {}
        for st in eff.stores:
            if not st.indices or st.buffer in eff.local_bufs:
                continue
            found_inj: tuple[int, int, LIRExpr] | None = None
            for ax, ix in enumerate(st.indices):
                lf = _expr_linear_form(ix, iv, invariant_vars)
                if lf is not None and lf[0] != 0:
                    found_inj = (ax, lf[0], _normalize_zero_offset(lf[1]))
                    break
            if found_inj is None:
                unproved_buffers[st.buffer] = (
                    f"write to {st.buffer!r} uses non-injective/indirect index "
                    f"{st.indices!r} with respect to {iv!r}"
                )
            else:
                prev = proved_axis_by_buf.get(st.buffer)
                if prev is not None and prev != found_inj:
                    unproved_buffers[st.buffer] = (
                        f"multiple writes to {st.buffer!r} do not agree on the "
                        f"same injective axis/offset in {iv!r}"
                    )
                else:
                    proved_axis_by_buf[st.buffer] = found_inj

        # Check reads of any written buffer for cross-iteration RAW/WAR conflicts.
        for ld in eff.loads:
            if ld.buffer in proved_axis_by_buf and ld.buffer not in unproved_buffers:
                ax, coeff, offset = proved_axis_by_buf[ld.buffer]
                if ax >= len(ld.indices):
                    unproved_buffers[ld.buffer] = (
                        f"read of written buffer {ld.buffer!r} has mismatched rank"
                    )
                    continue
                lf = _expr_linear_form(ld.indices[ax], iv, invariant_vars)
                if (
                    lf is None
                    or lf[0] != coeff
                    or _normalize_zero_offset(lf[1]) != offset
                ):
                    unproved_buffers[ld.buffer] = (
                        f"cross-iteration read-write conflict on {ld.buffer!r}: "
                        f"reads {ld.indices!r} while writing along {iv!r}"
                    )

        # Decide evidence & authorization.
        evidence: str
        used_contract: DisjointWriteContract | None = None
        used_waiver: str | None = None
        details: str

        if not unproved_buffers and contract is None and waive_reason is None:
            evidence = "structural-checked"
            details = (
                f"structurally proved write-disjoint across {iv!r} for buffer(s) "
                f"{sorted(proved_axis_by_buf)}"
            )
        elif contract is not None:
            if not isinstance(contract, DisjointWriteContract):
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): contract must be a "
                    f"DisjointWriteContract, got {type(contract).__name__}"
                )
            if contract.loop_var != iv:
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): DisjointWriteContract is for "
                    f"loop_var={contract.loop_var!r}, not {iv!r}"
                )
            if contract.buffers:
                uncovered = set(unproved_buffers) - set(contract.buffers)
                if uncovered:
                    raise LIRTransformError(
                        f"parallelize_disjoint({loop!r}): contract covers "
                        f"{list(contract.buffers)} but leaves unproved write(s) on "
                        f"{sorted(uncovered)}"
                    )
            evidence = contract.evidence
            used_contract = contract
            details = f"parallelized {iv!r} under contract: {contract.statement}"
        elif waive_reason is not None:
            evidence = "waived"
            used_waiver = waive_reason
            details = f"parallelized {iv!r} via explicit waiver: {waive_reason}"
        else:
            reasons_txt = "; ".join(
                f"{b}: {r}" for b, r in sorted(unproved_buffers.items())
            )
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): refused because writes are not "
                f"structurally write-disjoint ({reasons_txt}). Supply a "
                "DisjointWriteContract (e.g. backed by a lanky fact/claim) or "
                "explicit waive_reason=... to authorize parallelization."
            )

        par_loop = replace(loop_node, parallel=True)
        new_body = _replace_slice_at_path(
            self._kernel.body, path, (idx, idx + 1), (par_loop,)
        )
        new_kernel = replace(self._kernel, body=new_body)
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="parallelize_disjoint",
                target=loop,
                evidence=evidence,
                contract=used_contract,
                waiver=used_waiver,
                details=details,
            ),
        )

    # -----------------------------------------------------------------------
    # Multi-Layer Transforms (v0.19.0 — delegated to loopty.ir.lir_multilayer)
    # -----------------------------------------------------------------------

    def schedule_dynamic(
        self,
        loop: str | RegionHandle,
        *,
        policy: str = "guided",
        chunk: int | None = None,
        contract: DisjointWriteContract | None = None,
        waive_reason: str | None = None,
    ) -> LIRSchedule:
        """Mark an imbalanced/non-polyhedral loop with dynamic OpenMP scheduling."""
        from loopty.ir.lir_multilayer import apply_schedule_dynamic

        return apply_schedule_dynamic(
            self,
            loop,
            policy=policy,
            chunk=chunk,
            contract=contract,
            waive_reason=waive_reason,
        )

    def double_buffer(
        self,
        loop: str | RegionHandle,
        buf: str,
        *,
        stages: int = 2,
    ) -> LIRSchedule:
        """Transform a staged temporary buffer into a ``stages``-deep ring buffer."""
        from loopty.ir.lir_multilayer import apply_double_buffer

        return apply_double_buffer(self, loop, buf, stages=stages)

    def overlap_comm(
        self,
        halo_stage: str | RegionHandle,
        interior_region: str | RegionHandle,
        boundary_region: str | RegionHandle,
    ) -> LIRSchedule:
        """Structure async halo exchange overlapped with local interior compute."""
        from loopty.ir.lir_multilayer import apply_overlap_comm

        return apply_overlap_comm(self, halo_stage, interior_region, boundary_region)

    def split_roles(
        self,
        loop_or_block: str | RegionHandle,
        *,
        producer: str | RegionHandle,
        consumer: str | RegionHandle,
        barrier_stages: int = 2,
    ) -> LIRSchedule:
        """Split a loop or block into producer/consumer roles with explicit barriers."""
        from loopty.ir.lir_multilayer import apply_split_roles

        return apply_split_roles(
            self,
            loop_or_block,
            producer=producer,
            consumer=consumer,
            barrier_stages=barrier_stages,
        )

    # -----------------------------------------------------------------------
    # Pure-LIR Optimization Pass
    # -----------------------------------------------------------------------

    def optimize_lir(self) -> LIRSchedule:
        """Apply zero-``loopy`` LIR optimization passes (tiles & accumulators)."""
        opt_kernel = optimize_lir(self._kernel)
        opt_callees = tuple(optimize_lir(c) for c in self._callees)
        return self._next(
            opt_kernel,
            LIRTransformRecord(
                transform="optimize_lir",
                target=self._kernel.name,
                evidence="structural-checked",
                details="applied zero-loopy LIR tile and accumulator passes",
            ),
            callees=opt_callees,
        )

    # -----------------------------------------------------------------------
    # Bidirectional Bridge: on_region & specialize_region_with_loopy
    # -----------------------------------------------------------------------

    def _find_region_info(
        self, name: str | RegionHandle
    ) -> LIRAffineRegionInfo:
        query = (
            (name.hierarchical_path or name.id)
            if isinstance(name, RegionHandle)
            else name
        )
        if self._lineage.is_stale(query):
            raise self._lineage.make_stale_error(query)
        regions = self.regions(require_loop=False)
        exact = [
            reg
            for reg in regions
            if reg.name == query
            or (reg.hierarchical_path and reg.hierarchical_path == query)
        ]
        if len(exact) == 1:
            return exact[0]
        matches = [
            reg
            for reg in regions
            if reg.to_handle().matches_name(query)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            from loopty.ir.region_lineage import AmbiguousRegionError

            raise AmbiguousRegionError(
                f"Affine region query {query!r} matched {len(matches)} regions:\n  "
                + "\n  ".join(r.to_handle().summary_line() for r in matches),
                matches=[r.to_handle() for r in matches],
                selector={"name": query},
            )
        # Check if it refers to a non-affine region to give a crisp diagnostic.
        all_regs = self._all_region_infos()
        for reg in all_regs:
            if not reg.is_affine and reg.to_handle().matches_name(query):
                raise LIRTransformError(
                    f"Region {query!r} is currently {NON_AFFINE_STATUS} and cannot "
                    "be lifted directly to Schedule; shape it first with "
                    "stage_gather(), fission(), or chunk_ragged()."
                )
        avail = [r.hierarchical_path or r.name for r in regions]
        raise LIRTransformError(
            f"Affine region {query!r} not found in kernel {self._kernel.name!r}; "
            f"available regions: {avail}"
        )

    def on_region(
        self,
        name: str,
        fn: Callable[[Any], Any],
        *,
        optimize: bool = True,
        outline: bool = False,
        certify: bool = False,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        target: str = "c",
    ) -> LIRSchedule:
        """Lift region ``name`` to ``Schedule``, apply ``fn``, and splice back.

        1. Locates the named :class:`LIRAffineRegion` (or auto-discovered affine
           island, including newly created islands from ``stage_gather``,
           ``fission``, or ``chunk_ragged``).
        2. Lifts it to a real :class:`~loopty.schedule.Schedule`.
        3. Applies ``fn(sched)`` (supporting ``.tile``, ``.split``,
           ``.interchange``, ``.vectorize``, ``.unroll``, ``.cache_private``,
           S2 ISL checks, and optional ``.certify()``).
        4. Lowers back to ``LIR`` via ``lower_schedule_to_lir`` (enforcing S2
           and optional L2 Lean certification) and optionally runs
           :func:`~loopty.ir.lir.optimize_lir`.
        5. Verifies effect-boundary preservation and splices the optimized
           region inline (or as an outlined ``LIRKernelCall`` if ``outline=True``).
        """
        info = self._find_region_info(name)
        vars_scope, bufs_scope = _collect_scope_at_path(
            self._kernel, info.path, info.stmt_slice[0]
        )

        reg_node = (
            info.region_node
            if info.region_node is not None
            else _build_region_wrapper(
                info.name,
                info.stmts,
                vars_scope,
                bufs_scope,
                tuple(p.name for p in self._kernel.params),
            )
        )

        sub_kernel, promoted_spaces = _synthesize_standalone_kernel_from_region(
            reg_node,
            vars_scope=vars_scope,
            bufs_scope=bufs_scope,
            name=info.name,
        )
        lifted_sched = lift_region_to_schedule(sub_kernel, target=target)

        # Invoke user callback `fn(sched)`.
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        transformed_sched = (
            fn(lifted_sched) if len(pos_params) <= 1 else fn(lifted_sched, lifted_sched)
        )
        if transformed_sched is None:
            raise LIRTransformError(
                f"on_region({name!r}): transform callback returned None; "
                "return the transformed Schedule"
            )

        # Lower back to LIR via loopty.backends.lir_lower.lower_schedule_to_lir.
        lir_lower_mod = importlib.import_module("loopty.backends.lir_lower")
        lowered_sub: LIRKernel = lir_lower_mod.lower_schedule_to_lir(
            transformed_sched,
            check_soundness=True,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
        )
        if optimize:
            lowered_sub = optimize_lir(lowered_sub)

        # Verify effect-boundary preservation against original region outputs.
        lowered_eff = _analyze_effects(lowered_sub.body)
        sub_buf_params = {p.name for p in sub_kernel.params if p.is_buffer}
        written_external = lowered_eff.bufs_written & sub_buf_params
        unexpected_writes = written_external - set(info.outputs)
        if unexpected_writes:
            raise LIRTransformError(
                f"on_region({name!r}): transformed region writes buffer(s) "
                f"{sorted(unexpected_writes)} outside original region outputs "
                f"{list(info.outputs)}"
            )

        # Classify evidence honestly.
        evidence: str
        if certify:
            evidence = "Lean-proved"
        elif getattr(transformed_sched, "_steps", ()) or getattr(
            transformed_sched, "_records", ()
        ):
            evidence = "ISL-decided"
        else:
            evidence = "structural-checked"

        new_callees = self._callees
        replacement_stmt: LIRStmt
        if outline:
            call_args: list[LIRExpr | str] = []
            for p in lowered_sub.params:
                if p.is_buffer:
                    call_args.append(p.name)
                else:
                    call_args.append(LIRVar(p.name, p.dtype))
            replacement_stmt = LIRKernelCall(
                callee=lowered_sub.name,
                args=tuple(call_args),
                is_outlined_region=True,
            )
            # Replace existing callee of the same name if re-specializing.
            filtered = tuple(c for c in self._callees if c.name != lowered_sub.name)
            new_callees = (*filtered, lowered_sub)
        else:
            # Restore original enclosing address spaces for PRIVATE/SHARED buffers.
            restored_spaces = {
                bname: bufs_scope[bname].address_space
                for bname in promoted_spaces
                if bname in bufs_scope
            }
            spliced_body = (
                _rewrite_addr_spaces_stmts(lowered_sub.body, restored_spaces)
                if restored_spaces
                else lowered_sub.body
            )
            replacement_stmt = LIRAffineRegion(
                name=info.name,
                body=spliced_body,
                inputs=reg_node.inputs,
                outputs=reg_node.outputs,
                params=reg_node.params,
            )

        new_body = _replace_slice_at_path(
            self._kernel.body, info.path, info.stmt_slice, (replacement_stmt,)
        )
        new_kernel = replace(self._kernel, body=new_body)
        step_names = tuple(
            st[0]
            for st in getattr(transformed_sched, "_steps", ())
            if isinstance(st, tuple) and st
        )
        target_name = name.id if isinstance(name, RegionHandle) else name
        lineage_edge = RegionLineageEdge(
            transform="on_region",
            parents=(info.name,),
            children=(info.name,),
            child_statuses=((info.name, AFFINE_STATUS),),
            details=f"scheduled via Schedule (steps={list(step_names)})",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="on_region",
                target=target_name,
                evidence=evidence,
                details=(
                    f"transformed affine region {target_name!r} via Schedule "
                    f"(steps={list(step_names)}, opt={optimize}, outline={outline})"
                ),
            ),
            callees=new_callees,
            lineage_edge=lineage_edge,
        )

    def specialize_region_with_loopy(
        self,
        name: str,
        *,
        transform_fn: Callable[[Any], Any] | Sequence[Any] | None = None,
        target: str | Any = "c",
    ) -> tuple[Any, Any]:
        """Outline region ``name`` and specialize it via ``LoopyBackend``.

        Returns ``(outlined_program, specialized_loopy_region)`` directly from
        :mod:`loopty.backends.loopy_outline` without importing ``loopy`` until
        this method is actually called.
        """
        info = self._find_region_info(name)
        outline_mod = importlib.import_module("loopty.backends.loopy_outline")
        cand = outline_mod.AffineRegionCandidate(
            region_id=info.name,
            path=info.path,
            stmt_slice=info.stmt_slice,
            stmts=info.stmts,
            explicit=info.explicit,
            inputs=info.inputs,
            outputs=info.outputs,
            read_write=info.read_write,
            scalar_params=info.params,
            loop_vars=info.loop_vars,
        )
        outlined = outline_mod.outline_affine_region(self._kernel, cand, name=name)
        if transform_fn is None:
            transforms: Sequence[Any] = ()
        elif callable(transform_fn):
            transforms = (transform_fn,)
        else:
            transforms = tuple(transform_fn)
        spec = outline_mod.specialize_region_with_loopy(
            outlined.regions[name],
            transforms=transforms,
            target=target,
        )
        return outlined, spec

    # -----------------------------------------------------------------------
    # Pure-LIR Codegen, Compilation, Execution & AOT Bridge (ZERO loopy)
    # -----------------------------------------------------------------------

    def emit_c(
        self,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        emit_callee_defs: bool = True,
    ) -> str:
        """Emit standalone pure-LIR C99 source (zero ``loopy``)."""
        return emit_c(
            self._kernel,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            callees=self._callees,
            emit_callee_defs=emit_callee_defs,
        )

    # -----------------------------------------------------------------------
    # Multi-Stage Arena Plan, Stage Fusion & Unified AOT Build
    # -----------------------------------------------------------------------

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        """Compute a liveness-colored zero-``malloc`` :class:`ArenaPlan`."""
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {alignment}"
            )
        arena_mod = importlib.import_module("loopty.pipeline.arena")
        ArenaAllocation = arena_mod.ArenaAllocation
        ArenaPlan = arena_mod.ArenaPlan
        align_up = arena_mod.align_up

        size_map = dict(sizes or {})

        # Collect body-local buffer allocations and top-level stage statements.
        alloc_specs: dict[str, LIRAlloc] = {}
        stage_stmts: list[LIRStmt] = []
        for st in self._kernel.body:
            if isinstance(st, LIRAlloc) and st.is_buffer:
                alloc_specs[st.name] = st
            else:
                stage_stmts.append(st)

        if not alloc_specs:
            return ArenaPlan(
                allocations={},
                alignment=alignment,
                naive_scratch_bytes=0,
                arena_bytes=0,
            )

        # Compute exact [first_write, last_read] stage intervals per local buffer.
        intervals: dict[str, list[int]] = {}
        for st_idx, st in enumerate(stage_stmts):
            eff = _analyze_effects((st,))
            touched = (eff.bufs_read | eff.bufs_written) & set(alloc_specs)
            for bname in touched:
                if bname not in intervals:
                    intervals[bname] = [st_idx, st_idx]
                else:
                    intervals[bname][1] = st_idx

        def _eval_dim(expr: LIRExpr) -> int:
            if isinstance(expr, LIRConst) and isinstance(expr.value, int):
                return int(expr.value)
            if isinstance(expr, LIRVar):
                if expr.name not in size_map:
                    raise ValueError(
                        f"arena_plan(): concrete size required for symbolic dim "
                        f"{expr.name!r} (pass sizes={{{expr.name!r}: ...}})"
                    )
                return int(size_map[expr.name])
            if isinstance(expr, LIRBinary):
                lv = _eval_dim(expr.left)
                rv = _eval_dim(expr.right)
                if expr.op == "+":
                    return lv + rv
                if expr.op == "-":
                    return lv - rv
                if expr.op == "*":
                    return lv * rv
                if expr.op == "//":
                    return lv // rv
            raise ValueError(f"arena_plan(): cannot evaluate shape dim {expr!r}")

        entries: list[tuple[str, int, int, int, int, tuple[int, ...], str]] = []
        naive_bytes = 0
        for bname, alloc in alloc_specs.items():
            shape_vals = tuple(_eval_dim(d) for d in alloc.shape)
            numel = 1
            for d in shape_vals:
                numel *= d
            nbytes = numel * alloc.dtype.byte_width
            aligned_nbytes = align_up(max(nbytes, 1), alignment)
            naive_bytes += aligned_nbytes
            fw, lr = intervals.get(bname, [0, max(len(stage_stmts) - 1, 0)])
            entries.append(
                (bname, fw, lr, nbytes, aligned_nbytes, shape_vals, alloc.dtype.scalar)
            )
        entries.sort(key=lambda item: (item[1], -item[4], item[0]))

        allocs: dict[str, Any] = {}
        arena_bytes = 0
        for bname, fw, lr, nbytes, aligned_nbytes, shape_vals, dtype_str in entries:
            active = [
                o
                for o in allocs.values()
                if o.first_write <= lr and fw <= o.last_read
            ]
            used_colors = {o.color for o in active}
            color = 0
            while color in used_colors:
                color += 1
            cand = 0
            ranges = sorted((o.offset, o.offset + o.aligned_nbytes) for o in active)
            for sb, eb in ranges:
                if cand + aligned_nbytes <= sb:
                    break
                if cand < eb:
                    cand = align_up(eb, alignment)
            allocs[bname] = ArenaAllocation(
                name=bname,
                offset=cand,
                nbytes=nbytes,
                aligned_nbytes=aligned_nbytes,
                first_write=fw,
                last_read=lr,
                color=color,
                dtype=dtype_str,
                shape=shape_vals,
            )
            arena_bytes = max(arena_bytes, align_up(cand + aligned_nbytes, alignment))

        plan = ArenaPlan(
            allocations=allocs,
            alignment=alignment,
            naive_scratch_bytes=naive_bytes,
            arena_bytes=arena_bytes,
        )
        plan.verify_disjoint()
        return plan

    def fuse_stages(
        self,
        first: str | RegionHandle,
        second: str | RegionHandle | None = None,
        *,
        name: str | None = None,
    ) -> LIRSchedule:
        """Checked producer-consumer fusion of two adjacent stages/regions."""
        if (
            second is None
            and isinstance(first, Sequence)
            and not isinstance(first, str)
        ):
            items = tuple(first)
            if len(items) < 2:
                raise LIRTransformError(
                    "fuse_stages() requires at least two stage/region handles"
                )
            sched = self
            for nxt in items[1:]:
                sched = sched.fuse(items[0], nxt, name=name)
            return sched
        if second is None:
            raise LIRTransformError(
                "fuse_stages() requires two stage/region handles"
            )
        return self.fuse(first, second, name=name)

    def build_aot(
        self,
        *,
        name: str | None = None,
        output_dir: str | Path,
        target: str = "native",
        external_modules: Sequence[Any] = (),
        openmp: bool = True,
        arena_bytes: int | None = None,
        verify_readback: bool | str = True,
        **kwargs: Any,
    ) -> Any:
        """Build this schedule into an AOT native or WebAssembly library bundle."""
        aot_mod = importlib.import_module("loopty.backends.aot")
        lib_name = name or self._kernel.name
        aot_target = "c" if target in ("native", "c") else target
        spec = self.to_aot_spec(
            name=self._kernel.name,
            verify_readback=verify_readback,
        )
        return aot_mod.build_library(
            [spec],
            output_dir,
            name=lib_name,
            target=aot_target,
            openmp=False if aot_target == "wasm" else openmp,
            arena_bytes=arena_bytes,
            verify_readback=verify_readback,
            external_modules=external_modules,
            **kwargs,
        )

    def compile(
        self,
        target: str = "c",
        *,
        openmp: bool = False,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        extra_cflags: Sequence[str] = (),
        cache: bool = False,
        preset: Any = None,
        **preset_overrides: Any,
    ) -> Any:
        """Compile this scheduled kernel to a native shared library (zero ``loopy``)."""
        if target not in ("c", "native", "aot_native", "aot_wasm"):
            raise ValueError(
                f"LIRSchedule.compile(target={target!r}): expected 'c', "
                "'aot_native', or 'aot_wasm'"
            )
        sched = self
        eff_preset = preset
        if target in ("aot_native", "aot_wasm") and eff_preset is None:
            eff_preset = target
        if eff_preset is not None:
            ov = dict(preset_overrides)
            if openmp:
                ov.setdefault("openmp", True)
            sched = sched.apply_preset(eff_preset, **ov)
        report = getattr(sched, "_preset_report", None)
        hints = dict(report.compile_hints) if report is not None else {}
        if hints.get("backend") == "aot":
            aot_mod = importlib.import_module("loopty.backends.aot")
            aot_target = "wasm" if hints.get("aot_target") == "wasm" else "c"
            lib_name = (
                preset_overrides.get("lib_name")
                or hints.get("lib_name")
                or sched._kernel.name
            )
            out_dir = preset_overrides.get("output_dir") or hints.get("output_dir")
            if out_dir is None:
                out_dir = Path(tempfile.mkdtemp(prefix=f"loopty_aot_{lib_name}_"))
            spec = sched.to_aot_spec(
                name=sched._kernel.name,
                verify_readback=hints.get("verify_readback", True),
            )
            kw: dict[str, Any] = {
                "name": lib_name,
                "target": aot_target,
                "openmp": (
                    False
                    if aot_target == "wasm"
                    else bool(hints.get("openmp", openmp))
                ),
            }
            if hints.get("arena_bytes") is not None:
                kw["arena_bytes"] = int(hints["arena_bytes"])
            return aot_mod.build_library([spec], out_dir, **kw)
        if cache or eff_preset is not None:
            c_cache_mod = importlib.import_module("loopty.backends.c_cache")
            eff_omp = bool(openmp or hints.get("openmp", False))
            return c_cache_mod.compile_lir_c_cached(
                sched,
                cache=True if cache or eff_preset is not None else False,
                openmp=eff_omp,
                extra_flags=extra_cflags,
                optimize=False,
                verify_readback=hints.get("verify_readback", False),
                preset_record=report,
            )
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeError("No C compiler (cc/gcc/clang) found on PATH")
        c_src = sched.emit_c(
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            emit_callee_defs=True,
        )
        tmpdir = tempfile.TemporaryDirectory(prefix="loopty_lir_sched_")
        c_path = Path(tmpdir.name) / f"{sched._kernel.name}.c"
        so_path = Path(tmpdir.name) / f"lib{sched._kernel.name}.so"
        c_path.write_text(c_src, encoding="utf-8")

        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-fPIC",
            "-shared",
            *(("-fopenmp",) if openmp else ()),
            *extra_cflags,
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tmpdir.cleanup()
            raise RuntimeError(
                f"C99 compilation failed for {sched._kernel.name!r} "
                f"(exit {proc.returncode}):\n{proc.stderr}\n--- C99 source ---\n{c_src}"
            )
        return CompiledLIRKernel(sched._kernel, c_src, so_path, tmpdir)

    def execute(
        self,
        args: Mapping[str, Any],
        *,
        openmp: bool = False,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
    ) -> dict[str, Any]:
        """Compile and run this scheduled kernel natively via C99 (zero ``loopy``)."""
        compiled = self.compile(
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
        )
        try:
            return compiled.execute(args)
        finally:
            compiled.close()

    def to_aot_spec(
        self,
        *,
        name: str | None = None,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        certify: bool | None = None,
        verify_readback: bool | str | None = None,
        description: str = "",
    ) -> Any:
        """Package this scheduled kernel as an ``AOTKernelSpec`` (zero ``loopy``)."""
        aot_mod = importlib.import_module("loopty.backends.aot")
        return aot_mod.AOTKernelSpec(
            source=self if self._callees else self._kernel,
            name=name or self._kernel.name,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
            verify_readback=verify_readback,
            description=description,
        )

    def __repr__(self) -> str:
        return (
            f"LIRSchedule(kernel={self._kernel.name!r}, "
            f"transforms={len(self._history)}, "
            f"regions={[r.name for r in self.regions()]})"
        )
