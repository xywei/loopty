# SPDX-License-Identifier: MIT
"""Core types, constants, exceptions, contracts, and compiled handles."""

from __future__ import annotations

import ctypes
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRAtomic,
    LIRExpr,
    LIRForeignCall,
    LIRKernel,
    LIRKernelCall,
    LIRLoad,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
)
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    RegionHandle,
    build_semantic_path,
)

EVIDENCE_LABELS: frozenset[str] = frozenset(
    {
        "structural-checked",
        "Lanky-contract",
        "ISL-decided",
        "Lean-proved",
        "readback-checked",
        "numerically tested",
        "external-ffi-unverified",
        "fp_relaxed",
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


_DISJOINT_KEYWORD_RE = re.compile(
    r"\b(?:injective|bijective|disjoint|partition|permutation|nodup|pairwise)\b",
    re.IGNORECASE,
)
_APP_EXPR_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*(?:\[|\()")
_CURRIED_APP_INEQ_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:!=|≠)\s*\1\s+[A-Za-z_][A-Za-z0-9_]*"
)
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _split_sequent(stmt: str) -> tuple[set[str], str]:
    """Split a Lanky sequent ``ctx |- goal`` into ``(context_binders, goal)``."""
    for sep in ("|-", "⊢"):
        if sep in stmt:
            ctx, goal = stmt.split(sep, 1)
            binders = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:", ctx))
            return binders, goal.strip()
    return set(), stmt.strip()


def _statement_expresses_disjoint_writes(witness: Any) -> bool:
    """Return True iff ``witness`` actually states a disjoint-write / injectivity claim.

    Prevents unrelated proved theorems (e.g. ``n + 1 > n``) from being stamped
    as ``"Lean-proved"`` or ``"ISL-decided"`` witnesses for disjoint writes.
    """
    stmt = str(getattr(witness, "statement", "") or "").strip()
    if not stmt:
        return False
    ctx_binders, goal = _split_sequent(stmt)
    if not goal:
        return False
    for m in _DISJOINT_KEYWORD_RE.finditer(goal):
        if m.group(0) not in ctx_binders:
            return True
    ineq_count = goal.count("!=") + goal.count("≠")
    if ineq_count >= 2 and (
        _APP_EXPR_RE.search(goal) or _CURRIED_APP_INEQ_RE.search(goal)
    ):
        return True
    return False


def collect_index_symbols(expr: LIRExpr, loop_var: str) -> set[str]:
    """Collect indirect buffer names and non-loop symbols referenced in an index."""
    from dataclasses import fields, is_dataclass

    syms: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, LIRLoad):
            syms.add(cur.buffer)
            stack.extend(cur.indices)
        elif isinstance(cur, LIRVar):
            if cur.name != loop_var:
                syms.add(cur.name)
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)
        elif is_dataclass(cur):
            for f in fields(cur):
                val = getattr(cur, f.name)
                if isinstance(val, (tuple, list)) or is_dataclass(val):
                    stack.append(val)
    return syms


def verify_contract_witness_for_loop(
    contract: DisjointWriteContract,
    loop_var: str,
    unproved_buffers: Mapping[str, str],
    unproved_index_symbols: Mapping[str, set[str]],
    *,
    context: str,
) -> None:
    """Verify that a certified contract witness actually matches the loop's writes.

    For ``"Lean-proved"`` / ``"ISL-decided"`` contracts, refuses any witness
    whose proved statement does not express a disjoint-write obligation or does
    not reference every unproved buffer (or one of its indirect index symbols).
    """
    if contract.evidence not in ("Lean-proved", "ISL-decided"):
        return
    if contract.witness is None or not _statement_expresses_disjoint_writes(
        contract.witness
    ):
        raise LIRTransformError(
            f"{context}: contract claims {contract.evidence!r} without a witness "
            "stating a disjoint-write/injectivity obligation"
        )
    witness_stmt = str(getattr(contract.witness, "statement", "") or "").strip()
    _ctx_binders, witness_goal = _split_sequent(witness_stmt)
    witness_idents = set(_IDENT_TOKEN_RE.findall(witness_goal))
    for buf in sorted(unproved_buffers):
        expected = {buf} | set(unproved_index_symbols.get(buf, ()))
        if not (witness_idents & expected):
            raise LIRTransformError(
                f"{context}: {contract.evidence!r} witness ({witness_stmt!r}) "
                f"does not match the disjoint-write obligation for buffer "
                f"{buf!r} across loop {loop_var!r} (expected witness to "
                f"reference one of {sorted(expected)})"
            )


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
        if ("lean" in decided_by or status_name == "CERTIFIED") and (
            _statement_expresses_disjoint_writes(witness)
        ):
            return "Lean-proved"
        return "Lanky-contract"
    if status_name == "DECIDED" or status_val == "decided":
        decided_by = str(getattr(witness, "decided_by", "") or "").lower()
        if "isl" in decided_by and _statement_expresses_disjoint_writes(witness):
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
        if self.evidence not in EVIDENCE_LABELS:
            raise LIRTransformError(
                f"Invalid evidence label {self.evidence!r}; expected one of "
                f"{sorted(EVIDENCE_LABELS)}"
            )
        inferred: str | None = None
        if self.witness is not None:
            inferred = _infer_witness_evidence(self.witness)
            if self.evidence == "Lanky-contract":
                object.__setattr__(self, "evidence", inferred)
        if self.evidence == "Lean-proved" and inferred != "Lean-proved":
            if self.witness is not None and not _statement_expresses_disjoint_writes(
                self.witness
            ):
                w_stmt = getattr(self.witness, "statement", repr(self.witness))
                raise LIRTransformError(
                    "DisjointWriteContract cannot claim evidence='Lean-proved': "
                    f"witness statement ({w_stmt!r}) does not express a "
                    "disjoint-write/injectivity obligation"
                )
            raise LIRTransformError(
                "DisjointWriteContract cannot claim evidence='Lean-proved' "
                "without a certified Lean witness (pass a certified lanky.Fact "
                "or use evidence='Lanky-contract')"
            )
        if self.evidence == "ISL-decided" and inferred not in (
            "ISL-decided",
            "Lean-proved",
        ):
            if self.witness is not None and not _statement_expresses_disjoint_writes(
                self.witness
            ):
                w_stmt = getattr(self.witness, "statement", repr(self.witness))
                raise LIRTransformError(
                    "DisjointWriteContract cannot claim evidence='ISL-decided': "
                    f"witness statement ({w_stmt!r}) does not express a "
                    "disjoint-write/injectivity obligation"
                )
            raise LIRTransformError(
                "DisjointWriteContract cannot claim evidence='ISL-decided' "
                "without an ISL-decided witness (use evidence='Lanky-contract')"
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
        *,
        evidence: Sequence[str] = (),
    ) -> None:
        self.kernel = kernel
        self.c_source = c_source
        self.lib_path = lib_path
        self._tmpdir = tmpdir
        from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL
        from loopty.ir.lir._foreign_c import has_foreign_calls

        ev_list = list(dict.fromkeys(evidence))
        if has_foreign_calls(kernel):
            ev_list = [
                e for e in ev_list if e not in ("ISL-decided", "Lean-proved")
            ]
            if FOREIGN_EVIDENCE_LABEL not in ev_list:
                ev_list.append(FOREIGN_EVIDENCE_LABEL)
        elif not ev_list:
            ev_list.append("structural-checked")
        self.evidence: tuple[str, ...] = tuple(ev_list)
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
                if p.layout == "F":
                    arr = np.asfortranarray(val, dtype=expected_dtype)
                    if (
                        arr is not val
                        and isinstance(val, np.ndarray)
                        and not p.readonly
                    ):
                        f_ok = val.flags["F_CONTIGUOUS"]
                        raise TypeError(
                            f"Mutable Fortran-layout buffer argument {p.name!r} must "
                            f"be F-contiguous with dtype {expected_dtype}, got "
                            f"dtype={val.dtype} f_contiguous={f_ok}"
                        )
                else:
                    arr = np.ascontiguousarray(val, dtype=expected_dtype)
                    if (
                        arr is not val
                        and isinstance(val, np.ndarray)
                        and not p.readonly
                    ):
                        c_ok = val.flags["C_CONTIGUOUS"]
                        raise TypeError(
                            f"Mutable buffer argument {p.name!r} must be C-contiguous "
                            f"with dtype {expected_dtype}, got dtype={val.dtype} "
                            f"c_contiguous={c_ok}"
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
    foreign_calls: list[LIRForeignCall] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.foreign_calls is None:
            self.foreign_calls = []

