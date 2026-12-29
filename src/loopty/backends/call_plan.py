# SPDX-License-Identifier: MIT
"""Shared safe-and-fast ``CallPlan`` for compiled Loopty kernels.

Implements the four-class contract split, bounded thread-safe multi-slot LRU
layout table, fast address-range overlap verification (with exact
``np.shares_memory`` disambiguation for interleaved views), fail-closed
compiled entry-check integration, and ``BoundCallPlan`` with zero-copy
same-layout buffer replacement.

Shared across:
- ``NativeCKernel`` (Loopy C route, :mod:`loopty.backends.native_c`),
- ``CachedLIRCKernel`` (LIR C99 route, :mod:`loopty.backends.c_cache`),
- ``bind()`` on both routes, and
- ``Prepared`` host calls (:mod:`loopty.backends.compiled.prepared`).

Soundness invariants (never relaxed):
1. Every property a skipped layout check depends on is part of the layout key:
   shapes, strides, dtypes with byte order and index width, writable flags,
   C-contiguity, size scalars, ragged-offset layouts, and domain metadata.
2. Address overlap of every written array against every other array (and ragged
   offsets) is checked on **every** call.
3. Element values of index / ``Nat`` / ``Int`` / ``Bool`` / ``Distinct`` /
   ragged arrays are checked on **every** call unless the user explicitly
   declared the parameter static (``static_inputs`` / ``checking_once``) and
   the live buffer proof token has not been invalidated. A read-only NumPy flag
   alone is never sufficient.
4. No route executes fewer checks than ``compiled()``; any disabled or static
   check is reported explicitly by :meth:`ContractCheckSplit.report`.
5. A failed check never inserts a layout table entry and never writes to any
   array.
6. The layout table has a strict size cap (default ``64``), is thread-safe,
   and stores zero references to user arrays.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module.
- **Zero eager ``islpy`` or ``loopty.schedule`` imports** at module load.
"""

from __future__ import annotations

import ctypes
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loopty.backends._fast_dispatch import (
    FAST_DISPATCH_EC_BASE,
    FAST_DISPATCH_MISS,
    FAST_DISPATCH_POSSIBLE_OVERLAP,
    load_fast_dispatch_module,
)
from loopty.backends.entry_check import (
    EntryCheckArtifact,
    EntryCheckErrorCode,
    entry_check_code_description,
)
from loopty.backends.hooks import CONTRACT_SINK

__all__ = [
    "BoundCallPlan",
    "CallPlan",
    "CheckClass",
    "ClassifiedCheck",
    "ContractCheckSplit",
    "LayoutEntry",
    "LayoutTable",
    "array_layout_key",
    "check_address_overlap",
    "classify_contract_checks",
    "compute_byte_span_rel",
    "handle_entry_check_failure",
    "run_compiled_entry_check_py",
]


# ---------------------------------------------------------------------------
# 1. Explicit 4-class contract check classification (Section 4.1)
# ---------------------------------------------------------------------------


class CheckClass(Enum):
    """Dependency class determining when a contract check must run."""

    COMPILE_TIME = "compile_time"
    LAYOUT = "layout"
    ADDRESS = "address"
    VALUE = "value"


@dataclass(frozen=True)
class ClassifiedCheck:
    """One contract check tagged with its dependency class and active status."""

    name: str
    check_class: CheckClass
    param: str | None = None
    reason: str = ""
    active: bool = True
    disabled_reason: str = ""


@dataclass(frozen=True)
class ContractCheckSplit:
    """Complete compile-time partition of a kernel's argument contract."""

    compile_time: tuple[ClassifiedCheck, ...]
    layout: tuple[ClassifiedCheck, ...]
    address: tuple[ClassifiedCheck, ...]
    value: tuple[ClassifiedCheck, ...]

    @property
    def all_checks(self) -> tuple[ClassifiedCheck, ...]:
        return (
            *self.compile_time,
            *self.layout,
            *self.address,
            *self.value,
        )

    @property
    def has_active_value_checks(self) -> bool:
        return any(c.active for c in self.value)

    @property
    def value_checked_params(self) -> tuple[str, ...]:
        seen: list[str] = []
        for c in self.value:
            if c.active and c.param is not None and c.param not in seen:
                seen.append(c.param)
        return tuple(seen)

    def report(self) -> dict[str, Any]:
        """Structured report explicitly showing active and disabled checks."""
        disabled = [
            {
                "name": c.name,
                "class": c.check_class.value,
                "param": c.param,
                "reason": c.disabled_reason,
            }
            for c in self.all_checks
            if not c.active
        ]
        return {
            "compile_time": [c.name for c in self.compile_time if c.active],
            "layout": [c.name for c in self.layout if c.active],
            "address": [c.name for c in self.address if c.active],
            "value": [
                {"name": c.name, "param": c.param, "reason": c.reason}
                for c in self.value
                if c.active
            ],
            "disabled": disabled,
            "all_checks_active": len(disabled) == 0,
        }


def classify_contract_checks(
    term_params: Mapping[str, Any],
    written_names: Iterable[str],
    *,
    size_conditions: Sequence[Any] = (),
    const_values: Mapping[str, Any] | None = None,
    static_inputs: Iterable[str] = (),
    check_contract: bool = True,
    extra_checks: Sequence[tuple[str, CheckClass | str | None, str | None, str]] = (),
) -> ContractCheckSplit:
    """Partition checks into ``compile_time``, ``layout``, ``address``, ``value``.

    Any check in ``extra_checks`` whose class is ``None`` or unrecognized
    defaults conservatively to :attr:`CheckClass.VALUE` (never skipped).
    """
    from loopty.ir.contract import _base_sort, _index_sort, integral_sort, truth_sort
    from loopty.ir.idx import Distinct
    from loopty.ir.term import ArrType

    written = frozenset(written_names)
    static = frozenset(static_inputs)

    ct: list[ClassifiedCheck] = [
        ClassifiedCheck(
            "parameter_names", CheckClass.COMPILE_TIME, reason="kernel signature"
        ),
        ClassifiedCheck(
            "written_arrays", CheckClass.COMPILE_TIME, reason="mutation set"
        ),
    ]
    if const_values:
        for cname in sorted(const_values):
            ct.append(
                ClassifiedCheck(
                    f"const:{cname}",
                    CheckClass.COMPILE_TIME,
                    param=cname,
                    reason="compile-time constant value",
                )
            )

    lay: list[ClassifiedCheck] = [
        ClassifiedCheck(
            "no_tables", CheckClass.LAYOUT, reason="refuse Table passed at runtime"
        ),
        ClassifiedCheck(
            "stated_shapes", CheckClass.LAYOUT, reason="rank and static axis extents"
        ),
        ClassifiedCheck(
            "sizes_not_negative",
            CheckClass.LAYOUT,
            reason="non-negative inferred sizes",
        ),
        ClassifiedCheck(
            "shared_and_product_extents",
            CheckClass.LAYOUT,
            reason="symbolic extent agreement",
        ),
        ClassifiedCheck(
            "dtypes_and_byteorder",
            CheckClass.LAYOUT,
            reason="dtype, byteorder, index width",
        ),
        ClassifiedCheck(
            "strides_and_contiguity",
            CheckClass.LAYOUT,
            reason="buffer stride compatibility",
        ),
    ]
    if size_conditions:
        lay.append(
            ClassifiedCheck(
                "size_conditions",
                CheckClass.LAYOUT,
                reason=f"{len(size_conditions)} schedule size condition(s)",
            )
        )

    addr: list[ClassifiedCheck] = []
    if written:
        addr.append(
            ClassifiedCheck(
                "disjoint_written_buffers",
                CheckClass.ADDRESS,
                reason="written arrays must not alias any other array",
                active=bool(check_contract),
                disabled_reason="" if check_contract else "check_contract=False",
            )
        )

    val: list[ClassifiedCheck] = []
    for pname, typ in term_params.items():
        if isinstance(typ, ArrType):
            if pname in written:
                lay.append(
                    ClassifiedCheck(
                        f"writeable:{pname}",
                        CheckClass.LAYOUT,
                        param=pname,
                        reason="written output must be writeable",
                    )
                )
            if typ.domain is not None:
                lay.append(
                    ClassifiedCheck(
                        f"domain:{pname}",
                        CheckClass.LAYOUT,
                        param=pname,
                        reason="polyhedral domain match",
                    )
                )
            if any(typ.ragged):
                lay.append(
                    ClassifiedCheck(
                        f"ragged_layout:{pname}",
                        CheckClass.LAYOUT,
                        param=pname,
                        reason="ragged offsets array shape/dtype",
                    )
                )
                addr.append(
                    ClassifiedCheck(
                        f"ragged_offsets_unshared:{pname}",
                        CheckClass.ADDRESS,
                        param=pname,
                        reason="written array must not alias ragged offsets",
                        active=bool(check_contract),
                        disabled_reason=""
                        if check_contract
                        else "check_contract=False",
                    )
                )
                is_static = pname in static
                val.append(
                    ClassifiedCheck(
                        f"ragged_values:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason="monotonic offsets & counts agreement",
                        active=bool(check_contract) and not is_static,
                        disabled_reason=(
                            "check_contract=False"
                            if not check_contract
                            else (
                                "declared static (checking_once)" if is_static else ""
                            )
                        ),
                    )
                )

            sort = typ.dtype
            base = _base_sort(sort)
            is_static = pname in static
            if isinstance(base, Distinct):
                val.append(
                    ClassifiedCheck(
                        f"distinct_index:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason="Fin bounds + pairwise distinctness",
                        active=bool(check_contract) and not is_static,
                        disabled_reason=(
                            "check_contract=False"
                            if not check_contract
                            else (
                                "declared static (checking_once)" if is_static else ""
                            )
                        ),
                    )
                )
            elif _index_sort(sort):
                val.append(
                    ClassifiedCheck(
                        f"index_bounds:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason="Fin[bound] index bounds & width",
                        active=bool(check_contract) and not is_static,
                        disabled_reason=(
                            "check_contract=False"
                            if not check_contract
                            else (
                                "declared static (checking_once)" if is_static else ""
                            )
                        ),
                    )
                )
            elif getattr(base, "name", None) == "Nat":
                val.append(
                    ClassifiedCheck(
                        f"nat_non_negative:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason="Nat elements >= 0",
                        active=bool(check_contract) and not is_static,
                        disabled_reason=(
                            "check_contract=False"
                            if not check_contract
                            else (
                                "declared static (checking_once)" if is_static else ""
                            )
                        ),
                    )
                )
            elif integral_sort(sort):
                val.append(
                    ClassifiedCheck(
                        f"int_range:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason="Int 64-bit representability",
                        active=bool(check_contract) and not is_static,
                        disabled_reason=(
                            "check_contract=False"
                            if not check_contract
                            else (
                                "declared static (checking_once)" if is_static else ""
                            )
                        ),
                    )
                )
            elif truth_sort(sort):
                val.append(
                    ClassifiedCheck(
                        f"truth_values:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason="Bool elements in {0, 1}",
                        active=bool(check_contract) and not is_static,
                        disabled_reason=(
                            "check_contract=False"
                            if not check_contract
                            else (
                                "declared static (checking_once)" if is_static else ""
                            )
                        ),
                    )
                )
        else:
            # Scalar parameter
            if integral_sort(typ) or truth_sort(typ):
                val.append(
                    ClassifiedCheck(
                        f"scalar_sort:{pname}",
                        CheckClass.VALUE,
                        param=pname,
                        reason=f"scalar value satisfies {typ}",
                        active=bool(check_contract),
                        disabled_reason=""
                        if check_contract
                        else "check_contract=False",
                    )
                )
            else:
                lay.append(
                    ClassifiedCheck(
                        f"scalar_type:{pname}",
                        CheckClass.LAYOUT,
                        param=pname,
                        reason="scalar numeric type compatibility",
                    )
                )

    # Extra/future checks: unknown/unclear class defaults conservatively to VALUE!
    for cname, raw_cls, cparam, creason in extra_checks:
        if isinstance(raw_cls, CheckClass):
            eff_cls = raw_cls
        else:
            try:
                eff_cls = CheckClass(str(raw_cls))
            except ValueError:
                eff_cls = CheckClass.VALUE
        item = ClassifiedCheck(
            name=cname,
            check_class=eff_cls,
            param=cparam,
            reason=creason or "conservatively classified as value-dependent",
        )
        if eff_cls is CheckClass.COMPILE_TIME:
            ct.append(item)
        elif eff_cls is CheckClass.LAYOUT:
            lay.append(item)
        elif eff_cls is CheckClass.ADDRESS:
            addr.append(item)
        else:
            val.append(item)

    return ContractCheckSplit(
        compile_time=tuple(ct),
        layout=tuple(lay),
        address=tuple(addr),
        value=tuple(val),
    )


# ---------------------------------------------------------------------------
# 2. Bounded Thread-Safe LRU Layout Table (Zero User-Array References)
# ---------------------------------------------------------------------------


def array_layout_key(
    arr: Any, off: Any = None, raw_val: Any = None
) -> tuple[Any, ...] | None:
    """Return a pure-value, hashable layout key for one array argument (zero refs).

    Includes shape, strides, ``dtype.str`` (which encodes dtype kind, itemsize,
    index width, and byte order ``<`` / ``>`` / ``|``), ``writeable`` flag,
    ``c_contiguous`` flag, ragged offsets layout (if any), and polyhedral domain
    metadata (if any). Returns ``None`` if the argument cannot be keyed safely.
    """
    import numpy as np

    if not isinstance(arr, np.ndarray):
        return None
    off_key: tuple[Any, ...] | None = None
    if off is not None:
        if not isinstance(off, np.ndarray):
            return None
        off_key = (
            off.shape,
            off.strides,
            off.dtype.str,
            bool(off.flags.writeable),
            bool(off.flags.c_contiguous),
        )
    dom_key: Any = None
    if raw_val is not None:
        dom = getattr(raw_val, "domain", None)
        if dom is not None:
            sizes_attr = getattr(raw_val, "sizes", None)
            try:
                dom_key = (
                    dom,
                    tuple(sorted(sizes_attr.items())) if sizes_attr else (),
                )
                hash(dom_key)
            except TypeError:
                return None
    return (
        arr.shape,
        arr.strides,
        arr.dtype.str,
        bool(arr.flags.writeable),
        bool(arr.flags.c_contiguous),
        off_key,
        dom_key,
    )


def compute_byte_span_rel(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    itemsize: int,
) -> tuple[int, int, int]:
    """Return ``(numel, low_rel_bytes, high_rel_bytes)`` relative to base ptr."""
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel <= 0:
        return 0, 0, 0
    low_rel = 0
    high_rel = 0
    for dim, st in zip(shape, strides, strict=True):
        span = int(st) * (int(dim) - 1)
        if span < 0:
            low_rel += span
        else:
            high_rel += span
    return numel, low_rel, high_rel + int(itemsize)


@dataclass(frozen=True)
class LayoutEntry:
    """Validated pure-value metadata for one layout signature (zero array refs)."""

    key: tuple[Any, ...]
    sizes: Mapping[str, int]
    cached_scalars: Mapping[str, Any]
    buf_spans: tuple[tuple[int, int, int], ...]  # (numel, low_rel, high_rel) per buffer
    direct_buffers_ok: bool
    extents_flat: tuple[int, ...] = ()
    strides_flat: tuple[int, ...] = ()
    ec_sizes: tuple[int, ...] = ()
    i64_base: tuple[int, ...] = ()
    f64_base: tuple[float, ...] = ()
    needs_value_rescan_on_dtype: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


class LayoutTable:
    """Bounded, thread-safe LRU table mapping layout keys to :class:`LayoutEntry`.

    Holds **zero** references to user NumPy arrays or buffers.
    """

    def __init__(self, max_entries: int = 64) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.max_entries = int(max_entries)
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[Any, ...], LayoutEntry] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def lookup(self, key: tuple[Any, ...]) -> LayoutEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return entry

    def store(self, key: tuple[Any, ...], entry: LayoutEntry) -> None:
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


# ---------------------------------------------------------------------------
# 3. Fast Address-Range Overlap Check (with Exact Interleaved Fallback)
# ---------------------------------------------------------------------------


def check_address_overlap(
    buf_names: Sequence[str],
    arrays: Sequence[Any],
    spans: Sequence[tuple[int, int, int]],
    written_indices: Sequence[int],
    *,
    ragged_offsets: Sequence[tuple[str, Any]] = (),
) -> None:
    """Check address overlap for every written array vs every other array.

    Uses integer byte-range comparisons first; only calls ``np.shares_memory``
    when bounding byte intervals intersect (correctly permitting interleaved
    views like ``a[0::2]`` and ``a[1::2]`` while refusing all true aliasing).
    """
    import numpy as np

    from loopty.backends.device_contract import offsets_shared_message
    from loopty.ir.contract import shared_storage_message

    if not written_indices:
        return

    n = len(arrays)
    written_set = set(written_indices)
    lo = [0] * n
    hi = [0] * n
    nonempty = [False] * n

    for i in range(n):
        numel, low_rel, high_rel = spans[i]
        if numel > 0:
            arr = arrays[i]
            if isinstance(arr, np.ndarray):
                ptr = int(arr.ctypes.data)
                lo[i] = ptr + low_rel
                hi[i] = ptr + high_rel
                nonempty[i] = True

    for i in range(n):
        if not nonempty[i]:
            continue
        i_written = i in written_set
        for j in range(i + 1, n):
            if not nonempty[j]:
                continue
            if not i_written and j not in written_set:
                continue
            if lo[i] < hi[j] and lo[j] < hi[i]:
                # Bounding ranges intersect: check exact overlap for views.
                if np.shares_memory(arrays[i], arrays[j]):
                    raise ValueError(shared_storage_message(buf_names[i], buf_names[j]))

    if ragged_offsets:
        for w_idx in written_indices:
            if not nonempty[w_idx]:
                continue
            w_arr = arrays[w_idx]
            w_lo, w_hi = lo[w_idx], hi[w_idx]
            for owner, off_arr in ragged_offsets:
                if (
                    off_arr is w_arr
                    or not isinstance(off_arr, np.ndarray)
                    or not off_arr.size
                ):
                    continue
                _, o_lrel, o_hrel = compute_byte_span_rel(
                    off_arr.shape, off_arr.strides, off_arr.itemsize
                )
                o_ptr = int(off_arr.ctypes.data)
                if w_lo < (o_ptr + o_hrel) and (o_ptr + o_lrel) < w_hi:
                    if np.shares_memory(w_arr, off_arr):
                        raise ValueError(
                            offsets_shared_message(buf_names[w_idx], owner)
                        )


# ---------------------------------------------------------------------------
# 4. Compiled Entry-Check Execution & Fail-Closed Guard
# ---------------------------------------------------------------------------


def _bind_entry_check_ctypes(
    lib: Any, artifact: EntryCheckArtifact | None
) -> Any | None:
    if lib is None or artifact is None:
        return None
    fn = getattr(lib, artifact.check_fn_name, None)
    if fn is None:
        return None
    fn.restype = ctypes.c_int32
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    return fn


def _symbol_addr(lib: Any, sym_name: str | None) -> int:
    if lib is None or not sym_name:
        return 0
    fn = getattr(lib, sym_name, None)
    if fn is None:
        return 0
    return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)


def run_compiled_entry_check_py(
    ec_fn: Any,
    ptrs: Sequence[int],
    extents_flat: Sequence[int],
    strides_flat: Sequence[int],
    ec_sizes: Sequence[int],
) -> int:
    """Invoke ``<name>__loopty_entry_check`` from Python via ``ctypes``."""
    n_p = len(ptrs)
    n_e = len(extents_flat)
    n_s = len(ec_sizes)
    c_ptrs = (ctypes.c_size_t * max(n_p, 1))(*ptrs)
    c_ext = (ctypes.c_int64 * max(n_e, 1))(*extents_flat)
    c_str = (ctypes.c_int64 * max(n_e, 1))(*strides_flat)
    c_sz = (ctypes.c_int64 * max(n_s, 1))(*ec_sizes)
    return int(ec_fn(c_ptrs, c_ext, c_str, c_sz))


def handle_entry_check_failure(
    kernel_name: str,
    code: int,
    *,
    slow_check: Callable[[], None],
    buf_names: Sequence[str] = (),
    arrays: Sequence[Any] = (),
    written_indices: Sequence[int] = (),
) -> bool:
    """Handle a non-zero status code from ``<name>__loopty_entry_check``.

    Returns ``True`` ONLY when ``code == POSSIBLE_OVERLAP`` and exact
    ``np.shares_memory`` proves the arrays are non-overlapping interleaved
    views. For every other failure, runs ``slow_check()`` to raise the rich
    diagnostic message, and **refuses anyway** (fail-closed) if ``slow_check``
    unexpectedly accepts.
    """
    import numpy as np

    if code == int(EntryCheckErrorCode.POSSIBLE_OVERLAP):
        # Disambiguate interleaved views with exact np.shares_memory.
        written_set = set(written_indices)
        truly_overlaps = False
        n = len(arrays)
        for i in range(n):
            ai = arrays[i]
            if not isinstance(ai, np.ndarray) or ai.size == 0:
                continue
            i_w = i in written_set
            for j in range(i + 1, n):
                if not i_w and j not in written_set:
                    continue
                aj = arrays[j]
                if not isinstance(aj, np.ndarray) or aj.size == 0:
                    continue
                if np.shares_memory(ai, aj):
                    truly_overlaps = True
                    break
            if truly_overlaps:
                break
        if not truly_overlaps:
            return True

    # Run slow Python reference check to produce the exact rich exception.
    slow_check()
    # If slow_check did NOT raise, the compiled check and slow check disagree:
    # FAIL CLOSED (Section 4.3)!
    if code != int(EntryCheckErrorCode.UNSUPPORTED_SLOW_FALLBACK):
        raise ValueError(
            f"{kernel_name}: compiled entry check refused call "
            f"(code={code}: {entry_check_code_description(code)}), "
            "but slow reference check accepted — refusing call (fail-closed)"
        )
    return True


# ---------------------------------------------------------------------------
# 5. BoundCallPlan (bind on LIR + NativeC + same-layout swap)
# ---------------------------------------------------------------------------


def _array_layout_sig(arr: Any) -> tuple[Any, ...]:
    import numpy as np

    if not isinstance(arr, np.ndarray):
        raise TypeError(f"expected numpy.ndarray, got {type(arr).__name__}")
    return (
        arr.shape,
        arr.strides,
        arr.dtype.str,
        bool(arr.flags.writeable),
        bool(arr.flags.c_contiguous),
    )


class BoundCallPlan:
    """Zero-overhead bound invocation over fixed host buffers with same-layout swap.

    Supports:
    - ``bound()``: verify unchanged addresses/layouts (and any non-static value
      checks) and invoke C directly (targeting ``<= 3 us``).
    - ``bound(rhs=new_rhs)``: invoke immediately with ``rhs`` replaced by
      another array of the **exact same layout** (re-running address overlap
      and value checks cleanly without copying).
    - ``bound.replace(rhs=new_rhs)``: return a new :class:`BoundCallPlan` with
      the replaced buffer(s) after verifying layout match, address disjointness,
      and value checks without copying.
    """

    __slots__ = (
        "_buf_index_by_name",
        "_buf_names",
        "_buf_sigs",
        "_buf_spans",
        "_bound_arrays",
        "_call_plan",
        "_c_args",
        "_c_fn",
        "_dummy_ptrs",
        "_ec_sizes",
        "_extents_flat",
        "_f64_args",
        "_fast_bound",
        "_fast_bound_call",
        "_fixed_outputs",
        "_has_call_count",
        "_has_value_checks",
        "_i64_args",
        "_keepalive",
        "_kernel",
        "_lib",
        "_once_tokens",
        "_return_outputs",
        "_single_fixed_output",
        "_slow_validator",
        "_strides_flat",
        "_written_indices",
        "_written_names",
    )

    def __init__(
        self,
        *,
        kernel: Any,
        call_plan: CallPlan | None,
        lib: Any,
        c_fn: Any,
        buf_names: tuple[str, ...],
        bound_arrays: tuple[Any, ...],
        written_names: frozenset[str],
        c_args: tuple[Any, ...],
        keepalive: tuple[Any, ...],
        i64_args: tuple[int, ...] = (),
        f64_args: tuple[float, ...] = (),
        dummy_ptrs: tuple[int, ...] = (),
        extents_flat: tuple[int, ...] = (),
        strides_flat: tuple[int, ...] = (),
        ec_sizes: tuple[int, ...] = (),
        has_value_checks: bool = False,
        return_outputs: bool = False,
        slow_validator: Callable[[Mapping[str, Any]], None] | None = None,
        once_tokens: tuple[tuple[str, Any], ...] = (),
    ) -> None:
        import numpy as np

        self._kernel = kernel
        self._call_plan = call_plan
        self._lib = lib
        self._c_fn = c_fn
        self._buf_names = tuple(buf_names)
        self._buf_index_by_name = {nm: i for i, nm in enumerate(self._buf_names)}
        self._bound_arrays = tuple(bound_arrays)
        self._written_names = frozenset(written_names)
        self._written_indices = tuple(
            i for i, nm in enumerate(self._buf_names) if nm in self._written_names
        )
        self._c_args = tuple(c_args)
        self._keepalive = tuple(keepalive)
        self._i64_args = tuple(i64_args)
        self._f64_args = tuple(f64_args)
        self._dummy_ptrs = tuple(dummy_ptrs)
        self._extents_flat = tuple(extents_flat)
        self._strides_flat = tuple(strides_flat)
        self._ec_sizes = tuple(ec_sizes)
        self._has_value_checks = bool(has_value_checks)
        self._return_outputs = bool(return_outputs)
        self._slow_validator = slow_validator
        self._once_tokens = tuple(once_tokens)

        sigs: list[tuple[Any, ...]] = []
        spans: list[tuple[int, int, int]] = []
        for arr in self._bound_arrays:
            sigs.append(_array_layout_sig(arr))
            spans.append(compute_byte_span_rel(arr.shape, arr.strides, arr.itemsize))
        self._buf_sigs = tuple(sigs)
        self._buf_spans = tuple(spans)

        # Build C FastBound accelerator if trampoline is available and all buffers
        # are plain NumPy ndarrays.
        self._fast_bound: Any = None
        ec_art = call_plan.entry_check_artifact if call_plan is not None else None
        ec_ranks_match = ec_art is None or len(self._extents_flat) == sum(
            ec_art.buffer_ranks
        )
        if (
            call_plan is not None
            and call_plan._trampoline_addr
            and call_plan._fast_mod is not None
            and ec_ranks_match
            and len(self._bound_arrays) <= 64
            and all(type(a) is np.ndarray for a in self._bound_arrays)
            and (not self._has_value_checks or call_plan._entry_check_addr != 0)
        ):
            wmask = 0
            for idx in self._written_indices:
                wmask |= 1 << idx
            dptrs = self._dummy_ptrs or tuple(0 for _ in self._bound_arrays)
            try:
                self._fast_bound = call_plan._fast_mod.FastBound(
                    call_plan._trampoline_addr,
                    call_plan._entry_check_addr,
                    wmask,
                    1 if self._has_value_checks else 0,
                    np.ndarray,
                    self._bound_arrays,
                    dptrs,
                    self._i64_args,
                    self._f64_args,
                    self._ec_sizes,
                )
            except Exception:  # noqa: BLE001 - fall back cleanly to Python bound call
                self._fast_bound = None
        self._fast_bound_call = (
            self._fast_bound.call_bound
            if (self._fast_bound is not None and not self._once_tokens)
            else None
        )
        self._fixed_outputs = (
            {self._buf_names[i]: self._bound_arrays[i] for i in self._written_indices}
            if self._return_outputs
            else None
        )
        self._single_fixed_output: tuple[str, Any] | None = (
            next(iter(self._fixed_outputs.items()))
            if self._fixed_outputs is not None and len(self._fixed_outputs) == 1
            else None
        )
        self._has_call_count = hasattr(self._kernel, "call_count")

    @property
    def name(self) -> str:
        return str(self._kernel.name)

    def _outputs_dict(self, arrays: Sequence[Any]) -> dict[str, Any]:
        return {self._buf_names[i]: arrays[i] for i in self._written_indices}

    def _once_tokens_valid(self) -> bool:
        for _nm, tok in self._once_tokens:
            if tok is None or getattr(tok, "invalidated", False):
                return False
        return True

    def _verify_unchanged_py(
        self, arrays: Sequence[Any], swapped: set[int]
    ) -> list[int]:
        ptrs: list[int] = []
        for i, arr in enumerate(arrays):
            sig = _array_layout_sig(arr)
            if sig != self._buf_sigs[i]:
                if i in swapped:
                    raise ValueError(
                        f"{self.name}.bind: replacement for {self._buf_names[i]!r} "
                        f"has layout {sig}, expected {self._buf_sigs[i]} (same-layout "
                        "replacement requires identical shape, strides, dtype, "
                        "byteorder, and writeability)"
                    )
                raise ValueError("prepared buffer changed layout, prepare again")
            numel = self._buf_spans[i][0]
            if numel == 0:
                ptrs.append(self._dummy_ptrs[i] if i < len(self._dummy_ptrs) else 0)
            else:
                cur_ptr = int(arr.ctypes.data)
                if i not in swapped:
                    orig_ptr = int(self._bound_arrays[i].ctypes.data)
                    if cur_ptr != orig_ptr:
                        raise ValueError(
                            "prepared buffer changed layout, prepare again"
                        )
                ptrs.append(cur_ptr)
        return ptrs

    def _run_slow_for(self, arrays: Sequence[Any]) -> None:
        if self._slow_validator is not None:
            mapping = {nm: arr for nm, arr in zip(self._buf_names, arrays, strict=True)}
            self._slow_validator(mapping)

    def replace(self, **updates: Any) -> BoundCallPlan:
        """Return a new bound call with one or more same-layout buffers swapped."""
        if not updates:
            return self
        eff = list(self._bound_arrays)
        swapped: set[int] = set()
        for nm, arr in updates.items():
            if nm not in self._buf_index_by_name:
                raise TypeError(
                    f"{self.name}.bind.replace() got unknown buffer {nm!r}; "
                    f"available: {', '.join(self._buf_names)}"
                )
            idx = self._buf_index_by_name[nm]
            sig = _array_layout_sig(arr)
            if sig != self._buf_sigs[idx]:
                raise ValueError(
                    f"{self.name}.bind.replace(): replacement for {nm!r} has "
                    f"layout {sig}, expected {self._buf_sigs[idx]}"
                )
            eff[idx] = arr
            swapped.add(idx)

        # Always re-check address overlap across ALL buffers
        check_address_overlap(
            self._buf_names,
            eff,
            self._buf_spans,
            self._written_indices,
        )
        # Re-check value checks (including any swapped static_inputs!)
        if self._has_value_checks or self._once_tokens:
            self._run_slow_for(eff)

        # Rebuild ctypes args with updated pointers
        new_c_args = list(self._c_args)
        if self._call_plan is not None and self._call_plan._buf_c_arg_positions:
            for idx in swapped:
                pos = self._call_plan._buf_c_arg_positions[idx]
                arr = eff[idx]
                ptr = (
                    self._dummy_ptrs[idx]
                    if self._buf_spans[idx][0] == 0
                    else int(arr.ctypes.data)
                )
                new_c_args[pos] = (
                    ctypes.c_void_p(ptr)
                    if isinstance(self._c_args[pos], ctypes.c_void_p)
                    else ptr
                )
        return BoundCallPlan(
            kernel=self._kernel,
            call_plan=self._call_plan,
            lib=self._lib,
            c_fn=self._c_fn,
            buf_names=self._buf_names,
            bound_arrays=tuple(eff),
            written_names=self._written_names,
            c_args=tuple(new_c_args),
            keepalive=tuple(eff),
            i64_args=self._i64_args,
            f64_args=self._f64_args,
            dummy_ptrs=self._dummy_ptrs,
            extents_flat=self._extents_flat,
            strides_flat=self._strides_flat,
            ec_sizes=self._ec_sizes,
            has_value_checks=self._has_value_checks,
            return_outputs=self._return_outputs,
            slow_validator=self._slow_validator,
            once_tokens=(),
        )

    def __call__(self, **overrides: Any) -> Any:
        if not overrides:
            # Ultra-fast 0-arg C bound path (~1.8 us for 10 arrays!)
            fast_call = self._fast_bound_call
            if fast_call is not None:
                rc = fast_call()
                if rc == 0:
                    if self._has_value_checks and self._call_plan is not None:
                        self._call_plan._record_value_check_runs()
                    if self._has_call_count:
                        self._kernel.call_count += 1
                    so = self._single_fixed_output
                    if so is not None:
                        return {so[0]: so[1]}
                    return (
                        self._fixed_outputs.copy()
                        if self._fixed_outputs is not None
                        else None
                    )
                ec_code = -(rc - FAST_DISPATCH_EC_BASE)
                handle_entry_check_failure(
                    self.name,
                    ec_code,
                    slow_check=lambda: self._run_slow_for(self._bound_arrays),
                    buf_names=self._buf_names,
                    arrays=self._bound_arrays,
                    written_indices=self._written_indices,
                )
            elif self._fast_bound is not None and self._once_tokens_valid():
                rc = self._fast_bound.call_bound()
                if rc == 0:
                    if self._has_value_checks and self._call_plan is not None:
                        self._call_plan._record_value_check_runs()
                    if self._has_call_count:
                        self._kernel.call_count += 1
                    so = self._single_fixed_output
                    if so is not None:
                        return {so[0]: so[1]}
                    return (
                        self._fixed_outputs.copy()
                        if self._fixed_outputs is not None
                        else None
                    )
                ec_code = -(rc - FAST_DISPATCH_EC_BASE)
                handle_entry_check_failure(
                    self.name,
                    ec_code,
                    slow_check=lambda: self._run_slow_for(self._bound_arrays),
                    buf_names=self._buf_names,
                    arrays=self._bound_arrays,
                    written_indices=self._written_indices,
                )
            # Pure-Python fallback
            ptrs = self._verify_unchanged_py(self._bound_arrays, set())
            if self._has_value_checks or not self._once_tokens_valid():
                art = (
                    self._call_plan.entry_check_artifact
                    if self._call_plan is not None
                    else None
                )
                if (
                    self._call_plan is not None
                    and self._call_plan._ec_ctypes_fn is not None
                    and art is not None
                    and len(self._extents_flat) == sum(art.buffer_ranks)
                ):
                    rc = run_compiled_entry_check_py(
                        self._call_plan._ec_ctypes_fn,
                        ptrs,
                        self._extents_flat,
                        self._strides_flat,
                        self._ec_sizes,
                    )
                    if rc != 0:
                        handle_entry_check_failure(
                            self.name,
                            rc,
                            slow_check=lambda: self._run_slow_for(self._bound_arrays),
                            buf_names=self._buf_names,
                            arrays=self._bound_arrays,
                            written_indices=self._written_indices,
                        )
                    else:
                        self._call_plan._record_value_check_runs()
                else:
                    self._run_slow_for(self._bound_arrays)
            self._c_fn(*self._c_args)
            if hasattr(self._kernel, "call_count"):
                self._kernel.call_count += 1
            return (
                self._outputs_dict(self._bound_arrays) if self._return_outputs else None
            )

        # Same-layout buffer swap invocation: bound(rhs=new_rhs)
        swapped_pairs: list[tuple[int, Any]] = []
        eff = list(self._bound_arrays)
        swapped_set: set[int] = set()
        for nm, arr in overrides.items():
            if nm not in self._buf_index_by_name:
                raise TypeError(
                    f"{self.name}.bind() got unexpected keyword argument {nm!r}; "
                    f"available: {', '.join(self._buf_names)}"
                )
            idx = self._buf_index_by_name[nm]
            swapped_pairs.append((idx, arr))
            eff[idx] = arr
            swapped_set.add(idx)

        # If a swapped array is in `once`, we must re-validate its values!
        swapped_once = any(nm in overrides for nm, _tok in self._once_tokens)
        if (
            self._fast_bound is not None
            and not swapped_once
            and self._once_tokens_valid()
        ):
            rc = self._fast_bound.call_swapped(tuple(swapped_pairs))
            if rc == 0:
                if self._has_value_checks and self._call_plan is not None:
                    self._call_plan._record_value_check_runs()
                if hasattr(self._kernel, "call_count"):
                    self._kernel.call_count += 1
                return self._outputs_dict(eff) if self._return_outputs else None
            if rc == FAST_DISPATCH_MISS:
                # Layout mismatch -> raise crisp error without copying
                self._verify_unchanged_py(eff, swapped_set)
                raise ValueError(
                    f"{self.name}.bind(): replacement buffer layout mismatch"
                )
            if rc == FAST_DISPATCH_POSSIBLE_OVERLAP:
                # Disambiguate interleaved views with exact np.shares_memory
                check_address_overlap(
                    self._buf_names, eff, self._buf_spans, self._written_indices
                )
            elif rc <= FAST_DISPATCH_EC_BASE:
                ec_code = -(rc - FAST_DISPATCH_EC_BASE)
                handle_entry_check_failure(
                    self.name,
                    ec_code,
                    slow_check=lambda: self._run_slow_for(eff),
                    buf_names=self._buf_names,
                    arrays=eff,
                    written_indices=self._written_indices,
                )

        # Python verified swap path
        ptrs = self._verify_unchanged_py(eff, swapped_set)
        check_address_overlap(
            self._buf_names, eff, self._buf_spans, self._written_indices
        )
        if self._has_value_checks or swapped_once or not self._once_tokens_valid():
            self._run_slow_for(eff)

        new_c_args = list(self._c_args)
        if self._call_plan is not None and self._call_plan._buf_c_arg_positions:
            for idx in swapped_set:
                pos = self._call_plan._buf_c_arg_positions[idx]
                new_c_args[pos] = (
                    ctypes.c_void_p(ptrs[idx])
                    if isinstance(self._c_args[pos], ctypes.c_void_p)
                    else ptrs[idx]
                )
        self._c_fn(*new_c_args)
        if hasattr(self._kernel, "call_count"):
            self._kernel.call_count += 1
        return self._outputs_dict(eff) if self._return_outputs else None

    def __repr__(self) -> str:
        return f"<BoundCallPlan {self.name!r} buffers={list(self._buf_names)!r}>"


# ---------------------------------------------------------------------------
# 6. Shared CallPlan
# ---------------------------------------------------------------------------


class CallPlan:
    """Unified call plan shared across LIR, Loopy, ``bind``, and ``prepare``."""

    def __init__(
        self,
        *,
        name: str,
        user_param_names: Sequence[str],
        buffer_names: Sequence[str],
        term_params: Mapping[str, Any],
        written_names: frozenset[str],
        contract: Any = None,
        check_contract: bool = True,
        size_conditions: Sequence[Any] = (),
        const_values: Mapping[str, Any] | None = None,
        static_inputs: frozenset[str] = frozenset(),
        lib: Any = None,
        entry_check_artifact: EntryCheckArtifact | None = None,
        size_scalar_user_params: Sequence[str] = (),
        buf_c_arg_positions: Sequence[int] = (),
        max_layout_entries: int = 64,
    ) -> None:
        import numpy as np

        self.name = name
        self.user_param_names = tuple(user_param_names)
        self.buffer_names = tuple(buffer_names)
        self.term_params = dict(term_params)
        self.written_names = frozenset(written_names)
        self.contract = contract
        self.check_contract = bool(check_contract)
        self.size_conditions = tuple(size_conditions)
        self.const_values = dict(const_values or {})
        self.static_inputs = frozenset(static_inputs)
        self._lib = lib
        self.entry_check_artifact = entry_check_artifact
        self.size_scalar_user_params = frozenset(size_scalar_user_params)
        self._buf_c_arg_positions = tuple(buf_c_arg_positions)
        self.written_indices = tuple(
            i for i, nm in enumerate(self.buffer_names) if nm in self.written_names
        )

        # Explicit 4-class split (Section 4.1)
        once_set = (
            frozenset(getattr(contract, "once", ()))
            if contract is not None
            else self.static_inputs
        )
        self.once_names = once_set | self.static_inputs
        self.check_split = classify_contract_checks(
            self.term_params,
            self.written_names,
            size_conditions=self.size_conditions,
            const_values=self.const_values,
            static_inputs=self.once_names,
            check_contract=self.check_contract,
        )

        # Bounded, thread-safe LRU layout table (zero user-array refs!)
        self.layout_table = LayoutTable(max_entries=max_layout_entries)
        self._last_entry: LayoutEntry | None = None
        self._slot_entries: dict[int, LayoutEntry] = {}

        # Compiled C entry-check & trampoline addresses
        self._ec_ctypes_fn = _bind_entry_check_ctypes(lib, entry_check_artifact)
        self._entry_check_addr = (
            _symbol_addr(lib, entry_check_artifact.check_fn_name)
            if entry_check_artifact is not None
            else 0
        )
        self._trampoline_addr = (
            _symbol_addr(lib, entry_check_artifact.trampoline_fn_name)
            if entry_check_artifact is not None
            else 0
        )

        # Value-checked parameter tracking
        self._active_value_params = self.check_split.value_checked_params
        self._has_active_value_checks = self.check_split.has_active_value_checks
        self._has_once_value_checks = bool(
            self.contract is not None
            and any(self.contract.properties(nm) for nm in self.once_names)
        )

        # Optional CPython Py_buffer FastPlan accelerator
        self._fast_mod = load_fast_dispatch_module()
        self._fast_plan: Any = None
        self._key_scalar_order: tuple[str, ...] = ()
        self._init_fast_plan(np.ndarray)

    def _init_fast_plan(self, ndarray_type: Any) -> None:
        if (
            self._fast_mod is None
            or self._trampoline_addr == 0
            or self.entry_check_artifact is None
        ):
            return
        art = self.entry_check_artifact
        # Only build C FastPlan when all user params map cleanly to buffer/scalar kinds
        if len(art.buffer_names) > 64 or len(self.buffer_names) != len(
            art.buffer_names
        ):
            return
        # If there are `once` value-checked arrays, we must verify their live buffer
        # tokens before skipping value checks, so keep C FastPlan disabled for those
        # or run via Python token check first (cleanly handled in try_fast_call!).
        has_slow_only = bool(art.has_slow_only_value_checks)

        buf_idx_map = {nm: i for i, nm in enumerate(art.buffer_names)}
        i64_idx_map = {nm: i for i, nm in enumerate(art.i64_scalar_names)}
        f64_idx_map = {nm: i for i, nm in enumerate(art.f64_scalar_names)}

        from loopty.ir.contract import integral_sort, truth_sort
        from loopty.ir.term import ArrType

        if any(
            isinstance(typ, ArrType) and any(typ.ragged)
            for typ in self.term_params.values()
        ):
            return

        param_specs: list[tuple[str, int, int, int]] = []
        key_scalars: list[str] = []

        for pname in self.user_param_names:
            if pname in buf_idx_map:
                # PKIND_BUF = 0
                param_specs.append((pname, 0, buf_idx_map[pname], -1))
                continue
            typ = self.term_params.get(pname)
            if isinstance(typ, ArrType):
                # User param not in C buffers (e.g. unused array) -> slow path
                return
            if pname in f64_idx_map and not integral_sort(typ) and not truth_sort(typ):
                # PKIND_F64_VAL = 2 (Real scalar: value does NOT invalidate layout!)
                param_specs.append((pname, 2, f64_idx_map[pname], -1))
            elif f"{pname}__re" in f64_idx_map:
                # PKIND_CPX_VAL = 3 (Complex scalar)
                param_specs.append((pname, 3, f64_idx_map[f"{pname}__re"], -1))
            elif pname in i64_idx_map or pname in self.size_scalar_user_params:
                # PKIND_I64_KEY = 1 (size/int/Fin/Bool scalar in layout key)
                kidx = len(key_scalars)
                key_scalars.append(pname)
                tidx = i64_idx_map.get(pname, -1)
                param_specs.append((pname, 1, tidx, kidx))
            else:
                # Unknown scalar (Const/unused) -> conservative slow fallback
                return

        if len(key_scalars) > 64:
            return
        wmask = 0
        for idx in self.written_indices:
            wmask |= 1 << idx

        has_val_in_c = (
            1 if (self._has_active_value_checks and self.check_contract) else 0
        )
        if has_val_in_c and self._entry_check_addr == 0:
            return

        self._key_scalar_order = tuple(key_scalars)
        try:
            self._fast_plan = self._fast_mod.FastPlan(
                self._trampoline_addr,
                self._entry_check_addr,
                wmask,
                has_val_in_c,
                1 if has_slow_only else 0,
                ndarray_type,
                len(art.buffer_names),
                len(key_scalars),
                len(art.i64_scalar_names),
                len(art.f64_scalar_names),
                tuple(param_specs),
                self.layout_table.max_entries,
            )
        except Exception:  # noqa: BLE001
            self._fast_plan = None

    def report(self) -> dict[str, Any]:
        """Return diagnostic report of checks, classes, and cache statistics."""
        return {
            "kernel": self.name,
            "checks": self.check_split.report(),
            "layout_table": {
                "max_entries": self.layout_table.max_entries,
                "size": len(self.layout_table),
                "hits": self.layout_table.hits,
                "misses": self.layout_table.misses,
            },
            "compiled_entry_check": self._entry_check_addr != 0,
            "fast_dispatch": self._fast_plan is not None,
        }

    def _record_value_check_runs(self) -> None:
        if self.contract is None:
            return
        for pname in self._active_value_params:
            if self.contract.properties(pname):
                self.contract.runs[pname] += 1

    def register_fast_layout(
        self,
        entry: LayoutEntry,
        sample_buffers: Sequence[Any],
        key_scalar_vals: Sequence[int],
        dummy_ptrs: Sequence[int],
    ) -> None:
        """Register a validated direct-buffer layout into C ``FastPlan``."""
        if self._fast_plan is None or not entry.direct_buffers_ok:
            return
        if self.const_values:
            return
        slot_id = self._fast_plan.register_layout(
            sample_buffers,
            tuple(int(v) for v in key_scalar_vals),
            entry.i64_base,
            entry.f64_base,
            tuple(int(p) for p in dummy_ptrs),
            entry.ec_sizes,
        )
        if isinstance(slot_id, int) and slot_id >= 0:
            self._slot_entries[slot_id] = entry

    def try_fast_call(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> int:
        """Attempt the C ``Py_buffer`` fast path.

        Returns:
        - ``>= 0``: HIT and executed! Value is the slot id.
        - ``FAST_DISPATCH_MISS (-1)``: cache miss -> run Python path.
        - ``FAST_DISPATCH_POSSIBLE_OVERLAP (-2)``: bounding ranges intersected.
        - ``<= FAST_DISPATCH_EC_BASE (-100)``: compiled entry check failed with
          code ``-(ret - FAST_DISPATCH_EC_BASE)``.
        """
        if self._fast_plan is None or self._has_once_value_checks:
            return FAST_DISPATCH_MISS
        if CONTRACT_SINK.get() is not None:
            return FAST_DISPATCH_MISS
        if kwargs:
            ret = int(self._fast_plan.try_call(*args, **kwargs))
        else:
            ret = int(self._fast_plan.try_call(*args))
        if ret >= 0:
            self.layout_table.hits += 1
            entry = self._slot_entries.get(ret)
            if entry is not None:
                self._last_entry = entry
            if self._has_active_value_checks:
                self._record_value_check_runs()
        return ret
