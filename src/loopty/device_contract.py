"""The argument contract of a compiled call, checked where its arrays are.

A compiled call (:mod:`loopty.compiled`) takes its arrays where they already
are: numpy arrays for a C schedule, device arrays for an OpenCL one. They owe
the term what every call's arguments owe it (:mod:`loopty.contract`), and they
are checked where they are, so that no device array is copied to the host to
be checked:

* an element of an index array, ``Fin[m]`` or ``Nat``, lies in its range: one
  reduction counts the elements outside bounds evaluated from the sizes on the
  host. An integral sort needs an integral dtype on the device, and a float
  array is refused by its dtype, where the host reads every value and accepts
  whole numbers;
* an element of ``Bool`` is 0 or 1: one reduction;
* ``Distinct[Fin[m]]``: each element adds one, atomically, to its cell of a
  zeroed buffer of ``m`` counts, and one reduction takes their maximum, so the
  check is linear on the device where the host sorts;
* the rows of a :class:`~loopty.compiled.Rows`: its offsets start at 0, never
  decrease, end at the number of values, and give each row the length the
  counts array of its type holds, all in one reduction; two ragged arguments of
  one family, and an offsets argument passed beside one, hold the same offsets,
  one reduction each where they are not one buffer;
* two arguments share no storage where the kernel writes either, read off the
  extents of their buffers on the host;
* scalars and sizes are checked on the host, as for every call. The checks
  that read shapes alone are the host's own function,
  :func:`loopty.contract.shape_checks`, which reads a device array's and a
  :class:`~loopty.compiled.Rows`' extents without their values, so a check
  added there reaches every compiled call too.

Only counts come back, one number per check, all read after a single wait.
The messages are the host checks' own (:func:`loopty.contract.outside_message`
and its neighbours, :mod:`loopty.arr`'s for offsets), and building one reads
back the few values it names, on a call that is refused and on no other.

A C call's arrays are numpy arrays, and the host checks run on them as they
are (:func:`loopty.contract.check_arguments`), a :class:`Rows` as the ragged
:class:`~loopty.arr.Arr` over the same buffers.

:meth:`loopty.compiled.Compiled.checking_once` names arguments to check on
the first call that passes a buffer, and to assume unchanged on the calls
after that pass the same one: a tree built once and applied many times is
checked once. What a check reads is remembered by identity, with the bounds
it was checked against; a new array, a new companion (the counts array, an
offsets array) or new bounds is checked again. The row
:meth:`~loopty.compiled.Compiled.facts` gives such an argument says that
it is assumed.

The checks on a device are plain pyopencl reductions and elementwise kernels,
not loopty kernels, so that what checks a kernel's arguments is not itself
something loopty compiled.
"""

from __future__ import annotations

import itertools
import os
import threading
import warnings
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

import loopty.contract
from loopty.arr import (
    DECREASING_OFFSETS,
    Arr,
    offsets_end_message,
    offsets_start_message,
)
from loopty.compiled import Rows, on_a_device
from loopty.contract import (
    INDEX_RANGE,
    _base_sort,
    _index_sort,
    _integral_range_message,
    axis_extents,
    counts_family,
    counts_message,
    disjoint_arguments,
    distinct_message,
    element_bound,
    element_types,
    explicit_offsets_message,
    family_message,
    integral_sort,
    no_tables,
    outside_message,
    ragged_arguments,
    resolve_sizes,
    scalar_parameters,
    shared_storage_message,
    truth_message,
    truth_sort,
    writeable_outputs,
)
from loopty.cost_model import PerformanceWarning
from loopty.term import ArrType

__all__ = [
    "CallContract",
    "PerformanceWarning",
    "integral_dtype_message",
    "invalidate_checked",
    "offsets_shared_message",
]


#: Number of full device contract checks on the same live buffer before warning.
_REPEATED_CHECK_THRESHOLD = 3


def _perf_warnings_disabled() -> bool:
    val = os.environ.get("LOOPTY_NO_PERF_WARNINGS", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def integral_dtype_message(name: str, dtype: Any, sort: Any) -> str:
    """The refusal of an array of an integral sort stored as floats on a device.

    The host reads such an array value by value and accepts whole numbers
    (:func:`loopty.contract._not_an_integer`); on the device the values stay
    where they are, and the dtype is what is asked.
    """
    return (
        f"the argument {name} holds {np.dtype(dtype)}, and its elements are "
        f"values of {sort}, which are whole numbers. A compiled call reads "
        f"{name} where it is and does not convert it, so an index array is "
        "passed as integers: an array of the dtype the kernel reads it as"
    )


def offsets_shared_message(name: str, owner: str) -> str:
    """The refusal of a written argument that shares storage with a row layout."""
    return (
        f"the argument {name} shares storage with the offsets of the ragged "
        f"argument {owner}, and the kernel writes {name}: a write would move "
        f"the rows of {owner} while they are read. Pass separate arrays"
    )


#: Global lock protecting the buffer-keyed checking_once proof caches.
_CHECK_CACHE_LOCK = threading.RLock()

#: Global lock protecting the per-context OpenCL check-kernel cache.
_KERNELS_LOCK = threading.RLock()

#: Cap on distinct view/check proofs stored per live buffer token.
_MAX_PROOFS_PER_BUFFER = 256

_TOKEN_IDS = itertools.count(1)


class _BufferToken:
    """Weakly-keyable identity token bound to a single live buffer object.

    Attached to ``pyopencl.Buffer.__dict__`` (or tracked via a weakref callback
    for ``np.ndarray``) so cached ``checking_once`` proofs auto-evict when the
    buffer is garbage collected and can never collide with a recycled ``cl_mem``
    pointer.
    """

    __slots__ = ("invalidated", "mem_ptr", "parent_ptr", "uid", "__weakref__")

    def __init__(
        self,
        uid: int,
        *,
        mem_ptr: int | None = None,
        parent_ptr: int | None = None,
    ) -> None:
        self.uid = uid
        self.mem_ptr = mem_ptr
        self.parent_ptr = parent_ptr
        self.invalidated = False


#: Weakly-keyed proof store: ``_BufferToken -> set[proof_signature]``.
#: Never keyed by raw ``int_ptr`` alone; freeing the live buffer drops its
#: ``_BufferToken`` and evicts all cached proofs immediately.
_BUFFER_PROOF_CACHE: weakref.WeakKeyDictionary[_BufferToken, set[tuple[Any, ...]]] = (
    weakref.WeakKeyDictionary()
)

#: Weak set of live device buffer tokens, used only by ``invalidate_checked``
#: so invalidating a parent buffer also invalidates derived sub-buffers.
_LIVE_DEVICE_TOKENS: weakref.WeakSet[_BufferToken] = weakref.WeakSet()

#: Weakly-evicted uncached device check counts and one-time warning flags.
_DEVICE_CHECK_COUNTS: weakref.WeakKeyDictionary[_BufferToken, dict[str, int]] = (
    weakref.WeakKeyDictionary()
)
_DEVICE_CHECK_WARNED: weakref.WeakKeyDictionary[_BufferToken, set[str]] = (
    weakref.WeakKeyDictionary()
)

#: Weakly-evicted token table for NumPy arrays (weakrefable, unhashable).
_HOST_BUFFER_TOKENS: dict[int, tuple[weakref.ref[Any], _BufferToken]] = {}


def _owner_of(array: Any) -> Any:
    """Return the underlying live buffer owner of ``array``."""
    if on_a_device(array):
        base = getattr(array, "base_data", None)
        return base if base is not None else array
    if isinstance(array, np.ndarray):
        return array.base if isinstance(array.base, np.ndarray) else array
    return array


def _token_for_owner(owner: Any, *, create: bool = True) -> _BufferToken | None:
    """Return the live :class:`_BufferToken` for ``owner`` (caller holds lock)."""
    if isinstance(owner, np.ndarray):
        oid = id(owner)
        entry = _HOST_BUFFER_TOKENS.get(oid)
        if entry is not None:
            ref, tok = entry
            if ref() is owner and not tok.invalidated:
                return tok
            _HOST_BUFFER_TOKENS.pop(oid, None)
        if not create:
            return None
        tok = _BufferToken(next(_TOKEN_IDS))

        def _evict_host(
            _dead_ref: Any,
            _oid: int = oid,
            _tok: _BufferToken = tok,
        ) -> None:
            with _CHECK_CACHE_LOCK:
                cur = _HOST_BUFFER_TOKENS.get(_oid)
                if cur is not None and cur[1] is _tok:
                    _HOST_BUFFER_TOKENS.pop(_oid, None)

        ref = weakref.ref(owner, _evict_host)
        _HOST_BUFFER_TOKENS[oid] = (ref, tok)
        return tok

    tok = getattr(owner, "_loopty_check_token", None)
    if isinstance(tok, _BufferToken) and not tok.invalidated:
        return tok
    if not create:
        return None
    mem_ptr = getattr(owner, "int_ptr", None)
    parent = getattr(owner, "associated_memobject", None)
    parent_ptr = getattr(parent, "int_ptr", None) if parent is not None else None
    tok = _BufferToken(next(_TOKEN_IDS), mem_ptr=mem_ptr, parent_ptr=parent_ptr)
    try:
        setattr(owner, "_loopty_check_token", tok)
    except (AttributeError, TypeError):
        return None
    if mem_ptr is not None:
        _LIVE_DEVICE_TOKENS.add(tok)
    return tok


def _view_signature(array: Any) -> tuple[Any, ...]:
    """Pointer-free view descriptor ``(kind, offset, shape, strides, dtype_str)``."""
    if on_a_device(array):
        return (
            "dev",
            int(getattr(array, "offset", 0)),
            tuple(int(s) for s in array.shape),
            tuple(int(s) for s in array.strides),
            np.dtype(array.dtype).str,
        )
    if isinstance(array, np.ndarray):
        owner = array.base if isinstance(array.base, np.ndarray) else array
        rel_offset = (
            array.__array_interface__["data"][0]
            - owner.__array_interface__["data"][0]
        )
        return (
            "host",
            rel_offset,
            tuple(int(s) for s in array.shape),
            tuple(int(s) for s in array.strides),
            array.dtype.str,
        )
    return ("obj", type(array).__qualname__)


def invalidate_checked(arr_or_buf: Any) -> None:
    """Clear cached ``checking_once`` proofs for a buffer, array, or :class:`Rows`.

    Call this after mutating a ``checking_once`` device buffer or array in place
    so the next call re-verifies its contract.
    """
    if arr_or_buf is None:
        return
    if isinstance(arr_or_buf, Rows):
        invalidate_checked(arr_or_buf.values)
        invalidate_checked(arr_or_buf.offsets)
        return
    if isinstance(arr_or_buf, Arr):
        invalidate_checked(arr_or_buf.numpy())
        if arr_or_buf.is_ragged:
            invalidate_checked(arr_or_buf.offsets)
        return
    owner = _owner_of(arr_or_buf)
    with _CHECK_CACHE_LOCK:
        if isinstance(owner, np.ndarray):
            oid = id(owner)
            entry = _HOST_BUFFER_TOKENS.pop(oid, None)
            if entry is not None:
                _ref, tok = entry
                tok.invalidated = True
                _BUFFER_PROOF_CACHE.pop(tok, None)
            return
        tok = getattr(owner, "_loopty_check_token", None)
        if isinstance(tok, _BufferToken):
            tok.invalidated = True
            _BUFFER_PROOF_CACHE.pop(tok, None)
            try:
                delattr(owner, "_loopty_check_token")
            except (AttributeError, TypeError):
                pass
        ptr = getattr(owner, "int_ptr", None)
        if ptr is not None:
            for live_tok in list(_LIVE_DEVICE_TOKENS):
                if live_tok.mem_ptr == ptr or live_tok.parent_ptr == ptr:
                    live_tok.invalidated = True
                    _BUFFER_PROOF_CACHE.pop(live_tok, None)


def _properties(typ: Any, family_given: bool) -> list[str]:
    """What the contract checks of the values of an argument of type ``typ``."""
    if not isinstance(typ, ArrType):
        return []
    found: list[str] = []
    if any(typ.ragged):
        found.append("rows laid out by its offsets")
        family = counts_family(typ)
        if family is not None and family_given:
            found.append(f"rows as long as {family} says")
    sort = typ.dtype
    from loopty.idx import Distinct

    if isinstance(_base_sort(sort), Distinct):
        found.append("in bounds, distinct")
    elif _index_sort(sort):
        found.append("in bounds")
    elif getattr(_base_sort(sort), "name", None) == "Nat":
        found.append("non-negative")
    elif truth_sort(sort):
        found.append("truth values (0 or 1)")
    return found


class CallContract:
    """The argument contract of one compiled call, checked where the arrays are.

    Made by :class:`loopty.compiled.Compiled` and handed to
    :func:`loopty.contract.check_arguments` as ``checks``. ``queue`` is the
    call's (``None`` for a C call); ``once`` names the arguments
    :meth:`~loopty.compiled.Compiled.checking_once` checks on first use of a
    buffer. ``wait_for`` is set by the call for the length of one check, the
    events the device checks wait for. :attr:`runs` counts, by argument,
    the calls that checked its values.
    """

    def __init__(
        self,
        types: Mapping[str, Any],
        queue: Any = None,
        once: Iterable[str] = (),
        wide_indices: Iterable[str] = (),
    ) -> None:
        self.types = dict(types)
        self.queue = queue
        self.once = frozenset(once)
        self.wide_indices = frozenset(wide_indices)
        self.wait_for: Any = None
        #: By argument, how many calls checked its values.
        self.runs: Counter[str] = Counter()

    def checking_once(self, names: Iterable[str]) -> CallContract:
        """A contract like this one that checks ``names`` once per buffer."""
        return CallContract(
            self.types, self.queue, self.once | frozenset(names), self.wide_indices
        )

    def for_call(
        self,
        *,
        queue: Any = None,
        wait_for: Any = None,
        wide_indices: Iterable[str] | None = None,
    ) -> CallContract:
        """A per-call view binding ``queue``, ``wait_for``, and ``wide_indices``."""
        view = CallContract.__new__(CallContract)
        view.types = self.types
        view.queue = queue if queue is not None else self.queue
        view.once = self.once
        view.wide_indices = (
            self.wide_indices if wide_indices is None else frozenset(wide_indices)
        )
        view.wait_for = wait_for
        view.runs = self.runs
        return view

    # {{{ what is checked, in words

    def properties(self, name: str) -> list[str]:
        """What is checked of ``name``'s values, in words; empty for none."""
        typ = self.types.get(name)
        family = counts_family(typ) if isinstance(typ, ArrType) else None
        return _properties(typ, family is not None and family in self.types)

    # }}}

    # {{{ once per buffer

    def _proof_inputs(
        self,
        name: str,
        supplied: Mapping[str, Any],
        offsets_args: Mapping[str, str],
        deferred: set[str],
        sizes: Mapping[str, int],
        extents: tuple[tuple[Any, int], ...],
        device: bool,
    ) -> tuple[Any, list[tuple[str, Any]], tuple[Any, ...]] | None:
        """Return ``(primary, companions, check_signature)`` for ``name``."""
        from loopty.idx import Distinct

        value = supplied.get(name)
        typ = self.types[name]
        companions: list[tuple[str, Any]] = []
        if isinstance(value, Rows):
            primary = value.values
            companions.append(("offsets", value.offsets))
        elif isinstance(value, Arr):
            primary = value.numpy()
            if value.is_ragged:
                companions.append(("offsets", value.offsets))
        else:
            primary = value
        if not (isinstance(primary, np.ndarray) or on_a_device(primary)):
            return None

        family = counts_family(typ)
        with_counts = False
        if family is not None and family in supplied and family not in deferred:
            cnt = supplied[family]
            if (device and on_a_device(cnt)) or (
                not device and isinstance(cnt, np.ndarray)
            ):
                companions.append(("counts", cnt))
                with_counts = True
        explicit = offsets_args.get(name)
        if explicit is not None and explicit in supplied:
            exp_arr = supplied[explicit]
            if isinstance(exp_arr, np.ndarray) or on_a_device(exp_arr):
                companions.append(("explicit_offsets", exp_arr))
        if family is not None:
            sibling_offsets: list[Any] = []
            for member, member_type in self.types.items():
                if member == name or not isinstance(member_type, ArrType):
                    continue
                if counts_family(member_type) == family:
                    sibling = supplied.get(member)
                    if isinstance(sibling, Rows):
                        sibling_offsets.append(sibling.offsets)
                    elif isinstance(sibling, Arr) and sibling.is_ragged:
                        sibling_offsets.append(sibling.offsets)
            for sib in sibling_offsets:
                companions.append(("sibling_offsets", sib))

        sort = typ.dtype
        dtype = np.dtype(primary.dtype)
        is_truth = truth_sort(sort) and dtype.kind != "b"
        is_integral = integral_sort(sort)
        bounds = element_bound(typ, sizes, extents) if is_integral else None
        is_distinct = (
            isinstance(_base_sort(sort), Distinct) if is_integral else False
        )
        is_32bit_index = (
            _index_sort(sort)
            and (
                dtype.itemsize * 8 > 32
                or (dtype.kind == "u" and dtype.itemsize * 8 >= 32)
            )
            and name not in self.wide_indices
            if is_integral
            else False
        )
        is_ragged = any(typ.ragged)
        check_sig = (
            is_ragged,
            with_counts,
            is_truth,
            is_integral,
            bounds,
            is_distinct,
            is_32bit_index,
        )
        return primary, companions, check_sig

    def _assumed(
        self,
        supplied: Mapping[str, Any],
        offsets_args: Mapping[str, str],
        deferred_counts: Iterable[str],
        sizes: Mapping[str, int],
        extents: tuple[tuple[Any, int], ...],
        device: bool,
    ) -> tuple[frozenset[str], dict[str, tuple[_BufferToken, tuple[Any, ...]]]]:
        """The ``once`` arguments already proven for these live buffers.

        Returns the names whose checks are assumed on this call, and the
        ``(token, proof_signature)`` of every ``once`` argument passed, to
        record in :data:`_BUFFER_PROOF_CACHE` once the call's checks pass.
        """
        if not self.once:
            return frozenset(), {}
        deferred = set(deferred_counts)
        assumed: set[str] = set()
        keys: dict[str, tuple[_BufferToken, tuple[Any, ...]]] = {}
        with _CHECK_CACHE_LOCK:
            for name in self.once:
                if (
                    not isinstance(self.types.get(name), ArrType)
                    or name not in supplied
                ):
                    continue
                inputs = self._proof_inputs(
                    name, supplied, offsets_args, deferred, sizes, extents, device
                )
                if inputs is None:
                    continue
                primary, companions, check_sig = inputs
                primary_tok = _token_for_owner(_owner_of(primary), create=True)
                if primary_tok is None:
                    continue
                primary_view = _view_signature(primary)
                comp_sigs: list[tuple[Any, ...]] = []
                valid = True
                for tag, comp_arr in companions:
                    ctok = _token_for_owner(_owner_of(comp_arr), create=True)
                    if ctok is None:
                        valid = False
                        break
                    comp_sigs.append((tag, ctok.uid, _view_signature(comp_arr)))
                if not valid:
                    continue
                # Deduplicate sibling offset entries in deterministic order
                fixed_comps = [c for c in comp_sigs if c[0] != "sibling_offsets"]
                sib_comps = sorted(
                    {c for c in comp_sigs if c[0] == "sibling_offsets"}
                )
                proof_sig = (primary_view, tuple(fixed_comps + sib_comps), check_sig)
                keys[name] = (primary_tok, proof_sig)
                proofs = _BUFFER_PROOF_CACHE.get(primary_tok)
                if proofs is not None and proof_sig in proofs:
                    assumed.add(name)
        return frozenset(assumed), keys

    def _remember(
        self, keys: Mapping[str, tuple[_BufferToken, tuple[Any, ...]]]
    ) -> None:
        if not keys:
            return
        with _CHECK_CACHE_LOCK:
            for tok, proof_sig in keys.values():
                if tok.invalidated:
                    continue
                proofs = _BUFFER_PROOF_CACHE.get(tok)
                if proofs is None:
                    proofs = set()
                    _BUFFER_PROOF_CACHE[tok] = proofs
                elif len(proofs) >= _MAX_PROOFS_PER_BUFFER:
                    proofs.clear()
                proofs.add(proof_sig)

    # }}}

    def check(
        self,
        types: Mapping[str, Any],
        supplied: Mapping[str, Any],
        offsets_args: Mapping[str, str] | None,
        written: Iterable[str] | None,
        deferred_counts: Iterable[str] = (),
        *,
        queue: Any = None,
        wait_for: Any = None,
    ) -> None:
        """Check ``supplied`` against ``types`` where the arrays are; raise if not."""
        offsets_args = dict(offsets_args or {})
        written = None if written is None else tuple(written)
        no_tables(supplied)
        sizes = resolve_sizes(types, supplied)
        extents = axis_extents(types, supplied)
        device = any(
            on_a_device(value.values if isinstance(value, Rows) else value)
            for value in supplied.values()
        )
        assumed, keys = self._assumed(
            supplied, offsets_args, deferred_counts, sizes, extents, device
        )
        checked = [
            name
            for name, typ in types.items()
            if isinstance(typ, ArrType) and name in supplied and name not in assumed
        ]
        if device:
            effective_queue = queue if queue is not None else self.queue
            effective_wait = wait_for if wait_for is not None else self.wait_for
            _on_the_device(
                self, types, supplied, offsets_args, written, deferred_counts,
                assumed, sizes, extents,
                queue=effective_queue, wait_for=effective_wait,
                wide_indices=self.wide_indices,
            )
        else:
            _on_the_host(
                types, supplied, offsets_args, written, deferred_counts,
                assumed, sizes, extents,
                wide_indices=self.wide_indices,
            )
        repeated_warnings: list[tuple[str, int]] = []
        with _CHECK_CACHE_LOCK:
            checked_valued: list[str] = []
            for name in checked:
                if self.properties(name):
                    self.runs[name] += 1
                    checked_valued.append(name)
            if device and checked_valued and not _perf_warnings_disabled():
                for name in checked_valued:
                    if name in self.once:
                        continue
                    val = supplied.get(name)
                    if isinstance(val, Rows):
                        arr = (
                            val.values
                            if getattr(val.values, "base_data", None) is not None
                            else val.offsets
                        )
                    else:
                        arr = val
                    if not on_a_device(arr):
                        continue
                    tok = _token_for_owner(_owner_of(arr), create=True)
                    if tok is None:
                        continue
                    counts = _DEVICE_CHECK_COUNTS.get(tok)
                    if counts is None:
                        counts = {}
                        _DEVICE_CHECK_COUNTS[tok] = counts
                    count = counts.get(name, 0) + 1
                    counts[name] = count
                    if count > _REPEATED_CHECK_THRESHOLD:
                        warned = _DEVICE_CHECK_WARNED.get(tok)
                        if warned is None:
                            warned = set()
                            _DEVICE_CHECK_WARNED[tok] = warned
                        if name not in warned:
                            warned.add(name)
                            repeated_warnings.append((name, count))
        for name, count in repeated_warnings:
            warnings.warn(
                PerformanceWarning(
                    f"OpenCL argument {name!r} (same device buffer checked {count} "
                    "times without checking_once) is running a full device contract "
                    "check and blocking host readback on every launch. Pass "
                    f"checking_once=({name!r},) to launch(...) or call "
                    f"compiled.checking_once({name!r}) if this buffer is static "
                    "between launches (call loopty.invalidate_checked(buf) after "
                    "in-place mutations). Set LOOPTY_NO_PERF_WARNINGS=1 to silence."
                ),
                stacklevel=4,
            )
        from loopty.hooks import CONTRACT_SINK

        sink = CONTRACT_SINK.get()
        if sink is not None:
            unchecked_valued = [name for name in assumed if self.properties(name)]
            sink["checked_args"] = tuple(checked_valued)
            sink["unchecked_args"] = tuple(sorted(unchecked_valued))
        self._remember(keys)


# {{{ the host, for a C call


def _host_view(value: Any) -> Any:
    """A :class:`Rows` of numpy arrays as the ragged :class:`Arr` over them."""
    if isinstance(value, Rows):
        return Arr(value.values, value.offsets)
    return value


def _on_the_host(
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    offsets_args: Mapping[str, str],
    written: tuple[str, ...] | None,
    deferred_counts: Iterable[str],
    assumed: frozenset[str],
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...],
    *,
    wide_indices: frozenset[str] = frozenset(),
) -> None:
    """:func:`loopty.contract.check_arguments`' checks of a C call's numpy arrays.

    An argument ``assumed`` is left out of the checks of values; one of its
    family stays in the comparison of offsets wherever another member is
    checked.
    """
    buffers = {
        name: value.values if isinstance(value, Rows) else value
        for name, value in supplied.items()
    }
    disjoint_arguments(buffers, written)
    _offsets_unshared(supplied, written, np.shares_memory)
    families: dict[str, set[str]] = {}
    for name, typ in types.items():
        if isinstance(typ, ArrType) and (family := counts_family(typ)) is not None:
            families.setdefault(family, set()).add(name)
    ragged = {
        name: typ
        for name, typ in types.items()
        if name not in assumed
        or any(name in members and members - assumed for members in families.values())
    }
    view = {
        name: _host_view(value) if name in ragged else value
        for name, value in supplied.items()
    }
    ragged_arguments(ragged, view, offsets_args, deferred_counts)
    # the host's own shape checks, so that a compiled call makes every one
    loopty.contract.shape_checks(types, supplied, sizes)
    elem_types = {name: typ for name, typ in types.items() if name not in assumed}
    if wide_indices:
        element_types(elem_types, view, sizes, extents, wide_indices=wide_indices)
    else:
        element_types(elem_types, view, sizes, extents)
    scalar_parameters(types, supplied, sizes, extents)
    if written is not None:
        writeable_outputs(types, buffers, written)


def _offsets_unshared(
    supplied: Mapping[str, Any],
    written: tuple[str, ...] | None,
    overlap: Callable[[Any, Any], bool],
) -> None:
    """Refuse a written argument whose storage is some ragged argument's offsets."""
    offsets = [
        (owner, value.offsets)
        for owner, value in supplied.items()
        if isinstance(value, Rows)
    ]
    if not offsets:
        return
    for name, value in supplied.items():
        if written is not None and name not in written:
            continue
        buffer = value.values if isinstance(value, Rows) else value
        if not (isinstance(buffer, np.ndarray) or on_a_device(buffer)):
            continue
        if not getattr(buffer, "size", 0):
            continue
        for owner, rows in offsets:
            if rows is buffer or not getattr(rows, "size", 0):
                continue
            if overlap(buffer, rows):
                raise ValueError(offsets_shared_message(name, owner))


# }}}


# {{{ the device, for an OpenCL call


def _extent(array: Any) -> tuple[Any, int, int] | None:
    """``(buffer, low, high)`` in bytes of a device array; ``None`` if empty.

    Computes the true byte span across positive and negative strides::

        low  = offset + sum(min(0, s * (n - 1)))
        high = offset + sum(max(0, s * (n - 1))) + itemsize
    """
    base = getattr(array, "base_data", None)
    if base is None or not array.nbytes:
        return None
    offset = int(getattr(array, "offset", 0))
    parent = getattr(base, "associated_memobject", None)
    if parent is not None:
        offset += int(getattr(base, "offset", 0))
        base = parent
    shape = tuple(int(s) for s in array.shape)
    strides = tuple(int(s) for s in array.strides)
    itemsize = int(np.dtype(array.dtype).itemsize)
    low = offset + sum(
        min(0, s * (n - 1)) for s, n in zip(strides, shape, strict=True)
    )
    high = (
        offset
        + sum(max(0, s * (n - 1)) for s, n in zip(strides, shape, strict=True))
        + itemsize
    )
    return getattr(base, "int_ptr", id(base)), low, high


def _device_overlap(left: Any, right: Any) -> bool:
    """Whether two device arrays share any byte of storage."""
    a, b = _extent(left), _extent(right)
    if a is None or b is None or a[0] != b[0]:
        return False
    return a[1] < b[2] and b[1] < a[2]


def _disjoint_on_device(
    supplied: Mapping[str, Any], written: tuple[str, ...] | None
) -> None:
    """:func:`loopty.contract.disjoint_arguments` of device arrays, in its words.

    Two parameters' buffers overlap when they are one OpenCL buffer and their
    byte ranges meet, which is read off each array's ``base_data``,
    ``offset`` and ``nbytes``; nothing is read from the device.
    """
    buffers = [
        (name, value.values if isinstance(value, Rows) else value)
        for name, value in supplied.items()
        if on_a_device(value.values if isinstance(value, Rows) else value)
    ]
    known = None if written is None else set(written)
    for position, (first, left) in enumerate(buffers):
        for second, right in buffers[position + 1 :]:
            if not _device_overlap(left, right):
                continue
            if known is not None and first not in known and second not in known:
                continue
            raise ValueError(shared_storage_message(first, second))
    _offsets_unshared(supplied, written, _device_overlap)


class _Kernels:
    """The check kernels of one context, built on first use and kept weakly."""

    _made: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
        weakref.WeakKeyDictionary()
    )

    def __init__(self, context: Any) -> None:
        self._key_context = context
        ptr = getattr(context, "int_ptr", None)
        from_ptr = getattr(type(context), "from_int_ptr", None)
        self.context = (
            from_ptr(ptr, retain=True)
            if ptr is not None and callable(from_ptr)
            else context
        )

    def _bucket(self) -> dict[tuple[Any, ...], Any]:
        with _KERNELS_LOCK:
            bucket = self._made.get(self._key_context)
            if bucket is None:
                bucket = {}
                self._made[self._key_context] = bucket
            return bucket

    def _get(self, key: tuple[Any, ...], make: Callable[[], Any]) -> Any:
        with _KERNELS_LOCK:
            bucket = self._bucket()
            kernel = bucket.get(key)
            if kernel is None:
                kernel = make()
                bucket[key] = kernel
            return kernel

    def outside(self, dtype: np.dtype) -> Any:
        """Count the elements of ``x`` outside ``[lo, hi)`` (``hi`` when ``has_hi``)."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            elem = "(long) x[i]" if dtype.kind == "u" and dtype.itemsize < 8 else "x[i]"
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr=f"(({elem} < lo) || (has_hi && {elem} >= hi)) ? 1 : 0",
                arguments=(
                    f"__global const {dtype_to_ctype(dtype)} *x, long lo, long hi, "
                    "int has_hi"
                ),
            )

        return self._get(("outside", dtype), make)

    def first_outside(self, dtype: np.dtype) -> Any:
        """The least position of an element of ``x`` outside ``[lo, hi)``."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            elem = "(long) x[i]" if dtype.kind == "u" and dtype.itemsize < 8 else "x[i]"
            return ReductionKernel(
                self.context, np.int64, neutral="LONG_MAX", reduce_expr="min(a, b)",
                map_expr=(
                    f"(({elem} < lo) || (has_hi && {elem} >= hi))"
                    " ? (long) i : LONG_MAX"
                ),
                arguments=(
                    f"__global const {dtype_to_ctype(dtype)} *x, long lo, long hi, "
                    "int has_hi"
                ),
            )

        return self._get(("first_outside", dtype), make)

    def untruthful(self, dtype: np.dtype) -> Any:
        """Count the elements of ``x`` that are neither 0 nor 1."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="(x[i] != 0 && x[i] != 1) ? 1 : 0",
                arguments=f"__global const {dtype_to_ctype(dtype)} *x",
            )

        return self._get(("untruthful", dtype), make)

    def first_untruthful(self, dtype: np.dtype) -> Any:
        """The least position of an element of ``x`` neither 0 nor 1."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="LONG_MAX", reduce_expr="min(a, b)",
                map_expr="(x[i] != 0 && x[i] != 1) ? (long) i : LONG_MAX",
                arguments=f"__global const {dtype_to_ctype(dtype)} *x",
            )

        return self._get(("first_untruthful", dtype), make)

    def hits(self, dtype: np.dtype) -> Any:
        """Add one to ``hits[x[i]]`` for each element in ``[0, m)``, atomically."""
        from pyopencl.elementwise import ElementwiseKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            elem = "(long) x[i]" if dtype.kind == "u" and dtype.itemsize < 8 else "x[i]"
            return ElementwiseKernel(
                self.context,
                f"__global const {dtype_to_ctype(dtype)} *x, "
                "__global int *hits, long m",
                f"if ({elem} >= 0 && {elem} < m) atomic_inc(&hits[x[i]])",
                name="loopty_distinct_hits",
            )

        return self._get(("hits", dtype), make)

    def most_hits(self) -> Any:
        """The largest count in ``hits``."""
        from pyopencl.reduction import ReductionKernel

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int32, neutral="0", reduce_expr="max(a, b)",
                map_expr="hits[i]", arguments="__global const int *hits",
            )

        return self._get(("most_hits",), make)

    def first_repeated(self) -> Any:
        """The least index hit more than once."""
        from pyopencl.reduction import ReductionKernel

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="LONG_MAX", reduce_expr="min(a, b)",
                map_expr="hits[i] > 1 ? (long) i : LONG_MAX",
                arguments="__global const int *hits",
            )

        return self._get(("first_repeated",), make)

    def rows(self, offsets: np.dtype, counts: np.dtype) -> Any:
        """The ways the offsets ``off`` fail to lay out rows, as bits.

        1: ``off[0]`` is not 0; 2: an offset is less than the one before it;
        4: the last offset is not ``nvalues``; 8 (with ``with_counts``): a
        row's length is not its entry of ``cnt``.
        """
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int32, neutral="0", reduce_expr="a|b",
                map_expr=(
                    "((i == 0 && off[0] != 0) ? 1 : 0)"
                    " | ((i > 0 && off[i] < off[i - 1]) ? 2 : 0)"
                    " | ((i == nrows && off[i] != nvalues) ? 4 : 0)"
                    " | ((with_counts && i < nrows"
                    " && (long) (off[i + 1] - off[i]) != (long) cnt[i]) ? 8 : 0)"
                ),
                arguments=(
                    f"__global const {dtype_to_ctype(offsets)} *off, "
                    f"__global const {dtype_to_ctype(counts)} *cnt, "
                    "long nrows, long nvalues, int with_counts"
                ),
            )

        return self._get(("rows", offsets, counts), make)

    def differing(self, left: np.dtype, right: np.dtype) -> Any:
        """Count the positions at which ``a`` and ``b`` hold different numbers."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="((long) a[i] != (long) b[i]) ? 1 : 0",
                arguments=(
                    f"__global const {dtype_to_ctype(left)} *a, "
                    f"__global const {dtype_to_ctype(right)} *b"
                ),
            )

        return self._get(("differing", left, right), make)

    def starts_at_most(self, dtype: np.dtype) -> Any:
        """Count the offsets at most ``position``: one more than its row."""
        from pyopencl.reduction import ReductionKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b",
                map_expr="(off[i] <= position) ? 1 : 0",
                arguments=f"__global const {dtype_to_ctype(dtype)} *off, long position",
            )

        return self._get(("starts_at_most", dtype), make)

    def row_lengths(self, offsets: np.dtype, out: np.dtype) -> Any:
        """``lengths[i] = off[i + 1] - off[i]``."""
        from pyopencl.elementwise import ElementwiseKernel
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            return ElementwiseKernel(
                self.context,
                f"__global {dtype_to_ctype(out)} *lengths, "
                f"__global const {dtype_to_ctype(offsets)} *off",
                "lengths[i] = off[i + 1] - off[i]",
                name="loopty_row_lengths",
            )

        return self._get(("row_lengths", offsets, out), make)

    def gather_strided(self, dtype: np.dtype, ndim: int) -> Any:
        """Copy an N-D strided or reversed device view into flat 1-D storage."""
        import pyopencl as cl
        from pyopencl.tools import dtype_to_ctype

        def make() -> Any:
            ctype = dtype_to_ctype(dtype)
            dim_args = ", ".join(f"long d{k}, long s{k}" for k in range(ndim))
            lines = [
                f"__kernel void loopty_gather_strided_{ndim}d(",
                f"    __global {ctype} *dst, __global const {ctype} *src,",
                f"    long n, long base_off, {dim_args}) {{",
                "    long i = (long) get_global_id(0);",
                "    if (i >= n) return;",
                "    long rem = i;",
                "    long idx = base_off;",
            ]
            for k in range(ndim - 1, 0, -1):
                lines.append(f"    long c{k} = rem % d{k};")
                lines.append(f"    rem /= d{k};")
                lines.append(f"    idx += c{k} * s{k};")
            lines.append("    idx += rem * s0;")
            lines.append("    dst[i] = src[idx];")
            lines.append("}")
            prg = cl.Program(self.context, "\n".join(lines)).build()
            knl = getattr(prg, f"loopty_gather_strided_{ndim}d")
            return knl

        return self._get(("gather_strided", dtype, ndim), make)


def _element(array: Any, position: int) -> Any:
    """One element of a device array, read back: what a message names."""
    return array[position : position + 1].get()[0]


def _host_copy(array: Any) -> np.ndarray:
    """A device array on the host, for a refusal that prints it whole."""
    return array.get() if on_a_device(array) else np.asarray(array)


def row_lengths(
    queue: Any, rows: Rows, dtype: np.dtype, *, wait_for: Any = None
) -> Any:
    """The length of each row of ``rows``, computed on its device, in ``dtype``."""
    import pyopencl.array as cla

    lengths = cla.empty(queue, rows.nrows, dtype)
    if rows.nrows:
        ev = _Kernels(queue.context).row_lengths(rows.offsets.dtype, np.dtype(dtype))(
            lengths, rows.offsets, queue=queue, wait_for=wait_for
        )
        lengths.add_event(ev)
    return lengths


class _Pending:
    """Checks enqueued on a device, read back together and judged in order."""

    def __init__(self, queue: Any, wait_for: Any) -> None:
        self.queue = queue
        self.wait_for = list(wait_for) if wait_for else None
        self.kernels = _Kernels(queue.context)
        self.stages: dict[str, list[tuple[Any, Callable[[Any], None]]]] = {
            "rows": [],
            "elements": [],
        }

    def add(self, stage: str, result: Any, judge: Callable[[Any], None]) -> None:
        self.stages[stage].append((result, judge))

    def judge(self, stage: str) -> None:
        for result, judge in self.stages[stage]:
            judge(result.get()[()] if hasattr(result, "get") else result)

    def reduce(self, kernel: Any, *args: Any, wait_for: Any = None) -> Any:
        effective = self.wait_for if wait_for is None else wait_for
        return kernel(*args, queue=self.queue, wait_for=effective)


def _flat(value: Any, pending: _Pending | None = None) -> tuple[Any, Any]:
    """The flat contiguous device array of elements, plus any gather event."""
    array = value.values if isinstance(value, Rows) else value
    if on_a_device(array) and not array.flags.c_contiguous:
        if pending is None:
            return array, None
        import pyopencl.array as cla

        dtype = np.dtype(array.dtype)
        itemsize = dtype.itemsize
        ndim = len(array.shape)
        n = int(array.size)
        dst = cla.empty(pending.queue, n, dtype)
        if not n:
            return dst, None
        base_off = int(getattr(array, "offset", 0)) // itemsize
        dim_args: list[Any] = []
        for dim, stride in zip(array.shape, array.strides, strict=True):
            dim_args.append(np.int64(int(dim)))
            dim_args.append(np.int64(int(stride) // itemsize))
        knl = pending.kernels.gather_strided(dtype, ndim)
        ev = knl(
            pending.queue,
            (n,),
            None,
            dst.data,
            array.base_data,
            np.int64(n),
            np.int64(base_off),
            *dim_args,
            wait_for=pending.wait_for,
        )
        return dst, ev
    return (array.reshape(-1) if len(array.shape) > 1 else array), None
def _cell(
    pending: _Pending, name: str, value: Any, position: int
) -> str:
    """``lst[3, 1]``: where in a device argument the flat ``position`` is.

    :func:`loopty.contract._cell_label` of a device array or a :class:`Rows`:
    the row of a ragged argument is counted on the device.
    """
    if isinstance(value, Rows):
        offsets = value.offsets
        count = pending.reduce(
            pending.kernels.starts_at_most(offsets.dtype), offsets, position
        )
        row = int(count.get()[()]) - 1
        return f"{name}[{row}, {position - int(_element(offsets, row))}]"
    shape = tuple(value.shape)
    if len(shape) > 1:
        index = ", ".join(str(int(k)) for k in np.unravel_index(position, shape))
        return f"{name}[{index}]"
    return f"{name}[{position}]"


def _check_rows(
    pending: _Pending,
    name: str,
    rows: Rows,
    family: str | None,
    counts: Any,
) -> None:
    """Enqueue the layout of ``rows``, and its agreement with ``counts`` if given."""
    nrows = rows.nrows
    nvalues = int(rows.values.shape[0])
    offsets = rows.offsets

    def counts_refusal() -> None:
        host = _host_copy(offsets)
        raise ValueError(
            counts_message(name, np.diff(host), family, _host_copy(counts).reshape(-1))
        )

    if counts is not None and tuple(counts.shape) != (nrows,):
        counts_refusal()
    with_counts = counts is not None
    result = pending.reduce(
        pending.kernels.rows(offsets.dtype, (counts if with_counts else offsets).dtype),
        offsets, counts if with_counts else offsets, nrows, nvalues, int(with_counts),
    )

    def judge(bits: Any) -> None:
        bits = int(bits)
        if bits & 2:
            raise ValueError(DECREASING_OFFSETS)
        if bits & 1:
            raise ValueError(offsets_start_message(int(_element(offsets, 0))))
        if bits & 4:
            last = int(_element(offsets, nrows))
            raise ValueError(offsets_end_message(last, nvalues))
        if bits & 8:
            counts_refusal()

    pending.add("rows", result, judge)


def _check_same(
    pending: _Pending,
    left: Any,
    right: Any,
    refusal: Callable[[], str],
) -> None:
    """Enqueue the comparison of two offsets arrays, unless they are one array."""
    if left is right or (
        _extent(left) is not None
        and _extent(left) == _extent(right)
        and left.dtype == right.dtype
    ):
        return
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError(refusal())
    if not left.size:
        return
    differing = pending.kernels.differing(left.dtype, right.dtype)
    result = pending.reduce(differing, left, right)

    def judge(count: Any) -> None:
        if int(count):
            raise ValueError(refusal())

    pending.add("rows", result, judge)


def _check_elements(
    pending: _Pending,
    name: str,
    typ: ArrType,
    value: Any,
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...],
    *,
    wide_indices: frozenset[str] = frozenset(),
) -> None:
    """Enqueue the checks of ``name``'s elements against its sort."""
    from loopty.idx import Distinct

    sort = typ.dtype
    raw = value.values if isinstance(value, Rows) else value
    n = int(raw.size)
    if not n:
        return
    dtype = np.dtype(raw.dtype)
    if integral_sort(sort) and dtype.kind not in "iu":
        raise ValueError(integral_dtype_message(name, dtype, sort))
    needs_truth = truth_sort(sort) and dtype.kind != "b"
    needs_integral = integral_sort(sort)
    if not (needs_truth or needs_integral):
        return
    flat, gather_ev = _flat(value, pending)
    local_wait = [gather_ev] if gather_ev is not None else pending.wait_for
    kernels = pending.kernels
    if needs_truth:
        result = pending.reduce(
            kernels.untruthful(dtype), flat, wait_for=local_wait
        )

        def judge_truth(count: Any) -> None:
            if not int(count):
                return
            first = pending.reduce(
                kernels.first_untruthful(dtype), flat, wait_for=local_wait
            )
            position = int(first.get()[()])
            raise ValueError(
                truth_message(
                    _cell(pending, name, value, position),
                    _element(flat, position), sort, name,
                )
            )

        pending.add("elements", result, judge_truth)
    if not needs_integral:
        return
    limits = element_bound(typ, sizes, extents)
    if limits is not None:
        low, high = limits
        range_bounds = (low, 0 if high is None else high, int(high is not None))
        result = pending.reduce(
            kernels.outside(dtype), flat, *range_bounds, wait_for=local_wait
        )

        def judge_range(
            count: Any,
            *,
            _bounds: tuple[int, int, int] = range_bounds,
            _low: int = low,
            _high: int | None = high,
        ) -> None:
            if not int(count):
                return
            first = pending.reduce(
                kernels.first_outside(dtype), flat, *_bounds, wait_for=local_wait
            )
            position = int(first.get()[()])
            raise ValueError(
                outside_message(
                    _cell(pending, name, value, position),
                    _element(flat, position), sort, name, _low, _high,
                )
            )

        pending.add("elements", result, judge_range)
    if isinstance(_base_sort(sort), Distinct):
        _check_distinct(pending, name, sort, flat, limits, wait_for=local_wait)
    if (
        _index_sort(sort)
        and (
            dtype.itemsize * 8 > 32
            or (dtype.kind == "u" and dtype.itemsize * 8 >= 32)
        )
        and name not in wide_indices
    ):
        idx_low, idx_high = INDEX_RANGE
        width_bounds = (idx_low, idx_high, 1)
        result = pending.reduce(
            kernels.outside(dtype), flat, *width_bounds, wait_for=local_wait
        )

        def judge_width(
            count: Any,
            *,
            _bounds: tuple[int, int, int] = width_bounds,
        ) -> None:
            if not int(count):
                return
            first = pending.reduce(
                kernels.first_outside(dtype), flat, *_bounds, wait_for=local_wait
            )
            position = int(first.get()[()])
            raise ValueError(
                _integral_range_message(
                    _cell(pending, name, value, position),
                    _element(flat, position), sort, f"the elements of {name}",
                )
            )

        pending.add("elements", result, judge_width)


def _check_distinct(
    pending: _Pending,
    name: str,
    sort: Any,
    flat: Any,
    limits: tuple[int, int | None] | None,
    *,
    wait_for: Any = None,
) -> None:
    """Enqueue the count of hits per index, and its maximum."""
    import pyopencl.array as cla

    kernels = pending.kernels
    effective_wait = pending.wait_for if wait_for is None else wait_for
    high = None if limits is None else limits[1]
    if high is None:
        # No size gives the extent of the indices: their largest one does.
        high = int(
            cla.max(flat, queue=pending.queue, wait_for=effective_wait).get()[()]
        ) + 1
    if high <= 0:
        return
    hits = cla.zeros(pending.queue, high, np.int32)
    hits_wait = [*(effective_wait or ()), *getattr(hits, "events", ())]
    hits_ev = kernels.hits(np.dtype(flat.dtype))(
        flat, hits, high, queue=pending.queue, wait_for=hits_wait or None
    )
    result = pending.reduce(kernels.most_hits(), hits, wait_for=[hits_ev])

    def judge(most: Any) -> None:
        if int(most) <= 1:
            return
        first = pending.reduce(kernels.first_repeated(), hits, wait_for=[hits_ev])
        raise ValueError(distinct_message(name, sort, int(first.get()[()])))

    pending.add("elements", result, judge)


def _on_the_device(
    contract: CallContract,
    types: Mapping[str, Any],
    supplied: Mapping[str, Any],
    offsets_args: Mapping[str, str],
    written: tuple[str, ...] | None,
    deferred_counts: Iterable[str],
    assumed: frozenset[str],
    sizes: Mapping[str, int],
    extents: tuple[tuple[Any, int], ...],
    *,
    queue: Any = None,
    wait_for: Any = None,
    wide_indices: frozenset[str] = frozenset(),
) -> None:
    """:func:`loopty.contract.check_arguments`' checks, on the device, in its order.

    Every check that reads values is enqueued first, and their counts are read
    after one wait; they are then judged in the host's order: the rows, the
    sizes (on the host), the elements, and the scalars (on the host).
    """
    if queue is None:
        queue = contract.queue
    if queue is None:
        queue = next(
            value.queue
            for value in (
                v.values if isinstance(v, Rows) else v for v in supplied.values()
            )
            if on_a_device(value) and value.queue is not None
        )
    _disjoint_on_device(supplied, written)
    pending = _Pending(queue, wait_for)
    deferred = set(deferred_counts)
    families: dict[str, list[tuple[str, Rows]]] = {}
    for name, typ in types.items():
        value = supplied.get(name)
        if not isinstance(typ, ArrType) or not isinstance(value, Rows):
            continue
        family = counts_family(typ)
        if family is not None:
            families.setdefault(family, []).append((name, value))
        if name in assumed:
            continue
        counts = supplied.get(family) if family is not None else None
        if family in deferred or not on_a_device(counts):
            counts = None
        _check_rows(pending, name, value, family, counts)
    for family, members in families.items():
        first_name, first = members[0]
        for name, rows in members[1:]:
            if first_name in assumed and name in assumed:
                continue
            _check_same(
                pending, first.offsets, rows.offsets,
                lambda f=first, r=rows, n=name, fn=first_name, fam=family: (
                    family_message(
                        fn, n, fam, _host_copy(f.offsets), _host_copy(r.offsets)
                    )
                ),
            )
        for name, rows in members:
            explicit = offsets_args.get(name)
            if explicit is None or explicit not in supplied or name in assumed:
                continue
            given = supplied[explicit]
            if not on_a_device(given):
                continue
            _check_same(
                pending, given, rows.offsets,
                lambda g=given, r=rows, n=name, e=explicit: explicit_offsets_message(
                    e, _host_copy(g), n, _host_copy(r.offsets)
                ),
            )
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or name in assumed or name not in supplied:
            continue
        value = supplied[name]
        if isinstance(value, Rows) or on_a_device(value):
            if name in wide_indices:
                _check_elements(
                    pending, name, typ, value, sizes, extents, wide_indices=wide_indices
                )
            else:
                _check_elements(pending, name, typ, value, sizes, extents)
    pending.judge("rows")
    # the host's own shape checks, so that a compiled call makes every one
    loopty.contract.shape_checks(types, supplied, sizes)
    pending.judge("elements")
    scalar_parameters(types, supplied, sizes, extents)


# }}}
