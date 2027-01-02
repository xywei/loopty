# SPDX-License-Identifier: MIT
"""Zero-copy compiled native-C kernel wrapper (:class:`NativeCKernel`)."""

from __future__ import annotations

import ctypes
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .binding import BoundNativeCKernel, HostScratchPool, _unwrap_host_array
from .compiler import (
    _DTYPE_NAME_TO_CTYPES,
    _STRIDE_PARAM_RE,
    CParamSpec,
    _array_arg_ndim,
    _pkg,
)
from .invocation import _NativeCInvocationMixin

if TYPE_CHECKING:
    import numpy as np

    from loopty.backends.device_contract import CallContract
    from loopty.backends.native_c.build import _Unit
    from loopty.verify.decided import Basis


class NativeCKernel(_NativeCInvocationMixin):
    """Zero-copy compiled Loopty ``target='c'`` kernel bound via :mod:`ctypes`.

    Accepts host :class:`numpy.ndarray` objects, :class:`loopty.Rows` /
    :class:`loopty.Arr` wrappers, and scalar values (including complex64 and
    complex128 scalars). C-contiguous and stride-compatible inputs/outputs are
    passed by raw pointer with zero copies; outputs are modified in place.
    """

    def __init__(
        self,
        *,
        name: str,
        c_source: str,
        so_path: Path,
        compile_flags: tuple[str, ...],
        c_params: tuple[CParamSpec, ...],
        size_sources: Mapping[str, tuple[str, int]],
        size_checks: Mapping[str, tuple[tuple[str, int], ...]],
        offset_to_ragged_param: Mapping[str, str],
        term_param_names: tuple[str, ...],
        term_params: Mapping[str, Any],
        ragged_map: Mapping[str, str],
        written_names: frozenset[str],
        heap_temps: Mapping[str, tuple[tuple[Any, ...], Any]],
        lib: ctypes.CDLL,
        c_fn: Any,
        contract: CallContract | None = None,
        check_contract: bool = True,
        scratch_pool: HostScratchPool | None = None,
        size_conditions: tuple[Any, ...],
        affine_extents: Sequence[
            tuple[str, int, tuple[tuple[str, int], ...], int, str]
        ] = (),
        size_expr_refs: Mapping[str, tuple[tuple[str, int, str], ...]] | None = None,
        const_values: Mapping[str, Any] | None = None,
        unused_names: tuple[str, ...] = (),
        wide_indices: frozenset[str] = frozenset(),
        entry_check_artifact: Any = None,
        max_layout_entries: int = 64,
        bounds_checker: Any = None,
    ) -> None:
        #: What the kernel requires of its sizes, and what its schedule assumed;
        #: no default, so that no way of making a kernel can leave it out.
        self._size_conditions = size_conditions
        self.name = name
        self.c_source = c_source
        self.so_path = so_path
        self.compile_flags = compile_flags
        self.c_params = c_params
        self._size_sources = dict(size_sources)
        self._size_checks = tuple(size_checks.items())
        self._affine_extents = tuple(affine_extents)
        self._size_expr_refs = (
            dict(size_expr_refs) if size_expr_refs is not None else {}
        )
        #: What the kernel's ``Const`` parameters were when it was compiled.
        self._const_values = dict(const_values or {})
        #: The kernel's sizes and local arrays, which a call may give although
        #: this schedule's code may need none of them.
        self._unused_names = tuple(unused_names)
        self._offset_to_ragged = dict(offset_to_ragged_param)
        self._term_param_names = term_param_names
        self._term_params = dict(term_params)
        self._ragged_map = dict(ragged_map)
        self._written_names = written_names
        self._heap_temps = dict(heap_temps)
        # Keep the CDLL reference alive for the lifetime of this kernel.
        self._lib = lib
        self._c_fn = c_fn
        self._contract = contract
        self._check_contract = bool(check_contract)
        from loopty.backends._checked_call_gate import CheckedCallGate

        self._call_gate = CheckedCallGate.for_compiled_kernel(
            self.name,
            size_conditions=self._size_conditions,
            bounds_checker=bounds_checker,
        )
        self._bounds_checker = self._call_gate.bounds_checker
        self._scratch_pool = (
            scratch_pool if scratch_pool is not None else HostScratchPool()
        )
        self.call_count: int = 0
        #: Whether this process checked the kernel or loaded a kept check, and
        #: why (:meth:`loopty.Kernel.compile_c`).
        self.startup: str = "checked and compiled by this process"
        #: The facts the kernel rests on that are not proved, and those a waiver
        #: accepted (:mod:`loopty.verify.decided`); ``None`` where nobody asked.
        self.basis: Basis | None = None
        #: Evidence provenance labels (e.g. ``('fp_relaxed',)`` when FTZ is enabled).
        self.evidence: tuple[str, ...] = ()
        #: What ``LOOPTY_CROSS_CHECK=1`` runs before the first call.
        self._before_first: Callable[[], None] | None = None
        #: What this process built it from; ``None`` for a kernel that was kept.
        self._unit: _Unit | None = None
        #: Structured diagnostics, compiler feedback, and optional call telemetry.
        self.diagnostics: Any = None
        self._record_telemetry: Any = None
        #: Polymorphic ``Fin`` / count-free offset dtype variants (lazily built).
        self._wide_indices: frozenset[str] = frozenset(wide_indices)
        self._variant_lock = threading.RLock()
        self._variants: dict[
            tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]],
            NativeCKernel,
        ] = {}
        # Precompute flexible Fin index parameters and count-free ragged offsets.
        import numpy as np

        from loopty.ir.contract import _index_sort, counts_family
        from loopty.ir.term import ArrType

        ptr_dtypes = {p.name: p.dtype for p in c_params if p.is_pointer}
        self._flex_index_dtypes: dict[str, np.dtype] = {}
        self._flex_offset_dtypes: dict[str, tuple[str, np.dtype]] = {}
        for pname, ptyp in self._term_params.items():
            if not isinstance(ptyp, ArrType):
                continue
            if _index_sort(ptyp.dtype) and pname in ptr_dtypes:
                if ptr_dtypes[pname] in (
                    np.dtype(np.int32),
                    np.dtype(np.int64),
                    np.dtype(np.uint32),
                ):
                    self._flex_index_dtypes[pname] = ptr_dtypes[pname]
            if any(ptyp.ragged):
                off_name = self._ragged_map.get(pname)
                fam = counts_family(ptyp)
                is_count_free = fam is not None and fam not in self._term_params
                if (
                    is_count_free
                    and off_name is not None
                    and off_name not in self._term_params
                    and off_name in ptr_dtypes
                ):
                    self._flex_offset_dtypes[pname] = (off_name, ptr_dtypes[off_name])

        # Whether any parameter has runtime value checks (Fin, Distinct, Ragged, Bool).
        self._checked_params: tuple[str, ...] = (
            tuple(
                pname
                for pname in term_param_names
                if contract is not None and contract.properties(pname)
            )
            if contract is not None
            else ()
        )
        self._has_contract_checks = bool(
            self._check_contract and contract is not None and self._checked_params
        )

        # Map each pointer arg name -> {axis_idx: stride_dtype} for explicit strides.
        pointer_names = {p.name for p in c_params if p.is_pointer}
        term_param_set = set(term_param_names)
        stride_axes_by_array: dict[str, dict[int, Any]] = {}
        for spec in c_params:
            if (
                not spec.is_pointer
                and spec.name not in self._size_sources
                and spec.name not in self._size_expr_refs
                and spec.name not in term_param_set
            ):
                sm = _STRIDE_PARAM_RE.match(spec.name)
                if sm is not None and sm.group(1) in pointer_names:
                    stride_axes_by_array.setdefault(sm.group(1), {})[
                        int(sm.group(2))
                    ] = spec.dtype
        self._stride_axes_by_array = stride_axes_by_array

        # Precompute per-C-arg dispatch descriptors for ultra-fast invocation.
        # Kind codes:
        #   0 = pointer array (dense or Rows.values)
        #   1 = ragged offsets pointer (off_*)
        #   2 = inferred/solved size scalar (direct, affine, or explicit kwarg)
        #   3 = explicit scalar argument (real/int/bool)
        #   4 = element stride scalar (<arr>_stride<ax>)
        #   5 = complex scalar argument (expanded to (re, im) via C99 ABI shim)
        #   6 = promoted body-local heap temporary pointer (backed by HostScratchPool)
        dispatch: list[tuple[int, str, Any, bool, str, int, Any]] = []
        array_param_order: list[str] = []
        explicit_override_names: set[str] = set()
        required_size_params: list[str] = []
        for spec in c_params:
            if spec.is_pointer:
                if spec.name in self._offset_to_ragged:
                    explicit_override_names.add(spec.name)
                    dispatch.append(
                        (
                            1,
                            spec.name,
                            spec.dtype,
                            True,
                            self._offset_to_ragged[spec.name],
                            0,
                            ctypes.c_void_p,
                        )
                    )
                elif spec.name in self._heap_temps:
                    explicit_override_names.add(spec.name)
                    dispatch.append(
                        (
                            6,
                            spec.name,
                            spec.dtype,
                            False,
                            spec.name,
                            0,
                            ctypes.c_void_p,
                        )
                    )
                else:
                    is_const = spec.is_const and (spec.name not in self._written_names)
                    array_param_order.append(spec.name)
                    dispatch.append(
                        (
                            0,
                            spec.name,
                            spec.dtype,
                            is_const,
                            spec.name,
                            0,
                            ctypes.c_void_p,
                        )
                    )
            elif spec.name in self._size_sources:
                explicit_override_names.add(spec.name)
                required_size_params.append(spec.name)
                src_param, ax_idx = self._size_sources[spec.name]
                ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                dispatch.append(
                    (2, spec.name, spec.dtype, True, src_param, ax_idx, ctype)
                )
            else:
                sm = _STRIDE_PARAM_RE.match(spec.name)
                if (
                    sm is not None
                    and sm.group(1) in pointer_names
                    and spec.name not in self._size_expr_refs
                    and spec.name not in term_param_set
                ):
                    explicit_override_names.add(spec.name)
                    ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                    dispatch.append(
                        (
                            4,
                            spec.name,
                            spec.dtype,
                            True,
                            sm.group(1),
                            int(sm.group(2)),
                            ctype,
                        )
                    )
                elif spec.name not in term_param_set:
                    explicit_override_names.add(spec.name)
                    required_size_params.append(spec.name)
                    ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                    dispatch.append(
                        (2, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )
                elif spec.dtype.kind == "c":
                    ctype = (
                        ctypes.c_float
                        if spec.dtype.name == "complex64"
                        else ctypes.c_double
                    )
                    dispatch.append(
                        (5, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )
                else:
                    ctype = _DTYPE_NAME_TO_CTYPES[spec.dtype.name]
                    dispatch.append(
                        (3, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )

        self._dispatch = tuple(dispatch)
        self._array_param_order = tuple(array_param_order)
        self._explicit_override_names = frozenset(explicit_override_names)
        self._required_size_params = tuple(required_size_params)
        self._affine_scalar_deps = tuple(
            sorted(
                {
                    sym
                    for _p, _ax, coeffs, _const, _expr in self._affine_extents
                    for sym, _coeff in coeffs
                    if sym in term_param_set
                }
            )
        )
        self._call_names = frozenset(
            {
                *term_param_names,
                *explicit_override_names,
                *self._size_sources,
                *size_checks,
                *self._size_expr_refs,
                *self._const_values,
                *self._unused_names,
            }
        )
        # Shared CallPlan with bounded LRU layout table + compiled entry check
        self._entry_check_artifact = entry_check_artifact
        self._max_layout_entries = int(max_layout_entries)
        buf_c_positions: list[int] = []
        c_arg_pos = 0
        for kind, _cn, _dt, _ic, _sn, _ax, _ct in self._dispatch:
            if kind == 0:
                buf_c_positions.append(c_arg_pos)
                c_arg_pos += 1
            elif kind == 5:
                c_arg_pos += 2
            else:
                c_arg_pos += 1
        self._buf_c_arg_positions = tuple(buf_c_positions)
        size_scalar_user_params = tuple(
            nm
            for nm in term_param_names
            if nm in self._affine_scalar_deps
            or (
                nm in self._term_params
                and not isinstance(self._term_params[nm], ArrType)
                and nm in self._required_size_params
            )
        )
        from loopty.backends.call_plan import CallPlan
        from loopty.backends.hooks import CONTRACT_SINK

        self._contract_sink = CONTRACT_SINK
        self._call_plan = CallPlan(
            name=self.name,
            user_param_names=self._term_param_names,
            buffer_names=self._array_param_order,
            term_params=self._term_params,
            written_names=self._written_names,
            contract=self._contract,
            check_contract=self._check_contract,
            size_conditions=self._size_conditions,
            const_values=self._const_values,
            static_inputs=(
                frozenset(self._contract.once)
                if self._contract is not None
                else frozenset()
            ),
            lib=self._lib,
            entry_check_artifact=(
                entry_check_artifact
                if (not self._heap_temps and not self._offset_to_ragged)
                else None
            ),
            size_scalar_user_params=size_scalar_user_params,
            buf_c_arg_positions=self._buf_c_arg_positions,
            max_layout_entries=self._max_layout_entries,
        )
        self._fast_try_call = self._call_gate.fast_try_call_for(self._call_plan)
        # Most-recent LayoutEntry reference (updated on every hit/miss).
        self._last_shape_plan: Any = None

    @property
    def call_plan(self) -> Any:
        """Shared :class:`~loopty.backends.call_plan.CallPlan` for this kernel."""
        return self._call_plan

    @property
    def call_gate(self) -> Any:
        """Shared :class:`~loopty.backends._checked_call_gate.CheckedCallGate`."""
        return self._call_gate

    @property
    def entry_check_c_source(self) -> str:
        """Generated companion C99 entry-check source, or empty string."""
        if self._entry_check_artifact is None:
            return ""
        return str(self._entry_check_artifact.c_source)

    def check_report(self) -> dict[str, Any]:
        """Structured report of classified checks and layout-table statistics."""
        return self._call_plan.report()

    @property
    def contract(self) -> CallContract | None:
        """Runtime :class:`~loopty.backends.device_contract.CallContract` (if attached).
        """
        return self._contract

    @property
    def written_names(self) -> frozenset[str]:
        """Names of output/mutated parameters written by this kernel."""
        return self._written_names

    @property
    def param_names(self) -> tuple[str, ...]:
        """Ordered public parameter names accepted by this kernel."""
        return self._term_param_names

    @property
    def scratch_pool(self) -> HostScratchPool:
        """Internal aligned :class:`HostScratchPool` backing body-local temps."""
        return self._scratch_pool

    def _clone_with_contract(
        self,
        contract: CallContract | None,
        *,
        check_contract: bool | None = None,
    ) -> NativeCKernel:
        clone = NativeCKernel(
            name=self.name,
            c_source=self.c_source,
            so_path=self.so_path,
            compile_flags=self.compile_flags,
            c_params=self.c_params,
            size_sources=self._size_sources,
            size_checks=dict(self._size_checks),
            offset_to_ragged_param=self._offset_to_ragged,
            term_param_names=self._term_param_names,
            term_params=self._term_params,
            ragged_map=self._ragged_map,
            written_names=self._written_names,
            heap_temps=self._heap_temps,
            lib=self._lib,
            c_fn=self._c_fn,
            contract=contract,
            check_contract=(
                self._check_contract
                if check_contract is None
                else bool(check_contract)
            ),
            scratch_pool=self._scratch_pool,
            size_conditions=self._size_conditions,
            affine_extents=self._affine_extents,
            size_expr_refs=self._size_expr_refs,
            const_values=self._const_values,
            unused_names=self._unused_names,
            wide_indices=self._wide_indices,
            entry_check_artifact=self._entry_check_artifact,
            max_layout_entries=self._max_layout_entries,
            bounds_checker=self._bounds_checker,
        )
        clone.basis = self.basis
        clone._unit = self._unit
        clone.diagnostics = self.diagnostics
        clone._record_telemetry = self._record_telemetry
        clone.__dict__["_built_from"] = self.__dict__.get("_built_from")
        return clone

    def checking_once(self, *names: str) -> NativeCKernel:
        """Return a view checking ``names`` once per live buffer (weakref-backed)."""
        if self._contract is None:
            return self
        known = list(self._checked_params)
        target_names = names or tuple(known)
        unknown = [n for n in target_names if n not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self.name} whose values "
                "a call checks; those are " + (", ".join(known) if known else "none")
            )
        return self._clone_with_contract(self._contract.checking_once(target_names))

    def auto_checking_once(self) -> NativeCKernel:
        """Return a view memoizing value checks for all read-only checked inputs."""
        if self._contract is None:
            return self
        ro_checked = tuple(
            n for n in self._checked_params if n not in self._written_names
        )
        if not ro_checked:
            return self
        return self._clone_with_contract(self._contract.checking_once(ro_checked))

    def _normalize_call_kwargs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        if not args:
            return kwargs
        if len(args) > len(self._term_param_names):
            raise TypeError(
                f"{self.name} accepts at most {len(self._term_param_names)} "
                f"positional arguments, got {len(args)}"
            )
        merged = dict(kwargs)
        for pname, val in zip(self._term_param_names, args, strict=False):
            if pname in merged:
                raise TypeError(
                    f"{self.name} received duplicate argument {pname!r}"
                )
            merged[pname] = val
        return merged

    def _check_names(self, kwargs: Mapping[str, Any]) -> None:
        """Refuse a name the kernel has not, and another value of a constant."""
        if not self._call_names.issuperset(kwargs):
            unknown = next(name for name in kwargs if name not in self._call_names)
            raise TypeError(
                f"{self.name} has no parameter {unknown}; its parameters are "
                f"{', '.join((*self._term_param_names, *self._const_values))}"
            )
        for name, value in self._const_values.items():
            if name in kwargs and kwargs[name] != value:
                raise TypeError(
                    f"{self.name} was compiled with {name}={value!r}, and this call "
                    f"gives {name}={kwargs[name]!r}. Compile that one too, with "
                    f".specialize({name}={kwargs[name]!r}) on the kernel or the "
                    "schedule before compile_c()"
                )

    def _supplied(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """The arguments by parameter, rows given in two parts put together."""
        from loopty.backends.compiled import Rows

        supplied: dict[str, Any] = {}
        for pname in self._term_param_names:
            if pname not in kwargs:
                continue
            val = kwargs[pname]
            if pname in self._ragged_map and not isinstance(val, Rows):
                off_name = self._ragged_map[pname]
                if off_name in kwargs and not (
                    hasattr(val, "is_ragged") and val.is_ragged
                ):
                    val = Rows(val, offsets=kwargs[off_name])
            supplied[pname] = val
        return supplied

    def _validate_contract(self, kwargs: Mapping[str, Any]) -> None:
        assert self._contract is not None
        contract = (
            self._contract.for_call(wide_indices=self._wide_indices)
            if self._wide_indices
            else self._contract
        )
        contract.check(
            self._term_params,
            self._supplied(kwargs),
            self._ragged_map,
            self._written_names,
        )

    def _detect_dtype_overrides(
        self, kwargs: Mapping[str, Any]
    ) -> tuple[tuple[tuple[str, np.dtype], ...], tuple[tuple[str, np.dtype], ...]]:
        """Detect polymorphic Fin index or count-free CSR offset width overrides."""
        if (
            self._unit is None
            or (not self._flex_index_dtypes and not self._flex_offset_dtypes)
        ):
            return (), ()
        import numpy as np

        from loopty.backends.compiled import _FLEX_INDEX_DTYPES

        idx_ov: dict[str, np.dtype] = {}
        off_ov: dict[str, np.dtype] = {}
        checked_arrays = frozenset(
            getattr(self._unit.schedule.term, "checked_arrays", ())
        )
        for pname, want_dt in self._flex_index_dtypes.items():
            if pname not in kwargs or pname in checked_arrays:
                continue
            arr, _off = _unwrap_host_array(kwargs[pname])
            if isinstance(arr, np.ndarray):
                got_dt = np.dtype(arr.dtype)
                if got_dt != want_dt and got_dt in _FLEX_INDEX_DTYPES:
                    idx_ov[pname] = got_dt
        for pname, (off_name, want_off_dt) in self._flex_offset_dtypes.items():
            if pname not in kwargs:
                continue
            off_arr = kwargs.get(off_name)
            if off_arr is None:
                _arr, off_arr = _unwrap_host_array(kwargs[pname])
            if isinstance(off_arr, np.ndarray):
                got_off = np.dtype(off_arr.dtype)
                if got_off != want_off_dt and got_off in (
                    np.dtype(np.int32),
                    np.dtype(np.int64),
                ):
                    prev = off_ov.get(off_name)
                    if prev is not None and prev != got_off:
                        raise TypeError(
                            f"ragged arguments sharing {off_name} have mixed "
                            f"offset dtypes ({prev} and {got_off})"
                        )
                    off_ov[off_name] = got_off
        return tuple(sorted(off_ov.items())), tuple(sorted(idx_ov.items()))

    def _variant_for(
        self,
        offset_overrides: tuple[tuple[str, np.dtype], ...],
        index_overrides: tuple[tuple[str, np.dtype], ...],
    ) -> NativeCKernel:
        """Lazily build and cache a polymorphic index/offset dtype C variant."""
        assert self._unit is not None
        key = (
            tuple((k, v.name) for k, v in offset_overrides),
            tuple((k, v.name) for k, v in index_overrides),
        )
        with self._variant_lock:
            cached = self._variants.get(key)
            if cached is not None:
                return cached
        import loopy as lp
        import numpy as np

        from loopty.backends.compiled import _with_variant
        from loopty.backends.disk_cache import native_lib_key
        from loopty.backends.executor import _off_the_stack, _resolve
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        pkg = _pkg()
        base_unit = self._unit
        sched = base_unit.schedule
        term, kernel, lowering, _target = _resolve(sched, "c", running=False)
        kernel, _heap = _off_the_stack(kernel, term)
        kernel = _with_variant(kernel, (), offset_overrides, index_overrides)
        if self._stride_axes_by_array:
            entry = kernel.default_entrypoint
            new_args = []
            for arg in entry.args:
                if (
                    isinstance(arg, lp.ArrayArg)
                    and arg.name in self._stride_axes_by_array
                ):
                    stride_axes = set(self._stride_axes_by_array[arg.name])
                    ndim = _array_arg_ndim(arg)
                    if ndim >= 1:
                        orig_tags = getattr(arg, "dim_tags", None)
                        if isinstance(orig_tags, tuple) and len(orig_tags) == ndim:
                            new_tags = tuple(
                                "stride:auto" if ax in stride_axes else orig_tags[ax]
                                for ax in range(ndim)
                            )
                        else:
                            new_tags = tuple("stride:auto" for _ in range(ndim))
                        arg = arg.copy(dim_tags=new_tags)
                new_args.append(arg)
            kernel = kernel.with_kernel(entry.copy(args=new_args))
        with declining(), naming_the_fix(lowering):
            c_source = lp.generate_code_v2(kernel).device_code()
        name, c_params = pkg.parse_c_entrypoint(c_source)
        symbol, shim, argtypes = pkg._called(name, c_params)
        flags = base_unit.flags
        var_unit = pkg._Unit(
            schedule=sched,
            compiler=base_unit.compiler,
            c_source=c_source,
            c_params=c_params,
            name=name,
            symbol=symbol,
            compiled_source=c_source + shim,
            argtypes=argtypes,
            flags=flags,
            key=native_lib_key(
                cc=base_unit.compiler.compiler,
                c_source=c_source + shim,
                cflags=flags,
                libraries=("m",),
                fn_name=symbol,
                kind="native_c_so",
                extra={
                    "cpu": (
                        pkg.host_cpu_fingerprint()
                        if "-march=native" in flags
                        else "generic"
                    )
                },
            ),
        )
        loaded = (
            pkg._in_this_process(var_unit)
            or pkg._from_disk(var_unit)
            or pkg._build_alone(var_unit)
        )
        wide = frozenset(
            pname for pname, dt in index_overrides if dt == np.dtype(np.int64)
        )
        variant = pkg._handle(
            var_unit,
            loaded,
            checking_once=False,
            check_contract=self._check_contract,
            contract_override=self._contract,
            wide_indices=wide,
        )
        with self._variant_lock:
            self._variants[key] = variant
        return variant

    def bind(self, *args: Any, **kwargs: Any) -> BoundNativeCKernel:
        """Bind fixed host arrays once and return a zero-overhead callable.

        The callable reads and writes the arrays where they are, so it sees what is
        written into them later. An input that a call would convert, because its
        type or its strides are not the kernel's, is refused. Supports zero-copy
        same-layout swaps via ``bound(rhs=new_rhs)`` and ``bound.replace(...)``.
        """
        merged = self._normalize_call_kwargs(args, kwargs)
        off_ov, idx_ov = self._detect_dtype_overrides(merged)
        if off_ov or idx_ov:
            return self._variant_for(off_ov, idx_ov).bind(**merged)
        c_args, keepalive, bound_buffers, meta = self._prepare_invocation(
            merged, for_bind=True
        )
        plan_bound: Any = None
        if meta is not None and not self._heap_temps and not self._offset_to_ragged:
            direct_ok, buf_arrs, dummy_ptrs, i64_vals, f64_vals, sizes_map = meta
            if direct_ok and len(buf_arrs) == len(self._array_param_order):
                from loopty.backends.call_plan import BoundCallPlan

                plan = self._call_plan
                art = plan.entry_check_artifact
                extents_flat = tuple(int(d) for a in buf_arrs for d in a.shape)
                strides_flat = tuple(int(s) for a in buf_arrs for s in a.strides)
                ec_sizes = (
                    tuple(int(sizes_map.get(nm, 0)) for nm in art.size_scalar_names)
                    if art is not None
                    else ()
                )
                scalar_snapshot = {
                    k: v
                    for k, v in merged.items()
                    if k not in set(self._array_param_order)
                }

                def _slow_val(buf_map: Mapping[str, Any]) -> None:
                    self._prepare_invocation(
                        {**scalar_snapshot, **buf_map},
                        for_bind=True,
                        skip_layout_cache=True,
                    )

                once_tokens: list[tuple[str, Any]] = []
                if self._contract is not None and self._contract.once:
                    from loopty.backends.device_contract import (
                        _CHECK_CACHE_LOCK,
                        _owner_of,
                        _token_for_owner,
                    )

                    with _CHECK_CACHE_LOCK:
                        for nm in sorted(self._contract.once):
                            if self._contract.properties(nm) and nm in merged:
                                arr_u, _ = _unwrap_host_array(merged[nm])
                                tok = _token_for_owner(_owner_of(arr_u), create=True)
                                once_tokens.append((nm, tok))

                plan_bound = BoundCallPlan(
                    kernel=self,
                    call_plan=plan,
                    lib=self._lib,
                    c_fn=self._c_fn,
                    buf_names=self._array_param_order,
                    bound_arrays=buf_arrs,
                    written_names=self._written_names,
                    c_args=tuple(c_args),
                    keepalive=tuple(buf_arrs) + tuple(keepalive),
                    i64_args=i64_vals,
                    f64_args=f64_vals,
                    dummy_ptrs=dummy_ptrs,
                    extents_flat=extents_flat,
                    strides_flat=strides_flat,
                    ec_sizes=ec_sizes,
                    has_value_checks=plan._has_active_value_checks
                    and self._check_contract,
                    return_outputs=False,
                    slow_validator=_slow_val,
                    once_tokens=tuple(once_tokens),
                )
        return BoundNativeCKernel(
            self,
            tuple(c_args),
            bound_buffers,
            tuple(keepalive),
            plan_bound=plan_bound,
            bound_kwargs=(
                dict(merged) if self._call_gate.has_runtime_bounds_check else None
            ),
        )

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled native-C kernel in place on host NumPy buffers."""
        rec = self._record_telemetry
        t0 = time.perf_counter() if rec is not None else 0.0
        fast = self._fast_try_call
        if (
            fast is not None
            and self._before_first is None
            and self._contract_sink.get() is None
        ):
            fast_rc = fast(*args, **kwargs) if kwargs else fast(*args)
            if fast_rc >= 0:
                plan = self._call_plan
                plan.layout_table.hits += 1
                entry = plan._slot_entries.get(fast_rc)
                if entry is not None:
                    plan._last_entry = entry
                    self._last_shape_plan = entry
                if plan._has_active_value_checks:
                    plan._record_value_check_runs()
                self.call_count += 1
                if rec is not None:
                    rec.record((time.perf_counter() - t0) * 1000.0)
                return
            if fast_rc <= -100:
                from loopty.backends.call_plan import handle_entry_check_failure

                merged_err = self._normalize_call_kwargs(args, kwargs)
                ec_code = -(fast_rc + 100)
                buf_list = [
                    _unwrap_host_array(merged_err[nm])[0]
                    for nm in self._array_param_order
                    if nm in merged_err
                ]
                handle_entry_check_failure(
                    self.name,
                    ec_code,
                    slow_check=lambda: self._prepare_invocation(
                        merged_err, for_bind=False, skip_layout_cache=True
                    ),
                    buf_names=self._array_param_order,
                    arrays=buf_list,
                    written_indices=self._call_plan.written_indices,
                )
            skip_cache = fast_rc == -2
        else:
            skip_cache = False

        merged = self._normalize_call_kwargs(args, kwargs)
        off_ov, idx_ov = self._detect_dtype_overrides(merged)
        if off_ov or idx_ov:
            variant = self._variant_for(off_ov, idx_ov)
            variant(**merged)
            self.call_count += 1
            if rec is not None:
                rec.record((time.perf_counter() - t0) * 1000.0)
            return
        c_args, _keepalive, _buffers, _meta = self._prepare_invocation(
            merged, for_bind=False, skip_layout_cache=skip_cache
        )
        self._c_fn(*c_args)
        self.call_count += 1
        if rec is not None:
            rec.record((time.perf_counter() - t0) * 1000.0)

    def __repr__(self) -> str:
        return f"<NativeCKernel {self.name!r} flags={list(self.compile_flags)!r}>"
