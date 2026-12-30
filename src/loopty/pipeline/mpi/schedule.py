"""DistributedMPISchedule: composable overlapped MPI execution schedule."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.pipeline.mpi.codegen import (
    emit_mpi_halo_driver_c,
)
from loopty.pipeline.mpi.comm import (
    LoopbackMPIComm,
    MPICommAdapter,
    MPIRequest,
    _complete_halo_exchange_csr,
    _post_halo_exchange_csr,
    allreduce_mpi,
    auto_comm,
)
from loopty.pipeline.mpi.partition import (
    compute_halo_regions,
    verify_mpi_partition,
)
from loopty.pipeline.mpi.types import (
    CSRHaloPlan,
    DomainPartition,
    IndexRange,
    MPIPartitionError,
    MPIRunStats,
    RecvDescriptor,
    _compute_overlap_ratio,
    _normalize_halo,
    _normalize_reduce_op,
    _require_int,
)

if TYPE_CHECKING:
    import numpy as np


def _axis_slice(ndim: int, axis: int, start: int, end: int) -> tuple[slice, ...]:
    slices = [slice(None)] * ndim
    slices[axis] = slice(start, end)
    return tuple(slices)


def _pad_non_halo_window(
    local_arr: np.ndarray,
    axis: int,
    sub_local_lo: int,
    sub_local_hi: int,
    pad_lo: int,
    pad_hi: int,
) -> np.ndarray:
    """Construct a window of length ``(sub_local_hi - sub_local_lo) + pad_lo + pad_hi``.

    Used for distributed non-halo inputs (e.g. pointwise coefficients) when
    calling an unchanged same-shape kernel on a halo-padded window.
    """
    import numpy as np

    core = local_arr[_axis_slice(local_arr.ndim, axis, sub_local_lo, sub_local_hi)]
    if pad_lo == 0 and pad_hi == 0:
        return np.ascontiguousarray(core)
    out_shape = list(local_arr.shape)
    out_shape[axis] = (sub_local_hi - sub_local_lo) + pad_lo + pad_hi
    buf = np.zeros(out_shape, dtype=local_arr.dtype)
    buf[
        _axis_slice(
            buf.ndim, axis, pad_lo, pad_lo + (sub_local_hi - sub_local_lo)
        )
    ] = core
    return buf


def _reduction_identity(op: str, dtype: Any) -> Any:
    import numpy as np

    dt = np.dtype(dtype)
    key = _normalize_reduce_op(op)
    if key == "sum":
        return dt.type(0)
    if key == "prod":
        return dt.type(1)
    if key == "max":
        if np.issubdtype(dt, np.floating):
            return dt.type(-np.inf)
        return dt.type(np.iinfo(dt).min)
    # min
    if np.issubdtype(dt, np.floating):
        return dt.type(np.inf)
    return dt.type(np.iinfo(dt).max)


def _eval_const_index(expr: Any, sizes: Mapping[str, int]) -> int | None:
    """Evaluate a constant/size-only subscript expression to an int, or ``None``."""
    from loopty.ir.expr import ADD_TYPES, PRODUCT_TYPES, VAR_TYPES

    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return int(expr)
    if isinstance(expr, VAR_TYPES):
        val = sizes.get(expr.name)
        return int(val) if val is not None else None
    if isinstance(expr, ADD_TYPES):
        total = 0
        for ch in expr.children:
            v = _eval_const_index(ch, sizes)
            if v is None:
                return None
            total += v
        return total
    if isinstance(expr, PRODUCT_TYPES):
        prod = 1
        for ch in expr.children:
            v = _eval_const_index(ch, sizes)
            if v is None:
                return None
            prod *= v
        return prod
    return None


def _static_reduced_write_mask(
    schedule: Any,
    oname: str,
    shape: tuple[int, ...],
    sizes: Mapping[str, int],
) -> Any:
    """Return ``'ALL'``, a boolean mask of written cells, or ``None`` (dynamic).

    Determines the exact elements of reduced output ``oname`` written by
    unguarded statements in ``schedule._term`` so untouched elements keep
    their caller-supplied initial values across ``allreduce_mpi``.
    """
    import numpy as np

    term = getattr(schedule, "_term", None)
    if term is None or not hasattr(term, "stmts"):
        return None
    stmts = [s for s in term.stmts if s.assignee.array == oname]
    if not stmts:
        return np.zeros(shape, dtype=bool)
    mask = np.zeros(shape, dtype=bool)
    from loopty.ir.expr import VAR_TYPES

    for s in stmts:
        if s.guard is not None or getattr(s, "path", ()):
            return None
        idxs = tuple(s.assignee.indices)
        if len(idxs) != len(shape):
            return None
        if not s.inames:
            coords: list[int] = []
            for ax_i, ix in enumerate(idxs):
                c = _eval_const_index(ix, sizes)
                if c is None or c < 0 or c >= shape[ax_i]:
                    return None
                coords.append(c)
            mask[tuple(coords)] = True
            continue
        # Simple full-box write over s.inames matching oarr.shape.
        if (
            len(s.inames) == len(shape)
            and all(isinstance(ix, VAR_TYPES) for ix in idxs)
            and tuple(ix.name for ix in idxs) == tuple(s.inames)
        ):
            try:
                import islpy as isl

                dom = s.domain
                if hasattr(dom, "as_isl"):
                    dom = dom.as_isl()
                p_names = [
                    dom.get_dim_name(isl.dim_type.param, k)
                    for k in range(dom.dim(isl.dim_type.param))
                ]
                eqs = [
                    f"{pn} = {int(sizes[pn])}"
                    for pn in p_names
                    if pn and pn in sizes
                ]
                if eqs:
                    p_hdr = f"[{', '.join(p for p in p_names if p)}] -> "
                    d_hdr = f"[{', '.join(s.inames)}]"
                    dom = dom.intersect(
                        isl.Set(f"{p_hdr}{{ {d_hdr} : {' and '.join(eqs)} }}")
                    )
                dom = dom.project_out(
                    isl.dim_type.param, 0, dom.dim(isl.dim_type.param)
                )
                d_hdr = f"[{', '.join(s.inames)}]"
                box_c = " and ".join(
                    f"0 <= {v} < {int(sz)}"
                    for v, sz in zip(s.inames, shape, strict=True)
                )
                box = isl.Set(f"{{ {d_hdr} : {box_c} }}")
                if dom.is_equal(box):
                    return "ALL"
                if int(np.prod(shape)) <= 65_536:
                    dom.foreach_point(
                        lambda pt, _m=mask, _nd=len(shape): _m.__setitem__(
                            tuple(
                                int(
                                    pt.get_coordinate_val(
                                        isl.dim_type.set, d
                                    ).to_python()
                                )
                                for d in range(_nd)
                            ),
                            True,
                        )
                    )
                    continue
            except Exception:  # noqa: BLE001
                return None
        return None
    return "ALL" if bool(mask.all()) else mask


def _make_sentinel_array(arr: np.ndarray) -> np.ndarray:
    """Create a bytewise-inverted sentinel buffer matching ``arr``'s layout."""
    import numpy as np

    sent = np.ascontiguousarray(arr).copy()
    if sent.dtype == np.bool_:
        sent[:] = ~sent
    elif sent.nbytes > 0:
        sent.view(np.uint8)[:] ^= np.uint8(0xFF)
    return sent


def _written_mask_vs_sentinel(work: np.ndarray, sentinel: np.ndarray) -> np.ndarray:
    """Elementwise boolean mask of cells whose raw bytes changed from ``sentinel``."""
    import numpy as np

    if work.size == 0:
        return np.zeros(work.shape, dtype=bool)
    if work.dtype == np.bool_:
        return np.asarray(work != sentinel, dtype=bool)
    wb = np.ascontiguousarray(work).view(np.uint8).reshape((*work.shape, -1))
    sb = np.ascontiguousarray(sentinel).view(np.uint8).reshape((*sentinel.shape, -1))
    return np.asarray((wb != sb).any(axis=-1), dtype=bool)


def _infer_term_sizes(
    schedule: Any,
    inputs: Mapping[str, Any],
    out_dict: Mapping[str, Any],
    fixed: Mapping[str, Any],
) -> dict[str, int]:
    """Infer concrete symbolic array-extent sizes for static write-mask analysis."""
    import numpy as np

    term = getattr(schedule, "_term", None)
    if term is None or not hasattr(term, "params"):
        return {}
    from loopty.ir.expr import VAR_TYPES

    sizes: dict[str, int] = {}
    for k, v in fixed.items():
        if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
            sizes[k] = int(v)
    all_arrs = {**inputs, **out_dict}
    for pname, ptype in term.params:
        arr = all_arrs.get(pname)
        if isinstance(arr, np.ndarray) and hasattr(ptype, "axes"):
            for ax_i, ext in enumerate(ptype.axes):
                if isinstance(ext, VAR_TYPES) and ax_i < arr.ndim:
                    sizes.setdefault(ext.name, int(arr.shape[ax_i]))
    return sizes


def _compile_runner(
    schedule: Any,
    backend: str,
    compile_kwargs: Mapping[str, Any] | None,
) -> Callable[..., Any]:
    if callable(schedule) and not hasattr(schedule, "compile_c"):
        return schedule
    kw = dict(compile_kwargs or {})
    key = backend.strip().lower()
    if key in ("native_c", "c"):
        if hasattr(schedule, "compile_c"):
            return schedule.compile_c(**kw)
        if hasattr(schedule, "compiled"):
            return schedule.compiled(**kw)
    elif key == "compiled":
        return schedule.compiled(**kw)
    elif key == "native":
        src = getattr(schedule, "_first_source", getattr(schedule, "_source", schedule))
        if callable(src):
            return src
    else:
        raise ValueError(
            f"unsupported MPI schedule backend {backend!r}; "
            "expected 'native_c', 'compiled', or 'native'"
        )
    if callable(schedule):
        return schedule
    raise TypeError(f"cannot compile runner from {type(schedule).__name__}")


def _invoke_runner(runner: Any, call_kwargs: Mapping[str, Any]) -> Any:
    if hasattr(runner, "launch") and not callable(runner):
        return runner.launch(None, **call_kwargs)
    return runner(**call_kwargs)


def _infer_output_names(
    schedule: Any,
    input_names: set[str],
    fixed_names: set[str],
) -> tuple[str, ...]:
    term = getattr(schedule, "_term", None)
    if term is None or not hasattr(term, "params"):
        return ()
    out: list[str] = []
    for pname, ptype in term.params:
        if pname in input_names or pname in fixed_names:
            continue
        if hasattr(ptype, "axes"):
            out.append(pname)
    return tuple(out)


class DistributedMPISchedule:
    """Composable MPI distribution & latency-hiding transform over any ``Schedule``.

    Leaves the underlying ``@kernel`` mathematics 100% untouched while
    scheduling:
      1. ISL-verified domain decomposition & halo ownership,
      2. Non-blocking ``isend``/``irecv`` (or irregular CSR ``neighbor_alltoallv``),
      3. Concurrent interior subdomain execution while messages are in flight,
      4. ``waitall`` + ghost unpack + boundary subdomain execution, and
      5. Optional collective ``allreduce_mpi`` for distributed reductions.
    """

    def __init__(
        self,
        schedule: Any,
        *,
        axis: int = 0,
        halo: int | tuple[int, int] = (0, 0),
        periodic: bool = False,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        halo_offset_arg: str | None = None,
        reduce_op: str | None = None,
        backend: str = "native_c",
        compile_kwargs: Mapping[str, Any] | None = None,
        use_isl: bool = True,
        strict_soundness: bool | None = None,
    ) -> None:
        self._schedule = schedule
        self._axis = _require_int(axis, "axis", minimum=0)
        self._halo = _normalize_halo(halo)
        self._periodic = bool(periodic)
        self._distributed_inputs = (
            tuple(distributed_inputs) if distributed_inputs is not None else None
        )
        self._halo_inputs = tuple(halo_inputs) if halo_inputs is not None else None
        self._distributed_outputs = (
            tuple(distributed_outputs) if distributed_outputs is not None else None
        )
        self._halo_offset_arg = halo_offset_arg
        self._reduce_op = (
            _normalize_reduce_op(reduce_op) if reduce_op is not None else None
        )
        self._backend = backend
        self._compile_kwargs = dict(compile_kwargs or {})
        self._use_isl = bool(use_isl)
        self._strict_soundness: bool | None = (
            bool(strict_soundness)
            if strict_soundness is not None
            else getattr(schedule, "_strict_soundness", None)
        )
        self._waivers: dict[str, str] = dict(getattr(schedule, "_waivers", None) or {})
        self._compiled_runner: Callable[..., Any] | None = None
        self._compile_lock = threading.Lock()
        self._last_stats: MPIRunStats | None = None
        self._halo_check: Any = None
        if (
            getattr(schedule, "_term", None) is not None
            or getattr(schedule, "term", None) is not None
            or hasattr(schedule, "trace")
        ):
            from loopty.verify.mpi_halo import check_mpi_halo_soundness

            self._halo_check = check_mpi_halo_soundness(
                schedule,
                axes=(self._axis,),
                halos=(self._halo,),
                periodics=(self._periodic,),
                owner=self._owner_name(),
                distributed_inputs=self._distributed_inputs,
                halo_inputs=self._halo_inputs,
                distributed_outputs=self._distributed_outputs,
                halo_offset_arg=self._halo_offset_arg,
                reduce_op=self._reduce_op,
            )
            if self._halo_check is not None and self._halo_check.is_refuted:
                raise MPIPartitionError(self._halo_check.refusal_message())

    @property
    def schedule(self) -> Any:
        return self._schedule

    @property
    def axis(self) -> int:
        return self._axis

    @property
    def halo(self) -> tuple[int, int]:
        return self._halo

    @property
    def periodic(self) -> bool:
        return self._periodic

    @property
    def reduce_op(self) -> str | None:
        return self._reduce_op

    @property
    def last_stats(self) -> MPIRunStats | None:
        return self._last_stats

    @property
    def halo_check(self) -> Any:
        """Static halo-width and carried-dependence analysis result (or ``None``)."""
        return self._halo_check

    @property
    def halo_fact(self) -> Any:
        """The :class:`~loopty.verify.decided.DecidedFact` for halo sufficiency."""
        return (
            self._halo_check.primary_fact if self._halo_check is not None else None
        )

    def _clone_meta(self) -> DistributedMPISchedule:
        out = DistributedMPISchedule.__new__(DistributedMPISchedule)
        out._schedule = self._schedule
        out._axis = self._axis
        out._halo = self._halo
        out._periodic = self._periodic
        out._distributed_inputs = self._distributed_inputs
        out._halo_inputs = self._halo_inputs
        out._distributed_outputs = self._distributed_outputs
        out._halo_offset_arg = self._halo_offset_arg
        out._reduce_op = self._reduce_op
        out._backend = self._backend
        out._compile_kwargs = dict(self._compile_kwargs)
        out._use_isl = self._use_isl
        out._strict_soundness = self._strict_soundness
        out._waivers = dict(self._waivers)
        out._compiled_runner = self._compiled_runner
        out._compile_lock = threading.Lock()
        out._last_stats = None
        out._halo_check = self._halo_check
        return out

    def strict_soundness(self, enabled: bool = True) -> DistributedMPISchedule:
        """Return a copy that refuses (or allows) unwaived undecided halo facts."""
        out = self._clone_meta()
        out._strict_soundness = bool(enabled)
        return out

    def waive(self, name: str, *, reason: str) -> DistributedMPISchedule:
        """Return a copy waiving undecided halo fact ``name`` with ``reason``."""
        from loopty.verify.decided import waive as _validate_waive

        _validate_waive(name, reason=reason)
        out = self._clone_meta()
        out._waivers[name] = reason
        return out

    def _enforce_halo_basis(self, *, strict_soundness: bool | None = None) -> Any:
        if self._halo_check is None:
            return None
        from loopty.verify.mpi_halo import enforce_mpi_halo_basis

        eff_strict = (
            self._strict_soundness
            if strict_soundness is None
            else bool(strict_soundness)
        )
        return enforce_mpi_halo_basis(
            self._halo_check,
            schedule=self._schedule,
            extra_waivers=self._waivers,
            strict_soundness=eff_strict,
            error_cls=MPIPartitionError,
        )

    def _compile_runner_unchecked(self) -> Callable[..., Any]:
        if self._compiled_runner is None:
            with self._compile_lock:
                if self._compiled_runner is None:
                    self._compiled_runner = _compile_runner(
                        self._schedule, self._backend, self._compile_kwargs
                    )
        return self._compiled_runner

    def compiled(
        self, *, strict_soundness: bool | None = None
    ) -> Callable[..., Any]:
        """Compile (once, thread-safely) and return the local kernel runner."""
        self._enforce_halo_basis(strict_soundness=strict_soundness)
        return self._compile_runner_unchecked()

    def partition(
        self,
        total_size: int,
        comm_size: int,
        *,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        use_isl: bool | None = None,
    ) -> DomainPartition:
        """Compute and ISL-verify the multi-rank domain & halo partition."""
        return compute_halo_regions(
            total_size,
            comm_size,
            halo=self._halo,
            axis=self._axis,
            periodic=self._periodic,
            rank_splits=rank_splits,
            owner=self._owner_name(),
            use_isl=self._use_isl if use_isl is None else bool(use_isl),
        )

    def verify(
        self,
        total_size: int,
        comm_size: int,
        *,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        verify_kernel_facts: bool = True,
        use_isl: bool | None = None,
    ) -> Any:
        """Verify both the MPI partition and (optionally) the kernel's ISL facts."""
        part = self.partition(
            total_size, comm_size, rank_splits=rank_splits, use_isl=use_isl
        )
        return verify_mpi_partition(
            part,
            axis=self._axis,
            owner=self._owner_name(),
            use_isl=self._use_isl if use_isl is None else bool(use_isl),
            schedule=self._schedule if verify_kernel_facts else None,
            distributed_inputs=self._distributed_inputs,
            halo_inputs=self._halo_inputs,
            distributed_outputs=self._distributed_outputs,
            halo_offset_arg=self._halo_offset_arg,
            reduce_op=self._reduce_op,
        )

    def _owner_name(self) -> str:
        term = getattr(self._schedule, "_term", None)
        name = getattr(term, "name", None)
        return f"mpi:{name}" if name else "mpi_schedule"

    def _resolve_total_size(
        self,
        comm: MPICommAdapter,
        inputs: Mapping[str, Any],
        total_size: int | None,
    ) -> int:
        if total_size is not None:
            return _require_int(total_size, "total_size", minimum=0)
        import numpy as np

        local_len: int | None = None
        candidates = (
            self._distributed_inputs
            if self._distributed_inputs is not None
            else tuple(inputs.keys())
        )
        for name in candidates:
            val = inputs.get(name)
            if isinstance(val, np.ndarray) and val.ndim > self._axis:
                local_len = int(val.shape[self._axis])
                break
        if local_len is None:
            raise ValueError(
                "cannot infer total_size from inputs; pass total_size= explicitly"
            )
        return int(comm.allreduce(local_len, op="sum"))

    def run(
        self,
        comm: Any,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, np.ndarray] | None = None,
        total_size: int | None = None,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        partition: DomainPartition | None = None,
        overlap: bool = True,
        strict_soundness: bool | None = None,
        _halo_checked: bool = False,
    ) -> tuple[dict[str, np.ndarray], MPIRunStats]:
        """Run the 3-stage overlapped MPI pipeline on ``comm.rank``.

        Stages:
          1. Pack send slabs and post non-blocking ``isend``/``irecv``.
          2. Execute the compiled Loopty kernel on the local interior subdomain
             while ghost transfers are in flight.
          3. ``waitall`` + unpack received ghosts + execute boundary subdomains.
          4. If ``reduce_op`` is configured, execute ``allreduce_mpi`` on outputs.
        """
        import numpy as np

        if not _halo_checked:
            self._enforce_halo_basis(strict_soundness=strict_soundness)
        t_total0 = time.perf_counter()
        adapter = auto_comm(comm)
        fixed = dict(fixed_kwargs or {})

        if partition is None:
            n_global = self._resolve_total_size(adapter, inputs, total_size)
            part = self.partition(n_global, adapter.size, rank_splits=rank_splits)
        else:
            part = partition
            n_global = part.total_size

        sub = part.for_rank(adapter.rank)
        ax = self._axis
        h_lo, h_hi = self._halo
        runner = self._compile_runner_unchecked()

        # Classify distributed vs replicated inputs.
        inferred_run_dist: set[str] | None = None
        if self._distributed_inputs is None:
            term = getattr(self._schedule, "_term", None)
            if term is not None and hasattr(term, "params"):
                from loopty.verify.mpi_halo import _classify_distributed_inputs

                inferred_run_dist, _, _ = _classify_distributed_inputs(
                    term,
                    (ax,),
                    distributed_inputs=None,
                    halo_inputs=self._halo_inputs,
                    distributed_outputs=self._distributed_outputs,
                    halo_offset_arg=self._halo_offset_arg,
                    reduce_op=self._reduce_op,
                    declared_halos=(self._halo,),
                )
        dist_in_names: list[str] = []
        passthrough_in: dict[str, Any] = dict(fixed)
        for name, val in inputs.items():
            is_arr = isinstance(val, np.ndarray) and val.ndim > ax
            if self._distributed_inputs is not None:
                is_dist = name in self._distributed_inputs
            elif inferred_run_dist is not None:
                is_dist = (
                    name in inferred_run_dist
                    and is_arr
                    and int(val.shape[ax]) == sub.owned_len
                )
            else:
                is_dist = is_arr and int(val.shape[ax]) == sub.owned_len
            if is_dist:
                if not is_arr or int(val.shape[ax]) != sub.owned_len:
                    raise ValueError(
                        f"rank {adapter.rank}: distributed input {name!r} has "
                        f"axis-{ax} length {getattr(val, 'shape', None)}, "
                        f"expected {sub.owned_len}"
                    )
                dist_in_names.append(name)
            else:
                passthrough_in[name] = val

        if self._halo_inputs is not None:
            halo_in_set = set(self._halo_inputs)
        elif h_lo > 0 or h_hi > 0:
            halo_in_set = set(dist_in_names)
        else:
            halo_in_set = set()

        # Prepare local output buffers.
        out_dict: dict[str, np.ndarray] = {}
        if outputs is not None:
            for oname, oarr in outputs.items():
                out_dict[oname] = oarr
        else:
            inferred = _infer_output_names(
                self._schedule, set(inputs), set(fixed)
            )
            if not inferred:
                raise ValueError(
                    "could not infer output names; pass outputs={name: array}"
                )
            ref_in = (
                inputs[dist_in_names[0]]
                if dist_in_names
                else next(iter(inputs.values()))
            )
            for oname in inferred:
                out_dict[oname] = np.empty_like(ref_in)

        dist_out_names = (
            list(self._distributed_outputs)
            if self._distributed_outputs is not None
            else (
                []
                if self._reduce_op is not None
                else [
                    oname
                    for oname, oarr in out_dict.items()
                    if oarr.ndim > ax and int(oarr.shape[ax]) == sub.owned_len
                ]
            )
        )

        # Prepare reduction tracking metadata (identical across all ranks,
        # including empty-owned ranks, so collective calls always match).
        red_initial: dict[str, np.ndarray] = {}
        red_masks: dict[str, Any] = {}
        red_sentinels: dict[str, np.ndarray] = {}
        red_work: dict[str, np.ndarray] = {}
        if self._reduce_op is not None:
            term_sizes = _infer_term_sizes(self._schedule, inputs, out_dict, fixed)
            for oname, oarr in out_dict.items():
                if oname in dist_out_names:
                    continue
                red_initial[oname] = oarr.copy()
                mask = _static_reduced_write_mask(
                    self._schedule, oname, oarr.shape, term_sizes
                )
                red_masks[oname] = mask
                if mask is None:
                    sent = _make_sentinel_array(oarr)
                    red_sentinels[oname] = sent
                    red_work[oname] = sent.copy()

        def _finalize_allreduce(*, empty_rank: bool) -> float:
            if self._reduce_op is None:
                return 0.0
            t_ar0 = time.perf_counter()
            for oname, oarr in list(out_dict.items()):
                if oname in dist_out_names:
                    continue
                init_arr = red_initial[oname]
                mask = red_masks[oname]
                ident_val = _reduction_identity(self._reduce_op, oarr.dtype)
                if isinstance(mask, str) and mask == "ALL":
                    send_buf = (
                        np.full_like(oarr, ident_val) if empty_rank else oarr
                    )
                    reduced = allreduce_mpi(adapter, send_buf, op=self._reduce_op)
                    np.copyto(oarr, reduced)
                elif mask is not None:
                    if bool(mask.any()):
                        local_vals = (
                            np.full(int(mask.sum()), ident_val, dtype=oarr.dtype)
                            if empty_rank
                            else np.ascontiguousarray(oarr[mask])
                        )
                        reduced_vals = allreduce_mpi(
                            adapter, local_vals, op=self._reduce_op
                        )
                        np.copyto(oarr, init_arr)
                        oarr[mask] = reduced_vals
                    else:
                        np.copyto(oarr, init_arr)
                else:
                    local_written = (
                        np.zeros(oarr.shape, dtype=bool)
                        if empty_rank
                        else _written_mask_vs_sentinel(
                            red_work[oname], red_sentinels[oname]
                        )
                    )
                    any_written = (
                        allreduce_mpi(
                            adapter, local_written.astype(np.int8), op="max"
                        )
                        > 0
                    )
                    if bool(any_written.any()):
                        contrib = (
                            np.full_like(oarr, ident_val)
                            if empty_rank
                            else np.where(local_written, red_work[oname], ident_val)
                        )
                        reduced_vals = allreduce_mpi(
                            adapter,
                            np.ascontiguousarray(contrib[any_written]),
                            op=self._reduce_op,
                        )
                        np.copyto(oarr, init_arr)
                        oarr[any_written] = reduced_vals
                    else:
                        np.copyto(oarr, init_arr)
            return time.perf_counter() - t_ar0

        # Handle empty-owned rank (e.g. comm_size > total_size).
        if sub.owned_len == 0:
            t_allreduce = _finalize_allreduce(empty_rank=True)
            stats = MPIRunStats(
                t_pack=0.0,
                t_comm_post=0.0,
                t_interior_comp=0.0,
                t_wait=0.0,
                t_boundary_comp=0.0,
                overlap_ratio=0.0,
                bytes_sent=0,
                bytes_recv=0,
                t_unpack=0.0,
                t_allreduce=t_allreduce,
                t_total=time.perf_counter() - t_total0,
                rank=adapter.rank,
                comm_size=adapter.size,
                interior_elements=0,
                boundary_elements=0,
                ghost_elements=0,
                partition_fact=part.fact,
            )
            self._last_stats = stats
            return out_dict, stats

        # Stage 1: Allocate extended halo buffers, pack send slabs, post Isend/Irecv.
        t_pack0 = time.perf_counter()
        ext_buffers: dict[str, np.ndarray] = {}
        send_entries: list[tuple[int, int, np.ndarray]] = []
        recv_entries: list[tuple[str, RecvDescriptor, int, np.ndarray]] = []
        bytes_sent = 0
        bytes_recv = 0

        for name_idx, name in enumerate(sorted(halo_in_set)):
            local_arr = inputs[name]
            ext_shape = list(local_arr.shape)
            ext_shape[ax] = sub.extended_len
            ext_arr = np.empty(ext_shape, dtype=local_arr.dtype)
            ext_arr[
                _axis_slice(
                    ext_arr.ndim, ax, sub.owned_offset, sub.owned_offset + sub.owned_len
                )
            ] = local_arr
            ext_buffers[name] = ext_arr
            tag_stride = name_idx * 500_000

            for desc in sub.sends:
                slab = np.ascontiguousarray(
                    local_arr[
                        _axis_slice(
                            local_arr.ndim,
                            ax,
                            desc.local_range.start,
                            desc.local_range.end,
                        )
                    ]
                )
                send_entries.append((desc.dst_rank, desc.tag + tag_stride, slab))
                bytes_sent += slab.nbytes

            for rec in sub.recvs:
                r_shape = list(local_arr.shape)
                r_shape[ax] = rec.global_range.length
                rbuf = np.empty(r_shape, dtype=local_arr.dtype)
                recv_entries.append((name, rec, rec.tag + tag_stride, rbuf))
                bytes_recv += rbuf.nbytes
        t_pack = time.perf_counter() - t_pack0

        t_post0 = time.perf_counter()
        reqs: list[MPIRequest] = []
        # Post receives before sends to avoid eager-buffer deadlock on large messages.
        for _name, rec, tag, rbuf in recv_entries:
            reqs.append(adapter.irecv(rbuf, source=rec.src_rank, tag=tag))
        for dst_r, tag, slab in send_entries:
            reqs.append(adapter.isend(slab, dest=dst_r, tag=tag))
        t_comm_post = time.perf_counter() - t_post0

        def _exec_subrange(sub_rng: IndexRange, *, use_ghosts: bool) -> None:
            if sub_rng.is_empty:
                return
            sub_len = sub_rng.length
            loc_lo = sub_rng.start - sub.owned.start
            loc_hi = sub_rng.end - sub.owned.start

            # Determine left/right stencil pad around sub_rng.
            if self._periodic and adapter.size > 1:
                pad_lo = h_lo
                pad_hi = h_hi
            else:
                pad_lo = min(h_lo, sub_rng.start)
                pad_hi = min(h_hi, n_global - sub_rng.end)

            win_len = sub_len + pad_lo + pad_hi
            call_kw: dict[str, Any] = dict(passthrough_in)

            # Bind distributed inputs.
            for name in dist_in_names:
                local_arr = inputs[name]
                if name in ext_buffers:
                    ext_arr = ext_buffers[name]
                    ext_start = sub.owned_offset + loc_lo - pad_lo
                    ext_end = sub.owned_offset + loc_hi + pad_hi
                    if not use_ghosts:
                        # Runtime assertion mirroring the static ISL proof:
                        # interior execution must never touch ghost slots.
                        assert (
                            ext_start >= sub.owned_offset
                            and ext_end <= sub.owned_offset + sub.owned_len
                        ), (
                            f"interior window [{ext_start}, {ext_end}) touched "
                            f"ghost region outside [{sub.owned_offset}, "
                            f"{sub.owned_offset + sub.owned_len})"
                        )
                    win = np.ascontiguousarray(
                        ext_arr[_axis_slice(ext_arr.ndim, ax, ext_start, ext_end)]
                    )
                    call_kw[name] = win
                else:
                    if self._halo_offset_arg is not None:
                        call_kw[name] = np.ascontiguousarray(
                            local_arr[
                                _axis_slice(local_arr.ndim, ax, loc_lo, loc_hi)
                            ]
                        )
                    else:
                        call_kw[name] = _pad_non_halo_window(
                            local_arr, ax, loc_lo, loc_hi, pad_lo, pad_hi
                        )

            if self._halo_offset_arg is not None:
                call_kw[self._halo_offset_arg] = int(pad_lo)

            # Bind outputs (direct when zero-pad & contiguous; scratch otherwise).
            scratch_outs: list[tuple[str, np.ndarray]] = []
            for oname, oarr in out_dict.items():
                if oname in dist_out_names:
                    target_view = oarr[_axis_slice(oarr.ndim, ax, loc_lo, loc_hi)]
                    if self._halo_offset_arg is not None or (
                        pad_lo == 0 and pad_hi == 0
                    ):
                        if target_view.flags.c_contiguous:
                            call_kw[oname] = target_view
                        else:
                            tmp = np.ascontiguousarray(target_view).copy()
                            call_kw[oname] = tmp
                            scratch_outs.append((oname, tmp))
                    else:
                        w_shape = list(oarr.shape)
                        w_shape[ax] = win_len
                        tmp = np.zeros(w_shape, dtype=oarr.dtype)
                        tmp[_axis_slice(tmp.ndim, ax, pad_lo, pad_lo + sub_len)] = (
                            target_view
                        )
                        call_kw[oname] = tmp
                        scratch_outs.append((oname, tmp))
                else:
                    call_kw[oname] = red_work.get(oname, oarr)

            _invoke_runner(runner, call_kw)

            for oname, tmp in scratch_outs:
                oarr = out_dict[oname]
                if self._halo_offset_arg is not None or (pad_lo == 0 and pad_hi == 0):
                    oarr[_axis_slice(oarr.ndim, ax, loc_lo, loc_hi)] = tmp
                else:
                    oarr[_axis_slice(oarr.ndim, ax, loc_lo, loc_hi)] = tmp[
                        _axis_slice(tmp.ndim, ax, pad_lo, pad_lo + sub_len)
                    ]

        # Stage 2: Interior compute concurrently with in-flight MPI messages!
        if overlap and sub.has_interior:
            t_int0 = time.perf_counter()
            _exec_subrange(sub.interior, use_ghosts=False)
            t_interior_comp = time.perf_counter() - t_int0
        else:
            t_interior_comp = 0.0

        # Stage 3: Waitall + unpack received ghosts + boundary compute!
        t_wait0 = time.perf_counter()
        adapter.waitall(reqs)
        t_wait = time.perf_counter() - t_wait0

        t_unp0 = time.perf_counter()
        for name, rec, _tag, rbuf in recv_entries:
            ext_arr = ext_buffers[name]
            if rec.side == "left":
                dst_lo = rec.ghost_offset
            else:
                dst_lo = sub.owned_offset + sub.owned_len + rec.ghost_offset
            dst_hi = dst_lo + rec.global_range.length
            ext_arr[_axis_slice(ext_arr.ndim, ax, dst_lo, dst_hi)] = rbuf
        t_unpack = time.perf_counter() - t_unp0

        t_bnd0 = time.perf_counter()
        if overlap:
            for bnd_rng in sub.boundary_ranges:
                _exec_subrange(bnd_rng, use_ghosts=True)
        else:
            _exec_subrange(sub.owned, use_ghosts=True)
        t_boundary_comp = time.perf_counter() - t_bnd0

        # Stage 4: Optional collective allreduce for distributed reductions.
        t_allreduce = _finalize_allreduce(empty_rank=False)

        t_total = time.perf_counter() - t_total0
        overlap_ratio = _compute_overlap_ratio(
            t_interior_comp, t_wait, bytes_sent, bytes_recv
        )
        stats = MPIRunStats(
            t_pack=t_pack,
            t_comm_post=t_comm_post,
            t_interior_comp=t_interior_comp,
            t_wait=t_wait,
            t_boundary_comp=t_boundary_comp,
            overlap_ratio=overlap_ratio,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            t_unpack=t_unpack,
            t_allreduce=t_allreduce,
            t_total=t_total,
            rank=adapter.rank,
            comm_size=adapter.size,
            interior_elements=sub.interior_len if overlap else 0,
            boundary_elements=sub.boundary_len if overlap else sub.owned_len,
            ghost_elements=sub.left_ghost_len + sub.right_ghost_len,
            partition_fact=part.fact,
        )
        self._last_stats = stats
        return out_dict, stats

    def run_csr(
        self,
        comm: Any,
        *,
        plan: CSRHaloPlan,
        source_local: np.ndarray,
        output_local: np.ndarray,
        edge_arrays: Mapping[str, np.ndarray] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        row_ptr_arg: str = "row_ptr",
        col_idx_arg: str = "col_idx",
        source_arg: str = "x",
        output_arg: str = "y",
        index_dtype: Any = None,
        ragged: bool | None = None,
        overlap: bool = True,
        tag_base: int = 30_000,
    ) -> tuple[np.ndarray, MPIRunStats]:
        """Run 3-stage overlapped irregular CSR execution (FMM List-1/List-2, SpMV).

        Executes an unchanged Loopty CSR ``@kernel`` (either idiomatic
        ``Ragged("csr")`` via :class:`loopty.Rows` or flat ``row_ptr``/``col_idx``
        arrays) on the rank's strictly local interior rows concurrently with
        non-blocking ``neighbor_alltoallv`` ghost exchange, then completes
        ``waitall``, unpacks ghosts, and runs the same unchanged kernel on
        boundary rows!
        """
        import numpy as np

        t_total0 = time.perf_counter()
        adapter = auto_comm(comm)
        rh = plan.for_rank(adapter.rank)
        runner = self._compile_runner_unchecked()
        idx_dt = np.int32 if index_dtype is None else np.dtype(index_dtype)
        edges = dict(edge_arrays or {})
        fixed = dict(fixed_kwargs or {})

        # Auto-detect whether the target @kernel uses typed Ragged("csr") inputs.
        use_ragged = ragged
        if use_ragged is None:
            term = getattr(self._schedule, "_term", None)
            use_ragged = bool(
                term is not None
                and hasattr(term, "params")
                and any(
                    any(getattr(ptype, "ragged", ()))
                    for _pname, ptype in term.params
                )
            )
        rows_cls = None
        if use_ragged:
            from loopty.backends.compiled import Rows

            rows_cls = Rows

        # Stage 1: Pack & post irregular neighbor ghost exchange.
        ext_src, recv_map, reqs, b_sent, b_recv, t_pack, t_post = (
            _post_halo_exchange_csr(adapter, source_local, rh, tag_base=tag_base)
        )

        def _run_csr_subset(
            rows: tuple[int, ...],
            sub_rp: tuple[int, ...],
            sub_ci: tuple[int, ...],
            sub_edges: tuple[int, ...],
            src_buf: np.ndarray,
        ) -> None:
            if not rows:
                return
            rp_arr = np.asarray(sub_rp, dtype=idx_dt)
            ci_arr = np.asarray(sub_ci, dtype=idx_dt)
            row_idx = np.asarray(rows, dtype=np.intp)
            sub_out = np.ascontiguousarray(output_local[row_idx]).copy()
            call_kw: dict[str, Any] = dict(fixed)
            if use_ragged:
                assert rows_cls is not None
                call_kw[col_idx_arg] = rows_cls(ci_arr, offsets=rp_arr)
                if edges:
                    e_idx = np.asarray(sub_edges, dtype=np.intp)
                    for ename, earr in edges.items():
                        call_kw[ename] = rows_cls(
                            np.ascontiguousarray(earr[e_idx]), offsets=rp_arr
                        )
            else:
                call_kw[row_ptr_arg] = rp_arr
                call_kw[col_idx_arg] = ci_arr
                if edges:
                    e_idx = np.asarray(sub_edges, dtype=np.intp)
                    for ename, earr in edges.items():
                        call_kw[ename] = np.ascontiguousarray(earr[e_idx])
            call_kw[source_arg] = src_buf
            call_kw[output_arg] = sub_out
            _invoke_runner(runner, call_kw)
            output_local[np.asarray(rows, dtype=np.intp)] = sub_out

        # Stage 2: Interior CSR rows concurrently with in-flight ghost messages!
        if overlap and rh.interior_rows:
            t_int0 = time.perf_counter()
            _run_csr_subset(
                rh.interior_rows,
                rh.interior_row_ptr,
                rh.interior_col_idx,
                rh.interior_edge_indices,
                np.ascontiguousarray(ext_src[: rh.owned_len]),
            )
            t_interior_comp = time.perf_counter() - t_int0
        else:
            t_interior_comp = 0.0

        # Stage 3: Waitall + unpack ghosts + boundary CSR rows!
        t_wait, t_unpack = _complete_halo_exchange_csr(
            adapter, ext_src, recv_map, reqs, rh
        )

        t_bnd0 = time.perf_counter()
        if not overlap and rh.interior_rows:
            _run_csr_subset(
                rh.interior_rows,
                rh.interior_row_ptr,
                rh.interior_col_idx,
                rh.interior_edge_indices,
                ext_src,
            )
        if rh.boundary_rows:
            _run_csr_subset(
                rh.boundary_rows,
                rh.boundary_row_ptr,
                rh.boundary_col_idx,
                rh.boundary_edge_indices,
                ext_src,
            )
        t_boundary_comp = time.perf_counter() - t_bnd0

        t_total = time.perf_counter() - t_total0
        stats = MPIRunStats(
            t_pack=t_pack,
            t_comm_post=t_post,
            t_interior_comp=t_interior_comp,
            t_wait=t_wait,
            t_boundary_comp=t_boundary_comp,
            overlap_ratio=_compute_overlap_ratio(
                t_interior_comp, t_wait, b_sent, b_recv
            ),
            bytes_sent=b_sent,
            bytes_recv=b_recv,
            t_unpack=t_unpack,
            t_total=t_total,
            rank=adapter.rank,
            comm_size=adapter.size,
            interior_elements=len(rh.interior_rows) if overlap else 0,
            boundary_elements=(
                len(rh.boundary_rows)
                if overlap
                else len(rh.interior_rows) + len(rh.boundary_rows)
            ),
            ghost_elements=rh.n_ghosts,
            partition_fact=plan.fact,
        )
        self._last_stats = stats
        return output_local, stats

    def run_global_loopback(
        self,
        comm_size: int,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, np.ndarray] | None = None,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        simulated_latency_s: float = 0.0,
        overlap: bool = True,
        strict_soundness: bool | None = None,
    ) -> tuple[dict[str, np.ndarray], list[MPIRunStats]]:
        """Scatter global arrays, run concurrently on ``LoopbackMPIComm``, and gather.

        Ideal for deterministic multi-rank parity testing against single-rank
        reference runs across arbitrary ``comm_size`` without an external MPI
        launcher.
        """
        import numpy as np

        self._enforce_halo_basis(strict_soundness=strict_soundness)
        ax = self._axis
        inferred_dist_in: set[str] | None = None
        if self._distributed_inputs is None:
            term = getattr(self._schedule, "_term", None)
            if term is not None and hasattr(term, "params"):
                from loopty.verify.mpi_halo import _classify_distributed_inputs

                inferred_dist_in, _, _ = _classify_distributed_inputs(
                    term,
                    (ax,),
                    distributed_inputs=None,
                    halo_inputs=self._halo_inputs,
                    distributed_outputs=self._distributed_outputs,
                    halo_offset_arg=self._halo_offset_arg,
                    reduce_op=self._reduce_op,
                    declared_halos=(self._halo,),
                )
        candidates = (
            self._distributed_inputs
            if self._distributed_inputs is not None
            else (
                tuple(k for k in inputs if k in inferred_dist_in)
                if inferred_dist_in
                else tuple(inputs.keys())
            )
        )
        n_global: int | None = None
        for name in candidates:
            val = inputs.get(name)
            if isinstance(val, np.ndarray) and val.ndim > ax:
                n_global = int(val.shape[ax])
                break
        if n_global is None:
            raise ValueError(
                "cannot infer global axis length from inputs for loopback run"
            )

        part = self.partition(n_global, comm_size, rank_splits=rank_splits)
        # Pre-compile once before spawning threads so all ranks share one binary.
        self._compile_runner_unchecked()

        dist_in_set = (
            set(self._distributed_inputs)
            if self._distributed_inputs is not None
            else (
                {
                    k
                    for k, v in inputs.items()
                    if k in inferred_dist_in
                    and isinstance(v, np.ndarray)
                    and v.ndim > ax
                    and int(v.shape[ax]) == n_global
                }
                if inferred_dist_in is not None
                else {
                    k
                    for k, v in inputs.items()
                    if isinstance(v, np.ndarray)
                    and v.ndim > ax
                    and int(v.shape[ax]) == n_global
                }
            )
        )

        def _rank_entry(
            comm: LoopbackMPIComm,
        ) -> tuple[dict[str, np.ndarray], MPIRunStats]:
            sub = part.for_rank(comm.rank)
            local_inputs: dict[str, Any] = {}
            for k, v in inputs.items():
                if k in dist_in_set:
                    local_inputs[k] = np.ascontiguousarray(
                        v[_axis_slice(v.ndim, ax, sub.owned.start, sub.owned.end)]
                    )
                else:
                    local_inputs[k] = v

            local_outputs: dict[str, np.ndarray] | None = None
            if outputs is not None:
                local_outputs = {}
                for oname, oarr in outputs.items():
                    is_dist_out = (
                        oname in self._distributed_outputs
                        if self._distributed_outputs is not None
                        else self._reduce_op is None
                    )
                    if not is_dist_out:
                        local_outputs[oname] = oarr.copy()
                    else:
                        local_outputs[oname] = np.ascontiguousarray(
                            oarr[
                                _axis_slice(
                                    oarr.ndim, ax, sub.owned.start, sub.owned.end
                                )
                            ]
                        ).copy()

            return self.run(
                comm,
                inputs=local_inputs,
                outputs=local_outputs,
                total_size=n_global,
                partition=part,
                fixed_kwargs=fixed_kwargs,
                overlap=overlap,
                _halo_checked=True,
            )

        per_rank = LoopbackMPIComm.run_world(
            comm_size, _rank_entry, simulated_latency_s=simulated_latency_s
        )
        stats_list = [st for _, st in per_rank]
        out_names = list(per_rank[0][0].keys())
        gathered: dict[str, np.ndarray] = {}
        for oname in out_names:
            if self._reduce_op is not None:
                # All ranks hold the identical reduced output; copy rank 0's result.
                res = per_rank[0][0][oname].copy()
                if outputs is not None and oname in outputs:
                    np.copyto(outputs[oname], res)
                    gathered[oname] = outputs[oname]
                else:
                    gathered[oname] = res
            else:
                parts = [per_rank[r][0][oname] for r in range(comm_size)]
                non_empty = [arr for arr in parts if arr.shape[ax] > 0]
                cat = (
                    np.concatenate(non_empty, axis=ax)
                    if non_empty
                    else parts[0].copy()
                )
                if outputs is not None and oname in outputs:
                    np.copyto(outputs[oname], cat)
                    gathered[oname] = outputs[oname]
                else:
                    gathered[oname] = cat

        return gathered, stats_list

    def emit_c_driver(
        self,
        *,
        kernel_name: str | None = None,
        dtype: str = "double",
        embed_kernel: bool = False,
        irregular_csr: bool = False,
        strict_soundness: bool | None = None,
    ) -> str:
        """Emit a standalone C99 + MPI 3-stage overlapped driver for this schedule."""
        if not irregular_csr:
            self._enforce_halo_basis(strict_soundness=strict_soundness)
        return emit_mpi_halo_driver_c(
            self._schedule,
            halo=self._halo,
            periodic=self._periodic,
            reduce_op=self._reduce_op,
            kernel_name=kernel_name,
            dtype=dtype,
            embed_kernel=embed_kernel,
            irregular_csr=irregular_csr,
        )
