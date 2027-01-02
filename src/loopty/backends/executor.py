"""Running kernels: the loopy executor and the differential test."""

from __future__ import annotations

import functools
import math
import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.ir.contract import (
    check_arguments,
    checked_storage,
    inherited_storage,
    stored_array,
    stored_row_counts,
    writeable_outputs,
)
from loopty.ir.quiet import ignored_warnings
from loopty.ir.term import ArrType, Term
from loopty.verify.isl_reading import declining
from loopty.verify.tolerance import (
    TOLERANCE,
    TOLERANCE_FLOOR,
    described,
    disagreement,
    output_class,
)

if TYPE_CHECKING:
    from loopty.backends.lower import Lowering
    from loopty.ir.domain import Fixed
    from loopty.ir.layout import Layout

__all__ = [
    "TOLERANCE",
    "ArgumentPlan",
    "LoopyExecutor",
    "agreement",
    "differences",
    "emit_code",
    "exactness_of_output",
    "for_device",
    "process_queue",
]

def _resolve(
    obj: Any,
    target: str | None = None,
    *,
    running: bool = True,
    checked_by_calls: bool | None = None,
) -> tuple[Term, Any, Lowering, str]:
    """The term, the loopy kernel, the lowering and the target of ``obj``.

    ``checked_by_calls`` says whether the calls check an undecided access on their
    arguments. Without it, those of code that is run here do.
    """
    from loopty.schedule import Schedule
    from loopty.verify.decided import check_basis
    from loopty.verify.tolerance_claim import check_claim

    if checked_by_calls is None:
        checked_by_calls = running

    if isinstance(obj, Schedule):
        if target is not None and target != obj.target:
            raise ValueError(
                f"schedule {obj!r} was built for target {obj.target!r}, "
                f"not {target!r}; use schedule.retarget({target!r}) to check "
                "every cast again against that target"
            )
        # Asked before loopy is, so that an accepted-but-unbuildable schedule
        # names the limit it hits instead of throwing from code generation.
        obj.require_buildable()
        check_basis(obj, checked_by_calls=checked_by_calls)
        # A device schedule built where pyopencl is not installed is checked,
        # and its code generated, there, and run where pyopencl is.
        if running:
            from loopty.backends.lower import require_pyopencl

            require_pyopencl(obj.kernel)
        kernel = obj.kernel
        if obj.target == "opencl":
            from loopty.backends.lower import lower_opencl_vector_axes

            kernel = lower_opencl_vector_axes(kernel)
        elif obj.target in ("c", "c-source", "wasm"):
            from loopty.backends.targets import order_ilp_privatization

            kernel = order_ilp_privatization(kernel, getattr(obj, "_order", ()))
        return obj.term, kernel, obj.lowering, obj.target
    term = obj if isinstance(obj, Term) else getattr(obj, "term", None)
    if term is None and hasattr(obj, "trace"):
        term = obj.trace()
    if not isinstance(term, Term):
        raise TypeError(f"{obj!r} is neither a kernel, a schedule, nor a term")
    check_claim(obj, target)
    check_basis(term, checked_by_calls=checked_by_calls)
    from loopty.backends.lower import lower_generic, require_pyopencl
    from loopty.ir.library import _VERSION
    from loopty.schedule.hoist import hoist_invariants

    # A kernel's term never changes, and its lowering changes only when a
    kept = (
        obj.__dict__.setdefault("_lowered_by_target", {})
        if hasattr(obj, "__dict__")
        else {}
    )
    target = target or "c"
    entry = kept.get(target)
    if entry is None or entry[0] is not term or entry[3] != _VERSION[0]:
        lowering = lower_generic(term, target)
        kept[target] = (
            term, lowering, hoist_invariants(lowering.kernel), _VERSION[0]
        )
    _term, lowering, hoisted, _registrations = kept[target]
    if running:
        require_pyopencl(lowering.kernel)
    return term, hoisted, lowering, target


#: loopy's compiled-code executors, by the translation unit they run.
_EXECUTORS: dict[int, tuple[Any, Any]] = {}


def _executor_of(kernel: Any) -> Any:
    """The executor of ``kernel``, made once per translation unit and kept."""
    entry = _EXECUTORS.get(id(kernel))
    if entry is not None and entry[0] is kernel:
        return entry[1]
    if len(_EXECUTORS) >= 512:
        _EXECUTORS.clear()
    from loopty.backends.names import executor as safe_executor

    made = safe_executor(kernel)
    _EXECUTORS[id(kernel)] = (kernel, made)
    return made


def _off_the_stack(
    kernel: Any, term: Term, supplied: Mapping[str, Any] | None = None,
    temporary_sizes: Mapping[str, int] | None = None,
) -> tuple[Any, dict[str, tuple[tuple[int, ...], np.dtype]]]:
    """``kernel`` on a C target with a program's arrays as arguments (#62)."""
    from loopty.backends.lower import heap_temporaries
    from loopty.ir.contract import resolve_sizes

    if not term.temporaries:
        return kernel, {}
    sizes = None
    if supplied is not None:
        sizes = resolve_sizes(dict(term.params), supplied)
        sizes.update(temporary_sizes or {})
    return heap_temporaries(kernel, term, sizes)


def require_cells(name: str, cells: int, where: str) -> None:
    """Refuse an array with more cells than a kernel counts in 32 bits."""
    if cells > np.iinfo(np.int32).max:
        raise ValueError(
            f"{name} spans {cells} cells, and {where} counts them in 32 bits, up to "
            f"{np.iinfo(np.int32).max}. Pass fewer cells at a time, or use the C "
            "target, which counts them in 64"
        )


def _as_numpy(
    value: Any, dtype: np.dtype | None = None, name: str = "array"
) -> np.ndarray:
    """A numpy view of an argument, unwrapping a runtime :class:`~loopty.ir.arr.Arr`."""
    from loopty.ir.arr import Arr

    if isinstance(value, Arr):
        value = value.numpy()
    array = np.asarray(value)
    if dtype is not None and array.dtype != dtype:
        if array.dtype.kind == "c" and np.dtype(dtype).kind != "c":
            array = array.real
        return stored_array(name, array, dtype)
    return np.ascontiguousarray(array)


def _as_scalar(value: Any, dtype: np.dtype | None = None) -> Any:
    """A scalar argument as loopy's invoker takes it for a ``dtype`` argument."""
    if isinstance(value, np.ndarray) and not value.ndim:
        value = value[()]  # a pointer to it is no number
    if dtype is None:
        return value
    try:
        got = np.asarray(value).dtype
    except (TypeError, ValueError, OverflowError):
        return value
    want = np.dtype(dtype)
    if np.ndim(value) or got.kind not in "bfc":
        return value
    if got.kind == "c" and want.kind != "c":
        value = np.real(value)
    if want.kind in "iu":
        return int(value)
    return value


def _copy(value: Any) -> Any:
    """A private copy of an argument, so that a reference run cannot be seen."""
    from loopty.ir.arr import Arr

    if isinstance(value, Arr):
        return value.copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _entry_offsets(term: Term, lowering: Lowering) -> dict[str, str]:
    """The offsets each ragged argument is compared with when the run starts."""
    deferred = set(term.deferred_offsets)
    return {
        array: offsets
        for array, offsets in lowering.ragged.items()
        if offsets not in deferred
    }


def _declared_layouts(
    term: Term, lowering: Lowering, supplied: Mapping[str, Any]
) -> dict[str, Fixed]:
    """The declared domain of every array argument over one, at the call's sizes."""
    from loopty.ir.arr import Arr
    from loopty.ir.contract import resolve_sizes

    if not lowering.storage:
        return {}
    types = dict(term.params)
    sizes = resolve_sizes(types, supplied)
    out: dict[str, Fixed] = {}
    for name in lowering.storage:
        if name in lowering.temporary_sizes:
            domain = term.array_types[name].domain
        else:
            value = supplied.get(name)
            if not (isinstance(value, Arr) and value.domain is not None):
                continue
            domain = types[name].domain
        out[name] = domain.fixed({size: sizes[size] for size in domain.size_names()})
    return out


def _call_arguments(
    term: Term,
    lowering: Lowering,
    args: tuple,
    kwargs: dict,
    layouts: Mapping[str, Fixed] | None = None,
) -> dict[str, np.ndarray]:
    """Match positional and keyword arguments to the term's parameters."""
    plan = ArgumentPlan(term, lowering)
    supplied = plan.supplied(args, kwargs)
    if layouts is None:
        layouts = _declared_layouts(term, lowering, supplied)
    return plan.host_call(supplied, layouts)


class ArgumentPlan:
    """Which loopy arguments a term's parameters become, worked out once."""

    def __init__(self, term: Term, lowering: Lowering) -> None:
        entry = lowering.kernel.default_entrypoint
        self.term = term
        self.lowering = lowering
        self.names = tuple(name for name, _ in term.params)
        self.types = dict(term.params)
        #: The numpy dtype of each kernel argument, as the lowering declares it.
        self.dtypes = {
            arg.name: arg.dtype.numpy_dtype
            for arg in entry.args
            if arg.dtype is not None
        }
        #: The arguments loopy declares without a shape: flat buffers.
        self.shapeless = frozenset(
            arg.name for arg in entry.args if getattr(arg, "shape", "missing") is None
        )
        #: Every argument the kernel declares.
        self.declared = frozenset(arg.name for arg in entry.args)
        #: Parameters a math step left unread, which the kernel may not take.
        self.omittable = frozenset(term.omittable_inputs)

    def supplied(self, args: tuple, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """Positional arguments in parameter order, then keyword arguments, by name."""
        supplied: dict[str, Any] = dict(zip(self.names, args, strict=False))
        supplied.update(kwargs)
        return supplied

    def set_aside(self, name: str) -> bool:
        """Whether ``name`` is a parameter the compiled code takes no argument for."""
        return name in self.omittable and name not in self.declared

    def sized(
        self,
        layouts: Mapping[str, Fixed],
        sizes: Mapping[str, int],
        aside: bool,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """The arguments the call's sizes alone determine."""
        lowering = self.lowering
        fixed: dict[str, Any] = {}
        for name, table in lowering.tables.items():
            layout = layouts.get(name)
            if layout is not None and table in self.declared:
                fixed[table] = _as_numpy(
                    layout.table(), self.dtypes.get(table), table
                )
        for name, length in lowering.temporary_sizes.items():
            shape = layouts[name].storage_shape(lowering.storage[name])
            # An empty logical domain visits no cells. One inert physical slot
            # lets the C wrapper and OpenCL allocator accept the same buffer.
            fixed[length] = max(1, math.prod(shape))
        for argument, (array, piece) in lowering.bases.items():
            layout = layouts[array]
            packed = lowering.storage[array] == "packed"
            starts = layout.table_bases if packed else layout.box_bases
            fixed[argument] = starts[piece]
        values: dict[str, int] = {}
        if lowering.storage or aside or self.shapeless:
            # a size carried only by a set-aside, packed, or shapeless array
            # has no loopy shape left to be read off
            values = {
                name: sizes[name] for name in lowering.value_args if name in sizes
            }
        return fixed, values

    def host_call(
        self, supplied: Mapping[str, Any], layouts: Mapping[str, Fixed]
    ) -> dict[str, Any]:
        """The arguments of the kernel for numpy values, converted where they differ."""
        from loopty.ir.arr import Arr
        from loopty.ir.contract import resolve_sizes

        lowering = self.lowering
        dtypes = self.dtypes
        out: dict[str, Any] = {}
        aside = False
        for name, value in supplied.items():
            if self.set_aside(name):
                # a math step left it unread, and the compiled code takes no such
                # argument (loopty.ir.term.Term.set_aside)
                aside = True
                continue
            if isinstance(value, Arr) and value.domain is not None:
                storage = lowering.storage.get(name, "box")
                buffer = value.stored(storage, layouts[name])
                if name in self.shapeless and isinstance(storage, str):
                    buffer = buffer.reshape(-1)
                out[name] = _as_numpy(buffer, dtypes.get(name), name)
                continue
            if isinstance(value, Arr) and value.is_ragged:
                offsets = lowering.ragged.get(name)
                if offsets is not None and offsets not in supplied:
                    out[offsets] = _as_numpy(
                        value.offsets, dtypes.get(offsets), f"{name}.offsets"
                    )
            scalar = np.ndim(value) == 0 and not isinstance(
                self.types.get(name), ArrType
            )
            if isinstance(value, np.ndarray | Arr) and not scalar:
                out[name] = _as_numpy(value, dtypes.get(name), name)
            else:
                out[name] = _as_scalar(value, dtypes.get(name))
        sizes = (
            resolve_sizes(self.types, supplied)
            if lowering.storage or aside or self.shapeless
            else {}
        )
        fixed, values = self.sized(layouts, sizes, aside)
        out.update(fixed)
        for name, owner in self.term.stored_counts:
            if name not in self.declared:
                continue
            physical = stored_row_counts(owner, supplied, lowering.results)
            out[name] = _as_numpy(physical, dtypes.get(name), name)
        for flag in lowering.checks:
            # A checked point's flag starts clear; see loopty.ir.compose.
            out[flag] = np.zeros(1, dtype=dtypes.get(flag, np.dtype(np.int32)))
        for name, value in values.items():
            out.setdefault(name, value)
        return out


@contextmanager
def _quiet_parameter_finder() -> Iterator[None]:
    """Silence loopy's ``ParameterFinderWarning`` while a kernel is called."""
    from loopy.diagnostic import ParameterFinderWarning

    with ignored_warnings(category=ParameterFinderWarning):
        yield


def _pad_empty_arrays(
    call: dict, lowering: Lowering
) -> tuple[dict, dict[str, np.ndarray]]:
    """Give a shapeless zero-length array one cell, and keep the original."""
    shapeless = {
        arg.name
        for arg in lowering.kernel.default_entrypoint.args
        if getattr(arg, "shape", "missing") is None
    }
    originals: dict[str, np.ndarray] = {}
    out = dict(call)
    for name, value in call.items():
        if name in shapeless and isinstance(value, np.ndarray) and value.size == 0:
            originals[name] = value
            out[name] = np.zeros(1, dtype=value.dtype)
    return out, originals


def _check_assumptions(obj: Any, term: Any, supplied: dict[str, Any]) -> None:
    """Refuse a call whose sizes break what its schedule assumed of them."""
    from loopty.ir.contract import resolve_sizes

    if term.size_conditions:
        from loopty.ir.size_conditions import check_size_conditions

        check_size_conditions(
            term.name, term.size_conditions, resolve_sizes(dict(term.params), supplied)
        )
    assumed = getattr(obj, "assumptions", ())
    if not assumed:
        return
    from loopty.ir.expr import eval_expr
    from loopty.ir.visitor import expr_vars

    sizes = resolve_sizes(dict(term.params), supplied)
    for expr in assumed:
        names = set(expr_vars(expr))
        missing = sorted(names - set(sizes))
        if missing:
            raise ValueError(
                f"{obj!r} assumes {expr} of its sizes, and {', '.join(missing)} is "
                "not read off the arguments, so the assumption cannot be checked"
            )
        if not eval_expr(expr, sizes):
            at = ", ".join(f"{name} = {sizes[name]}" for name in sorted(names))
            raise ValueError(
                f"{obj!r} assumes {expr} of its sizes, and here {at}: its casts "
                "were checked, and its code generated, where the assumption holds"
            )


def _check_allocations(term: Term, supplied: Mapping[str, Any]) -> None:
    """Check each allocation in source order and run its prefix on failure."""
    from loopty.ir.contract import made_extents, made_fibers, resolve_sizes
    from loopty.ir.interpret import interpret

    sizes = resolve_sizes(dict(term.params), supplied)
    fibers = {}
    for fiber in term.fibers:
        fibers.setdefault(fiber.made, []).append(fiber)
    for name, typ in term.temporaries:
        try:
            made_fibers(fibers.get(name, ()), sizes)
            made_extents(((name, typ),), sizes)
        except (ValueError, IndexError):
            # The failed allocation cannot appear even as an unused compiled
            born = next((s for s in term.stmts if s.id == f"{name}.zeros"), None)
            if born is not None:
                stmts = tuple(s for s in term.stmts if s.order[0] < born.order[0])
                if stmts:
                    written = {s.assignee.array for s in stmts}
                    prefix = replace(
                        term,
                        stmts=stmts,
                        temporaries=tuple(
                            t for t in term.temporaries if t[0] in written
                        ),
                        requirements=tuple(
                            r for r in term.requirements if r.flag in written
                        ),
                    )
                    interpret(prefix, supplied)
            raise


#: The queue of :func:`process_queue`, with the id of the process that made it.
_PROCESS_QUEUE: list[tuple[int, Any]] = []
_PROCESS_LOCK = threading.Lock()
#: Queues a child made by ``fork`` inherited from its parent: kept and never
_INHERITED_QUEUES: list[tuple[int, Any]] = []


def _forget_the_parents_queue() -> None:
    """In a child made by ``fork``, set the parent's queue and lock aside."""
    global _PROCESS_LOCK
    _PROCESS_LOCK = threading.Lock()
    _INHERITED_QUEUES.extend(_PROCESS_QUEUE)
    _PROCESS_QUEUE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_the_parents_queue)


def process_queue() -> Any:
    """The queue every OpenCL run of the process without one of its own is made on."""
    pid = os.getpid()
    with _PROCESS_LOCK:
        if not _PROCESS_QUEUE or _PROCESS_QUEUE[0][0] != pid:
            import pyopencl as cl  # noqa: PLC0415 - deliberately local

            _INHERITED_QUEUES.extend(_PROCESS_QUEUE)
            context = cl.create_some_context(interactive=False)
            _PROCESS_QUEUE[:] = [(pid, cl.CommandQueue(context))]
        return _PROCESS_QUEUE[0][1]


#: What the drivers seen so far are known to get wrong, by the device.
_DEVICE_FAULTS: dict[Any, tuple[str, tuple[Any, ...]]] = {}


def _device_faults(device: Any) -> tuple[str, tuple[Any, ...]]:
    """What a message calls ``device``, and the known faults tried on it.

    Only PoCL on a CPU has known faults, so no other driver is asked anything.
    """
    key = getattr(device, "int_ptr", device)
    known = _DEVICE_FAULTS.get(key)
    if known is None:
        import pyopencl as cl  # noqa: PLC0415 - deliberately local

        from loopty.backends.known_faults import device_of, examine_opencl_device

        platform = device.platform
        known = ("", ())
        if platform.name == "Portable Computing Language" and (
            device.type & cl.device_type.CPU
        ):
            asked = device_of(device)
            known = (asked.title, examine_opencl_device(asked))
        _DEVICE_FAULTS[key] = known
    return known


def _pocl_needs_opt_disable(kernel: Any, lowering: Lowering) -> bool:
    """Whether ``kernel`` has a sum that PoCL 7.x is known to get wrong."""
    import islpy as isl
    import loopy as lp

    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.verify.named import domains_of

    entry = lowering.kernel.default_entrypoint
    sched = kernel.default_entrypoint
    if any(
        insn.predicates and insn.reduction_inames()
        for insn in (*entry.instructions, *sched.instructions)
    ):
        return True
    if not lowering.row_length_inits:
        return False
    row_lengths = set(lowering.row_length_inits)
    ragged_inames = {
        name
        for domain in domains_of(entry)
        if row_lengths.intersection(domain.get_var_names(isl.dim_type.param))
        for name in domain.get_var_names(isl.dim_type.set)
    }
    if not ragged_inames:
        return False
    from loopy.kernel.data import GroupInameTag, LocalInameTag

    hw_inames = {
        name
        for name, iname in sched.inames.items()
        if any(isinstance(tag, (GroupInameTag, LocalInameTag)) for tag in iname.tags)
    }
    for insn in entry.instructions:
        if not (
            isinstance(insn, lp.Assignment)
            and isinstance(insn.assignee, SUBSCRIPT_TYPES)
            and insn.reduction_inames() & ragged_inames
        ):
            continue
        if insn.assignee.aggregate.name in insn.read_dependency_names():
            continue
        sched_insn = sched.id_to_insn.get(insn.id)
        within = (
            sched_insn.within_inames
            if sched_insn is not None
            else insn.within_inames
        )
        if within - hw_inames:
            return True
    return False


def _adapt_vectorized_opencl_call(
    kernel: Any,
    call: Mapping[str, Any],
    *,
    sizes: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    """Zero-copy reshape arrays for OpenCL ``GlobalArg``s with ``VectorArrayDimTag``."""
    from loopy.kernel.array import VectorArrayDimTag

    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        VAR_TYPES,
    )

    if not hasattr(kernel, "default_entrypoint"):
        return dict(call), {}
    entry = kernel.default_entrypoint
    vec_args: list[tuple[Any, int]] = []
    for arg in entry.args:
        dim_tags = getattr(arg, "dim_tags", None)
        shape = getattr(arg, "shape", None)
        if (
            dim_tags
            and shape
            and len(dim_tags) == len(shape)
            and isinstance(dim_tags[-1], VectorArrayDimTag)
            and isinstance(shape[-1], int)
        ):
            vec_args.append((arg, shape[-1]))
    if not vec_args:
        return dict(call), {}

    adapted = dict(call)
    orig_shapes: dict[str, tuple[int, ...]] = {}
    value_arg_names = {
        a.name for a in entry.args if not hasattr(a, "shape") or a.shape is None
    }
    if sizes:
        for sname, sval in sizes.items():
            if sname in value_arg_names and sname not in adapted:
                adapted[sname] = sval

    for arg, width in vec_args:
        val = adapted.get(arg.name)
        if val is None or not hasattr(val, "shape"):
            continue
        shape = tuple(val.shape)
        if len(shape) != len(arg.shape) - 1:
            continue
        last = shape[-1]
        if last % width != 0:
            raise ValueError(
                f"vectorized OpenCL argument {arg.name!r} requires innermost "
                f"dimension divisible by {width}, got {last}"
            )
        byte_offset = getattr(val, "offset", 0)
        if byte_offset and byte_offset % (width * val.dtype.itemsize) != 0:
            raise ValueError(
                f"vectorized OpenCL argument {arg.name!r} requires byte offset "
                f"aligned to {width * val.dtype.itemsize} bytes, got {byte_offset}"
            )
        orig_shapes[arg.name] = shape
        adapted[arg.name] = val.reshape((*shape[:-1], last // width, width))
        for axis_idx, dim_expr in enumerate(arg.shape[:-2]):
            if (
                isinstance(dim_expr, VAR_TYPES)
                and dim_expr.name in value_arg_names
                and dim_expr.name not in adapted
            ):
                adapted[dim_expr.name] = shape[axis_idx]
        last_outer = arg.shape[-2]
        if (
            isinstance(last_outer, FLOORDIV_TYPES)
            and isinstance(last_outer.numerator, VAR_TYPES)
            and last_outer.denominator == width
            and last_outer.numerator.name in value_arg_names
            and last_outer.numerator.name not in adapted
        ):
            adapted[last_outer.numerator.name] = last
    return adapted, orig_shapes


def device_flags(
    kernel: Any, lowering: Lowering, name: str, found: tuple[Any, ...]
) -> list[str]:
    """The options that keep ``kernel`` from the faults ``found`` on device ``name``."""
    if all(finding.outcome.state == "right" for finding in found):
        return []
    from loopty.backends.known_faults import flags_that_avoid
    from loopty.backends.wasm import _cached_loopy_device_code

    with declining():
        code = _cached_loopy_device_code(kernel, lowering)
    hits = [f for f in found if f.fault.can_hit is None or f.fault.can_hit(code)]
    entry = kernel.default_entrypoint
    refused = f"{entry.name} is such a kernel, so loopty does not build it there"
    flags = flags_that_avoid(hits, name, refused=refused)
    if not hits and _pocl_needs_opt_disable(kernel, lowering):
        flags = tuple(flag for finding in found for flag in finding.flags)
    return [flag for flag in flags if flag not in entry.options.build_options]


def for_device(kernel: Any, lowering: Lowering, device: Any) -> Any:
    """``kernel`` as it is built for ``device``.

    A kernel that a known fault of the driver can hit is built with the flag that
    avoids it, which makes it slower, or refused if no flag does. Other kernels are
    built as they are.
    """
    import loopy as lp

    new = list(device_flags(kernel, lowering, *_device_faults(device)))
    options = list(kernel.default_entrypoint.options.build_options)
    combined = [*options, *new]
    if (
        "-cl-opt-disable" in combined
        and "-DLOOPTY_OPENCL_NO_SUBGROUP_BALLOT" not in combined
    ):
        from loopty.ir.subgroup import _insn_uses_subgroup_ir

        if any(
            _insn_uses_subgroup_ir(insn)
            for insn in kernel.default_entrypoint.instructions
        ):
            new.append("-DLOOPTY_OPENCL_NO_SUBGROUP_BALLOT")
    return lp.set_options(kernel, build_options=[*options, *new]) if new else kernel


def check_call(
    obj: Any, term: Term, kernel: Any, lowering: Lowering, supplied: dict[str, Any]
) -> Any:
    """Raise what a call of ``obj`` on ``supplied`` raises before it runs.

    What comes back is ``None``, or the refusal of a call that a program makes after a
    checked point, which is raised only if the program gets there.
    """
    from loopty.verify.refusal import refuse_where_native_does_cached

    check_arguments(
        dict(term.params),
        supplied,
        _entry_offsets(term, lowering),
        written=lowering.results,
        deferred_counts=term.deferred_counts,
    )
    # The differential runs on copies; a run writes in place.
    writeable_outputs(dict(term.params), supplied, lowering.results)
    inherited_storage(term.array_types, term.temporaries_like, supplied)
    checked_storage(term, supplied)
    _check_assumptions(obj, term, supplied)
    if term.temporaries:
        _check_allocations(term, supplied)
    return refuse_where_native_does_cached(
        term, supplied, kernel=kernel, lowering=lowering
    )


class LoopyExecutor:
    """The executor loopty registers under ``lanky.executors``."""

    name = "loopy"

    def __init__(self, target: str | None = None, queue: Any = None) -> None:
        if queue is not None and target not in (None, "opencl"):
            raise ValueError(
                f"a queue is an OpenCL device's, and the target here is {target!r}; "
                "give the queue to an executor for target 'opencl'"
            )
        self.target = "opencl" if queue is not None else target
        #: The pyopencl queue an OpenCL run is made on, the caller's. ``None``
        self.queue = queue

    def trust_class(self) -> str:
        """Running is evidence, not proof: an execution is a test."""
        return "test"

    def run(self, obj: Any, /, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        """Lower ``obj``, compile it for its target, and run it."""
        if (getattr(obj, "_split_complex_meta", None)
                or getattr(obj, "_storage_metas", ())):
            from loopty.schedule.split_complex import taking_arguments

            run = taking_arguments(functools.partial(self._run, obj), obj)
            return run(*args, **kwargs)
        return self._run(obj, *args, **kwargs)

    @declining()
    def _run(self, obj: Any, /, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        term, kernel, lowering, target_name = _resolve(obj, self.target)
        names = [name for name, _ in term.params]
        supplied = {**dict(zip(names, args, strict=False)), **kwargs}
        if term.result is not None and term.result not in supplied:
            # A rule's value is written into a one-cell array of its term's,
            # which nobody calling the rule passes (loopty.ir.calls).
            from loopty.verify.faithful import with_result

            kwargs = {**kwargs, term.result: with_result(term, {})[term.result]}
            supplied[term.result] = kwargs[term.result]
        refused = check_call(obj, term, kernel, lowering, supplied)
        if refused is not None:
            # A program's call refused after a checked point (#176): natively
            from loopty.ir.compose import stopped_at

            stopped, flag = stopped_at(term, refused.statement)
            term, kernel, lowering, _target = _resolve(stopped, target_name)
            supplied[flag] = np.ones(1, dtype=np.int64)
            kwargs = {**kwargs, flag: supplied[flag]}
        from loopty.verify.refusal import naming_the_fix

        layouts = _declared_layouts(term, lowering, supplied)
        call = _call_arguments(term, lowering, args, kwargs, layouts)
        call, empty = _pad_empty_arrays(call, lowering)
        if target_name != "opencl":
            lengths = {arg: call[arg] for arg in lowering.temporary_sizes.values()}
            kernel, heap = _off_the_stack(kernel, term, supplied, lengths)
            for name, (shape, dtype) in heap.items():
                call[name] = np.zeros(shape, dtype=dtype)
        with naming_the_fix(lowering), _quiet_parameter_finder():
            if target_name == "opencl":
                out = self._run_opencl(kernel, lowering, call)
            elif target_name == "wasm":
                out = self._run_wasm(kernel, lowering, call)
            else:
                out = self._run_c(_executor_of(kernel), lowering, call)
        for name, original in empty.items():
            # The pad is not a result: an empty output stays empty, so that a
            # caller comparing outputs sees the array it passed in.
            if name in out:
                out[name] = original
        failed = [
            (flag, message)
            for flag, message in lowering.checks.items()
            if np.asarray(out.pop(flag)).reshape(-1)[0]
        ]
        self._write_back(supplied, out, lowering.storage, layouts)
        for name in out:
            # An output over a domain is its cells, whatever layout it ran in.
            if name in lowering.storage:
                out[name] = supplied[name].cells()
        if refused is not None and not any(
            flag in refused.checks for flag, _message in failed
        ):
            # The checked points before the refused call passed, so natively
            raise refused
        if failed:
            # A checked point of a program: the statements after it did not
            raise ValueError(failed[0][1])
        return out

    def _collect(
        self, lowering: Lowering, call: dict, results: Any
    ) -> dict[str, np.ndarray]:
        """Name loopy's returned arrays, and write them back into the inputs."""
        if not isinstance(results, tuple):  # pragma: no cover - loopy returns tuples
            results = (results,)
        if len(results) != len(lowering.outputs):
            raise RuntimeError(
                f"{lowering.name} returned {len(results)} arrays for "
                f"{len(lowering.outputs)} outputs {lowering.outputs}"
            )
        out: dict[str, np.ndarray] = {}
        for name, value in zip(lowering.outputs, results, strict=True):
            out[name] = value
            given = call.get(name)
            if isinstance(given, np.ndarray) and given.shape == np.shape(value):
                given[...] = value
        return out

    @staticmethod
    def _write_back(
        supplied: dict,
        results: dict,
        storage: dict[str, str | Layout] | None = None,
        layouts: Mapping[str, Fixed] | None = None,
    ) -> None:
        """Copy the outputs into the arrays the caller handed in."""
        from loopty.ir.arr import Arr

        storage = storage or {}
        layouts = layouts or {}
        for name, value in results.items():
            given = supplied.get(name)
            if isinstance(given, Arr) and given.domain is not None:
                given.load(storage.get(name, "box"), value, layouts.get(name))
            elif isinstance(given, Arr):
                given.numpy()[...] = np.asarray(value).reshape(given.numpy().shape)
            elif isinstance(given, np.ndarray) and given is not value:
                result = np.asarray(value)
                if result.size == given.size:
                    given[...] = result.reshape(given.shape)

    def _run_c(
        self, executor: Any, lowering: Lowering, call: dict
    ) -> dict[str, np.ndarray]:
        """Launch the checked, laid-out host call on its cached executor."""
        _event, results = executor(**call)
        return self._collect(lowering, call, results)

    def _run_wasm(
        self, kernel: Any, lowering: Lowering, call: dict
    ) -> dict[str, np.ndarray]:
        """Compile and launch a checked ``target='wasm'`` kernel via
        ``loopty.backends.wasm``."""
        from loopty.backends.wasm import _execute_lowered_wasm

        results = _execute_lowered_wasm(kernel, lowering, call)
        return self._collect(lowering, call, results)

    def _run_opencl(
        self, kernel: Any, lowering: Lowering, call: dict
    ) -> dict[str, np.ndarray]:
        """Run on a device: the executor's queue, or the process's."""
        from loopty.backends.names import executor as safe_executor

        queue = self.queue if self.queue is not None else process_queue()
        kernel = for_device(kernel, lowering, queue.device)
        adapted, orig_shapes = _adapt_vectorized_opencl_call(kernel, call)
        _event, results = safe_executor(kernel, queue.context)(queue, **adapted)
        if orig_shapes:
            if not isinstance(results, tuple):
                results = (results,)
            results = tuple(
                value.reshape(orig_shapes[name])
                if name in orig_shapes and hasattr(value, "reshape")
                else value
                for name, value in zip(lowering.outputs, results, strict=True)
            )
        return self._collect(lowering, call, results)

    def emit_code(self, obj: Any, target: str | None = None) -> str:
        """The code loopy generates, for ``--emit-code`` and for reading."""
        return emit_code(obj, self.target if target is None else target)

    def differential(
        self,
        kernel: Any,
        schedule: Any,
        args: dict[str, Any],
        /,
        reference: dict[str, Any] | None = None,
    ) -> Any:
        """Compare a scheduled run with the native run; return the fact."""
        from loopty.ir.arr import Arr

        term, _lowered, lowering, target = _resolve(schedule, self.target)
        from loopty.verify.faithful import with_result

        args = with_result(term, args)
        # Before the copies: ``_copy`` gives every argument a buffer of its own,
        check_arguments(
            dict(term.params),
            args,
            _entry_offsets(term, lowering),
            written=lowering.results,
            deferred_counts=term.deferred_counts,
        )
        inherited_storage(term.array_types, term.temporaries_like, args)
        checked_storage(term, args)
        native = dict(reference or {})
        if native:
            missing = [name for name in lowering.results if name not in native]
            extra = [name for name in native if name not in lowering.results]
            if missing or extra:
                parts = []
                if missing:
                    parts.append(f"does not cover {', '.join(missing)}")
                if extra:
                    parts.append(f"names {', '.join(extra)}, which is not an output")
                raise ValueError(
                    f"the reference given for {term.name} " + " and ".join(parts)
                    + f"; {term.name} writes {', '.join(lowering.results)}, and "
                    "every one of them has to be compared or the agreement fact "
                    "would claim more than was tested"
                )
        if not native:
            native_args = {name: _copy(value) for name, value in args.items()}
            if callable(kernel):
                from loopty.ir.trace import TraceError

                try:
                    kernel(**native_args)
                except TraceError as exc:
                    return _refused_agreement(term, schedule, exc, target=target)
                native_args = {
                    name: (
                        value.cells()
                        if isinstance(value, Arr) and value.domain is not None
                        else value.numpy()
                        if hasattr(value, "numpy") and not isinstance(value, np.ndarray)
                        else value
                    )
                    for name, value in native_args.items()
                }
            else:  # pragma: no cover - a reference is required in that case
                raise TypeError(
                    f"{kernel!r} is not callable and no reference was given"
                )
            native = {name: native_args[name] for name in lowering.results}
        scheduled_args = {name: _copy(value) for name, value in args.items()}
        got = self.run(schedule, **scheduled_args)
        return agreement(term, schedule, got, native, target=target)


def exactness_of_output(term: Term, schedule: Any, name: str) -> str:
    """The exactness class the comparison of one output is judged by."""
    return output_class(
        term,
        name,
        getattr(schedule, "reassociated", frozenset()),
        getattr(schedule, "rewritten", frozenset()),
    )


class _CompareResult(tuple):
    """3-tuple ``(agree, difference, tolerance)`` that also retains worst-cell info."""

    worst_index: tuple[int, ...] | None
    got_at_worst: Any
    want_at_worst: Any

    def __new__(
        cls,
        agree: bool,
        difference: float,
        tolerance: float,
        *,
        worst_index: tuple[int, ...] | None = None,
        got_at_worst: Any = None,
        want_at_worst: Any = None,
    ) -> _CompareResult:
        obj = super().__new__(cls, (agree, difference, tolerance))
        obj.worst_index = worst_index
        obj.got_at_worst = got_at_worst
        obj.want_at_worst = want_at_worst
        return obj


def _json_scalar(value: Any) -> Any:
    """Convert a numpy/Python scalar to a JSON-friendly Python value."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        return str(value)
    return value


def _compare(
    got: np.ndarray, want: np.ndarray, exactness: str
) -> _CompareResult:
    """``(agree, difference, tolerance)`` under one exactness class."""
    got = np.asarray(got)
    want = np.asarray(want)
    if got.shape != want.shape:
        return _CompareResult(False, float("inf"), 0.0)
    common = np.result_type(got, want)
    got = got.astype(common, copy=False)
    want = want.astype(common, copy=False)
    differs = np.asarray(disagreement(got, want, exactness)).reshape(-1)
    agree = not bool(differs.any())
    if not want.size:
        return _CompareResult(True, 0.0, 0.0)
    epsilon = TOLERANCE[exactness]
    flat_got, flat_want = got.reshape(-1), want.reshape(-1)
    finite = np.isfinite(flat_got) & np.isfinite(flat_want)
    with np.errstate(invalid="ignore", over="ignore"):
        if common.kind in "fc":
            difference = np.abs(flat_got - flat_want)
        else:
            # Integers and booleans: numpy refuses to subtract booleans, and an
            # unsigned difference wraps around.
            difference = np.abs(
                flat_got.astype(np.float64) - flat_want.astype(np.float64)
            )
        allowed = epsilon * (np.abs(flat_want) + TOLERANCE_FLOOR)

    def _at(flat_idx: int) -> tuple[tuple[int, ...], Any, Any]:
        idx = tuple(int(i) for i in np.unravel_index(flat_idx, got.shape))
        return idx, flat_got[flat_idx].item(), flat_want[flat_idx].item()

    unmatched = np.flatnonzero(differs & ~finite)
    if unmatched.size:
        # The allowance of that cell, which an expected value that is not
        # finite does not have.
        k = int(unmatched[0])
        expected = bool(np.isfinite(flat_want[k]))
        w_idx, w_got, w_want = _at(k)
        return _CompareResult(
            False,
            float("inf"),
            float(allowed[k]) if expected else 0.0,
            worst_index=w_idx,
            got_at_worst=w_got,
            want_at_worst=w_want,
        )
    if not finite.any():
        w_idx, w_got, w_want = _at(0)
        return _CompareResult(
            agree,
            0.0,
            0.0,
            worst_index=w_idx,
            got_at_worst=w_got,
            want_at_worst=w_want,
        )
    fin_indices = np.flatnonzero(finite)
    if exactness == "exact":
        fin_diff = difference[finite]
        max_diff = float(np.max(fin_diff))
        if max_diff > 0.0:
            flat_idx = int(fin_indices[int(np.argmax(fin_diff))])
        elif differs.any():
            flat_idx = int(np.flatnonzero(differs)[0])
        else:
            flat_idx = int(fin_indices[0])
        w_idx, w_got, w_want = _at(flat_idx)
        return _CompareResult(
            agree,
            max_diff,
            0.0,
            worst_index=w_idx,
            got_at_worst=w_got,
            want_at_worst=w_want,
        )
    difference, allowed = difference[finite], allowed[finite]
    ratio = np.divide(
        difference,
        allowed,
        out=np.where(difference > 0, np.inf, 0.0).astype(float),
        where=allowed > 0,
    )
    worst = np.flatnonzero(ratio == ratio.max())
    k = int(worst[int(np.argmin(allowed[worst]))])
    flat_idx = int(fin_indices[k])
    w_idx, w_got, w_want = _at(flat_idx)
    return _CompareResult(
        agree,
        float(difference[k]),
        float(allowed[k]),
        worst_index=w_idx,
        got_at_worst=w_got,
        want_at_worst=w_want,
    )


def agreement(
    term: Term,
    schedule: Any,
    got: dict,
    want: dict,
    target: str | None = None,
) -> Any:
    """The fact recording whether two runs of a kernel agree."""
    details: dict[str, Any] = {}
    disagreements: list[str] = []
    for name, want_array in want.items():
        exactness = exactness_of_output(term, schedule, name)
        cmp = _compare(got[name], want_array, exactness)
        agree, difference, tolerance = cmp
        entry: dict[str, Any] = {
            "exactness": exactness,
            "difference": difference,
            "tolerance": tolerance,
            "agree": agree,
        }
        if cmp.worst_index is not None:
            entry["worst_index"] = list(cmp.worst_index)
            entry["got_at_worst"] = _json_scalar(cmp.got_at_worst)
            entry["want_at_worst"] = _json_scalar(cmp.want_at_worst)
        details[name] = entry
        if agree:
            continue
        shape = np.asarray(got[name]).shape
        native_shape = np.asarray(want_array).shape
        disagreements.append(
            f"{name} has shape {shape}, and the native run's has shape "
            f"{native_shape}"
            if shape != native_shape
            else f"{name} differs from the native run: difference "
            f"{difference:.3g}, allowed {tolerance:.3g} ({exactness})"
        )
    ok = not disagreements
    provenance = _agreement_provenance(schedule, details, target)
    if not ok:
        provenance["reason"] = "\n".join(disagreements)
    return _agreement_fact(term, schedule, ok, provenance)


def differences(fact: Any, *, verbose: bool = False) -> list[str]:
    """What a run's agreement fact measured, a line per output, as a run prints it."""
    status = fact.status.value
    lines: list[str] = []
    for name, detail in fact.provenance.get("outputs", {}).items():
        exactness = detail["exactness"]
        difference = detail["difference"]
        allowed = detail["tolerance"]
        if not detail.get("agree", True):
            line = (
                f"{name}: difference {difference:.3g}, allowed {allowed:.3g} "
                f"({exactness}) -> {status}"
            )
            if verbose and "worst_index" in detail:
                idx = tuple(detail["worst_index"])
                line += (
                    f" at {idx} (got={detail.get('got_at_worst')!r}, "
                    f"want={detail.get('want_at_worst')!r})"
                )
            lines.append(line)
            continue
        epsilon = TOLERANCE.get(exactness, 0.0)
        # The cell's own magnitude, |expected| + FLOOR, which its allowance
        # scales: roundoff is roundoff of that cell.
        scale = allowed / epsilon if epsilon else TOLERANCE_FLOOR
        words = described(difference, scale)
        size = f"difference {words}" if words else "difference"
        within = f"within {epsilon:g} of each value" if epsilon else "within 0"
        line = f"{name}: {size} {within} ({exactness}) -> {status}"
        if verbose and difference != 0:
            line += f"; measured {difference:.3g} where {allowed:.3g} is allowed"
        lines.append(line)
    return lines


def _refused_agreement(
    term: Term, schedule: Any, error: Exception, target: str | None = None
) -> Any:
    """The agreement fact of a run whose native half is refused."""
    text = f"{type(error).__name__}: {error}"
    provenance = _agreement_provenance(schedule, {}, target)
    provenance["error"] = text
    provenance["reason"] = (
        f"the body, run natively, is refused, so there is no native run for "
        f"the scheduled run to agree with. {text}"
    )
    return _agreement_fact(term, schedule, False, provenance)


def _agreement_provenance(
    schedule: Any, details: dict[str, Any], target: str | None = None
) -> dict[str, Any]:
    """What every agreement fact records beside its verdict."""
    return {
        "outputs": details,
        "schedule": tuple(getattr(schedule, "history", ())),
        "target": target or getattr(schedule, "target", "c"),
    }


def _agreement_fact(
    term: Term, schedule: Any, ok: bool, provenance: dict[str, Any]
) -> Any:
    """The agreement fact itself, named after the schedule that was run."""
    from lanky.ledger import Fact, Status, fact_id

    from loopty.schedule import Schedule, definition_of

    where = term.where or (term.stmts[0].where if term.stmts else "")
    if isinstance(schedule, Schedule):
        identifier = schedule.fact_id("agreement")
        where = schedule.where or where
    else:
        identifier = fact_id(
            "agreement",
            **definition_of(schedule, term),
            detail=f"[{provenance['target']}]",
        )
    return Fact(
        id=identifier,
        kind="agreement",
        statement=(
            f"the scheduled run of {term.name} agrees with the native run "
            "to the accuracy its types state"
        ),
        term=None,
        status=Status.TESTED if ok else Status.REFUTED,
        decided_by="loopy",
        provenance=provenance,
        where=where,
        owner=term.name,
    )


_GENERATED_CODE: dict[Any, str] = {}
_GENERATED_CODE_SCHED: dict[Any, tuple[Any, str]] = {}


def _schedule_code_key(obj: Any, term: Any, target: str) -> Any:
    from loopty.ir.library import _VERSION

    d = obj.__dict__
    if (
        d.get("_code") is not d.get("_code_origin")
        or d.get("_checked_exchange") is not None
        or d.get("_rewrites")
        or d.get("_wmma_specs")
        or d.get("_swizzle_layouts")
        or d.get("_warp_specialization") is not None
        or d.get("_precomputes")
        or d.get("_tabulates")
        or d.get("_implementations")
    ):
        return None
    step_texts = d.get("_step_texts")
    if step_texts is None or len(step_texts) != len(obj._steps):
        return None
    try:
        return (
            id(term),
            target,
            step_texts,
            tuple(sorted(obj._layouts.items())),
            obj._assumptions,
            tuple(sorted(obj._scoped_memory.items())),
            d.get("_math_policy"),
            tuple(
                getattr(q, "provenance_tag", str(q))
                for q in getattr(obj, "_quirks", ())
            ),
            _VERSION[0],
        )
    except TypeError:
        return None


@declining()
def emit_code(
    obj: Any,
    target: str | None = None,
    *,
    strict_soundness: bool | None = None,
) -> str:
    """The code loopy generates for a kernel or a schedule, as a string."""
    import contextlib

    from loopty.schedule.guards import DispatchSchedule
    from loopty.schedule.quantize import QuantizedSchedule
    from loopty.verify.decided import check_basis, strict
    from loopty.verify.tolerance_claim import check_claim

    strict_ctx = (
        strict(strict_soundness)
        if strict_soundness is not None
        else contextlib.nullcontext()
    )
    with strict_ctx:
        if isinstance(obj, DispatchSchedule):
            return obj.emit_code(target=target)
        if isinstance(obj, QuantizedSchedule):
            return obj.emit_code()

        import loopy as lp

        from loopty.backends.disk_cache import (
            emitted_code_key,
            get_emitted_code,
            put_emitted_code,
        )
        from loopty.schedule import Schedule
        from loopty.verify.refusal import naming_the_fix

        sched_key: Any = None
        disk_key: str | None = None
        disk_target: str = target or "c"
        if isinstance(obj, Schedule):
            if target is not None and target != obj.target:
                _resolve(obj, target, running=False)
            eff_target = target or obj.target
            c_bf16 = obj.__dict__.get("_c_bf16_lowering")
            if c_bf16 is not None and eff_target in ("c", "c-source"):
                from loopty.backends.c_isa_simd import emit_c_bf16_linear_source

                check_basis(
                    obj, checked_by_calls=False, strict_soundness=strict_soundness
                )
                return emit_c_bf16_linear_source(c_bf16)
            if eff_target in ("c", "c-source") and hasattr(
                obj, "_resolve_c_ozaki_lowering"
            ):
                c_ozaki = obj._resolve_c_ozaki_lowering()
                if c_ozaki is not None:
                    from loopty.backends.c_isa_simd import (
                        emit_c_ozaki_fp64_gemm_source,
                    )

                    check_basis(
                        obj,
                        checked_by_calls=False,
                        strict_soundness=strict_soundness,
                    )
                    return emit_c_ozaki_fp64_gemm_source(
                        fn_name=c_ozaki.fn_name,
                        slices=c_ozaki.slices,
                        truncate_triangular=c_ozaki.truncate_triangular,
                        trans_b=c_ozaki.trans_b,
                    )
            obj.require_buildable()
            # said here too, since kept code is returned before _resolve is asked
            check_basis(
                obj, checked_by_calls=False, strict_soundness=strict_soundness
            )
            disk_target = obj.target
            sched_key = _schedule_code_key(obj, obj.term, obj.target)
            if sched_key is not None:
                hit = _GENERATED_CODE_SCHED.get(sched_key)
                if hit is not None and hit[0] is obj.term:
                    return hit[1]
                entry_opts = getattr(
                    getattr(obj.kernel, "default_entrypoint", None), "options", None
                )
                disk_key = emitted_code_key(
                    obj.term,
                    obj.target,
                    step_texts=obj.__dict__["_step_texts"],
                    layouts=obj._layouts,
                    assumptions=obj._assumptions,
                    scoped_memory=obj._scoped_memory,
                    math_policy=obj.__dict__.get("_math_policy"),
                    extra={
                        "raw_target": getattr(obj, "_raw_target", obj.target),
                        "order": tuple(getattr(obj, "_order", ())),
                        "tags": tuple(sorted(getattr(obj, "_tags", {}).items())),
                        "build_options": tuple(
                            getattr(entry_opts, "build_options", ())
                        ),
                        "quirks": tuple(
                            getattr(q, "provenance_tag", str(q))
                            for q in getattr(obj, "_quirks", ())
                        ),
                    },
                )
                if disk_key is not None:
                    disk_hit = get_emitted_code(disk_key)
                    if disk_hit is not None:
                        code = disk_hit["code"]
                        if len(_GENERATED_CODE_SCHED) >= 256:
                            _GENERATED_CODE_SCHED.clear()
                        _GENERATED_CODE_SCHED[sched_key] = (obj.term, code)
                        return code
        else:
            raw_term = obj if isinstance(obj, Term) else getattr(obj, "term", None)
            if raw_term is None and hasattr(obj, "trace"):
                try:
                    raw_term = obj.trace()
                except Exception:  # noqa: BLE001
                    raw_term = None
            if isinstance(raw_term, Term):
                check_claim(obj, target)
                check_basis(
                    raw_term,
                    checked_by_calls=False,
                    strict_soundness=strict_soundness,
                )
                disk_target = target or "c"
                disk_key = emitted_code_key(
                    raw_term,
                    disk_target,
                    extra={"unscheduled": True},
                )
                if disk_key is not None:
                    disk_hit = get_emitted_code(disk_key)
                    if disk_hit is not None:
                        return disk_hit["code"]

        term, kernel, lowering, target = _resolve(obj, target, running=False)
        if target not in ("opencl", "cuda"):
            kernel, _heap = _off_the_stack(kernel, term)
        cache_key: Any = None
        if sched_key is None:
            try:
                cache_key = (kernel, target)
                cached = _GENERATED_CODE.get(cache_key)
            except TypeError:
                cache_key = None
                cached = None
            if cached is not None:
                return cached
        with naming_the_fix(lowering):
            code = lp.generate_code_v2(kernel).device_code()
        if target == "wasm":
            from loopty.backends.wasm import postprocess_wasm_c

            code = postprocess_wasm_c(code, kernel=kernel, lowering=lowering)
        if isinstance(obj, Schedule) and getattr(obj, "_quirks", ()):
            from loopty.ir.compiler_hints import apply_compiler_hints_to_source

            code = apply_compiler_hints_to_source(code, obj._quirks, target=target)
        if disk_key is not None:
            buildable = obj.buildable if isinstance(obj, Schedule) else None
            put_emitted_code(disk_key, code, target=target, buildable=buildable)
        if sched_key is not None:
            if len(_GENERATED_CODE_SCHED) >= 256:
                _GENERATED_CODE_SCHED.clear()
            _GENERATED_CODE_SCHED[sched_key] = (term, code)
        elif cache_key is not None:
            if len(_GENERATED_CODE) >= 128:
                _GENERATED_CODE.clear()
            _GENERATED_CODE[cache_key] = code
        return code
