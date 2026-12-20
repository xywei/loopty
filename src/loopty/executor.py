"""Running kernels: the loopy executor and the differential test.

The executor is an ordinary lanky executor: give it a kernel or a schedule and
numpy arguments and it runs them. Target ``c`` uses ``lp.ExecutableCTarget``
(as :class:`loopty.lower.InProcessCTarget`, which keeps every guard in the code
that runs), which compiles and runs locally and is what the test suite and the
demos use at tiny sizes. Target ``opencl`` uses ``lp.PyOpenCLTarget`` and
belongs on a machine with a device; pyopencl is an optional extra for that
reason, is imported inside one branch of one function, and is never reached by
importing loopty. loopy itself is imported the first time something is lowered,
not with this module: lanky loads the executor through its entry point for
every command it runs, including a check of a file that has no kernels in it.

Executor options and kernel arguments are kept apart. Every positional and
keyword argument of :meth:`LoopyExecutor.run` is an argument of the kernel, so a
kernel whose parameter is called ``target`` receives it like any other. The
target is chosen by the schedule, ``Schedule(kernel, target="opencl")``, or by
the executor, ``LoopyExecutor(target="opencl")``, and never by a keyword of the
call.

``differential`` is the point of having two ways to run the same body. It
compares the transformed, compiled run against the native numpy run of the
original Python, and decides agreement using the exactness class the types state:
bitwise for ``exact``, a reassociation tolerance for ``reassoc``, the stated
epsilon for ``approx``. The comparison returns a fact, so "the compiled code
agrees with Python" lands in the ledger with the tolerance it was judged by, and
a schedule that reassociated an accumulation is judged by the wider tolerance it
asked for rather than being quietly forgiven.

The tolerance is per element, and depends on nothing but that element:

    exact                      a_k == b_k, bit for bit
    reassoc, approx            |a_k - b_k| <= eps_class * (|b_k| + FLOOR)

with ``b`` the expected output, ``eps_class`` from :data:`TOLERANCE` and
``FLOOR`` the absolute floor that keeps a value near zero from demanding a
tolerance of zero. Both live in :mod:`loopty.tolerance`, which the faithfulness
fact reads as well. Every element has to pass. The scale is deliberately local:
an earlier version scaled one tolerance by the 1-norm of the whole expected
output, which made a big output easy to agree with (a million ones bought a
tolerance of 1.0) and tied the verdict for one cell to values it has nothing to
do with. The figures a run records, its ``difference`` and ``tolerance``, are
those of the element that came closest to its own allowance, so the two numbers
beside each other are a claim about one cell rather than about an average.

The line a run prints for each output (:func:`differences`) says the difference
in words every machine prints alike, ``0`` or ``at roundoff``, beside the
class's allowance, which is relative: ``grad: difference at roundoff within
1e-06 of each value (approx) -> tested``. The digits of roundoff are the
processor's, and a transcript that printed them would hold on one machine only.
``loopty run --verbose`` adds the figures, and ``--json`` writes them; a
disagreement prints them always.
"""

from __future__ import annotations

import math
import os
import re
import threading
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.contract import (
    check_arguments,
    checked_storage,
    inherited_storage,
    stored_row_counts,
    writeable_outputs,
)
from loopty.isl_reading import declining
from loopty.term import Term
from loopty.tolerance import (
    TOLERANCE,
    TOLERANCE_FLOOR,
    described,
    disagreement,
    output_class,
)

if TYPE_CHECKING:
    from loopty.domain import Fixed
    from loopty.layout import Layout
    from loopty.lower import Lowering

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
    obj: Any, target: str | None = None, *, running: bool = True
) -> tuple[Term, Any, Lowering, str]:
    """The term, the loopy kernel, the lowering and the target of ``obj``.

    ``running`` is false for code that is only printed (:func:`emit_code`),
    which a device schedule checked where pyopencl is not installed has
    too; running one is refused (:func:`loopty.lower.require_pyopencl`).
    """
    from loopty.schedule import Schedule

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
        # A device schedule built where pyopencl is not installed is checked,
        # and its code generated, there, and run where pyopencl is.
        if running:
            from loopty.lower import require_pyopencl

            require_pyopencl(obj.kernel)
        kernel = obj.kernel
        if obj.target == "opencl":
            from loopty.lower import lower_opencl_vector_axes

            kernel = lower_opencl_vector_axes(kernel)
        return obj.term, kernel, obj.lowering, obj.target
    term = obj if isinstance(obj, Term) else getattr(obj, "term", None)
    if term is None and hasattr(obj, "trace"):
        term = obj.trace()
    if not isinstance(term, Term):
        raise TypeError(f"{obj!r} is neither a kernel, a schedule, nor a term")
    from loopty.hoist import hoist_invariants
    from loopty.library import _VERSION
    from loopty.lower import lower_generic, require_pyopencl

    # A kernel's term never changes, and its lowering changes only when a
    # ``@library`` function is registered, which can change what a call of
    # one compiles to (``loopty.library._VERSION`` counts registrations).
    # Kept on the kernel by target, with that count, so that calling it
    # again costs its arguments and its run, not a new loopy kernel and a new
    # code-cache lookup (see :func:`_executor_of`).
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
    """``kernel.executor()``, made once per translation unit and kept.

    loopy makes a new executor at every call of ``executor()``, and a new C
    executor looks its code up in the compiler cache again, which hashes the
    translation unit and asks the compiler for its version in a subprocess:
    milliseconds for a small kernel, a large part of a second for one with
    hundreds of statements, at every call. The executor is kept by the
    identity of the translation unit, which a kernel's lowering and a
    schedule both keep, and with the unit itself, so that an identity is
    never reused for another unit while the entry lives.
    """
    entry = _EXECUTORS.get(id(kernel))
    if entry is not None and entry[0] is kernel:
        return entry[1]
    if len(_EXECUTORS) >= 512:
        _EXECUTORS.clear()
    made = kernel.executor()
    _EXECUTORS[id(kernel)] = (kernel, made)
    return made


def _off_the_stack(
    kernel: Any, term: Term, supplied: Mapping[str, Any] | None = None,
    temporary_sizes: Mapping[str, int] | None = None,
) -> tuple[Any, dict[str, tuple[tuple[int, ...], np.dtype]]]:
    """``kernel`` on a C target with a program's arrays as arguments (#62).

    :func:`loopty.lower.heap_temporaries`, at the sizes the call's arguments
    determine when they are given: each array a program makes is allocated
    by the executor on the heap, where it was a variable-length array on the
    stack of the compiled call, whose size the stack bounded. Returns the
    kernel and what to allocate.
    """
    from loopty.contract import resolve_sizes
    from loopty.lower import heap_temporaries

    if not term.temporaries:
        return kernel, {}
    sizes = None
    if supplied is not None:
        sizes = resolve_sizes(dict(term.params), supplied)
        sizes.update(temporary_sizes or {})
    return heap_temporaries(kernel, term, sizes)


def _as_numpy(value: Any, dtype: np.dtype | None = None) -> np.ndarray:
    """A numpy view of an argument, unwrapping a runtime :class:`~loopty.arr.Arr`.

    A complex array converted into a dtype that is not complex is given its
    real part first. The contract has required the imaginary part to be zero
    (:func:`loopty.contract.element_types`), so nothing is lost, and the cast
    no longer warns that something might be.
    """
    from loopty.arr import Arr

    if isinstance(value, Arr):
        value = value.numpy()
    array = np.asarray(value)
    if dtype is not None and array.dtype != dtype:
        if array.dtype.kind == "c" and np.dtype(dtype).kind != "c":
            array = array.real
        array = array.astype(dtype)
    return np.ascontiguousarray(array)


def _as_scalar(value: Any, dtype: np.dtype | None = None) -> Any:
    """A scalar argument as loopy's invoker takes it for a ``dtype`` argument.

    The C invoker hands a scalar to ``ctypes``, which takes a number of the C
    type's kind and nothing else: the byte ``Bool`` is lowered as refuses a
    numpy bool and a float, and a double refuses a complex number. So a truth
    value or a float is passed to an integer argument as an ``int``, and a
    complex number to one that is not complex as its real part. The contract
    has required a ``Bool`` scalar given as a number to be ``0`` or ``1``, an
    integral one to be stored as an integer, and a complex one of a sort that
    is not complex to have no imaginary part
    (:func:`loopty.contract.scalar_parameters`), so nothing is lost, and the
    value passed is the one the native run computes with
    (:func:`loopty.contract.native_scalar`).
    """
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
    """A private copy of an argument, so that a reference run cannot be seen.

    The differential test runs the same kernel twice, and a kernel writes into
    its arguments; without copies the second run would start from the first
    one's output. Runtime arrays are copied as what they are, values and offsets
    together.
    """
    from loopty.arr import Arr

    if isinstance(value, Arr):
        return value.copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _entry_offsets(term: Term, lowering: Lowering) -> dict[str, str]:
    """The offsets each ragged argument is compared with when the run starts.

    The lowering's flattening map, less the offsets a program writes before
    any of its calls reads rows through them (:attr:`Term.deferred_offsets`):
    what they hold on entry is overwritten before it is used, and the layout
    requirement of the first call that reads through them checks them there,
    as that call's contract does natively (see :mod:`loopty.compose`).
    """
    deferred = set(term.deferred_offsets)
    return {
        array: offsets
        for array, offsets in lowering.ragged.items()
        if offsets not in deferred
    }


def _declared_layouts(
    term: Term, lowering: Lowering, supplied: Mapping[str, Any]
) -> dict[str, Fixed]:
    """The declared domain of every array argument over one, at the call's sizes.

    The layout the lowering addresses such an array through: its box, the
    starts of a union's pieces and the table of rows are the *declared*
    domain's, which the argument need not share. The contract asks only for
    the same points, so ``Sigma[a: Fin[n], Fin[a]]`` passes for the strict
    triangle ``Where[i: Fin[n], j: Fin[n], j < i]``, whose box is wider.
    """
    from loopty.arr import Arr
    from loopty.contract import resolve_sizes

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
    """Match positional and keyword arguments to the term's parameters.

    A ragged :class:`~loopty.arr.Arr` supplies two arguments, its flat values and
    its offsets, which is the same splitting the lowering did to the type. An
    array over a polyhedral domain supplies its values in the layout the
    lowering chose for it (:attr:`loopty.lower.Lowering.storage`) over the
    declared domain at the call's sizes (``layouts``, see
    :func:`_declared_layouts`), converted from its own when the two differ,
    and the table of row starts and the starts of its pieces that the
    lowering takes as arguments. Such a kernel is also given every size the
    call determines that it takes as a value argument, since a flat buffer
    has no shape for loopy to read a size off; so is one with an array a
    math step set aside, whose shape the code no longer has.

    The work is :class:`ArgumentPlan`'s: which loopy argument each parameter
    becomes, worked out once, and its application to these values
    (:meth:`ArgumentPlan.host_call`). A compiled call
    (:mod:`loopty.compiled`) applies the same plan to its arrays as they are.
    """
    plan = ArgumentPlan(term, lowering)
    supplied = plan.supplied(args, kwargs)
    if layouts is None:
        layouts = _declared_layouts(term, lowering, supplied)
    return plan.host_call(supplied, layouts)


class ArgumentPlan:
    """Which loopy arguments a term's parameters become, worked out once.

    The plan reads the lowering: the dtype each kernel argument is lowered
    to, which arguments loopy declares without a shape (the flat buffer of a
    ragged axis), which parameters a math step set aside, and the arguments
    the lowering adds that no caller passes (the offsets of a ragged
    family, a table of rows, the start of a union's piece, the length of a
    program's array, the flag of a checked point). Its application to the
    values of a call is per call (:meth:`host_call`, and the compiled call's
    own in :mod:`loopty.compiled`); the pieces that depend only on the
    call's sizes are :meth:`sized`, which a compiled call keeps per size.
    :meth:`LoopyExecutor.run` and a compiled call apply one plan, so that
    the two cannot pass a kernel different arguments.
    """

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
        """The arguments the call's sizes alone determine.

        Two maps. The first holds what is passed whatever the caller gave:
        the table of rows of each packed array (as numpy, in its lowered
        dtype), the length of each array a program makes, and the start of
        each union's piece that is not a term of the sizes. The second holds
        the sizes the kernel takes as value arguments, passed only where the
        caller gave none of that name; it is empty unless the kernel stores an
        array over a domain or a parameter was set aside (``aside``), since
        otherwise loopy reads every size off a shape.
        """
        lowering = self.lowering
        fixed: dict[str, Any] = {}
        for name, table in lowering.tables.items():
            layout = layouts.get(name)
            if layout is not None and table in self.declared:
                fixed[table] = _as_numpy(layout.table(), self.dtypes.get(table))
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
        if lowering.storage or aside:
            # a size an array set aside carried has no shape left to be read off
            values = {
                name: sizes[name] for name in lowering.value_args if name in sizes
            }
        return fixed, values

    def host_call(
        self, supplied: Mapping[str, Any], layouts: Mapping[str, Fixed]
    ) -> dict[str, Any]:
        """The arguments of the kernel for numpy values, converted where they differ.

        What :meth:`LoopyExecutor.run` passes: each array in the dtype its
        parameter is lowered to, a copy where it is not stored so
        (:func:`_as_numpy`), an array over a domain in the lowered layout,
        a ragged one as its values and its offsets, and the flags of
        checked points zeroed.
        """
        from loopty.arr import Arr
        from loopty.contract import resolve_sizes

        lowering = self.lowering
        dtypes = self.dtypes
        out: dict[str, Any] = {}
        aside = False
        for name, value in supplied.items():
            if self.set_aside(name):
                # a math step left it unread, and the compiled code takes no such
                # argument (loopty.term.Term.set_aside)
                aside = True
                continue
            if isinstance(value, Arr) and value.domain is not None:
                storage = lowering.storage.get(name, "box")
                buffer = value.stored(storage, layouts[name])
                if name in self.shapeless and isinstance(storage, str):
                    buffer = buffer.reshape(-1)
                out[name] = _as_numpy(buffer, dtypes.get(name))
                continue
            if isinstance(value, Arr) and value.is_ragged:
                offsets = lowering.ragged.get(name)
                if offsets is not None and offsets not in supplied:
                    out[offsets] = _as_numpy(value.offsets, dtypes.get(offsets))
            if isinstance(value, np.ndarray | Arr):
                out[name] = _as_numpy(value, dtypes.get(name))
            else:
                out[name] = _as_scalar(value, dtypes.get(name))
        sizes = resolve_sizes(self.types, supplied) if lowering.storage or aside else {}
        fixed, values = self.sized(layouts, sizes, aside)
        out.update(fixed)
        for name, owner in self.term.stored_counts:
            if name not in self.declared:
                continue
            physical = stored_row_counts(owner, supplied, lowering.results)
            out[name] = _as_numpy(physical, dtypes.get(name))
        for flag in lowering.checks:
            # A checked point's flag starts clear; see loopty.compose.
            out[flag] = np.zeros(1, dtype=dtypes.get(flag, np.dtype(np.int32)))
        for name, value in values.items():
            out.setdefault(name, value)
        return out


@contextmanager
def _quiet_parameter_finder() -> Iterator[None]:
    """Silence loopy's ``ParameterFinderWarning`` while a kernel is called.

    loopy's invoker finds each size the caller does not pass from the shapes
    of the arrays, one equation at a time, and warns about every equation it
    cannot solve, ``Unable to generate code to automatically find 'm' from
    'u': nonlinear expression``, though another equation finds it: a
    four-axis array over ``Fin[m]`` three times states ``m`` in its strides
    as ``m * m`` and ``m * m * m``, and a triangle boxed over ``Fin[q] x
    Fin[q]`` likewise. A size no equation finds is an error when the kernel
    is called, which this leaves alone; the warning is about code nobody
    wrote, and was printed by every first run of such a kernel (note 28 in
    ``docs/loopy-notes.md``).
    """
    from loopy.diagnostic import ParameterFinderWarning

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ParameterFinderWarning)
        yield


def _pad_empty_arrays(
    call: dict, lowering: Lowering
) -> tuple[dict, dict[str, np.ndarray]]:
    """Give a shapeless zero-length array one cell, and keep the original.

    A workaround for loopy 2025.2, kept local and narrow. Its C target passes an
    array argument as a pointer, and for an empty one it tries to pass a null
    pointer by calling the pointer type on ``0.0``
    (``loopy/target/c/c_execution.py``), which raises ``TypeError: expected
    c_double instead of float``. So a CSR matrix all of whose rows are empty
    cannot be run at all, which is the one case a ragged type most has to allow.

    Padding is sound precisely because the array is empty: no index into it is
    in bounds, so no generated loop can read or write the cell that was added.
    The originals are returned so that the caller can put them back in the
    results, where an empty output has to stay empty rather than become the
    one-cell pad; see ``docs/loopy-notes.md``.

    Only arguments loopy declares *without* a shape are padded, which for a
    lowered term means the flat buffer of a ragged axis and nothing else. An
    argument that does have a declared shape is how loopy infers the size
    parameters, and lengthening one would make it infer the wrong size. The C
    call passes an empty shaped buffer as a typed null pointer after loopy
    has checked that size (:mod:`loopty.isl_reading`).
    """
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
    """Refuse a call whose sizes break what its schedule assumed of them.

    A schedule that assumed ``n % 4 == 0`` (:meth:`loopty.schedule.Schedule.assume`)
    was checked, and its code generated, where that holds, so a call with
    ``n = 10`` would run code nobody checked for it. The sizes are read off
    the arrays as the contract reads them
    (:func:`loopty.contract.resolve_sizes`), and a size the arrays do not
    determine is refused too, since the assumption cannot be checked.
    """
    assumed = getattr(obj, "assumptions", ())
    if not assumed:
        return
    from pymbolic import evaluate
    from pymbolic.mapper.dependency import DependencyMapper

    from loopty.contract import resolve_sizes

    sizes = resolve_sizes(dict(term.params), supplied)
    for expr in assumed:
        names = {
            dep.name
            for dep in DependencyMapper(composite_leaves=False)(expr)
            if hasattr(dep, "name")
        }
        missing = sorted(names - set(sizes))
        if missing:
            raise ValueError(
                f"{obj!r} assumes {expr} of its sizes, and {', '.join(missing)} is "
                "not read off the arguments, so the assumption cannot be checked"
            )
        if not evaluate(expr, sizes):
            at = ", ".join(f"{name} = {sizes[name]}" for name in sorted(names))
            raise ValueError(
                f"{obj!r} assumes {expr} of its sizes, and here {at}: its casts "
                "were checked, and its code generated, where the assumption holds"
            )


def _check_allocations(term: Term, supplied: Mapping[str, Any]) -> None:
    """Check each allocation in source order and run its prefix on failure."""
    from loopty.contract import made_extents, made_fibers, resolve_sizes
    from loopty.interpret import interpret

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
            # buffer. Replay the preceding source operations on the caller's
            # arrays. A checked point or arithmetic failure there takes priority.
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
#: used. Dropping one would release it through a runtime that did not
#: survive the fork.
_INHERITED_QUEUES: list[tuple[int, Any]] = []


def _forget_the_parents_queue() -> None:
    """In a child made by ``fork``, set the parent's queue and lock aside.

    A child inherits the parent's OpenCL context as memory, without the
    runtime's threads behind it, and a run on it hangs or crashes. Another
    thread of the parent may also have held the lock at the fork.
    """
    global _PROCESS_LOCK
    _PROCESS_LOCK = threading.Lock()
    _INHERITED_QUEUES.extend(_PROCESS_QUEUE)
    _PROCESS_QUEUE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_the_parents_queue)


def process_queue() -> Any:
    """The queue every OpenCL run of the process without one of its own is made on.

    Made the first time it is asked for, from ``PYOPENCL_CTX`` as
    ``pyopencl.create_some_context`` reads it, and kept: a context per run
    built every kernel again for a new context and paid for the context
    itself, which on some platforms is most of a small run.

    Kept per process: a child made by ``fork`` (``multiprocessing``'s default
    on Linux before Python 3.14) makes its own on first use, as every run
    did before the queue was kept, and never runs on its parent's.
    """
    pid = os.getpid()
    with _PROCESS_LOCK:
        if not _PROCESS_QUEUE or _PROCESS_QUEUE[0][0] != pid:
            import pyopencl as cl  # noqa: PLC0415 - deliberately local

            _INHERITED_QUEUES.extend(_PROCESS_QUEUE)
            context = cl.create_some_context(interactive=False)
            _PROCESS_QUEUE[:] = [(pid, cl.CommandQueue(context))]
        return _PROCESS_QUEUE[0][1]


#: Whether a device's CPU optimizer is one that miscompiles a guarded sum
#: (:func:`for_device`), by device.
_LOSES_GUARDED_LOOPS: dict[Any, bool] = {}


def _loses_guarded_loops(device: Any) -> bool:
    """Whether ``device`` is a PoCL 7.x CPU device, asked once per device."""
    key = getattr(device, "int_ptr", device)
    known = _LOSES_GUARDED_LOOPS.get(key)
    if known is None:
        import pyopencl as cl  # noqa: PLC0415 - deliberately local

        known = bool(
            device.type & cl.device_type.CPU
            and re.search(r"\bPoCL 7\.\d+\b", device.platform.version)
        )
        _LOSES_GUARDED_LOOPS[key] = known
    return known


def _pocl_needs_opt_disable(kernel: Any, lowering: Lowering) -> bool:
    """Whether ``kernel`` hits a PoCL 7.x CPU optimizer miscompilation.

    Two patterns fail under PoCL 7.x's LLVM CPU optimizer:

    * a guarded reduction loses the inner loop on the first active row after
      a skipped row (#331);
    * a pure-overwrite store of a ragged reduction inside a sequential loop
      miscompiles when a row is empty (``nl == 0``) and wraps its subscript
      arithmetic, crashing at runtime.
    """
    import islpy as isl
    import loopy as lp
    import pymbolic.primitives as prim

    from loopty.named import domains_of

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
            and isinstance(insn.assignee, prim.Subscript)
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
    """Zero-copy reshape arrays for OpenCL ``GlobalArg``s with ``VectorArrayDimTag``.

    Returns ``(adapted_call, original_shapes)``. Any contiguous host ``ndarray``
    or device ``pyopencl.array.Array`` of shape ``(*outer, last)`` passed for a
    vectorized argument of shape ``(*outer, last // W, W)`` is viewed as
    ``(*outer, last // W, W)`` with zero copy after verifying divisibility and
    byte-offset alignment.
    """
    import pymbolic.primitives as prim
    from loopy.kernel.array import VectorArrayDimTag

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
                isinstance(dim_expr, prim.Variable)
                and dim_expr.name in value_arg_names
                and dim_expr.name not in adapted
            ):
                adapted[dim_expr.name] = shape[axis_idx]
        last_outer = arg.shape[-2]
        if (
            isinstance(last_outer, prim.FloorDiv)
            and isinstance(last_outer.numerator, prim.Variable)
            and last_outer.denominator == width
            and last_outer.numerator.name in value_arg_names
            and last_outer.numerator.name not in adapted
        ):
            adapted[last_outer.numerator.name] = last
    return adapted, orig_shapes


def for_device(kernel: Any, lowering: Lowering, device: Any) -> Any:
    """``kernel`` as it is built for ``device``.

    The CPU optimizers of PoCL 7.x miscompile guarded reductions
    (#331) and pure-overwrite ragged reductions inside a sequential loop when
    a row is empty, so those kernels are built there with ``-cl-opt-disable``.
    The original lowering is inspected, even when scheduling has since
    realized a reduction into assignments. The device is asked once
    (:func:`_loses_guarded_loops`); a compiled call asks when it is built,
    and :meth:`LoopyExecutor.run` at each run.
    """
    if not _loses_guarded_loops(device) or not _pocl_needs_opt_disable(
        kernel, lowering
    ):
        return kernel
    import loopy as lp

    options = kernel.default_entrypoint.options.build_options
    if "-cl-opt-disable" in options:
        return kernel
    return lp.set_options(kernel, build_options=[*options, "-cl-opt-disable"])


class LoopyExecutor:
    """The executor loopty registers under ``lanky.executors``.

    ``target`` is the loopy target a kernel or a term is compiled for, ``"c"``
    when it is ``None``. A :class:`~loopty.schedule.Schedule` carries its own
    target, and an executor given a different one refuses to run it rather
    than rebuild it silently; ``schedule.retarget(...)`` is how a schedule
    changes target, with every cast checked again.

    The target is an option of the executor and not of a call because every
    keyword of :meth:`run` belongs to the kernel. It used to be popped from the
    keywords as ``target=``, which made a kernel parameter of that name
    unreachable by keyword: its value was taken for the name of a backend.

    ``queue`` is a pyopencl command queue, and an OpenCL run is made on it,
    in its context: ``LoopyExecutor(target="opencl", queue=queue)``. Without
    one, every OpenCL run of the process shares one context, made the first
    time it is needed, where each run used to make a context of its own.
    :meth:`run` still takes numpy arrays, copies them to the device and the
    outputs back; a call on arrays that stay on the device is a compiled
    call, :meth:`loopty.schedule.Schedule.compiled`.
    """

    name = "loopy"

    def __init__(self, target: str | None = None, queue: Any = None) -> None:
        if queue is not None and target not in (None, "opencl"):
            raise ValueError(
                f"a queue is an OpenCL device's, and the target here is {target!r}; "
                "give the queue to an executor for target 'opencl'"
            )
        self.target = "opencl" if queue is not None else target
        #: The pyopencl queue an OpenCL run is made on, the caller's. ``None``
        #: runs on one context made for the process, the first time a device
        #: run needs one (:func:`process_queue`).
        self.queue = queue

    def trust_class(self) -> str:
        """Running is evidence, not proof: an execution is a test."""
        return "test"

    @declining()
    def run(self, obj: Any, /, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        """Lower ``obj``, compile it for its target, and run it.

        Arguments are given positionally in the term's parameter order or by
        name, and every one of them is an argument of the kernel: the target is
        the executor's or the schedule's, never a keyword here. The result is a
        dictionary of the arrays the kernel writes; the arrays passed in are
        also updated in place, so that a kernel whose output is a parameter
        behaves the same way compiled as it does in Python.

        The arguments are checked against the term before anything is compiled
        or run: distinct array parameters may not share storage, a ragged
        argument has to agree with its counts family and with any offsets given
        alongside it, an element of a refined sort has to be one, an array
        the kernel writes has to be stored as its element sort is natively,
        and an integral array a program's checked point reads in 64 bits. All
        of these are properties of the call rather than of the term, and each
        is what a typing rule, or the native run's meaning, assumed; see
        :mod:`loopty.contract`.

        loopy preprocesses the kernel, checks its bounds, generates its code,
        compiles it and runs it inside :func:`loopty.isl_reading.declining`,
        with the readings it was lowered with; :meth:`differential` runs the
        kernel through here. Where loopy refuses an access under a guard it
        does not read, or a function only a guard calls, the error names the
        statement and the fix (:func:`loopty.refusal.naming_the_fix`). A call
        whose sizes reach a point where the native run is refused, loop
        arithmetic beside a numpy integer whose type does not hold it, is
        refused before anything is compiled
        (:func:`loopty.refusal.refuse_where_native_does`, #153), or, for a
        program's later call, after the preceding calls' writes and checked
        points. Where a checked point failed, its error is raised, as natively.
        Such a run is of the program stopped where it reaches the
        call (:func:`loopty.compose.stopped_at`, #176), so that the caller's
        arrays hold what the calls before it wrote, as natively, and not what
        the refused call and the calls after it computed.
        """
        term, kernel, lowering, target_name = _resolve(obj, self.target)
        names = [name for name, _ in term.params]
        supplied = {**dict(zip(names, args, strict=False)), **kwargs}
        if term.result is not None and term.result not in supplied:
            # A rule's value is written into a one-cell array of its term's,
            # which nobody calling the rule passes (loopty.calls).
            from loopty.faithful import with_result

            kwargs = {**kwargs, term.result: with_result(term, {})[term.result]}
            supplied[term.result] = kwargs[term.result]
        check_arguments(
            dict(term.params),
            supplied,
            _entry_offsets(term, lowering),
            written=lowering.results,
            deferred_counts=term.deferred_counts,
        )
        # The differential runs on copies; this run writes in place.
        writeable_outputs(dict(term.params), supplied, lowering.results)
        inherited_storage(term.array_types, term.temporaries_like, supplied)
        checked_storage(term, supplied)
        _check_assumptions(obj, term, supplied)
        if term.temporaries:
            _check_allocations(term, supplied)
        from loopty.refusal import naming_the_fix, refuse_where_native_does_cached

        refused = refuse_where_native_does_cached(
            term, supplied, kernel=kernel, lowering=lowering
        )
        if refused is not None:
            # A program's call refused after a checked point (#176): natively
            # the program stops in it, with what the calls before it wrote,
            # so what runs is the program stopped at the call by a flag of
            # its own, unscheduled, and its checked points before it.
            from loopty.compose import stopped_at

            stopped, flag = stopped_at(term, refused.statement)
            term, kernel, lowering, _target = _resolve(stopped, target_name)
            supplied[flag] = np.ones(1, dtype=np.int64)
            kwargs = {**kwargs, flag: supplied[flag]}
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
            # it ran, and stopped where its arithmetic leaves its type, before
            # any point after it; the compiled program stopped before it.
            raise refused
        if failed:
            # A checked point of a program: the statements after it did not
            # run, and what the ones before it wrote is where the caller
            # looks, as natively, where the call after it is refused.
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
        """Copy the outputs into the arrays the caller handed in.

        Outputs are parameters, so a kernel run is expected to have changed what
        was passed to it. The compiled code writes into loopy's own buffers, and
        this puts the values where the caller is looking for them, including
        into a runtime :class:`~loopty.arr.Arr`.

        A plain ``ndarray`` needs this as much as an ``Arr`` does. It reaches
        loopy through :func:`_as_numpy`, which hands over the caller's own array
        only when it is already contiguous and of the lowered dtype; a strided
        view (``z[:, 0]``) or an ``int64`` output for a ``Fin[m]`` parameter,
        which is lowered as ``int32``, is copied on the way in, and the results
        used to stay in that copy. Such an output is written back here, cast to
        the caller's dtype. An output whose dtype does not hold its element
        sort, a ``float32`` one for ``Real`` say, is refused by the contract
        before the run (:func:`loopty.contract.written_storage`), so the cast
        changes no value.

        An array over a domain ran in the layout ``storage`` names for it over
        the declared domain (``layouts``, see :func:`_declared_layouts`), and
        loads its values at its points from that buffer into its own layout.
        """
        from loopty.arr import Arr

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
        """Compile and launch a checked ``target='wasm'`` kernel via ``loopty.wasm``."""
        from loopty.wasm import _execute_lowered_wasm

        results = _execute_lowered_wasm(kernel, lowering, call)
        return self._collect(lowering, call, results)

    def _run_opencl(
        self, kernel: Any, lowering: Lowering, call: dict
    ) -> dict[str, np.ndarray]:
        """Run on a device: the executor's queue, or the process's.

        pyopencl is imported by :func:`process_queue` and nowhere at import,
        so that loopty never needs it.
        """
        queue = self.queue if self.queue is not None else process_queue()
        kernel = for_device(kernel, lowering, queue.device)
        adapted, orig_shapes = _adapt_vectorized_opencl_call(kernel, call)
        _event, results = kernel.executor(queue.context)(queue, **adapted)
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
        """The code loopy generates, for ``--emit-code`` and for reading.

        ``target`` defaults to the executor's own.
        """
        return emit_code(obj, self.target if target is None else target)

    def differential(
        self,
        kernel: Any,
        schedule: Any,
        args: dict[str, Any],
        /,
        reference: dict[str, Any] | None = None,
    ) -> Any:
        """Compare a scheduled run with the native run; return the fact.

        ``kernel`` is the Python reference, called on copies of ``args``, unless
        ``reference`` gives the expected outputs outright. The tolerance is not a
        parameter: it is read from the exactness class of each output, widened by
        any accumulation the schedule marked reassociated, so the claim the fact
        records is "these agree to the accuracy the types promise".

        ``args`` is checked against the term before either run, for the reasons
        :meth:`run` gives and for one more: the comparison copies each argument
        separately, so an alias between two of them would be destroyed here and
        the two runs would agree about a program that races.

        An explicit ``reference`` has to cover *every* output of the lowering,
        exactly. It replaces the native run, so an output it omits is compared
        against nothing at all and the resulting ``TESTED`` fact would claim
        more than was tested; an output it names that the kernel does not write
        is a caller error worth saying out loud rather than ignoring.

        The kernel's arguments are ``args`` and nothing else; the scheduled run
        is on the schedule's target, which has to be the executor's when the
        executor names one. A kernel or a term given in place of a schedule is
        run on the executor's target, ``"c"`` when it names none, and the fact
        records the target the run was made on either way.

        A :class:`~loopty.trace.TraceError` from the native run is not raised
        but returned, as a ``refuted`` agreement fact with the refusal as its
        ``reason``, and the scheduled run is not made: the body is refused for
        its spelling (an integer stored into an array of truth values, say),
        whatever the input, so there is nothing to compare the compiled run
        with. The faithfulness fact counts the same refusal as a disagreement
        (:mod:`loopty.faithful`). Anything else the body raises is the input's
        or the body's, and is raised.
        """
        from loopty.arr import Arr

        term, _lowered, lowering, target = _resolve(schedule, self.target)
        from loopty.faithful import with_result

        args = with_result(term, args)
        # Before the copies: ``_copy`` gives every argument a buffer of its own,
        # which is exactly what hides an alias between two of them, and the
        # native run would otherwise be the first thing to meet a bad index.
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
                from loopty.trace import TraceError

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
    """The exactness class the comparison of one output is judged by.

    The weakest of four: the class of the element sort, the class of the
    accumulation that writes it, ``reassoc`` if the schedule realized that
    accumulation as a tree, and ``approx`` if a math step of the schedule
    rewrote what it stores. Weakest wins because error does not cancel. See
    :func:`loopty.tolerance.output_class`, which the faithfulness fact asks
    too.
    """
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
    """``(agree, difference, tolerance)`` under one exactness class.

    The returned tuple also carries ``worst_index``, ``got_at_worst``, and
    ``want_at_worst`` describing the tightest or failing cell.

    The verdict is :func:`loopty.tolerance.disagreement`, the comparison the
    faithfulness fact makes too, cell by cell: the bits for ``exact``, so
    ``-0.0`` against ``0.0`` is a difference and two NaNs are not, and for the
    other classes ``|a_k - b_k| <= eps_class * (|b_k| + FLOOR)``, with a cell
    whose two values match (are equal, or are both NaN) agreeing whatever its
    allowance. That last clause is what an infinity both runs computed needs:
    ``inf - inf`` is NaN, and a NaN is within no allowance. The two arrays are
    compared in the type both promote to, so an ``int32`` output that loopy
    wrote, of a ``Fin[m]`` sort, agrees with the ``int64`` array the native
    run filled, as it always did.

    The two numbers returned describe the finite cell that came closest to
    failing, ties going to the one with the smaller allowance, so a run that
    prints them names the tightest case rather than an average. A cell that
    disagrees with a value that is not finite on either side is reported first,
    as a difference of ``inf`` beside that cell's allowance, which is zero when
    the expected value is the one that is not finite: no finite cell describes
    it.
    """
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
    """The fact recording whether two runs of a kernel agree.

    A refuted one says which outputs disagreed as its ``reason``, one line per
    output, which is what lanky prints under its ``REFUTED`` line: the
    difference and what was allowed, or the two shapes when they are not the
    same, since a difference between arrays of two shapes is not a number
    anyone can read (``outputs`` records it as infinite). The numbers of every
    output, agreeing or not, are in ``outputs``.

    ``target`` is the target the scheduled run was made on, which the fact
    records and names itself after. It defaults to the schedule's, and to
    ``"c"`` for a kernel or a term, which carries none: a kernel run by
    ``LoopyExecutor(target="opencl")`` ran on OpenCL, and the executor says
    so (:meth:`LoopyExecutor.differential` passes the target it resolved).
    """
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
    """What a run's agreement fact measured, a line per output, as a run prints it.

    ``grad: difference at roundoff within 1e-06 of each value (approx) ->
    tested``: the difference in the words of
    :func:`loopty.tolerance.described`, ``0`` or ``at roundoff`` or none,
    which every machine prints alike; the class's allowance, ``eps_class``
    of each value (:data:`TOLERANCE`), relative as it says, so that a cell
    of ``1e9`` is allowed about ``1e3``; the class; and the fact's status.
    An ``exact`` output is allowed no difference: ``within 0 (exact)``. A
    disagreement prints the figures of its cell, a claim about that cell that
    the fix starts from:
    ``y: difference 7, allowed 2.2e-05 (approx) -> refuted``.

    ``verbose`` adds the figures to an agreeing line too, those of the cell
    that came closest to its allowance:
    ``; measured 7.22e-16 where 1.01e-06 is allowed``. They are in the
    fact's provenance either way, which ``--json`` writes.

    A demo prints a run as ``loopty run`` does::

        fact = LoopyExecutor().differential(spmv, rows_split, inputs)
        for line in differences(fact):
            print(f"  {line}")
    """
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
    """The agreement fact of a run whose native half is refused.

    ``refuted``, with the refusal as its ``reason`` and ``error``, and no
    outputs, because nothing was compared: a
    :class:`~loopty.trace.TraceError` refuses the body for its spelling,
    whatever the input, which is a disagreement between the body and what
    the compiled run computes, and not an input to skip. ``target`` is the
    one the scheduled run would have been made on, as for :func:`agreement`.
    """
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
    """What every agreement fact records beside its verdict.

    The target is the one the run was made on when the caller knows it, and
    otherwise the schedule's, or ``"c"`` for a kernel or a term.
    """
    return {
        "outputs": details,
        "schedule": tuple(getattr(schedule, "history", ())),
        "target": target or getattr(schedule, "target", "c"),
    }


def _agreement_fact(
    term: Term, schedule: Any, ok: bool, provenance: dict[str, Any]
) -> Any:
    """The agreement fact itself, named after the schedule that was run.

    Its id is the schedule's :meth:`~loopty.schedule.Schedule.fact_id`, which
    names the kernel by its definition and then the target and the steps, so
    that two schedules of one kernel run from one file keep two facts in the
    ledger, and so do two kernels of one name. A kernel or a program run
    without a schedule is named by its definition and the target alone, and a
    term by its name and the target.

    It is placed where the schedule is written
    (:attr:`~loopty.schedule.Schedule.where`), the line of its last step;
    without a schedule, at the term's own :attr:`~loopty.term.Term.where`
    when it has one (a program's term does, since its first statement is
    some kernel's, perhaps in another file), and else at its first
    statement.
    """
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


@declining()
def emit_code(obj: Any, target: str | None = None) -> str:
    """The code loopy generates for a kernel or a schedule, as a string.

    Generated inside :func:`loopty.isl_reading.declining`, as a run's is, a
    refusal of loopy's named as a run's is
    (:func:`loopty.refusal.naming_the_fix`), and, on a C target, with a
    program's arrays as the arguments a run allocates
    (:func:`loopty.lower.heap_temporaries`). A device schedule's code needs
    no pyopencl and no device: where pyopencl is not installed it is
    generated on :class:`loopty.lower.CheckedOpenCLTarget`, and is the code
    the device runs where it is (#291).
    """
    import loopy as lp

    from loopty.refusal import naming_the_fix

    term, kernel, lowering, target = _resolve(obj, target, running=False)
    if target not in ("opencl", "cuda"):
        kernel, _heap = _off_the_stack(kernel, term)
    with naming_the_fix(lowering):
        code = lp.generate_code_v2(kernel).device_code()
    if target == "wasm":
        from loopty.wasm import postprocess_wasm_c

        return postprocess_wasm_c(code, kernel=kernel, lowering=lowering)
    return code
