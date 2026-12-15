"""A compiled call: a schedule built once, then called on arrays where they are.

``schedule.compiled(queue)`` traces, checks and builds a device schedule once,
for the context of the caller's pyopencl queue, and returns a callable that
takes the kernel's arguments by name as device arrays, enqueues the kernel on
that queue and writes its outputs into the arrays passed::

    schedule = Schedule(p2p, target="opencl").on_groups(p2p.t)
    p2p_on_device = schedule.compiled(queue)
    p2p_on_device(
        cnt=cnt_d, x=x_d, y=y_d, q=q_d,
        lst=Rows(lst_d, offsets=offsets_d),             # a ragged argument
        contribution=Rows(contribution_d, offsets=offsets_d),
        pot=pot_d,                                       # written in place
    )

Nothing is copied to the host and nothing is converted. An array is passed as
the dtype the kernel reads it as, contiguous, and in the queue's context, or
the call is refused naming the argument and the dtype; :meth:`LoopyExecutor.run
<loopty.executor.LoopyExecutor.run>` is the call that converts and copies.
The argument contract every call owes the term is checked on the device
(:mod:`loopty.device_contract`): the same checks, the same messages, and only
counts read back. :meth:`Compiled.checking_once` checks named arguments once
per buffer, for arrays built once and used many times.

A call returns once the kernel is enqueued, as a pyopencl kernel does: read
an output on the host after waiting for :attr:`Compiled.last_event`, or
through a ``.get()``, which waits. It waits for the device itself only where
the contract's counts are read, before the launch, and where the kernel has a
checked point, whose flag of four bytes is read after it to raise the error
the native run raises.

``schedule.compiled()`` on a C schedule is the same call on the host: numpy
arrays in, used as they are, outputs written in place, the kernel built once,
and the argument contract checked on the host.

:class:`Rows` is a ragged argument of a compiled call: flat values and row
offsets, kept where they are. :class:`~loopty.arr.Arr` stays the host's
array; ``Rows.numpy()`` makes the host copy, when one is wanted.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from ctypes import addressof, c_char
from typing import Any

import numpy as np

__all__ = ["Compiled", "Prepared", "Rows", "SlowCall", "compiled_only", "on_a_device"]


class SlowCall(UserWarning):
    """A compiled call that runs the kernel's body in Python before the kernel.

    Issued once per compiled call, the first time it does so. Four causes
    make a call replay the body on its arguments, which can cost thousands of
    times the kernel: an access whose in-bounds fact is not decided at the
    call's sizes; index arithmetic computed in a numpy integer that may wrap
    at the call's sizes and scalars, so that the facts, which count exactly,
    may not hold natively; an access that reads its index from an array the
    kernel writes, whose element sort the contract checked only when the call
    started; and a conversion or a store whose safety the argument values
    decide. The message names the cause it found and how to have it decided
    instead.
    """


def on_a_device(value: Any) -> bool:
    """Whether ``value`` is a pyopencl array, without importing pyopencl."""
    module = sys.modules.get("pyopencl.array")
    return module is not None and isinstance(value, module.Array)


def _where(value: Any) -> str:
    """Where an array is, in words: a refusal names it."""
    return "an array on an OpenCL device" if on_a_device(value) else "a numpy array"


class Rows:
    """A ragged argument of a compiled call: flat values and where each row starts.

    ``Rows(values, offsets=offsets)`` is the ragged array whose row ``r`` is
    ``values[offsets[r]:offsets[r + 1]]``, as :meth:`loopty.arr.Arr.ragged`
    lays one out, with both arrays kept where they are: device arrays for a
    call on a device, numpy arrays for a C call. Building one reads no value;
    a compiled call checks the offsets where they are, and refuses offsets of
    another dtype than the kernel reads a row's start as. Several ragged
    arguments of one counts family may share one offsets array.

    :meth:`numpy` copies the rows to the host, as an :class:`~loopty.arr.Arr`:
    a copy made on purpose, and the only one.
    """

    __slots__ = ("__weakref__", "_offsets", "_values")

    def __init__(self, values: Any, *, offsets: Any) -> None:
        for what, array in (("values", values), ("offsets", offsets)):
            if not (isinstance(array, np.ndarray) or on_a_device(array)):
                raise TypeError(
                    f"the {what} of Rows are a numpy array or a pyopencl array, "
                    f"not {type(array).__name__}"
                )
            if len(array.shape) != 1:
                raise ValueError(
                    f"the {what} of Rows are one-dimensional, and these have "
                    f"shape {tuple(array.shape)}: a ragged array stores its "
                    "values flat"
                )
        if on_a_device(values) != on_a_device(offsets):
            raise TypeError(
                f"the values of Rows are {_where(values)} and its offsets "
                f"{_where(offsets)}: keep both where the call runs"
            )
        if offsets.shape[0] < 1:
            raise ValueError("offsets must be a 1-D array with at least one entry")
        if np.dtype(offsets.dtype).kind not in "iu":
            raise TypeError(
                f"the offsets of Rows are integers, and these are "
                f"{np.dtype(offsets.dtype)}"
            )
        self._values = values
        self._offsets = offsets

    @property
    def values(self) -> Any:
        """The flat values, row after row."""
        return self._values

    @property
    def offsets(self) -> Any:
        """Where each row starts in :attr:`values`, and where the last one ends."""
        return self._offsets

    @property
    def nrows(self) -> int:
        """The number of rows: one less than the number of offsets."""
        return int(self._offsets.shape[0]) - 1

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the values."""
        return np.dtype(self._values.dtype)

    @property
    def on_device(self) -> bool:
        """Whether the rows are on an OpenCL device."""
        return on_a_device(self._values)

    def numpy(self) -> Any:
        """The rows on the host, as a ragged :class:`~loopty.arr.Arr`; a copy.

        From a device, both arrays are copied; numpy arrays are shared, with
        the offsets as 64-bit integers, the dtype an ``Arr`` keeps them in.
        """
        from loopty.arr import Arr

        if self.on_device:
            return Arr(self._values.get(), self._offsets.get())
        return Arr(self._values, self._offsets)

    def __repr__(self) -> str:
        where = "device" if self.on_device else "host"
        return (
            f"Rows({self.nrows} rows, {int(self._values.shape[0])} values of "
            f"{self.dtype}, on the {where})"
        )


def compiled_only(supplied: Mapping[str, Any]) -> None:
    """Refuse a device array or a :class:`Rows` where numpy arrays are taken.

    A native call, :meth:`~loopty.executor.LoopyExecutor.run` and the
    differential comparison take numpy arrays and :class:`~loopty.arr.Arr`;
    the call that takes arrays where they are is a compiled call.
    """
    for name, value in supplied.items():
        if isinstance(value, Rows):
            raise TypeError(
                f"the argument {name} is a Rows, which a compiled call takes "
                "(schedule.compiled(...)). This call takes numpy arrays and "
                f"Arr: pass {name}.numpy(), which copies the rows to the host"
            )
        if on_a_device(value):
            raise TypeError(
                f"the argument {name} is an array on an OpenCL device, which a "
                "compiled call takes: schedule.compiled(queue) builds one for "
                "the queue's device. This call takes numpy arrays and Arr"
            )


class _Missing:
    pass


#: How many sets of sizes a compiled call keeps what it made for; past them
#: it starts again.
_SIZED_KEPT = 1024


_NEEDS_VALUES = _Missing()


def _with_auto_offsets(kernel: Any, lowering: Any) -> Any:
    """Give every OpenCL ``GlobalArg`` ``offset=lp.auto`` for zero-copy views.

    Compiled OpenCL calls accept contiguous ``pyopencl.array.Array`` slices
    starting at an element-aligned byte offset in their buffer without copying.
    Internal checked-point flags (always allocated fresh at offset 0 by
    :class:`Compiled`) keep ``offset=0``.
    """
    import loopy as lp

    flags = set(lowering.checks)
    updated = False
    callables = dict(kernel.callables_table)
    for name, clbl in callables.items():
        if not isinstance(clbl, lp.CallableKernel):
            continue
        sub = clbl.subkernel
        new_args = []
        changed = False
        for arg in sub.args:
            if (
                isinstance(arg, lp.ArrayArg)
                and arg.address_space == lp.AddressSpace.GLOBAL
                and arg.offset == 0
                and arg.name not in flags
            ):
                arg = arg.copy(offset=lp.auto)
                changed = True
            new_args.append(arg)
        if changed:
            callables[name] = clbl.copy(subkernel=sub.copy(args=new_args))
            updated = True
    if not updated:
        return kernel
    return kernel.copy(callables_table=type(kernel.callables_table)(callables))


class Compiled:
    """A kernel built once, called on arrays where they are.

    Made by :meth:`loopty.schedule.Schedule.compiled`; see the module for
    what a call does. A call takes the kernel's arguments by name, and
    ``wait_for=``, the pyopencl events to wait for before the contract's
    checks and the kernel run; it returns the outputs, the arrays passed for
    them, by name. :attr:`last_event` is the event of the last launch
    (``None`` on the C target).
    """

    def __init__(self, obj: Any, queue: Any = None) -> None:
        from loopty.device_contract import CallContract
        from loopty.executor import ArgumentPlan, _entry_offsets, _resolve, for_device
        from loopty.isl_reading import declining
        from loopty.launches import LaunchPlan

        plan = obj if isinstance(obj, LaunchPlan) else None
        if plan is not None:
            obj = plan._checked_schedule()
        with declining():
            term, kernel, lowering, target = _resolve(obj)
            if plan is not None:
                kernel = plan._unit
        names = [name for name, _ in term.params]
        if "wait_for" in names:
            raise TypeError(
                f"{term.name} has a parameter called wait_for, which a compiled "
                "call keeps for the events it waits for. Rename the parameter"
            )
        self._source = obj
        self._term = term
        self._lowering = lowering
        self._target = target
        self._plan = ArgumentPlan(term, lowering)
        self._offsets_args = _entry_offsets(term, lowering)
        #: What a call at a set of sizes needs beside its arrays, by the sizes
        #: (:meth:`_sized_at`); at most :data:`_SIZED_KEPT` of them.
        self._sized: dict[tuple[Any, ...], dict[str, Any]] = {}
        #: A C program's executor with its arrays on the heap, by the arrays
        #: moved there, which is the same code at every size (:meth:`_heap`).
        self._heaps: dict[frozenset[str], Any] = {}
        self._pads: dict[np.dtype, Any] = {}
        #: The key of the last host call whose checks read only their layout,
        #: with its sizes, as one tuple that a call reads and replaces whole,
        #: so that two threads never pair one call's key with another's
        #: sizes; see :meth:`_layout_key`.
        self._checked: tuple[tuple[Any, ...], Mapping[str, Any]] | None = None
        #: Whether :class:`SlowCall` was issued; shared with a copy.
        self._said_slow = [False]
        self.last_event: Any = None
        if target == "opencl":
            if queue is None:
                raise TypeError(
                    f"{self._display()} runs on an OpenCL device, and a compiled "
                    "call is bound to the caller's queue: compiled(queue), with a "
                    "pyopencl.CommandQueue"
                )
            self._queue = queue
            self._context = queue.context
            self._kernel = for_device(
                _with_auto_offsets(kernel, lowering), lowering, queue.device
            )
            self._executor = self._kernel.executor(queue.context)
            self._build(self._executor)
        else:
            if queue is not None:
                raise TypeError(
                    f"{self._display()} is a C schedule and runs on the host, "
                    "where no queue is needed: compiled(). Retarget it to run on "
                    "the queue's device: schedule.retarget('opencl').compiled(queue)"
                )
            self._queue = None
            self._context = None
            self._kernel = kernel
            self._executor = None
            if not term.temporaries:
                self._executor = kernel.executor()
                self._build(self._executor)
            else:
                # The arrays a call moves off the stack are all of them unless
                # one is empty at its sizes: that build is made now, once.
                from loopty.lower import movable_temporaries

                self._heap(frozenset(movable_temporaries(kernel, term)), None)
        self._contract = CallContract(dict(term.params), self._queue)
        self._find_probes()

    def _find_probes(self) -> None:
        """Find now what every call asks of its sizes, the same at every size.

        The typing of the walk that refuses where the native run does
        (:func:`loopty.refusal.walk_of`) and the accesses whose in-bounds
        fact the sizes leave open (:attr:`loopty.term.Term.access_check_sizes`),
        with the index arithmetic each size bounds
        (:attr:`loopty.term.Term.subscript_spans`) and the arithmetic of the
        conditions isl states (:attr:`loopty.term.Term.condition_spans`),
        which the first call made otherwise. One that raises is left to the
        call, which raises it where it did.
        """
        from loopty.isl_reading import declining
        from loopty.refusal import walk_of

        term = self._term
        with declining():
            walk_of(term).find_probes()
            try:
                term.access_check_sizes  # noqa: B018 - a cached property, made now
                term.subscript_spans  # noqa: B018 - a cached property, made now
                term.condition_spans  # noqa: B018 - a cached property, made now
            except Exception:  # noqa: BLE001 - raised again where a call asks it
                pass

    def _copy(self, **changes: Any) -> Compiled:
        """This call, sharing its build, with ``changes`` to its attributes."""
        other = object.__new__(Compiled)
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        other.last_event = None
        return other

    def _display(self) -> str:
        from loopty.schedule import Schedule

        if isinstance(self._source, Schedule):
            return repr(self._source)
        return self._term.name

    def _build(self, executor: Any) -> None:
        """Generate and build the code now, where every argument's dtype is known.

        loopy builds on the first call otherwise; building here makes the call
        what it says, built once, and a kernel that cannot be built is refused
        where it is compiled and not where it is first run.
        """
        from loopty.executor import _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

        if getattr(executor, "has_runtime_typed_args", True):
            return
        with declining(), naming_the_fix(self._lowering), _quiet_parameter_finder():
            executor.translation_unit_info(executor.arg_to_dtype({}))

    def __repr__(self) -> str:
        if self._queue is not None:
            where = f"on {self._queue.device.name.strip()}"
        else:
            where = "on the host"
        once = sorted(self._contract.once)
        checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<compiled {self._display()} {where}{checking}>"

    # {{{ the surface

    @property
    def queue(self) -> Any:
        """The queue the call enqueues on; ``None`` for a C call."""
        return self._queue

    @property
    def target(self) -> str:
        """``"opencl"`` or ``"c"``: where the call runs."""
        return self._target

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads each array argument as, by name.

        A ragged argument's is its values'; where its rows start is
        :attr:`offsets_dtypes`. An array passed in another dtype is refused,
        so these are the dtypes to make the arrays in, once.
        """
        from loopty.term import ArrType

        return {
            name: self._plan.dtypes[name]
            for name, typ in self._plan.types.items()
            if isinstance(typ, ArrType) and name in self._plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads where each ragged argument's rows start in.

        That of the offsets argument the lowering flattens it through: the
        sort of an offsets parameter the kernel declares (``Nat``, 64 bits),
        or 32 bits for the one the lowering adds.
        """
        return {
            name: self._plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._plan.types and offsets in self._plan.dtypes
        }

    def checking_once(self, *names: str) -> Compiled:
        """This call, checking ``names`` on first use of each buffer only.

        The arguments named are checked the first time a call passes a given
        array for them, and assumed unchanged on the calls after that pass the
        same array: for a tree built once and applied many times, whose index
        arrays the contract would otherwise read at every call. A new array,
        a new counts or offsets array beside it, or new bounds (new sizes) is
        checked again. The rows :meth:`facts` gives these arguments read
        *assumed*: their values are taken on trust between the first call and
        the next one with another array. With no names, every argument whose
        values a call checks is checked so. The build is shared.
        """
        known = [
            name for name in self._plan.names if self._contract.properties(name)
        ]
        names = names or tuple(known)
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self._term.name} whose values "
                "a call checks; those are "
                + (", ".join(known) if known else "none")
            )
        return self._copy(_contract=self._contract.checking_once(names))

    @property
    def contract(self) -> tuple[str, ...]:
        """The argument contract, a line per argument whose values a call checks.

        ``lst: rows laid out by its offsets, rows as long as cnt says, in
        bounds, checked on the device at every call (tested)``, or, for an
        argument :meth:`checking_once` names, ``... checked on first use of
        this buffer, assumed unchanged since (assumed)``.
        """
        return tuple(
            f"{fact.statement} ({fact.status.value})" for fact in self.facts()
        )

    def facts(self) -> list[Any]:
        """The argument contract as ledger facts, one per argument checked.

        ``tested`` for an argument checked at every call, on the device or on
        the host, and ``assumed`` for one :meth:`checking_once` names, whose
        values are checked on first use of a buffer and taken on trust after.
        """
        from lanky.ledger import Fact, Status, fact_id

        from loopty.schedule import Schedule, definition_of

        rows = []
        where = "on the device" if self._queue is not None else "on the host"
        for name in self._plan.names:
            properties = self._contract.properties(name)
            if not properties:
                continue
            once = name in self._contract.once
            how = (
                "checked on first use of this buffer, assumed unchanged since"
                if once
                else f"checked {where} at every call"
            )
            if isinstance(self._source, Schedule):
                identifier = self._source.fact_id("argument", detail=name)
                at = self._source.where
            else:
                identifier = fact_id(
                    "argument", **definition_of(self._source, self._term), detail=name
                )
                at = self._term.where
            rows.append(
                Fact(
                    id=identifier,
                    kind="argument",
                    statement=f"{name}: {', '.join(properties)}, {how}",
                    status=Status.ASSUMED if once else Status.TESTED,
                    decided_by=None if once else "contract",
                    provenance={"target": self._target, "once": once},
                    where=at,
                    owner=self._term.name,
                )
            )
        return rows

    # }}}

    # {{{ a call

    def __call__(self, /, wait_for: Any = None, **arguments: Any) -> dict[str, Any]:
        """Enqueue the kernel on ``arguments``, by name; return the outputs.

        The outputs are the arrays passed for them, written in place, by name.
        On a device the call returns once the kernel is enqueued; see the
        module.
        """
        from loopty.contract import check_arguments, resolve_sizes
        from loopty.executor import _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

        term, lowering = self._term, self._lowering
        supplied = self._supplied(arguments)
        key = self._layout_key(supplied)
        checked = self._checked
        if key is not None and checked is not None and checked[0] == key:
            # The checks read nothing but what the key holds, and passed on it.
            sizes = checked[1]
        else:
            self._require_layout(supplied)
            contract = self._contract
            contract.wait_for = wait_for
            try:
                check_arguments(
                    dict(term.params),
                    supplied,
                    self._offsets_args,
                    written=lowering.results,
                    deferred_counts=term.deferred_counts,
                    checks=contract,
                )
            finally:
                contract.wait_for = None
            sizes = resolve_sizes(dict(term.params), supplied)
            if key is not None:
                self._checked = (key, sizes)
        sized = self._sized_at(sizes, supplied)
        if sized["refusal"] is _NEEDS_VALUES:
            self._say_slow(sized, sizes)
            self._refuse_on_values(supplied)
        call, flags = self._call(supplied, sized)
        executor = sized.get("executor") or self._executor
        with declining(), naming_the_fix(lowering), _quiet_parameter_finder():
            if self._queue is not None:
                event, _out = executor(self._queue, wait_for=wait_for, **call)
                self.last_event = event
            else:
                executor(**call)
                self.last_event = None
        for flag, message in lowering.checks.items():
            held = flags[flag]
            raised = held.get() if self._queue is not None else held
            if np.asarray(raised).reshape(-1)[0]:
                # A checked point of a program: the statements after it did not
                # run, as natively.
                raise ValueError(message)
        return {name: supplied[name] for name in lowering.results}

    def _layout_key(self, supplied: Mapping[str, Any]) -> tuple[Any, ...] | None:
        """What the checks of a host call read, where they read nothing else.

        For a call on the host whose arguments are numpy arrays and numbers,
        none of whose values the contract checks (an index array's bounds, a
        ``Nat``'s sign): each array's address, shape, strides, dtype and
        whether it may be written, and each number. Every check such a call
        makes (layout, dtypes, shapes, sizes, storage shared between
        arguments) is a function of these, so a call with the key of the last
        one that passed passes them too, and is not checked again. ``None``
        for any other call, which is checked in full.
        """
        from loopty.term import ArrType

        if self._queue is not None:
            return None
        parts: list[Any] = []
        for name, value in supplied.items():
            if isinstance(value, np.ndarray):
                typ = self._plan.types.get(name)
                if not isinstance(typ, ArrType) or self._contract.properties(name):
                    return None
                parts.append((
                    name,
                    value.__array_interface__["data"][0],
                    value.shape,
                    value.strides,
                    value.dtype.str,
                    value.flags.writeable,
                ))
            elif isinstance(value, int | float | np.number) and not isinstance(
                value, bool | np.bool_
            ):
                parts.append((name, type(value), value))
            else:
                return None
        return tuple(parts)

    def prepare(self, **arguments: Any) -> Prepared:
        """Check this call once and reuse it on the same host arrays.

        ``step = call.prepare(x=x, y=y)`` makes every check a call makes (the
        argument contract, the sizes, the layout), runs the kernel once, and
        returns a :class:`Prepared` call: calling it, ``step()``, runs the
        kernel again on the same arrays. A direct binding still guards buffer
        layout and permissions on every invocation. For a kernel
        applied many times to arrays refilled in place, where the checks of an
        ordinary call cost more than the kernel. The caller promises what
        :meth:`checking_once` assumes, for every argument: the values of the
        arrays a call checks (index arrays, counts, offsets) do not change
        between runs; refilling the other arrays in place is what the
        prepared call is for. It keeps the arrays alive. Host builds only.

        Refused where a call's safety rests on the argument values, which a
        prepared call would not ask again (an access the facts leave to the
        values): make that ordinary call instead.
        """
        if self._queue is not None:
            raise ValueError(
                f"{self._display()} runs on a device; prepare() is for a host "
                "build. A device call enqueues on its queue already"
            )
        from loopty.contract import check_arguments, resolve_sizes
        from loopty.executor import _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

        term, lowering = self._term, self._lowering
        supplied = self._supplied(arguments)
        self._require_layout(supplied)
        check_arguments(
            dict(term.params),
            supplied,
            self._offsets_args,
            written=lowering.results,
            deferred_counts=term.deferred_counts,
            checks=self._contract,
        )
        sizes = resolve_sizes(dict(term.params), supplied)
        sized = self._sized_at(sizes, supplied)
        if sized["refusal"] is _NEEDS_VALUES:
            raise ValueError(
                f"{self._display()}: at these sizes a call's safety rests on its "
                "argument values, which a prepared call would not check again: "
                "make an ordinary call"
            )
        call, flags = self._call(supplied, sized)
        executor = sized.get("executor") or self._executor
        prepared = Prepared(
            self._display(),
            executor,
            call,
            flags,
            dict(lowering.checks),
            tuple(sized.get("heap", {})),
            {name: supplied[name] for name in lowering.results},
            (declining, naming_the_fix, lowering, _quiet_parameter_finder),
        )
        prepared()
        prepared._bound = _bind_host(executor, call)
        prepared._layout_only = self._layout_key(supplied) is not None
        return prepared

    def _supplied(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """The arguments by parameter, with a rule's result made; refuse a stray one."""
        plan = self._plan
        unknown = [name for name in arguments if name not in plan.names]
        if unknown:
            raise TypeError(
                f"{self._term.name} has no parameter {unknown[0]}; its parameters "
                f"are {', '.join(plan.names)}"
            )
        supplied = dict(arguments)
        result = self._term.result
        if result is not None and result not in supplied:
            dtype = plan.dtypes.get(result, np.dtype(np.float64))
            if self._queue is not None:
                import pyopencl.array as cla

                supplied[result] = cla.zeros(self._queue, 1, dtype)
            else:
                supplied[result] = np.zeros(1, dtype)
        missing = [
            name
            for name in plan.names
            if name not in supplied and not plan.set_aside(name)
        ]
        if missing:
            raise TypeError(
                f"{self._term.name} needs {', '.join(missing)}: a compiled call "
                "takes every argument of the kernel, by name"
            )
        return supplied

    def _require_layout(self, supplied: Mapping[str, Any]) -> None:
        """Refuse an argument the kernel would need converted or copied to read.

        Each array has to be where the call runs, of the dtype its parameter
        is lowered to, and one contiguous block (on OpenCL, contiguous views
        starting at an element-aligned offset in their buffer are supported
        without copying); a ragged one is a :class:`Rows` (or, on the host, a
        ragged :class:`~loopty.arr.Arr`), whose offsets are of the dtype the
        kernel reads a row's start as.
        """
        from loopty.arr import Arr
        from loopty.term import ArrType

        plan = self._plan
        device = self._queue is not None
        for name, typ in plan.types.items():
            if name not in supplied or plan.set_aside(name):
                continue
            value = supplied[name]
            if not isinstance(typ, ArrType):
                if isinstance(value, Rows | Arr) or on_a_device(value) or (
                    isinstance(value, np.ndarray) and value.ndim
                ):
                    raise TypeError(
                        f"the argument {name} is an array, and {name} is a scalar "
                        f"parameter ({typ}): pass a number"
                    )
                continue
            if typ.domain is not None:
                self._require_domain(name, typ, value)
                continue
            if any(typ.ragged):
                if isinstance(value, Rows):
                    values, offsets = value.values, value.offsets
                elif isinstance(value, Arr) and value.is_ragged and not device:
                    values, offsets = value.numpy(), value.offsets
                else:
                    raise TypeError(
                        f"the argument {name} is ragged ({name}: {typ}), and a "
                        "compiled call takes a ragged argument as "
                        f"Rows(values, offsets=offsets){self._here()}"
                    )
                self._require_array(name, values, typ)
                explicit = self._lowering.ragged.get(name)
                if explicit is not None and explicit not in supplied:
                    self._require_offsets(name, offsets, plan.dtypes.get(explicit))
                continue
            if isinstance(value, Rows):
                raise TypeError(
                    f"the argument {name} is a Rows, and {name}: {typ} has no "
                    "ragged axis: pass its array"
                )
            if isinstance(value, Arr) and not device:
                if value.is_ragged:
                    raise TypeError(
                        f"the argument {name} is a ragged Arr, and {name}: {typ} "
                        "has no ragged axis: pass its array"
                    )
                value = value.numpy()
            self._require_array(name, value, typ)

    def _here(self) -> str:
        if self._queue is not None:
            return ", both arrays on the queue's device"
        return ", both numpy arrays"

    def _require_array(self, name: str, array: Any, typ: Any) -> None:
        """Refuse ``array`` for ``name`` unless the kernel reads it as it is."""
        device = self._queue is not None
        if device and not on_a_device(array):
            raise TypeError(
                f"the argument {name} is {self._what(array)}, and this call runs on "
                f"{self._queue.device.name.strip()}: pass an array on the device, "
                f"pyopencl.array.to_device(queue, {name}), made once and kept"
            )
        if not device and not isinstance(array, np.ndarray):
            raise TypeError(
                f"the argument {name} is {self._what(array)}, and this call runs on "
                "the host: pass a numpy array, or compile a schedule for "
                "target='opencl' with compiled(queue)"
            )
        want = self._plan.dtypes.get(name)
        got = np.dtype(array.dtype)
        if want is not None and got != want:
            raise TypeError(self._dtype_refusal(name, got, want, typ))
        if not array.flags.c_contiguous:
            raise TypeError(
                f"the argument {name} is strided, not one contiguous block, and the "
                f"kernel reads {name} as a contiguous array. A compiled call does "
                f"not copy its arguments: pass a contiguous array (an output "
                f"written into a copy would not reach {name})"
            )
        if device:
            self._require_device_offset(name, array, got)
            if array.context != self._context:
                raise TypeError(
                    f"the argument {name} is in another OpenCL context than the "
                    "queue this call was compiled for: make it with that queue"
                )

    @staticmethod
    def _require_device_offset(label: str, array: Any, dtype: np.dtype) -> None:
        """Refuse an OpenCL array offset that cannot be passed as an element index."""
        offset = int(getattr(array, "offset", 0))
        if not offset:
            return
        if offset % dtype.itemsize:
            raise TypeError(
                f"the argument {label} starts {offset} bytes into its buffer, "
                f"which is not aligned to its {dtype} element size "
                f"({dtype.itemsize} bytes). A compiled call does not copy its "
                "arguments: pass an array aligned to its element size"
            )
        elements = offset // dtype.itemsize
        if elements >= 2**31:
            raise TypeError(
                f"the argument {label} starts {elements} elements into its buffer, "
                "past the 32-bit offset range the kernel indexes with. A compiled "
                "call does not copy its arguments: pass an array within 32-bit "
                "element offset range"
            )

    @staticmethod
    def _what(array: Any) -> str:
        from loopty.arr import Arr

        if isinstance(array, Arr):
            return "an Arr, on the host"
        if isinstance(array, np.ndarray) or on_a_device(array):
            return _where(array)
        return f"a {type(array).__name__}"

    def _dtype_refusal(self, name: str, got: np.dtype, want: np.dtype, typ: Any) -> str:
        from loopty.contract import _shown_sort, integral_sort

        sort = getattr(typ, "dtype", typ)
        why = ""
        if integral_sort(sort) and got.kind not in "iu":
            why = f": its elements are values of {sort}, which are whole numbers"
        fix = f"{name}.astype(np.{want.name})"
        if got.kind == "b" and want.itemsize == got.itemsize:
            fix = f"{name}.view(np.{want.name}), which copies nothing"
        return (
            f"the argument {name} holds {got}, and the kernel reads {name} as "
            f"{want}, the dtype it stores {_shown_sort(sort)} in{why}. A compiled "
            f"call does not convert its arguments, which would be a copy: pass "
            f"{fix}"
        )

    def _require_offsets(self, name: str, offsets: Any, want: np.dtype | None) -> None:
        got = np.dtype(offsets.dtype)
        if want is not None and got != want:
            raise TypeError(
                f"the offsets of {name} are {got}, and the kernel reads where a "
                f"row of {name} starts as {want}. A compiled call does not convert "
                f"its arguments, which would be a copy: pass the offsets as "
                f"{want}, offsets.astype(np.{want.name}), made once and kept"
            )
        if not offsets.flags.c_contiguous:
            raise TypeError(
                f"the offsets of {name} are strided, not one contiguous block; "
                "a compiled call does not copy its arguments: pass a contiguous "
                "array"
            )
        if self._queue is not None:
            self._require_device_offset(f"offsets of {name}", offsets, got)
            if offsets.context != self._context:
                raise TypeError(
                    f"the offsets of {name} are in another OpenCL context than the "
                    "queue this call was compiled for: make them with that queue"
                )

    def _require_domain(self, name: str, typ: Any, value: Any) -> None:
        from loopty.arr import Arr

        if self._queue is not None:
            raise TypeError(
                f"the argument {name} is an array over the domain {typ.domain}, "
                "which a compiled call on a device does not take yet: its cells "
                "are laid out by the domain on the host. Run the schedule with "
                "LoopyExecutor(queue=queue).run(...)"
            )
        if not (isinstance(value, Arr) and value.domain is not None):
            return  # the contract names what an array over a domain needs
        self._require_array(name, value.numpy(), typ)

    # }}}

    # {{{ what the sizes decide, kept per size

    def _sized_at(
        self, sizes: Mapping[str, int], supplied: Mapping[str, Any]
    ) -> dict[str, Any]:
        """What a call at ``sizes`` needs beside its arrays, made once per size.

        The layouts of the program's arrays over domains, their tables of
        rows and lengths, the sizes the kernel takes as values, the checks of
        the sizes (assumptions, allocations, and :func:`refuse_where_native_does
        <loopty.refusal.refuse_where_native_does>` from the sizes alone), and
        on the C target the kernel with a program's arrays on the heap and its
        executor.
        """
        from loopty.arr import Arr

        domains = frozenset(
            name
            for name, value in supplied.items()
            if isinstance(value, Arr) and value.domain is not None
        )
        aside = any(self._plan.set_aside(name) for name in supplied)
        key = (tuple(sorted(sizes.items())), domains, aside)
        kept = self._sized.get(key)
        if kept is not None:
            return kept
        made = self._make_sized(sizes, supplied, aside)
        if len(self._sized) >= _SIZED_KEPT:
            # Made again at little cost: the build, the walk's typing and the
            # executors are kept apart from the sizes.
            self._sized.clear()
        self._sized[key] = made
        return made

    def _make_sized(
        self, sizes: Mapping[str, int], supplied: Mapping[str, Any], aside: bool
    ) -> dict[str, Any]:
        from loopty.contract import made_extents, made_fibers
        from loopty.executor import (
            _check_assumptions,
            _declared_layouts,
            _off_the_stack,
        )
        from loopty.isl_reading import declining
        from loopty.refusal import NeedsHostValues, refuse_where_native_does

        term, lowering = self._term, self._lowering
        _check_assumptions(self._source, term, supplied)
        fibers: dict[str, list[Any]] = {}
        for fiber in term.fibers:
            fibers.setdefault(fiber.made, []).append(fiber)
        for name, typ in term.temporaries:
            made_fibers(fibers.get(name, ()), sizes)
            made_extents(((name, typ),), sizes)
        with declining():
            try:
                refused = refuse_where_native_does(
                    term, supplied, kernel=self._kernel, lowering=lowering,
                    values=False,
                )
            except NeedsHostValues as needs:
                refused = _NEEDS_VALUES
                replayed_for = str(needs.args[0]) if needs.args else term.name
                replayed_because = needs.args[1] if len(needs.args) > 1 else None
        if refused is not None and refused is not _NEEDS_VALUES:
            # A program's later call refused at these sizes: run() runs the
            # program up to it, and a compiled call refuses before it runs.
            raise refused
        layouts = _declared_layouts(term, lowering, supplied)
        fixed, values = self._plan.sized(layouts, sizes, aside)
        made: dict[str, Any] = {
            "layouts": layouts, "values": values, "refusal": refused,
        }
        if refused is _NEEDS_VALUES:
            made["replayed_for"] = replayed_for
            made["replayed_because"] = replayed_because
        if self._queue is not None:
            import pyopencl.array as cla

            made["fixed"] = {
                name: cla.to_device(self._queue, value)
                if isinstance(value, np.ndarray) else value
                for name, value in fixed.items()
            }
            return made
        made["fixed"] = fixed
        if term.temporaries:
            lengths = {
                arg: fixed[arg] for arg in lowering.temporary_sizes.values()
            }
            _kernel, heap = _off_the_stack(self._kernel, term, supplied, lengths)
            made["heap"] = heap
            made["executor"] = self._heap(frozenset(heap), (supplied, lengths))
        return made

    def _heap(
        self,
        moved: frozenset[str],
        at: tuple[Mapping[str, Any], Mapping[str, int]] | None,
    ) -> Any:
        """The executor of the kernel with the arrays ``moved`` on the heap, built once.

        Its code is the same at every size at which the same arrays are moved:
        their shapes stay symbolic, and only an array with no cells at the
        sizes stays on the stack (:func:`loopty.lower.heap_temporaries`).
        ``at`` is a call's arguments and the lengths of its arrays, or
        ``None`` for every array moved.
        """
        from loopty.executor import _off_the_stack, _quiet_parameter_finder
        from loopty.isl_reading import declining
        from loopty.refusal import naming_the_fix

        executor = self._heaps.get(moved)
        if executor is None:
            supplied, lengths = at if at is not None else (None, None)
            kernel, _heap = _off_the_stack(self._kernel, self._term, supplied, lengths)
            with declining(), naming_the_fix(self._lowering), _quiet_parameter_finder():
                executor = kernel.executor()
            self._build(executor)
            self._heaps[moved] = executor
        return executor

    def _say_slow(self, sized: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        """Say once per compiled call that it replays the body (:class:`SlowCall`)."""
        if self._said_slow[0]:
            return
        self._said_slow[0] = True
        import warnings

        from loopty.refusal import (
            _listed,
            _said,
            resting_accesses,
            undecided_accesses,
            wrapping_conditions,
            wrapping_spans,
        )

        term = self._term
        stmt = sized.get("replayed_for", term.name)
        causes = []
        wrapped = wrapping_conditions(term, sizes, of_sum=False)
        if wrapped:
            what = "; ".join(why for _stmt, why in wrapped[:2]) + (
                "; ..." if len(wrapped) > 2 else ""
            )
            causes.append(
                "a condition whose arithmetic may wrap natively at these "
                "sizes, where isl decides it by its exact count. The body runs "
                "each such statement over its loops with the condition "
                "computed as numpy computes it, and the call is refused where "
                f"numpy would run an instance the kernel leaves out. {what}"
            )
        if sized.get("replayed_because") != "condition" and any(
            s.id == stmt for s in term.stmts
        ):
            # The walk needed the values for a statement's own conversion or
            # store, before any access was asked.
            causes.append(
                f"a conversion or a store in {_said(term, stmt)} whose safety "
                "the argument values decide. State the bound that decides it "
                "(lanky check names it)"
            )
        else:
            wraps = wrapping_spans(term, sizes)
            if wraps:
                what = "; ".join(wraps[:2]) + ("; ..." if len(wraps) > 2 else "")
                causes.append(
                    "index arithmetic that may wrap: isl counts exactly, and an "
                    "in-bounds fact holds natively only where numpy computes the "
                    f"index exactly. {what}"
                )
            accesses = undecided_accesses(term, sizes)
            if accesses:
                what = "; ".join(accesses[:3]) + (
                    "; ..." if len(accesses) > 3 else ""
                )
                causes.append(
                    "an access whose in-bounds fact is not decided at these "
                    f"sizes: {what}. Index the axis with an array whose element "
                    "type is the axis's, or a shorter one (Arr[..., Fin[m]]), or "
                    "guard the access, and it is checked once, when the kernel "
                    "is built"
                )
            resting, written = resting_accesses(term)
            if resting:
                what = "; ".join(resting[:3]) + ("; ..." if len(resting) > 3 else "")
                fix = ""
                if written:
                    names = _listed(written)
                    it = "it" if len(written) == 1 else "them"
                    fix = (
                        f". The contract checks {names} when the call starts, "
                        f"and the body can change {it} before the access reads "
                        f"{it}. Compute {names} in another kernel and pass "
                        f"{it} in, and the access is checked once, when the "
                        "kernel is built"
                    )
                causes.append(
                    "an access that reads its index through what the kernel "
                    f"writes: {what}{fix}"
                )
            if not causes:
                causes.append(
                    f"what {term.name} reads at these sizes, which the walk "
                    "could not decide from the sizes alone"
                )
        why = ". It also checks ".join(causes)
        warnings.warn(
            SlowCall(
                f"{self._display()}: a call at these sizes runs the body in "
                f"Python on its arguments before the kernel, to check {why}"
            ),
            stacklevel=3,
        )

    def _refuse_on_values(self, supplied: Mapping[str, Any]) -> None:
        """A call whose refusal question its values decide: the host's, or none.

        On the host the body is replayed on the arguments, as
        :meth:`~loopty.executor.LoopyExecutor.run` does; on a device that
        would copy every argument to the host, and the call is refused.
        """
        from loopty.isl_reading import declining
        from loopty.refusal import refuse_where_native_does

        if self._queue is not None:
            raise ValueError(
                f"{self._term.name} has an access or a conversion whose safety "
                "its argument values decide at these sizes, which the native "
                "run checks by running the body on them. A compiled call on a "
                "device does not copy its arguments to the host to do that: "
                "run it with LoopyExecutor(queue=queue).run(...) on numpy "
                "arrays, or state the bound that decides it (lanky check "
                "names the access)"
            )
        host = {
            name: value.numpy() if isinstance(value, Rows) else value
            for name, value in supplied.items()
        }
        with declining():
            refused = refuse_where_native_does(
                self._term, host, kernel=self._kernel, lowering=self._lowering
            )
        if refused is not None:
            raise refused

    # }}}

    # {{{ the kernel's arguments

    def _call(
        self, supplied: Mapping[str, Any], sized: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The kernel's arguments for one call, and the flags of its checked points.

        :meth:`loopty.executor.ArgumentPlan.host_call` without a conversion:
        each array as it was passed, a :class:`Rows` as its values and its
        offsets, an :class:`~loopty.arr.Arr` as its buffer.
        """
        from loopty.arr import Arr
        from loopty.executor import _as_scalar

        plan, lowering = self._plan, self._lowering
        device = self._queue is not None
        call: dict[str, Any] = {}
        for name, value in supplied.items():
            if plan.set_aside(name):
                continue
            if isinstance(value, Rows):
                call[name] = value.values
                offsets = lowering.ragged.get(name)
                if offsets is not None and offsets not in supplied:
                    call[offsets] = value.offsets
            elif isinstance(value, Arr):
                buffer = value.numpy()
                if value.domain is not None:
                    storage = lowering.storage.get(name, "box")
                    stored = value.stored(storage, sized["layouts"][name])
                    if stored is not buffer:
                        raise TypeError(
                            f"the argument {name} is laid out otherwise than the "
                            f"kernel reads it ({storage} over the declared "
                            "domain): a compiled call does not convert it. Build "
                            f"{name} with Arr.zeros(domain, storage={storage!r}) "
                            "over the kernel's own domain"
                        )
                    if name in plan.shapeless and isinstance(storage, str):
                        buffer = buffer.reshape(-1)
                elif value.is_ragged:
                    offsets = lowering.ragged.get(name)
                    if offsets is not None and offsets not in supplied:
                        call[offsets] = value.offsets
                call[name] = buffer
            elif isinstance(value, np.ndarray) or on_a_device(value):
                call[name] = value
            else:
                call[name] = _as_scalar(value, plan.dtypes.get(name))
        call.update(sized["fixed"])
        for name, owner in self._term.stored_counts:
            if name in plan.declared:
                call[name] = self._row_lengths(name, owner, supplied)
        flags: dict[str, Any] = {}
        for flag in lowering.checks:
            dtype = plan.dtypes.get(flag, np.dtype(np.int32))
            if device:
                import pyopencl.array as cla

                flags[flag] = cla.zeros(self._queue, 1, dtype)
            else:
                flags[flag] = np.zeros(1, dtype)
            call[flag] = flags[flag]
        for name, value in sized["values"].items():
            call.setdefault(name, value)
        for name, (shape, dtype) in sized.get("heap", {}).items():
            call[name] = np.zeros(shape, dtype=dtype)
        for name in plan.shapeless:
            value = call.get(name)
            if value is not None and getattr(value, "size", 1) == 0:
                # An empty flat buffer is given one inert cell, which no index
                # reaches (loopty.executor._pad_empty_arrays); the caller's
                # array stays as it was passed.
                call[name] = self._pad(np.dtype(value.dtype))
        return call, flags

    def _pad(self, dtype: np.dtype) -> Any:
        pad = self._pads.get(dtype)
        if pad is None:
            if self._queue is not None:
                import pyopencl.array as cla

                pad = cla.zeros(self._queue, 1, dtype)
            else:
                pad = np.zeros(1, dtype)
            self._pads[dtype] = pad
        return pad

    def _row_lengths(self, name: str, owner: str, supplied: Mapping[str, Any]) -> Any:
        """The physical row lengths of the ragged ``owner``, for a program's check."""
        from loopty.arr import Arr
        from loopty.device_contract import row_lengths

        value = supplied[owner]
        dtype = self._plan.dtypes.get(name, np.dtype(np.int64))
        if isinstance(value, Rows) and value.on_device:
            return row_lengths(self._queue, value, dtype)
        if isinstance(value, Rows):
            return np.diff(value.offsets).astype(dtype)
        if isinstance(value, Arr) and value.is_ragged:
            return value.counts.astype(dtype)
        raise ValueError(f"the ragged argument {owner} needs its physical row offsets")

    # }}}


def _bind_host(executor, call):
    """Freeze one Loopy C invocation after the checked run.

    Ask the actual generated invoker for ABI order and inferred sizes. Only
    bind a single direct call on the original buffers. More elaborate launch
    plans, packing, copied arguments and unknown Loopy APIs keep the executor.
    """
    from loopy.target.c import c_execution as host

    try:
        if type(executor) is not host.CExecutor or executor.packing_controller:
            return None
        info = executor.translation_unit_info(executor.arg_to_dtype(call))
        if len(info.c_kernels) != 1:
            return None
        kernel = info.c_kernels[0]
        if type(kernel) is not host.CompiledCKernel:
            return None
        fn = kernel._fn
        if fn.restype is not None or not fn.argtypes:
            return None
        launches = []
        info.invoker([lambda *args: launches.append(args)], **call)
        if len(launches) != 1:
            return None
        pointers, buffers = [], []
        original = {id(a) for a in call.values()}
        for arg, kind in zip(launches[0], fn.argtypes, strict=True):
            if type(arg) is np.ndarray:
                if id(arg) not in original or not arg.size:
                    return None
                pointers.append(arg.ctypes.data_as(kind))
                buffers.append((
                    arg, arg.ctypes.data, arg.shape, arg.strides, arg.dtype,
                    arg.flags.writeable, arg.flags.writeable and arg.flags.c_contiguous,
                ))
            elif type(arg) in (int, float, bool):
                pointers.append(kind(arg))
            else:
                return None
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        return None

    return _Direct(fn, pointers, buffers, getattr(kernel, "code", ""))


class _Direct:
    """One checked ABI binding. Keep the library and array owners alive."""

    def __init__(self, fn, pointers, buffers, source):
        self.fn = fn
        self.pointers = pointers
        self.buffers = buffers
        self.source = source

    def __call__(self):
        _check_buffers(self.buffers)
        self.fn(*self.pointers)


def _check_buffers(buffers, borrow=c_char.from_buffer):
    # Borrow a single byte to query the current address of writable C arrays.
    # Never retain the view across calls. Even an array with the same shape
    # can have moved after a resize. Read-only inputs need the NumPy path.
    for a, address, shape, strides, dtype, writable, direct in buffers:
        # Matching strides, shape and dtype imply unchanged contiguity.
        # Cache the address query choice, never the result of that query.
        if (
            a.shape != shape
            or a.strides != strides
            or a.dtype != dtype
            or a.flags.writeable != writable
        ):
            raise ValueError("prepared buffer changed layout, prepare again")
        current = addressof(borrow(a)) if direct else a.ctypes.data
        if current != address:
            raise ValueError("prepared buffer changed layout, prepare again")


class Prepared:
    """A host call on fixed arrays, checked once: :meth:`Compiled.prepare`.

    Calling it runs the kernel again on the arrays it was prepared with and
    returns the outputs, those arrays, by name. A program's checked point is
    still asked after every run, and a temporary the build keeps on the heap
    is zeroed before it, as an ordinary call does.
    """

    def __init__(
        self,
        name: str,
        executor: Any,
        call: dict[str, Any],
        flags: dict[str, Any],
        checks: dict[str, str],
        heap: tuple[str, ...],
        results: dict[str, Any],
        context: tuple[Any, ...],
    ) -> None:
        self._name = name
        self._executor = executor
        self._call = call
        self._flags = flags
        self._checks = checks
        self._heap = tuple(call[name] for name in heap)
        self.results = results
        self._context = context
        self._bound = None
        self._layout_only = False
        self._plain = not (heap or flags or checks)

    def __repr__(self) -> str:
        return f"<prepared {self._name} on the host>"

    def __call__(self) -> dict[str, Any]:
        """Run the kernel again on the prepared arrays; return the outputs."""
        # Plain direct kernels have neither heap to clear nor live program
        # checks. Keep the same buffer guards, skipping only empty passes.
        if self._plain and self._bound is not None:
            self._bound()
            return self.results
        declining, naming_the_fix, lowering, quiet = self._context
        for array in self._heap:
            array.fill(0)
        for flag in self._flags.values():
            flag.fill(0)
        if self._bound is None:
            with declining(), naming_the_fix(lowering), quiet():
                self._executor(**self._call)
        else:
            self._bound()
        for flag, message in self._checks.items():
            if np.asarray(self._flags[flag]).reshape(-1)[0]:
                raise ValueError(message)
        return self.results
