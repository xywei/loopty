"""Tracing: run the body once per branch, record what it did."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import os
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import (
    FunctionType,
)
from typing import Any

import islpy as isl
import numpy as np
from lanky.prelude import FinType, Refined, SumType
from lanky.terms import (
    Subscript,
    Sum,
    SymbolicBoolError,
    Var,
    _untraced,
    render,
    structurally_equal,
)

from loopty.ir.expr import (
    COMPARISON_TYPES,
    LOGICAL_NOT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.arr import ArrSpec, Ragged, RaggedSpec, normalize_annotation
from loopty.ir.bytecode import (
    UNKNOWN_CALL,
    called_function,
    loops_back,
    normalize_offset,
    overwritten_before_read,
)
from loopty.ir.description import describe, description_of
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.domain import Polyhedron, Union, index_domain
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
)
from loopty.ir.expr import (
    Chosen as Chosen,
)
from loopty.ir.expr import (
    Masked as Masked,
)
from loopty.ir.expr import (
    Select as Select,
)
from loopty.ir.flow import (
    NonAffine,
    access_relation,
    domain_set,
    expr_text,
    free_names,
    is_isl_keyword,
)
from loopty.ir.idx import Reflections
from loopty.ir.source import statement_text
from loopty.ir.term import (
    Access,
    ArrType,
    Binder,
    Callsite,
    Difference,
    ExplicitProduct,
    Reduction,
    ScopedTemp,
    Stmt,
    Term,
)

__all__ = [
    "EXACTNESS_ORDER",
    "MAX_RUNS",
    "NonPolyhedralError",
    "TraceError",
    "Tracer",
    "SymArr",
    "SymDom",
    "accesses_in",
    "current_tracer",
    "join_exactness",
    "mask_writes",
    "reduction_exactness",
    "reductions_in",
    "trace",
    "update_exactness",
    "update_operands",
]



from loopty.ir.trace.guards import (  # noqa: F401
    _conjuncts,
    _domain_texts,
    _free_size_names,
    _integer_names,
    _MaskedArr,
    _MaskedArray,
    _native_write,
    _past_64_bits,
    _refuse_integer_truth,
    _unstated,
    constraints_of,
    mask_writes,
    read_elements_as,
)
from loopty.ir.trace.messages import (  # noqa: F401
    _NUMPY_NAMES,
    _TRACERS,
    _UNBOUND,
    NonPolyhedralError,
    TraceError,
    _abandoned_message,
    _body_location,
    _Carried,
    _carried_message,
    _domain_text,
    _escaped_message,
    _items_text,
    _location,
    _loop_domain,
    _loop_variable,
    _math_fix,
    _numbers_message,
    _probe_message,
    _shown,
    _through_float,
    _Unbound,
    _written,
    current_tracer,
)
from loopty.ir.trace.proxies import (  # noqa: F401
    SymArr,
    SymDom,
    _DomIterator,
    _exact_guard,
    _exact_key,
    _GatherView,
    _key_of,
    _key_text,
    _loop_targets,
    _negated,
    _PieceIterator,
    _reads_assignee,
    _refuse_arithmetic,
    _refuse_bitwise,
    _RowView,
    _subscript,
)
from loopty.ir.trace.reductions import (  # noqa: F401
    EXACTNESS_ORDER,
    _binder_bound,
    _binder_constraints,
    _conversion_dtype,
    _extreme_checked,
    _extreme_kind,
    _index_tuple,
    _nodes,
    _refuse_clause_lengths,
    accesses_in,
    join_exactness,
    lower_reductions,
    reduction_exactness,
    reductions_in,
    update_exactness,
    update_operands,
)
from loopty.ir.trace.state import (  # noqa: F401
    _Attributes,
    _binding_probes,
    _buffer_change,
    _CallWatch,
    _Change,
    _changed,
    _code_binding_probes,
    _codes,
    _effects_message,
    _global_names,
    _Held,
    _library,
    _library_file,
    _library_roots,
    _loop_variables,
    _machinery_module,
    _mangled,
    _module_of_function,
    _Name,
    _Outside,
    _outside,
    _outside_changes,
    _outside_message,
    _Own,
    _own_of,
    _read_cell,
    _read_global,
    _reads_an_attribute,
    _same_value,
    _Snapshot,
    _snapshot,
    _user_object,
)
from loopty.ir.trace.unrolling import Unrolled
from loopty.ir.trace.unrolling import report as report_unrolled
from loopty.ir.validate import validate

# {{{ the tracer


@dataclass
class _Loop:
    """One open loop level: its iname, the variable, and its exclusive bound."""

    iname: str
    var: Var
    bound: Any
    owner: Any = None
    target: str | None = None
    where: str = ""
    state: _Snapshot | None = None
    #: What else bounds the loop, beside ``0 <= iname < bound``: the
    #: constraints of a polyhedral domain's fiber (see
    #: :meth:`SymDom.constraints_for`), as terms and as the isl text they
    #: render to.
    constraints: tuple[Any, ...] = ()
    texts: tuple[str, ...] = ()
    #: Which loop of the source this is, the same in every run of the body
    #: (:meth:`Tracer.site`), and the loop it is inside, by its key.
    key: Any = None
    parent: Any = None
    #: Every name the ``for`` binds, ``box, a, b`` for each of the three
    #: loops ``for box, a, b in R.dom`` opens: none of them is state the loop
    #: carries, since the ``for`` binds them all before each iteration.
    together: tuple[str, ...] = ()




class Tracer:
    """The state of one trace: open loops, the path taken, recorded statements."""

    def __init__(self, name: str, params: Mapping[str, Any]) -> None:
        self.name = name
        self.params = dict(params)
        #: The array parameters with their resolved types, filled in by
        #: :func:`trace` as the proxies are built. A reduction needs them to
        #: read off the exactness class of what it accumulates.
        self.array_types: dict[str, ArrType] = {}
        self.temporaries: dict[str, ArrType] = {}
        self._uninitialized_temps: set[str] = set()
        self.scoped_temporaries: dict[str, ScopedTemp] = {}
        self._closed_scoped: dict[str, _Loop] = {}
        self.inherits: dict[str, str] = {}
        self.called_with_distinct: set[str] = set()
        #: The isl parameters this trace reflects its non-affine bounds into,
        #: allocated once for the whole term so that ``cnt[r]`` is one parameter
        #: in every domain and cannot collide with a size the kernel declares.
        self.reflections = Reflections(params)
        self.loops: list[_Loop] = []
        self.stmts: list[Stmt] = []
        self._inames: set[str] = set()
        #: The loop levels that have closed, by iname, so that a statement
        #: mentioning one of their variables can be told which loop it is.
        self._closed: dict[str, _Loop] = {}
        #: Position of each open block in its parent, outermost first.
        self._path: list[int] = []
        #: How many children each open block has produced so far.
        self._counters: list[int] = [0]
        #: The calls with an effect outside the arrays that the body made, as
        #: ``(call, file:line)``, recorded by :class:`_CallWatch` and refused
        #: once the body has run.
        self.effects: list[tuple[str, str]] = []
        #: The thread running the body; calls on any other are not its effects.
        self.thread = threading.get_ident()
        #: The kernel whose body runs. :func:`trace` sets it.
        self.kernel: Any = None
        #: The names a guard may hand isl as integers: the sizes, the scalar
        #: parameters of an integral sort (filled in by :func:`trace` from the
        #: signature), and every loop variable, added as it is made. isl holds
        #: every name of a constraint as an integer, so a comparison naming
        #: anything else is not stated as one; see :func:`constraints_of`.
        self.integers: set[str] = set()
        #: The parameters the body read a ragged row's length as, by
        #: ``val.dom[r].size`` (:meth:`row_length`).
        self.lengths: set[str] = set()
        #: The kernel's own code, which is watched and followed wherever it is
        #: installed; see :class:`_Own`. :func:`trace` sets it.
        self.own: _Own | None = None
        #: The constant tables the body reads, by the name it reads each by,
        #: and the proxy each read goes through; see :meth:`table`.
        self.tables: dict[str, Any] = {}
        self._table_proxies: dict[str, SymArr] = {}
        #: The kernels the body calls, each inlined where it is called
        #: (:mod:`loopty.ir.calls`), as :class:`loopty.ir.term.Call` records.
        self.calls: list[Any] = []
        #: What the body requires of its sizes (:mod:`loopty.ir.size_conditions`).
        self.size_conditions: list[Any] = []
        #: The calls being inlined now, outermost first: their labels, and the
        #: kernel with the code of each function it was passed, so that a
        #: kernel that calls itself is refused (:mod:`loopty.ir.calls`).
        self.inlining: list[tuple[str, Any]] = []
        #: How many calls of each kernel the body has made, for their labels.
        self._call_counts: dict[str, int] = {}
        #: Every name a sum's binder has been given in this trace, and the
        #: binders of the generators being driven now, innermost last, each
        #: with the iterator that bound it and lanky's trace of its generator
        #: (see :meth:`bind`).
        self.binders: set[str] = set()
        self.open_binders: list[tuple[Any, Var, Any, Any]] = []
        #: The sums over a ``Fin`` of a number the body added up term by
        #: term, by the identity of the value each made; see
        #: :meth:`unrolled_sum`.
        self.unrolled: dict[int, tuple[Any, tuple[str, int]]] = {}
        #: Scalar expressions explicitly bound via :func:`loopty.let`, keyed by
        #: identity (holding a reference so object ids are not reused during
        #: tracing). Lowering hoists them once into ``PRIVATE`` temporaries.
        self.lets: dict[int, Any] = {}
        #: Every loop of the source as it was entered, a ``for`` or a sum's
        #: binder, with its line and the calls it is inside
        #: (:class:`loopty.ir.term.Binder`), which the term keeps for the
        #: handles a schedule names its loops by (:mod:`loopty.ir.handles`).
        self.binder_records: list[Binder] = []
        #: The loops over a fixed count this run walked point by point, and
        #: those of the run where they added most (:mod:`loopty.ir.trace.unrolling`).
        self.unrolled_loops: list[Unrolled] = []
        self.most_unrolled: list[Unrolled] = []
        # {{{ the runs and their paths
        #: The frame that calls the body, where a place in the source is
        #: counted from (:meth:`site`); :func:`trace` sets it.
        self.root: Any = None
        #: The runs so far, and the answers this run gives the conditions it
        #: asks first, the rest being ``True`` (:meth:`decide`).
        self.runs = 0
        self._forced: list[bool] = []
        #: This run's answers, in the order they were given, each a
        #: condition's index (:meth:`condition_index`) and its truth value.
        self.answers: list[tuple[int, bool]] = []
        #: The answers the statements recorded now are under, each with the
        #: loops open when it was given: one given inside a loop that has
        #: closed is no condition of what follows the loop (:meth:`path`).
        self._literals: list[tuple[int, bool, tuple[int, ...], str]] = []
        #: How many truth values this run was asked for; see MAX_ASKS. And
        #: where, by the frame's code, its instruction and the open loops.
        self._asks = 0
        self._asked_at: set[Any] = set()
        #: The values this run asked the truth of, by identity, each with its
        #: condition's index: a value asked again is the same condition.
        self._asked_values: dict[int, tuple[Any, int]] = {}
        #: Every condition asked in any run, by index, as the trace computed
        #: it, with the line that asked it first.
        self.conditions: list[tuple[Any, str]] = []
        #: The conditions asked inside a sum's term, by index, each with the
        #: binders open where it was asked first, outermost first, and the
        #: line of the innermost sum's ``for`` clause: a branch there chooses
        #: between two terms of that sum, and the runs are joined into one
        #: sum whose term is a select (:meth:`joined`).
        self.in_sums: dict[int, tuple[tuple[str, ...], str]] = {}
        #: The line of the ``for`` clause each sum's binder was bound at.
        self._binder_lines: dict[str, str] = {}
        #: The write each condition is asked after, by index: the place of the
        #: last statement before the ask that writes an array the condition
        #: reads, or ``None``. ``if x[i] > 0:`` asked again after ``x[i] =
        #: -x[i]`` is another condition (:meth:`condition_index`).
        self._epochs: list[Any] = []
        #: The guard the term is being built under: ``None`` while a run
        #: records, since its statements are joined across runs first, and
        #: the joined path condition while each is built (:meth:`joined`).
        self.building: Any = None
        #: Whether the term is being built (:meth:`joined`), where a statement
        #: has its path, rather than recorded by a run, where it has none yet:
        #: a ``reduce_max`` asks isl for an empty domain only then.
        self.finishing = False
        #: The names given to places in the source, by the place, so that
        #: every run names a loop, a sum's binder and a call alike.
        self._named: dict[Any, str] = {}
        #: How many times this run has reached each place, by the loop it is
        #: in and the frames from the body down (:meth:`site`).
        self._reached: dict[Any, int] = {}
        #: Each loop of the source by its key: the loop it is inside.
        self._loop_parents: dict[Any, Any] = {}
        #: What this run recorded, and what every finished run did.
        self._run: _Run = _Run()
        self._done: list[_Run] = []
        # }}}

    # {{{ calls of other kernels

    def call_label(self, kernel: str) -> str:
        """The label of the next call of ``kernel``: ``dot``, then ``dot@2``."""
        place = self.site("call")
        label = self._named.get(place)
        if label is not None:
            return label
        count = self._call_counts.get(kernel, 0) + 1
        self._call_counts[kernel] = count
        label = kernel if count == 1 else f"{kernel}@{count}"
        self._named[place] = label
        return label

    def bind(
        self, iterator: Any, binder_trace: Any, domain: Any, where: str = ""
    ) -> Var:
        """Bind a sum's binder over ``domain``, the next of ``binder_trace``'s."""
        position = len(binder_trace.binders)
        stem = None
        if position < len(binder_trace.names):
            stem = binder_trace.names[position]
        place = self.site("binder")
        named = self._named.get(place)
        if named is not None and stem is not None:
            # The name an earlier run gave this binder, so that the runs agree.
            binder_trace.names[position] = named
        elif named is not None and position == len(binder_trace.names):
            # A binder the generator names nothing for, which lanky would
            # name from a global counter, _i<k>, another in every run: the
            # place's name is canonical, so the runs' sums are alike where
            # their binders are (_select compares them by name).
            binder_trace.names.append(named)
        elif self.inlining and stem is not None and self._binder_clashes(stem):
            binder_trace.names[position] = self._fresh_binder(stem)
        var = binder_trace.bind(domain)
        self._named.setdefault(place, var.name)
        self.binders.add(var.name)
        self._binder_lines[var.name] = where
        self.binder_records.append(
            Binder(
                var.name,
                stem or var.name,
                where,
                sum=True,
                scope=tuple(label for label, _key in self.inlining),
            )
        )
        self.open_binders.append((iterator, var, domain, binder_trace))
        return var

    def release(self, iterator: Any) -> None:
        """The binder ``iterator`` bound is out of scope: its generator moved on."""
        self.open_binders = [
            entry for entry in self.open_binders if entry[0] is not iterator
        ]

    def _binder_clashes(self, name: str) -> bool:
        """Whether a binder named ``name`` would be taken for another name."""
        return (
            name in self._inames
            or name in self.binders
            or name in self.integers
            or name in self.params
            or name in self.tables
            or name in self.array_types
            or self.reflections.taken(name)
            or is_isl_keyword(name)
        )

    def _fresh_binder(self, stem: str) -> str:
        """A binder name like ``stem`` that nothing in the trace has."""
        suffix = 0
        name = f"{stem}_{suffix}"
        while self._binder_clashes(name):
            suffix += 1
            name = f"{stem}_{suffix}"
        return name

    # }}}

    def _validate_local_axes(
        self, axes: tuple[Any, ...], *, caller: str
    ) -> tuple[Any, ...]:
        """Validate dense local-array extents under one unified affine rule."""
        if not axes:
            raise TraceError(f"{caller} needs at least one dimension")
        known_sizes: set[str] = set()
        for typ in self.array_types.values():
            for dim in typ.shape_terms:
                known_sizes |= _free_size_names((dim,))
        known_sizes |= {
            pname
            for pname, ptyp in self.params.items()
            if not isinstance(ptyp, ArrType) and pname in self.integers
        }
        non_size_params = {
            pname
            for pname, ptyp in self.params.items()
            if isinstance(ptyp, ArrType) or pname not in self.integers
        }
        dimensions = [
            axis
            for typ in self.array_types.values()
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True)
            if not ragged
        ]
        normalized_axes: list[Any] = []
        for axis in axes:
            if isinstance(axis, np.integer) and not isinstance(axis, bool | np.bool_):
                axis = int(axis)
            if type(axis) is int:
                if axis < 0:
                    raise TraceError(
                        f"{caller} dimension must be non-negative, got {axis}"
                    )
                normalized_axes.append(axis)
                continue
            if accesses_in(axis) or _variable_names(axis) & self.lengths:
                raise TraceError(
                    f"{caller} dimension {_shown(axis)} is ragged or data-dependent; "
                    "extents must be non-negative integers or affine expressions "
                    "of dense argument extents or size symbols"
                )
            try:
                text = expr_text(axis, None, None)
            except (NonAffine, TypeError):
                raise TraceError(
                    f"{caller} dimension {_shown(axis)} must be a non-negative "
                    "integer or affine expression of dense argument extents or "
                    "size symbols"
                ) from None
            names = free_names(text)
            loop_names = names & (self._inames | self.binders)
            if loop_names:
                raise TraceError(
                    f"{caller} dimension {_shown(axis)} depends on loop variable "
                    f"{', '.join(sorted(loop_names))}; local array extents must be "
                    "loop-invariant"
                )
            bad_params = names & non_size_params
            if bad_params:
                raise TraceError(
                    f"{caller} dimension {_shown(axis)} depends on non-integer "
                    f"parameter {', '.join(sorted(bad_params))}"
                )
            explicit_dims = _explicit_dim_names(axis) - non_size_params
            allowed = known_sizes | explicit_dims
            if not (
                any(structurally_equal(axis, known) for known in dimensions)
                or names <= allowed
            ):
                raise TraceError(
                    f"{caller} dimension {_shown(axis)} must be a non-negative "
                    "integer or affine expression of dense argument extents or "
                    "size symbols"
                )
            new_dims = names & explicit_dims
            if new_dims:
                self.reflections.reserve(new_dims)
                self.integers |= new_dims
            normalized_axes.append(_plain_size_expr(axis))
        return tuple(normalized_axes)

    def _record_local_init(
        self,
        name: str,
        axes: tuple[Any, ...],
        storage: np.dtype,
        init: Any,
        frame: Any,
        *,
        caller: str,
    ) -> None:
        """Record the initialization loop for a newly declared local array."""
        if init is None:
            self._uninitialized_temps.add(name)
            return
        if (
            isinstance(init, int | float | complex | np.number)
            and not isinstance(init, bool | np.bool_)
            and init == 0
        ):
            init_val: Any = 0
            hint_tag = "zero"
        elif isinstance(init, bool | np.bool_):
            if storage.type is not np.bool_:
                raise TraceError(
                    f"{caller} bool init {init!r} requires a Bool/bool_ array, "
                    f"got {storage}"
                )
            init_val = bool(init)
            hint_tag = "init"
        elif isinstance(init, int | float | complex | np.number):
            init_val = storage.type(init)
            hint_tag = "init"
        else:
            raise TraceError(
                f"{caller} init must be None or a scalar constant, got {init!r}"
            )
        indices = tuple(
            self.enter_loop(bound, f"{name}_{hint_tag}_{i}")
            for i, bound in enumerate(axes)
        )
        self.record(Access(name, indices), init_val, "assign", _location(frame))
        for _ in indices:
            self.leave_loop()

    def temporary(
        self,
        axes: tuple[Any, ...],
        dtype: Any,
        frame: Any,
        like: SymArr | None = None,
        *,
        init: Any = 0,
        caller: str = "Arr.zeros()",
    ) -> SymArr:
        """Allocate a dense array per invocation, recording ordinary init writes."""
        from loopty.ir.compose import _stored_name
        from loopty.ir.contract import native_storage

        if self.loops or self.open_binders or self.answers or self.inlining:
            raise TraceError(
                "declare kernel-local arrays at the top of the kernel, "
                "outside loops, branches and inlined calls"
            )
        resolved_axes = self._validate_local_axes(axes, caller=caller)
        if like is not None and dtype is None:
            dtype = native_storage(like.type.dtype)
            if dtype is None:
                raise TraceError(f"give {caller} an explicit dtype")
            inherited = self.inherits.get(
                like.name, like.name if like.name in self.params else None
            )
        else:
            inherited = None
        storage = np.dtype(dtype)
        if storage.type not in (
            np.float32,
            np.float64,
            np.complex64,
            np.complex128,
            np.int32,
            np.int64,
            np.uint32,
            np.uint64,
            np.int8,
            np.uint8,
            np.bool_,
        ) or not storage.isnative:
            raise TraceError(f"unsupported kernel-local storage {storage}")
        place = self.site("temporary")
        name = self._named.get(place)
        if name is None:
            stem = _stored_name(frame) or "tmp"
            name = self._fresh_binder(stem) if self._binder_clashes(stem) else stem
            self._named[place] = name
            self.reflections.reserve((name,))
            self.temporaries[name] = self.array_types[name] = ArrType(
                resolved_axes, storage.type, (False,) * len(resolved_axes)
            )
            if inherited is not None:
                self.inherits[name] = inherited
        self._record_local_init(
            name, resolved_axes, storage, init, frame, caller=caller
        )
        return SymArr(name, self.temporaries[name], self)

    def scoped_temporary(
        self,
        axes: tuple[Any, ...],
        dtype: Any,
        frame: Any,
        *,
        like: SymArr | None = None,
        memory: str = "auto",
        init: Any = 0,
        caller: str = "scratch()",
        name_hint: str | None = None,
    ) -> SymArr:
        """Allocate a loop-scoped (or top-level) dense scratch array."""
        from loopty.ir.compose import _stored_name
        from loopty.ir.contract import native_storage

        if self.open_binders:
            raise TraceError(
                f"{caller} cannot be declared inside a reduction expression "
                "(reduce_sum / reduce_max / reduce_min)"
            )
        if memory not in ("auto", "private", "local"):
            raise TraceError(
                f"scratch memory must be 'auto', 'private' or 'local', got {memory!r}"
            )
        resolved_axes = self._validate_local_axes(axes, caller=caller)
        if like is not None and dtype is None:
            dtype = native_storage(like.type.dtype)
            if dtype is None:
                raise TraceError(f"give {caller} an explicit dtype")
            inherited = self.inherits.get(
                like.name, like.name if like.name in self.params else None
            )
        else:
            inherited = None
        storage = np.dtype(dtype)
        if storage.type not in (
            np.float32,
            np.float64,
            np.complex64,
            np.complex128,
            np.int32,
            np.int64,
            np.uint32,
            np.uint64,
            np.int8,
            np.uint8,
            np.bool_,
        ) or not storage.isnative:
            raise TraceError(f"unsupported scratch storage dtype {storage}")
        scope = tuple(self.inames)
        place = self.site("scratch")
        name = self._named.get(place)
        if name is None:
            stem = name_hint or _stored_name(frame) or "scratch"
            name = self._fresh_binder(stem) if self._binder_clashes(stem) else stem
            self._named[place] = name
            self.reflections.reserve((name,))
            arrtype = ArrType(
                resolved_axes, storage.type, (False,) * len(resolved_axes)
            )
            self.temporaries[name] = self.array_types[name] = arrtype
            self.scoped_temporaries[name] = ScopedTemp(name, arrtype, scope, memory)
            if inherited is not None:
                self.inherits[name] = inherited
        # Re-entering a branch run makes this scratch live again for this scope.
        self._closed_scoped.pop(name, None)
        self._record_local_init(
            name, resolved_axes, storage, init, frame, caller=caller
        )
        return SymArr(name, self.temporaries[name], self)

    def _check_scoped_live(self, name: str, where: str) -> None:
        """Refuse any access to a ``scratch(...)`` array after its scope loop exited."""
        loop = self._closed_scoped.get(name)
        if loop is None:
            return
        variable = _loop_variable(loop)
        at = f" at {where}" if where else ""
        declared = f" at {loop.where}" if loop.where else ""
        raise TraceError(
            f"scratch array {name!r} escaped its enclosing loop {variable!r}"
            f"{declared} and cannot be accessed{at} after that loop exits"
        )

    # {{{ constant tables

    def table(self, values: Any, frame: Any, *, stem: str | None = None) -> SymArr:
        """The proxy a constant table is read through, recorded on first use."""
        for name, known in self.tables.items():
            if known is values:
                return self._table_proxies[name]
        from loopty.ir.table import table_type

        stem = stem or _table_name(values, frame) or "table"
        taken = set(self.params) | self.integers | set(self.tables)

        def clashes(name: str) -> bool:
            # A reflected parameter already allocated (nl_n_m for a bound n *
            # m) is a name of the term too, and is not in the sets above.
            return name in taken or self.reflections.taken(name)

        name = stem if not clashes(stem) else f"{stem}_table"
        count = 0
        while clashes(name):
            count += 1
            name = f"{stem}_table_{count}"
        arrtype = table_type(values)
        self.tables[name] = values
        self.array_types[name] = arrtype
        self.reflections.reserve([name])
        proxy = SymArr(name, arrtype, self)
        self._table_proxies[name] = proxy
        return proxy

    # }}}

    # {{{ loops

    def fresh_iname(self, hint: str | None) -> str:
        """A loop variable name, from the ``for`` target when one can be read."""
        stem = hint if hint and hint.isascii() else f"i{len(self._inames)}"
        name = stem
        suffix = 0
        while (
            name in self._inames
            or self.reflections.taken(name)
            or is_isl_keyword(name)
        ):
            name = f"{stem}_{suffix}"
            suffix += 1
        self._inames.add(name)
        self.integers.add(name)
        # An iname and a reflected parameter share one isl space, so neither may
        # take a name the other has.
        self.reflections.reserve((name,))
        return name

    def enter_loop(
        self,
        bound: Any,
        hint: str | None,
        owner: Any = None,
        frame: Any = None,
        constraints: Callable[[Var], Sequence[Any]] | None = None,
        together: tuple[str, ...] = (),
    ) -> Var:
        """Open a loop level over ``0 <= i < bound`` and return its variable."""
        place = self.site("loop")
        parent = self.loops[-1].key if self.loops else None
        name = self._named.get(place)
        if name is None:
            name = self.fresh_iname(hint)
            self._named[place] = name
        var = Var(name)
        loop = _Loop(
            name, var, bound, owner, target=hint, key=place, parent=parent,
            together=together,
        )
        self._loop_parents[place] = parent
        self._run.children.setdefault(parent, []).append(("loop", place))
        self.binder_records.append(
            Binder(
                name,
                hint or name,
                _location(frame) if frame is not None else "",
                scope=tuple(label for label, _key in self.inlining),
            )
        )
        if constraints is not None:
            loop.constraints = tuple(constraints(var))
            dom = getattr(owner, "dom", None)
            spelled = _domain_text(dom) if isinstance(dom, SymDom) else "the domain"
            loop.texts = _domain_texts(loop.constraints, self, (), spelled)
        if frame is not None:
            loop.where = _location(frame)
            probes = _binding_probes(frame)
            if probes:
                raise TraceError(_probe_message(loop, probes))
            loop.state = _snapshot(frame, self._owned())
        self.loops.append(loop)
        self._path.append(self._position())
        self._counters.append(0)
        return var

    def _owned(self) -> set[int]:
        """The containers the tracer keeps for itself, by identity."""
        run = vars(self._run).values()
        return {id(value) for value in (*vars(self).values(), *run, _TRACERS.items)}

    def leave_loop(self, owner: Any = None, frame: Any = None) -> None:
        """Close the innermost loop level, refusing to close somebody else's."""
        if owner is not None and self.loops and self.loops[-1].owner is not owner:
            raise TraceError(_abandoned_message([self.loops[-1].iname]))
        loop = self.loops.pop()
        self._closed[loop.iname] = loop
        for scoped in self.scoped_temporaries.values():
            if loop.iname in scoped.scope and scoped.name not in self._closed_scoped:
                self._closed_scoped[scoped.name] = loop
        self._path.pop()
        self._counters.pop()
        if loop.state is None or frame is None:
            return
        carried = self._carried(loop, frame.f_locals, frame=frame)
        if carried:
            raise TraceError(_carried_message(loop, carried))

    def _carried(
        self, loop: _Loop, after: Mapping[str, Any], frame: Any = None
    ) -> list[_Carried]:
        """The state ``loop`` carries into its next iteration, with both values."""
        state = loop.state
        if state is None:
            return []
        closed = self._inames.difference(self.inames)
        out: list[_Carried] = []
        # A global is a name like a local, down to the loop's own target:
        # ``global i`` before ``for i in x.dom`` stores the target there. The
        # ``for`` stores it in one scope only, so a global that a helper
        # defined in the body rebinds under the name of a local target is
        # still state.
        stored = "name" if loop.target in state.local else "global"
        scopes = (
            (state.names, after, "name"),
            (state.globals, state.namespace, "global"),
        )
        for values, now, kind in scopes:
            for name, before in values.items():
                if name == loop.target and kind == stored:
                    continue
                if name in loop.together and kind == stored:
                    # Another name of the same for, bound before each pass.
                    continue
                value = now[name] if name in now else _UNBOUND
                if loop.target is None and value is loop.var:
                    # The target could not be read off the bytecode; the name
                    # still holding the loop's own variable is that target.
                    continue
                if _same_value(before, value):
                    continue
                if _loop_variables(before, closed):
                    continue
                if (
                    kind == "name"
                    and value is not _UNBOUND
                    and frame is not None
                    and overwritten_before_read(
                        frame.f_code,
                        normalize_offset(frame.f_code, frame.f_lasti),
                        name,
                    )
                ):
                    continue
                holder = repr(name) if kind == "name" else f"the global {name!r}"
                out.append(_Carried(holder, name, name, before, value, kind))
        # A container whose name was rebound is reported as that rebinding.
        reported = {entry.name for entry in out}
        for held in state.held:
            change = None if held.root in reported else _changed(held, closed)
            if change is None:
                continue
            cell, before, value = change
            scope = "global " if held.scope == "global" else ""
            kind = type(held.container).__name__
            out.append(
                _Carried(
                    f"the {scope}{kind} {held.label!r}",
                    held.root,
                    cell,
                    before,
                    value,
                    "container",
                )
            )
        return out

    def _position(self) -> int:
        """The position of the next child of the innermost open block."""
        position = self._counters[-1]
        self._counters[-1] = position + 1
        return position

    @property
    def inames(self) -> tuple[str, ...]:
        """The enclosing inames, outermost first."""
        return tuple(loop.iname for loop in self.loops)

    @property
    def bounds(self) -> tuple[Any, ...]:
        """The exclusive bounds of the enclosing loops, outermost first."""
        return tuple(loop.bound for loop in self.loops)

    def loop_constraints(self) -> tuple[str, ...]:
        """The isl text of what else bounds the enclosing loops."""
        return (
            *(condition.constraint() for condition in self.size_conditions),
            *(text for loop in self.loops for text in loop.texts),
        )

    # }}}

    # {{{ branches: the path one run takes

    def begin_run(self, forced: Sequence[bool]) -> None:
        """Start a run of the body that answers its first conditions ``forced``."""
        self.runs += 1
        self._forced = list(forced)
        self.answers = []
        self._literals = []
        self._asks = 0
        self._asked_at = set()
        self._asked_values = {}
        self._reads: dict[int, _HeldRead] = {}
        self._closed_scoped = {}
        self.loops = []
        self.open_binders = []
        self.inlining = []
        self._path = []
        self._counters = [0]
        self.stmts = []
        self.calls = []
        self.size_conditions = []
        self.binder_records = []
        self.unrolled_loops = []
        self._reached = {}
        self._run = _Run()

    def row_length(self, bound: Any) -> Any:
        """``val.dom[r].size`` of a ragged row: the parameter its loop runs to."""
        if not (
            isinstance(bound, SUBSCRIPT_TYPES)
            and isinstance(bound.aggregate, VAR_TYPES)
        ):
            return bound
        families = {
            axis.name
            for typ in self.array_types.values()
            if typ.domain is None
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True)
            if ragged and isinstance(axis, VAR_TYPES)
        }
        if bound.aggregate.name not in families:
            return bound
        name = self.reflections.symbol(bound)
        self.lengths.add(name)
        row = bound.index[0] if isinstance(bound.index, tuple) else bound.index
        if isinstance(row, VAR_TYPES) and row.name in self.inames:
            self.integers.add(name)
        return Var(name)

    def refuse_length_index(
        self, array: str, indices: Sequence[Any], where: str
    ) -> None:
        """Refuse a cell of ``array`` chosen by a ragged row's length."""
        if not self.lengths:
            return
        named = sorted(_variable_names(tuple(indices)) & self.lengths)
        if not named:
            return
        spelled = " and ".join(_shown(self.reflections.get(name)) for name in named)
        raise TraceError(
            f"{array}[{_key_text(_key_of(indices))}] at {where} picks its cell by "
            f"the length of a ragged row ({spelled}), which loopty reads as a "
            "value and as a bound, and not yet as an index. Loop over the row "
            "and test the position instead: 'for j in val.dom[r]:' and "
            "'if j + 1 == val.dom[r].size:'"
        )

    def refuse_length_row(
        self, spelled: Callable[[], str], index: Any, where: str
    ) -> None:
        """Refuse a row picked by a ragged row's length, at any depth of its index."""
        if not self.lengths:
            return
        named = sorted(_variable_names(index) & self.lengths)
        if not named:
            return
        lengths = " and ".join(_shown(self.reflections.get(name)) for name in named)
        raise TraceError(
            f"{spelled()} at {where} picks its row by the length of a ragged row "
            f"({lengths}), which loopty reads as a value and as a bound, and not "
            "yet as the index of a row. Write the lengths to an array in a "
            "kernel of its own, before this one, and pick the row by that "
            "array: 'size[r] = a.dom[r].size' there, 'b.dom[size[r]]' here"
        )

    def read_cell(self, cell: Subscript, where: str) -> Subscript:
        """Keep the identity of this evaluation, distinct from a fresh reread."""
        self._reads[id(cell)] = _HeldRead(cell, where, len(self.stmts), self.inames)
        return cell

    def _note_held_reads(self, value: Any, where: str) -> None:
        """Keep delayed uses for the write check after impossible paths are gone."""
        for node in _nodes(value):
            read = self._reads.get(id(node))
            if read is None:
                continue
            if read.position == len(self.stmts) and read.inames == self.inames:
                continue
            self._run.held_uses.append(
                _ReadUse(read, where, len(self.stmts), self.inames, self.domain())
            )

    def end_run(self, finished: bool) -> None:
        """Keep what the run recorded, unless it stopped at a path isl shows empty."""
        if finished:
            self.most_unrolled = max(
                self.most_unrolled,
                self.unrolled_loops,
                key=lambda loops: sum(loop.copies for loop in loops),
            )
            self._run.binders = list(self.binder_records)
            self._run.answers = dict(self.answers)
            self._done.append(self._run)

    def site(self, kind: str) -> Any:
        """Which place in the source the body is at, the same in every run."""
        frames: list[tuple[Any, int]] = []
        frame = sys._getframe(1)
        while frame is not None and frame is not self.root:
            frames.append(
                (frame.f_code, normalize_offset(frame.f_code, frame.f_lasti))
            )
            frame = frame.f_back
        parent = self.loops[-1].key if self.loops else None
        place = (kind, parent, tuple(frames))
        count = self._reached.get(place, 0)
        self._reached[place] = count + 1
        return (*place, count)

    def condition_index(self, condition: Any, where: str, epoch: Any = None) -> int:
        """The index of ``condition`` among every condition any run asked."""
        for index, (known, _where) in enumerate(self.conditions):
            if self._epochs[index] == epoch and _same(known, condition):
                return index
        self.conditions.append((condition, where))
        self._epochs.append(epoch)
        return len(self.conditions) - 1

    def _epoch(self, condition: Any) -> Any:
        """Where this run last wrote an array ``condition`` reads, or ``None``."""
        reads = _arrays_read(condition)
        if not reads:
            return None
        for record in reversed(self._run.records):
            if record.stmt.assignee.array in reads:
                return record.key
        return None

    def decide(self, condition: Any, frame: Any) -> bool:
        """Answer the truth value a branch of the body asks ``condition`` for."""
        where = _location(frame)
        if any(isinstance(node, Sum | Reduction) for node in _nodes(condition)):
            raise TraceError(
                f"the condition {_shown(condition)!r} at {where} contains a reduction. "
                "A reduction in a branch predicate has no separate compiled "
                "instruction to compute its sum. Store the sum in an array in "
                "a preceding statement and test that cell in the condition"
            )
        sorts = {**self.params, **self.array_types}
        held = condition
        self._note_held_reads(held, where)
        condition = _exact_guard(condition, self)
        # Python's own if: nothing refuses the integer ~ makes of a Python
        # bool natively, so the trace refuses it wherever it is.
        _refuse_bitwise(condition, sorts, where)
        _refuse_arithmetic(condition, sorts, where)
        escaped = _loop_variables(
            condition, self._inames, bound=self.inames, reflections=self.reflections
        )
        if escaped:
            loops = [self._closed[name] for name in sorted(escaped)]
            raise TraceError(
                _escaped_message(loops, f"the condition {_shown(condition)!r}", where)
            )
        binders = self.open_sum_binders()
        # A sum's generator is a loop of Python's that lanky runs once per
        # sum, at its generic point: asked again in one run, it is another
        # sum's (a helper's called twice), not another pass of a while.
        summing = self._driven_sum() if binders else None
        lasti = normalize_offset(frame.f_code, frame.f_lasti)
        asking = (
            frame.f_code,
            lasti,
            tuple(id(loop) for loop in self.loops),
            summing,
        )
        if asking in self._asked_at and loops_back(frame.f_code, lasti):
            # The second pass of a while on it: the first may be an if
            # ending a while True, which asks once per pass as well.
            raise TraceError(_while_message(condition, where))
        self._asked_at.add(asking)
        self._asks += 1
        if self._asks > MAX_ASKS:
            refusal = TraceError(_unending_message(condition, where))
            # The message already gives the count and the last condition.
            refusal.branch = ""
            raise refusal
        known = self._asked_values.get(id(held))
        if known is not None and known[0] is held:
            # The value Python holds, flag = x[i] > 0.0, asked again: what it
            # was when it was computed, whatever the run wrote since.
            index = known[1]
        else:
            index = self.condition_index(condition, where, self._epoch(condition))
            self._asked_values[id(held)] = (held, index)
        if binders:
            line = self._binder_lines.get(binders[-1]) or where
            self.in_sums.setdefault(index, (binders, line))
        for asked, value in self.answers:
            if asked == index:
                self._literal(index, value, where)
                return value
        position = len(self.answers)
        value = self._forced[position] if position < len(self._forced) else True
        self.answers.append((index, value))
        self._literal(index, value, where)
        return value

    def open_sum_binders(self) -> tuple[str, ...]:
        """The binders of the sums whose terms are being traced now, outermost first."""
        from lanky.terms import current_trace

        names = [var.name for _iterator, var, _domain, _trace in self.open_binders]
        trace = current_trace()
        if trace is not None:
            names.extend(var.name for var, _domain in trace.binders)
        return tuple(dict.fromkeys(names))

    def _driven_sum(self) -> int:
        """Which generator of this run lanky is driving now, by its trace."""
        from lanky.terms import current_trace

        trace = current_trace()
        for number, known in enumerate(self._run.sums):
            if known is trace:
                return number
        self._run.sums.append(trace)
        return len(self._run.sums) - 1

    def _literal(self, index: int, value: bool, where: str) -> None:
        """Put the answer on the path of what follows, unless it is on it already."""
        if any(known == index for known, _value, _term in self.path()):
            return
        term = self._said(index, value)
        if self._empty_with(term):
            raise _EmptyPath
        if self._empty_with(self._said(index, not value)):
            return
        if index not in self.in_sums and _arrays_read(self.conditions[index][0]):
            # Where it went on the path among the statements, for what a
            # write after it does to those under it (_refuse_stale_conditions).
            # A condition in a sum's term reads at the sum's points, which
            # its reduction lists, and is no evaluation of the statement's.
            parent = self.loops[-1].key if self.loops else None
            self._run.children.setdefault(parent, []).append(("cond", index))
            before = self.path()
            place = self.site("evaluation")
            key = (place, index, tuple(answer[:2] for answer in before))
            self._run.evaluations[key] = _Evaluated(
                index, before, tuple(self.loops), where
            )
            self._run.children[parent].append(("evaluation", key))
        self._literals.append(
            (index, value, tuple(id(loop) for loop in self.loops), where, term)
        )

    def _said(self, index: int, value: bool) -> Any:
        """Condition ``index``, or its negation, as a guard says it here."""
        from lanky.terms import Comparison

        condition = self.conditions[index][0]
        if value:
            return condition
        if (
            isinstance(condition, COMPARISON_TYPES)
            and condition.operator == "=="
            and _integral(condition, self)
        ):
            for below, above in (("<", ">"), (">", "<")):
                if self._empty_with(Comparison(condition.left, below, condition.right)):
                    return Comparison(condition.left, above, condition.right)
        return _negation(condition, self)

    def path(self) -> tuple[tuple[int, bool, Any], ...]:
        """The answers what the body records now is under, in the order given."""
        open_loops = tuple(id(loop) for loop in self.loops)
        return tuple(
            (index, value, term)
            for index, value, loops, _where, term in self._literals
            if open_loops[: len(loops)] == loops
        )

    def literal(self, index: int, value: bool) -> Any:
        """Condition ``index`` as a guard says it, or its negation."""
        condition = self.conditions[index][0]
        return condition if value else _negation(condition, self)

    def guard_of(self, path: Sequence[tuple[Any, Any, Any]]) -> Any:
        """The conjunction of the answers ``path``, or ``None``."""
        terms = [term for _index, _value, term in path]
        if not terms:
            return None
        if len(terms) == 1:
            return terms[0]
        from lanky.ir import LogicalAnd

        return LogicalAnd(tuple(terms))

    def path_guard(self) -> Any:
        """The path condition of what the body records now, or ``None``."""
        return self.guard_of(self.path())

    def attach_loop_guard(self, term: Any, where: str) -> None:
        """Attach a dynamic guard to the innermost open loop without branching."""
        if not self.loops:
            return
        index = self.condition_index(term, where, self._epoch(term))
        self._literals.append(
            (index, True, tuple(id(loop) for loop in self.loops), where, term)
        )

    def path_text(self, path: Sequence[tuple[Any, Any, Any]] | None = None) -> str:
        """A path condition as the source says it: ``a >= 2 and x[i] > 0``."""
        if path is None:
            path = self.path()
        return " and ".join(_shown(term) for _index, _value, term in path)

    def _empty_with(self, term: Any) -> bool:
        """Whether isl shows that no point of the loops takes the path and ``term``."""
        if not constraints_of(term, self):
            return False
        guard = self.guard_of((*self.path(), (None, None, term)))
        try:
            points = domain_set(
                self.inames,
                self.bounds,
                constraints=(*self.loop_constraints(), *constraints_of(guard, self)),
                reflections=self.reflections,
            )
            return bool(points.is_empty())
        except Exception:  # noqa: BLE001 - a set isl cannot read is no answer
            return False

    def guard(self) -> Any:
        """The guard the statement being built is under, or ``None``."""
        return self.building

    # }}}

    def domain(self) -> Any:
        """The isl set of the enclosing loop nest, narrowed by the guard."""
        return domain_set(
            self.inames,
            self.bounds,
            constraints=(
                *self.loop_constraints(),
                *constraints_of(self.guard(), self),
            ),
            reflections=self.reflections,
        )

    def unnarrowed(self) -> tuple[tuple[str, str], ...]:
        """The conjuncts of the guard that do not narrow :meth:`domain`."""
        return tuple(
            (_shown(part), why) for part, why in _unstated(self.guard(), self)
        )

    def loop_domain(self) -> Any:
        """The isl set of the enclosing loop nest with no guard applied."""
        return domain_set(
            self.inames,
            self.bounds,
            constraints=self.loop_constraints(),
            reflections=self.reflections,
        )

    def path_sets(
        self, path: Sequence[tuple[int, bool, Any]]
    ) -> tuple[tuple[Any, Any], ...]:
        """Each answer of ``path`` with the points its condition is asked at."""
        out: list[tuple[Any, Any]] = []
        for position, (_index, _value, term) in enumerate(path):
            before = self.guard_of(path[:position])
            points = domain_set(
                self.inames,
                self.bounds,
                constraints=(
                    *self.loop_constraints(),
                    *constraints_of(before, self),
                ),
                reflections=self.reflections,
            )
            out.append((term, points))
        return tuple(out)

    def record(
        self,
        assignee: Access,
        expr: Any,
        kind: str,
        where: str,
        source: Any = None,
        exactness: str | None = None,
        text: str = "",
    ) -> Stmt:
        """Append one statement instance family to the run being recorded."""
        self._note_held_reads(
            (assignee.indices, expr if source is None else source), where
        )
        if self._closed_scoped:
            self._check_scoped_live(assignee.array, where)
            for node in (assignee.indices, expr, self.guard()):
                if node is None:
                    continue
                for acc in accesses_in(node):
                    self._check_scoped_live(acc.array, where)
        escaped = self._escaped(assignee, expr, source)
        if escaped:
            cell = (
                _shown(_subscript(assignee.array, assignee.indices))
                if assignee.indices
                else assignee.array
            )
            loops = [self._closed[name] for name in sorted(escaped)]
            raise TraceError(_escaped_message(loops, f"the write to {cell}", where))
        guard = self.guard()
        stmt = Stmt(
            id=f"S{len(self.stmts)}",
            inames=self.inames,
            domain=self.domain(),
            assignee=assignee,
            expr=expr,
            kind=kind,
            guard=guard,
            where=where,
            order=(*self._path, self._position()),
            loop_domain=self.loop_domain() if guard is not None else None,
            unnarrowed=self.unnarrowed(),
            exactness=exactness if kind == "accumulate" else None,
            text=text,
            spelled=self.spelled(),
            unrolled=self.unrolled_in(expr if source is None else source),
        )
        self.stmts.append(stmt)
        parent = self.loops[-1].key if self.loops else None
        self._run.children.setdefault(parent, []).append(
            ("stmt", len(self._run.records))
        )
        self._run.records.append(
            _Record(
                key=self.site("stmt"),
                stmt=stmt,
                source=expr if source is None else source,
                path=self.path(),
                loops=tuple(self.loops),
            )
        )
        return stmt

    def note_call(
        self, call: Any, points: Callable[[Any], tuple[Any, Any, Any]]
    ) -> None:
        """Keep the record of a call the body made, for the runs to be joined."""
        self.calls.append(call)
        self._run.calls.append(_CallRecord(call, self.path(), points))

    def spelled(self) -> tuple[str, ...]:
        """The names the source gives the enclosing loops, outermost first."""
        names = tuple(loop.target or loop.iname for loop in self.loops)
        return names if len(set(names)) == len(names) else self.inames

    def unrolled_sum(self, value: Any, binder: str, count: int) -> None:
        """Note that ``value`` is a sum over a ``Fin`` of ``count``, term by term."""
        self.unrolled[id(value)] = (value, (binder, count))

    def note_let(self, value: Any) -> None:
        """Record ``value`` as explicitly bound by :func:`loopty.let`."""
        self.lets[id(value)] = value

    def unrolled_in(self, value: Any) -> tuple[tuple[str, int], ...]:
        """The ``(binder, count)`` of each unrolled sum ``value`` holds, in order."""
        if not self.unrolled:
            return ()
        found: list[tuple[str, int]] = []
        stack = [value]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            entry = self.unrolled.get(id(node))
            if entry is not None and entry[0] is node:
                found.append(entry[1])
            if isinstance(node, tuple | list):
                stack.extend(reversed(node))
            elif isinstance(node, EXPR_NODE_TYPES):
                stack.extend(reversed(init_args(node)))
        return tuple(dict.fromkeys(found))

    def _escaped(self, assignee: Access, expr: Any, source: Any = None) -> set[str]:
        """Loop variables a statement mentions that no loop around it binds."""
        return _loop_variables(
            (
                assignee,
                expr,
                source,
                self.guard(),
                self.bounds,
                tuple(loop.constraints for loop in self.loops),
            ),
            self._inames,
            bound=self.inames,
            reflections=self.reflections,
        )

    # {{{ joining the runs

    def joined(self) -> tuple[list[Stmt], list[Any]]:
        """The statements and the calls of every run, joined into one term."""
        runs = self._done
        groups: list[_Group] = []
        by_place: dict[Any, list[_Group]] = {}
        for number, run in enumerate(runs):
            for index, record in enumerate(run.records):
                candidates = by_place.setdefault(record.key, [])
                group = next(
                    (
                        known
                        for known in candidates
                        if _same(known.assignee, record.stmt.assignee)
                    ),
                    None,
                )
                if group is None:
                    group = _Group(record.stmt.assignee)
                    candidates.append(group)
                    groups.append(group)
                group.entries.append(
                    _Entry(
                        record.path,
                        record.source,
                        record.stmt.expr,
                        [(number, index)],
                    )
                )
        finals: list[tuple[_Record, _Entry]] = []
        final_of: dict[tuple[int, int], int] = {}
        for group in groups:
            for entry in self._merged(group.entries):
                for key in entry.records:
                    final_of[key] = len(finals)
                number, index = entry.records[0]
                finals.append((runs[number].records[index], entry))
        self._refuse_unjoined_sum_branches(finals)
        self._refuse_closed_choices(finals)
        self._refuse_stale_conditions(final_of, finals)
        self._refuse_held_reads()
        erased = self._erased_evaluations(finals)
        orders, eval_orders = self._orders(final_of, finals, erased)
        self.evaluations = self._evaluation_stmts(erased, eval_orders)
        ranked = sorted(range(len(finals)), key=lambda final: orders[final])
        ids = {final: f"S{rank}" for rank, final in enumerate(ranked)}
        # A temporary's first writer is its generated initialization. Use
        # the same convention as a program so storage transforms recognize it.
        pending = set(self.temporaries) - self._uninitialized_temps
        for final in ranked:
            name = finals[final][0].stmt.assignee.array
            if name in pending:
                ids[final] = f"{name}.zeros"
                pending.remove(name)
        stmts: list[Stmt] = []
        for final in ranked:
            record, entry = finals[final]
            built = self._built(record, entry.path, entry.source)
            unrolled = tuple(
                dict.fromkeys(
                    item
                    for number, index in entry.records
                    for item in runs[number].records[index].stmt.unrolled
                )
            )
            self._refuse_selects_outside_sums(built)
            stmts.append(
                dataclasses.replace(
                    built, id=ids[final], order=orders[final], unrolled=unrolled
                )
            )
        calls = self._joined_calls(final_of, ids, ranked)
        return stmts, calls

    def _refuse_unjoined_sum_branches(
        self, finals: Sequence[tuple[_Record, _Entry]]
    ) -> None:
        """Refuse a statement left under a condition on a sum's binder."""
        for record, entry in finals:
            for index, _value, _term in entry.path:
                if self.binders_mentioned(index):
                    raise TraceError(self._unjoined_message(index, record.stmt))

    def _refuse_selects_outside_sums(self, stmt: Stmt) -> None:
        """Refuse a select whose condition mentions a binder of no sum around it."""
        index_of = {
            id(condition): index
            for index, (condition, _where) in enumerate(self.conditions)
        }

        def visit(node: Any, bound: frozenset[str]) -> None:
            if isinstance(node, Reduction):
                visit(node.body, bound | set(node.inames))
                return
            if isinstance(node, Select) and not isinstance(node, Masked):
                loose = (
                    _variable_names(node.condition) & self.binders
                ) - bound - set(stmt.inames)
                if loose:
                    index = index_of.get(id(node.condition))
                    if index is None:
                        index = next(
                            (
                                known
                                for known, (condition, _where) in enumerate(
                                    self.conditions
                                )
                                if _same(condition, node.condition)
                            ),
                            None,
                        )
                    if index is not None and index in self.in_sums:
                        raise TraceError(self._unjoined_message(index, stmt))
            if isinstance(node, EXPR_NODE_TYPES):
                for arg in init_args(node):
                    visit(arg, bound)
            elif isinstance(node, tuple | list):
                for item in node:
                    visit(item, bound)

        visit(stmt.expr, frozenset())

    def _unjoined_message(self, index: int, stmt: Stmt) -> str:
        """Why a branch in a sum's term that the runs could not join is refused."""
        condition, where = self.conditions[index]
        binders, line = self.in_sums[index]
        return (
            f"{_shown_stmt(stmt)} rests on the condition {_shown(condition)!r} at "
            f"{where}, asked inside the sum over {', '.join(binders)} at "
            f"{line}, and the two "
            "ways it goes differ in more than the value of its term: in which "
            "points the sum adds, or how it is bounded. Put a condition on "
            "which points count in the generator's if clause, written with "
            "'&', '|' and '~' rather than 'and', 'or' and 'not': "
            "reduce_sum(t for k in D if (a) | (b)); and choose a value in the "
            f"term with {_choice_hint()}"
        )

    def _refuse_held_reads(self) -> None:
        """Find a write between the source read and its reevaluation in the term."""
        if not any(run.held_uses for run in self._done):
            return
        writers: dict[str, list[tuple[_Run, int, Stmt]]] = {}
        for run in self._done:
            for index, record in enumerate(run.records):
                writers.setdefault(record.stmt.assignee.array, []).append(
                    (run, index, record.stmt)
                )
        for run in self._done:
            for use in run.held_uses:
                cell = use.read.cell
                for other, index, writer in writers.get(cell.aggregate.name, ()):
                    between = other is run and use.read.position <= index < use.position
                    if _overwrites_held(use, writer, between):
                        raise TraceError(
                            f"{render(cell)} was read at {use.read.where} and its "
                            f"value is used at {use.where}. {_shown_stmt(writer)} "
                            "can overwrite that cell before the term reads it "
                            "again. Copy the value into a separate array before "
                            "the write and use that saved cell"
                        )

    def _erased_evaluations(self, finals: Sequence[Any]) -> dict[Any, _Evaluated]:
        """Conditions whose reads disappeared when the branches were joined."""
        retained: set[tuple] = set()
        for record, entry in finals:
            loops = tuple(loop.iname for loop in record.loops)
            path = tuple(answer[:2] for answer in entry.path)
            for position, (index, _answer) in enumerate(path):
                retained.add((index, loops, path[:position]))
            for index in entry.chosen:
                retained.add((index, loops, path))
        erased: dict[Any, _Evaluated] = {}
        for run in self._done:
            for key, event in run.evaluations.items():
                loops = tuple(loop.iname for loop in event.loops)
                path = tuple(answer[:2] for answer in event.path)
                if (event.index, loops, path) not in retained:
                    erased.setdefault(key, event)
        return erased

    def _evaluation_stmts(
        self, events: Mapping[Any, _Evaluated], orders: Mapping[Any, tuple[int, ...]]
    ) -> tuple[Stmt, ...]:
        """Rebuild each discarded test over the path *before* Python asked it."""
        stmts: list[Stmt] = []
        saved = self.loops, self.building, self.finishing
        self.finishing = True
        try:
            for key in sorted(events, key=orders.__getitem__):
                event = events[key]
                condition = self.conditions[event.index][0]
                self.loops = list(event.loops)
                self.building = self.guard_of(event.path)
                stmts.append(Stmt(
                    id=f"G{len(stmts)}",
                    inames=self.inames,
                    domain=self.domain(),
                    assignee=Access("", ()),
                    expr=lower_reductions(condition, self, where=event.where),
                    kind="evaluate",
                    guard=self.building,
                    where=event.where,
                    order=orders[key],
                    loop_domain=(
                        self.loop_domain() if self.building is not None else None
                    ),
                    path=self.path_sets(event.path),
                    unnarrowed=self.unnarrowed(),
                    text=f"if {_shown(condition)}",
                ))
        finally:
            self.loops, self.building, self.finishing = saved
        return tuple(stmts)

    def _merged(self, entries: Sequence[_Entry], select: bool = True) -> list[_Entry]:
        """``entries`` joined two at a time until no two join."""
        out = list(entries)
        while True:
            found = next(
                (
                    (first, second, both)
                    for alike in (True, False)
                    for first in range(len(out))
                    for second in range(first + 1, len(out))
                    if alike == _alike(out[first], out[second])
                    for both in (self._join_two(out[first], out[second], select),)
                    if both is not None
                ),
                None,
            )
            if found is None:
                return out
            first, second, both = found
            out[first] = both
            del out[second]

    def _join_two(self, one: _Entry, other: _Entry, select: bool) -> _Entry | None:
        """The one statement two records of a place are, or ``None``."""
        mine = {index: value for index, value, _term in one.path}
        theirs = {index: value for index, value, _term in other.path}
        if mine.keys() != theirs.keys():
            return None
        apart = [index for index in mine if mine[index] != theirs[index]]
        records = [*one.records, *other.records]
        chosen = one.chosen | other.chosen
        if not apart:
            if _same(one.lowered, other.lowered):
                return _Entry(one.path, one.source, one.lowered, records, chosen)
            return None
        if len(apart) > 1:
            return None
        (index,) = apart
        path = tuple(answer for answer in one.path if answer[0] != index)
        if _same(one.lowered, other.lowered):
            return _Entry(path, one.source, one.lowered, records, chosen)
        if not select or not self._chooses(index):
            return None
        then, otherwise = (one, other) if mine[index] else (other, one)
        condition = self.conditions[index][0]
        inside = self.binders_mentioned(index)
        within = frozenset(self.in_sums.get(index, ((), ""))[0])
        source = _select(
            condition,
            then.source,
            then.lowered,
            otherwise.source,
            otherwise.lowered,
            inside,
            within,
        )
        lowered = _select(
            condition,
            then.lowered,
            then.lowered,
            otherwise.lowered,
            otherwise.lowered,
            inside,
            within,
        )
        return _Entry(path, source, lowered, records, chosen | {index})

    def binders_mentioned(self, index: int) -> frozenset[str]:
        """The binders of the sums condition ``index`` was asked in that it mentions."""
        binders, _line = self.in_sums.get(index, ((), ""))
        if not binders:
            return frozenset()
        return frozenset(binders) & _variable_names(self.conditions[index][0])

    def _chooses(self, index: int) -> bool:
        """Whether condition ``index`` can choose a value: isl states neither answer."""
        return not constraints_of(self.literal(index, True), self) and not (
            constraints_of(self.literal(index, False), self)
        )

    def _built(
        self, record: _Record, path: Sequence[tuple[int, bool, Any]], source: Any
    ) -> Stmt:
        """``record``'s statement with the value ``source``, under ``path``."""
        saved = self.loops, self.building, self.finishing
        self.loops = list(record.loops)
        self.building = self.guard_of(path)
        self.finishing = True
        try:
            stmt = record.stmt
            captured_lets: list[Any] = []
            seen_lets: set[int] = set()
            expr = lower_reductions(
                source,
                self,
                where=stmt.where,
                captured_lets=captured_lets,
                seen_lets=seen_lets,
            )
            assignee = stmt.assignee
            kind = "accumulate" if _reads_assignee(expr, assignee) else "assign"
            guard = self.building
            exactness = (
                update_exactness(expr, assignee, guard, self)
                if kind == "accumulate"
                else None
            )
            return dataclasses.replace(
                stmt,
                expr=expr,
                kind=kind,
                guard=guard,
                domain=self.domain(),
                loop_domain=self.loop_domain() if guard is not None else None,
                unnarrowed=self.unnarrowed(),
                exactness=exactness,
                path=self.path_sets(path),
                lets=tuple(captured_lets),
            )
        finally:
            self.loops, self.building, self.finishing = saved

    def _refuse_closed_choices(self, finals: Sequence[tuple[_Record, _Entry]]) -> None:
        """Refuse a statement that a branch inside a closed loop decides."""
        runs = self._done
        for record, entry in finals:
            path = {index: value for index, value, _term in entry.path}
            recorded = {number for number, _index in entry.records}
            for number, run in enumerate(runs):
                if number in recorded:
                    continue
                answers = run.answers
                if any(answers.get(index) != value for index, value in path.items()):
                    continue
                other = runs[entry.records[0][0]].answers
                apart = [
                    index
                    for index in sorted({*other, *answers})
                    if other.get(index) != answers.get(index)
                ]
                if not apart:
                    continue
                condition, where = self.conditions[apart[0]]
                raise TraceError(
                    _closed_choice_message(record.stmt, condition, where)
                )

    def _refuse_stale_conditions(
        self,
        final_of: Mapping[tuple[int, int], int],
        finals: Sequence[tuple[_Record, _Entry]],
    ) -> None:
        """Refuse a condition on an array that a write under it changes."""
        reads = {
            index: _arrays_read(condition)
            for index, (condition, _where) in enumerate(self.conditions)
        }
        if not any(reads.values()):
            return
        sequences: dict[Any, list[list[Any]]] = {}
        for number, run in enumerate(self._done):
            for parent, children in run.children.items():
                seen: list[Any] = []
                for kind, ident in children:
                    child = (
                        ("stmt", final_of[(number, ident)])
                        if kind == "stmt"
                        else (kind, ident)
                    )
                    if child not in seen:
                        seen.append(child)
                sequences.setdefault(parent, []).append(seen)
        position: dict[tuple[Any, Any], int] = {}
        for parent, runs in sequences.items():
            for place, child in enumerate(_interleaved(runs)):
                position[(parent, child)] = place

        def chain(parent: Any, child: Any) -> tuple[int, ...]:
            out = [position[(parent, child)]]
            while parent is not None:
                above = self._loop_parents[parent]
                out.append(position[(above, ("loop", parent))])
                parent = above
            return tuple(reversed(out))

        asks: dict[int, list[tuple[int, ...]]] = {}
        for parent, child in position:
            if child[0] == "cond":
                asks.setdefault(child[1], []).append(chain(parent, child))
        placed = []
        for final, (record, entry) in enumerate(finals):
            parent = record.loops[-1].key if record.loops else None
            placed.append((chain(parent, ("stmt", final)), record, entry))
        for at, record, entry in placed:
            used = {index for index, _value, _term in entry.path} | entry.chosen
            for index in sorted(used):
                if not reads[index]:
                    continue
                before = [
                    ask
                    for ask in asks.get(index, ())
                    if ask[:-1] == at[: len(ask) - 1] and ask < at
                ]
                if not before:
                    continue
                ask = max(before)
                depth = len(ask) - 1
                for written, writer, _entry in placed:
                    if writer.stmt.assignee.array not in reads[index]:
                        continue
                    if written[:depth] != ask[:depth] or written < ask:
                        continue
                    shared = (
                        written[depth] == at[depth]
                        and len(written) > depth + 1
                        and len(at) > depth + 1
                    )
                    if written < at or shared:
                        condition, where = self.conditions[index]
                        raise TraceError(
                            _stale_condition_message(
                                condition,
                                where,
                                writer.stmt,
                                record.stmt,
                                looped=shared and not written < at,
                            )
                        )

    def _orders(
        self, final_of: Mapping[tuple[int, int], int], finals: Sequence[Any],
        evaluations: Mapping[Any, _Evaluated],
    ) -> tuple[dict[int, tuple[int, ...]], dict[Any, tuple[int, ...]]]:
        """The position of each joined statement in the loop tree of the source."""
        sequences: dict[Any, list[list[Any]]] = {}
        for number, run in enumerate(self._done):
            for parent, children in run.children.items():
                seen: list[Any] = []
                for kind, ident in children:
                    if kind == "cond" or (
                        kind == "evaluation" and ident not in evaluations
                    ):
                        continue
                    joined = final_of[(number, ident)] if kind == "stmt" else ident
                    child = (kind, joined)
                    if child not in seen:
                        seen.append(child)
                sequences.setdefault(parent, []).append(seen)
        position: dict[tuple[Any, Any], int] = {}
        for parent, runs in sequences.items():
            for place, child in enumerate(_interleaved(runs)):
                position[(parent, child)] = place

        def ordered(loops, child) -> tuple[int, ...]:
            parent = loops[-1].key if loops else None
            chain = [position[(parent, child)]]
            while parent is not None:
                above = self._loop_parents[parent]
                chain.append(position[(above, ("loop", parent))])
                parent = above
            return tuple(reversed(chain))

        return (
            {i: ordered(record.loops, ("stmt", i))
             for i, (record, _) in enumerate(finals)},
            {key: ordered(event.loops, ("evaluation", key))
             for key, event in evaluations.items()},
        )

    def _joined_calls(
        self, final_of: Mapping[tuple[int, int], int], ids: Mapping[int, str],
        ranked: Sequence[int],
    ) -> list[Any]:
        """Every run's calls, one per label, made where its joined path holds."""
        rank = {final: place for place, final in enumerate(ranked)}
        labels: dict[str, list[tuple[int, _CallRecord]]] = {}
        for number, run in enumerate(self._done):
            for record in run.calls:
                labels.setdefault(record.call.label, []).append((number, record))
        out: list[Any] = []
        for records in labels.values():
            first = records[0][1]
            entries = self._merged(
                [
                    _Entry(record.path, None, _passed(record.call), [(number, place)])
                    for place, (number, record) in enumerate(records)
                ],
                select=False,
            )
            for entry in entries[1:]:
                if not _same(entry.lowered, entries[0].lowered):
                    raise TraceError(
                        self._calls_apart_message(
                            records[entries[0].records[0][1]],
                            records[entry.records[0][1]],
                        )
                    )
            pieces: tuple[Any, ...] = ()
            if len(entries) == 1:
                path = entries[0].path
            else:
                shared = set.intersection(
                    *(
                        {(index, value) for index, value, _term in entry.path}
                        for entry in entries
                    )
                )
                path = tuple(
                    answer for answer in entries[0].path if answer[:2] in shared
                )
                pieces = tuple(
                    first.points(self.guard_of(entry.path)) for entry in entries
                )
            domain, loop_domain, unnarrowed = first.points(self.guard_of(path))
            unstated = tuple(
                dict.fromkeys(
                    (*unnarrowed, *(part for piece in pieces for part in piece[2]))
                )
            )
            paths = tuple(piece[0] for piece in pieces) if not unstated else ()
            if paths:
                # All pieces came from first.points with the same names, bounds
                # and reflections. Their guards differ. Keep exactly that source
                # disjunction when isl simplifies the union for its decision.
                domain = paths[0]
                for points in paths[1:]:
                    domain = domain.union(points)
                descriptions = [description_of(points) for points in paths]
                if all(part is not None for part in descriptions):
                    domain = describe(
                        domain,
                        dataclasses.replace(
                            descriptions[0],
                            disjuncts=tuple(
                                d for part in descriptions for d in part.disjuncts
                            ),
                        ),
                    )
                loop_domain = pieces[0][1]
            finals = {
                final_of[(number, int(stmt_id[1:]))]
                for number, record in records
                for stmt_id in record.call.statements
            }
            out.append(
                dataclasses.replace(
                    first.call,
                    domain=domain,
                    loop_domain=loop_domain,
                    unnarrowed=unstated,
                    paths=paths,
                    statements=tuple(
                        ids[final] for final in sorted(finals, key=rank.get)
                    ),
                )
            )
        return out

    def _calls_apart_message(
        self, one: tuple[int, _CallRecord], other: tuple[int, _CallRecord]
    ) -> str:
        """Why a call two paths pass different arguments is refused."""
        (number, mine), (theirs_number, theirs) = one, other
        call = mine.call
        param, this, that = next(
            (
                (a.param, a.spelled, b.spelled)
                for a, b in zip(call.arguments, theirs.call.arguments, strict=False)
                if not _same(_passed_one(a), _passed_one(b))
            ),
            ("", "", ""),
        )
        mine_answers = self._done[number].answers
        their_answers = self._done[theirs_number].answers
        apart = [
            index
            for index in sorted({*mine_answers, *their_answers})
            if mine_answers.get(index) != their_answers.get(index)
        ]
        branch = ""
        if apart:
            condition, where = self.conditions[apart[0]]
            branch = f", by the branch on {_shown(condition)!r} at {where}"
        one_call, other_call = (
            f"{call.callee}({', '.join(a.spelled for a in made.arguments)})"
            for made in (call, theirs.call)
        )
        return (
            f"the call of {call.callee} at {call.where} is passed {this} for its "
            f"{param} on one path and {that} on another{branch}. A call's facts, "
            "and what is checked before it runs, are about the one value each "
            "argument has, so each path has to make a call of its own: call "
            f"{call.callee} on each branch, '{one_call}' on one and "
            f"'{other_call}' on the other"
        )

    # }}}


def _passed_one(argument: Any) -> tuple[Any, ...]:
    """What one argument of a call passes, as two records of the call compare it."""
    index = argument.index
    return (
        argument.param,
        argument.kind,
        argument.spelled,
        argument.array,
        argument.prefix,
        None if argument.kind == "function" else argument.value,
        argument.written,
        None if index is None else (index.array, index.prefix),
    )


def _passed(call: Any) -> tuple[Any, ...]:
    """What a call passes, every argument, as two records of the call compare it."""
    return tuple(_passed_one(argument) for argument in call.arguments)


@dataclass
class _Record:
    """One statement one run recorded, before the runs are joined."""

    key: Any
    stmt: Stmt
    source: Any
    path: tuple[tuple[int, bool, Any], ...]
    loops: tuple[_Loop, ...]


@dataclass
class _CallRecord:
    """One call one run made: the call, its path, and its points under a guard."""

    call: Any
    path: tuple[tuple[int, bool, Any], ...]
    points: Callable[[Any], tuple[Any, Any, Any]]


@dataclass
class _HeldRead:
    cell: Subscript
    where: str
    position: int
    inames: tuple[str, ...]


@dataclass
class _ReadUse:
    read: _HeldRead
    where: str
    position: int
    inames: tuple[str, ...]
    domain: isl.Set


def _overwrites_held(use: _ReadUse, writer: Stmt, between: bool) -> bool:
    """Whether some writer can reach the held cell during this capture's lifetime."""
    shared = 0
    for left, right in zip(use.inames, writer.inames, strict=False):
        if left != right:
            break
        shared += 1
    if not between and shared <= len(use.read.inames):
        return False
    cell = use.read.cell
    reads = access_relation(use.inames, use.domain, _index_tuple(cell.index))
    writes = access_relation(writer.inames, writer.domain, writer.assignee.indices)
    pairs = reads.apply_range(writes.reverse())
    for axis in range(shared):
        if axis >= len(use.read.inames):
            # Earlier iterations may take another branch or write after the use.
            earlier = pairs.order_gt(isl.dim_type.in_, axis, isl.dim_type.out, axis)
            if not earlier.is_empty():
                return True
        pairs = pairs.equate(isl.dim_type.in_, axis, isl.dim_type.out, axis)
    return between and not pairs.is_empty()


@dataclass
class _Evaluated:
    index: int
    path: tuple[tuple[int, bool, Any], ...]
    loops: tuple[_Loop, ...]
    where: str


@dataclass
class _Run:
    """What one run of the body recorded."""

    records: list[_Record] = dataclasses.field(default_factory=list)
    held_uses: list[_ReadUse] = dataclasses.field(default_factory=list)
    evaluations: dict[Any, _Evaluated] = dataclasses.field(default_factory=dict)
    calls: list[_CallRecord] = dataclasses.field(default_factory=list)
    children: dict[Any, list[tuple[str, Any]]] = dataclasses.field(default_factory=dict)
    binders: list[Binder] = dataclasses.field(default_factory=list)
    #: Every answer the run gave, by the condition's index.
    answers: dict[int, bool] = dataclasses.field(default_factory=dict)
    #: The generators lanky drove for sums in which the run asked a
    #: condition, kept so that each is told from the next by identity.
    sums: list[Any] = dataclasses.field(default_factory=list)


@dataclass
class _Entry:
    """Records of one place that are one statement: its path and its value."""

    path: tuple[tuple[int, bool, Any], ...]
    source: Any
    lowered: Any
    records: list[tuple[int, int]]
    chosen: frozenset[int] = frozenset()


@dataclass
class _Group:
    """The records of one place in the source that write one cell."""

    assignee: Access
    entries: list[_Entry] = dataclasses.field(default_factory=list)


class _EmptyPath(BaseException):
    """A run's path is empty: no point of its loops takes it."""


#: How many runs a trace may take, one per path through the body's branches.
#: ``k`` conditions in sequence make ``2^k`` paths, and each path is one more
#: run of the body; past this the body is refused, with what to write instead.
MAX_RUNS = 256

#: How many truth values one run may ask for. A loop that does not end, a
#: ``while True`` around a branch on a traced condition, asks without end.
MAX_ASKS = 10_000


#: The arithmetic a select goes inside of, so that it chooses between the
#: smallest parts that differ: ``vn * (a if c else b)``. Not a read, whose
#: indices isl has to read, and not a sum, whose domain is its own.
_SELECT_INSIDE = (
    ADD_TYPES
    | PRODUCT_TYPES
    | QUOTIENT_TYPES
    | FLOORDIV_TYPES
    | REMAINDER_TYPES
    | POWER_TYPES
    | CALL_TYPES
)


def _select(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str] = frozenset(),
    within: frozenset[str] = frozenset(),
) -> Any:
    """``then if condition else other``, chosen where the two differ."""
    if _same(then_lowered, other_lowered):
        return then
    summed = _inside_sums(
        condition, then, then_lowered, other, other_lowered, inside, within
    )
    if summed is not None:
        return summed
    if (
        type(then) is type(other)
        and isinstance(then, _SELECT_INSIDE)
        and not isinstance(then, Sum)
        and type(then_lowered) is type(then)
        and type(other_lowered) is type(other)
    ):
        parts = [
            init_args(then),
            init_args(then_lowered),
            init_args(other),
            init_args(other_lowered),
        ]
        if len({len(part) for part in parts}) == 1:
            chosen = [
                _select_part(condition, *items, inside=inside, within=within)
                for items in zip(*parts, strict=True)
            ]
            if all(part is not _NO_SELECT for part in chosen):
                return type(then)(*chosen)
    return Select(condition, then, other)


def _inside_sums(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str],
    within: frozenset[str],
) -> Any:
    """The select of two sums put inside them, or ``None`` where it cannot go."""
    if not inside:
        return None
    if isinstance(then, Sum) and isinstance(other, Sum):
        names = [var.name for var, _domain in then.binders]
        if (
            names != [var.name for var, _domain in other.binders]
            or not within.issuperset(names)
            or not _same(then.guard, other.guard)
            or not _alike_reductions(then_lowered, other_lowered)
        ):
            return None
        body = _select(
            condition,
            then.body,
            _unmasked(then_lowered.body),
            other.body,
            _unmasked(other_lowered.body),
            inside.difference(names),
            within,
        )
        return type(then)(then.binders, body, then.guard)
    if (
        isinstance(then, Reduction)
        and then is then_lowered
        and other is other_lowered
        and _alike_reductions(then, other)
        and within.issuperset(then.inames)
    ):
        rest = inside.difference(then.inames)
        mine, theirs = then.body, other.body
        if isinstance(mine, Masked) and isinstance(theirs, Masked):
            chosen = _select(
                condition, mine.then, mine.then, theirs.then, theirs.then, rest, within
            )
            body = Masked(mine.condition, chosen, mine.else_)
        else:
            body = _select(condition, mine, mine, theirs, theirs, rest, within)
        return dataclasses.replace(
            then, body=body, exactness=join_exactness(then.exactness, other.exactness)
        )
    return None


def _alike_reductions(one: Any, other: Any) -> bool:
    """Whether two recorded sums are one sum but for their terms."""
    return (
        isinstance(one, Reduction)
        and isinstance(other, Reduction)
        and one.op == other.op
        and one.inames == other.inames
        and one.unnarrowed == other.unnarrowed
        and _same(one.domain, other.domain)
        and _same(one.loop_domain, other.loop_domain)
        and isinstance(one.body, Masked) == isinstance(other.body, Masked)
        and (
            not isinstance(one.body, Masked)
            or _same(one.body.condition, other.body.condition)
        )
    )


def _unmasked(body: Any) -> Any:
    """A recorded sum's term without the mask its clause put on it."""
    return body.then if isinstance(body, Masked) else body


def _variable_names(expr: Any) -> frozenset[str]:
    """The names of the variables ``expr`` mentions, its arrays' included."""
    return frozenset(
        node.name for node in _nodes(expr) if isinstance(node, VAR_TYPES)
    )


#: A part of a node no select can stand for: an operator, a name.
_NO_SELECT = object()


def _select_part(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str] = frozenset(),
    within: frozenset[str] = frozenset(),
) -> Any:
    """One argument of a node, chosen as :func:`_select` chooses a value."""
    if _same(then_lowered, other_lowered):
        return then
    if isinstance(then, tuple) and isinstance(other, tuple):
        if not (len(then) == len(other) == len(then_lowered) == len(other_lowered)):
            return _NO_SELECT
        chosen = [
            _select_part(condition, *items, inside=inside, within=within)
            for items in zip(then, then_lowered, other, other_lowered, strict=True)
        ]
        if any(part is _NO_SELECT for part in chosen):
            return _NO_SELECT
        return tuple(chosen)
    if isinstance(then, tuple | str) or isinstance(other, tuple | str):
        return _NO_SELECT
    return _select(condition, then, then_lowered, other, other_lowered, inside, within)


def _same(one: Any, other: Any) -> bool:
    """Whether two values the trace computed are the same, as syntax."""
    if one is other:
        return True
    if isinstance(one, Reduction) or isinstance(other, Reduction):
        return (
            type(one) is type(other)
            and one.op == other.op
            and one.inames == other.inames
            and one.exactness == other.exactness
            and _same(one.domain, other.domain)
            and _same(one.loop_domain, other.loop_domain)
            and _same(one.body, other.body)
        )
    if isinstance(one, EXPR_NODE_TYPES) or isinstance(other, EXPR_NODE_TYPES):
        return type(one) is type(other) and _same(init_args(one), init_args(other))
    if isinstance(one, tuple | list) or isinstance(other, tuple | list):
        return (
            type(one) is type(other)
            and len(one) == len(other)
            and all(_same(a, b) for a, b in zip(one, other, strict=True))
        )
    if dataclasses.is_dataclass(one) and not isinstance(one, type):
        # An Access, say: its generated == would compare the indices with
        # lanky's ==, which builds a proposition.
        return type(one) is type(other) and all(
            _same(getattr(one, field.name), getattr(other, field.name))
            for field in dataclasses.fields(one)
        )
    sets = isl.Set | isl.BasicSet
    if isinstance(one, sets) or isinstance(other, sets):
        return (
            type(one) is type(other)
            and one.get_space() == other.get_space()
            and bool(one.is_equal(other))
        )
    if type(one) is not type(other):
        return False
    try:
        return bool(one == other)
    except Exception:  # noqa: BLE001 - what cannot be compared is not the same
        return False


def _interleaved(runs: Sequence[Sequence[Any]]) -> list[Any]:
    """One order of the children of a loop, from each run's order of them."""
    order: list[Any] = []
    for run in runs:
        pending: list[Any] = []
        for child in run:
            if child in order:
                place = order.index(child)
                order[place:place] = pending
                pending = []
            else:
                pending.append(child)
        order.extend(pending)
    return order


_COMPLEMENT = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def _integral(condition: Any, tracer: Tracer) -> bool:
    """Whether a comparison is of integers isl states: of its sides with ``<``."""
    from lanky.ir import Comparison

    probe = Comparison(condition.left, "<", condition.right)
    return all(text for _part, text, _why in _conjuncts(probe, tracer, ()))


def _negation(condition: Any, tracer: Tracer) -> Any:
    """``not condition``, as a guard says it."""
    from lanky.terms import Comparison, LogicalNot

    if isinstance(condition, LOGICAL_NOT_TYPES):
        return condition.child
    if isinstance(condition, COMPARISON_TYPES):
        if _integral(condition, tracer):
            return Comparison(
                condition.left, _COMPLEMENT[condition.operator], condition.right
            )
    return LogicalNot(condition)


def _while_message(condition: Any, where: str) -> str:
    """Why a ``while`` on a traced condition is refused."""
    at = f" at {where}" if where else ""
    return (
        f"the while loop{at} runs while {_shown(condition)}, a condition the "
        "trace computes: tracing runs the body once per branch, and a loop on "
        "such a condition has a branch at every pass, so its paths have no "
        "bound, and the compiled kernel has no loop of a size isl can state. "
        "Loop over a domain instead, 'for i in x.dom:', and put the condition "
        "on what the loop does: 'if condition:'"
    )


def _unending_message(condition: Any, where: str) -> str:
    """Why a run that asks without end is refused."""
    at = f" at {where}" if where else ""
    return (
        f"the body asked for the truth of traced conditions more than {MAX_ASKS} "
        f"times in one run, the last {_shown(condition)}{at}: a loop that "
        "leaves only on such a condition, 'while True:' around 'if condition: "
        "break', has no bound the trace can see. Loop over a domain instead, "
        "'for i in x.dom:', with the condition on what the loop does"
    )


def _paths_message(name: str, tracer: Tracer) -> str:
    """Why a body with more paths than :data:`MAX_RUNS` is refused."""
    asked = []
    for index, (condition, _where) in enumerate(tracer.conditions[:6]):
        summed = tracer.in_sums.get(index)
        if summed:
            binders, line = summed
            asked.append(
                f"{_shown(condition)} (inside the sum over "
                f"{', '.join(binders)} at {line})"
            )
        else:
            asked.append(_shown(condition))
    more = len(tracer.conditions) - len(asked)
    listed = ", ".join(asked) + (f" and {more} more" if more > 0 else "")
    sums = list(
        dict.fromkeys(
            f"the sum over {', '.join(binders)} at {line}"
            for binders, line in tracer.in_sums.values()
        )
    )
    summed = ""
    if sums:
        count = len(tracer.in_sums)
        summed = (
            f" {count} of them {'is' if count == 1 else 'are'} asked inside a "
            f"sum ({'; '.join(sums)}), where each one doubles the paths as "
            f"well; choose a value there with {_choice_hint()}."
        )
    return (
        f"{name} has more than {MAX_RUNS} paths through its branches, on the "
        f"conditions {listed}: tracing runs the body once per path, and every "
        "condition asked in sequence doubles the paths after it (k of them "
        f"make 2^k).{summed} Ask fewer: join conditions that go together into "
        "one ('if (a < 2) & (b < 1):' is one, where 'a < 2 and b < 1' is two), "
        "choose a value with a conditional expression rather than a block, or "
        "split the body into kernels"
    )


def _choice_hint() -> str:
    """How a body chooses a value without a branch: :func:`loopty.math.where`."""
    return (
        "where(c, a, b) from loopty.math (from loopty.math import where), which "
        "chooses without branching"
    )


def _branch_in_sum_message(exc: BaseException) -> str:
    """Why a truth value a sum's generator asked for, other than its clause, is refused.
    """
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    if _if_clause_question() is None:
        branch = "A sum's term does not branch on a value yet"
    else:
        branch = "A sum's generator asks for it where the trace cannot follow it"
    return (
        f"{exc}\n{branch}{at}. Write the choice as {_choice_hint()}, or put a "
        "condition on which points count in the generator's if clause: "
        "reduce_sum(t for k in D if c)."
    )


def _branch_message(name: str, exc: BaseException, path: str) -> str:
    """Why a branch of the body that raises is refused."""
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    return (
        f"{name} raises {type(exc).__name__}: {exc}{at}, on the branch where "
        f"{path}. Natively that is an error at every point that takes the "
        "branch, and a compiled kernel cannot raise: check the inputs before "
        "the kernel is called, or make the branch compute a value"
    )


def _alike(one: _Entry, other: _Entry) -> bool:
    """Whether two records of a place are under one path: the same answers."""
    return {index: value for index, value, _term in one.path} == {
        index: value for index, value, _term in other.path
    }


def _shown_stmt(stmt: Stmt) -> str:
    """A statement as a message names it: its text and its line."""
    text = stmt.text or f"the write to {stmt.assignee.array}"
    return f"{text} ({stmt.where})" if stmt.where else text


def _closed_choice_message(stmt: Stmt, condition: Any, where: str) -> str:
    """Why a statement that a branch inside a closed loop decides is refused."""
    at = f" at {where}" if where else ""
    return (
        f"{_shown_stmt(stmt)} rests on which way the branch on "
        f"{_shown(condition)!r}{at} went, inside a loop that has closed before "
        "it: natively it is what the loop's last iteration chose, and tracing "
        "runs the loop's body once, at a generic point, so it cannot tell "
        "which. Write what the branch chooses into an array inside the loop, "
        "and read that cell after it, or make the choice after the loop"
    )


def _stale_condition_message(
    condition: Any, where: str, writer: Stmt, reader: Stmt, looped: bool
) -> str:
    """Why a branch that writes an array its condition reads is refused."""
    at = f" at {where}" if where else ""
    array = writer.assignee.array
    if writer is reader:
        written = f"writes {array} itself, in a loop opened after the if"
    elif looped:
        written = (
            f"{_shown_stmt(writer)} writes {array} in a loop opened after the "
            "if, whose next pass runs it after the write"
        )
    else:
        written = f"{_shown_stmt(writer)} writes {array} after the if and before it"
    return (
        f"{_shown_stmt(reader)} is under the condition {_shown(condition)!r}"
        f"{at}, which reads {array}, and {written}. Python tests the condition "
        "once, at the if, and the compiled kernel tests it again at each "
        "statement under it, so after that write the two can take different "
        f"branches. Choose the value in one statement, '... if "
        f"{_shown(condition)} else ...', or write what the branch computes "
        f"into an array other than {array}"
    )


def _arrays_read(condition: Any) -> frozenset[str]:
    """The arrays ``condition`` reads, by name."""
    return frozenset(access.array for access in accesses_in(condition))



def _table_name(values: Any, frame: Any) -> str | None:
    """The name ``frame`` holds ``values`` by: a global, a local, a closure variable."""
    for scope in (frame.f_globals, frame.f_locals):
        for name, value in scope.items():
            if value is values and name.isidentifier():
                return name
    return None



# {{{ building the term


def _isl_keyword_message(kernel: str, names: Sequence[str]) -> str:
    """Why sizes or integral scalars named like isl's keywords are refused."""
    listed = ", ".join(names)
    return (
        f"{kernel} names sizes or integral scalars as isl's keywords: {listed}. "
        "loopty states every loop's domain, and every guard on the loops, to "
        "isl as text, whose reader takes exists, and, or, implies, not, infty, "
        "infinity, nan, min, max, rat, true, false, ceild, floord, mod, ceil "
        "and floor as its own whatever their case, and fails on such a name "
        "with a syntax error. Rename them in the kernel (a size in its "
        "annotations, a scalar in its signature); a loop variable of such a "
        "name is renamed in the term"
    )


def _axis_size(axis: Any) -> Any:
    """The size term of one written axis (``Fin[n]``, an int, or a term)."""
    if isinstance(axis, FinType):
        return axis.bound
    if isinstance(axis, int | EXPR_NODE_TYPES):
        return axis
    bound = getattr(axis, "bound", None)
    if bound is not None:
        return bound
    raise TraceError(f"not an index type: {axis!r}")


def _builtin_name(value: Any) -> str | None:
    """The name of Python's builtin that an annotation read as ``value``, if any."""
    try:
        from lanky.terms import BUILTIN_OVERRIDES
    except ImportError:  # a lanky without them
        return None
    for builtin, meant in BUILTIN_OVERRIDES.items():
        if value is meant:
            return builtin
    return None


def _is_dim(value: Any) -> bool:
    """Whether ``value`` is a ``lanky.Dim`` symbolic dimension token."""
    return _DIM_TYPE is not None and isinstance(value, _DIM_TYPE)


def _normalize_dim(expr: Any) -> Any:
    """Lower ``Dim(name)`` tokens to plain ``Var(name)`` inside traced types."""
    if _DIM_TYPE is None:
        return expr
    if isinstance(expr, _DIM_TYPE):
        return Var(expr.name)
    if isinstance(expr, FinType):
        new_bound = _normalize_dim(expr.bound)
        if new_bound is not expr.bound:
            return type(expr)(new_bound)
        return expr
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new_args = tuple(
            tuple(_normalize_dim(item) for item in arg)
            if isinstance(arg, tuple)
            else _normalize_dim(arg)
            for arg in args
        )
        changed = any(
            (
                len(na) != len(a)
                or any(x is not y for x, y in zip(na, a, strict=True))
                if isinstance(a, tuple) and isinstance(na, tuple)
                else na is not a
            )
            for na, a in zip(new_args, args, strict=True)
        )
        if changed:
            return type(expr)(*new_args)
    return expr


def _ragged_spec(axis: Any) -> RaggedSpec | None:
    """Return a :class:`~loopty.ir.arr.RaggedSpec` when ``axis`` writes ``Ragged[...]``.
    """
    if axis is Ragged:
        return RaggedSpec(family=None, explicit=False)
    if isinstance(axis, RaggedSpec):
        return axis
    return None


def _ragged_family_name(
    spec: RaggedSpec,
    parameters: Mapping[str, Any],
    param_name: str,
) -> tuple[str, str | None]:
    """Resolve ``spec`` to ``(family_name, explicit_offsets_param_or_None)``."""
    if spec.family is None:
        base = f"ragged_{param_name or 'rows'}"
        while base in parameters or is_isl_keyword(base):
            base = f"{base}_"
        return base, None
    if spec.explicit and isinstance(parameters.get(spec.family), ArrSpec):
        base = f"ragged_{spec.family}"
        while base in parameters or is_isl_keyword(base):
            base = f"{base}_"
        return base, spec.family
    family = spec.family
    if family in parameters or is_isl_keyword(family):
        family = f"ragged_{family}"
        while family in parameters or is_isl_keyword(family):
            family = f"{family}_"
    return family, None


def explicit_ragged_offsets(
    parameters: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    """Explicit ``(family, offsets_param)`` pairs declared via ``Ragged[starts]``."""
    out: dict[str, str] = {}
    for pname, ann in parameters.items():
        if not isinstance(ann, ArrSpec):
            continue
        for axis in ann.axes:
            spec = _ragged_spec(axis)
            if spec is None:
                continue
            family, explicit = _ragged_family_name(spec, parameters, pname)
            if explicit is not None:
                out.setdefault(family, explicit)
    return tuple(out.items())


def array_type(
    spec: ArrSpec, parameters: Mapping[str, Any], name: str = ""
) -> ArrType:
    """Read an ``Arr[...]`` annotation as an :class:`~loopty.ir.term.ArrType`."""
    if _is_dim(spec.dtype):
        at = f" of {name}" if name else ""
        raise TypeError(
            f"the type{at}, {spec!r}, uses Dim({spec.dtype.name!r}) as an element "
            f"sort; write Fin[{spec.dtype.name}] for an index element type or Real"
        )
    if spec.dtype is Ragged or isinstance(spec.dtype, RaggedSpec):
        at = f" of {name}" if name else ""
        raise TraceError(
            f"the type{at}, {spec!r}, uses {spec.dtype!r} as an element sort; "
            "write Arr[Fin[n], Ragged, Real] with an element sort last"
        )
    dtype = _normalize_dim(spec.dtype)
    if any(isinstance(axis, Polyhedron | Union | SumType) for axis in spec.axes):
        at = f" of {name}" if name else ""
        try:
            domain = index_domain(spec.axes)
        except TypeError as exc:
            raise TraceError(f"the type{at}, {spec!r}: {exc}") from exc
        return ArrType((), dtype, (), domain, spec.layout)
    axes_list: list[Any] = []
    ragged: list[bool] = []
    for position, axis in enumerate(spec.axes):
        rspec = _ragged_spec(axis)
        if rspec is not None:
            family, explicit = _ragged_family_name(rspec, parameters, name)
            if explicit is not None:
                off_spec = parameters[explicit]
                if len(off_spec.axes) != 1:
                    at = f" of {name}" if name else ""
                    raise TraceError(
                        f"the type{at}, {spec!r}, uses {explicit} as row offsets, "
                        f"which has {len(off_spec.axes)} axes: CSR offsets are "
                        "one-dimensional"
                    )
            axes_list.append(Var(family))
            ragged.append(True)
            continue
        size = _normalize_dim(_axis_size(axis))
        if not isinstance(size, int | np.integer | EXPR_NODE_TYPES):
            at = f" of {name}" if name else ""
            builtin = _builtin_name(size)
            if builtin is not None:
                raise TraceError(
                    f"the type{at} has the size {builtin}, which is neither a "
                    f"name nor a number: an annotation reads {builtin} as "
                    "Python's own, as it reads abs, all, any, max, min and sum. "
                    "Rename the size"
                )
            raise TraceError(
                f"the type{at}, {spec!r}, has the size {size!r}, which is "
                "neither a name nor a number: the annotation reads a name that "
                "the kernel's module or Python already gives a meaning (abs, "
                "all, any, max, min, sum, or a function, a class or a module "
                "the file defines or imports) as that meaning. Rename the size"
            )
        axes_list.append(size)
        named = isinstance(size, VAR_TYPES) and size.name in parameters
        counts = parameters.get(size.name) if named else None
        ragged.append(
            bool(position >= 1 and named and isinstance(counts, ArrSpec))
        )
    axes = tuple(axes_list)
    _refuse_unbuilt_ragged(spec, axes, ragged, parameters, name)
    return ArrType(axes=axes, dtype=dtype, ragged=tuple(ragged))


def _refuse_unbuilt_ragged(
    spec: ArrSpec,
    axes: Sequence[Any],
    ragged: Sequence[bool],
    parameters: Mapping[str, Any],
    name: str,
) -> None:
    """Refuse a ragged type that no array is built as and nothing lowers."""
    if not any(ragged):
        return
    at = f" of {name}" if name else ""
    axis = list(ragged).index(True)
    if len(axes) != 2 or axis != 1 or sum(ragged) != 1:
        raise TraceError(
            f"the type{at}, {spec!r}, is ragged in axis {axis} of {len(axes)}: "
            "only a two-axis ragged array (row, fiber) is built and lowered "
            "today, as Arr.ragged builds it, so write the array as one, such "
            "as Arr[Fin[n], Fin[cnt], Real] beside cnt: Arr[Fin[n], Nat] or "
            "Arr[Fin[n], Ragged, Real], and index the rows of any other axis by hand"
        )
    counts_name = axes[axis].name
    counts = parameters.get(counts_name)
    if isinstance(counts, ArrSpec) and len(counts.axes) != 1:
        raise TraceError(
            f"the type{at}, {spec!r}, has the rows counted by {counts_name}, "
            f"which has {len(counts.axes)} axes: a ragged array's counts are "
            "one count per row, an array of one axis, as Arr.ragged takes them"
        )



# {{{ differences as the body writes them


#: Guards :data:`_SUBTRACTING_BODIES` and the wrapping of lanky's ``-``.
_SUBTRACTION_LOCK = threading.Lock()

#: How many bodies are being traced, in every thread. lanky's ``-`` is wrapped
#: while it is not zero (:func:`_writing_differences`).
_SUBTRACTING_BODIES = 0

#: What ``SymbolicMixin`` held under each name the wrapping replaces, in its
#: own namespace, to put back.
_SUBTRACTION_SAVED: dict[str, Any] = {}

#: lanky's own ``__sub__`` and ``__rsub__``, as the wrapping found them: what
#: a thread outside every traced body is answered by. Kept once the wrapping
#: is undone, since a thread may be inside a call of it as it is.
_SUBTRACTION_OWN: dict[str, Any] = {}

#: How many traced bodies deep the current thread is.
_SUBTRACTING = threading.local()

#: The operators the wrapping replaces: ``a - b`` and ``a - term`` of a number.
_SUBTRACTIONS = ("__sub__", "__rsub__")


def _difference_operator(name: str) -> Callable[[Any, Any], Any]:
    """lanky's ``name``, answering a :class:`~loopty.ir.term.Difference` in a body."""

    def operation(self: Any, other: Any) -> Any:
        inside = getattr(_SUBTRACTING, "depth", 0)
        if inside and name == "__sub__" and isinstance(other, bool | np.generic):
            from lanky.ir import Product

            return Difference((self, Product((-1, other))))
        if inside and isinstance(other, bool | np.bool_):
            _refuse_bool_operand(name, self, other, sys._getframe(1))
        if inside:
            from lanky.ir import Product, Term, as_term

            converted = as_term(other)
            if isinstance(converted, Term | int | float | complex | np.generic):
                if name == "__sub__":
                    if isinstance(converted, int | float | complex):
                        return Difference((self, -converted))
                    return Difference((self, Product((-1, converted))))
                return Difference((converted, Product((-1, self))))
        result = _SUBTRACTION_OWN[name](self, other)
        if (
            inside
            and isinstance(result, ADD_TYPES)
            and not isinstance(result, Difference)
        ):
            return Difference(tuple(result.children))
        return result

    operation.__name__ = name
    operation.__qualname__ = f"_difference_operator.{name}"
    return operation


def _refuse_bool_operand(name: str, term: Any, truth: Any, frame: Any) -> None:
    """Name the integer spelling when pymbolic refuses a literal bool."""
    symbol = "+" if "add" in name else "-" if "sub" in name else "*"
    first = name.startswith("__r")
    value = str(bool(truth))
    operand = _shown(term)
    source = f"{value} {symbol} {operand}" if first else f"{operand} {symbol} {value}"
    fixed = (
        f"{int(truth)} {symbol} {operand}"
        if first else f"{operand} {symbol} {int(truth)}"
    )
    raise TraceError(
        f"{source} at {_location(frame)} uses the truth value {value} in arithmetic. "
        f"Write '{fixed}' to use the integer {int(truth)}"
    )


def _written_operator(name: str) -> Callable[..., Any]:
    """Retain written binary grouping (+, *), explicit -1 product, and refuse bools."""
    from lanky.ir import Add, Product, Term, as_term

    def operation(self: Any, *operands: Any) -> Any:
        if getattr(_SUBTRACTING, "depth", 0):
            if name == "__neg__":
                return Product((-1, self))
            (other,) = operands
            if isinstance(other, bool | np.bool_):
                _refuse_bool_operand(name, self, other, sys._getframe(1))
            if "mul" in name and isinstance(other, int | np.integer) and other == -1:
                children = (other, self) if name == "__rmul__" else (self, other)
                return ExplicitProduct(children)
            # Preserve exact written binary grouping inside traced bodies:
            # IEEE-754 arithmetic is non-associative, and loop-invariant
            # hoisting as well as nested ``let(...)`` depend on written
            # subexpressions remaining intact instead of flattening into n-ary
            # Add/Product nodes.
            converted = as_term(other)
            if isinstance(converted, Term | int | float | complex | np.generic):
                if name == "__add__":
                    return Add((self, converted))
                if name == "__radd__":
                    return Add((converted, self))
                if name == "__mul__":
                    return Product((self, converted))
                if name == "__rmul__":
                    return Product((converted, self))
        return _SUBTRACTION_OWN[name](self, *operands)

    return operation


_DIFFERENCE_OPERATORS = {
    **{name: _difference_operator(name) for name in _SUBTRACTIONS},
    **{
        name: _written_operator(name)
        for name in ("__add__", "__radd__", "__mul__", "__rmul__", "__neg__")
    },
}


@property
def _array_priority(self: Any) -> float:
    """Let numpy scalars defer to a traced term's reflected operator (#167)."""
    if getattr(_SUBTRACTING, "depth", 0):
        # An ndarray has priority 0 and a numpy scalar has a lower priority.
        # Its object loop would unbox the scalar before calling our operator.
        return 0.0
    raise AttributeError("__array_priority__")


def _numpy_member(name: str, function: str) -> property:
    """A scalar NumPy object-loop method or complex part of a traced value."""
    def member(value: Any) -> Any:
        if not getattr(_SUBTRACTING, "depth", 0):
            raise AttributeError(name)
        from loopty.math import _applied

        if name in ("real", "imag"):
            return _applied(function, value)
        return functools.partial(_applied, function, value)

    return property(member)


_NUMPY_MEMBERS = {
    name: _numpy_member(name, function) for name, function in _NUMPY_NAMES.items()
}


@contextlib.contextmanager
def _writing_differences() -> Iterator[None]:
    """Build every ``-`` a body writes as a :class:`~loopty.ir.term.Difference`."""
    global _SUBTRACTING_BODIES
    from lanky.terms import SymbolicMixin

    with _SUBTRACTION_LOCK:
        if _SUBTRACTING_BODIES == 0:
            if not hasattr(SymbolicMixin, "__array_priority__"):
                SymbolicMixin.__array_priority__ = _array_priority
            for name, member in _NUMPY_MEMBERS.items():
                if not hasattr(SymbolicMixin, name):
                    setattr(SymbolicMixin, name, member)
            for name, wrapped in _DIFFERENCE_OPERATORS.items():
                _SUBTRACTION_SAVED[name] = vars(SymbolicMixin).get(name)
                own = getattr(SymbolicMixin, name)
                if own is not wrapped:
                    _SUBTRACTION_OWN[name] = own
                setattr(SymbolicMixin, name, wrapped)
        _SUBTRACTING_BODIES += 1
    _SUBTRACTING.depth = getattr(_SUBTRACTING, "depth", 0) + 1
    try:
        yield
    finally:
        _SUBTRACTING.depth -= 1
        with _SUBTRACTION_LOCK:
            _SUBTRACTING_BODIES -= 1
            if _SUBTRACTING_BODIES == 0:
                if vars(SymbolicMixin).get("__array_priority__") is _array_priority:
                    del SymbolicMixin.__array_priority__
                for name, member in _NUMPY_MEMBERS.items():
                    if vars(SymbolicMixin).get(name) is member:
                        delattr(SymbolicMixin, name)
                for name, wrapped in _DIFFERENCE_OPERATORS.items():
                    saved = _SUBTRACTION_SAVED.pop(name, None)
                    if vars(SymbolicMixin).get(name) is not wrapped:
                        # Something else replaced it meanwhile; leave it so.
                        continue
                    if saved is None:
                        delattr(SymbolicMixin, name)
                    else:
                        setattr(SymbolicMixin, name, saved)


# }}}


# {{{ branches as the body writes them


#: Guards :data:`_BRANCHING_BODIES` and the wrapping of lanky's truth values.
_BRANCHING_LOCK = threading.Lock()

#: How many bodies are being traced, in every thread; the truth values are
#: wrapped while it is not zero (:func:`_answering_branches`).
_BRANCHING_BODIES = 0

#: What each class held under ``__bool__`` before the wrapping, to put back,
#: and lanky's own ``__bool__`` of each, which anything outside a body asks.
_TRUTH_SAVED: dict[str, Any] = {}
_TRUTH_OWN: dict[str, Any] = {}

#: How many traced bodies deep the current thread is.
_BRANCHING = threading.local()


class _FrameOut:
    """``sys`` as lanky's own ``__bool__`` sees it when a wrapper calls it."""

    def __getattr__(self, name: str) -> Any:
        return getattr(sys, name)

    @staticmethod
    def _getframe(depth: int = 0) -> Any:
        # 0 is this function's frame and 1 lanky's __bool__; past that, the
        # wrapper's frame is skipped.
        return sys._getframe(depth + 2 if depth >= 1 else 1)


def _as_asked(own: Any) -> Any:
    """lanky's ``__bool__`` ``own``, seeing the frame that asked the wrapper."""
    if not isinstance(own, FunctionType):
        return own
    names = dict(own.__globals__)
    names["sys"] = _FrameOut()
    copy = FunctionType(
        own.__code__, names, own.__name__, own.__defaults__, own.__closure__
    )
    copy.__kwdefaults__ = own.__kwdefaults__
    copy.__qualname__ = own.__qualname__
    return copy


def _deciding() -> Tracer | None:
    """The tracer that answers a truth value asked now, or ``None``."""
    if not getattr(_BRANCHING, "depth", 0):
        return None
    tracer = current_tracer()
    if tracer is None or tracer.thread != threading.get_ident():
        return None
    return tracer


def _if_clause_question() -> Callable[[Any, Any], bool] | None:
    """lanky's ``asked_by_if_clause``, where the lanky installed has it."""
    import lanky.terms

    return getattr(lanky.terms, "asked_by_if_clause", None)


def _decides_in_sum(frame: Any, prop: Any) -> bool:
    """Whether the tracer answers ``prop``, asked by ``frame``, as a branch."""
    from lanky.terms import current_trace

    if current_trace() is None:
        return True
    asked = _if_clause_question()
    return asked is not None and not asked(frame, prop)


def _asked_by_body(frame: Any, tracer: Tracer) -> bool:
    """Whether ``frame`` runs the kernel's code, the body's or a helper's."""
    module = frame.f_globals.get("__name__")
    return not _library(
        module if isinstance(module, str) else None,
        frame.f_code.co_filename,
        tracer.own,
    )


def _proposition_truth(self: Any) -> bool:
    """The truth value of a proposition: a branch, asked by a traced body."""
    tracer = _deciding()
    if tracer is not None:
        frame = sys._getframe(1)
        if _asked_by_body(frame, tracer) and _decides_in_sum(frame, self):
            _refuse_numpy_choice(frame, self, tracer)
            return tracer.decide(self, frame)
    return _TRUTH_OWN["proposition"](self)


#: The numpy functions whose value, of two integers of one dtype, is one of
#: them as it is, so that the branch the trace takes on their comparison
#: computes what numpy does.
_NUMPY_CHOICES = {
    np.maximum: ("max", "fmax"),
    np.minimum: ("min", "fmin"),
    np.fmax: ("max", "fmax"),
    np.fmin: ("min", "fmin"),
}


def _refuse_numpy_choice(frame: Any, prop: Any, tracer: Tracer) -> None:
    """Refuse a truth value numpy's code asks of a traced comparison, where it differs.
    """
    called = called_function(frame)
    if called is None:
        return
    where = _location(frame)
    if called is UNKNOWN_CALL:
        raise TraceError(
            f"the comparison {_shown(prop)!r} at {where} is asked for its truth "
            "value by a function the body calls, and the trace cannot read "
            "which function that is from the call. Call the function by its "
            "name (max(a, b), loopty.math.fmax(a, b)), or write the "
            "comparison as an if"
        )
    if not _numpy_callable(called):
        return
    from loopty.ir.promotion import Promotion

    name = getattr(called, "__name__", repr(called))
    choice = _NUMPY_CHOICES.get(called)
    operands = (
        (prop.left, prop.right) if isinstance(prop, COMPARISON_TYPES) else ()
    )
    if choice is not None and len(operands) == 2:
        promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
        samples = [promotion.types(operand)[0] or () for operand in operands]
        dtypes = {
            sample.dtype if isinstance(sample, np.integer) else None
            for found in samples
            for sample in found
        }
        if len(dtypes) == 1 and None not in dtypes and all(samples):
            return  # numpy's value is one operand, in the dtype it has
    if choice is None:
        raise TraceError(
            f"numpy.{name} at {where} compares the traced value "
            f"{_shown(prop)!r} in numpy's own code, and the trace cannot "
            f"follow it: numpy.{name} computes its value in numpy's type of "
            "its operands, which a branch of the trace does not keep. Write "
            "the choice as an if, or with loopty.math.where"
        )
    python, library = choice
    a, b = [_written(operand) for operand in operands] if operands else ["a", "b"]
    raise TraceError(
        f"numpy.{name}({a}, {b}) at {where} is computed by numpy in the type "
        f"of the two, and the trace would take {a} or {b} each in its own "
        f"type: numpy.{name}(s, t) + 1 of an int8 s and an int16 t adds in "
        "int16 natively, and would add in int8 traced, which wraps at s = 127 "
        f"(and for floats numpy.{name} keeps a NaN). Write "
        f"loopty.math.{library}({a}, {b}), numpy's {library} natively and "
        f"traced, in numpy's type of the two (for integers numpy.{name} "
        f"itself), or {python}({a}, {b}), which takes one of them in its own "
        "type natively and traced"
    )


def _numpy_callable(called: Any) -> bool:
    """Whether ``called`` is numpy's: a ufunc, or a function of numpy's modules."""
    if isinstance(called, np.ufunc):
        return True
    module = getattr(called, "__module__", None)
    return isinstance(module, str) and (
        module == "numpy" or module.startswith("numpy.")
    )


def _number_truth(self: Any) -> bool:
    """The truth value of a number, ``x != 0``: a branch, asked by a traced body."""
    tracer = _deciding()
    if tracer is not None:
        frame = sys._getframe(1)
        if _asked_by_body(frame, tracer):
            from lanky.terms import Comparison

            condition = Comparison(self, "!=", 0)
            if _decides_in_sum(frame, condition):
                _refuse_numpy_choice(frame, condition, tracer)
                return tracer.decide(condition, frame)
            # lanky's own truth sees the frame past this one (_as_asked).
            return _TRUTH_OWN["proposition"](condition)
    return _TRUTH_OWN["number"](self)


@contextlib.contextmanager
def _answering_branches() -> Iterator[None]:
    """Have a traced body's ``if`` on a term ask the tracer which way to go."""
    global _BRANCHING_BODIES
    from lanky.terms import PropositionMixin, SymbolicMixin

    classes = {"proposition": PropositionMixin, "number": SymbolicMixin}
    wrappers = {"proposition": _proposition_truth, "number": _number_truth}
    with _BRANCHING_LOCK:
        if _BRANCHING_BODIES == 0:
            for role, cls in classes.items():
                _TRUTH_SAVED[role] = vars(cls).get("__bool__")
                own = cls.__bool__
                if own is not wrappers[role]:
                    _TRUTH_OWN[role] = _as_asked(own)
                cls.__bool__ = wrappers[role]
        _BRANCHING_BODIES += 1
    _BRANCHING.depth = getattr(_BRANCHING, "depth", 0) + 1
    try:
        yield
    finally:
        _BRANCHING.depth -= 1
        with _BRANCHING_LOCK:
            _BRANCHING_BODIES -= 1
            if _BRANCHING_BODIES == 0:
                for role, cls in classes.items():
                    saved = _TRUTH_SAVED.pop(role, None)
                    if vars(cls).get("__bool__") is not wrappers[role]:
                        continue
                    if saved is None:
                        delattr(cls, "__bool__")
                    else:
                        cls.__bool__ = saved


# }}}


def returned_sort(annotation: Any) -> Any:
    """The sort a rule returns, from its return annotation, or ``None``."""
    from lanky.prelude import Sort

    if isinstance(annotation, Refined) and _is_sort(annotation.base):
        return annotation.base
    if isinstance(annotation, Sort | FinType):
        return annotation
    if isinstance(annotation, type) and issubclass(annotation, np.generic):
        return annotation
    return None


def _is_sort(value: Any) -> bool:
    """Whether ``value`` is a sort a rule may return."""
    from lanky.prelude import Sort

    return isinstance(value, Sort | FinType) or (
        isinstance(value, type) and issubclass(value, np.generic)
    )


def result_name(parameters: Mapping[str, Any]) -> str:
    """The name of the one-cell array a rule's value is written into: ``result``."""
    names = set(parameters)
    for typ in parameters.values():
        if isinstance(typ, ArrType):
            names.update(_free_size_names((*typ.shape_terms, _fin_bound_of(typ.dtype))))
        else:
            names.update(_free_size_names([_fin_bound_of(typ)]))
    name = "result"
    suffix = 0
    while name in names:
        name = f"result_{suffix}"
        suffix += 1
    return name


def _returning(
    function: Any,
    arguments: Sequence[Any],
    kwarguments: Mapping[str, Any] = (),
) -> tuple[Any, int | None]:
    """Call ``function`` and return its value with the line it returned it at."""
    code = getattr(function, "__code__", None)
    line: list[int | None] = [None]
    previous = sys.getprofile()

    def profile(frame: Any, event: str, arg: Any) -> Any:
        if event == "return" and frame.f_code is code:
            line[0] = frame.f_lineno
        if previous is not None:
            return previous(frame, event, arg)
        return None

    sys.setprofile(profile)
    try:
        value = function(*arguments, **dict(kwarguments))
    finally:
        sys.setprofile(previous)
    return value, line[0]


def _explicit_dim_names(expr: Any) -> frozenset[str]:
    """Return names of explicit ``Dim`` nodes appearing in ``expr``."""
    if _DIM_TYPE is None:
        return frozenset()
    out: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, _DIM_TYPE):
            out.add(node.name)
        elif isinstance(node, FinType):
            walk(node.bound)
        elif isinstance(node, Polyhedron):
            for _bname, bbound in node.binders:
                walk(bbound)
            for cond in node.constraints:
                walk(cond)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return frozenset(out)


def _plain_size_expr(expr: Any) -> Any:
    """Rebuild an affine size expression out of plain lanky.ir nodes."""
    from lanky.ir import Add, FloorDiv, Product, Remainder, Var

    if isinstance(expr, int) and not isinstance(expr, bool):
        return expr
    if isinstance(expr, np.integer) and not isinstance(expr, bool | np.bool_):
        return int(expr)
    if isinstance(expr, Var | VAR_TYPES):
        return Var(expr.name)
    if isinstance(expr, ADD_TYPES):
        return Add(tuple(_plain_size_expr(c) for c in expr.children))
    if isinstance(expr, PRODUCT_TYPES):
        return Product(tuple(_plain_size_expr(c) for c in expr.children))
    if isinstance(expr, FLOORDIV_TYPES):
        return FloorDiv(
            _plain_size_expr(expr.numerator), _plain_size_expr(expr.denominator)
        )
    if isinstance(expr, REMAINDER_TYPES):
        return Remainder(
            _plain_size_expr(expr.numerator), _plain_size_expr(expr.denominator)
        )
    return expr


def _proposition_of(annotation: Any) -> Any:
    """The postcondition carried by a return annotation, or ``None``."""
    from lanky.ir import LogicalAnd

    if annotation is None:
        return None
    if isinstance(annotation, Refined):
        props = tuple(annotation.props)
        if not props:
            return None
        return props[0] if len(props) == 1 else LogicalAnd(props)
    if isinstance(annotation, EXPR_NODE_TYPES):
        return annotation
    return None


def trace(
    kernel: Any,
    arg_types: Any,
    *,
    const_values: Mapping[str, Any] | None = None,
) -> Term:
    """Run ``kernel``'s body against symbolic arguments and return its term."""
    from loopty.ir.specialize import ConstSpec

    function = getattr(kernel, "fn", kernel)
    exec_fn = kernel._exec_function() if hasattr(kernel, "_exec_function") else function
    name = getattr(kernel, "__name__", getattr(function, "__name__", "kernel"))
    types = {
        k: (v if k == "return" else normalize_annotation(v))
        for k, v in dict(arg_types).items()
    }
    post_annotation = types.pop("return", None)
    returns = returned_sort(post_annotation)
    consts = dict(const_values or {})
    # Strip any ConstSpec annotations if trace() received raw annotations
    sig = inspect.signature(function)
    for pname, sparam in sig.parameters.items():
        if isinstance(types.get(pname), ConstSpec):
            spec = types.pop(pname)
            if pname not in consts:
                if sparam.default is inspect.Parameter.empty:
                    raise TraceError(
                        f"{name}: Const parameter {pname} has no default; "
                        f"specialize it with .specialize({pname}=...)"
                    )
                consts[pname] = spec.check(sparam.default, pname)
    body_specs = dict(getattr(kernel, "body_annotations", None) or {})
    all_specs = {**types, **body_specs}
    explicit_offsets = explicit_ragged_offsets(all_specs)
    tracer = Tracer(name, all_specs)
    tracer.kernel = kernel
    tracer.own = _own_of(exec_fn)
    outside = _outside(exec_fn, tracer._owned(), tracer.own)
    arguments: list[Any] = []
    kwarguments: dict[str, Any] = {}
    params: list[tuple[str, Any]] = []
    sym_by_name: dict[str, Any] = {}
    for parameter, annotation in types.items():
        if isinstance(annotation, ArrSpec):
            arrtype = array_type(annotation, all_specs, parameter)
            params.append((parameter, arrtype))
            tracer.array_types[parameter] = arrtype
            # A size a shape mentions is a name the isl spaces already use, so
            # no reflected parameter may be called that; see Reflections.
            tracer.reflections.reserve(_free_size_names(arrtype.shape_terms))
            sym_by_name[parameter] = SymArr(parameter, arrtype, tracer)
        else:
            params.append((parameter, annotation))
            sym_by_name[parameter] = Var(parameter)
    body_local_types: list[tuple[str, ArrType]] = []
    body_sym: dict[str, Any] = {}
    if body_specs:
        param_scratch_names = set(getattr(kernel, "_param_scratch", ()) or ())
        public_sizes: set[str] = set()
        for pname, ptyp in params:
            if pname in param_scratch_names:
                continue
            if isinstance(ptyp, ArrType):
                public_sizes |= _free_size_names(ptyp.shape_terms)
            else:
                public_sizes.add(pname)
        body_size_errors = getattr(kernel, "_body_size_errors", None) or {}
        for sname in getattr(kernel, "_bare_size_symbols", ()) or ():
            if sname in public_sizes:
                body_sym[f"__size__:{sname}"] = Var(sname)
        for local_name, annotation in body_specs.items():
            explicit_dims = _explicit_dim_names(annotation.axes)
            arrtype = array_type(annotation, all_specs, local_name)
            needed_sizes = _free_size_names(arrtype.shape_terms)
            missing = sorted(needed_sizes - public_sizes - explicit_dims)
            if missing:
                for sym in missing:
                    reason = body_size_errors.get((local_name, sym))
                    if reason is not None:
                        raise TraceError(
                            f"local array {local_name!r} in {name} uses size "
                            f"symbol {sym!r} which {reason}; every dimension "
                            "must be an affine integer expression of constants "
                            "or kernel parameters"
                        )
                missing_str = ", ".join(missing)
                raise TraceError(
                    f"local array {local_name!r} in {name} uses unresolved size "
                    f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
                    "every dimension must come from a constant or a kernel parameter"
                )
            body_local_types.append((local_name, arrtype))
            tracer.array_types[local_name] = arrtype
            tracer.reflections.reserve(needed_sizes)
            body_sym[local_name] = SymArr(local_name, arrtype, tracer)
    if consts or any(
        p.kind is inspect.Parameter.KEYWORD_ONLY for p in sig.parameters.values()
    ):
        for pname, sparam in sig.parameters.items():
            if pname in consts:
                val = consts[pname]
            elif pname in sym_by_name:
                val = sym_by_name[pname]
            else:
                continue
            if sparam.kind is inspect.Parameter.KEYWORD_ONLY:
                kwarguments[pname] = val
            else:
                arguments.append(val)
    else:
        arguments = [sym_by_name[p] for p in types]
    tracer.integers |= _integer_names([*params, *body_local_types])
    keywords = sorted(n for n in tracer.integers if is_isl_keyword(n))
    if keywords:
        raise TraceError(_isl_keyword_message(name, keywords))
    foreign = sorted(n for n in tracer.integers if not n.isascii())
    if foreign:
        raise TraceError(
            f"{name} names sizes or integral scalars outside ASCII: "
            f"{', '.join(foreign)}. loopty states every loop's domain to isl as "
            "text, whose reader takes ASCII letters, digits and underscores in a "
            "name. Rename them in the kernel; an array may keep such a name"
        )
    result: SymArr | None = None
    post = _proposition_of(post_annotation)
    if returns is not None:
        written = result_name({**dict(params), **dict(body_local_types)})
        if post is not None:
            from loopty.math import as_traced
            from loopty.verify.hypotheses import substitute

            post = substitute(as_traced(post), {written: Var(written)[0]})
        rtype = ArrType(axes=(1,), dtype=returns, ragged=(False,))
        result = SymArr(written, rtype, tracer)
        tracer.array_types[written] = rtype
        tracer.reflections.reserve([written])

    annotation_tables = getattr(kernel, "_annotation_tables", {})
    if annotation_tables and post_annotation is not None:
        from loopty.verify.hypotheses import substitute

        renames = {
            name: Var(tracer.table(values, None, stem=name).name)
            for name, values in annotation_tables.items()
        }
        post_annotation = substitute(post_annotation, renames)
    body_ctx: Any = contextlib.nullcontext()
    if body_sym:
        from loopty.ir.kernel import _push_body_locals

        body_ctx = _push_body_locals(body_sym)
    _TRACERS.append(tracer)
    watching = _CallWatch.start()
    try:
        # A kernel called in a sum of another is traced on its own: its loops
        # are its own, and not binders of that sum.
        with _untraced(), _writing_differences(), _answering_branches(), body_ctx:
            tracer.root = sys._getframe()
            _run_every_path(
                tracer, name, exec_fn, arguments, result, post_annotation, kwarguments
            )
            stmts, calls = tracer.joined()
    except SymbolicBoolError as exc:
        raise TraceError(_branch_in_sum_message(exc)) from exc
    except Exception as exc:
        message = _numbers_message(exc)
        if message is None:
            raise
        raise TraceError(message) from exc
    finally:
        if watching:
            _CallWatch.stop()
        _TRACERS.pop()
    tracer.stmts = stmts
    tracer.calls = calls
    tracer.binder_records = list(
        dict.fromkeys(binder for run in tracer._done for binder in run.binders)
    )

    if tracer.effects:
        raise TraceError(_effects_message(name, tracer.effects))
    changes = _outside_changes(outside, tracer)
    if changes:
        raise TraceError(_outside_message(name, changes))

    sizes: set[str] = set()
    for _, arrtype in (*params, *body_local_types, *tracer.temporaries.items()):
        if isinstance(arrtype, ArrType):
            sizes |= _free_size_names(arrtype.shape_terms)
    if returns is not None:
        sizes |= _free_size_names([_fin_bound_of(returns)])
    reflected = dict(tracer.reflections.items())
    sizes |= _bound_only_sizes(stmts, {*tracer.params, *reflected})
    if result is not None:
        params.append((result.name, result.type))
    # Parameters written Scratch[...] and body-level `name: Arr[...]` are the
    # kernel's own arrays: no caller passes them, and the term keeps them with
    # the arrays a kernel makes.
    if hasattr(kernel, "_param_scratch"):
        param_scratch = set(kernel._param_scratch)
    else:
        param_scratch = set(getattr(kernel, "scratch", ()) or ())
    made = (
        *((pname, typ) for pname, typ in params if pname in param_scratch),
        *body_local_types,
    )
    params = [(pname, typ) for pname, typ in params if pname not in param_scratch]
    term = Term(
        name=name,
        params=tuple(params),
        # the kernel's scratch/body-locals, then the temporaries its body declares
        temporaries=(*made, *tracer.temporaries.items()),
        scratch=tuple(pname for pname, _ in made),
        scoped_temporaries=tuple(tracer.scoped_temporaries.values()),
        sizes=tuple(sorted(sizes - set(all_specs))),
        stmts=tuple(tracer.stmts),
        post=post,
        reflected=tracer.reflections.items(),
        tables=tuple(tracer.tables.items()),
        temporaries_like=tuple(tracer.inherits.items()),
        calls=tuple(tracer.calls),
        evaluations=tracer.evaluations,
        size_conditions=tuple(tracer.size_conditions),
        result=None if result is None else result.name,
        offsets=explicit_offsets,
        binders=_binders_of(tracer),
        callsites=tuple(
            Callsite(
                labels=(*call.within, call.label),
                kernel=call.callee,
                where=call.where,
                arrays=tuple(
                    (argument.param, argument.array)
                    for argument in call.arguments
                    if argument.array is not None
                ),
            )
            for call in tracer.calls
        ),
    )
    if not tracer.called_with_distinct <= term.distinct_inputs:
        changed = ", ".join(sorted(tracer.called_with_distinct - term.distinct_inputs))
        raise TraceError(
            f"{name} calls a kernel requiring distinct indices from {changed}, "
            "whose values or row layout it writes. Pass a read-only index array "
            "or make the calls separately so the contract checks each input"
        )
    _refuse_written_lengths(term)
    # A read of an array the kernel never wrote is a refuted fact, with the cell.
    validate(term, written=False)
    report_unrolled(name, tracer.most_unrolled, len(term.stmts))
    return term


def _bound_only_sizes(stmts: Sequence[Stmt], known: set[str]) -> set[str]:
    """The sizes that stand in the bound of a loop or a sum and in no array type."""
    found: set[str] = set()
    for stmt in stmts:
        sums = reductions_in((stmt.assignee, stmt.expr, stmt.guard))
        bound = {*stmt.inames, *(name for red in sums for name in red.inames)}
        for part in (stmt, *sums):
            names = part.domain.get_var_names(isl.dim_type.param)
            found.update(name for name in names if name not in bound)
    return found - known


def _refuse_written_lengths(term: Term) -> None:
    """Refuse a kernel that writes the layout of a row whose length it reads."""
    lengths = term.lengths_read
    if not lengths:
        return
    from loopty.ir.flow import _bound_rows

    rows = _bound_rows(term)
    written = {stmt.assignee.array for stmt in term.stmts}
    for name in sorted(lengths):
        counts, row = rows[name]
        layout = {counts, term.offsets_of(counts)} & written
        if layout:
            raise TraceError(
                f"{term.name} reads the length of row {_shown(row)} of the ragged "
                f"family {counts} as a size, and writes "
                f"{' and '.join(sorted(layout))}, which lay that row out: the "
                "length would no longer be the one its loops run to. Write the "
                "layout in a kernel of its own, before this one"
            )
        # The length is computed again where it is read, from the row as the
        # arrays then hold it: `size = val.dom[p[i]].size; p[i] = 0` would
        # read the row p[i] chooses after the write, where Python read it
        # before.
        selectors = {access.array for access in accesses_in(row)} & written
        if selectors:
            raise TraceError(
                f"{term.name} reads the length of row {_shown(row)} of the ragged "
                f"family {counts} as a size, and writes "
                f"{' and '.join(sorted(selectors))}, which chooses that row: the "
                "length is computed where it is used, from what the row's index "
                "reads then. Write the index in a kernel of its own, before this "
                "one, or take the length of a row a loop variable names"
            )




def _run_every_path(
    tracer: Tracer,
    name: str,
    function: Any,
    arguments: Sequence[Any],
    result: SymArr | None,
    annotation: Any,
    kwarguments: Mapping[str, Any] = (),
) -> None:
    """Run the body once per path through its branches."""
    pending: list[list[bool]] = [[]]
    while pending:
        forced = pending.pop()
        if tracer.runs >= MAX_RUNS:
            raise TraceError(_paths_message(name, tracer))
        tracer.begin_run(forced)
        finished = False
        try:
            if result is None:
                value = function(*arguments, **dict(kwarguments))
                line = None
            else:
                value, line = _returning(function, arguments, kwarguments)
            _returned(tracer, name, function, value, result, line, annotation)
            if tracer.loops:
                # Every loop level is closed by its own iterator raising
                # StopIteration. A level still open once the body has
                # returned means that iterator was abandoned, which only a
                # 'break' or a 'return' inside the loop does.
                raise TraceError(
                    _abandoned_message([loop.iname for loop in tracer.loops])
                )
            finished = True
        except _EmptyPath:
            pass
        except TraceError as exc:
            if getattr(exc, "branch", None) is not None:
                raise
            path = tracer.path_text()
            if not path:
                raise
            refusal = TraceError(f"{exc} (on the branch where {path})")
            refusal.branch = path
            raise refusal from exc
        except SymbolicBoolError:
            raise
        except ValueError as exc:
            # numpy re-raises what a traced value's __bool__ raised, from its
            # own code (numpy.where(c, s, t)), as a ValueError of its own
            # ("setting an array element with a sequence"); the refusal is
            # the cause, and the message that says what to write.
            inner = exc.__cause__
            if not isinstance(inner, TraceError):
                path = tracer.path_text()
                if not path or _numbers_message(exc) is not None:
                    raise
                raise TraceError(_branch_message(name, exc, path)) from exc
            path = tracer.path_text()
            if not path or getattr(inner, "branch", None) is not None:
                raise inner from None
            refusal = TraceError(f"{inner} (on the branch where {path})")
            refusal.branch = path
            raise refusal from inner
        except Exception as exc:
            path = tracer.path_text()
            if not path or _numbers_message(exc) is not None:
                raise
            raise TraceError(_branch_message(name, exc, path)) from exc
        for position in range(len(forced), len(tracer.answers)):
            pending.append(
                [value for _index, value in tracer.answers[:position]]
                + [not tracer.answers[position][1]]
            )
        tracer.end_run(finished)


def _binders_of(tracer: Tracer) -> tuple[Binder, ...]:
    """The loops of the source the trace entered, as the term names them."""
    used: set[str] = set()
    summed: dict[str, Stmt] = {}
    for stmt in tracer.stmts:
        used.update(stmt.inames)
        for reduction in reductions_in(stmt.expr):
            for name in reduction.inames:
                used.add(name)
                summed.setdefault(name, stmt)
    out = list(
        dict.fromkeys(
            record for record in tracer.binder_records if record.name in used
        )
    )
    seen = {record.name for record in out}
    # a call's record follows those of the calls made inside it, so the
    # first call that lists a statement is the innermost it is in
    scopes: dict[str, tuple[str, ...]] = {}
    for call in tracer.calls:
        for stmt_id in call.statements:
            scopes.setdefault(stmt_id, (*call.within, call.label))
    for name, stmt in summed.items():
        if name not in seen:
            seen.add(name)
            out.append(
                Binder(name, name, stmt.where, sum=True, scope=scopes.get(stmt.id, ()))
            )
    return tuple(out)


def _fin_bound_of(sort: Any) -> Any:
    """The bound of a ``Fin`` sort, or ``0`` for any other, which names no size."""
    return sort.bound if isinstance(sort, FinType) else 0


def _returned(
    tracer: Tracer,
    name: str,
    function: Any,
    value: Any,
    result: SymArr | None,
    line: int | None,
    annotation: Any,
) -> None:
    """Record what a body returned: a rule's value, or nothing at all."""
    if tracer.loops:
        # A return inside a loop; refused by the caller of this, by the loop.
        return
    code = getattr(function, "__code__", None)
    file = os.path.basename(code.co_filename) if code is not None else "<kernel>"
    if result is None:
        if value is None:
            return
        declared = (
            ""
            if annotation is None
            else f", and what follows its -> is {_shown(annotation)}, a claim about "
            "its parameters"
        )
        raise TraceError(
            f"{name} returns {_shown(value)}{declared}. A kernel's results are "
            "what it writes into its parameters, and one that returns a value "
            "instead is a rule, which declares the sort of the value: "
            f"def {name}(...) -> Real:, and writes none of its parameters"
        )
    where = f"{file}:{line}" if line is not None else f"{file}"
    if value is None:
        raise TraceError(
            f"{name} is declared to return {_shown(result.type.dtype)}, and its "
            "body returns nothing: a rule returns its value, return reduce_sum(...) "
            "say. A kernel that writes its parameters declares no sort after ->"
        )
    if tracer.stmts:
        first = tracer.stmts[0]
        raise TraceError(
            f"{name} returns a value and writes "
            f"{_shown(_subscript(first.assignee.array, first.assignee.indices))} "
            f"at {first.where}. A rule, a kernel that returns its value, writes "
            "none of its parameters, so that a call of it is a value where it is "
            "made; return the value, or write it into a parameter and return "
            "nothing"
        )
    text = (
        statement_text(code.co_filename, line)
        if code is not None and line is not None
        else ""
    )
    result._store((0,), value, where, text)


# }}}
