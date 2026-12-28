"""Symbolic proxy arrays, domains, and trace-time arithmetic checks."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.trace import Tracer

import numpy as np
import pymbolic.primitives as prim
from lanky.terms import (
    Subscript,
    Var,
    structurally_equal,
)

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.arr import Arr
from loopty.ir.bytecode import (
    for_targets,
)
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.domain import Union
from loopty.ir.expr import (
    BITWISE_XOR_TYPES,
    EXPR_NODE_TYPES,
    LEFT_SHIFT_TYPES,
    RIGHT_SHIFT_TYPES,
    BitwiseOr,
)
from loopty.ir.flow import (
    NonAffine,
    expr_text,
)
from loopty.ir.library import refuse_library_operands
from loopty.ir.source import frame_statement_text
from loopty.ir.term import (
    Access,
    ArrType,
    ExplicitProduct,
    FiberSelector,
    Reduction,
    subtracted,
)
from loopty.ir.trace.messages import (
    TraceError,
    _domain_text,
    _location,
    _shown,
    _written,
    current_tracer,
)
from loopty.ir.trace.reductions import (
    _conversion_dtype,
    _extreme_kind,
    _index_tuple,
    _nodes,
    accesses_in,
    lower_reductions,
    update_exactness,
)


def _key_of(indices: Sequence[Any]) -> Any:
    """A subscript key as the body writes it: one index, or a tuple of them."""
    return indices[0] if len(indices) == 1 else tuple(indices)


def _exact_key(key: Any, tracer: Any) -> Any:
    """``key`` without the conversions of a called kernel's scalars it does not need."""
    if tracer is None:
        return key
    from loopty.ir.calls import exact_key

    return exact_key(key, tracer)


def _exact_guard(condition: Any, tracer: Any) -> Any:
    """A guard without the conversions of a called kernel's scalars it does not need."""
    from loopty.ir.calls import exact

    return exact(condition, tracer, truth=True)


def _subscript(name: str, indices: Sequence[Any]) -> Subscript:
    """Build ``name[i]`` or ``name[i, j]`` as a pymbolic subscript."""
    index = indices[0] if len(indices) == 1 else tuple(indices)
    return Subscript(Var(name), index)


class SymDom:
    """The symbolic iteration domain of one axis of a symbolic array."""

    __slots__ = ("array", "prefix")

    def __init__(self, array: SymArr, prefix: tuple[Any, ...] = ()) -> None:
        self.array = array
        self.prefix = prefix

    @property
    def pieces(self) -> int | None:
        """The number of pieces, when this is the first axis of a union."""
        domain = self.array.type.domain
        if isinstance(domain, Union) and not self.prefix:
            return len(domain.pieces)
        return None

    def constraints_for(self, var: Any) -> tuple[Any, ...]:
        """What else bounds a loop over this fiber with variable ``var``."""
        domain = self.array.type.domain
        if domain is None:
            return ()
        prefix = self._selected_prefix(var)
        if isinstance(domain, Union):
            return domain.pieces[prefix[0]].prefix_constraints(prefix[1:], var)
        return domain.prefix_constraints(prefix, var)

    def _selected_prefix(self, binder: Any = None) -> tuple[Any, ...]:
        """The same fiber, with every outside row represented by -1."""
        prefix = []
        for axis, index in enumerate(self.prefix):
            if isinstance(index, SUBSCRIPT_TYPES):
                table = self.array.tracer.reflections
                extent = self.array.axis_bound(axis, self.prefix)
                name = table.symbol(FiberSelector.at(index, extent))
                if binder is not None:
                    table.fibers.add((name, binder.name))
                index = Var(name)
            prefix.append(index)
        return tuple(prefix)

    @property
    def axis(self) -> int:
        """Which axis of the array this domain runs over."""
        return len(self.prefix)

    @property
    def bound(self) -> Any:
        """The exclusive upper bound of this axis, as a term."""
        prefix = self.prefix
        if self.array.type.domain is not None:
            prefix = self._selected_prefix()
        return self.array.axis_bound(self.axis, prefix)

    @property
    def size(self) -> Any:
        """The extent of this axis: a term here, an ``int`` on real data."""
        bound = self.array.axis_bound(self.axis, self.prefix)
        tracer = self.array.tracer
        return bound if tracer is None else tracer.row_length(bound)

    def __getitem__(self, index: Any) -> SymDom:
        """The fiber over ``index``: the domain of the next axis."""
        tracer = self.array.tracer
        where = _location(sys._getframe(1))
        tracer._check_scoped_live(self.array.name, where)
        index = _exact_key(index, tracer)
        tracer.refuse_length_row(
            lambda: f"{_domain_text(self)}[{_key_text(index)}]", index, where
        )
        if _whole_key(index):
            raise TraceError(
                f"{_domain_text(self)}[{_key_text(index)}] at "
                f"{where} takes a fiber over more than "
                "one point. A fiber is taken at one index, "
                f"{_domain_text(self)}[i]; to leave points of a domain out, "
                "iterate all of it and put the statements under "
                "'if condition:'"
            )
        if isinstance(index, tuple):
            if not index:
                raise TraceError(
                    f"{self.array.name}.dom[()] fixes no axis; a domain index "
                    "needs at least one entry"
                )
            fiber = self
            for part in index:
                fiber = fiber[part]
            return fiber
        rank = self.array.point_rank(self.prefix)
        if self.axis + 1 >= rank:
            raise TraceError(
                f"{self.array.name} has {rank} axes; there is no "
                f"axis {self.axis + 1} to take a fiber of"
            )
        if self.array.type.domain is not None:
            self.array.check_domain_index(
                self.axis, index, f"{_domain_text(self)}[{_key_text(index)}]"
            )
        return SymDom(self.array, (*self.prefix, index))

    def __iter__(self) -> Any:
        """One generic point, bound on the first ``next`` and not before."""
        self.array.tracer._check_scoped_live(
            self.array.name, _location(sys._getframe(1))
        )
        pieces = self.pieces
        if pieces is None:
            return _DomIterator(self)
        return _PieceIterator(self, pieces)

    def __reversed__(self) -> _DomIterator:
        """One generic point of a loop that runs from the last point to the first.

        The loop counts its steps ``k = 0, 1, ...`` as every loop does, and the body
        gets the index ``size - 1 - k``.
        """
        where = _location(sys._getframe(1))
        self.array.tracer._check_scoped_live(self.array.name, where)
        if self.array.type.domain is not None:
            raise TraceError(
                f"reversed({_domain_text(self)}) at {where}: {self.array.name} is "
                "an array over a domain with conditions, and a downward loop needs "
                "an axis with a size. Count up, and write the index in the body"
            )
        return _DomIterator(self, down=True)

    def __len__(self) -> int:
        """Refuse: the extent is symbolic, unless these are a union's pieces."""
        self.array.tracer._check_scoped_live(
            self.array.name, _location(sys._getframe(1))
        )
        pieces = self.pieces
        if pieces is not None:
            return pieces
        raise TraceError(
            f"the size of {self.array.name}.dom is symbolic while tracing; "
            "iterate it instead of asking for its length"
        )

    def __bool__(self) -> bool:
        """Refuse: emptiness of a symbolic domain is not a Python truth value."""
        raise TraceError(
            f"the truth value of {self.array.name}.dom is symbolic: a domain "
            "is not empty or full until the kernel runs. Iterate it, and put "
            "a condition on the points as 'if condition:' inside the loop"
        )

    def __repr__(self) -> str:
        return f"SymDom({self.array.name}, axis={self.axis})"


def _loop_targets(frame: Any) -> tuple[str, ...] | None:
    """The names the ``for`` running in ``frame`` binds, read off its bytecode."""
    try:
        return for_targets(frame.f_code, frame.f_lasti)
    except Exception:  # pragma: no cover - bytecode reading is best effort
        return None


def _tuple_loop_message(dom: SymDom, names: Sequence[str], where: str) -> str | None:
    """Why ``for box, a, b in R.dom`` cannot be the loops it names, or ``None``."""
    spelled = ", ".join(name or "(...)" for name in names)
    domain = _domain_text(dom)
    at = f" at {where}" if where else ""
    if not all(names):
        return (
            f"'for {spelled} in {domain}'{at} unpacks a point into something that "
            "is not a name; a loop nest in one line binds one name per loop, "
            f"'for box, a, b in {dom.array.name}.dom:'"
        )
    left = dom.array.point_rank(dom.prefix) - dom.axis
    if len(names) > left:
        return (
            f"'for {spelled} in {domain}'{at} binds {len(names)} names, and "
            f"{domain} runs over {left} axis{'' if left == 1 else 'es'} of "
            f"{dom.array.name}: one name per axis, outermost first"
        )
    return None


def _open_levels(
    tracer: Tracer, dom: SymDom, names: Sequence[str], owner: Any, frame: Any
) -> list[Var]:
    """Open the loops ``for box, a, b in R.dom`` binds, outermost first."""
    variables: list[Var] = []
    fiber = dom
    together = tuple(names)
    for name in names:
        if variables:
            fiber = fiber[variables[-1]]
        variables.append(
            tracer.enter_loop(
                fiber.bound,
                name,
                owner,
                frame,
                constraints=fiber.constraints_for,
                together=together,
            )
        )
    return variables


class _DomIterator:
    """The iterator of a symbolic domain: exactly one generic point."""

    __slots__ = ("dom", "done", "down", "levels", "loop")

    def __init__(self, dom: SymDom, down: bool = False) -> None:
        self.dom = dom
        self.down = down
        self.done = False
        self.loop = False
        self.levels = 1

    def __iter__(self) -> _DomIterator:
        return self

    def __next__(self) -> Any:
        from lanky.terms import current_trace

        if self.done:
            tracer = current_tracer()
            if self.loop:
                if tracer is not None:
                    frame = sys._getframe(1)
                    for _level in range(self.levels):
                        tracer.leave_loop(self, frame)
            elif tracer is not None:
                tracer.release(self)
            raise StopIteration
        self.done = True
        frame = sys._getframe(1)
        binder_trace = current_trace()
        if self.down and binder_trace is not None:
            raise TraceError(
                f"a sum at {_location(frame)} runs over "
                f"reversed({_domain_text(self.dom)}), and a sum has no direction: "
                f"write it over {_domain_text(self.dom)}"
            )
        if binder_trace is not None:
            # lanky is driving a generator expression: this is a reduction
            # binder, and lanky names it after the source's loop target.
            names = _loop_targets(frame)
            if names is not None and len(names) > 1:
                spelled = ", ".join(names)
                raise TraceError(
                    f"a sum at {_location(frame)} binds {spelled} in one for "
                    "clause, and a sum binds one name per clause: write "
                    f"reduce_sum(... for {names[0]} in {_domain_text(self.dom)} "
                    f"for {names[1]} in ...), one clause per axis"
                )
            tracer = current_tracer()
            if tracer is None:
                return binder_trace.bind(self.dom)
            return tracer.bind(self, binder_trace, self.dom, _location(frame))
        tracer = current_tracer()
        if tracer is None:
            raise TraceError(
                f"cannot iterate {self.dom!r} outside a trace; under plain "
                "python a kernel iterates a real array's .dom"
            )
        caller = frame.f_code.co_name
        if caller in ("<genexpr>", "<listcomp>", "<setcomp>", "<dictcomp>"):
            raise TraceError(
                f"a comprehension over {self.dom!r} is being driven by Python "
                "itself, which cannot see the reduced domain; write "
                "loopty.reduce_sum(... for j in arr.dom[r]) so that the "
                "reduction and its domain are recorded"
            )
        self.loop = True
        names = _loop_targets(frame)
        if self.down:
            if names is not None and len(names) > 1:
                raise TraceError(
                    f"'for {', '.join(names)} in reversed({_domain_text(self.dom)})' "
                    f"at {_location(frame)} binds {len(names)} names, and a downward "
                    "loop runs over one axis: write one loop per axis"
                )
            step = tracer.enter_loop(
                self.dom.bound, names[0] if names else None, self, frame
            )
            return self.dom.size - 1 - step
        if names is not None and len(names) > 1:
            refused = _tuple_loop_message(self.dom, names, _location(frame))
            if refused is not None:
                raise TraceError(refused)
            self.levels = len(names)
            return tuple(_open_levels(tracer, self.dom, names, self, frame))
        hint = names[0] if names else None
        return tracer.enter_loop(
            self.dom.bound,
            hint or None,
            self,
            frame,
            constraints=self.dom.constraints_for,
        )


class _PieceIterator:
    """The pieces of a union, walked: ``0``, ``1``, ... as a ``range`` walks them."""

    __slots__ = ("dom", "left", "names", "open")

    def __init__(self, dom: SymDom, pieces: int) -> None:
        self.dom = dom
        self.left = iter(range(pieces))
        self.names: tuple[str, ...] | None = None
        self.open = 0

    def __iter__(self) -> _PieceIterator:
        return self

    def __next__(self) -> Any:
        from lanky.terms import current_trace

        if current_trace() is not None:
            name = self.dom.array.name
            raise TraceError(
                f"a reduction over the pieces of {name}, {_domain_text(self.dom)}, "
                "adds pieces whose points are different domains, and one "
                "reduction has one domain. Reduce over each piece and add the "
                f"results: reduce_sum(... for i in {name}.dom[0]) + "
                f"reduce_sum(... for i in {name}.dom[1])"
            )
        frame = sys._getframe(1)
        tracer = current_tracer()
        if self.names is None:
            names = _loop_targets(frame) or ("",)
            self.names = names if len(names) > 1 else ()
            if self.names:
                refused = _tuple_loop_message(self.dom, self.names, _location(frame))
                if refused is not None:
                    raise TraceError(refused)
        if tracer is not None:
            for _level in range(self.open):
                tracer.leave_loop(self, frame)
        self.open = 0
        piece = next(self.left)
        if not self.names or tracer is None:
            return piece
        inner = _open_levels(tracer, self.dom[piece], self.names[1:], self, frame)
        self.open = len(inner)
        return (piece, *inner)


class SymArr:
    """A symbolic array: the proxy a kernel body sees while it is traced."""

    def __init__(self, name: str, arrtype: ArrType, tracer: Tracer) -> None:
        self.name = name
        self.type = arrtype
        self.tracer = tracer

    @property
    def ndim(self) -> int:
        """Number of index axes."""
        return self.type.ndim

    @property
    def shape(self) -> tuple[Any, ...]:
        """The length of each axis of a dense array, as numpy spells it."""
        self.tracer._check_scoped_live(self.name, _location(sys._getframe(1)))
        if self.type.domain is not None or any(self.type.ragged):
            raise TraceError(
                f"{self.name}.shape: only a dense array has a shape. Write "
                f"{self.name}.dom[i].size for the length of one row"
            )
        return tuple(self.type.axes)

    def _loopty_zeros_like(self, frame: Any, dtype: Any = None) -> SymArr:
        if self.type.domain is not None or any(self.type.ragged):
            raise TraceError("kernel-local Arr.zeros_like needs a dense array")
        return self.tracer.temporary(self.type.axes, dtype, frame, like=self)

    def point_rank(self, prefix: Sequence[Any]) -> int:
        """The axes available after choosing a union piece."""
        domain = self.type.domain
        return domain.axes_at(prefix) if isinstance(domain, Union) else self.ndim

    def axis_bound(self, axis: int, prefix: Sequence[Any] = ()) -> Any:
        """The exclusive bound of ``axis``, given the indices of the axes before it."""
        domain = self.type.domain
        if isinstance(domain, Union):
            if axis == 0:
                return len(domain.pieces)
            return domain.pieces[prefix[0]].axis_bound(tuple(prefix[1:axis]))
        if domain is not None:
            return domain.axis_bound(tuple(prefix[:axis]))
        size = self.type.axes[axis]
        if not self.type.ragged[axis]:
            return size
        counts = size.name if isinstance(size, VAR_TYPES) else str(size)
        row = prefix[axis - 1] if axis >= 1 and len(prefix) >= axis else 0
        return Subscript(Var(counts), row)

    @property
    def dom(self) -> SymDom:
        """The iteration domain of the outer axis."""
        self.tracer._check_scoped_live(self.name, _location(sys._getframe(1)))
        return SymDom(self, ())

    def check_domain_index(self, axis: int, index: Any, spelled: str) -> None:
        """Refuse an index of a polyhedral domain's axis that tracing cannot keep."""
        domain = self.type.domain
        if isinstance(domain, Union) and axis == 0:
            if not isinstance(index, int | np.integer) or isinstance(
                index, bool | np.bool_
            ):
                raise TraceError(
                    f"{spelled} chooses a piece of {self.name} by {_shown(index)}, "
                    f"and a piece of the union {domain} is chosen by a Python "
                    f"integer: iterate them with 'for p in {self.name}.dom', or "
                    "write the piece's number"
                )
            if not 0 <= int(index) < len(domain.pieces):
                raise TraceError(
                    f"{spelled} chooses piece {int(index)} of {self.name}, and "
                    f"the union {domain} has {len(domain.pieces)} pieces"
                )
            return
        if isinstance(index, SUBSCRIPT_TYPES) and isinstance(
            index.aggregate, VAR_TYPES
        ):
            from loopty.ir.contract import compiled_storage, truth_sort

            source = self.tracer.array_types.get(index.aggregate.name)
            if source is not None and not truth_sort(source.dtype):
                dtype = compiled_storage(source.dtype)
                if dtype is not None and dtype.kind in "iu":
                    return
        try:
            expr_text(index, None, None)
        except (NonAffine, TypeError):
            raise TraceError(
                f"{spelled} indexes the domain of {self.name} by {_shown(index)}, "
                "which is not quasi-affine, so the point it names is not one isl "
                f"can compare with {domain}. Index an array over a domain by "
                "loop variables, affine expressions of them and the sizes, or "
                "a cell of an integer array"
            ) from None

    def _check_domain_key(self, key: Any, where: str, write: bool) -> None:
        """Refuse a subscript of an array over a domain that names no point."""
        indices = _index_tuple(key)
        spelled = f"{self.name}[{_key_text(key)}]" + (" = ..." if write else "")
        if not indices:
            rank = self.ndim
        else:
            if isinstance(self.type.domain, Union):
                self.check_domain_index(0, indices[0], f"{spelled} at {where}")
            rank = self.point_rank(indices)
        if len(indices) != rank:
            raise TraceError(
                f"{spelled} at {where} gives {len(indices)} indices, and a point "
                f"of {self.type.domain}, the domain of {self.name}, has {rank}"
            )
        for axis, index in enumerate(indices):
            self.check_domain_index(axis, index, f"{spelled} at {where}")

    def __getitem__(self, key: Any) -> Any:
        """Read: build the index expression ``name[...]``, or a view."""
        where = _location(sys._getframe(1))
        self.tracer._check_scoped_live(self.name, where)
        key = _exact_key(key, self.tracer)
        view = self._view_of(key, where)
        if view is not None:
            return view
        self._refuse_whole(key, where, write=False)
        return self._read(_index_tuple(key), where)

    def _view_of(self, key: Any, where: str) -> SymArr | None:
        """The view ``key`` names, or ``None`` when it names one cell or is refused."""
        parts = _index_tuple(key)
        if len(parts) == 1 and isinstance(parts[0], SymArr):
            if self.type.domain is not None:
                return None
            return _GatherView(self, parts[0], where)
        if _whole_key(key) or not 0 < len(parts) < self.point_rank(parts):
            return None
        return _RowView(self, parts, where)

    def _read(self, indices: tuple[Any, ...], where: str) -> Any:
        """The read of the cell at ``indices``, every axis given."""
        self.tracer.refuse_length_index(self.name, indices, where)
        if self.type.domain is not None:
            self._check_domain_key(_key_of(indices), where, write=False)
            if isinstance(self.type.domain, Union):
                indices = self.type.domain.padded(indices)
        return self.tracer.read_cell(_subscript(self.name, indices), where)

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write: record a statement at the caller's file and line."""
        frame = sys._getframe(1)
        where = _location(frame)
        self.tracer._check_scoped_live(self.name, where)
        key = _exact_key(key, self.tracer)
        self._refuse_whole(key, where, write=True)
        self._store(_index_tuple(key), value, where, frame_statement_text(frame))

    def _atomic_update(self, key: Any, op: str, value: Any, frame: Any) -> None:
        """Record an ``atomic_min`` / ``atomic_max`` / ``atomic_or`` update."""
        from lanky.terms import Extremum

        from loopty.ir.contract import native_storage

        where = _location(frame)
        self.tracer._check_scoped_live(self.name, where)
        storage = native_storage(self.type.dtype)
        allowed = (
            ("int32", "int64")
            if op == "or"
            else ("int32", "int64", "float32", "float64")
        )
        if storage is None or storage.name not in allowed:
            raise TraceError(
                f"atomic_{op} at {where} does not support {self.name} of dtype "
                f"{storage or self.type.dtype}; supported dtypes: "
                f"{', '.join(allowed)}"
            )
        if isinstance(value, bool | np.bool_ | complex | np.complexfloating):
            raise TraceError(
                f"atomic_{op} at {where} does not support {type(value).__name__} values"
            )
        if op == "or" and isinstance(value, float | np.floating):
            raise TraceError(
                f"atomic_or at {where} requires an integer value, got "
                f"{type(value).__name__}"
            )
        if op in ("min", "max"):
            val_kind = _extreme_kind(value, self.tracer)
            if val_kind in ("b", "c"):
                given = "truth values" if val_kind == "b" else "complex numbers"
                raise TraceError(
                    f"atomic_{op} at {where} does not support {given}"
                )
        key = _exact_key(key, self.tracer)
        self._refuse_whole(key, where, write=True)
        indices = _index_tuple(key)
        cell_indices = indices
        if self.type.domain is not None:
            self._check_domain_key(_key_of(indices), where, write=False)
            if isinstance(self.type.domain, Union):
                cell_indices = self.type.domain.padded(indices)
        cell = self.tracer.read_cell(_subscript(self.name, cell_indices), where)
        if op in ("min", "max"):
            expr: Any = Extremum(op, (cell, value))
        elif op == "or":
            expr = BitwiseOr((cell, value))
        else:
            raise TraceError(f"unknown atomic operation {op!r}")
        self._store(indices, expr, where, frame_statement_text(frame))

    def _store(
        self, indices: tuple[Any, ...], value: Any, where: str, text: str = ""
    ) -> None:
        """Record the statement that writes ``value`` into the cell at ``indices``."""
        self.tracer.refuse_length_index(self.name, indices, where)
        key = _key_of(indices)
        if self.type.domain is not None:
            self._check_domain_key(key, where, write=True)
            if isinstance(self.type.domain, Union):
                indices = self.type.domain.padded(indices)
        self._refuse_many_values(key, value, where)
        tracer = self.tracer
        if tracer.inlining and tracer.open_binders:
            label = tracer.inlining[-1][0]
            raise TraceError(
                f"{self.name}[{_key_text(key)}] = ... at {where}, in the kernel "
                f"called as {label}, writes an array inside a sum of the kernel "
                "that called it, and a sum adds values: it has no statements of "
                "its own to run. Call a kernel that writes its arguments as a "
                "statement, outside reduce_sum(...), or have it return the value "
                "it computes"
            )
        expr = lower_reductions(value, tracer, where=where)
        self._refuse_untruthful(key, value, where)
        sorts = {**tracer.params, **tracer.array_types}
        _refuse_bitwise(indices, sorts, where)
        _refuse_bitwise(expr, sorts, where, truth=_holds_truth(self.type.dtype))
        _refuse_arithmetic((indices, expr), sorts, where)
        _refuse_unheld_store(self, expr, where)
        assignee = Access(self.name, indices)
        kind = "accumulate" if _reads_assignee(expr, assignee) else "assign"
        exactness = (
            update_exactness(expr, assignee, tracer.guard(), tracer)
            if kind == "accumulate"
            else None
        )
        tracer.record(
            assignee,
            expr,
            kind,
            where,
            source=value,
            exactness=exactness,
            text=text,
        )

    def _refuse_many_values(self, key: Any, value: Any, where: str) -> None:
        """Refuse a store of many values into one cell."""
        cell = f"{self.name}[{_key_text(key)}]"
        if isinstance(value, SymArr):
            raise TraceError(
                _whole_array_message(
                    value,
                    f"{cell} = {value.name}",
                    where,
                    write=False,
                    why=f"stores every cell of it into one cell of {self.name}",
                )
            )
        natively = self._many_values_natively(value)
        if isinstance(value, SymDom):
            text = _domain_text(value)
            raise TraceError(
                f"{cell} = {text} at {where} stores the domain {text}, every "
                f"index of it, into one cell of {self.name}, and {natively}. "
                f"Iterate the domain and store one index in each cell: for j "
                f"in {text}: ... j ..."
            )
        if isinstance(value, Iterator):
            raise TraceError(
                f"{cell} = {_shown(value)} at {where} stores a generator into "
                f"one cell of {self.name}, and {natively}. A generator of terms "
                "is a sum when reduce_sum(...) is around it; otherwise store "
                "one value in each cell"
            )
        if isinstance(value, Arr | list | tuple | set | frozenset | dict) or (
            isinstance(value, np.ndarray) and value.ndim > 0
        ):
            if isinstance(value, Arr):
                what = "an array, every cell of it,"
            elif isinstance(value, set | frozenset | dict):
                what = "a collection of values"
            else:
                what = "a sequence of values"
            raise TraceError(
                f"{cell} = {_shown(value)} at {where} stores {what} into one "
                f"cell of {self.name}, and {natively}. A statement stores one "
                "value in each cell: store each value in a cell of its own, or "
                "index the one you meant"
            )

    def _many_values_natively(self, value: Any) -> str:
        """What the native run does with ``value`` stored into one cell."""
        from loopty.ir.contract import truth_sort

        many = isinstance(value, np.ndarray) and value.size > 1
        if truth_sort(self.type.dtype) and not many:
            return (
                f"natively numpy stores into {self.name}, an array of "
                f"{self.type.dtype}, the truth value of the whole ([False] is "
                "True), which is no value of one cell"
            )
        return "natively numpy refuses it"

    def _refuse_untruthful(self, key: Any, value: Any, where: str) -> None:
        """Refuse a store into an array of ``Bool`` of what is not a truth value."""
        from loopty.ir.contract import truth_sort

        if not truth_sort(self.type.dtype):
            return
        judged = EXPR_NODE_TYPES | int | float | complex | np.generic
        if not isinstance(value, judged):
            # A whole array, a container: refused for what it is elsewhere.
            return
        sorts = {**self.tracer.params, **self.tracer.array_types}
        if _truth_valued(value, sorts):
            return
        cell = f"{self.name}[{_key_text(key)}]"
        shown = _shown(value)
        operand = _untruthful_operand(value, sorts)
        if isinstance(value, int | float | complex | np.number):
            fix = f"Store {bool(value)}, the truth value numpy makes of {shown}"
        elif operand is not None:
            fix = (
                f"It is a connective, and its operand {_shown(operand)} is not a "
                "truth value: the trace reads '&', '|' and '~' as 'and', 'or' "
                "and 'not', and natively they are bitwise on an integer. Make "
                f"every operand a truth value ({_compared(_shown(operand))}), "
                "or write a bitwise operation as arithmetic (k % 2 != 0 for the "
                "low bit of an integer k)"
            )
        else:
            fix = (
                f"Store a truth value: a comparison such as {cell} = "
                f"{_compared(shown)}, a connective of truth values (&, |, ~), "
                f"a read of an array of {self.type.dtype}, or True or False"
            )
        raise TraceError(
            f"{cell} = {shown} at {where} stores a value that is not a truth "
            f"value into {self.name}, whose elements are {self.type.dtype}. "
            f"Natively {self.name} is a numpy bool array, which stores any value "
            "that is not zero as True, and compiled it is an array of bytes, "
            "into which C converts a number as it is: 0.5 becomes 0 and 2.0 "
            f"becomes 2. So the two runs would store different things. {fix}"
        )

    def _refuse_whole(self, key: Any, where: str, write: bool) -> None:
        """Refuse a subscript that names more than one cell."""
        spelled = f"{self.name}[{_key_text(key)}]" + (" = ..." if write else "")
        if _whole_key(key):
            raise TraceError(_whole_array_message(self, spelled, where, write))
        parts = _index_tuple(key)
        given, rank = len(parts), self.point_rank(parts)
        if given < rank:
            raise TraceError(
                _whole_array_message(
                    self,
                    spelled,
                    where,
                    write,
                    why=(
                        f"gives {given} of the {rank} indices of "
                        f"{self.name}, so it names every cell that has them"
                    ),
                )
            )

    def __iter__(self) -> Any:
        """Refuse: iterating an array walks its cells, a whole-array operation."""
        raise TraceError(
            _whole_array_message(
                self,
                f"iterating {self.name} itself",
                _location(sys._getframe(1)),
                write=False,
            )
        )

    def numpy(self) -> Any:
        """Refuse: a symbolic array has no storage to hand over."""
        raise TraceError(
            _whole_array_message(
                self,
                f"{self.name}.numpy()",
                _location(sys._getframe(1)),
                write=False,
                why="asks for the storage of the array, and a traced array has none",
            )
        )

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse: numpy cannot hold a symbolic array."""
        raise TraceError(
            _whole_array_message(self, f"converting {self.name} to numpy", "", False)
        )

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any):
        """Refuse: a numpy ufunc of an array is an operation on all its cells."""
        name = getattr(ufunc, "__name__", "a ufunc")
        raise TraceError(
            _whole_array_message(self, f"numpy.{name} of {self.name}", "", False)
        )

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any):
        """Refuse: a numpy function of an array is an operation on all its cells."""
        name = getattr(func, "__name__", "a function")
        raise TraceError(
            _whole_array_message(self, f"numpy.{name} of {self.name}", "", False)
        )

    def __len__(self) -> int:
        """Refuse: the size is symbolic; iterate ``.dom``."""
        raise TraceError(
            f"len({self.name}) is symbolic while tracing; iterate {self.name}.dom"
        )

    def __bool__(self) -> bool:
        """Refuse: an array is not a truth value."""
        raise TraceError(
            f"the truth value of the symbolic array {self.name} is undefined"
        )

    def __repr__(self) -> str:
        return f"SymArr({self.name}: {self.type})"


class _RowView(SymArr):
    """``A[i]``: the cells of an array of the trace with its leading axes fixed."""

    def __init__(self, base: SymArr, prefix: tuple[Any, ...], where: str) -> None:
        if isinstance(base, _RowView):
            # a row of a row is a row of the array: T[e][a] is T[e, a]
            prefix = (*base.prefix, *prefix)
            base = base.base
        name = f"{base.name}[{_key_text(_key_of(prefix))}]"
        if base.tracer is not None:
            base.tracer.refuse_length_row(lambda: name, prefix, where)
        domain = base.type.domain
        if domain is None:
            rest = base.ndim - len(prefix)
            axes = tuple(base.axis_bound(len(prefix) + k, prefix) for k in range(rest))
            typ = ArrType(axes=axes, dtype=base.type.dtype, ragged=(False,) * rest)
        else:
            for axis, index in enumerate(prefix):
                base.check_domain_index(axis, index, f"{name} at {where}")
            if isinstance(domain, Union):
                fiber = domain.pieces[prefix[0]].fiber_domain(prefix[1:])
            else:
                fiber = domain.fiber_domain(prefix)
            typ = ArrType(axes=(), dtype=base.type.dtype, ragged=(), domain=fiber)
        super().__init__(name, typ, base.tracer)
        self.base = base
        self.prefix = tuple(prefix)
        self.where = where

    def _read(self, indices: tuple[Any, ...], where: str) -> Any:
        return self.base._read((*self.prefix, *indices), where)

    def _store(
        self, indices: tuple[Any, ...], value: Any, where: str, text: str = ""
    ) -> None:
        if self.base.name in self.tracer.tables:
            raise TraceError(
                f"{self.name}[{_key_text(_key_of(indices))}] = ... at {where} "
                f"writes a row of {self.base.name}, a constant table: its values "
                "are part of the kernel's code, and nothing writes them. Pass an "
                "array the called kernel may write instead"
            )
        self.base._store((*self.prefix, *indices), value, where, text)


class _GatherView(SymArr):
    """``u[cell[c]]``: the cells of an array an array of indices picks."""

    def __init__(self, source: SymArr, index: SymArr, where: str) -> None:
        from loopty.ir.contract import integral_sort

        if any(source.type.ragged):
            raise TraceError(
                f"{source.name}[{index.name}] at {where} gathers rows of the ragged "
                f"array {source.name}, which have lengths of their own; gather "
                "from a dense array, or pass the array and the indices"
            )
        if not integral_sort(index.type.dtype):
            raise TraceError(
                f"{source.name}[{index.name}] at {where} indexes {source.name} by "
                f"the elements of {index.name}, which are {index.type.dtype} and "
                "not integers; an index array holds Fin[n], Nat or Int elements"
            )
        tail = tuple(source.type.axes[1:])
        super().__init__(
            f"{source.name}[{index.name}]",
            ArrType(
                axes=(*index.type.axes, *tail),
                dtype=source.type.dtype,
                ragged=(*index.type.ragged, *(False,) * len(tail)),
            ),
            source.tracer,
        )
        self.source = source
        self.index = index
        self.where = where

    def axis_bound(self, axis: int, prefix: Sequence[Any] = ()) -> Any:
        if axis < self.index.ndim:
            return self.index.axis_bound(axis, prefix)
        return self.type.axes[axis]

    def _view_of(self, key: Any, where: str) -> SymArr | None:
        """A part of the gathered cells: ``u[cell][c]`` is ``u[cell[c]]``."""
        parts = _index_tuple(key)
        if (
            not _whole_key(key)
            and 0 < len(parts) < self.index.ndim
            and not any(isinstance(part, SymArr) for part in parts)
        ):
            return _GatherView(self.source, _RowView(self.index, parts, where), where)
        return super()._view_of(key, where)

    def _read(self, indices: tuple[Any, ...], where: str) -> Any:
        depth = self.index.ndim
        picked = self.index._read(tuple(indices[:depth]), where)
        return self.source._read((picked, *indices[depth:]), where)

    def _store(
        self, indices: tuple[Any, ...], value: Any, where: str, text: str = ""
    ) -> None:
        raise TraceError(
            f"{self.name}[{_key_text(_key_of(indices))}] = ... at {where} writes "
            f"the cells {self.name} gathers, and natively {self.name} is a copy "
            f"of them, so the write would be lost there and kept compiled. Pass "
            f"{self.source.name} and the indices, and write "
            f"{self.source.name}[...] where the indices say"
        )


#: The index names a message spells a loop nest with, one per axis.
_INDEX_NAMES = ("i", "j", "k", "l")


def _whole_key(key: Any) -> bool:
    """Whether a subscript key names more than one cell per index."""
    parts = key if isinstance(key, tuple) else (key,)
    many = slice | list | np.ndarray | SymArr | SymDom
    return any(part is Ellipsis or isinstance(part, many) for part in parts)


def _holds_truth(sort: Any) -> bool:
    """Whether the native run holds a value of ``sort`` as a numpy bool."""
    from loopty.ir.contract import native_storage

    return native_storage(sort) == np.dtype(np.bool_)


def _truth_valued(value: Any, params: Mapping[str, Any]) -> bool:
    """Whether a value stored into an array of truth values is one in both runs."""
    from lanky.terms import PropositionMixin

    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        return all(_truth_valued(child, params) for child in value.children)
    if isinstance(value, LOGICAL_NOT_TYPES):
        return _truth_valued(value.child, params)
    if isinstance(value, COMPARISON_TYPES | PropositionMixin):
        return True
    if (
        isinstance(value, CALL_TYPES)
        and isinstance(value.function, VAR_TYPES)
        and value.function.name == "isfinite"
    ):
        return True
    if isinstance(value, SUBSCRIPT_TYPES) and isinstance(value.aggregate, VAR_TYPES):
        typ = params.get(value.aggregate.name)
        return isinstance(typ, ArrType) and _holds_truth(typ.dtype)
    if isinstance(value, VAR_TYPES):
        sort = params.get(value.name)
        return sort is not None and not isinstance(sort, ArrType) and _holds_truth(sort)
    return False


def _untruthful_operand(value: Any, params: Mapping[str, Any]) -> Any:
    """The first operand of a connective that is not a truth value, or ``None``."""
    if isinstance(value, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        children: tuple[Any, ...] = tuple(value.children)
    elif isinstance(value, LOGICAL_NOT_TYPES):
        children = (value.child,)
    else:
        return None
    for child in children:
        if _truth_valued(child, params):
            continue
        inner = _untruthful_operand(child, params)
        return child if inner is None else inner
    return None


def _connectives(expr: Any) -> Iterator[Any]:
    """Every ``and``, ``or`` and ``not`` in an expression, outermost first."""
    if isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES | LOGICAL_NOT_TYPES):
        yield expr
    if isinstance(expr, Reduction):
        yield from _connectives(expr.body)
    elif isinstance(expr, Access):
        yield from _connectives(expr.indices)
    elif isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            yield from _connectives(arg)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _connectives(item)


def _numpy_valued(expr: Any, params: Mapping[str, Any]) -> bool:
    """Whether the native run computes ``expr`` as a numpy scalar, whatever the call."""
    from loopty.ir.contract import native_storage

    if isinstance(expr, np.generic):
        return True
    if isinstance(expr, Access):
        return isinstance(params.get(expr.array), ArrType)
    if isinstance(expr, SUBSCRIPT_TYPES):
        aggregate = expr.aggregate
        return isinstance(aggregate, VAR_TYPES) and isinstance(
            params.get(aggregate.name), ArrType
        )
    if isinstance(expr, VAR_TYPES):
        sort = params.get(expr.name)
        return (
            sort is not None
            and not isinstance(sort, ArrType)
            and native_storage(sort) is not None
        )
    if isinstance(
        expr,
        ADD_TYPES
        | PRODUCT_TYPES
        | BITWISE_XOR_TYPES
        | LOGICAL_AND_TYPES
        | LOGICAL_OR_TYPES,
    ):
        operands: tuple[Any, ...] = tuple(expr.children)
    elif isinstance(expr, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        operands = (expr.numerator, expr.denominator)
    elif isinstance(expr, POWER_TYPES):
        operands = (expr.base, expr.exponent)
    elif isinstance(expr, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        operands = (expr.shiftee, expr.shift)
    elif isinstance(expr, COMPARISON_TYPES):
        operands = (expr.left, expr.right)
    elif isinstance(expr, LOGICAL_NOT_TYPES):
        operands = (expr.child,)
    else:
        return False
    return any(_numpy_valued(operand, params) for operand in operands)


def _python_nots(expr: Any, params: Mapping[str, Any], truth: bool) -> Iterator[Any]:
    """Every ``~`` of a Python bool whose integer the native run computes with."""
    if isinstance(expr, LOGICAL_NOT_TYPES):
        child = expr.child
        if (
            not truth
            and _truth_valued(child, params)
            and not _numpy_valued(child, params)
        ):
            yield expr
        yield from _python_nots(child, params, truth)
    elif isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        for child in expr.children:
            yield from _python_nots(child, params, truth)
    elif isinstance(expr, Reduction):
        yield from _python_nots(expr.body, params, False)
    elif isinstance(expr, Access):
        yield from _python_nots(expr.indices, params, False)
    elif isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            yield from _python_nots(arg, params, False)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _python_nots(item, params, truth)


#: The comparison that is the complement of each, for the fix a message names.
_COMPLEMENT = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "==": "!=", "!=": "=="}


def _refuse_bitwise(
    expr: Any, params: Mapping[str, Any], where: str, truth: bool = False
) -> None:
    """Refuse a connective with an operand that is not a truth value, wherever it is."""
    for node in _connectives(expr):
        operand = _untruthful_operand(node, params)
        if operand is None:
            continue
        shown = _shown(operand)
        raise TraceError(
            f"{_shown(node)} at {where} is a connective, and its operand {shown} "
            "is not a truth value. The trace reads '&', '|' and '~' as 'and', "
            "'or' and 'not', and the compiled kernel computes them so, while "
            "natively they are bitwise on an integer: 2 & 1 is 0 natively and "
            "true compiled, so the two runs would compute different things. Make "
            f"every operand a truth value ({_compared(shown)}), or write a "
            "bitwise operation as the arithmetic it is (k % 2 for k & 1, the "
            "low bit of an integer k)"
        )
    for node in _python_nots(expr, params, truth):
        child = node.child
        complement = "'i <= 0' for '~(i > 0)'"
        if isinstance(child, COMPARISON_TYPES) and child.operator in _COMPLEMENT:
            spelled = (
                f"{_shown(child.left)} {_COMPLEMENT[child.operator]} "
                f"{_shown(child.right)}"
            )
            complement = f"'{spelled}' for '~({_shown(child)})'"
        raise TraceError(
            f"{_shown(node)} at {where} is '~' of a truth value the native run "
            "computes as a Python bool, on which '~' is bitwise: ~True is -2 and "
            "~False is -1, while the trace reads it as 'not' and the compiled "
            "kernel computes 0 or 1, so the two runs would compute different "
            f"things with it. Write the complement as a comparison ({complement}, "
            "and '(i <= 0) | (i >= n)' for '~((i > 0) & (i < n))'), or, in an "
            "if, Python's 'not' for '~'"
        )


#: The bitwise operations, as written. A node is pymbolic's, or lanky's
#: subclass of it, which lanky builds so that a comparison of one is a
#: proposition.
_BITWISE: dict[Any, str] = {
    BITWISE_XOR_TYPES: "^",
    LEFT_SHIFT_TYPES: "<<",
    RIGHT_SHIFT_TYPES: ">>",
}


def _bitwise_symbol(node: Any) -> str:
    """How a bitwise node of :data:`_BITWISE`, or a subclass of one, is written."""
    return next(symbol for kind, symbol in _BITWISE.items() if isinstance(node, kind))


#: The width the compiled run shifts a Python int in: a loop variable, a size
#: or a literal is computed in 64 bits there (:mod:`loopty.ir.promotion`).
_SHIFT_WIDTH = 64


def _all_kinds(native: Any, kinds: str) -> bool:
    """Whether every sample of a native type is a numpy or Python value of ``kinds``."""
    if not native:
        return False
    return all(np.asarray(sample).dtype.kind in kinds for sample in native)


def _numpy_integer(native: Any) -> bool:
    """Whether some sample of a native type is a numpy integer or bool."""
    return bool(native) and any(
        isinstance(sample, np.integer | np.bool_) for sample in native
    )


def _refuse_arithmetic(expr: Any, params: Mapping[str, Any], where: str) -> None:
    """Refuse arithmetic the two runs compute differently, naming what to write."""
    from loopty.ir.promotion import Promotion

    promotion = Promotion.of_sorts(params)
    differences: set[int] = set()
    for node in _nodes(expr):
        if isinstance(node, ADD_TYPES):
            _refuse_truth_sum(node, promotion, where)
            _refuse_subtracted_truth(node, where)
            differences.update(
                id(child)
                for position, child in enumerate(node.children)
                if subtracted(node, position)
            )
        elif isinstance(node, PRODUCT_TYPES):
            if id(node) not in differences:
                _refuse_truth_negation(node, promotion, where)
        elif isinstance(node, POWER_TYPES):
            _refuse_negative_power(node, promotion, where)
        elif isinstance(node, tuple(_BITWISE)):
            _refuse_bitwise_of_reals(node, promotion, where)
            _refuse_bitwise_of_mixed_signs(node, promotion, where)
            _refuse_python_shift(node, promotion, where)
        elif isinstance(node, FLOORDIV_TYPES | REMAINDER_TYPES):
            _refuse_complex_division(node, promotion, where)
            _refuse_division_by_zero(node, promotion, where)
        elif isinstance(node, QUOTIENT_TYPES):
            _refuse_division_by_zero(node, promotion, where)
        elif isinstance(node, CALL_TYPES):
            _refuse_math_domain(node, promotion, where)
            _refuse_cast_sorts(node, promotion, where)
            _refuse_integer_power_sorts(node, promotion, where)
            refuse_library_operands(node, promotion, where)
        _refuse_unheld_literal(node, promotion, where)
    _refuse_untyped_literals(expr, promotion, where)


def _refuse_math_domain(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse a function of :mod:`loopty.math` numpy computes in half precision."""
    from loopty.ir.promotion import MATH_FUNCTIONS, _one_dtype
    from loopty.math import _PUBLIC_NAME

    function = node.function
    if not isinstance(function, VAR_TYPES) or function.name not in MATH_FUNCTIONS:
        return
    if len(node.parameters) not in (1, 2):
        return
    name = _PUBLIC_NAME.get(function.name, function.name)
    operand_types = [_one_dtype(promotion.types(p)[0]) for p in node.parameters]
    operands = [_written(p) for p in node.parameters]
    shown = f"{name}({', '.join(operands)})"
    if function.name in (
        "bit_and",
        "bit_or",
        "bit_xor",
        "lshift",
        "rshift",
        "popcount",
        "popcount32",
        "popcount64",
        "clz",
        "clz32",
        "clz64",
        "from_bf16",
    ):
        for operand, param, dtype in zip(
            operands, node.parameters, operand_types, strict=True
        ):
            _, compiled = promotion.types(param)
            effective = dtype if dtype is not None else compiled
            if effective is not None and effective.kind not in "iu":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} requires integer "
                    f"operands, not {effective} ({operand})"
                )
        if function.name in ("bit_and", "bit_or", "bit_xor", "lshift", "rshift"):
            samples = [
                sample
                for param in node.parameters
                for sample in promotion.types(param)[0] or ()
                if isinstance(sample, np.integer)
            ]
            unsigned64 = [
                sample
                for sample in samples
                if isinstance(sample, np.unsignedinteger)
                and sample.dtype.itemsize == 8
            ]
            signed = [
                sample for sample in samples if isinstance(sample, np.signedinteger)
            ]
            if unsigned64 and signed:
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} mixes uint64 and "
                    f"signed integer ({signed[0].dtype}); give both operands one sign"
                )
        if function.name in ("lshift", "rshift") and len(node.parameters) == 2:
            shiftee, shift = node.parameters
            if isinstance(shift, int) and not isinstance(shift, bool):
                past = function.name == "lshift" and shift >= _SHIFT_WIDTH
                if shift < 0 or past:
                    native_shiftee = promotion.types(shiftee)[0]
                    if native_shiftee and not _numpy_integer(native_shiftee):
                        raise TraceError(
                            f"{shown} at {where}: shift of a Python int by {shift} "
                            "differs between Python and fixed-width 64-bit compiled "
                            "integers"
                        )
        return
    if function.name in ("floor", "ceil", "rint", "atan2"):
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: numpy.{name} requires real operands; "
                    f"write real({operand}) to use its real part"
                )
    if function.name in ("erf", "erfc", "exp1"):
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} takes a real operand, "
                    f"as the C library's does; write {name}(real({operand})) to "
                    "use its real part"
                )
    if function.name == "exp2":
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.exp2 takes a real operand, "
                    "since neither C nor OpenCL has a complex exp2; write "
                    f"exp({operand} * log(2.0)) for two to a complex power, or "
                    f"exp2(real({operand})) for its real part"
                )
    if function.name == "pow" and len(node.parameters) == 2:
        from lanky.ir import Power

        _refuse_negative_power(Power(*node.parameters), promotion, where)
    result = _one_dtype(promotion.types(node)[0])
    if result is None or result.kind != "f" or result.itemsize > 2:
        return
    scaled = [
        f"1.0 * ({s})" if isinstance(p, ADD_TYPES) else f"1.0 * {s}"
        for s, p in zip(operands, node.parameters, strict=True)
    ]
    types = " and ".join(_a(dtype) for dtype in operand_types)
    raise TraceError(
        f"{shown} at {where} is a {result} natively, the type numpy computes it "
        f"in for {types}, and the compiled kernel has no {result}; "
        f"write {name}({', '.join(scaled)}) for a double"
    )


def _refuse_cast_sorts(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse casting complex operands to non-complex dtypes in :func:`cast`."""
    from loopty.ir.promotion import _one_dtype

    target = _conversion_dtype(node)
    if target is None or target.kind == "c":
        return
    operand = node.parameters[0]
    operand_dtype = _one_dtype(promotion.types(operand)[0])
    if operand_dtype is not None and operand_dtype.kind == "c":
        written = _written(operand)
        raise TraceError(
            f"cast({written}, {target}) at {where}: cannot cast complex operand "
            f"to {target}; write cast(real({written}), np.{target.name})"
        )


def _refuse_integer_power_sorts(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse ``ipow(x, n)`` of a base that is not real or a power not an integer."""
    from loopty.ir.promotion import _one_dtype

    function = node.function
    if not isinstance(function, VAR_TYPES) or function.name != "ipow":
        return
    if len(node.parameters) != 2:
        return
    base, power = node.parameters
    shown = f"ipow({_written(base)}, {_written(power)})"
    base_type = _one_dtype(promotion.types(base)[0])
    if base_type is not None and base_type.kind != "f":
        raise TraceError(
            f"{shown} at {where}: loopty.math.ipow takes a real base of a "
            f"floating type, and {_written(base)} is {_a(base_type)}; for an "
            "integer or a complex number, write x ** n"
        )
    power_type = _one_dtype(promotion.types(power)[0])
    if power_type is not None and power_type.kind not in "iu":
        raise TraceError(
            f"{shown} at {where}: loopty.math.ipow takes an integer power, and "
            f"{_written(power)} is {_a(power_type)}; x ** n is the power of a "
            "real exponent"
        )


def _a(dtype: Any) -> str:
    """``an int8``, ``a truth value``: a dtype as a sentence names one."""
    if dtype is None:
        return "its operand"
    if dtype.kind == "b":
        return "a truth value"
    name = str(dtype)
    return f"an {name}" if name[0] in "aeiou" else f"a {name}"


def _negated(expr: Any) -> Any:
    """``t`` of ``-1 * t``, which pymbolic builds ``-t`` as; ``None`` otherwise."""
    if (
        isinstance(expr, PRODUCT_TYPES)
        and not isinstance(expr, ExplicitProduct)
        and len(expr.children) == 2
    ):
        sign, operand = expr.children
        if isinstance(sign, int) and not isinstance(sign, bool) and sign == -1:
            return operand
    return None


def _refuse_truth_sum(node: prim.Sum, promotion: Any, where: str) -> None:
    """Refuse a sum numpy computes as ``or``, or a difference numpy refuses."""
    accumulated = promotion.types(node.children[0])[0]
    for position, step in enumerate(promotion.steps(node)):
        left, right = node.children[position], node.children[position + 1]
        subtrahend = _negated(right) if subtracted(node, position + 1) else None
        if subtrahend is not None:
            other = promotion.types(subtrahend)[0]
            if (
                _all_kinds(accumulated, "b")
                and _all_kinds(other, "b")
                and (_numpy_integer(accumulated) or _numpy_integer(other))
            ):
                a, b = _shown(left), _shown(subtrahend)
                raise TraceError(
                    f"{_written(node)} at {where} subtracts truth values: natively "
                    f"{a} and {b} are bools, and numpy refuses '-' of two bools "
                    "('numpy boolean subtract, the `-` operator, is not "
                    "supported'), while the compiled kernel subtracts them as the "
                    "integers 0 and 1, so the compiled run would compute a value "
                    f"where the native one has none. Write '{a} ^ {b}' for "
                    f"'xor', or '1 * {a} - {b}' for a difference"
                )
        accumulated = step.native
        if not _all_kinds(step.native, "b"):
            continue
        a, b = _shown(left), _shown(right)
        raise TraceError(
            f"{_written(node)} at {where} adds truth values: natively {a} and {b} "
            "are bools, and numpy's '+' of two bools is 'or', so True + True is "
            "True, while the compiled kernel adds them as the integers 0 and 1 "
            "and makes 2, so the two runs would compute different things. Write "
            f"'{a} | {b}' for 'or', or '1 * {a} + {b}' for a count"
        )


def _refuse_subtracted_truth(node: prim.Sum, where: str) -> None:
    """Refuse a truth value a difference subtracts, ``k[i] - True``."""
    last = len(node.children) - 1
    if not subtracted(node, last):
        return
    value = _negated(node.children[last])
    if not isinstance(value, bool | np.bool_):
        return
    left = _written(node.children[0])
    raise TraceError(
        f"{_written(node)} at {where} subtracts the truth value {value}, which "
        "numpy subtracts as the integer it is, and which pymbolic, whose nodes "
        "a kernel's terms are, takes as no operand of arithmetic, so the "
        f"compiled kernel cannot be built. Write the integer, '{left} - "
        f"{int(value)}', which both runs compute as numpy does"
    )


def _refuse_truth_negation(node: prim.Product, promotion: Any, where: str) -> None:
    """Refuse ``-b[i]`` of a numpy truth value; see :func:`_refuse_arithmetic`."""
    negated = _negated(node)
    if negated is None:
        return
    native = promotion.types(negated)[0]
    if not (_all_kinds(native, "b") and _numpy_integer(native)):
        return
    shown = _shown(negated)
    raise TraceError(
        f"{_shown(node)} at {where} negates a truth value: natively {shown} is "
        "a bool, and numpy refuses '-' of a bool ('The numpy boolean negative, "
        "the `-` operator, is not supported'), while the compiled kernel "
        "negates it as the integer 0 or 1, so the compiled run would compute a "
        f"value where the native one has none. Write '~{shown}' for 'not', "
        f"or '-(1 * {shown})' for the integer"
    )


def _refuse_bitwise_of_mixed_signs(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``^``, ``<<`` or ``>>`` of a ``uint64`` and a signed integer."""
    if isinstance(node, BITWISE_XOR_TYPES):
        operands: tuple[Any, ...] = tuple(node.children)
    else:
        operands = (node.shiftee, node.shift)
    samples = [
        sample
        for operand in operands
        for sample in promotion.types(operand)[0] or ()
        if isinstance(sample, np.integer)
    ]
    unsigned = [
        sample
        for sample in samples
        if isinstance(sample, np.unsignedinteger) and sample.dtype.itemsize == 8
    ]
    signed = [sample for sample in samples if isinstance(sample, np.signedinteger)]
    if not unsigned or not signed:
        return
    symbol = _bitwise_symbol(node)
    raise TraceError(
        f"{_shown(node)} at {where} is '{symbol}' of a uint64 and a signed "
        f"integer ({signed[0].dtype}). numpy computes such a pair in double, "
        f"the one type that holds both, and has no bitwise '{symbol}' there, so "
        "it refuses it at every point, while the compiled kernel computes it "
        "in uint64. Give both operands one sign: an array of np.uint64, or of "
        "Int, Nat or np.int64"
    )


def _refuse_unheld_literal(node: Any, promotion: Any, where: str) -> None:
    """Refuse an integer literal beside a numpy integer that does not hold it."""
    from loopty.ir.promotion import _literal_of, _untyped

    if isinstance(node, ADD_TYPES | PRODUCT_TYPES | BITWISE_XOR_TYPES):
        operands: tuple[Any, ...] = tuple(node.children)
    elif isinstance(node, POWER_TYPES):
        operands = (node.base, node.exponent)
    elif isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        operands = (node.shiftee, node.shift)
    elif isinstance(node, FLOORDIV_TYPES | REMAINDER_TYPES):
        operands = (node.numerator, node.denominator)
    else:
        return
    if _negated(node) is not None:
        return
    accumulated = promotion.types(operands[0])[0]
    steps = promotion.steps(node)
    for position, operand in enumerate(operands[1:], start=1):
        checks = [(_literal_of(operand), accumulated, False)]
        if position == 1:
            checks.append(
                (_literal_of(operands[0]), promotion.types(operand)[0], True)
            )
        for literal, beside, first in checks:
            if literal is None or isinstance(literal, np.generic) or _untyped(literal):
                continue
            # pymbolic builds u - 1 as u + -1: a difference subtracts the
            # negation of the literal it holds, and any other sum adds the
            # literal as the body wrote it (#151).
            minus = not first and subtracted(node, position)
            value = -int(literal) if minus else int(literal)
            unheld = _unheld(value, beside)
            if unheld is None:
                continue
            other = ""
            if (
                isinstance(node, ADD_TYPES)
                and not first
                and not minus
                and value < 0
                and _unheld(-value, beside) is None
            ):
                # u[i] + -1, whose difference numpy computes in u's type.
                left = _written(node.children[0])
                if isinstance(node.children[0], ADD_TYPES):
                    left = f"({left})"
                other = (
                    f", or subtract it, '{left} - {-value}', which numpy "
                    f"computes in {unheld}"
                )
            article = "an" if unheld.name.startswith("int") else "a"
            double = " (in double beside a uint64)" if unheld == np.uint64 else ""
            words = f"Python integer {value} out of bounds for {unheld}"
            fix = (
                f"Write the literal as a numpy integer, np.int64({value}), with "
                f"which numpy computes in a type that holds both{double}, as "
                "the compiled run does too"
            )
            if not -(2**63) <= value < 2**63:
                # Past int64, which no np.int64 holds either: numpy's own
                # words are C's, and a real holds it.
                words = "Python int too large to convert to C long"
                fix = (
                    f"Write the literal as a real, {_real_spelling(value)}, "
                    "with which both runs compute alike"
                )
            raise TraceError(
                f"{_written(node)} at {where} computes the integer {value} with "
                f"{article} {unheld} value, whose type does not hold it: numpy "
                f"refuses it at every point ('{words}', NEP 50), while the "
                "compiled kernel computes it in C's type, so the compiled run "
                f"would compute a value where the native one has none. {fix}"
                f"{other}"
            )
        if position - 1 < len(steps):
            accumulated = steps[position - 1].native


def _unheld(value: int, native: Any) -> np.dtype | None:
    """The dtype of a numpy integer sample of ``native`` not holding ``value``."""
    for sample in native or ():
        dtype = None
        if isinstance(sample, np.integer):
            dtype = sample.dtype
        elif isinstance(sample, np.bool_):
            dtype = np.dtype(np.int64)
        if dtype is not None:
            info = np.iinfo(dtype)
            if not int(info.min) <= value <= int(info.max):
                return dtype
    return None


def _real_spelling(value: int) -> str:
    """An integer as the real a body writes it, ``2.0 ** 63`` or ``1e+19``."""
    exponent = abs(value).bit_length() - 1
    if abs(value) == 2**exponent:
        return f"{'-' if value < 0 else ''}2.0 ** {exponent}"
    return repr(float(value))


def _refuse_unheld_store(array: SymArr, value: Any, where: str) -> None:
    """Refuse a literal stored into an integer array whose type does not hold it."""
    from loopty.ir.contract import native_storage

    if not isinstance(value, int) or isinstance(value, bool):
        return
    if array.tracer.path_guard() is not None:
        return
    stored = native_storage(array.type.dtype)
    if stored is None or stored.kind not in "iu":
        return
    info = np.iinfo(stored)
    if info.min <= value <= info.max:
        return
    raise TraceError(
        f"the store of {value} into {array.name} at {where} stores a Python int "
        f"into an array of {stored}, whose type does not hold it: numpy "
        f"refuses it at every point ('Python integer {value} out of bounds for "
        f"{stored}'), while the compiled kernel converts it as C does and "
        "wraps round, so the compiled run would store a value where the native "
        f"one has none. Give {array.name} a type that holds it, as an array of "
        f"Int, or store a value inside {stored}"
    )


def _refuse_untyped_literals(expr: Any, promotion: Any, where: str) -> None:
    """Refuse an integer literal past 64 bits that no step writes in a type (#140)."""
    from loopty.ir.promotion import _untyped

    def operands(node: Any) -> tuple[Any, ...] | None:
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES | BITWISE_XOR_TYPES):
            return tuple(node.children)
        if isinstance(node, POWER_TYPES):
            return (node.base, node.exponent)
        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            return (node.shiftee, node.shift)
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            return (node.numerator, node.denominator)
        if isinstance(node, COMPARISON_TYPES):
            return (node.left, node.right)
        if (
            isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name
            in ("bit_and", "bit_or", "bit_xor", "lshift", "rshift")
            and len(node.parameters) == 2
        ):
            return tuple(node.parameters)
        return None

    def converted(node: Any, position: int) -> bool:
        if promotion.subtracts_minimum_int64(node, position):
            return True
        steps = promotion.steps(node)
        if not steps:
            return False
        if position == 0:
            return steps[0].left is not None
        return steps[position - 1].right is not None

    def refuse(value: int) -> None:
        try:
            from loopty.backends.lower import _untyped_message

            msg = _untyped_message(value, where)
        except Exception:  # noqa: BLE001 - loopy absent
            msg = (
                f"the integer literal {value} at {where} is outside 64-bit signed "
                "integer range and has no explicit type"
            )
        raise TraceError(msg)

    def visit(node: Any) -> None:
        if _untyped(node):
            refuse(node)
        children = operands(node)
        if children is not None:
            for position, child in enumerate(children):
                if _untyped(child):
                    if not converted(node, position):
                        refuse(child)
                else:
                    visit(child)
            return
        if isinstance(node, Reduction):
            visit(node.body)
        elif isinstance(node, Access):
            visit(tuple(node.indices))
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)


def _refuse_negative_power(node: prim.Power, promotion: Any, where: str) -> None:
    """Refuse an integer to a negative power; see :func:`_refuse_arithmetic`."""
    exponent = node.exponent
    if not isinstance(exponent, int | np.integer) or isinstance(exponent, bool):
        return
    if exponent >= 0 or not _numpy_integer(promotion.types(node.base)[0]):
        return
    base = _shown(node.base)
    if not isinstance(node.base, VAR_TYPES | SUBSCRIPT_TYPES | Access):
        base = f"({base})"
    power = base if exponent == -1 else f"{base} ** {-exponent}"
    raise TraceError(
        f"{_shown(node)} at {where} raises an integer to a negative power. "
        "Natively numpy refuses it at every point ('Integers to negative "
        "integer powers are not allowed'), and compiled loopy's integer power "
        "inverts the base into an integer, which is 0 for every base but 1 and "
        f"-1, so the compiled run would compute a value where the native one "
        f"has none. Write '1 / {power}', a real, which both runs compute alike"
    )


def _refuse_bitwise_of_reals(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``^``, ``<<`` or ``>>`` of a real; see :func:`_refuse_arithmetic`."""
    if isinstance(node, BITWISE_XOR_TYPES):
        operands: tuple[Any, ...] = tuple(node.children)
    else:
        operands = (node.shiftee, node.shift)
    symbol = _bitwise_symbol(node)
    for operand in operands:
        native, compiled = promotion.types(operand)
        real = _all_kinds(native, "fc") if native else None
        if real is None:
            real = compiled is not None and compiled.kind in "fc"
        if not real:
            continue
        raise TraceError(
            f"{_shown(node)} at {where} is '{symbol}' of {_shown(operand)}, which "
            f"is not an integer. '^', '<<' and '>>' are defined on integers and "
            "truth values only: numpy refuses them on a real natively, and C "
            "has no such operation on one. Compute them on integers, an "
            "array of Nat, Int or Fin[m], or write the arithmetic a shift "
            "stands for (k * 4 for k << 2, k // 2 for k >> 1)"
        )


def _refuse_python_shift(node: Any, promotion: Any, where: str) -> None:
    """Refuse a shift of a Python int that Python computes and C cannot."""
    if isinstance(node, BITWISE_XOR_TYPES):
        return
    shift = node.shift
    if not isinstance(shift, int) or isinstance(shift, bool):
        return
    past = isinstance(node, LEFT_SHIFT_TYPES) and shift >= _SHIFT_WIDTH
    if shift >= 0 and not past:
        return
    native = promotion.types(node.shiftee)[0]
    if not native or _numpy_integer(native):
        return
    symbol = _bitwise_symbol(node)
    opposite = ">>" if symbol == "<<" else "<<"
    shiftee = _shown(node.shiftee)
    if not isinstance(node.shiftee, VAR_TYPES):
        shiftee = f"({shiftee})"
    if past:
        raise TraceError(
            f"{_shown(node)} at {where} shifts past 64 bits. Natively "
            f"{_shown(node.shiftee)} is a Python int, which Python shifts "
            f"exactly, to {shiftee} * 2**{shift}, while the compiled kernel "
            "computes it in 64 bits, where every bit is shifted out, to 0 as "
            "numpy shifts an integer past its width, so the two runs would "
            f"compute different things. Write '{shiftee} * 2.0 ** {shift}' for "
            "the real it stands for"
        )
    raise TraceError(
        f"{_shown(node)} at {where} shifts by a negative amount. Natively "
        f"{_shown(node.shiftee)} is a Python int, and Python refuses a negative "
        "shift count ('negative shift count'), while the compiled kernel "
        "shifts it as numpy shifts an integer by a negative amount, to 0 or -1, "
        "so the compiled run would compute a value where the native one has "
        f"none. Write '{shiftee} {opposite} {-shift}' to shift the other way"
    )


def _refuse_division_by_zero(node: Any, promotion: Any, where: str) -> None:
    """Refuse a Python number divided by a literal zero."""
    divisor = node.denominator
    if not isinstance(divisor, int | float | complex):
        return
    if isinstance(divisor, np.generic):
        return
    if divisor != 0:
        return
    native = promotion.types(node.numerator)[0]
    if not native or any(isinstance(sample, np.generic) for sample in native):
        return
    if isinstance(node, FLOORDIV_TYPES):
        symbol = "//"
    elif isinstance(node, REMAINDER_TYPES):
        symbol = "%"
    else:
        symbol = "/"
    raise TraceError(
        f"{_shown(node)} at {where} divides by zero. Natively "
        f"{_shown(node.numerator)} is a Python number, and Python refuses "
        f"'{symbol}' by zero (ZeroDivisionError), while the compiled kernel "
        "computes what numpy computes for a numpy number divided by zero, 0, "
        "inf or nan, so the compiled run would compute a value where the "
        "native one has none. Divide by a value that is not zero"
    )


def _refuse_complex_division(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``//`` or ``%`` of a complex value; see :func:`_refuse_arithmetic`."""
    symbol = "//" if isinstance(node, FLOORDIV_TYPES) else "%"
    for operand in (node.numerator, node.denominator):
        native, compiled = promotion.types(operand)
        if native:
            complex_ = any(np.asarray(sample).dtype.kind == "c" for sample in native)
        else:
            complex_ = compiled is not None and compiled.kind == "c"
        if not complex_:
            continue
        raise TraceError(
            f"{_shown(node)} at {where} is '{symbol}' of {_shown(operand)}, which "
            "is complex. numpy refuses '//' and '%' of a complex number natively, "
            "and C has no such operation on one. Compute them on the real and "
            "imaginary parts, which are reals"
        )


def _compared(shown: str) -> str:
    """``u[i] != 0``: the comparison that makes a number a truth value, as written."""
    simple = not any(mark in shown for mark in " +-*/%<>=&|~^(")
    return f"{shown} != 0" if simple else f"({shown}) != 0"


def _key_text(key: Any) -> str:
    """A subscript key the way the body spells it: ``:``, ``1:``, ``i, ...``."""

    def text(part: Any) -> str:
        if part is Ellipsis:
            return "..."
        if isinstance(part, slice):
            ends = [
                "" if end is None else _shown(end) for end in (part.start, part.stop)
            ]
            step = "" if part.step is None else f":{_shown(part.step)}"
            return f"{ends[0]}:{ends[1]}{step}"
        if isinstance(part, np.ndarray):
            return "<array>"
        return _shown(part)

    parts = key if isinstance(key, tuple) else (key,)
    return ", ".join(text(part) for part in parts)


def _whole_array_message(
    array: SymArr, spelled: str, where: str, write: bool, why: str = ""
) -> str:
    """What to say about an operation on a whole array, with the loop nest."""
    indices: list[str] = []
    loops: list[str] = []
    for axis in range(array.ndim):
        index = _INDEX_NAMES[axis] if axis < len(_INDEX_NAMES) else f"i{axis}"
        domain = f"{array.name}.dom" + "".join(f"[{name}]" for name in indices)
        loops.append(f"for {index} in {domain}:")
        indices.append(index)
    cell = f"{array.name}[{', '.join(indices)}]"
    use = f"{cell} = ..." if write else f"... {cell} ..."
    at = f" at {where}" if where else ""
    because = f", and {why}" if why else ""
    return (
        f"{spelled}{at} is an operation on the whole array {array.name}{because}. "
        "A traced kernel records one statement per family of cells, each cell "
        "named by its indices, so an operation on many cells at once has no "
        "statement to be. Write the loop nest and index the array: "
        f"{' '.join(loops)} {use}"
    )


def _refused_operator(symbol: str, side: str) -> Any:
    """A dunder of :class:`SymArr` that refuses the operator ``symbol``."""

    def operation(self: SymArr, *_other: Any) -> Any:
        spelled = {
            "left": f"{self.name} {symbol} ...",
            "right": f"... {symbol} {self.name}",
            "unary": f"{symbol}{self.name}",
            "call": f"{symbol}({self.name})",
        }[side]
        raise TraceError(
            _whole_array_message(
                self, spelled, _location(sys._getframe(1)), write=False
            )
        )

    return operation


for _name, _symbol in (
    ("add", "+"), ("sub", "-"), ("mul", "*"), ("truediv", "/"),
    ("floordiv", "//"), ("mod", "%"), ("pow", "**"), ("matmul", "@"),
    ("and", "&"), ("or", "|"), ("xor", "^"), ("lshift", "<<"), ("rshift", ">>"),
):  # fmt: skip
    setattr(SymArr, f"__{_name}__", _refused_operator(_symbol, "left"))
    setattr(SymArr, f"__r{_name}__", _refused_operator(_symbol, "right"))
for _name, _symbol in (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
    setattr(SymArr, f"__{_name}__", _refused_operator(_symbol, "left"))
for _name, _symbol in (("neg", "-"), ("pos", "+"), ("invert", "~")):
    setattr(SymArr, f"__{_name}__", _refused_operator(_symbol, "unary"))
SymArr.__abs__ = _refused_operator("abs", "call")  # type: ignore[method-assign]
del _name, _symbol


def _reads_assignee(expr: Any, assignee: Access) -> bool:
    """Does the right-hand side read the very cell it writes?"""
    for access in accesses_in(expr):
        if access.array == assignee.array and structurally_equal(
            access.indices, assignee.indices
        ):
            return True
    return False


# }}}

