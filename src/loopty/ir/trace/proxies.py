"""Symbolic proxy arrays, domains, and trace-time arithmetic checks."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.trace import Tracer

import numpy as np
import pymbolic.primitives as prim  # noqa: F401
from lanky.terms import (
    Subscript,
    Var,
    structurally_equal,
)

from loopty.ir.expr import (  # noqa: F401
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
    from lanky.terms import Dim as _DIM_TYPE  # noqa: F401
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.arr import Arr
from loopty.ir.bytecode import (
    for_targets,
)
from loopty.ir.description import fast_init_args as init_args  # noqa: F401
from loopty.ir.domain import Union
from loopty.ir.expr import (  # noqa: F401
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
from loopty.ir.library import refuse_library_operands  # noqa: F401
from loopty.ir.source import frame_statement_text
from loopty.ir.term import (  # noqa: F401
    Access,
    ArrType,
    ExplicitProduct,
    FiberSelector,
    Reduction,
    subtracted,
)
from loopty.ir.trace.arithmetic import (  # noqa: F401
    _BITWISE,
    _COMPLEMENT,
    _SHIFT_WIDTH,
    _a,
    _all_kinds,
    _bitwise_symbol,
    _compared,
    _connectives,
    _holds_truth,
    _negated,
    _numpy_integer,
    _numpy_valued,
    _python_nots,
    _real_spelling,
    _refuse_arithmetic_nodes,
    _refuse_bitwise,
    _refuse_bitwise_of_mixed_signs,
    _refuse_bitwise_of_reals,
    _refuse_cast_sorts,
    _refuse_complex_division,
    _refuse_division_by_zero,
    _refuse_integer_power_sorts,
    _refuse_math_domain,
    _refuse_negative_power,
    _refuse_python_shift,
    _refuse_subtracted_truth,
    _refuse_truth_negation,
    _refuse_truth_sum,
    _refuse_unheld_literal,
    _refuse_unheld_store,
    _truth_valued,
    _unheld,
    _untruthful_operand,
    _untyped_literals_in,
)
from loopty.ir.trace.messages import (  # noqa: F401
    TraceError,
    _domain_text,
    _location,
    _shown,
    _written,
    current_tracer,
)
from loopty.ir.trace.reductions import (  # noqa: F401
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
    from loopty.ir.expr import simplify_bool_guard

    return simplify_bool_guard(exact(condition, tracer, truth=True))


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


def _refuse_arithmetic(expr: Any, params: Mapping[str, Any], where: str) -> None:
    """Refuse arithmetic the two runs compute differently, naming what to write."""
    from loopty.ir.promotion import Promotion

    promotion = Promotion.of_sorts(params)
    _refuse_arithmetic_nodes(expr, promotion, where)
    _refuse_untyped_literals(expr, promotion, where)


def _refuse_untyped_literals(expr: Any, promotion: Any, where: str) -> None:
    """Refuse an integer literal past 64 bits that no step writes in a type (#140)."""
    for value in _untyped_literals_in(expr, promotion):
        try:
            from loopty.backends.lower import _untyped_message

            msg = _untyped_message(value, where)
        except Exception:  # noqa: BLE001 - loopy absent
            msg = (
                f"the integer literal {value} at {where} is outside 64-bit signed "
                "integer range and has no explicit type"
            )
        raise TraceError(msg)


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

