"""Tracer mixin for call labels, sum binders, local temporaries, and tables."""

from __future__ import annotations

from typing import Any

import numpy as np
from lanky.terms import Var, structurally_equal

from loopty.ir.flow import NonAffine, expr_text, free_names, is_isl_keyword
from loopty.ir.term import Access, ArrType, Binder, ScopedTemp
from loopty.ir.trace.guards import _free_size_names
from loopty.ir.trace.messages import TraceError, _location, _loop_variable, _shown
from loopty.ir.trace.proxies import SymArr
from loopty.ir.trace.reductions import accesses_in
from loopty.ir.trace.specs import (
    _explicit_dim_names,
    _plain_size_expr,
    _table_name,
    _variable_names,
)


class _LocalsMixin:
    """Call labels, sum binders, local/scoped temporaries, and constant tables."""

    # {{{ calls of other kernels

    def call_label(self: Any, kernel: str) -> str:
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
        self: Any, iterator: Any, binder_trace: Any, domain: Any, where: str = ""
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

    def release(self: Any, iterator: Any) -> None:
        """The binder ``iterator`` bound is out of scope: its generator moved on."""
        self.open_binders = [
            entry for entry in self.open_binders if entry[0] is not iterator
        ]

    def _binder_clashes(self: Any, name: str) -> bool:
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

    def _fresh_binder(self: Any, stem: str) -> str:
        """A binder name like ``stem`` that nothing in the trace has."""
        suffix = 0
        name = f"{stem}_{suffix}"
        while self._binder_clashes(name):
            suffix += 1
            name = f"{stem}_{suffix}"
        return name

    # }}}

    def _validate_local_axes(
        self: Any, axes: tuple[Any, ...], *, caller: str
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
        self: Any,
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
        self: Any,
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
        self: Any,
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

    def _check_scoped_live(self: Any, name: str, where: str) -> None:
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

    def table(self: Any, values: Any, frame: Any, *, stem: str | None = None) -> SymArr:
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
