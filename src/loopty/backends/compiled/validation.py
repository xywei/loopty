"""Argument validation, layout checking, sizing, refusal diagnostics, and packing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from loopty.backends.compiled.types import (
    _FLEX_INDEX_DTYPES,
    _NEEDS_VALUES,
    _SIZED_KEPT,
    Rows,
    SlowCall,
    _pkg,
    _where,
    on_a_device,
)
from loopty.backends.isl_codegen import (
    CompiledPredicate,
    compile_bool_expr,
    compile_int_expr,
    compile_isl_set_predicate,
)


def _all_domains_empty(term: Any, sizes: Mapping[str, int]) -> bool:
    """Return True when every statement's compiled domain is empty at ``sizes``."""
    import islpy as isl

    from loopty.backends.lower import guarded_on_its_loops
    from loopty.ir.term import ArrType

    if not term.stmts:
        return True
    scalars = [name for name, typ in term.params if not isinstance(typ, ArrType)]
    for stmt in term.stmts:
        dom = (
            stmt.loop_domain
            if stmt.loop_domain is not None and guarded_on_its_loops(stmt, scalars)
            else stmt.domain
        )
        ctx = dom.get_ctx()
        nparam = dom.dim(isl.dim_type.param)
        for p_idx in range(nparam):
            pname = dom.get_dim_name(isl.dim_type.param, p_idx)
            if pname in sizes:
                dom = dom.fix_val(
                    isl.dim_type.param,
                    p_idx,
                    isl.Val.read_from_str(ctx, str(int(sizes[pname]))),
                )
        if not dom.is_empty():
            return False
    return True


class _CompiledValidationMixin:
    """Layout/argument validation, sizing, heap, refusal, and call-packing methods."""

    def _compile_runtime_checks(self) -> None:
        """Compile ISL domain/access checks and symbolic size predicates once."""
        import islpy as isl
        from lanky.terms import free_variables, render

        from loopty.backends.lower import guarded_on_its_loops
        from loopty.ir.contract.shapes import _linear
        from loopty.ir.domain import Union
        from loopty.ir.expr import VAR_TYPES
        from loopty.ir.term import ArrType
        from loopty.ir.visitor import expr_vars

        term = self._term

        # 1. Compile term.size_conditions (require(...)) into Python bytecode.
        self._compiled_size_conditions: tuple[
            tuple[Callable[[Mapping[str, int]], bool], frozenset[str], str, str], ...
        ] = tuple(
            (
                compile_bool_expr(
                    cond.expr,
                    tuple(sorted(cond.names)),
                    fn_name=f"_size_cond_{idx}",
                ),
                frozenset(cond.names),
                cond.text,
                cond.where,
            )
            for idx, cond in enumerate(term.size_conditions)
        )

        # 2. Compile schedule / source assumptions into Python bytecode.
        raw_assumptions = getattr(self._source, "assumptions", ())
        compiled_assumptions: list[
            tuple[Callable[[Mapping[str, int]], bool], frozenset[str], str]
        ] = []
        for idx, expr in enumerate(raw_assumptions):
            names = frozenset(expr_vars(expr))
            compiled_assumptions.append((
                compile_bool_expr(
                    expr,
                    tuple(sorted(names)),
                    fn_name=f"_sched_assumed_{idx}",
                ),
                names,
                str(expr),
            ))
        self._compiled_assumptions: tuple[
            tuple[Callable[[Mapping[str, int]], bool], frozenset[str], str], ...
        ] = tuple(compiled_assumptions)

        # 3. Compile statement non-emptiness predicates (replaces _all_domains_empty).
        scalars = [name for name, typ in term.params if not isinstance(typ, ArrType)]
        scalar_names = frozenset(scalars)
        if not term.stmts:
            self._compiled_never_empty = False
            self._compiled_always_empty = True
            self._compiled_nonempty_preds: tuple[CompiledPredicate, ...] = ()
        else:
            preds: list[CompiledPredicate] = []
            seen_keys: set[tuple[str, bool]] = set()
            never_empty = False
            for stmt in term.stmts:
                dom = (
                    stmt.loop_domain
                    if stmt.loop_domain is not None
                    and guarded_on_its_loops(stmt, scalars)
                    else stmt.domain
                )
                dom_params = dom.params()
                n_p = int(dom_params.dim(isl.dim_type.param))
                dom_pnames = {
                    str(dom_params.get_dim_name(isl.dim_type.param, k))
                    for k in range(n_p)
                }
                all_nonneg = not (dom_pnames & scalar_names)
                key = (str(dom_params), all_nonneg)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                pred = compile_isl_set_predicate(
                    dom_params, non_negative_params=all_nonneg
                )
                if pred.is_always_true:
                    never_empty = True
                    break
                if not pred.is_always_false:
                    preds.append(pred)
            self._compiled_never_empty = never_empty
            self._compiled_always_empty = (not never_empty) and (not preds)
            self._compiled_nonempty_preds = () if never_empty else tuple(preds)

        # 4. Compile temporary fiber & extent checks (when term.temporaries exist).
        temp_checks: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]] = []
        if term.temporaries:
            fibers_by_made: dict[str, list[Any]] = {}
            for fiber in term.fibers:
                fibers_by_made.setdefault(fiber.made, []).append(fiber)
            for tname, typ in term.temporaries:
                fiber_specs: list[Any] = []
                for fiber in fibers_by_made.get(tname, ()):
                    for axis, (index, extent) in enumerate(
                        zip(fiber.index, fiber.extents, strict=True)
                    ):
                        if isinstance(extent, int | np.integer):
                            fiber_specs.append(
                                (fiber, axis, index, frozenset(), int(extent), None, "")
                            )
                        else:
                            try:
                                free = frozenset(free_variables(extent))
                                fn = compile_int_expr(
                                    extent,
                                    tuple(sorted(free)),
                                    fn_name=f"_fiber_{tname}_{axis}",
                                )
                                rendered = render(extent)
                            except Exception:  # noqa: BLE001
                                continue
                            fiber_specs.append(
                                (fiber, axis, index, free, None, fn, rendered)
                            )
                extent_specs: list[Any] = []
                if isinstance(typ, ArrType):
                    if typ.domain is None:
                        extents = [
                            (f"axis {k}", axis_expr)
                            for k, axis_expr in enumerate(typ.axes)
                        ]
                    else:
                        domain = typ.domain
                        pieces = (
                            domain.pieces if isinstance(domain, Union) else (domain,)
                        )
                        extents = [
                            (f"the bound of {binder}", bound)
                            for piece in pieces
                            for binder, bound in getattr(piece, "binders", ())
                        ]
                    for what, extent in extents:
                        if isinstance(extent, int | np.integer):
                            continue
                        try:
                            free = frozenset(free_variables(extent))
                            if not free:
                                continue
                            fn = compile_int_expr(
                                extent,
                                tuple(sorted(free)),
                                fn_name=f"_temp_ext_{tname}",
                            )
                            rendered = render(extent)
                        except Exception:  # noqa: BLE001
                            continue
                        extent_specs.append((what, free, fn, rendered))
                temp_checks.append((tname, tuple(fiber_specs), tuple(extent_specs)))
        self._compiled_temp_checks: tuple[
            tuple[str, tuple[Any, ...], tuple[Any, ...]], ...
        ] = tuple(temp_checks)

        # 5. Compile fast refusal check when probes are empty (zero runtime ISL).
        self._compiled_refusal_fast: (
            tuple[int, tuple[CompiledPredicate, ...]] | None
        ) = None
        if not term.calls and not term.evaluations:
            try:
                from loopty.ir.library import _VERSION
                from loopty.verify.refusal import walk_of

                walk_ = walk_of(term)
                if (
                    not term.condition_spans
                    and not term.subscript_spans
                    and term.access_check_sizes is not None
                ):
                    has_stmt_probes = False
                    for pos in range(len(term.stmts)):
                        units, store = walk_.statement(pos)
                        if units or store is not None:
                            has_stmt_probes = True
                            break
                    if not has_stmt_probes:
                        outside_preds = tuple(
                            compile_isl_set_predicate(
                                outside, non_negative_params=False
                            )
                            for outside in term.access_check_sizes
                        )
                        if not any(p.is_fallback for p in outside_preds):
                            self._compiled_refusal_fast = (
                                int(_VERSION[0]),
                                outside_preds,
                            )
            except Exception:  # noqa: BLE001 - safe fallback to full walk
                self._compiled_refusal_fast = None

        # 6. Precompile size resolution for dense-only kernels (zero lanky.evaluate).
        has_special = any(
            isinstance(typ, ArrType) and (typ.domain is not None or any(typ.ragged))
            for _name, typ in term.params
        )
        if has_special:
            self._compiled_size_spec: (
                tuple[tuple[Any, ...], tuple[Any, ...]] | None
            ) = None
        else:
            pass1: list[tuple[str, bool, int, str]] = []
            linear_axes: list[tuple[str, int, str, int, int]] = []
            for pname, typ in term.params:
                if not isinstance(typ, ArrType):
                    pass1.append((pname, True, -1, pname))
                    continue
                for axis_idx, size_expr in enumerate(typ.axes):
                    if isinstance(size_expr, VAR_TYPES):
                        pass1.append((pname, False, axis_idx, str(size_expr.name)))
                    elif not isinstance(size_expr, int | np.integer):
                        try:
                            free = free_variables(size_expr)
                            if len(free) != 1 or not _linear(size_expr):
                                continue
                            (vname,) = free
                            fn = compile_int_expr(
                                size_expr, (vname,), fn_name=f"_axis_{pname}_{axis_idx}"
                            )
                            offset = int(fn({vname: 0}))
                            slope = int(fn({vname: 1})) - offset
                        except Exception:  # noqa: BLE001
                            continue
                        if slope != 0:
                            linear_axes.append((pname, axis_idx, vname, offset, slope))
            self._compiled_size_spec = (tuple(pass1), tuple(linear_axes))

    def _resolve_sizes_fast(self, supplied: Mapping[str, Any]) -> dict[str, int]:
        """Resolve call sizes using precompiled axis/scalar specs when available."""
        spec = getattr(self, "_compiled_size_spec", None)
        if spec is None:
            from loopty.ir.contract import resolve_sizes

            return resolve_sizes(self._plan.types, supplied)
        from loopty.ir.arr import Arr

        pass1, linear_axes = spec
        sizes: dict[str, int] = {}
        shapes: dict[str, tuple[int, ...] | None] = {}

        def _shape_of(pname: str) -> tuple[int, ...] | None:
            if pname in shapes:
                return shapes[pname]
            val = supplied.get(pname)
            if val is None:
                shp: tuple[int, ...] | None = None
            elif isinstance(val, Arr):
                shp = tuple(int(s) for s in val.numpy().shape)
            elif hasattr(val, "shape"):
                shp = tuple(int(s) for s in val.shape)
            else:
                shp = None
            shapes[pname] = shp
            return shp

        for pname, is_scalar, axis_idx, var_name in pass1:
            if var_name in sizes:
                continue
            if is_scalar:
                val = supplied.get(pname)
                if isinstance(val, int | np.integer) and not isinstance(val, bool):
                    sizes[var_name] = int(val)
            else:
                shp = _shape_of(pname)
                if shp is not None and axis_idx < len(shp):
                    sizes[var_name] = shp[axis_idx]

        for pname, axis_idx, var_name, offset, slope in linear_axes:
            if var_name in sizes:
                continue
            shp = _shape_of(pname)
            if shp is not None and axis_idx < len(shp):
                diff = shp[axis_idx] - offset
                if diff % slope == 0:
                    solved = diff // slope
                    if solved >= 0:
                        sizes[var_name] = solved
        return sizes

    def _check_compiled_assumptions(self, sizes: Mapping[str, int]) -> None:
        """Check ``term.size_conditions`` and ``source.assumptions`` via bytecode."""
        term_name = self._term.name
        for pred, names, text, where in self._compiled_size_conditions:
            if not names.issubset(sizes):
                missing = sorted(names - set(sizes))
                raise ValueError(
                    f"{term_name} needs {text}, and the arguments do not say what "
                    f"{', '.join(missing)} is, so it cannot be checked"
                )
            if not pred(sizes):
                at = f" ({where})" if where else ""
                given = ", ".join(
                    f"{size} = {int(sizes[size])}" for size in sorted(names)
                )
                here = f", and this call has {given}" if given else ""
                raise ValueError(f"{term_name} needs {text}{at}{here}")

        for pred, names, expr_str in self._compiled_assumptions:
            if not names.issubset(sizes):
                missing = sorted(names - set(sizes))
                raise ValueError(
                    f"{self._source!r} assumes {expr_str} of its sizes, and "
                    f"{', '.join(missing)} is not read off the arguments, so the "
                    "assumption cannot be checked"
                )
            if not pred(sizes):
                at = ", ".join(f"{name} = {sizes[name]}" for name in sorted(names))
                raise ValueError(
                    f"{self._source!r} assumes {expr_str} of its sizes, and here "
                    f"{at}: its casts were checked, and its code generated, where "
                    "the assumption holds"
                )

    def _check_compiled_temporaries(self, sizes: Mapping[str, int]) -> None:
        """Validate temporary fibers and extents via compiled bytecode."""
        for tname, fiber_specs, extent_specs in self._compiled_temp_checks:
            for fiber, axis, index, free, const_val, fn, rendered in fiber_specs:
                if const_val is not None:
                    value: int | None = const_val
                else:
                    if not free.issubset(sizes):
                        continue
                    try:
                        value = int(fn(sizes))
                    except Exception:  # noqa: BLE001
                        continue
                if index < value:
                    continue
                at = ", ".join(f"{size} = {sizes[size]}" for size in sorted(free))
                length = f"{rendered}, which is {value} at {at}" if free else f"{value}"
                raise IndexError(
                    f"the program makes {fiber.made} at {fiber.where} with "
                    f"{fiber.spelled}.size, and axis {axis} of {fiber.array} has "
                    f"no index {index}: its length is {length}. Natively "
                    f"{fiber.spelled} raises IndexError when the program makes "
                    f"{fiber.made}, and so does the compiled run"
                )
            for what, free, fn, rendered in extent_specs:
                if not free.issubset(sizes):
                    continue
                try:
                    value = int(fn(sizes))
                except Exception:  # noqa: BLE001
                    continue
                if value < 0:
                    at = ", ".join(f"{size} = {sizes[size]}" for size in sorted(free))
                    raise ValueError(
                        f"the program makes {tname} with {what} of length "
                        f"{rendered}, which is {value} at {at}: natively "
                        "numpy refuses a negative length when the program makes it, "
                        "and so is the compiled run"
                    )

    def _is_empty_launch(self, sizes: Mapping[str, int]) -> bool:
        """Return True when every statement's domain is empty at ``sizes``."""
        if getattr(self, "_compiled_never_empty", False):
            return False
        if getattr(self, "_compiled_always_empty", False):
            return True
        preds = getattr(self, "_compiled_nonempty_preds", None)
        if preds is None:
            return _all_domains_empty(self._term, sizes)
        needs_fallback = False
        for pred in preds:
            if pred.is_fallback or not pred.param_names.issubset(sizes):
                needs_fallback = True
                continue
            if pred(sizes):
                return False
        if needs_fallback:
            return _all_domains_empty(self._term, sizes)
        return True

    def _layout_key(
        self, supplied: Mapping[str, Any]
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]] | None:
        """What the checks of a host call read, paired with backing array owners."""
        from loopty.ir.term import ArrType

        if self._context is not None:
            return None
        parts: list[Any] = []
        owners: list[Any] = []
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
                owners.append(value)
            elif isinstance(value, int | float | np.number) and not isinstance(
                value, bool | np.bool_
            ):
                parts.append((name, type(value), value))
            else:
                return None
        return tuple(parts), tuple(owners)

    def _supplied(
        self, arguments: Mapping[str, Any], queue: Any, launch_wait: list[Any]
    ) -> dict[str, Any]:
        """The arguments by parameter, with a rule's result made; refuse a stray one."""
        plan = self._plan
        src_obj = getattr(self, "_source", None)
        knl_src = getattr(src_obj, "_source", src_obj)
        const_fn = getattr(knl_src, "_effective_const_values", None)
        const_values = dict(const_fn()) if callable(const_fn) else {}
        unknown = [
            name
            for name in arguments
            if name not in plan.names and name not in const_values
        ]
        if unknown:
            raise TypeError(
                f"{self._term.name} has no parameter {unknown[0]}; its parameters "
                f"are {', '.join(plan.names)}"
            )
        supplied = dict(arguments)
        for cname, cval in const_values.items():
            if cname in supplied and cname not in plan.names:
                passed = supplied.pop(cname)
                if cval is None:
                    if passed is not None:
                        raise TypeError(
                            f"{self._term.name} was compiled with {cname}=None, "
                            f"got {type(passed).__name__}"
                        )
                elif passed != cval:
                    raise TypeError(
                        f"{self._term.name} was compiled with {cname}={cval!r}, "
                        f"got {passed!r}"
                    )
        result = self._term.result
        if result is not None and result not in supplied:
            dtype = plan.dtypes.get(result, np.dtype(np.float64))
            if self._context is not None:
                import pyopencl.array as cla

                buf = cla.zeros(queue, 1, dtype)
                launch_wait.extend(getattr(buf, "events", ()))
                supplied[result] = buf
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

    def _is_count_free_ragged(self, name: str) -> bool:
        from loopty.ir.contract import counts_family
        from loopty.ir.term import ArrType

        typ = self._plan.types.get(name)
        if not isinstance(typ, ArrType) or not any(typ.ragged):
            return False
        family = counts_family(typ)
        return family is not None and family not in self._plan.types

    def _is_flexible_index_array(self, name: str, typ: Any) -> bool:
        """Whether ``name`` is a ``Fin[...]`` / ``Distinct[Fin[...]]`` index array..."""
        from loopty.ir.contract import _index_sort
        from loopty.ir.term import ArrType

        if not isinstance(typ, ArrType) or not _index_sort(typ.dtype):
            return False
        if name in getattr(self._term, "checked_arrays", ()):
            return False
        want = self._plan.dtypes.get(name)
        return want in _FLEX_INDEX_DTYPES

    def _require_layout(
        self, supplied: Mapping[str, Any]
    ) -> tuple[
        tuple[tuple[str, int], ...],
        tuple[tuple[str, np.dtype], ...],
        tuple[tuple[str, np.dtype], ...],
    ]:
        """Validate argument layouts and return strided, offset, and index overrides."""
        from loopty.ir.arr import Arr
        from loopty.ir.term import ArrType

        plan = self._plan
        device = self._context is not None
        strided: dict[str, int] = {}
        offset_overrides: dict[str, np.dtype] = {}
        index_overrides: dict[str, np.dtype] = {}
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
                idx_override = self._require_domain(name, typ, value)
                if idx_override is not None:
                    index_overrides[name] = idx_override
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
                _is_strided, idx_override = self._require_array(
                    name, values, typ, allow_strided=False
                )
                if idx_override is not None:
                    index_overrides[name] = idx_override
                explicit = self._lowering.ragged.get(name)
                if explicit is not None and explicit not in supplied:
                    synthetic = explicit not in plan.types
                    want_off = plan.dtypes.get(explicit)
                    got_off = self._require_offsets(
                        name, offsets, want_off, synthetic=synthetic
                    )
                    if want_off is not None and got_off != want_off:
                        prev = offset_overrides.get(explicit)
                        if prev is not None and prev != got_off:
                            raise TypeError(
                                f"ragged arguments sharing {explicit} have mixed "
                                f"offset dtypes ({prev} and {got_off})"
                            )
                        offset_overrides[explicit] = got_off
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
            is_strided, idx_override = self._require_array(
                name, value, typ, allow_strided=device
            )
            if is_strided:
                strided[name] = len(typ.axes)
            if idx_override is not None:
                index_overrides[name] = idx_override
        return (
            tuple(sorted(strided.items())),
            tuple(sorted(offset_overrides.items())),
            tuple(sorted(index_overrides.items())),
        )

    def _here(self) -> str:
        if self._context is not None:
            return ", both arrays on the queue's device"
        return ", both numpy arrays"

    def _require_array(
        self, name: str, array: Any, typ: Any, *, allow_strided: bool = False
    ) -> tuple[bool, np.dtype | None]:
        """Validate ``array`` for ``name``; return ``(is_strided, index_override)``."""
        device = self._context is not None
        if device and not on_a_device(array):
            dev_name = (
                self._device.name.strip() if self._device is not None else "OpenCL"
            )
            raise TypeError(
                f"the argument {name} is {self._what(array)}, and this call runs on "
                f"{dev_name}: pass an array on the device, "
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
        index_override: np.dtype | None = None
        if want is not None and got != want:
            if (
                self._is_flexible_index_array(name, typ)
                and got in _FLEX_INDEX_DTYPES
            ):
                index_override = got
            else:
                raise TypeError(self._dtype_refusal(name, got, want, typ))
        is_strided = not array.flags.c_contiguous
        if is_strided:
            if not allow_strided:
                raise TypeError(
                    f"the argument {name} is strided, not one contiguous block, and "
                    f"the kernel reads {name} as a contiguous array. A compiled call "
                    f"does not copy its arguments: pass a contiguous array (an output "
                    f"written into a copy would not reach {name})"
                )
            for axis, stride in enumerate(array.strides):
                if int(stride) % got.itemsize:
                    raise TypeError(
                        f"the argument {name} has stride {stride} bytes on axis "
                        f"{axis}, which is not aligned to its {got} element size "
                        f"({got.itemsize} bytes)"
                    )
        if device:
            self._require_device_offset(name, array, got)
            if array.context != self._context:
                raise TypeError(
                    f"the argument {name} is in another OpenCL context than the "
                    "queue this call was compiled for: make it with that queue"
                )
        return is_strided, index_override

    @staticmethod
    def _require_device_offset(label: str, array: Any, dtype: np.dtype) -> None:
        """Refuse an OpenCL array that starts inside a cell of its buffer."""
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

    @staticmethod
    def _what(array: Any) -> str:
        from loopty.ir.arr import Arr

        if isinstance(array, Arr):
            return "an Arr, on the host"
        if isinstance(array, np.ndarray) or on_a_device(array):
            return _where(array)
        return f"a {type(array).__name__}"

    def _dtype_refusal(self, name: str, got: np.dtype, want: np.dtype, typ: Any) -> str:
        from loopty.ir.contract import _shown_sort, integral_sort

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

    def _require_offsets(
        self,
        name: str,
        offsets: Any,
        want: np.dtype | None,
        *,
        synthetic: bool = False,
    ) -> np.dtype:
        got = np.dtype(offsets.dtype)
        flex = synthetic and (
            self._context is not None or self._is_count_free_ragged(name)
        )
        if want is not None and got != want:
            if not (flex and got in (np.dtype(np.int32), np.dtype(np.int64))):
                if self._context is None:
                    from loopty.ir.contract import stored_array

                    stored_array(f"{name}.offsets", offsets, want)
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
        if self._context is not None:
            self._require_device_offset(f"offsets of {name}", offsets, got)
            if offsets.context != self._context:
                raise TypeError(
                    f"the offsets of {name} are in another OpenCL context than the "
                    "queue this call was compiled for: make them with that queue"
                )
        return got

    def _require_domain(
        self, name: str, typ: Any, value: Any
    ) -> np.dtype | None:
        from loopty.ir.arr import Arr

        if self._context is not None:
            raise TypeError(
                f"the argument {name} is an array over the domain {typ.domain}, "
                "which a compiled call on a device does not take yet: its cells "
                "are laid out by the domain on the host. Run the schedule with "
                "LoopyExecutor(queue=queue).run(...)"
            )
        if not (isinstance(value, Arr) and value.domain is not None):
            return None  # the contract names what an array over a domain needs
        _is_strided, idx_override = self._require_array(name, value.numpy(), typ)
        return idx_override


    def _sized_at(
        self, sizes: Mapping[str, int], supplied: Mapping[str, Any], queue: Any
    ) -> dict[str, Any]:
        """What a call at ``sizes`` needs beside its arrays, made once per size."""
        from loopty.ir.arr import Arr

        domains = frozenset(
            name
            for name, value in supplied.items()
            if isinstance(value, Arr) and value.domain is not None
        )
        aside = any(self._plan.set_aside(name) for name in supplied)
        key = (tuple(sorted(sizes.items())), domains, aside)
        with self._lock:
            kept = self._sized.get(key)
            if kept is not None:
                return kept
            made = self._make_sized(sizes, supplied, aside, queue)
            pkg = _pkg()
            sized_kept = getattr(pkg, "_SIZED_KEPT", _SIZED_KEPT)
            if len(self._sized) >= sized_kept:
                # Made again at little cost: the build, the walk's typing and the
                # executors are kept apart from the sizes.
                self._sized.clear()
            self._sized[key] = made
            return made

    def _make_sized(
        self,
        sizes: Mapping[str, int],
        supplied: Mapping[str, Any],
        aside: bool,
        queue: Any,
    ) -> dict[str, Any]:
        from loopty.backends.executor import (
            _declared_layouts,
            _off_the_stack,
        )
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import NeedsHostValues, refuse_where_native_does

        term, lowering = self._term, self._lowering
        self._check_compiled_assumptions(sizes)
        if term.temporaries:
            self._check_compiled_temporaries(sizes)
        refused: Any = None
        replayed_for = term.name
        replayed_because: Any = None
        need_full_refusal = True
        fast_refusal = getattr(self, "_compiled_refusal_fast", None)
        if fast_refusal is not None:
            from loopty.ir.library import _VERSION

            ver, outside_preds = fast_refusal
            if _VERSION[0] == ver:
                if not outside_preds:
                    need_full_refusal = False
                elif all(
                    p.param_names.issubset(sizes) for p in outside_preds
                ) and not any(p(sizes) for p in outside_preds):
                    need_full_refusal = False
        if need_full_refusal:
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
        empty_launch = self._is_empty_launch(sizes)
        made: dict[str, Any] = {
            "layouts": layouts,
            "values": values,
            "refusal": refused,
            "empty_launch": empty_launch,
        }
        if refused is _NEEDS_VALUES:
            made["replayed_for"] = replayed_for
            made["replayed_because"] = replayed_because
        if self._context is not None:
            import pyopencl.array as cla

            dev_fixed: dict[str, Any] = {}
            for name, value in fixed.items():
                if isinstance(value, np.ndarray):
                    dev_arr = cla.to_device(queue, value)
                    dev_fixed[name] = dev_arr
                else:
                    dev_fixed[name] = value
            made["fixed"] = dev_fixed
            return made
        made["fixed"] = fixed
        if term.temporaries:
            lengths = {
                arg: fixed[arg] for arg in lowering.temporary_sizes.values()
            }
            heap_kernel, heap = _off_the_stack(self._kernel, term, supplied, lengths)
            made["heap"] = heap
            made["kernel"] = heap_kernel
            made["executor"] = self._heap(frozenset(heap), (supplied, lengths))
        return made

    def _heap(
        self,
        moved: frozenset[str],
        at: tuple[Mapping[str, Any], Mapping[str, int]] | None,
    ) -> Any:
        """The executor of the kernel with the arrays ``moved`` on the heap, built..."""
        from loopty.backends.executor import _off_the_stack, _quiet_parameter_finder
        from loopty.backends.names import executor as safe_executor
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        with self._lock:
            executor = self._heaps.get(moved)
            if executor is None:
                supplied, lengths = at if at is not None else (None, None)
                kernel, _heap = _off_the_stack(
                    self._kernel, self._term, supplied, lengths
                )
                with (
                    declining(),
                    naming_the_fix(self._lowering),
                    _quiet_parameter_finder(),
                ):
                    executor = safe_executor(kernel)
                self._build(executor)
                self._heaps[moved] = executor
            return executor

    def _value_check_causes(
        self, sized: Mapping[str, Any], sizes: Mapping[str, int]
    ) -> list[str]:
        """Describe the accesses, spans, or conversions needing value checks."""
        from loopty.verify.refusal import (
            _listed,
            _said,
            resting_accesses,
            undecided_accesses,
            wrapping_conditions,
            wrapping_spans,
        )

        term = self._term
        stmt = sized.get("replayed_for", term.name)
        causes: list[str] = []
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
        return causes

    def _say_slow(self, sized: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        """Say once per compiled call that it replays the body (:class:`SlowCall`)."""
        if self._said_slow[0]:
            return
        self._said_slow[0] = True
        import warnings

        causes = self._value_check_causes(sized, sizes)
        why = ". It also checks ".join(causes)
        warnings.warn(
            SlowCall(
                f"{self._display()}: a call at these sizes runs the body in "
                f"Python on its arguments before the kernel, to check {why}"
            ),
            stacklevel=3,
        )

    def _refuse_on_values(
        self,
        supplied: Mapping[str, Any],
        *,
        sized: Mapping[str, Any] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> None:
        """A call whose refusal question its values decide: the host's, or none."""
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import refuse_where_native_does

        if self._context is not None:
            detail = ""
            if sized is not None and sizes is not None:
                causes = self._value_check_causes(sized, sizes)
                locs: list[str] = []
                for s in self._term.stmts:
                    if s.where and s.where not in locs:
                        locs.append(s.where)
                loc_str = f" (at {', '.join(locs[:3])})" if locs else ""
                if causes:
                    detail = f"\nOffending checks{loc_str}: " + "; ".join(causes)
            raise ValueError(
                f"{self._term.name} has an access or a conversion whose safety "
                "its argument values decide at these sizes, which the native "
                "run checks by running the body on them. A compiled call on a "
                "device does not copy its arguments to the host to do that: "
                "run it with LoopyExecutor(queue=queue).run(...) on numpy "
                "arrays, or state the bound that decides it (lanky check "
                f"names the access){detail}"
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


    def _call(
        self,
        supplied: Mapping[str, Any],
        sized: Mapping[str, Any],
        queue: Any,
        launch_wait: list[Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The kernel's arguments for one call, and the flags of its checked points."""
        from loopty.backends.executor import _as_scalar
        from loopty.ir.arr import Arr
        from loopty.ir.term import ArrType

        plan, lowering = self._plan, self._lowering
        device = self._context is not None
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
            elif on_a_device(value) or (
                isinstance(value, np.ndarray)
                and (value.ndim or isinstance(plan.types.get(name), ArrType))
            ):
                call[name] = value
            else:
                call[name] = _as_scalar(value, plan.dtypes.get(name))
        for fname, fval in sized["fixed"].items():
            if device and on_a_device(fval):
                launch_wait.extend(getattr(fval, "events", ()))
            call[fname] = fval
        for name, owner in self._term.stored_counts:
            if name in plan.declared:
                lengths = self._row_lengths(name, owner, supplied, queue, launch_wait)
                if device and on_a_device(lengths):
                    launch_wait.extend(getattr(lengths, "events", ()))
                call[name] = lengths
        flags: dict[str, Any] = {}
        for flag in lowering.checks:
            dtype = plan.dtypes.get(flag, np.dtype(np.int32))
            if device:
                import pyopencl.array as cla

                buf = cla.zeros(queue, 1, dtype)
                launch_wait.extend(getattr(buf, "events", ()))
                flags[flag] = buf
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
                pad = self._pad(np.dtype(value.dtype), queue)
                if device and on_a_device(pad):
                    launch_wait.extend(getattr(pad, "events", ()))
                call[name] = pad
        return call, flags

    def _pad(self, dtype: np.dtype, queue: Any = None) -> Any:
        with self._lock:
            pad = self._pads.get(dtype)
            if pad is None:
                if self._context is not None:
                    import pyopencl.array as cla

                    pad = cla.zeros(queue, 1, dtype)
                else:
                    pad = np.zeros(1, dtype)
                self._pads[dtype] = pad
            return pad

    def _row_lengths(
        self,
        name: str,
        owner: str,
        supplied: Mapping[str, Any],
        queue: Any,
        launch_wait: list[Any],
    ) -> Any:
        """The physical row lengths of the ragged ``owner``, for a program's check."""
        from loopty.backends.device_contract import row_lengths
        from loopty.ir.arr import Arr

        value = supplied[owner]
        dtype = self._plan.dtypes.get(name, np.dtype(np.int64))
        if isinstance(value, Rows) and value.on_device:
            return row_lengths(queue, value, dtype, wait_for=launch_wait or None)
        if isinstance(value, Rows):
            return np.diff(value.offsets).astype(dtype)
        if isinstance(value, Arr) and value.is_ragged:
            return value.counts.astype(dtype)
        raise ValueError(f"the ragged argument {owner} needs its physical row offsets")
