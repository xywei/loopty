"""Core ``_Decorated``, ``Kernel``, ``KernelTheory``, and ``@kernel`` decorator."""

from __future__ import annotations

import functools
import inspect
import os
import sys
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, overload

from loopty import _lazy_module
from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.kernel.annotations import (
    _annotation_view,
    _annotations,
    _apply_precision_overrides,
    _capture_annotation_locals,
    _has_loop_opcode,
    _has_subscript_store,
    _is_real_sort,
    _normalize_precision_dtype,
    _rewrite_term_accum_dtype,
    _theorems,
    _warn_shadowed,
)
from loopty.ir.kernel.body_locals import (
    _bare_body_size_symbols,
    _compile_body_locals_fn,
    _eval_body_arr_specs,
    _needs_while_bounded_rewrite,
    _parse_kernel_def_ast,
    _resolve_body_size_bindings,
)
from loopty.ir.kernel.compilation import (
    _cast_facts,
    _KernelCompileMixin,
    _public_schedules,
    cited_claim_facts,
    schedule_facts,
)
from loopty.ir.kernel.execution import _KernelExecutionMixin
from loopty.ir.kernel.facts import _is_verify_fact_owner, _KernelFactsMixin

if TYPE_CHECKING:
    import ast

    from lanky.ledger import Fact

    from loopty.ir.arr import ArrSpec
    from loopty.ir.specialize import ConstSpec, DType
    from loopty.ir.term import ArrType, Term

_arr: Any = _lazy_module("loopty.ir.arr", globals(), "_arr")
_compose: Any = _lazy_module("loopty.ir.compose", globals(), "_compose")
_specialize: Any = _lazy_module("loopty.ir.specialize", globals(), "_specialize")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_trace: Any = _lazy_module("loopty.ir.trace", globals(), "_trace")
_lanky_check: Any = _lazy_module("lanky.check", globals(), "_lanky_check")
_lanky_plugins: Any = _lazy_module("lanky.plugins", globals(), "_lanky_plugins")
_lanky_terms: Any = _lazy_module("lanky.terms", globals(), "_lanky_terms")


#: Guards the choice of the one term a kernel keeps (:meth:`_Decorated._keep`).
_KEEPING = threading.Lock()


class _Decorated:
    """What ``@kernel`` and ``@program`` have in common: a wrapped function."""

    def __init__(
        self, fn: Any, *, _annotation_locals: dict[str, Any] | None = None
    ) -> None:
        sig = inspect.signature(fn)
        for pname in sig.parameters:
            if pname in ("queue", "wait_for"):
                raise TypeError(
                    f"{fn.__name__} has a parameter called {pname!r}, which Loopty "
                    "reserves for compiled/OpenCL launch calls (queue, wait_for). "
                    "Rename the parameter"
                )
        self.fn = fn
        functools.update_wrapper(self, fn)
        code = fn.__code__
        self._base_name = fn.__name__
        self.path = code.co_filename
        self.line = code.co_firstlineno
        self.where = f"{os.path.basename(code.co_filename)}:{code.co_firstlineno}"
        self.qualname = getattr(fn, "__qualname__", fn.__name__)
        self.module = (
            _lanky_check.module_name(code.co_filename)
            or getattr(fn, "__module__", "")
            or ""
        )
        self._annotation_locals: dict[str, Any] = dict(_annotation_locals or {})
        self._raw_annotations_cache: dict[str, Any] | None = None
        #: The digest of what the object was first read from (:meth:`_first_read`).
        self._seen_as: str | None = None

    def _first_read(self) -> None:
        """Note what the source is made of before anything read from it is kept."""

    # {{{ handles

    def __getattr__(self, name: str) -> Any:
        """A loop, an array, a call or a size of the source, by its short form."""
        if name.startswith("__") or "fn" not in self.__dict__:
            raise AttributeError(name)
        from loopty.ir.handles import short_name, underscored

        if name.startswith("_"):
            raise AttributeError(underscored(self, name))

        return short_name(self, name)

    def __dir__(self) -> list[str]:
        names: list[str] = []
        try:
            from loopty.ir.handles import scope

            names = dir(scope(self))
        except Exception:  # noqa: BLE001 - a body that cannot be traced lists none
            names = []
        return sorted({*object.__dir__(self), *names})

    @property
    def loops(self) -> Any:
        """The loops of the source by name, the long form: ``reconstruct.loops.i``."""
        from loopty.ir.handles import scope

        return scope(self).loops

    @property
    def arrays(self) -> Any:
        """The arrays by name, the long form: ``l2p.arrays.R``."""
        from loopty.ir.handles import scope

        return scope(self).arrays

    @property
    def calls(self) -> Any:
        """The calls by the callee's name, the long form: ``l2p.calls.unpack``."""
        from loopty.ir.handles import scope

        return scope(self).calls

    @property
    def sizes(self) -> Any:
        """The sizes by name, the long form: ``mass_action.sizes.nc``."""
        from loopty.ir.handles import scope

        return scope(self).sizes

    # }}}

    @property
    def definition(self) -> str:
        """``spmv.scan@69``: the module, the qualified name and the line."""
        name = f"{self.module}.{self.qualname}" if self.module else self.qualname
        return f"{name}@{self.line}"

    @property
    def _raw_annotations(self) -> dict[str, Any]:
        """The raw evaluated annotations before ``DType`` / ``Const`` resolution."""
        if self._raw_annotations_cache is not None:
            return dict(self._raw_annotations_cache)
        self._first_read()
        from loopty.ir.table import annotation_tables
        from loopty.math import as_traced

        eval_fn = _annotation_view(self.fn, self._annotation_locals)
        with annotation_tables() as tables:
            # The finite proof-by-enumeration path instantiates literal conjuncts.
            evaluated = (
                _lanky_terms.evaluate_annotations(eval_fn)
                if self.uses
                else _annotations(eval_fn)
            )
        self._annotation_tables = tables
        for name, annotation in evaluated.items():
            if name == "return" or not isinstance(annotation, SUBSCRIPT_TYPES):
                continue
            constructor = annotation.aggregate
            if (
                isinstance(constructor, VAR_TYPES)
                and constructor.name not in evaluated
                and constructor.name not in self.fn.__globals__
                and constructor.name not in self._annotation_locals
            ):
                raise _trace.TraceError(
                    f"the annotation of {name} in {self.qualname} uses "
                    f"{constructor.name}, which is undefined in the module. "
                    f"Import {constructor.name} at module level"
                )
        if "return" in evaluated:
            evaluated["return"] = as_traced(evaluated["return"])
        self._raw_annotations_cache = dict(evaluated)
        return dict(evaluated)

    @property
    def annotations(self) -> dict[str, Any]:
        """The annotations, evaluated and specialized for any ``DType`` / ``Const``."""
        raw = self._raw_annotations
        type_bindings = getattr(self, "_type_bindings", {})
        const_values = self._effective_const_values_for_annotations()
        out = _specialize.substitute_annotations(raw, type_bindings, const_values)
        precision_overrides = getattr(self, "_precision_overrides", None)
        if precision_overrides:
            out = _apply_precision_overrides(out, precision_overrides, self.qualname)
        return out

    def _effective_const_values_for_annotations(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        own_consts = getattr(self, "_const_values", {})
        const_params = getattr(self, "const_params", {})
        for cname, (_spec, default) in const_params.items():
            if cname in own_consts:
                out[cname] = own_consts[cname]
            elif default is not inspect.Parameter.empty:
                out[cname] = default
        return out

    @property
    def term(self) -> Term:
        """The traced term, built once and kept. A trace error names its source."""
        if self._term is None:
            try:
                self._keep(self._traced(), again=False)
            except AttributeError as exc:
                # An AttributeError escaping a property invokes handle lookup,
                # which needs this very term. Keep the original body error.
                message = f"{self.qualname}: {type(exc).__name__}: {exc}"
                raise _trace.TraceError(message) from exc
        assert self._term is not None
        return self._term

    def _traced(self) -> Term:
        raise NotImplementedError

    def trace(self) -> Term:
        """Trace the body against a generic point, keep its term and return it."""
        return self._keep(self._traced(), again=True)

    def _keep(self, traced: Term, *, again: bool) -> Term:
        """Keep a term. Of several threads that trace at once, all get the first's."""
        with _KEEPING:
            if again or self._term is None:
                self._facts = None
                self._term = traced
            return self._term

    @property
    def unbound_type_params(self) -> tuple[DType, ...]:
        """``DType`` parameters not yet bound by :meth:`specialize`."""
        return tuple(dt for dt in self.type_params if dt not in self._type_bindings)

    @property
    def unbound_const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``Const[...]`` parameters not yet bound by :meth:`specialize`."""
        return {
            name: entry
            for name, entry in self.const_params.items()
            if name not in self._const_values
        }

    @property
    def is_generic(self) -> bool:
        """Whether unbound ``DType`` or ``Const`` parameters remain."""
        return bool(self.unbound_type_params or self.unbound_const_params)

    @property
    def is_specialized(self) -> bool:
        """Whether any ``DType`` or ``Const`` binding has been applied."""
        return bool(self._type_bindings or self._const_values)

    def specialize(
        self, mapping: dict[Any, Any] | None = None, /, **bindings: Any
    ) -> Any:
        """Return a cached specialized object with ``DType``/``Const`` bindings."""
        combined: list[tuple[Any, Any]] = []
        if mapping is not None:
            if not hasattr(mapping, "items"):
                raise TypeError(
                    "specialize() positional argument must be a mapping, "
                    f"got {type(mapping).__name__}"
                )
            combined.extend(mapping.items())
        combined.extend(bindings.items())
        if not combined:
            return self

        origin = self._origin if self._origin is not None else self
        by_name: dict[str, DType] = {dt.name: dt for dt in origin.type_params}
        consts = origin.const_params
        merged_types = dict(self._type_bindings)
        merged_consts = dict(self._const_values)

        for key, value in combined:
            if isinstance(key, _specialize.DType):
                dt = by_name.get(key.name)
                if dt is None or dt != key:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType parameter {key!r}; "
                        f"specializable parameters are: {known}"
                    )
                merged_types[dt] = dt.check(value)
            elif isinstance(key, str):
                if key in by_name:
                    dt = by_name[key]
                    merged_types[dt] = dt.check(value)
                elif key in consts:
                    spec, _default = consts[key]
                    merged_consts[key] = spec.check(value, key)
                else:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType or Const parameter {key!r}; "
                        f"specializable parameters are: {known}"
                    )
            else:
                raise TypeError(
                    f"specialize() keys must be DType or str, got {key!r}"
                )

        if (
            merged_types == self._type_bindings
            and merged_consts == self._const_values
        ):
            return self

        ordered_types = {
            dt: merged_types[dt] for dt in origin.type_params if dt in merged_types
        }
        ordered_consts = {
            name: merged_consts[name] for name in consts if name in merged_consts
        }
        prec_overrides = getattr(self, "_precision_overrides", None) or {}
        accum_dtype = getattr(self, "_accum_dtype", None)
        cache_key = (
            tuple(ordered_types.items()),
            tuple(ordered_consts.items()),
            tuple(sorted(prec_overrides.items())),
            accum_dtype,
        )
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached
        extra_kw: dict[str, Any] = {}
        if isinstance(self, Kernel):
            extra_kw["_precision_overrides"] = prec_overrides or None
            extra_kw["_accum_dtype"] = accum_dtype
            extra_kw["non_polyhedral"] = origin.non_polyhedral
        specialized = type(self)(
            origin.fn,
            uses=origin.uses,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values=ordered_consts,
            _warn=False,
            **extra_kw,
        )
        origin._specializations[cache_key] = specialized
        return specialized

    def __getitem__(self, item: Any) -> Any:
        """Positional specialization of unbound ``DType``s: ``obj[np.complex128]``."""
        items = item if isinstance(item, tuple) else (item,)
        unbound = self.unbound_type_params
        if not unbound:
            raise TypeError(
                f"{self.qualname} has no unbound DType parameters to specialize"
            )
        if len(items) > len(unbound):
            names = ", ".join(dt.name for dt in unbound)
            raise TypeError(
                f"{self.qualname} takes at most {len(unbound)} DType binding(s) "
                f"({names}), got {len(items)}"
            )
        return self.specialize(
            {dt: val for dt, val in zip(unbound, items, strict=False)}
        )


class Kernel(
    _KernelExecutionMixin,
    _KernelCompileMixin,
    _KernelFactsMixin,
    _Decorated,
):
    """A decorated kernel: callable natively, traceable, registered."""

    def __init__(
        self,
        fn: Any,
        *,
        uses: Any = (),
        non_polyhedral: bool = False,
        within: float | None = None,
        tie_margin: float | None = None,
        bounds: Mapping[str, Any] | None = None,
        _origin: Kernel | None = None,
        _type_bindings: dict[DType, Any] | None = None,
        _const_values: dict[str, Any] | None = None,
        _precision_overrides: Mapping[str, Any] | None = None,
        _accum_dtype: Any = None,
        _warn: bool = True,
        _annotation_locals: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(non_polyhedral, bool):
            raise TypeError(
                f"@kernel(non_polyhedral=...) expects a bool, got {non_polyhedral!r}"
            )
        if _annotation_locals is None:
            if _origin is not None:
                _annotation_locals = _origin._annotation_locals
            else:
                _annotation_locals = _capture_annotation_locals(fn, sys._getframe(1))
        super().__init__(fn, _annotation_locals=_annotation_locals)
        self._origin: Kernel | None = _origin
        #: How far the kernel may be from its meaning in real numbers, or ``None``.
        self._tolerance: Any = None
        if _origin is not None:
            self._tolerance = _origin._tolerance
        elif not (within is None and tie_margin is None and bounds is None):
            from loopty.ir.tolerance import Tolerance

            self._tolerance = Tolerance.of(within, tie_margin, bounds)
            self._tolerance.check_names(inspect.signature(fn).parameters, fn.__name__)
        self._non_polyhedral: bool = (
            _origin._non_polyhedral if _origin is not None else non_polyhedral
        )
        self._type_bindings: dict[DType, Any] = dict(_type_bindings or {})
        self._const_values: dict[str, Any] = dict(_const_values or {})
        self._precision_overrides: dict[str, Any] = dict(_precision_overrides or {})
        self._accum_dtype: Any = _accum_dtype
        self._specializations: dict[tuple[Any, ...], Kernel] = {}
        self._type_params_cache: tuple[DType, ...] | None = None
        self._const_params_cache: dict[str, tuple[ConstSpec, Any]] | None = None
        self._param_dtypes_cache: dict[str, DType] | None = None
        self._is_composition_cache: bool | None = None
        self._term: Term | None = None
        self._facts: tuple[Fact, ...] | None = None
        self._arg_types: dict[str, Any] | None = None
        self._raw_body_annotations_cache: dict[str, ArrSpec] | None = None
        self._body_parsed_cache: tuple[ast.FunctionDef, int, int] | None = None
        self._body_annotations_cache: dict[str, ArrSpec] | None = None
        self._body_size_errors_cache: dict[tuple[str, str], str] | None = None
        self._bare_size_symbols_cache: tuple[str, ...] | None = None
        self._exec_fn_cache: Any = None
        self._local_types_cache: dict[str, ArrType] | None = None
        self._anchors_cache: Any = None
        self._lir_lowered_cache: Any = None
        if (
            self._type_bindings
            or self._const_values
            or self._precision_overrides
            or self._accum_dtype is not None
        ):
            base = _origin if _origin is not None else self
            label_parts: list[str] = []
            suffix_parts: list[str] = []
            if self._type_bindings or self._const_values:
                lbl, sfx = _specialize.format_specialization(
                    self._type_bindings, self._const_values
                )
                if lbl:
                    label_parts.append(lbl)
                if sfx:
                    suffix_parts.append(sfx)
            if self._precision_overrides:
                for k, v in sorted(self._precision_overrides.items()):
                    vname = _specialize._dtype_label(v)
                    if k == "*":
                        label_parts.append(f"precision={vname}")
                        suffix_parts.append(vname)
                    else:
                        label_parts.append(f"{k}={vname}")
                        suffix_parts.append(f"{k}_{vname}")
            if self._accum_dtype is not None:
                aname = _specialize._dtype_label(self._accum_dtype)
                label_parts.append(f"accum={aname}")
                suffix_parts.append(f"{aname}acc")
            self.__name__ = f"{base._base_name}__{'__'.join(suffix_parts)}"
            self.qualname = f"{base.qualname}[{', '.join(label_parts)}]"
        #: The theorems the kernel cites (``@kernel(uses=[...])``), offered as
        #: hypotheses where its postcondition is decided, and applied to it
        #: (:mod:`loopty.verify.dataflow`).
        self.uses = _theorems(uses, self.qualname) if _origin is None else _origin.uses
        if _warn:
            _warn_shadowed(self)

    # {{{ body-level local array declarations

    @property
    def _raw_body_annotations(self) -> dict[str, ArrSpec]:
        """Raw evaluated top-level body ``name: Arr[...]`` declarations."""
        if self._origin is not None:
            return self._origin._raw_body_annotations
        if self._raw_body_annotations_cache is None:
            self._first_read()
            specs, parsed = _eval_body_arr_specs(
                self.fn, self._annotation_locals, self.qualname
            )
            # In this order: another thread that finds the first needs the second.
            self._body_parsed_cache = parsed
            self._raw_body_annotations_cache = specs
        return dict(self._raw_body_annotations_cache)

    @property
    def body_annotations(self) -> dict[str, ArrSpec]:
        """Top-level body ``name: Arr[...]`` declarations, specialized."""
        if self._body_annotations_cache is not None:
            return dict(self._body_annotations_cache)
        raw = self._raw_body_annotations
        if not raw:
            self._body_size_errors_cache = {}
            self._body_annotations_cache = {}
            return {}
        const_values = self._effective_const_values_for_annotations()
        out = _specialize.substitute_annotations(
            raw, self._type_bindings, const_values
        )
        if self._precision_overrides:
            out = _apply_precision_overrides(
                out, self._precision_overrides, self.qualname
            )
        origin = self._origin if self._origin is not None else self
        parsed = origin._body_parsed_cache
        size_errors: dict[tuple[str, str], str] = {}
        if parsed is not None:
            func_node, _start_lineno, _indent = parsed
            out, size_errors = _resolve_body_size_bindings(
                origin.fn,
                func_node,
                out,
                self.annotations,
                const_values,
                origin._annotation_locals,
            )
        self._body_size_errors_cache = size_errors
        self._body_annotations_cache = out
        return dict(out)

    @property
    def _body_size_errors(self) -> dict[tuple[str, str], str]:
        """Validation errors for invalid body-computed local size symbols."""
        if self._body_size_errors_cache is None:
            _ = self.body_annotations
        return dict(self._body_size_errors_cache or {})

    @property
    def _bare_size_symbols(self) -> tuple[str, ...]:
        """Annotation size symbols referenced bare in the body of this kernel."""
        if self._origin is not None:
            return self._origin._bare_size_symbols
        if self._bare_size_symbols_cache is None:
            raw = self._raw_body_annotations
            if not raw or self._body_parsed_cache is None:
                self._bare_size_symbols_cache = ()
            else:
                func_node, _start_lineno, _indent = self._body_parsed_cache
                self._bare_size_symbols_cache = _bare_body_size_symbols(
                    self.fn, func_node, self._raw_annotations
                )
        return self._bare_size_symbols_cache

    def refine_precision(
        self,
        precision: Any = None,
        *,
        accum: Any = None,
    ) -> Kernel:
        """Return a cached kernel with ``Real`` / floating types refined.

        Supports both ``DType(..., default=Real)`` kernels and plain ``Real``
        kernels, uniform precision (e.g. ``"fp32"``, ``"fp16"``, ``np.float32``),
        per-array mixed-precision mappings (e.g. ``{"x": "fp16", "out": "fp32"}``),
        and explicit reduction accumulator dtypes (e.g. ``accum="fp32"``).
        """
        origin = self._origin if self._origin is not None else self
        all_names = (
            set(origin._raw_annotations) - {"return"}
        ) | set(origin._raw_body_annotations)

        overrides: dict[str, Any] = dict(self._precision_overrides)
        merged_types = dict(self._type_bindings)
        accum_dt = (
            _normalize_precision_dtype(accum)
            if accum is not None
            else self._accum_dtype
        )

        if precision is not None:
            if isinstance(precision, Mapping):
                for key, val in precision.items():
                    if key in ("*", "default"):
                        overrides["*"] = _normalize_precision_dtype(val)
                    else:
                        if key not in all_names:
                            known = ", ".join(sorted(all_names)) or "none"
                            raise KeyError(
                                f"{origin.qualname} has no parameter or local array "
                                f"{key!r}; known names: {known}"
                            )
                        overrides[key] = _normalize_precision_dtype(val)
                if "*" in overrides:
                    for dt in origin.type_params:
                        if dt.kind in (None, "floating", "inexact", "signed"):
                            merged_types[dt] = dt.check(overrides["*"])
            else:
                norm_dt = _normalize_precision_dtype(precision)
                # Bind floating DType params when present AND set wildcard for Real
                bound_any_dt = False
                for dt in origin.type_params:
                    if dt.kind in (None, "floating", "inexact", "signed"):
                        merged_types[dt] = dt.check(norm_dt)
                        bound_any_dt = True
                if not bound_any_dt or any(
                    _is_real_sort(sort) or _specialize.is_complex_sort(sort)
                    for k, sort in (
                        (k, ann.dtype if isinstance(ann, _arr.ArrSpec) else ann)
                        for k, ann in (
                            *origin._raw_annotations.items(),
                            *origin._raw_body_annotations.items(),
                        )
                    )
                    if k != "return"
                ):
                    overrides["*"] = norm_dt

        # Validate overrides eagerly so non-floating params fail immediately
        if overrides:
            probe_params = _specialize.substitute_annotations(
                origin._raw_annotations,
                merged_types,
                self._effective_const_values_for_annotations(),
            )
            _apply_precision_overrides(probe_params, overrides, origin.qualname)
            if origin._raw_body_annotations:
                probe_body = _specialize.substitute_annotations(
                    origin._raw_body_annotations,
                    merged_types,
                    self._effective_const_values_for_annotations(),
                )
                _apply_precision_overrides(probe_body, overrides, origin.qualname)

        if (
            merged_types == self._type_bindings
            and overrides == self._precision_overrides
            and accum_dt == self._accum_dtype
        ):
            return self

        ordered_types = {
            dt: merged_types[dt] for dt in origin.type_params if dt in merged_types
        }
        ordered_consts = {
            name: self._const_values[name]
            for name in origin.const_params
            if name in self._const_values
        }
        cache_key = (
            tuple(ordered_types.items()),
            tuple(ordered_consts.items()),
            tuple(sorted(overrides.items())),
            accum_dt,
        )
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached
        refined = Kernel(
            origin.fn,
            uses=origin.uses,
            non_polyhedral=origin.non_polyhedral,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values=ordered_consts,
            _precision_overrides=overrides or None,
            _accum_dtype=accum_dt,
            _warn=False,
        )
        origin._specializations[cache_key] = refined
        return refined

    @property
    def local_types(self) -> dict[str, ArrType]:
        """Resolved :class:`~loopty.ir.term.ArrType` for each body ``name: Arr[...]``.
        """
        if self._local_types_cache is None:
            body_ann = self.body_annotations
            if not body_ann:
                self._local_types_cache = {}
            else:
                param_ann = dict(self.annotations)
                param_ann.pop("return", None)
                all_ann = {**param_ann, **body_ann}
                self._local_types_cache = {
                    name: _trace.array_type(spec, all_ann, name)
                    for name, spec in body_ann.items()
                }
        return self._local_types_cache

    def _exec_function(self) -> Any:
        """Callable body, injecting body locals and ``while_bounded`` lambdas."""
        if self._origin is not None:
            return self._origin._exec_function()
        if self._exec_fn_cache is None:
            raw = self._raw_body_annotations
            parsed = self._body_parsed_cache
            need_wb = False
            if (
                "while_bounded" in self.fn.__code__.co_names
                or "while_bounded" in self.fn.__code__.co_freevars
            ):
                if parsed is None:
                    parsed = _parse_kernel_def_ast(self.fn)
                    if parsed is not None:
                        self._body_parsed_cache = parsed
                if parsed is not None:
                    need_wb = _needs_while_bounded_rewrite(parsed[0])
            if (not raw and not need_wb) or parsed is None:
                self._exec_fn_cache = self.fn
            else:
                self._exec_fn_cache = _compile_body_locals_fn(
                    self.fn,
                    parsed,
                    frozenset(raw),
                    self._bare_size_symbols if raw else (),
                )
        return self._exec_fn_cache

    # }}}

    # {{{ specialization: DType & Const

    @property
    def _is_composition(self) -> bool:
        """Whether this kernel composes sub-``@kernel`` calls via ``ir.compose``."""
        if self._origin is not None:
            return self._origin._is_composition
        cached = self._is_composition_cache
        if cached is not None:
            return cached
        raw = inspect.get_annotations(self.fn, eval_str=False)
        sig = inspect.signature(self.fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        unannotated = [p.name for p in params if p.name not in raw]
        has_store = _has_subscript_store(self.fn)
        if unannotated:
            if has_store and not self.callees():
                result = False
            elif _has_loop_opcode(self.fn) and not self.callees():
                result = False
            else:
                result = True
        else:
            code = self.fn.__code__
            uses_arr_zeros = (
                "zeros" in code.co_names or "zeros_like" in code.co_names
            )
            result = (
                not has_store
                and not _has_loop_opcode(self.fn)
                and uses_arr_zeros
                and bool(self.callees())
            )
        self._is_composition_cache = result
        return result

    @property
    def type_params(self) -> tuple[DType, ...]:
        """The ``DType`` parameters declared on this kernel (and its callees)."""
        if self._type_params_cache is None:
            if self._origin is not None:
                self._type_params_cache = self._origin.type_params
            elif self._is_composition:
                found: list[DType] = []
                by_name: dict[str, DType] = {}

                def add(dt: DType) -> None:
                    existing = by_name.get(dt.name)
                    if existing is None:
                        by_name[dt.name] = dt
                        found.append(dt)

                try:
                    raw = self._raw_annotations
                except Exception:  # noqa: BLE001
                    raw = {}
                for dt in _specialize.extract_type_params(raw):
                    add(dt)
                for callee in self.callees():
                    for dt in callee.unbound_type_params:
                        add(dt)
                self._type_params_cache = tuple(found)
            else:
                combined = {**self._raw_annotations, **self._raw_body_annotations}
                self._type_params_cache = _specialize.extract_type_params(combined)
        return self._type_params_cache

    @property
    def _own_const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``Const[...]`` parameters declared directly on this kernel's signature."""
        try:
            raw = self._raw_annotations
        except Exception:  # noqa: BLE001
            raw = {}
        return _specialize.extract_const_params(self.fn, raw)

    @property
    def const_params(self) -> dict[str, tuple[ConstSpec, Any]]:
        """``{name: (ConstSpec, default)}`` for every ``Const[...]`` parameter."""
        if self._const_params_cache is None:
            if self._origin is not None:
                self._const_params_cache = dict(self._origin.const_params)
            elif self._is_composition:
                out = self._own_const_params
                sig_names = set(inspect.signature(self.fn).parameters)
                for callee in self.callees():
                    for cname, entry in callee.unbound_const_params.items():
                        if cname not in out and cname not in sig_names:
                            out[cname] = entry
                self._const_params_cache = out
            else:
                self._const_params_cache = _specialize.extract_const_params(
                    self.fn, self._raw_annotations
                )
        return dict(self._const_params_cache)

    @property
    def _param_dtypes(self) -> dict[str, DType]:
        """Map each parameter whose annotation uses a ``DType`` to that ``DType``."""
        if self._is_composition:
            if self._param_dtypes_cache is not None:
                return dict(self._param_dtypes_cache)
            out: dict[str, DType] = {}
            try:
                raw = self._raw_annotations
            except Exception:  # noqa: BLE001
                raw = {}
            for pname, ann in raw.items():
                if pname == "return":
                    continue
                if isinstance(ann, _specialize.DType):
                    out[pname] = ann
                elif isinstance(ann, _arr.ArrSpec) and isinstance(
                    ann.dtype, _specialize.DType
                ):
                    out[pname] = ann.dtype
            if self.type_params:
                from loopty.ir.compose import record_program_param_dtypes

                inferred = record_program_param_dtypes(self)
                for pname, dt in inferred.items():
                    out.setdefault(pname, dt)
            self._param_dtypes_cache = out
            return dict(out)
        out = {}
        for name, ann in self._raw_annotations.items():
            if name == "return":
                continue
            if isinstance(ann, _specialize.DType):
                out[name] = ann
            elif isinstance(ann, _arr.ArrSpec) and isinstance(
                ann.dtype, _specialize.DType
            ):
                out[name] = ann.dtype
        return out

    def _effective_const_values(self) -> dict[str, Any]:
        """Concrete values for all ``Const`` parameters (bound values + defaults)."""
        out: dict[str, Any] = {}
        own_consts = self._own_const_params if self._is_composition else None
        for name, (_spec, default) in self.const_params.items():
            if name in self._const_values:
                out[name] = self._const_values[name]
            elif default is not inspect.Parameter.empty:
                out[name] = default
            elif own_consts is None or name in own_consts:
                raise _trace.TraceError(
                    f"{self.qualname}: Const parameter {name} has no default; "
                    f"bind it with .specialize({name}=...)"
                )
        return out

    # }}}

    def callees(self) -> tuple[Kernel, ...]:
        """Sub-``@kernel``s referenced by this kernel's body (transitively)."""
        out: list[Kernel] = []
        seen = {id(self)}

        def visit(knl: Kernel) -> None:
            globals_ = getattr(knl.fn, "__globals__", {})
            candidates: list[Any] = [
                globals_.get(name) for name in knl.fn.__code__.co_names
            ]
            for cell in knl.fn.__closure__ or ():
                try:
                    candidates.append(cell.cell_contents)
                except ValueError:
                    pass
            for value in candidates:
                if isinstance(value, Kernel) and id(value) not in seen:
                    seen.add(id(value))
                    if value._is_composition:
                        visit(value)
                    else:
                        out.append(value)
                        visit(value)

        visit(self)
        return tuple(out)

    # }}}

    # {{{ the term

    def _traced(self) -> Term:
        self._enforce_polyhedral()
        if self._is_composition:
            effective_consts = self._effective_const_values()
            with _specialize.push_specialization(self._type_bindings, effective_consts):
                return _compose.trace_program(self)
        self._first_read()
        params = (*self.arg_types.items(), *self.local_types.items())
        found = _term.free_name_sorts(params)
        if found:
            raise _trace.TraceError(
                _term.free_name_sorts_message(self.qualname, params, found)
            )
        effective_consts = self._effective_const_values()
        effective_types = {
            dt: self._type_bindings.get(dt, dt.default) for dt in self.type_params
        }
        with _specialize.push_specialization(effective_types, effective_consts):
            traced = _trace.trace(self, self.annotations, const_values=effective_consts)
            if self._accum_dtype is not None:
                traced = _rewrite_term_accum_dtype(traced, self._accum_dtype)
        return traced

    # }}}

    def __repr__(self) -> str:
        return f"<kernel {self.__name__} at {self.where}>"


class KernelTheory:
    """The theory loopty registers with lanky, under ``lanky.theories``."""

    name = "kernel"

    _instance: KernelTheory | None = None

    def __new__(cls) -> KernelTheory:
        """One theory per process, so that registering twice is detectable."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __call__(self, obj: Any, /) -> Kernel:
        """Decorate ``obj``; the same thing :func:`kernel` does."""
        return _lanky_plugins.registry.register_object(Kernel(obj))

    def facts(self, obj: Any, /) -> tuple:
        """The facts of a kernel, schedules' last, a layout or a claim."""
        if isinstance(obj, Kernel):
            own = obj.facts()
            casts = schedule_facts(obj, {fact.id for fact in own})
            taken = {fact.id for fact in (*own, *casts)}
            return (*own, *casts, *cited_claim_facts(obj, taken))
        from loopty.ir.layout import Layout, SameLayout

        if isinstance(obj, Layout | SameLayout) or _is_verify_fact_owner(obj):
            return obj.facts()
        return ()

    def module_facts(self, module: Any) -> tuple:
        """The casts written here for kernels or terms from another module."""
        namespace = vars(module)
        return _cast_facts(
            (source, schedule)
            for source, schedule in _public_schedules(namespace)
            if schedule._author_namespace is namespace
            and getattr(getattr(source, "fn", None), "__globals__", None)
            is not namespace
        )


#: The theory itself, also usable as the ``@kernel`` decorator. There is exactly
#: one, because :meth:`KernelTheory.__new__` hands the same object back.
kernel_theory = KernelTheory()


def ensure_registered() -> KernelTheory:
    """Put the kernel theory in lanky's registry, once."""
    if not any(theory is kernel_theory for theory in _lanky_plugins.registry.theories):
        _lanky_plugins.registry.register_theory(kernel_theory)
    return kernel_theory


@overload
def kernel(
    fn: Callable[..., Any],
    /,
    *,
    uses: Any = (),
    non_polyhedral: bool = False,
    within: float | None = None,
    tie_margin: float | None = None,
    bounds: Mapping[str, Any] | None = None,
) -> Kernel: ...


@overload
def kernel(
    fn: None = None,
    /,
    *,
    uses: Any = (),
    non_polyhedral: bool = False,
    within: float | None = None,
    tie_margin: float | None = None,
    bounds: Mapping[str, Any] | None = None,
) -> Callable[[Callable[..., Any]], Kernel]: ...


def kernel(
    fn: Any = None,
    /,
    *,
    uses: Any = (),
    non_polyhedral: bool = False,
    within: float | None = None,
    tie_margin: float | None = None,
    bounds: Mapping[str, Any] | None = None,
) -> Any:
    """Decorate ``fn`` as a typed Loopty kernel running natively on NumPy.

    When to use / Gotchas:
        - Default ``@kernel`` (``non_polyhedral=False``) enforces the strictly
          polyhedral (quasi-affine / Presburger) fragment; ``while``,
          ``break``/``continue``, indirect data-dependent indexing, or calling
          a non-polyhedral callee raises :class:`~loopty.NonPolyhedralError`.
        - Pass ``@kernel(non_polyhedral=True)`` to opt in explicitly to LIR
          control flow (``while``, ``break``/``continue``, short-circuit ``if``,
          :func:`~loopty.local_scratch`, :func:`~loopty.csr_find`,
          :func:`~loopty.csr_segment_for`, ``@loopty.foreign`` calls). Keep
          inner affine loops in plain ``@kernel`` helpers so ISL still proves
          and outlines them cleanly.
        - Author one untiled, precision-polymorphic ``@kernel`` at its
          mathematically natural boundary (I/O-only params; declare temporaries
          as body locals ``tmp: Arr[...]``). Move tiling, tail peeling,
          batching, epilogues, and targets into :class:`~loopty.Schedule`.
        - ``within=1e-6`` claims that each real number the kernel writes is that
          close to its value in exact arithmetic. ``tie_margin=1e-6`` says that two
          numbers that close are a tie, where either answer of a comparison or an
          ``argmin`` is right. ``bounds={"x": (-1, 1)}`` is the range of the inputs
          for both. ``precision``, ``quantize_storage`` and every build are refused
          where they are not shown to keep the claim.

    Example::

        from loopty import Arr, Fin, Real, Schedule, dims, kernel

        (n,) = dims("n")

        @kernel
        def axpy(a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
            for i in y.dom:
                y[i] = a * x[i] + y[i]

        fast = Schedule(axpy, target="c").compile_c()

    Evidence:
        ``ISL-decided`` for plain ``@kernel`` (bounds & domains checked by
        :class:`~loopty.IslOracle`; ``readback-checked`` on compiled C99);
        ``verify_lir`` structural checking for ``@kernel(non_polyhedral=True)``.
    """
    ensure_registered()
    if not isinstance(non_polyhedral, bool):
        raise TypeError(
            f"@kernel(non_polyhedral=...) expects a bool, got {non_polyhedral!r}"
        )
    if fn is None:
        theorems = _theorems(uses, "the kernel")

        def decorate(function: Any) -> Kernel:
            locals_map = _capture_annotation_locals(function, sys._getframe(1))
            return _lanky_plugins.registry.register_object(
                Kernel(
                    function,
                    uses=theorems,
                    non_polyhedral=non_polyhedral,
                    within=within,
                    tie_margin=tie_margin,
                    bounds=bounds,
                    _annotation_locals=locals_map,
                )
            )

        return decorate
    if not callable(fn) or getattr(fn, "__code__", None) is None:
        raise TypeError(
            f"@kernel decorates a function, and was given {fn!r}; the claims a "
            "kernel cites go in uses=[...]"
        )
    locals_map = _capture_annotation_locals(fn, sys._getframe(1))
    return _lanky_plugins.registry.register_object(
        Kernel(
            fn,
            uses=uses,
            non_polyhedral=non_polyhedral,
            within=within,
            tie_margin=tie_margin,
            bounds=bounds,
            _annotation_locals=locals_map,
        )
    )
