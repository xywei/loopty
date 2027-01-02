"""Native reference execution, argument binding, and storage copies for kernels."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Mapping
from types import CodeType
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.kernel.annotations import _is_real_sort, _is_refinable_sort
from loopty.ir.kernel.body_locals import _allocate_scratch_array, _push_body_locals
from loopty.ir.size_conditions import check_size_conditions, sizes_of_call

if TYPE_CHECKING:
    import numpy as np

    from loopty.ir.arr import Arr
    from loopty.ir.specialize import DType
else:
    np: Any = _lazy_module("numpy", globals(), "np")

_arr: Any = _lazy_module("loopty.ir.arr", globals(), "_arr")
_compose: Any = _lazy_module("loopty.ir.compose", globals(), "_compose")
_contract: Any = _lazy_module("loopty.ir.contract", globals(), "_contract")
_specialize: Any = _lazy_module("loopty.ir.specialize", globals(), "_specialize")
_term: Any = _lazy_module("loopty.ir.term", globals(), "_term")
_trace: Any = _lazy_module("loopty.ir.trace", globals(), "_trace")


class _KernelExecutionMixin:
    """Native reference call, optional-array specialization, and argument helpers."""

    # {{{ optional array specialization & overrides over _Decorated

    @property
    def optional_array_params(self) -> dict[str, tuple[Any, Any]]:
        """``{name: (ArrSpec, default)}`` for every ``Optional[Arr[...]]`` parameter."""
        cached = getattr(self, "_optional_array_params_cache", None)
        if cached is not None:
            return dict(cached)
        origin = getattr(self, "_origin", None)
        if origin is not None:
            out = dict(origin.optional_array_params)
            self._optional_array_params_cache = out
            return dict(out)
        if getattr(self, "_is_composition", False):
            try:
                raw = self._raw_annotations
            except Exception:  # noqa: BLE001
                raw = {}
        else:
            raw = self._raw_annotations
        out = _specialize.extract_optional_array_params(self.fn, raw)
        self._optional_array_params_cache = out
        return dict(out)

    @property
    def _optional_array_bindings(self) -> dict[str, bool]:
        return dict(getattr(self, "_optional_arrays", None) or {})

    @property
    def unbound_optional_array_params(self) -> dict[str, tuple[Any, Any]]:
        """``Optional[Arr[...]]`` parameters not yet specialized to present/absent."""
        bound = self._optional_array_bindings
        return {
            name: entry
            for name, entry in self.optional_array_params.items()
            if name not in bound
        }

    @property
    def is_generic(self) -> bool:
        """Whether unbound ``DType``, ``Const``, or ``Optional[Arr]`` params remain."""
        return bool(
            self.unbound_type_params
            or self.unbound_const_params
            or self.unbound_optional_array_params
        )

    @property
    def is_specialized(self) -> bool:
        """Whether any ``DType``, ``Const``, or ``Optional[Arr]`` binding is active."""
        return bool(
            self._type_bindings
            or self._const_values
            or self._optional_array_bindings
        )

    def _effective_optional_arrays(
        self, *, allow_unbound: bool = False
    ) -> dict[str, bool]:
        """Presence map (``True``=present, ``False``=absent) for optional arrays."""
        opt_params = self.optional_array_params
        if not opt_params:
            return {}
        bound = self._optional_array_bindings
        out: dict[str, bool] = {}
        for name, (_spec, default) in opt_params.items():
            if name in bound:
                out[name] = bool(bound[name])
            elif default is None:
                out[name] = False
            elif allow_unbound:
                continue
            else:
                raise _trace.TraceError(
                    f"{self.qualname}: optional array parameter {name} has no "
                    f"default; bind it with .specialize({name}=None) or "
                    f".specialize({name}=True)"
                )
        return out

    @property
    def annotations(self) -> dict[str, Any]:
        """Annotations specialized for ``DType``, ``Const``, and ``Optional[Arr]``."""
        from loopty.ir.kernel.annotations import _apply_precision_overrides

        raw = self._raw_annotations
        type_bindings = getattr(self, "_type_bindings", {})
        const_values = self._effective_const_values_for_annotations()
        opt_arrays = self._effective_optional_arrays(allow_unbound=True)
        out = _specialize.substitute_annotations(
            raw,
            type_bindings,
            const_values,
            optional_arrays=opt_arrays or None,
        )
        precision_overrides = getattr(self, "_precision_overrides", None)
        if precision_overrides:
            out = _apply_precision_overrides(out, precision_overrides, self.qualname)
        return out

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Any:
        """Return a cached kernel specialized on ``DType``/``Const``/``Optional``."""
        origin = self._origin if self._origin is not None else self
        opt_params = origin.optional_array_params
        if not opt_params:
            return super().specialize(mapping, **bindings)  # type: ignore[misc]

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

        by_name: dict[str, DType] = {dt.name: dt for dt in origin.type_params}
        consts = origin.const_params
        merged_types = dict(self._type_bindings)
        merged_consts = {
            k: v for k, v in self._const_values.items() if k in consts
        }
        merged_opt = dict(self._optional_array_bindings)
        opt_spec = _specialize.OptionalArrConstSpec()

        for key, value in combined:
            if isinstance(key, _specialize.DType):
                dt = by_name.get(key.name)
                if dt is None or dt != key:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts, *opt_params]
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
                elif key in opt_params:
                    merged_opt[key] = opt_spec.check(value, key)
                else:
                    known = ", ".join(
                        [*(d.name for d in origin.type_params), *consts, *opt_params]
                    ) or "none"
                    raise TypeError(
                        f"{origin.qualname} has no DType, Const, or Optional[Arr] "
                        f"parameter {key!r}; specializable parameters are: {known}"
                    )
            else:
                raise TypeError(
                    f"specialize() keys must be DType or str, got {key!r}"
                )

        current_real_consts = {
            k: v for k, v in self._const_values.items() if k in consts
        }
        if (
            merged_types == self._type_bindings
            and merged_consts == current_real_consts
            and merged_opt == self._optional_array_bindings
        ):
            return self

        ordered_types = {
            dt: merged_types[dt] for dt in origin.type_params if dt in merged_types
        }
        ordered_consts = {
            name: merged_consts[name] for name in consts if name in merged_consts
        }
        ordered_opt = {
            name: merged_opt[name] for name in opt_params if name in merged_opt
        }
        prec_overrides = getattr(self, "_precision_overrides", None) or {}
        accum_dtype = getattr(self, "_accum_dtype", None)
        cache_key = (
            tuple(ordered_types.items()),
            tuple(ordered_consts.items()),
            tuple(sorted(prec_overrides.items())),
            accum_dtype,
            tuple(ordered_opt.items()),
        )
        cached = origin._specializations.get(cache_key)
        if cached is not None:
            return cached

        absent_consts = {
            name: None for name, present in ordered_opt.items() if not present
        }
        specialized = type(self)(
            origin.fn,
            uses=origin.uses,
            non_polyhedral=origin.non_polyhedral,
            _origin=origin,
            _type_bindings=ordered_types,
            _const_values={**ordered_consts, **absent_consts},
            _precision_overrides=prec_overrides or None,
            _accum_dtype=accum_dtype,
            _warn=False,
        )
        specialized._optional_arrays = ordered_opt
        if absent_consts:
            specialized._const_params_cache = {
                **consts,
                **{k: (opt_spec, None) for k in absent_consts},
            }
        else:
            specialized._const_params_cache = dict(consts)

        # Format clean qualname and unique C symbol name including optional arrays.
        label_parts: list[str] = []
        suffix_parts: list[str] = []
        lbl, sfx = _specialize.format_specialization(
            ordered_types, ordered_consts, ordered_opt
        )
        if lbl:
            label_parts.append(lbl)
        if sfx:
            suffix_parts.append(sfx)
        if prec_overrides:
            for k, v in sorted(prec_overrides.items()):
                vname = _specialize._dtype_label(v)
                if k == "*":
                    label_parts.append(f"precision={vname}")
                    suffix_parts.append(vname)
                else:
                    label_parts.append(f"{k}={vname}")
                    suffix_parts.append(f"{k}_{vname}")
        if accum_dtype is not None:
            aname = _specialize._dtype_label(accum_dtype)
            label_parts.append(f"accum={aname}")
            suffix_parts.append(f"{aname}acc")
        if suffix_parts:
            specialized.__name__ = f"{origin._base_name}__{'__'.join(suffix_parts)}"
            specialized.qualname = f"{origin.qualname}[{', '.join(label_parts)}]"

        origin._specializations[cache_key] = specialized
        return specialized

    # }}}

    # {{{ running

    @property
    def arg_types(self) -> dict[str, Any]:
        """Each parameter's type, read off the annotations without tracing."""
        if self._arg_types is None:
            if self._is_composition:
                self._arg_types = dict(self.term.params)
                return self._arg_types
            annotations = dict(self.annotations)
            annotations.pop("return", None)
            out: dict[str, Any] = {}
            for name, annotation in annotations.items():
                if isinstance(annotation, _arr.ArrSpec):
                    out[name] = _trace.array_type(annotation, annotations, name)
                else:
                    out[name] = annotation
            self._arg_types = out
        return self._arg_types

    def _bound(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """The non-``Const`` arguments of one call, by parameter name."""
        consts = self.const_params
        if not consts and not self.optional_array_params:
            sig = inspect.signature(self.fn)
            names = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            bound = dict(zip(names, args, strict=False))
            bound.update(kwargs)
            return bound
        non_const, _ = self._split_call_args(args, kwargs)
        return non_const

    def _split_call_args(
        self, args: tuple, kwargs: dict
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Bind ``(args, kwargs)`` via signature, splitting runtime vs ``Const``."""
        sig = inspect.signature(self.fn)
        consts = self.const_params
        opt_params = self.optional_array_params
        opt_bindings = self._optional_array_bindings
        pos_names = [
            p.name
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        # On a specialized kernel with positional Const or absent-optional params,
        # callers may omit already-bound positional Const / absent-optional params.
        non_const_pos = [name for name in pos_names if name not in consts]
        if (
            self._const_values
            and len(args) <= len(non_const_pos)
            and any(name in consts for name in pos_names[: len(args)])
        ):
            bound: dict[str, Any] = dict(zip(non_const_pos, args, strict=False))
        else:
            bound = dict(zip(pos_names, args, strict=False))
        bound.update(kwargs)

        runtime: dict[str, Any] = {}
        const_bound: dict[str, Any] = {}
        for name, value in bound.items():
            if name in opt_params:
                if name in opt_bindings:
                    if not opt_bindings[name]:
                        if value is not None:
                            raise TypeError(
                                f"{self.qualname}: optional array parameter {name} "
                                f"is specialized to None, got {type(value).__name__}"
                            )
                        const_bound[name] = None
                    else:
                        if value is None:
                            raise TypeError(
                                f"{self.qualname}: optional array parameter {name} "
                                "is specialized as present, got None"
                            )
                        runtime[name] = value
                else:
                    if value is None:
                        const_bound[name] = None
                    else:
                        runtime[name] = value
            elif name in consts:
                spec, _default = consts[name]
                checked = spec.check(value, name)
                if name in self._const_values and self._const_values[name] != checked:
                    raise TypeError(
                        f"{self.qualname}: Const parameter {name} is already "
                        f"specialized to {self._const_values[name]!r}, got {value!r}"
                    )
                const_bound[name] = checked
            else:
                runtime[name] = value
        return runtime, const_bound

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the body on real arrays: the reference implementation."""
        recorder = _compose.current_recorder()
        if recorder is not None:
            if self._is_composition:
                return recorder.nested(self, args, kwargs)
            return recorder.call(self, args, kwargs, sys._getframe(1))
        tracer = _trace.current_tracer()
        if tracer is not None:
            from loopty.ir.calls import inline

            target = self
            call_args, call_kwargs = args, kwargs
            if self.is_generic:
                active_types, active_consts = _specialize.active_specialization()
                spec_types: dict[DType, Any] = {}
                spec_consts: dict[str, Any] = {}
                if self.const_params or self.optional_array_params:
                    runtime, passed_consts = self._split_call_args(args, kwargs)
                    spec_consts.update(passed_consts)
                    for cname in self.unbound_const_params:
                        if cname not in spec_consts and cname in active_consts:
                            spec_consts[cname] = active_consts[cname]
                    unbound_opts = self.unbound_optional_array_params
                    for oname, (_ospec, odef) in unbound_opts.items():
                        if oname in runtime:
                            spec_consts[oname] = True
                        elif oname in spec_consts or odef is None:
                            spec_consts[oname] = None
                    call_args = ()
                    call_kwargs = runtime
                for dt in self.unbound_type_params:
                    if dt in active_types:
                        spec_types[dt] = active_types[dt]
                    else:
                        matched = next(
                            (v for k, v in active_types.items() if k.name == dt.name),
                            None,
                        )
                        if matched is not None:
                            spec_types[dt] = matched
                if spec_types or spec_consts:
                    target = self.specialize(spec_types, **spec_consts)
            elif self.const_params or self.optional_array_params:
                runtime, _passed = self._split_call_args(args, kwargs)
                call_args = ()
                call_kwargs = runtime
            return inline(target, tracer, call_args, call_kwargs, sys._getframe(1))
        if self._is_composition:
            own_consts = self._own_const_params
            effective_consts = dict(self._const_values)
            call_args = args
            call_kwargs = dict(kwargs)
            if own_consts:
                sig = inspect.signature(self.fn)
                pos_names = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                for cname, (spec, default) in own_consts.items():
                    if cname in call_kwargs:
                        val = spec.check(call_kwargs[cname], cname)
                        if (
                            cname in self._const_values
                            and self._const_values[cname] != val
                        ):
                            raise TypeError(
                                f"{self.qualname}: Const parameter {cname} is already "
                                f"specialized to {self._const_values[cname]!r}, "
                                f"got {val!r}"
                            )
                        call_kwargs[cname] = val
                        effective_consts[cname] = val
                    elif cname in self._const_values:
                        if cname not in pos_names[: len(call_args)]:
                            call_kwargs[cname] = self._const_values[cname]
                    elif default is not inspect.Parameter.empty:
                        effective_consts.setdefault(cname, default)
            effective_types = dict(self._type_bindings)
            if self.unbound_type_params:
                sig = inspect.signature(self.fn)
                pos_names = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                bound_for_infer = dict(zip(pos_names, call_args, strict=False))
                bound_for_infer.update(call_kwargs)
                active_types, _ = _specialize.active_specialization()
                inferred = _specialize.infer_type_bindings(
                    self.unbound_type_params,
                    self._param_dtypes,
                    bound_for_infer,
                    active_types=active_types,
                )
                effective_types.update(inferred)
            with _specialize.push_specialization(effective_types, effective_consts):
                return self.fn(*call_args, **call_kwargs)
        if self.is_generic:
            active_types, active_consts = _specialize.active_specialization()
            runtime, passed_consts = self._split_call_args(args, kwargs)
            const_bindings: dict[str, Any] = {}
            for cname, (_spec, default) in self.unbound_const_params.items():
                if cname in passed_consts:
                    const_bindings[cname] = passed_consts[cname]
                elif cname in active_consts:
                    const_bindings[cname] = active_consts[cname]
                elif default is not inspect.Parameter.empty:
                    const_bindings[cname] = default
                else:
                    raise TypeError(
                        f"{self.qualname} requires Const argument {cname}"
                    )
            for oname, (_ospec, odef) in self.unbound_optional_array_params.items():
                if oname in runtime:
                    const_bindings[oname] = True
                elif oname in passed_consts:
                    const_bindings[oname] = None
                elif odef is None:
                    const_bindings[oname] = None
                else:
                    raise TypeError(
                        f"{self.qualname} requires optional array argument {oname} "
                        "(pass an array or None)"
                    )
            type_bindings = _specialize.infer_type_bindings(
                self.unbound_type_params,
                self._param_dtypes,
                runtime,
                active_types=active_types,
            )
            specialized = self.specialize(type_bindings, **const_bindings)
            return specialized(**runtime)
        if (
            not self._precision_overrides
            and self.returns is None
            and any(
                isinstance(ann, _arr.ArrSpec) and _is_real_sort(ann.dtype)
                for k, ann in self.annotations.items()
                if k != "return"
            )
        ):
            # Polymorphic native dispatch for bare-Real kernels on float32/float16:
            # trigger only when every Real array shares one narrower IEEE float dtype.
            bound_probe = self._bound(args, kwargs)
            real_arr_dtypes: set[np.dtype] = set()
            all_floating = True
            for pname, ann in self.annotations.items():
                if pname == "return" or not (
                    isinstance(ann, _arr.ArrSpec) and _is_real_sort(ann.dtype)
                ):
                    continue
                if pname not in bound_probe:
                    continue
                val = bound_probe[pname]
                buf = val.numpy() if isinstance(val, _arr.Arr) else val
                if not isinstance(buf, np.ndarray):
                    continue
                if buf.dtype.kind != "f":
                    all_floating = False
                    break
                real_arr_dtypes.add(buf.dtype)
            if (
                all_floating
                and len(real_arr_dtypes) == 1
                and next(iter(real_arr_dtypes)).type in (np.float16, np.float32)
            ):
                chosen_dt = next(iter(real_arr_dtypes)).type
                every = {**self._raw_annotations, **self._raw_body_annotations}
                refined = {
                    name: chosen_dt
                    for name, ann in every.items()
                    if name != "return"
                    and _is_refinable_sort(sort := getattr(ann, "dtype", ann))
                    and not _specialize.is_complex_sort(sort)
                }
                opt_b = self._optional_array_bindings
                if any(
                    _specialize.is_complex_sort(getattr(ann, "dtype", ann))
                    for ann in every.values()
                ):
                    ref_k = self.refine_precision(refined)
                    if opt_b:
                        ref_k = ref_k.specialize(opt_b)
                    return ref_k(*args, **kwargs)
                ref_k = self.refine_precision(chosen_dt)
                if opt_b:
                    ref_k = ref_k.specialize(opt_b)
                return ref_k(*args, **kwargs)
        filled = None
        if self.returns is not None:
            name = _trace.result_name(self.arg_types)
            if name in kwargs:
                kwargs = dict(kwargs)
                filled = kwargs.pop(name)
        value = self._native(args, kwargs)
        if self.returns is not None:
            value = _contract.native_scalar(self.returns, value)
        elif isinstance(value, (_trace._MaskedArr, _trace._MaskedArray)):
            inner = getattr(value, "_array", None)
            if isinstance(inner, _arr.Arr):
                value = inner.numpy()
            elif inner is not None:
                value = inner
        if filled is not None:
            buffer = filled.numpy() if isinstance(filled, _arr.Arr) else filled
            buffer.reshape(-1)[0] = value
        return value

    @property
    def returns(self) -> Any:
        """The sort a rule returns (``-> Real``), or ``None`` for a kernel."""
        if not hasattr(self, "_returns"):
            self._returns = _trace.returned_sort(self.annotations.get("return"))
        return self._returns

    @property
    def _param_scratch(self) -> tuple[str, ...]:
        """Legacy parameters written ``Scratch[...]``."""
        return tuple(
            name
            for name, annotation in self.annotations.items()
            if isinstance(annotation, _arr.ArrSpec) and annotation.scratch
        )

    @property
    def scratch(self) -> tuple[str, ...]:
        """The kernel's local/scratch arrays (body ``x: Arr[...]`` and ``Scratch``)."""
        return (*self._param_scratch, *self.body_annotations)

    def _extract_extra_size_kwargs(
        self, kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Split extra local-only size kwargs (e.g. ``D=4``) from call kwargs."""
        if not kwargs:
            return kwargs, {}
        sig_params = set(inspect.signature(self.fn).parameters)
        extra_keys = [k for k in kwargs if k not in sig_params]
        if not extra_keys:
            return kwargs, {}
        known_sizes: set[str] = set()
        for typ in (*self.arg_types.values(), *self.local_types.values()):
            if isinstance(typ, _term.ArrType):
                known_sizes |= _trace._free_size_names(typ.shape_terms)
        if any(k not in known_sizes for k in extra_keys):
            try:
                known_sizes |= set(self.term.sizes)
            except Exception:  # noqa: BLE001 - untraceable body falls back to Python
                pass
        matched = [k for k in extra_keys if k in known_sizes]
        if not matched:
            return kwargs, {}
        cleaned = dict(kwargs)
        extra_sizes: dict[str, int] = {}
        for k in matched:
            val = cleaned.pop(k)
            if isinstance(val, bool | np.bool_) or not isinstance(
                val, int | np.integer
            ):
                raise TypeError(
                    f"{self.qualname}: size argument {k!r} must be an integer, "
                    f"got {type(val).__name__}"
                )
            ival = int(val)
            if ival < 0:
                raise ValueError(
                    f"{self.qualname}: size argument {k!r} must be non-negative, "
                    f"got {ival}"
                )
            extra_sizes[k] = ival
        return cleaned, extra_sizes

    def _with_scratch(
        self,
        args: tuple,
        kwargs: dict,
        extra_sizes: Mapping[str, int] = (),  # type: ignore[assignment]
    ) -> dict:
        """``kwargs`` with an array made for each scratch parameter not given."""
        scratch = self._param_scratch
        if not scratch:
            return kwargs
        bound = self._bound(args, kwargs)
        missing = [name for name in scratch if name not in bound]
        if not missing:
            return kwargs
        from loopty.ir.contract import resolve_sizes

        param_types = {k: v for k, v in self.arg_types.items() if k not in missing}
        sizes = resolve_sizes(param_types, bound)
        if extra_sizes:
            sizes.update(extra_sizes)
        explicit_offsets = _trace.explicit_ragged_offsets(self.annotations)
        out = dict(kwargs)
        for name in missing:
            typ = self.arg_types[name]
            out[name] = _allocate_scratch_array(
                name, typ, sizes, bound, param_types, explicit_offsets, self.qualname
            )
        return out

    def _native(self, args: tuple, kwargs: dict) -> Any:
        """The native run of the body: the contract, the copies, the call."""
        kwargs, extra_sizes = self._extract_extra_size_kwargs(kwargs)
        kwargs = self._with_scratch(args, kwargs, extra_sizes)
        if self.const_params or self.optional_array_params:
            bound, passed_consts = self._split_call_args(args, kwargs)
            const_vals = {**self._effective_const_values(), **passed_consts}
            for oname, is_present in self._effective_optional_arrays().items():
                if not is_present:
                    const_vals[oname] = None
        else:
            bound = self._bound(args, kwargs)
            const_vals = {}
        explicit_offsets = _trace.explicit_ragged_offsets(self.annotations)
        layout = _term.declared_layout(tuple(self.arg_types.items()), explicit_offsets)
        _contract.check_arguments(
            self.arg_types,
            bound,
            {name: offsets for name, (_, offsets) in layout.items() if offsets},
            writes=self._written_parameters,
            consts=const_vals,
        )

        def call_sizes() -> dict[str, int]:
            resolved = _contract.resolve_sizes(self.arg_types, bound)
            for sname, sval in extra_sizes.items():
                if sname in resolved and resolved[sname] != sval:
                    raise ValueError(
                        f"{self.qualname}: size {sname}={sval} disagrees with "
                        f"argument-inferred {sname}={resolved[sname]}"
                    )
                resolved[sname] = sval
            return resolved

        if "require" in self.fn.__code__.co_names:
            # Before any array is made at these sizes.
            check_size_conditions(
                self.__name__, self._size_conditions(), call_sizes()
            )

        def _code_mentions_subgroup(code: CodeType) -> bool:
            names = set(code.co_names) | set(code.co_freevars)
            if "subgroup_ballot" in names or "subgroup_lane_id" in names:
                return True
            return any(
                isinstance(c, CodeType) and _code_mentions_subgroup(c)
                for c in code.co_consts
            )

        if self.returns is None and _code_mentions_subgroup(self.fn.__code__):
            from loopty.ir.subgroup import uses_subgroup

            if uses_subgroup(self.term):
                from loopty.ir.interpret import interpret

                written = self._written_parameters()
                out = interpret(self.term, bound)
                for pname in written:
                    if pname in out and pname in bound:
                        dst = bound[pname]
                        src_val = out[pname]
                        src_arr = (
                            src_val.numpy()
                            if isinstance(src_val, _arr.Arr)
                            else src_val
                        )
                        if isinstance(dst, _arr.Arr):
                            dst.numpy()[...] = src_arr
                        elif isinstance(dst, np.ndarray):
                            dst[...] = src_arr
                return None
        stored, widened = self._storage_copies(bound)
        declared = self._over_declared_domains(bound, stored)
        written = self._written_parameters() if declared else set()
        copies = {**stored, **declared, **self._scalar_copies(bound)}
        if self.const_params or self.optional_array_params:
            sig = inspect.signature(self.fn)
            prepared: dict[str, Any] = {}
            for pname in sig.parameters:
                if pname in const_vals:
                    prepared[pname] = const_vals[pname]
                elif pname in bound:
                    prepared[pname] = self._prepare(copies.get(pname, bound[pname]))
            for name, (counts, offsets) in layout.items():
                value = prepared.get(name)
                if not (isinstance(value, _arr.Arr) and value.is_ragged):
                    continue
                prepared[name] = value.through(
                    prepared.get(counts) if counts else None,
                    prepared.get(offsets) if offsets else None,
                    name,
                )
            for name, dtype in widened.items():
                if name in prepared:
                    _trace.read_elements_as(prepared[name], dtype)
            positional = []
            keywords = {}
            for pname, sparam in sig.parameters.items():
                if pname not in prepared:
                    continue
                if sparam.kind is inspect.Parameter.KEYWORD_ONLY:
                    keywords[pname] = prepared[pname]
                else:
                    positional.append(prepared[pname])
        else:
            code = self.fn.__code__
            names = code.co_varnames[: code.co_argcount]
            positional = [
                self._prepare(copies.get(names[k], arg) if k < len(names) else arg)
                for k, arg in enumerate(args)
            ]
            keywords = {
                name: self._prepare(copies.get(name, value))
                for name, value in kwargs.items()
            }
            prepared = {**dict(zip(names, positional, strict=False)), **keywords}
            for name, (counts, offsets) in layout.items():
                value = prepared.get(name)
                if not (isinstance(value, _arr.Arr) and value.is_ragged):
                    continue
                view = value.through(
                    prepared.get(counts) if counts else None,
                    prepared.get(offsets) if offsets else None,
                    name,
                )
                if name in keywords:
                    keywords[name] = view
                else:
                    positional[names.index(name)] = view
            for name, dtype in widened.items():
                if name in keywords:
                    _trace.read_elements_as(keywords[name], dtype)
                elif name in names[: len(positional)]:
                    _trace.read_elements_as(positional[names.index(name)], dtype)
        body_locals: dict[str, Any] = {}
        local_types = self.local_types
        if local_types:
            sizes = call_sizes()
            for sname in self._bare_size_symbols:
                if sname in sizes:
                    body_locals[f"__size__:{sname}"] = int(sizes[sname])
            all_ann = {**self.annotations, **self.body_annotations}
            all_offsets = _trace.explicit_ragged_offsets(all_ann)
            local_layout = _term.declared_layout(
                (*self.arg_types.items(), *local_types.items()), all_offsets
            )
            size_errors = self._body_size_errors
            for lname, ltyp in local_types.items():
                arr = _allocate_scratch_array(
                    lname,
                    ltyp,
                    sizes,
                    bound,
                    self.arg_types,
                    all_offsets,
                    self.qualname,
                    size_errors=size_errors,
                )
                view = self._prepare(arr)
                if (
                    isinstance(view, _arr.Arr)
                    and view.is_ragged
                    and lname in local_layout
                ):
                    counts_name, offsets_name = local_layout[lname]
                    view = view.through(
                        prepared.get(counts_name) if counts_name else None,
                        prepared.get(offsets_name) if offsets_name else None,
                        lname,
                    )
                body_locals[lname] = view
        exec_fn = self._exec_function()
        try:
            with (
                _specialize.push_specialization(self._type_bindings, const_vals),
                _push_body_locals(body_locals),
                sizes_of_call(call_sizes),
            ):
                return exec_fn(*positional, **keywords)
        finally:
            for name, arr_copy in declared.items():
                # A storage copy is of an array the body only reads.
                if (
                    name not in stored and (written is None or name in written)
                    and arr_copy.numpy() is not bound[name].numpy()
                ):
                    bound[name].load(
                        arr_copy.storage, arr_copy.numpy(), arr_copy.domain
                    )

    def _size_conditions(self) -> tuple[Any, ...]:
        """What the body requires of its sizes, or nothing where it has no term."""
        try:
            return self.term.size_conditions
        except Exception:  # noqa: BLE001 - the body's own require() checks it
            return ()

    def _written_parameters(self) -> set[str] | None:
        """The parameters the body writes, from its term, or ``None``."""
        try:
            term = self.term
        except Exception:  # noqa: BLE001 - an untraceable body shares nothing
            return None
        written = {stmt.assignee.array for stmt in term.stmts}
        written.discard(term.result)
        return written

    def _over_declared_domains(
        self, bound: dict[str, Any], stored: dict[str, Any]
    ) -> dict[str, Arr]:
        """Run the declared binders on arrays constructed over equivalent points."""
        from loopty.ir.contract import resolve_sizes

        out: dict[str, Arr] = {}
        sizes: dict[str, int] | None = None
        for name, typ in self.arg_types.items():
            if not isinstance(typ, _term.ArrType) or typ.domain is None:
                continue
            value = stored.get(name, bound.get(name))
            if not (isinstance(value, _arr.Arr) and value.domain is not None):
                continue
            if sizes is None:
                sizes = resolve_sizes(self.arg_types, bound)
            needed = {size: sizes[size] for size in typ.domain.size_names()}
            given = value.domain
            storage = typ.layout or value.storage or "box"
            if (
                given.domain == typ.domain
                and given.sizes == needed
                and value.storage == storage
            ):
                continue
            fixed = typ.domain.fixed(needed)
            # Run the declared binders even when the physical buffer is shared.
            out[name] = _arr.Arr._over(fixed, storage, value.stored(storage, fixed))
        return out

    def _storage_copies(
        self, bound: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, np.dtype]]:
        """Copies of the arrays the body only reads, in the dtype of their sort."""
        candidates: dict[str, tuple[Any, np.dtype]] = {}
        for name, typ in self.arg_types.items():
            if not isinstance(typ, _term.ArrType):
                continue
            value = bound.get(name)
            buffer = value.numpy() if isinstance(value, _arr.Arr) else value
            if not isinstance(buffer, np.ndarray):
                continue
            want = _contract.read_storage(typ.dtype, buffer.dtype)
            if want is not None:
                candidates[name] = (value, want)
        if not candidates:
            return {}, {}
        try:
            written = {stmt.assignee.array for stmt in self.term.stmts}
        except Exception:  # noqa: BLE001 - reported by facts(), not by a native run
            return {}, {}
        _contract.written_storage(self.arg_types, bound, written & candidates.keys())
        copies = {
            name: _contract.native_copy(value, want)
            for name, (value, want) in candidates.items()
            if name not in written
        }
        widened = {
            name: want
            for name, (_value, want) in candidates.items()
            if name in written
        }
        return copies, widened

    def _scalar_copies(self, bound: dict[str, Any]) -> dict[str, Any]:
        """The scalar arguments in the dtype of their sort, where they are not."""
        out: dict[str, Any] = {}
        for name, sort in self.arg_types.items():
            if isinstance(sort, _term.ArrType) or name not in bound:
                continue
            value = _contract.native_scalar(sort, bound[name])
            if value is not bound[name]:
                out[name] = value
        return out

    def _prepare(self, value: Any) -> Any:
        """One argument, as the body needs to see it: the native view of it."""
        if isinstance(value, np.ndarray) and not isinstance(value, _arr.Arr):
            value = _arr.Arr(value)
        return _trace.mask_writes(value)

    # }}}
