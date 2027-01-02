"""Compilation, specialization, verification, profiling, and lowering passes."""

from __future__ import annotations

import inspect
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.schedule.helpers import (
    UnbuildableSchedule,
    _from_schedule,
    _joined,
    _refuse_compiled_fallback_if_options_dropped,
    _unbuildable_fix_hint,
    _validate_compile_overrides,
)
from loopty.schedule.records import _GPU_TARGETS
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import loopy as lp

    from loopty.backends.compiled import Compiled
    from loopty.schedule.schedule import Schedule
else:
    lp: Any = _lazy_module("loopy", globals(), "lp")

_SCHEDULE_LAUNCH_LOCK = threading.RLock()


@declining_methods
class _ScheduleCompileMixin:
    def compiled(
        self,
        queue: Any = None,
        *,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
        strict_soundness: bool | None = None,
        diagnostics: Any = None,
    ) -> Compiled | Any:
        """The schedule built once, as a call on arrays where they are.

        ``static_inputs`` accepts parameter name(s), ``True``, or ``"auto"`` to
        declare static index/offset arrays once at compile time (weakref-backed
        ``checking_once`` per live buffer). ``auto_check_once=True`` enables
        automatic weakref memoization for all read-only checked inputs.
        """
        import contextlib

        from loopty.backends.compiled import (
            AdaptiveCompiled,
            Compiled,
            PolymorphicCompiled,
            _apply_static_inputs,
        )
        from loopty.verify.decided import check_basis, strict

        eff_strict = (
            strict_soundness
            if strict_soundness is not None
            else getattr(self, "_strict_soundness", None)
        )
        strict_ctx = (
            strict(eff_strict) if eff_strict is not None else contextlib.nullcontext()
        )
        with strict_ctx:
            if getattr(self, "_lir_schedule", None) is not None and self._target == "c":
                from loopty.backends.lir_lower import compile_lir_backed_schedule

                return compile_lir_backed_schedule(
                    self, target="c", static_inputs=static_inputs,
                    checking_once=checking_once, auto_check_once=auto_check_once,
                    strict_soundness=eff_strict,
                )
            if self._target == "wasm":
                raise NotImplementedError(
                    f"{self._handles.name} is scheduled for WebAssembly, and "
                    "compiled() builds for this process. compile_wasm(schedule) "
                    "builds the module, and WasmCompiled(schedule) is a call on "
                    "arrays that runs it; both are in loopty.backends.wasm. "
                    "schedule.retarget('c').compiled() runs the kernel on the host"
                )
            if self._target == "cuda":
                from loopty.backends.cuda import compiled as cuda_compiled
                from loopty.backends.executor import _resolve
                from loopty.verify.decided import basis_of

                self.require_buildable()
                device_ord = queue if isinstance(queue, int) else 0
                _, unit, _, _ = _resolve(self, running=False)
                inner: Any = cuda_compiled(
                    unit,
                    device=device_ord,
                    diagnostics=diagnostics,
                    compiler_hints=getattr(self, "_quirks", ()),
                )
                inner.basis = basis_of(self)
            elif (
                self._target == "c"
                and queue is None
                and not static_inputs
                and not checking_once
                and not auto_check_once
                and self.__dict__.get("_precision_runtime") is None
                and not self.__dict__.get("_symmetry_guards")
                and self._resolve_c_ozaki_lowering() is not None
            ):
                from loopty.backends.c_isa_simd import compile_c_ozaki_fp64_gemm

                basis = check_basis(self, checked_by_calls=True)
                ozaki = compile_c_ozaki_fp64_gemm(
                    lowering=self._resolve_c_ozaki_lowering()
                )
                ozaki.basis = basis
                return _from_schedule(ozaki, self)
            elif getattr(self._source, "is_generic", False):
                inner = PolymorphicCompiled(self, queue)
            elif self._workgroup_plan is not None and self._target == "opencl":
                inner = AdaptiveCompiled(self, queue)
            else:
                inner = Compiled(self, queue)
        inner = _apply_static_inputs(
            inner,
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
        )
        prec_rt = self.__dict__.get("_precision_runtime")
        if prec_rt is not None:
            from loopty.verify.precision import MixedPrecisionCompiled

            mp_meta, per_array_specs = prec_rt
            inner = MixedPrecisionCompiled(
                mp_meta, inner, queue=queue, per_array_specs=per_array_specs
            )
        sym_guards = self.__dict__.get("_symmetry_guards")
        if sym_guards:
            from loopty.schedule.algebraic import SymmetryGuardedCompiled

            inner = SymmetryGuardedCompiled(
                inner, sym_guards, tuple(self._term.param_names)
            )
        from loopty.schedule.split_complex import taking_arguments

        return _from_schedule(taking_arguments(inner, self), self)

    def compile(
        self,
        target_or_queue: Any = None,
        *,
        target: str | None = None,
        queue: Any = None,
        preset: Any = None,
        cache: bool = True,
        backend: str | None = None,
        openmp: bool | None = None,
        native: bool | None = True,
        opt_level: int = 3,
        extra_flags: Sequence[str] = (),
        explicit_cc: str | None = None,
        certify: bool = False,
        verify_readback: bool | str | None = None,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        diagnostics: Any = None,
        **preset_overrides: Any,
    ) -> Compiled | Any:
        """Compile this schedule (disk-cached ``loopy`` C99 default for affine).

        Supports both the legacy positional ``queue`` form
        (``sched.compile(queue)``) and the unified target/preset form
        (``sched.compile("c", preset="cpu_fast", cache=True)``).

        Architecture:
        - **Affine ``Schedule``s** (including ``substitute``,
          ``fuse(..., shift=...)``, ``tile``, ``split``, ``skew``, ``window``,
          ``expand_reduction``, and CPU presets) lower through **``loopy``**
          (``LoopyBackend`` / ``compile_loopy_c_cached`` or :meth:`compiled`)
          with persistent content-addressed disk caching and full S2/ISL/L2/L3
          readback verification.
        - **Non-affine LIR-backed schedules** (``while``, sub-``@kernel`` calls,
          ragged/CSR control flow) use ``LIR`` strictly as the non-polyhedral
          glue layer above ``loopy`` below ``TermIR``, lowering affine regions
          via ``loopy_outline``.
        """
        if isinstance(target_or_queue, str):
            if target is not None and target != target_or_queue:
                raise TypeError(
                    f"compile() received conflicting targets {target_or_queue!r} "
                    f"and target={target!r}"
                )
            target = target_or_queue
        elif target_or_queue is not None:
            if queue is not None:
                raise TypeError(
                    "compile() received both positional queue and keyword queue="
                )
            queue = target_or_queue

        _validate_compile_overrides(
            preset=preset, target=target, backend=backend,
            preset_overrides=preset_overrides,
        )

        if getattr(self, "_lir_schedule", None) is not None:
            from loopty.backends.lir_lower import compile_lir_backed_schedule

            return compile_lir_backed_schedule(
                self, target=target, preset=preset, cache=cache, backend=backend,
                openmp=openmp, native=native, opt_level=opt_level,
                extra_flags=extra_flags, explicit_cc=explicit_cc, certify=certify,
                verify_readback=verify_readback, static_inputs=static_inputs,
                checking_once=checking_once, auto_check_once=auto_check_once,
                strict_soundness=strict_soundness, minimum_proof=minimum_proof,
                diagnostics=diagnostics, preset_overrides=preset_overrides,
            )

        sched: Any = self
        if preset is not None:
            ov = dict(preset_overrides)
            if openmp is not None:
                ov["openmp"] = openmp
            if certify:
                ov["certify"] = True
            if verify_readback is not None:
                ov["verify_readback"] = verify_readback
            if strict_soundness is not None:
                ov["strict_soundness"] = strict_soundness
            sched = sched.apply_preset(preset, **ov)
        elif target is not None and target not in ("aot_native", "aot_wasm"):
            from loopty.schedule.records import _normalize_target_name

            norm_t = _normalize_target_name(target)
            if sched._target != norm_t:
                sched = sched.retarget(target)

        preset_report = getattr(sched, "preset", None)
        hints = (
            dict(preset_report.compile_hints)
            if preset_report is not None and hasattr(preset_report, "compile_hints")
            else {}
        )

        eff_openmp = (
            bool(openmp)
            if openmp is not None
            else bool(hints.get("openmp", True))
        )
        eff_certify = bool(certify or hints.get("certify", False))
        eff_readback: Any = (
            verify_readback
            if verify_readback is not None
            else (
                hints.get("verify_readback", False)
                if preset_report is not None
                else False
            )
        )
        eff_strict = (
            strict_soundness
            if strict_soundness is not None
            else hints.get(
                "strict_soundness", getattr(sched, "_strict_soundness", None)
            )
        )
        eff_backend = backend or hints.get("backend")

        if eff_backend not in (None, "lir", "loopy", "aot"):
            raise ValueError(
                f"compile(backend={eff_backend!r}): expected 'lir', 'loopy', "
                "'aot', or None"
            )

        # 1. AOT library bundle presets (`aot_native` / `aot_wasm`).
        if eff_backend == "aot" or target in ("aot_native", "aot_wasm"):
            from loopty.backends.lir_lower import build_schedule_aot

            return build_schedule_aot(
                sched, kernel_name=sched._term.name, target=target, hints=hints,
                overrides=preset_overrides, openmp=eff_openmp, native=native,
                opt_level=opt_level, extra_flags=extra_flags,
                explicit_cc=explicit_cc, verify_readback=eff_readback,
                certify=eff_certify, strict_soundness=eff_strict,
                minimum_proof=minimum_proof,
            )

        # 2. GPU targets / presets (`gpu_opencl` / `gpu_cuda` -> lazy LoopyBackend).
        if sched._target in _GPU_TARGETS:
            try:
                import importlib

                importlib.import_module("loopy")
            except Exception as exc:
                p_name = getattr(preset_report, "preset", preset)
                raise ImportError(
                    f"Target {sched._target!r} (preset={p_name!r}) "
                    "requires the optional 'loopy' backend, which is not installed "
                    "or unavailable. Install loopy or use a zero-loopy CPU/AOT preset "
                    "('cpu_fast', 'cpu_ragged_csr', 'aot_native', 'aot_wasm')."
                ) from exc
            _refuse_compiled_fallback_if_options_dropped(
                sched, fallback_reason=f"GPU target {sched._target!r} uses compiled()",
                verify_readback=verify_readback, eff_readback=eff_readback,
                eff_certify=eff_certify, extra_flags=extra_flags,
                explicit_cc=explicit_cc, openmp=openmp, native=native,
                opt_level=opt_level, cache=cache, minimum_proof=minimum_proof,
            )
            return sched.compiled(
                queue,
                static_inputs=static_inputs,
                checking_once=checking_once,
                auto_check_once=auto_check_once,
                strict_soundness=eff_strict,
                diagnostics=diagnostics,
            )

        def _wrap_c_kernel(compiled_inner: Any) -> Any:
            sym_guards = sched.__dict__.get("_symmetry_guards")
            if sym_guards:
                from loopty.schedule.algebraic import SymmetryGuardedCompiled

                compiled_inner = SymmetryGuardedCompiled(
                    compiled_inner, sym_guards, tuple(sched._term.param_names)
                )
            if sched.__dict__.get("_split_complex_meta") is not None:
                from loopty.schedule.split_complex import taking_arguments

                compiled_inner = taking_arguments(compiled_inner, sched)
            return _from_schedule(compiled_inner, sched)

        def _try_lir_c_cached() -> Any:
            from loopty.backends.c_cache import compile_lir_c_cached

            return _wrap_c_kernel(
                compile_lir_c_cached(
                    sched, cache=cache, openmp=eff_openmp,
                    native=True if native is None else bool(native),
                    opt_level=opt_level, extra_flags=extra_flags,
                    explicit_cc=explicit_cc, optimize=True, check_soundness=True,
                    strict_soundness=eff_strict, minimum_proof=minimum_proof,
                    certify=eff_certify, verify_readback=eff_readback,
                    static_inputs=static_inputs, checking_once=checking_once,
                    auto_check_once=auto_check_once, preset_record=preset_report,
                    diagnostics=diagnostics,
                )
            )

        fallback_reason: str | None = None
        # 3. Explicit `backend="lir"` opt-in (pure-LIR C99 glue path).
        if (
            sched._target == "c"
            and queue is None
            and eff_backend == "lir"
            and sched._resolve_c_ozaki_lowering() is None
        ):
            from loopty.backends.c_cache import LIRCFallbackNeeded

            try:
                return _try_lir_c_cached()
            except LIRCFallbackNeeded as exc:
                if backend == "lir":
                    raise
                fallback_reason = str(exc)

        # 4. Default affine C99 path: lower via `loopy` with persistent disk cache,
        # falling back to LIR C99 cache before `compiled()` when `backend` is unset.
        if (
            sched._target == "c"
            and queue is None
            and eff_backend in (None, "loopy")
            and sched._resolve_c_ozaki_lowering() is None
        ):
            from loopty.backends.c_cache import LIRCFallbackNeeded
            from loopty.backends.loopy_c_cache import (
                LoopyCCacheFallbackNeeded,
                compile_loopy_c_cached,
            )

            try:
                return _wrap_c_kernel(
                    compile_loopy_c_cached(
                        sched, cache=cache, openmp=eff_openmp,
                        native=True if native is None else bool(native),
                        opt_level=opt_level, extra_flags=extra_flags,
                        explicit_cc=explicit_cc, check_soundness=True,
                        strict_soundness=eff_strict, minimum_proof=minimum_proof,
                        certify=eff_certify, verify_readback=eff_readback,
                        static_inputs=static_inputs, checking_once=checking_once,
                        auto_check_once=auto_check_once, preset_record=preset_report,
                        diagnostics=diagnostics,
                    )
                )
            except LoopyCCacheFallbackNeeded as exc:
                fallback_reason = str(exc)
                if eff_backend is None:
                    try:
                        return _try_lir_c_cached()
                    except LIRCFallbackNeeded:
                        pass

        # 5. Ozaki path or `loopy` Compiled runtime fallback (polymorphic/ragged/etc.).
        _refuse_compiled_fallback_if_options_dropped(
            sched, fallback_reason=fallback_reason, verify_readback=verify_readback,
            eff_readback=eff_readback, eff_certify=eff_certify,
            extra_flags=extra_flags, explicit_cc=explicit_cc, openmp=openmp,
            native=native, opt_level=opt_level, cache=cache,
            minimum_proof=minimum_proof,
        )
        return sched.compiled(
            queue,
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
            strict_soundness=eff_strict,
        )

    def _resolve_c_ozaki_lowering(self) -> Any:
        """Lazily detect verified Ozaki INT8-VNNI FP64 GEMM lowering if eligible."""
        if "_term" not in self.__dict__ or self.__dict__.get("_lir_schedule"):
            return None
        if self.__dict__.get("_disable_ozaki_vnni", False):
            return None
        if self.__dict__.get("_step_texts"):
            return None
        if "_c_ozaki_lowering_cached" in self.__dict__:
            return self.__dict__["_c_ozaki_lowering_cached"]
        origin = getattr(self._source, "_origin", None)
        origin_term = None
        if origin is not None:
            unbound_consts = getattr(origin, "unbound_const_params", None) or {}
            has_req_const = any(
                default is inspect.Parameter.empty
                for _spec, default in unbound_consts.values()
            )
            if not has_req_const:
                origin_term = getattr(origin, "term", None)
        from loopty.backends.c_isa_simd import detect_c_ozaki_sliced_term

        low = detect_c_ozaki_sliced_term(self._term, origin_term=origin_term)
        self.__dict__["_c_ozaki_lowering_cached"] = low
        return low

    def compile_c(
        self,
        *,
        native: bool | None = True,
        openmp: bool = True,
        contract: bool | None = None,
        opt_level: int = 3,
        fast_math: bool | None = None,
        math_policy: Any = None,
        checking_once: Any = True,
        check_contract: bool = True,
        strided: bool | Sequence[str] = False,
        extra_flags: Sequence[str] = (),
        explicit_cc: str | None = None,
        strict_soundness: bool | None = None,
        backend: str = "loopy",
        shape_hints: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
        diagnostics: Any = None,
    ) -> Any:
        """Compile this schedule into a zero-copy native host C shared library.

        Delegates to :func:`loopty.backends.native_c.compile_native_c` (or
        automatically to the multi-stage arena C driver when backed by a
        multi-stage plan, or the verified AVX-512 VNNI / AVX2 / ARM64 SDOT
        Ozaki backend for ``ozaki_slice(..., slice_dtype="int8")`` FP64 GEMM
        schedules).

        Pass ``backend="lir"`` to lower the transformed schedule through the
        zero-``loopy`` LIR -> C99 emitter instead of the default ``"loopy"``
        code generator (enforcing the exact same S2 soundness gates).
        """
        if getattr(self, "_pipeline", None) is not None or (
            (shape_hints is not None or sizes is not None or alignment is not None)
            and self._has_multiple_stages()
        ):
            pipe = self._to_internal_pipeline(
                size_hints=shape_hints or sizes,
                alignment=64 if alignment is None else alignment,
            )
            return pipe.compile_c(
                shape_hints=shape_hints,
                sizes=sizes,
                alignment=alignment,
                opt_level=opt_level,
                fast_math=bool(fast_math) if fast_math is not None else False,
                math_policy=math_policy,
                native=native,
                check_contract=check_contract,
            )
        import contextlib

        from loopty.verify.decided import check_basis, refuse_refuted_basis, strict

        if backend not in ("loopy", "lir"):
            raise ValueError(
                f"compile_c(backend={backend!r}): expected 'loopy' or 'lir'"
            )

        if getattr(self, "_lir_schedule", None) is not None:
            from loopty.backends.lir_lower import compile_lir_backed_schedule

            return compile_lir_backed_schedule(
                self,
                target="c",
                cache=True,
                backend="lir" if backend == "lir" else None,
                openmp=openmp,
                native=native,
                opt_level=opt_level,
                extra_flags=extra_flags,
                explicit_cc=explicit_cc,
                strict_soundness=strict_soundness,
                diagnostics=diagnostics,
            )

        eff_strict = (
            strict_soundness
            if strict_soundness is not None
            else getattr(self, "_strict_soundness", None)
        )
        strict_ctx = (
            strict(eff_strict) if eff_strict is not None else contextlib.nullcontext()
        )
        with strict_ctx:
            if backend == "loopy" and strided is False:
                c_ozaki = self._resolve_c_ozaki_lowering()
                if c_ozaki is not None:
                    from loopty.backends.c_isa_simd import compile_c_ozaki_fp64_gemm

                    basis = check_basis(self, checked_by_calls=False)
                    refuse_refuted_basis(basis, context="C compilation")
                    ozaki = compile_c_ozaki_fp64_gemm(
                        lowering=c_ozaki,
                        native=True if native is None else bool(native),
                        openmp=openmp,
                        extra_flags=extra_flags,
                    )
                    ozaki.basis = basis
                    return _from_schedule(ozaki, self)
            from loopty.backends.native_c import compile_native_c
            from loopty.schedule.split_complex import taking_arguments

            compiled = compile_native_c(
                self,
                native=native,
                openmp=openmp,
                contract=contract,
                opt_level=opt_level,
                fast_math=fast_math,
                math_policy=math_policy,
                checking_once=checking_once,
                check_contract=check_contract,
                strided=strided,
                extra_flags=extra_flags,
                explicit_cc=explicit_cc,
                backend=backend,
                diagnostics=diagnostics,
            )
            return _from_schedule(taking_arguments(compiled, self), self)

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Compile (cached weakly per OpenCL context) and enqueue directly."""
        from loopty.backends.compiled import _inner_context, _normalize_checking_once

        once_key = _normalize_checking_once(checking_once)
        if self._target != "opencl":
            if queue is not None:
                raise TypeError(
                    f"{self!r} is a C schedule and runs on the host; pass "
                    "queue=None or retarget('opencl') before launch(queue, ...)"
                )
            with _SCHEDULE_LAUNCH_LOCK:
                by_once = self.__dict__.get("_host_launch_cache")
                if by_once is None:
                    by_once = {}
                    self._host_launch_cache = by_once
                compiled = by_once.get(once_key)
                if compiled is None:
                    base = by_once.get(())
                    if base is None:
                        base = self.compiled()
                        by_once[()] = base
                    if once_key == ():
                        compiled = base
                    elif once_key is True:
                        compiled = base.checking_once()
                    else:
                        compiled = base.checking_once(*once_key)
                    by_once[once_key] = compiled
            return compiled.launch(
                None, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )

        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                f"{self!r}.launch() expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        ctx = queue.context
        with _SCHEDULE_LAUNCH_LOCK:
            cache = self.__dict__.get("_launch_cache")
            if cache is None:
                cache = weakref.WeakKeyDictionary()
                self._launch_cache = cache
            by_once = cache.get(ctx)
            if by_once is None:
                by_once = {}
                cache[ctx] = by_once
            compiled = by_once.get(once_key)
            if compiled is None:
                base = by_once.get(())
                if base is None:
                    base = self.compiled(_inner_context(ctx))
                    by_once[()] = base
                if once_key == ():
                    compiled = base
                elif once_key is True:
                    compiled = base.checking_once()
                else:
                    compiled = base.checking_once(*once_key)
                by_once[once_key] = compiled
        return compiled.launch(
            queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Schedule:
        """Replay this schedule onto a specialized source kernel or program."""
        source = self._first_source
        if not hasattr(source, "specialize"):
            raise TypeError(
                f"{self!r}: its source ({type(source).__name__}) "
                "cannot be specialized"
            )
        specialized_source = source.specialize(mapping, **bindings)
        if specialized_source is source:
            return self
        if self._workgroup_plan is not None:
            plan = self._workgroup_plan
            base_spec = plan.base.specialize(mapping, **bindings)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base_spec.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
            self._transfer_soundness_to(out)
            if self._examples is not None:
                out = out.example(**self._examples)
            return out
        return self._rebuild(
            specialized_source,
            target=self._target,
            sizes=dict(self._sizes),
            layouts=dict(self._layouts) if self._layouts else None,
            replay_steps=self._steps,
            replay_at=self._steps_at,
            preserve_made_at=True,
            preserve_examples=True,
        )

    def __getitem__(self, item: Any) -> Schedule:
        """Positional ``DType`` specialization: ``sched[np.complex128]``."""
        source = self._first_source
        if not hasattr(source, "unbound_type_params"):
            raise TypeError(
                f"{self!r}: its source ({type(source).__name__}) "
                "has no DType parameters"
            )
        items = item if isinstance(item, tuple) else (item,)
        unbound = source.unbound_type_params
        if not unbound:
            raise TypeError(f"{self!r} has no unbound DType parameters to specialize")
        if len(items) > len(unbound):
            names = ", ".join(dt.name for dt in unbound)
            raise TypeError(
                f"{self!r} takes at most {len(unbound)} DType binding(s) "
                f"({names}), got {len(items)}"
            )
        return self.specialize(
            {dt: val for dt, val in zip(unbound, items, strict=False)}
        )

    def require_buildable(self) -> None:
        """Raise :class:`UnbuildableSchedule` unless code can be generated."""
        if (
            not self._is_lir_backed()
            and not self._is_pipeline_backed()
            and self._lowering is None
        ):
            self._ensure_loopy()
        self._ensure_buildable()
        reason = self._unbuildable or self._exact_in_float32()
        if reason is None:
            return
        step = self._unbuildable_step
        lines = [
            f"Error: {self!r} cannot be built for the {self._target} target: "
            f"{reason}",
        ]
        if step:
            lines.append(f"Where: {step}")
        lines.append(
            f"Fix: {_unbuildable_fix_hint(reason, self._target, step)}"
        )
        raise UnbuildableSchedule(
            "\n".join(lines),
            reason=reason,
            fact=next(
                (fact for fact in self.facts() if fact.kind == "buildable"), None
            ),
            step=step,
        )

    def _left_in_float32(self) -> dict[str, tuple[str, ...]]:
        """The roundings to float16 this target's code leaves out, by statement."""
        if self._target not in _GPU_TARGETS or self.__dict__.get("_wmma_specs"):
            return {}
        from loopty.ir.promotion import statements_left_in_float32

        unrounded = frozenset(self._float32_scratch())
        kept = self.__dict__.get("_float32_kept")
        if kept is None or kept[0] is not self._term or kept[1] != unrounded:
            found = statements_left_in_float32(self._term, unrounded)
            kept = self._float32_kept = (self._term, unrounded, found)
        return kept[2]

    def _float32_scratch(self) -> Iterator[str]:
        """The float16 arrays that this target's code keeps in float32, or nowhere.

        A window is an array of the kernel's own, and those are declared float.
        """
        yield from self._substituted
        if self._kernel is None:
            return
        entry = self._kernel.default_entrypoint
        for stmt in self._term.stmts:
            insn = entry.id_to_insn.get(self._lowering.insn_ids.get(stmt.id))
            for name in () if insn is None else insn.assignee_var_names():
                held = entry.temporary_variables.get(name)
                if held is not None and held.address_space in (
                    lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE
                ):
                    yield stmt.assignee.array

    def _exact_in_float32(self) -> str | None:
        """Why an exact array would not get the number the kernel states, if so."""
        from loopty.ir.trace.reductions import accesses_in

        left = self._left_in_float32()
        if not left:
            return None
        # What reads a number that is rounded differently differs as well.
        differ = {s.assignee.array for s in self._term.stmts if s.id in left}
        grew = True
        while grew:
            grew = False
            for stmt in self._term.stmts:
                read = {a.array for a in accesses_in((stmt.expr, stmt.guard))}
                if stmt.assignee.array not in differ and read & differ:
                    differ.add(stmt.assignee.array)
                    grew = True
        for name, typ in self._term.array_types.items():
            exact = getattr(typ.dtype, "exactness", None) == "exact"
            if name in differ and exact:
                return (
                    f"{self._shown_array(name)} is exact, and {self._target} code "
                    "computes float16 numbers in float32, without the roundings to "
                    "float16 that NumPy does"
                )
        return None

    def _float32_facts(self) -> tuple[Any, ...]:
        """What the roundings that this target's code leaves out do to each result."""
        from lanky.ledger import Fact, Status

        def fact(kind: str, about: str, where: str, statement: str, **rest: Any) -> Any:
            return Fact(
                id=self._fact_id("cast", (), f"{kind}:float16:{about}"),
                kind=kind,
                statement=statement,
                term=None,
                where=where or self._kernel_where(),
                owner=self._term.name,
                **rest,
            )

        left = self._left_in_float32()
        facts = [
            fact(
                "exactness",
                stmt.id,
                stmt.where,
                f"{self._target} code computes {self._shown_array(stmt.assignee.array)}"
                " with other roundings than the kernel: the kernel rounds "
                f"{_joined(left[stmt.id])} to float16, as NumPy does, and the code "
                "keeps them in float32",
                status=Status.DECIDED,
                decided_by="type",
                provenance={"target": self._target, "roundings": left[stmt.id]},
            )
            for stmt in self._term.stmts
            if stmt.id in left
        ]
        reason = self._exact_in_float32()
        if reason is not None and self._unbuildable is None:
            facts.append(
                fact(
                    "buildable",
                    "",
                    "",
                    f"{self._target} code can be generated for {self._term.name}",
                    status=Status.REFUTED,
                    decided_by="type",
                    provenance={"target": self._target, "reason": reason},
                )
            )
        return tuple(facts)

    def retarget(self, target: str) -> Schedule:
        """The same transformations, checked again against another target."""
        if target == self._target:
            return self
        if (
            getattr(self, "_lir_schedule", None) is not None
            or getattr(self, "_pipeline", None) is not None
        ):
            return self._derive(target=target)
        if self._workgroup_plan is not None:
            plan = self._workgroup_plan
            base_ret = plan.base.retarget(target)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base_ret.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
            self._transfer_soundness_to(out)
            if self._examples is not None:
                out = out.example(**self._examples)
            return out
        return self._rebuild(
            self._first_source,
            target=target,
            sizes=dict(self._sizes),
            replay_steps=self._steps,
            replay_at=self._steps_at,
            preserve_made_at=True,
            preserve_examples=True,
        )

    def prove_value(self, /, **inputs: Any) -> Any:
        """The right value of the scheduled kernel on small inputs, proved by Lean.

        ``print(sched.prove_value(x=x, w=w))`` says what the kernel has to give, and
        whether every compiler has to return exactly that. ``judge`` of the result
        compares a compiled run with it. See :mod:`loopty.verify.right_value`.
        """
        from loopty.verify.right_value import right_value

        return right_value(self, inputs)

    def cross_check(self, /, **inputs: Any) -> Any:
        """Compare what every compiler and device here makes of the schedule.

        ``print(sched.cross_check())`` chooses small whole numbers that fit the types
        of the kernel, runs plain Python, loopty's interpreter, and every C compiler,
        WebAssembly toolchain and OpenCL device here, and compares the results. If one
        is wrong it says whether the compiler or loopty is at fault and what avoids it,
        and writes a small file that shows the fault without loopty. The answer is true
        if no result is wrong. See :mod:`loopty.backends.cross_check`.
        """
        from loopty.backends.cross_check import cross_check

        return cross_check(self, inputs)

    @property
    def tile_plan(self) -> Any:
        """Return the :class:`~loopty.perf.autotile.TilePlan` from :meth:`auto_tile`."""
        return self.__dict__.get("_tile_plan")

    @property
    def pack_specs(self) -> tuple[Any, ...]:
        """Return checked BLIS :class:`~loopty.schedule.pack.PanelPackSpec` entries."""
        return self.__dict__.get("_pack_specs", ())

    def pack(
        self,
        *handles: Any,
        tile: Any = None,
        micro_tile: Any = None,
        scope: Any = None,
        align: int | None = None,
        k_unroll: int | None = None,
        prefetch: bool | None = None,
        omp_schedule: str | None = None,
        simd_width_bits: int | None = None,
        parallel: bool | None = None,
    ) -> Schedule:
        """Pack polyhedral-domain arrays or apply checked BLIS panel packing.

        When to use / Gotchas:
            - Positional handles only: packs ``Where``/``Sigma`` arrays densely.
            - With BLIS kwargs (``tile``, ``micro_tile``, ``scope``, ``align``,
              ``k_unroll``, ``prefetch``, ``omp_schedule``, ``parallel``): emits
              a 64-byte-aligned panel-packed microkernel for GEMM/contractions.

        Example::

            sched = Schedule(gemm, target="c").pack(gemm.A, gemm.B, tile=(64, 64))

        Evidence:
            ``ISL-decided`` (packing bijection & bounds); ``readback-checked``.
        """
        if all(
            opt is None
            for opt in (
                tile,
                micro_tile,
                scope,
                align,
                k_unroll,
                prefetch,
                omp_schedule,
                simd_width_bits,
                parallel,
            )
        ):
            return super().pack(*handles)
        from loopty.schedule.pack import apply_panel_pack

        return apply_panel_pack(
            self,
            handles,
            tile=tile,
            micro_tile=micro_tile,
            scope=scope,
            align=align,
            k_unroll=k_unroll,
            prefetch=prefetch,
            omp_schedule=omp_schedule,
            simd_width_bits=simd_width_bits,
            parallel=parallel,
        )

    def auto_tile(
        self,
        device: Any = None,
        *,
        pack: bool = True,
        shapes: Mapping[str, int] | None = None,
        k_unroll: int | None = None,
        omp_schedule: str = "static",
        prefetch: bool = True,
        host_isa: bool = True,
    ) -> Schedule:
        """Automatically derive and apply hardware-optimal tiles from ``device``."""
        from loopty.perf.autotile import auto_tile

        return auto_tile(
            self,
            device=device,
            pack=pack,
            shapes=shapes,
            k_unroll=k_unroll,
            omp_schedule=omp_schedule,
            prefetch=prefetch,
            host_isa=host_isa,
        )

    def precision(
        self,
        spec: Any = "fp32",
        *,
        accum: Any = None,
        bounds: Any = None,
        tol: float | None = None,
        reduction_len: int | None = None,
        cond_est: float = 1.0,
        sizes: Mapping[str, int] | None = None,
        per_block_scale: bool = False,
        strict: bool = True,
        error_model: str = "worst_case",
        allow_non_ieee: bool = False,
    ) -> Schedule:
        """Transform a ``Real``/polymorphic schedule into a checked target precision.

        Verifies dynamic-range safety, reduction accumulator width, and Higham
        mixed-precision error bounds before lowering. Supports both single-stage
        and multi-stage schedules (including per-stage mappings like
        ``{"mha": "fp32", "*": "fp16"}``). Refuses unsafe precision drops with
        :class:`~loopty.verify.precision.PrecisionBudgetError` when
        ``strict=True``.
        """
        if getattr(self, "_pipeline", None) is not None:
            from loopty.verify.precision import transform_pipeline_precision

            new_pipe = transform_pipeline_precision(
                self._pipeline,
                spec,
                accum=accum,
                bounds=bounds,
                tol=tol,
                reduction_len=reduction_len,
                cond_est=cond_est,
                sizes=sizes,
                per_block_scale=per_block_scale,
                strict=strict,
                error_model=error_model,  # type: ignore[arg-type]
                allow_non_ieee=allow_non_ieee,
            )
            return self._wrap_internal_pipeline(new_pipe)

        if self._has_multiple_stages() and (
            isinstance(spec, Mapping)
            and any(
                k not in ("*", "default")
                and k not in {p for p, _ in getattr(self._term, "params", ())}
                and k not in {t for t, _ in getattr(self._term, "temporaries", ())}
                for k in spec
            )
        ):
            from loopty.verify.precision import transform_pipeline_precision

            pipe = self._to_internal_pipeline(size_hints=sizes)
            new_pipe = transform_pipeline_precision(
                pipe,
                spec,
                accum=accum,
                bounds=bounds,
                tol=tol,
                reduction_len=reduction_len,
                cond_est=cond_est,
                sizes=sizes,
                per_block_scale=per_block_scale,
                strict=strict,
                error_model=error_model,  # type: ignore[arg-type]
                allow_non_ieee=allow_non_ieee,
            )
            return self._wrap_internal_pipeline(new_pipe)

        from loopty.verify.precision import transform_schedule_precision

        return transform_schedule_precision(
            self,
            spec,
            accum=accum,
            bounds=bounds,
            tol=tol,
            reduction_len=reduction_len,
            cond_est=cond_est,
            per_block_scale=per_block_scale,
            strict=strict,
            error_model=error_model,  # type: ignore[arg-type]
            allow_non_ieee=allow_non_ieee,
        )

    def batch(
        self,
        axis_name_or_size: Any,
        size_sym: Any = None,
        *,
        axis_name: str | None = None,
        layout: str | None = None,
        axis: int | None = None,
        shared_arrays: Iterable[Any] | None = None,
        batched_args: Iterable[Any] | None = None,
    ) -> Schedule:
        """Lift a single-RHS schedule over a batch axis without cloning ``@kernel``.

        When to use / Gotchas:
            - Turns a matvec/operator into a batched GEMM-like kernel sharing
              operator weights via ``shared_arrays`` (or ``batched_args``).
            - Supports ``batch('rhs', K, layout='trailing'|'leading')`` and
              ``batch(n_rhs, batched_args=..., axis=-1|0)``.

        Example::

            sched = Schedule(matvec, target="c").batch("rhs", K, layout="trailing")

        Evidence:
            ``ISL-decided`` (lifted domain & shared-read reuse); ``readback-checked``.
        """
        from loopty.schedule.batch_lift import batch_schedule

        return batch_schedule(
            self,
            axis_name_or_size,
            size_sym,
            axis_name=axis_name,
            layout=layout,
            axis=axis,
            shared_arrays=shared_arrays,
            batched_args=batched_args,
        )

    def split_complex(self) -> Schedule:
        """Compute a complex kernel in real arithmetic, on two arrays for each one.

        The build takes the arrays of the kernel as it is written. ``run(w=w)``
        copies the parts of a complex ``w`` in, and out again where the kernel
        stores into ``w``. ``run(w=(w_re, w_im))`` copies nothing.
        """
        from loopty.schedule.split_complex import split_complex_schedule

        return split_complex_schedule(self)

    def fold_symmetric(
        self,
        axis: Any,
        *,
        parity: str = "even_odd",
        matrix: Any = None,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> Schedule:
        """Fold a symmetric contraction along ``axis`` into even/odd halves.

        Halves contraction FLOPs per folded axis (2x in 1D, 4x in 2D, 8x in 3D)
        with compile-time and runtime symmetry witnesses, refusing non-symmetric
        matrices.
        """
        from loopty.schedule.algebraic import fold_symmetric_schedule

        return fold_symmetric_schedule(
            self,
            axis,
            parity=parity,
            matrix=matrix,
            rtol=rtol,
            atol=atol,
        )

    def ring_buffer(
        self,
        buf: str | Any,
        axis: str | Any,
        *,
        window: int | None = None,
        mode: str = "registers",
    ) -> Schedule:
        """Compact a recurrence/sliding-window temporary ``buf`` along ``axis``.

        Uses ISL to infer the exact read-after-write lookback distance (setting
        ``window = max_distance + 1`` when ``window is None``), proves no live
        slot is clobbered (``0 REFUTED``), and lowers into either explicit
        shift-register temporaries (``mode="registers"``, ``window <= 4``) or a
        modulo ring buffer ``scratch[k % window, ...]`` (``mode="modulo"``).
        ``unroll(axis, window)`` after that one leaves no modulo.

        The loop may run upward or downward, ``for k in reversed(x.dom)``, and start
        values may be stored in front of it. An array of the caller's keeps every
        value the loop stores; only the loop's reads take the window. A window that
        is too short is refused with the read that breaks it (docs/recurrences.md).
        """
        from loopty.schedule.ring_buffer import ring_buffer_schedule

        return ring_buffer_schedule(
            self,
            buf,
            axis,
            window=window,
            mode=mode,  # type: ignore[arg-type]
        )

    @property
    def derivation_report(self) -> Any:
        """Return the :class:`~loopty.derive.DerivationReport` if derived."""
        return self.__dict__.get("_derivation_report")

    @property
    def ring_buffers(self) -> dict[str, Any]:
        """Return metadata for buffers compacted by :meth:`ring_buffer`."""
        return dict(self.__dict__.get("_ring_buffers", {}))

    def precision_report(self) -> Any:
        """Return the :class:`~loopty.verify.precision.PrecisionReport` for this
        schedule."""
        if getattr(self, "_pipeline", None) is not None:
            from loopty.verify.precision import pipeline_precision_report

            return pipeline_precision_report(self._pipeline)
        from loopty.verify.precision import schedule_precision_report

        return schedule_precision_report(self)

    def artifact_facts(self, arguments: Mapping[str, Any] | None = None) -> tuple:
        """What the compiled library of this schedule does, read off the build."""
        from loopty.verify.artifact import artifact_facts

        return artifact_facts(self, arguments)

    def quantize(
        self,
        arg: Any,
        scheme: Any = "Q8_0",
        *,
        k_tile: int | None = None,
        name: str | None = None,
    ) -> Any:
        """Lower a floating-point weight matrix ``arg`` into a block-quantized sch..."""
        from loopty.schedule.quantize import quantize_kernel

        arg_name = arg if isinstance(arg, str) else getattr(arg, "name", str(arg))
        return quantize_kernel(
            self,
            arg_name,
            scheme,
            target=self.target,
            k_tile=k_tile,
            name=name,
        )

    def quantize_storage(
        self,
        array: Any,
        storage_dtype: Any = "fp16",
        *,
        scale: str | None = "per_row",
        compute_dtype: Any = "fp32",
    ) -> Schedule:
        """Keep an input in ``fp16``, ``bf16`` or ``int8``, and read it as a float.

        ``schedule.quantize_storage(k.w)`` reads ``w_fp16[i, j] * w_scale[i]`` where
        the kernel says ``w[i, j]``. ``scale`` is ``"per_row"``, one factor for each
        run of the last index, ``"per_array"``, or ``None``. The build takes ``w``
        and rounds it at every call, or takes what :meth:`store` made of it once.
        ``facts()`` and ``precision_report()`` say how far a stored number is from
        the one it was made from.
        """
        from loopty.schedule.quantize_storage import quantize_storage

        return quantize_storage(
            self, array, storage_dtype=storage_dtype, scale=scale,
            compute_dtype=compute_dtype,
        )

    def store(self, **arrays: Any) -> Any:
        """An array in the storage of :meth:`quantize_storage`, to pass many times."""
        from loopty.schedule.quantize_storage import store

        return store(self, arrays)

    def tile_waterfall(
        self,
        loop: Any,
        widths: Sequence[int] = (8, 4, 1),
        *,
        hoist: str | Sequence[str] | None = None,
        name: str | None = None,
    ) -> Any:
        """Decompose ``loop`` into ISL-proved disjoint, exhaustive greedy strips."""
        from loopty.schedule.waterfall import tile_waterfall

        return tile_waterfall(
            self, loop, widths=widths, hoist=hoist, target=self.target, name=name
        )

    def specialize_when(
        self,
        guard: Any,
        transform: Any,
        fallback_transform: Any = None,
        *,
        label: str | None = None,
        name: str | None = None,
        verify_equivalence: bool = True,
        require_disjoint: bool = False,
    ) -> Any:
        """Create a Timsort-style checked
        :class:`~loopty.schedule.guards.DispatchSchedule`."""
        from loopty.schedule.guards import specialize_when

        return specialize_when(
            self,
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            name=name,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )

    def fast_path(
        self,
        guard: Any,
        transform: Any,
        fallback_transform: Any = None,
        *,
        label: str | None = None,
        name: str | None = None,
        verify_equivalence: bool = True,
        require_disjoint: bool = False,
    ) -> Any:
        """Ergonomic alias for :meth:`specialize_when`."""
        return self.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            name=name,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )

    def minimal_order(self) -> Any:
        """The minimal order the mathematics requires, separated from storage reuse.

        Always computed on the kernel as written (before loop steps). Print the
        result to see which pairs are required by values, which come only from
        storage reuse (with ``sched.rename(...)`` hints), and which loops are free.
        """
        from loopty.schedule.values import minimal_order

        return minimal_order(self)

    def rename(
        self,
        array: Any,
        *,
        along: Any = None,
        name: str | None = None,
    ) -> Schedule:
        """Give reused storage of ``array`` its own array (checked by ISL).

        Works on scratch arrays (splitting disjoint writes or expanding along an
        enclosing loop via ``along=``) and on output parameters whose earlier
        values are only used inside (keeping the parameter's final values intact).
        """
        from loopty.schedule.values import rename_schedule

        return rename_schedule(self, array, along=along, name=name)

    def certify(
        self,
        *,
        timeout: float = 600,
        flags: Sequence[str] = (),
        read_back: bool = True,
        c_code: str | None = None,
        read_back_backend: str = "auto",
    ) -> Any:
        """What Lean proves of this schedule for all sizes, plus Proof L3 C99 readback.

        Nothing else calls this, so a build does not wait for Lean. ``flags``
        names any extra compiler flags (such as ``"-ffast-math"``) so rounding
        bounds can report when a flag breaks the standard rounding model. When
        ``read_back`` is True (the default), ``Certified.c_readback`` carries a
        separate :class:`~loopty.verify.c_readback.CReadbackReport` labelled
        ``"readback-checked"`` / ``"refused"`` / ``"not read back"`` so users
        can distinguish readback evidence from Lean proofs. See
        :mod:`loopty.schedule.certificate`.
        """
        from loopty.schedule.certificate import certify

        return certify(
            self,
            timeout=timeout,
            flags=flags,
            read_back=read_back,
            c_code=c_code,
            read_back_backend=read_back_backend,
        )

    def roofline(
        self,
        profile: Any = None,
        *,
        shapes: Mapping[str, int] | None = None,
        code: str | None = None,
    ) -> Any:
        """Compute a 3-layer hardware-pipe roofline + Little's-Law report."""
        from loopty.perf.roofline import analyze_roofline

        return analyze_roofline(self, profile, shapes=shapes, code=code)

    def suggest_optimizations(
        self,
        profile: Any = None,
        *,
        shapes: Mapping[str, int] | None = None,
    ) -> Any:
        """Discover polyhedral and hardware-pipe optimization opportunities."""
        from loopty.perf.roofline import suggest_optimizations

        return suggest_optimizations(self, profile, shapes=shapes)

    def check_contracts(
        self,
        contracts: Sequence[Any],
        *,
        profile: Any = None,
        shapes: Mapping[str, int] | None = None,
        code: str | None = None,
        compiler_stats: Mapping[str, Any] | None = None,
    ) -> Any:
        """Verify declarative performance ``contracts`` against this schedule."""
        from loopty.verify.contracts import check_contracts

        return check_contracts(
            self,
            contracts,
            profile=profile,
            shapes=shapes,
            code=code,
            compiler_stats=compiler_stats,
        )

    def enforce_contracts(
        self,
        contracts: Sequence[Any],
        *,
        profile: Any = None,
        shapes: Mapping[str, int] | None = None,
        code: str | None = None,
        compiler_stats: Mapping[str, Any] | None = None,
    ) -> Any:
        """Verify ``contracts`` and raise PerformanceContractError on failure."""
        from loopty.verify.contracts import enforce_contracts

        return enforce_contracts(
            self,
            contracts,
            profile=profile,
            shapes=shapes,
            code=code,
            compiler_stats=compiler_stats,
        )

    def profile(
        self,
        inputs: Mapping[str, Any],
        *,
        device_profile: Any = None,
        flops: float | None = None,
        bytes_moved: float | None = None,
        dtype_ablation_fn: Any = None,
        warmup: int = 2,
        repeats: int = 7,
        queue: Any = None,
        collect_compiler_feedback: bool = False,
    ) -> Any:
        """Profile this schedule against empirically calibrated device ceilings."""
        from loopty.perf.profiler import profile_kernel

        return profile_kernel(
            self,
            inputs,
            target=self.target,
            queue=queue,
            device_profile=device_profile,
            flops=flops,
            bytes_moved=bytes_moved,
            dtype_ablation_fn=dtype_ablation_fn,
            warmup=warmup,
            repeats=repeats,
            collect_compiler_feedback=collect_compiler_feedback,
        )

    @property
    def wasm_lowering(self) -> Any:
        """Specialized WebAssembly SIMD128 lowering recognized from this term (#921).

        Returns a :class:`~loopty.backends.wasm.WasmLoweringMatch` when this
        schedule targets ``"wasm"`` and matches a specialized SIMD128 lowering,
        or ``None`` otherwise.
        """
        if self._target != "wasm":
            return None
        from loopty.backends.wasm.recognize import recognize_wasm_lowering

        policy = getattr(self, "_math_policy", None)
        fast = bool(getattr(policy, "fast_transcendentals", False))
        return recognize_wasm_lowering(self, simd128=True, fast_math=fast)
