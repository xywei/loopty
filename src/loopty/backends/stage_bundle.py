# SPDX-License-Identifier: MIT
"""Multi-kernel :class:`StageBundle` and ``@loopty.stage`` single-``.so`` compiler.

Compiles checked :class:`~loopty.schedule.Schedule`,
:class:`~loopty.ir.lir_schedule.LIRSchedule`, :class:`~loopty.ir.lir.LIRKernel`,
:class:`~loopty.ir.foreign.ForeignFunc` (``@loopty.foreign``), and
:class:`~loopty.backends.aot.AOTExternalCModule` entries into **one single C99
translation unit -> one ``.so``** with **one ``cc`` invocation** (SHA-256
content-addressed disk cache), unified :class:`~loopty.backends.call_plan.CallPlan`
entry checks on every callable entry point (including ``AOTExternalCFunc``s),
optional shared ``loopty_arena_t`` workspace (:meth:`StageBundle.arena_plan`),
Step-5 inner contract verification, and zero-retention ``.bind(...)``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from loopty.backends._stage_bundle_dispatch import (
    StageSpec,
    _apply_target_schedule_to_stage,
    _compile_non_c_stage_bundle,
    _dtype_token,
    _freeze_value,
    _normalize_bundle_target,
    _queue_token,
    _resolve_for_params_args,
    _specialize_stage_item,
    _StageBundleTargetCache,
)
from loopty.backends._stage_bundle_helpers import (
    BoundStageExternalCall,
    StageExternalFuncHandle,
    _compute_bundle_arena_plan,
    _emit_external_entry_check_c,
    _emit_helper_defs,
    _emit_lir_entry_with_shared_ffi,
    _prepare_lir_entry,
    _PreparedStageEntry,
    _sanitize_ident,
    _strip_foreign_wrapper_preamble,
)
from loopty.backends.aot.codegen import (
    _emit_arena_header,
    _emit_arena_impl,
)
from loopty.backends.aot.models import (
    _EXTERNAL_EVIDENCE_LABEL,
    AOTExternalCModule,
)
from loopty.backends.aot.prepare import (
    _format_c_include,
    _normalize_link_lib,
)
from loopty.backends.aot.runtime import AOTArena
from loopty.backends.c_cache import (
    CachedCSharedLib,
    CachedLIRCKernel,
    compile_c_source_cached,
)
from loopty.backends.fast_math import refuse_fast_math_flags
from loopty.backends.foreign_ffi import (
    CompiledForeignFunc,
    _emit_foreign_wrapper_c,
)
from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL, ForeignFunc
from loopty.ir.lir._foreign_c import (
    collect_foreign_calls,
    collect_foreign_cflags,
    collect_foreign_link_flags,
    emit_foreign_preamble,
)

__all__ = [
    "BoundStageExternalCall",
    "CompiledStageBundle",
    "StageBundle",
    "StageExternalFuncHandle",
    "StageKernel",
    "StageSpec",
    "stage",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# ---------------------------------------------------------------------------
# CompiledStageBundle & StageBundle
# ---------------------------------------------------------------------------


class CompiledStageBundle:
    """Loaded single-``.so`` multi-kernel stage bundle with ``CallPlan`` handles."""

    def __init__(
        self,
        *,
        name: str,
        shared: CachedCSharedLib | None,
        c_source: str,
        handles: Mapping[str, Any],
        primary_name: str | None,
        arena_bytes: int | None,
        compile_time_ms: float,
        cc_invocations: int,
        inner_contract_reports: Mapping[str, Any],
        evidence: Mapping[str, tuple[str, ...]],
        prepared_entries: tuple[_PreparedStageEntry, ...],
        precision_report: Any = None,
        numeric_lint_report: Any = None,
        diagnostics: Any = None,
        target: str = "c",
    ) -> None:
        self.name = name
        self.target: str = target
        self._shared = shared
        self.so_path: Path | None = shared.so_path if shared is not None else None
        self.cache_key: str = shared.cache_key if shared is not None else ""
        self.cache_hit: bool = shared.cache_hit if shared is not None else False
        self.cache_tier: str = shared.cache_tier if shared is not None else target
        self.compile_flags: tuple[str, ...] = (
            shared.compile_flags if shared is not None else ()
        )
        self.c_source: str = c_source
        self._handles: dict[str, Any] = dict(handles)
        self._primary_name = primary_name
        self.arena_bytes = arena_bytes
        self.compile_time_ms = compile_time_ms
        self.cc_invocations = cc_invocations
        self.inner_contract_reports: dict[str, Any] = dict(inner_contract_reports)
        self.evidence: dict[str, tuple[str, ...]] = dict(evidence)
        self._prepared_entries = prepared_entries
        self.precision_report: Any = precision_report
        self.numeric_lint_report: Any = numeric_lint_report
        self.diagnostics: Any = diagnostics

    @property
    def precision_floor(self) -> float:
        """Composed worst effective rounding floor across all stages."""
        if self.precision_report is None:
            return 0.0
        return float(self.precision_report.worst_error_bound)

    def stage_precision_report(self, key: str) -> Any:
        """Return the :class:`StagePrecisionReport` for stage ``key``."""
        if self.precision_report is None:
            raise AttributeError(
                f"CompiledStageBundle {self.name!r} has no precision report"
            )
        smap = self.precision_report.stage_map()
        if key not in smap:
            raise KeyError(
                f"CompiledStageBundle {self.name!r} has no stage precision "
                f"report for {key!r}; known stages: {sorted(smap)}"
            )
        return smap[key]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._handles)

    @property
    def primary(self) -> Any:
        if self._primary_name is None:
            raise AttributeError(
                f"CompiledStageBundle {self.name!r} has multiple stages "
                f"{list(self._handles)!r}; index by name (bundle['name'])"
            )
        return self._handles[self._primary_name]

    def __len__(self) -> int:
        return len(self._handles)

    def __contains__(self, item: object) -> bool:
        return item in self._handles

    def __getitem__(self, key: str) -> Any:
        return self._handles[key]

    def __getattr__(self, key: str) -> Any:
        handles = object.__getattribute__(self, "_handles")
        if key in handles:
            return handles[key]
        raise AttributeError(
            f"CompiledStageBundle {self.name!r} has no stage {key!r}"
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.primary(*args, **kwargs)

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind buffers with zero array retention on the bundle or layout cache.

        For a single-stage / ``@stage`` bundle, forwards directly to the primary
        stage handle. For a multi-stage bundle, pass the stage name as the first
        positional argument (``compiled.bind('matvec', ...)``) or call
        ``compiled['matvec'].bind(...)``.
        """
        if self._primary_name is not None and not (
            args and isinstance(args[0], str) and args[0] in self._handles
        ):
            return self._handles[self._primary_name].bind(*args, **kwargs)
        if args and isinstance(args[0], str) and args[0] in self._handles:
            return self._handles[args[0]].bind(*args[1:], **kwargs)
        raise TypeError(
            f"CompiledStageBundle {self.name!r} has multiple stages "
            f"{list(self._handles)!r}; call compiled['name'].bind(...) or "
            "compiled.bind('name', ...)"
        )

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        return _compute_bundle_arena_plan(
            self._prepared_entries, sizes=sizes, alignment=alignment
        )

    def create_arena(
        self,
        capacity_bytes: int | None = None,
        *,
        use_static: bool = False,
    ) -> AOTArena:
        """Create a zero-``malloc`` :class:`AOTArena` backed by this ``.so``."""
        if self._shared is None:
            raise RuntimeError(
                f"CompiledStageBundle {self.name!r} (target={self.target!r}) has no "
                "native C shared library backing a host AOTArena"
            )
        if use_static:
            cap = self.arena_bytes or 0
            return AOTArena(self._shared.lib, cap, use_static=True)
        eff_cap = (
            capacity_bytes
            if capacity_bytes is not None
            else (self.arena_bytes or 0)
        )
        return AOTArena(self._shared.lib, eff_cap, use_static=False)

    def __repr__(self) -> str:
        return (
            f"CompiledStageBundle(name={self.name!r}, target={self.target!r}, "
            f"stages={list(self._handles)!r}, "
            f"cc_invocations={self.cc_invocations}, cache_tier={self.cache_tier!r})"
        )


class StageBundle:
    """Compile multiple stages into one cached ``.so`` in a single ``cc`` call.

    When to use / Gotchas:
        - Use whenever a solver has multiple ``Schedule``, ``LIRSchedule``,
          ``LIRKernel``, ``@kernel``, ``@stage``, ``@foreign``, or
          ``AOTExternalCModule`` entries to avoid paying one ``cc`` compile and
          one shared-object load per kernel.
        - Shares one ``loopty_arena_t`` workspace and unified ``CallPlan``
          compiled entry checks across all stages; call ``bundle.compile()``
          and invoke ``compiled["stage_name"](...)`` or ``.bind(...)``.
        - ``name`` must be a valid C identifier.

    Example::

        from loopty import Schedule, StageBundle

        bundle = StageBundle(
            {"prep": Schedule(prep_knl), "solve": Schedule(solve_knl)},
            name="my_solver",
        )
        compiled = bundle.compile()
        compiled["prep"](x, tmp)
        compiled["solve"](tmp, out)

    Evidence:
        ``ISL-decided`` + ``readback-checked`` for verified polyhedral stages;
        ``external-ffi-unverified`` / ``external-c-unverified`` propagated
        honestly whenever foreign or external C entries are bundled.
    """

    def __init__(
        self,
        stages: Mapping[str, Any] | Sequence[Any],
        *,
        name: str = "stage_bundle",
        external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule = (),
        openmp: bool = True,
        opt_level: int = 3,
        native: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        arena_bytes: int | None = None,
        check_soundness: bool = True,
        compose_inner_contracts: bool = True,
        extra_flags: Sequence[str] = (),
        explicit_cc: str | None = None,
        cache: bool = True,
        primary: str | None = None,
        target_tol: float | None = None,
        precision_budget: Any = None,
        check_cancellation: bool = False,
        diagnostics: Any = None,
        target_schedules: Mapping[str, Callable[..., Any] | str] | None = None,
        schedule_factory: Callable[..., Any] | None = None,
        max_cache_entries: int = 64,
    ) -> None:
        if not _IDENT_RE.match(name):
            raise ValueError(
                f"StageBundle name must be a valid C identifier, got {name!r}"
            )
        if arena_bytes is not None and arena_bytes < 0:
            raise ValueError(f"arena_bytes must be >= 0, got {arena_bytes!r}")

        self.name = name
        self._openmp = openmp
        self._opt_level = opt_level
        self._native = native
        self._simd = simd
        self._unroll_pragmas = unroll_pragmas
        self._restrict = restrict
        self._arena_bytes = arena_bytes
        self._check_soundness = check_soundness
        self._compose_inner_contracts = compose_inner_contracts
        self._extra_flags = tuple(str(f) for f in extra_flags)
        self._explicit_cc = explicit_cc
        self._cache = cache

        ext_list: list[AOTExternalCModule] = []
        if isinstance(external_modules, AOTExternalCModule):
            ext_list.append(external_modules)
        else:
            ext_list.extend(external_modules)

        raw_items: list[tuple[str | None, Any]] = []
        if isinstance(stages, Mapping):
            for k, v in stages.items():
                if isinstance(v, AOTExternalCModule):
                    ext_list.append(v)
                else:
                    raw_items.append((str(k), v))
        elif isinstance(stages, Sequence) and not isinstance(stages, (str, bytes)):
            for item in stages:
                if isinstance(item, AOTExternalCModule):
                    ext_list.append(item)
                else:
                    raw_items.append((None, item))
        else:
            if isinstance(stages, AOTExternalCModule):
                ext_list.append(stages)
            else:
                raw_items.append((None, stages))

        if not raw_items and not ext_list:
            raise ValueError("StageBundle requires at least one stage or module")

        self._raw_items = tuple(raw_items)
        self._external_modules = tuple(ext_list)
        self._primary_override = primary
        self._target_tol = target_tol
        self._precision_budget = precision_budget
        self._check_cancellation = bool(check_cancellation)
        self._diagnostics = diagnostics
        norm_ts: dict[str, Callable[..., Any] | str] = {}
        if target_schedules is not None:
            for tk, tv in target_schedules.items():
                nt, _ = _normalize_bundle_target(str(tk))
                norm_ts[nt] = tv
        self._target_schedules = norm_ts
        self._schedule_factory = schedule_factory
        self._max_cache_entries = int(max_cache_entries)
        self._target_cache = _StageBundleTargetCache(self._max_cache_entries)
        self._prepared_cache: tuple[_PreparedStageEntry, ...] | None = None
        self._compiled_cache: CompiledStageBundle | None = None

    def with_precision_budget(
        self,
        budget: Any = None,
        *,
        target_tol: float | None = None,
        input_formats: Mapping[str, Any] | None = None,
        array_bindings: Mapping[str, Mapping[str, str]] | None = None,
        flows: Sequence[tuple[str, str]] | Mapping[str, str] = (),
        stage_order: tuple[str, ...] | None = None,
        cond_factors: Mapping[str, float] | None = None,
        certs: Any = (),
        reduction_lengths: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        error_model: str = "worst_case",
        strict: bool = True,
    ) -> StageBundle:
        """Return a new :class:`StageBundle` with a declarative precision budget."""
        from loopty.verify.precision.budget import PrecisionBudget

        if isinstance(budget, PrecisionBudget):
            eff_budget = budget
        else:
            eff_tol = (
                float(budget)
                if isinstance(budget, int | float) and not isinstance(budget, bool)
                else target_tol
            )
            eff_budget = PrecisionBudget(
                target_tol=eff_tol,
                input_formats=dict(input_formats or {}),
                array_bindings=dict(array_bindings or {}),
                flows=flows,
                stage_order=stage_order,
                cond_factors=dict(cond_factors or {}),
                certs=certs,
                reduction_lengths=dict(reduction_lengths or {}),
                sizes=dict(sizes or {}),
                error_model=error_model,  # type: ignore[arg-type]
                strict=strict,
            )
        stages_map: Any = (
            {k: v for k, v in self._raw_items if k is not None}
            if all(k is not None for k, _ in self._raw_items)
            else [v for _, v in self._raw_items]
        )
        return StageBundle(
            stages_map,
            name=self.name,
            external_modules=self._external_modules,
            openmp=self._openmp,
            opt_level=self._opt_level,
            native=self._native,
            simd=self._simd,
            unroll_pragmas=self._unroll_pragmas,
            restrict=self._restrict,
            arena_bytes=self._arena_bytes,
            check_soundness=self._check_soundness,
            compose_inner_contracts=self._compose_inner_contracts,
            extra_flags=self._extra_flags,
            explicit_cc=self._explicit_cc,
            cache=self._cache,
            primary=self._primary_override,
            target_tol=eff_budget.target_tol,
            precision_budget=eff_budget,
            check_cancellation=self._check_cancellation,
            diagnostics=self._diagnostics,
            target_schedules=self._target_schedules or None,
            schedule_factory=self._schedule_factory,
            max_cache_entries=self._max_cache_entries,
        )

    def precision_report(
        self,
        *,
        target_tol: float | None = None,
        precision_budget: Any = None,
        strict: bool = False,
    ) -> Any:
        """Compute and return the composed end-to-end :class:`PrecisionReport`."""
        from loopty.verify.precision.budget import propagate_precision_budget

        eff_budget = (
            precision_budget
            if precision_budget is not None
            else self._precision_budget
        )
        eff_tol = target_tol if target_tol is not None else self._target_tol
        return propagate_precision_budget(
            self,
            eff_budget,
            target_tol=eff_tol,
            strict=strict,
            name=self.name,
            prepared_entries=self._prepare(),
        )

    def lint_numerics(
        self,
        *,
        rules: str | Sequence[str] = "all",
        min_severity: str = "warning",
        strict: bool = False,
    ) -> Any:
        """Run compile-time catastrophic-cancellation lint across all stages."""
        from loopty.verify.numeric_lint import lint_numerics as _lint_numerics

        return _lint_numerics(
            self,
            rules=rules,
            min_severity=min_severity,  # type: ignore[arg-type]
            strict=strict,
        )

    @classmethod
    def from_stages(
        cls,
        stages: Mapping[str, Any] | Sequence[Any],
        *,
        name: str = "stage_bundle",
        **kwargs: Any,
    ) -> StageBundle:
        """Authoring helper building a :class:`StageBundle` from stages."""
        return cls(stages, name=name, **kwargs)

    @classmethod
    def from_specs(
        cls,
        specs: Mapping[str, Any] | Sequence[Any],
        *,
        name: str = "stage_bundle",
        target_schedules: Mapping[str, Callable[..., Any] | str] | None = None,
        schedule_factory: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> StageBundle:
        """Build a target-polymorphic :class:`StageBundle` from declarative specs.

        Each value in ``specs`` may be a :class:`StageSpec`, a ``@kernel``, a
        ``Schedule``, an ``LIRSchedule``, a ``ForeignFunc``, or an
        ``AOTExternalCModule``. Per-target schedule builders or checked presets
        may be attached per stage via :class:`StageSpec` or bundle-wide via
        ``target_schedules`` / ``schedule_factory``.
        """
        return cls(
            specs,
            name=name,
            target_schedules=target_schedules,
            schedule_factory=schedule_factory,
            **kwargs,
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> StageBundle:
        """Return a new :class:`StageBundle` with generic stages specialized."""
        if not mapping and not bindings:
            return self
        spec_items = [
            (k, _specialize_stage_item(v, mapping, **bindings))
            for k, v in self._raw_items
        ]
        stages_arg: Any = (
            {k: v for k, v in spec_items if k is not None}
            if all(k is not None for k, _ in spec_items)
            else [v for _, v in spec_items]
        )
        return StageBundle(
            stages_arg,
            name=self.name,
            external_modules=self._external_modules,
            openmp=self._openmp,
            opt_level=self._opt_level,
            native=self._native,
            simd=self._simd,
            unroll_pragmas=self._unroll_pragmas,
            restrict=self._restrict,
            arena_bytes=self._arena_bytes,
            check_soundness=self._check_soundness,
            compose_inner_contracts=self._compose_inner_contracts,
            extra_flags=self._extra_flags,
            explicit_cc=self._explicit_cc,
            cache=self._cache,
            primary=self._primary_override,
            target_tol=self._target_tol,
            precision_budget=self._precision_budget,
            check_cancellation=self._check_cancellation,
            diagnostics=self._diagnostics,
            target_schedules=self._target_schedules or None,
            schedule_factory=self._schedule_factory,
            max_cache_entries=self._max_cache_entries,
        )

    def for_target(
        self,
        target: str = "c",
        *,
        queue: Any = None,
        device: int = 0,
        dtype: Any = None,
        const_args: Mapping[str, Any] | None = None,
        allow_fallback: bool = False,
        fallback_order: Sequence[str] = ("c",),
        **compile_kwargs: Any,
    ) -> CompiledStageBundle:
        """Compile or fetch a cached :class:`CompiledStageBundle` for ``target``.

        Thread-safe bounded LRU cache keyed on
        ``(target, dtype, const_args, queue_token, device)`` with zero strong
        references to user arrays. Eliminates ad-hoc ``@lru_cache`` +
        ``if target == "opencl": ... else: ...`` wrappers in downstream code.
        """
        norm_t, raw_t = _normalize_bundle_target(target)
        spec_bindings: dict[Any, Any] = {}
        dtype_key: Any = None
        if dtype is not None:
            if isinstance(dtype, Mapping):
                spec_bindings.update(dtype)
                dtype_key = tuple(
                    sorted((str(k), _dtype_token(v)) for k, v in dtype.items())
                )
            else:
                spec_bindings["dtype"] = dtype
                dtype_key = _dtype_token(dtype)
        const_key: tuple[tuple[str, Any], ...] = ()
        if const_args:
            spec_bindings.update(const_args)
            const_key = tuple(
                sorted((str(k), _freeze_value(v)) for k, v in const_args.items())
            )
        q_tok = _queue_token(queue) if norm_t == "opencl" else None
        dev_tok = int(device) if norm_t == "cuda" else 0
        opts_key = tuple(
            sorted((str(k), _freeze_value(v)) for k, v in compile_kwargs.items())
        )
        cache_key = (raw_t, dtype_key, const_key, q_tok, dev_tok, opts_key)

        def _build() -> CompiledStageBundle:
            target_bundle = (
                self.specialize(spec_bindings) if spec_bindings else self
            )
            candidates = [raw_t]
            if allow_fallback:
                for fb in fallback_order:
                    fb_norm, fb_raw = _normalize_bundle_target(fb)
                    if fb_raw not in candidates and fb_norm != norm_t:
                        candidates.append(fb_raw)
            for idx, cand in enumerate(candidates):
                cand_norm, _ = _normalize_bundle_target(cand)
                try:
                    return target_bundle.compile(
                        target=cand,
                        queue=queue if cand_norm == "opencl" else None,
                        device=device,
                        **compile_kwargs,
                    )
                except Exception:  # noqa: BLE001
                    if idx + 1 >= len(candidates):
                        raise
            raise RuntimeError(f"Failed to compile StageBundle {self.name!r}")

        return self._target_cache.get_or_build(cache_key, _build)

    def for_params(
        self,
        mapping: Mapping[Any, Any] | None = None,
        /,
        *,
        target: str = "c",
        dtype: Any = None,
        queue: Any = None,
        device: int = 0,
        allow_fallback: bool = False,
        fallback_order: Sequence[str] = ("c",),
        compile_options: Mapping[str, Any] | None = None,
        **params: Any,
    ) -> CompiledStageBundle:
        """Auto-keyed lazy specialization for ``DType``/``Const``/``Optional[Arr]``.

        Ergonomic flat-keyword counterpart to :meth:`for_target` that shares
        the same thread-safe bounded LRU cache (zero user array retention)::

            compiled = bundle.for_params(dtype=np.float32, dim=3, w=None)
            compiled = bundle.for_params(T=np.float64, dim=2, w=True, target="c")
        """
        eff_dtype, const_args = _resolve_for_params_args(
            self, mapping, dtype=dtype, params=params
        )
        return self.for_target(
            target,
            queue=queue,
            device=device,
            dtype=eff_dtype,
            const_args=const_args or None,
            allow_fallback=allow_fallback,
            fallback_order=fallback_order,
            **dict(compile_options or {}),
        )

    def clear_cache(self, *, reset_stats: bool = False) -> int:
        """Clear cached multi-target compilations on this bundle."""
        self._compiled_cache = None
        return self._target_cache.clear(reset_stats=reset_stats)

    def cache_stats(self) -> dict[str, Any]:
        """Return thread-safe LRU cache statistics for :meth:`for_target`."""
        return self._target_cache.stats()

    def _prepare(self) -> tuple[_PreparedStageEntry, ...]:
        if self._prepared_cache is not None:
            return self._prepared_cache

        entries: list[_PreparedStageEntry] = []
        seen_names: set[str] = set()

        def _register_name(raw_name: str) -> str:
            ident = _sanitize_ident(raw_name)
            if ident in seen_names:
                raise ValueError(
                    f"Duplicate stage export name {ident!r} in StageBundle "
                    f"{self.name!r}; pass explicit unique names via a dict"
                )
            seen_names.add(ident)
            return ident

        for explicit_name, raw_item in self._raw_items:
            base_item = (
                raw_item.kernel if isinstance(raw_item, StageSpec) else raw_item
            )
            if isinstance(base_item, ForeignFunc):
                ename = _register_name(explicit_name or base_item.name)
                entries.append(
                    _PreparedStageEntry(
                        kind="foreign",
                        export_name=ename,
                        foreign_spec=base_item,
                        evidence=(FOREIGN_EVIDENCE_LABEL,),
                    )
                )
                continue

            if explicit_name is not None:
                ename = _register_name(explicit_name)
            else:
                inferred = (
                    getattr(base_item, "__name__", None)
                    or getattr(getattr(base_item, "kernel", None), "name", None)
                    or getattr(getattr(base_item, "_term", None), "name", None)
                    or getattr(getattr(base_item, "term", None), "name", None)
                    or getattr(base_item, "name", None)
                    or f"stage_{len(entries)}"
                )
                ename = _register_name(str(inferred))

            item, _spec = _apply_target_schedule_to_stage(
                raw_item,
                stage_name=ename,
                target="c",
                raw_target="c",
                bundle_target_schedules=self._target_schedules,
                bundle_schedule_factory=self._schedule_factory,
            )
            entries.append(
                _prepare_lir_entry(
                    ename,
                    item,
                    check_soundness=self._check_soundness,
                    compose_inner_contracts=self._compose_inner_contracts,
                )
            )

        seen_mods: set[tuple[str, str]] = set()
        for mod in self._external_modules:
            if not isinstance(mod, AOTExternalCModule):
                raise TypeError(
                    f"Expected AOTExternalCModule, got {type(mod).__name__}"
                )
            mkey = (mod.name, mod.source_sha256)
            if mkey in seen_mods:
                continue
            seen_mods.add(mkey)
            for fn in mod.functions:
                ename = _register_name(fn.name)
                entries.append(
                    _PreparedStageEntry(
                        kind="external_c",
                        export_name=ename,
                        ext_module=mod,
                        ext_func=fn,
                        ext_check_fn_name=f"{ename}__loopty_ext_entry_check",
                        evidence=(_EXTERNAL_EVIDENCE_LABEL,),
                    )
                )

        self._prepared_cache = tuple(entries)
        return self._prepared_cache

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        """Compute a unified shared-workspace :class:`ArenaPlan` across stages."""
        return _compute_bundle_arena_plan(
            self._prepare(), sizes=sizes, alignment=alignment
        )

    def compile(
        self,
        target: str = "c",
        *,
        queue: Any = None,
        device: int = 0,
        openmp: bool | None = None,
        opt_level: int | None = None,
        native: bool | None = None,
        arena_bytes: int | None = None,
        cache: bool | None = None,
        extra_flags: Sequence[str] = (),
        explicit_cc: str | None = None,
        target_tol: float | None = None,
        precision_budget: Any = None,
        check_cancellation: bool | None = None,
        diagnostics: Any = None,
        **target_kwargs: Any,
    ) -> CompiledStageBundle:
        """Compile all stages for ``target`` (default ``"c"``: 1 TU -> 1 ``.so``).

        For ``target="c"``, compiles all stages into **1 C99 TU -> 1 ``.so``**
        with **1 ``cc`` call**. For ``target="opencl"`` (requires ``queue=...``),
        ``target="cuda"`` (or ``"cuda:sm_XX"``), or ``target="wasm"``, applies
        each stage's target schedule / :class:`StageSpec` and returns a uniform
        :class:`CompiledStageBundle`.
        """
        norm_target, raw_target = _normalize_bundle_target(target)
        if norm_target != "c":
            return _compile_non_c_stage_bundle(
                self,
                target=norm_target,
                raw_target=raw_target,
                queue=queue,
                device=device,
                target_tol=target_tol,
                precision_budget=precision_budget,
                check_cancellation=check_cancellation,
                diagnostics=diagnostics,
                compile_options=target_kwargs,
            )
        t0 = time.perf_counter()
        entries = self._prepare()

        # Always compute composed end-to-end precision floor (raises
        # PrecisionBudgetError before cc when target_tol/budget is violated).
        from loopty.verify.precision.budget import propagate_precision_budget

        eff_budget = (
            precision_budget
            if precision_budget is not None
            else self._precision_budget
        )
        eff_tol = target_tol if target_tol is not None else self._target_tol
        prec_report = propagate_precision_budget(
            self,
            eff_budget,
            target_tol=eff_tol,
            name=self.name,
            prepared_entries=entries,
        )

        eff_check_cancel = (
            self._check_cancellation
            if check_cancellation is None
            else bool(check_cancellation)
        )
        lint_report: Any = None
        if eff_check_cancel:
            from loopty.verify.numeric_lint import lint_numerics as _lint_numerics

            lint_report = _lint_numerics(self, strict=True)

        eff_omp = self._openmp if openmp is None else openmp
        eff_opt = self._opt_level if opt_level is None else opt_level
        eff_native = self._native if native is None else native
        eff_arena = self._arena_bytes if arena_bytes is None else arena_bytes
        eff_cache = self._cache if cache is None else cache
        eff_cc = self._explicit_cc if explicit_cc is None else explicit_cc

        # 1. Gather all ForeignFunc specs across LIRForeignCalls and standalone entries.
        all_foreign_specs: list[ForeignFunc] = []
        for entry in entries:
            if entry.kind == "lir" and entry.lir_kernel is not None:
                for fc in collect_foreign_calls(entry.lir_kernel, entry.callees):
                    all_foreign_specs.append(fc.spec)
            elif entry.kind == "foreign" and entry.foreign_spec is not None:
                all_foreign_specs.append(entry.foreign_spec)

        ffi_includes, ffi_decls, dlopen_vars, ffi_resolver = emit_foreign_preamble(
            all_foreign_specs
        )
        emitted_ext_keys: set[tuple[str, str]] = {
            (s.external_module.name, s.external_module.source_sha256)
            for s in all_foreign_specs
            if s.library_kind == "external_module" and s.external_module is not None
        }

        # Collect deduplicated includes, cflags, and link flags.
        extra_includes: list[str] = []
        seen_inc: set[str] = {
            "#include <limits.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "#include <stdlib.h>",
        }
        for inc in ffi_includes:
            if inc not in seen_inc:
                seen_inc.add(inc)
                extra_includes.append(inc)

        given_flags = (*self._extra_flags, *(str(f) for f in extra_flags))
        refuse_fast_math_flags(
            ((entry.source, entry.export_name) for entry in entries), given_flags
        )
        merged_cflags: list[str] = [
            *given_flags,
            *collect_foreign_cflags(all_foreign_specs),
        ]
        merged_links: list[str] = list(collect_foreign_link_flags(all_foreign_specs))

        unique_ext_mods: list[AOTExternalCModule] = []
        seen_mod_keys: set[tuple[str, str]] = set()
        for entry in entries:
            if entry.kind == "external_c" and entry.ext_module is not None:
                mkey = (entry.ext_module.name, entry.ext_module.source_sha256)
                if mkey not in seen_mod_keys:
                    seen_mod_keys.add(mkey)
                    unique_ext_mods.append(entry.ext_module)
                    for inc in entry.ext_module.includes:
                        fmt = _format_c_include(inc)
                        if fmt not in seen_inc:
                            seen_inc.add(fmt)
                            extra_includes.append(fmt)
                    merged_cflags.extend(entry.ext_module.extra_cflags)
                    for lib in entry.ext_module.link_libs:
                        nlib = _normalize_link_lib(lib)
                        if nlib != "-lm" and nlib not in merged_links:
                            merged_links.append(nlib)

        # 2. Emit every stage body into shared lists.
        shared_helpers: set[str] = set()
        body_sections: list[str] = []
        foreign_meta_by_name: dict[str, tuple[Any, ...]] = {}

        # 2a. Embedded external C modules + compiled entry-checks for each function.
        for mod in unique_ext_mods:
            mkey = (mod.name, mod.source_sha256)
            if mkey not in emitted_ext_keys:
                emitted_ext_keys.add(mkey)
                sha16 = mod.source_sha256[:16]
                sec: list[str] = [
                    f"/* === External C99 Module: {mod.name} "
                    f"[{_EXTERNAL_EVIDENCE_LABEL}] sha256={sha16} === */"
                ]
                if mod.header_decls.strip():
                    sec.append(mod.header_decls.strip())
                sec.append(mod.c_source.strip())
                sec.append("")
                body_sections.append("\n".join(sec))

        for entry in entries:
            if entry.kind == "external_c" and entry.ext_func is not None:
                body_sections.append(
                    _emit_external_entry_check_c(
                        entry.ext_func, entry.ext_check_fn_name
                    )
                )
            elif entry.kind == "lir" and entry.lir_kernel is not None:
                knl_c = _emit_lir_entry_with_shared_ffi(
                    entry.lir_kernel,
                    callees=entry.callees,
                    dlopen_vars=dlopen_vars,
                    ffi_resolver_name=ffi_resolver,
                    openmp=eff_omp,
                    simd=self._simd,
                    unroll_pragmas=self._unroll_pragmas,
                    restrict=self._restrict,
                    shared_helpers=shared_helpers,
                )
                if entry.ftz_enabled:
                    from loopty.ir.lir._ftz_c import wrap_c_ftz_daz

                    knl_c = wrap_c_ftz_daz(knl_c, entry_name=entry.lir_kernel.name)
                body_sections.append(
                    f"/* --- Stage: {entry.export_name} --- */\n{knl_c}"
                )
                if entry.entry_check_artifact is not None:
                    body_sections.append(entry.entry_check_artifact.c_source)
            elif entry.kind == "foreign" and entry.foreign_spec is not None:
                stem = f"__sb_ffi_{entry.export_name}"
                full_fc, ec_fc, bnames, snames, i64n, f64n = _emit_foreign_wrapper_c(
                    entry.foreign_spec,
                    entry_stem=stem,
                )
                check_fn_name = f"{stem}__loopty_entry_check"
                call_fn_name = f"{stem}__loopty_call"
                # Rebind resolver / dlopen calls to the shared TU preamble if needed.
                trimmed = _strip_foreign_wrapper_preamble(full_fc)
                if ffi_resolver is not None:
                    trimmed = re.sub(
                        r"__loopty_ffi_resolve_[0-9a-f]+\(\);",
                        f"{ffi_resolver}();",
                        trimmed,
                    )
                body_sections.append(
                    f"/* --- Foreign Stage: {entry.export_name} --- */\n{trimmed}\n"
                )
                foreign_meta_by_name[entry.export_name] = (
                    check_fn_name,
                    call_fn_name,
                    bnames,
                    snames,
                    i64n,
                    f64n,
                )

        # 3. Assemble ONE single C99 translation unit.
        tu_lines: list[str] = [
            f"/* StageBundle C99 translation unit: {self.name} (1 cc call) */",
            "#include <limits.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "#include <stdlib.h>",
            *extra_includes,
            "",
            _emit_arena_header(eff_arena),
            "",
            _emit_arena_impl(eff_arena),
            "",
            *_emit_helper_defs(shared_helpers),
        ]
        if any(e.kind == "foreign" for e in entries):
            tu_lines.extend(
                [
                    "#ifndef LOOPTY_ENTRY_CHECK_HELPERS_DEFINED",
                    "#define LOOPTY_ENTRY_CHECK_HELPERS_DEFINED",
                    "static inline int64_t loopty_ec_floordiv(int64_t a, int64_t b) {",
                    "    int64_t q = a / b;",
                    "    int64_t r = a % b;",
                    "    if ((r != 0) && ((r < 0) != (b < 0))) q -= 1;",
                    "    return q;",
                    "}",
                    "static inline int64_t loopty_ec_floormod(int64_t a, int64_t b) {",
                    "    int64_t r = a % b;",
                    "    if ((r != 0) && ((r < 0) != (b < 0))) r += b;",
                    "    return r;",
                    "}",
                    "#endif",
                    "",
                ]
            )
        if ffi_decls:
            tu_lines.extend(ffi_decls)
            tu_lines.append("")
        tu_lines.extend(body_sections)
        full_c_source = "\n".join(tu_lines)

        from loopty.diagnostics import build_kernel_diagnostics, resolve_diagnostics

        eff_diag = resolve_diagnostics(
            self._diagnostics if diagnostics is None else diagnostics
        )

        # 4. Compile ONCE into ONE cached .so (1 cc invocation on cold miss, 0 on hit).
        shared = compile_c_source_cached(
            full_c_source,
            entry_name="loopty_arena_reset",
            openmp=eff_omp,
            opt_level=eff_opt,
            native=eff_native,
            extra_flags=tuple(merged_cflags),
            link_flags=tuple(merged_links),
            explicit_cc=eff_cc,
            cache=eff_cache,
            diagnostics=eff_diag,
        )
        cc_invocations = 0 if shared.cache_hit else 1

        prec_floor = (
            float(prec_report.worst_error_bound) if prec_report is not None else None
        )
        lint_count = (
            len(lint_report.findings) if lint_report is not None else None
        )
        compiler_path = shared.compiler_id.split("|", 1)[0]
        evidence_map_pre: dict[str, tuple[str, ...]] = {
            e.export_name: e.evidence for e in entries
        }
        bundle_diagnostics = build_kernel_diagnostics(
            kernel_name=self.name,
            backend="stage_bundle",
            compiler=compiler_path,
            compile_flags=shared.compile_flags,
            compile_time_ms=shared.load_time_ms,
            config=eff_diag,
            source_path=shared.source_path,
            binary_path=shared.so_path,
            compiler_stderr=shared.compiler_stderr,
            evidence=evidence_map_pre,
            precision_floor=prec_floor,
            numeric_lint_count=lint_count,
            cache_hit=shared.cache_hit,
            cache_tier=shared.cache_tier,
        )

        # 5. Bind unified CallPlan-checked handles onto the ONE shared CDLL.
        handles: dict[str, Any] = {}
        inner_reports: dict[str, Any] = {}
        evidence_map: dict[str, tuple[str, ...]] = {}

        for entry in entries:
            evidence_map[entry.export_name] = entry.evidence
            if entry.inner_contract_report is not None:
                inner_reports[entry.export_name] = entry.inner_contract_report

            if entry.kind == "lir" and entry.lir_kernel is not None:
                entry_fn = getattr(shared.lib, entry.lir_kernel.name)
                entry_shared = CachedCSharedLib(
                    entry_name=entry.lir_kernel.name,
                    lib=shared.lib,
                    fn=entry_fn,
                    so_path=shared.so_path,
                    cache_key=shared.cache_key,
                    cache_hit=shared.cache_hit,
                    cache_tier=shared.cache_tier,
                    compile_flags=shared.compile_flags,
                    compiler_id=shared.compiler_id,
                    isa_tag=shared.isa_tag,
                    load_time_ms=shared.load_time_ms,
                    source_path=shared.source_path,
                    compiler_stderr=shared.compiler_stderr,
                    diagnostics_config=eff_diag,
                )
                stage_diag = build_kernel_diagnostics(
                    kernel_name=entry.export_name,
                    backend="stage_bundle",
                    compiler=compiler_path,
                    compile_flags=shared.compile_flags,
                    compile_time_ms=shared.load_time_ms,
                    config=eff_diag,
                    source_path=shared.source_path,
                    binary_path=shared.so_path,
                    compiler_stderr=shared.compiler_stderr,
                    evidence=entry.evidence,
                    precision_floor=prec_floor,
                    numeric_lint_count=lint_count,
                    cache_hit=shared.cache_hit,
                    cache_tier=shared.cache_tier,
                    parent_telemetry=bundle_diagnostics.telemetry,
                )
                handle = CachedLIRCKernel(
                    name=entry.export_name,
                    lir_kernel=entry.lir_kernel,
                    c_source=full_c_source,
                    shared=entry_shared,
                    user_param_names=entry.user_param_names,
                    term_params=entry.term_params,
                    written_names=entry.written_names,
                    contract=entry.contract,
                    static_inputs=entry.static_inputs,
                    size_conditions=entry.size_conditions,
                    const_values=entry.const_values,
                    entry_check_artifact=entry.entry_check_artifact,
                    evidence=entry.evidence,
                    callees=entry.callees,
                    bounds_checker=entry.bounds_checker,
                    call_gate=entry.call_gate,
                    diagnostics=stage_diag,
                )
                if entry.size_hints:
                    handle._size_hints = dict(entry.size_hints)
                if entry.ragged_offsets_map:
                    handle._ragged_offsets_map = dict(entry.ragged_offsets_map)
                handles[entry.export_name] = handle
            elif entry.kind == "foreign" and entry.foreign_spec is not None:
                ck_name, call_name, bnames, snames, i64n, f64n = foreign_meta_by_name[
                    entry.export_name
                ]
                handles[entry.export_name] = CompiledForeignFunc(
                    spec=entry.foreign_spec,
                    shared=shared,
                    c_source=full_c_source,
                    entry_check_c_source=full_c_source,
                    check_fn_name=ck_name,
                    call_fn_name=call_name,
                    buffer_names=bnames,
                    size_names=snames,
                    i64_names=i64n,
                    f64_names=f64n,
                )
            elif (
                entry.kind == "external_c"
                and entry.ext_func is not None
                and entry.ext_module is not None
            ):
                handles[entry.export_name] = StageExternalFuncHandle(
                    fn_spec=entry.ext_func,
                    module_name=entry.ext_module.name,
                    shared=shared,
                    c_fn=getattr(shared.lib, entry.ext_func.name),
                    check_fn=getattr(shared.lib, entry.ext_check_fn_name),
                )

        primary_name = self._primary_override
        if primary_name is None and len(handles) == 1:
            primary_name = next(iter(handles))

        compile_ms = (time.perf_counter() - t0) * 1000.0
        bundle_diagnostics.compile_time_ms = compile_ms
        compiled = CompiledStageBundle(
            name=self.name,
            shared=shared,
            c_source=full_c_source,
            handles=handles,
            primary_name=primary_name,
            arena_bytes=eff_arena,
            compile_time_ms=compile_ms,
            cc_invocations=cc_invocations,
            inner_contract_reports=inner_reports,
            evidence=evidence_map,
            prepared_entries=entries,
            precision_report=prec_report,
            numeric_lint_report=lint_report,
            diagnostics=bundle_diagnostics,
        )
        self._compiled_cache = compiled
        return compiled

    def _ensure_compiled(self) -> CompiledStageBundle:
        if self._compiled_cache is None:
            return self.compile()
        return self._compiled_cache

    def __getitem__(self, key: str) -> Any:
        return self._ensure_compiled()[key]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ensure_compiled()(*args, **kwargs)

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        return self._ensure_compiled().bind(*args, **kwargs)


# ---------------------------------------------------------------------------
# @loopty.stage Multi-Region Authoring Decorator
# ---------------------------------------------------------------------------


class StageKernel:
    """Multi-region ``@stage`` wrapper compiling into a single-``.so`` bundle."""

    def __init__(
        self,
        kernel_obj: Any,
        *,
        name: str | None = None,
        bundle_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.kernel = kernel_obj
        self.__name__ = name or getattr(kernel_obj, "__name__", "stage")
        self._bundle_kwargs = dict(bundle_kwargs or {})

    def specialize(self, *args: Any, **kwargs: Any) -> StageKernel:
        """Specialize generic ``DType`` / ``Const`` parameters on this stage."""
        spec_knl = self.kernel.specialize(*args, **kwargs)
        return StageKernel(
            spec_knl,
            name=getattr(spec_knl, "__name__", self.__name__),
            bundle_kwargs=self._bundle_kwargs,
        )

    def bundle(self, **overrides: Any) -> StageBundle:
        """Wrap this stage into a :class:`StageBundle`."""
        opts = {**self._bundle_kwargs, **overrides}
        bname = opts.pop("name", _sanitize_ident(self.__name__))
        return StageBundle(
            {self.__name__: self.kernel},
            name=bname,
            primary=self.__name__,
            **opts,
        )

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        return self.bundle().arena_plan(sizes=sizes, alignment=alignment)

    def compile(self, **overrides: Any) -> CompiledStageBundle:
        """Compile this multi-region stage in 1 ``cc`` call into 1 ``.so``."""
        return self.bundle().compile(**overrides)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.kernel(*args, **kwargs)

    def __repr__(self) -> str:
        return f"StageKernel(name={self.__name__!r})"


def stage(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    native: bool = True,
    arena_bytes: int | None = None,
    compose_inner_contracts: bool = True,
    extra_flags: Sequence[str] = (),
) -> Any:
    """Decorate a multi-region stage function for single-``.so`` compilation.

    When to use / Gotchas:
        - Use for sequential multi-step workflows (e.g. pack -> polyhedral
          ``@kernel`` -> ``@loopty.foreign`` -> unpack) so the whole stage
          compiles in **1 ``cc`` call** into **1 ``.so``** and runs in **1
          Python call** via ``my_stage.compile()``.
        - Automatically sets ``non_polyhedral=True`` on the outer stage while
          proving inner polyhedral sub-kernel contracts. Still callable
          directly on NumPy as a reference oracle.

    Example::

        @loopty.stage
        def pipeline_step(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
            tmp: Arr[Fin[n], Real]
            prep_knl(x, tmp)
            finish_knl(tmp, out)

        fast = pipeline_step.compile()

    Evidence:
        ``ISL-decided`` + ``readback-checked`` on inner polyhedral stages;
        ``external-ffi-unverified`` if the stage invokes ``@loopty.foreign``.
    """
    bundle_opts: dict[str, Any] = {
        "openmp": openmp,
        "opt_level": opt_level,
        "native": native,
        "arena_bytes": arena_bytes,
        "compose_inner_contracts": compose_inner_contracts,
        "extra_flags": tuple(extra_flags),
    }

    def _wrap(target_fn: Callable[..., Any], *, frame_depth: int = 1) -> StageKernel:
        from loopty.ir.kernel import Kernel

        if isinstance(target_fn, Kernel):
            knl = target_fn
        else:
            import sys

            from loopty.ir.kernel.annotations import _capture_annotation_locals

            captured = _capture_annotation_locals(
                target_fn, sys._getframe(frame_depth)
            )
            knl = Kernel(
                target_fn,
                non_polyhedral=True,
                _annotation_locals=captured,
            )
        return StageKernel(knl, name=name, bundle_kwargs=bundle_opts)

    if fn is not None:
        return _wrap(fn, frame_depth=2)
    return _wrap
