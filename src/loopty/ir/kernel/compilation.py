"""Compilation, LIR lowering, batching, and schedule-fact helpers for kernels."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lanky.ledger import Fact

    from loopty.backends.native_c import NativeCKernel
    from loopty.ir.kernel.core import Kernel
    from loopty.schedule import Schedule


class _KernelCompileMixin:
    """Compilation, caching, LIR lowering, and batch-lifting methods for ``Kernel``."""

    def _first_read(self) -> None:
        if self._seen_as is None:
            from loopty.backends.kernel_key import seen_as

            self._seen_as = seen_as(self)

    def compile(
        self,
        target: str = "c",
        *,
        preset: Any = "cpu_fast",
        cache: bool = True,
        **overrides: Any,
    ) -> Any:
        """Schedule and compile this kernel (defaulting to zero-``loopy`` cached C99).

        Applies ``preset`` (default ``"cpu_fast"`` for ``target="c"``; pass
        ``preset=None`` for an identity schedule, or ``"aot_native"`` /
        ``"aot_wasm"`` / ``"cpu_tensor_sweep"`` / ``"cpu_recurrence"`` /
        ``"gpu_opencl"`` / ``"gpu_cuda"``) and compiles via
        :meth:`loopty.Schedule.compile`.
        """
        from loopty.schedule.schedule import Schedule

        init_target = (
            "c" if target in ("aot_native", "aot_wasm") else target
        )
        eff_preset = preset
        if target in ("aot_native", "aot_wasm") and preset == "cpu_fast":
            eff_preset = target
        elif target == "opencl" and preset == "cpu_fast":
            eff_preset = "gpu_opencl"
        elif target == "cuda" and preset == "cpu_fast":
            eff_preset = "gpu_cuda"
        sched = Schedule(
            self,
            target=init_target,
            strict_soundness=overrides.get("strict_soundness"),
        )
        return sched.compile(
            target=target,
            preset=eff_preset,
            cache=cache,
            **overrides,
        )

    def compile_c(
        self,
        schedule: Callable[[Schedule], Schedule] | None = None,
        *,
        kept_only: bool = False,
        **options: Any,
    ) -> NativeCKernel:
        """Compile the kernel for the host's processor, starting fast the next time.

        ``schedule`` is a function that takes the kernel's schedule and returns
        the one to build; without it the loops run as written::

            fast = smooth.compile_c()
            fast = smooth.compile_c(lambda s: s.tile(smooth.i, smooth.j, 64, 64))

        The first process checks and compiles. A later process that gives the
        same kernel and the same schedule loads the result, and neither traces
        nor checks again. The key covers the kernel's source, the functions and
        constants it uses, the schedule's function, the options, and the
        versions of loopty and its dependencies; when any of them changes, or
        when one cannot be read, the kernel is checked again. ``fast.startup``
        says which of the two happened, and why.

        When ``kept_only=True``, only the kept kernel is loaded; if none is
        available, :class:`~loopty.NotKept` is raised immediately with the
        reason ``startup`` would have given, without tracing, checking, or
        compiling anything.

        ``options`` are those of :meth:`loopty.Schedule.compile_c`.
        """
        from loopty.backends.native_c import compile_kernel

        return compile_kernel(self, schedule, options, kept_only=kept_only)

    def kept_c(
        self,
        schedule: Callable[[Schedule], Schedule] | None = None,
        **options: Any,
    ) -> NativeCKernel | None:
        """Return the kept compiled kernel if available, or ``None``.

        Computes the exact same cache key as :meth:`compile_c` and loads the
        kept shared library and checked metadata without tracing, checking, or
        compiling. Returns ``None`` whenever
        ``compile_c(schedule=schedule, kept_only=True, **options)`` would raise
        :class:`~loopty.NotKept`.
        """
        from loopty.backends.native_c import NotKept

        try:
            return self.compile_c(schedule=schedule, kept_only=True, **options)
        except NotKept:
            return None

    # {{{ anchors, callees, and unified internal LIR lowering

    @property
    def anchors(self) -> Any:
        """Explicit ``with region(...)`` and ``# @label:`` anchors in this kernel."""
        if self._anchors_cache is None:
            from loopty.ir.anchors import extract_source_anchors

            self._anchors_cache = extract_source_anchors(self)
        return self._anchors_cache

    @property
    def non_polyhedral(self) -> bool:
        """Whether this kernel opted in via ``@kernel(non_polyhedral=True)``."""
        return self._non_polyhedral

    def _enforce_polyhedral(self) -> None:
        """Reject genuinely non-polyhedral constructs when ``non_polyhedral=False``."""
        if self._non_polyhedral:
            return
        from loopty.ir.lir_frontend import check_non_polyhedral_constructs

        check_non_polyhedral_constructs(self)

    @property
    def requires_lir_frontend(self) -> bool:
        """Whether this kernel uses non-affine LIR constructs (while/ragged/carry)."""
        from loopty.ir.lir_frontend import kernel_requires_lir_frontend

        return kernel_requires_lir_frontend(self)

    def to_lir(self) -> Any:
        """Lower this ``@kernel`` directly to internal ``LIRLoweredKernel``."""
        self._enforce_polyhedral()
        if self._lir_lowered_cache is None:
            from loopty.ir.lir_frontend import lower_kernel_ast_to_lir

            self._lir_lowered_cache = lower_kernel_ast_to_lir(self)
        return self._lir_lowered_cache

    def batch(
        self,
        axis_name: str,
        size_sym: Any,
        *,
        layout: str = "trailing",
        shared_arrays: Iterable[Any] | None = None,
    ) -> Any:
        """This kernel for ``size_sym`` right-hand sides at once.

        The arrays in ``shared_arrays`` keep their shape, and every other one gets
        the axis ``axis_name``, last or, with ``layout="leading"``, first. Without
        ``shared_arrays`` the index arrays, the row lengths and the operators are
        shared, and ``shared_arrays`` of the result says which those are.
        """
        from loopty.schedule.batch_lift import batch_kernel

        return batch_kernel(
            self,
            axis_name,
            size_sym,
            layout=layout,
            shared_arrays=shared_arrays,
        )


def schedule_facts(obj: Kernel, taken: set[str] = frozenset()) -> tuple:
    """The casts of every schedule of ``obj`` its file holds at module level, each once.
    """
    namespace = getattr(obj.fn, "__globals__", None) or {}
    return _cast_facts(
        ((source, schedule) for source, schedule in _public_schedules(namespace)
         if source is obj),
        {(id(obj), fact_id) for fact_id in taken},
    )


def cited_claim_facts(obj: Kernel, taken: set[str] = frozenset()) -> tuple:
    """The rows of each claim of another module a schedule of ``obj`` rewrites by."""
    from pathlib import Path

    here = getattr(getattr(obj.fn, "__code__", None), "co_filename", None)
    here = Path(here).resolve() if here else None
    namespace = getattr(obj.fn, "__globals__", None) or {}
    seen = set(taken)
    out: list[Fact] = []
    for source, schedule in _public_schedules(namespace):
        if source is not obj:
            continue
        theorems = []
        for rewritten in schedule.rewrites:
            identities = [step.identity for step in rewritten.steps]
            identities += list(getattr(rewritten, "cited", ()))
            theorems += [identity.theorem for identity in identities]
        # the library fact(s) a derivation step's row applies
        # (loopty.schedule.streaming)
        from loopty.schedule.streaming import cited_facts_for

        for rows in schedule.__dict__.get("_rewrites", ()):
            step = getattr(rows, "step", None)
            theorems.extend(cited_facts_for(step))
        for theorem in theorems:
            path = getattr(theorem, "path", None)
            if path is None or here is None or Path(path).resolve() == here:
                continue
            if theorem.fact_id in seen or not hasattr(theorem, "faithful_fact"):
                continue
            module = getattr(theorem, "module", None) or ""
            reading = theorem.faithful_fact()
            for fact in (reading, theorem.fact(reading)):
                if fact.id in seen:
                    continue
                seen.add(fact.id)
                marked = fact.with_status(fact.status, module=module)
                where = module or marked.where
                out.append(dataclasses.replace(marked, where=where))
    return tuple(out)


def _public_schedules(namespace: dict) -> Iterator[tuple[Any, Any]]:
    """The source of each publicly bound schedule, including rebuilt schedules."""
    from loopty.schedule import Schedule

    for name, schedule in list(namespace.items()):
        if name.startswith("_") or not isinstance(schedule, Schedule):
            continue
        source = schedule.source
        while isinstance(source, Schedule):
            source = source.source
        yield source, schedule


def _cast_facts(
    schedules: Iterable[tuple[Any, Any]], taken: Iterable[tuple[int, str]] = (),
) -> tuple:
    """Preserve genuine id collisions between distinct kernel instances."""
    seen = set(taken)
    out: list[Fact] = []
    for source, schedule in schedules:
        for fact in schedule.facts():
            key = id(source), fact.id
            if key not in seen:
                seen.add(key)
                out.append(fact)
    return tuple(out)
