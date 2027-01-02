"""Checked multi-branch dispatch schedules and fluent specialization helpers."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any as TypingAny

from loopty.schedule.guards.codegen import NativeCDispatch, _emit_dispatch_code
from loopty.schedule.guards.isl_verify import (
    _apply_specialized_transform,
    _build_coverage_certificate,
    _refuse_other_fallback,
    _verify_branch_equivalence,
)
from loopty.schedule.guards.types import DispatchBranch, Guard


class DispatchSchedule:
    """Timsort-style checked multi-branch schedule with guaranteed general fallback."""

    def __init__(
        self,
        branches: Sequence[DispatchBranch],
        fallback: TypingAny,
        *,
        name: str | None = None,
        base_schedule: TypingAny = None,
        verify_equivalence: bool = True,
        require_disjoint: bool = False,
    ) -> None:
        branch_list = tuple(branches)
        seen_labels: dict[str, int] = {}
        normalized: list[DispatchBranch] = []
        for idx, br in enumerate(branch_list):
            if not isinstance(br, DispatchBranch):
                raise TypeError(
                    f"branches[{idx}] must be a DispatchBranch, got {type(br).__name__}"
                )
            lbl = br.label or f"branch_{idx}"
            if lbl == "fallback":
                lbl = f"branch_{idx}"
            count = seen_labels.get(lbl, 0)
            seen_labels[lbl] = count + 1
            if count > 0:
                lbl = f"{lbl}_{count}"
            if lbl != br.label:
                br = DispatchBranch(
                    guard=br.guard,
                    schedule=br.schedule,
                    label=lbl,
                    certificate=br.certificate,
                )
            normalized.append(br)

        self._branches: tuple[DispatchBranch, ...] = tuple(normalized)
        self._fallback = fallback
        self._base_schedule = base_schedule if base_schedule is not None else fallback
        self._name = name or f"{getattr(fallback.term, 'name', 'kernel')}_dispatch"
        self._require_disjoint = bool(require_disjoint)
        self._verify_equivalence = bool(verify_equivalence)

        cov_fact, b_facts, disj_fact = _build_coverage_certificate(
            self._branches,
            self._fallback,
            self._name,
            require_disjoint=self._require_disjoint,
        )
        self._coverage_fact = cov_fact
        self._branch_facts = b_facts
        self._disjoint_fact = disj_fact

        eq_facts: list[TypingAny] = []
        if self._verify_equivalence:
            _refuse_other_fallback(
                self._base_schedule,
                self._fallback,
                [br.guard for br in self._branches],
                self._name,
            )
            for idx, br in enumerate(self._branches):
                eq_facts.append(
                    _verify_branch_equivalence(
                        self._base_schedule, br, self._name, idx
                    )
                )
        self._equivalence_facts: tuple[TypingAny, ...] = tuple(eq_facts)

    @property
    def branches(self) -> tuple[DispatchBranch, ...]:
        """Priority-ordered specialized branches."""
        return self._branches

    @property
    def fallback(self) -> TypingAny:
        """Unconditional general fallback schedule."""
        return self._fallback

    @property
    def name(self) -> str:
        """Human-readable name of this dispatch schedule."""
        return self._name

    @property
    def term(self) -> TypingAny:
        """Underlying Loopty term of the fallback schedule."""
        return self._fallback.term

    @property
    def target(self) -> str:
        """Target backend of the fallback schedule."""
        return str(self._fallback.target)

    @property
    def coverage_fact(self) -> TypingAny:
        """ISL/structural totality certificate proving 100% domain coverage."""
        return self._coverage_fact

    @property
    def branch_facts(self) -> tuple[TypingAny, ...]:
        """Per-branch specialization proof certificates."""
        return self._branch_facts

    @property
    def equivalence_facts(self) -> tuple[TypingAny, ...]:
        """Per-branch ISL subdomain equivalence proof certificates."""
        return self._equivalence_facts

    @property
    def disjoint_fact(self) -> TypingAny | None:
        """ISL pairwise disjointness certificate when ``require_disjoint=True``."""
        return self._disjoint_fact

    @property
    def buildable(self) -> tuple[bool, str]:
        """Whether every specialized branch and the fallback schedule are buildable."""
        for br in self._branches:
            ok, msg = br.schedule.buildable
            if not ok:
                return False, f"branch {br.label!r}: {msg}"
        ok, msg = self._fallback.buildable
        if not ok:
            return False, f"fallback: {msg}"
        return True, ""

    def facts(self) -> tuple[TypingAny, ...]:
        """All formal facts: coverage, disjointness, equivalence, and schedule facts."""
        out: list[TypingAny] = [self._coverage_fact]
        if self._disjoint_fact is not None:
            out.append(self._disjoint_fact)
        out.extend(self._branch_facts)
        out.extend(self._equivalence_facts)
        seen_ids: set[str] = {f.id for f in out if hasattr(f, "id")}
        for sched in (*(b.schedule for b in self._branches), self._fallback):
            for fact in sched.facts():
                fid = getattr(fact, "id", None)
                if fid is not None and fid in seen_ids:
                    continue
                if fid is not None:
                    seen_ids.add(fid)
                out.append(fact)
        return tuple(out)

    def specialize_when(
        self,
        guard: Guard,
        transform: Callable[[TypingAny], TypingAny],
        fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
        *,
        label: str | None = None,
        verify_equivalence: bool | None = None,
        require_disjoint: bool | None = None,
    ) -> DispatchSchedule:
        """Chain another checked fast-path specialization branch (Timsort-style)."""
        specialized, cert = _apply_specialized_transform(
            self._base_schedule, guard, transform
        )
        new_branch = DispatchBranch(
            guard=guard,
            schedule=specialized,
            label=label or str(guard),
            certificate=cert,
        )
        new_fallback = (
            fallback_transform(self._fallback)
            if fallback_transform is not None
            else self._fallback
        )
        return DispatchSchedule(
            branches=(*self._branches, new_branch),
            fallback=new_fallback,
            name=self._name,
            base_schedule=self._base_schedule,
            verify_equivalence=(
                self._verify_equivalence
                if verify_equivalence is None
                else verify_equivalence
            ),
            require_disjoint=(
                self._require_disjoint
                if require_disjoint is None
                else require_disjoint
            ),
        )

    def fast_path(
        self,
        guard: Guard,
        transform: Callable[[TypingAny], TypingAny],
        fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
        *,
        label: str | None = None,
        verify_equivalence: bool | None = None,
        require_disjoint: bool | None = None,
    ) -> DispatchSchedule:
        """Ergonomic alias for :meth:`specialize_when`."""
        return self.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )

    def emit_code(self, target: str | None = None) -> str:
        """Emit branch-hoisted C, Wasm, or OpenCL dispatch source code."""
        return _emit_dispatch_code(self, target=target)

    def compile_c(
        self,
        *,
        native: bool | None = None,
        fast_math: bool | None = None,
    ) -> NativeCDispatch:
        """Compile a zero-Python-overhead branch-hoisted native C dispatcher.

        Parameters
        ----------
        native:
            When ``True``, pass ``-march=native`` (plus ``-fno-math-errno`` and
            ``-fno-trapping-math``). When ``False``, compile for a portable ISA.
            When ``None`` (default), inherit ``-march=native`` automatically if
            any branch or fallback schedule applied :meth:`Schedule.with_host_isa`.
        fast_math:
            Optional exactness override: ``True`` requests ``exactness="approx"``
            (refused on ``"exact"`` kernels), ``False`` disables ``-ffast-math``
            while preserving legal FMA contraction, and ``None`` uses the
            schedule's inferred :class:`~loopty.backends.fast_math.MathPolicy`.
        """
        sched = self if self.target == "c" else self.retarget("c")
        return NativeCDispatch(sched, native=native, fast_math=fast_math)

    def retarget(self, target: str) -> DispatchSchedule:
        """Return a new :class:`DispatchSchedule` targeting ``target``."""
        new_branches = tuple(
            DispatchBranch(
                guard=b.guard,
                schedule=(
                    b.schedule
                    if b.schedule.target == target
                    else b.schedule.retarget(target)
                ),
                label=b.label,
                certificate=b.certificate,
            )
            for b in self._branches
        )
        new_fallback = (
            self._fallback
            if self._fallback.target == target
            else self._fallback.retarget(target)
        )
        new_base = (
            self._base_schedule
            if self._base_schedule.target == target
            else self._base_schedule.retarget(target)
        )
        return DispatchSchedule(
            branches=new_branches,
            fallback=new_fallback,
            name=self._name,
            base_schedule=new_base,
            verify_equivalence=self._verify_equivalence,
            require_disjoint=self._require_disjoint,
        )

    def compiled(
        self,
        queue: TypingAny = None,
        *,
        target: str | None = None,
    ) -> CompiledDispatch:
        """Compile specialized branches and fallback into a runtime dispatcher."""
        # Support disp.compiled("c"), disp.compiled(target="c"), and disp.compiled(q).
        if isinstance(queue, str) and target is None:
            target = queue
            queue = None
        sched = self.retarget(target) if target is not None else self
        return CompiledDispatch(sched, queue=queue)

    def __repr__(self) -> str:
        blist = ", ".join(f"{b.label!r}" for b in self._branches)
        return f"DispatchSchedule({self._name!r}, branches=[{blist}], fallback=general)"


class CompiledDispatch:
    """Compiled runtime dispatcher for a :class:`DispatchSchedule`."""

    def __init__(
        self,
        dispatch: DispatchSchedule,
        *,
        queue: TypingAny = None,
    ) -> None:
        self._dispatch = dispatch
        self._queue = queue
        self._term = dispatch.term
        self._param_types = dict(self._term.params)
        self._param_names = tuple(name for name, _ in self._term.params)
        self._compiled_branches: tuple[tuple[DispatchBranch, TypingAny], ...] = tuple(
            (br, br.schedule.compiled(queue)) for br in dispatch.branches
        )
        self._compiled_fallback = dispatch.fallback.compiled(queue)
        self._lock = threading.Lock()
        self._stats: dict[str, int] = {br.label: 0 for br in dispatch.branches}
        self._stats["fallback"] = 0
        self._last_branch: str | None = None

    @property
    def dispatch_schedule(self) -> DispatchSchedule:
        """The :class:`DispatchSchedule` this dispatcher was compiled from."""
        return self._dispatch

    @property
    def last_branch(self) -> str | None:
        """Label of the branch executed on the most recent call (or ``'fallback'``)."""
        return self._last_branch

    def dispatch_stats(self) -> dict[str, int]:
        """Return a snapshot mapping branch labels and ``'fallback'`` to hit counts."""
        with self._lock:
            return dict(self._stats)

    def reset_stats(self) -> None:
        """Reset all per-branch hit counters to zero."""
        with self._lock:
            for k in self._stats:
                self._stats[k] = 0
            self._last_branch = None

    def _build_bindings(
        self, arguments: Mapping[str, TypingAny]
    ) -> dict[str, TypingAny]:
        from loopty.ir.contract import resolve_sizes

        bindings: dict[str, TypingAny] = dict(arguments)
        sizes = resolve_sizes(self._param_types, arguments)
        for k, v in sizes.items():
            bindings.setdefault(k, int(v))
        return bindings

    def select_branch(
        self, arguments: Mapping[str, TypingAny]
    ) -> tuple[str, TypingAny]:
        """Return ``(label, compiled_fn)`` matching ``arguments`` without running."""
        bindings = self._build_bindings(arguments)
        for br, compiled_fn in self._compiled_branches:
            if br.guard.eval_runtime(bindings):
                return br.label, compiled_fn
        return "fallback", self._compiled_fallback

    def __call__(
        self,
        *args: TypingAny,
        queue: TypingAny = None,
        wait_for: TypingAny = None,
        **arguments: TypingAny,
    ) -> dict[str, TypingAny]:
        if args:
            if len(args) > len(self._param_names):
                raise TypeError(
                    f"{self._dispatch.name} takes at most {len(self._param_names)} "
                    f"positional arguments, got {len(args)}"
                )
            merged = dict(zip(self._param_names, args, strict=False))
            for k, v in arguments.items():
                if k in merged:
                    raise TypeError(
                        f"{self._dispatch.name} got multiple values for argument {k!r}"
                    )
                merged[k] = v
            arguments = merged

        label, compiled_fn = self.select_branch(arguments)
        with self._lock:
            self._stats[label] = self._stats.get(label, 0) + 1
            self._last_branch = label

        call_queue = queue if queue is not None else self._queue
        if call_queue is not None or wait_for is not None:
            return compiled_fn(call_queue, wait_for=wait_for, **arguments)
        return compiled_fn(**arguments)

    def __repr__(self) -> str:
        stats = self.dispatch_stats()
        return f"CompiledDispatch({self._dispatch.name!r}, stats={stats!r})"


def specialize_when(
    schedule: TypingAny,
    guard: Guard,
    transform: Callable[[TypingAny], TypingAny],
    fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
    *,
    label: str | None = None,
    name: str | None = None,
    verify_equivalence: bool = True,
    require_disjoint: bool = False,
) -> DispatchSchedule:
    """Create a Timsort-style verified :class:`DispatchSchedule` from ``schedule``."""
    if isinstance(schedule, DispatchSchedule):
        return schedule.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )
    if not isinstance(guard, Guard):
        raise TypeError(
            f"specialize_when() expects a Guard instance, got {type(guard).__name__}"
        )
    if not callable(transform):
        raise TypeError(
            "specialize_when() transform must be callable, "
            f"got {type(transform).__name__}"
        )
    specialized, cert = _apply_specialized_transform(schedule, guard, transform)
    fallback = (
        fallback_transform(schedule) if fallback_transform is not None else schedule
    )
    branch = DispatchBranch(
        guard=guard,
        schedule=specialized,
        label=label or str(guard),
        certificate=cert,
    )
    return DispatchSchedule(
        branches=(branch,),
        fallback=fallback,
        name=name,
        base_schedule=schedule,
        verify_equivalence=verify_equivalence,
        require_disjoint=require_disjoint,
    )


def fast_path(
    schedule: TypingAny,
    guard: Guard,
    transform: Callable[[TypingAny], TypingAny],
    fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
    *,
    label: str | None = None,
    name: str | None = None,
    verify_equivalence: bool = True,
    require_disjoint: bool = False,
) -> DispatchSchedule:
    """Ergonomic first-class alias for :func:`specialize_when`."""
    return specialize_when(
        schedule,
        guard,
        transform,
        fallback_transform=fallback_transform,
        label=label,
        name=name,
        verify_equivalence=verify_equivalence,
        require_disjoint=require_disjoint,
    )
