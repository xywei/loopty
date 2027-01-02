"""Lowering validation, reduction planning, loopy materialization, and metadata."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lanky.ledger import fact_id

from loopty import _lazy_module
from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.schedule.helpers import (
    _call_text,
    _key,
    _replaying,
    _steps_text,
)
from loopty.schedule.records import (
    _GPU_TARGETS,
    _reduction_nesting_of,
)
from loopty.schedule.schedule._backend import _FORCE_LOOPY_CTX, _lowering_error_cls
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl

    from loopty.backends.lower import Lowering
    from loopty.schedule.schedule.core import Schedule
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


@declining_methods
class _ScheduleLoweringMixin:
    """Deferred lowering validation, reduction planning, and schedule inspection."""

    def _validate_deferred_lowering(self) -> None:
        """Run fast pure-Term ``LoweringError`` checks while deferring ``loopy``."""
        import re as _re

        from loopty.ir.domain import Union as _DomainUnion

        seen_ids: dict[str, str] = {}
        for stmt in self._term.stmts:
            sid = _re.sub(r"[^0-9A-Za-z_]", "_", stmt.id)
            if sid in seen_ids:
                LoweringError = _lowering_error_cls()

                prev = seen_ids[sid]
                if prev == stmt.id:
                    raise LoweringError(f"two statements have the id {stmt.id!r}")
                raise LoweringError(
                    f"statements {prev!r} and {stmt.id!r} both spell the "
                    f"instruction id {sid!r}; give the statements ids that "
                    "stay apart"
                )
            seen_ids[sid] = stmt.id

        if self._layouts:
            arr_types = dict(self._term.array_types)
            for name, storage in self._layouts.items():
                if storage != "packed":
                    continue
                typ = arr_types.get(name)
                if typ is None or typ.domain is None:
                    continue
                pieces = (
                    typ.domain.pieces
                    if isinstance(typ.domain, _DomainUnion)
                    else (typ.domain,)
                )
                for piece in pieces:
                    if not piece.rows_are_intervals():
                        LoweringError = _lowering_error_cls()

                        raise LoweringError(
                            f"{name} of {self._term.name} is stored packed, a row "
                            f"at a time from its first column, and a row of "
                            f"{piece} is not an interval for every size: a "
                            "constraint with a remainder or a floor division "
                            "skips columns inside a row. Store it boxed."
                        )

        reflected = getattr(self._term, "reflected", ())
        if reflected:
            written_arrs = {stmt.assignee.array for stmt in self._term.stmts}
            if written_arrs:
                from loopty.ir.calls import _arrays_read as _expr_arrays_read

                for _name, expr in reflected:
                    if _expr_arrays_read(expr) & written_arrs:
                        _lower.lower_generic(
                            self._term, self._raw_target, self._layouts
                        )
                        return

    def _plan_reduction_inames(
        self, order: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """Mirror ``_Builder._plan_in`` reduction iname disambiguation without loopy."""
        from loopty.ir.description import fast_init_args as _fast_init_args
        from loopty.ir.term import Access as _TermAccess
        from loopty.ir.term import Reduction as _TermReduction

        taken: set[str] = (
            set(order)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
            | set(dict(self._term.stored_counts))
            | set(dict(self._term.temporaries))
            | set(dict(self._term.tables))
            | {iname for stmt in self._term.stmts for iname in stmt.inames}
            | {symbol for symbol, _ in self._term.reflected}
        )
        for stmt in self._term.stmts:
            for reduction, _enclosing in _reduction_nesting_of(stmt.expr):
                taken |= set(reduction.inames)

        def _expr_key(node: Any) -> Any:
            if node is None or isinstance(node, bool | int | float | str | bytes):
                return (type(node).__name__, node)
            if isinstance(node, _TermAccess):
                return (
                    "Access",
                    node.array,
                    tuple(_expr_key(idx) for idx in node.indices),
                )
            if isinstance(node, _TermReduction):
                return (
                    "Reduction",
                    node.op,
                    node.exactness,
                    tuple(node.inames),
                    node.unnarrowed,
                    str(node.domain),
                    _expr_key(node.body),
                )
            if isinstance(node, VAR_TYPES):
                return ("Var", node.name)
            if isinstance(node, EXPR_NODE_TYPES):
                return (
                    type(node).__qualname__,
                    tuple(_expr_key(arg) for arg in _fast_init_args(node)),
                )
            if isinstance(node, tuple | list):
                return (type(node).__name__, tuple(_expr_key(item) for item in node))
            if isinstance(node, isl.Set):
                return ("isl.Set", str(node))
            if dataclasses.is_dataclass(node) and not isinstance(node, type):
                return (
                    type(node).__qualname__,
                    tuple(
                        _expr_key(getattr(node, f.name))
                        for f in dataclasses.fields(node)
                    ),
                )
            return ("other", type(node).__qualname__, repr(node))

        def _reads_of(node: Any) -> set[str]:
            reads: set[str] = set()
            stack: list[Any] = [node]
            while stack:
                cur = stack.pop()
                if isinstance(cur, _TermAccess):
                    reads.add(cur.array)
                    stack.extend(cur.indices)
                elif isinstance(cur, _TermReduction):
                    stack.append(cur.body)
                elif isinstance(cur, SUBSCRIPT_TYPES):
                    if isinstance(cur.aggregate, VAR_TYPES):
                        reads.add(cur.aggregate.name)
                    stack.append(cur.index)
                elif isinstance(cur, EXPR_NODE_TYPES):
                    stack.extend(_fast_init_args(cur))
                elif isinstance(cur, tuple | list):
                    stack.extend(cur)
            return reads

        # Track active cross-statement reusable reductions.
        active: list[tuple[Any, ...]] = []

        owner: dict[str, str] = {}
        for stmt in self._term.stmts:
            for iname in stmt.inames:
                owner.setdefault(iname, stmt.id)
        out: dict[str, tuple[str, ...]] = {}
        for stmt in self._term.stmts:
            seen: dict[tuple[str, ...], list[tuple[Any, tuple[str, ...]]]] = {}
            nesting = _reduction_nesting_of(stmt.expr)
            guard_key = _expr_key(stmt.guard)
            for position, (reduction, enclosing) in enumerate(nesting):
                names = tuple(reduction.inames)
                dom = reduction.domain
                red_sig = (
                    reduction.op,
                    reduction.exactness,
                    names,
                    reduction.unnarrowed,
                    _expr_key(reduction.body),
                )
                chosen: tuple[str, ...] | None = None
                if not enclosing and reduction.op not in ("argmin", "argmax"):
                    for (
                        a_inames,
                        a_sdom,
                        a_guard_key,
                        a_sig,
                        a_rdom,
                        _a_reads,
                        a_alloc,
                    ) in active:
                        if (
                            a_inames == stmt.inames
                            and a_sdom == stmt.domain
                            and a_guard_key == guard_key
                            and a_sig == red_sig
                            and a_rdom == dom
                        ):
                            chosen = a_alloc
                            break
                if chosen is None:
                    known = seen.setdefault(names, [])
                    if all(owner.get(name, stmt.id) == stmt.id for name in names):
                        for other_dom, allocated in known:
                            if dom == other_dom:
                                chosen = allocated
                                break
                        if chosen is None and not any(name in owner for name in names):
                            chosen = names
                    else:
                        for other_dom, allocated in known:
                            if allocated != names and dom == other_dom:
                                chosen = allocated
                                break
                    if chosen is None:
                        fresh_list: list[str] = []
                        for stem in names:
                            suffix = 0
                            cand = f"{stem}_{suffix}"
                            while cand in taken:
                                suffix += 1
                                cand = f"{stem}_{suffix}"
                            taken.add(cand)
                            fresh_list.append(cand)
                        chosen = tuple(fresh_list)
                    if not any(allocated == chosen for _other, allocated in known):
                        known.append((dom, chosen))
                    for name in chosen:
                        owner.setdefault(name, stmt.id)
                        taken.add(name)
                    if not enclosing and reduction.op not in ("argmin", "argmax"):
                        active.append(
                            (
                                stmt.inames,
                                stmt.domain,
                                guard_key,
                                red_sig,
                                dom,
                                frozenset(_reads_of(reduction)),
                                chosen,
                            )
                        )
                out[f"{stmt.id}:{position}"] = chosen
            written = stmt.assignee.array
            active = [entry for entry in active if written not in entry[5]]
        return out

    def _apply_prior_assumes_to_loopy(
        self,
        kernel: Any,
        prior_assumes: Sequence[tuple[str, tuple[Any, ...], dict[str, Any]]],
    ) -> Any:
        """Apply ``assume`` steps recorded before ``_term_steps`` to a loopy unit."""
        if kernel is None or not prior_assumes:
            return kernel
        import re as _re

        from pymbolic import parse

        from loopty.ir.handles import Condition
        from loopty.schedule.helpers import (
            _assumption_text,
            _parse_existential_assumption,
        )
        from loopty.schedule.records import _transformed
        from loopty.schedule.schedule._backend import _assume_sizes

        sizes = set(self._term.sizes) | set(self._params)
        for _op, args, _kw in prior_assumes:
            if not args:
                continue
            condition = args[0]
            if isinstance(condition, str):
                if not _re.match(r"^\s*exists\b", condition):
                    continue
                text, names, _expr, _assumed = _parse_existential_assumption(
                    condition, sizes
                )
            elif isinstance(condition, Condition):
                expr = parse(condition.text)
                text = _assumption_text(expr, sizes, repr(condition))
                names = sorted(
                    sizes & set(_re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text))
                )
            else:
                continue
            kernel = _transformed(kernel, _assume_sizes, text, names)
        return kernel

    def _ensure_loopy(self) -> None:
        """Lazily materialize the ``loopy`` lowering/kernel when needed."""
        if self._lowering is not None:
            return
        skip = max(
            self.__dict__.get("_term_steps", 0),
            self.__dict__.get("_source_steps", 0),
        )
        prior_assumes = [st for st in self._steps[:skip] if st[0] == "assume"]
        replay_steps = self._steps[skip:]
        replay_at = self._steps_at[skip:]
        if not replay_steps:
            lowering = _lower.lower_generic(
                self._term, self._raw_target, self._layouts
            )
            self._lowering = lowering
            self._kernel = self._apply_prior_assumes_to_loopy(
                lowering.kernel, prior_assumes
            )
            self._code = self._kernel
            self._code_origin = self._code
            self._strides = {}
            if self._gone:
                self._drop_unseen_zeros_from_kernel()
            return
        from loopty.schedule import rewrites as _rewrites

        tok = _FORCE_LOOPY_CTX.set(True)
        try:
            base = _rewrites._ensure_loopy_base(self, skip)
            if prior_assumes:
                base._kernel = base._apply_prior_assumes_to_loopy(
                    base._kernel, prior_assumes
                )
                base._code = base._apply_prior_assumes_to_loopy(
                    base._code, prior_assumes
                )
                base._code_origin = base._code
            if self.__dict__.get("_blocks") is not None:
                base._blocks = self._blocks
                base._walk = self.__dict__.get("_walk")
                base._sums_loops(base._blocks, base._walk)
            for binder, loop in self.__dict__.get("_expanded_aliases", ()):
                if loop in base._order:
                    base._loops.setdefault((binder, None, ()), (loop,))
            if skip:
                for loop_name in base._order:
                    base._loops.setdefault((None, loop_name, ()), (loop_name,))
                for key, val in self._loops.items():
                    if isinstance(val, tuple) and all(
                        name in base._order for name in val
                    ):
                        base._loops.setdefault(key, val)
            rebuilt = _replaying(base, replay_steps, replay_at)
        finally:
            _FORCE_LOOPY_CTX.reset(tok)
        self._lowering = rebuilt._lowering
        self._kernel = rebuilt._kernel
        self._code = rebuilt._code
        self._code_origin = rebuilt._code_origin
        self._strides = dict(rebuilt._strides)
        rebuilt._ensure_buildable()
        self._buildable_pending = None
        self._unbuildable = rebuilt._unbuildable
        self._unbuildable_step = rebuilt._unbuildable_step
        kept = [f for f in self._facts if f.kind != "buildable"]
        rebuilt_bf = [f for f in rebuilt._facts if f.kind == "buildable"]
        self._facts = (*kept, *rebuilt_bf)

    def _drop_unseen_zeros_from_kernel(self) -> None:
        """Remove eliminated unseen-zero insns from a materialized kernel."""
        if not self._gone or self._lowering is None or self._kernel is None:
            return
        from loopty.verify.named import domains_of, with_domains

        ids = self._lowering.insn_ids
        removed = {ids[stmt_id] for stmt_id in self._gone if stmt_id in ids}
        if not removed:
            return
        entry = self._kernel.default_entrypoint
        loops = {
            loop
            for insn in entry.instructions
            if insn.id in removed
            for loop in insn.within_inames
        }
        kept_insns = [
            insn.copy(depends_on=insn.depends_on - removed)
            for insn in entry.instructions
            if insn.id not in removed
        ]
        used = {loop for insn in kept_insns for loop in insn.within_inames}
        unused = loops - used
        loop_priority = (
            frozenset(
                cleaned
                for chain in entry.loop_priority
                if len(
                    cleaned := tuple(name for name in chain if name not in unused)
                )
                > 1
            )
            if unused
            else entry.loop_priority
        )
        if unused:
            new_domains = [
                domain.project_out_except(
                    [
                        name
                        for name in domain.get_var_names(isl.dim_type.set)
                        if name not in unused
                    ],
                    [isl.dim_type.set],
                )
                if unused.intersection(domain.get_var_names(isl.dim_type.set))
                else domain
                for domain in domains_of(entry)
            ]
            entry = with_domains(entry, new_domains)
        entry = entry.copy(
            instructions=kept_insns,
            loop_priority=loop_priority,
        )
        self._kernel = self._kernel.with_kernel(entry)
        self._code = self._kernel
        self._code_origin = self._code

    @property
    def preset(self) -> Any:
        """The :class:`~loopty.schedule.presets.PresetReport` if built via a preset."""
        if self._is_lir_backed():
            return self._lir_schedule.preset
        return self.__dict__.get("_preset_report")

    def apply_preset(self, preset: Any, **overrides: Any) -> Schedule:
        """Apply a named checked transform preset to this schedule."""
        from loopty.schedule.presets import apply_preset

        if self._is_lir_backed():
            return self._wrap_lir_schedule(
                apply_preset(self._lir_schedule, preset, **overrides)
            )
        return apply_preset(self, preset, **overrides)

    @property
    def kernel(self) -> Any:
        """The lowered kernel as transformed so far (LIR or loopy)."""
        if self._is_lir_backed():
            return self._lir_schedule.kernel
        self._ensure_loopy()
        made = self.__dict__.get("_hoisted")
        has_exchange = bool(self._records and self._records[-1].exchange)
        has_pr_barriers = bool(
            self._parallel_reduce_temps
            and self._target in _GPU_TARGETS
            and self.buildable[0]
        )
        if has_exchange or has_pr_barriers:
            # Never fall back to ordinary hoisting for a cast that relies on
            # fences. Only the exact unit checked for this code is valid.
            bound = self.__dict__.get("_checked_exchange")
            if (
                made is None
                or made[0] is not self._code
                or bound is None
                or made[1] is not bound.unit
                or not bound.order_matches()
            ):
                from loopty.schedule.storage import UnsupportedStoragePlan

                raise UnsupportedStoragePlan("stale scratchpad exchange order")
            return made[1]
        if made is None or made[0] is not self._code:
            # A clone shares this with the schedule it was made from until a
            # step gives it code of its own.
            from loopty.schedule.hoist import hoist_invariants

            made = (self._code, hoist_invariants(self._code))
            self._hoisted = made
        return made[1]

    @property
    def cached(self) -> bool:
        """Whether the schedule's start was read back from the build cache."""
        return self.__dict__.get("_cached", False)

    @property
    def strides(self) -> dict[str, str]:
        """The loops :attr:`kernel` steps through, and how."""
        self._ensure_loopy()
        return dict(self._strides)

    @property
    def lowering(self) -> Lowering:
        """The lowering the schedule started from."""
        self._ensure_loopy()
        return self._lowering

    @property
    def history(self) -> tuple[Any, ...]:
        """The transformations applied, as they would be written in Python."""
        if self._is_lir_backed():
            return self._lir_schedule.history
        return self._history

    @property
    def order(self) -> tuple[str, ...]:
        """The loop nest, outermost first, as the kernel names its loops."""
        return tuple(self._order)

    @property
    def nest(self) -> tuple[str, ...]:
        """The loop nest, outermost first, each loop by its handle's path."""
        return tuple(self._shown(name) for name in self._order)

    @property
    def tags(self) -> dict[str, str]:
        """The tags applied so far, by the kernel's names for the loops."""
        return dict(self._tags)

    @property
    def reassociated(self) -> frozenset[str]:
        """Arrays whose accumulation has been marked reassociated."""
        return self._reassoc

    @property
    def buildable(self) -> tuple[bool, str]:
        """Can this target generate code for this schedule, and if not, why not?"""
        if (
            not self._is_lir_backed()
            and not self._is_pipeline_backed()
            and self._lowering is None
        ):
            try:
                self._ensure_loopy()
            except ImportError:
                pass
        self._ensure_buildable()
        reason = self._unbuildable or self._exact_in_float32()
        return (reason is None, reason or "")

    @property
    def unbuildable_step(self) -> str | None:
        """The exact step in :attr:`history` that flipped ``buildable`` to ``False``."""
        if (
            not self._is_lir_backed()
            and not self._is_pipeline_backed()
            and self._lowering is None
        ):
            try:
                self._ensure_loopy()
            except ImportError:
                pass
        self._ensure_buildable()
        return self._unbuildable_step

    def example(self, **arrays: Any) -> Schedule:
        """Record example inputs for ``loopty run``; returns a new schedule."""
        # Example inputs change diagnostics and sampling, not the symbolic
        # kernel or its transformation evidence. Retargeting also uses this.
        return self._derive(
            examples=dict(arrays),
            logged={},
            storage_binding=getattr(self, "_storage_binding", object()),
            workgroup_plan=getattr(self, "_workgroup_plan", None),
        )

    @property
    def examples(self) -> dict[str, Any] | None:
        """The example inputs recorded with :meth:`example`, if any."""
        return None if self._examples is None else dict(self._examples)

    @property
    def key(self) -> str:
        """The schedule, as the ids of its facts name it."""
        cached_texts = self.__dict__.get("_step_texts")
        if cached_texts is not None and len(cached_texts) == len(self._steps):
            return (
                f"{self._term.name}[{self._target}]"
                + "".join(f".{c}" for c in cached_texts)
            )
        return _key(self._term.name, self._target, self._steps)

    def fact_id(self, kind: str, detail: str = "") -> str:
        """The id of a fact of ``kind`` about this schedule."""
        return self._fact_id(kind, self._steps, detail)

    def _call_text_cached(self, step: tuple[str, tuple, dict]) -> str:
        last = self.__dict__.get("_last_step_text")
        if last is not None and last[0] is step:
            return last[1]
        rendered = _call_text(step)
        self._last_step_text = (step, rendered)
        return rendered

    def _fact_id(
        self,
        kind: str,
        steps: Sequence[tuple[str, tuple, dict]],
        detail: str = "",
        *,
        target: bool = True,
    ) -> str:
        n = len(self._steps)
        cached_texts = self.__dict__.get("_step_texts")
        if (
            cached_texts is not None
            and len(cached_texts) == n
            and len(steps) >= n
            and tuple(steps[:n]) == self._steps
        ):
            calls = [
                *cached_texts,
                *(self._call_text_cached(s) for s in steps[n:]),
            ]
            t = self._target if target else None
            text = (
                ".".join(calls)
                if t is None
                else f"[{t}]" + "".join(f".{c}" for c in calls)
            )
        else:
            text = _steps_text(self._target if target else None, steps)
        return fact_id(
            kind, **self._definition, detail=f"{text}:{detail}" if detail else text
        )

    def __repr__(self) -> str:
        if self._is_lir_backed():
            name = (
                getattr(self._source, "__name__", None)
                or self._lir_schedule.kernel.name
            )
            return (
                f"Schedule({name}, target={self._target!r}, "
                f"transforms={len(self._lir_schedule.history)}, "
                f"regions={[r.name for r in self._lir_schedule.regions()]})"
            )
        steps = "".join(f".{step}" for step in self._history)
        # the kernel it was made from, even where a rewrite into a program
        # named the arrays from the program (``_names_from``)
        name = getattr(self._source, "__name__", None) or self._handles.name
        return f"Schedule({name}, target={self._target!r}){steps}"

