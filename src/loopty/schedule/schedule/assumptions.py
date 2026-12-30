"""Waivers, size assumptions, memory placement, realization, and atomic updates."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from pymbolic.mapper.substitutor import substitute

from loopty import _lazy_module
from loopty.ir.handles import Condition
from loopty.schedule.buildable import (
    _atomic_kernel,
    _materialize_scoped_temps,
    _privatized_reason,
    _scoped_opencl_reason,
)
from loopty.schedule.helpers import (
    _EXACTNESS_ORDER,
    _HOST_SIMD_TAGS,
    IllegalCast,
    _assumption_text,
    _called_at,
    _element_exactness,
    _no_update_text,
    _parse_existential_assumption,
    _variables,
)
from loopty.schedule.records import (
    _C_TARGETS,
    _GPU_TARGETS,
    _reductions_of_expr,
    _term_of,
    _transformed,
)
from loopty.schedule.schedule._backend import _assume_sizes, _lower_native_exp2
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl

    from loopty.schedule.schedule.core import Schedule
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")


@declining_methods
class _ScheduleAssumptionsMixin:
    """Waiver, assumption, memory-scope, realization, and atomic methods."""

    @property
    def waivers(self) -> Mapping[str, str]:
        """Undecided facts explicitly waived on this schedule, by fact id."""
        from types import MappingProxyType

        return MappingProxyType(dict(getattr(self, "_waivers", ())))

    def waive(self, name: str, *, reason: str) -> Schedule:
        """Accept the undecided fact ``name`` for builds of this schedule.

        Returns a new schedule with the waiver attached so that builds and
        reports (``compiled().basis``, ``compile_c().basis``, ``basis_of(sched)``)
        record the accepted fact and its ``reason`` explicitly. Enforces the
        absorbing-``REFUTED`` ``lanky.proof_ir.lattice`` invariant: refuted
        facts have a proved counterexample and raise ``SoundnessError``
        (a ``ValueError`` subclass).
        """
        from lanky.proof_ir.lattice import can_waive

        from loopty.verify.decided import fact_proof_status, refuse_refuted_waiver
        from loopty.verify.decided import waive as _validate_waive

        _validate_waive(name, reason=reason)
        refuse_refuted_waiver(self, name)
        # Belt-and-suspenders check via lanky.proof_ir.lattice.can_waive on
        # any locally recorded schedule facts before attaching the waiver.
        for f in getattr(self, "_facts", ()) or ():
            if getattr(f, "id", None) == name and not can_waive(fact_proof_status(f)):
                refuse_refuted_waiver(self, name)
        other = self._clone()
        other._waivers = {**getattr(self, "_waivers", {}), name: reason}
        return other

    def strict_soundness(self, enabled: bool = True) -> Schedule:
        """Return a schedule that refuses (or allows) unwaived undecided builds."""
        other = self._clone()
        other._strict_soundness = bool(enabled)
        return other

    def assume(self, condition: Any) -> Schedule:
        """Take ``condition`` of the sizes as given: loopy's ``assume``, checked."""
        if getattr(self, "_lir_schedule", None) is not None:
            origin = getattr(self, "_origin_schedule", None)
            if origin is None:
                raise TypeError(
                    "assume() requires a polyhedral Schedule origin; "
                    "apply assume(...) before lowering to an LIR-only schedule"
                )
            new_origin = origin.assume(condition)
            return type(self)._from_lir_schedule(
                self._lir_schedule,
                source=self._source,
                target=self._target,
                strict_soundness=self._strict_soundness,
                origin_schedule=new_origin,
                waivers=self._waivers,
            )
        from lanky.ledger import Fact, Status
        from pymbolic import parse

        assume_sizes = _assume_sizes

        sizes = set(self._term.sizes) | set(self._params)
        if isinstance(condition, str):
            if re.match(r"^\s*exists\b", condition):
                shown = condition.strip()
                text, names, expr, assumed = _parse_existential_assumption(
                    condition, sizes
                )
                written = text
            else:
                raise TypeError(self._condition_wanted(condition))
        elif isinstance(condition, Condition):
            root = condition.root

            def _origin_chain(obj: Any) -> set[int]:
                ids: set[int] = set()
                cur = obj
                while cur is not None and id(cur) not in ids:
                    ids.add(id(cur))
                    cur = getattr(cur, "_origin", None)
                return ids

            family_ids = (
                _origin_chain(self._source)
                | _origin_chain(getattr(self, "_parent_source", None))
                | _origin_chain(getattr(self, "_first_source", None))
            )
            root_ids = _origin_chain(root)
            same_family = bool(family_ids & root_ids) or (
                _term_of(root) is self._term
            )
            if not same_family:
                raise ValueError(
                    f"assume({condition!r}) is a condition of the sizes of "
                    f"{getattr(root, '__name__', None) or _term_of(root).name}, and "
                    f"this schedule is of {self._handles.name}"
                )
            shown = repr(condition)
            written = condition.text
            expr = parse(written)
            text = _assumption_text(expr, sizes, shown)
            names = sorted(sizes & set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text)))
            assumed = isl.Set(f"[{', '.join(names)}] -> {{ : {text} }}")
        else:
            raise TypeError(
                f"assume() takes a condition of the sizes, written with their "
                f"handles, such as {self._a_condition()}, not "
                f"{type(condition).__name__} {condition!r}"
            )
        other = self._clone()

        def narrowed(obj: Any) -> Any:
            if obj is None:
                return None
            context = assumed.align_params(obj.get_space())
            return obj.align_params(context.get_space()).intersect_params(context)

        other._instances = narrowed(self._instances)
        other._origin = narrowed(self._origin)
        other._reindex = narrowed(self._reindex)
        other._before = narrowed(self._before)
        other._deps_total = narrowed(self._deps_total)
        other._deps = tuple(
            dataclasses.replace(dep, relation=narrowed(dep.relation))
            for dep in self._deps
        )
        other._updates = tuple(
            dataclasses.replace(dep, relation=narrowed(dep.relation))
            for dep in self._updates
        )
        other._kernel = _transformed(self._kernel, assume_sizes, text, names)
        other._code = _transformed(self._code, assume_sizes, text, names)
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            other._kernel = _materialize_scoped_temps(
                other._kernel, self._term, other._scoped_memory
            )
            other._code = _materialize_scoped_temps(
                other._code, self._term, other._scoped_memory
            )
        recipe = ("assume", (condition,), {})
        fact = Fact(
            id=self._fact_id("assumption", (*self._steps, recipe), target=False),
            kind="assumption",
            statement=f"{shown}, which {self._handles.name} is scheduled assuming",
            term=None,
            status=Status.ASSUMED,
            provenance={
                "condition": written,
                "reason": (
                    "the caller's word, checked against the sizes of every call "
                    "the schedule runs"
                ),
                # how a cast that rests on it names it in the ledger's status
                "label": f"assume({shown})",
            },
            where=_called_at() or self._kernel_where(),
            owner=self._term.name,
        )
        other._assumptions = (*self._assumptions, expr)
        other._assumption_ids = (*self._assumption_ids, fact.id)
        self._ensure_buildable()
        other._unbuildable = self._unbuildable
        other._unbuildable_step = self._unbuildable_step
        other._buildable_pending = None
        other._facts = (*self._facts, fact)
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, _called_at())
        other._history = (*self._history, f"assume({shown})")
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            other._refresh_scoped_buildability(f"assume({shown})", recipe)
        if (
            self._target == "opencl"
            and other._unbuildable
            and "reads the vec loop" in other._unbuildable
        ):
            if _privatized_reason(other._draft()) is None:
                other._unbuildable = None
                other._unbuildable_step = None
                other._facts = tuple(
                    f for f in other._facts if f.kind != "buildable"
                )
        if (
            self._target in _C_TARGETS
            and other._unbuildable
            and "lanes in each active split block" in other._unbuildable
        ):
            rechecked = other._compute_unbuildable(
                other, other._draft(), f"assume({shown})"
            )
            if rechecked is None:
                other._unbuildable = None
                other._unbuildable_step = None
                other._facts = tuple(
                    f for f in other._facts if f.kind != "buildable"
                )
            else:
                other._unbuildable = rechecked
        other._bind_exchange(unchanged_order_from=self)
        return other

    def set_memory(self, array: Any, memory: str) -> Schedule:
        """Override the memory space of a ``scratch(...)`` array."""
        if memory not in ("auto", "private", "local"):
            raise ValueError(
                f"set_memory() memory must be 'auto', 'private' or 'local', "
                f"got {memory!r}"
            )
        text = f"set_memory({array!r}, {memory!r})"
        name = self._array(array, text)
        scoped = self._term.scoped_temp(name)
        if scoped is None:
            raise ValueError(
                f"{text}: {self._shown_array(name)} is not a scratch(...) array"
            )
        recipe = ("set_memory", (array, memory), {})
        self._ensure_buildable()
        other = self._clone()
        other._scoped_memory = {**self._scoped_memory, name: memory}
        if self._target in _GPU_TARGETS:
            if memory == "local":
                other._check_local_scoped_tags(
                    other._tags, other._iname_origin, text, recipe=None
                )
            other._kernel = _materialize_scoped_temps(
                other._kernel, self._term, other._scoped_memory
            )
            other._code = _materialize_scoped_temps(
                other._code, self._term, other._scoped_memory
            )
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, _called_at())
        other._history = (*self._history, text)
        if self._target in _GPU_TARGETS:
            other._refresh_scoped_buildability(text, recipe)
        other._bind_exchange(unchanged_order_from=self)
        return other

    def _check_local_scoped_tags(
        self,
        tags: Mapping[str, str],
        iname_origin: Mapping[str, str],
        text: str,
        *,
        recipe: tuple[str, tuple, dict] | None,
    ) -> None:
        """Refuse mapping a ``local`` scratch's scope loop onto work-items ``l.*``."""
        for st in self._term.scoped_temporaries:
            mem = self._scoped_memory.get(st.name, st.memory)
            if mem != "local" or not st.scope:
                continue
            for iname, tag in tags.items():
                if not tag.startswith("l."):
                    continue
                origin = iname_origin.get(iname, iname)
                if origin in st.scope:
                    shown = self._shown_array(st.name)
                    message = (
                        f"{text} illegal: local scratch array {shown} is scoped to "
                        f"{st.scope}, so {self._shown(iname)} cannot be tagged {tag!r} "
                        "(work-items in one work-group share local memory); map the "
                        "scope loop to groups with on_groups(...) or use "
                        "memory='private'"
                    )
                    if recipe is None:
                        raise ValueError(message)
                    raise IllegalCast(
                        message,
                        witness=None,
                        fact=self._fact(
                            "local-scope",
                            f"local scratch {shown} is not shared across work-items "
                            "of its enclosing scope",
                            status="refuted",
                            witness=None,
                            detail=message,
                            step=recipe,
                            reason=message,
                            about=st.name,
                        ),
                    )

    def _refresh_scoped_buildability(
        self, text: str, recipe: tuple[str, tuple, dict]
    ) -> None:
        """Re-evaluate OpenCL buildability for scoped scratch bounds and memory."""
        self._ensure_buildable()
        reason = _scoped_opencl_reason(self._code or self._kernel, self._term)
        if (
            reason is None
            and self._unbuildable
            and "scratch array" in self._unbuildable
        ):
            self._unbuildable = None
            self._unbuildable_step = None
            self._facts = tuple(f for f in self._facts if f.kind != "buildable")
        elif reason is not None and reason != self._unbuildable:
            self._unbuildable = reason
            self._unbuildable_step = text
            self._facts = (
                *(f for f in self._facts if f.kind != "buildable"),
                self._fact(
                    "buildable",
                    f"{self._target} code can be generated for "
                    f"{self._term.name} after {text}",
                    status="refuted",
                    witness=None,
                    detail=reason,
                    step=recipe,
                    oracle="loopy-target",
                    reason=reason,
                ),
            )

    def _condition_wanted(self, condition: str) -> str:
        """Why a string is refused by :meth:`assume`, with it written in handles."""
        from pymbolic import parse

        example = self._a_condition()
        try:
            expr = parse(condition)
            names = {
                var.name
                for var in _variables(expr)
                if var.name in self._term.sizes
            }
            rewritten = substitute(
                expr,
                {name: prim.Variable(self._handles.size_path(name)) for name in names},
            )
            if names:
                example = str(rewritten).replace(" and ", " & ")
        except Exception:  # noqa: BLE001 - the example stands
            pass
        return (
            f"assume() takes a condition of the sizes, written with their handles, "
            f"such as {example}, not the string {condition!r}"
        )

    def _a_condition(self) -> str:
        """A condition of this schedule's sizes, to name in a refusal."""
        sizes = list(self._term.sizes)
        if not sizes:
            return f"{self._handles.name}.n >= 1"
        return f"{self._handles.size_path(sizes[0])} >= 1"

    @property
    def assumptions(self) -> tuple[Any, ...]:
        """What the kernel requires of its sizes, then what :meth:`assume` was told."""
        if getattr(self, "_lir_schedule", None) is not None:
            origin = getattr(self, "_origin_schedule", None)
            return origin.assumptions if origin is not None else ()
        return self._assumptions

    def realize(
        self, handle: Any, tree: bool = True, *, exactness: str | None = None
    ) -> Schedule:
        """Realize an accumulation or set transcendental exactness: ``realize(spmv..."""
        if exactness is not None and exactness not in ("exact", "reassoc", "approx"):
            raise ValueError(
                f"realize(): exactness must be 'exact', 'reassoc', or 'approx', "
                f"not {exactness!r}"
            )
        kwargs: dict[str, Any] = {"tree": tree}
        if exactness is not None:
            kwargs["exactness"] = exactness
            text = f"realize({handle!r}, tree={tree}, exactness={exactness!r})"
        else:
            text = f"realize({handle!r}, tree={tree})"
        recipe = ("realize", (handle,), kwargs)
        var = self._array(handle, text)
        acc_exactness = self._exactness_of(var)
        if exactness is None and acc_exactness is None:
            raise ValueError(
                f"{text}: {handle!r} is not accumulated by {self._handles.name}"
            )
        floating = self._exactness_of(var, include_integers=False)
        if tree and floating == "exact":
            message = (
                f"{text} illegal: the accumulation into {handle!r} is exact, and a "
                "reduction tree reassociates it; ask for the accumulation at "
                "'reassoc' if the bits may change "
                "(e.g. reduce_sum(..., exactness='reassoc')), or keep the "
                "reduction sequential with tree=False"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {handle!r} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {var} is exact",
                step=recipe,
                reason=message,
                about=var,
            )
            raise IllegalCast(message, witness=None, fact=fact)
        leading: list[Any] = []
        draft = self._draft()
        if tree and floating is not None:
            draft.reassoc.add(var)
        if exactness == "approx":
            from loopty.verify.tolerance import output_class

            current_class = output_class(self._term, var, self._reassoc)
            if current_class == "exact":
                message = (
                    f"{text} illegal: {handle!r} is compared exact, bit for bit, "
                    "and exactness='approx' allows approximate device intrinsics "
                    "(such as native_exp2)"
                )
                fact = self._fact(
                    "exactness",
                    f"{handle!r} may use approximate transcendental intrinsics",
                    status="refuted",
                    witness=None,
                    detail=f"exactness of {var} is exact",
                    step=recipe,
                    reason=message,
                    about=var,
                )
                raise IllegalCast(message, witness=None, fact=fact)
            leading.append(
                self._fact(
                    "exactness",
                    f"{handle!r} lowers transcendental intrinsics at "
                    "exactness='approx' (native_exp2 on OpenCL float32)",
                    status="decided",
                    witness=None,
                    detail=(
                        f"exactness of {var} lowered to approx for hardware "
                        "transcendental intrinsics"
                    ),
                    step=recipe,
                    about=var,
                )
            )
            if self._target in _GPU_TARGETS and draft.kernel is not None:
                lower_native_exp2 = _lower_native_exp2

                ids = self._lowering.insn_ids
                target_stmts = {
                    stmt.id
                    for stmt in self._term.stmts
                    if stmt.assignee.array == var
                }
                walk = self.__dict__.get("_walk")
                if walk is not None and walk.array == var:
                    for state in walk.states:
                        target_stmts.update((*state.start, state.step))
                    if walk.weights_stmt is not None:
                        target_stmts.add(walk.weights_stmt)
                    if walk.rescale_stmt is not None:
                        target_stmts.add(walk.rescale_stmt)
                    target_stmts.update(walk.stmts)
                selected_insns = {
                    ids[sid] for sid in target_stmts if sid in ids
                }
                draft.kernel = lower_native_exp2(
                    draft.kernel, selected_insns, target=self._target
                )
        return self._commit(draft, text, recipe, cast=False, leading=tuple(leading))

    def atomic(self, handle: Any) -> Schedule:
        """Make every update of ``array`` atomic, so two may run at the same time."""
        text = f"atomic({handle!r})"
        recipe = ("atomic", (handle,), {})
        array = self._array(handle, text)
        if array in self._atomic:
            return self
        if array in self._windows and any(
            p.kind == "accumulate" for p in self._windows[array].producers
        ):
            raise ValueError(
                f"{text}: atomic updates require a full array; keep {handle!r} whole"
            )
        updates = [
            stmt
            for stmt in self._term.stmts
            if stmt.assignee.array == array and stmt.exactness is not None
        ]
        name = self._handles.name
        if not updates:
            writers = [
                stmt for stmt in self._term.stmts if stmt.assignee.array == array
            ]
            if not writers:
                raise ValueError(f"{text}: {name} does not write {handle!r}")
            raise ValueError(
                f"{text}: {name} does not update {handle!r}: "
                + "; ".join(
                    _no_update_text(stmt, self._statement_names()) for stmt in writers
                )
                + f". An update adds to the cell it writes a value that reads "
                f"nothing else of {array}, {array}[...] += v, and atomic makes "
                "two such updates safe to run at the same time"
            )
        from loopty.ir.term import commutes

        exact = [stmt.id for stmt in updates if not commutes(stmt, self._term)]
        if exact:
            message = (
                f"{text} illegal: the accumulation into {handle!r} is exact, and "
                "updates that run at the same time are applied in an order the "
                "source did not write, which reassociates it. Use a sort or "
                "update permitting exactness='reassoc' (e.g. Real), or keep "
                "the updates sequential"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {handle!r} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {array} is exact",
                step=recipe,
                reason=message,
                about=array,
            )
            raise IllegalCast(message, witness=None, fact=fact)
        draft = self._draft()
        simd_host = sorted(
            name for name, tag in draft.tags.items() if tag in _HOST_SIMD_TAGS
        )
        if simd_host and draft.target in _C_TARGETS:
            raise ValueError(
                f"{text}: the C target's updates are atomic in one thread only, "
                f"and {', '.join(map(self._shown, simd_host))} runs on the host's "
                "threads or lanes. Run in sequence or update distinct cells"
            )
        draft.atomic.add(array)
        has_c_threads = draft.target in _C_TARGETS and any(
            tag == "threads" for tag in draft.tags.values()
        )
        if draft.target not in _C_TARGETS or has_c_threads:
            ids = {self._lowering.insn_ids[stmt.id] for stmt in updates}
            draft.kernel = _transformed(draft.kernel, _atomic_kernel, array, ids)
            # Two statements that update one cell are ordered by no
            if len(updates) > 1 and draft.kernel is not None:
                draft.kernel = self._ordered_by_dependences(draft)
        return self._commit(draft, text, recipe, cast=False)

    @property
    def atomics(self) -> frozenset[str]:
        """The arrays whose updates :meth:`atomic` made atomic."""
        return self._atomic

    def _exactness_of(self, var: str, *, include_integers: bool = True) -> str | None:
        """The strictest exactness class of any accumulation into ``var``."""
        exclude = frozenset() if include_integers else self._term.integer_accumulations
        classes: list[str] = []
        for stmt in self._term.stmts:
            if stmt.assignee.array != var:
                continue
            reductions = _reductions_of_expr(stmt.expr)
            classes.extend(
                reduction.exactness
                for position, reduction in enumerate(reductions)
                if f"{stmt.id}:{position}" not in exclude
            )
            if not reductions and stmt.kind == "accumulate" and stmt.id not in exclude:
                classes.append(
                    stmt.exactness or _element_exactness(self._term, var)
                )
        known = [name for name in classes if name in _EXACTNESS_ORDER]
        if not known:
            return classes[0] if classes else None
        return min(known, key=_EXACTNESS_ORDER.index)
