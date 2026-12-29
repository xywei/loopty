"""Public ``ring_buffer_schedule`` entry point for ``Schedule.ring_buffer``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from .analysis import (
    RingBufferMeta,
    _resolve_axis_name,
    _resolve_buf_name,
    analyze_ring_buffer,
)
from .lowering import (
    _lower_modulo_term,
    _lower_registers_term,
    _with_window_copy,
    _without_settled_guards,
)

if TYPE_CHECKING:
    from loopty.schedule import Schedule


def ring_buffer_schedule(
    schedule: Schedule,
    buf: str | Any,
    axis: str | Any,
    *,
    window: int | None = None,
    mode: Literal["registers", "modulo"] = "registers",
) -> Schedule:
    """Apply ISL-verified ring-buffer compaction to ``buf`` along ``axis``."""
    from lanky.ledger import Fact, Status

    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, _called_at

    if mode not in ("registers", "modulo"):
        raise ValueError(
            f"ring_buffer(): mode must be 'registers' or 'modulo', got {mode!r}"
        )

    taken = schedule._steps[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        first_step = (
            schedule._history[-len(taken)] if schedule._history else taken[0][0]
        )
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}) comes after {first_step}: "
            "ring-buffer compaction rewrites temporary storage and shift "
            f"statements, so apply .ring_buffer(...) before {first_step}"
        )

    buf_name = _resolve_buf_name(buf)
    axis_name = _resolve_axis_name(axis)

    term, kept_name = schedule._term, buf_name
    is_output = buf_name in {name for name, _ in term.params}
    if is_output:
        term, kept_name = _with_window_copy(term, buf_name, axis_name)

    analysis = analyze_ring_buffer(term, kept_name, axis_name, window=window)

    if mode == "registers":
        new_term, reg_names = _lower_registers_term(term, analysis)
        ring_name = ""
    else:
        new_term, ring_name = _lower_modulo_term(term, analysis)
        reg_names = ()

    new_term = _without_settled_guards(new_term)

    old_ids = {stmt.id for stmt in term.stmts}
    added = {
        stmt.id: (
            rewrites.Added("the registers move on by one iteration", copy=True)
            if stmt.id.startswith(f"{kept_name}_shift_")
            else rewrites.Added("a register nothing was stored into yet")
        )
        for stmt in new_term.stmts
        if stmt.id not in old_ids
    }
    record = rewrites.kept(
        term,
        new_term,
        f"ring_buffer({buf_name!r}, {axis_name!r})",
        added,
        contracted=((kept_name, reg_names or (ring_name,)),),
    )
    # A refusal names instances of the schedule's own term, if it is that one.
    shown = None if is_output else schedule
    rewrites.rewritten(term, new_term, record, schedule=shown)
    checked = rewrites.evidence_of(new_term).facts

    storage_desc = (
        f"shift registers {list(reg_names)}"
        if mode == "registers"
        else f"modulo ring buffer {ring_name}[... % {analysis.chosen_window}]"
    )
    fact = Fact(
        id=f"ring-buffer:{schedule._term.name}:{buf_name}:{axis_name}",
        kind="ring-buffer",
        statement=(
            f"ring-buffering {buf_name} along {axis_name} into {storage_desc} "
            f"(window={analysis.chosen_window}, lookback=[{analysis.min_distance}, "
            f"{analysis.max_distance}]) has 0 clobbers "
            f"({len(checked)} ISL obligations, 0 refuted)"
            + (f"; every value is still stored in {buf_name}" if is_output else "")
        ),
        term=None,
        status=Status.DECIDED,
        decided_by="isl",
        provenance={
            "oracle": "isl",
            "buffer": buf_name,
            "axis": axis_name,
            "buf_axis": analysis.buf_axis,
            "window": analysis.chosen_window,
            "inferred_window": analysis.inferred_window,
            "min_distance": analysis.min_distance,
            "max_distance": analysis.max_distance,
            "mode": mode,
            "register_names": reg_names,
            "ring_buffer_name": ring_name,
            "contracted_outer_axes": analysis.contracted_outer_axes,
            "no_clobber_verified": True,
            "verified_obligations": rewrites.evidence_of(new_term).proved,
        },
        where=_called_at() or schedule._term.where or "<ring_buffer>",
        owner=new_term.name,
    )

    meta = RingBufferMeta(
        buffer=buf_name,
        axis=axis_name,
        buf_axis=analysis.buf_axis,
        window=analysis.chosen_window,
        min_distance=analysis.min_distance,
        max_distance=analysis.max_distance,
        mode=mode,
        register_names=reg_names,
        ring_buffer_name=ring_name,
        contracted_outer_axes=analysis.contracted_outer_axes,
        fact=fact,
    )

    compacted_kernel = rewrites.made_kernel(
        new_term, schedule._source, f"ring_buffer({buf_name}, {axis_name})"
    )
    out = rewrites.scheduled(schedule, compacted_kernel)
    for binder in schedule._term.binders:
        if binder.name in out._order:
            out._loops.setdefault((binder, None, ()), (binder.name,))

    kwargs_rec: dict[str, Any] = {"mode": mode}
    if window is not None:
        kwargs_rec["window"] = window
    opts = ", ".join(f"{k}={v!r}" for k, v in kwargs_rec.items())
    text = f"ring_buffer({buf_name!r}, {axis_name!r}, {opts})"
    all_facts = (*schedule._facts, fact)
    prev_rb: Mapping[str, RingBufferMeta] = schedule.__dict__.get("_ring_buffers", {})
    all_rb = {**prev_rb, buf_name: meta}
    # Stamp facts/metadata onto compacted_kernel too so retarget() / precision()
    # starting from out._source never lose them or re-apply ring_buffer twice.
    compacted_kernel._baked_facts = all_facts
    compacted_kernel._baked_ring_buffers = all_rb
    if "_derivation_facts" in schedule.__dict__:
        compacted_kernel._derivation_facts = schedule.__dict__["_derivation_facts"]
    if "_derivation_report" in schedule.__dict__:
        compacted_kernel._derivation_report = schedule.__dict__["_derivation_report"]

    out._made_at = schedule._made_at
    out._history = (*schedule._history, text)
    out._steps = ()
    out._steps_at = ()
    out._term_steps = 0
    out._facts = all_facts
    out._ring_buffers = all_rb
    if "_derivation_facts" in schedule.__dict__:
        out._derivation_facts = schedule.__dict__["_derivation_facts"]
    if "_derivation_report" in schedule.__dict__:
        out._derivation_report = schedule.__dict__["_derivation_report"]
    if schedule._examples is not None:
        out._examples = dict(schedule._examples)
    return out
