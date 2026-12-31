"""Schedule step classification and loop-step certificate metadata."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import islpy as isl

from loopty.schedule.certificate.types import NoRule
from loopty.schedule.certificate.writer import _pieces
from loopty.schedule.rewrites import Origin, Rewrite

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.schedule import Schedule

#: The steps that only choose loops, their order and where they run.
_LOOP_STEPS = frozenset({
    "affine", "assume", "atomic", "fuse", "interchange", "on_groups", "on_items",
    "parallel", "parallelize", "prioritize", "reorder", "simd", "skew", "split",
    "tag", "tile", "tile_image", "unroll", "with_host_isa",
})

#: The steps a certificate can be written for.
RULES = _LOOP_STEPS | {"batch", "contract", "expand_reduction", "rename"}

_CELLS = "it puts values in other cells"
_OTHER = "it computes with other operations"
_PARTS = "it adds up the parts of a sum on their own"
_CHOICE = "it makes several programs and a check that chooses one"
_CUDA = "it asks for a CUDA instruction that the Lean syntax does not have"

#: The steps without a rule, and why.
NO_RULE = {
    **dict.fromkeys((
        "alias_scratchpads", "cache_local", "cache_private",
        "materialize", "pack", "ring_buffer", "set_memory",
        "split_complex",
    ), _CELLS),
    **dict.fromkeys((
        "fold_symmetric", "implement", "offset", "precompute",
        "quantize", "quantize_storage",
        "realize", "rewrite", "running", "scale_output", "substitute",
        "tabulate", "with_epilogue", "with_prologue",
    ), _OTHER),
    **dict.fromkeys(("parallel_reduce", "split_reduce"), _PARTS),
    **dict.fromkeys(("fast_path", "specialize_when"), _CHOICE),
    **dict.fromkeys(("mma_tile", "swizzle_local", "warp_specialize"), _CUDA),
    "use_tensor_core": "it asks for a processor instruction that the Lean syntax "
    "does not have",
    "beside": "it runs calls at the same time in groups of their own",
    "precision": "it computes with other types",
    "tile_sums": "it is an `expand_reduction` and steps on the loops, then a "
    "`contract` of the sums",
    "specialize": "it starts from another kernel",
    "tile_waterfall": "it gives a statement a loop for each part of its domain",
    "apply_preset": "it applies a preset of schedule and LIR steps",
    "chunk_ragged": "it transforms an enclosing LIR loop nest outside the Lean syntax",
    "double_buffer": (
        "it double-buffers a staged region inside an enclosing LIR loop nest"
    ),
    "equilibrate_edges": (
        "it rescales inter-stage buffers and tables across a multi-stage schedule"
    ),
    "fission": "it transforms an enclosing LIR loop nest outside the Lean syntax",
    "hoist_invariant": (
        "it transforms an enclosing LIR loop nest outside the Lean syntax"
    ),
    "with_compiler_hint": (
        "it attaches opt-in backend compiler pragmas, symbol naming, or flags "
        "outside Lean's exact syntax"
    ),
    "with_ftz": (
        "it sets opt-in fp_relaxed x86 MXCSR subnormal flushing outside Lean's "
        "exact arithmetic model"
    ),
    "on_region": "it transforms a named region inside an enclosing LIR loop nest",
    "optimize_lir": "it optimizes lowered LIR instructions outside the Lean syntax",
    "overlap_comm": (
        "it overlaps communication and compute across an enclosing LIR loop nest"
    ),
    "parallelize_disjoint": (
        "it parallelizes an enclosing LIR loop under a Lanky disjointness contract"
    ),
    "propagate_layouts": "it puts values in other cells across a multi-stage schedule",
    "prune_dead_slices": (
        "it leaves out slices that no output needs across a multi-stage schedule"
    ),
    "schedule_dynamic": (
        "it attaches dynamic OpenMP scheduling to an enclosing LIR loop nest"
    ),
    "split_roles": (
        "it splits producer and consumer roles inside an enclosing LIR loop nest"
    ),
    "stage_gather": "it stages indirect loads inside an enclosing LIR loop nest",
}

#: The steps that are short for steps with a rule.
SHORTHAND = {
    "auto_tile": ("split", "interchange", "unroll", "simd", "parallel"),
    "fuse_stages": ("fuse", "contract", "parallel", "on_groups", "on_items"),
    "parallel_for": ("split", "on_groups", "on_items"),
    "retarget": (),
    "vectorize": ("split", "simd"),
}


#: Steps that change where values are kept, and no loop. The loops are certified
#: without them, and the report names each on its own.
_STORAGE_STEPS = frozenset({"contract"})

#: Not a transform: it changes how loopy writes a loop, and not what runs.
_SPELLING_STEPS = frozenset({"_last_tile_apart"})


def _loops_moved(schedule: Schedule) -> tuple[Term, Rewrite, frozenset[str]]:
    """The loops of a schedule as a term, the record of them, and the parallel ones.

    The statements keep the expressions in the old loops: the record has those in
    the new ones.
    """
    from loopty.schedule.helpers import parallel_tag
    from loopty.schedule.space import _coefficients
    from loopty.verify.isl_bridge import aff_to_expr

    first = schedule._first()
    if getattr(schedule, "_workgroup_plan", None) is not None:
        raise NoRule("the size of a work group is chosen at the launch")
    if schedule._outside:
        raise NoRule("a sum runs outside the loops of its statement")
    if schedule._sums != first._sums:
        raise NoRule("it changes the loop of a sum")
    tagged = sorted(set(schedule._tags) & set(schedule._reductions))
    if tagged:
        raise NoRule(f"the loop {tagged[0]} of a sum is tagged")
    layout, before = schedule._layout, schedule._origin_layout
    nests = {
        name: tuple(iname for iname in schedule._order if iname in coords)
        for name, coords in layout.coords.items()
    }
    order = _coefficients(layout.ordered_stmt_ids, nests)
    stmts, said, gone = [], [], []
    for stmt in schedule._term.stmts:
        if stmt.id in schedule._gone:
            gone.append((stmt.id, "no read sees what it stores"))
            continue
        old, new = before.coords[stmt.id], layout.coords[stmt.id]
        moved = _own_map(schedule._reindex, layout.index(stmt.id), old, new)
        if moved.is_empty():
            raise NoRule(f"no instance of {stmt.id} is left, and no rule removes one")
        back = _pieces(moved.reverse())
        if len(back) != 1:
            raise NoRule(f"the map of {stmt.id} has {len(back)} pieces")
        (_, values), = back
        at = tuple(
            (iname, aff_to_expr(values.get_aff(k))) for k, iname in enumerate(old)
        )
        said.append((stmt.id, (Origin(stmt.id, at),)))
        nest = nests[stmt.id]
        domain = _named(moved.range(), new, nest)
        stmts.append(dataclasses.replace(
            stmt, inames=nest, domain=domain, loop_domain=None, order=order[stmt.id],
        ))
    parallel = frozenset(
        iname for iname, tag in schedule._tags.items() if parallel_tag(tag)
    )
    term = dataclasses.replace(schedule._term, stmts=tuple(stmts))
    text = _loop_text(
        schedule, [x for x in _loop_steps(schedule) if x[0] not in _STORAGE_STEPS]
    )
    record = Rewrite(text, tuple(said), removed=tuple(gone))
    return term, record, parallel


def _loop_steps(schedule: Schedule) -> tuple[tuple[str, str], ...]:
    """The name and the text of each step taken since the term was made."""
    steps = schedule._steps[schedule._term_steps:]
    said = schedule._history[len(schedule._history) - len(steps):]
    return tuple(
        (step[0], text) for step, text in zip(steps, said, strict=True)
        if step[0] not in _SPELLING_STEPS
    )


def _loop_text(schedule: Schedule, steps: Sequence[tuple[str, str]]) -> str:
    if not steps:
        return f"{schedule._term.name} without the zeros that no read sees"
    return ".".join(text for _name, text in steps)


def _own_map(
    reindex: isl.Map, index: int, old: Sequence[str], new: Sequence[str]
) -> isl.Map:
    """The old loops of one statement to its new ones, out of the map of all."""
    for kind, names in ((isl.dim_type.in_, old), (isl.dim_type.out, new)):
        reindex = reindex.fix_val(kind, 0, isl.Val(index))
        count = reindex.dim(kind) - 1 - len(names)
        reindex = reindex.project_out(kind, 1 + len(names), count)
        reindex = reindex.project_out(kind, 0, 1)
        for k, name in enumerate(names):
            reindex = reindex.set_dim_name(kind, k, name)
    return reindex


def _named(domain: isl.Set, names: Sequence[str], wanted: Sequence[str]) -> isl.Set:
    """``domain``, whose loops are ``names``, over them in the order ``wanted``."""
    at = [f"d{k}" for k in range(len(names))]
    picked = [at[names.index(name)] for name in wanted]
    domain = domain.apply(isl.Map(f"{{ [{', '.join(at)}] -> [{', '.join(picked)}] }}"))
    for k, name in enumerate(wanted):
        domain = domain.set_dim_name(isl.dim_type.set, k, name)
    return domain

