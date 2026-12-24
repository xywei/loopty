"""A pipeline with one stage's kernel exchanged for another one."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.pipeline.arena import LoopStage, Pipeline, Stage

__all__ = ["label", "source_term", "with_stages", "with_term"]


def label(stage: Stage) -> str:
    """The name a message gives a stage."""
    from loopty.pipeline.arena import _stage_term

    return stage.name or _stage_term(stage).name


def source_term(stage: Stage) -> Term:
    """The stage's kernel as it was before any step of a schedule."""
    from loopty.schedule import Schedule

    given = stage.schedule
    if type(given) is Schedule:
        return given._source.term
    if hasattr(given, "_steps") or not hasattr(given, "term"):
        raise TypeError(
            f"stage {label(stage)!r} is a {type(given).__name__}, whose kernel "
            "cannot be exchanged; use a Schedule or a kernel there"
        )
    return given.term


def with_term(stage: Stage, new: Term, by: str) -> Stage:
    """``stage`` with the kernel ``new``, and its schedule's steps taken again.

    isl decides the facts of ``new``; one that is refuted refuses the stage. The
    steps are checked again too, on the new kernel.
    """
    from loopty.pipeline.arena import Stage
    from loopty.schedule import Schedule
    from loopty.schedule.helpers import _replaying
    from loopty.schedule.rewrites import derived, made_kernel, scheduled

    given = stage.schedule
    source = given._source if isinstance(given, Schedule) else given
    kernel: Any = made_kernel(derived(new, source, by=by), source)
    if isinstance(given, Schedule):
        begin = given._source_steps  # those before it are in the source
        kernel = _replaying(
            scheduled(given, kernel), given._steps[begin:], given._steps_at[begin:]
        )
    return Stage(kernel, args=dict(stage.args), name=label(stage))


def with_stages(
    pipeline: Pipeline,
    changed: Mapping[int, Stage | None],
    *,
    buffers: Mapping[str, Any] | None = None,
) -> Pipeline:
    """``pipeline`` with the stages of these indices exchanged, or left out."""
    from loopty.pipeline.arena import LoopStage, Pipeline

    # Flat stages are numbered in this order. One Stage may stand at two places.
    place = itertools.count()

    def rebuilt(nodes: Sequence[Stage | LoopStage]) -> list[Stage | LoopStage]:
        out: list[Stage | LoopStage] = []
        for node in nodes:
            if isinstance(node, LoopStage):
                inner = rebuilt(node.stages)
                if inner:
                    out.append(LoopStage(node.var, node.count, inner, name=node.name))
                continue
            at = next(place)
            stage = changed.get(at, node)
            if stage is not None:
                out.append(stage)
        return out

    return Pipeline(
        pipeline.name,
        rebuilt(pipeline.stages),
        inputs=dict(pipeline._input_specs),
        outputs=dict(pipeline._output_specs),
        buffers=dict(pipeline._scratch_specs if buffers is None else buffers),
        alignment=pipeline.alignment,
        size_hints=dict(pipeline.size_hints),
    )
