"""Reusable recipes composed of checked schedule steps."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty import Schedule


Transform = Callable[["Schedule"], "Schedule"]


def _apply(step: Transform, schedule: Schedule) -> Schedule:
    from loopty import Schedule

    result = step(schedule)
    if not isinstance(result, Schedule):
        raise TypeError(
            f"a transform must return a Schedule, got {type(result).__name__}"
        )
    if result.source is not schedule.source:
        raise ValueError("a transform returned a schedule for a different source")
    return result


def compose(*steps: Transform) -> Transform:
    """Return a recipe applying the steps left to right. No steps means identity.

    Each callable accepts a schedule and returns one for the same source.
    The schedule returned by the last step retains its history and facts.
    Any refusal stops the composition and reaches the caller intact.
    """

    def apply(schedule: Schedule) -> Schedule:
        for step in steps:
            schedule = _apply(step, schedule)
        return schedule

    return apply


def variants(
    base: Schedule,
    recipes: Mapping[str, Transform] | Iterable[tuple[str, Transform]],
) -> Iterator[tuple[str, Schedule]]:
    """Apply named recipes independently to base, in input order and on demand.

    Preserve every input label, including repeated labels in a stream of
    pairs. A failing recipe ends iteration and propagates the original
    exception with its label attached as a note.
    """
    pairs = recipes.items() if isinstance(recipes, Mapping) else recipes
    for name, recipe in pairs:
        try:
            result = _apply(recipe, base)
        except Exception as error:
            error.add_note(f"while applying schedule variant {name!r}")
            raise
        yield name, result


def register_tile(
    schedule: Schedule, first: Any, second: Any, rows: int = 4, cols: int = 4
) -> Schedule:
    """Tile two independent output loops and tag their inner loops for ILP.

    For example, ``register_tile(s, mm.i, mm.j, rows=4, cols=8)`` keeps
    the reduction axis intact. The ordinary tile and tag steps appear
    separately in recipes and undergo their usual dependence checks.
    The compiler chooses whether the private values fit in registers.
    """
    if any(type(n) is not int or n < 1 for n in (rows, cols)):
        raise ValueError("register_tile expects positive integer rows and cols")
    tiled = schedule.tile(first, second, rows, cols)
    return tiled.tag({first.inner: "ilp", second.inner: "ilp"})


def law[Result](
    left: Transform, right: Transform, *, by: Callable[[Schedule, Schedule], Result]
) -> Callable[[Schedule], Result]:
    """Compare two recipes on a common base, passing through the relation's evidence.

    Apply the returned check to a schedule, optionally narrowed with assume().
    Recipe refusals and unsupported comparisons propagate to the caller.
    """

    def check(base: Schedule) -> Result:
        return by(_apply(left, base), _apply(right, base))

    return check
