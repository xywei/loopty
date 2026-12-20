"""Reusable recipes composed of checked schedule steps."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty.handles import Handle
from loopty.stdlib.contracts import Trial, _trial
from loopty.stdlib.observations import Report, Result, compare

if TYPE_CHECKING:
    from loopty import Schedule


Check = Callable[["Schedule", "Schedule"], Result]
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


def at[H: Handle](region: H, edit: Callable[[Schedule, H], Schedule]) -> Transform:
    """Bind a handle to a local edit, resolving against each input schedule.

    The step still checks the handle's availability and legality. Passing a
    handle selects the region of interest without restricting Python effects.
    """
    if not isinstance(region, Handle):
        raise TypeError("select a region with a loop, array or expression handle")

    def apply(schedule: Schedule) -> Schedule:
        schedule._own(region, "at")
        return _apply(lambda s: edit(s, region), schedule)

    return apply


class Changed(ValueError):
    """An edit produced a schedule that failed a requested observation."""

    def __init__(self, report: Report):
        self.report = report
        changed = [k for k, v in report.results.items() if not v.equal]
        super().__init__("changed observations: " + ", ".join(changed))


def preserving(step: Transform, **checks: Check) -> Transform:
    """Guard one step or a whole recipe by its before and after observations."""
    if not checks:
        raise ValueError("supply at least one comparison")

    def apply(base: Schedule) -> Schedule:
        result = _apply(step, base)
        report = compare(base, result, **checks)
        if not report.equal:
            raise Changed(report)
        return result

    return apply


@dataclass(frozen=True)
class Interaction:
    forward: Trial[Schedule]
    reverse: Trial[Schedule]
    report: Report | None

    @property
    def individually_valid(self) -> bool:
        return self.forward.first is not None and self.reverse.first is not None

    @property
    def commutes(self) -> bool:
        return self.report is not None and self.report.equal


def compare_transforms(
    base: Schedule, first: Transform, second: Transform, **checks: Check
) -> Interaction:
    """Attempt both orders. Compare endpoints only when both routes finish.

    A refused step keeps its exception, including any fact or witness.
    Unsupported endpoint observations propagate to the caller.
    """
    from loopty import IllegalCast
    from loopty.rewriting import IllegalRewrite

    if not checks:
        raise ValueError("supply at least one comparison")
    refusals = (ValueError, IllegalCast, IllegalRewrite)
    a, b = compose(first), compose(second)
    forward = _trial(base, a, b, refusals)
    reverse = _trial(base, b, a, refusals)
    report = None
    if forward.result is not None and reverse.result is not None:
        report = compare(forward.result, reverse.result, **checks)
    return Interaction(forward, reverse, report)


def record(name: str, schedule: Schedule) -> dict:
    """Describe one named recipe's result as JSON-compatible observations.

    Include schedule fact summaries and a fingerprint of generated source.
    These are observations for detecting drift, not a proof, an executable
    recipe or a fingerprint of the compiled binary. Preserve the original
    driver, its inputs, environment and any measurements alongside the record.
    """
    from hashlib import sha256

    from loopty.executor import emit_code

    if type(name) is not str or not name:
        raise ValueError("choose a nonempty recipe name")
    facts = [
        {
            "id": f.id,
            "kind": f.kind,
            "statement": f.statement,
            "status": f.status.value,
            "decided_by": f.decided_by,
            "rests_on": list(f.rests_on),
        }
        for f in schedule.facts()
    ]
    return {
        "format": "loopty.recipe.v1",
        "recipe": name,
        "schedule": schedule.key,
        "history": list(schedule.history),
        "sizes": schedule.sizes,
        "facts": facts,
        "source_sha256": sha256(emit_code(schedule).encode()).hexdigest(),
    }


def replay(base: Schedule, recipes: Mapping[str, Transform], saved: dict) -> Schedule:
    """Reapply one trusted local recipe and compare the new observations.

    Pass a finite mapping of pure recipes you permit. No recorded source,
    fact, option or step is executed. The name selects a local callable.
    Recheck correctness and performance on your data after replay.
    """
    import json

    if type(saved) is not dict or saved.get("format") != "loopty.recipe.v1":
        raise ValueError("unknown recipe record format")
    name = saved.get("recipe")
    allowed = dict(recipes)
    if type(name) is not str or name not in allowed:
        raise ValueError("unknown recipe name")
    result = _apply(allowed[name], base)
    actual = record(name, result)
    if saved.keys() != actual.keys():
        raise ValueError("recipe record has missing or unexpected fields")
    for key in actual:
        if json.dumps(saved[key], sort_keys=True) != json.dumps(
            actual[key], sort_keys=True
        ):
            raise ValueError(f"recipe replay differs in {key}")
    return result


def fuse_producer(
    schedule: Schedule,
    producer: Handle,
    consumer: Handle,
    *,
    inline: Handle,
    shift: int = 0,
) -> Schedule:
    """Fuse two loop prefixes, then compute a temporary at its reads.

    Name a loop in each call and the internal array to eliminate. Fusion
    checks the changed iteration order against dependences. Substitution
    requires a pointwise definition covering every read, with no changes
    to its inputs before use. All reads of the array must qualify, even
    in other calls. The ordinary history, facts and refusal witnesses
    survive both steps. Multiple uses can duplicate computation.
    """
    return schedule.fuse(producer, consumer, shift=shift).substitute(inline)


def _fresh_name(stem: str, taken: set[str]) -> str:
    candidate = stem
    suffix = 0
    while (
        not candidate.isidentifier()
        or candidate.startswith("_")
        or candidate in taken
    ):
        candidate = f"{stem}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def tile_2d_local(
    schedule: Schedule,
    *,
    row: Any,
    col: Any,
    reduce: Any,
    batch: Any = None,
    a: Any = None,
    b: Any = None,
    tile_m: int = 16,
    tile_n: int = 16,
    tile_k: int = 16,
    pad: int | tuple[int, int] = 1,
    local_a: bool = True,
    local_b: bool = True,
) -> Schedule:
    """Apply verified 2D ``__local`` K-tiled GEMM / reduction scheduling on OpenCL.

    Composes pure public :class:`~loopty.Schedule` steps for standard 2D tiled
    reductions ``C[m, n] = sum_k A[m, k] * B[k, n]`` (and batched
    ``C[b, m, n]`` or in-place ``C[m, n] += ...`` loops):

    1. Splits the reduction axis ``reduce`` by ``tile_k`` (and derives a
       private running accumulator when ``reduce`` is a ``reduce_sum`` handle).
    2. Tiles ``(row, col)`` by ``(tile_m, tile_n)`` and interchanges the outer
       reduction block loop above the inner tile loops.
    3. Stages ``a`` and/or ``b`` into bank-conflict-padded ``__local`` SRAM
       tiles via :meth:`~loopty.Schedule.cache_local` (with ``pad=(0, pad)``
       by default).
    4. Maps work-groups ``(g.0, g.1[, g.2])`` onto ``(col.outer, row.outer[,
       batch])`` and work-items ``(l.0, l.1)`` onto ``(col.inner, row.inner)``
       plus coalesced cooperative fills for each staged ``__local`` tile.
    """
    if schedule.target != "opencl":
        raise ValueError(
            "tile_2d_local requires an OpenCL schedule (target='opencl')"
        )
    if any(type(n) is not int or n < 1 for n in (tile_m, tile_n, tile_k)):
        raise ValueError(
            "tile_2d_local expects positive integer tile_m, tile_n, and tile_k"
        )
    if type(pad) is int:
        if pad < 0:
            raise ValueError("tile_2d_local expects non-negative pad")
        pad_tuple = (0, pad)
    elif (
        isinstance(pad, tuple | list)
        and len(pad) == 2
        and all(type(p) is int and p >= 0 for p in pad)
    ):
        pad_tuple = (pad[0], pad[1])
    else:
        raise ValueError(
            "tile_2d_local expects pad to be a non-negative int or 2-tuple of ints"
        )
    for label, handle in (("row", row), ("col", col), ("reduce", reduce)):
        if not isinstance(handle, Handle):
            raise TypeError(
                f"tile_2d_local expects a loop handle for {label}, "
                f"got {type(handle).__name__}"
            )
    if batch is not None and not isinstance(batch, Handle):
        raise TypeError(
            f"tile_2d_local expects a loop handle for batch, "
            f"got {type(batch).__name__}"
        )

    cache_a = bool(local_a and a is not None)
    cache_b = bool(local_b and b is not None)
    if cache_a and tile_k > tile_n:
        raise ValueError(
            f"tile_2d_local requires tile_k ({tile_k}) <= tile_n ({tile_n}) "
            "when staging 'a' into __local memory"
        )
    if cache_b and tile_k > tile_m:
        raise ValueError(
            f"tile_2d_local requires tile_k ({tile_k}) <= tile_m ({tile_m}) "
            "when staging 'b' into __local memory"
        )

    taken = (
        {n for n, _ in schedule.term.params}
        | {n for n, _ in schedule.term.temporaries}
        | set(schedule.term.sizes)
    )

    is_sum = bool(getattr(reduce, "sums", False))
    acc_handle: Any = None
    if is_sum:
        acc_name = _fresh_name("acc", taken)
        s = schedule.split(reduce, tile_k).running(reduce.outer, keep=acc_name)
        acc_handle = getattr(s, acc_name)
        s = s.tile(row, col, tile_m, tile_n).interchange(reduce.outer, row.inner)
    else:
        s = (
            schedule.tile(row, col, tile_m, tile_n)
            .split(reduce, tile_k)
            .interchange(reduce.outer, row.inner)
        )

    cached_names: list[str] = []
    if cache_a:
        a_stem = getattr(a, "name", "a")
        a_loc_name = _fresh_name(f"{a_stem}_loc", taken)
        s = s.cache_local(a, at=reduce.outer, name=a_loc_name, pad=pad_tuple)
        cached_names.append(a_loc_name)
    if cache_b:
        b_stem = getattr(b, "name", "b")
        b_loc_name = _fresh_name(f"{b_stem}_loc", taken)
        s = s.cache_local(b, at=reduce.outer, name=b_loc_name, pad=pad_tuple)
        cached_names.append(b_loc_name)

    if acc_handle is not None:
        s = s.contract(acc_handle, memory="private")

    tag_map: dict[Any, str] = {
        col.outer: "g.0",
        row.outer: "g.1",
        col.inner: "l.0",
        row.inner: "l.1",
    }
    if batch is not None:
        tag_map[batch] = "g.2"

    for loc_name in cached_names:
        loc_handle = getattr(s, loc_name)
        axes = s.windows[loc_name].placement.names
        if len(axes) == 2:
            # Map the innermost (unit-stride) tile axis onto l.0 for coalescing.
            tag_map[getattr(loc_handle, axes[0])] = "l.1"
            tag_map[getattr(loc_handle, axes[1])] = "l.0"
        elif len(axes) == 1:
            tag_map[getattr(loc_handle, axes[0])] = "l.0"
        else:
            raise ValueError(
                f"tile_2d_local expected a 1D or 2D local tile for {loc_name}, "
                f"got axes {axes}"
            )

    return s.tag(tag_map)


def outer_product_tile(
    schedule: Schedule,
    *,
    row: Any,
    col: Any,
    reduce: Any,
    batch: Any = None,
    tile_m: int = 4,
    tile_n: int = 4,
    tile_k: int = 1,
    wg_m: int = 8,
    wg_n: int = 8,
    vec_width: int | None = None,
) -> Schedule:
    """Apply a verified, spill-free ``tile_m x tile_n`` outer-product register tile.

    Composes pure public :class:`~loopty.Schedule` steps for 2D or batched
    contractions ``C[[b,] m, n] = sum_k A[[b,] m, k] * B[[b,] k, n]`` on
    ``target="opencl"`` or ``target="cuda"``:

    1. Optionally splits the reduction axis ``reduce`` by ``tile_k`` (when
       ``tile_k > 1``) and unrolls the inner K-step (``"unr"``).
    2. Tiles ``(row, col)`` into ``(wg_m * tile_m, wg_n * tile_n)`` work-group
       blocks mapped onto ``(g.1, g.0[, g.2])``.
    3. Splits each work-group tile across ``(wg_m, wg_n)`` work-items mapped
       onto ``(l.1, l.0)`` with stride-1 coalesced ``l.0`` accesses, and tags
       each work-item's ``tile_m x tile_n`` micro-tile with ``"ilp"`` (and
       optional OpenCL ``"vec"`` width ``vec_width`` dividing ``tile_n``).
    4. Every private accumulator ``acc[0..tile_m*tile_n-1]`` is indexed by
       compile-time constants inside the ``reduce`` loop so each ``A`` load is
       reused ``tile_n`` times and each ``B`` load is reused ``tile_m`` times
       with zero dynamic private-array spills.
    """
    if schedule.target not in ("opencl", "cuda"):
        raise ValueError(
            "outer_product_tile requires target='opencl' or target='cuda', "
            f"got {schedule.target!r}"
        )
    for label, value in (
        ("tile_m", tile_m),
        ("tile_n", tile_n),
        ("tile_k", tile_k),
        ("wg_m", wg_m),
        ("wg_n", wg_n),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(
                f"outer_product_tile expects a positive integer for {label}, "
                f"got {value!r}"
            )
    for label, handle in (("row", row), ("col", col), ("reduce", reduce)):
        if not isinstance(handle, Handle):
            raise TypeError(
                f"outer_product_tile expects a loop handle for {label}, "
                f"got {type(handle).__name__}"
            )
    if batch is not None and not isinstance(batch, Handle):
        raise TypeError(
            f"outer_product_tile expects a loop handle for batch, "
            f"got {type(batch).__name__}"
        )
    if vec_width is not None:
        if type(vec_width) is not int or vec_width not in (2, 4, 8, 16):
            raise ValueError(
                "outer_product_tile expects vec_width in (2, 4, 8, 16) or None, "
                f"got {vec_width!r}"
            )
        if schedule.target != "opencl":
            raise ValueError(
                "outer_product_tile vec_width requires target='opencl'"
            )
        if tile_n % vec_width != 0:
            raise ValueError(
                f"outer_product_tile requires tile_n ({tile_n}) divisible by "
                f"vec_width ({vec_width})"
            )

    block_m = wg_m * tile_m
    block_n = wg_n * tile_n

    s = schedule.split(reduce, tile_k) if tile_k > 1 else schedule
    s = s.tile(row, col, block_m, block_n)

    tag_map: dict[Any, str] = {
        col.outer: "g.0",
        row.outer: "g.1",
    }
    if batch is not None:
        tag_map[batch] = "g.2"

    if tile_m > 1:
        s = s.split(row.inner, wg_m)
        tag_map[row.inner.outer] = "ilp"
        tag_map[row.inner.inner] = "l.1"
    else:
        tag_map[row.inner] = "l.1"

    if vec_width is not None:
        s = s.split(col.inner, vec_width)
        tag_map[col.inner.inner] = "vec"
        col_vecs = col.inner.outer
        if tile_n > vec_width:
            s = s.split(col_vecs, wg_n)
            tag_map[col_vecs.outer] = "ilp"
            tag_map[col_vecs.inner] = "l.0"
        else:
            tag_map[col_vecs] = "l.0"
    elif tile_n > 1:
        s = s.split(col.inner, wg_n)
        tag_map[col.inner.outer] = "ilp"
        tag_map[col.inner.inner] = "l.0"
    else:
        tag_map[col.inner] = "l.0"

    if tile_k > 1:
        tag_map[reduce.inner] = "unr"

    return s.tag(tag_map)
