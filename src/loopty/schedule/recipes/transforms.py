"""Reusable recipes composed of checked schedule steps."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty.backends.protocol import get_target_caps
from loopty.ir.handles import Handle
from loopty.schedule.recipes._common import check_int, check_ints

if TYPE_CHECKING:
    from loopty import Schedule
    from loopty.runtime.contracts import Trial
    from loopty.runtime.observations import Report, Result


Check = Callable[["Schedule", "Schedule"], "Result"]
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
    """Return a recipe applying steps left to right (empty means identity)."""

    def apply(schedule: Schedule) -> Schedule:
        for step in steps:
            schedule = _apply(step, schedule)
        return schedule

    return apply


def variants(
    base: Schedule,
    recipes: Mapping[str, Transform] | Iterable[tuple[str, Transform]],
) -> Iterator[tuple[str, Schedule]]:
    """Apply named recipes independently to base, yielding ``(name, schedule)``."""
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
    """Tile two independent output loops and tag their inner loops for ILP."""
    check_ints(
        (rows, cols), "register_tile expects positive integer rows and cols", lo=1
    )
    return schedule.tile(first, second, rows, cols).tag(
        {first.inner: "ilp", second.inner: "ilp"}
    )


def law[Result](
    left: Transform, right: Transform, *, by: Callable[[Schedule, Schedule], Result]
) -> Callable[[Schedule], Result]:
    """Compare two recipes on a common base using ``by``."""
    return lambda base: by(_apply(left, base), _apply(right, base))


def at[H: Handle](region: H, edit: Callable[[Schedule, H], Schedule]) -> Transform:
    """Bind a handle to a local edit, resolving against each input schedule."""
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
        from loopty.runtime.observations import compare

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
    """Attempt both orders and compare endpoints when both routes finish."""
    from loopty import IllegalCast
    from loopty.runtime.contracts import _trial
    from loopty.runtime.observations import compare
    from loopty.verify.rewriting import IllegalRewrite

    if not checks:
        raise ValueError("supply at least one comparison")
    refusals = (ValueError, IllegalCast, IllegalRewrite)
    a, b = compose(first), compose(second)
    forward = _trial(base, a, b, refusals)
    reverse = _trial(base, b, a, refusals)
    report = (
        compare(forward.result, reverse.result, **checks)
        if forward.result is not None and reverse.result is not None
        else None
    )
    return Interaction(forward, reverse, report)


def record(name: str, schedule: Schedule) -> dict:
    """Describe one named recipe's result as JSON-compatible observations."""
    from hashlib import sha256

    from loopty.backends.executor import emit_code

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
    """Reapply one trusted local recipe and compare the new observations."""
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
    """Fuse two loop prefixes, then compute a temporary at its reads."""
    return schedule.fuse(producer, consumer, shift=shift).substitute(inline)


def _fresh_name(stem: str, taken: set[str]) -> str:
    candidate, suffix = stem, 0
    while (
        not candidate.isidentifier()
        or candidate.startswith("_")
        or candidate in taken
    ):
        candidate = f"{stem}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _check_tile_handles(
    fn_name: str, row: Any, col: Any, reduce: Any, batch: Any
) -> None:
    for label, handle in (("row", row), ("col", col), ("reduce", reduce)):
        if not isinstance(handle, Handle):
            raise TypeError(
                f"{fn_name} expects a loop handle for {label}, "
                f"got {type(handle).__name__}"
            )
    if batch is not None and not isinstance(batch, Handle):
        raise TypeError(
            f"{fn_name} expects a loop handle for batch, got {type(batch).__name__}"
        )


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
    """Apply verified 2D ``__local`` K-tiled GEMM/reduction scheduling on OpenCL."""
    if not get_target_caps(schedule.target).requires_queue:
        raise ValueError(
            "tile_2d_local requires an OpenCL schedule (target='opencl')"
        )
    check_ints(
        (tile_m, tile_n, tile_k),
        "tile_2d_local expects positive integer tile_m, tile_n, and tile_k",
    )
    if type(pad) is int:
        check_int(pad, "tile_2d_local expects non-negative pad")
        pad_tuple = (0, pad)
    elif isinstance(pad, tuple | list) and len(pad) == 2:
        p0, p1 = check_ints(
            pad,
            "tile_2d_local expects pad to be a non-negative int or 2-tuple of ints",
            lo=0,
        )
        pad_tuple = (p0, p1)
    else:
        raise ValueError(
            "tile_2d_local expects pad to be a non-negative int or 2-tuple of ints"
        )
    _check_tile_handles("tile_2d_local", row, col, reduce, batch)

    cache_a, cache_b = bool(local_a and a is not None), bool(local_b and b is not None)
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
    acc_handle: Any = None
    if getattr(reduce, "sums", False):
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
    for enabled, arr, default_stem in ((cache_a, a, "a"), (cache_b, b, "b")):
        if enabled:
            loc_name = _fresh_name(f"{getattr(arr, 'name', default_stem)}_loc", taken)
            s = s.cache_local(arr, at=reduce.outer, name=loc_name, pad=pad_tuple)
            cached_names.append(loc_name)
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


def _split_ilp(
    s: Schedule, axis: Any, factor: int, wg: int, tag: str, tag_map: dict[Any, str]
) -> Schedule:
    if factor > 1:
        s = s.split(axis, wg)
        tag_map[axis.outer] = "ilp"
        tag_map[axis.inner] = tag
    else:
        tag_map[axis] = tag
    return s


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
    on_spill: str = "warn",
) -> Schedule:
    """Compute a ``tile_m x tile_n`` block of sums at once, in a thread's registers.

    A thread has 255 registers of 32 bits. A tile that needs more still computes the
    right numbers, but the compiler keeps the rest in memory, which is slow. So the
    number is estimated here, before anything is compiled: ``float64`` takes two
    registers and ``complex128`` takes four. ``on_spill`` says what happens to a tile
    that does not fit: ``"warn"`` about it, ``"refuse"`` it with a ``ValueError``, or
    ``"shrink"`` it to a tile that fits.

    The estimate is not a guarantee. ``enforce_contracts(s, [assert_zero_spills(
    ask_compiler=True)])`` reads what the compiler reports.
    """
    if on_spill not in ("warn", "refuse", "shrink"):
        raise ValueError(
            "outer_product_tile expects on_spill to be 'warn', 'refuse' or 'shrink', "
            f"got {on_spill!r}"
        )
    caps = get_target_caps(schedule.target)
    if not caps.is_gpu:
        raise ValueError(
            "outer_product_tile requires target='opencl' or target='cuda', "
            f"got {schedule.target!r}"
        )
    for label, value in (
        ("tile_m", tile_m), ("tile_n", tile_n), ("tile_k", tile_k),
        ("wg_m", wg_m), ("wg_n", wg_n),
    ):
        check_int(
            value,
            f"outer_product_tile expects a positive integer for {label}, got {value!r}",
            lo=1,
        )
    _check_tile_handles("outer_product_tile", row, col, reduce, batch)
    if vec_width is not None:
        if type(vec_width) is not int or vec_width not in (2, 4, 8, 16):
            raise ValueError(
                "outer_product_tile expects vec_width in (2, 4, 8, 16) or None, "
                f"got {vec_width!r}"
            )
        if not (caps.is_gpu and caps.supports_simd):
            raise ValueError("outer_product_tile vec_width requires target='opencl'")
        if tile_n % vec_width != 0:
            raise ValueError(
                f"outer_product_tile requires tile_n ({tile_n}) divisible by "
                f"vec_width ({vec_width})"
            )

    def build(m: int, n: int, k: int) -> Schedule:
        return _outer_product(
            schedule, row, col, reduce, batch, (m, n, k), (wg_m, wg_n), vec_width
        )

    tiles = [(tile_m, tile_n, tile_k)]
    s = build(*tiles[0])
    needed, available = _registers(s)
    if needed <= available:
        return s
    asked = needed
    while needed > available and (smaller := _smaller_tile(tiles[-1], vec_width)):
        tiles.append(smaller)
        fits = build(*smaller)
        needed, _ = _registers(fits)
    if on_spill == "shrink" and needed <= available:
        return fits
    m, n, k = tiles[-1]
    message = (
        f"a tile of {tile_m} x {tile_n}{f' x {tile_k}' * (tile_k > 1)} needs about "
        f"{asked} registers in each thread (an estimate), and a thread has "
        f"{available}. The compiler would keep the rest in memory, which is slow. "
    ) + (
        f"A tile that fits: tile_m={m}, tile_n={n}, tile_k={k} (about {needed})."
        + " on_spill='shrink' picks it for you." * (on_spill != "shrink")
        if needed <= available
        else "No smaller tile fits either: split the sum into kernels that read "
        "fewer arrays."
    )
    if on_spill != "warn":
        raise ValueError(f"outer_product_tile: {message}")
    from loopty.perf.cost_model import warn_of_performance

    warn_of_performance(f"outer_product_tile: {message}")
    return s


def _registers(s: Schedule) -> tuple[int, int]:
    """The estimate of the registers a thread needs, and how many it has."""
    from loopty.perf.cost_model import analyze_schedule

    report = analyze_schedule(s, device="generic_gpu")
    return report.estimated_registers_per_item, report.device.max_registers_per_item


def _smaller_tile(
    tile: tuple[int, int, int], vec_width: int | None
) -> tuple[int, int, int] | None:
    """The next tile to try, or None. Its sides divide those of ``tile``, so an array
    whose size is a multiple of the old tile is a multiple of the new one."""
    m, n, k = tile

    def part(size: int) -> int:
        return next((size // p for p in range(2, size + 1) if size % p == 0), 0)

    if k > 1:
        return m, n, part(k)
    if n >= m and n > 1 and part(n) % (vec_width or 1) == 0:
        return m, part(n), k
    if m > 1:
        return part(m), n, k
    if n > 1 and part(n) % (vec_width or 1) == 0:
        return m, part(n), k
    return None


def _outer_product(
    schedule: Schedule,
    row: Any,
    col: Any,
    reduce: Any,
    batch: Any,
    tile: tuple[int, int, int],
    wg: tuple[int, int],
    vec_width: int | None,
) -> Schedule:
    (tile_m, tile_n, tile_k), (wg_m, wg_n) = tile, wg
    s = schedule.split(reduce, tile_k) if tile_k > 1 else schedule
    s = s.tile(row, col, wg_m * tile_m, wg_n * tile_n)
    tag_map: dict[Any, str] = {col.outer: "g.0", row.outer: "g.1"}
    if batch is not None:
        tag_map[batch] = "g.2"
    s = _split_ilp(s, row.inner, tile_m, wg_m, "l.1", tag_map)
    if vec_width is not None:
        s = s.split(col.inner, vec_width)
        tag_map[col.inner.inner] = "vec"
        s = _split_ilp(s, col.inner.outer, tile_n // vec_width, wg_n, "l.0", tag_map)
    else:
        s = _split_ilp(s, col.inner, tile_n, wg_n, "l.0", tag_map)
    if tile_k > 1:
        tag_map[reduce.inner] = "unr"
    return s.tag(tag_map)
