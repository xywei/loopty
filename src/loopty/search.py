"""Search the term steps of a kernel per platform: the Pareto set of accuracy and wall.

The design idea. Whether a value is precomputed into a table or recomputed
where it is used, and whether a special function is read from a polynomial
table, are schedule steps (:meth:`loopty.schedule.Schedule.precompute`,
:meth:`~loopty.schedule.Schedule.tabulate`); which ones pay depends on the
machine, its special functions' cost against its memory's rate. So they are
searched, per platform, and every candidate is checked before it is timed::

    from loopty.search import search

    frontier = search(pairs, inputs=big, platform="avx2.json", within=1e-12,
                      tabulate={exp: (-30.0, 0.0)})
    print(frontier.table())
    print(frontier.best().recipe)

*The space.* The kernel as written, always. Each precompute of each
floating statement over one to three of its loops, its sums' binders and its
index arrays of ``Fin`` elements, whose parts exist and whose tables have
fewer cells than the parts have evaluations at the sizes of ``inputs``; the
same parts over the same domain are one candidate. Each tabulation of a
function ``tabulate=`` names, at degrees 6, 8, 10, 12 and 16, each with the
fewest power-of-two panels whose sampled bound meets ``within`` times the
function's scale on the domain, and the cheapest of them after each
precompute. A precompute whose axes begin with the statement's outermost
loop, fused into that loop and kept in a window of it (the middle between
every pair and nothing). Each recipe of ``schedules=``, a function of a
schedule, after the term steps.

*The gates, cheapest first.* Construction: a refused step drops its
candidate with the refusal. Proof: a refuted fact drops it; so does an exact
step's equality worth less than ``decided`` in the ledger
(:meth:`lanky.ledger.Ledger.support`, never the bare status), a tabulation
bound below ``tested`` or reaching no point, and an ``assumed`` fact the
kernel as written does not have. The compiled artifact
(:mod:`loopty.artifact`): ``refuted`` drops it, ``assumed`` passes, marked.
Accuracy: against the high-precision reference (:mod:`loopty.reference`) on
the accuracy inputs, the largest relative error above ``within`` drops it,
with its error. Then the wall.

*The wall.* On ``inputs``, each candidate's first call through the executor
kept apart (not a compile time: the gates before have usually built the
kernel), three untimed calls, then three rounds of seven timed calls
with the candidates shuffled in each round by a fixed seed
(:mod:`loopty.timing`); per candidate the median, the interquartile range
and the minimum. Two candidates are ordered only when their interquartile
ranges are disjoint; otherwise they tie. Where the kernel as written varies
by more than ten percent the whole run is marked noisy.

*The model* orders candidates and ranks no measured one: a predicted wall
from the platform's measured costs (:mod:`loopty.platform`), the larger of
the operations' time and the memory's. Where there are more than ``budget``
candidates it does decide which are measured, and the ones it leaves out are
listed by recipe; it is reported beside every measured wall with the rank
correlation of the two.

*The result* is a :class:`Frontier`: every measured point, the Pareto set of
error against wall, what was dropped at which gate and why, and for each
point the Python that rebuilds its schedule.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.egraphs import ContractionSearch, RewriteSearch

import numpy as np

__all__ = ["Dropped", "Frontier", "Point", "search", "spearman"]

#: The degrees a tabulation is tried at.
DEGREES = (6, 8, 10, 12, 16)

#: The most axes a precompute is tried over: a table per pair of elements
#: and per pair of their nodes has four.
MOST_AXES = 4

#: The coefficient of variation of the kernel as written above which a run is noisy.
NOISY = 0.10

#: The least relative difference of two medians that orders two candidates,
#: their interquartile ranges disjoint too. Within one process the ranges of
#: a few calls are tight, and they part at differences of a percent or two
#: that another run of the same build does not reproduce; inside this margin
#: two candidates tie, and a tie goes to the fewer steps.
MARGIN = 0.03


# {{{ results


@dataclass
class Point:
    """One candidate measured: its recipe, its error, its wall, its evidence."""

    recipe: str
    steps: tuple[str, ...]
    error: dict[str, Any]
    wall: dict[str, Any]
    first_call_s: float
    weakest: str
    artifact: str
    predicted_ns: float | None = None
    baseline: bool = False

    @property
    def median(self) -> float:
        return float(self.wall.get("median_ns", float("nan")))

    @property
    def iqr(self) -> tuple[float, float]:
        low, high = self.wall.get("iqr_ns", (float("nan"), float("nan")))
        return float(low), float(high)

    @property
    def max_error(self) -> float:
        return float(self.error.get("max", float("nan")))

    def to_json(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "steps": list(self.steps),
            "error": self.error,
            "wall": self.wall,
            "first_call_s": self.first_call_s,
            "weakest": self.weakest,
            "artifact": self.artifact,
            "predicted_ns": self.predicted_ns,
            "baseline": self.baseline,
        }


@dataclass
class Dropped:
    """A candidate a gate dropped, and why."""

    recipe: str
    gate: str
    reason: str
    error: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        out = {"recipe": self.recipe, "gate": self.gate, "reason": self.reason}
        if self.error is not None:
            out["error"] = self.error
        return out


def _faster(a: Point, b: Point) -> bool:
    """Whether ``a`` is faster than ``b``: ranges disjoint, medians apart.

    Apart by more than :data:`MARGIN` of ``b``'s.
    """
    from loopty.timing import disjoint

    return disjoint(a.iqr, b.iqr) and a.median < b.median * (1.0 - MARGIN)


def _no_slower(a: Point, b: Point) -> bool:
    return not _faster(b, a)


def dominated(point: Point, others: Sequence[Point]) -> bool:
    """Whether another point is no worse in error and no slower, and better in one."""
    for other in others:
        if other is point:
            continue
        if (
            other.max_error <= point.max_error
            and _no_slower(other, point)
            and (other.max_error < point.max_error or _faster(other, point))
        ):
            return True
    return False


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """The rank correlation of two sequences, ties given their mean rank."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda k: values[k])
        out = [0.0] * len(values)
        position = 0
        while position < len(order):
            end = position
            while (
                end + 1 < len(order)
                and values[order[end + 1]] == values[order[position]]
            ):
                end += 1
            mean = (position + end) / 2 + 1
            for k in range(position, end + 1):
                out[order[k]] = mean
            position = end + 1
        return out

    a, b = np.array(ranks(xs)), np.array(ranks(ys))
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


@dataclass
class Frontier:
    """What a search measured, dropped and left unmeasured, on one platform."""

    kernel: str
    platform: dict[str, Any]
    within: float
    points: list[Point] = field(default_factory=list)
    dropped: list[Dropped] = field(default_factory=list)
    unmeasured: list[dict[str, Any]] = field(default_factory=list)
    noisy: bool = False
    state: dict[str, Any] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)
    seed: int = 0
    reference: dict[str, Any] = field(default_factory=dict)

    @property
    def pareto(self) -> list[Point]:
        """The points no other point dominates, fastest first."""
        found = [point for point in self.points if not dominated(point, self.points)]
        return sorted(found, key=lambda point: point.median)

    @property
    def correlation(self) -> float | None:
        """The rank correlation of the predicted and the measured walls."""
        pairs = [
            (point.predicted_ns, point.median)
            for point in self.points
            if point.predicted_ns is not None and math.isfinite(point.median)
        ]
        if len(pairs) < 3:
            return None
        return spearman([p for p, _ in pairs], [m for _, m in pairs])

    def best(self, within: float | None = None) -> Point | None:
        """The fastest point within ``within`` (the search's by default).

        Two points whose ranges overlap, or whose medians are within
        :data:`MARGIN` of each other, tie, and of a tie the one with fewer
        steps is taken, the kernel as written first.
        """
        limit = self.within if within is None else within
        fit = [point for point in self.points if point.max_error <= limit]
        if not fit:
            return None
        best = min(fit, key=lambda point: point.median)
        tied = [point for point in fit if not _faster(best, point)]
        return min(
            tied, key=lambda point: (not point.baseline, len(point.steps), point.median)
        )

    def table(self) -> str:
        """The points as a Markdown table, fastest first, the Pareto set marked."""
        pareto = {id(point) for point in self.pareto}
        lines = [
            f"Platform {self.platform.get('label', '?')} "
            f"({str(self.platform.get('key', ''))[:19]}), within {self.within:g}"
            + (", noisy" if self.noisy else ""),
            "",
            "| | recipe | max error | p99 | bits | median | IQR | first call | "
            "weakest | artifact | predicted |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for point in sorted(self.points, key=lambda point: point.median):
            low, high = point.iqr
            predicted = (
                _seconds(point.predicted_ns) if point.predicted_ns is not None else ""
            )
            lines.append(
                f"| {'*' if id(point) in pareto else ''} | {_short(point.recipe)} | "
                f"{point.max_error:.2g} | {point.error.get('p99', float('nan')):.2g} | "
                f"{point.error.get('bits', float('nan')):.1f} | "
                f"{_seconds(point.median)} | {_seconds(low)} to {_seconds(high)} | "
                f"{point.first_call_s:.2f} s | {point.weakest} | {point.artifact} | "
                f"{predicted} |"
            )
        if self.dropped:
            lines.append("")
            lines.append("Dropped:")
            for drop in self.dropped:
                lines.append(f"- {_short(drop.recipe)} ({drop.gate}): {drop.reason}")
        if self.unmeasured:
            lines.append("")
            lines.append(
                f"Not measured (the model left them out under the budget): "
                f"{len(self.unmeasured)} candidates"
            )
            for left in self.unmeasured:
                predicted = left.get("predicted_ns")
                shown = _seconds(predicted) if predicted is not None else "?"
                lines.append(f"- {_short(left['recipe'])} (predicted {shown})")
        overhead = self.state.get("call_overhead_ns")
        if overhead is not None:
            lines.append("")
            lines.append(
                f"Each wall includes the executor's call overhead, about "
                f"{_seconds(overhead)} on this platform."
            )
        correlation = self.correlation
        if correlation is not None:
            lines.append("")
            lines.append(
                f"Rank correlation of predicted and measured: {correlation:.2f}"
            )
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        best = self.best()
        return {
            "kernel": self.kernel,
            "platform": self.platform,
            "within": self.within,
            "noisy": self.noisy,
            "sizes": self.sizes,
            "seed": self.seed,
            "state": self.state,
            "reference": self.reference,
            "points": [point.to_json() for point in self.points],
            "pareto": [point.recipe for point in self.pareto],
            "best": None if best is None else best.recipe,
            "dropped": [drop.to_json() for drop in self.dropped],
            "unmeasured": self.unmeasured,
            "correlation": self.correlation,
        }


def _short(text: str, most: int = 90) -> str:
    return text if len(text) <= most else text[: most - 3] + "..."


def _seconds(ns: float) -> str:
    if not math.isfinite(ns):
        return "?"
    if ns >= 1e9:
        return f"{ns / 1e9:.3g} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.3g} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.3g} us"
    return f"{ns:.3g} ns"


# }}}


# {{{ the candidates


@dataclass(eq=False)
class Candidate:
    """One way to schedule the kernel, built when it is asked for."""

    label: str
    build: Callable[[], Any]
    kind: str = "baseline"
    schedule: Any = None
    recipe: str = ""
    predicted_ns: float | None = None
    weakest: str = ""
    artifact: str = ""
    error: dict[str, Any] | None = None
    prepared: Any = None
    work: float | None = None


def _rank_alternatives(alternatives: Sequence[Candidate]) -> list[Candidate]:
    """Rank candidates after the source, which already has a reserved slot.

    When a rewrite was built, retain its unmodified recipe even if the model
    prefers several schedules of one table (#513). Then take the cheapest
    representative of each family in model order before filling spare slots.
    Stable sorting breaks ties by enumeration order, also used without a model.
    """

    def rank(c: Candidate) -> tuple[bool, float]:
        score = c.predicted_ns if c.predicted_ns is not None else c.work
        return score is None, score or 0.0

    ranked = sorted(alternatives, key=rank)
    plain = next((c for c in ranked if c.kind == "rewrite+baseline"), None)
    if plain is None:
        return ranked

    representatives = [plain]
    seen = set()
    rest = []
    for candidate in ranked:
        if candidate is plain:
            continue
        # Both expressions already have a slot. Let their loop-only casts
        # compete together so the first table can still fit in a small budget.
        family = candidate.kind.removeprefix("rewrite+").removesuffix("+cast")
        if family in seen:
            rest.append(candidate)
        else:
            seen.add(family)
            representatives.append(candidate)
    return representatives + rest


def recipe_of(schedule: Any) -> str:
    """The Python that rebuilds ``schedule``: ``Schedule(k).precompute(...)``."""
    from loopty.schedule import _call_text

    source = schedule.source
    name = getattr(source, "__name__", None) or schedule.term.name
    target = "" if schedule.target == "c" else f", target={schedule.target!r}"
    recipe = f"Schedule({name}{target})"
    kept = {item.name for change in schedule.rewrites for item in change.kept}
    for step in schedule._steps:
        method, args, _ = step
        if method == "split" and kept:
            # A retained loop lives on the rewritten schedule. Its printed
            # path starts with the kernel, which has no such temporary.
            loop, factor = args
            scope = loop.binder.scope if loop.binder is not None else ()
            if scope and scope[0] in kept:
                path = loop.path.split(".", 1)[1]
                recipe = (
                    f"(lambda plan: plan.split(plan.{path}, {factor}))({recipe})"
                )
                continue
        recipe += f".{_call_text(step)}"
    return recipe


def _floating(term: Any, stmt: Any) -> bool:
    from loopty.promotion import Promotion

    try:
        dtype = Promotion(term).types(stmt.expr)[1]
    except Exception:  # noqa: BLE001 - a statement of no known type is skipped
        return False
    return dtype is not None and np.dtype(dtype).kind in "fc"


def _index_arrays(term: Any, stmt: Any) -> list[str]:
    """The arrays of ``Fin`` elements nothing writes that ``stmt`` reads."""
    import pymbolic.primitives as prim
    from lanky.prelude import FinType

    from loopty.lower import walk
    from loopty.rewriting import _base
    from loopty.term import ArrType

    written = {other.assignee.array for other in term.stmts}
    params = dict(term.params)
    found = []
    for node in walk(stmt.expr):
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            name = node.aggregate.name
            typ = params.get(name)
            if (
                isinstance(typ, ArrType)
                and name not in written
                and isinstance(_base(typ.dtype), FinType)
                and name not in found
            ):
                found.append(name)
    return found


def _extent_value(extent: Any, sizes: Mapping[str, int]) -> int | None:
    from lanky.terms import evaluate

    try:
        return int(evaluate(extent, dict(sizes)))
    except Exception:  # noqa: BLE001 - an extent of an unknown size
        return None


def _evaluations(
    term: Any, stmt: Any, sizes: Mapping[str, int], *, include_sums: bool = True
) -> int | None:
    """About how many times ``stmt``'s summand is evaluated: its box times its sums'."""
    from loopty.rewriting import _bound_of, _extent
    from loopty.trace import reductions_in

    total = 1
    for iname in stmt.inames:
        extent = _extent(iname, stmt, term, {})
        value = None if extent is None else _extent_value(extent, sizes)
        if value is None:
            return None
        total *= value
    if not include_sums:
        return total
    for reduction in reductions_in(stmt.expr):
        for iname in reduction.inames:
            bound = _bound_of(reduction, iname)
            value = None if bound is None else _extent_value(bound, sizes)
            if value is None:
                return None
            total *= value
    return total


def _handles(schedule: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The loop handles by term name, and the array handles, of a schedule's kernel."""
    from loopty.handles import Array, Loop, binders_of

    index = schedule._handles
    loops = {}
    for binder in binders_of(schedule.term):
        loops.setdefault(binder.name, Loop(index, binder))
    arrays = {name: Array(index, (), name, name) for name in index.root_arrays}
    return loops, arrays


def precompute_options(
    base: Any, sizes: Mapping[str, int], most: int = MOST_AXES
) -> list[tuple[str, tuple[Any, ...], tuple[str, ...] | None, Any]]:
    """Each precompute worth trying: ``(array, over handles, names, a table key)``.

    The parts' tables have fewer cells than the parts have evaluations at
    ``sizes``; two options with the same parts over the same domain are
    one.
    """
    from loopty.precompute import (
        IllegalPrecompute,
        count_parts,
        fresh_names,
        precompute_term,
        table_cells,
    )
    from loopty.trace import reductions_in

    term = base.term
    loops, arrays = _handles(base)
    out = []
    seen: set[Any] = set()
    for stmt in term.stmts:
        array = stmt.assignee.array
        if array not in arrays or not _floating(term, stmt):
            continue
        if sum(1 for other in term.stmts if other.assignee.array == array) != 1:
            continue
        pool: list[tuple[str, Any, tuple[str, str, str, str]]] = []
        names = [*stmt.inames]
        for reduction in reductions_in(stmt.expr):
            names += [name for name in reduction.inames if name not in names]
        for name in names:
            handle = loops.get(name)
            if handle is None:
                continue
            pool.append(
                (name, handle, ("loop", name, handle.binder.binder, repr(handle)))
            )
        for name in _index_arrays(term, stmt):
            handle = arrays.get(name)
            if handle is None:
                continue
            pool.append((name, handle, ("array", name, name, repr(handle))))
        evaluations = _evaluations(term, stmt, sizes)
        for size in range(1, min(most, len(pool)) + 1):
            for chosen in itertools.combinations(pool, size):
                items = tuple(item for _name, _handle, item in chosen)
                try:
                    count = count_parts(term, array, items)
                except IllegalPrecompute:
                    continue
                if count == 0:
                    continue
                generated = (
                    None if count == 1 else fresh_names(term, f"{array}_t", count)
                )
                try:
                    done = precompute_term(
                        term, array, items, generated, "precompute(...)", array
                    )
                except IllegalPrecompute:
                    continue
                cells = sum(table_cells(table, sizes) or 0 for table in done.tables)
                if evaluations is not None and cells and cells >= evaluations:
                    continue
                key = (
                    array,
                    tuple(
                        sorted(
                            (repr(_key(table.part)), tuple(map(str, table.shape)))
                            for table in done.tables
                        )
                    ),
                )
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    (array, tuple(handle for _n, handle, _i in chosen), generated, key)
                )
    return out


def _key(expr: Any) -> Any:
    from loopty.hypotheses import structural_key

    return structural_key(expr)


def tabulate_options(
    base: Any,
    functions: Mapping[Any, tuple[float, float]],
    within: float,
    degrees: Sequence[int] = DEGREES,
) -> list[tuple[str, str, tuple[float, float], int, int, float]]:
    """Each tabulation to try: ``(array, function, domain, degree, panels, bound)``.

    The panels are the fewest power of two whose sampled bound, on the
    scalar function, meets ``within`` times the function's largest value
    on the domain; computed once per function, domain and degree, before
    any kernel is built.
    """

    from loopty.lower import allows_contraction
    from loopty.tabulate import (
        IllegalTabulate,
        coefficients,
        function_name,
        panels_within,
    )

    term = base.term
    contraction = allows_contraction(term)
    out = []
    for function, domain in functions.items():
        name = function_name(function)
        lo, hi = float(domain[0]), float(domain[1])
        probe = coefficients(name, lo, hi, 4, 16)
        scale = float(np.max(np.abs(probe.coefficients[:, 0]))) or 1.0
        arrays = _calling(term, name)
        for degree in degrees:
            try:
                table, bound = panels_within(
                    name, lo, hi, degree, within * scale, contraction
                )
            except IllegalTabulate:
                continue
            for array in arrays:
                out.append((array, name, (lo, hi), degree, table.panels, bound.claimed))
    return out


def _calling(term: Any, name: str) -> list[str]:
    """The arrays whose statement calls the function ``name``, sorted."""
    import pymbolic.primitives as prim

    from loopty.lower import walk

    return sorted(
        {
            stmt.assignee.array
            for stmt in term.stmts
            if any(
                isinstance(node, prim.Call)
                and isinstance(node.function, prim.Variable)
                and node.function.name == name
                for node in walk(stmt.expr)
            )
        }
    )


def _tabulate_where_called(
    schedule: Any,
    arrays: Mapping[str, Any],
    function: str,
    domain: tuple[float, float],
    degree: int,
    panels: int,
) -> Any:
    """``schedule`` with ``function`` tabulated in every statement that calls it.

    After a precompute the call is in the table's fill, not in the statement
    it was precomputed from, so the arrays are looked up in the schedule's
    term, and a table's handle is the schedule's own (``fast.G``).
    """
    from loopty.tabulate import IllegalTabulate

    found = _calling(schedule.term, function)
    if not found:
        raise IllegalTabulate(f"no statement calls {function} after the steps")
    for name in found:
        where = arrays[name] if name in arrays else getattr(schedule, name)
        schedule = schedule.tabulate(
            where, function, domain=domain, degree=degree, panels=panels
        )
    return schedule


def candidates(
    base: Any,
    *,
    sizes: Mapping[str, int],
    tabulate: Mapping[Any, tuple[float, float]] | None,
    within: float,
    schedules: Mapping[str, Callable[[Any], Any]] | None,
    precompute: bool = True,
    middle: bool = True,
    rewrite: RewriteSearch | ContractionSearch | None = None,
    cache: dict[Any, Any] | None = None,
) -> list[Candidate]:
    """The candidates of the space the module describes, the kernel as written first."""
    found: list[Candidate] = []
    _loops, arrays = _handles(base)

    def built(steps: Sequence[Callable[[Any], Any]]) -> Callable[[], Any]:
        def build() -> Any:
            schedule = base
            for step in steps:
                schedule = step(schedule)
            return schedule

        return build

    terms: list[tuple[str, str, list[Callable[[Any], Any]]]] = [
        ("baseline", "as written", [])
    ]
    options = precompute_options(base, sizes) if precompute else []
    for array, over, names, _key_ in options:
        name = names if names is None or len(names) > 1 else names[0]

        def step(schedule: Any, array=array, over=over, name=name) -> Any:
            return schedule.precompute(arrays[array], over=over, name=name)

        label = f"precompute {array} over {', '.join(repr(h) for h in over)}"
        terms.append(("precompute", label, [step]))
        if middle and over and _outermost(base, array, over):

            def fused(schedule: Any, array=array, over=over, name=name) -> Any:
                return _middle(
                    schedule.precompute(arrays[array], over=over, name=name),
                    array,
                    over,
                )

            terms.append(
                ("precompute+middle", label + ", per outer iteration", [fused])
            )
    tabs = tabulate_options(base, tabulate, within) if tabulate else []
    for array, function, domain, degree, panels, _bound in tabs:

        def tab(
            schedule: Any,
            array=array,
            function=function,
            domain=domain,
            degree=degree,
            panels=panels,
        ) -> Any:
            return schedule.tabulate(
                arrays[array], function, domain=domain, degree=degree, panels=panels
            )

        terms.append(
            (
                "tabulate",
                f"tabulate {function} in {array}, degree {degree}, {panels} panels",
                [tab],
            )
        )
    # the cheapest table of each function after each precompute
    cheapest: dict[tuple[str, str], tuple[Any, ...]] = {}
    for entry in tabs:
        array, function, _domain, degree, panels, _bound = entry
        cost = degree + 2 * math.log2(max(panels, 1))
        known = cheapest.get((array, function))
        if known is None or cost < known[0]:
            cheapest[(array, function)] = (cost, entry)
    for kind, label, steps in list(terms):
        if kind != "precompute":
            continue
        for _cost, entry in cheapest.values():
            array, function, domain, degree, panels, _bound = entry

            def tab(
                schedule: Any,
                function=function,
                domain=domain,
                degree=degree,
                panels=panels,
            ) -> Any:
                return _tabulate_where_called(
                    schedule, arrays, function, domain, degree, panels
                )

            terms.append(
                (
                    "precompute+tabulate",
                    f"{label}; tabulate {function}, degree {degree}, {panels} panels",
                    [*steps, tab],
                )
            )
    recipes = dict(schedules or {})
    for kind, label, steps in terms:
        found.append(Candidate(label, built(steps), kind))
        for name, recipe in recipes.items():
            found.append(
                Candidate(
                    f"{label}, then {name}", built([*steps, recipe]), f"{kind}+cast"
                )
            )
    if rewrite is not None:
        from loopty.egraphs import proposals

        variants = []
        for alternative in proposals(base, rewrite, cache=cache):
            # Discover storage choices on the new expression, before casts.
            extra = candidates(
                alternative,
                sizes=sizes,
                tabulate=tabulate,
                within=within,
                schedules=schedules,
                precompute=precompute,
                middle=middle,
            )
            for candidate in extra:
                candidate.kind = "rewrite+" + candidate.kind
                candidate.label = "rewrite, then " + candidate.label
            variants.extend(extra)
        # Preserve extraction order before any ranking. Storage choices
        # from all replayed expressions compete under the same budget.
        found[1:1] = [c for c in variants if "+cast" not in c.kind]
        found.extend(c for c in variants if "+cast" in c.kind)
    return found


def _outermost(base: Any, array: str, over: Sequence[Any]) -> bool:
    """Whether the first axis is the outermost loop of ``array``'s statement."""
    first = over[0]
    binder = getattr(first, "binder", None)
    if binder is None:
        return False
    for stmt in base.term.stmts:
        if stmt.assignee.array == array and stmt.inames:
            return stmt.inames[0] == binder.name
    return False


def _middle(schedule: Any, array: str, over: Sequence[Any]) -> Any:
    """A precompute's table filled per iteration of the outermost loop, in a window.

    The fill's outer loop is fused with the statement's, and the table is
    kept in the cells one iteration uses (:meth:`Schedule.fuse`,
    :meth:`Schedule.contract`).
    """
    precomputed = schedule.__dict__.get("_precomputes", ())[-1]
    (table,) = precomputed.tables
    handle = getattr(schedule, table.name)
    loop = getattr(handle, table.spelled[0])
    fused = schedule.fuse(loop, over[0])
    return fused.contract(getattr(fused, table.name))


# }}}


# {{{ the model


def _op_cost(node: Any, platform: Any) -> float:
    """The predicted nanoseconds of one evaluation of ``node``, operands included."""
    import pymbolic.primitives as prim

    from loopty.term import Reduction

    def ns(key: str, fallback: float) -> float:
        value = platform.ns(key) if platform is not None else None
        return fallback if value is None else value

    add, mul = ns("add.f64", 0.3), ns("mul.f64", 0.3)
    if isinstance(node, Reduction):
        return _op_cost(node.body, platform) + add
    if isinstance(node, prim.If):
        return add + _op_cost(node.condition, platform) + _op_cost(node.then, platform)
    if isinstance(node, prim.Sum):
        return add * (len(node.children) - 1) + sum(
            _op_cost(child, platform) for child in node.children
        )
    if isinstance(node, prim.Product):
        return mul * (len(node.children) - 1) + sum(
            _op_cost(child, platform) for child in node.children
        )
    if isinstance(node, prim.Quotient):
        return (
            ns("div.f64", 2.0)
            + _op_cost(node.numerator, platform)
            + _op_cost(node.denominator, platform)
        )
    if isinstance(node, prim.Power):
        exponent = node.exponent
        if isinstance(exponent, int) and 0 <= exponent <= 4:
            return mul * max(exponent - 1, 0) + _op_cost(node.base, platform)
        return ns("pow.f64", 15.0) + _op_cost(node.base, platform)
    if isinstance(node, prim.Call):
        name = getattr(node.function, "name", "")
        own = ns(f"{name}.f64", 20 * ns("fma.f64", 0.33))
        return own + sum(_op_cost(arg, platform) for arg in node.parameters)
    if isinstance(node, prim.Comparison):
        return add + _op_cost(node.left, platform) + _op_cost(node.right, platform)
    if isinstance(node, prim.LogicalAnd | prim.LogicalOr):
        return sum(_op_cost(child, platform) for child in node.children)
    return 0.0


def _reads(node: Any) -> list[str]:
    """The arrays one evaluation of ``node`` reads, once per distinct read.

    A conditional value evaluates its condition and one branch, and, as
    :func:`_op_cost` does, the first branch is the one counted: a
    tabulation's tree of panels reads its argument along one path, not
    once per panel. A read spelled twice (``d * d``) is loaded once, as
    the compiler loads it.
    """
    import pymbolic.primitives as prim

    from loopty.lower import _children

    out: list[str] = []
    seen: set[Any] = set()

    def visit(item: Any) -> None:
        if isinstance(item, prim.If):
            visit(item.condition)
            visit(item.then)
            return
        if isinstance(item, prim.Subscript) and isinstance(
            item.aggregate, prim.Variable
        ):
            key = _key(item)
            if key not in seen:
                seen.add(key)
                out.append(item.aggregate.name)
        for child in _children(item):
            visit(child)

    visit(node)
    return out


def _work(schedule: Any, sizes: Mapping[str, int]) -> float | None:
    """Relative work for comparing storage placements without a profile.

    Use the operation model's default weights in units of one addition.
    Count each distinct input load at that same weight and one store per
    statement instance. A table pays for its fill and every consumer read.
    Decline sums with ambiguous multiplicities instead of treating an
    entire expression as though it ran inside its innermost loop.
    """
    from loopty.term import Reduction
    from loopty.trace import reductions_in

    term = schedule.term
    total = 0.0
    for stmt in term.stmts:
        expr = stmt.expr
        sums = reductions_in(expr)
        if sums and (len(sums) != 1 or not isinstance(expr, Reduction)):
            return None
        count = _evaluations(term, stmt, sizes)
        if count is None:
            return None
        stores = count
        if sums:
            stores = _evaluations(term, stmt, sizes, include_sums=False)
            if stores is None:
                return None
        total += stores + count * (_op_cost(expr, None) / 0.3 + len(_reads(expr)))
    return total


def _resident_tables(
    schedule: Any, platform: Any, sizes: Mapping[str, int]
) -> dict[str, tuple[str, tuple[str, ...], int]]:
    """Precomputed tables whose combined footprint fits half the L1 data cache.

    Reserve the other half for competing streams, using the same half-cache
    point as the platform balance estimate. This is a source-order estimate.
    """
    from lanky.prelude import Real

    from loopty.precompute import table_cells

    tables = getattr(schedule, "precomputed", ())
    if not tables or schedule.target != "c":
        return {}
    caches = getattr(platform, "measured", {}).get("memory", {}).get("caches", ())
    capacity = min(
        (
            c["bytes"] // 2
            for c in caches
            if c.get("level") == 1
            and c.get("type") in ("Data", "Unified")
            and isinstance(c.get("bytes"), int)
        ),
        default=0,
    )
    remaining = capacity
    scans = {}
    for table in tables:
        cells = table_cells(table, sizes)
        if table.dtype != Real or cells is None or not 0 < 8 * cells <= remaining:
            return {}
        remaining -= 8 * cells
        if all(axis.kind != "index" for axis in table.axes):
            scans[table.name] = (table.reader, tuple(a.name for a in table.axes), cells)
    return scans


def predict(schedule: Any, platform: Any, sizes: Mapping[str, int]) -> float | None:
    """The predicted wall of ``schedule`` at ``sizes`` in nanoseconds, or ``None``.

    The larger of the operations' time and the memory's: each statement's
    instances (its box at ``sizes``) times one evaluation of its value, its
    sums' terms counted by their binders' extents; and the bytes it reads,
    a table at the gather rate for its footprint, ordinary arrays at the
    stream rate for the whole footprint. For small contiguous precomputes
    charge the first scan at the whole-footprint stream rate and subsequent
    scans at the table's stream rate, still charging every load.
    """
    from loopty.rewriting import _bound_of, _extent
    from loopty.trace import reductions_in

    if platform is None:
        return None
    term = schedule.term
    types = term.array_types
    footprint = 0.0
    for name, typ in types.items():
        cells = 1
        for axis in getattr(typ, "axes", ()):
            value = _extent_value(axis, sizes)
            if value is None:
                cells = 0
                break
            cells *= value
        footprint += 8.0 * cells
    temporaries = {name for name, _typ in term.temporaries}
    resident = _resident_tables(schedule, platform, sizes) if temporaries else {}
    stream = platform.stream_gbps(footprint)
    compute = 0.0
    memory = 0.0
    for stmt in term.stmts:
        instances = 1
        for iname in stmt.inames:
            extent = _extent(iname, stmt, term, {})
            if extent is None:
                typ = types.get(stmt.assignee.array)
                axes = getattr(typ, "axes", ())
                position = [
                    k
                    for k, index in enumerate(stmt.assignee.indices)
                    if getattr(index, "name", None) == iname
                ]
                extent = axes[position[0]] if position and axes else None
            value = None if extent is None else _extent_value(extent, sizes)
            if value is None:
                return None
            instances *= value
        sums = reductions_in(stmt.expr)
        terms = 1
        for reduction in sums:
            for iname in reduction.inames:
                bound = _bound_of(reduction, iname)
                value = None if bound is None else _extent_value(bound, sizes)
                if value is None:
                    return None
                terms *= value
        if sums:
            # the summand, once per term of the sums (nested ones counted
            # by their binders' extents, as a box)
            evaluations = instances * terms
            compute += evaluations * _op_cost(sums[0].body, platform)
        else:
            evaluations = instances
            compute += evaluations * _op_cost(stmt.expr, platform)
        # A proper suffix in storage order scans the entire table once
        # per outer instance. Skip guards and ambiguous reduction nests.
        loops = stmt.inames
        if len(sums) == 1 and sums[0].loop_domain is None and not sums[0].unnarrowed:
            loops = (*loops, *sums[0].inames)
        elif sums:
            loops = ()
        for name in _reads(stmt.expr):
            if name in resident and stream and stmt.guard is None:
                reader, axes, cells = resident[name]
                if (
                    stmt.id == reader
                    and len(axes) < len(loops)
                    and axes == loops[-len(axes) :]
                    and evaluations > cells
                ):
                    cached = platform.stream_gbps(8.0 * cells)
                    if cached:
                        memory += 8.0 * cells / stream
                        memory += 8.0 * (evaluations - cells) / cached
                        continue
            if name in temporaries:
                typ = types.get(name)
                cells = 1
                for axis in getattr(typ, "axes", ()):
                    cells *= _extent_value(axis, sizes) or 1
                rate = platform.gather_gbps(8.0 * cells) or stream
            else:
                rate = stream
            if rate:
                memory += 8.0 * evaluations / rate
    return max(compute, memory)


# }}}


# {{{ the gates


def _settle(fact: Any) -> Any:
    from loopty.precompute import _settled

    return _settled(fact)


def proof_gate(
    schedule: Any, baseline: Sequence[Any], *, minimum: str | None = None
) -> tuple[str | None, str, list[Any]]:
    """Why the ledger drops ``schedule`` or ``None``, its weakest status, its facts.

    ``baseline`` are the facts of the kernel as written, whose assumptions
    are not a candidate's own.
    """
    from lanky.ledger import STATUS_STRENGTH, Ledger, Status

    facts = [_settle(fact) for fact in schedule.facts()]
    if minimum is not None:
        from lanky.check import establish

        # Account for the cited claims, including their faithful readings.
        # Never upgrade a tested row simply because its claim was proved.
        # A claim a rewrite into= a program only cites is not one the row rests
        # on: nothing checks the program against it, so it is not support.
        known_ids = {fact.id for fact in facts}
        for change in getattr(schedule, "rewrites", ()):
            identities = [step.identity for step in change.steps]
            for identity in identities:
                claim = identity.theorem
                if claim.fact_id not in known_ids:
                    reading = claim.faithful_fact()
                    facts.extend((reading, establish(claim.fact(reading))))
                    known_ids.add(claim.fact_id)
        if minimum != "tested":
            facts = [
                establish(f) if f.kind == "rewrite" and f.status is Status.TESTED else f
                for f in facts
            ]
    ledger = Ledger(facts)
    known = {
        (fact.kind, fact.statement)
        for fact in baseline
        if fact.status is Status.ASSUMED
    }
    weakest = Status.CERTIFIED
    for fact in facts:
        if fact.status is Status.REFUTED:
            reason = fact.provenance.get("reason") or fact.statement
            return f"refuted: {reason}", "refuted", facts
    if minimum is not None:
        # A missing equality row cannot pass the minimum vacuously. Structural
        # rewrites may bundle several applications into a single row. Count
        # each citation only when the ledger also tracks its prerequisite.
        required = Counter(
            step.identity.fact_id
            for change in getattr(schedule, "rewrites", ())
            for step in change.steps
        )
        for fact in ledger:
            if fact.kind != "rewrite":
                continue
            cited = fact.provenance.get("theorems", (fact.provenance.get("theorem"),))
            required.subtract(name for name in cited if name in fact.rests_on)
        missing = list(required.elements())
        if missing:
            return (
                f"missing rewrite evidence for {', '.join(missing)}",
                "assumed",
                facts,
            )
    for fact in facts:
        own = fact.kind in ("rewrite", "tabulation-bound", "tabulation-table")
        if not own:
            continue
        support = ledger.support(fact)
        effective = support.effective
        if STATUS_STRENGTH[effective] < STATUS_STRENGTH[weakest]:
            weakest = effective
        if minimum is not None and fact.kind == "rewrite":
            if STATUS_STRENGTH[effective] < STATUS_STRENGTH[Status(minimum)]:
                reason = (
                    f"rewrite evidence {effective.value} below {minimum}: "
                    f"{fact.statement}"
                )
                if fact.status is not effective:
                    # Explain the ledger's verdict without changing it. A Lean
                    # proof may still rest on a tested Python annotation reading.
                    via = f" by {fact.decided_by}" if fact.decided_by else ""
                    reason += f" (rewrite {fact.status.value}{via}"
                    if support.under:
                        reason += f", unresolved prerequisite {support.under[0]}"
                    else:
                        pending = list(fact.rests_on)
                        seen = set()
                        while pending:
                            key = pending.pop()
                            if key in seen:
                                continue
                            seen.add(key)
                            prerequisite = ledger[key]
                            if prerequisite.status is effective:
                                reason += f", prerequisite {key} is {effective.value}"
                                break
                            pending.extend(prerequisite.rests_on)
                    reason += ")"
                return reason, effective.value, facts
        if fact.kind == "rewrite" and fact.id.startswith(("precompute:", "recompute:")):
            if STATUS_STRENGTH[effective] < STATUS_STRENGTH[Status.DECIDED]:
                return (
                    f"the equality of an exact step is worth {effective.value}, below "
                    f"decided: {fact.statement}",
                    effective.value,
                    facts,
                )
        if fact.kind == "tabulation-bound":
            reached = fact.provenance.get("goal_reached")
            if (
                STATUS_STRENGTH[fact.status] < STATUS_STRENGTH[Status.TESTED]
                or not reached
            ):
                return (
                    f"a tabulation bound is {fact.status.value} with "
                    f"{reached or 0} points reached: {fact.statement}",
                    fact.status.value,
                    facts,
                )
    new = [
        fact
        for fact in facts
        if fact.status is Status.ASSUMED and (fact.kind, fact.statement) not in known
    ]
    if new:
        listed = "; ".join(fact.statement for fact in new[:3])
        return f"assumed where the kernel as written is not: {listed}", "assumed", facts
    text = weakest.value if weakest is not Status.CERTIFIED else "-"
    return None, text, facts


def accuracy(schedule: Any, arguments: Mapping[str, Any], ref: Any) -> dict[str, Any]:
    """The largest error of ``schedule``'s compiled outputs against the reference."""
    from loopty.executor import LoopyExecutor, _copy
    from loopty.reference import relative_errors

    copies = {name: _copy(value) for name, value in arguments.items()}
    out = LoopyExecutor().run(schedule, **copies)
    worst: dict[str, Any] = {
        "max": 0.0,
        "p99": 0.0,
        "bits": 0.0,
        "compared": 0,
        "excluded": 0,
    }
    for name in ref.values:
        if name not in out:
            continue
        found = relative_errors(out[name], ref, name)
        worst["compared"] += found["compared"]
        worst["excluded"] += found["excluded"]
        for key in ("max", "p99", "bits"):
            value = found[key]
            if math.isnan(value):
                # no cell of this array compared
                continue
            worst[key] = max(worst[key], value)
    if worst["compared"] == 0:
        # nothing was compared, so nothing is known to be within anything
        worst["max"] = float("inf")
    return worst


# }}}


# {{{ the search


def _platform(platform: Any) -> Any:
    from loopty.platform import Platform

    if platform is None or isinstance(platform, Platform):
        return platform
    return Platform.load(platform)


def _schedule_of(source: Any) -> Any:
    from loopty.schedule import Schedule

    if isinstance(source, Schedule):
        return source
    return Schedule(source, target="c")


def search(
    source: Any,
    *,
    inputs: Mapping[str, Any] | None = None,
    accuracy_inputs: Mapping[str, Any] | None = None,
    platform: Any = None,
    within: float = 1e-12,
    tabulate: Mapping[Any, tuple[float, float]] | None = None,
    schedules: Mapping[str, Callable[[Any], Any]] | None = None,
    rewrite: RewriteSearch | ContractionSearch | None = None,
    minimum_rewrite: str | None = None,
    rank_by_work: bool = False,
    budget: int = 32,
    seed: int = 0,
    precompute: bool = True,
    middle: bool = True,
    artifact: bool = True,
    timing: Mapping[str, int] | None = None,
    clock: Callable[[], int] | None = None,
    cache: dict[Any, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Frontier:
    """The Pareto set of accuracy against wall of ``source``'s term steps, per platform.

    ``rewrite`` asks for a replayable alternative before storage and cast
    enumeration. ``minimum_rewrite`` filters effective rewrite evidence
    (tested, decided, proved, certified). It defaults to tested with a
    rewrite request. Accuracy and artifact checks remain separate. With
    a rewrite, the source and plain rewrite get the first two budget slots,
    then one candidate per family before further variants of those families.

    ``source`` is a kernel or a schedule whose steps so far are term steps.
    ``inputs`` are the arguments the wall is measured on (production
    sizes), and ``accuracy_inputs`` those the error is measured on, the
    schedule's example inputs (or its file's) by default, and ``inputs``
    where there are none. ``platform`` is a :class:`loopty.platform.Platform`
    or a path to one. Without one, enumeration order replaces model ranking
    within the budget unless ``rank_by_work=True`` requests an estimate of
    relative operations and loads. A supplied profile takes precedence.
    ``within`` is the relative error the
    application needs. ``tabulate`` maps functions to the argument range a
    table may cover; ``schedules`` names functions of a schedule, applied
    after the term steps. ``timing`` overrides the protocol, ``{"warmup": 3,
    "rounds": 3, "repeat": 7}``; ``clock`` is injectable for tests.
    Pass a process-local ``cache`` dictionary to reuse scalar derivation paths
    and C executors. Clear it to release them. Every search replays steps and
    checks evidence, artifacts and accuracy again on its own inputs.
    """
    from loopty.reference import reference
    from loopty.timing import examples_of, machine_state, prepare, timed

    if rewrite is not None and minimum_rewrite is None:
        minimum_rewrite = "tested"
    if minimum_rewrite not in (None, "tested", "decided", "proved", "certified"):
        raise ValueError("invalid minimum_rewrite evidence level")
    say = progress or (lambda _text: None)
    base = _schedule_of(source)
    found_platform = _platform(platform)
    protocol = {"warmup": 3, "rounds": 3, "repeat": 7, **dict(timing or {})}
    if accuracy_inputs is None:
        accuracy_inputs = examples_of(base)
    if inputs is None:
        inputs = accuracy_inputs
    if inputs is None or accuracy_inputs is None:
        raise ValueError(
            "search() measures on inputs: give inputs= (and accuracy_inputs=), or "
            "example inputs on the schedule or in its file"
        )
    from loopty.contract import resolve_sizes

    sizes = resolve_sizes(dict(base.term.params), inputs)
    frontier = Frontier(
        kernel=base.term.name,
        platform=(
            {"label": found_platform.label, "key": found_platform.key}
            if found_platform is not None
            else {"label": "none", "key": None}
        ),
        within=within,
        sizes={name: int(value) for name, value in sizes.items()},
        seed=seed,
    )
    say("enumerating the candidates")
    listed = candidates(
        base,
        sizes=sizes,
        tabulate=tabulate,
        within=within,
        schedules=schedules,
        precompute=precompute,
        middle=middle,
        rewrite=rewrite,
        cache=cache,
    )
    built: list[Candidate] = []
    for candidate in listed:
        try:
            schedule = candidate.build()
        except Exception as exc:  # noqa: BLE001 - a refused step drops its candidate
            frontier.dropped.append(
                Dropped(candidate.label, "construction", f"{type(exc).__name__}: {exc}")
            )
            continue
        candidate.schedule = schedule.example(**accuracy_inputs)
        candidate.recipe = recipe_of(schedule)
        candidate.predicted_ns = predict(schedule, found_platform, sizes)
        if rank_by_work and found_platform is None:
            candidate.work = _work(schedule, sizes)
        built.append(candidate)
    if not built or built[0].kind != "baseline":
        raise ValueError("the kernel as written could not be scheduled")
    baseline = built[0]
    if len(built) > budget:
        ranked = _rank_alternatives(built[1:])
        keep = ranked[: max(budget - 1, 0)]
        for candidate in ranked[max(budget - 1, 0) :]:
            frontier.unmeasured.append(
                {"recipe": candidate.recipe, "predicted_ns": candidate.predicted_ns}
            )
        built = [baseline, *keep]
    say("checking the ledgers")
    base_facts = [_settle(fact) for fact in baseline.schedule.facts()]
    passed: list[Candidate] = []
    for candidate in built:
        try:
            reason, weakest, _facts = proof_gate(
                candidate.schedule, base_facts, minimum=minimum_rewrite
            )
        except Exception as exc:  # noqa: BLE001 - a ledger that cannot be made drops
            reason, weakest = (
                f"the facts could not be made: {type(exc).__name__}: {exc}",
                "-",
            )
        candidate.weakest = weakest
        if reason is not None and (
            candidate is not baseline or minimum_rewrite is not None
        ):
            frontier.dropped.append(Dropped(candidate.recipe, "proof", reason))
            continue
        passed.append(candidate)
    if artifact:
        say("reading the compiled artifacts")
        kept = []
        for candidate in passed:
            try:
                fact, _assumption = candidate.schedule.artifact_facts(accuracy_inputs)
                status = fact.status.value
            except Exception as exc:  # noqa: BLE001 - an artifact not read is assumed
                status = "assumed"
                fact = None
                candidate.artifact = f"assumed ({type(exc).__name__})"
            else:
                candidate.artifact = status
            if status == "refuted" and (
                candidate is not baseline or minimum_rewrite is not None
            ):
                reason = fact.provenance.get("reason", fact.statement) if fact else ""
                frontier.dropped.append(Dropped(candidate.recipe, "artifact", reason))
                continue
            kept.append(candidate)
        passed = kept
    say("computing the reference")
    try:
        ref = reference(base.traced, accuracy_inputs)
    except Exception as exc:  # noqa: BLE001 - said in the frontier
        raise ValueError(
            f"the high-precision reference of {base.term.name} could not be "
            f"computed: {type(exc).__name__}: {exc}"
        ) from exc
    frontier.reference = {
        "evaluations": ref.evaluations,
        "unstable": ref.unstable,
        "binary64": list(ref.binary64),
    }
    # Only this call shares the accuracy inputs and their reference.
    errors: dict[Any, dict[str, Any]] = {}
    measured: list[Candidate] = []
    for candidate in passed:
        key = candidate.schedule.key
        try:
            if key not in errors:
                errors[key] = accuracy(candidate.schedule, accuracy_inputs, ref)
            error = errors[key]
        except Exception as exc:  # noqa: BLE001 - a run that fails drops
            frontier.dropped.append(
                Dropped(
                    candidate.recipe,
                    "accuracy",
                    f"the run failed: {type(exc).__name__}: {exc}",
                )
            )
            continue
        candidate.error = error
        if not (error["max"] <= within) and candidate is not baseline:
            frontier.dropped.append(
                Dropped(
                    candidate.recipe,
                    "accuracy",
                    f"largest relative error {error['max']:.3g} above {within:g}",
                    error,
                )
            )
            continue
        measured.append(candidate)
    say("timing the candidates")
    frontier.state["before"] = machine_state()
    if found_platform is not None:
        # the executor's Python call, measured by the platform; every wall
        # below includes it, and at small sizes it is most of the wall
        overhead = found_platform.measured.get("memory", {}).get("call_overhead_ns")
        if overhead is not None:
            frontier.state["call_overhead_ns"] = overhead
    calls = {}
    resets = {}
    for position, candidate in enumerate(measured):
        try:
            candidate.prepared = prepare(
                candidate.schedule,
                inputs,
                cache=cache,
                platform_key=frontier.platform["key"],
            )
        except Exception as exc:  # noqa: BLE001 - a build that fails drops
            frontier.dropped.append(
                Dropped(candidate.recipe, "wall", f"{type(exc).__name__}: {exc}")
            )
            continue
        calls[str(position)] = candidate.prepared
        resets[str(position)] = candidate.prepared.reset
    times = timed(
        calls,
        warmup=protocol["warmup"],
        rounds=protocol["rounds"],
        repeat=protocol["repeat"],
        seed=seed,
        resets=resets,
        **({"clock": clock} if clock is not None else {}),
    )
    frontier.state["after"] = machine_state()
    for position, candidate in enumerate(measured):
        timing_ = times.get(str(position))
        if timing_ is None:
            continue
        frontier.points.append(
            Point(
                recipe=candidate.recipe,
                steps=tuple(candidate.schedule.history),
                error=candidate.error or {},
                wall=timing_.to_json(),
                first_call_s=candidate.prepared.first_call_seconds,
                weakest=candidate.weakest,
                artifact=candidate.artifact or ("not read" if not artifact else ""),
                predicted_ns=candidate.predicted_ns,
                baseline=candidate is baseline,
            )
        )
        if candidate is baseline and timing_.variation > NOISY:
            frontier.noisy = True
    return frontier


# }}}


# {{{ comparing platforms


def compare(paths: Sequence[str]) -> str:
    """Each frontier's best recipe, one platform at a time, never in one table of times.

    Seconds measured on two platforms are not compared in one table; each
    file's table is printed on its own, with its best recipe.
    """
    out = []
    for path in paths:
        with open(path) as handle:
            data = json.load(handle)
        platform = data.get("platform", {})
        out.append(
            f"{platform.get('label', '?')} ({str(platform.get('key'))[:19]}): best "
            f"{data.get('best')}"
        )
    return "\n".join(out)


# }}}

# vim: foldmethod=marker
