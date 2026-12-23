"""The faithfulness fact: the traced term computes what the body computes."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import FinType, FnType, Refined
from lanky.terms import evaluate, free_variables

from loopty.ir.arr import Arr, LayoutError
from loopty.ir.interpret import CheckFailed, InterpretError, TooLarge, Touch, interpret
from loopty.ir.term import ArrType, Term, declared_layout
from loopty.ir.trace import TraceError
from loopty.verify.tolerance import disagreement, output_class

__all__ = [
    "KIND",
    "MAX_INSTANCES",
    "SAMPLES",
    "SEED",
    "SIZES",
    "Stopped",
    "Raised",
    "Collision",
    "Logged",
    "collision_fact",
    "collisions",
    "faithfulness_fact",
    "layout_fact",
    "no_term_fact",
    "postcondition_fact",
    "sample_arguments",
    "with_result",
]

#: The kind of the fact, as the ledger and its JSON name it.
KIND = "trace-faithful"

#: How many inputs are drawn from the declared types, besides the examples.
SAMPLES = 3

#: The seed of the draws. Sample ``k`` is drawn from ``default_rng((SEED, k))``,
#: so each one can be drawn again on its own from what the fact records.
SEED = 0

#: The half-open range every size is drawn from. At least 2, so that a loop
#: runs more than one iteration, which is where state carried from one
#: iteration to the next shows.
SIZES = (2, 5)

#: How many statement instances and reduction terms, together, one interpreted
#: run may have. The interpreter runs in Python, one instance at a time, and an
#: example input written for a benchmark is skipped rather than interpreted, or
#: run natively, for minutes.
MAX_INSTANCES = 200_000

#: What the statement of the fact says, for every kernel.
STATEMENT = "the traced term computes what the body computes"


class _NoSample(Exception):
    """A declared type this module cannot draw a value of."""


def faithfulness_fact(
    kernel: Any,
    term: Term,
    owner: str,
    where: str,
    *,
    module: str | None = None,
    line: int | None = None,
    observed: list[tuple[str, Any, dict[str, Any]]] | None = None,
    touched: list[Logged] | None = None,
    layouts: LayoutRuns | None = None,
) -> Fact:
    """The ``trace-faithful`` fact of one kernel, established by running it."""
    identifier = fact_id(KIND, owner, module=module, line=line)
    inputs: list[dict[str, Any]] = []

    def fact(status: Status, **provenance: Any) -> Fact:
        return Fact(
            id=identifier,
            kind=KIND,
            statement=STATEMENT,
            term=None,
            status=status,
            decided_by=None if status is Status.ASSUMED else "interpreter",
            provenance={
                "inputs": inputs,
                "seed": SEED,
                "samples": SAMPLES,
                **provenance,
            },
            where=where,
            owner=owner,
        )

    # The comparison is settled at the first input the term cannot be judged
    # on or differs at; the inputs after it still run natively when
    # ``observed`` is asked for, since the postcondition is tested on every
    # input, and a run past a disagreement can refute it.
    verdict: Fact | None = None
    try:
        for label, arguments, recorded in _inputs(kernel, term):
            if verdict is not None and observed is None and not layouts:
                break
            if isinstance(arguments, str):
                if verdict is None:
                    inputs.append({"input": label, "outcome": f"skipped: {arguments}"})
                continue
            after = failed = None
            if observed is not None:

                def after(
                    native: dict[str, Any], label: str = label, recorded: Any = recorded
                ) -> None:
                    observed.append((label, recorded, native))

                def failed(
                    error: Exception, label: str = label, recorded: Any = recorded
                ) -> None:
                    observed.append((label, recorded, Raised(error)))

            log: list[Touch] | None = [] if touched is not None else None
            outcome = _compare(kernel, term, label, arguments, after, failed, log,
                               layouts=layouts, recorded=recorded)
            if outcome is None and touched is not None and log is not None:
                touched.append(Logged(label, _sizes_of(term, arguments), log))
            if verdict is not None:
                continue
            if outcome is None:
                inputs.append({"input": label, "outcome": "agreed"})
                continue
            kind, detail = outcome
            if kind == "skipped":
                inputs.append({"input": label, "outcome": f"skipped: {detail}"})
                continue
            if kind == "unknown":
                verdict = fact(Status.ASSUMED, reason=detail)
                continue
            counterexample, reason = detail
            inputs.append({"input": label, "outcome": "differed"})
            extra = {"arguments": recorded} if recorded is not None else {}
            verdict = fact(
                Status.REFUTED, counterexample=counterexample, reason=reason, **extra
            )
    except Exception as exc:  # noqa: BLE001 - a fact, never a crash of the check
        if observed is not None:
            # The inputs after this one were never run: the postcondition is
            # not tested on what was collected so far alone.
            observed.append(
                ("the inputs left", None, Stopped(f"{type(exc).__name__}: {exc}"))
            )
        if verdict is None:
            return fact(
                Status.ASSUMED,
                reason=(
                    f"the comparison could not be made: {type(exc).__name__}: {exc}"
                ),
            )
    if verdict is not None:
        return verdict
    agreed = sum(entry["outcome"] == "agreed" for entry in inputs)
    if not agreed:
        skipped = "; ".join(f"{e['input']}: {e['outcome']}" for e in inputs)
        return fact(
            Status.ASSUMED,
            reason=f"no input ran natively, so nothing was compared ({skipped})",
        )
    return fact(Status.TESTED, compared=agreed)


def no_term_fact(
    owner: str,
    where: str,
    reason: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> Fact:
    """The ``trace-faithful`` fact of something with no term to compare."""
    return Fact(
        id=fact_id(KIND, owner, module=module, line=line),
        kind=KIND,
        statement=STATEMENT,
        term=None,
        status=Status.ASSUMED,
        provenance={"reason": reason},
        where=where,
        owner=owner,
    )


@dataclass(frozen=True)
class Raised:
    """In place of a run's arguments: the body raised ``error`` on the input."""

    error: Exception


@dataclass(frozen=True)
class Stopped:
    """In place of a run's arguments: the runs stopped here, and why."""

    reason: str


def postcondition_fact(
    kernel: Any,
    term: Term,
    observed: Sequence[tuple[str, Any, Mapping[str, Any]]],
    owner: str,
    where: str,
    *,
    module: str | None = None,
    line: int | None = None,
    at_class: bool = False,
) -> Fact:
    """A kernel's postcondition, tested against what its native runs left."""
    from lanky.terms import render

    from loopty.ir.contract import resolve_sizes
    from loopty.math import FUNCTIONS as MATH
    from loopty.verify.reals import statement, tolerance_words
    from loopty.verify.typing import AfterCall, postcondition_id

    post = term.post
    classes = _classes_of(post, term)
    inputs: list[dict[str, Any]] = []

    def fact(status: Status, **provenance: Any) -> Fact:
        return Fact(
            id=postcondition_id(owner, module=module, line=line),
            kind="postcondition",
            statement=statement(term, post),
            term=AfterCall(term.name, post),
            status=status,
            decided_by="native" if status is not Status.ASSUMED else None,
            provenance={
                "kernel": term.name,
                "classes": classes,
                "inputs": inputs,
                "seed": SEED,
                "samples": SAMPLES,
                **provenance,
            },
            where=where,
            owner=owner,
        )

    held = 0
    for label, recorded, arguments in observed:
        if isinstance(arguments, Raised):
            # The body refused the input: no run the contract let in.
            continue
        if isinstance(arguments, Stopped):
            inputs.append({"input": label, "outcome": f"not run: {arguments.reason}"})
            continue
        context: dict[str, Any] = dict(arguments)
        context.update(term.tables)
        arg_types = getattr(kernel, "arg_types", None)
        try:
            sizes = (
                resolve_sizes(arg_types, arguments)
                if arg_types is not None
                else _sizes_of(term, arguments)
            )
        except Exception:  # noqa: BLE001 - a size the claim names is missed below
            sizes = {}
        for name, value in sizes.items():
            context.setdefault(name, value)
        # A claim may call loopty.math's functions, as the body does.
        for name, function in MATH.items():
            context.setdefault(name, function)
        failure: str | None = None
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                failure = _at_class(post, context, term)
                holds = failure is None
        except Exception as exc:  # noqa: BLE001 - said in the provenance
            inputs.append(
                {
                    "input": label,
                    "outcome": f"not evaluated: {type(exc).__name__}: {exc}",
                }
            )
            continue
        if not holds:
            inputs.append({"input": label, "outcome": "false"})
            extra = {"arguments": recorded} if recorded is not None else {}
            said = f" ({failure})" if failure else tolerance_words(term, post)
            return fact(
                Status.REFUTED,
                counterexample={"input": label},
                reason=(
                    f"on {label}, the body run natively leaves {render(post)} "
                    f"false{said}, so {term.name} does not establish its "
                    "postcondition"
                ),
                **extra,
            )
        inputs.append({"input": label, "outcome": "held"})
        held += 1
    if not held:
        tried = "; ".join(f"{e['input']}: {e['outcome']}" for e in inputs)
        return fact(
            Status.ASSUMED,
            reason=(
                "no native run left anything to evaluate it at"
                + (f" ({tried})" if tried else "")
            ),
        )
    unevaluated = [e for e in inputs if e["outcome"] != "held"]
    if unevaluated:
        # A run after which the claim cannot be evaluated is one it says
        # nothing of: it reads a cell the run's arrays do not have, say,
        # which an empty input never reaches. Held after the others, it is
        # not borne out by every run, and a program would skip a check on it.
        tried = "; ".join(f"{e['input']}: {e['outcome']}" for e in unevaluated)
        return fact(
            Status.ASSUMED,
            compared=held,
            reason=(
                f"it held after {held} native run{'s' if held != 1 else ''}, and "
                f"could not be evaluated after the others ({tried})"
            ),
        )
    return fact(Status.TESTED, compared=held)


#: The name a comparison at a class is called under in a claim evaluated
#: point by point (:func:`_at_class`); no identifier of a program's starts so.
_NEAR = "__loopty_near__"


def _classes_of(post: Any, term: Term) -> dict[str, str]:
    """The class each equation of ``post`` is compared at, by its rendering."""
    from lanky.terms import render

    from loopty.verify.reals import _walk, comparison_class

    return {
        render(node): comparison_class(term, node)
        for node in _walk(post)
        if isinstance(node, prim.Comparison) and node.operator == "=="
    }


def _pointwise_claim(term: Term, prop: Any, context: Mapping[str, Any]) -> bool:
    """Evaluate numerical equalities at their class, including within a guard."""
    from lanky.terms import Call, LogicalNot, Var, truth_value

    from loopty.math import _mapped
    from loopty.verify.hypotheses import _names
    from loopty.verify.reals import _numbers, comparison_class

    numbers = _numbers(term)
    local = dict(context)

    def comparison(node):
        if not isinstance(node, prim.Comparison) or node.operator not in {"==", "!="}:
            return None
        if not (_names(node) & numbers):
            return None
        exactness = comparison_class(term, node) if node.operator == "==" else "exact"
        name = _NEAR + exactness
        local[name] = lambda left, right, kind=exactness: _near(left, right, kind)
        equal = Call(Var(name), (node.left, node.right))
        return equal if node.operator == "==" else LogicalNot(equal)

    judged = _mapped(prop, comparison)
    return truth_value(evaluate(judged, local), judged)


def _at_class(post: Any, context: Mapping[str, Any], term: Term) -> str | None:
    """Where ``post`` is false, each equation compared at its class; ``None`` where not.
    """
    from lanky.terms import Forall, conjuncts, render

    from loopty.verify.reals import comparison_class

    for part in conjuncts(post):
        binders, body, guard = (
            (part.binders, part.body, part.guard)
            if isinstance(part, Forall)
            else ((), part, None)
        )
        equality = isinstance(body, prim.Comparison) and body.operator == "=="
        exactness = comparison_class(term, body) if equality else "exact"
        if exactness == "exact":
            if not _pointwise_claim(term, part, context):
                return f"{render(part)} is false"
            continue
        try:
            if guard is not None:
                from loopty.verify.hypotheses import _names
                from loopty.verify.reals import _numbers

                if _names(guard) & _numbers(term):
                    raise _NotABox("a numerical guard is read point by point")
            failure = _in_a_box(binders, body, guard, context, exactness)
        except _NotABox:
            if not _pointwise_claim(term, part, context):
                return f"{render(body)} fails at a point, beyond the {exactness} class"
            continue
        if failure is not None:
            return failure
    return None


class _NotABox(Exception):
    """A conjunct whose points are not evaluated at once (:func:`_in_a_box`)."""


def _near(got: Any, want: Any, exactness: str) -> bool:
    """Whether two values agree at ``exactness``, as two runs' cells do."""
    got, want = np.asarray(got), np.asarray(want)
    dtype = np.result_type(got, want)
    if exactness == "exact":
        # Mathematical equality identifies the two signed zeros. A named
        # real cell also equals its own NaN; complex cells compare by part.
        left, right = got.astype(dtype), want.astype(dtype)
        parts = [(left.real, right.real)]
        if dtype.kind == "c":
            parts.append((left.imag, right.imag))
        return all(
            bool(np.all((a == b) | (np.isnan(a) & np.isnan(b)))) for a, b in parts
        )
    differ = disagreement(got.astype(dtype), want.astype(dtype), exactness)
    return not bool(differ.any())


def _in_a_box(
    binders: Sequence[tuple[Any, Any]],
    body: Any,
    guard: Any,
    context: Mapping[str, Any],
    exactness: str,
) -> str | None:
    """An equation at every point of its binders' box at once (see :func:`_at_class`).
    """
    from lanky.terms import render

    names = [var.name for var, _ in binders]
    extents = []
    for var, sort in binders:
        if not isinstance(sort, FinType):
            raise _NotABox(f"{var.name} is over {sort}")
        if set(free_variables(sort.bound)) & set(names):
            raise _NotABox(f"the bound of {var.name} names another binder")
        extents.append(max(int(evaluate(sort.bound, dict(context))), 0))
    count = int(np.prod(extents)) if extents else 1
    if count == 0:
        return None
    columns = np.indices(extents).reshape(len(extents), -1) if extents else []
    local = dict(context)
    for name, column in zip(names, columns, strict=True):
        local[name] = column
    try:
        mask = np.ones(count, dtype=bool)
        if guard is not None:
            held = np.asarray(evaluate(guard, local), dtype=bool)
            mask = np.broadcast_to(held, (count,))
        left = np.broadcast_to(np.asarray(evaluate(body.left, local)), (count,))
        right = np.broadcast_to(np.asarray(evaluate(body.right, local)), (count,))
    except Exception as exc:  # noqa: BLE001 - evaluated point by point instead
        raise _NotABox(f"{type(exc).__name__}: {exc}") from exc
    dtype = np.result_type(left, right)
    bad = disagreement(left.astype(dtype), right.astype(dtype), exactness) & mask
    if not bad.any():
        return None
    k = int(np.argmax(bad))
    at = ", ".join(f"{name}={int(column[k])}" for name, column in zip(names, columns))
    position = f"at {at}, " if at else ""
    return (
        f"{position}{render(body.left)} is {left[k].item()!r} and "
        f"{render(body.right)} is {right[k].item()!r}, further apart than the "
        f"{exactness} class allows"
    )


@dataclass
class LayoutRun:
    """The first broken state and number of observed writes for one input."""

    label: str
    arguments: Any
    writes: int = 0
    broken: str | None = None
    complete: bool = False
    observable: bool = True


class LayoutRuns:
    """Observe supported argument layouts by physical buffer on each native run."""

    def __init__(self, term: Term, facts: Sequence[Fact]) -> None:
        from loopty.verify.typing import _beyond_the_order, _rewritten_layouts

        self.term = term
        self.facts = [f for f in facts if f.kind == "layout" and f.term is None]
        self.runs: dict[str, list[LayoutRun]] = {f.id: [] for f in self.facts}
        self.testable = set()
        if not self.facts:
            return
        families = _rewritten_layouts(term)
        for fact in self.facts:
            counts = fact.provenance["counts"]
            offsets = term.offsets_of(counts)
            lengths = counts if counts in term.array_types else offsets
            if _beyond_the_order(term, lengths, offsets, families[counts]) is None:
                self.testable.add(fact.id)

    def __bool__(self) -> bool:
        return bool(self.facts)

    @contextmanager
    def during(self, arguments, label, recorded):
        from loopty.ir.trace import _native_write

        watchers = []
        for fact in self.facts:
            meta = fact.provenance
            counts, arrays, layout = meta["counts"], meta["arrays"], meta["layout"]
            if (
                any(name not in arguments for name in [*arrays, *layout])
                or not all(isinstance(arguments[a], Arr) and arguments[a].is_ragged
                           for a in arrays)
                or "deferred" in meta
            ):
                continue
            buffers = [_buffer(arguments[name]) for name in meta["written"]]
            if any(buffer is None for buffer in buffers):
                continue
            run = LayoutRun(label, recorded)
            self.runs[fact.id].append(run)
            watchers.append((run, counts, arrays, buffers))

        def observe(changed):
            for run, counts, arrays, buffers in watchers:
                if run.broken or not any(np.shares_memory(changed, b) for b in buffers):
                    continue
                run.writes += 1
                for array in arrays:
                    try:
                        broken = _broken_layout(self.term, counts, [array], arguments)
                    except (ValueError, IndexError, OverflowError, TypeError):
                        run.observable = False
                        break
                    if broken:
                        run.broken = broken
                        break

        token = _native_write.set(observe)
        try:
            yield
            for run, *_ in watchers:
                run.complete = True
        finally:
            _native_write.reset(token)


def layout_fact(
    term: Term,
    fact: Fact,
    observed: Sequence[tuple[str, Any, Any]],
    layouts: LayoutRuns | None = None,
) -> Fact:
    """A ``layout`` fact the typing rules left ``assumed``, tried on native runs."""
    if fact.status is not Status.ASSUMED or fact.term is not None:
        return fact
    provenance = fact.provenance
    arrays = list(provenance.get("arrays", ()))
    counts = provenance.get("counts")
    if not arrays or counts is None:
        return fact
    for label, recorded, arguments in observed:
        if isinstance(arguments, Stopped):
            continue
        if isinstance(arguments, Raised):
            error = arguments.error
            if not (isinstance(error, LayoutError) and error.array in arrays):
                continue
            why = (
                f"on {label}, the body run natively reads {error.array} through "
                f"the layout it has written, and {error}"
            )
        else:
            broken = _broken_layout(term, counts, arrays, arguments)
            if broken is None:
                continue
            why = f"on {label}, the body run natively leaves {broken}"
        extra = {"arguments": recorded} if recorded is not None else {}
        return fact.with_status(
            Status.REFUTED,
            decided_by="native",
            counterexample={"input": label},
            reason=f"{why}, so the rows do not stay inside the buffer and apart",
            **extra,
        )
    if layouts is not None:
        checked = []
        for run in layouts.runs.get(fact.id, ()):
            if run.broken:
                extra = {}
                if run.arguments is not None:
                    extra["arguments"] = run.arguments
                return fact.with_status(
                    Status.REFUTED, decided_by="native",
                    counterexample={"input": run.label, "write": run.writes},
                    reason=f"on {run.label}, after layout write {run.writes}, the body "
                           f"leaves {run.broken}, so the rows do not stay inside the "
                           "buffer and apart", **extra,
                )
            if run.complete and run.observable:
                checked.append({"input": run.label, "writes": run.writes})
        if (
            fact.id in layouts.testable
            and any(item["writes"] for item in checked)
            and all(run.observable for run in layouts.runs.get(fact.id, ()))
        ):
            return fact.with_status(
                Status.TESTED, decided_by="native", inputs=checked,
                reason="the rows stayed inside their buffers and apart after each "
                       "layout write on the recorded native inputs",
            )
    return fact


@dataclass(frozen=True)
class Logged:
    """The cells an interpreted run touched on one input (:func:`faithfulness_fact`)."""

    label: str
    sizes: dict[str, int]
    log: list[Touch]


@dataclass(frozen=True)
class Collision:
    """Two instances that touched one cell of an array on one input."""

    label: str
    sizes: dict[str, int]
    array: str
    cell: tuple[Any, ...]
    first: tuple[str, dict[str, int]]
    second: tuple[str, dict[str, int]]
    reads: tuple[str, ...] = ()
    relation: int = 0
    through: str = ""

    @property
    def instances(self) -> str:
        """``S1[c=0, j=1] and S1[c=1, j=2]``, as a witness records them."""
        return f"{_instance(*self.first)} and {_instance(*self.second)}"

    def named(self, term: Term) -> str:
        """The two instances as a message names them, by the statements' text."""
        from loopty.ir.handles import statement_names
        from loopty.ir.source import instances_text

        first, second = instances_text(
            statement_names(term), self.first, self.second
        )
        if second.startswith("the same statement at "):
            second = second.removeprefix("the same statement ")
        return f"{first} and {second}"

    @property
    def at(self) -> str:
        """The input and its sizes, ``example_inputs() (nc=2, nv=4)``."""
        if self.label.startswith("sample ") and self.label.endswith(")"):
            return self.label  # a drawn input's label has its sizes
        sizes = ", ".join(
            f"{name}={value}" for name, value in sorted(self.sizes.items())
        )
        return f"{self.label}" + (f" ({sizes})" if sizes else "")

    @property
    def cell_text(self) -> str:
        """``y[1]``."""
        return f"{self.array}[{', '.join(str(index) for index in self.cell)}]"

    @property
    def where(self) -> str:
        """``: cell[0, 1] = 1 and cell[1, 2] = 1``, or nothing."""
        values = f", where {' and '.join(self.reads)}" if self.reads else ""
        return values + (f", through {self.through}" if self.through else "")


def _instance(stmt_id: str, coords: Mapping[str, int]) -> str:
    return f"{stmt_id}[{', '.join(f'{k}={v}' for k, v in coords.items())}]"


def _sizes_of(term: Term, arguments: Mapping[str, Any]) -> dict[str, int]:
    """The sizes one input gives the term, or none where they cannot be read."""
    from loopty.ir.contract import resolve_sizes

    try:
        sizes = resolve_sizes(dict(term.params), arguments)
    except Exception:  # noqa: BLE001 - a witness is printed without them
        return {}
    return {
        name: int(value)
        for name, value in sizes.items()
        if isinstance(value, int | np.integer)
    }


def collisions(
    term: Term,
    logged: Logged,
    array: str,
    pairs: Any,
    limit: int | None = 10_000,
    only: Any = None,
) -> Iterator[Collision]:
    """Pairs of instances that touched one cell of ``array`` on one input."""
    by_stmt = {stmt.id: stmt for stmt in term.stmts}
    seen: dict[tuple[Any, ...], list[Touch]] = {}
    reads: dict[tuple[str, tuple[int, ...]], dict[tuple[str, tuple], Any]] | None
    reads = None
    count = 0
    for touch in logged.log:
        if touch.array != array or (only is not None and not only(touch)):
            continue
        count += 1
        if limit is not None and count > limit:
            return
        earlier = seen.setdefault(touch.cell, [])
        for first in earlier:
            if (first.stmt, first.coords) == (touch.stmt, touch.coords):
                continue
            if not pairs(first, touch):
                continue
            if reads is None:
                reads = _reads_by_instance(logged)
            yield Collision(
                label=logged.label,
                sizes=dict(logged.sizes),
                array=array,
                cell=touch.cell,
                first=(first.stmt, _coords(by_stmt, first)),
                second=(touch.stmt, _coords(by_stmt, touch)),
                reads=_subscript_reads(by_stmt, logged, (first, touch), reads),
            )
        earlier.append(touch)


def carried_collisions(term: Term, logged: Logged, dep: Any) -> Iterator[Collision]:
    """Follow a consumed temporary cell back to the instance that supplied it."""
    from lanky.terms import structurally_equal

    from loopty.ir.handles import statement_names
    from loopty.ir.source import instances_text

    carried = dep.carried_read
    if carried is None:
        return
    read_first = dep.kind == "war"
    reader, writer = (dep.source, dep.sink) if read_first else (dep.sink, dep.source)
    writer_indices = dep.sink_indices if read_first else dep.source_indices
    # A later store supplies the next version of a cell. Initialization or a
    # different store cannot license attributing a read to this producer.
    supplier: dict[tuple, Touch] = {}
    consumers: dict[tuple, dict[tuple, Touch]] = {}
    for touch in logged.log:
        if touch.array != dep.through:
            continue
        if touch.kind == "write":
            if touch.stmt == carried.producer:
                supplier[touch.cell] = touch
            else:
                supplier.pop(touch.cell, None)
        elif (
            touch.stmt == reader and touch.cell in supplier
            and structurally_equal(touch.indices, carried.reader_indices)
        ):
            storing = supplier[touch.cell]
            consumers.setdefault(storing.coords, {})[touch.coords, touch.cell] = touch
    if not consumers:
        return

    def producer_read(touch: Touch) -> bool:
        return (
            touch.kind == "read" and touch.stmt == carried.producer
            and touch.coords in consumers
            and structurally_equal(touch.indices, carried.producer_indices)
        )

    def writing(touch: Touch) -> bool:
        return (
            touch.kind == "write" and touch.stmt == writer
            and structurally_equal(touch.indices, writer_indices)
        )

    def wanted(first: Touch, second: Touch) -> bool:
        read, write = (first, second) if read_first else (second, first)
        return producer_read(read) and writing(write)

    stmts = {stmt.id: stmt for stmt in term.stmts}
    named = statement_names(term)
    for found in collisions(
        term, logged, dep.array, wanted, only=lambda t: producer_read(t) or writing(t),
    ):
        read = found.first if read_first else found.second
        write = found.second if read_first else found.first
        point = tuple(read[1][axis] for axis in stmts[carried.producer].inames)
        for touch in consumers[point].values():
            used = (reader, _coords(stmts, touch))
            if used == write:
                continue
            first, second = (used, write) if read_first else (write, used)
            cell = ", ".join(map(str, touch.cell))
            producer, = instances_text(named, read)
            yield dataclasses.replace(
                found, first=first, second=second,
                through=f"{dep.through}[{cell}] supplied by {producer}",
            )


def _coords(by_stmt: Mapping[str, Any], touch: Touch) -> dict[str, int]:
    stmt = by_stmt.get(touch.stmt)
    names = stmt.inames if stmt is not None else ()
    return dict(zip(names, (int(value) for value in touch.coords), strict=False))


def _reads_by_instance(
    logged: Logged,
) -> dict[tuple[str, tuple[int, ...]], dict[tuple[str, tuple], Any]]:
    """Every cell each instance read on one input, with what it held there."""
    out: dict[tuple[str, tuple[int, ...]], dict[tuple[str, tuple], Any]] = {}
    for entry in logged.log:
        if entry.kind == "read":
            cells = out.setdefault((entry.stmt, entry.coords), {})
            cells.setdefault((entry.array, entry.cell), entry.value)
    return out


def _subscript_reads(
    by_stmt: Mapping[str, Any],
    logged: Logged,
    touches: Sequence[Touch],
    reads: Mapping[tuple[str, tuple[int, ...]], Mapping[tuple[str, tuple], Any]],
) -> tuple[str, ...]:
    """What each instance's cell was reached through, ``cell[0, 1] = 1``."""
    from lanky.terms import evaluate as value_of

    from loopty.ir.trace import accesses_in

    out: list[str] = []
    for touch in touches:
        stmt = by_stmt.get(touch.stmt)
        if stmt is None:
            continue
        if touch.kind == "write":
            outer = [stmt.assignee]
        else:
            outer = [
                access
                for part in (stmt.expr, stmt.guard)
                if part is not None
                for access in accesses_in(part)
                if access.array == touch.array
            ]
        env = {**logged.sizes, **_coords(by_stmt, touch)}
        held = reads.get((touch.stmt, touch.coords), {})
        for access in outer:
            for inner in accesses_in(tuple(access.indices)):
                try:
                    cell = tuple(int(value_of(index, env)) for index in inner.indices)
                except Exception:  # noqa: BLE001 - a subscript not read back is left out
                    continue
                if (inner.array, cell) not in held:
                    continue
                text = (
                    f"{inner.array}[{', '.join(str(i) for i in cell)}] = "
                    f"{_python(held[inner.array, cell])}"
                )
                if text not in out:
                    out.append(text)
    return tuple(out)


def collision_fact(term: Term, fact: Fact, touched: Sequence[Logged]) -> Fact:
    """A disjoint-writes fact isl cannot decide, decided on the kernel's runs."""
    if fact.status is not Status.ASSUMED or not fact.provenance.get("native"):
        return fact
    stmt_id = fact.provenance["statement"]
    array = fact.provenance["array"]

    def written(touch: Touch) -> bool:
        return touch.kind == "write" and touch.stmt == stmt_id

    def writes_of_one(first: Touch, second: Touch) -> bool:
        return written(first) and written(second)

    tried: list[str] = []
    for logged in touched:
        # Every write of the statement is looked at: a scan cut short could
        # miss a later collision and read the input as tried. Each cell holds
        # one write until the first collision, so the scan is one pass.
        found = next(
            collisions(term, logged, array, writes_of_one, limit=None, only=written),
            None,
        )
        if found is None:
            tried.append(logged.label)
            continue
        return fact.with_status(
            Status.REFUTED,
            decided_by="native",
            witness=found.instances,
            counterexample={"input": found.label, **found.sizes},
            reason=(
                f"{found.named(term)} both write {found.cell_text} on {found.at}"
                f"{found.where}, so the later write overwrites the earlier one"
            ),
        )
    if not tried:
        return fact.with_status(
            Status.ASSUMED,
            reason=(
                f"{fact.provenance.get('reason', '')}, and no input ran natively"
            ),
        )
    # No ``reason``: on a tested fact lanky reads one as a pass on thin
    # evidence, and this one is a pass on every input that ran.
    provenance = {key: v for key, v in fact.provenance.items() if key != "reason"}
    return dataclasses.replace(
        fact,
        status=Status.TESTED,
        decided_by="native",
        provenance={
            **provenance,
            "inputs": tried,
            "detail": (
                f"no two instances of {_statement_named(term, stmt_id)} wrote one "
                f"cell of {array} on "
                + ", ".join(tried)
            ),
        },
    )


def _statement_named(term: Term, stmt_id: str) -> str:
    """A statement of ``term`` as a message names it (:class:`loopty.ir.source.Named`).
    """
    from loopty.ir.handles import statement_names

    return statement_names(term)(stmt_id)


def _broken_layout(
    term: Term, counts: str, arrays: Sequence[str], arguments: Mapping[str, Any]
) -> str | None:
    """How the rows of a family lie off their buffer or on one another, or ``None``."""
    first = arguments.get(arrays[0])
    if not isinstance(first, Arr) or not first.is_ragged:
        return None
    size = int(np.asarray(first.numpy()).size)
    offsets_name = term.offsets_of(counts)
    declared = arguments.get(offsets_name) if offsets_name is not None else None
    starts = (
        np.asarray(declared.numpy() if isinstance(declared, Arr) else declared)
        if declared is not None
        else np.asarray(first.offsets)
    ).reshape(-1)
    held = arguments.get(counts)
    rows = int(np.asarray(first.offsets).size) - 1
    if held is not None:
        cells = np.asarray(held.numpy() if isinstance(held, Arr) else held)
        lengths = [max(int(cells.reshape(-1)[q]), 0) for q in range(rows)]
    else:
        lengths = [max(int(starts[q + 1]) - int(starts[q]), 0) for q in range(rows)]
    laid = [
        (int(starts[q]), int(starts[q]) + lengths[q], q)
        for q in range(rows)
        if lengths[q] > 0
    ]
    for start, stop, q in laid:
        if start < 0 or stop > size:
            return (
                f"row {q} of {arrays[0]} at cells {start} to {stop} of a buffer of "
                f"{size}"
            )
    laid.sort()
    for (start, stop, q), (other, _end, p) in zip(laid, laid[1:], strict=False):
        if other < stop:
            return (
                f"rows {q} and {p} of {arrays[0]} on cell {other}, row {q} at cells "
                f"{start} to {stop} and row {p} from {other} on"
            )
    return None


# {{{ inputs


def _inputs(
    kernel: Any, term: Term
) -> Iterator[tuple[str, dict[str, Any] | str, dict[str, Any] | None]]:
    """``(label, arguments, record)`` for every input, examples first."""
    from loopty.cli import EXAMPLE_FUNCTION, select_inputs

    factory = getattr(kernel.fn, "__globals__", {}).get(EXAMPLE_FUNCTION)
    label = f"{EXAMPLE_FUNCTION}()"
    if callable(factory):
        try:
            everything = factory()
        except Exception as exc:  # noqa: BLE001 - the module's code, reported
            yield label, f"{label} raised {type(exc).__name__}: {exc}", None
        else:
            if not isinstance(everything, dict):
                yield label, f"{label} did not return a dictionary", None
            else:
                chosen = select_inputs(everything, kernel.__name__)
                if chosen is not None:
                    yield label, with_result(term, chosen), None
    for index in range(SAMPLES):
        try:
            arguments, sizes = sample_arguments(term, (SEED, index))
        except _NoSample as exc:
            yield f"sample {index + 1}", str(exc), None
            continue
        shown = ", ".join(f"{name}={value}" for name, value in sorted(sizes.items()))
        label = f"sample {index + 1}" + (f" ({shown})" if shown else "")
        yield label, arguments, _record(arguments)


def _record(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """A sampled input, written down for the provenance."""
    out: dict[str, Any] = {}
    for name, value in arguments.items():
        if isinstance(value, Arr) and value.domain is not None:
            out[name] = value.cells().tolist()
            out[f"{name} domain"] = repr(value.domain)
        elif isinstance(value, Arr):
            out[name] = value.numpy().tolist()
            if value.is_ragged:
                out[f"{name} offsets"] = value.offsets.tolist()
        elif isinstance(value, DrawnFunction):
            out[name] = value.values.tolist()
        else:
            out[name] = value
    return out


def sample_arguments(
    term: Term,
    seed: Any = SEED,
    given: Mapping[str, Any] | None = None,
    at: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Arguments for ``term`` drawn from its declared types, with their sizes.

    ``at`` holds sizes that are not drawn, by name.
    """
    rng = np.random.default_rng(seed)
    types = dict(term.params)
    names = drawn_size_names(term)
    held: dict[str, int] = dict(at or {})
    kept_types = {
        name: typ
        for name, typ in types.items()
        if name in (given or {})
        and isinstance(typ, ArrType)
        and typ.domain is None
        and not any(typ.ragged)
    }
    if kept_types:
        from loopty.ir.contract import resolve_sizes

        # every size an axis of a table taken as it is determines, a bare
        # Fin[n] or one solved from Fin[n + 1] or Fin[2 * n], as a call does
        held |= resolve_sizes(kept_types, {name: given[name] for name in kept_types})
    sizes = _drawn_sizes(term, names, held, rng)
    arguments: dict[str, Any] = {}
    ragged: list[tuple[str, ArrType]] = []
    for name, typ in term.params:
        if given is not None and name in given and isinstance(typ, ArrType):
            arguments[name] = _copy(given[name])
            continue
        if isinstance(typ, ArrType):
            if typ.domain is not None:
                needed = typ.domain.size_names()
                fixed = typ.domain.fixed({size: sizes[size] for size in needed})
                values = _draw(typ.dtype, (fixed.count,), sizes, rng)
                arguments[name] = Arr.from_cells(typ.domain, values, **fixed.sizes)
                continue
            if any(typ.ragged):
                ragged.append((name, typ))
                continue
            shape = tuple(_extent(axis, sizes) for axis in typ.axes)
            arguments[name] = Arr.from_numpy(_draw(typ.dtype, shape, sizes, rng))
        elif name in sizes:
            arguments[name] = sizes[name]
        elif isinstance(typ.base if isinstance(typ, Refined) else typ, FnType):
            arguments[name] = _drawn_function(typ, sizes, rng)
        else:
            arguments[name] = _draw(typ, (), sizes, rng).item()
    drawn_families: dict[str, np.ndarray] = {}
    for name, typ in ragged:
        if typ.ragged != (False, True):
            raise _NoSample(f"{name} is ragged below its second axis")
        counts_name = getattr(typ.axes[1], "name", None)
        counts = arguments.get(counts_name)
        if counts is None and counts_name is not None and counts_name not in types:
            nrows = _extent(typ.axes[0], sizes)
            lengths = drawn_families.get(counts_name)
            if lengths is None:
                lengths = rng.integers(0, 4, size=nrows, dtype=np.int64)
                drawn_families[counts_name] = lengths
        else:
            if not isinstance(counts, Arr) or counts.numpy().ndim != 1:
                raise _NoSample(f"the row lengths of {name} are not a drawn array")
            lengths = counts.numpy()
            if lengths.dtype.kind not in "iu" or np.any(lengths < 0):
                raise _NoSample(
                    f"the row lengths {counts_name} of {name} are negative"
                )
        values = _draw(typ.dtype, (int(lengths.sum()),), sizes, rng)
        arguments[name] = Arr.ragged(lengths, values=values)
    for name, (_counts, offsets) in declared_layout(
        term.params, term.offsets
    ).items():
        drawn = arguments.get(offsets) if offsets else None
        layout = arguments.get(name)
        if not isinstance(drawn, Arr) or not isinstance(layout, Arr):
            continue
        if drawn.numpy().shape == layout.offsets.shape:
            arguments[offsets] = Arr.from_numpy(
                layout.offsets.astype(drawn.dtype, copy=True)
            )
    ordered = {name: arguments[name] for name, _typ in term.params}
    return ordered, sizes


def drawn_size_names(term: Term) -> list[str]:
    """The sizes that :func:`sample_arguments` draws."""
    types = dict(term.params)
    return sorted((_size_names(term) - set(types)) | _integral_scalars(term))


def _drawn_sizes(
    term: Term, names: list[str], held: Mapping[str, int], rng: Any
) -> dict[str, int]:
    """A value for each size, drawn again until the kernel's conditions hold."""
    from loopty.ir.size_conditions import check_size_conditions

    low, high = SIZES
    fixed = not term.size_conditions or held.keys() >= set(names)
    for attempt in range(1 if fixed else 400):
        # Small sizes first: a condition such as n % 16 == 0 needs larger ones.
        top = high if attempt < 40 else 65
        sizes = {
            name: held[name] if name in held else int(rng.integers(low, top))
            for name in names
        }
        try:
            check_size_conditions(term.name, term.size_conditions, sizes)
        except ValueError:
            continue
        return sizes
    needed = " and ".join(c.text for c in term.size_conditions)
    raise _NoSample(f"no sizes from {low} to 64 were found with {needed}")


class DrawnFunction:
    """A function drawn for a parameter of a function sort: a table of values."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __call__(self, point: Any) -> Any:
        return self.values[int(point)]

    def __repr__(self) -> str:
        return f"<function of the table {self.values.tolist()}>"


def _drawn_function(sort: Any, sizes: Mapping[str, int], rng: Any) -> DrawnFunction:
    """A function of ``sort``, ``Fn[Fin[m], B]``, drawn as a table of ``m`` values."""
    base = sort.base if isinstance(sort, Refined) else sort
    domain = base.domain
    if not isinstance(domain, FinType):
        raise _NoSample(f"no way to draw a function over {domain}")
    shape = (_extent(domain.bound, sizes),)
    return DrawnFunction(_draw(base.codomain, shape, sizes, rng))


def with_result(term: Term, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """``arguments`` with a one-cell array for a rule's value, when it has none."""
    out = dict(arguments)
    if term.result is not None and term.result not in out:
        from loopty.ir.contract import native_storage

        typ = dict(term.params)[term.result]
        dtype = native_storage(typ.dtype) or np.dtype(np.float64)
        out[term.result] = Arr.from_numpy(np.zeros(1, dtype=dtype))
    return out


def _size_names(term: Term) -> set[str]:
    """Every name a shape or a sort of ``term`` mentions."""
    out = set(term.sizes)
    for _name, typ in term.params:
        sort = typ.dtype if isinstance(typ, ArrType) else typ
        base = sort.base if isinstance(sort, Refined) else sort
        if isinstance(base, FinType):
            out |= set(free_variables(base.bound))
        if isinstance(typ, ArrType):
            for axis in typ.shape_terms:
                out |= set(free_variables(axis))
    return out


def _integral_scalars(term: Term) -> set[str]:
    """The scalar parameters of an integral sort that a shape or a sort names."""
    from loopty.ir.contract import integral_sort

    named = _size_names(term)
    return {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and name in named and integral_sort(typ)
    }


def _extent(axis: Any, sizes: Mapping[str, int]) -> int:
    """The number of cells of one dense axis at the drawn sizes."""
    try:
        value = evaluate(axis, dict(sizes))
    except Exception as exc:  # noqa: BLE001 - reported as a sample not drawn
        raise _NoSample(f"the axis {axis} has no value at {dict(sizes)}") from exc
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise _NoSample(f"the axis {axis} is {value!r} at {dict(sizes)}")
    if value < 0:
        raise _NoSample(f"the axis {axis} is negative at {dict(sizes)}")
    return int(value)


def _draw(
    sort: Any, shape: tuple[int, ...], sizes: Mapping[str, int], rng: Any
) -> np.ndarray:
    """Values of one sort, of one shape; see :func:`sample_arguments`."""
    from loopty.ir.idx import Distinct

    base = sort.base if isinstance(sort, Refined) else sort
    if isinstance(base, FinType):
        bound = _extent(base.bound, sizes)
        if bound == 0:
            if int(np.prod(shape)) == 0:
                return np.zeros(shape, dtype=np.int64)
            raise _NoSample(f"{base} has no points at {dict(sizes)}")
        if isinstance(base, Distinct):
            count = int(np.prod(shape))
            if count > bound:
                raise _NoSample(f"{count} distinct cells cannot fit in {base}")
            return rng.choice(bound, size=shape, replace=False).astype(np.int64)
        return rng.integers(0, bound, size=shape, dtype=np.int64)
    name = getattr(base, "name", None)
    if name == "Nat":
        return rng.integers(0, 4, size=shape, dtype=np.int64)
    if name == "Int":
        return rng.integers(-3, 4, size=shape, dtype=np.int64)
    if name == "Bool":
        return rng.integers(0, 2, size=shape).astype(bool)
    if name == "Real":
        return rng.standard_normal(shape)
    if name == "Complex":
        pair = rng.standard_normal((*shape, 2))
        return pair[..., 0] + 1j * pair[..., 1]
    try:
        dtype = np.dtype(base)
    except TypeError as exc:
        raise _NoSample(f"no way to draw a value of the sort {base}") from exc
    if dtype.kind == "f":
        return rng.standard_normal(shape).astype(dtype)
    if dtype.kind == "c":
        pair = rng.standard_normal((*shape, 2))
        return (pair[..., 0] + 1j * pair[..., 1]).astype(dtype)
    if dtype.kind == "b":
        return rng.integers(0, 2, size=shape).astype(bool)
    if dtype.kind == "u":
        return rng.integers(0, 4, size=shape).astype(dtype)
    if dtype.kind == "i":
        return rng.integers(-3, 4, size=shape).astype(dtype)
    raise _NoSample(f"no way to draw a value of the sort {base}")


# }}}


# {{{ one comparison


def _copy(value: Any) -> Any:
    """A private copy of one argument, so that the two runs cannot see each other."""
    if isinstance(value, Arr):
        return value.copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _buffer(value: Any) -> np.ndarray | None:
    """The numpy buffer of an array argument, or ``None`` for a scalar."""
    if isinstance(value, Arr) and value.domain is not None:
        return value.cells()
    if isinstance(value, Arr):
        return value.numpy()
    if isinstance(value, np.ndarray):
        return value
    return None


def _python(value: Any) -> Any:
    """A numpy scalar as the Python number it is, for a message and for JSON."""
    return value.item() if isinstance(value, np.generic) else value


def _cell(name: str, value: Any, position: int) -> str:
    """``y[1, 0]``: the cell at a flat position of an argument."""
    from loopty.ir.contract import _cell_label

    return _cell_label(name, value, position)


def _compare(
    kernel: Any,
    term: Term,
    label: str,
    arguments: Mapping[str, Any],
    after: Any = None,
    failed: Any = None,
    log: list[Touch] | None = None,
    *, layouts: LayoutRuns | None = None, recorded: Any = None,
) -> tuple[str, Any] | None:
    """Run both meanings on one input; ``None`` when they agree."""
    native = {name: _copy(value) for name, value in arguments.items()}
    interpreted = {name: _copy(value) for name, value in arguments.items()}
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        failure: Exception | None = None
        try:
            interpret(term, interpreted, limit=MAX_INSTANCES, log=log)
        except TooLarge as exc:
            return "skipped", f"too large to interpret: {exc}"
        except Exception as exc:  # noqa: BLE001 - judged below, after the body
            failure = exc
        try:
            with layouts.during(native, label, recorded) if layouts else nullcontext():
                kernel(**native)
        except TraceError as exc:
            # Not an input the body refuses but a spelling it is refused for,
            # whatever the input: a guard such as ``~(i > 0)``, whose native
            # value is a bitwise integer where the trace recorded ``not``. So
            # it refutes whether or not the term ran, and says which.
            error = f"{type(exc).__name__}: {exc}"
            counterexample = {"input": label, "body raised": error}
            if failure is None:
                ran = "the traced term, interpreted, runs and "
            else:
                counterexample["term raised"] = (
                    f"{type(failure).__name__}: {failure}"
                )
                ran = ""
            return "differ", (
                counterexample,
                f"on {label} {ran}the body, run natively, is refused, so the "
                f"term is not what the body computes. {error}",
            )
        except Exception as exc:  # noqa: BLE001 - an input the body refuses
            if failed is not None:
                failed(exc)
            return "skipped", f"the body raised {type(exc).__name__}: {exc}"
    if after is not None:
        after(native)
    if isinstance(failure, CheckFailed):
        error = f"{type(failure).__name__}: {failure}"
        return "differ", (
            {"input": label, "term raised": error},
            f"on {label} the body runs, and the traced term, interpreted, "
            f"stops at a checked point the native run passes: {failure}",
        )
    if isinstance(failure, InterpretError):
        return "unknown", f"the term cannot be interpreted: {failure}"
    if isinstance(failure, IndexError | ArithmeticError):
        # What a program raises: a cell that is not there, a division by zero.
        # The body ran the same input without either.
        error = f"{type(failure).__name__}: {failure}"
        return "differ", (
            {"input": label, "term raised": error},
            f"on {label} the body runs and the traced term, interpreted, "
            f"raises {error}, so the term is not what the body computes",
        )
    if failure is not None:
        # The interpreter's own failure, not the term's.
        return "unknown", (
            f"the interpreter failed on {label}: {type(failure).__name__}: {failure}"
        )
    for name, typ in term.params:
        if not isinstance(typ, ArrType):
            continue
        want, got = _buffer(native[name]), _buffer(interpreted[name])
        if want is None or got is None:
            continue
        exactness = output_class(term, name)
        mask = disagreement(got, want, exactness).reshape(-1)
        if not mask.any():
            continue
        position = int(np.flatnonzero(mask)[0])
        cell = _cell(name, native[name], position)
        body = _python(want.reshape(-1)[position])
        traced = _python(got.reshape(-1)[position])
        how = (
            "bit for bit"
            if exactness == "exact"
            else f"at the tolerance of the {exactness} class"
        )
        return "differ", (
            {"input": label, "cell": cell, "body": body, "term": traced},
            f"on {label}, {cell} is {body!r} after the native run and "
            f"{traced!r} after the traced term, interpreted, and the two are "
            f"compared {how}. The term does not compute what the body computes: "
            "tracing runs the body once, at one generic point, so state the "
            "body keeps outside the arrays, or reaches in a way the trace does "
            "not follow, is seen at one iteration only.",
        )
    return None


# }}}
