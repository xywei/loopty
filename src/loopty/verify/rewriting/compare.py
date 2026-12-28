"""Compiled-vs-native numerical comparison rows and schedule example discovery."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from lanky.ledger import Fact, Status
from lanky.terms import init_args, render

from loopty.ir.expr import COMPARISON_TYPES, EXPR_NODE_TYPES

from .conditions import _fingerprint, _sizes_of, _values, condition_fact
from .equality import _data_conditions, _meets, _tables_at_hand, equality_facts
from .identities import COMPARED, CONDITION
from .rewrite import Rewritten
from .structural import hoisted_facts, structural_facts

#: The magnitudes the compared row draws the inputs at, beside the example's.
EXTREMES = (1e-170, 1e170)


#: How many inputs the compared row draws from the kernel's types, beside the example's.
DRAWS = 3


def _within_precision(
    arguments: Mapping[str, Any], factor: float, written: set[str]
) -> float:
    """``factor``, or, where the narrowest floating array read cannot hold it, the..."""
    widths = [
        np.finfo(array.dtype)
        for name, value in arguments.items()
        if name not in written
        and isinstance(array := _numpy_of(value), np.ndarray)
        and array.dtype.kind in "fc"
    ]
    if not widths:
        return factor
    narrowest = min(widths, key=lambda info: float(info.max))
    largest, tiny = float(narrowest.max), float(narrowest.tiny)
    if abs(factor) > largest:
        return largest**0.5
    if 0 < abs(factor) < tiny:
        return tiny**0.5
    return factor


def _numpy_of(value: Any) -> Any:
    """What ``value.numpy()`` returns, or ``None`` where it has no such method."""
    numpy = getattr(value, "numpy", None)
    return numpy() if callable(numpy) else None


def _scaled(
    arguments: Mapping[str, Any], factor: float, written: set[str]
) -> dict[str, Any]:
    """The arguments with every floating array the kernel reads scaled by ``factor``."""
    from loopty.ir.arr import Arr

    out: dict[str, Any] = {}
    for name, value in arguments.items():
        numpy = getattr(value, "numpy", None)
        array = numpy() if callable(numpy) else None
        if (
            name not in written
            and isinstance(array, np.ndarray)
            and array.dtype.kind in "fc"
            and getattr(value, "domain", None) is None
            and not getattr(value, "is_ragged", False)
        ):
            out[name] = Arr.from_numpy(array * factor)
        else:
            from loopty.verify.faithful import _copy

            out[name] = _copy(value)
    return out


def _measured(got: np.ndarray, want: np.ndarray) -> float:
    """The largest difference of finite cells, over the largest native value."""
    with np.errstate(all="ignore"):
        finite = np.isfinite(got) & np.isfinite(want)
        if not finite.any():
            return 0.0
        largest = float(np.max(np.abs(want[finite])))
        difference = float(np.max(np.abs(got[finite] - want[finite])))
    return difference / largest if largest else difference


def _runs(
    kernel: Any, schedule: Any, arguments: Mapping[str, Any]
) -> tuple[dict, dict]:
    """The native run and the compiled one, on copies of ``arguments``."""
    from loopty.backends.executor import LoopyExecutor
    from loopty.verify.faithful import _copy

    native = {name: _copy(value) for name, value in arguments.items()}
    compiled_args = {name: _copy(value) for name, value in arguments.items()}
    with np.errstate(all="ignore"):
        # an overflow at a magnitude extreme is what the row measures
        kernel(**native)
        compiled = LoopyExecutor().run(schedule, **compiled_args)
    want = {}
    for name in compiled:
        value = native.get(name)
        numpy = getattr(value, "numpy", None)
        array = np.asarray(numpy() if callable(numpy) else value)
        cells = getattr(value, "cells", None)
        if array.shape != np.shape(compiled[name]) and callable(cells):
            # an array over a domain comes back from the compiled run as its
            # points, in the domain's order, and natively as its box
            array = np.asarray(cells())
        want[name] = array
    return {name: np.asarray(value) for name, value in compiled.items()}, want


def _first_disagreement(
    got: np.ndarray, want: np.ndarray, exactness: str
) -> tuple[int, ...] | None:
    from loopty.verify.tolerance import disagreement

    differs = np.asarray(disagreement(got, want, exactness))
    if not differs.any():
        return None
    return tuple(int(k) for k in np.argwhere(differs)[0])


def compared_fact(
    rows: Any,
    arguments: Mapping[str, Any] | None,
    identifier: str,
    owner: str,
    where: str,
    name: str,
) -> Fact:
    """The compiled rewritten schedule against the native kernel, measured."""
    from loopty.backends.executor import exactness_of_output

    kernel = rows.kernel
    after = rows.schedule
    array = rows.rewritten.array
    base = f"the compiled {name} agrees with the native {owner} in {array}"

    def fact(status: Status, words: str, **provenance: Any) -> Fact:
        return Fact(
            id=identifier,
            kind=COMPARED,
            statement=words,
            term=None,
            status=status,
            decided_by=None if status is Status.ASSUMED else "run",
            provenance=provenance,
            where=where,
            owner=owner,
        )

    if arguments is None:
        return fact(
            Status.ASSUMED,
            f"{base}, on its example inputs",
            reason="no example inputs to run it on",
        )
    if not callable(kernel):
        return fact(Status.ASSUMED, base, reason="no native body to compare with")
    try:
        got, want = _runs(kernel, after, arguments)
    except Exception as exc:  # noqa: BLE001 - a row, never a crash of the check
        return fact(
            Status.ASSUMED,
            f"{base}, on its example inputs",
            reason=f"the runs could not be made: {type(exc).__name__}: {exc}",
        )
    from loopty.verify.tolerance import TOLERANCE, described

    outputs: dict[str, Any] = {}
    failures: list[str] = []
    for output in got:
        exactness = exactness_of_output(after.term, after, output)
        cell = _first_disagreement(got[output], want[output], exactness)
        measured = _measured(got[output], want[output])
        outputs[output] = {
            "exactness": exactness,
            "tolerance": TOLERANCE[exactness],
            "measured": measured,
            "agree": cell is None,
        }
        if cell is not None:
            failures.append(
                f"{output}{list(cell)} is {got[output][cell]} compiled and "
                f"{want[output][cell]} natively, beyond {exactness}"
            )
    exactness = outputs.get(array, {}).get("exactness", "approx")
    tolerance = TOLERANCE.get(exactness, 0.0)
    # measured beside the largest value, in words every machine prints
    # alike; the figure is the provenance's
    size = described(outputs.get(array, {}).get("measured", 0.0))
    shown = f" (measured {size})" if size else ""
    words = (
        f"{base} at {exactness}, within {tolerance:g} of each value{shown}, "
        "on its example inputs"
    )
    if failures:
        return fact(
            Status.REFUTED,
            words,
            outputs=outputs,
            reason="on the example inputs, " + "; ".join(failures),
        )
    notes: list[str] = []
    written = set(after.lowering.results)
    drawn = 0
    conditions = _data_conditions(match.conditions for match in rows.rewritten.matches)
    tables = _tables_at_hand(conditions, rows.rewritten.before, arguments)
    for seed in range(DRAWS):
        try:
            from loopty.verify.faithful import _NoSample, sample_arguments

            arguments_d, _sizes = sample_arguments(
                rows.rewritten.before, seed=seed, given=tables
            )
        except _NoSample:
            break
        if conditions and not _meets(conditions, rows.rewritten.before, arguments_d):
            # the theorems say nothing where their conditions fail
            continue
        try:
            got_d, want_d = _runs(kernel, after, arguments_d)
        except Exception:  # noqa: BLE001 - a draw the native body refuses is skipped
            continue
        drawn += 1
        for output in got_d:
            exactness = exactness_of_output(after.term, after, output)
            cell = _first_disagreement(got_d[output], want_d[output], exactness)
            if cell is not None:
                # a draw that meets the conditions is as good as the example
                # inputs: a disagreement there fails the row (Codex, #341)
                failures.append(
                    f"at the inputs drawn with seed {seed}, {output}{list(cell)} is "
                    f"{got_d[output][cell]} compiled and {want_d[output][cell]} "
                    f"natively, beyond {exactness}"
                )
    if drawn:
        words = words.replace(
            "on its example inputs", f"on its example inputs and {drawn} drawn ones"
        )
    if failures:
        return fact(Status.REFUTED, words, outputs=outputs, reason="; ".join(failures))
    for extreme in EXTREMES:
        factor = _within_precision(arguments, extreme, written)
        scaled = _scaled(arguments, factor, written)
        try:
            got_x, want_x = _runs(kernel, after, scaled)
        except Exception as exc:  # noqa: BLE001 - a note, never a failure
            notes.append(
                f"with the inputs scaled by {factor:g} the runs stop: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        for output in got_x:
            g, w = got_x[output], want_x[output]
            with np.errstate(all="ignore"):
                lost = np.isfinite(w) & ~np.isfinite(g)
            if lost.any():
                cell = tuple(int(k) for k in np.argwhere(lost)[0])
                notes.append(
                    f"with the inputs scaled by {factor:g}"
                    f"{rows.magnitude(scaled, cell)}, "
                    f"{output}{list(cell)} is {g[cell]} where the native run gives "
                    f"{w[cell]:.3g}"
                )
                continue
            exactness = exactness_of_output(after.term, after, output)
            cell = _first_disagreement(g, w, exactness)
            if cell is not None:
                notes.append(
                    f"with the inputs scaled by {factor:g}, {output}{list(cell)} is "
                    f"{g[cell]} compiled and {w[cell]} natively, beyond {exactness}"
                )
    if notes:
        words = f"{words}; note: " + "; ".join(notes)
    return fact(Status.TESTED, words, outputs=outputs, notes=notes, drawn=drawn)


class Rows:
    """The rows of one math step, made when they are first asked for."""

    def __init__(
        self,
        rewritten: Rewritten,
        schedule: Any,
        kernel: Any,
        where: str,
        identifier: Any,
        compared_id: str,
    ) -> None:
        self.rewritten = rewritten
        self.schedule = schedule
        self.kernel = kernel
        self.where = where
        self.identifier = identifier
        self.compared_id = compared_id
        self._made: dict[Any, tuple[Any, tuple[Fact, ...]]] = {}

    def magnitude(self, arguments: Mapping[str, Any], cell: tuple[int, ...]) -> str:
        """`` (|c[t] - y[s]| about 1e-170)``: a data condition's operand there."""
        from lanky.terms import evaluate

        for condition in self.rewritten.conditions:
            if condition.kind != "data":
                continue
            claim = condition.claim
            if not (isinstance(claim, COMPARISON_TYPES) and claim.operator == "!="):
                continue
            subject = claim.left
            stmt = self.rewritten.before.stmt(condition.stmt)
            env = _values(arguments)
            env.update(_sizes_of(self.rewritten.before, arguments))
            for name, value in zip(stmt.inames, cell, strict=False):
                env[name] = value
            for name, _bound in condition.over:
                env.setdefault(name, 0)
            try:
                value = abs(complex(evaluate(subject, env)))
            except Exception:  # noqa: BLE001 - the words are a courtesy
                return ""
            return f" (|{render(subject)}| about {value:.0e})"
        return ""

    def facts(self, schedule: Any) -> tuple[Fact, ...]:
        """The rows, on the schedule's example inputs, or else the file's."""
        arguments = _example_arguments(schedule, self.kernel)
        if arguments is None:
            if not hasattr(self, "_file"):
                self._file = _file_examples(self.kernel)
            arguments = self._file
        key = (id(arguments), _fingerprint(arguments)) if arguments is not None else 0
        cached = self._made.get(key)
        if cached is not None and cached[0] is arguments:
            return cached[1]
        made = self._make(schedule, arguments)
        # the arguments are kept with their rows, so that their id is not
        self._made[key] = (arguments, made)
        return made

    def _make(
        self, schedule: Any, arguments: Mapping[str, Any] | None
    ) -> tuple[Fact, ...]:
        rewritten = self.rewritten
        owner = rewritten.before.name
        text = f"rewrite({rewritten.array}, ...)"
        conditions = []
        for position, condition in enumerate(rewritten.conditions):
            conditions.append(
                (
                    condition_fact(
                        condition,
                        rewritten.before,
                        arguments,
                        self.identifier(f"{CONDITION}:{position}"),
                        owner,
                        self.where,
                        text,
                    ),
                    condition,
                )
            )
        data = [
            (fact.id, condition)
            for fact, condition in conditions
            if condition.kind != "index" or condition.read_equality
        ]
        if rewritten.tables:
            # sums of tables kept once: each theorem's step is a row, as with
            equal = [
                *equality_facts(
                    rewritten, owner, self.identifier, self.where, data, arguments
                ),
                *hoisted_facts(rewritten, owner, self.identifier, self.where),
            ]
        elif rewritten.kept or rewritten.into is not None:
            equal = structural_facts(
                rewritten,
                owner,
                self.identifier,
                self.where,
                [identifier_ for identifier_, _condition in data],
                arguments,
            )
        else:
            equal = equality_facts(
                rewritten, owner, self.identifier, self.where, data, arguments
            )
        exactness = Fact(
            id=self.identifier(f"exactness:{rewritten.array}"),
            kind="exactness",
            statement=(
                f"after {text}, {rewritten.array} is compared at approx (it was "
                f"{self.was})"
            ),
            term=None,
            status=Status.DECIDED,
            decided_by="type",
            provenance={"detail": f"exactness of {rewritten.array} after a math step"},
            where=self.where,
            owner=owner,
        )
        name = _schedule_name(self, self.kernel) or (
            f"{rewritten.before.name} after {text}"
        )
        compared = compared_fact(
            self,
            arguments,
            self.compared_id,
            owner,
            self.where,
            name,
        )
        notes = _cost_notes(rewritten)
        if notes:
            compared = compared.with_status(compared.status, cost=notes)
        return (
            *equal,
            *(fact for fact, _condition in conditions),
            exactness,
            compared,
        )

    @property
    def was(self) -> str:
        from loopty.verify.tolerance import output_class

        return output_class(self.rewritten.before, self.rewritten.array)


def _example_arguments(schedule: Any, kernel: Any) -> Mapping[str, Any] | None:
    """The example inputs of ``schedule``, or ``None`` when it was given none."""
    return getattr(schedule, "_examples", None)


def examples_of(schedule: Any) -> Mapping[str, Any] | None:
    """The example inputs of ``schedule``, or its file's ``example_inputs()``'s."""
    found = schedule.examples
    if found is not None:
        return found
    return _file_examples(schedule.source)


def _file_examples(kernel: Any) -> Mapping[str, Any] | None:
    """The kernel's inputs in its file's ``example_inputs()``, as ``loopty run``'s."""
    fn = getattr(kernel, "fn", None)
    maker = (getattr(fn, "__globals__", None) or {}).get("example_inputs")
    if not callable(maker):
        return None
    try:
        inputs = maker()
    except Exception:  # noqa: BLE001 - a file whose inputs raise gives none
        return None
    if not isinstance(inputs, Mapping):
        return None
    found = inputs.get(getattr(kernel, "__name__", None))
    return found if isinstance(found, Mapping) else None


def _schedule_name(rows: Rows, kernel: Any) -> str | None:
    """The name the file binds the schedule the math step left to, if any."""
    fn = getattr(kernel, "fn", None)
    globals_ = getattr(fn, "__globals__", None) or {}
    for name, value in list(globals_.items()):
        steps = getattr(value, "_rewrites", None)
        if (
            not name.startswith("_")
            and steps
            and steps[-1] is rows
            and getattr(value, "_steps", ((None,),))[-1][0]
            in ("rewrite", "split", "running", "offset")
        ):
            return name
    return None


def _cost_notes(rewritten: Rewritten) -> list[str]:
    """What a rewrite that nests sums and stores none costs each cell, and the fix."""
    from loopty.ir.term import Reduction as Kernels

    notes = []
    for match in rewritten.matches:
        depth = _nesting(match.new, Kernels)
        if depth > 1:
            notes.append(
                f"{match.identity.name} nests {depth} sums in what "
                f"{rewritten.array} stores and stores none, so each cell still "
                f"adds every term of them; keep=(...) stores the inner sums"
            )
            break
    return notes


def _nesting(expr: Any, kind: type) -> int:
    if isinstance(expr, kind):
        return 1 + _nesting(expr.body, kind)
    if isinstance(expr, EXPR_NODE_TYPES):
        return max((_nesting(arg, kind) for arg in init_args(expr)), default=0)
    if isinstance(expr, tuple):
        return max((_nesting(item, kind) for item in expr), default=0)
    return 0
