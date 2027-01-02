"""Whether the result of a run is one that the kernel's tolerance allows.

:func:`judge_answer` runs the kernel on fractions, where nothing rounds. At a tie it
follows both answers. A returned cell is right where it is close enough to a value of
one of them. This is a check of one run, and no proof about the others.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import numpy as np

from loopty.ir.expr import (
    CALL_TYPES,
    COMPARISON_TYPES,
    VAR_TYPES,
    Cast,
    structural_value_key,
)
from loopty.ir.interpret.domains import InterpretError, TooLarge, _key
from loopty.ir.interpret.eval import _COMPARISONS
from loopty.ir.interpret.runner import _Run
from loopty.ir.term import ArrType, Reduction
from loopty.ir.trace import Masked
from loopty.verify.right_value import Judgement

__all__ = ["judge_answer"]

#: How many combinations of answers at ties one cell may have.
_MOST_ANSWERS = 256

Answers = dict[Any, Any]


class _NotFollowed(InterpretError):
    """A value that is no fraction, or too many answers."""


def judge_answer(
    kernel: Any,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
    *,
    limit: int = 100_000,
) -> Judgement:
    """Compare ``outputs`` with every answer that the tolerance of ``kernel`` allows.

    ``inputs`` are the arguments of the call, with the output arrays as they were
    before it. ``outputs`` has the arrays the run returned, by name. The verdict is
    ``"right"``, ``"wrong"``, or ``"unknown"`` with the reason. Each cell is judged
    on its own. A cell the kernel does not write has to hold what it held before::

        judge_answer(assign, {"x": x, "c": c, "best": zeros}, {"best": found})
    """
    from loopty.verify.tolerance_claim import _claimed

    source, _own = _claimed(kernel)
    if source is None:
        raise ValueError(
            "judge_answer() needs a kernel that states a tolerance, with "
            "@kernel(within=...) or @kernel(tie_margin=...)"
        )
    claim = source._tolerance
    first = source._origin if source._origin is not None else source
    term = (source if first.is_generic else first).term
    written = {stmt.assignee.array for stmt in term.stmts} & set(dict(term.params))
    if not outputs:
        raise ValueError("judge_answer() needs the arrays that the run returned")
    for name in outputs:
        if name not in written:
            raise ValueError(f"{term.name} writes {', '.join(written)}, not {name}")
    for name, (low, high) in claim.bounds.items():
        given = np.asarray(inputs[name])
        if not np.all((given >= low) & (given <= high)):
            return Judgement(
                "unknown",
                f"{name} has a number outside [{low:g}, {high:g}], and {term.name} "
                "claims nothing there",
            )
    try:
        run = _Exact(term, inputs, claim.tie_margin)
        run.run(limit)
    except TooLarge as why:
        return Judgement("unknown", f"the exact run was stopped: {why}")
    except (InterpretError, ArithmeticError) as why:
        return Judgement("unknown", f"the exact run says nothing: {why}")
    wrong, ties, judged = [], 0, 0
    for name, returned in outputs.items():
        found, before = np.asarray(returned), np.asarray(run.arrays[name])
        if found.shape != before.shape:
            return Judgement(
                "wrong", f"{name} has the shape {found.shape}, not {before.shape}"
            )
        for cell in np.ndindex(found.shape):
            got, held = found[cell], before[cell]
            if (name, cell) in run.cells:
                continue
            judged += 1
            if not (got == held or (got != got and held != held)):
                wrong.append(((name, cell), got.item(), [held.item()]))
        for (array, cell), worlds in run.cells.items():
            if array != name:
                continue
            allowed = [value for _answers, value in worlds]
            real = any(isinstance(value, Fraction) for value in allowed)
            if real and claim.within is None:
                return Judgement(
                    "unknown",
                    f"{term.name} does not say how close {name} has to be: state "
                    "within=",
                )
            judged += 1
            ties += len(set(allowed)) > 1
            slack = Fraction(claim.within) if real and claim.within else Fraction(0)
            got = found[cell]
            if not np.isfinite(got) or all(
                abs(Fraction(got.item()) - value) > slack for value in allowed
            ):
                wrong.append(((name, cell), got.item(), allowed))
    if wrong:
        (name, cell), got, allowed = wrong[0]
        at = f"{name}[{', '.join(map(str, cell))}]"
        right = " or ".join(f"{float(value):.6g}" for value in dict.fromkeys(allowed))
        return Judgement(
            "wrong",
            f"{at} is {got}, and the right answer is {right}. {len(wrong)} of "
            f"{judged} cells are wrong",
            tuple((place, value) for place, value, _allowed in wrong),
        )
    return Judgement(
        "right",
        f"all {judged} cells are answers that {term.name} allows"
        + (f". {ties} of them had more than one" if ties else ""),
    )


class _Exact(_Run):
    """The term on fractions. ``cells`` has each value of each cell, with the answers
    at ties that lead to it."""

    def __init__(
        self, term: Any, arguments: Mapping[str, Any], margin: float | None
    ) -> None:
        super().__init__(term, arguments)
        self.margin = None if margin is None else Fraction(margin)
        self.cells: dict[tuple[str, tuple[int, ...]], list[tuple[Answers, Any]]] = {}
        #: The answers given so far in this pass over a statement.
        self.answers: Answers = {}
        self.script: list[int] = []
        self.options: list[int] = []
        types = {**dict(term.params), **term.array_types}
        from loopty.ir.contract import native_storage

        self.real = {
            name for name, typ in types.items()
            if (held := native_storage(typ.dtype if isinstance(typ, ArrType) else typ))
            is not None and held.kind == "f"
        }

    # {{{ following both answers

    def pick(self, count: int) -> int:
        """One of ``count`` options. :meth:`instance` comes back for the others."""
        at = len(self.options)
        self.options.append(count)
        if at == len(self.script):
            self.script.append(0)
        return self.script[at]

    def answer(self, key: Any, allowed: list[Any]) -> Any:
        """The answer to one question, the same each time it is asked."""
        if len(allowed) == 1:
            return allowed[0]
        if key not in self.answers:
            self.answers[key] = allowed[self.pick(len(allowed))]
        return self.answers[key]

    def instance(self, member: Any) -> None:
        """One statement at one point, once for each way its ties can go."""
        if member.points is not None:
            if not member.points:
                return
        else:
            self.read_bounds(member, len(member.stmt.inames))
            if member.pending:
                raise _NotFollowed("a loop bound is not known")
            if member.space.is_empty():
                return
        stmt, point = member.stmt, {**member.read, **member.env}
        if stmt.kind == "evaluate":
            return
        array = self.arrays[stmt.assignee.array]
        found: dict[Any, list[tuple[Answers, Any]]] = {}
        self.script, more = [], True
        while more:
            self.spend()
            self.answers, self.options = {}, []
            cell = _key([self.index(i, point) for i in stmt.assignee.indices], array)
            cell = tuple(int(i) for i in (cell if isinstance(cell, tuple) else (cell,)))
            if stmt.guard is not None and not self.truth(stmt.guard, point):
                value = self.held(stmt.assignee.array, cell)
            else:
                value = self.value(stmt.expr, point)
                if stmt.assignee.array in self.real:
                    value = Fraction(value)
            found.setdefault(cell, []).append((dict(self.answers), value))
            if sum(map(len, found.values())) > _MOST_ANSWERS:
                raise _NotFollowed(f"{stmt.id} has more than {_MOST_ANSWERS} answers")
            # the next way: the last option that has another one after it
            self.script = self.script[: len(self.options)]
            while self.script and self.script[-1] + 1 == self.options[
                len(self.script) - 1
            ]:
                self.script.pop()
            if more := bool(self.script):
                self.script[-1] += 1
        if len(found) > 1:
            raise _NotFollowed(f"a tie decides which cell {stmt.id} writes")
        ((cell, worlds),) = found.items()
        # answers that lead to one value are no longer asked about
        if len({value for _answers, value in worlds}) == 1:
            worlds = [({}, worlds[0][1])]
        self.cells[stmt.assignee.array, cell] = worlds

    def held(self, name: str, cell: tuple[int, ...]) -> Any:
        """What a cell holds, given the answers so far."""
        worlds = self.cells.get((name, cell))
        if worlds is None:
            return self.fraction(self.arrays[name][cell])
        fitting = [
            (answers, value) for answers, value in worlds
            if all(self.answers.get(key, each) == each for key, each in answers.items())
        ]
        at = self.pick(len(fitting)) if len(fitting) > 1 else 0
        answers, value = fitting[at]
        self.answers.update(answers)
        return value

    # }}}

    # {{{ values

    @staticmethod
    def fraction(value: Any) -> Any:
        """A number as a fraction. Whole numbers and truth values stay as they are."""
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float):
            if not np.isfinite(value):
                raise _NotFollowed(f"{value} is no fraction")
            return Fraction(value)
        if isinstance(value, complex):
            raise _NotFollowed("a complex number is not followed")
        return value

    def read(self, array: str, indices: Any, env: Mapping[str, Any]) -> Any:
        if array not in self.arrays:
            raise InterpretError(f"{array} is subscripted and is not an array")
        cell = _key([self.index(i, env) for i in indices], self.arrays[array])
        cell = cell if isinstance(cell, tuple) else (cell,)
        return self.held(array, tuple(int(i) for i in cell))

    def value(self, node: Any, env: Mapping[str, Any]) -> Any:
        if isinstance(node, Reduction):
            return self.reduced(node, env)
        if isinstance(node, COMPARISON_TYPES):
            return self.compared(node, env)
        if isinstance(node, Cast):
            return self.converted(node.operand, np.dtype(node.dtype), env)
        return self.fraction(super().value(node, env))

    def converted(self, operand: Any, dtype: np.dtype, env: Mapping[str, Any]) -> Any:
        value = self.value(operand, env)
        if dtype.kind == "f":
            return Fraction(value)
        if isinstance(value, Fraction):
            raise _NotFollowed(f"a real number is cut to {dtype}")
        return value

    def asked(self, node: Any, env: Mapping[str, Any]) -> Any:
        """The name of a question: what is asked, in which iteration."""
        from loopty.ir.visitor import expr_vars

        names = expr_vars(node)
        at = tuple(sorted((k, int(v)) for k, v in env.items() if k in names))
        return structural_value_key(node), at

    def compared(self, node: Any, env: Mapping[str, Any]) -> bool:
        left, right = self.value(node.left, env), self.value(node.right, env)
        exact = bool(_COMPARISONS[node.operator](left, right))
        real = isinstance(left, Fraction) or isinstance(right, Fraction)
        if not real or self.margin is None or abs(left - right) > self.margin:
            return exact
        return self.answer((self.asked(node, env), left, right), [exact, not exact])

    def reduced(self, node: Reduction, env: Mapping[str, Any]) -> Any:
        known = {**self._known(), **env}
        body, condition = node.body, None
        if isinstance(body, Masked):
            body, condition = body.then, body.condition
        terms: list[tuple[int, Any]] = []
        for point in self.points(node.domain, known):
            self.spend()
            at = {**env, **point}
            if condition is None or self.truth(condition, at):
                terms.append((int(point[node.inames[0]]), self.value(body, at)))
        if node.op == "sum":
            return sum(value for _at, value in terms)
        if not terms:
            raise _NotFollowed(f"a {node.op} of nothing has no value")
        best = (min if node.op.endswith("min") else max)(value for _at, value in terms)
        if not node.op.startswith("arg"):
            return best
        exact = next(at for at, value in terms if value == best)
        if self.margin is None or not isinstance(best, Fraction):
            return exact
        return self.answer(
            (self.asked(node, env), best),
            [at for at, value in terms if abs(value - best) <= self.margin],
        )

    def call(self, node: Any, env: Mapping[str, Any]) -> Any:
        from loopty.ir.contract import CONVERSIONS

        assert isinstance(node, CALL_TYPES)
        name = node.function.name if isinstance(node.function, VAR_TYPES) else ""
        given = node.parameters
        if name == "cast":
            return self.converted(given[0], np.dtype(given[1].dtype), env)
        if name in CONVERSIONS:
            return self.converted(given[0], np.dtype(CONVERSIONS[name]), env)
        values = [self.value(each, env) for each in given]
        if name in ("abs", "fabs"):
            return abs(values[0])
        if name in ("fmin", "fmax"):
            return (min if name == "fmin" else max)(values)
        if name in ("pow", "ipow") and Fraction(values[1]).denominator == 1:
            return values[0] ** int(values[1])
        raise _NotFollowed(f"{name}() is not computed with fractions")

    # }}}
