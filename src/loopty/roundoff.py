"""Forward error bounds for bounded, straight-line binary64 postconditions.

For round-to-nearest with gradual underflow, the absolute rounding error of
a finite result of magnitude at most M is at most 2**-53 M + 2**-1075.
Each operation introduces an independent error in this interval. Using
separate errors weakens the theorem and covers either tie. All bounds and
the coefficients of the resulting affine form are exact rationals.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status
from lanky.prelude import Real
from lanky.terms import Abs, Comparison, Var, conjuncts, init_args, render

from loopty.contract import native_storage
from loopty.hypotheses import structural_key
from loopty.obligations import Claim, _lanky_obligations, _split_guard
from loopty.reals import _cell_value, _cells, _Unstated, comparison_class
from loopty.term import ArrType, Term
from loopty.tolerance import TOLERANCE, TOLERANCE_FLOOR
from loopty.typing import AfterCall

_MAX = Fraction.from_float(float(np.finfo(np.float64).max))
_U = Fraction(1, 2**53)
_ETA = Fraction(1, 2**1075)

_Form = dict[str, Fraction]


def _literal(value: Any) -> Fraction:
    if type(value) not in (int, float, np.float64) or not math.isfinite(value):
        raise _Unstated("not a finite binary64 literal")
    result = Fraction(value)
    if result != float(result):
        raise _Unstated("literal is not exactly representable in binary64")
    return result


def _binary64_operand(operand: Any, params: dict[str, Any]) -> str | None:
    """A binary64 scalar or a statically in-bounds binary64 cell."""
    if isinstance(operand, prim.Subscript):
        name = getattr(operand.aggregate, "name", None)
        typ = params.get(name)
        if not isinstance(typ, ArrType) or len(operand.index_tuple) != len(typ.axes):
            return None
        if not all(
            type(i) is int and type(extent) is int and 0 <= i < extent
            for i, extent in zip(operand.index_tuple, typ.axes, strict=True)
        ):
            return None
        sort = typ.dtype
    elif isinstance(operand, prim.Variable):
        name = operand.name
        sort = params.get(name)
        if sort is None or isinstance(sort, ArrType):
            return None
    else:
        return None
    return name if native_storage(sort) == np.float64 else None


def _binary64_literals(node: Any) -> bool:
    if isinstance(node, prim.ExpressionNode):
        return all(_binary64_literals(arg) for arg in init_args(node))
    if isinstance(node, tuple):
        return all(_binary64_literals(item) for item in node)
    return not isinstance(node, np.generic) or type(node) is np.float64


def _plus(a: _Form, b: _Form) -> _Form:
    result = a.copy()
    for name, value in b.items():
        result[name] = result.get(name, 0) + value
    return {name: value for name, value in result.items() if value}


def _scale(a: _Form, factor: Fraction) -> _Form:
    return {name: value * factor for name, value in a.items() if value * factor}


class _Enclosure:
    """An affine form in the inputs and the independent local rounding errors."""

    def __init__(self, term: Term, guard: list[Any]) -> None:
        self.claim = Claim(term)
        self.bounds = {"": Fraction(1)}  # coefficient of the constant 1
        self.inputs = {}
        self.computed = {}
        self.operations = []
        self.input_bounds = {}
        self.written = {stmt.assignee.array for stmt in term.stmts}
        params = dict(term.params)
        for prop in guard:
            if not (
                isinstance(prop, prim.Comparison)
                and prop.operator in ("<", "<=")
                and isinstance(prop.left, Abs)
            ):
                continue
            operand = prop.left.operand
            name = _binary64_operand(operand, params)
            if name is None or name in self.written:
                continue
            bound = _literal(prop.right)
            if bound < 0:
                raise _Unstated("empty input bound")
            key = structural_key(operand)
            if key not in self.inputs:
                self.inputs[key] = self.variable("input", bound)
                name = next(iter(self.inputs[key]))
                self.input_bounds[name] = {
                    "operand": render(operand),
                    "bound": str(bound),
                }

    def variable(self, stem: str, bound: Fraction) -> _Form:
        var = self.claim.fresh(stem)
        self.claim.sorts[var.name] = Real
        self.bounds[var.name] = bound
        self.claim.hypotheses.extend((Comparison(-bound, "<=", var), var <= bound))
        return {var.name: Fraction(1)}

    def magnitude(self, form: _Form) -> Fraction:
        return sum(
            abs(coefficient) * self.bounds[key] for key, coefficient in form.items()
        )

    def rounded(self, exact: _Form, operation: str) -> _Form:
        magnitude = self.magnitude(exact)
        error = magnitude * _U + _ETA
        if magnitude + error > _MAX:
            raise _Unstated("an intermediate may overflow binary64")
        if set(exact) <= {""}:
            value = exact.get("", 0)
            rounded = Fraction(float(value))
            self.operations.append(
                {
                    "operation": operation,
                    "unrounded_value": str(value),
                    "rounded_value": str(rounded),
                }
            )
            return {"": rounded}
        # Use a dyadic upper bound with a short significand even for subnormals.
        exponent = error.numerator.bit_length() - error.denominator.bit_length()
        bound = Fraction(2) ** exponent
        if bound < error:
            bound *= 2
        noise = self.variable("roundoff", bound)
        self.operations.append(
            {
                "operation": operation,
                "magnitude_bound": str(magnitude),
                "error": next(iter(noise)),
                "error_bound": str(bound),
            }
        )
        return _plus(exact, noise)

    def read(self, node: Any) -> _Form:
        # A deterministic operation on the same binary64 operands denotes the
        # same value wherever it occurs, including a reused Jacobian.
        key = structural_key(node)
        if key not in self.computed:
            self.computed[key] = self._read(node)
        return self.computed[key]

    def _read(self, node: Any) -> _Form:
        if type(node) in (int, float, np.float64):
            return {"": _literal(node)}
        if isinstance(node, prim.Subscript | prim.Variable):
            try:
                return self.inputs[structural_key(node)]
            except KeyError:
                raise _Unstated("input has no finite binary64 bound") from None
        if isinstance(node, Abs):
            return self.variable("magnitude", self.magnitude(self.read(node.operand)))
        if isinstance(node, prim.Quotient):
            divisor = _literal(node.denominator)
            if not divisor:
                raise _Unstated("zero divisor")
            return self.rounded(_scale(self.read(node.numerator), 1 / divisor), "/")
        if isinstance(node, prim.Sum | prim.Product):
            if not node.children or all(type(child) is int for child in node.children):
                raise _Unstated("no binary64 operand in the operation")
            values = iter(node.children)
            result = self.read(next(values))
            for child in values:
                other = self.read(child)
                if isinstance(node, prim.Sum):
                    result = self.rounded(_plus(result, other), "+")
                elif set(other) <= {""}:
                    result = self.rounded(_scale(result, other.get("", 0)), "*")
                elif set(result) <= {""}:
                    result = self.rounded(_scale(other, result.get("", 0)), "*")
                else:
                    bound = self.magnitude(result) * self.magnitude(other)
                    result = self.rounded(self.variable("product", bound), "*")
            return result
        raise _Unstated("operation has no binary64 roundoff model")


@dataclass(frozen=True)
class Binary64Bound(AfterCall):
    """A checked residual bound, with its real-arithmetic replay for Mathlib."""

    goals: tuple[tuple[str, Any], ...]

    def lean_obligation(self) -> Any:
        from loopty.obligations import _declined

        lanky = _lanky_obligations()
        if "mathlib" not in getattr(lanky.Part, "__dataclass_fields__", {}):
            return _declined("the roundoff bound needs Mathlib's real arithmetic")
        parts = tuple(
            lanky.Part(f"roundoff_{index}", text, goal, mathlib=True)
            for index, (text, goal) in enumerate(self.goals)
        )
        extra = {}
        if "stated_by" in getattr(lanky.Obligation, "__dataclass_fields__", {}):
            extra["stated_by"] = "loopty"
        return lanky.Obligation(parts=parts, **extra)


def _guarded_equations(post: Any) -> Iterator[tuple[list[Any], Any]]:
    for conjunct in conjuncts(post):
        guard, body = _split_guard(conjunct)
        for equation in conjuncts(body):
            yield guard, equation


def bounded_postcondition(
    term: Term, post: Fact, stored: Any, identifier: str
) -> Fact | None:
    """A replayable bound for the traced binary64 operations, when within the class."""
    goals, traces, needed = [], [], {}
    try:
        for guard, equation in _guarded_equations(term.post):
            if (
                not guard
                or not isinstance(equation, prim.Comparison)
                or equation.operator != "=="
            ):
                return None
            model = _Enclosure(term, guard)
            if not model.inputs or not isinstance(equation.left, prim.Subscript):
                return None
            if _binary64_operand(equation.left, dict(term.params)) not in stored.facts:
                return None
            array, expression = _cell_value(term, equation.left, model.written)
            if _cells(expression, model.written):
                return None
            # _cell_value expands table entries as floats. Accept precisely the
            # table storage whose arithmetic this proof models.
            if any(np.asarray(value).dtype != np.float64 for _, value in term.tables):
                return None
            exactness = comparison_class(term, equation)
            if exactness == "exact" or TOLERANCE_FLOOR != 1:
                return None
            # structural_key deliberately equates literals of different NumPy
            # widths. Check every leaf before memoizing repeated expressions.
            if not all(
                _binary64_literals(node) for node in (expression, equation.right)
            ):
                return None
            actual = model.read(expression)
            expected = model.read(equation.right)
            # The native agreement test also rounds its subtraction. Its allowance
            # is at least epsilon since fl(abs(expected) + 1) >= 1, by monotonicity.
            diff = model.rounded(_plus(actual, _scale(expected, -1)), "comparison -")
            allowance = Fraction.from_float(TOLERANCE[exactness])
            if model.magnitude(diff) > allowance:
                return None
            residual = sum(c * Var(v) if v else c for v, c in diff.items())
            goal = model.claim.close(Comparison(Abs(residual), "<=", allowance))
            goals.append((render(equation), goal))
            traces.append(
                {
                    "inputs": model.input_bounds,
                    "operations": model.operations,
                    "residual_bound": str(model.magnitude(diff)),
                    "allowance_lower_bound": str(allowance),
                }
            )
            needed[array] = stored.facts[array]
    except (_Unstated, ArithmeticError, LookupError, ValueError, TypeError):
        return None
    if not goals:
        return None
    return replace(
        post,
        id=identifier,
        kind="binary64-postcondition",
        status=Status.DECIDED,
        decided_by="roundoff",
        term=Binary64Bound(term.name, term.post, tuple(goals)),
        statement=post.statement + ", in traced binary64 round-to-nearest order",
        provenance={
            **post.provenance,
            "roundoff": traces,
            "rule": "IEEE binary64, round-to-nearest with gradual underflow; "
            "each intermediate is finite and each rounding error is bounded",
        },
        rests_on=(*post.rests_on, *(fact.id for fact in needed.values())),
    )
