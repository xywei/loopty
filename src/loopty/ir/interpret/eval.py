"""Expression, function-call, and reduction evaluation for the term interpreter."""

from __future__ import annotations

import builtins
import functools
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Abs, Extremum, render

from loopty.ir.contract import CONVERSIONS, convert_scalar
from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    Cast,
)
from loopty.ir.interpret.domains import (
    InterpretError,
    _fold,
    _key,
    _text,
    _Unknown,
)
from loopty.ir.library import native_function
from loopty.ir.promotion import closed_constant
from loopty.ir.term import Access, Reduction, subtracted
from loopty.ir.trace import Masked
from loopty.ir.trace.guards import asked_first
from loopty.math import (
    bit_and_native,
    bit_or_native,
    bit_xor_native,
    clz32_native,
    clz64_native,
    clz_native,
    erf_native,
    erfc_native,
    exp1_native,
    from_bf16_native,
    integer_power,
    lshift_native,
    popcount32_native,
    popcount64_native,
    popcount_native,
    rshift_native,
)

#: The functions a term may call, by the name loopy resolves against the
#: target's math library, and the numpy function that computes the same thing.
_FUNCTIONS = {
    "sqrt": np.sqrt,
    "exp": np.exp,
    "exp2": np.exp2,
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    # The C library's error functions, which numpy lacks: loopty.math's, cell
    # by cell, as the native run computes them.
    "erf": erf_native,
    "erfc": erfc_native,
    "exp1": exp1_native,
    "isfinite": np.isfinite,
    "rint": np.rint,
    "bit_and": bit_and_native,
    "bit_or": bit_or_native,
    "bit_xor": bit_xor_native,
    "lshift": lshift_native,
    "rshift": rshift_native,
    "popcount": popcount_native,
    "popcount32": popcount32_native,
    "popcount64": popcount64_native,
    "clz": clz_native,
    "clz32": clz32_native,
    "clz64": clz64_native,
    "from_bf16": from_bf16_native,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "fabs": np.fabs,
    # Python's, as a body calls it: a Python int, a loop variable's, stays
    # one, and a numpy scalar's is numpy's.
    "abs": builtins.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "pow": np.power,
    "fmin": np.fmin,
    "fmax": np.fmax,
    # loopty.math's complex parts, which numpy gives a number that is not
    # complex too: itself, 0 and itself.
    "real": np.real,
    "imag": np.imag,
    "conj": np.conj,
    # loopty.math's integer power, multiplied out as loopy multiplies it.
    "ipow": integer_power,
    # Explicit scalar cast: loopty.math.cast(value, dtype_prototype)
    "cast": lambda value, proto: convert_scalar(proto.dtype, value),
    # A scalar a called kernel converts into its sort's storage, as its
    # contract does natively (loopty.ir.calls): np.float32 and the rest.
    **{
        name: functools.partial(convert_scalar, dtype)
        for name, dtype in CONVERSIONS.items()
    },
}

_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}

_BINARY = (
    (QUOTIENT_TYPES, operator.truediv),
    (FLOORDIV_TYPES, operator.floordiv),
    (REMAINDER_TYPES, operator.mod),
)


class _EvalMixin:
    """Expression, call, and reduction evaluation methods mixed into ``_Run``."""

    arrays: dict[str, Any]
    scalars: dict[str, Any]
    sizes: dict[str, int]
    read_as: dict[str, np.dtype]
    lengths: Any
    reflected: dict[str, Any]
    current: tuple[str, tuple[int, ...]] | None
    _subgroup_lane: int
    _subgroup_ballot_values: dict[int, np.uint32]

    def spend(self) -> None:
        raise NotImplementedError

    def _known(self) -> dict[str, Any]:
        raise NotImplementedError

    def points(self, domain: Any, known: Mapping[str, int]) -> Any:
        raise NotImplementedError

    def _touched(
        self,
        array: str,
        indices: Sequence[Any],
        kind: str,
        value: Any,
        subscript: Sequence[Any],
    ) -> None:
        raise NotImplementedError

    def truth(self, condition: Any, env: Mapping[str, Any]) -> bool:
        """Whether a guard holds at one instance."""
        return bool(self.value(condition, env))

    def index(self, expr: Any, env: Mapping[str, Any]) -> Any:
        """One subscript, as the body would compute it."""
        return self.value(expr, env)

    def read(self, array: str, indices: Sequence[Any], env: Mapping[str, Any]) -> Any:
        """One array element, read the way the native run reads it."""
        if array not in self.arrays:
            raise InterpretError(f"{array} is subscripted and is not an array")
        computed = [self.index(i, env) for i in indices]
        key = _key(computed, self.arrays[array])
        value = self.arrays[array][key]
        if self.current is not None:
            self._touched(array, computed, "read", value, indices)
        read_in = self.read_as.get(array)
        if read_in is not None and isinstance(value, np.generic):
            return read_in.type(value)
        return value

    def value(self, node: Any, env: Mapping[str, Any]) -> Any:
        """The value of one expression at one point, by numpy's arithmetic."""
        kind = type(node)
        rule = _RULES.get(kind, _UNSEEN)
        if rule is _UNSEEN:
            rule = _RULES[kind] = _rule_of(node)
        if rule is not None:
            return rule(self, node, env)
        if isinstance(node, BITWISE_AND_TYPES):
            return _fold(operator.and_, [self.value(c, env) for c in node.children])
        if isinstance(node, BITWISE_OR_TYPES):
            return _fold(operator.or_, [self.value(c, env) for c in node.children])
        if isinstance(node, BITWISE_XOR_TYPES):
            return _fold(operator.xor, [self.value(c, env) for c in node.children])
        if isinstance(node, BITWISE_NOT_TYPES):
            return operator.invert(self.value(node.child, env))
        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            shift = (
                operator.lshift
                if isinstance(node, LEFT_SHIFT_TYPES)
                else operator.rshift
            )
            return shift(self.value(node.shiftee, env), self.value(node.shift, env))
        for kind, apply in _BINARY:
            if isinstance(node, kind):
                return apply(
                    self.value(node.numerator, env), self.value(node.denominator, env)
                )
        if isinstance(node, POWER_TYPES):
            return self.value(node.base, env) ** self.value(node.exponent, env)
        if isinstance(node, COMPARISON_TYPES):
            compare = _COMPARISONS.get(node.operator)
            if compare is None:
                raise InterpretError(f"no meaning for the comparison {node.operator}")
            return compare(self.value(node.left, env), self.value(node.right, env))
        if isinstance(node, LOGICAL_AND_TYPES):
            return all(self.truth(child, env) for child in node.children)
        if isinstance(node, LOGICAL_OR_TYPES):
            return any(self.truth(child, env) for child in node.children)
        if isinstance(node, LOGICAL_NOT_TYPES):
            return not self.truth(node.child, env)
        if isinstance(node, IF_TYPES):
            branch = node.then if self.truth(node.condition, env) else node.else_
            return self.value(branch, env)
        if isinstance(node, Cast):
            return convert_scalar(np.dtype(node.dtype), self.value(node.operand, env))
        if isinstance(node, Extremum):
            pick = builtins.min if node.function == "min" else builtins.max
            return pick(self.value(child, env) for child in node.arguments)
        if isinstance(node, prim.Min | prim.Max):
            pick = builtins.min if isinstance(node, prim.Min) else builtins.max
            return pick(self.value(child, env) for child in node.children)
        if isinstance(node, Abs):
            return builtins.abs(self.value(node.operand, env))
        if isinstance(node, CALL_TYPES):
            return self.call(node, env)
        if isinstance(node, tuple):
            return tuple(self.value(item, env) for item in node)
        raise InterpretError(
            f"no numpy meaning for {type(node).__name__} in the term: "
            f"{_text(node)}"
        )

    def product(self, node: prim.Product, env: Mapping[str, Any]) -> Any:
        """A product from the left, as the body wrote it."""
        from loopty.ir.promotion import _subtrahend

        negated = _subtrahend(node)
        if negated is not None:
            # pymbolic builds -u as -1 * u, which numpy refuses of an
            # unsigned u and the native run negates.
            return -self.value(negated, env)
        return _fold(operator.mul, [self.value(c, env) for c in node.children])

    def sum(self, node: prim.Sum, env: Mapping[str, Any]) -> Any:
        """A sum from the left, as the body wrote it."""
        from loopty.ir.promotion import _integer_literal, _subtrahend

        children = node.children
        total = self.value(children[0], env)
        for position, child in enumerate(children[1:], start=1):
            if subtracted(node, position):
                subtrahend = _subtrahend(child)
                if subtrahend is not None:
                    total = total - self.value(subtrahend, env)
                    continue
                if _integer_literal(child):
                    total = total - -child
                    continue
            total = total + self.value(child, env)
        return total

    def variable(self, name: str, env: Mapping[str, Any]) -> Any:
        """A loop or binder variable, a scalar argument, or a size."""
        if name in env:
            value = env[name]
            return int(value) if name in self.lengths else value
        if name in self.scalars:
            return self.scalars[name]
        if name in self.sizes:
            return self.sizes[name]
        if name in self.lengths:
            return int(self.value(self.reflected[name], env))
        raise _Unknown(name)

    def call(self, node: prim.Call, env: Mapping[str, Any]) -> Any:
        """A call of a library function, by the name the term gives it."""
        function = node.function
        name = function.name if isinstance(function, VAR_TYPES) else None
        if name == "subgroup_lane_id" and not node.parameters:
            return np.int32(self._subgroup_lane & 31)
        if name == "subgroup_size" and not node.parameters:
            return np.int32(32)
        if name == "subgroup_ballot" and len(node.parameters) == 1:
            if id(node) in self._subgroup_ballot_values:
                return self._subgroup_ballot_values[id(node)]
            return np.uint32(1 if self.truth(node.parameters[0], env) else 0)
        given = self.scalars.get(name) if name is not None else None
        if callable(given) and not isinstance(given, np.generic):
            return given(*(self.value(arg, env) for arg in node.parameters))
        numpy_function = _FUNCTIONS.get(name) if name is not None else None
        if numpy_function is None:
            # A function of a target's library: its Python reference.
            numpy_function = native_function(name)
        if numpy_function is None:
            raise InterpretError(
                f"no numpy counterpart for the call {_text(node)}; the "
                f"interpreter knows {', '.join(sorted(_FUNCTIONS))}"
            )
        value = numpy_function(*(self.value(arg, env) for arg in node.parameters))
        if closed_constant(node) and isinstance(value, np.floating):
            # A constant a math step wrote, log2(exp(1)): weak, as a Python
            # float is (loopty.ir.promotion.closed_constant).
            return float(value)
        return value

    def _asks_conditions(
        self, node: Reduction, known: Mapping[str, Any], env: Mapping[str, Any]
    ) -> None:
        """Read what the conditions of a sum read outside of the loops isl keeps."""
        early = asked_first(node)
        if not early:
            return
        for point in self.points(node.loop_domain, known):
            self.spend()
            at = {**env, **point}
            for part, why in early:
                try:
                    if not self.truth(part, at):
                        break
                except IndexError as error:
                    if why is None:
                        raise
                    raise IndexError(f"{error}. {why}") from error

    def reduction(self, node: Reduction, env: Mapping[str, Any]) -> Any:
        """A reduction, summed in the order the native ``reduce_sum`` sums it."""
        if node.op not in ("sum", "max", "min", "argmin", "argmax"):
            raise InterpretError(f"no meaning for a reduction of kind {node.op!r}")
        known = {**self._known(), **env}
        self._asks_conditions(node, known, env)
        body = node.body
        # A term masked by the part of the clause isl cannot state is added
        # only at the points where that part holds, and evaluated nowhere
        # else, as the native run skips them: an index valid only under the
        # condition is never read. Not numpy's where, which computes both.
        condition = body.condition if isinstance(body, Masked) else None
        summand = body.then if condition is not None else body
        if node.op in ("argmin", "argmax"):
            if len(node.inames) != 1:
                raise InterpretError(
                    f"{node.op} expects a single 1-D index binder, got {node.inames!r}"
                )
            binder = node.inames[0]
            is_min = node.op == "argmin"
            best_idx: int | None = None
            best_val: Any = None
            for point in self.points(node.domain, known):
                self.spend()
                at = {**env, **point}
                if condition is not None and not self.truth(condition, at):
                    continue
                val = self.value(summand, at)
                idx = int(point[binder])
                if best_idx is None:
                    best_idx = idx
                    best_val = val
                elif (val < best_val) if is_min else (val > best_val):
                    best_idx = idx
                    best_val = val
            if best_idx is None:
                raise InterpretError(
                    f"the {node.op} over {binder} has no term at "
                    f"{dict(env)}: a {node.op} of nothing has no value"
                )
            return best_idx
        terms = []
        for point in self.points(node.domain, known):
            self.spend()
            at = {**env, **point}
            if condition is not None and not self.truth(condition, at):
                continue
            terms.append(self.value(summand, at))
        if node.op != "sum":
            from loopty.ir.reduction import _folded

            if not terms:
                raise InterpretError(
                    f"the {node.op} over {', '.join(node.inames)} has no term at "
                    f"{dict(env)}: a {node.op} of nothing has no value"
                )
            # As the native reduce_max folds them: C's fmax from -inf.
            return _folded(terms, node.op, f"reduce_{node.op}")
        if node.dtype is not None:
            from loopty.ir.contract import compiled_storage, convert_scalar

            target = compiled_storage(node.dtype)
            assert target is not None
            total: Any = target.type(0)
            for item in terms:
                total = total + convert_scalar(target, item)
            return total
        return builtins.sum(terms)


def _itself(run: _EvalMixin, node: Any, env: Mapping[str, Any]) -> Any:
    """A number's value: the number."""
    return node


def _access(run: _EvalMixin, node: Access, env: Mapping[str, Any]) -> Any:
    """An access's value: the element it reads."""
    return run.read(node.array, node.indices, env)


def _subscript(run: _EvalMixin, node: Any, env: Mapping[str, Any]) -> Any:
    """A subscript's value: the element of the array it names."""
    aggregate = node.aggregate
    if not isinstance(aggregate, VAR_TYPES):
        raise InterpretError(f"cannot subscript {render(aggregate)}")
    index = node.index
    indices = index if isinstance(index, tuple) else (index,)
    return run.read(aggregate.name, indices, env)


def _variable(run: _EvalMixin, node: Any, env: Mapping[str, Any]) -> Any:
    """A variable's value (:meth:`_Run.variable`)."""
    return run.variable(node.name, env)


def _rule_of(node: Any) -> Any:
    """How :meth:`_Run.value` evaluates a node of this type; ``None`` for its tests."""
    if isinstance(node, bool | int | float | complex | np.generic):
        return _itself
    if isinstance(node, Reduction):
        return _EvalMixin.reduction
    if isinstance(node, Access):
        return _access
    if isinstance(node, SUBSCRIPT_TYPES):
        return _subscript
    if isinstance(node, VAR_TYPES):
        return _variable
    if isinstance(node, ADD_TYPES):
        return _EvalMixin.sum
    if isinstance(node, PRODUCT_TYPES):
        return _EvalMixin.product
    return None


#: The rule :meth:`_Run.value` takes for each type of node it has met
#: (:func:`_rule_of`), and the mark of a type it has not.
_RULES: dict[type, Any] = {}
_UNSEEN = object()
