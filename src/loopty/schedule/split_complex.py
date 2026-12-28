"""``Schedule.split_complex()``: a complex kernel in real arithmetic.

Each complex array becomes two real ones, ``w`` the arrays ``w_re`` and ``w_im``,
and each complex operation the real operations of its parts. A part that is zero
because its operand is real, or because ``1j`` has no real part, is left out, so a
real number times a complex one is two products and not four.

A caller passes the arrays of the kernel as it was written, or the two parts of
each (:class:`SplitComplexCompiled`).
"""

from __future__ import annotations

import cmath
import dataclasses
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var

from loopty.ir.interpret import InterpretError, _Run

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.schedule import Schedule

__all__ = [
    "SplitComplexCompiled",
    "SplitComplexMeta",
    "join_complex_outputs",
    "split_complex_args",
    "split_complex_schedule",
]

#: The functions of a complex number that have a formula here, as a message says it.
_KNOWN = "real, imag, conj, abs, exp, isfinite, where and whole-number powers"


@dataclass(frozen=True)
class SplitComplexMeta:
    """What :meth:`Schedule.split_complex` split, kept on the schedule."""

    complex_params: tuple[str, ...]
    complex_temporaries: tuple[str, ...]
    split_map: Mapping[str, tuple[str, str]]
    real_dtypes: Mapping[str, Any]
    #: That the formulas are right, which is only tested.
    fact: Any = None
    #: That each part is where the complex number was, which isl decides.
    cells: Any = None
    #: The parts that the kernel does not read, and does not take.
    unused: frozenset[str] = frozenset()


def _complex_to_real_dtype(dtype: Any) -> Any | None:
    """The type of the parts of a complex sort or dtype, or ``None`` for another."""
    if dtype is complex or getattr(dtype, "name", None) == "Complex":
        return np.float64
    try:
        kind = np.dtype(dtype)
    except TypeError:
        return None
    return {"D": np.float64, "F": np.float32}.get(kind.char)


# {{{ expressions


def _signed(expr: Any) -> tuple[bool, Any]:
    """``expr`` as a sign and the rest, so that ``-(-x)`` is ``x``."""
    from lanky.terms import Product

    if (
        type(expr) is Product
        and len(expr.children) == 2
        and type(expr.children[0]) is int
        and expr.children[0] == -1
    ):
        return True, expr.children[1]
    return False, expr


def _neg(a: Any | None) -> Any | None:
    from lanky.terms import Product

    if a is None:
        return None
    if isinstance(a, int | float | np.floating | np.integer):
        return -a
    negative, rest = _signed(a)
    return rest if negative else Product((-1, a))


def _add(a: Any | None, b: Any | None) -> Any | None:
    from lanky.terms import Add

    from loopty.ir.term import Difference

    if a is None or b is None:
        return b if a is None else a
    return Difference((a, b)) if _signed(b)[0] else Add((a, b))


def _sub(a: Any | None, b: Any | None) -> Any | None:
    return _add(a, _neg(b))


def _mul(a: Any | None, b: Any | None) -> Any | None:
    from lanky.terms import Product

    if a is None or b is None:
        return None
    (minus_a, a), (minus_b, b) = _signed(a), _signed(b)
    product = Product((a, b))
    return _neg(product) if minus_a != minus_b else product


class _Splitter:
    """The real and the imaginary part of an expression, as expressions.

    ``None`` is a part that is exactly zero: the imaginary part of a real value,
    and the real part of ``1j``. No operation is written for it.
    """

    def __init__(self, names: Mapping[str, Any]) -> None:
        self.names = names
        self.done: dict[int, tuple[Any, tuple[Any | None, Any | None]]] = {}

    def __call__(self, node: Any) -> tuple[Any | None, Any | None]:
        if id(node) not in self.done:
            self.done[id(node)] = node, tuple(self.split(node))
        return self.done[id(node)][1]

    def split(self, node: Any) -> tuple[Any | None, Any | None]:
        from loopty.ir.expr import (
            ADD_TYPES,
            CALL_TYPES,
            COMPARISON_TYPES,
            EXPR_NODE_TYPES,
            IF_TYPES,
            POWER_TYPES,
            PRODUCT_TYPES,
            QUOTIENT_TYPES,
            SUBSCRIPT_TYPES,
            VAR_TYPES,
        )
        from loopty.ir.term import Reduction

        if isinstance(node, complex | np.complexfloating):
            return self.number(node)
        if type(node).__name__ == "ScalarLiteral":
            value = node.value
            if isinstance(value, np.complexfloating):
                return self.number(value)
            return node, None
        if isinstance(node, Reduction):
            return self.reduction(node)
        if not isinstance(node, EXPR_NODE_TYPES):
            return node, None
        if isinstance(node, VAR_TYPES):
            if node.name in self.names:
                return tuple(type(node)(f"{node.name}{part}") for part in _PARTS)
            return node, None
        if isinstance(node, SUBSCRIPT_TYPES):
            index = self.real(node.index)
            array = node.aggregate
            if isinstance(array, VAR_TYPES) and array.name in self.names:
                return tuple(
                    type(node)(type(array)(f"{array.name}{part}"), index)
                    for part in _PARTS
                )
            return (node if index is node.index else type(node)(array, index)), None
        if isinstance(node, COMPARISON_TYPES):
            return self.comparison(node), None
        if isinstance(node, IF_TYPES):
            return self.choice(node)
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES | QUOTIENT_TYPES | POWER_TYPES):
            return self.arithmetic(node)
        if type(node).__name__ == "Abs":
            re, im = self(node.operand)
            return (self.rebuilt(node) if im is None else _length(re, im)), None
        if isinstance(node, CALL_TYPES):
            return self.call(node)
        return self.rebuilt(node), None

    @staticmethod
    def number(value: Any) -> tuple[Any | None, Any | None]:
        """A number's parts, each of a dtype numpy promotes as it does the number."""
        re, im = value.real, value.imag
        if im == 0:
            return re, None
        return (None if re == 0 else re), im

    def real(self, node: Any) -> Any:
        """``node``, which has no imaginary part, in terms of the parts it reads."""
        if isinstance(node, tuple):
            made = tuple(self.real(item) for item in node)
            same = all(a is b for a, b in zip(made, node, strict=True))
            return node if same else made
        re, im = self(node)
        if im is not None:
            raise _Unsplit(node)
        return 0.0 if re is None else re

    def rebuilt(self, node: Any) -> Any:
        """A node of real operands, with the parts they read."""
        from lanky.terms import init_args

        args = init_args(node)
        try:
            made = tuple(self.real(arg) for arg in args)
        except _Unsplit as error:
            raise _Unsplit(node) from error
        if all(a is b for a, b in zip(made, args, strict=True)):
            return node
        return type(node)(*made)

    def arithmetic(self, node: Any) -> tuple[Any | None, Any | None]:
        from loopty.ir.expr import (
            ADD_TYPES,
            PRODUCT_TYPES,
            QUOTIENT_TYPES,
        )

        if isinstance(node, ADD_TYPES | PRODUCT_TYPES):
            parts = [self(child) for child in node.children]
            if all(im is None and re is not None for re, im in parts):
                return self.rebuilt(node), None
            combine = _sum if isinstance(node, ADD_TYPES) else _product
            done = parts[0]
            for part in parts[1:]:
                done = combine(done, part)
            return done
        if isinstance(node, QUOTIENT_TYPES):
            above, below = self(node.numerator), self(node.denominator)
            if above[1] is None and below[1] is None:
                return self.rebuilt(node), None
            return _quotient(above, below)
        base, exponent = self(node.base), self(node.exponent)
        if base[1] is None and exponent[1] is None:
            return self.rebuilt(node), None
        return self.power(node, base, node.exponent)

    @staticmethod
    def power(node: Any, base: Any, exponent: Any) -> tuple[Any | None, Any | None]:
        if (
            isinstance(exponent, bool)
            or not isinstance(exponent, int | np.integer | float | np.floating)
            or exponent != int(exponent)
        ):
            raise _Unsplit(node)
        count = abs(int(exponent))
        done, square = None, base
        while count:
            if count & 1:
                done = square if done is None else _product(done, square)
            count >>= 1
            if count:
                square = _product(square, square)
        if done is None:
            return 1.0, None
        return _quotient((1.0, None), done) if exponent < 0 else done

    def comparison(self, node: Any) -> Any:
        from lanky.terms import LogicalAnd, LogicalOr

        (ar, ai), (br, bi) = self(node.left), self(node.right)
        if ai is None and bi is None:
            return self.rebuilt(node)
        if node.operator not in ("==", "!="):
            raise _Unsplit(node, "compares complex numbers, which have no order")
        both = LogicalAnd if node.operator == "==" else LogicalOr
        return both(
            tuple(
                type(node)(_or_zero(a), node.operator, _or_zero(b))
                for a, b in ((ar, br), (ai, bi))
            )
        )

    def choice(self, node: Any) -> tuple[Any | None, Any | None]:
        parts = (self(node.then), self(node.else_))
        if parts[0][1] is None and parts[1][1] is None:
            return self.rebuilt(node), None
        condition = self.real(node.condition)
        made = tuple(
            None if yes is None and no is None
            else type(node)(condition, _or_zero(yes, no), _or_zero(no, yes))
            for yes, no in zip(*parts, strict=True)
        )
        return made

    def reduction(self, node: Any) -> tuple[Any | None, Any | None]:
        re, im = self(node.body)
        if im is not None and node.op != "sum":
            raise _Unsplit(node, "orders complex numbers, which have no order")
        dtype = _complex_to_real_dtype(node.dtype) or node.dtype
        clause = None if node.clause is None else self.real(node.clause)
        unnarrowed = self.said(node.clause, node.unnarrowed)
        return tuple(
            part if part is None else dataclasses.replace(
                node, body=part, dtype=dtype, clause=clause, unnarrowed=unnarrowed
            )
            for part in (0.0 if re is None and im is None else re, im)
        )

    def said(self, condition: Any, unnarrowed: Any) -> Any:
        """The text of the conditions isl does not state, for the new ones."""
        from loopty.ir.expr import LOGICAL_AND_TYPES
        from loopty.ir.trace.guards import _shown

        if condition is None or not unnarrowed:
            return unnarrowed
        texts = {}
        pending = [condition]
        while pending:
            part = pending.pop()
            texts[_shown(part)] = _shown(self.real(part))
            if isinstance(part, LOGICAL_AND_TYPES):
                pending.extend(part.children)
        return tuple((texts.get(text, text), why) for text, why in unnarrowed)

    def call(self, node: Any) -> tuple[Any | None, Any | None]:
        from lanky.terms import Call, LogicalAnd, Var

        from loopty.ir.contract import CONVERSIONS
        from loopty.ir.expr import VAR_TYPES

        name = node.function.name if isinstance(node.function, VAR_TYPES) else ""
        target = CONVERSIONS.get(name)
        given = node.parameters
        if name == "cast" and len(given) == 2 and isinstance(given[1], np.generic):
            target = given[1].dtype
        if target is not None and target.kind == "c":
            part = _complex_to_real_dtype(target)
            return tuple(
                p if p is None else Call(Var("cast"), (p, part(0)))
                for p in self(given[0])
            )
        if len(given) == 1 or name == "ipow":
            re, im = self(given[0])
            if name == "real":
                return _or_zero(re), None
            if name == "imag":
                return _or_zero(im), None
            if name == "conj":
                return re, _neg(im)
            if im is not None:
                if name == "abs":
                    return _length(re, im), None
                if name == "exp":
                    size = None if re is None else Call(Var("exp"), (re,))
                    turn = [Call(Var(f), (im,)) for f in ("cos", "sin")]
                    return tuple(p if size is None else _mul(size, p) for p in turn)
                if name == "isfinite":
                    asked = [Call(node.function, (_or_zero(p),)) for p in (re, im)]
                    return LogicalAnd(tuple(asked)), None
                if name == "ipow":
                    return self.power(node, (re, im), given[1])
        return self.rebuilt(node), None


_PARTS = ("_re", "_im")


class _Unsplit(Exception):
    """An operation of complex numbers that has no formula in their parts here."""

    def __init__(self, node: Any, why: str = "") -> None:
        super().__init__(node, why)
        self.node, self.why = node, why


def _or_zero(part: Any | None, like: Any = None) -> Any:
    """``part``, or zero: of the dtype of ``like`` where that is numpy's number."""
    if part is not None:
        return part
    return type(like)(0) if isinstance(like, np.floating) else 0.0


def _sum(a: Any, b: Any) -> tuple[Any | None, Any | None]:
    return _add(a[0], b[0]), _add(a[1], b[1])


def _product(a: Any, b: Any) -> tuple[Any | None, Any | None]:
    (ar, ai), (br, bi) = a, b
    return _sub(_mul(ar, br), _mul(ai, bi)), _add(_mul(ar, bi), _mul(ai, br))


def _length(re: Any | None, im: Any) -> Any:
    """``abs`` of a complex number, as numpy and C compute it."""
    from lanky.terms import Abs, Call

    from loopty.math import hypot

    if re is None:
        return Abs(im)
    call = hypot(re, im)
    return Call(call.function, call.parameters)


def _quotient(a: Any, b: Any) -> tuple[Any | None, Any | None]:
    """``a / b`` by the steps numpy takes, which scale by the larger part of ``b``.

    The textbook formula divides by ``br*br + bi*bi``, which overflows where the
    larger part is past 1e154 and is zero where both are below 1e-162.
    """
    from lanky.terms import Abs, Comparison, Quotient

    from loopty.ir.trace import Chosen

    (ar, ai), (br, bi) = a, b

    def over(above: Any | None, below: Any) -> Any | None:
        return None if above is None else Quotient(above, below)

    if bi is None:
        return over(ar, br), over(ai, br)
    if br is None:  # a / (bi * 1j)
        return over(ai, bi), over(_neg(ar), bi)

    # |br| >= |bi|: r = bi/br, ((ar + ai*r) / d, (ai - ar*r) / d), d = br + bi*r
    ratio = Quotient(bi, br)
    below = _add(br, _mul(bi, ratio))
    wide = (
        over(_add(ar, _mul(ai, ratio)), below),
        over(_sub(ai, _mul(ar, ratio)), below),
    )
    # otherwise: r = br/bi, ((ar*r + ai) / d, (ai*r - ar) / d), d = br*r + bi
    ratio = Quotient(br, bi)
    below = _add(_mul(br, ratio), bi)
    tall = (
        over(_add(_mul(ar, ratio), ai), below),
        over(_sub(_mul(ai, ratio), ar), below),
    )
    zero = Comparison(Abs(br), "==", 0.0)
    made = []
    for part, one, other in zip((ar, ai), wide, tall, strict=True):
        # both parts of b are zero: numpy divides by the zero |br|
        one = Chosen(zero, Quotient(_or_zero(part), Abs(br)), one)
        made.append(Chosen(Comparison(Abs(br), ">=", Abs(bi)), one, other))
    return tuple(made)


# }}}


# {{{ the numbers of both


class _Probe(_Run):
    """Evaluates expressions on made-up numbers, by numpy's arithmetic.

    An element gets a number from its name and its subscripts, and the parts of a
    complex one the parts of that number. A sum has two terms.
    """

    lengths: Any = frozenset()
    scalars: Any = {}
    current = None

    def __init__(self, names: Mapping[str, Any], seed: int) -> None:
        self.names, self.seed, self.term_at = names, seed, ()

    def number(self, key: str) -> complex:
        bits = zlib.crc32(f"{self.seed}:{self.term_at}:{key}".encode())
        low, high = bits & 0xFFFF, bits >> 16
        turn = 2 * cmath.pi * low / 65536
        return np.complex128(cmath.rect(0.4 + 1.6 * high / 65536, turn))

    def part(self, name: str, key: str) -> Any:
        for part in _PARTS:
            whole = name.removesuffix(part)
            if whole != name and whole in self.names:
                value = self.number(f"{whole}{key}")
                return value.real if part == "_re" else value.imag
        value = self.number(f"{name}{key}")
        return value if name in self.names else value.real

    def read(self, array: str, indices: Sequence[Any], env: Mapping[str, Any]) -> Any:
        return self.part(array, repr(tuple(indices)))

    def variable(self, name: str, env: Mapping[str, Any]) -> Any:
        return self.part(name, "")

    def value(self, node: Any, env: Mapping[str, Any] | None = None) -> Any:
        from loopty.ir.term import Reduction

        if not isinstance(node, Reduction):
            return super().value(node, {} if env is None else env)
        before, terms = self.term_at, []
        for point in range(2):
            self.term_at = (*before, (node.inames, point))
            terms.append(self.value(node.body))
        self.term_at = before
        return sum(terms) if node.op == "sum" else max(terms)

    def call(self, node: Any, env: Mapping[str, Any]) -> Any:
        try:
            return super().call(node, env)
        except InterpretError:  # no numpy function: the same call is in both
            given = [self.value(arg, env) for arg in node.parameters]
            return self.number(f"{node.function}({given})").real


def _largest_error(
    old: Any, parts: Sequence[Any], names: Mapping[str, Any], trials: int = 8
) -> float:
    """How far ``parts`` are from ``old``, relative to it, on made-up numbers."""
    worst = 0.0
    with np.errstate(all="ignore"):
        for seed in range(trials):
            probe = _Probe(names, seed)
            want = complex(probe.value(old))
            values = [0.0 if part is None else probe.value(part) for part in parts]
            got = complex(float(values[0]), float(values[1]))
            if not cmath.isfinite(want) and (want == got or want != want):
                continue
            worst = max(worst, abs(got - want) / max(1.0, abs(want)))
    return worst


# }}}


# {{{ the step


def _renamed_type(typ: Any, dtype: Any) -> Any:
    from loopty.ir.term import ArrType

    return dataclasses.replace(typ, dtype=dtype) if isinstance(typ, ArrType) else dtype


def _has_complex_number(node: Any) -> bool:
    from lanky.terms import init_args

    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    if isinstance(node, tuple):
        return any(map(_has_complex_number, node))
    if isinstance(node, Reduction):
        return _has_complex_number(node.body)
    if type(node).__name__ == "ScalarLiteral":
        node = node.value
    if isinstance(node, EXPR_NODE_TYPES):
        return _has_complex_number(init_args(node))
    return isinstance(node, complex | np.complexfloating)


def _split_complex_term(
    term: Term, schedule: Schedule | None = None
) -> tuple[Term, SplitComplexMeta]:
    """``term`` with two real arrays for each complex one, checked."""
    from lanky.ledger import Fact, Status

    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt, Term, placed
    from loopty.ir.trace import accesses_in
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast

    params = {
        name: dtype
        for name, typ in term.params
        for sort in (typ.dtype if isinstance(typ, ArrType) else typ,)
        if (dtype := _complex_to_real_dtype(sort)) is not None
    }
    temporaries = {
        name: dtype
        for name, typ in term.temporaries
        if (dtype := _complex_to_real_dtype(typ.dtype)) is not None
    }
    tables = {
        name: _complex_to_real_dtype(np.asarray(value).dtype)
        for name, value in term.tables
        if np.iscomplexobj(value)
    }
    names: dict[str, Any] = {**params, **temporaries, **tables}
    if not names and not any(
        _has_complex_number((stmt.expr, stmt.guard)) for stmt in term.stmts
    ):
        raise IllegalCast(
            f"split_complex(): kernel {term.name!r} has no complex arrays or "
            "numbers to split; leave the step out"
        )
    taken = {
        *(name for name, _ in (*term.params, *term.temporaries, *term.tables)),
        *term.sizes,
    }
    for name in names:
        for part in _PARTS:
            if f"{name}{part}" in taken:
                raise IllegalCast(
                    f"split_complex() calls the parts of {name} {name}_re and "
                    f"{name}_im, and {term.name} has its own {name}{part}: rename "
                    "one of them"
                )
    split_map = {name: (f"{name}_re", f"{name}_im") for name in names}

    def both(pairs: Iterable[tuple[str, Any]], make: Callable) -> list[Any]:
        """Each entry, or the two of its parts."""
        return [
            made
            for name, value in pairs
            for made in (
                [(name, value)] if name not in names
                else [(split_map[name][k], make(name, value, k)) for k in (0, 1)]
            )
        ]

    def typed(name: str, typ: Any, _part: int) -> Any:
        return _renamed_type(typ, names[name])

    new_temporaries = both(term.temporaries, typed)
    new_scoped = [
        ScopedTemp(name, typ, temp.scope, temp.memory)
        for temp in term.scoped_temporaries
        for name, typ in both([(temp.name, temp.typ)], typed)
    ]
    splitter = _Splitter(names)
    new_stmts: list[Stmt] = []
    held: list[str] = []
    origins: dict[str, rewrites.Origin | rewrites.Added] = {}
    worst = 0.0

    def close(stmt: Stmt, old: Any, parts: Sequence[Any]) -> None:
        nonlocal worst
        error = _largest_error(old, parts, names)
        worst = max(worst, error)
        if not error <= 1e-10:
            raise IllegalCast(
                f"split_complex(): the parts of {stmt.text or stmt.id} do not make "
                f"its value on test numbers (relative error {error:.1e}); please "
                "report the kernel"
            )

    law = rewrites.decided("complex arithmetic in its real and imaginary parts")
    for stmt in term.stmts:
        array = stmt.assignee.array
        try:
            re, im = splitter(stmt.expr)
            guard = None if stmt.guard is None else splitter.real(stmt.guard)
            stmt_now = dataclasses.replace(
                stmt,
                guard=guard,
                unnarrowed=splitter.said(stmt.guard, stmt.unnarrowed),
                path=tuple((splitter.real(asked), on) for asked, on in stmt.path),
                lets=tuple(
                    part
                    for item in stmt.lets
                    for part in splitter(item)
                    if isinstance(part, EXPR_NODE_TYPES)
                ),
            )
        except _Unsplit as error:
            from lanky.terms import render

            why = error.why or f"has no real formula here; those are for {_KNOWN}"
            raise IllegalCast(
                f"split_complex(): {render(error.node)} in "
                f"{stmt.text or stmt.id} {why}. Write it in real and imaginary "
                "parts, or leave out split_complex()"
            ) from error
        close(stmt, stmt.expr, (re, im))
        if stmt.guard is not None:
            close(stmt, stmt.guard, (guard, None))
        origin = rewrites.Origin(
            stmt.id,
            tuple((loop, _lanky_Var(loop)) for loop in stmt.inames),
            law,
            guard=law,
        )
        if array not in names:
            if im is not None:
                raise IllegalCast(
                    f"split_complex(): {stmt.text or stmt.id} stores a complex "
                    f"value in {array}, which is real: store its .real, or declare "
                    f"{array} complex"
                )
            origins[stmt.id] = origin
            new_stmts.append(
                dataclasses.replace(stmt_now, expr=0.0 if re is None else re)
            )
            continue

        def stores(
            part: str, expr: Any, place: int, *, stmt: Stmt = stmt_now
        ) -> Stmt:
            """The store of one part, an update where it reads the cell it stores."""
            target = Access(f"{stmt.assignee.array}{part}", stmt.assignee.indices)
            from lanky.terms import structurally_equal

            updates = any(
                read.array == target.array
                and structurally_equal(read.indices, target.indices)
                for read in accesses_in(expr)
            )
            return dataclasses.replace(
                stmt,
                id=f"{stmt.id}{part}",
                assignee=target,
                expr=expr,
                kind=stmt.kind if updates else "assign",
                exactness=stmt.exactness if updates else None,
                order=(*stmt.order, place),
            )

        dtype = names[array]
        zero = np.float32(0) if dtype is np.float32 else 0.0
        first = stores("_re", zero if re is None else re, 0)
        second = stores("_im", zero if im is None else im, 1)
        origins[first.id] = origins[second.id] = origin
        if not any(read.array == f"{array}_re" for read in accesses_in(second.expr)):
            new_stmts += (first, second)
            continue
        # ``x[i] = x[i] * a[i]``: the imaginary part needs the old real part, so
        # the new one waits in a scalar of this iteration.
        kept = f"{array}_re_new"
        while kept in taken or kept in held:
            kept += "_"
        held.append(kept)
        cell = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        new_temporaries.append((kept, cell))
        new_scoped.append(ScopedTemp(kept, cell, stmt.inames, "auto"))
        waits = dataclasses.replace(
            first,
            id=f"{stmt.id}_re_new",
            assignee=Access(kept, (0,)),
            kind="assign",
            exactness=None,
        )
        origins[waits.id] = rewrites.Added(
            "the new real part, until the old one is no longer read"
        )
        new_stmts += (
            waits,
            second,
            dataclasses.replace(
                first,
                expr=_lanky_Subscript(_lanky_Var(kept), (0,)),
                kind="assign",
                exactness=None,
                lets=(),
                order=(*stmt.order, 2),
            ),
        )

    # A kernel that reads only ``b[i].real`` has no use for the other part of ``b``.
    used = {
        access.array
        for stmt in new_stmts
        for access in (
            stmt.assignee,
            *(
                read
                for expr in (
                    stmt.expr, stmt.guard, *(asked for asked, _on in stmt.path),
                    *stmt.lets,
                )
                if expr is not None
                for read in accesses_in(expr)
            ),
        )
    }
    unused = frozenset(
        part
        for name, typ in term.params
        if name in names and isinstance(typ, ArrType)
        for part in split_map[name]
        if part not in used
    )
    split_name = f"{term.name}_split_complex"
    split_term = Term(
        name=split_name,
        params=tuple(
            (name, typ) for name, typ in both(term.params, typed) if name not in unused
        ),
        sizes=term.sizes,
        stmts=placed(new_stmts, term.stmts),
        post=None,
        reflected=term.reflected,
        temporaries=tuple(new_temporaries),
        scratch=tuple(
            part for name in term.scratch for part in split_map.get(name, (name,))
        ),
        scoped_temporaries=tuple(new_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=tuple(
            both(
                term.tables,
                lambda name, value, part: np.ascontiguousarray(
                    np.asarray(value).imag if part else np.asarray(value).real,
                    dtype=names[name],
                ),
            )
        ),
        result=term.result,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )
    record = rewrites.kept(
        term,
        split_term,
        "split_complex()",
        origins,
        arrays=tuple((name, "a real part kept aside") for name in held),
        split=tuple(split_map.items()),
    )
    rewrites.rewritten(
        term, split_term, record, schedule=schedule, recipe=("split_complex", (), {})
    )
    evidence = rewrites.evidence_of(split_term)
    where = term.where or "<split_complex>"
    left = len(evidence.facts) - evidence.proved
    cells = Fact(
        id=f"split-complex-cells:{term.name}",
        kind="split-complex-cells",
        statement=(
            f"{split_name} stores and reads the two parts of "
            f"{', '.join(sorted(names))} where {term.name} stores and reads the "
            "complex numbers, in the same order"
        ),
        term=None,
        status=Status.ASSUMED if left else Status.DECIDED,
        decided_by=None if left else "isl",
        provenance={
            "oracle": "isl",
            **({"reason": f"isl left {left} of the checks undecided"} if left else {}),
            "split_map": split_map,
            "verified_obligations": evidence.proved,
        },
        where=where,
        owner=split_name,
    )
    fact = Fact(
        id=f"split-complex:{term.name}",
        kind="split-complex",
        statement=(
            f"the real formulas of {split_name} give what the complex ones of "
            f"{term.name} do: compared at random numbers, largest difference "
            f"{worst:.1e}, and not proved"
        ),
        term=None,
        status=Status.TESTED,
        decided_by="random numbers",
        provenance={
            "oracle": "random numbers",
            "detail": "the formulas are compared at random numbers, not proved",
            "max_probe_err": worst,
        },
        where=where,
        owner=split_name,
    )
    return split_term, SplitComplexMeta(
        complex_params=tuple(params),
        complex_temporaries=tuple(temporaries),
        split_map=split_map,
        real_dtypes=names,
        fact=fact,
        cells=cells,
        unused=unused,
    )


def split_complex_schedule(schedule: Schedule) -> Schedule:
    """``schedule`` for the kernel :func:`_split_complex_term` makes of its own."""
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast

    taken = schedule._history[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        raise IllegalCast(
            f"split_complex() comes after {taken[0]}: splitting complex buffers "
            "changes parameter signatures and statements, so apply .split_complex() "
            f"before {taken[0]}"
        )
    split_term, meta = _split_complex_term(schedule._term, schedule)
    out = rewrites.rescheduled(
        schedule, split_term, "split_complex()", ("split_complex", (), {})
    )
    for binder in schedule._term.binders:
        if binder.name in out._order:
            out._loops.setdefault((binder, None, ()), (binder.name,))
    out._facts = (*schedule._facts, meta.cells, meta.fact)
    out._split_complex_meta = meta
    return out


# }}}


# {{{ calls


def _is_ragged(value: Any) -> bool:
    from loopty.backends.compiled import Rows

    return isinstance(value, Rows) or bool(getattr(value, "is_ragged", False))


def _cells(value: Any) -> Any:
    """The numpy array that holds an argument's values, the rows of a ragged one."""
    from loopty.backends.native_c import _unwrap_host_array

    return _unwrap_host_array(value)[0]


def _parts_of(value: Any, dtype: Any) -> tuple[Any, Any]:
    """The parts of a complex array or number, two new arrays or two numbers."""
    if _is_ragged(value):
        return tuple(
            type(value)(part, offsets=value.offsets)
            for part in _parts_of(_cells(value), dtype)
        )
    value = _cells(value)
    if isinstance(value, np.ndarray):
        # ``.real`` of a complex array is a view with a stride, and of a real one
        # the array itself: both are copied.
        return tuple(
            np.array(part, dtype=dtype, order="C") for part in (value.real, value.imag)
        )
    number = complex(value)
    return dtype(number.real), dtype(number.imag)


def split_complex_args(
    kwargs: Mapping[str, Any], meta: SplitComplexMeta
) -> dict[str, Any]:
    """The arguments of a split kernel: a copy of both parts of each complex one."""
    out: dict[str, Any] = {}
    for name, value in kwargs.items():
        if name in meta.split_map:
            parts = _parts_of(value, meta.real_dtypes[name])
            out.update(
                (part, held)
                for part, held in zip(meta.split_map[name], parts, strict=True)
                if part not in meta.unused
            )
        else:
            out[name] = value
    return out


def join_complex_outputs(
    split_kwargs: Mapping[str, Any],
    meta: SplitComplexMeta,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The complex arrays that the parts in ``split_kwargs`` make."""
    out: dict[str, Any] = {}
    for name in meta.complex_params if names is None else names:
        pair = [split_kwargs.get(part) for part in meta.split_map.get(name, ())]
        if not pair or any(part is None for part in pair):
            continue
        re, im = (np.asarray(part) for part in pair)
        single = meta.real_dtypes[name] is np.float32
        out[name] = np.empty(re.shape, np.complex64 if single else np.complex128)
        # not ``re + 1j * im``, where an infinite part makes the other one nan
        out[name].real, out[name].imag = re, im
    return out


class ArgumentsAsWritten:
    """A build called with the arguments of the kernel, where a step changed them.

    ``pairs`` gives the parameters that each changed array became, and ``given``
    the parameters of the build. :meth:`_split` makes the arguments of the build,
    and says what to copy back into which array after the call.
    """

    def __init__(
        self, inner: Any, pairs: Mapping[str, tuple], given: Sequence[str], title: str
    ) -> None:
        self._inner = inner
        self._pairs = dict(pairs)
        self._given = tuple(given)
        self._title = title
        halves = {
            part: name if k == 0 else None
            for name, pair in self._pairs.items()
            for k, part in enumerate(part for part in pair if part in self._given)
        }
        #: The parameters of the kernel as it was written.
        self._names = tuple(
            name for part in given if (name := halves.get(part, part)) is not None
        )

    def _again(self, inner: Any) -> Any:
        raise NotImplementedError

    def _split(
        self, given: dict[str, Any], *, keeps: str = ""
    ) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
        raise NotImplementedError

    def __repr__(self) -> str:
        return repr(self._inner)

    def __getattr__(self, name: str) -> Any:
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def _checked(self, method: str, names: Iterable[str]) -> Any:
        """A view of the build with a policy for some arguments, by either name."""
        given = [
            part
            for name in names
            for part in self._pairs.get(name, (name,))
            if part in self._given
        ]
        return self._again(getattr(self._inner, method)(*given))

    def checking_once(self, *names: str) -> Any:
        return self._checked("checking_once", names)

    def with_static_inputs(self, *names: str) -> Any:
        return self._checked("with_static_inputs", names)

    def auto_checking_once(self) -> Any:
        return self._checked("auto_checking_once", ())

    def _bound(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict:
        from loopty.backends.compiled import _bind_positional_args

        names = self._names
        if any(
            name in self._pairs and np.asarray(value).dtype.kind == "f"
            for name, value in zip(names, args, strict=False)
            if isinstance(value, np.ndarray)
        ):  # the parts one after the other, as the split kernel lists them
            names = self._given
        return dict(_bind_positional_args(names, args, kwargs, self._title))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        given = self._bound(args, kwargs)
        call, back = self._split(given)
        out = self._inner(**call)
        for array, parts in back.values():
            array.real, array.imag = map(_cells, parts)
        if not isinstance(out, dict):
            return out
        for name, pair in self._pairs.items():
            if name in given and all(part in out for part in pair):
                parts = tuple(out.pop(part) for part in pair)
                out[name] = given[name] if name in back else parts
        return out

    def launch(self, queue: Any, *args: Any, **kwargs: Any) -> Any:
        """Enqueue on two real arrays for each complex one, and return the event."""
        call, _none = self._split(self._bound(args, kwargs), keeps="launch()")
        return self._inner.launch(queue, **call)

    def prepare(self, **kwargs: Any) -> Any:
        call, _none = self._split(kwargs, keeps="prepare()")
        return self._inner.prepare(**call)

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        call, _none = self._split(self._bound(args, kwargs), keeps="bind()")
        return self._inner.bind(**call)


class SplitComplexCompiled(ArgumentsAsWritten):
    """A build of a split kernel, called with the arguments of the kernel itself.

    ``run(w=w)`` with a complex ``w`` copies its parts into two real arrays, and
    copies them back after the call if the kernel stores into ``w``.
    ``run(w=(w_re, w_im))`` copies nothing, and neither does naming the two parts,
    ``run(w_re=..., w_im=...)``.
    """

    def __init__(
        self, inner: Any, meta: SplitComplexMeta, names: Sequence[str],
        written: Iterable[str], title: str,
    ) -> None:
        pairs = {
            name: meta.split_map[name]
            for name in meta.complex_params
            if {*names}.issuperset({*meta.split_map[name]} - meta.unused)
        }
        super().__init__(inner, pairs, names, title)
        self._meta = meta
        self._written = frozenset(written)

    def _again(self, inner: Any) -> SplitComplexCompiled:
        return SplitComplexCompiled(
            inner, self._meta, self._given, self._written, self._title
        )

    def _split(
        self, given: dict[str, Any], *, keeps: str = ""
    ) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
        """The arguments of the split kernel, and the complex arrays it stores into."""
        from loopty.ir.contract import disjoint_arguments

        out: dict[str, Any] = {}
        back: dict[str, tuple[Any, Any]] = {}
        whole: list[str] = []
        for name, value in given.items():
            pair = self._pairs.get(name)
            if pair is None:
                out[name] = value
                continue
            if isinstance(value, tuple):
                if len(value) != 2:
                    raise TypeError(
                        f"{name} is complex: pass the complex array, or its parts as "
                        f"({name}_re, {name}_im), not a tuple of {len(value)}"
                    )
                out.update(self._taken(pair, value))
                continue
            array = self._complex_array(name, value)
            if keeps and array is not None:
                raise TypeError(
                    f"{keeps} keeps the arrays it is given, and the parts of the "
                    f"complex {name} would be copies. Pass two real arrays, "
                    f"{name}=({name}_re, {name}_im)"
                )
            parts = _parts_of(value, self._meta.real_dtypes[name])
            out.update(self._taken(pair, parts))
            if array is None:
                continue
            whole.append(name)
            if not self._written.isdisjoint(pair):
                if not array.flags.writeable:
                    raise ValueError(
                        f"the kernel stores into {name}, and the array is read-only"
                    )
                back[name] = array, parts
        if back:
            disjoint_arguments(given, {*back, *self._written})
        return out, back

    def _taken(self, pair: tuple[str, str], values: Any) -> dict[str, Any]:
        """The parts the kernel has a parameter for."""
        unused = self._meta.unused
        return {
            part: value
            for part, value in zip(pair, values, strict=True)
            if part not in unused
        }

    def _complex_array(self, name: str, value: Any) -> Any | None:
        """The numpy array of a complex argument, or ``None`` for a number."""
        from loopty.backends.compiled import on_a_device

        array = _cells(value)
        if on_a_device(array):
            raise TypeError(
                f"{name} is a complex array on the device, and the kernel takes its "
                f"two parts. Make them once and keep them: {name}=({name}.real, "
                f"{name}.imag)"
            )
        if not isinstance(array, np.ndarray) or not array.ndim:
            return None
        single = self._meta.real_dtypes[name] is np.float32
        want = np.complex64 if single else np.complex128
        if array.dtype != want:
            real = array.dtype.kind != "c"
            raise TypeError(
                f"{name} holds {array.dtype}, and the kernel takes {name} as "
                f"{want.__name__}: pass {name}.astype(np.{want.__name__})"
                + (f", or its parts as ({name}_re, {name}_im)" if real else "")
            )
        return array


def taking_arguments(inner: Any, schedule: Schedule) -> Any:
    """``inner``, a build of ``schedule``, called with the arrays of its kernel."""
    names, title = schedule._term.param_names, schedule._term.name
    state = schedule.__dict__
    for meta in reversed(state.get("_storage_metas", ())):
        from loopty.schedule.quantize_storage import StoredCompiled

        inner = StoredCompiled(inner, meta, names, title)
        names = inner._names
    meta = state.get("_split_complex_meta")
    if meta is None or not meta.complex_params:
        return inner
    written = {stmt.assignee.array for stmt in schedule._term.stmts}
    return SplitComplexCompiled(inner, meta, names, written, title)


# }}}
