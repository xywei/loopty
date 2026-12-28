"""What ``quantize()`` and ``quantize_storage()`` check before they claim it.

:func:`half_step` bounds the rounding of :class:`Rounding`, the object the packing code
rounds with. :func:`check_nearest` checks a conversion to fp16 or bf16 at every number
of the format. :func:`check_kernel` reads the kernel that was made: a polynomial
identity for one term of its sum, and isl for the cells. :func:`check_packed` compares
what the packing code stored with where the kernel reads it. Each raises
:class:`NotSo` with what it found.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np

__all__ = [
    "NotSo",
    "Rounding",
    "check_kernel",
    "check_nearest",
    "check_packed",
    "half_step",
    "rounded_up",
    "stored_cells",
]


class NotSo(ValueError):
    """A statement that a check found false, with where."""


# {{{ rounding


@dataclass(frozen=True)
class Rounding:
    """Whole numbers ``low..high`` times a scale, in fp32: how a block is rounded."""

    divisor: int
    low: int
    high: int
    least: float = 1e-30

    def scale(self, peak: Any) -> Any:
        """The factor of a block whose largest absolute number is ``peak``.

        Near the largest fp32 number, ``peak / divisor`` can round up so far that
        ``divisor`` times it is an infinity. The next smaller number is the scale then.
        """
        scale = np.maximum(
            peak / np.float32(self.divisor), np.float32(self.least)
        ).astype(np.float32)
        with np.errstate(over="ignore"):
            lost = np.isinf(scale * np.float32(self.divisor))
        return np.where(lost, np.nextafter(scale, np.float32(0)), scale)

    def stored(self, values: Any, scale: Any) -> np.ndarray:
        """``values / scale`` to the nearest whole number, clipped."""
        return np.clip(
            np.rint(values / scale), float(self.low), float(self.high)
        ).astype(np.int8)


def half_step(rounding: Rounding, dtype: Any = np.float32) -> Fraction:
    """``c`` with ``|w - scale * q| <= c * scale`` for every finite ``w``, exactly.

    The scale is at least ``peak / divisor * (1 - u)``, ``u`` the unit roundoff of
    ``dtype``, or the number below that, which takes off ``2 * u`` more. So
    ``|w| / scale`` is at most ``reach``. The quotient is rounded once
    before it goes to the nearest whole number, which moves it by ``reach * u``. Where
    that leaves it below ``high + 1/2``, nothing is clipped.
    """
    info = np.finfo(dtype)
    u = Fraction(float(info.eps)) / 2
    least = Fraction(float(np.dtype(dtype).type(rounding.least)))
    if least < Fraction(float(info.smallest_normal)):
        raise NotSo(f"the least scale {rounding.least} is no normal number")
    reach = Fraction(rounding.divisor) / (1 - u) / (1 - 2 * u)
    end = min(rounding.high, -rounding.low)
    if reach * (1 + u) >= end + Fraction(1, 2):
        raise NotSo(
            f"a number of {rounding.divisor} scales is clipped to {end}, since the "
            f"scale is the largest number / {rounding.divisor}"
        )
    return Fraction(1, 2) + reach * u


def rounded_up(c: Fraction) -> tuple[Fraction, str]:
    """``c`` as ``1/2 + 2**-k``, no smaller, and the text of that."""
    more = c - Fraction(1, 2)
    k = 0
    while Fraction(1, 2 ** (k + 1)) >= more:
        k += 1
    return Fraction(1, 2) + Fraction(1, 2**k), f"(1/2 + 2**-{k})"


@cache
def check_nearest(storage: str, bits: int, least: int) -> int:
    """Check that ``storage`` rounds to nearest, at each of its numbers.

    A conversion that never decreases is decided by its values at the numbers of the
    format and on both sides of each midpoint. There the difference is also compared
    with ``max(2**-bits * |w|, 2**-least)``. Returns how many numbers there are.
    """
    from loopty.backends.c_isa_simd import decode_bf16_u16, encode_bf16_u16

    pattern = np.arange(2**15, dtype=np.uint16)
    if storage == "fp16":
        held = pattern.view(np.float16).astype(np.float64)

        def convert(x: np.ndarray) -> np.ndarray:
            return x.astype(np.float16).astype(np.float64)
    else:
        with np.errstate(invalid="ignore"):  # the nans, which are left out below
            held = decode_bf16_u16(pattern).astype(np.float64)

        def convert(x: np.ndarray) -> np.ndarray:
            return decode_bf16_u16(encode_bf16_u16(x)).astype(np.float64)

    held = held[np.isfinite(held)]
    below = held
    above = np.append(held[1:], 2 * held[-1] - held[-2])
    middle = (below + above) / 2  # exact: these numbers have at most 12 bits
    even = np.where(np.arange(held.size) % 2 == 0, below, above)
    ends = slice(None, -1)  # past the last midpoint is an infinity
    with np.errstate(over="ignore"):
        tried = [
            (held, held),
            (np.nextafter(middle, 0), below),
            (middle[ends], even[ends]),
            (np.nextafter(middle, np.inf)[ends], above[ends]),
        ]
        for given, wanted in tried:
            for sign in (1.0, -1.0):
                wrong = convert(sign * given) != sign * wanted
                if wrong.any():
                    at = int(np.argmax(wrong))
                    raise NotSo(
                        f"{sign * given[at]!r} is stored in {storage} as "
                        f"{convert(sign * given)[at]!r}, not {sign * wanted[at]!r}"
                    )
    far = middle - below
    if (far > np.maximum(2.0**-bits * middle, 2.0**-least)).any():
        raise NotSo(f"{storage} has numbers further apart than its bound says")
    return int(held.size)


# }}}


# {{{ the cells


def stored_cells(
    scheme: Any, *, k_tile: int | None, batched: bool
) -> dict[str, tuple[Any, ...]]:
    """Where the packing code keeps what belongs to ``(p, row, k)``, by role.

    ``p`` is the row of a batch, ``row`` and ``k`` the cell of the weights. Nothing
    relies on these terms alone: isl compares them with the kernel and the layout, and
    :func:`check_packed` with arrays that were packed.
    """
    from pymbolic.primitives import FloorDiv, Remainder, Variable

    p, row, k = (Variable(name) for name in ("p", "row", "k"))
    tile, at = FloorDiv(row, scheme.row_tile), Remainder(row, scheme.row_tile)
    batch = (p,) if batched else ()
    out = {"out": (*batch, tile, at), "bias": (tile, at)}
    if scheme.is_w7a8:
        each = (k,) if k_tile is None else (FloorDiv(k, k_tile), Remainder(k, k_tile))
        inner = each if k_tile is None else (each[0], at, each[1])
        return {
            **out, "weight": (tile, *((at, k) if k_tile is None else inner)),
            "w_scale": (tile, at), "x": (*batch, *each), "x_scale": batch,
            "x_sum": batch,
        }
    block, inside = FloorDiv(k, scheme.group_size), Remainder(k, scheme.group_size)
    return {
        **out, "weight": (tile, block, at, inside), "w_scale": (tile, block, at),
        "x": (block, *batch, inside), "x_scale": (block, *batch),
        "x_sum": (block, *batch),
    }


# }}}


# {{{ the kernel


@dataclass
class _Atoms:
    """The array reads of an expression, each a variable of a polynomial."""

    roles: Mapping[str, str]
    reads: dict[str, tuple[str, tuple[Any, ...], str]] = field(default_factory=dict)
    sums: dict[str, Any] = field(default_factory=dict)

    def _named(self, table: dict[str, Any], start: str, value: Any) -> Any:
        from pymbolic.primitives import Variable

        for name, known in table.items():
            if str(known) == str(value):
                return Variable(name)
        table[(name := f"{start}{len(table)}")] = value
        return Variable(name)

    def _read(self, node: Any, how: str = "") -> Any:
        from loopty.ir.expr import SUBSCRIPT_TYPES

        name, index = getattr(node, "name", None), ()
        if isinstance(node, SUBSCRIPT_TYPES):
            name = node.aggregate.name
            index = node.index if isinstance(node.index, tuple) else (node.index,)
        if name not in self.roles:
            raise NotSo(f"the kernel reads {node}, which the packing does not make")
        return self._named(self.reads, "a", (self.roles[name], index, how))

    def walk(self, node: Any) -> Any:
        from loopty.ir.expr import (
            CALL_TYPES,
            SUBSCRIPT_TYPES,
            VAR_TYPES,
        )
        from loopty.ir.term import Reduction
        from loopty.schedule.batch_lift import _rebuild_expr_children

        if isinstance(node, np.integer):
            return int(node)
        if isinstance(node, float | np.floating) and float(node).is_integer():
            return int(node)
        if isinstance(node, Reduction):
            if node.op != "sum" or node.clause is not None:
                raise NotSo(f"{node} is no plain sum")
            return self._named(self.sums, "s", node)
        if isinstance(node, SUBSCRIPT_TYPES | VAR_TYPES):
            return self._read(node)
        if isinstance(node, CALL_TYPES):
            name, args = getattr(node.function, "name", ""), node.parameters
            if name == "cast" and np.asarray(args[1]).dtype in (np.int32, np.int64):
                return self.walk(args[0])  # of 8 bits, so it stays as it is
            if name in ("bit_and", "rshift"):
                return self._read(args[0], f"{name} {int(args[1])}")
            raise NotSo(f"the kernel computes {node}, which is not in the identity")
        return _rebuild_expr_children(node, self.walk)

    def polynomial(self, node: Any) -> dict[Any, int]:
        from loopty.ir.layout import polynomial

        found = polynomial(self.walk(node))
        if found is None:
            raise NotSo(f"{node} is no polynomial")
        return found

    def role(self, name: str) -> str:
        return self.reads[name][0]


def _names(monomial: Any) -> list[str]:
    return [name for name, power in monomial for _ in range(power)]


def _plus(into: dict[Any, int], names: Sequence[str], factor: int) -> None:
    key = tuple(sorted((name, names.count(name)) for name in set(names)))
    into[key] = into.get(key, 0) + factor


def _one_term(
    atoms: _Atoms, expr: Any, shift: int
) -> tuple[dict[Any, int], list[tuple[str, str]], Any]:
    """What ``expr`` adds outside its sum, the products in the sum, and the sum.

    ``expr`` has to be ``w_scale * x_scale * (sum - shift * x_sum)`` in some form. With
    ``x_sum`` the sum of the same ``x``, each term is a polynomial in the numbers of
    one place, and it is compared with ``w_scale * (w - shift) * x_scale * x``.
    """
    whole = atoms.polynomial(expr)
    if len(atoms.sums) != 1:
        raise NotSo(f"the kernel has {len(atoms.sums)} sums in one statement, not 1")
    ((name, reduction),) = atoms.sums.items()
    body = atoms.polynomial(reduction.body)
    pairs = []
    for monomial in body:
        by_role = {atoms.role(n): n for n in _names(monomial)}
        if set(by_role) != {"weight", "x"} or len(_names(monomial)) != 2:
            raise NotSo(f"{reduction.body} is no sum of products weight * x")
        pairs.append((by_role["weight"], by_role["x"]))
    outside: dict[Any, int] = {}
    term: dict[Any, int] = {}
    factors: set[str] = set()
    for monomial, factor in whole.items():
        names = _names(monomial)
        summed = [
            n for n in names if n == name or n in atoms.reads
            and atoms.role(n) == "x_sum"
        ]
        if not summed:
            outside[monomial] = factor
            continue
        rest = list(names)
        rest.remove(summed[0])
        factors.update(rest)
        if summed[0] == name:
            for inner, by in body.items():
                _plus(term, [*rest, *_names(inner)], factor * by)
        else:
            for _w, x in pairs:
                _plus(term, [*rest, x], factor)
    scales = sorted(factors)
    if sorted(atoms.role(n) for n in scales if n in atoms.reads) != [
        "w_scale", "x_scale"
    ]:
        raise NotSo("the sum is not multiplied by one w_scale and one x_scale")
    wanted: dict[Any, int] = {}
    for w, x in pairs:
        _plus(wanted, [*scales, w, x], 1)
        _plus(wanted, [*scales, x], -shift)
    term, wanted = ({k: v for k, v in t.items() if v} for t in (term, wanted))
    if term != wanted:
        def said(poly: dict[Any, int]) -> str:
            return " + ".join(
                "*".join([str(v), *(atoms.role(n) for n in _names(k))])
                for k, v in sorted(poly.items())
            )
        raise NotSo(f"one term of the sum is {said(term)}, not {said(wanted)}")
    return outside, pairs, reduction


def _half_of(how: str, scheme: Any) -> int:
    """How far the weight that ``how`` takes out of a byte is from the byte's index."""
    halves = {"": 0, "bit_and 15": 0, "rshift 4": (scheme.group_size or 0) // 2}
    if how not in halves or bool(how) != scheme.is_q4:
        raise NotSo(f"the weights are read by {how or 'the whole byte'}")
    return halves[how]


def _same(one: Any, other: Any, needed: Any) -> bool:
    from loopty.verify.window import _aligned

    one, other, needed = _aligned(one, other, needed)
    given = needed.params()
    return bool(one.intersect_params(given).is_equal(other.intersect_params(given)))


def check_kernel(
    term: Any, scheme: Any, layout: Any, *, k_tile: int | None, batched: bool,
    names: Mapping[str, str], words: int,
) -> dict[str, Any]:
    """Check that ``term`` is the product of the numbers its inputs stand for.

    ``names`` gives the role of each parameter. ``words`` is how many weights the sums
    of one row are to hold in int32. Returns what was decided, for the fact.
    """
    import islpy as isl
    from pymbolic.primitives import Product, Sum

    from loopty.ir.flow import access_relation, expr_text

    cells = stored_cells(scheme, k_tile=k_tile, batched=batched)
    params = dict(term.params)
    arrays = {role: name for name, role in names.items()}
    *first, last = term.stmts
    if len(first) > 1 or any(s.guard is not None or s.lets for s in term.stmts):
        raise NotSo("the kernel has other statements than the product")
    if any(s.assignee.array != arrays["out"] for s in term.stmts):
        raise NotSo("the kernel stores into something else than its output")

    # one term of the sum
    atoms = _Atoms(names)
    outside, pairs, reduction = _one_term(atoms, last.expr, scheme.zero_point_shift)
    bias = "bias" in arrays
    begin = outside
    if first:
        (init,) = first
        kept = _Atoms(names)
        begin = kept.polynomial(init.expr)
        own = [n for n, read in atoms.reads.items() if read[0] == "out"]
        if (
            init.kind != "assign" or last.kind != "accumulate"
            or outside != {((name, 1),): 1 for name in own}
            or any(
                str(atoms.reads[n][1]) != str(tuple(last.assignee.indices))
                for n in own
            )
        ):
            raise NotSo("the blocks of a row are not added up")
    else:
        init, kept = last, atoms
        if last.kind != "assign":
            raise NotSo("the kernel adds to an output that nothing sets")
    at_bias = [n for n, read in kept.reads.items() if read[0] == "bias"]
    if begin != {((name, 1),): 1 for name in at_bias} or len(at_bias) != bias:
        raise NotSo("the kernel starts a row with something else than the bias")

    # which cells the term reads, for each turn of the loops
    loops = (*last.inames, *reduction.inames)
    domain = reduction.domain
    sizes = " and ".join(["0 = 0", *(f"{size} >= 0" for size in term.sizes)])
    head = f"[{', '.join(term.sizes)}] -> " if term.sizes else ""
    needed = isl.Set(f"{head}{{ : {sizes} }}")
    logical = isl.Set("{ [p, row, k] }")

    def reached(indices: Sequence[Any], over: Any = domain, by: Any = loops) -> Any:
        return access_relation(by, over, tuple(indices))

    def kept_at(role: str) -> Any:
        return access_relation(("p", "row", "k"), logical, cells[role])

    packed = layout.isl_map
    packed = packed.project_out(
        isl.dim_type.param, 0, packed.dim(isl.dim_type.param)
    )
    plain = access_relation(
        ("p", "row", "k"), isl.Set("{ [p, row, k] : row >= 0 and k >= 0 }"),
        cells["weight"],
    )
    rows = isl.Map("{ [p, row, k] -> [row, k] }")
    if not rows.apply_range(packed).is_equal(plain):
        raise NotSo(f"{layout.name} puts a weight elsewhere than the kernel expects")

    out = last.assignee.indices
    batch = out[0] if batched else 0
    whole = None
    for w, x in pairs:
        _role, index, how = atoms.reads[w]
        index = (*index[:-1], Sum((index[-1], _half_of(how, scheme))))
        found = reached((batch,)).flat_range_product(
            reached(index).apply_range(packed.reverse())
        )
        if not (found.is_single_valued() and found.is_injective()):
            raise NotSo(f"{arrays['weight']} is read twice at one cell")
        reads = [(x, atoms.reads[x][0]), *(
            (name, read[0]) for name, read in atoms.reads.items()
            if read[0] in ("w_scale", "x_scale", "x_sum")
        )]
        wanted = [(atoms.reads[name][1], role) for name, role in reads]
        for indices, role in [*wanted, (out, "out")]:
            if not indices and not cells[role]:
                continue  # one number for the whole product
            if len(indices) != len(cells[role]) or not _same(
                found.apply_range(kept_at(role)), reached(indices), needed
            ):
                raise NotSo(
                    f"{arrays[role]} is read at a cell that does not belong to the "
                    "weight it is multiplied with"
                    if role != "out"
                    else f"a row is stored at another cell of {arrays['out']}"
                )
        if whole is not None and not whole.range().is_disjoint(found.range()):
            raise NotSo("a weight is counted twice")
        whole = found if whole is None else whole.union(found)
    assert whole is not None

    # names of their own, since a size of the kernel may be called k
    w_axes = params[arrays["weight"]].axes
    out_axes = params[arrays["out"]].axes
    per_block = 1 if scheme.is_w7a8 and k_tile is None else k_tile or scheme.group_size
    many = expr_text(Product((per_block, w_axes[-1 if per_block == 1 else 1])))
    height = expr_text(Product((scheme.row_tile, out_axes[-2])))
    batches = expr_text(out_axes[0]) if batched else "1"
    rows_box = f"0 <= p_ < {batches} and 0 <= row_ < {height}"
    box = isl.Set(f"{head}{{ [p_, row_, k_] : {rows_box} and 0 <= k_ < {many} }}")
    if not _same(whole.range(), box, needed):
        raise NotSo("the sum leaves out a weight, or reads one that is not there")

    # each row is set once, before anything is added to it
    starts = reached(init.assignee.indices, init.domain, init.inames)
    every = isl.Set(f"{head}{{ [p_, row_, k_] : {rows_box} and k_ = 0 }}")
    if not starts.is_injective() or not _same(
        starts.range(), kept_at("out").intersect_domain(every).range(), needed
    ):
        raise NotSo("the kernel does not set each row once")
    if at_bias:
        index = kept.reads[at_bias[0]][1]
        spot = isl.Map("{ [p, row, k] -> [p, row, k] : k = 0 }")
        spot = spot.apply_range(kept_at("out")).reverse()
        if not _same(
            starts.apply_range(spot).apply_range(kept_at("bias")),
            reached(index, init.domain, init.inames), needed,
        ):
            raise NotSo("a row starts with the bias of another one")
    if first:
        _set_before_added(init, last, reached)
    if scheme.zero_point_shift:
        (total,) = [read[1] for read in atoms.reads.values() if read[0] == "x_sum"]
        once = reached((*out, *total), last.domain, last.inames)
        if not once.is_injective():
            raise NotSo(f"{arrays['x_sum']} is subtracted twice")

    # what the sums hold in int32
    low, high = (scheme.qmin, scheme.qmax)
    shift = scheme.zero_point_shift
    # the sum, shift * x_sum, and their difference
    most = 127 * max(abs(low + shift), abs(high + shift), shift, abs(low), abs(high))
    if most * words > np.iinfo(np.int32).max:
        raise NotSo(f"the sum of {words} products does not fit int32")
    return {
        "products_per_term": len(pairs), "weights_per_sum": words, "cells": str(box),
    }


def _set_before_added(init: Any, last: Any, reached: Any) -> None:
    """Whether a row is set before a block is added to it, in the order written."""
    import islpy as isl

    shared = 0
    for one, other in zip(init.inames, last.inames, strict=False):
        if one != other or init.order[shared] != last.order[shared]:
            break
        shared += 1
    if init.order[shared] >= last.order[shared]:
        raise NotSo("a block is added to a row before it is set")
    meets = reached(init.assignee.indices, init.domain, init.inames).apply_range(
        reached(last.assignee.indices, last.domain, last.inames).reverse()
    )
    left = ", ".join(f"i{k}" for k in range(len(init.inames)))
    right = ", ".join(f"j{k}" for k in range(len(last.inames)))
    same = " and ".join(["0 = 0", *(f"i{k} = j{k}" for k in range(shared))])
    if not meets.is_subset(isl.Map(f"{{ [{left}] -> [{right}] : {same} }}")):
        raise NotSo("a block is added to a row that another turn sets")


# }}}


# {{{ the packing code


def _byte(value: np.ndarray, how: str) -> np.ndarray:
    return {"": value, "bit_and 15": value & 15, "rshift 4": value >> 4}[how]


def check_packed(
    scheme: Any, *, k_tile: int | None, pack: Any, quantize: Any,
    step: Fraction, x_step: Fraction,
) -> tuple[int, int]:
    """Pack two arrays and compare each number with where the kernel reads it.

    ``pack`` makes the weights and ``quantize`` the activations. Every block has a
    scale of its own, so that a number from another place, with another scale or
    another zero point is further from its input than ``step`` scales. float64 holds
    all of these numbers exactly.
    """
    from pymbolic import evaluate

    wide = 2 * math.lcm(scheme.group_size or 2, k_tile or 1)
    block = wide if scheme.is_w7a8 else scheme.group_size
    rng = np.random.default_rng(0)
    m, nt = 2 * scheme.row_tile, 3

    def drawn(count: int) -> np.ndarray:
        size = 2.0 ** rng.uniform(-3, 3, (count, wide // block))
        numbers = rng.uniform(-1, 1, (count, wide)) * np.repeat(size, block, axis=1)
        return numbers.astype(np.float32)

    def places(count: int, name: str, batched: bool) -> Any:
        cells = stored_cells(scheme, k_tile=k_tile, batched=batched)
        rows, k = np.indices((count, wide)).reshape(2, -1)
        env = {"p": 0 * k, "row": 0 * k, "k": k, name: rows}

        def at(role: str) -> tuple[Any, ...]:
            # one number for the whole product is kept in an array of one
            return tuple(evaluate(i, env) for i in cells[role]) or (0 * k,)

        return at

    def compare(given: np.ndarray, q: Any, scale: Any, by: Fraction, what: str) -> None:
        given = given.reshape(-1)
        far = np.abs(given.astype(np.float64) - q * scale.astype(np.float64))
        wrong = ~(far <= float(by) * scale.astype(np.float64))
        if wrong.any():
            i = int(np.argmax(wrong))
            raise NotSo(
                f"{what} {given[i]!s} is stored as {q[i]} * {scale[i]!s}, more than "
                f"{float(by):.7f} of the scale away"
            )

    given = drawn(m)
    # zeros and numbers below the least scale are rounded like any other
    small = np.where(np.arange(m)[:, None] % 2, given * 1e-31, 0 * given)
    at = places(m, "row", True)
    for w in (given, small.astype(np.float32)):
        packed = pack(w)
        index = at("weight")
        if scheme.is_q4:
            half = scheme.group_size // 2
            byte = packed.w_q[(*index[:-1], index[-1] % half)]
            q = np.where(
                index[-1] < half, _byte(byte, "bit_and 15"), _byte(byte, "rshift 4")
            )
        else:
            q = packed.w_q[index]
        q = q.astype(np.int64) - scheme.zero_point_shift
        if not (scheme.qmin <= q.min() and q.max() <= scheme.qmax):
            raise NotSo(f"a weight is stored outside {scheme.qmin}..{scheme.qmax}")
        compare(w, q, packed.w_scale[at("w_scale")], step, "a weight")

    many = drawn(nt)
    for batched, x in ((True, many), (False, many[0])):
        made = quantize(x)
        at = places(nt if batched else 1, "p", batched)
        q = made.x_q[at("x")].astype(np.int64)
        if np.abs(q).max() > 127:
            raise NotSo("an activation is stored outside -127..127")
        compare(x, q, made.x_scale[at("x_scale")], x_step, "an activation")
        sums = np.zeros(made.x_sum.shape, np.int64)
        np.add.at(sums, at("x_sum"), q)
        if not np.array_equal(sums, made.x_sum):
            raise NotSo("x_sum is not the sum of the activations of its block")
    return m, wide


# }}}
