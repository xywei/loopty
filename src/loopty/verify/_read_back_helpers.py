"""Pure helper functions for :mod:`loopty.verify.read_back`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import islpy as isl

from loopty.verify import c_reader as c

_REAL = ("float32", "float64")
_SIGNED_INT_BITS: dict[str, int] = {
    "int8": 8,
    "int16": 16,
    "int32": 32,
    "int64": 64,
}
_SUB64_WIDE_TYPES: dict[str, tuple[str, ...]] = {
    "int8": ("int32", "int64"),
    "int16": ("int32", "int64"),
    "int32": ("int64",),
    "uint8": ("int32", "uint64"),
    "uint16": ("int32", "uint64"),
    "uint32": ("uint64",),
}


def _signed_abs_bittrick_arg(node: c.Expr) -> c.Expr | None:
    """Match Loopy's exact signed-int ``abs(x)`` bit-trick and return ``x``.

    Soundness invariant:
        For two's-complement signed integer type ``T`` of width ``B``,
        ``(x ^ (x >> (B - 1))) - (x >> (B - 1))`` equals ``loopty_abs_iB(x)``
        for all ``2^B`` values (including ``INT_MIN``, which wraps identically).
        For sub-32-bit signed types (``int8``/``int16``), Loopy promotes ``x``
        and the sign-extension mask ``x >> (B - 1)`` (or ``x >> 31``) to
        ``int32`` before XOR/add and casts back to ``T``. Matches ONLY when all
        three occurrences of ``x`` are identical.
    """
    target_type = node.type
    bits = _SIGNED_INT_BITS.get(target_type)
    if bits is None:
        return None
    inner = node
    promoted = False
    if (
        bits < 32
        and isinstance(node, c.Cast)
        and node.arg.type == "int32"
        and isinstance(node.arg, c.Op)
    ):
        inner = node.arg
        promoted = True
    if not isinstance(inner, c.Op) or inner.op != "+":
        return None
    lhs, rhs = inner.args
    if not (isinstance(lhs, c.Op) and lhs.op == "^"):
        return None
    x_part, shift_part = lhs.args
    if promoted:
        if not (
            isinstance(x_part, c.Cast)
            and x_part.type == "int32"
            and x_part.arg.type == target_type
            and isinstance(shift_part, c.Cast)
            and shift_part.type == "int32"
        ):
            return None
        x_expr = x_part.arg
        shift_lhs = shift_part.arg
        valid_shifts: tuple[int, ...] = (bits - 1, 31)
    else:
        x_expr = x_part
        shift_lhs = shift_part
        valid_shifts = (bits - 1,)
    if not (
        isinstance(shift_lhs, c.Op)
        and shift_lhs.op == ">>"
        and shift_lhs.args[0] == x_expr
        and isinstance(shift_lhs.args[1], c.Num)
        and shift_lhs.args[1].value in valid_shifts
    ):
        return None
    expected_rhs_shift: c.Expr = shift_part if promoted else shift_lhs
    if isinstance(rhs, c.Op) and rhs.op == "neg" and rhs.args[0] == expected_rhs_shift:
        return x_expr
    if (
        isinstance(rhs, c.Op)
        and rhs.op == "*"
        and isinstance(rhs.args[0], c.Num)
        and rhs.args[0].value == -1
        and rhs.args[1] == expected_rhs_shift
    ):
        return x_expr
    return None


def _strip_inner_modular_cast(node: c.Cast) -> c.Cast:
    """Drop redundant intermediate ``(int32)((T)(e))`` inside ``(T)(a op b)``.

    Soundness invariant:
        For narrow ``T in {int8, int16, uint8, uint16}`` and ring operations
        ``op in {+, -, *}``, ``((x mod 2^w) op y) mod 2^w == (x op y) mod 2^w``
        identically in ``Z / 2^w Z``. Applied ONLY when enclosed by an outer
        ``Cast(T, ...)`` of the identical narrow type ``T``.
    """
    if not (
        node.type in ("int8", "int16", "uint8", "uint16")
        and isinstance(node.arg, c.Op)
        and node.arg.type == "int32"
        and node.arg.op in ("+", "-", "*")
    ):
        return node
    target = node.type

    def _unwrap(arg: c.Expr) -> c.Expr:
        if (
            isinstance(arg, c.Cast)
            and arg.type == "int32"
            and isinstance(arg.arg, c.Cast)
            and arg.arg.type == target
            and arg.arg.arg.type == "int32"
        ):
            return arg.arg.arg
        return arg

    a, b = node.arg.args
    na, nb = _unwrap(a), _unwrap(b)
    if na is a and nb is b:
        return node
    return c.Cast(target, c.Op("int32", node.arg.op, (na, nb)))


def _int_minmax_operands(node: c.Expr) -> tuple[str, c.Expr, c.Expr] | None:
    """Return ``('min'|'max', a, b)`` for exact integer ternary min/max.

    Soundness invariant:
        Strictly restricted to integer types (``node.type in c.RANGES``) where
        ``a < b ? a : b`` and ``b < a ? b : a`` are mathematically identical;
        NEVER matches floating-point types where ``NaN`` and ``-0.0`` break
        commutativity.
    """
    if (
        not isinstance(node, c.Choice)
        or node.type not in c.RANGES
        or not isinstance(node.test, c.Op)
        or node.test.op not in ("<", ">")
    ):
        return None
    lhs, rhs = node.test.args
    if node.then == lhs and node.other == rhs:
        return ("min" if node.test.op == "<" else "max"), lhs, rhs
    return None


def _unwrap_wide_int_helper_cast(node: c.Expr) -> c.Expr | None:
    """Unwrap ``(T)(op_W((W)a, (W)b))`` back to ``op_T(a, b)`` for sub-64 ints.

    Soundness invariant:
        Accepted ONLY when every value of ``T`` embeds injectively and
        order-preservingly into ``W`` (``int{8,16} -> {int32, int64}``,
        ``int32 -> {int64}``, ``uint{8,16} -> {int32, uint64}``,
        ``uint32 -> {uint64}``), both widened operands cast directly from ``T``,
        and ``op`` is ``//``, ``mod``, or integer ``min``/``max``.
    """
    if not isinstance(node, c.Cast):
        return None
    allowed_wide = _SUB64_WIDE_TYPES.get(node.type)
    if allowed_wide is None or node.arg.type not in allowed_wide:
        return None
    wide = node.arg.type
    inner = node.arg
    target = node.type

    def _from_target(expr: c.Expr) -> c.Expr | None:
        if isinstance(expr, c.Cast) and expr.type == wide:
            if expr.arg.type == target:
                return expr.arg
            if expr.arg.type in c.RANGES:
                src_lo, src_hi = c.RANGES[expr.arg.type]
                tgt_lo, tgt_hi = c.RANGES[target]
                if tgt_lo <= src_lo and src_hi <= tgt_hi:
                    return c.convert(expr.arg, target)
        if isinstance(expr, c.Num) and expr.type == wide:
            lo, hi = c.RANGES[target]
            if lo <= expr.value <= hi:
                return c.Num(target, expr.value)
        return None

    if isinstance(inner, c.Op) and inner.op in ("//", "mod"):
        a = _from_target(inner.args[0])
        b = _from_target(inner.args[1])
        if a is not None and b is not None:
            return c.Op(target, inner.op, (a, b))
    mm = _int_minmax_operands(inner)
    if mm is not None:
        kind_op, lhs, rhs = mm
        a = _from_target(lhs)
        b = _from_target(rhs)
        if a is not None and b is not None:
            cmp_op = "<" if kind_op == "min" else ">"
            return c.Choice(target, c.binary(cmp_op, a, b), a, b)
    return None


def _parts(node: c.Expr) -> tuple[c.Expr, ...]:
    if isinstance(node, c.Op | c.Call):
        return node.args
    if isinstance(node, c.Cast):
        return (node.arg,)
    if isinstance(node, c.Choice):
        return node.test, node.then, node.other
    if isinstance(node, c.Read) and node.index is not None:
        return (node.index,)
    return ()


def _inside(node: c.Expr) -> Iterator[c.Expr]:
    yield node
    for part in _parts(node):
        yield from _inside(part)


def _iter_function_exprs(function: c.Function) -> Iterator[c.Expr]:
    """Yield every top-level expression appearing in ``function``."""

    def _visit_stmts(stmts: Sequence[c.Stmt]) -> Iterator[c.Expr]:
        for st in stmts:
            if isinstance(st, c.Assign):
                yield st.target
                yield st.value
            elif isinstance(st, c.If):
                yield st.test
                yield from _visit_stmts(st.body)
            elif isinstance(st, c.Loop):
                yield st.low
                yield st.high
                yield from _visit_stmts(st.body)

    for loc in function.locals:
        if loc.size is not None:
            yield loc.size
    yield from _visit_stmts(function.body)


def _used_names_in_function(function: c.Function) -> set[str]:
    """Return every identifier referenced in ``function``'s locals and body."""
    names: set[str] = set()
    for expr in _iter_function_exprs(function):
        for part in _inside(expr):
            if isinstance(part, c.Var | c.Read):
                names.add(part.name)
    return names


def _function_uses_float(function: c.Function) -> bool:
    """Return True if ``function`` declares or computes any non-integer value.

    C99 ``FP_CONTRACT`` only governs floating-point multiply-add contraction; a
    function whose parameters, tables, locals, and expressions are all strictly
    integer/boolean types has exact arithmetic with zero rounding.
    """
    for param in (*function.params, *function.locals):
        if param.type not in c.RANGES:
            return True
    for table in function.tables:
        if table.type not in c.RANGES:
            return True
    for expr in _iter_function_exprs(function):
        for part in _inside(expr):
            if part.type not in c.RANGES:
                return True
    return False


def _one_value(a: Any, b: Any) -> bool:
    """Whether two literals are one value: ``-0.0`` is not ``0.0``."""
    return (
        repr(a) == repr(b)
        if isinstance(a, float) and isinstance(b, float)
        else (a == b)
    )


def _narrows(node: c.Expr) -> bool:
    """Whether the kernel itself asks for an integer type that may cut a value."""
    if not isinstance(node, c.Cast) or node.type not in c.RANGES:
        return False
    least, most = c.RANGES.get(node.arg.type, (-1 << 64, 1 << 64))
    return least < c.RANGES[node.type][0] or most > c.RANGES[node.type][1]


def _is_minus_one(node: c.Expr, kind: str) -> bool:
    if isinstance(node, c.Num):
        if kind in ("uint32", "uint64"):
            return node.value == c.RANGES[kind][1]
        return node.value == -1
    if (
        kind in ("uint32", "uint64")
        and isinstance(node, c.Cast)
        and node.type == kind
        and isinstance(node.arg, c.Num)
        and node.arg.value == -1
    ):
        return True
    return False


def _collapse_lossless_int_cast_chain(node: c.Cast) -> c.Cast:
    """Collapse ``(outer)((mid)(x))`` -> ``(outer)(x)`` when ``x -> mid`` is lossless.

    Soundness invariant:
        Applied ONLY when ``x.type``, ``mid``, and ``outer`` are all integer
        types in ``c.RANGES`` and every value representable in ``x.type`` lies
        within ``c.RANGES[mid]`` (e.g. ``int8 -> int16 -> int32`` or
        ``uint8 -> int16 -> int32``). Never strips any narrowing or
        sign-truncating cast.
    """
    if (
        node.type in c.RANGES
        and isinstance(node.arg, c.Cast)
        and node.arg.type in c.RANGES
        and node.arg.arg.type in c.RANGES
    ):
        src_lo, src_hi = c.RANGES[node.arg.arg.type]
        mid_lo, mid_hi = c.RANGES[node.arg.type]
        if mid_lo <= src_lo and src_hi <= mid_hi:
            return c.Cast(node.type, node.arg.arg)
    return node


def _commute_signed_narrow_rshift_widen(node: c.Cast) -> c.Expr:
    """Normalize ``(int32)(x_i8 >> s)`` -> ``((int32)x_i8) >> s`` for ``0 <= s < 32``.

    Soundness invariant:
        Two's-complement sign extension from ``int8``/``int16`` to ``int32``
        commutes identically with arithmetic right-shift by any constant
        ``0 <= s < 32`` (including ``s >= width - 1``, where both return ``-1``
        for negative inputs and ``0`` for non-negative inputs).
    """
    if (
        node.type == "int32"
        and isinstance(node.arg, c.Op)
        and node.arg.op == ">>"
        and node.arg.type in ("int8", "int16")
        and isinstance(node.arg.args[1], c.Num)
        and 0 <= int(node.arg.args[1].value) < 32
    ):
        return c.Op(
            "int32",
            ">>",
            (
                c.convert(node.arg.args[0], "int32"),
                c.Num("int32", int(node.arg.args[1].value)),
            ),
        )
    return node


def _negated(node: c.Expr) -> c.Expr:
    """Normalize exact IEEE-754/integer negation and subtraction forms."""
    if isinstance(node, c.Cast):
        node = _collapse_lossless_int_cast_chain(node)
        commuted = _commute_signed_narrow_rshift_widen(node)
        if commuted is not node:
            return commuted
        stripped = _strip_inner_modular_cast(node)
        if stripped is not node:
            node = stripped
        inside = _negated(node.arg)
        return c.convert(inside, node.type) if isinstance(inside, c.Num) else node
    ring = node.type in _REAL or node.type in ("int32", "int64", "uint32", "uint64")
    if not (isinstance(node, c.Op) and ring):
        return node
    if node.op == "*":
        one, other = node.args
        if _is_minus_one(one, node.type):
            return _negated(c.Op(node.type, "neg", (other,)))
    elif node.op == "neg":
        arg = _negated(node.args[0])
        if isinstance(arg, c.Num):
            if node.type in ("uint32", "uint64"):
                mask = c.RANGES[node.type][1]
                return c.Num(node.type, (-arg.value) & mask)
            return c.Num(node.type, -arg.value)
        if isinstance(arg, c.Op) and arg.op == "neg":
            return arg.args[0]
        if isinstance(arg, c.Op) and arg.op == "*" and node.type not in (
            "uint32",
            "uint64",
        ):
            u, v = arg.args
            if isinstance(u, c.Num) and u.value != 0 and u.value == u.value:
                return _negated(
                    c.Op(node.type, "*", (c.Num(node.type, -u.value), v))
                )
        return c.Op(node.type, "neg", (arg,))
    elif node.op == "-":
        lhs, rhs = node.args
        return c.Op(node.type, "+", (lhs, _negated(c.Op(node.type, "neg", (rhs,)))))
    return node


def _typed(node: c.Expr) -> str:
    text = c.show(node)
    return f"{text if len(text) < 200 else text[:200] + '...'} ({node.type})"


def _example(points: isl.Set) -> str:
    """One point of a set, with the sizes."""
    point = points.sample_point()
    space = point.get_space()
    return ", ".join(
        f"{space.get_dim_name(kind, k)} = {point.get_coordinate_val(kind, k)}"
        for kind in (isl.dim_type.param, isl.dim_type.set)
        for k in range(space.dim(kind))
    ) or "its one point"
