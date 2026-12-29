"""Term IR pattern detection for widening integer dot-product reductions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .spec import DotSpec, _normalize_isa, range_for_type


@dataclass(frozen=True)
class DetectedDot:
    """A widening integer dot-product reduction detected in Loopty Term IR."""

    stmt_id: str
    reduction_iname: str
    lhs_array: str
    rhs_array: str
    spec: DotSpec
    outer_inames: tuple[str, ...] = ()
    batch_iname: str | None = None
    lhs_indices: tuple[Any, ...] = ()
    rhs_indices: tuple[Any, ...] = ()


def _int_const(expr: Any) -> int | None:
    import numpy as np

    if isinstance(expr, bool):
        return None
    if isinstance(expr, int | np.integer):
        return int(expr)
    return None


def _const_acc_bits(expr: Any) -> int | None:
    import numpy as np

    if isinstance(expr, np.integer):
        return int(expr.dtype.itemsize * 8)
    return None


def _isl_iname_extent(domain: Any, iname: str) -> int | None:
    import islpy as isl

    if domain is None:
        return None
    try:
        names = list(domain.get_var_names(isl.dim_type.set))
        if iname not in names:
            return None
        dim = names.index(iname)
        lo_v = domain.dim_min_val(dim)
        hi_v = domain.dim_max_val(dim)
        if lo_v.is_int() and hi_v.is_int():
            lo = int(lo_v.to_python())
            hi = int(hi_v.to_python())
            if hi >= lo:
                return hi - lo + 1
    except Exception:  # noqa: BLE001
        return None
    return None


def _linear_offset_in(expr: Any, var_name: str) -> int | None:
    """If ``expr == var_name + c`` (with integer ``c``), return ``c`` else ``None``."""
    from lanky.terms import Add, Var

    from loopty.ir.expr import (
        ADD_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, VAR_TYPES | Var) and expr.name == var_name:
        return 0
    if isinstance(expr, ADD_TYPES | Add):
        found_var = False
        offset = 0
        for child in expr.children:
            c = _int_const(child)
            if c is not None:
                offset += c
            elif (
                isinstance(child, VAR_TYPES | Var)
                and child.name == var_name
                and not found_var
            ):
                found_var = True
            else:
                return None
        return offset if found_var else None
    return None


@dataclass(frozen=True)
class _ParsedFactor:
    array: str
    indices: tuple[Any, ...]
    k_offset: int
    value_range: tuple[int, int]
    nibble_kind: str | None  # None | "lo" | "hi"
    bias: int
    acc_bits: int | None


def _unwrap_factor(
    expr: Any,
    k_name: str,
    array_types: dict[str, Any],
) -> _ParsedFactor | None:
    """Parse a dot-product factor (widened subscript or nibble extract + bias)."""
    from lanky.terms import Add, Var

    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_AND_TYPES,
        CALL_TYPES,
        RIGHT_SHIFT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    bias = 0
    acc_bits: int | None = None
    cur = expr

    # Peel widening additive biases like (np.int32(0) + x[k]) or (np.int16(-8) + ...)
    while isinstance(cur, Add | ADD_TYPES):
        non_const: list[Any] = []
        for ch in cur.children:
            c = _int_const(ch)
            if c is not None:
                bias += c
                cb = _const_acc_bits(ch)
                if cb is not None:
                    acc_bits = max(acc_bits or 0, cb)
            else:
                non_const.append(ch)
        if len(non_const) != 1:
            return None
        cur = non_const[0]

    nibble_kind: str | None = None
    nibble_range: tuple[int, int] | None = None

    # Check bit_and(w[...], 15) / rshift(w[...], 4) or bitwise operators
    if isinstance(cur, CALL_TYPES):
        fn = getattr(cur.function, "name", "")
        params = getattr(cur, "parameters", ())
        if fn == "bit_and" and len(params) == 2:
            mask = _int_const(params[1])
            if mask is not None and mask >= 0:
                cur = params[0]
                nibble_range = (0, mask)
                if mask == 15:
                    nibble_kind = "lo"
        elif fn == "rshift" and len(params) == 2:
            shift = _int_const(params[1])
            if shift == 4:
                cur = params[0]
                nibble_range = (0, 15)
                nibble_kind = "hi"
    elif isinstance(cur, BITWISE_AND_TYPES) and len(cur.children) == 2:
        c0, c1 = _int_const(cur.children[0]), _int_const(cur.children[1])
        if c1 is not None and c1 >= 0:
            cur = cur.children[0]
            nibble_range = (0, c1)
            if c1 == 15:
                nibble_kind = "lo"
        elif c0 is not None and c0 >= 0:
            cur = cur.children[1]
            nibble_range = (0, c0)
            if c0 == 15:
                nibble_kind = "lo"
    elif isinstance(cur, RIGHT_SHIFT_TYPES):
        shift = _int_const(cur.shift)
        if shift == 4:
            cur = cur.shiftee
            nibble_range = (0, 15)
            nibble_kind = "hi"

    if not isinstance(cur, SUBSCRIPT_TYPES):
        return None
    if not isinstance(cur.aggregate, VAR_TYPES | Var):
        return None
    arr_name = cur.aggregate.name
    arr_type = array_types.get(arr_name)
    if arr_type is None:
        return None

    raw_idx = cur.index
    indices = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    if not indices:
        return None

    # Verify unit-stride linear access along k on the innermost axis
    k_offset = _linear_offset_in(indices[-1], k_name)
    if k_offset is None:
        return None

    if nibble_range is not None:
        lo, hi = nibble_range
    else:
        try:
            lo, hi = range_for_type(arr_type.dtype)
        except TypeError:
            return None

    return _ParsedFactor(
        array=arr_name,
        indices=indices,
        k_offset=k_offset,
        value_range=(lo + bias, hi + bias),
        nibble_kind=nibble_kind,
        bias=bias,
        acc_bits=acc_bits,
    )


def _parse_product_pair(
    node: Any,
    k_name: str,
    array_types: dict[str, Any],
) -> tuple[_ParsedFactor, _ParsedFactor] | None:
    from lanky.terms import Product

    from loopty.ir.expr import PRODUCT_TYPES

    if not isinstance(node, Product | PRODUCT_TYPES):
        return None
    if len(node.children) != 2:
        return None
    f0 = _unwrap_factor(node.children[0], k_name, array_types)
    f1 = _unwrap_factor(node.children[1], k_name, array_types)
    if f0 is None or f1 is None:
        return None
    return f0, f1


def _detect_batch_row_iname(
    stmt: Any,
    lhs_indices: tuple[Any, ...],
    rhs_indices: tuple[Any, ...],
) -> tuple[int, str | None]:
    """Detect a 4-row batched outer loop (extent 4 indexing one operand only)."""
    from lanky.terms import Var

    from loopty.ir.expr import VAR_TYPES

    def _var_names(idx_tuple: tuple[Any, ...]) -> set[str]:
        out: set[str] = set()
        for it in idx_tuple:
            if isinstance(it, VAR_TYPES | Var):
                out.add(it.name)
        return out

    lhs_vars = _var_names(lhs_indices)
    rhs_vars = _var_names(rhs_indices)
    for iname in reversed(getattr(stmt, "inames", ())):
        ext = _isl_iname_extent(stmt.domain, iname)
        if ext == 4 and ((iname in rhs_vars) ^ (iname in lhs_vars)):
            return 4, iname
    return 1, None


def _collect_term_reductions(expr: Any) -> list[Any]:
    """Collect all :class:`~loopty.ir.term.Reduction` nodes inside a Term expr."""
    import numpy as np

    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        IF_TYPES,
        POWER_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
    )
    from loopty.ir.term import Reduction

    found: list[Any] = []
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | bytes | np.number):
            continue
        if isinstance(cur, Reduction):
            found.append(cur)
            stack.append(cur.body)
            continue
        kids = getattr(cur, "children", None)
        if isinstance(kids, tuple):
            stack.extend(kids)
        elif callable(kids):
            stack.extend(kids())
        elif hasattr(cur, "parameters"):
            stack.extend(cur.parameters)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif isinstance(cur, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, POWER_TYPES):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, IF_TYPES):
            stack.append(cur.then)
            stack.append(cur.else_)
    return found


def detect_widening_dots(
    source: Any,
    *,
    isa: str = "wasm_simd128",
) -> tuple[DetectedDot, ...]:
    """Walk a Loopty ``Term``, ``Kernel``, or ``Schedule`` to detect widening dots."""
    from lanky.terms import Add

    from loopty.ir.expr import ADD_TYPES

    norm_isa = _normalize_isa(isa)
    term = getattr(source, "term", source)
    if not hasattr(term, "stmts") or not hasattr(term, "array_types"):
        raise TypeError(
            "detect_widening_dots expects a Schedule, Kernel, or Term, "
            f"got {type(source).__name__}"
        )

    from loopty.verify.tcb_gate import verify_template_domain_contract

    verify_template_domain_contract(
        source,
        template_name=f"dot_isa:{norm_isa}",
        supported_masks=("dense",),
        allow_guards=False,
    )

    array_types = dict(term.array_types)
    detected: list[DetectedDot] = []

    for stmt in term.stmts:
        assignee_arr = getattr(getattr(stmt, "assignee", None), "array", None)
        assignee_type = array_types.get(assignee_arr) if assignee_arr else None
        default_acc_bits = 32
        if assignee_type is not None:
            try:
                import numpy as np

                dt = np.dtype(assignee_type.dtype)
                if dt.kind in ("i", "u") and dt.itemsize * 8 in (16, 32, 64):
                    default_acc_bits = int(dt.itemsize * 8)
            except TypeError:
                pass

        for red in _collect_term_reductions(stmt.expr):
            if red.op != "sum" or len(red.inames) != 1:
                continue
            k_name = red.inames[0]
            trip = _isl_iname_extent(red.domain, k_name)
            if trip is None or trip <= 0:
                continue

            # Case 1: Direct product a[..., k] * b[..., k]
            direct = _parse_product_pair(red.body, k_name, array_types)
            if direct is not None:
                f0, f1 = direct
                # Canonical order: if exactly one operand is non-negative [0, 127],
                # place it as rhs so u7/vpdpbusd/relaxed-dot obligations align.
                r0_u7 = 0 <= f0.value_range[0] and f0.value_range[1] <= 127
                r1_u7 = 0 <= f1.value_range[0] and f1.value_range[1] <= 127
                lhs_f, rhs_f = (f1, f0) if (r0_u7 and not r1_u7) else (f0, f1)
                acc_bits = max(
                    default_acc_bits,
                    lhs_f.acc_bits or 0,
                    rhs_f.acc_bits or 0,
                )
                if acc_bits not in (16, 32, 64):
                    acc_bits = 32
                batch_rows, batch_iname = _detect_batch_row_iname(
                    stmt, lhs_f.indices, rhs_f.indices
                )
                spec = DotSpec(
                    lhs_range=lhs_f.value_range,
                    rhs_range=rhs_f.value_range,
                    block_len=trip,
                    acc_bits=acc_bits,
                    isa=norm_isa,
                    packed_nibble=False,
                    nibble_bias=0,
                    batch_rows=batch_rows,
                    name=f"{term.name}_{stmt.id}",
                )
                detected.append(
                    DetectedDot(
                        stmt_id=stmt.id,
                        reduction_iname=k_name,
                        lhs_array=lhs_f.array,
                        rhs_array=rhs_f.array,
                        spec=spec,
                        outer_inames=tuple(stmt.inames),
                        batch_iname=batch_iname,
                        lhs_indices=lhs_f.indices,
                        rhs_indices=rhs_f.indices,
                    )
                )
                continue

            # Case 2: Split-half 4-bit nibble pair sum:
            # (w & 15 [+ bias]) * x[k] + (w >> 4 [+ bias]) * x[k + trip]
            if isinstance(red.body, Add | ADD_TYPES) and len(red.body.children) == 2:
                p0 = _parse_product_pair(red.body.children[0], k_name, array_types)
                p1 = _parse_product_pair(red.body.children[1], k_name, array_types)
                if p0 is None or p1 is None:
                    continue

                def _split_nibble_pair(
                    pair: tuple[_ParsedFactor, _ParsedFactor],
                ) -> tuple[_ParsedFactor, _ParsedFactor] | None:
                    if pair[0].nibble_kind is not None and pair[1].nibble_kind is None:
                        return pair[0], pair[1]
                    if pair[1].nibble_kind is not None and pair[0].nibble_kind is None:
                        return pair[1], pair[0]
                    return None

                s0 = _split_nibble_pair(p0)
                s1 = _split_nibble_pair(p1)
                if s0 is None or s1 is None:
                    continue
                w0, x0 = s0
                w1, x1 = s1
                if {w0.nibble_kind, w1.nibble_kind} != {"lo", "hi"}:
                    continue
                if w0.nibble_kind == "hi":
                    w0, x0, w1, x1 = w1, x1, w0, x0
                if w0.array != w1.array or x0.array != x1.array:
                    continue
                if w0.k_offset != w1.k_offset:
                    continue
                if x1.k_offset - x0.k_offset != trip:
                    continue
                if w0.bias != w1.bias:
                    continue

                acc_bits = max(
                    default_acc_bits,
                    w0.acc_bits or 0,
                    x0.acc_bits or 0,
                )
                if acc_bits not in (16, 32, 64):
                    acc_bits = 32
                batch_rows, batch_iname = _detect_batch_row_iname(
                    stmt, x0.indices, w0.indices
                )
                spec = DotSpec(
                    lhs_range=x0.value_range,
                    rhs_range=w0.value_range,
                    block_len=2 * trip,
                    acc_bits=acc_bits,
                    isa=norm_isa,
                    packed_nibble=True,
                    nibble_bias=w0.bias,
                    batch_rows=batch_rows,
                    name=f"{term.name}_{stmt.id}",
                )
                detected.append(
                    DetectedDot(
                        stmt_id=stmt.id,
                        reduction_iname=k_name,
                        lhs_array=x0.array,
                        rhs_array=w0.array,
                        spec=spec,
                        outer_inames=tuple(stmt.inames),
                        batch_iname=batch_iname,
                        lhs_indices=x0.indices,
                        rhs_indices=w0.indices,
                    )
                )

    return tuple(detected)

