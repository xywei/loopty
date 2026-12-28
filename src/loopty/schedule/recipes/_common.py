"""Shared private validation and ISL/codegen helpers for recipes and runtime."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import isfinite
from typing import Any


def check_int(value: Any, msg: str, *, lo: int = 0, hi: int | None = None) -> int:
    if type(value) is not int or value < lo or (hi is not None and value > hi):
        raise ValueError(msg)
    return value


def check_ints(
    values: Iterable[Any],
    msg: str,
    *,
    lo: int = 1,
    hi: int | None = None,
    nonempty: bool = True,
) -> tuple[int, ...]:
    out = tuple(values)
    if (nonempty and not out) or any(
        type(n) is not int or n < lo or (hi is not None and n > hi) for n in out
    ):
        raise ValueError(msg)
    return out


def check_real(
    value: Any, msg: str, *, positive: bool = False, strict: bool = True
) -> int | float:
    if strict and type(value) not in (int, float):
        raise ValueError(msg)
    if (type(value) is float or not strict) and not isfinite(value):
        raise ValueError(msg)
    if value <= 0 if positive else value < 0:
        raise ValueError(msg)
    return value


def check_bool(value: Any, msg: str, *, exc: type[Exception] = TypeError) -> bool:
    if type(value) is not bool:
        raise exc(msg)
    return value


def check_name(
    value: Any, msg: str, *, identifier: bool = False, max_len: int | None = None
) -> str:
    if (
        not isinstance(value, str)
        or not (value.isidentifier() if identifier else value.strip())
        or (max_len is not None and len(value) > max_len)
    ):
        raise ValueError(msg)
    return value


def check_sizes(sizes: Mapping[str, Any], expected: Any) -> None:
    if set(sizes) != set(expected) or any(
        type(v) is not int or v < 0 for v in sizes.values()
    ):
        raise ValueError(f"expected nonnegative integer sizes for {expected}")


def is_dense_arr(typ: Any, *, no_layout: bool = False) -> bool:
    from loopty.ir.term import ArrType

    return (
        isinstance(typ, ArrType)
        and typ.domain is None
        and not any(typ.ragged)
        and (not no_layout or typ.layout is None)
    )


def c_float_hex(x: Any) -> str | None:
    import numpy as np

    if type(x) in (int, float, np.int32, np.int64, np.float64) and np.isfinite(x):
        ref = int(x) if isinstance(x, np.integer) else x
        if float(x) == ref:
            return float(x).hex()
    return None


def check_direct_indices(stmt: Any) -> tuple[Any, ...]:
    from loopty.ir.expr import VAR_TYPES

    indices = stmt.assignee.indices
    if (
        not indices
        or len(indices) != len(stmt.inames)
        or any(
            not isinstance(idx, VAR_TYPES) or idx.name != name
            for idx, name in zip(indices, stmt.inames, strict=True)
        )
    ):
        raise ValueError("write the output in loop index order")
    return indices


def isl_val(n: int) -> Any:
    import islpy as isl

    return isl.Val.read_from_str(isl.DEFAULT_CONTEXT, str(n))


def isl_box(shape: Iterable[int], names: Iterable[str] | None = None) -> Any:
    import islpy as isl

    dims = tuple(shape)
    labels = tuple(names or (f"d{i}" for i in range(len(dims))))
    bounds = " and ".join(f"0 <= {x} < {n}" for x, n in zip(labels, dims, strict=True))
    return isl.Set(f"{{ [{','.join(labels)}] : {bounds} }}")
