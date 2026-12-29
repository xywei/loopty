# SPDX-License-Identifier: MIT
"""CSR binary search (``csr_find``) and ragged segment iteration (``csr_segment_for``).

Provides:
1. Native Python / NumPy reference semantics for ``@kernel(non_polyhedral=True)``
   execution without compilation.
2. Typed LIR AST builders emitting ``LIRAlloc``, ``LIRWhile``, ``LIRFor``,
   ``LIRIf``, and ``LIRBreak`` nodes verified by :func:`~loopty.ir.lir.verify_lir`
   (zero raw C strings, zero ``loopy`` imports).

Supported forms:
- ``csr_find(indptr, indices, row, col) -> int``: binary searches sorted
  ``indices[indptr[row] : indptr[row + 1]]`` for ``col`` and returns the flat
  position in ``[indptr[row], indptr[row + 1])`` or ``-1`` if absent.
- ``csr_find(indices, row_start, row_end, col) -> int``: binary searches sorted
  ``indices[row_start : row_end]`` for ``col`` and returns the flat position or
  ``-1`` if absent.
- ``csr_segment_for(indptr, row)``: yields every flat index ``p`` in
  ``range(indptr[row], indptr[row + 1])``.
- ``csr_segment_for(indptr, row_i, row_j)``: yields every pair ``(p, q)`` for
  ``p in range(indptr[row_i], indptr[row_i + 1])`` and
  ``q in range(indptr[row_j], indptr[row_j + 1])`` (2D variable-size ragged
  block iteration without polyhedral ``Difference`` bounds).
- ``csr_segment_for(row_indptr, row_i, col_indptr, row_j)``: same 2D ragged
  block iteration across two independent CSR offset tables.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from loopty.ir.lir.nodes import (
    LIRAlloc,
    LIRBinary,
    LIRBreak,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRVar,
    LIRWhile,
)
from loopty.ir.lir.types import BOOL, I32, I64, AddressSpace, LIRType
from loopty.ir.lir.verify import verify_lir

__all__ = [
    "build_csr_find_kernel",
    "csr_find",
    "csr_segment_for",
    "emit_csr_find_stmts",
    "emit_csr_segment_for",
]


def _is_sequence_like(obj: Any) -> bool:
    if isinstance(obj, (int, float, bool, complex)):
        return False
    return hasattr(obj, "__getitem__") and hasattr(obj, "__len__")


def csr_find(a0: Any, a1: Any, a2: Any, a3: Any) -> int:
    """Binary-search a sorted CSR row for ``col``; return flat index or ``-1``.

    When to use / Gotchas:
        - Use inside ``@kernel(non_polyhedral=True)`` for ``O(log deg)`` lookup
          in sorted CSR column arrays; lowers to typed ``LIRWhile`` + ``LIRBreak``.
        - **Precondition:** column indices within each row must be strictly
          sorted in ascending order (unsorted rows return wrong positions).
        - Accepts ``csr_find(indptr, indices, row, col)`` or
          ``csr_find(indices, row_start, row_end, col)``.

    Example::

        pos = csr_find(indptr, indices, row, col)
        if pos >= 0:
            acc = acc + values[pos]

    Evidence:
        ``verify_lir``-checked LIR AST (``readback-checked`` on C99); sortedness
        of ``indices`` is a caller data precondition.
    """
    if _is_sequence_like(a0) and _is_sequence_like(a1):
        indptr, indices, row, col = a0, a1, int(a2), int(a3)
        lo = int(indptr[row])
        hi = int(indptr[row + 1])
    else:
        indices, lo, hi, col = a0, int(a1), int(a2), int(a3)

    while lo < hi:
        mid = lo + ((hi - lo) // 2)
        c = int(indices[mid])
        if c == col:
            return mid
        if c < col:
            lo = mid + 1
        else:
            hi = mid
    return -1


def csr_segment_for(*args: Any) -> Iterator[Any]:
    """Iterate a 1D CSR row segment or 2D Cartesian product of CSR segments.

    When to use / Gotchas:
        - Use inside ``@kernel(non_polyhedral=True)`` when looping over
          data-dependent ``[indptr[r], indptr[r + 1])`` ranges (or 2D ragged
          blocks) that cannot be expressed as affine ``Ragged("fam")`` loops.
        - Supported forms: ``csr_segment_for(indptr, row)`` -> ``p``;
          ``csr_segment_for(indptr, row_i, row_j)`` -> ``(p, q)``;
          ``csr_segment_for(row_indptr, row_i, col_indptr, row_j)`` -> ``(p, q)``.
        - For plain polyhedral row sweeps (like SpMV), prefer ``Ragged("csr")``
          + ``val.dom[r]`` so ISL proves every access in-bounds.

    Example::

        for p in csr_segment_for(indptr, row):
            total = total + vals[p] * x[cols[p]]

    Evidence:
        ``verify_lir``-checked ``LIRFor`` lowering (``readback-checked`` in C99).
    """
    if len(args) == 2:
        indptr, row = args
        r = int(row)
        yield from range(int(indptr[r]), int(indptr[r + 1]))
        return
    if len(args) == 3:
        indptr, row_i, row_j = args
        ri, rj = int(row_i), int(row_j)
        s0, e0 = int(indptr[ri]), int(indptr[ri + 1])
        s1, e1 = int(indptr[rj]), int(indptr[rj + 1])
        for p in range(s0, e0):
            for q in range(s1, e1):
                yield p, q
        return
    if len(args) == 4:
        row_indptr, row_i, col_indptr, row_j = args
        ri, rj = int(row_i), int(row_j)
        s0, e0 = int(row_indptr[ri]), int(row_indptr[ri + 1])
        s1, e1 = int(col_indptr[rj]), int(col_indptr[rj + 1])
        for p in range(s0, e0):
            for q in range(s1, e1):
                yield p, q
        return
    raise TypeError(
        "csr_segment_for expects 2 args (indptr, row), 3 args "
        "(indptr, row_i, row_j), or 4 args (row_indptr, row_i, col_indptr, row_j); "
        f"got {len(args)}"
    )


def _as_i64(expr: LIRExpr) -> LIRExpr:
    if expr.dtype == I64:
        return expr
    from loopty.ir.lir.nodes import LIRCast

    return LIRCast(expr, I64)


def emit_csr_find_stmts(
    *,
    indices_buf: str,
    indices_dtype: LIRType,
    row_start: LIRExpr,
    row_end: LIRExpr,
    target_col: LIRExpr,
    result_var: str,
    prefix: str = "__csr_bs",
    indices_space: AddressSpace = AddressSpace.GLOBAL,
) -> tuple[LIRStmt, ...]:
    """Emit typed LIR binary-search statements writing flat index or ``-1``."""
    lo_name = f"{prefix}_lo"
    hi_name = f"{prefix}_hi"
    mid_name = f"{prefix}_mid"
    val_name = f"{prefix}_col"

    lo_v = LIRVar(lo_name, I64)
    hi_v = LIRVar(hi_name, I64)
    mid_v = LIRVar(mid_name, I64)
    val_v = LIRVar(val_name, I64)
    tgt_i64 = _as_i64(target_col)

    lo_init = _as_i64(row_start)
    hi_init = _as_i64(row_end)

    load_c = LIRLoad(indices_buf, (mid_v,), indices_dtype, indices_space)
    load_c_i64 = _as_i64(load_c)

    mid_expr = LIRBinary(
        "+",
        lo_v,
        LIRBinary("//", LIRBinary("-", hi_v, lo_v, I64), LIRConst(2, I64), I64),
        I64,
    )

    loop = LIRWhile(
        cond=LIRBinary("<", lo_v, hi_v, BOOL),
        body=(
            LIRLet(mid_name, mid_expr, I64),
            LIRLet(val_name, load_c_i64, I64),
            LIRIf(
                cond=LIRBinary("==", val_v, tgt_i64, BOOL),
                then_body=(
                    LIRStore(
                        result_var,
                        (),
                        mid_v,
                        address_space=AddressSpace.PRIVATE,
                    ),
                    LIRBreak(),
                ),
                else_body=(
                    LIRIf(
                        cond=LIRBinary("<", val_v, tgt_i64, BOOL),
                        then_body=(
                            LIRStore(
                                lo_name,
                                (),
                                LIRBinary("+", mid_v, LIRConst(1, I64), I64),
                                address_space=AddressSpace.PRIVATE,
                            ),
                        ),
                        else_body=(
                            LIRStore(
                                hi_name,
                                (),
                                mid_v,
                                address_space=AddressSpace.PRIVATE,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    return (
        LIRAlloc(
            result_var,
            I64,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=LIRConst(-1, I64),
        ),
        LIRAlloc(
            lo_name,
            I64,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=lo_init,
        ),
        LIRAlloc(
            hi_name,
            I64,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=hi_init,
        ),
        loop,
    )


def emit_csr_segment_for(
    *,
    var: str,
    indptr_buf: str,
    indptr_dtype: LIRType,
    row: LIRExpr,
    body: Sequence[LIRStmt],
    indptr_space: AddressSpace = AddressSpace.GLOBAL,
) -> LIRFor:
    """Emit a typed ``LIRFor`` over ``[indptr[row], indptr[row + 1])``."""
    row_i64 = _as_i64(row)
    start_e = _as_i64(LIRLoad(indptr_buf, (row_i64,), indptr_dtype, indptr_space))
    stop_e = _as_i64(
        LIRLoad(
            indptr_buf,
            (LIRBinary("+", row_i64, LIRConst(1, I64), I64),),
            indptr_dtype,
            indptr_space,
        )
    )
    return LIRFor(
        var=var,
        start=start_e,
        stop=stop_e,
        step=LIRConst(1, I64),
        body=tuple(body),
    )


def build_csr_find_kernel(
    *,
    index_dtype: LIRType | str = I64,
    parallel: bool = True,
    name: str = "csr_find_batch",
) -> LIRKernel:
    """Build a verified batched CSR lookup :class:`LIRKernel` for ``(row[q], col[q])``.

    Signature:
    ``(indptr, indices, query_rows, query_cols, out_pos, n_rows, nnz, n_queries)``.
    """
    idx_dt = LIRType.from_dtype(index_dtype)
    if idx_dt not in (I32, I64):
        raise ValueError(f"index_dtype must be i32 or i64, got {idx_dt!r}")

    n_rows = LIRVar("n_rows", I64)
    nnz = LIRVar("nnz", I64)
    n_queries = LIRVar("n_queries", I64)
    q = LIRVar("q", I64)

    indptr_len = LIRBinary("+", n_rows, LIRConst(1, I64), I64)
    row_v = LIRVar("row_q", I64)
    col_v = LIRVar("col_q", I64)

    r_start = _as_i64(LIRLoad("indptr", (row_v,), idx_dt))
    r_end = _as_i64(
        LIRLoad("indptr", (LIRBinary("+", row_v, LIRConst(1, I64), I64),), idx_dt)
    )
    bs_stmts = emit_csr_find_stmts(
        indices_buf="indices",
        indices_dtype=idx_dt,
        row_start=r_start,
        row_end=r_end,
        target_col=col_v,
        result_var="found_pos",
        prefix="bs",
    )

    kernel = LIRKernel(
        name=name,
        params=(
            LIRParam("indptr", idx_dt, shape=(indptr_len,), readonly=True),
            LIRParam("indices", idx_dt, shape=(nnz,), readonly=True),
            LIRParam("query_rows", idx_dt, shape=(n_queries,), readonly=True),
            LIRParam("query_cols", idx_dt, shape=(n_queries,), readonly=True),
            LIRParam("out_pos", I64, shape=(n_queries,), readonly=False),
            LIRParam("n_rows", I64),
            LIRParam("nnz", I64),
            LIRParam("n_queries", I64),
        ),
        body=(
            LIRFor(
                "q",
                LIRConst(0, I64),
                n_queries,
                parallel=parallel,
                body=(
                    LIRLet("row_q", _as_i64(LIRLoad("query_rows", (q,), idx_dt)), I64),
                    LIRLet("col_q", _as_i64(LIRLoad("query_cols", (q,), idx_dt)), I64),
                    *bs_stmts,
                    LIRStore("out_pos", (q,), LIRVar("found_pos", I64)),
                ),
            ),
        ),
    )
    errors = verify_lir(kernel)
    if errors:
        raise RuntimeError(
            f"Internal LIR verification failed for {name!r}: " + "; ".join(errors)
        )
    return kernel
