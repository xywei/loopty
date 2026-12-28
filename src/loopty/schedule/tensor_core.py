"""Sums of products of bytes on the dot-product instruction of the processor.

``Schedule.use_tensor_core`` replaces one sum ``c[i, j] = sum(a[i, r] * b[j, r])`` by a
call that adds 64 products with one AVX-512 VNNI instruction, ``vpdpbusd``. What the
instruction computes, from the Intel Intrinsics Guide (``_mm512_dpbusd_epi32``) and the
Intel 64 Software Developer's Manual, volume 2, ``VPDPBUSD``:

- The first operand holds bytes in ``[0, 255]``, the second in ``[-128, 127]``.
- Each lane of 32 bits adds four products to itself. A product fits in 16 bits
  (``255 * -128 = -32640``), and the sum is taken in 32 bits.
- Nothing saturates: the lane wraps, so it is exact modulo ``2**32``. The variant that
  saturates is ``vpdpbusds``, which is not used here.

An ``int32`` sum wraps in the same way, in any order. So the result is the kernel's own,
bit for bit, if the kernel adds in ``int32``. Two signed or two unsigned operands do not
fit the instruction. There one of them is shifted by 128, and the sum of the other times
128 is taken off again, also modulo ``2**32``.
"""

from __future__ import annotations

from typing import Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.expr import (
    ADD_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.handles import Statement
from loopty.verify.isl_bridge import (
    as_isl_set,
    find_dim_by_name,
    pw_aff_to_expr,
)

__all__ = ["apply_use_tensor_core", "dot_helper"]

_ISAS = ("avx512_vnni",)
_ELSEWHERE = {
    "avx512_bf16": (
        "vdpbf16ps multiplies bfloat16 numbers, rounds in its own way and treats "
        "subnormal numbers as zero, and no array of a kernel is bfloat16. "
        "Schedule.precision('bf16', accum='fp32', bounds=...) says that the numbers "
        "may be rounded, bounds the error, and uses the instruction"
    ),
    "wgmma": (
        "a Hopper kernel needs barriers between its loads and its products, and only "
        "loopty.backends.cuda.tma_wgmma.emit_fa3_wgmma_cuda has checked ones, for "
        "attention"
    ),
}

#: What is added to a byte (as an exclusive or of its top bit) to fit the instruction,
#: and the byte that is multiplied by the other operand and taken off again.
_SHIFTS = {
    ("uint8", "int8"): (None, None, None),
    ("int8", "int8"): ("x", "one128", "y"),
    ("uint8", "uint8"): ("y", "x", "one128"),
}


def dot_helper(x: str, y: str) -> tuple[str, str]:
    """The name and the C text of the sum of ``x[r] * y[r]``, for ``r < n``."""
    shifted, first, second = _SHIFTS[x, y]
    name = f"loopty_dot_{x[0]}8{y[0]}8"
    add = "sum[lane] = _mm512_dpbusd_epi32(sum[lane], vx, vy);"
    if shifted:
        add = f"""\
v{shifted} = _mm512_xor_si512(v{shifted}, one128);
    {add}
    off[lane] = _mm512_dpbusd_epi32(off[lane], {_vector(first)}, {_vector(second)});"""
    return name, f"""\
#include <stdint.h>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif
static inline int32_t {name}({x}_t const *x, {y}_t const *y, int64_t n)
{{
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  __m512i const one128 = _mm512_set1_epi8((char) 0x80);
  __m512i sum[4], off[4], all = _mm512_setzero_si512();
  int64_t r = 0;
  (void) one128;
  for (int lane = 0; lane < 4; ++lane)
    sum[lane] = off[lane] = all;
  /* An addition takes several cycles, so four of them run side by side. */
  for (; r + 256 <= n; r += 256)
    for (int lane = 0; lane < 4; ++lane)
    {{
      __m512i vx = _mm512_loadu_si512(x + r + 64 * lane);
      __m512i vy = _mm512_loadu_si512(y + r + 64 * lane);
      {add.replace(chr(10), chr(10) + "  ")}
    }}
  for (int const lane = 0; r < n; r += 64)
  {{
    __mmask64 const some = n - r < 64 ? ~0ull >> (64 - (n - r)) : ~0ull;
    __m512i vx = _mm512_maskz_loadu_epi8(some, x + r);
    __m512i vy = _mm512_maskz_loadu_epi8(some, y + r);
    {add}
  }}
  for (int lane = 0; lane < 4; ++lane)
    all = _mm512_add_epi32(all, _mm512_sub_epi32(sum[lane], off[lane]));
  return _mm512_reduce_add_epi32(all);
#else
  uint32_t sum = 0;
  for (int64_t r = 0; r < n; ++r)
    sum += (uint32_t) ((int32_t) x[r] * (int32_t) y[r]);
  return (int32_t) sum;
#endif
}}
"""


def _vector(name: str | None) -> str:
    return name if name == "one128" else f"v{name}"


def _statement(schedule: Any, handle: Any, text: str) -> Any:
    if isinstance(handle, Statement):
        schedule._own(handle, text)
        return schedule._term.stmt(handle.id)
    array = schedule._array(handle, text)
    writers = [
        s
        for s in schedule._term.stmts
        if s.assignee.array == array and s.id not in schedule._gone
    ]
    if len(writers) != 1:
        raise ValueError(
            f"{text}: {len(writers)} statements write {handle!r}; name the one that "
            "holds the sum"
        )
    return writers[0]


def _factor(
    expr: Any, zero: Any = int | np.integer
) -> tuple[Any, tuple[np.dtype, ...]]:
    """The array element of ``np.int32(0) + a[i, r]`` and the types it is taken to.

    ``zero`` is the kind of the zeros that are looked for.
    """
    from loopy.symbolic import TypeCast

    taken: list[np.dtype] = []
    while True:
        if isinstance(expr, TypeCast):
            taken.append(expr.type.numpy_dtype)
            expr = expr.child
        elif isinstance(expr, ADD_TYPES):
            zeros = [c for c in expr.children if isinstance(c, zero)]
            rest = [c for c in expr.children if not isinstance(c, zero)]
            if len(rest) != 1 or any(z != 0 for z in zeros):
                return None, ()
            taken += [z.dtype for z in zeros if isinstance(z, np.generic)]
            expr = rest[0]
        else:
            break
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        return expr, tuple(taken)
    return None, ()


def _flat(entry: Any, element: Any, over: str) -> tuple[Any, Any] | None:
    """The place of ``element`` in its array at ``over = 0``, and its step."""
    from loopy.symbolic import CoefficientCollector, SubstitutionMapper
    from pymbolic.mapper.substitutor import make_subst_func

    declared = entry.arg_dict.get(element.aggregate.name)
    tags = getattr(declared, "dim_tags", None)
    if tags is None or len(tags) != len(element.index_tuple):
        return None
    places: list[Any] = [getattr(declared, "offset", 0) or 0]
    step: Any = 0
    for index, tag in zip(element.index_tuple, tags, strict=True):
        stride = getattr(tag, "stride", None)
        if stride is None:
            return None
        along = CoefficientCollector([over])(index).get(prim.Variable(over), 0)
        if along != 0:
            step = step + along * stride
        at_zero = SubstitutionMapper(make_subst_func({over: 0}))(index)
        places.append(prim.flattened_product((at_zero, stride)))
    return prim.flattened_sum(places), step


def _length(entry: Any, inames: frozenset[str], over: str) -> tuple[Any, str]:
    """The ``n`` for which ``over`` runs through ``0 <= over < n``, or why not."""
    around = as_isl_set(entry.get_inames_domain(inames))
    inside = as_isl_set(entry.get_inames_domain(inames | {over}))
    assumed = as_isl_set(entry.assumptions)

    def outer(points: Any) -> Any:
        """``points`` with every loop but ``over`` as a parameter."""
        for name in sorted(points.get_var_names(isl.dim_type.set)):
            if name != over:
                at = find_dim_by_name(points, isl.dim_type.set, name)
                end = points.dim(isl.dim_type.param)
                points = points.move_dims(
                    isl.dim_type.param, end, isl.dim_type.set, at, 1
                )
        points, given = isl.align_two(points, assumed)
        return points.intersect_params(given)

    around, inside = outer(around), outer(inside)
    # What the kernel knows of the outer loops, which now are parameters.
    known = around.params()
    last = inside.dim_max(0).add_constant_val(1).coalesce()
    if last.n_piece() != 1:
        return None, f"{over} ends in different ways for different values of the loops"
    lengths: list[Any] = []
    last.foreach_piece(lambda _where, aff: lengths.append(aff))
    n = lengths[0]
    # 0 <= over < n, as a set, to compare point by point with the loop itself.
    space = inside.get_space()
    local = isl.LocalSpace.from_space(space)
    at = isl.PwAff.from_aff(isl.Aff.var_on_domain(local, isl.dim_type.set, 0))
    end = isl.PwAff.from_aff(
        n.align_params(space).add_dims(isl.dim_type.in_, 1)
        if n.dim(isl.dim_type.in_) == 0
        else n.align_params(space)
    )
    zero = isl.PwAff.from_aff(isl.Aff.zero_on_domain(local))
    read = at.ge_set(zero).intersect(at.lt_set(end)).intersect_params(
        known.align_params(space)
    )
    if not read.is_equal(inside):
        extra = read.subtract(inside).union(inside.subtract(read))
        return None, f"{over} is not 0, 1, ..., n - 1: {extra.sample_point()}"
    return pw_aff_to_expr(isl.PwAff.from_aff(n), int_ok=True), ""


def apply_use_tensor_core(schedule: Any, handle: Any, *, isa: str) -> Any:
    """See :meth:`loopty.Schedule.use_tensor_core`."""
    from loopy.library.reduction import SumReductionOperation
    from loopy.symbolic import Reduction, TypeCast

    from loopty.schedule.helpers import IllegalCast, _call_text
    from loopty.verify.tcb_gate import verify_template_domain_contract

    recipe = ("use_tensor_core", (handle,), {"isa": isa})
    text = _call_text(recipe)
    if isa in _ELSEWHERE:
        raise ValueError(f"{text}: {_ELSEWHERE[isa]}")
    if isa not in _ISAS:
        raise ValueError(f"{text}: isa is 'avx512_vnni', got {isa!r}")
    if schedule._target != "c":
        raise ValueError(
            f"{text}: vpdpbusd is an instruction of x86 processors, and this schedule "
            f"is for {schedule._target!r}. Write Schedule(kernel, target='c')"
            + (", or mma_tile for a CUDA device" if schedule._target == "cuda" else "")
        )
    stmt = _statement(schedule, handle, text)
    shown = schedule._shown_array(stmt.assignee.array)

    def refuse(why: str, fix: str, witness: Any = None) -> IllegalCast:
        reason = f"{text} illegal: {why}"
        return IllegalCast(reason, witness=witness, fix=fix, fact=schedule._fact(
            "tensor-core", f"vpdpbusd computes the sum in {shown}", status="refuted",
            witness=witness, detail=stmt.id, step=recipe, reason=reason,
            about=stmt.assignee.array,
        ))

    schedule._ensure_loopy()
    options = schedule._kernel.default_entrypoint.options.build_options or ()
    if "-march=native" not in options:
        schedule = schedule.with_host_isa(contract=False)
    entry = schedule._kernel.default_entrypoint
    insn = entry.id_to_insn.get(stmt.id)
    if isinstance(insn, lp.CInstruction):
        raise refuse(
            f"{shown} is computed by an instruction already", "Leave out this step."
        )
    total = getattr(insn, "expression", None)
    if not isinstance(insn, lp.Assignment) or not (
        isinstance(total, Reduction)
        and isinstance(total.operation, SumReductionOperation)
    ):
        raise refuse(
            f"{shown} is not written as one sum",
            "Give the sum a statement of its own: c[i, j] = reduce_sum("
            "(np.int32(0) + a[i, r]) * (np.int32(0) + b[j, r]) for r in ...)."
        )
    if len(total.inames) != 1:
        raise refuse(
            f"the sum in {shown} runs over {' and '.join(total.inames)}",
            "Leave the sum whole. This step itself takes 64 terms at a time."
        )
    (over,) = total.inames
    for loop in insn.within_inames:
        tags = [t for t in entry.inames[loop].tags if "Lanes" in type(t).__name__
                or "Unroll" in type(t).__name__ or "Ilp" in type(t).__name__]
        if tags:
            raise refuse(
                f"the loop {loop} around the sum is unrolled or in vector lanes, and "
                "the vector instruction is inside of it",
                f"Leave out the step that unrolls or vectorizes {loop}."
            )
    verify_template_domain_contract(
        schedule, template_name=f"use_tensor_core:{isa}", supported_masks=("dense",),
        reduction_axes=(over,), allow_guards=False,
    )

    body = total.expr
    narrow = body.type if isinstance(body, TypeCast) else None
    if narrow is not None:
        body = body.child
    factors = (
        [_factor(child) for child in body.children]
        if isinstance(body, PRODUCT_TYPES) and len(body.children) == 2
        else [(None, ())]
    )
    if any(element is None for element, _taken in factors):
        raise refuse(f"the terms of {shown} are not products of two array elements",
                     "Write each term as (np.int32(0) + a[i, r]) * (np.int32(0) + "
                     "b[j, r]).")

    def dtype_of(name: str) -> np.dtype:
        held = entry.arg_dict.get(name) or entry.temporary_variables.get(name)
        return np.dtype(held.dtype.numpy_dtype)

    names = [element.aggregate.name for element, _taken in factors]
    types = [dtype_of(name) for name in names]
    for name, dtype in zip(names, types, strict=True):
        if dtype not in (np.dtype(np.int8), np.dtype(np.uint8)):
            raise refuse(
                f"{schedule._shown_array(name)} is {dtype}, and vpdpbusd multiplies "
                "int8 and uint8",
                "Store the numbers in int8 or uint8, or leave out this step."
            )
    for dtype, (element, taken) in zip(types, factors, strict=True):
        if not all(np.can_cast(dtype, each) for each in taken):
            raise refuse(
                f"{element} is converted to a type that does not hold every {dtype}",
                f"Write np.int32(0) + {element}.",
            )
    added = np.result_type(*types, *(t for _e, taken in factors for t in taken))
    if added != np.dtype(np.int32):
        a, b = factors[0][0], factors[1][0]
        raise refuse(
            f"the sum is taken in {added}, as NumPy does for these numbers, and "
            f"vpdpbusd adds in int32. The results differ where a sum leaves "
            f"{added}"
            if added.itemsize < 4
            else f"the sum is taken in {added}, and vpdpbusd adds in int32, which "
            "wraps sooner",
            f"Write (np.int32(0) + {a}) * (np.int32(0) + {b}), if int32 is what you "
            "mean.",
        )
    out_type = dtype_of(stmt.assignee.array)
    if out_type not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise refuse(f"{shown} is {out_type}, and vpdpbusd gives int32",
                     f"Make {shown} an int32 array.")

    places = []
    for element, _taken in factors:
        found = _flat(entry, element, over)
        if found is None or found[1] != 1:
            raise refuse(
                f"{element} is not contiguous along {over}, and vpdpbusd reads 64 "
                "neighbours",
                f"Store the array with {over} as its last axis."
            )
        places.append(found[0])
    target = _flat(entry, insn.assignee, over)
    length, why = _length(entry, insn.within_inames, over)
    if length is None or target is None:
        raise refuse(f"the sum in {shown} is not over a plain range: {why}",
                     f"Let {over} run over a whole axis of the arrays.")

    if types == [np.dtype(np.int8), np.dtype(np.uint8)]:  # the unsigned one is first
        names, types, places = names[::-1], types[::-1], places[::-1]
    helper, source = dot_helper(*(str(t) for t in types))
    # loopy declares a name for each expression that is not a name already.
    at = [
        (expr.name if isinstance(expr, VAR_TYPES) else name, expr)
        for name, expr in (
            ("dot_out", target[0]), ("dot_x", places[0]), ("dot_y", places[1]),
            ("dot_n", length),
        )
    ]
    to, x, y, n = (name for name, _expr in at)
    call = lp.CInstruction(
        iname_exprs=tuple(dict(at).items()),
        code=(
            f"{stmt.assignee.array}[{to}] = "
            f"{helper}({names[0]} + {x}, {names[1]} + {y}, {n});"
        ),
        read_variables=frozenset(names),
        assignees=(insn.assignee,),
        id=insn.id,
        within_inames=insn.within_inames,
        within_inames_is_final=True,
        depends_on=insn.depends_on,
        depends_on_is_final=True,
    )
    draft = schedule._draft()
    preambles = [p for p in entry.preambles if p[0] != f"10_{helper}"]
    changed = entry.copy(
        instructions=[call if i.id == insn.id else i for i in entry.instructions],
        preambles=(*preambles, (f"10_{helper}", source)),
        # A place in an array may not fit in 32 bits.
        index_dtype=lp.to_loopy_type(np.int64),
    )
    draft.kernel = schedule._kernel.with_kernel(
        lp.remove_unused_inames(changed, inames=frozenset({over}))
    )
    draft.reductions.pop(over, None)
    out = schedule._commit(draft, text, recipe, cast=False)
    x, y = map(schedule._shown_array, names)
    out._facts = (*out._facts, schedule._fact(
        "tensor-core",
        f"vpdpbusd computes the sum in {shown}: it reads {x} and {y} at the "
        f"places of the loop over {over}, and adds in int32 as the kernel does",
        status="decided", witness=None, detail=stmt.id, step=recipe,
        rests_on=schedule._assumption_ids, about=stmt.assignee.array,
    ))
    return out
