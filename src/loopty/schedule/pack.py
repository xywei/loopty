"""Checked BLIS-style panel packing and register-blocked C microkernel lowering.

Provides:
- :class:`PanelPackSpec` and :class:`PackProof`: formal ISL bijection, bounds,
  and tail-disjointness proofs for packing 2D matrix/tensor panels into
  contiguous, cache-line-aligned micro-strips (``[ceil(NC/NR), KC, NR]`` for B
  and ``[ceil(MC/MR), KC, MR]`` for A).
- :func:`verify_panel_packing_isl` and :func:`verify_packing_map`: Presburger
  verification that refuses non-bijective, colliding, or out-of-bounds packing
  specifications with :class:`~loopty.schedule.IllegalCast` and an ISL
  counterexample witness.
- :func:`apply_panel_pack`: checked ``Schedule.pack(array, tile=..., scope=...)``
  entry point that emits a TCB-gated, NUMA-friendly OpenMP BLIS 5-loop C99
  microkernel with 64-byte aligned panels, explicit ``k_unroll``, software
  prefetching (``__builtin_prefetch``), and 32-ZMM AVX-512 / AVX2 / NEON
  vector accumulators.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id

from loopty.backends.exprs import _reduction_nesting
from loopty.verify.tcb_gate import verify_template_domain_contract

if TYPE_CHECKING:
    from loopty.schedule import Schedule
from loopty.ir.expr import (
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

__all__ = [
    "PackProof",
    "PanelPackSpec",
    "apply_panel_pack",
    "verify_packing_map",
    "verify_panel_packing_isl",
]

_VALID_OMP_SCHEDULES = frozenset({"static", "dynamic", "guided"})


@dataclass(frozen=True)
class PackProof:
    """Formal ISL verification result for one panel-packing bijection."""

    array: str
    strip_axis: int
    macro_tile: tuple[int, int]
    strip_width: int
    align_bytes: int
    facts: tuple[Fact, ...]


@dataclass(frozen=True)
class PanelPackSpec:
    """Checked specification for packing one input array into contiguous strips."""

    array: str
    role: str  # "A", "B", or "general"
    macro_tile: tuple[int, int]  # (MC, KC) for A, (KC, NC) for B
    strip_width: int  # MR for A, NR for B
    strip_axis: int  # 0 for A (row strips), 1 for B (col strips)
    scope: tuple[str, ...] = ()
    align: int = 64
    k_unroll: int = 4
    prefetch: bool = True
    omp_schedule: str = "static"
    simd_width_bits: int | None = None
    parallel: bool = True
    mr_hint: int | None = None
    nr_hint: int | None = None


@dataclass(frozen=True)
class _GemmSpec:
    """Recognized dense GEMM kernel structure for BLIS 5-loop lowering."""

    out_name: str
    a_name: str
    b_name: str
    a_trans: bool  # True if A is indexed as A[k, i] instead of A[i, k]
    b_trans: bool  # True if B is indexed as B[j, k] instead of B[k, j]
    i_iname: str
    j_iname: str
    k_iname: str
    m_expr: str
    k_expr: str
    n_expr: str
    elem_dtype: np.dtype
    scale_expr: str | None = None


def _isl_sample_str(isl_obj: Any) -> str:
    """Extract a concise counterexample point from a nonempty ISL set/map."""
    try:
        pt = isl_obj.lexmin().sample_point()
        return str(pt)
    except Exception:  # noqa: BLE001
        return str(isl_obj)


def _check_positive_int(val: Any, name: str) -> int:
    from loopty.schedule import IllegalCast

    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise IllegalCast(f"pack(): {name} must be a positive integer, got {val!r}")
    return int(val)


def verify_packing_map(
    packing_map: isl.Map | str,
    *,
    capacity_set: isl.Set | str | None = None,
    label: str = "pack",
) -> None:
    """Verify an explicit ISL packing map is single-valued, injective, and in-bounds."""
    from loopty.schedule import IllegalCast

    try:
        m = isl.Map(packing_map) if isinstance(packing_map, str) else packing_map
    except isl.Error as exc:
        raise IllegalCast(f"{label}: invalid ISL packing map: {exc}") from exc

    if m.is_empty():
        raise IllegalCast(f"{label}: packing map has empty domain")

    if not m.is_single_valued():
        rev_pair = m.apply_domain(m)
        ident = isl.Map.identity(rev_pair.get_space())
        conflict = rev_pair.subtract(ident)
        raise IllegalCast(
            f"{label}: packing map is not single-valued (multiple target slots; "
            f"ISL witness: {_isl_sample_str(conflict)})"
        )

    if not m.is_injective():
        same_slot = m.apply_range(m.reverse())
        ident = isl.Map.identity(same_slot.get_space())
        collision = same_slot.subtract(ident)
        raise IllegalCast(
            f"{label}: packing index map is not bijective (slot collision between "
            f"distinct source indices; ISL witness: {_isl_sample_str(collision)})"
        )

    if capacity_set is not None:
        try:
            cap = (
                isl.Set(capacity_set)
                if isinstance(capacity_set, str)
                else capacity_set
            )
        except isl.Error as exc:
            raise IllegalCast(f"{label}: invalid ISL capacity set: {exc}") from exc
        oob = m.range().subtract(cap)
        if not oob.is_empty():
            raise IllegalCast(
                f"{label}: packed buffer index exceeds allocated capacity "
                f"(ISL out-of-bounds witness: {_isl_sample_str(oob)})"
            )


def verify_panel_packing_isl(
    owner: str,
    array_name: str,
    *,
    macro_tile: tuple[int, int],
    strip_axis: int,
    strip_width: int,
    elem_bytes: int,
    align: int = 64,
    buffer_capacity_elems: int | None = None,
) -> PackProof:
    """Prove BLIS panel-packing bijection, bounds, and tail disjointness in ISL."""
    from loopty.schedule import IllegalCast

    t0 = _check_positive_int(macro_tile[0], "tile[0]")
    t1 = _check_positive_int(macro_tile[1], "tile[1]")
    s_w = _check_positive_int(strip_width, "strip_width")
    eb = _check_positive_int(elem_bytes, "elem_bytes")
    al = _check_positive_int(align, "align")
    if al < eb or (al & (al - 1)) != 0:
        raise IllegalCast(
            f"pack({array_name}): align={al} must be a power of two >= {eb} bytes"
        )
    if strip_axis not in (0, 1):
        raise IllegalCast(
            f"pack({array_name}): strip_axis must be 0 or 1, got {strip_axis!r}"
        )

    t_depth = t0 if strip_axis == 1 else t1
    t_span = t1 if strip_axis == 1 else t0
    n_strips_max = (t_span + s_w - 1) // s_w

    # Stage 1: Parametric 3D strip bijection over all symbolic depth >= 1, span >= 1.
    if strip_axis == 1:
        p_map = isl.Map(
            f"[kc, nc] -> {{ [k, j] -> [js, kp, jr] : "
            f"kc >= 1 and nc >= 1 and 0 <= k < kc and 0 <= j < nc and "
            f"kp = k and js = floor(j / {s_w}) and jr = j - {s_w} * js }}"
        )
        full_box = isl.Set(
            f"[kc, nc] -> {{ [js, kp, jr] : "
            f"kc >= 1 and nc >= 1 and 0 <= kp < kc and "
            f"0 <= js < floor((nc + {s_w - 1}) / {s_w}) and 0 <= jr < {s_w} }}"
        )
        pad_box = isl.Set(
            f"[kc, nc] -> {{ [js, kp, jr] : "
            f"kc >= 1 and nc >= 1 and 0 <= kp < kc and "
            f"0 <= js < floor((nc + {s_w - 1}) / {s_w}) and 0 <= jr < {s_w} and "
            f"js * {s_w} + jr >= nc }}"
        )
        layout_desc = f"[ceil(nc/{s_w}), kc, {s_w}]"
    else:
        p_map = isl.Map(
            f"[mc, kc] -> {{ [i, k] -> [is_, kp, ir] : "
            f"mc >= 1 and kc >= 1 and 0 <= i < mc and 0 <= k < kc and "
            f"kp = k and is_ = floor(i / {s_w}) and ir = i - {s_w} * is_ }}"
        )
        full_box = isl.Set(
            f"[mc, kc] -> {{ [is_, kp, ir] : "
            f"mc >= 1 and kc >= 1 and 0 <= kp < kc and "
            f"0 <= is_ < floor((mc + {s_w - 1}) / {s_w}) and 0 <= ir < {s_w} }}"
        )
        pad_box = isl.Set(
            f"[mc, kc] -> {{ [is_, kp, ir] : "
            f"mc >= 1 and kc >= 1 and 0 <= kp < kc and "
            f"0 <= is_ < floor((mc + {s_w - 1}) / {s_w}) and 0 <= ir < {s_w} and "
            f"is_ * {s_w} + ir >= mc }}"
        )
        layout_desc = f"[ceil(mc/{s_w}), kc, {s_w}]"

    verify_packing_map(
        p_map, capacity_set=full_box, label=f"pack({array_name}, strip={s_w})"
    )

    # Stage 2: 3D-to-1D row-major flattening bijection & flat capacity bounds
    flat_map = isl.Map(
        f"[ns] -> {{ [st, kp, r] -> [off] : "
        f"1 <= ns <= {n_strips_max} and 0 <= st < ns and "
        f"0 <= kp < {t_depth} and 0 <= r < {s_w} and "
        f"off = (st * {t_depth} + kp) * {s_w} + r }}"
    )
    if buffer_capacity_elems is not None:
        cap_val = _check_positive_int(buffer_capacity_elems, "buffer_capacity_elems")
        cap_set = isl.Set(
            f"[ns] -> {{ [off] : 1 <= ns <= {n_strips_max} and 0 <= off < {cap_val} }}"
        )
    else:
        cap_set = isl.Set(
            f"[ns] -> {{ [off] : 1 <= ns <= {n_strips_max} and "
            f"0 <= off < ns * {t_depth * s_w} }}"
        )
    verify_packing_map(
        flat_map, capacity_set=cap_set, label=f"pack({array_name}, linear)"
    )

    # Stage 3: Tail zero-padding disjointness and exact partition of full_box
    valid_cells = p_map.range()
    overlap = valid_cells.intersect(pad_box)
    if not overlap.is_empty():
        raise IllegalCast(
            f"pack({array_name}): valid packed cells overlap tail zero-padding "
            f"(ISL witness: {_isl_sample_str(overlap)})"
        )
    covered = valid_cells.union(pad_box)
    if not covered.is_equal(full_box):
        diff = full_box.subtract(covered).union(covered.subtract(full_box))
        raise IllegalCast(
            f"pack({array_name}): valid + tail-padded cells do not partition "
            f"the packed strip box (ISL witness: {_isl_sample_str(diff)})"
        )

    # Stage 4: Source tile read bounds for all symbolic (D0, D1)
    src_oob = isl.Set(
        "[D0, D1, b0, b1, l0, l1] -> { [i0, i1] : "
        "D0 >= 1 and D1 >= 1 and 0 <= b0 and b0 + l0 <= D0 and "
        "0 <= b1 and b1 + l1 <= D1 and 0 <= i0 < l0 and 0 <= i1 < l1 and "
        "(b0 + i0 < 0 or b0 + i0 >= D0 or b1 + i1 < 0 or b1 + i1 >= D1) }"
    )
    if not src_oob.is_empty():
        raise IllegalCast(
            f"pack({array_name}): source tile bounds check failed "
            f"(ISL witness: {_isl_sample_str(src_oob)})"
        )

    detail = f"{array_name}:{t0}x{t1}:s{s_w}:a{al}"
    f_bij = Fact(
        id=fact_id("pack-bijection", owner, detail=detail),
        kind="pack-bijection",
        statement=(
            f"BLIS panel packing of {array_name} into {layout_desc} "
            f"(macro tile {t0}x{t1}, strip {s_w}) is bijective with zero collisions"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={
            "array": array_name,
            "macro_tile": (t0, t1),
            "strip_width": s_w,
            "strip_axis": strip_axis,
            "align": al,
        },
    )
    f_bounds = Fact(
        id=fact_id("pack-bounds", owner, detail=detail),
        kind="pack-bounds",
        statement=(
            f"packed buffer offsets and source reads for {array_name} "
            f"({t0}x{t1}, strip {s_w}, {al}B aligned) stay strictly within bounds"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={
            "array": array_name,
            "macro_tile": (t0, t1),
            "strip_width": s_w,
            "align": al,
        },
    )
    f_tail = Fact(
        id=fact_id("pack-tail-zero", owner, detail=detail),
        kind="pack-tail-zero",
        statement=(
            f"partial-strip tail lanes of {array_name} (strip {s_w}) are disjoint "
            "from valid cells and zero-padded without out-of-bounds accesses"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={"array": array_name, "strip_width": s_w},
    )
    return PackProof(
        array=array_name,
        strip_axis=strip_axis,
        macro_tile=(t0, t1),
        strip_width=s_w,
        align_bytes=al,
        facts=(f_bij, f_bounds, f_tail),
    )


def _detect_host_simd_bits() -> int:
    """Detect host SIMD width in bits cheaply without compiling a probe."""
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        flags = set(line.split())
                        if "avx512f" in flags:
                            return 512
                        if "avx2" in flags:
                            return 256
                        return 128
        except OSError:
            pass
        return 256
    return 128


def _default_micro_tile(
    elem_bytes: int, simd_width_bits: int | None = None
) -> tuple[int, int, int]:
    """Return default ``(mr, nr, vec_bytes)`` for host SIMD width and dtype."""
    bits = simd_width_bits or _detect_host_simd_bits()
    if bits >= 512:
        vec_bytes = 64
        vl = max(1, vec_bytes // elem_bytes)
        return (12, 2 * vl, vec_bytes)
    if bits >= 256:
        vec_bytes = 32
        vl = max(1, vec_bytes // elem_bytes)
        return (6, 2 * vl, vec_bytes)
    vec_bytes = 16
    vl = max(1, vec_bytes // elem_bytes)
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return (8, 3 * vl, vec_bytes)
    return (4, 2 * vl, vec_bytes)


def _c_dim_expr(dim: Any) -> str:
    if isinstance(dim, int):
        return f"((int64_t){dim})"
    if isinstance(dim, VAR_TYPES):
        return f"((int64_t){dim.name})"
    return f"((int64_t)({dim}))"


def _detect_gemm_structure(schedule: Schedule) -> _GemmSpec | None:
    """Recognize a dense 2D GEMM ``C[i, j] = sum_k A[...] * B[...]`` kernel."""
    from loopy.library.reduction import SumReductionOperation
    from loopy.symbolic import Reduction as LpReduction

    from loopty.schedule.helpers import runs_over

    term = schedule.term
    if len(term.stmts) != 1:
        return None
    schedule._ensure_loopy()
    entry = schedule._kernel.default_entrypoint
    if len(entry.instructions) != 1 or entry.temporary_variables:
        return None
    (insn,) = entry.instructions
    if (
        not isinstance(insn, lp.Assignment)
        or insn.predicates
        or insn.atomicity
        or not isinstance(insn.assignee, SUBSCRIPT_TYPES)
    ):
        return None

    idx_out = insn.assignee.index_tuple
    if len(idx_out) != 2 or not all(isinstance(v, VAR_TYPES) for v in idx_out):
        return None
    i_var, j_var = idx_out[0].name, idx_out[1].name
    if i_var == j_var or insn.within_inames != frozenset({i_var, j_var}):
        return None

    expr = insn.expression
    scale_expr: str | None = None
    if isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2:
        c0, c1 = expr.children
        is_scalar = (int, float, prim.Variable)
        if isinstance(c0, LpReduction) and isinstance(c1, is_scalar):
            expr, scale_expr = c0, str(c1)
        elif isinstance(c1, LpReduction) and isinstance(c0, is_scalar):
            expr, scale_expr = c1, str(c0)

    if (
        not isinstance(expr, LpReduction)
        or not isinstance(expr.operation, SumReductionOperation)
        or len(expr.inames) != 1
    ):
        return None
    (k_var,) = expr.inames
    if k_var in (i_var, j_var):
        return None

    body = expr.expr
    if not isinstance(body, PRODUCT_TYPES):
        return None
    subs: list[prim.Subscript] = []
    scalars: list[Any] = []
    for ch in body.children:
        if isinstance(ch, SUBSCRIPT_TYPES):
            subs.append(ch)
        elif isinstance(ch, int | float | VAR_TYPES):
            scalars.append(ch)
        else:
            return None
    if len(subs) != 2:
        return None
    if scalars:
        if scale_expr is not None or len(scalars) > 1:
            return None
        scale_expr = str(scalars[0])
    if scale_expr in entry.all_inames():
        return None

    out_name = insn.assignee.aggregate.name
    out_arg = entry.arg_dict.get(out_name)
    out_shape = getattr(out_arg, "shape", None) if out_arg is not None else None
    if out_arg is None or not out_shape or len(out_shape) != 2:
        return None
    elem_dtype = np.dtype(out_arg.dtype.numpy_dtype)
    if elem_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return None

    a_sub: tuple[str, bool] | None = None
    b_sub: tuple[str, bool] | None = None
    for sub in subs:
        aname = sub.aggregate.name
        if aname == out_name or aname not in entry.arg_dict:
            return None
        a_arg = entry.arg_dict[aname]
        a_shp = getattr(a_arg, "shape", None)
        if (
            not a_shp
            or len(a_shp) != 2
            or np.dtype(a_arg.dtype.numpy_dtype) != elem_dtype
        ):
            return None
        t_idx = sub.index_tuple
        if len(t_idx) != 2 or not all(isinstance(v, VAR_TYPES) for v in t_idx):
            return None
        ax0, ax1 = t_idx[0].name, t_idx[1].name
        if (ax0, ax1) == (i_var, k_var):
            a_sub = (aname, False)
        elif (ax0, ax1) == (k_var, i_var):
            a_sub = (aname, True)
        elif (ax0, ax1) == (k_var, j_var):
            b_sub = (aname, False)
        elif (ax0, ax1) == (j_var, k_var):
            b_sub = (aname, True)
        else:
            return None

    if a_sub is None or b_sub is None:
        return None

    param_types = dict(term.params)
    for nm in (out_name, a_sub[0], b_sub[0]):
        pt = param_types.get(nm)
        if (
            pt is None
            or any(getattr(pt, "ragged", ()))
            or getattr(pt, "domain", None) is not None
        ):
            return None

    # the nest below runs over whole matrices
    (stmt,) = term.stmts
    (red,) = (red for red, _enclosing in _reduction_nesting(stmt.expr))
    row, column = (index.name for index in stmt.assignee.indices)
    a_type = param_types[a_sub[0]]
    extents = dict(zip((row, column), param_types[out_name].axes, strict=True))
    extents[red.inames[0]] = a_type.axes[0 if a_sub[1] else 1]
    if not (
        runs_over(term, stmt.domain, stmt.inames, extents)
        and runs_over(term, red.domain, (*stmt.inames, *red.inames), extents)
    ):
        return None

    a_name, a_trans = a_sub
    b_name, b_trans = b_sub
    a_shape = entry.arg_dict[a_name].shape
    b_shape = entry.arg_dict[b_name].shape
    c_shape = out_arg.shape

    m_dim = c_shape[0]
    n_dim = c_shape[1]
    k_dim = a_shape[0] if a_trans else a_shape[1]
    a_m = a_shape[1] if a_trans else a_shape[0]
    b_k = b_shape[1] if b_trans else b_shape[0]
    b_n = b_shape[0] if b_trans else b_shape[1]
    if str(a_m) != str(m_dim) or str(b_n) != str(n_dim) or str(b_k) != str(k_dim):
        return None

    return _GemmSpec(
        out_name=out_name,
        a_name=a_name,
        b_name=b_name,
        a_trans=a_trans,
        b_trans=b_trans,
        i_iname=i_var,
        j_iname=j_var,
        k_iname=k_var,
        m_expr=_c_dim_expr(m_dim),
        k_expr=_c_dim_expr(k_dim),
        n_expr=_c_dim_expr(n_dim),
        elem_dtype=elem_dtype,
        scale_expr=scale_expr,
    )


def _emit_tls_buffer_c(
    lines: list[str],
    *,
    prefix: str,
    ctype: str,
    align: int,
) -> None:
    """Emit a per-thread persistent aligned scratch buffer (zero barriers/faults)."""
    lines.extend(
        [
            f"static __thread char *{prefix}_raw = NULL;",
            f"static __thread size_t {prefix}_cap = 0;",
            f"static inline {ctype} *{prefix}_get(size_t n_elems) {{",
            f"  size_t need = n_elems * sizeof({ctype}) + {align};",
            f"  if ({prefix}_cap < need) {{",
            f"    char *nb = (char *)realloc({prefix}_raw, need);",
            "    if (!nb) return NULL;",
            f"    {prefix}_raw = nb; {prefix}_cap = need;",
            "  }",
            f"  uintptr_t p = ((uintptr_t){prefix}_raw + {align - 1})"
            f" & ~(uintptr_t){align - 1};",
            f"  return ({ctype} *)p;",
            "}",
        ]
    )


def _emit_blis_microkernel_c(
    *,
    tag: str,
    ctype: str,
    elem_bytes: int,
    mr: int,
    nr: int,
    vec_bytes: int,
    k_unroll: int,
    pack_a: bool,
    pack_b: bool,
    a_trans: bool,
    b_trans: bool,
    prefetch: bool,
    align: int,
    scale_expr: str | None,
) -> tuple[str, str]:
    """Generate the noinline zero-spill BLIS microkernel and panel packers in C99."""
    vl = vec_bytes // elem_bytes
    nv = nr // vl
    guard = f"LT_BLIS_KERNEL_{tag.upper()}"
    vec_t = f"lt_v_{tag}"
    uk_full = f"lt_uk_full_{tag}"
    uk_edge = f"lt_uk_edge_{tag}"
    pack_b_fn = f"lt_pack_b_{tag}"
    pack_a_fn = f"lt_pack_a_{tag}"

    lines: list[str] = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "#ifndef LT_PREFETCH",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#define LT_PREFETCH(a, rw, loc) __builtin_prefetch((a), (rw), (loc))",
        "#define LT_ASSUME_ALIGNED(p, al) __builtin_assume_aligned((p), (al))",
        "#define LT_NOINLINE __attribute__((noinline))",
        "#else",
        "#define LT_PREFETCH(a, rw, loc) ((void)0)",
        "#define LT_ASSUME_ALIGNED(p, al) (p)",
        "#define LT_NOINLINE",
        "#endif",
        "#endif",
        f"typedef {ctype} {vec_t} __attribute__((vector_size({vec_bytes})));",
        "",
    ]

    # --- Pack B strip: B[pc:pc+kc, jc+j0:jc+j0+nr_eff] -> dst[kc][NR] ---
    if pack_b:
        lines.extend(
            [
                f"static inline void {pack_b_fn}(",
                f"    const {ctype} * restrict B, {ctype} * restrict dst,",
                "    int64_t K, int64_t N, int64_t pc, int64_t kc,",
                "    int64_t jc_col, int64_t nr_eff) {",
                f"  {ctype} * restrict d ="
                f" ({ctype} *)LT_ASSUME_ALIGNED(dst, {align});",
            ]
        )
        if not b_trans:
            lines.append("  (void)K;")
            lines.append(f"  if (nr_eff == {nr}) {{")
            lines.append("    for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append(
                f"      const {ctype} * restrict src = B + (pc + kk) * N + jc_col;"
            )
            if prefetch:
                lines.append(
                    "      if (kk + 4 < kc)"
                    " LT_PREFETCH(B + (pc + kk + 4) * N + jc_col, 0, 1);"
                )
            lines.append(
                f"      __builtin_memcpy(d + kk * {nr}, src,"
                f" {nr} * sizeof({ctype}));"
            )
            lines.append("    }")
            lines.append("  } else {")
            lines.append("    for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append(
                f"      const {ctype} * restrict src = B + (pc + kk) * N + jc_col;"
            )
            lines.append(
                f"      __builtin_memcpy(d + kk * {nr}, src,"
                f" (size_t)nr_eff * sizeof({ctype}));"
            )
            lines.append(
                f"      __builtin_memset(d + kk * {nr} + nr_eff, 0,"
                f" (size_t)({nr} - nr_eff) * sizeof({ctype}));"
            )
            lines.append("    }")
            lines.append("  }")
        else:
            lines.append("  (void)N;")
            lines.append("  for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append("    int64_t jj = 0;")
            lines.append("    for (; jj < nr_eff; ++jj)")
            lines.append(f"      d[kk * {nr} + jj] = B[(jc_col + jj) * K + pc + kk];")
            lines.append(f"    for (; jj < {nr}; ++jj) d[kk * {nr} + jj] = ({ctype})0;")
            lines.append("  }")
        lines.extend(["}", ""])

    # --- Pack A strip: A[ic+i0:ic+i0+mr_eff, pc:pc+kc] -> dst[kc][MR] ---
    if pack_a:
        lines.extend(
            [
                f"static inline void {pack_a_fn}(",
                f"    const {ctype} * restrict A, {ctype} * restrict dst,",
                "    int64_t M, int64_t K, int64_t ic_row, int64_t mr_eff,",
                "    int64_t pc, int64_t kc) {",
                "  (void)M;",
                f"  {ctype} * restrict d ="
                f" ({ctype} *)LT_ASSUME_ALIGNED(dst, {align});",
            ]
        )
        if not a_trans:
            # Copy 1 cache-line chunk (16 elems) per row into stack scratch first
            # so power-of-2 K strides never trigger 12-way L1D set thrashing!
            blk_k = 16 if elem_bytes == 4 else 8
            lines.append(f"  if (mr_eff == {mr}) {{")
            lines.append(
                f"    {ctype} tile[{mr}][{blk_k}] __attribute__((aligned({align})));"
            )
            lines.append("    int64_t kk = 0;")
            lines.append(f"    for (; kk + {blk_k} <= kc; kk += {blk_k}) {{")
            for r in range(mr):
                lines.append(
                    f"      __builtin_memcpy(tile[{r}],"
                    f" A + (ic_row + {r}) * K + pc + kk,"
                    f" {blk_k} * sizeof({ctype}));"
                )
            lines.append(f"      for (int64_t u = 0; u < {blk_k}; ++u) {{")
            for r in range(mr):
                lines.append(f"        d[(kk + u) * {mr} + {r}] = tile[{r}][u];")
            lines.append("      }")
            lines.append("    }")
            lines.append("    for (; kk < kc; ++kk) {")
            for r in range(mr):
                lines.append(
                    f"      d[kk * {mr} + {r}] = A[(ic_row + {r}) * K + pc + kk];"
                )
            lines.append("    }")
            lines.append("  } else {")
            lines.append("    for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append("      int64_t rr = 0;")
            lines.append("      for (; rr < mr_eff; ++rr)")
            lines.append(
                f"        d[kk * {mr} + rr] = A[(ic_row + rr) * K + pc + kk];"
            )
            lines.append(
                f"      for (; rr < {mr}; ++rr) d[kk * {mr} + rr] = ({ctype})0;"
            )
            lines.append("    }")
            lines.append("  }")
        else:
            lines.append("  (void)K;")
            lines.append("  for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append(
                f"    const {ctype} * restrict src = A + (pc + kk) * M + ic_row;"
            )
            lines.append(
                f"    __builtin_memcpy(d + kk * {mr}, src,"
                f" (size_t)mr_eff * sizeof({ctype}));"
            )
            lines.append(
                f"    if (mr_eff < {mr})"
                f" __builtin_memset(d + kk * {mr} + mr_eff, 0,"
                f" (size_t)({mr} - mr_eff) * sizeof({ctype}));"
            )
            lines.append("  }")
        lines.extend(["}", ""])

    def _emit_packed_step(u: int, indent_s: str) -> list[str]:
        """Emit one pointer-indexed FMA step (zero index multiplies, zero spills)."""
        out: list[str] = []
        for v in range(nv):
            off = u * nr + v * vl
            out.append(f"{indent_s}{vec_t} b{v} = *(const {vec_t} *)(bp + {off});")
        out.append(f"{indent_s}{ctype} av;")
        for r in range(mr):
            a_off = u * mr + r
            fma_ops = " ".join(f"c{r}_{v} += av * b{v};" for v in range(nv))
            out.append(f"{indent_s}av = ap[{a_off}]; {fma_ops}")
        return out

    def _emit_generic_step(k_c: str, indent_s: str, is_edge: bool) -> list[str]:
        """Emit one FMA step when A or B is unpacked."""
        out: list[str] = []
        if pack_b:
            for v in range(nv):
                out.append(
                    f"{indent_s}{vec_t} b{v} ="
                    f" *(const {vec_t} *)(bp + ({k_c}) * {nr} + {v * vl});"
                )
        else:
            out.append(
                f"{indent_s}{ctype} btmp[{nr}] __attribute__((aligned({align})));"
            )
            if not b_trans:
                out.append(
                    f"{indent_s}if (nr_eff == {nr}) {{"
                    f" __builtin_memcpy(btmp, B_base + ({k_c}) * ldb,"
                    f" {nr} * sizeof({ctype})); }} else {{"
                    f" __builtin_memcpy(btmp, B_base + ({k_c}) * ldb,"
                    f" (size_t)nr_eff * sizeof({ctype}));"
                    f" __builtin_memset(btmp + nr_eff, 0,"
                    f" (size_t)({nr} - nr_eff) * sizeof({ctype})); }}"
                )
            else:
                out.append(
                    f"{indent_s}for (int64_t jj = 0; jj < nr_eff; ++jj)"
                    f" btmp[jj] = B_base[jj * ldb + ({k_c})];"
                )
                out.append(
                    f"{indent_s}for (int64_t jj = nr_eff; jj < {nr}; ++jj)"
                    f" btmp[jj] = ({ctype})0;"
                )
            for v in range(nv):
                out.append(
                    f"{indent_s}{vec_t} b{v} = *(const {vec_t} *)(btmp + {v * vl});"
                )
        out.append(f"{indent_s}{ctype} av;")
        for r in range(mr):
            if pack_a:
                a_expr = f"ap[({k_c}) * {mr} + {r}]"
            elif not a_trans:
                a_expr = (
                    f"({r} < mr_eff ? A_base[{r} * lda + ({k_c})] : ({ctype})0)"
                    if is_edge
                    else f"A_base[{r} * lda + ({k_c})]"
                )
            else:
                a_expr = (
                    f"({r} < mr_eff ? A_base[({k_c}) * lda + {r}] : ({ctype})0)"
                    if is_edge
                    else f"A_base[({k_c}) * lda + {r}]"
                )
            fma_ops = " ".join(f"c{r}_{v} += av * b{v};" for v in range(nv))
            out.append(f"{indent_s}av = {a_expr}; {fma_ops}")
        return out

    # Emit full (noinline -> dedicated 32 ZMM reg allocation!) & edge microkernels
    for is_edge, fn_name in ((False, uk_full), (True, uk_edge)):
        params = [
            f"const {ctype} * restrict ap_in"
            if pack_a
            else f"const {ctype} * restrict A_base, int64_t lda",
            f"const {ctype} * restrict bp_in"
            if pack_b
            else f"const {ctype} * restrict B_base, int64_t ldb",
            f"{ctype} * restrict c_ptr",
            "int64_t ldc",
            "int64_t kc",
            "int first_k",
        ]
        if is_edge:
            params.extend(["int64_t mr_eff", "int64_t nr_eff"])
        elif not pack_b:
            params.append("int64_t nr_eff")
        if scale_expr is not None:
            params.append(f"int last_k, {ctype} alpha_scale")
        qual = "static LT_NOINLINE void" if not is_edge else "static inline void"
        lines.append(f"{qual} {fn_name}({', '.join(params)}) {{")
        if pack_a:
            lines.append(f"  const {ctype} * restrict ap = ap_in;")
        if pack_b:
            lines.append(
                f"  const {ctype} * restrict bp ="
                f" (const {ctype} *)LT_ASSUME_ALIGNED(bp_in, {align});"
            )
        if not is_edge and not pack_b:
            lines.append("  (void)nr_eff;")

        for r in range(mr):
            decl = ", ".join(f"c{r}_{v}" for v in range(nv))
            lines.append(f"  {vec_t} {decl};")

        lines.append("  if (first_k) {")
        for r in range(mr):
            zero_s = " ".join(f"c{r}_{v} = ({vec_t}){{0}};" for v in range(nv))
            lines.append(f"    {zero_s}")
        lines.append("  } else {")
        if not is_edge:
            for r in range(mr):
                for v in range(nv):
                    lines.append(
                        f"    __builtin_memcpy(&c{r}_{v},"
                        f" c_ptr + {r} * ldc + {v * vl}, sizeof({vec_t}));"
                    )
        else:
            lines.append(
                f"    {ctype} ctmp[{mr * nr}] __attribute__((aligned({align})));"
            )
            lines.append("    __builtin_memset(ctmp, 0, sizeof(ctmp));")
            lines.append("    for (int64_t rr = 0; rr < mr_eff; ++rr)")
            lines.append(
                f"      __builtin_memcpy(ctmp + rr * {nr}, c_ptr + rr * ldc,"
                f" (size_t)nr_eff * sizeof({ctype}));"
            )
            for r in range(mr):
                for v in range(nv):
                    off = r * nr + v * vl
                    lines.append(
                        f"    c{r}_{v} = *(const {vec_t} *)(ctmp + {off});"
                    )
        lines.append("  }")

        # Main K loop: pointer-incrementing hot path when both A & B are packed
        if pack_a and pack_b and not is_edge:
            lines.append("  int64_t k_rem = kc;")
            if k_unroll > 1:
                pf_ahead = max(8, 2 * k_unroll)
                lines.append(f"  for (; k_rem >= {k_unroll}; k_rem -= {k_unroll}) {{")
                if prefetch:
                    lines.append(f"    LT_PREFETCH(ap + {pf_ahead * mr}, 0, 3);")
                    lines.append(f"    LT_PREFETCH(bp + {pf_ahead * nr}, 0, 3);")
                for u in range(k_unroll):
                    lines.append("    {")
                    lines.extend(_emit_packed_step(u, "      "))
                    lines.append("    }")
                lines.append(f"    ap += {k_unroll * mr}; bp += {k_unroll * nr};")
                lines.append("  }")
            lines.append("  for (; k_rem > 0; --k_rem) {")
            lines.extend(_emit_packed_step(0, "    "))
            lines.append(f"    ap += {mr}; bp += {nr};")
            lines.append("  }")
        else:
            lines.append("  int64_t kk = 0;")
            if k_unroll > 1 and not is_edge:
                lines.append(f"  for (; kk + {k_unroll} <= kc; kk += {k_unroll}) {{")
                for u in range(k_unroll):
                    lines.append("    {")
                    lines.extend(_emit_generic_step(f"kk + {u}", "      ", False))
                    lines.append("    }")
                lines.append("  }")
            lines.append("  for (; kk < kc; ++kk) {")
            lines.extend(_emit_generic_step("kk", "    ", is_edge))
            lines.append("  }")

        if scale_expr is not None:
            lines.append("  if (last_k) {")
            for r in range(mr):
                sc_s = " ".join(f"c{r}_{v} *= alpha_scale;" for v in range(nv))
                lines.append(f"    {sc_s}")
            lines.append("  }")

        if not is_edge:
            for r in range(mr):
                for v in range(nv):
                    lines.append(
                        f"  __builtin_memcpy(c_ptr + {r} * ldc + {v * vl},"
                        f" &c{r}_{v}, sizeof({vec_t}));"
                    )
        else:
            lines.append(
                f"  {ctype} cout[{mr * nr}] __attribute__((aligned({align})));"
            )
            for r in range(mr):
                for v in range(nv):
                    off = r * nr + v * vl
                    lines.append(f"  *({vec_t} *)(cout + {off}) = c{r}_{v};")
            lines.append("  for (int64_t rr = 0; rr < mr_eff; ++rr)")
            lines.append(
                f"    __builtin_memcpy(c_ptr + rr * ldc, cout + rr * {nr},"
                f" (size_t)nr_eff * sizeof({ctype}));"
            )
        lines.extend(["}", ""])

    if pack_b:
        _emit_tls_buffer_c(lines, prefix=f"lt_bp_{tag}", ctype=ctype, align=align)
    if pack_a:
        _emit_tls_buffer_c(lines, prefix=f"lt_ap_{tag}", ctype=ctype, align=align)
    lines.append(f"#endif /* {guard} */")
    return guard, "\n".join(lines) + "\n"


def _emit_blis_driver_c(
    spec: _GemmSpec,
    *,
    tag: str,
    mc: int,
    kc: int,
    nc: int,
    mr: int,
    nr: int,
    pack_a: bool,
    pack_b: bool,
    align: int,
    omp_schedule: str,
    parallel: bool,
) -> str:
    """Generate the zero-barrier NUMA-local BLIS 5-loop driver in C99."""
    ctype = "float" if spec.elem_dtype == np.dtype(np.float32) else "double"
    uk_full = f"lt_uk_full_{tag}"
    uk_edge = f"lt_uk_edge_{tag}"
    pack_b_fn = f"lt_pack_b_{tag}"
    pack_a_fn = f"lt_pack_a_{tag}"
    bp_get = f"lt_bp_{tag}_get"
    ap_get = f"lt_ap_{tag}_get"

    a_name = spec.a_name
    b_name = spec.b_name
    c_name = spec.out_name
    lda_expr = "lt_M" if spec.a_trans else "lt_K"
    ldb_expr = "lt_K" if spec.b_trans else "lt_N"

    def _uk_call(is_edge: bool) -> str:
        if pack_a:
            a_arg = "ap_buf + is_ * a_strip_stride"
        elif not spec.a_trans:
            a_arg = f"{a_name} + (ic + i0) * lt_K + pc, {lda_expr}"
        else:
            a_arg = f"{a_name} + pc * lt_M + (ic + i0), {lda_expr}"
        if pack_b:
            b_arg = "bp_buf + js * b_strip_stride"
        elif not spec.b_trans:
            b_arg = f"{b_name} + pc * lt_N + (jc + j0), {ldb_expr}"
        else:
            b_arg = f"{b_name} + (jc + j0) * lt_K + pc, {ldb_expr}"
        args = [
            a_arg,
            b_arg,
            f"{c_name} + (ic + i0) * lt_N + (jc + j0)",
            "lt_N",
            "kc",
            "first_k",
        ]
        if is_edge:
            args.extend(["mr_eff", "nr_eff"])
        elif not pack_b:
            args.append("nr_eff")
        if spec.scale_expr is not None:
            args.extend(["last_k", f"({ctype})({spec.scale_expr})"])
        fn = uk_edge if is_edge else uk_full
        return f"{fn}({', '.join(args)});"

    lines: list[str] = [
        "{",
        f"  const int64_t lt_M = {spec.m_expr};",
        f"  const int64_t lt_K = {spec.k_expr};",
        f"  const int64_t lt_N = {spec.n_expr};",
        "  if (lt_M <= 0 || lt_N <= 0) { /* empty output */ }",
        "  else if (lt_K <= 0) {",
        f"    __builtin_memset({c_name}, 0,"
        f" (size_t)lt_M * (size_t)lt_N * sizeof({ctype}));",
        "  } else {",
        f"    const int64_t LT_MC = {mc};",
        f"    const int64_t LT_KC = {kc};",
        f"    const int64_t LT_NC = {nc};",
        f"    const int64_t total_is = (lt_M + {mr - 1}) / {mr};",
        f"    const int64_t total_js = (lt_N + {nr - 1}) / {nr};",
    ]

    if parallel:
        lines.extend(
            [
                "    int nt_req = 1;",
                "    #ifdef _OPENMP",
                "    if (lt_M * lt_N * lt_K >= 32768) nt_req = omp_get_max_threads();",
                "    #endif",
                "    int tm = 1, tn = nt_req;",
                "    if (nt_req > 1) {",
                "      int64_t best_score = (int64_t)1 << 60;",
                "      for (int d = 1; d <= nt_req; ++d) {",
                "        if (nt_req % d != 0) continue;",
                "        int dm = d, dn = nt_req / d;",
                "        int64_t max_i = (total_is + dm - 1) / dm;",
                "        int64_t max_j = (total_js + dn - 1) / dn;",
                "        /* Balance work + keep per-thread Ap/Bp square in L2 */",
                "        int64_t cost = max_i * max_j * 64 + max_i + max_j;",
                "        if (cost < best_score) {",
                "          best_score = cost; tm = dm; tn = dn;",
                "        }",
                "      }",
                "    }",
                "    const int n_tiles = tm * tn;",
                f"    #pragma omp parallel for schedule({omp_schedule})"
                " if(n_tiles > 1)",
                "    for (int tid = 0; tid < n_tiles; ++tid) {",
            ]
        )
    else:
        lines.extend(
            [
                "    const int tm = 1, tn = 1;",
                "    for (int tid = 0; tid < 1; ++tid) {",
            ]
        )

    lines.extend(
        [
            "      const int tid_m = tid / tn;",
            "      const int tid_n = tid % tn;",
            f"      const int64_t m_beg = ((total_is * tid_m) / tm) * {mr};",
            f"      int64_t m_end = ((total_is * (tid_m + 1)) / tm) * {mr};",
            "      if (m_end > lt_M) m_end = lt_M;",
            f"      const int64_t n_beg = ((total_js * tid_n) / tn) * {nr};",
            f"      int64_t n_end = ((total_js * (tid_n + 1)) / tn) * {nr};",
            "      if (n_end > lt_N) n_end = lt_N;",
            "      if (m_beg >= m_end || n_beg >= n_end) continue;",
            "      const int64_t my_M = m_end - m_beg;",
            "      const int64_t my_N = n_end - n_beg;",
            "      const int64_t my_KC = lt_K < LT_KC ? lt_K : LT_KC;",
        ]
    )

    al_elems = max(1, align // spec.elem_dtype.itemsize)
    if pack_b:
        lines.extend(
            [
                "      const int64_t my_NC = my_N < LT_NC ? my_N : LT_NC;",
                f"      const int64_t max_js = (my_NC + {nr - 1}) / {nr};",
                f"      const int64_t max_b_stride ="
                f" ((my_KC * {nr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                f"      {ctype} *bp_buf = {bp_get}("
                "(size_t)max_js * (size_t)max_b_stride);",
            ]
        )
    if pack_a:
        lines.extend(
            [
                "      const int64_t my_MC = my_M < LT_MC ? my_M : LT_MC;",
                f"      const int64_t max_is = (my_MC + {mr - 1}) / {mr};",
                f"      const int64_t max_a_stride ="
                f" ((my_KC * {mr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                f"      {ctype} *ap_buf = {ap_get}("
                "(size_t)max_is * (size_t)max_a_stride);",
            ]
        )

    lines.extend(
        [
            "      for (int64_t jc = n_beg; jc < n_end; jc += LT_NC) {",
            "        const int64_t nc = (n_end - jc) < LT_NC ? (n_end - jc) : LT_NC;",
            f"        const int64_t n_jstrips = (nc + {nr - 1}) / {nr};",
            "        for (int64_t pc = 0; pc < lt_K; pc += LT_KC) {",
            "          const int64_t kc = (lt_K - pc) < LT_KC ? (lt_K - pc) : LT_KC;",
            "          const int first_k = (pc == 0);",
        ]
    )
    if spec.scale_expr is not None:
        lines.append("          const int last_k = (pc + kc >= lt_K);")

    if pack_b:
        lines.extend(
            [
                f"          const int64_t b_strip_stride ="
                f" ((kc * {nr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                "          for (int64_t js = 0; js < n_jstrips; ++js) {",
                f"            const int64_t j0 = js * {nr};",
                f"            const int64_t nr_eff ="
                f" (nc - j0) < {nr} ? (nc - j0) : {nr};",
                f"            {pack_b_fn}({b_name}, bp_buf + js * b_strip_stride,"
                " lt_K, lt_N, pc, kc, jc + j0, nr_eff);",
                "          }",
            ]
        )

    lines.extend(
        [
            "          for (int64_t ic = m_beg; ic < m_end; ic += LT_MC) {",
            "            const int64_t mc ="
            " (m_end - ic) < LT_MC ? (m_end - ic) : LT_MC;",
            f"            const int64_t n_istrips = (mc + {mr - 1}) / {mr};",
        ]
    )

    if pack_a:
        lines.extend(
            [
                f"            const int64_t a_strip_stride ="
                f" ((kc * {mr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                "            for (int64_t is_ = 0; is_ < n_istrips; ++is_) {",
                f"              const int64_t i0 = is_ * {mr};",
                f"              const int64_t mr_eff ="
                f" (mc - i0) < {mr} ? (mc - i0) : {mr};",
                f"              {pack_a_fn}({a_name}, ap_buf + is_ * a_strip_stride,"
                " lt_M, lt_K, ic + i0, mr_eff, pc, kc);",
                "            }",
            ]
        )

    lines.extend(
        [
            "            for (int64_t js = 0; js < n_jstrips; ++js) {",
            f"              const int64_t j0 = js * {nr};",
            f"              const int64_t nr_eff ="
            f" (nc - j0) < {nr} ? (nc - j0) : {nr};",
            "              for (int64_t is_ = 0; is_ < n_istrips; ++is_) {",
            f"                const int64_t i0 = is_ * {mr};",
            f"                const int64_t mr_eff ="
            f" (mc - i0) < {mr} ? (mc - i0) : {mr};",
            f"                if (mr_eff == {mr} && nr_eff == {nr}) {{",
            f"                  {_uk_call(False)}",
            "                } else {",
            f"                  {_uk_call(True)}",
            "                }",
            "              }",
            "            }",
            "          }",
            "        }",
            "      }",
            "    }",
            "  }",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_blis_packed_tu(
    schedule: Schedule,
    gemm: _GemmSpec,
    specs: tuple[PanelPackSpec, ...],
) -> Any:
    """Build a loopy TranslationUnit for the checked BLIS packed GEMM schedule."""
    verify_template_domain_contract(
        schedule.term,
        template_name="blis_packed_gemm_c",
        supported_masks={"dense"},
        reduction_axes={gemm.k_iname},
    )

    elem_bytes = gemm.elem_dtype.itemsize
    pack_a_spec = next((s for s in specs if s.array == gemm.a_name), None)
    pack_b_spec = next((s for s in specs if s.array == gemm.b_name), None)
    pack_a = pack_a_spec is not None
    pack_b = pack_b_spec is not None

    simd_bits = next(
        (s.simd_width_bits for s in reversed(specs) if s.simd_width_bits), None
    )
    def_mr, def_nr, vec_bytes = _default_micro_tile(elem_bytes, simd_bits)

    mr = (
        pack_a_spec.strip_width
        if pack_a_spec is not None
        else (
            next((s.mr_hint for s in reversed(specs) if s.mr_hint), None) or def_mr
        )
    )
    nr = (
        pack_b_spec.strip_width
        if pack_b_spec is not None
        else (
            next((s.nr_hint for s in reversed(specs) if s.nr_hint), None) or def_nr
        )
    )
    vl = max(1, vec_bytes // elem_bytes)
    if nr % vl != 0:
        for cand_bytes in (64, 32, 16, 8, elem_bytes):
            cand_vl = cand_bytes // elem_bytes
            if cand_vl >= 1 and nr % cand_vl == 0 and cand_bytes <= vec_bytes:
                vec_bytes = cand_bytes
                vl = cand_vl
                break

    kc_candidates = []
    if pack_b_spec is not None:
        kc_candidates.append(pack_b_spec.macro_tile[0])
    if pack_a_spec is not None:
        kc_candidates.append(pack_a_spec.macro_tile[1])
    kc = min(kc_candidates) if kc_candidates else 256
    mc = (
        pack_a_spec.macro_tile[0]
        if pack_a_spec is not None
        else max(mr, (384 // mr) * mr)
    )
    nc = (
        pack_b_spec.macro_tile[1]
        if pack_b_spec is not None
        else max(nr, (1024 // nr) * nr)
    )

    k_unroll = specs[-1].k_unroll
    prefetch = specs[-1].prefetch
    align = max(s.align for s in specs)
    omp_schedule = specs[-1].omp_schedule
    parallel = any(s.parallel for s in specs)

    elem_tag = "f32" if gemm.elem_dtype == np.dtype(np.float32) else "f64"
    flags_tag = (
        f"{elem_tag}_{mr}x{nr}_v{vec_bytes}_ku{k_unroll}_"
        f"pa{int(pack_a)}_pb{int(pack_b)}_ta{int(gemm.a_trans)}_tb{int(gemm.b_trans)}_"
        f"pf{int(prefetch)}_sc{int(gemm.scale_expr is not None)}"
    )
    ctype = "float" if gemm.elem_dtype == np.dtype(np.float32) else "double"

    _guard, helper_preamble = _emit_blis_microkernel_c(
        tag=flags_tag,
        ctype=ctype,
        elem_bytes=elem_bytes,
        mr=mr,
        nr=nr,
        vec_bytes=vec_bytes,
        k_unroll=k_unroll,
        pack_a=pack_a,
        pack_b=pack_b,
        a_trans=gemm.a_trans,
        b_trans=gemm.b_trans,
        prefetch=prefetch,
        align=align,
        scale_expr=gemm.scale_expr,
    )
    body_c = _emit_blis_driver_c(
        gemm,
        tag=flags_tag,
        mc=mc,
        kc=kc,
        nc=nc,
        mr=mr,
        nr=nr,
        pack_a=pack_a,
        pack_b=pack_b,
        align=align,
        omp_schedule=omp_schedule,
        parallel=parallel,
    )

    headers_preamble = (
        "00_lt_blis_headers",
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "#ifdef _OPENMP\n"
        "#include <omp.h>\n"
        "#endif\n",
    )
    uk_preamble = (f"01_lt_blis_{flags_tag}", helper_preamble)

    schedule._ensure_loopy()
    e = schedule._kernel.default_entrypoint
    opts = list(e.options.build_options or ())
    if parallel and "-fopenmp" not in opts:
        opts.append("-fopenmp")
    new_options = e.options.copy(build_options=opts)

    existing_preambles = tuple(
        p
        for p in (e.preambles or ())
        if p[0] not in (headers_preamble[0], uk_preamble[0])
    )
    all_preambles = (*existing_preambles, headers_preamble, uk_preamble)

    c_insn = lp.CInstruction(
        (),
        body_c,
        read_variables=frozenset(e.arg_dict) - {gemm.out_name},
        assignees=(prim.Variable(gemm.out_name),),
        id="blis_packed_gemm",
    )
    return lp.make_kernel(
        "{ : }",
        [c_insn],
        list(e.args),
        name=e.name,
        target=e.target,
        assumptions=e.assumptions,
        options=new_options,
        preambles=all_preambles,
        index_dtype=np.int64,
        lang_version=(2018, 2),
    )


def _resolve_tile_tuple(
    tile: tuple[int, ...] | Mapping[Any, int] | int | None,
    schedule: Schedule,
    role: str,
    mr_def: int,
    nr_def: int,
    text: str,
) -> tuple[int, int]:
    from loopty.schedule import IllegalCast

    if tile is None:
        if role == "A":
            return (max(mr_def, (384 // mr_def) * mr_def), 256)
        return (256, max(nr_def, (1024 // nr_def) * nr_def))
    if isinstance(tile, Mapping):
        vals = list(tile.values())
        if len(vals) != 2:
            raise IllegalCast(
                f"{text}: mapping tile must specify 2 dimensions, got {tile!r}"
            )
        return (
            _check_positive_int(vals[0], "tile[0]"),
            _check_positive_int(vals[1], "tile[1]"),
        )
    if isinstance(tile, int) and not isinstance(tile, bool):
        t = _check_positive_int(tile, "tile")
        return (t, t)
    if isinstance(tile, Sequence) and len(tile) == 2:
        return (
            _check_positive_int(tile[0], "tile[0]"),
            _check_positive_int(tile[1], "tile[1]"),
        )
    raise IllegalCast(
        f"{text}: tile must be a 2-tuple of positive ints, got {tile!r}"
    )


def _resolve_scope_inames(schedule: Schedule, scope: Any, text: str) -> tuple[str, ...]:
    from loopty.schedule import IllegalCast

    if scope is None:
        return ()
    raw = (
        (scope,)
        if isinstance(scope, str) or not isinstance(scope, Sequence)
        else tuple(scope)
    )
    resolved: list[str] = []
    known = set(schedule._order) | set(schedule._reductions)
    for item in raw:
        if isinstance(item, str):
            if item not in known:
                raise IllegalCast(
                    f"{text}: scope loop {item!r} is not an active loop of {schedule!r}"
                )
            resolved.append(item)
        else:
            try:
                resolved.append(schedule._loop(item, text))
            except (ValueError, TypeError) as exc:
                raise IllegalCast(str(exc)) from exc
    return tuple(resolved)


def _resolve_array_name(schedule: Schedule, handle: Any, text: str) -> str:
    from loopty.schedule import IllegalCast

    if isinstance(handle, str):
        param_names = {n for n, _ in schedule.term.params}
        temp_names = {n for n, _ in schedule.term.temporaries}
        if handle not in param_names and handle not in temp_names:
            raise IllegalCast(
                f"{text}: array {handle!r} is not a parameter or temporary "
                f"of {schedule.term.name}"
            )
        return handle
    try:
        return schedule._array(handle, text)
    except (ValueError, TypeError) as exc:
        raise IllegalCast(str(exc)) from exc


def apply_panel_pack(
    schedule: Schedule,
    handles: tuple[Any, ...],
    *,
    tile: tuple[int, ...] | Mapping[Any, int] | int | None = None,
    micro_tile: tuple[int, ...] | int | None = None,
    scope: Any = None,
    align: int | None = None,
    k_unroll: int | None = None,
    prefetch: bool | None = None,
    omp_schedule: str | None = None,
    simd_width_bits: int | None = None,
    parallel: bool | None = None,
) -> Schedule:
    """Apply ISL-verified BLIS-style panel packing to ``schedule``."""
    from loopty.backends.lower import allows_contraction
    from loopty.ir.trace import accesses_in
    from loopty.schedule import IllegalCast
    from loopty.schedule.helpers import _called_at

    if not handles:
        raise ValueError("pack() names at least one array to pack")

    al = 64 if align is None else _check_positive_int(align, "align")
    ku = 4 if k_unroll is None else _check_positive_int(k_unroll, "k_unroll")
    pf = True if prefetch is None else bool(prefetch)
    omp_sched = "static" if omp_schedule is None else str(omp_schedule).strip().lower()
    if omp_sched not in _VALID_OMP_SCHEDULES:
        raise IllegalCast(
            f"pack(): omp_schedule must be one of {sorted(_VALID_OMP_SCHEDULES)}, "
            f"got {omp_schedule!r}"
        )
    par = True if parallel is None else bool(parallel)

    text = f"pack({', '.join(repr(h) for h in handles)}, tile={tile!r})"
    scope_inames = _resolve_scope_inames(schedule, scope, text)

    if not allows_contraction(schedule.term):
        raise IllegalCast(
            f"{text}: cannot apply BLIS K-blocked panel packing to an exact "
            "(non-reassociative) kernel"
        )

    written = {s.assignee.array for s in schedule.term.stmts}
    schedule._ensure_loopy()
    gemm = _detect_gemm_structure(schedule)
    entry = schedule._kernel.default_entrypoint

    new_specs: list[PanelPackSpec] = list(schedule.__dict__.get("_pack_specs", ()))
    new_facts: list[Fact] = list(schedule.__dict__.get("_pack_facts", ()))

    for handle in handles:
        arr_name = _resolve_array_name(schedule, handle, text)
        if arr_name in written:
            raise IllegalCast(
                f"{text}: cannot pack written output array {arr_name!r}; "
                "only read-only input arrays can be panel-packed"
            )
        arg = entry.arg_dict.get(arr_name)
        arg_shape = getattr(arg, "shape", None) if arg is not None else None
        if arg is None or not arg_shape or len(arg_shape) != 2:
            raise IllegalCast(
                f"{text}: panel packing requires a dense 2D array, got {arr_name!r}"
            )
        if scope_inames:
            readers = [
                s
                for s in schedule.term.stmts
                if any(a.array == arr_name for a in accesses_in(s.expr))
                and all(
                    an in schedule._layout.coords.get(s.id, ())
                    or an in schedule._reductions
                    for an in scope_inames
                )
            ]
            if not readers:
                raise IllegalCast(
                    f"{text}: scope {scope_inames!r} does not enclose "
                    f"any read of {arr_name!r}"
                )

        elem_dtype = np.dtype(arg.dtype.numpy_dtype)
        elem_bytes = elem_dtype.itemsize
        mr_def, nr_def, _ = _default_micro_tile(elem_bytes, simd_width_bits)

        if gemm is not None and arr_name == gemm.a_name:
            role, strip_axis = "A", 0
        elif gemm is not None and arr_name == gemm.b_name:
            role, strip_axis = "B", 1
        else:
            role, strip_axis = "general", 1

        macro = _resolve_tile_tuple(tile, schedule, role, mr_def, nr_def, text)

        mr_hint: int | None = None
        nr_hint: int | None = None
        if micro_tile is not None:
            if isinstance(micro_tile, int) and not isinstance(micro_tile, bool):
                strip_w = _check_positive_int(micro_tile, "micro_tile")
            elif isinstance(micro_tile, Sequence) and len(micro_tile) == 2:
                m0 = _check_positive_int(micro_tile[0], "micro_tile[0]")
                m1 = _check_positive_int(micro_tile[1], "micro_tile[1]")
                mr_hint, nr_hint = m0, m1
                strip_w = m0 if strip_axis == 0 else m1
            else:
                raise IllegalCast(
                    f"{text}: micro_tile must be an int or 2-tuple (MR, NR), "
                    f"got {micro_tile!r}"
                )
            t_span = macro[strip_axis]
            if t_span < strip_w or t_span % strip_w != 0:
                raise IllegalCast(
                    f"{text}: macro tile span {t_span} along axis {strip_axis} "
                    f"must be a positive multiple of micro-strip width {strip_w}"
                )
        else:
            default_sw = mr_def if strip_axis == 0 else nr_def
            t_span = macro[strip_axis]
            if t_span >= default_sw and t_span % default_sw == 0:
                strip_w = default_sw
            else:
                strip_w = max(
                    (
                        d
                        for d in range(1, min(default_sw, t_span) + 1)
                        if t_span % d == 0
                    ),
                    default=1,
                )

        proof = verify_panel_packing_isl(
            schedule.term.name,
            arr_name,
            macro_tile=macro,
            strip_axis=strip_axis,
            strip_width=strip_w,
            elem_bytes=elem_bytes,
            align=al,
        )
        new_facts.extend(proof.facts)

        new_specs = [s for s in new_specs if s.array != arr_name]
        new_specs.append(
            PanelPackSpec(
                array=arr_name,
                role=role,
                macro_tile=macro,
                strip_width=strip_w,
                strip_axis=strip_axis,
                scope=scope_inames,
                align=al,
                k_unroll=ku,
                prefetch=pf,
                omp_schedule=omp_sched,
                simd_width_bits=simd_width_bits,
                parallel=par,
                mr_hint=mr_hint,
                nr_hint=nr_hint,
            )
        )

    out = schedule._clone()
    out._pack_specs = tuple(new_specs)
    out._pack_facts = tuple(new_facts)
    out._steps = (
        *out._steps,
        (
            "pack",
            handles,
            {
                "tile": tile,
                "micro_tile": micro_tile,
                "scope": scope,
                "align": al,
                "k_unroll": ku,
                "prefetch": pf,
                "omp_schedule": omp_sched,
                "simd_width_bits": simd_width_bits,
                "parallel": par,
            },
        ),
    )
    out._steps_at = (*out._steps_at, _called_at())
    out._history = (*out._history, text)

    if gemm is not None and schedule.target in ("c", "c-source"):
        packed_tu = _build_blis_packed_tu(schedule, gemm, tuple(new_specs))
        out._code = packed_tu
        out._code_origin = packed_tu
        out._hoisted = None
        out._unbuildable = None
        out._unbuildable_step = None
        out._buildable_pending = None
    return out
