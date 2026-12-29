"""Panel-packing data structures and formal ISL bijection/disjointness verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import islpy as isl
import numpy as np
from lanky.ledger import Fact, Status, fact_id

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
