"""Warp and warpgroup MMA/DMMA/WGMMA fragment layouts and partition proofs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lanky.ledger import Fact

from .common import (
    _make_fact,
    _validate_pos_int,
)


@dataclass(frozen=True)
class FragmentLayout:
    """Exact warp or warpgroup MMA register-fragment coordinate partition."""

    name: str
    instruction: str
    m: int
    n: int
    k: int
    n_lanes: int
    n_warps: int
    regs_per_lane: int
    d_coords: tuple[tuple[tuple[int, int], ...], ...]
    a_coords: tuple[tuple[tuple[int, int], ...], ...] | None = None
    b_coords: tuple[tuple[tuple[int, int], ...], ...] | None = None
    dtype_in: str = "f16"
    dtype_acc: str = "f32"
    reg_bits: int = 32

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("FragmentLayout.name must be non-empty")
        for nm in ("m", "n", "k", "n_lanes", "n_warps", "regs_per_lane", "reg_bits"):
            _validate_pos_int(getattr(self, nm), name=nm)


def _quad_a_coords(
    row_base: int, group_id: int, tid: int
) -> tuple[tuple[int, int], ...]:
    r0, r1, c0 = row_base + group_id, row_base + group_id + 8, 2 * tid
    return (
        (r0, c0),
        (r0, c0 + 1),
        (r1, c0),
        (r1, c0 + 1),
        (r0, c0 + 8),
        (r0, c0 + 9),
        (r1, c0 + 8),
        (r1, c0 + 9),
    )


def _build_mma_m16n8k16_f16() -> FragmentLayout:
    d_coords, a_coords, b_coords = [], [], []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        d_coords.append(
            ((g, 2 * t), (g, 2 * t + 1), (g + 8, 2 * t), (g + 8, 2 * t + 1))
        )
        a_coords.append(_quad_a_coords(0, g, t))
        b_coords.append(((2 * t, g), (2 * t + 1, g), (2 * t + 8, g), (2 * t + 9, g)))
    return FragmentLayout(
        name="mma_m16n8k16_f16",
        instruction="mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        m=16,
        n=8,
        k=16,
        n_lanes=32,
        n_warps=1,
        regs_per_lane=4,
        d_coords=tuple(d_coords),
        a_coords=tuple(a_coords),
        b_coords=tuple(b_coords),
    )


def _build_dmma_m8n8k4_f64() -> FragmentLayout:
    d_coords, a_coords, b_coords = [], [], []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        d_coords.append(((g, 2 * t), (g, 2 * t + 1)))
        a_coords.append(((g, t),))
        b_coords.append(((t, g),))
    return FragmentLayout(
        name="dmma_m8n8k4_f64",
        instruction="mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64",
        m=8,
        n=8,
        k=4,
        n_lanes=32,
        n_warps=1,
        regs_per_lane=2,
        d_coords=tuple(d_coords),
        a_coords=tuple(a_coords),
        b_coords=tuple(b_coords),
        dtype_in="f64",
        dtype_acc="f64",
        reg_bits=64,
    )


def _build_wgmma_m64nNk16_f16(n: int) -> FragmentLayout:
    if n <= 0 or n % 8 != 0:
        raise ValueError(f"WGMMA N must be a positive multiple of 8, got {n}")
    n_groups = n // 8
    d_coords, a_coords = [], []
    for lane in range(128):
        row_base = (lane >> 5) * 16
        g, t = (lane & 31) >> 2, lane & 3
        d_coords.append(
            tuple(
                coord
                for grp in range(n_groups)
                for coord in (
                    (row_base + g, grp * 8 + 2 * t),
                    (row_base + g, grp * 8 + 2 * t + 1),
                    (row_base + g + 8, grp * 8 + 2 * t),
                    (row_base + g + 8, grp * 8 + 2 * t + 1),
                )
            )
        )
        a_coords.append(_quad_a_coords(row_base, g, t))
    return FragmentLayout(
        name=f"wgmma_m64n{n}k16_f16",
        instruction=f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16",
        m=64,
        n=n,
        k=16,
        n_lanes=128,
        n_warps=4,
        regs_per_lane=4 * n_groups,
        d_coords=tuple(d_coords),
        a_coords=tuple(a_coords),
        b_coords=None,
    )


mma_m16n8k16_f16: FragmentLayout = _build_mma_m16n8k16_f16()
MMA_M16N8K16_F16: FragmentLayout = mma_m16n8k16_f16
dmma_m8n8k4_f64: FragmentLayout = _build_dmma_m8n8k4_f64()
DMMA_M8N8K4_F64: FragmentLayout = dmma_m8n8k4_f64
wgmma_m64n64k16_f16: FragmentLayout = _build_wgmma_m64nNk16_f16(64)
WGMMA_M64N64K16_F16: FragmentLayout = wgmma_m64n64k16_f16
wgmma_m64n128k16_f16: FragmentLayout = _build_wgmma_m64nNk16_f16(128)
WGMMA_M64N128K16_F16: FragmentLayout = wgmma_m64n128k16_f16

MMA_LAYOUTS: dict[str, FragmentLayout] = {
    layout.name: layout
    for layout in (
        mma_m16n8k16_f16,
        dmma_m8n8k4_f64,
        wgmma_m64n64k16_f16,
        wgmma_m64n128k16_f16,
    )
}


def _operand_table(
    layout: FragmentLayout, operand: str
) -> tuple[tuple[tuple[int, int], ...], int, int]:
    key = operand.upper()
    if key == "D":
        return layout.d_coords, layout.m, layout.n
    if key == "A":
        if layout.a_coords is None:
            raise ValueError(
                f"{layout.name} has no register-resident operand A fragment"
            )
        return layout.a_coords, layout.m, layout.k
    if key == "B":
        if layout.b_coords is None:
            raise ValueError(
                f"{layout.name} has no register-resident operand B fragment"
            )
        return layout.b_coords, layout.k, layout.n
    raise ValueError(f"operand must be 'D', 'A', or 'B', got {operand!r}")


def lane_coords(
    layout: FragmentLayout, lane_id: int, *, operand: str = "D"
) -> tuple[tuple[int, int], ...]:
    """Return the exact tuple of ``(row, col)`` coordinates owned by ``lane_id``."""
    if isinstance(lane_id, bool) or not isinstance(lane_id, int):
        raise TypeError(f"lane_id must be an int, got {type(lane_id).__name__}")
    table, _, _ = _operand_table(layout, operand)
    if not (0 <= lane_id < len(table)):
        raise IndexError(
            f"lane_id {lane_id} out of range [0, {len(table)}) for {layout.name}"
        )
    return table[lane_id]


def owner_of(
    layout: FragmentLayout, row: int, col: int, *, operand: str = "D"
) -> tuple[int, int]:
    """Return the unique ``(lane_id, reg_idx)`` owning ``(row, col)`` in ``layout``."""
    table, dim0, dim1 = _operand_table(layout, operand)
    op = operand.upper()
    if not (0 <= row < dim0 and 0 <= col < dim1):
        raise IndexError(
            f"coordinate ({row}, {col}) out of bounds for {layout.name}.{op} "
            f"of shape ({dim0}, {dim1})"
        )
    matches = [
        (lane_id, reg_idx)
        for lane_id, regs in enumerate(table)
        for reg_idx, coord in enumerate(regs)
        if coord == (row, col)
    ]
    if not matches:
        raise ValueError(
            f"coordinate ({row}, {col}) is not owned by any lane in {layout.name}.{op}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"coordinate ({row}, {col}) has duplicate owners {matches} "
            f"in {layout.name}.{op}"
        )
    return matches[0]


@dataclass(frozen=True)
class FragmentPartitionProof:
    """Result of :func:`verify_mma_fragment_partition`."""

    layout: FragmentLayout
    is_bijection: bool
    duplicates: tuple[dict[str, Any], ...]
    missing_cells: tuple[tuple[int, int], ...]
    out_of_bounds: tuple[dict[str, Any], ...]
    operand_errors: dict[str, dict[str, Any]]
    cta_tiling_valid: bool | None
    acc_elems_per_thread: int
    acc_regs_32b_per_thread: int
    fact: Fact


def _verify_grid_bijection(
    table: tuple[tuple[tuple[int, int], ...], ...],
    *,
    expected_lanes: int,
    dim0: int,
    dim1: int,
    expected_regs: int | None = None,
) -> tuple[
    list[dict[str, Any]], list[tuple[int, int]], list[dict[str, Any]], list[str]
]:
    duplicates: list[dict[str, Any]] = []
    out_of_bounds: list[dict[str, Any]] = []
    shape_errors: list[str] = []
    if len(table) != expected_lanes:
        shape_errors.append(f"expected {expected_lanes} lanes, found {len(table)}")

    owners: dict[tuple[int, int], tuple[int, int]] = {}
    for lane_id, regs in enumerate(table):
        if expected_regs is not None and len(regs) != expected_regs:
            shape_errors.append(
                f"lane {lane_id} has {len(regs)} entries, expected {expected_regs}"
            )
        for reg_idx, (r, c) in enumerate(regs):
            if not (0 <= r < dim0 and 0 <= c < dim1):
                out_of_bounds.append(
                    {
                        "lane": lane_id,
                        "reg": reg_idx,
                        "coord": (r, c),
                        "shape": (dim0, dim1),
                    }
                )
            elif (r, c) in owners:
                prev = owners[(r, c)]
                duplicates.append(
                    {
                        "coord": (r, c),
                        "first_owner": {"lane": prev[0], "reg": prev[1]},
                        "duplicate_owner": {"lane": lane_id, "reg": reg_idx},
                    }
                )
            else:
                owners[(r, c)] = (lane_id, reg_idx)

    missing = [(r, c) for r in range(dim0) for c in range(dim1) if (r, c) not in owners]
    return duplicates, missing, out_of_bounds, shape_errors


def verify_mma_fragment_partition(
    layout: FragmentLayout,
    *,
    cta_m: int | None = None,
    cta_n: int | None = None,
    cta_k: int | None = None,
    n_warps: int | None = None,
    check_operands: bool = True,
    name: str = "",
) -> FragmentPartitionProof:
    """Exhaustively prove or refute MMA/WGMMA fragment partition bijectivity."""
    if not isinstance(layout, FragmentLayout):
        raise TypeError(f"layout must be a FragmentLayout, got {type(layout).__name__}")

    d_dups, d_missing, d_oob, d_shape_errs = _verify_grid_bijection(
        layout.d_coords,
        expected_lanes=layout.n_lanes,
        dim0=layout.m,
        dim1=layout.n,
        expected_regs=layout.regs_per_lane,
    )
    operand_errors: dict[str, dict[str, Any]] = {}
    if d_shape_errs:
        operand_errors["D"] = {"shape_errors": d_shape_errs}

    if check_operands:
        for op_name, tbl, d0, d1 in (
            ("A", layout.a_coords, layout.m, layout.k),
            ("B", layout.b_coords, layout.k, layout.n),
        ):
            if tbl is not None:
                dups, miss, oob, errs = _verify_grid_bijection(
                    tbl, expected_lanes=layout.n_lanes, dim0=d0, dim1=d1
                )
                if dups or miss or oob or errs:
                    operand_errors[op_name] = {
                        "duplicates": dups,
                        "missing_cells": miss,
                        "out_of_bounds": oob,
                        "shape_errors": errs,
                    }

    cta_errors: list[str] = []
    cta_tiling_valid: bool | None = None
    tiles_per_group = 1
    if any(p is not None for p in (cta_m, cta_n, cta_k, n_warps)):
        eff_m = layout.m if cta_m is None else _validate_pos_int(cta_m, name="cta_m")
        eff_n = layout.n if cta_n is None else _validate_pos_int(cta_n, name="cta_n")
        eff_k = layout.k if cta_k is None else _validate_pos_int(cta_k, name="cta_k")
        eff_w = (
            layout.n_warps
            if n_warps is None
            else _validate_pos_int(n_warps, name="n_warps")
        )
        for nm, val, div_nm, div in (
            ("cta_m", eff_m, "layout.m", layout.m),
            ("cta_n", eff_n, "layout.n", layout.n),
            ("cta_k", eff_k, "layout.k", layout.k),
            ("n_warps", eff_w, "layout.n_warps", layout.n_warps),
        ):
            if val % div != 0:
                cta_errors.append(f"{nm}={val} is not divisible by {div_nm}={div}")
        if not cta_errors:
            m_tiles, n_tiles_mn = eff_m // layout.m, eff_n // layout.n
            total_mn_tiles = m_tiles * n_tiles_mn
            n_groups = eff_w // layout.n_warps
            if total_mn_tiles < n_groups or total_mn_tiles % n_groups != 0:
                cta_errors.append(
                    f"CTA has {total_mn_tiles} MMA tiles ({m_tiles}x{n_tiles_mn}) "
                    f"which cannot be evenly partitioned across {n_groups} "
                    f"warp/warpgroup unit(s) ({eff_w} warps)"
                )
            else:
                tiles_per_group = total_mn_tiles // n_groups
        cta_tiling_valid = not cta_errors

    acc_elems_per_thread = tiles_per_group * layout.regs_per_lane
    acc_regs_32b_per_thread = acc_elems_per_thread * ((layout.reg_bits + 31) // 32)
    d_bijection = not (d_dups or d_missing or d_oob or d_shape_errs)
    is_bijection = d_bijection and not operand_errors
    overall_ok = is_bijection and (cta_tiling_valid is not False)

    refuted_extra = None
    if not overall_ok:
        reasons: list[str] = []
        if d_dups:
            reasons.append(
                f"{len(d_dups)} duplicate cell(s) in D (first: {d_dups[0]['coord']})"
            )
        if d_missing:
            reasons.append(
                f"{len(d_missing)} uncovered cell(s) in D (first: {d_missing[0]})"
            )
        if d_oob:
            reasons.append(
                f"{len(d_oob)} out-of-bounds cell(s) in D (first: {d_oob[0]['coord']})"
            )
        if operand_errors:
            reasons.append(f"operand fragment error(s) in {sorted(operand_errors)}")
        reasons.extend(cta_errors)
        witness = {
            "duplicates": d_dups,
            "missing_cells": d_missing,
            "out_of_bounds": d_oob,
            "operand_errors": operand_errors,
            "cta_errors": cta_errors,
        }
        refuted_extra = {
            "witness": witness,
            "counterexample": witness,
            "reason": "; ".join(reasons),
        }

    detail = f"{layout.name}:{layout.m}x{layout.n}x{layout.k}"
    if cta_tiling_valid is not None:
        detail += f":cta={cta_m}x{cta_n}x{cta_k}:w={n_warps}"
    fact = _make_fact(
        "mma-fragment-partition",
        name or layout.name,
        detail,
        (
            f"{layout.name} ({layout.instruction}) bijectively partitions "
            f"[0, {layout.m}) x [0, {layout.n}) across {layout.n_lanes} lanes "
            f"({acc_elems_per_thread} acc elems / "
            f"{acc_regs_32b_per_thread} 32b regs per thread)"
        ),
        overall_ok,
        {
            "layout": layout.name,
            "instruction": layout.instruction,
            "m": layout.m,
            "n": layout.n,
            "k": layout.k,
            "n_lanes": layout.n_lanes,
            "n_warps": layout.n_warps,
            "regs_per_lane": layout.regs_per_lane,
            "acc_elems_per_thread": acc_elems_per_thread,
            "acc_regs_32b_per_thread": acc_regs_32b_per_thread,
            "d_bijection": d_bijection,
            "cta_tiling_valid": cta_tiling_valid,
        },
        label=name,
        refuted_extra=refuted_extra,
    )
    return FragmentPartitionProof(
        layout=layout,
        is_bijection=is_bijection,
        duplicates=tuple(d_dups),
        missing_cells=tuple(d_missing),
        out_of_bounds=tuple(d_oob),
        operand_errors=operand_errors,
        cta_tiling_valid=cta_tiling_valid,
        acc_elems_per_thread=acc_elems_per_thread,
        acc_regs_32b_per_thread=acc_regs_32b_per_thread,
        fact=fact,
    )


