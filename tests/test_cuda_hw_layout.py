"""Unit and formal-verification tests for ``loopty.backends.cuda.hw_layout``."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from lanky.ledger import Ledger, Status

from loopty.backends.cuda.hw_layout import (
    DECIDED_BY,
    DMMA_M8N8K4_F64,
    MMA_LAYOUTS,
    MMA_M16N8K16_F16,
    WGMMA_M64N64K16_F16,
    WGMMA_M64N128K16_F16,
    FragmentLayout,
    SwizzleSpec,
    WarpGroupRingSpec,
    analyze_bank_conflicts,
    check_swizzle_bijection,
    dmma_m8n8k4_f64,
    lane_coords,
    mma_m16n8k16_f16,
    owner_of,
    recommend_swizzle,
    verify_mma_fragment_partition,
    verify_tma_ring_protocol,
    wgmma_m64n64k16_f16,
    wgmma_m64n128k16_f16,
)

# {{{ 0. Layering & dependency hygiene


def test_hw_layout_pure_stdlib_and_ledger_only() -> None:
    """``src/loopty/backends/cuda/hw_layout/`` has zero forbidden heavy imports."""
    hw_dir = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "loopty"
        / "backends"
        / "cuda"
        / "hw_layout"
    )
    py_files = sorted(hw_dir.rglob("*.py"))
    assert len(py_files) >= 2
    forbidden_roots = {"numpy", "islpy", "loopy", "pyopencl", "sympy", "pymbolic"}
    imported: set[str] = set()
    for hw_path in py_files:
        tree = ast.parse(hw_path.read_text(encoding="utf-8"), filename=str(hw_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module)
    for mod in imported:
        root = mod.split(".")[0]
        assert root not in forbidden_roots, f"forbidden import {mod!r}"
        assert not mod.startswith("lanky.oracles"), f"forbidden oracle import {mod!r}"
    assert "lanky.ledger" in imported


# }}}


# {{{ 1. CuTe-style XOR shared-memory swizzle verification


class TestSwizzleBijection:
    @pytest.mark.parametrize(
        "spec,domain",
        [
            (SwizzleSpec(0, 0, 0), 1024),
            (SwizzleSpec(1, 4, 7), 1024),  # 32B WGMMA/ldmatrix swizzle
            (SwizzleSpec(2, 4, 7), 2048),  # 64B WGMMA/ldmatrix swizzle
            (SwizzleSpec(3, 4, 7), 8192),  # 128B WGMMA/ldmatrix swizzle
            (SwizzleSpec(3, 4, 8), 16384),  # 128B swizzle on 256B row (FP16 D=128)
            (SwizzleSpec(4, 3, 7), 8192),  # FP64 tile=16 swizzle
            (SwizzleSpec(4, 3, 8), 16384),  # FP64 tile=32 swizzle
            (SwizzleSpec(4, 3, 9), 32768),  # FP64 tile=64 swizzle
        ],
    )
    def test_canonical_swizzles_are_bijective_involutions(
        self, spec: SwizzleSpec, domain: int
    ) -> None:
        proof_inf = check_swizzle_bijection(spec)
        assert proof_inf.is_bijection is True
        assert proof_inf.is_involution is True
        assert proof_inf.witness is None
        assert proof_inf.fact.kind == "swizzle-bijection"
        assert proof_inf.fact.status is Status.DECIDED
        assert proof_inf.fact.decided_by == DECIDED_BY

        proof_fin = check_swizzle_bijection(spec, domain_size=domain)
        assert proof_fin.is_bijection is True
        assert proof_fin.is_involution is True
        assert proof_fin.fact.status is Status.DECIDED

        # Exhaustive spot check on [0, min(domain, 512)): bijective and self-inverse.
        sample = min(domain, 512)
        mapped = [spec(x) for x in range(sample)]
        assert len(set(mapped)) == sample
        assert all(spec(y) == x for x, y in enumerate(mapped))

    def test_overlapping_triangular_swizzle_is_bijective_not_involution(self) -> None:
        spec = SwizzleSpec(bits=2, base=0, shift=1)
        proof = check_swizzle_bijection(spec, domain_size=8)
        assert proof.is_bijection is True
        assert proof.is_involution is False
        assert proof.fact.status is Status.DECIDED
        # Concrete 4-cycle: 4 -> 6 -> 5 -> 7 -> 4
        assert [spec(x) for x in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]
        assert spec(spec(4)) == 5 != 4

    def test_shift_equals_base_refuted_with_collision_witness(self) -> None:
        spec = SwizzleSpec(bits=3, base=4, shift=4)
        proof = check_swizzle_bijection(spec)
        assert proof.is_bijection is False
        assert proof.is_involution is False
        assert proof.fact.status is Status.REFUTED
        assert proof.witness is not None
        x0, x1 = proof.witness["x0"], proof.witness["x1"]
        assert x0 != x1
        assert spec(x0) == spec(x1)

    def test_finite_domain_escape_refuted_with_witness(self) -> None:
        # 128B swizzle on unaligned domain_size=144: x=128 -> 128^16=144 >= 144.
        spec = SwizzleSpec(bits=3, base=4, shift=7)
        proof = check_swizzle_bijection(spec, domain_size=144)
        assert proof.is_bijection is False
        assert proof.fact.status is Status.REFUTED
        assert proof.witness is not None
        x = proof.witness["x"]
        assert 0 <= x < 144
        assert spec(x) >= 144

    def test_lower_triangular_swizzle_disjoint_and_overlapping(self) -> None:
        disjoint = SwizzleSpec(bits=2, base=3, shift=0)
        p_disjoint = check_swizzle_bijection(disjoint, domain_size=64)
        assert p_disjoint.is_bijection is True
        assert p_disjoint.is_involution is True
        assert p_disjoint.fact.status is Status.DECIDED

        overlapping = SwizzleSpec(bits=3, base=2, shift=0)
        p_overlap = check_swizzle_bijection(overlapping)
        assert p_overlap.is_bijection is True
        assert p_overlap.is_involution is False
        assert p_overlap.fact.status is Status.DECIDED
        assert overlapping(overlapping(1)) != 1


class TestBankConflicts:
    @pytest.mark.parametrize(
        "rows,cols,elem_bytes,expected_spec",
        [
            (16, 16, 2, SwizzleSpec(1, 4, 7)),  # 32B FP16/BF16
            (16, 32, 2, SwizzleSpec(2, 4, 7)),  # 64B FP16/BF16
            (64, 64, 2, SwizzleSpec(3, 4, 7)),  # 128B FP16/BF16 (D=64)
            (64, 128, 2, SwizzleSpec(3, 4, 8)),  # 256B FP16/BF16 (D=128)
            (32, 128, 1, SwizzleSpec(3, 4, 7)),  # 128B FP8 (D=128)
        ],
    )
    def test_fp16_fp8_ldmatrix_and_row_conflict_free(
        self, rows: int, cols: int, elem_bytes: int, expected_spec: SwizzleSpec
    ) -> None:
        spec = recommend_swizzle(cols, elem_bytes)
        assert spec == expected_spec
        assert check_swizzle_bijection(
            spec, domain_size=rows * cols * elem_bytes
        ).is_bijection

        row_rep = analyze_bank_conflicts(
            spec, rows=rows, cols=cols, elem_bytes=elem_bytes, access_pattern="row"
        )
        assert row_rep.max_ways == 1
        assert row_rep.conflict_free is True
        assert row_rep.witness is None
        assert row_rep.fact.kind == "bank-conflict-free"
        assert row_rep.fact.status is Status.DECIDED

        ldm_rep = analyze_bank_conflicts(
            spec,
            rows=rows,
            cols=cols,
            elem_bytes=elem_bytes,
            access_pattern="ldmatrix_x4",
        )
        assert ldm_rep.max_ways == 1
        assert ldm_rep.conflict_free is True
        assert ldm_rep.witness is None
        assert ldm_rep.fact.kind == "bank-conflict-free"
        assert ldm_rep.fact.status is Status.DECIDED

    @pytest.mark.parametrize(
        "rows,cols,expected_spec",
        [
            (32, 16, SwizzleSpec(4, 3, 7)),  # FP64 tile=16 (128B/row)
            (32, 32, SwizzleSpec(4, 3, 8)),  # FP64 tile=32 (256B/row)
            (32, 64, SwizzleSpec(4, 3, 9)),  # FP64 tile=64 (512B/row)
        ],
    )
    def test_fp64_tiles_row_and_col_conflict_free(
        self, rows: int, cols: int, expected_spec: SwizzleSpec
    ) -> None:
        spec = recommend_swizzle(cols, elem_bytes=8)
        assert spec == expected_spec
        assert check_swizzle_bijection(spec, domain_size=rows * cols * 8).is_bijection

        for pattern in ("row", "col"):
            rep = analyze_bank_conflicts(
                spec, rows=rows, cols=cols, elem_bytes=8, access_pattern=pattern
            )
            assert rep.max_ways == 1, f"{pattern} on FP64 {rows}x{cols} had conflicts"
            assert rep.conflict_free is True
            assert rep.witness is None
            assert rep.fact.status is Status.DECIDED

    def test_fp32_tile_row_and_col_conflict_free(self) -> None:
        spec = recommend_swizzle(cols=32, elem_bytes=4)
        assert spec == SwizzleSpec(5, 2, 7)
        for pattern in ("row", "col"):
            rep = analyze_bank_conflicts(
                spec, rows=32, cols=32, elem_bytes=4, access_pattern=pattern
            )
            assert rep.max_ways == 1
            assert rep.fact.status is Status.DECIDED

    def test_unswizzled_ldmatrix_x4_reports_8_way_conflict_witness(self) -> None:
        unswizzled = SwizzleSpec(0, 0, 0)
        rep = analyze_bank_conflicts(
            unswizzled, rows=16, cols=64, elem_bytes=2, access_pattern="ldmatrix_x4"
        )
        assert rep.max_ways == 8
        assert rep.conflict_free is False
        assert rep.witness == (0, 1, 0)
        assert rep.witness_detail is not None
        assert rep.witness_detail["ways"] == 8
        assert rep.fact.kind == "bank-conflict-free"
        assert rep.fact.status is Status.REFUTED
        assert rep.fact.provenance["witness"] == (0, 1, 0)

    def test_unswizzled_fp64_col_reports_16_way_conflict_witness(self) -> None:
        unswizzled = SwizzleSpec(0, 0, 0)
        rep = analyze_bank_conflicts(
            unswizzled, rows=16, cols=16, elem_bytes=8, access_pattern="col"
        )
        assert rep.max_ways == 16
        assert rep.conflict_free is False
        assert rep.witness == (0, 1, 0)
        assert rep.fact.status is Status.REFUTED

    def test_unswizzled_fp32_col_reports_32_way_conflict_witness(self) -> None:
        unswizzled = SwizzleSpec(0, 0, 0)
        rep = analyze_bank_conflicts(
            unswizzled, rows=32, cols=32, elem_bytes=4, access_pattern="col"
        )
        assert rep.max_ways == 32
        assert rep.conflict_free is False
        assert rep.witness == (0, 1, 0)
        assert rep.fact.status is Status.REFUTED

    def test_undersized_64b_swizzle_on_128b_row_reports_2_way_conflict(self) -> None:
        sw64 = SwizzleSpec(bits=2, base=4, shift=7)
        rep = analyze_bank_conflicts(
            sw64, rows=16, cols=64, elem_bytes=2, access_pattern="ldmatrix_x4"
        )
        assert rep.max_ways == 2
        assert rep.conflict_free is False
        assert rep.witness == (0, 4, 0)
        assert rep.fact.status is Status.REFUTED


# }}}


# {{{ 2. Warp & warpgroup MMA fragment-layout partition verification


class TestMMAFragmentLayouts:
    @pytest.mark.parametrize(
        "layout,expected_shape,expected_lanes,expected_regs",
        [
            (mma_m16n8k16_f16, (16, 8, 16), 32, 4),
            (dmma_m8n8k4_f64, (8, 8, 4), 32, 2),
            (wgmma_m64n64k16_f16, (64, 64, 16), 128, 32),
            (wgmma_m64n128k16_f16, (64, 128, 16), 128, 64),
        ],
    )
    def test_canonical_layouts_verify_exact_bijection(
        self,
        layout: FragmentLayout,
        expected_shape: tuple[int, int, int],
        expected_lanes: int,
        expected_regs: int,
    ) -> None:
        assert (layout.m, layout.n, layout.k) == expected_shape
        assert layout.n_lanes == expected_lanes
        assert layout.regs_per_lane == expected_regs
        assert MMA_LAYOUTS[layout.name] is layout

        proof = verify_mma_fragment_partition(layout)
        assert proof.is_bijection is True
        assert proof.duplicates == ()
        assert proof.missing_cells == ()
        assert proof.out_of_bounds == ()
        assert proof.operand_errors == {}
        assert proof.fact.kind == "mma-fragment-partition"
        assert proof.fact.status is Status.DECIDED
        assert proof.fact.decided_by == DECIDED_BY

    def test_aliases_match_canonical_instances(self) -> None:
        assert MMA_M16N8K16_F16 is mma_m16n8k16_f16
        assert DMMA_M8N8K4_F64 is dmma_m8n8k4_f64
        assert WGMMA_M64N64K16_F16 is wgmma_m64n64k16_f16
        assert WGMMA_M64N128K16_F16 is wgmma_m64n128k16_f16

    def test_exact_ptx_lane_coords_and_owner_roundtrip(self) -> None:
        # mma.m16n8k16.f32.f16.f16.f32 PTX ISA coordinates
        assert lane_coords(mma_m16n8k16_f16, 0) == ((0, 0), (0, 1), (8, 0), (8, 1))
        assert lane_coords(mma_m16n8k16_f16, 5) == ((1, 2), (1, 3), (9, 2), (9, 3))
        assert owner_of(mma_m16n8k16_f16, 9, 3) == (5, 3)
        assert owner_of(mma_m16n8k16_f16, 15, 7) == (31, 3)

        # dmma.m8n8k4.f64 PTX ISA coordinates (D, A, B)
        assert lane_coords(dmma_m8n8k4_f64, 0, operand="D") == ((0, 0), (0, 1))
        assert lane_coords(dmma_m8n8k4_f64, 0, operand="A") == ((0, 0),)
        assert lane_coords(dmma_m8n8k4_f64, 0, operand="B") == ((0, 0),)
        assert lane_coords(dmma_m8n8k4_f64, 31, operand="D") == ((7, 6), (7, 7))
        assert owner_of(dmma_m8n8k4_f64, 7, 3, operand="A") == (31, 0)
        assert owner_of(dmma_m8n8k4_f64, 3, 7, operand="B") == (31, 0)

        # Hopper WGMMA 4-warp horizontal bands (warp w owns rows [16*w, 16*w + 16))
        for warp in range(4):
            coords = lane_coords(wgmma_m64n64k16_f16, warp * 32)
            rows = {r for r, _ in coords}
            assert rows == {warp * 16, warp * 16 + 8}
        assert owner_of(wgmma_m64n128k16_f16, 63, 127) == (127, 63)

        # Exhaustive owner_of <-> lane_coords inverse check on m16n8k16 & m8n8k4
        for layout in (mma_m16n8k16_f16, dmma_m8n8k4_f64):
            for r in range(layout.m):
                for c in range(layout.n):
                    lane, reg = owner_of(layout, r, c)
                    assert lane_coords(layout, lane)[reg] == (r, c)

    def test_cta_tiling_valid_and_register_counts(self) -> None:
        # FlashAttention-2 warp MMA: 64x64x16 CTA with 4 warps -> 32 FP32 regs/thread
        p_fa2 = verify_mma_fragment_partition(
            mma_m16n8k16_f16, cta_m=64, cta_n=64, cta_k=16, n_warps=4
        )
        assert p_fa2.fact.status is Status.DECIDED
        assert p_fa2.cta_tiling_valid is True
        assert p_fa2.acc_elems_per_thread == 32
        assert p_fa2.acc_regs_32b_per_thread == 32

        # FA3 WGMMA: 128x128x16 CTA with 8 warps (2 WGs) -> 64 FP32 regs/thread
        p_fa3 = verify_mma_fragment_partition(
            wgmma_m64n128k16_f16, cta_m=128, cta_n=128, cta_k=16, n_warps=8
        )
        assert p_fa3.fact.status is Status.DECIDED
        assert p_fa3.cta_tiling_valid is True
        assert p_fa3.acc_elems_per_thread == 64
        assert p_fa3.acc_regs_32b_per_thread == 64

        # Multi-warp FP64 DMMA: 32x32x16 CTA, 4 warps -> 8 FP64 = 16 32b regs/lane
        p_fp64 = verify_mma_fragment_partition(
            dmma_m8n8k4_f64, cta_m=32, cta_n=32, cta_k=16, n_warps=4
        )
        assert p_fp64.fact.status is Status.DECIDED
        assert p_fp64.cta_tiling_valid is True
        assert p_fp64.acc_elems_per_thread == 8
        assert p_fp64.acc_regs_32b_per_thread == 16

    def test_cta_tiling_invalid_refuted(self) -> None:
        # WGMMA requires a multiple of 4 warps; 2 warps must be refuted.
        p_bad_warps = verify_mma_fragment_partition(
            wgmma_m64n64k16_f16, cta_m=64, cta_n=64, cta_k=16, n_warps=2
        )
        assert p_bad_warps.cta_tiling_valid is False
        assert p_bad_warps.fact.status is Status.REFUTED

        # Non-divisible cta_m must be refuted.
        p_bad_m = verify_mma_fragment_partition(
            mma_m16n8k16_f16, cta_m=24, cta_n=16, cta_k=16, n_warps=1
        )
        assert p_bad_m.cta_tiling_valid is False
        assert p_bad_m.fact.status is Status.REFUTED

    def test_corrupted_layout_duplicate_and_missing_cell_refuted(self) -> None:
        # Corrupt lane 1 reg 0 to dup lane 0 reg 0: (0,0) duped, (0,2) missing.
        bad_d = list(mma_m16n8k16_f16.d_coords)
        lane1 = list(bad_d[1])
        missing_expected = lane1[0]
        lane1[0] = bad_d[0][0]
        bad_d[1] = tuple(lane1)
        corrupted = replace(
            mma_m16n8k16_f16, name="corrupted_mma", d_coords=tuple(bad_d)
        )

        proof = verify_mma_fragment_partition(corrupted)
        assert proof.is_bijection is False
        assert proof.fact.status is Status.REFUTED
        assert len(proof.duplicates) == 1
        assert proof.duplicates[0]["coord"] == (0, 0)
        assert proof.missing_cells == (missing_expected,)

    def test_corrupted_layout_out_of_bounds_refuted(self) -> None:
        bad_d = list(dmma_m8n8k4_f64.d_coords)
        bad_d[0] = ((99, 0), (0, 1))
        corrupted = replace(dmma_m8n8k4_f64, name="oob_dmma", d_coords=tuple(bad_d))

        proof = verify_mma_fragment_partition(corrupted)
        assert proof.is_bijection is False
        assert proof.fact.status is Status.REFUTED
        assert len(proof.out_of_bounds) == 1
        assert proof.out_of_bounds[0]["coord"] == (99, 0)
        assert (0, 0) in proof.missing_cells

    def test_corrupted_operand_a_refuted_and_smem_b_error(self) -> None:
        assert dmma_m8n8k4_f64.a_coords is not None
        bad_a = list(dmma_m8n8k4_f64.a_coords)
        bad_a[1] = bad_a[0]
        corrupted = replace(dmma_m8n8k4_f64, name="bad_a_dmma", a_coords=tuple(bad_a))

        proof = verify_mma_fragment_partition(corrupted)
        assert proof.is_bijection is False
        assert proof.fact.status is Status.REFUTED
        assert "A" in proof.operand_errors

        with pytest.raises(ValueError, match="no register-resident operand B"):
            lane_coords(wgmma_m64n64k16_f16, 0, operand="B")


# }}}


# {{{ 3. Warp-specialized async TMA / mbarrier circular ring protocol verifier


class TestTMARingProtocol:
    @pytest.mark.parametrize(
        "stages,pending,softmax_overlap",
        [
            (2, 0, False),
            (2, 1, True),
            (3, 0, False),
            (3, 0, True),
            (3, 1, True),
            (4, 1, True),
            (4, 2, True),
        ],
    )
    def test_valid_fa3_ring_pipelines_proved_safe(
        self, stages: int, pending: int, softmax_overlap: bool
    ) -> None:
        spec = WarpGroupRingSpec(
            stages=stages,
            producer_warps=4,
            consumer_warps=8,
            pending=pending,
            softmax_overlap=softmax_overlap,
        )
        proof = verify_tma_ring_protocol(spec)
        assert proof.safe is True
        assert proof.race_free is True
        assert proof.deadlock_free is True
        assert proof.phase_parity_valid is True
        assert proof.violation_kind is None
        assert proof.counterexample is None
        assert proof.states_explored > 0
        assert proof.transitions_explored > 0
        assert proof.fact.kind == "tma-ring-safety"
        assert proof.fact.status is Status.DECIDED
        assert proof.fact.decided_by == DECIDED_BY

    def test_bug_missing_empty_phase_init_deadlocks(self) -> None:
        """FA3 bug 1: forgetting ``empty`` initial phase=1 causes deadlock."""
        buggy = WarpGroupRingSpec(
            stages=3, producer_init_phase=0, name="missing_empty_init"
        )
        proof = verify_tma_ring_protocol(buggy)
        assert proof.safe is False
        assert proof.deadlock_free is False
        assert proof.violation_kind == "DEADLOCK"
        assert proof.counterexample == ()
        assert proof.violation_detail is not None
        assert proof.violation_detail["prod_step"] == 0
        assert proof.violation_detail["cons_step"] == 0
        assert proof.fact.kind == "tma-ring-safety"
        assert proof.fact.status is Status.REFUTED

    def test_bug_wgmma_wait_group_1_early_release_war_race(self) -> None:
        """FA3 bug 2: ``wgmma_wait_group(1)`` + immediate stage release -> WAR."""
        buggy = WarpGroupRingSpec(
            stages=3,
            pending=1,
            release_policy="current",
            name="early_release_war",
        )
        proof = verify_tma_ring_protocol(buggy)
        assert proof.safe is False
        assert proof.race_free is False
        assert proof.violation_kind == "WAR"
        assert proof.counterexample is not None
        assert len(proof.counterexample) > 0
        assert "prod:tma_load" in proof.counterexample[-1]
        assert proof.fact.status is Status.REFUTED

    def test_bug_stages_1_with_pending_1_refuted(self) -> None:
        """FA3 bug 3: ``stages=1`` with ``pending=1`` cannot pipeline (deadlock)."""
        deadlock_spec = WarpGroupRingSpec(stages=1, pending=1, release_policy="retired")
        p_dead = verify_tma_ring_protocol(deadlock_spec)
        assert p_dead.safe is False
        assert p_dead.deadlock_free is False
        assert p_dead.violation_kind == "DEADLOCK"
        assert p_dead.counterexample is not None
        assert len(p_dead.counterexample) > 0
        assert p_dead.fact.status is Status.REFUTED

        war_spec = WarpGroupRingSpec(stages=1, pending=1, release_policy="current")
        p_war = verify_tma_ring_protocol(war_spec)
        assert p_war.safe is False
        assert p_war.race_free is False
        assert p_war.violation_kind == "WAR"
        assert p_war.counterexample is not None
        assert len(p_war.counterexample) > 0
        assert p_war.fact.status is Status.REFUTED

    def test_bug_wrong_consumer_init_phase_raw_race(self) -> None:
        """Consumer init phase=1 bypasses ``full[0]`` wait -> immediate RAW race."""
        buggy = WarpGroupRingSpec(
            stages=2, consumer_init_phase=1, name="bad_consumer_phase"
        )
        proof = verify_tma_ring_protocol(buggy)
        assert proof.safe is False
        assert proof.race_free is False
        assert proof.violation_kind == "RAW"
        assert proof.counterexample is not None
        assert len(proof.counterexample) > 0
        assert "cons:wgmma_async" in proof.counterexample[-1]
        assert proof.fact.status is Status.REFUTED

    def test_bug_missing_phase_flip_on_wrap_refuted(self) -> None:
        """Forgetting phase-parity toggle every ``S`` tiles fails on wrap-around."""
        buggy = WarpGroupRingSpec(
            stages=2, flip_phase_on_wrap=False, name="no_phase_flip"
        )
        proof = verify_tma_ring_protocol(buggy)
        assert proof.safe is False
        assert proof.violation_kind == "PHASE_PARITY"
        assert proof.phase_parity_valid is False
        assert proof.counterexample is not None
        assert len(proof.counterexample) > 0
        assert proof.fact.status is Status.REFUTED

    def test_exact_stage_depth_threshold_s_ge_pending_plus_1(self) -> None:
        """Ring requires ``stages >= pending + 1`` for deadlock-free pipelining."""
        # S=2, pending=2 deadlocks; S=3, pending=2 is proved safe.
        p_fail = verify_tma_ring_protocol(WarpGroupRingSpec(stages=2, pending=2))
        assert p_fail.safe is False
        assert p_fail.violation_kind == "DEADLOCK"
        assert p_fail.fact.status is Status.REFUTED

        p_ok = verify_tma_ring_protocol(WarpGroupRingSpec(stages=3, pending=2))
        assert p_ok.safe is True
        assert p_ok.fact.status is Status.DECIDED


# }}}


# {{{ 4. Ledger integration


def test_all_emitted_facts_integrate_with_lanky_ledger() -> None:
    """All four hw_layout fact kinds register and render in ``lanky.Ledger``."""
    ledger = Ledger()
    sw = recommend_swizzle(64, 2)
    ledger.add(check_swizzle_bijection(sw, domain_size=64 * 64 * 2).fact)
    ledger.add(
        analyze_bank_conflicts(
            sw, rows=64, cols=64, elem_bytes=2, access_pattern="ldmatrix_x4"
        ).fact
    )
    ledger.add(
        verify_mma_fragment_partition(
            wgmma_m64n128k16_f16, cta_m=128, cta_n=128, cta_k=16, n_warps=8
        ).fact
    )
    ledger.add(verify_tma_ring_protocol(WarpGroupRingSpec(stages=3, pending=1)).fact)

    assert len(ledger) == 4
    kinds = {f.kind for f in ledger}
    assert kinds == {
        "swizzle-bijection",
        "bank-conflict-free",
        "mma-fragment-partition",
        "tma-ring-safety",
    }
    assert all(f.status is Status.DECIDED for f in ledger)
    assert all(f.decided_by == DECIDED_BY for f in ledger)


# }}}
