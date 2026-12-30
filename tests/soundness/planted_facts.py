"""For each kind of fact, one false statement, which must not pass.

``PLANTED[kind]`` is called with ``wrong``. Without it, it returns facts of the
kind that hold; with it, the same with one thing changed, and it must return a
refuted fact of the kind or raise the refusal that takes its place. A kind whose
false case takes a page of set-up names the test that has it, in ``ELSEWHERE``;
``NOTHING_TO_REFUTE`` says of each of the rest why no input makes it false.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from fractions import Fraction
from typing import Any

from lanky.prelude import Fin

from loopty.verify.random_kernels.kernels import load
from soundness.check import names
from soundness.planted_steps import MATMUL
from soundness.planted_steps import PLANTED as STEPS

__all__ = ["ELSEWHERE", "NOTHING_TO_REFUTE", "ONLY_REFUTED", "PLANTED", "UNREAD"]

Case = Callable[[bool], Iterable[Any]]


# {{{ kernels and schedules


def _of_kernel(good: str, bad: str, *lines: str, head: str = "") -> Case:
    """What isl decides about a kernel, with ``@@`` where the versions differ."""
    head = head or "x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]"
    body = "".join(f"    {line}\n" for line in lines)

    def facts(wrong: bool) -> list:
        from loopty.verify.typing import decided_facts

        source = f"@kernel\ndef f({head}):\n{body}"
        return decided_facts(load(source.replace("@@", bad if wrong else good)).term)

    return facts


def _of_step(method: str, **changed: str) -> Case:
    """What a schedule says after the planted step of ``method``, or one like it."""

    def facts(wrong: bool) -> list:
        from loopty import Schedule

        pair = replace(STEPS[method], **changed)
        source, text = pair.version(not wrong)
        knl = load(source)
        schedule = Schedule(knl, target=pair.target)
        return eval(text, names(schedule, knl, None)).facts()  # noqa: S307

    return facts


def _called(good: str, bad: str, callee: str, head: str, *lines: str) -> Case:
    """The same for a kernel that calls ``callee``."""

    def facts(wrong: bool) -> list:
        from loopty.verify.typing import decided_facts

        body = "".join(f"    {line}\n" for line in lines)
        source = f"{callee}\n@kernel\ndef f({head}):\n{body}"
        return decided_facts(load(source.replace("@@", bad if wrong else good)).term)

    return facts


_ROW = """\
@kernel
def dot(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real]) -> Real:
    return reduce_sum(a[j] * b[j] for j in Fin[n])
"""
_PICK = """\
@kernel
def pick(a: Arr[Fin[3], Real], j: Fin[3]) -> Real:
    return a[j]
"""
_ADD = """\
@kernel
def add(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real]):
    for j in Fin[n]:
        a[j] += b[j]
"""


def _host(wrong: bool) -> list:
    from loopty import Schedule

    read = "y[0]" if wrong else "x[0]"
    knl = load(
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in Fin[n]:\n        if i == 0:\n            y[i] = x[i]\n"
        f"        if i > 0:\n            y[i] = {read}\n"
    )
    return Schedule(knl).parallel(knl.i).facts()


def _trace(wrong: bool) -> list:
    knl = load(
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        f"    for i in Fin[n]:\n        y[i] = {'x[z]' if wrong else 'x[i]'}\n"
    )
    return knl.facts()


# }}}


# {{{ layouts, packing and pipelines


def _layout(folded: str, kind: str = "") -> Case:
    """Four cells stored in order, or by ``folded``."""

    def facts(wrong: bool) -> list:
        from loopty import layout
        from loopty.verify.oracle import IslOracle

        def place(i: Fin[4]) -> Fin[4]:
            return eval(folded) if wrong else i  # noqa: S307 - our own text

        stored = layout(place)
        found = stored.same_as("N0") if kind else stored
        return [IslOracle().establish(fact) for fact in found.facts()]

    return facts


def _remapped(wrong: bool) -> Iterable[Any]:
    from loopty.ir.layout import LayoutTransform

    to = "i - 2 * floor(i / 2)" if wrong else "3 - i"
    return LayoutTransform(
        "f", f"{{ [i] -> [{to}] : 0 <= i < 4 }}",
        f"{{ [a] : 0 <= a < {2 if wrong else 4} }}",
    ).facts


def _packing(**changed: Any) -> Case:
    def facts(wrong: bool) -> Iterable[Any]:
        from loopty.schedule.pack import verify_panel_packing_isl

        given = {"macro_tile": (8, 8), "strip_axis": 1, "strip_width": 4,
                 "elem_bytes": 4, "align": 64}
        given |= changed if wrong else {}
        return verify_panel_packing_isl("f", "A", **given).facts

    return facts


def _chunks(wrong: bool) -> list:
    from loopty.pipeline.out_of_core import ChunkSpec, verify_partition

    middle = 35 if wrong else 40
    return [verify_partition([ChunkSpec(0, 0, 40), ChunkSpec(1, middle, 70)], 70)]


def _mpi_halo(wrong: bool) -> list:
    from loopty import Schedule
    from loopty.verify.mpi_halo import check_mpi_halo_soundness

    knl = load(
        "@kernel\n"
        "def stencil(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in y.dom:\n"
        "        if (i >= 2) & (i + 2 < n):\n"
        "            y[i] = x[i - 2] + x[i] + x[i + 2]\n"
        "        else:\n"
        "            y[i] = x[i]\n"
    )
    halo = (1, 1) if wrong else (2, 2)
    res = check_mpi_halo_soundness(
        Schedule(knl),
        axes=(0,),
        halos=(halo,),
        periodics=(False,),
        owner="mpi:stencil",
    )
    assert res is not None
    return [res.primary_fact]


def _mpi_domain_partition(wrong: bool) -> list:
    from loopty.pipeline.mpi import compute_halo_regions

    middle = 8 if wrong else 10
    part = compute_halo_regions(20, 2, halo=(1, 1), rank_splits=[(0, 10), (middle, 20)])
    return [part.fact]


def _mpi_nd_domain_partition(wrong: bool) -> list:
    from loopty.pipeline.mpi_nd import (
        CartesianProcessGrid,
        DomainDecompositionND,
    )

    middle = 6 if wrong else 8
    decomp = DomainDecompositionND(
        (16, 16),
        CartesianProcessGrid((2, 2)),
        halo=1,
        axis_splits=[[(0, 8), (middle, 16)], [(0, 8), (8, 16)]],
    )
    return [decomp.fact]


def _mpi_csr_halo_partition(wrong: bool) -> list:
    from loopty.pipeline.mpi import (
        CSRRankHalo,
        compute_csr_halo_plan,
        verify_csr_halo_plan,
    )

    row_ptr = [0, 2, 4, 6, 8]
    col_idx = [0, 1, 1, 2, 1, 2, 2, 3]
    plan = compute_csr_halo_plan(4, 2, row_ptr, col_idx)
    if not wrong:
        return [plan.fact]
    r0, r1 = plan.ranks
    bad_r0 = CSRRankHalo(
        rank=r0.rank,
        comm_size=r0.comm_size,
        owned=r0.owned,
        interior_rows=(0, 1),  # row 1 reads remote ghost col 2!
        boundary_rows=(),
        ghost_global_indices=r0.ghost_global_indices,
        ghost_slot_map=r0.ghost_slot_map,
        sends=r0.sends,
        recvs=r0.recvs,
        interior_row_ptr=r0.interior_row_ptr,
        interior_col_idx=r0.interior_col_idx,
        interior_edge_indices=r0.interior_edge_indices,
        boundary_row_ptr=r0.boundary_row_ptr,
        boundary_col_idx=r0.boundary_col_idx,
        boundary_edge_indices=r0.boundary_edge_indices,
    )
    return [verify_csr_halo_plan(plan.partition, (bad_r0, r1), row_ptr, col_idx)]


def _fused(wrong: bool) -> list:
    from loopty.schedule.fusion import fuse_kernels

    head = "Arr[Fin[n], Real]"
    first = load(
        f"@kernel\ndef first(x: {head}, t: {head}):\n    for i in Fin[n]:\n"
        f"        {'if i > 0:' if wrong else 'if i >= 0:'}\n"
        "            t[i] = 2.0 * x[i]\n"
    )
    then = load(
        f"@kernel\ndef then(t: {head}, y: {head}):\n    for i in Fin[n]:\n"
        "        y[i] = t[i] + 1.0\n"
    )
    return [fuse_kernels(first, then, buffer="t").fusion_fact]


# }}}


# {{{ rounding and widths


def _range(wrong: bool) -> list:
    from loopty.verify.precision import dynamic_range_safe

    return [_fact(dynamic_range_safe(
        100_000 if wrong else 100, Fraction(1, 10), "fp16", name="f"))]


def _conditioning(wrong: bool) -> Iterable[Any]:
    import numpy as np

    from loopty.verify.precision import check_conditioning

    mat = np.array([[1.0, 1e-10], [0.0, 1.0]]) if wrong else np.eye(2)
    return check_conditioning(mat, dtype="fp16", name="f").facts


def _equilibrate_approx(wrong: bool) -> Iterable[Any]:
    import numpy as np

    from loopty.derive.accuracy import equilibrate_operator

    mat = (
        np.array([[1.0, np.nan], [0.0, 1.0]])
        if wrong
        else np.array([[1.0, 3.0], [0.0, 5.0]])
    )
    return [equilibrate_operator(mat, radix2=False, name="f").certificate]


def _sparse_pack_audit(wrong: bool) -> Iterable[Any]:
    import numpy as np

    from loopty.verify.precision import check_sparse_pack

    dense = np.eye(2)
    val = np.array([[1.0], [0.0]]) if wrong else np.array([[1.0], [1.0]])
    col = (
        np.array([[0], [0]], dtype=np.int32)
        if wrong
        else np.array([[0], [1]], dtype=np.int32)
    )
    return check_sparse_pack(dense, val, col, tol=1e-14, name="f").facts


def _sparse_pack(wrong: bool) -> Iterable[Any]:
    import numpy as np

    from loopty.derive.structured import pack_sparse_verified

    mat = np.array([[1.0, 1e-20], [0.0, 1e-20]])
    mode = "frobenius" if wrong else "relative"
    return [pack_sparse_verified(mat, tol=1e-14, mode=mode, name="f").certificate]


def _fact(result: Any) -> Any:
    return getattr(result, "fact", result)


def _width(wrong: bool) -> list:
    from loopty import Schedule

    knl = load(
        "@kernel\ndef f(a: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):\n"
        "    for i in Fin[1]:\n        y[i] = reduce_sum(a[j] for j in Fin[n])\n"
    )
    lossy = Schedule(knl).precision(
        "fp16", accum="fp16" if wrong else "fp32", tol=0.01, reduction_len=256,
        strict=False,
    )
    return lossy.precision_report().facts


def _dot(low: int, high: int) -> Case:
    """A signed byte times 0 to 15, or times what no pair of products has room for."""

    def facts(wrong: bool) -> Iterable[Any]:
        from loopty.backends.dot_isa import DotSpec, check_dot_obligations

        return check_dot_obligations(DotSpec(
            (-128, 127), (low, high) if wrong else (0, 15), block_len=32,
            isa="wasm_relaxed_simd"))

    return facts


def _numeric_lint(wrong: bool) -> Iterable[Any]:
    from loopty import verify_numerics

    body = "exp(x[i]) - 1.0" if wrong else "expm1(x[i])"
    knl = load(
        "from loopty.math import exp, expm1\n"
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        f"    for i in Fin[n]:\n        y[i] = {body}\n"
    )
    return verify_numerics(knl).facts


def _stage_bundle_precision_budget(wrong: bool) -> Iterable[Any]:
    from loopty import PrecisionBudget, Schedule, StageBundle

    knl = load(
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in Fin[n]:\n        y[i] = x[i] * 2.0\n"
    )
    s = Schedule(knl).precision("fp16" if wrong else "fp32", strict=False)
    bundle = StageBundle(
        {"s": s},
        name="planted_budget",
        precision_budget=PrecisionBudget(target_tol=1e-5, strict=False),
    )
    return bundle.precision_report(strict=False).facts


# }}}


# {{{ CUDA


def _swizzle(kind: str) -> Case:
    def facts(wrong: bool) -> list:
        from loopty.backends.cuda.hw_layout import (
            SwizzleSpec,
            analyze_bank_conflicts,
            check_swizzle_bijection,
        )

        if kind == "swizzle-bijection":
            spec = SwizzleSpec(3, 4, 4 if wrong else 7)
            return [_fact(check_swizzle_bijection(spec))]
        spec = SwizzleSpec(0, 0, 0) if wrong else SwizzleSpec(3, 4, 7)
        return [_fact(analyze_bank_conflicts(
            spec, rows=64, cols=64, elem_bytes=2, access_pattern="ldmatrix_x4"))]

    return facts


def _warps(wrong: bool) -> list:
    from loopty.backends.cuda import hw_layout as hw

    return [hw.verify_mma_fragment_partition(
        hw.wgmma_m64n64k16_f16, cta_m=64, cta_n=64, cta_k=16,
        n_warps=2 if wrong else 4,
    ).fact]


def _ring(wrong: bool) -> list:
    from loopty.backends.cuda import hw_layout as hw

    return [_fact(hw.verify_tma_ring_protocol(hw.WarpGroupRingSpec(
        stages=1 if wrong else 2, pending=1, release_policy="retired")))]


def _barriers(wrong: bool) -> list:
    """The barriers of the Hopper attention kernel, or without the real arrival."""
    from loopty.backends.cuda.tma_wgmma import fa3_protocol
    from loopty.verify import mbarrier

    protocol = fa3_protocol(2)
    if wrong:
        protocol = protocol.change("producer", lambda r: replace(r, body=r.body[:-1]))
    return [mbarrier.check(protocol).fact]


# }}}


# {{{ derived kernels


def _regimes(second: float, tol: float) -> Case:
    """``x**2`` in two pieces, with a gap or with a piece that is off."""

    def facts(wrong: bool) -> Iterable[Any]:
        from loopty.derive.series import stitch_regimes

        start = second if wrong else 0.5
        off = tol if wrong else 0.0
        return stitch_regimes(
            [((0.0, 0.5), lambda x: x * x), ((start, 1.0), lambda x: x * x + off)],
            domain=(0.0, 1.0), tol=1e-12, reference=lambda x: x * x,
        ).ledger_facts

    return facts


def _family() -> Case:
    """Christoffel-Darboux for Legendre, or the same with one coefficient off."""

    def facts(wrong: bool) -> Iterable[Any]:
        from loopty.derive.predicates import christoffel_darboux, orthogonal_family

        family = orthogonal_family("legendre")
        if wrong:
            family = replace(family, C=lambda k: 1.5 * k / (k + 1))
        return christoffel_darboux(family).evidence.ledger_facts

    return facts


def _numeric_lint(wrong: bool) -> Iterable[Any]:
    from loopty import verify_numerics

    body = "exp(x[i]) - 1.0" if wrong else "expm1(x[i])"
    knl = load(
        "from loopty.math import exp, expm1\n"
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        f"    for i in Fin[n]:\n        y[i] = {body}\n"
    )
    return verify_numerics(knl).facts


def _stage_bundle_precision_budget(wrong: bool) -> Iterable[Any]:
    from loopty import PrecisionBudget, Schedule, StageBundle

    knl = load(
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in Fin[n]:\n        y[i] = x[i] * 2.0\n"
    )
    s = Schedule(knl).precision("fp16" if wrong else "fp32", strict=False)
    bundle = StageBundle(
        {"s": s},
        name="planted_budget",
        precision_budget=PrecisionBudget(target_tol=1e-5, strict=False),
    )
    return bundle.precision_report(strict=False).facts


# }}}


PLANTED: dict[str, Case] = {
    "argument": _called(
        "j", "j + 1", _PICK, "x: Arr[Fin[3], Real], y: Arr[Fin[3], Real]",
        "for j in Fin[3]:", "    y[j] = pick(x, @@)",
    ),
    "bank-conflict-free": _swizzle("bank-conflict-free"),
    "bijective": _of_step(
        "affine", source=STEPS["affine"].source.replace("@@", "x"),
        good="k.sizes.n - 1 - k.i", bad="0 * k.i", step="s.affine({k.i: @@})",
    ),
    "buildable": _of_step("require_buildable"),
    "christoffel-darboux-induction": _family(),
    "definedness": _of_kernel(
        ">=", ">", "t: Arr[Fin[n], Real]", "for i in Fin[n]:", "    if i @@ 0:",
        "        t[i] = x[i]", "    y[i] = t[i]",
    ),
    "disjoint-writes": _of_kernel("i", "0", "for i in Fin[n]:", "    y[@@] = x[i]"),
    "dispatch-disjointness": _of_step(
        "fast_path", source=STEPS["fast_path"].source.replace("@@", "x"),
        good="hi=8", bad="hi=9",
        step="s.fast_path(RangeBound('n', lo=1, @@), lambda s: s.split(k.i, 2), "
        "label='low', require_disjoint=True).fast_path(RangeBound('n', lo=9, hi=16), "
        "lambda s: s.split(k.i, 4), label='high', require_disjoint=True)",
    ),
    "dispatch-equivalence": _of_step(
        "fast_path", source=STEPS["fast_path"].source.replace("@@", "x"),
        good="4", bad="6",
        step="s.fast_path(Divisible('n', 4), "
        "lambda s: s.assume(k.sizes.n % @@ == 0).split(k.i, 2))",
    ),
    "distinct-arguments": _called(
        "i > j", "i >= j", _ADD, "A: Arr[Fin[m], Fin[n], Real]",
        "for i in Fin[m]:", "    for j in Fin[m]:", "        if @@:",
        "            add(A[i], A[j])",
    ),
    "dot-overflow": _dot(0, 127),
    "dot-range": _dot(-1, 15),
    "dynamic-range": _range,
    "element-sort": _of_kernel(
        "i", "i + 1", "for i in Fin[n]:", "    p[i] = @@",
        head="p: Arr[Fin[n], Fin[n]]",
    ),
    "equilibrate-approx": _equilibrate_approx,
    "exactness": _of_step("parallel_reduce"),
    "fusion": _fused,
    "host-independence": _host,
    "implementation-match": _of_step("implement"),
    "in-bounds": _of_kernel("i", "i + 1", "for i in Fin[n]:", "    y[i] = x[@@]"),
    "independent": _of_step("beside"),
    "layout-bijective": _remapped,
    "layout-in-bounds": _layout("i + 1"),
    "layout-one-for-one": _layout("i // 2"),
    "layout-onto": _layout("i // 2"),
    "layout-same": _layout("3 - i", "same"),
    "local-scope": _of_step("set_memory"),
    "mma-fragment-partition": _warps,
    "monotone": _of_step("affine"),
    "mpi-csr-halo-partition": _mpi_csr_halo_partition,
    "mpi-domain-partition": _mpi_domain_partition,
    "mpi-halo": _mpi_halo,
    "mpi-nd-domain-partition": _mpi_nd_domain_partition,
    "no-clobber": _of_step("contract"),
    "nonempty": _of_kernel(
        "n", "i", "for i in Fin[n]:", "    y[i] = reduce_max(x[j] for j in Fin[@@])",
    ),
    "numeric-lint": _numeric_lint,
    "operator-conditioning": _conditioning,
    "out-of-core-partition": _chunks,
    "pack-bounds": _packing(buffer_capacity_elems=8),
    "precision-budget": _of_step("precision"),
    "reduction-accum-width": _width,
    "regime-coverage": _regimes(0.75, 0.0),
    "regime-uniform-error": _regimes(0.5, 1e-3),
    "ring-buffer": _of_step("ring_buffer"),
    "sparse-pack": _sparse_pack,
    "sparse-pack-audit": _sparse_pack_audit,
    "stage-bundle-precision-budget": _stage_bundle_precision_budget,
    "swizzle-bijection": _swizzle("swizzle-bijection"),
    "swizzle-layout": _of_step("swizzle_local"),
    "tabulation-table": _of_step("tabulate"),
    "tensor-core": _of_step("use_tensor_core"),
    "tma-ring-safety": _ring,
    "mbarrier-protocol": _barriers,
    "trace": _trace,
    "warp-specialize": _of_step("warp_specialize"),
    "waterfall-partition": _of_step("tile_waterfall"),
    "wmma-contract": _of_step(
        "mma_tile", source=MATMUL.replace("@@", "np.float16"), good="16", bad="8",
        step="s.assume(k.m % @@ == 0).assume(k.n % 16 == 0).assume(k.k % 16 == 0)"
        ".mma_tile(k.c, m=16, n=16, k=16, dtype='float16')",
    ),
}

#: Made only where the statement is false.
ONLY_REFUTED = {"buildable", "host-independence", "local-scope", "trace"}

#: ``file::test`` that plants the bug.
ELSEWHERE: dict[str, str] = {
    "agreement":
        "test_executor.py::test_a_disagreement_is_refuted_rather_than_raised",
    "compiled-artifact":
        "test_artifact.py::test_a_fast_math_build_of_the_same_source_is_refuted",
    "derivation-decided":
        "test_streaming.py::test_a_log_sum_exp_reads_its_offset_back_out_of_the_log",
    "edge-scale":
        "test_pipeline_conditioning.py::test_the_check_catches_a_wrong_table",
    "layout": "test_declared_layout.py::"
        "test_a_start_written_past_the_end_refutes_the_layout",
    "ordering":
        "test_oracle.py::test_a_refutation_over_a_wide_domain_names_what_was_left_out",
    "overwrites": "test_overwritten_locals.py::"
        "test_a_cast_that_changes_what_a_read_sees_is_refused",
    "pipeline": "test_pipeline.py::test_bug_stage_count_off_by_one",
    "postcondition":
        "test_travel.py::test_a_false_postcondition_is_refuted_by_a_native_run",
    "postcondition-in-scope": "test_travel.py::"
        "test_a_requirement_decided_under_a_refuted_postcondition_is_checked",
    "requirement": "test_travel.py::"
        "test_a_requirement_decided_under_a_refuted_postcondition_is_checked",
    "rewrite": "test_rewrite.py::"
        "test_a_rewrite_finite_before_and_nan_after_at_a_draw_is_refuted",
    "rewrite-compared": "test_rewrite.py::"
        "test_a_disagreement_at_a_drawn_input_fails_the_compared_row",
    "rewrite-condition": "test_rewrite.py::"
        "test_a_data_condition_that_fails_on_the_example_inputs_is_refuted",
    "scheduled-order":
        "test_execution_evidence.py::test_complete_actual_linearization",
    "storage-correspondence": "test_storage_evidence.py::"
        "test_tampered_retained_output_and_snapshot_cannot_inherit_success",
    "storage-input": "test_storage_input.py::"
        "test_changed_actual_input_with_rebound_identity_fails_correspondence",
    "tested":
        "test_tested.py::test_a_claim_that_fails_is_refuted_with_what_it_measured",
    "trace-faithful":
        "test_travel.py::test_a_postcondition_of_a_body_its_term_does_not_compute"
        "_is_checked",
    "upstream":
        "test_upstream.py::test_a_function_that_differs_refutes_it_with_the_cell",
}

_FIXED = (
    "an identity or a bound loopty itself writes down: where nothing compares it, it "
    "is recorded as assumed, so there is nothing for a caller to refute; "
    "test_library_kernels compares the kernel with a definition"
)
_CHECKED = (
    "loopty compares the kernel it made with the one it was given before it records "
    "this, so only a mistake in loopty makes it false; no input of a caller does"
)
_STATED = "what the caller promises; it is never decided, so it cannot be refuted"
_NO_CASE = "missing: no test here or elsewhere makes one of these false"

NOTHING_TO_REFUTE: dict[str, str] = {
    **dict.fromkeys((
        "agm-quadratic-convergence", "barycentric-higham-stability",
        "branchless-bsearch-depth", "carlson-duplication-bound",
        "chebyshev-economization-bound", "continued-fraction-lentz",
        "de-tanh-sinh-quadrature", "derive.accuracyrescue", "derive.exact",
        "gauss-rule-exactness",
        "hermitian-symmetry-dft", "hermitian-symmetry-two-real-dft",
        "horner-synthetic-division", "olver-truncation-bound", "qr-conditioning-rescue",
        "semiring-homomorphism", "sequence-acceleration", "shewchuk-eft-sign",
        "singularity-subtraction-identity",
    ), _FIXED),
    **dict.fromkeys((
        "batch-lift", "derivation", "derive-clenshaw", "derive-estrin", "derive-horner",
        "derive-paterson-stockmeyer", "derive-recurrence", "derive-transform",
        "derive-cells", "epilogue-fusion", "fold-symmetric", "fold-symmetric-cells",
        "pack-bijection", "pack-tail-zero", "prologue-fusion", "quant-equivalence",
        "quant-error-bound", "split-complex", "split-complex-cells",
        "tabulation-bound", "waterfall-disjoint",
    ), _CHECKED),
    "claim":
        "a question to Lanky about a polynomial that loopty made; no ledger keeps it, "
        "and test_approx_calls asks it with a changed polynomial",
    "rounding-bound":
        "assumed from a paper, or worked out from the numbers of a polynomial that "
        "loopty made; test_approx_calls changes those numbers",
    "argument-error-bound":
        "worked out from exact Lipschitz bounds on the domain and caller arg_error; "
        "test_approx_calls checks that excessive or negative arg_error is refused",
    "derive-bound":
        "intervals decide it for a function loopty knows; for a caller's function it "
        "is tested or assumed, so nothing a caller gives makes a decided one false",
    "packed-rows":
        "made only where the formula was decided; test_packed_triangles.py plants a "
        "wrong sum of the rows, and the array then keeps its table of row starts",
    "golub-welsch-gauss-rule":
        "the weights are h(0)/p0^2 times the squares of a unit vector, so they add up "
        "to that for every family; what the rule integrates is gauss-rule-exactness",
    **dict.fromkeys((
        "assumption", "implementation", "implementation-output",
        "non-polyhedral", "storage-call-contract",
    ), _STATED),
    **dict.fromkeys((
        "by-theorem", "last-writer", "read-version", "single-assignment",
        "unchanged-zeros",
    ), "a hypothesis read off the statements; where they do not give it, there is no "
       "such row, and the claim that needs it stays open"),
    **dict.fromkeys((
        "dispatch-branch", "dispatch-coverage",
    ), "the fallback takes every size no branch takes, so there is nothing left over; "
       "a wrong branch is a dispatch-equivalence"),
    **dict.fromkeys((
        "demand-slice", "local-barriers", "placement", "precompute-bits", "storage",
    ), _NO_CASE),
}

#: Places whose kind the reader cannot see, and the kinds they make: none where
#: they decide a fact again under the kind it has.
UNREAD: dict[str, tuple[str, ...]] = {
    "derive/structured/core.py:_build_evidence": (
        "derive.exact",
        "derive.accuracyrescue",
    ),
    "ir/kernel/facts.py:_decided": (),
    "ir/kernel/facts.py:_composition_postcondition": (),
    "ir/layout/core.py:_make_facts": (
        "layout-in-bounds", "layout-one-for-one", "layout-onto"),
    "verify/reals.py:cited_over_the_reals": (),
    "verify/reals.py:proved_over_the_reals": (),
    "verify/rewriting/compare.py:fact": ("rewrite-compared",),
    "verify/rewriting/conditions.py:fact": ("rewrite-condition",),
    "verify/rewriting/equality.py:equality_facts": (),
    "verify/rewriting/structural.py:hoisted_facts": (),
    "verify/rewriting/structural.py:structural_facts": (),
    "verify/typing/assemble.py:_settled_where": (),
    "verify/typing/calls.py:_argument_fact": (),
    "verify/upstream.py:facts": ("upstream",),
}
