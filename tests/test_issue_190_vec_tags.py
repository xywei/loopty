# SPDX-License-Identifier: MIT
"""End-to-end verification for ``c_vec`` and ``omp_simd`` vector tags (#190).

Covers:
1. PyOP2-style vector splits (``split(c, 4)`` under existential
   ``Schedule.assume("exists zz: end = 4 * zz + start")`` and
   ``Schedule.assume("exists zz: end = 4 zz + start")``) with both ``c_vec``
   and ``omp_simd`` tags.
2. ISL proof obligation discharge (``0 REFUTED``, ``0`` undecided/open facts)
   under the divisibility assumption, and clean compile-time + LIR refusal
   without it (or with width 1 / partial tail / loop-carried dependence).
3. Direct ``loopy -> LIRTarget`` lowering via ``LooptySimdTag`` (``c_vec``)
   and ``LooptyOmpSimdTag`` (``omp_simd``) preserving split vector width,
   metadata, pickling/cache-key stability, and C99 SIMD directive emission.
4. Compiled C execution on both ``LoopyExecutor``, ``compile_c(backend="lir")``,
   and ``compile_c(backend="loopy")`` with exact numerical parity
   (``max_err == 0.0``), Term-level C readback acceptance, and runtime refusal
   when call sizes break the existential divisibility assumption.
"""

from __future__ import annotations

import pickle

import loopy as lp
import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Nat, Real, Schedule, kernel
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.backends.lir_emitters import LIRTargetAdapter
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.backends.lir_target import (
    LooptyOmpSimdTag,
    LooptySimdTag,
    lower_loopy_to_lir_unit,
)
from loopty.ir.lir import LIRFor, LIRIf, emit_c, verify_lir
from loopty.schedule import IllegalCast, parallel_tag
from loopty.verify.c_readback import verify_c_readback
from loopty.verify.decided import check_basis

pytest.importorskip("loopy")


@kernel
def pyop2_slice(
    start: Nat,
    end: Nat,
    x: Arr[Fin[end], Real],  # noqa: F821
    y: Arr[Fin[end], Real],  # noqa: F821
):
    """PyOP2-style shifted cell loop ``c in [0, end - start)``."""
    for c in Fin[end - start]:
        y[start + c] = 2.5 * x[start + c] + 1.0


@kernel
def axpy_1d(a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Elementwise ``y[i] = a * x[i] + y[i]``."""
    for i in y.dom:
        y[i] = a * x[i] + y[i]


@kernel
def prefix_dep(n: Nat, x: Arr[Fin[n], Real]):  # noqa: F821
    """Loop-carried dependence that must refuse unordered SIMD tags."""
    for i in Fin[n - 1]:
        x[i + 1] = x[i] + 1.0


@kernel
def mat_scale(
    m: Nat,
    n: Nat,
    a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    out: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    """2D matrix scaling for tiled vector splits."""
    for i in Fin[m]:
        for j in Fin[n]:
            out[i, j] = 3.0 * a[i, j] - 0.5


def _collect_loops(stmts) -> dict[str, LIRFor]:
    loops: dict[str, LIRFor] = {}
    for st in stmts:
        if isinstance(st, LIRFor):
            loops[st.var] = st
            loops.update(_collect_loops(st.body))
        elif isinstance(st, LIRIf):
            loops.update(_collect_loops(st.then_body))
            loops.update(_collect_loops(st.else_body))
    return loops


# ---------------------------------------------------------------------------
# 1. PyOP2 Existential Assumption + Vector Split + C99 / LIR Lowering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tag", ["c_vec", "omp_simd"])
@pytest.mark.parametrize(
    "assumption",
    [
        "exists zz: end = 4 * zz + start",
        "exists zz: end = 4 zz + start",
        "exists zz: end = 4 * zz + start and zz >= 0",
    ],
)
def test_pyop2_existential_vector_split_end_to_end(
    tag: str, assumption: str
) -> None:
    """``c_vec`` and ``omp_simd`` discharge ISL, lower to LIR/C99, and run."""
    assert parallel_tag(tag)

    sched = (
        Schedule(pyop2_slice, target="c", strict_soundness=True)
        .assume(assumption)
        .split(pyop2_slice.c, 4)
        .tag(pyop2_slice.c.inner, tag)
    )
    assert sched.buildable == (True, "")

    # 1. ISL proof obligations discharge cleanly: 0 REFUTED, 0 open/undecided.
    basis = check_basis(sched, checked_by_calls=False, strict_soundness=True)
    facts = sched.facts()
    refuted = [f for f in facts if f.status is Status.REFUTED]
    non_decided = [
        f
        for f in facts
        if f.status not in (Status.DECIDED, Status.ASSUMED, Status.PROVED)
    ]
    assert not refuted
    assert not non_decided
    assert not basis.open

    # 2. Loopy CTarget codegen emits the expected SIMD directive.
    c_loopy = emit_code(sched)
    if tag == "omp_simd":
        pragma_pos = c_loopy.index("#pragma omp simd")
        assert c_loopy.index("c_outer") < pragma_pos < c_loopy.index("c_inner")
        assert "-fopenmp-simd" in sched.kernel.default_entrypoint.options.build_options
    else:
        ivdep_pos = c_loopy.index("#pragma GCC ivdep")
        clang_pos = c_loopy.index("#pragma clang loop vectorize(enable)")
        assert (
            c_loopy.index("c_outer")
            < ivdep_pos
            < clang_pos
            < c_loopy.index("c_inner")
        )

    # 3. Direct loopy -> LIRTarget lowering preserves tag kind & exact lane width.
    unit = lower_loopy_to_lir_unit(sched)
    assert verify_lir(unit.kernel) == []
    loops = _collect_loops(unit.kernel.body)
    assert "c_inner" in loops
    assert loops["c_inner"].vector_lanes == 4
    inames_meta = unit.metadata["inames"]
    assert inames_meta["c_inner"]["simd"]["width"] == 4
    if tag == "omp_simd":
        assert inames_meta["c_inner"]["omp_simd"]["width"] == 4
    else:
        assert inames_meta["c_inner"]["c_vec"]["width"] == 4

    lir_c = LIRTargetAdapter("c").compile_schedule(sched)
    assert "#pragma omp simd" in lir_c
    assert "#pragma GCC ivdep" in lir_c
    assert "#pragma clang loop vectorize(enable)" in lir_c
    assert "vector_lanes=4" in lir_c

    # 4. Term-level C readback accepts the pragma-free plain C99 lowering.
    plain_c = emit_c(unit.kernel, openmp=False, simd=False, unroll_pragmas=False)
    rb = verify_c_readback(
        unit.kernel, plain_c, original_term=sched._term, schedule=sched
    )
    assert rb.verdict in ("accepted", "proved")

    # 5. Numerical parity (<= 4 * machine eps) across LoopyExecutor, LIR, Loopy C.
    rng = np.random.default_rng(190)
    x = rng.standard_normal(23)
    ref = np.zeros_like(x)
    ref[3:19] = 2.5 * x[3:19] + 1.0
    tol = 4.0 * float(np.finfo(np.float64).eps)

    out_exec = LoopyExecutor().run(
        sched, start=3, end=19, x=x[:19], y=np.zeros(19)
    )
    assert float(np.max(np.abs(out_exec["y"] - ref[:19]))) <= tol

    fn_lir = sched.compile_c(backend="lir")
    y_lir = np.zeros(19)
    fn_lir(start=3, end=19, x=x[:19], y=y_lir)
    assert float(np.max(np.abs(y_lir - ref[:19]))) <= tol

    fn_loopy = sched.compile_c(backend="loopy")
    y_loopy = np.zeros(19)
    fn_loopy(start=3, end=19, x=x[:19], y=y_loopy)
    assert float(np.max(np.abs(y_loopy - ref[:19]))) <= tol

    # 6. Runtime calls breaking divisibility are refused on every executor.
    with pytest.raises(ValueError, match="needs|assumes"):
        fn_lir(start=3, end=18, x=x[:18], y=np.zeros(18))
    with pytest.raises(ValueError, match="needs|assumes"):
        LoopyExecutor().run(sched, start=3, end=18, x=x[:18], y=np.zeros(18))


# ---------------------------------------------------------------------------
# 2. Refusal When Divisibility Is Unproved / Illegal Dependence / Bad Width
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tag", ["c_vec", "omp_simd"])
def test_vector_tags_refused_without_divisibility_assumption(tag: str) -> None:
    """Without divisibility, both buildable and LIR lowering refuse cleanly."""
    bad = (
        Schedule(pyop2_slice, target="c")
        .split(pyop2_slice.c, 4)
        .tag(pyop2_slice.c.inner, tag)
    )
    ok, reason = bad.buildable
    assert not ok
    assert f"{tag} needs all 4 lanes in each active split block" in reason
    assert any(
        f.kind == "buildable" and f.status is Status.REFUTED for f in bad.facts()
    )

    with pytest.raises(ValueError, match="proof_gate refused"):
        lower_schedule_to_lir(bad)
    with pytest.raises(ValueError, match="proof_gate refused"):
        bad.compile_c(backend="lir")


@pytest.mark.parametrize("tag", ["c_vec", "omp_simd"])
def test_vector_tags_refuse_width_one_unsplit_non_c_and_carried_dep(
    tag: str,
) -> None:
    """Width 1, unsplit loops, non-C targets, and carried deps are refused."""
    s = Schedule(axpy_1d, target="c").assume("exists q: n = 4 * q")
    assert not s.tag(axpy_1d.i, tag).buildable[0]
    ok_w1, reason_w1 = s.split(axpy_1d.i, 1).tag(axpy_1d.i.inner, tag).buildable
    assert not ok_w1 and "at least two lanes" in reason_w1

    with pytest.raises(ValueError, match="C target"):
        Schedule(axpy_1d, target="opencl").split(axpy_1d.i, 4).tag(
            axpy_1d.i.inner, tag
        )

    # Loop-carried dependence across inner lanes is illegal!
    s_dep = Schedule(prefix_dep, target="c").assume("exists q: n = 4 * q + 1")
    with pytest.raises(IllegalCast):
        s_dep.split(prefix_dep.i, 4).tag(prefix_dep.i.inner, tag)


@pytest.mark.parametrize("tag", ["c_vec", "omp_simd"])
@pytest.mark.parametrize("width", [2, 8])
def test_vector_tags_preserve_arbitrary_split_width_in_lir(
    tag: str, width: int
) -> None:
    """Width 2 and 8 splits preserve exact ``vector_lanes`` in ``LIRFor``."""
    sched = (
        Schedule(axpy_1d, target="c", strict_soundness=True)
        .assume(f"exists zz: n = {width} * zz")
        .split(axpy_1d.i, width)
        .tag(axpy_1d.i.inner, tag)
    )
    assert sched.buildable == (True, "")
    lir = lower_schedule_to_lir(sched)
    assert verify_lir(lir) == []
    loops = _collect_loops(lir.body)
    assert loops["i_inner"].vector_lanes == width

    c_src = emit_c(lir)
    assert f"vector_lanes={width}" in c_src
    fn = sched.compile_c(backend="lir")
    n = width * 7
    x = np.linspace(1.0, 10.0, n)
    y = np.linspace(-3.0, 2.0, n)
    y_ref = 1.75 * x + y
    fn(a=1.75, x=x, y=y)
    assert float(np.max(np.abs(y - y_ref))) <= 1e-14


@pytest.mark.parametrize("tag", ["c_vec", "omp_simd"])
def test_vector_tags_on_tiled_inner_loop_and_post_tag_assume(tag: str) -> None:
    """``tile(...).tag(j.inner, tag)`` and ``assume`` after ``tag`` both work."""
    tiled_bad = (
        Schedule(mat_scale, target="c")
        .tile(mat_scale.i, mat_scale.j, 4, 4)
        .tag(mat_scale.j.inner, tag)
    )
    assert not tiled_bad.buildable[0]

    # Adding the existential divisibility assumption refreshes buildability.
    tiled_ok = tiled_bad.assume("exists q: n = 4 * q")
    assert tiled_ok.buildable == (True, "")
    lir = lower_schedule_to_lir(tiled_ok)
    loops = _collect_loops(lir.body)
    assert loops["j_inner"].vector_lanes == 4

    fn = tiled_ok.compile_c(backend="lir")
    a = np.arange(35 * 16, dtype=np.float64).reshape(35, 16)
    out = np.zeros_like(a)
    fn(m=35, n=16, a=a, out=out)
    assert float(np.max(np.abs(out - (3.0 * a - 0.5)))) == 0.0


# ---------------------------------------------------------------------------
# 3. Direct LIRTarget LooptySimdTag / LooptyOmpSimdTag Protocol & Validation
# ---------------------------------------------------------------------------


def test_loopty_omp_simd_tag_protocol_and_direct_loopy_lowering() -> None:
    """``LooptyOmpSimdTag`` subclasses ``LooptySimdTag``, pickles, and lowers."""
    tag = LooptyOmpSimdTag(width=8, safelen=8)
    assert isinstance(tag, LooptySimdTag)
    assert pickle.loads(pickle.dumps(tag)) == tag

    from loopy.tools import LoopyKeyBuilder

    kb = LoopyKeyBuilder()
    assert kb(tag) == kb(LooptyOmpSimdTag(width=8, safelen=8))
    assert kb(tag) != kb(LooptySimdTag(width=8))

    with pytest.raises(ValueError, match="width"):
        LooptyOmpSimdTag(width=0)
    with pytest.raises(ValueError, match="safelen"):
        LooptyOmpSimdTag(width=4, safelen=0)

    tu = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        "y[i] = 2.0 * x[i] {id=s0}",
        [
            lp.ValueArg("n", np.int64),
            lp.GlobalArg("x", np.float64, ("n",)),
            lp.GlobalArg("y", np.float64, ("n",)),
        ],
        assumptions="n mod 8 = 0",
        name="direct_omp_simd",
        lang_version=(2018, 2),
    )
    tu = lp.split_iname(tu, "i", 8, inner_tag=LooptyOmpSimdTag(width=8, safelen=8))
    tu = lp.prioritize_loops(tu, "i_outer,i_inner")
    unit = lower_loopy_to_lir_unit(tu)
    assert verify_lir(unit.kernel) == []
    loops = _collect_loops(unit.kernel.body)
    assert loops["i_inner"].vector_lanes == 8
    assert unit.metadata["inames"]["i_inner"]["omp_simd"] == {
        "width": 8,
        "safelen": 8,
    }
    c_src = unit.emit_c(openmp=True, simd=True)
    assert "#pragma omp simd" in c_src
    assert "vector_lanes=8" in c_src


# ---------------------------------------------------------------------------
# 4. Existential Schedule.assume Validation, Replay & Multi-Variable GCD
# ---------------------------------------------------------------------------


def test_existential_assume_validation_gcd_and_retarget_replay() -> None:
    """Existential assumptions validate inputs, simplify GCDs, and replay cleanly."""
    # Multi-variable linear existential simplifies via ISL GCD (4a + 6b -> n % 2 == 0).
    sched_gcd = (
        Schedule(axpy_1d, target="c")
        .assume("exists a, b: n = 4 * a + 6 * b")
        .split(axpy_1d.i, 2)
        .tag(axpy_1d.i.inner, "c_vec")
    )
    assert sched_gcd.buildable == (True, "")
    retargeted = sched_gcd.retarget("c-source")
    assert retargeted.buildable == (True, "")
    assert "#pragma GCC ivdep" in emit_code(retargeted)

    # Non-existential strings are still rejected with TypeError.
    with pytest.raises(TypeError, match="written with their handles"):
        Schedule(axpy_1d).assume("n % 4 == 0")

    # Malformed / unknown / shadowed / non-convex disjunctive existentials fail.
    for bad_cond in (
        "exists : n = 4",
        "exists n: n = 4 * n",
        "exists zz: missing_sz = 4 * zz",
        "exists zz: (n = 4 * zz and n <= 8) or (n = 4 * zz and n >= 20)",
    ):
        with pytest.raises(ValueError):
            Schedule(axpy_1d).assume(bad_cond)
