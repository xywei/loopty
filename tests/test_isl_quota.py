"""Tests for Loopty's default-on deterministic ISL operation quota."""

from __future__ import annotations

import subprocess
import sys
import time

import islpy as isl
import pytest
from lanky.cli import decline_lines
from lanky.ledger import Fact, Status

import loopty
from loopty import (
    Arr,
    Fin,
    IslQuotaExceeded,
    Real,
    Schedule,
    default_isl_max_ops,
    isl_quota,
    kernel,
)
from loopty.ir.domain import Where, declare_domain, same_points
from loopty.verify.isl_quota import DEFAULT_ISL_MAX_OPS, ENV_ISL_MAX_OPS, QUOTA_FIX_HINT
from loopty.verify.oracle import (
    Empty,
    IslOracle,
    Monotone,
    Subset,
    decide,
    is_monotone,
    is_subset,
)


def _hard_complement_pair(
    ctx: isl.Context, *, n_holes: int = 10
) -> tuple[isl.Set, isl.Set]:
    """Construct a 6D hypercube and overlapping holes whose difference blows up."""
    cube = isl.Set.read_from_str(
        ctx, "{ [x0,x1,x2,x3,x4,x5] : 0 <= x0,x1,x2,x3,x4,x5 < 100 }"
    )
    holes = isl.Set.empty(cube.get_space())
    for k in range(n_holes):
        constraints = [f"{k * 3 + d} <= x{d} <= {k * 3 + d + 40}" for d in range(6)]
        holes = holes.union(
            isl.Set.read_from_str(
                ctx,
                "{ [x0,x1,x2,x3,x4,x5] : " + " and ".join(constraints) + " }",
            )
        )
    return cube, holes


def _moderate_set_pair(ctx: isl.Context) -> tuple[isl.Set, isl.Set]:
    """A small pair that exceeds 50 ops but finishes effortlessly normally."""
    return _hard_complement_pair(ctx, n_holes=4)


def test_default_quota_is_on_and_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_ISL_MAX_OPS, raising=False)
    assert default_isl_max_ops() == DEFAULT_ISL_MAX_OPS
    assert default_isl_max_ops() > 0

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "0")
    assert default_isl_max_ops() == 0

    monkeypatch.setenv(ENV_ISL_MAX_OPS, " 42000 ")
    assert default_isl_max_ops() == 42_000

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "")
    assert default_isl_max_ops() == DEFAULT_ISL_MAX_OPS

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "-5")
    with pytest.raises(ValueError, match=ENV_ISL_MAX_OPS):
        default_isl_max_ops()

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "not-an-int")
    with pytest.raises(ValueError, match=ENV_ISL_MAX_OPS):
        default_isl_max_ops()


def test_lazy_import_preserved_for_quota_exports() -> None:
    probe = """import sys
import loopty
assert "islpy" not in sys.modules
assert "loopy" not in sys.modules
from loopty import IslQuotaExceeded, default_isl_max_ops, isl_quota
assert default_isl_max_ops() > 0
assert issubclass(IslQuotaExceeded, RuntimeError)
assert callable(isl_quota)
assert "islpy" not in sys.modules
assert "loopy" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_tiny_quota_aborts_fast_with_actionable_message_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_ISL_MAX_OPS, "50")
    ctx = isl.Context()
    cube, holes = _moderate_set_pair(ctx)

    t0 = time.perf_counter()
    with pytest.raises(IslQuotaExceeded) as exc_info:
        with isl_quota(ctx, label="dependence check", objects=(cube, holes)):
            cube.subtract(holes)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.1, f"tiny quota took {elapsed:.3f}s (expected < 0.1s)"
    exc = exc_info.value
    msg = str(exc)
    assert exc.max_ops == 50
    assert exc.label == "dependence check"
    assert "50" in msg
    assert "dependence check" in msg
    assert "dims=6" in msg
    assert "disjuncts=" in msg
    assert QUOTA_FIX_HINT in msg
    assert "LOOPTY_ISL_MAX_OPS" in msg

    # Prior quota (0) restored and ctx stays completely usable afterward.
    assert ctx.get_max_operations() == 0
    simple = isl.Set.read_from_str(ctx, "{ [i] : 0 <= i < 8 }")
    sub = isl.Set.read_from_str(ctx, "{ [i] : 0 <= i < 3 }")
    rem = simple.subtract(sub)
    assert not rem.is_empty()
    assert rem.count_val().to_python() == 5


def test_zero_quota_disables_limit_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_ISL_MAX_OPS, "0")
    ctx = isl.Context()
    cube, holes = _moderate_set_pair(ctx)

    with isl_quota(ctx, label="disabled-check", objects=(cube, holes)) as limit:
        assert limit == 0
        diff = cube.subtract(holes)
        assert not diff.is_empty()
    assert ctx.get_max_operations() == 0

    # Explicit max_ops=0 temporarily disables an outer active quota and restores it.
    with isl_quota(ctx, max_ops=50, label="outer"):
        assert ctx.get_max_operations() == 50
        with isl_quota(ctx, max_ops=0, label="inner-unlimited") as inner_limit:
            assert inner_limit == 0
            assert ctx.get_max_operations() == 0
            assert not cube.subtract(holes).is_empty()
        assert ctx.get_max_operations() == 50
    assert ctx.get_max_operations() == 0


def test_nested_quota_restores_outer_and_ignores_non_quota_isl_errors() -> None:
    ctx = isl.Context()
    cube, holes = _moderate_set_pair(ctx)

    with isl_quota(ctx, max_ops=500_000, label="outer"):
        assert ctx.get_max_operations() == 500_000
        with pytest.raises(IslQuotaExceeded) as exc_info:
            with isl_quota(ctx, max_ops=50, label="inner", objects=(cube, holes)):
                cube.subtract(holes)
        assert exc_info.value.max_ops == 50
        assert exc_info.value.label == "inner"
        assert ctx.get_max_operations() == 500_000

        # Outer context remains usable after inner quota exhaustion.
        s = isl.Set.read_from_str(ctx, "{ [i] : 0 <= i < 4 }")
        assert s.count_val().to_python() == 4

        # Non-quota isl.Error (e.g. syntax error) is re-raised untouched.
        with pytest.raises(isl.Error):
            isl.Set.read_from_str(ctx, "not a valid isl set")

    assert ctx.get_max_operations() == 0


def test_oracle_returns_unproved_on_quota_exceeded_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = isl.DEFAULT_CONTEXT
    cube, holes = _moderate_set_pair(ctx)

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "50")

    # 1. is_subset / IslOracle.decide(Subset)
    t0 = time.perf_counter()
    verdict = is_subset(cube, holes)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.1, f"oracle.is_subset took {elapsed:.3f}s (expected < 0.1s)"
    assert not verdict
    assert verdict.ok is False
    assert verdict.unproved is True
    assert verdict.status == "UNPROVED"
    assert verdict.witness is None
    assert verdict.reason.startswith("isl_quota_exceeded:")
    assert "50" in verdict.reason
    assert QUOTA_FIX_HINT in verdict.reason

    # 2. IslOracle.decide(Subset(...))
    v_decide = IslOracle.decide(Subset(cube, holes, description="cube in holes"))
    assert v_decide.ok is False
    assert v_decide.unproved is True
    assert v_decide.status == "UNPROVED"
    assert v_decide.reason.startswith("isl_quota_exceeded:")

    # 3. IslOracle().establish(fact) declines as ASSUMED/UNPROVED, never REFUTED
    fact = Fact(
        id="quota-subset",
        kind="in-bounds",
        statement="cube is subset of holes",
        term=Subset(cube, holes, description="cube is in holes"),
    )
    res_fact = IslOracle().establish(fact)
    assert res_fact is not None
    assert res_fact.status is Status.ASSUMED
    assert res_fact.provenance["unproved"] is True
    assert res_fact.provenance["quota_exceeded"] is True
    assert res_fact.provenance["reason"].startswith("isl_quota_exceeded:")
    assert QUOTA_FIX_HINT in res_fact.provenance["reason"]
    declined = decline_lines(res_fact)
    assert declined and any("isl_quota_exceeded:" in line for line in declined)

    # 4. Monotone check also fails fast with UNPROVED
    dep_parts = [
        f"[i0,i1,i2,i3] -> [j0,j1,j2,j3] : 0 <= i0,i1,i2,i3 < n "
        f"and j0 = i0 + 1 and j1 = i1 + {k % 3} and j2 = i2 and j3 = i3 "
        f"and {k * 2} <= i0 <= {k * 2 + 5}"
        for k in range(6)
    ]
    deps = isl.Map("[n] -> { " + "; ".join(dep_parts) + " }")
    sched = isl.Map("[n] -> { [i0,i1,i2,i3] -> [i0,i1,i2,i3] }")
    v_mono = is_monotone(sched, deps)
    assert v_mono.ok is False
    assert v_mono.unproved is True
    assert v_mono.status == "UNPROVED"
    assert v_mono.reason.startswith("isl_quota_exceeded:")
    v_mono_q = decide(Monotone(sched, deps))
    assert v_mono_q.unproved is True

    # 5. Context recovers cleanly once quota is restored to default.
    monkeypatch.delenv(ENV_ISL_MAX_OPS, raising=False)
    assert ctx.get_max_operations() == 0
    ok_verdict = is_subset(
        isl.Set("{ [i] : 0 <= i < 4 }"), isl.Set("{ [i] : 0 <= i < 8 }")
    )
    assert ok_verdict.ok is True
    assert ok_verdict.unproved is False
    ok_fact = IslOracle().establish(
        Fact(
            id="after-recovery",
            kind="empty",
            statement="empty set",
            term=Empty(isl.Set("{ [i] : 1 = 0 }")),
        )
    )
    assert ok_fact.status is Status.DECIDED


def test_domain_helpers_raise_isl_quota_exceeded_and_recover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = isl.DEFAULT_CONTEXT
    cube, holes = _moderate_set_pair(ctx)

    monkeypatch.setenv(ENV_ISL_MAX_OPS, "50")
    t0 = time.perf_counter()
    with pytest.raises(IslQuotaExceeded) as exc_info:
        same_points(cube, holes)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.1, f"domain.same_points took {elapsed:.3f}s (expected < 0.1s)"
    assert "domain.same_points" in str(exc_info.value)
    assert QUOTA_FIX_HINT in str(exc_info.value)

    # Recovery on default context: normal domain operations succeed afterward.
    monkeypatch.delenv(ENV_ISL_MAX_OPS, raising=False)
    assert ctx.get_max_operations() == 0
    tri = declare_domain(lambda: Where[i: loopty.Fin[n], j: loopty.Fin[n], j < i])  # noqa: F821
    assert tri.rows_are_intervals() is True
    eq, witness = same_points(
        isl.Set("{ [i] : 0 <= i < 4 }"), isl.Set("{ [i] : 0 <= i < 4 }")
    )
    assert eq is True
    assert witness is None


def test_default_quota_aborts_exponential_blowup_quickly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_ISL_MAX_OPS, raising=False)
    ctx = isl.Context()
    cube, holes = _hard_complement_pair(ctx, n_holes=18)

    t0 = time.perf_counter()
    with pytest.raises(IslQuotaExceeded) as exc_info:
        with isl_quota(ctx, label="exponential-blowup", objects=(cube, holes)):
            cube.subtract(holes)
    elapsed = time.perf_counter() - t0

    assert exc_info.value.max_ops == DEFAULT_ISL_MAX_OPS
    assert elapsed < 10.0, f"default quota blowup abort took {elapsed:.2f}s"
    assert ctx.get_max_operations() == 0
    # Context recovers cleanly after hitting the default quota.
    recovered = isl.Set.read_from_str(ctx, "{ [i] : 0 <= i < 5 }")
    assert recovered.count_val().to_python() == 5


def test_real_schedule_passes_with_default_quota_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_ISL_MAX_OPS, raising=False)
    assert default_isl_max_ops() > 0

    @kernel
    def matvec(
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[m], Real],  # noqa: F821
    ) -> None:
        for i in y.dom:
            for j in x.dom:
                y[i] += a[i, j] * x[j]

    sched = Schedule(matvec).split(matvec.i, 4).parallel(matvec.i.outer)
    assert sched.buildable[0], sched.buildable[1]
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not [f for f in sched.facts() if f.provenance.get("quota_exceeded")]


def test_schedule_bijective_quota_exceeded_is_undecided_not_refuted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#958: quota-refused bijective schedule step is undecided, not refuted."""
    from loopty import IllegalCast
    from loopty.verify.decided import Cause, Outcome
    from loopty.verify.isl_fastpaths import ENV_ISL_FASTPATHS
    from loopty.verify.oracle import clear_oracle_fastpath_cache

    @kernel
    def matvec(
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[m], Real],  # noqa: F821
    ) -> None:
        for i in y.dom:
            for j in x.dom:
                y[i] += a[i, j] * x[j]

    sched = Schedule(matvec)
    clear_oracle_fastpath_cache()
    monkeypatch.setenv(ENV_ISL_MAX_OPS, "1")
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")

    with pytest.raises(IllegalCast) as exc_info:
        sched.split(matvec.i, 4)

    exc = exc_info.value
    msg = str(exc)
    assert exc.fact is not None
    assert exc.fact.kind == "bijective"
    assert exc.fact.status is Status.ASSUMED
    assert exc.fact.status is not Status.REFUTED
    assert exc.fact.outcome is Outcome.UNDECIDED
    assert exc.fact.undecided is not None
    assert exc.fact.undecided.cause is Cause.TIME_LIMIT
    assert exc.fact.provenance["unproved"] is True
    assert exc.fact.provenance["quota_exceeded"] is True
    assert "not a bijection" not in msg
    assert "quota" in msg.lower()
    assert ENV_ISL_MAX_OPS in msg
    assert QUOTA_FIX_HINT in msg


def test_schedule_monotone_quota_exceeded_is_undecided_not_refuted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for #958: monotone quota refusal is undecided, not refuted."""
    from loopty import IllegalCast
    from loopty.verify import oracle as isl_oracle
    from loopty.verify.decided import Cause, Outcome
    from loopty.verify.isl_quota import IslQuotaExceeded

    @kernel
    def scan_2d(
        x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in x.dom:
            for j in x.dom[i]:
                if i > 0:
                    x[i, j] = x[i - 1, j] + 1.0

    sched = Schedule(scan_2d)

    def _quota_monotone(*_args, **_kwargs):
        exc = IslQuotaExceeded(max_ops=5, label="oracle.is_monotone")
        return isl_oracle._unproved_verdict(exc)

    monkeypatch.setattr(isl_oracle, "is_monotone", _quota_monotone)

    with pytest.raises(IllegalCast) as exc_info:
        sched.interchange(scan_2d.j, scan_2d.i)

    exc = exc_info.value
    msg = str(exc)
    assert exc.fact is not None
    assert exc.fact.kind == "monotone"
    assert exc.fact.status is Status.ASSUMED
    assert exc.fact.status is not Status.REFUTED
    assert exc.fact.outcome is Outcome.UNDECIDED
    assert exc.fact.undecided is not None
    assert exc.fact.undecided.cause is Cause.TIME_LIMIT
    assert exc.fact.provenance["unproved"] is True
    assert exc.fact.provenance["quota_exceeded"] is True
    assert ENV_ISL_MAX_OPS in msg
    assert QUOTA_FIX_HINT in msg
