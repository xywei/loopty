"""Soundness S2: Claim vs DecidedFact, never-silent undecided, Schedule.waive (#748)."""
# ruff: noqa: F821 - symbolic kernel dimensions

from __future__ import annotations

import dataclasses
import gc
import re
import subprocess
import sys
import warnings
from pathlib import Path

import islpy as isl
import numpy as np
import pytest
from lanky.ledger import Fact, Status

from loopty import Arr, DType, Fin, Schedule, decided_facts, dims, facts_for, kernel
from loopty.backends.executor import emit_code
from loopty.backends.lir_emitters import LIRTargetAdapter
from loopty.backends.native_c import find_c_compiler
from loopty.schedule.certificate import certify
from loopty.verify import decided, obligations, oracle, typing
from loopty.verify.decided import (
    ENV_STRICT,
    ENV_STRICT_SOUNDNESS,
    Cause,
    Claim,
    DecidedFact,
    Outcome,
    UndecidedBuild,
    UndecidedFact,
    as_decided,
    basis_of,
    check_basis,
    known_facts,
    require_decided,
    strict,
    strict_mode,
    waive,
)
from loopty.verify.oracle import Empty, settle
from loopty.verify.proof_gate import proof_gate

n, m = dims("n m")
F = np.float64


@pytest.fixture(autouse=True)
def _clean_soundness_state(monkeypatch):
    """Isolate warning deduplication, content cache, and strict env toggles."""
    monkeypatch.setattr(decided, "_SAID", set())
    monkeypatch.setattr(decided, "_KNOWN", {})
    monkeypatch.delenv(ENV_STRICT, raising=False)
    monkeypatch.delenv(ENV_STRICT_SOUNDNESS, raising=False)


@kernel
def scaled(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    for i in y.dom:
        y[i] = 2.0 * x[i]


@kernel
def defined_temp(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    t: Arr[Fin[n], F]
    for i in y.dom:
        t[i] = x[i]
        y[i] = t[i]


@kernel
def scattered(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    t: Arr[Fin[n], F]
    for i in x.dom:
        t[idx[i]] = x[i]
    for i in y.dom:
        y[i] = t[i]


@kernel
def gathered(idx: Arr[Fin[n], np.int64], x: Arr[Fin[m], F], y: Arr[Fin[n], F]):
    for i in y.dom:
        y[i] = x[idx[i]]


SCATTERED_DEF = "definedness:scattered:t"
GATHERED_READ = "in-bounds:gathered:S0:read:x[idx[i]]"


# {{{ 1. Claim vs DecidedFact separation across build / schedule / certificate gates


def test_claim_rejected_across_all_gating_apis():
    claims = facts_for(scaled.term)
    assert claims and all(type(c) is Claim for c in claims)
    raw_fact = claims[0].row
    assert type(raw_fact) is Fact

    with pytest.raises(TypeError, match="no status until it is decided"):
        _ = claims[0].status
    with pytest.raises(TypeError, match="DecidedFact is needed"):
        require_decided(claims)
    with pytest.raises(TypeError, match="DecidedFact is needed"):
        require_decided([raw_fact])
    with pytest.raises(TypeError, match="DecidedFact is needed"):
        typing.refuted_text(claims)
    with pytest.raises(TypeError, match="DecidedFact is needed"):
        typing.refuted_text([raw_fact])
    with pytest.raises(TypeError, match="DecidedFact is needed"):
        proof_gate(Schedule(scaled), claims)
    with pytest.raises(TypeError, match="DecidedFact is needed"):
        proof_gate(Schedule(scaled), [raw_fact])

    class _ClaimSchedule:
        def facts(self):
            return tuple(claims)

    with pytest.raises(TypeError, match="DecidedFact is needed"):
        proof_gate(_ClaimSchedule(), [])
    with pytest.raises(TypeError, match="cannot be coerced to DecidedFact"):
        as_decided(claims[0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is a Claim"):
        basis_of(claims[0])
    with pytest.raises(TypeError, match="is a Claim"):
        certify(claims[0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="name of a fact"):
        Schedule(scattered).waive(claims[0], reason="nope")  # type: ignore[arg-type]

    # Decided facts are accepted cleanly everywhere.
    facts = decided_facts(scaled.term)
    assert facts and all(isinstance(f, DecidedFact) for f in facts)
    assert require_decided(facts) == facts
    assert typing.refuted_text(facts) == ""
    reason, _weakest, gated = proof_gate(Schedule(scaled), facts)
    assert reason is None
    assert all(isinstance(f, DecidedFact) for f in gated)
    assert all(isinstance(f, DecidedFact) for f in Schedule(scaled).facts())


def test_type_checker_rejects_claims_and_raw_facts_at_gates():
    pytest.importorskip("mypy")
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            "--warn-unused-ignores",
            "--cache-dir=/dev/null",
            "tests/data/claims_are_not_facts.py",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# }}}


# {{{ 2. Never swallow oracle / cache exceptions: structured UNDECIDED reasons


def test_planted_oracle_exception_has_structured_reason(monkeypatch):
    def boom(self, fact):
        raise ValueError("planted-oracle-crash")

    monkeypatch.setattr(oracle.IslOracle, "establish", boom)
    (fact,) = [f for f in decided_facts(defined_temp.term) if f.kind == "definedness"]
    assert fact.outcome is Outcome.UNDECIDED
    assert fact.undecided is not None
    assert fact.undecided.cause is Cause.EXCEPTION
    assert fact.undecided.code == "exception"
    assert fact.undecided.exception_type == "ValueError"
    assert fact.undecided.exception_message == "planted-oracle-crash"
    assert fact.undecided.detail == "ValueError: planted-oracle-crash"
    assert fact.provenance["exception_type"] == "ValueError"
    assert fact.provenance["exception_message"] == "planted-oracle-crash"


def test_planted_time_limit_non_affine_and_no_solver_reasons():
    from loopty.verify.isl_quota import isl_quota

    # Time limit
    claim = next(c for c in facts_for(scaled.term) if c.kind == "in-bounds")
    hard = isl.Set(
        "[n] -> { [a, b, c, d] : exists e, f, g : 3a + 5b + 7e = n and "
        "11c + 13f - 17d = 2n and 0 <= a, b, c, d <= n and 5g + a = 3d + f }"
    )
    row = dataclasses.replace(claim.row, term=Empty(hard, "hard presburger"))
    with isl_quota(max_ops=1):
        timed_out = settle(Claim(row))
    assert timed_out.outcome is Outcome.UNDECIDED
    assert timed_out.undecided is not None
    assert timed_out.undecided.cause is Cause.TIME_LIMIT
    assert timed_out.undecided.code == "time_limit"
    assert timed_out.undecided.exception_type is None

    # Non-affine
    (non_affine,) = [
        f for f in decided_facts(scattered.term) if f.kind == "definedness"
    ]
    assert non_affine.outcome is Outcome.UNDECIDED
    assert non_affine.undecided is not None
    assert non_affine.undecided.cause is Cause.NOT_AFFINE
    assert non_affine.undecided.code == "not_affine"

    # No solver
    unsolved = settle(Fact(id="custom:q", kind="custom", statement="q", term="opaque"))
    assert unsolved.outcome is Outcome.UNDECIDED
    assert unsolved.undecided is not None
    assert unsolved.undecided.cause is Cause.NO_SOLVER
    assert unsolved.undecided.code == "no_solver"

    # Too hard (term=None, no explicit cause)
    too_hard = settle(Fact(id="custom:h", kind="custom", statement="h", term=None))
    assert too_hard.outcome is Outcome.UNDECIDED
    assert too_hard.undecided is not None
    assert too_hard.undecided.cause is Cause.TOO_HARD
    assert too_hard.undecided.code == "too_hard"


def test_prove_records_exception_cause_never_silently_assumed(monkeypatch):
    class _BrokenKernelOracle:
        name = "broken-kernel"

        def trust_class(self) -> str:
            return "kernel"

        def can_establish(self, fact) -> bool:
            return True

        def establish(self, fact):
            raise RuntimeError("kernel-crashed")

    from lanky import plugins

    monkeypatch.setattr(
        plugins.registry, "sorted_oracles", lambda: [_BrokenKernelOracle()]
    )
    monkeypatch.setattr(plugins, "oracle_availability", lambda _o: (True, ""))
    raw = Fact(id="k:1", kind="ordering", statement="ordered", status=Status.ASSUMED)
    after = as_decided(obligations.prove(raw))
    assert after.outcome is Outcome.UNDECIDED
    assert after.undecided is not None
    assert after.undecided.cause is Cause.EXCEPTION
    assert after.undecided.exception_type == "RuntimeError"
    assert after.undecided.exception_message == "kernel-crashed"


def test_corrupt_isl_disk_cache_entry_is_discarded_and_redecided(tmp_path, monkeypatch):
    from loopty.backends import disk_cache

    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    disk_cache.clear_disk_cache()

    # Use a canonical multi-constraint Presburger set that reaches ISL tier 4.
    a_set = isl.Set(
        "[n] -> { [a, b, c] : 7c = n - 3a - 5b and a >= 0 and b >= 0 "
        "and 7 - 6n - 3a <= 5b <= n - 3a }"
    )
    oracle.clear_oracle_fastpath_cache()
    key = oracle._disk_isl_key("empty", a_set)
    assert key is not None
    shard_dir = tmp_path / "isl_verdicts" / key[:2]
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Plant a corrupt cache entry with invalid JSON.
    (shard_dir / f"{key}.json").write_text("{corrupt-json", encoding="utf-8")
    assert disk_cache.get_isl_verdict(key) is None

    # Speed cache must discard the corrupt entry and re-decide cleanly.
    assert oracle.is_empty(a_set) is False
    # Subsequent lookup now sees the valid re-decided entry.
    hit = disk_cache.get_isl_verdict(key)
    assert hit is not None and hit["ok"] is False


# }}}


# {{{ 3. Content-keyed fact cache


def _shifted(delta: int):
    @kernel
    def shifted(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        for i in y.dom:
            if i + delta < n:
                y[i] = x[i + delta]

    return shifted


def test_content_keyed_cache_survives_reallocation_and_invalidates(monkeypatch):
    k1 = _shifted(3)
    id1 = id(k1.term)
    f1 = known_facts(k1.term)
    del k1
    gc.collect()

    # Distinct object with identical content hits the cache regardless of id().
    k2 = _shifted(3)
    assert known_facts(k2.term) is f1

    # Different content invalidates even if memory addresses recycle.
    k3 = _shifted(4)
    f3 = known_facts(k3.term)
    assert f3 is not f1
    assert any("x[i + 4]" in f.statement for f in f3)

    # Different checker version invalidates.
    monkeypatch.setattr(decided, "_FACT_CACHE_VERSION", decided._FACT_CACHE_VERSION + 1)
    assert known_facts(k2.term) is not f1
    _ = id1


# }}}


# {{{ 4. Never-silent undecided reporting, strict toggles, and Schedule.waive()


def test_strict_soundness_env_and_schedule_toggles(monkeypatch):
    assert not strict_mode()
    monkeypatch.setenv(ENV_STRICT_SOUNDNESS, "1")
    assert strict_mode()

    with pytest.raises(UndecidedBuild, match=SCATTERED_DEF):
        Schedule(scattered).compiled()
    with pytest.raises(UndecidedBuild, match=re.escape(GATHERED_READ)):
        emit_code(gathered)

    monkeypatch.delenv(ENV_STRICT_SOUNDNESS)
    assert not strict_mode()

    # Schedule-level strict_soundness=True refuses without ambient env var.
    with pytest.raises(UndecidedBuild, match=SCATTERED_DEF):
        Schedule(scattered, strict_soundness=True).compiled()
    with pytest.raises(UndecidedBuild, match=SCATTERED_DEF):
        Schedule(scattered).strict_soundness().compiled()
    with pytest.raises(UndecidedBuild, match=SCATTERED_DEF):
        Schedule(scattered).compiled(strict_soundness=True)
    with pytest.raises(UndecidedBuild, match=re.escape(GATHERED_READ)):
        emit_code(Schedule(gathered), strict_soundness=True)

    # Default 0.16.x warns once with source line.
    with pytest.warns(UndecidedFact) as caught:
        Schedule(scattered).compiled()
        Schedule(scattered).compiled()
    assert len(caught) == 1
    msg = str(caught[0].message)
    assert SCATTERED_DEF in msg and "test_soundness_s2.py:" in msg


def test_schedule_waive_records_in_report_and_survives_retarget():
    base = Schedule(scattered, strict_soundness=True)
    with pytest.raises(UndecidedBuild, match=SCATTERED_DEF):
        base.compiled()

    waived_sched = base.waive(
        SCATTERED_DEF, reason="idx is a caller-checked permutation"
    )
    # Immutable: base is unchanged.
    assert not base.waivers
    assert waived_sched.waivers == {
        SCATTERED_DEF: "idx is a caller-checked permutation"
    }

    # Compiled call succeeds in strict mode and records the waiver in its basis report.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        call = waived_sched.compiled()
        code = emit_code(waived_sched)
    assert code
    assert not call.basis.open
    assert len(call.basis.waived) == 1
    assert call.basis.waived[0][0].id == SCATTERED_DEF
    assert call.basis.waived[0][1] == "idx is a caller-checked permutation"
    assert "waived: idx is a caller-checked permutation" in str(call.basis)

    # Retarget preserves both waivers and strict_soundness.
    retargeted = waived_sched.retarget("c")
    assert retargeted.waivers == {SCATTERED_DEF: "idx is a caller-checked permutation"}
    assert not basis_of(retargeted, checked_by_calls=True).open

    # Wrong waiver name still refuses.
    wrong = base.waive("definedness:other:t", reason="wrong name")
    with pytest.raises(UndecidedBuild, match=SCATTERED_DEF):
        wrong.compiled()

    # Empty name / reason rejected.
    with pytest.raises(TypeError, match="name of a fact"):
        base.waive("", reason="reason")
    with pytest.raises(ValueError, match="needs a reason"):
        base.waive(SCATTERED_DEF, reason="   ")


def test_schedule_waive_works_with_generic_specialization():
    R = DType("R", default=np.float64)

    @kernel
    def moved(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], R], y: Arr[Fin[n], R]):
        t: Arr[Fin[n], R]
        for i in x.dom:
            t[idx[i]] = x[i]
        for i in y.dom:
            y[i] = t[i]

    sched = Schedule(moved, strict_soundness=True).waive(
        "definedness:moved__R_float64:t",
        reason="idx is a permutation",
    )
    call = sched.compiled()
    y = np.zeros(2)
    call(idx=np.array([1, 0]), x=np.array([3.0, 4.0]), y=y)
    assert y.tolist() == [4.0, 3.0]
    assert "waived: idx is a permutation" in str(call.basis)


def test_schedule_waive_persists_across_native_c_disk_cache(tmp_path, monkeypatch):
    if find_c_compiler() is None:
        pytest.skip("no C compiler")
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)

    with strict():
        built = gathered.compile_c(
            lambda s: s.waive(GATHERED_READ, reason="idx bounded by caller")
        )
    assert not built.basis.open
    assert "waived: idx bounded by caller" in str(built.basis)

    # Simulate a later process loading the same schedule-waived kept kernel.
    monkeypatch.setattr(decided, "_SAID", set())
    with strict():
        loaded = gathered.compile_c(
            lambda s: s.waive(GATHERED_READ, reason="idx bounded by caller")
        )
    assert loaded.startup.startswith("loaded")
    assert not loaded.basis.open
    assert "waived: idx bounded by caller" in str(loaded.basis)

    # An unwaived build in strict mode must still be refused.
    with strict(), pytest.raises(UndecidedBuild, match=re.escape(GATHERED_READ)):
        gathered.compile_c()


def test_lir_target_adapter_checks_basis_and_honors_waive():
    adapter = LIRTargetAdapter("opencl")
    with strict(), pytest.raises(UndecidedBuild, match=re.escape(GATHERED_READ)):
        adapter.compile_schedule(Schedule(gathered))
    with strict():
        src = adapter.compile_schedule(
            Schedule(gathered).waive(GATHERED_READ, reason="idx bounded by caller")
        )
    assert src
    assert check_basis(Schedule(scaled), checked_by_calls=False).open == ()
    with waive(GATHERED_READ, reason="ambient waiver"):
        assert not basis_of(gathered).open


# }}}
