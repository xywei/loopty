"""Claims, decided facts, and the undecided facts a build rests on (#748)."""
# ruff: noqa: F821 - the arrays a body declares

from __future__ import annotations

import dataclasses
import gc
import subprocess
import sys
import warnings
from pathlib import Path

import islpy as isl
import numpy as np
import pytest
from lanky.ledger import Fact, Status

from loopty import Arr, Fin, Schedule, decided_facts, dims, facts_for, kernel
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.ir import flow
from loopty.verify import decided, oracle, typing
from loopty.verify.decided import (
    Cause,
    Claim,
    DecidedFact,
    Outcome,
    UndecidedBuild,
    UndecidedFact,
    basis_of,
    known_facts,
    require_decided,
    strict,
    waive,
)
from loopty.verify.oracle import Empty, settle

n, m = dims("n m")
F = np.float64


@pytest.fixture(autouse=True)
def _nothing_said(monkeypatch):
    """Each test sees the warnings and the facts of a fresh process."""
    monkeypatch.setattr(decided, "_SAID", set())
    monkeypatch.setattr(decided, "_KNOWN", {})
    monkeypatch.delenv(decided.ENV_STRICT, raising=False)


@kernel
def scaled(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    for i in y.dom:
        y[i] = 2.0 * x[i]


@kernel(non_polyhedral=True)
def gathered(idx: Arr[Fin[n], np.int64], x: Arr[Fin[m], F], y: Arr[Fin[n], F]):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def scattered(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    t: Arr[Fin[n], F]
    for i in x.dom:
        t[idx[i]] = x[i]
    for i in y.dom:
        y[i] = t[i]


T = "definedness:scattered:t"
X = "in-bounds:gathered:S0:read:x[idx[i]]"


def one(term, kind):
    (fact,) = [fact for fact in decided_facts(term) if fact.kind == kind]
    return fact


# {{{ a claim is not a decided fact


def test_a_claim_has_no_status():
    claims = facts_for(scaled.term)
    assert claims and all(type(claim) is Claim for claim in claims)
    with pytest.raises(TypeError, match=r"no status until it is decided.*settle"):
        claims[0].status  # noqa: B018
    with pytest.raises(TypeError, match="no status"):
        getattr(claims[0], "status", None)


def test_the_gates_take_decided_facts_only():
    from loopty.verify.proof_gate import proof_gate

    claims = facts_for(scaled.term)
    facts = decided_facts(scaled.term)
    assert require_decided(facts) == facts
    assert typing.refuted_text(facts) == ""
    with pytest.raises(TypeError, match="is a Claim, and a DecidedFact is needed"):
        require_decided(claims)
    with pytest.raises(TypeError, match="is a Claim, and a DecidedFact is needed"):
        typing.refuted_text(claims)
    with pytest.raises(TypeError, match="no status until it is decided"):
        proof_gate(Schedule(scaled), claims)
    with pytest.raises(TypeError, match="is a Fact, and a DecidedFact is needed"):
        require_decided([claims[0].row])


def test_a_type_checker_refuses_a_claim_at_a_gate():
    pytest.importorskip("mypy")
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [
            sys.executable, "-m", "mypy", "--follow-imports=silent",
            "--ignore-missing-imports", "--warn-unused-ignores",
            "--cache-dir=/dev/null", "tests/data/claims_are_not_facts.py",
        ],
        cwd=root, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


# }}}


# {{{ undecided is never silent


def test_an_exception_of_the_oracle_is_an_undecided_fact(monkeypatch):
    def broken(self, fact):
        raise RuntimeError("planted")

    monkeypatch.setattr(oracle.IslOracle, "establish", broken)
    fact = one(scattered_defined.term, "definedness")
    assert fact.outcome is Outcome.UNDECIDED
    assert fact.undecided.cause is Cause.EXCEPTION
    assert fact.undecided.detail == "RuntimeError: planted"
    with pytest.warns(UndecidedFact, match="an exception: RuntimeError: planted"):
        Schedule(scattered_defined).compiled()


def test_an_exception_while_a_claim_is_stated_is_an_undecided_fact(monkeypatch):
    from loopty.verify import obligations

    def broken(*_args, **_kwargs):
        raise isl.Error("planted")

    monkeypatch.setattr(obligations, "written_before", broken)
    fact = one(scattered_defined.term, "definedness")
    assert fact.undecided.cause is Cause.EXCEPTION
    assert "Error: planted" in fact.undecided.detail


def test_an_exception_of_every_claim_is_an_undecided_fact(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("planted")

    monkeypatch.setattr(typing, "facts_for", broken)
    (fact,) = basis_of(scaled.term, checked_by_calls=True).open
    assert fact.undecided.cause is Cause.EXCEPTION
    assert "planted" in fact.undecided.detail


def test_a_time_limit_is_an_undecided_fact():
    from loopty.verify.isl_quota import isl_quota

    claim = next(c for c in facts_for(scaled.term) if c.kind == "in-bounds")
    hard = isl.Set(
        "[n] -> { [a, b, c, d] : exists e, f, g : 3a + 5b + 7e = n and "
        "11c + 13f - 17d = 2n and 0 <= a, b, c, d <= n and 5g + a = 3d + f }"
    )
    row = dataclasses.replace(claim.row, term=Empty(hard, "a hard question"))
    with isl_quota(max_ops=1):
        fact = settle(Claim(row))
    assert fact.outcome is Outcome.UNDECIDED
    assert fact.undecided.cause is Cause.TIME_LIMIT


def test_a_claim_that_is_not_affine_is_an_undecided_fact():
    fact = one(scattered.term, "definedness")
    assert fact.outcome is Outcome.UNDECIDED
    assert fact.undecided.cause is Cause.NOT_AFFINE
    assert "subscript of t is not quasi-affine" in fact.undecided.detail
    read = next(f for f in decided_facts(gathered.term) if f.id == X)
    assert read.undecided.cause is Cause.NOT_AFFINE


def test_a_question_nobody_is_asked_is_undecided():
    row = Fact(id="a:b", kind="a", statement="b", term="not for isl")
    assert settle(row).undecided.cause is Cause.NO_SOLVER


def test_a_decided_fact_gives_no_reason():
    for fact in decided_facts(scaled.term):
        assert fact.outcome is Outcome.PROVED
        assert fact.undecided is None


# }}}


# {{{ the facts are kept by content


def _made(factor):
    @kernel
    def made(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        for i in y.dom:
            if i + factor < n:
                y[i] = x[i + factor]

    return made


def test_equal_terms_share_their_facts():
    first, second = _made(1), _made(1)
    assert first.term is not second.term
    assert known_facts(first.term) is known_facts(second.term)
    assert known_facts(_made(2).term) is not known_facts(first.term)


def test_a_kernel_at_an_old_address_gets_its_own_facts():
    from loopty.derive.predicates import _isl_facts_checked

    for factor in range(1, 30):
        made = _made(factor)
        said = " ".join(fact.statement for fact in _isl_facts_checked(made))
        assert f"x[i + {factor}]" in said
        del made
        gc.collect()


def test_an_exception_is_not_kept(monkeypatch):
    def broken(self, fact):
        raise RuntimeError("planted")

    with monkeypatch.context() as planted:
        planted.setattr(oracle.IslOracle, "establish", broken)
        assert basis_of(scaled).open
    assert not basis_of(scaled).open


def test_a_new_library_fact_is_asked_again(monkeypatch):
    from loopty.ir import library

    before = known_facts(scaled.term)
    monkeypatch.setattr(library, "_VERSION", [library._VERSION[0] + 1])
    assert known_facts(scaled.term) is not before


# }}}


# {{{ what a build rests on


def test_a_build_warns_once_with_the_source_line():
    with pytest.warns(UndecidedFact) as said:
        call = Schedule(scattered).compiled()
        Schedule(scattered).compiled()
        emit_code(scattered)
    (one_warning,) = [w for w in said if issubclass(w.category, UndecidedFact)]
    text = str(one_warning.message)
    assert T in text and "test_undecided_facts.py:" in text
    assert "not affine" in text and "0.17" in text
    assert one_warning.filename == __file__
    assert [fact.id for fact in call.basis.open] == [T]
    y = np.zeros(3)
    call(idx=np.array([2, 0, 1]), x=np.arange(3.0), y=y)
    assert y.tolist() == [1.0, 2.0, 0.0]


def test_a_build_on_proved_facts_says_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings(
            "ignore",
            message="'GCCToolchain.copy' is deprecated",
            category=DeprecationWarning,
        )
        call = Schedule(scaled).compiled()
        emit_code(scaled)
    assert str(call.basis) == "scaled rests on proved facts"


def test_an_access_a_call_checks_is_information_to_the_call():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings(
            "ignore",
            message="'GCCToolchain.copy' is deprecated",
            category=DeprecationWarning,
        )
        call = Schedule(gathered).compiled()
    with pytest.raises(IndexError):
        call(idx=np.array([7]), x=np.zeros(3), y=np.zeros(1))
    with pytest.warns(UndecidedFact, match="gathered is built on a fact"):
        emit_code(gathered)


def test_what_a_schedule_assumes_is_given():
    @kernel
    def first(y: Arr[Fin[n], F]):
        y[0] = 1.0
        for i in y.dom:
            y[i] = 2.0

    (fact,) = basis_of(Schedule(first)).open
    assert fact.outcome is Outcome.REFUTED
    with strict():
        emit_code(Schedule(first).assume(first.n >= 1))


def test_strict_mode_refuses_until_the_fact_is_waived(monkeypatch):
    with strict(), pytest.raises(UndecidedBuild, match=T) as refused:
        Schedule(scattered).compiled()
    assert [fact.id for fact in refused.value.basis.open] == [T]
    monkeypatch.setenv(decided.ENV_STRICT, "1")
    with pytest.raises(UndecidedBuild, match="test_undecided_facts.py:"):
        emit_code(scattered)
    with pytest.raises(UndecidedBuild):
        LoopyExecutor().run(
            scattered, idx=np.array([0]), x=np.ones(1), y=np.zeros(1)
        )
    with waive("definedness:another:t", reason="another kernel"):
        with pytest.raises(UndecidedBuild):
            Schedule(scattered).compiled()
    with waive(T, reason="idx is a permutation"):
        call = Schedule(scattered).compiled()
        emit_code(scattered)
    assert not call.basis.open
    assert "waived: idx is a permutation" in str(call.basis)
    with strict(False):
        with pytest.warns(UndecidedFact):
            Schedule(scattered).compiled()


def test_code_kept_from_a_plain_build_is_refused_in_strict_mode():
    with pytest.warns(UndecidedFact):
        emit_code(Schedule(scattered))
    with strict(), pytest.raises(UndecidedBuild):
        emit_code(Schedule(scattered))


def test_a_waiver_needs_a_name_and_a_reason():
    with pytest.raises(ValueError, match="needs a reason"):
        waive(T, reason=" ")
    with pytest.raises(TypeError, match="name of a fact"):
        waive("", reason="why not")


def test_a_waiver_holds_for_a_specialization_built_later():
    from loopty import DType

    R = DType("R", default=np.float64)

    @kernel
    def moved(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], R], y: Arr[Fin[n], R]):
        t: Arr[Fin[n], R]
        for i in x.dom:
            t[idx[i]] = x[i]
        for i in y.dom:
            y[i] = t[i]

    with strict():
        with waive("definedness:moved__R_float64:t", reason="idx is a permutation"):
            call = Schedule(moved).compiled()
        y = np.zeros(2)
        call(idx=np.array([1, 0]), x=np.array([1.0, 2.0]), y=y)
    assert y.tolist() == [2.0, 1.0]
    assert "idx is a permutation" in str(call.basis)


def test_a_premise_of_a_proved_fact_is_rested_on():
    premise = DecidedFact(id="element-sort:k:a", kind="element-sort", statement="p")
    access = DecidedFact(
        id="in-bounds:k:b", kind="in-bounds", statement="q",
        status=Status.DECIDED, rests_on=(premise.id,),
    )
    assert decided._rested_on([premise], checked_by_calls=False) == ()
    rested = decided._rested_on([premise, access], checked_by_calls=False)
    assert rested == (premise,)


def test_a_kind_nobody_listed_is_rested_on():
    fact = DecidedFact(id="new:k", kind="new", statement="p")
    assert decided._rested_on([fact], checked_by_calls=True) == (fact,)


def test_a_program_rests_on_what_its_calls_store():
    @kernel
    def permuted(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in x.dom:
            t[idx[i]] = x[i]
        for i in y.dom:
            y[i] = t[i]

    @kernel
    def proved(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        between = Arr.zeros_like(x)
        scaled(x, between)
        scaled(between, y)

    @kernel
    def unproved(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        between = Arr.zeros_like(x)
        permuted(idx, x, between)
        scaled(between, y)

    assert not basis_of(proved.term, checked_by_calls=True).open
    (fact,) = basis_of(unproved.term, checked_by_calls=True).open
    assert fact.kind == "definedness" and fact.undecided is not None


# }}}


# {{{ the reads of a kernel's own array


@kernel
def scattered_defined(x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
    t: Arr[Fin[n], F]
    for i in y.dom:
        t[i] = x[i]
        y[i] = t[i]


def outcome(made):
    return one(made.term, "definedness").outcome


def test_a_read_under_the_guard_of_its_write_is_defined():
    @kernel
    def branch(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                t[i] = x[i]
                y[i] = t[i]

    assert outcome(branch) is Outcome.PROVED


def test_a_read_in_another_loop_under_the_same_guard_is_defined():
    @kernel
    def twice(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                t[i] = x[i]
        for j in y.dom:
            if c[j] == 0:
                y[j] = t[j]

    @kernel
    def beside(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                t[i] = x[i]
        for j in y.dom:
            if j > 0:
                if c[j] == 0:
                    y[j] = t[j - 1]

    assert outcome(twice) is Outcome.PROVED
    assert outcome(beside) is Outcome.UNDECIDED


def test_a_read_outside_the_guard_of_its_write_is_undecided():
    @kernel
    def after(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                t[i] = x[i]
            y[i] = t[i]

    @kernel
    def otherwise(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                t[i] = x[i]
            else:
                y[i] = t[i]

    @kernel
    def before(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                y[i] = t[i]
                t[i] = x[i]

    @kernel
    def asked(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if c[i] == 0:
                t[i] = x[i]
                if t[i] > 0.0:
                    y[i] = 1.0

    for made in (after, otherwise, before, asked):
        assert outcome(made) is Outcome.UNDECIDED


def test_a_guard_that_changes_between_the_two_proves_nothing():
    @kernel
    def kept(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for k in Fin[3]:
            for i in y.dom:
                if k > 0:
                    if c[i] == 0:
                        y[i] = t[i]
                if c[i] == 0:
                    t[i] = x[i]

    @kernel
    def changed(c: Arr[Fin[n], np.int64], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for k in Fin[3]:
            for i in y.dom:
                if k > 0:
                    if c[i] == 0:
                        y[i] = t[i]
                if c[i] == 0:
                    t[i] = x[i]
                c[i] = k

    assert outcome(kept) is Outcome.PROVED
    assert outcome(changed) is Outcome.UNDECIDED


def test_a_read_of_any_cell_is_defined_where_all_are_written():
    @kernel
    def whole(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            t[i] = x[i]
        for i in y.dom:
            t[idx[i]] = 2.0
        for i in y.dom:
            y[i] = t[idx[i]]

    @kernel
    def part(idx: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], F], y: Arr[Fin[n], F]):
        t: Arr[Fin[n], F]
        for i in y.dom:
            if i > 0:
                t[i] = x[i]
        for i in y.dom:
            y[i] = t[idx[i]]

    assert outcome(whole) is Outcome.PROVED
    assert outcome(part) is Outcome.UNDECIDED


def test_a_statement_order_longer_than_its_loops_still_orders():
    """A phase cut from a deeper term keeps the orders the term gave its statements."""
    from loopty.verify.typing import build_facts

    term = scattered_defined.term
    store, read = term.stmts
    deep = dataclasses.replace(
        term,
        stmts=(
            dataclasses.replace(store, order=(0, 0, 0)),
            dataclasses.replace(read, order=(0, 0, 1)),
        ),
    )
    assert not flow.dependences(deep).is_empty()
    (fact,) = [fact for fact in build_facts(deep) if fact.kind == "definedness"]
    assert fact.outcome is Outcome.PROVED


def test_a_maximum_a_rewrite_makes_is_proved_to_have_a_term():
    from loopty.derive import predicates

    derived = predicates.log_semiring(
        predicates._hmm_forward_prob_kernel, mode="logsumexp"
    )
    made = [
        fact
        for fact in known_facts(derived.kernel.term)
        if fact.kind == "nonempty" and "_lse_max" in fact.id
    ]
    assert made
    assert {fact.outcome for fact in made} == {Outcome.PROVED}


def test_a_kernel_kept_for_later_processes_says_what_it_rests_on(
    tmp_path, monkeypatch
):
    from loopty.backends.native_c import find_c_compiler

    if find_c_compiler() is None:
        pytest.skip("no C compiler")
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    with pytest.warns(UndecidedFact, match="idx"):
        built = gathered.compile_c()
    (fact,) = built.basis.open

    monkeypatch.setattr(decided, "_SAID", set())  # as in a later process
    with pytest.warns(UndecidedFact, match="idx"):
        loaded = gathered.compile_c()
    assert loaded.startup.startswith("loaded")
    assert str(loaded.basis) == str(built.basis)
    with strict(), pytest.raises(UndecidedBuild):
        gathered.compile_c()
    with strict(), waive(fact.id, reason="idx < m"):
        accepted = gathered.compile_c()
    assert accepted.startup.startswith("loaded")
    assert [reason for _, reason in accepted.basis.waived] == ["idx < m"]


# }}}
