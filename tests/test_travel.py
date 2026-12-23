"""Facts that travel: a program's calls assume what earlier calls established.

#65 refused a program in which an earlier call writes an array whose cells a
later call's contract checks. Those checks are the later call's requirements,
and they are now decided under the hypotheses that hold at the call, or
checked between the calls when nothing decides them (``loopty.ir.compose``,
``loopty.verify.hypotheses``). The programs are in ``kernels/travel.py``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import islpy as isl
import lanky
import numpy as np
import pytest
from lanky import claim
from lanky.ledger import Ledger, Status
from lanky.prelude import Fin, Fn, Int, Nat, Real
from lanky.terms import (
    Add,
    Comparison,
    Forall,
    LogicalAnd,
    LogicalNot,
    Product,
    Subscript,
    Var,
    render,
)

from loopty import Arr, Schedule, kernel, program, reduce_sum
from loopty.ir.interpret import CheckFailed, interpret
from loopty.ir.term import Hypothesis
from loopty.ir.trace import TraceError
from loopty.verify.hypotheses import discharge, substitute, theorem_instances
from loopty.verify.oracle import IslOracle

pytest.importorskip("loopy")

from loopty.backends.executor import LoopyExecutor, emit_code  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"

travel = importlib.import_module("kernels.travel")
wrong = importlib.import_module("kernels.travel_wrong")


def _ledger():
    from lanky.check import check_path

    return check_path(KERNELS / "travel.py")


_LEDGER: list[Ledger] = []


def ledger() -> Ledger:
    """The ledger of ``kernels/travel.py``, checked once."""
    if not _LEDGER:
        _LEDGER.append(_ledger())
    return _LEDGER[0]


def facts_of(owner: str, kind: str) -> list:
    return [fact for fact in ledger() if fact.owner == owner and fact.kind == kind]


def decided(fact):
    """``fact`` as the isl oracle leaves it."""
    oracle = IslOracle()
    return oracle.establish(fact) if oracle.can_establish(fact) else fact


# {{{ the engine


off, cnt, perm = Var("off"), Var("cnt"), Var("perm")
n, q, r, a0 = Var("n"), Var("q"), Var("r"), Var("a0")


def _scan_post():
    return LogicalAnd(
        (
            Comparison(Subscript(off, 0), "==", 0),
            Forall(
                ((r, Fin[n]),),
                Comparison(
                    Subscript(off, r + 1),
                    "==",
                    Subscript(off, r) + Subscript(cnt, r),
                ),
            ),
        )
    )


def _layout_goal():
    """``off`` holds the offsets the counts give, at ``q`` in ``0..n``."""
    return LogicalAnd(
        (
            Comparison(q, ">", 0) | Comparison(Subscript(off, 0), "==", 0),
            Comparison(q, "==", 0)
            | Comparison(
                Subscript(off, q),
                "==",
                Subscript(off, q - 1) + Subscript(cnt, q - 1),
            ),
        )
    )


LAYOUT = isl.Set("[n] -> { [q] : 0 <= q <= n }")


def test_a_universal_hypothesis_is_used_at_the_cells_the_claim_reads() -> None:
    # off[q] == off[q - 1] + cnt[q - 1] is the scan's recurrence at r = q - 1,
    # which the cell off[q] of the claim and off[r + 1] of the recurrence give.
    post = Hypothesis(_scan_post(), "scan", ("postcondition:x",), frozenset({"off"}))
    found = discharge(
        LAYOUT, _layout_goal(), [post], integral={"off", "cnt"}, known={"n"},
        nonneg={"n"},
    )
    assert found.decided
    assert found.used == (post,)
    assert found.question.obj.is_empty()
    # Without it, the cells are anything, and the room it leaves is named.
    alone = discharge(
        LAYOUT, _layout_goal(), [], integral={"off", "cnt"}, known={"n"},
        nonneg={"n"},
    )
    assert not alone.decided
    assert alone.question is None
    assert "off[" in alone.reason


def test_a_hypothesis_a_fact_does_not_need_is_not_what_it_rests_on() -> None:
    post = Hypothesis(_scan_post(), "scan", ("postcondition:x",))
    idle = Hypothesis(
        Forall(((a0, Fin[n]),), Comparison(Subscript(cnt, a0), ">=", 0)),
        "the type of cnt",
        ("idle",),
    )
    found = discharge(
        LAYOUT, _layout_goal(), [idle, post], integral={"off", "cnt"},
        known={"n"}, nonneg={"n"},
    )
    assert found.decided
    assert found.used == (post,)


def test_what_isl_cannot_state_assumes_nothing() -> None:
    # A product of two cells is no affine constraint. As a hypothesis it is
    # read as true: had it been read as false, this one, which no array
    # satisfies, would have made every claim vacuously decided.
    impossible = Hypothesis(
        Forall(
            ((a0, Fin[n]),),
            LogicalNot(
                Comparison(
                    Product((Subscript(perm, a0), Subscript(perm, a0))), ">=", 0
                )
            ),
        ),
        "a claim isl cannot state",
    )
    domain = isl.Set("[n] -> { [a0] : 0 <= a0 < n }")
    goal = Comparison(Subscript(perm, a0), "<", n)
    found = discharge(
        domain, goal, [impossible], integral={"perm"}, known={"n"}, nonneg={"n"}
    )
    assert not found.decided


def test_two_cells_written_alike_to_some_depth_are_two_parameters() -> None:
    # pymbolic's repr abbreviates past a depth, so off[q + 1] and off[r + 1]
    # used to be one key and one parameter, asserting the two cells equal.
    domain = isl.Set("[n] -> { [q, r] : 0 <= q < n and 0 <= r < n }")
    known = Hypothesis(
        Comparison(Subscript(off, Add((q, 1))), "==", 5), "a cell is five"
    )
    goal = Comparison(Subscript(off, Add((r, 1))), "==", 5)
    found = discharge(domain, goal, [known], integral={"off"}, known={"n"})
    assert not found.decided


def test_an_instance_holds_only_where_its_binder_is_a_point() -> None:
    # The recurrence says nothing about off[0], so the claim off[0] == 1 is
    # not decided by it, though it would be at r = -1.
    post = Hypothesis(
        Forall(
            ((r, Fin[n]),),
            Comparison(Subscript(off, r + 1), "==", Subscript(off, r) + 1),
        ),
        "steps",
    )
    domain = isl.Set("[n] -> { [q] : q = 0 }")
    goal = Comparison(Subscript(off, q), "==", Subscript(off, q - 1) + 1)
    found = discharge(domain, goal, [post], integral={"off"}, known={"n"})
    assert not found.decided


def test_substitution_renames_a_binder_it_would_capture() -> None:
    claim = Forall(((q, Fin[n]),), Comparison(Subscript(off, q), "<=", r))
    out = substitute(claim, {"r": q + 1})
    (binder, _sort), = out.binders
    assert binder.name != "q"
    assert render(out) == f"forall {binder.name} in Fin(n). off[{binder.name}] <= q + 1"


def test_a_theorem_is_instantiated_at_the_arrays_its_hypotheses_match() -> None:
    post = Hypothesis(_scan_post(), "scan", ("postcondition:x",), frozenset({"off"}))
    seen = []

    def applicable(array, domains, codomain):
        seen.append((array, tuple(map(str, domains)), str(codomain)))
        return None

    found, reasons = theorem_instances(
        travel.scan_monotone, [post], applicable, lambda expr: True
    )
    assert reasons == []
    (instance,) = found
    assert render(instance.claim) == (
        "forall a in Fin(n + 1), b in Fin(n + 1) where a <= b. off[a] <= off[b]"
    )
    assert instance.rests_on == (travel.scan_monotone.fact_id, "postcondition:x")
    assert ("off", ("Fin(n + 1)",), "Nat") in seen
    assert ("cnt", ("Fin(n)",), "Nat") in seen

    # A binding the families' sorts refuse is no instance, and says why.
    found, reasons = theorem_instances(
        travel.scan_monotone, [post], lambda *_: "off is written", lambda e: True
    )
    assert found == [] and reasons == ["off is written"]


def test_a_theorems_family_is_checked_against_its_sorts_in_the_programs_names() -> None:
    # bounded's f ranges over Fin[m], and its hypothesis binds m to the k of
    # the program's perm: the family's codomain is Fin(k) there, not Fin(m),
    # which would compare equal with an element sort the program calls m.
    @claim
    def bounded(
        n: Nat,  # noqa: F821
        m: Nat,  # noqa: F821
        f: Fn[Fin[n], Fin[m]],  # noqa: F821
        h: all((f(i) >= 0) & (f(i) < m) for i in Fin[n]),  # noqa: F821
    ) -> all(f(i) <= m for i in Fin[n]):  # noqa: F821
        """A point of Fin[m] is at most m."""

    entry = Hypothesis(
        Forall(
            ((a0, Fin[n]),),
            LogicalAnd(
                (
                    Comparison(0, "<=", Subscript(perm, a0)),
                    Comparison(Subscript(perm, a0), "<", Var("k")),
                )
            ),
        ),
        "the type of perm",
    )
    seen = []

    def applicable(array, domains, codomain):
        seen.append((array, tuple(map(str, domains)), str(codomain)))
        return None

    found, reasons = theorem_instances(bounded, [entry], applicable, lambda e: True)
    assert reasons == []
    assert seen == [("perm", ("Fin(n)",), "Fin(k)")]
    (instance,) = found
    assert render(instance.claim) == "forall i in Fin(n). perm[i] <= k"


def test_a_sum_in_a_theorem_runs_over_the_programs_size() -> None:
    # total's n is the program's k: its sum runs over Fin(k). Left at Fin(n),
    # it would be over a size the program does not have, or one it spells n
    # and means otherwise (#239).
    @claim
    def total(
        n: Nat,  # noqa: F821
        m: Int,  # noqa: F821
        f: Fn[Fin[n], Int],  # noqa: F821
        h: all(f(i) == m for i in Fin[n]),  # noqa: F821
    ) -> lanky.sum(f(i) for i in Fin[n]) == n * m:  # noqa: F821
        """A table of m's adds up to n times m."""

    k = Var("k")
    entry = Hypothesis(
        Forall(((a0, Fin[k]),), Comparison(Subscript(perm, a0), "==", Var("s"))),
        "perm holds s",
    )
    found, reasons = theorem_instances(total, [entry], lambda *_: None, lambda e: True)
    assert reasons == []
    (instance,) = found
    assert render(instance.claim) == "sum(perm[i] for i in Fin(k)) == k*s"


def test_a_theorems_variable_in_a_power_is_never_the_programs_of_its_spelling() -> None:
    # squares' m is the k perm holds, so its second hypothesis is about k**2;
    # off holding the program's m**2 is not that, and gives no instance,
    # where read as the program's m it gave off[i] >= perm[i], false at k = 5
    # and m = 0 (#239).
    @claim
    def squares(
        n: Nat,  # noqa: F821
        m: Int,  # noqa: F821
        f: Fn[Fin[n], Int],  # noqa: F821
        g: Fn[Fin[n], Int],  # noqa: F821
        h1: all(f(i) == m for i in Fin[n]),  # noqa: F821
        h2: all(g(i) == m**2 for i in Fin[n]),  # noqa: F821
    ) -> all(g(i) >= f(i) for i in Fin[n]):  # noqa: F821
        """An integer's square is at least the integer."""

    k, m = Var("k"), Var("m")

    def holds(array: Var, value: Any) -> Hypothesis:
        claim = Forall(((a0, Fin[n]),), Comparison(Subscript(array, a0), "==", value))
        return Hypothesis(claim, f"{array.name} holds {render(value)}")

    found, _reasons = theorem_instances(
        squares, [holds(perm, k), holds(off, m**2)], lambda *_: None, lambda e: True
    )
    assert found == []
    found, reasons = theorem_instances(
        squares, [holds(perm, k), holds(off, k**2)], lambda *_: None, lambda e: True
    )
    assert reasons == []
    (instance,) = found
    assert render(instance.claim) == "forall i in Fin(n). off[i] >= perm[i]"


# }}}


# {{{ a permutation, computed and then used


def test_a_kernels_postcondition_is_tested_against_its_native_runs() -> None:
    (post,) = facts_of("number", "postcondition")
    # tested on the native runs, and decided from the term (#113)
    assert post.provenance["native"] == "tested"
    assert post.provenance["compared"] >= 1
    assert post.status is Status.DECIDED
    assert post.decided_by == "isl"
    (stmt,) = travel.number.term.stmts
    assert post.provenance["used"] == [
        f"what {stmt.text} ({stmt.where}) stores in perm"
    ]


def test_a_false_postcondition_is_refuted_by_a_native_run() -> None:
    @kernel
    def counts_up(perm: Arr[Fin[n], Fin[n]]) -> all(perm[i] == i for i in Fin[n]):  # noqa: F821
        for i in perm.dom:
            perm[i] = perm.dom.size - 1 - i

    (post,) = [fact for fact in counts_up.facts() if fact.kind == "postcondition"]
    assert post.status is Status.REFUTED
    assert "leaves forall i in Fin(n). perm[i] == i false" in post.provenance["reason"]


def test_a_postcondition_some_run_cannot_evaluate_is_not_tested() -> None:
    # perm[n - i] reads past the end at i = 0, which an empty input never
    # reaches: held after that one alone, the claim is not borne out by the
    # run after which it could not be evaluated, and is no ground for a
    # program to skip a check on.
    from loopty.verify.faithful import postcondition_fact

    @kernel
    def from_the_end(perm: Arr[Fin[n], Fin[n]]) -> all(  # noqa: F821
        perm[n - i] < n for i in Fin[n]  # noqa: F821
    ):
        for i in perm.dom:
            perm[i] = i + 1

    observed = [
        ("empty", None, {"perm": Arr.zeros(0, dtype=np.int64)}),
        ("four", None, {"perm": Arr.from_numpy(np.array([1, 2, 3, 4]))}),
    ]
    fact = postcondition_fact(
        from_the_end, from_the_end.term, observed, owner="from_the_end", where="-"
    )
    assert fact.status is Status.ASSUMED
    assert fact.provenance["reason"].startswith(
        "it held after 1 native run, and could not be evaluated after the "
        "others (four: not evaluated: IndexError"
    )
    # Held after every run, it is tested.
    fact = postcondition_fact(
        from_the_end, from_the_end.term, observed[:1], owner="from_the_end", where="-"
    )
    assert fact.status is Status.TESTED


def test_a_postcondition_is_tested_past_the_inputs_the_term_differs_at() -> None:
    # The term counts up and the body reverses, so the comparison is settled
    # at the first input. The body breaks its postcondition on every run
    # after the first, which the postcondition used to be tested on alone.
    runs: list[int] = []

    @kernel
    def drifting(perm: Arr[Fin[n], Fin[n]]) -> all(  # noqa: F821
        perm[i] == n - 1 - i for i in Fin[n]  # noqa: F821
    ):
        for i in perm.dom:
            perm[i] = perm.dom.size - 1 - i
        if isinstance(perm, Arr):
            runs.append(1)
            if len(runs) > 1:
                perm[0] = perm.dom.size
        else:
            for i in perm.dom:
                perm[i] = i + 1

    facts = {fact.kind: fact for fact in drifting.facts()}
    assert facts["trace-faithful"].status is Status.REFUTED
    assert len(runs) > 1
    post = facts["postcondition"]
    assert post.status is Status.REFUTED, post.provenance
    assert post.provenance["inputs"][0]["outcome"] == "held"


def test_a_postcondition_is_not_tested_on_the_runs_before_a_crash(monkeypatch) -> None:
    # An input that raises past what the comparison catches stops the runs;
    # the postcondition held after the ones before, and was never tried on
    # the rest, so it is not tested (Codex, on #118).
    import loopty.verify.faithful as faithful

    @kernel
    def reversed_(perm: Arr[Fin[n], Fin[n]]) -> all(  # noqa: F821
        perm[i] == n - 1 - i for i in Fin[n]  # noqa: F821
    ):
        for i in perm.dom:
            perm[i] = perm.dom.size - 1 - i

    original = faithful._compare
    calls: list[int] = []

    def falls_over(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("the machine fell over")
        return original(*args, **kwargs)

    monkeypatch.setattr(faithful, "_compare", falls_over)
    observed: list = []
    fact = faithful.faithfulness_fact(
        reversed_, reversed_.term, owner="reversed_", where="-", observed=observed
    )
    assert fact.status is Status.ASSUMED
    post = faithful.postcondition_fact(
        reversed_, reversed_.term, observed, owner="reversed_", where="-"
    )
    assert post.status is Status.ASSUMED
    assert post.provenance["compared"] == 1
    assert "not run: RuntimeError: the machine fell over" in post.provenance["reason"]


def test_gathers_requirement_is_decided_under_numbers_postcondition() -> None:
    # #65's permuted program: number writes perm, gather reads x[perm[i]].
    (requirement,) = facts_of("permuted", "requirement")
    assert requirement.statement.startswith(
        "the elements of perm are points of Fin(n) where gather is called"
    )
    (restated,) = facts_of("permuted", "postcondition-in-scope")
    # The postcondition is tested on number's body, and the program runs its
    # term: the requirement rests on the two computing alike, too.
    (faithful,) = facts_of("number", "trace-faithful")
    assert requirement.rests_on == (restated.id, faithful.id)
    (used,) = requirement.provenance["used"]
    assert used.startswith("the postcondition of number, after number at travel.py:")
    assert requirement.status is Status.DECIDED
    assert requirement.decided_by == "isl"
    support = ledger().support(requirement)
    assert support.effective is Status.TESTED
    assert support.under == ()
    # Nothing is checked: the compiled program is the two loops.
    assert travel.permuted.term.checks == ()


def test_partial_stores_preserve_the_sort_and_keep_the_checked_value_width() -> None:
    @kernel
    def replace_first(x: Arr[Fin[2], Fin[(1 << 31) + 64]]):
        x[0] = (1 << 31) + 17

    @kernel
    def read_back(x: Arr[Fin[2], Fin[(1 << 31) + 64]], out: Arr[Fin[2], Nat]):
        for i in out.dom:
            out[i] = x[i]

    @program
    def composed(x, out):
        replace_first(x)
        read_back(x, out)

    requirement, = composed.term.requirements
    assert requirement.decided and requirement.flag is None
    assert composed.term.checked_arrays == {"x"}
    array = np.array([0, 23], dtype=np.int64)
    out = np.zeros(2, dtype=np.int64)
    LoopyExecutor().run(composed, x=array, out=out)
    np.testing.assert_array_equal(out, [(1 << 31) + 17, 23])


def test_a_partial_natural_store_proves_the_later_contract() -> None:
    @kernel
    def replace(x: Arr[Fin[2], Nat]):
        x[0] = 17

    @kernel
    def copy(x: Arr[Fin[2], Nat], y: Arr[Fin[2], Int]):
        for i in y.dom:
            y[i] = x[i]

    @program
    def composed(x, y):
        replace(x)
        copy(x, y)

    requirement, = composed.term.requirements
    assert requirement.kind == "nat" and requirement.flag is None
    stored, = [f for f in replace.facts() if f.kind == "element-sort"]
    assert stored.status is Status.DECIDED and stored.provenance["sort"] == "Nat"
    assert stored.id in requirement.used[0].rests_on
    args = {"x": np.asarray([3, 8], dtype=np.int64), "y": np.zeros(2, dtype=np.int64)}
    LoopyExecutor().run(composed, **args)
    np.testing.assert_array_equal(args["y"], [17, 8])


def test_a_theorem_on_a_written_natural_family_names_the_store_proof() -> None:
    @claim
    def ones_are_positive(
        n: Nat, a: Fn[Fin[n], Nat],  # noqa: F821
        h: all(a(i) == 1 for i in Fin[n]),  # noqa: F821
    ) -> all(a(i) > 0 for i in Fin[n]):  # noqa: F821
        ...

    @kernel
    def ones(a: Arr[Fin[n], Nat]) -> all(a[i] == 1 for i in Fin[n]):  # noqa: F821
        for i in a.dom:
            a[i] = 1

    @kernel
    def read(a: Arr[Fin[n], Nat], y: Arr[Fin[n], Int]):  # noqa: F821
        for i in y.dom:
            y[i] = a[i]

    @program(uses=[ones_are_positive])
    def inner(a, y):
        read(a, y)

    @program
    def composed(a, y):
        ones(a)
        inner(a, y)
        read(a, y)

    cited, outside = composed.term.scopes[-2:]
    assert not any(
        h.source.startswith("ones_are_positive at") for h in outside.hypotheses
    )
    evidence, = [
        h for h in cited.hypotheses
        if h.source.startswith("ones_are_positive at")
    ]
    store, = [f for f in ones.facts() if f.kind == "element-sort"]
    assert ones_are_positive.fact_id in evidence.rests_on
    assert store.id in evidence.rests_on


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_signed_64_bit_prefix_overflow_keeps_the_natural_check(target) -> None:
    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            cl.create_some_context(interactive=False)
        except cl.Error:
            pytest.skip("no OpenCL device")

    @kernel
    def scan(cnt: Arr[Fin[2], Nat], off: Arr[Fin[3], Nat]):
        off[0] = 0
        for i in cnt.dom:
            off[i + 1] = off[i] + cnt[i]

    @kernel
    def read(off: Arr[Fin[3], Nat], y: Arr[Fin[1], Int]):
        y[0] = off[2]

    @program
    def composed(cnt, off, y):
        scan(cnt, off)
        read(off, y)

    requirement, = composed.term.requirements
    assert requirement.kind == "nat" and requirement.flag is not None
    cnt = np.array([np.iinfo(np.int64).max, 1], np.int64)
    off, y = np.zeros(3, np.int64), np.array([42], np.int64)
    with pytest.raises(ValueError):
        if target == "native":
            composed(cnt=cnt, off=off, y=y)
        else:
            LoopyExecutor(target).run(composed, cnt=cnt, off=off, y=y)
    assert off[2] == np.iinfo(np.int64).min and y[0] == 42


def test_all_stores_must_establish_the_sort_and_numpy_arithmetic_can_wrap() -> None:
    @kernel
    def mixed(x: Arr[Fin[12], Fin[256]]):
        x[0] = 1
        for i in x.dom:
            x[i] = np.int8(124) + i

    @kernel
    def read(x: Arr[Fin[12], Fin[256]], y: Arr[Fin[12], Nat]):
        for i in y.dom:
            y[i] = x[i]

    @program
    def composed(x, y):
        mixed(x)
        read(x, y)

    requirement, = composed.term.requirements
    assert requirement.flag is not None and not requirement.used


def test_the_permuted_program_runs_compiled_as_it_does_natively() -> None:
    inputs = travel.example_inputs()["permuted"]
    fact = LoopyExecutor().differential(
        travel.permuted, Schedule(travel.permuted), inputs
    )
    assert fact.status is Status.TESTED, fact.provenance
    (faithful,) = facts_of("permuted", "trace-faithful")
    assert faithful.status is Status.TESTED


def test_an_undecided_requirement_is_checked_where_the_native_call_refuses() -> None:
    term = travel.permuted_up.term
    (requirement,) = term.requirements
    assert not requirement.decided
    assert "nothing that held at the call says" in requirement.reason
    ((flag, message),) = term.checks
    code = emit_code(travel.permuted_up)
    assert f"{flag}[0] = (int64_t) (1)" in code and f"if ({flag}[0] == 0)" in code

    # The ledger keeps it assumed, and says why.
    (fact,) = facts_of("permuted_up", "requirement")
    assert fact.status is Status.ASSUMED
    assert fact.statement.endswith("(checked when it runs)")
    assert fact.provenance["checked"].endswith(message)

    # Natively gather's contract refuses perm; compiled, the check does.
    def inputs():
        return {
            "perm": Arr.zeros(4, dtype=np.int64),
            "x": Arr.from_numpy(np.arange(4.0)),
            "y": Arr.zeros(4),
        }

    with pytest.raises(ValueError, match=r"perm\[3\] is 4"):
        travel.permuted_up(**inputs())
    with pytest.raises(ValueError, match="stops before gather"):
        LoopyExecutor().run(travel.permuted_up, **inputs())
    # So does the term, interpreted.
    with pytest.raises(CheckFailed, match="stops before gather"):
        interpret(term, inputs())


# }}}


# {{{ offsets a scan computes


def test_the_layout_requirement_is_decided_under_scans_postcondition() -> None:
    (requirement,) = facts_of("through", "requirement")
    assert requirement.statement.startswith(
        "off holds the offsets the counts in cnt give the rows of val"
    )
    assert requirement.status is Status.DECIDED
    (restated,) = facts_of("through", "postcondition-in-scope")
    # The program cites scan_monotone, and the requirement does not need it:
    # it is the contract's equality, which the postcondition states.
    (faithful,) = facts_of("scan", "trace-faithful")
    assert requirement.rests_on == (restated.id, faithful.id)
    assert travel.through.uses == (travel.scan_monotone,)
    assert not any("scan_monotone" in h for h in requirement.provenance["used"])
    assert ledger().support(requirement).effective is Status.TESTED
    # And the layout fact of the program rests on it.
    (layout,) = facts_of("through", "layout")
    assert requirement.id in layout.rests_on
    assert "deferred" in layout.provenance


def test_offsets_written_before_they_are_read_are_not_checked_on_entry() -> None:
    # The scan computes off, so what the caller passes for it is overwritten
    # before anything reads a row through it; the requirement checks it there.
    assert travel.through.term.deferred_offsets == ("off",)
    inputs = travel.example_inputs()["through"]
    fact = LoopyExecutor().differential(
        travel.through, Schedule(travel.through), inputs
    )
    assert fact.status is Status.TESTED, fact.provenance


def test_a_write_after_the_scan_retires_its_postcondition() -> None:
    # bump writes off after scan, so scan's claim about off no longer holds
    # where rowsums reads through it, and the requirement is checked. bump's
    # own contract checks that off holds naturals, which scan's postcondition
    # says only by induction, so that is checked too (#119).
    term = travel.bumped.term
    natural, requirement = term.requirements
    assert (natural.call, natural.kind, natural.array) == ("bump", "nat", "off")
    assert not natural.decided
    assert requirement.kind == "layout"
    assert not requirement.decided
    assert "the postcondition of scan" not in [h.source for h in requirement.offered]
    (layout,) = facts_of("bumped", "layout")
    assert layout.status is Status.ASSUMED

    def inputs():
        return travel.csr([2, 0, 3])

    with pytest.raises(ValueError, match="the offsets argument off holds"):
        travel.bumped(**inputs())
    with pytest.raises(ValueError, match="does not hold the offsets the counts"):
        LoopyExecutor().run(travel.bumped, **inputs())


# }}}


# {{{ a theorem the program cites


def test_a_requirement_only_the_cited_theorem_decides() -> None:
    # 0 = off[0] <= off[i] <= off[n] <= n needs the offsets monotone.
    (requirement,) = facts_of("picked", "requirement")
    assert requirement.status is Status.DECIDED
    assert travel.scan_monotone_int.fact_id in requirement.rests_on
    assert any(
        source.startswith("scan_monotone_int at")
        for source in requirement.provenance["used"]
    )
    support = ledger().support(requirement)
    assert support.effective is Status.TESTED
    # Without the theorem, the same program is checked between the calls.
    (alone,) = facts_of("picked_alone", "requirement")
    assert alone.status is Status.ASSUMED
    assert travel.picked_alone.term.checks
    fact = LoopyExecutor().differential(
        travel.picked, Schedule(travel.picked), travel.example_inputs()["picked"]
    )
    assert fact.status is Status.TESTED, fact.provenance
    # The theorem passes the property tester, so the compiled program skips
    # the check on its strength.
    assert travel.picked.term.checks == ()


def test_a_theorem_over_naturals_is_no_hypothesis_about_written_offsets() -> None:
    # scan_monotone ranges over Nat offsets, and nothing establishes that the
    # cells scan wrote are naturals: the binding is refused, with the reason.
    @program(uses=[travel.scan_monotone])
    def picked_nat(cnt, off, x, y):
        travel.scan_unit(cnt, off)
        travel.pick(off, x, y)

    (requirement,) = picked_nat.term.requirements
    assert not requirement.decided
    assert "nothing establishes that its cells are points of Nat" in (
        requirement.reason
    )


def test_uses_takes_claims_and_refuses_an_id() -> None:
    with pytest.raises(TypeError, match="states nothing a program can instantiate"):

        @program(uses=["claim:travel.scan_monotone@73"])
        def by_id(cnt, off):
            travel.scan(cnt, off)

    with pytest.raises(TypeError, match="uses=None names no claim"):

        @program(uses=None)
        def by_none(cnt, off):
            travel.scan(cnt, off)

    assert travel.through.uses == (travel.scan_monotone,)


# }}}


# {{{ flat CSR after the scan


def test_a_flat_access_is_in_bounds_where_the_scan_was_called() -> None:
    # Alone, val[off[r] + j] is assumed: nothing in weigh_flat lays the rows
    # out inside val.
    (alone,) = [
        fact
        for fact in facts_of("weigh_flat", "in-bounds")
        if fact.statement.startswith("val[off[r] + j]")
    ]
    assert alone.status is Status.ASSUMED
    # After the scan, off[r] + j < off[r] + cnt[r] == off[r + 1] <= nnz.
    (scoped,) = facts_of("flat", "in-bounds")
    # spelled as the source spells it, though the program calls the loop r_0
    assert scoped.statement.startswith("val[off[r] + j] is in bounds")
    assert "r_0" not in scoped.statement
    assert scoped.status is Status.DECIDED
    used = scoped.provenance["used"]
    assert any(source.startswith("the postcondition of scan_csr") for source in used)
    assert any(source.startswith("the requirement on off") for source in used)
    # The bound off[r + 1] <= nnz is off's element type, which the program
    # checks where weigh_flat is called: the fact is decided under that.
    (element,) = [
        fact
        for fact in facts_of("flat", "requirement")
        if fact.provenance["requirement"] == "element"
    ]
    assert element.status is Status.ASSUMED
    assert element.provenance["runtime_check"]
    assert scoped.provenance["passed_runtime_checks"] == [element.id]
    support = ledger().support(scoped)
    if hasattr(Status, "CHECKED"):
        assert support.under == ()
        assert ledger().support(element).effective is Status.CHECKED
        # The other premise, the scan postcondition, has native test evidence.
        assert support.effective is Status.TESTED
    else:
        assert support.under == (element.id,)
    fact = LoopyExecutor().differential(
        travel.flat, Schedule(travel.flat), travel.example_inputs()["flat"]
    )
    assert fact.status is Status.TESTED, fact.provenance


def test_a_call_that_writes_the_offsets_assumes_nothing_of_them() -> None:
    # What held when the call started holds of off only until the call
    # writes it, so a flat read after the write is not decided by it.
    @kernel
    def shift_then_read(
        cnt: Arr[Fin[n], Nat],  # noqa: F821
        off: Arr[Fin[n + 1], Fin[nnz + 1]],  # noqa: F821
        wt: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
        val: Arr[Fin[nnz], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for r in y.dom:
            y[r] = reduce_sum(wt[r, j] * val[off[r] + j] for j in wt.dom[r])
            off[r] = off[r + 1]

    @program
    def shifted(cnt, off, wt, val, y):
        travel.scan_csr(cnt, off)
        shift_then_read(cnt, off, wt, val, y)

    assert [fact for fact in shifted.facts() if fact.kind == "in-bounds"] == []
    (scope,) = [s for s in shifted.term.scopes if s.call == "shift_then_read"]
    assert all("off" not in h.mentions for h in scope.hypotheses)


# }}}


def test_the_bound_of_an_element_sort_is_unified_like_an_axis() -> None:
    # gather_m declares perm's elements over Fin[m], and m is x's length;
    # number's perm says Fin[n], so m is n, as an axis would be.
    @kernel
    def gather_m(
        perm: Arr[Fin[k], Fin[m]],  # noqa: F821
        x: Arr[Fin[m], Real],  # noqa: F821
        y: Arr[Fin[k], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[perm[i]]

    @program
    def unified(perm, x, y):
        travel.number(perm)
        gather_m(perm, x, y)

    types = dict(unified.term.params)
    assert str(types["x"].axes[0]) == "n"
    (requirement,) = unified.term.requirements
    assert requirement.decided


def test_a_failed_check_in_the_term_is_a_disagreement_where_the_body_runs() -> None:
    from loopty.verify.faithful import _compare

    @kernel
    def keep(perm: Arr[Fin[n], Fin[n]]):  # noqa: F821
        for i in perm.dom:
            perm[i] = perm[i]

    @program
    def kept(perm, x, y):
        keep(perm)
        travel.gather(perm, x, y)

    # permuted_up's term against kept's body, by hand: the term's check
    # fails on what number_up writes, and the body, which keeps perm as it
    # is, runs. A compiled program that refuses what the native one takes is
    # a disagreement, not an input to skip.
    term = travel.permuted_up.term
    inputs = {
        "perm": Arr.from_numpy(np.array([0, 1, 2, 3])),
        "x": Arr.from_numpy(np.arange(4.0)),
        "y": Arr.zeros(4),
    }
    kind, (counterexample, reason) = _compare(kept, term, "hand", inputs)
    assert kind == "differ"
    assert "stops at a checked point the native run passes" in reason


# {{{ what does not follow is never decided


def test_hypotheses_that_contradict_each_other_decide_nothing() -> None:
    # off[q] == 0 and off[q] == 1 hold of no cell, so every claim follows
    # from the two: a decision under them would be vacuous.
    zero = Hypothesis(
        Forall(((r, Fin[n + 1]),), Comparison(Subscript(off, r), "==", 0)), "zero"
    )
    one = Hypothesis(
        Forall(((r, Fin[n + 1]),), Comparison(Subscript(off, r), "==", 1)), "one"
    )
    goal = Comparison(Subscript(off, q), "==", 7)
    found = discharge(
        LAYOUT, goal, [zero, one], integral={"off"}, known={"n"}, nonneg={"n"}
    )
    assert not found.decided
    assert found.question is None
    assert found.contradicting == (zero, one)
    assert "contradict each other" in found.reason
    # A claim about a domain with no points is decided, with nothing used.
    nowhere = isl.Set("[n] -> { [q] : 0 <= q < 0 }")
    found = discharge(
        nowhere, goal, [zero, one], integral={"off"}, known={"n"}, nonneg={"n"}
    )
    assert found.decided and found.used == ()


@pytest.mark.parametrize(
    "prog",
    [
        wrong.past_the_end_then_gather,
        wrong.the_other_then_gather,
        wrong.all_but_the_last_then_gather,
        wrong.all_but_the_first_then_gather,
        wrong.either_then_gather,
        wrong.doubled_then_gather,
        wrong.squared_then_gather,
        wrong.at_some_then_gather,
        wrong.both_then_gather,
    ],
    ids=lambda prog: prog.__name__,
)
def test_a_postcondition_short_of_the_requirement_leaves_it_checked(prog) -> None:
    (requirement,) = prog.term.requirements
    assert not requirement.decided
    assert prog.term.checks
    assert requirement.reason


def test_a_false_postcondition_is_named_rather_than_used() -> None:
    # perm[0] == 0 and perm[0] == 1: a contradiction would decide gather's
    # requirement vacuously, and the compiled program would read x[perm[i]]
    # unchecked. It is checked, and the reason names the postcondition.
    (requirement,) = wrong.both_then_gather.term.requirements
    assert not requirement.decided
    assert requirement.reason.startswith("no cells satisfy the postcondition of both")
    assert "decided vacuously" in requirement.reason


def test_what_isl_cannot_state_is_named_in_the_reason() -> None:
    (requirement,) = wrong.squared_then_gather.term.requirements
    assert "isl cannot state perm[" in requirement.reason
    assert "(of the postcondition of squared, after squared at" in requirement.reason
    (requirement,) = wrong.at_some_then_gather.term.requirements
    assert "isl cannot state exists i in Fin(n). perm[i] == 0" in requirement.reason


def test_a_scan_with_the_wrong_step_is_checked_three_ways() -> None:
    (requirement,) = wrong.gapped.term.requirements
    assert requirement.kind == "layout" and not requirement.decided
    # The room the hypotheses leave names the cells the requirement reads,
    # not every cell an instance of the recurrence reached.
    assert "off[q]" in requirement.reason
    assert "off[q + 2]" not in requirement.reason

    def inputs():
        return travel.csr([2, 0, 3])

    with pytest.raises(ValueError, match="the offsets argument off holds"):
        wrong.gapped(**inputs())
    with pytest.raises(ValueError, match="does not hold the offsets the counts"):
        LoopyExecutor().run(wrong.gapped, **inputs())
    with pytest.raises(CheckFailed, match="does not hold the offsets the counts"):
        interpret(wrong.gapped.term, inputs())


def test_a_flat_access_is_not_decided_under_a_contradicted_layout() -> None:
    # weigh reads wt through off, so its layout requirement says off[r + 1]
    # == off[r] + cnt[r], and the gapped scan says off[r + 1] == off[r] +
    # cnt[r] + 1: together they hold nowhere, and would decide val[off[r] +
    # j] in bounds vacuously.
    assert [f for f in wrong.gapped_flat.facts() if f.kind == "in-bounds"] == []


def test_a_write_to_an_array_a_binders_sort_reads_retires_the_claim() -> None:
    # clear_some says perm[i] == 0 for i < lim[0], with lim[0] == 1, and
    # every_cell then makes lim[0] == n. Read after that write, the claim
    # would say every cell of perm is 0, where clear_some put n in all but
    # the first: gather's requirement was decided, and the compiled program
    # read x[n]. The write to lim retires the claim, and the requirement is
    # checked.
    (requirement,) = [
        r for r in wrong.cleared.term.requirements if r.call == "gather"
    ]
    assert not requirement.decided
    assert all(
        not h.source.startswith("the postcondition of clear_some")
        for h in requirement.offered
    )

    def inputs():
        return {
            "perm": Arr.zeros(4, dtype=np.int64),
            "lim": Arr.zeros(1, dtype=np.int64),
            "x": Arr.from_numpy(np.arange(4.0)),
            "y": Arr.zeros(4),
        }

    with pytest.raises(ValueError, match=r"perm\[1\] is 4"):
        wrong.cleared(**inputs())
    with pytest.raises(ValueError, match="stops before gather"):
        LoopyExecutor().run(wrong.cleared, **inputs())


def test_a_name_a_postcondition_has_no_value_for_means_nothing_in_a_program() -> None:
    # capped says perm[i] < k with k neither a parameter nor a size of its
    # own, so natively k has no value and the claim is never evaluated. In
    # the program, k is the length of x, which touch names so; read as that,
    # the claim decided gather's requirement, and the compiled program read
    # past x where the native one was refused.
    (requirement,) = wrong.capped_then_gather.term.requirements
    assert not requirement.decided

    def inputs():
        return {
            "perm": Arr.zeros(4, dtype=np.int64),
            "x": Arr.from_numpy(np.arange(4.0)),
            "y": Arr.zeros(4),
        }

    with pytest.raises(ValueError, match=r"perm\[0\] is 4"):
        wrong.capped_then_gather(**inputs())
    with pytest.raises(ValueError, match="stops before gather"):
        LoopyExecutor().run(wrong.capped_then_gather, **inputs())


def test_a_hypothesis_never_speaks_of_the_claims_own_binders() -> None:
    # scan_at_q's q is free, and the layout requirement is a claim over a
    # binder the composition also calls q: read as that binder, one row's
    # equation would have been every row's.
    (requirement,) = wrong.scanned_at_q.term.requirements
    assert requirement.kind == "layout" and not requirement.decided
    q_, off_, cnt_ = Var("q"), Var("off"), Var("cnt")
    one_row = Hypothesis(
        LogicalAnd(
            (
                Comparison(Subscript(off_, 0), "==", 0),
                Comparison(
                    Subscript(off_, q_),
                    "==",
                    Subscript(off_, q_ - 1) + Subscript(cnt_, q_ - 1),
                ),
            )
        ),
        "one row nobody named",
    )
    found = discharge(
        LAYOUT, _layout_goal(), [one_row], integral={"off", "cnt"}, known={"n"},
        nonneg={"n"},
    )
    assert not found.decided


def test_a_size_only_an_element_sort_names_is_renamed_apart() -> None:
    # Both calls of scan_flat name their buffer nnz, which no axis of
    # scan_flat is as long as. Taken as one name, the two buffers would be
    # one size, and the compiled program would refuse val2 of another length.
    types = dict(wrong.two_buffers.term.params)
    first, second = types["val"].axes[0], types["val2"].axes[0]
    assert render(first) != render(second)
    assert render(types["off"].dtype.bound) == f"{render(first)} + 1"
    assert render(types["off2"].dtype.bound) == f"{render(second)} + 1"

    def matrix(counts, seed):
        rng = np.random.default_rng(seed)
        data = travel.csr(counts, seed)
        data["wt"] = data.pop("val")
        data["val"] = Arr.from_numpy(rng.normal(size=sum(counts)))
        return data

    inputs = {
        **matrix([2, 0, 3], 0),
        **{f"{name}2": value for name, value in matrix([1, 1], 1).items()},
    }
    fact = LoopyExecutor().differential(
        wrong.two_buffers, Schedule(wrong.two_buffers), inputs
    )
    assert fact.status is Status.TESTED, fact.provenance


# }}}


# {{{ what no run bears out is checked all the same


def _permutation_inputs():
    return {
        "perm": Arr.zeros(4, dtype=np.int64),
        "x": Arr.from_numpy(np.arange(4.0)),
        "y": Arr.zeros(4),
    }


def test_a_requirement_decided_under_a_refuted_postcondition_is_checked() -> None:
    # #115: liar says perm[i] == n - 1 - i and writes i + 1. Its runs refute
    # that, and gather's requirement, decided under it, skipped its check:
    # the compiled program read x[4], where the native gather is refused.
    (post,) = [fact for fact in wrong.liar.facts() if fact.kind == "postcondition"]
    assert post.status is Status.REFUTED
    term = wrong.lied_to.term
    (requirement,) = term.requirements
    assert requirement.decided
    assert requirement.flag is not None
    assert "checked all the same, since the postcondition of liar is refuted" in (
        requirement.reason
    )
    assert term.checks == ((requirement.flag, requirement.message),)

    with pytest.raises(ValueError, match=r"perm\[3\] is 4"):
        wrong.lied_to(**_permutation_inputs())
    with pytest.raises(ValueError, match="stops before gather") as compiled:
        LoopyExecutor().run(wrong.lied_to, **_permutation_inputs())
    assert "the postcondition of liar is refuted" in str(compiled.value)
    with pytest.raises(CheckFailed, match="stops before gather"):
        interpret(term, _permutation_inputs())

    # The ledger keeps what isl decided, worth what it rests on, and says
    # that the compiled program checks it.
    (fact,) = [f for f in wrong.lied_to.facts() if f.kind == "requirement"]
    assert fact.statement.endswith("(checked when it runs)")
    assert "stops before gather" in fact.provenance["checked"]
    assert decided(fact).status is Status.DECIDED
    (restated,) = [
        f for f in wrong.lied_to.facts() if f.kind == "postcondition-in-scope"
    ]
    assert restated.id in fact.rests_on


def test_a_postcondition_of_a_body_its_term_does_not_compute_is_checked() -> None:
    # two_faced's postcondition holds of its body, and its term, which the
    # compiled program runs, counts up to n: gather's requirement, decided
    # under the postcondition, skipped its check, and the compiled program
    # read x[n] where the native one ran.
    facts = {fact.kind: fact for fact in wrong.two_faced.facts()}
    assert facts["postcondition"].status is Status.TESTED
    assert facts["trace-faithful"].status is Status.REFUTED
    term = wrong.faced.term
    (requirement,) = term.requirements
    assert requirement.decided and requirement.flag is not None
    assert (
        "that the term of two_faced computes what its body computes, on which "
        "its postcondition was tested, is refuted"
    ) in requirement.reason
    # The fact rests on the callee's trace-faithful fact, as well as on the
    # restatement of its postcondition.
    (fact,) = [f for f in wrong.faced.facts() if f.kind == "requirement"]
    assert facts["trace-faithful"].id in fact.rests_on

    wrong.faced(**_permutation_inputs())
    with pytest.raises(ValueError, match="stops before gather"):
        LoopyExecutor().run(wrong.faced, **_permutation_inputs())


def test_a_theorems_binder_does_not_capture_the_size_it_is_instantiated_at() -> None:
    # bounded says f(a) <= n for its own binder a. Instantiated at n = a, a
    # size of the program spelled like that binder, it said perm[a] <= a of
    # the binder, which is false of up_to_a's cells, and decided gather's
    # requirement under a true theorem and a true postcondition: the
    # compiled program read x[4].
    (requirement,) = wrong.captured.term.requirements
    (instance,) = [
        h for h in requirement.offered if h.source.startswith("bounded at")
    ]
    said = render(instance.claim)
    assert said.startswith("forall a_0 in Fin(a). perm[a_0] <= a and")
    assert not requirement.decided
    assert requirement.flag is not None

    with pytest.raises(ValueError, match=r"perm\[3\] is 4"):
        wrong.captured(**_permutation_inputs())
    with pytest.raises(ValueError, match="stops before gather"):
        LoopyExecutor().run(wrong.captured, **_permutation_inputs())


def test_a_natural_array_an_earlier_call_wrote_is_a_requirement() -> None:
    # clamp's contract checks that src holds naturals, and below_zero leaves
    # -4 in it: natively clamp is refused, and compiled nothing checked src,
    # so clamp ran on the negative cells. Its postcondition, tested on the
    # runs its contract lets in, was then withheld, and gather's requirement
    # checked (#119). The Nat element sort is now a requirement of clamp's,
    # checked before it, so the compiled program stops where the native one
    # is refused; and gather's requirement is decided under clamp's
    # postcondition, which holds wherever the program gets past the check.
    (post,) = [fact for fact in wrong.clamp.facts() if fact.kind == "postcondition"]
    assert post.status is Status.TESTED
    natural, element = wrong.clamped.term.requirements
    assert (natural.call, natural.kind, natural.param, natural.array) == (
        "clamp",
        "nat",
        "src",
        "src",
    )
    assert not natural.decided
    assert natural.flag is not None
    assert natural.statement.startswith(
        "the elements of src are naturals where clamp is called at "
    )
    assert natural.reason.startswith(
        "the hypotheses that held at the call leave room for a cell that breaks "
        "it: "
    )
    assert "] = -1" in natural.reason
    assert render(natural.claim) == "forall c0 in Fin(n). src[c0] >= 0"
    assert (element.call, element.kind) == ("gather", "element")
    assert element.decided and element.flag is None
    assert [h.source.split(",")[0] for h in element.used] == [
        "the postcondition of clamp"
    ]

    inputs = {**_permutation_inputs(), "src": Arr.zeros(4, dtype=np.int64)}
    with pytest.raises(ValueError, match=r"src\[0\] is -4"):
        wrong.clamped(**{name: value.copy() for name, value in inputs.items()})
    with pytest.raises(ValueError, match="stops before clamp") as caught:
        LoopyExecutor().run(
            wrong.clamped, **{name: value.copy() for name, value in inputs.items()}
        )
    assert "an element of src is not a natural" in str(caught.value)
    with pytest.raises(CheckFailed, match="stops before clamp"):
        interpret(
            wrong.clamped.term,
            {name: value.copy() for name, value in inputs.items()},
        )


def test_a_natural_array_a_postcondition_describes_is_decided() -> None:
    # counted leaves src[i] == i, so clamp's requirement is decided under
    # its postcondition, and gather's under clamp's: no checked point.
    natural, element = wrong.counted_then_clamped.term.requirements
    assert natural.kind == "nat" and natural.decided and natural.flag is None
    assert [h.source.split(",")[0] for h in natural.used] == [
        "the postcondition of counted"
    ]
    assert element.decided and element.flag is None
    assert not wrong.counted_then_clamped.term.checks
    inputs = {**_permutation_inputs(), "src": Arr.zeros(4, dtype=np.int64)}
    native = {name: value.copy() for name, value in inputs.items()}
    compiled = {name: value.copy() for name, value in inputs.items()}
    wrong.counted_then_clamped(**native)
    LoopyExecutor().run(wrong.counted_then_clamped, **compiled)
    for name in ("src", "perm", "y"):
        assert compiled[name].numpy().tolist() == native[name].numpy().tolist(), name
    (fact,) = [
        fact
        for fact in wrong.counted_then_clamped.facts()
        if fact.kind == "requirement" and fact.provenance["requirement"] == "nat"
    ]
    assert fact.id.endswith(":clamp:nat:src")
    assert fact.rests_on
    assert all(".counted@" in identifier for identifier in fact.rests_on)


@pytest.mark.parametrize(
    ("prog", "arguments"),
    [(wrong.narrowed, ("perm", "x", "y")), (wrong.narrowed_made, ("x", "y"))],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_a_checked_point_reads_a_value_past_32_bits_as_written(prog, arguments) -> None:
    # past_32_bits writes 2**32 + i into perm, which gather's contract refuses
    # natively. The compiled program stored it in 32 bits, as i, and the
    # checked point between the calls read a point of Fin(n): gather ran
    # where the native one is refused (#128). An integral array a checked
    # point reads is stored in 64 bits, so the point reads what was written.
    assert prog.term.checked_arrays == frozenset({"perm"})
    code = emit_code(prog)
    assert "int64_t *__restrict__ perm" in code or "int64_t perm[" in code
    assert "(int32_t) (4294967296 + i)" not in code

    def inputs():
        made = _permutation_inputs()
        return {name: made[name] for name in arguments}

    with pytest.raises(ValueError, match=r"perm\[0\] is 4294967296"):
        prog(**inputs())
    with pytest.raises(ValueError, match="stops before gather") as caught:
        LoopyExecutor().run(prog, **inputs())
    assert "an element of perm is not a point of Fin(n)" in str(caught.value)


def test_a_checked_array_passed_narrower_than_64_bits_is_refused_compiled() -> None:
    # The native run computes in the array it is given: a 32-bit perm narrows
    # 2**32 + i before gather's contract reads it, and the compiled program,
    # which stores perm in 64 bits for its check, checks 2**32 + i. The two
    # runs would check two values, so the compiled run refuses such a perm,
    # as it refuses an array not stored as its sort is (Codex on #138).
    inputs = {**_permutation_inputs(), "perm": Arr.zeros(4, dtype=np.int32)}
    with pytest.raises(ValueError) as caught:
        LoopyExecutor().run(wrong.narrowed, **inputs)
    message = str(caught.value)
    assert message.startswith(
        "the argument perm is stored as int32, and a checked point of the "
        "program reads perm between two calls"
    )
    assert message.endswith("Pass perm as int64")
    # Passed in 64 bits, the same program stops at its check.
    inputs = {**_permutation_inputs(), "perm": Arr.zeros(4, dtype=np.int64)}
    with pytest.raises(ValueError, match="stops before gather"):
        LoopyExecutor().run(wrong.narrowed, **inputs)


def test_a_checked_array_made_narrower_than_64_bits_is_refused() -> None:
    # The same through an array the program makes: given int32 there, it is
    # refused where the program is composed; made like a parameter, the
    # parameter is refused when the compiled program is run.
    @program
    def made_narrow(x, y):
        perm = Arr.zeros_like(x, dtype=np.int32)
        wrong.past_32_bits(perm)
        wrong.gather(perm, x, y)

    with pytest.raises(TraceError) as caught:
        made_narrow.term  # noqa: B018 - composing it is the test
    assert "as an array of int32, and a checked point of the program reads" in (
        str(caught.value)
    )
    assert str(caught.value).endswith("Pass Arr.zeros_like dtype=int64")

    @program
    def made_like(index, x, y):
        perm = Arr.zeros_like(index)
        wrong.past_32_bits(perm)
        wrong.gather(perm, x, y)
        wrong.gather(index, x, y)

    assert made_like.term.checked_arrays == frozenset({"perm"})
    assert dict(made_like.term.temporaries_like) == {"perm": "index"}
    inputs = {
        "index": Arr.zeros(4, dtype=np.int32),
        "x": Arr.from_numpy(np.arange(4.0)),
        "y": Arr.zeros(4),
    }
    with pytest.raises(ValueError) as caught:
        LoopyExecutor().run(made_like, **inputs)
    message = str(caught.value)
    assert message.startswith(
        "the argument index is stored as int32, and the program makes perm with "
        "Arr.zeros_like from it"
    )
    assert message.endswith(
        "Give that Arr.zeros_like dtype=int64, or pass index as int64"
    )


def test_a_checked_array_is_64_bits_whatever_its_sort_holds_natively(
    monkeypatch,
) -> None:
    # Since #101 the compiled program stores Nat and Int in 64 bits anyway,
    # and Fin[m] in 32 but where a checked point reads it (#128).
    from loopty.ir import contract
    from loopty.ir.contract import array_storage, checked_storage, compiled_storage

    term = wrong.clamped.term
    assert term.checked_arrays == frozenset({"src"})
    types = term.array_types
    assert array_storage(term, "src", types["src"].dtype) == np.int64
    assert compiled_storage(types["src"].dtype) == np.int64
    assert array_storage(term, "perm", types["perm"].dtype) == np.int32
    narrowed = wrong.narrowed.term
    fin = narrowed.array_types["perm"].dtype
    assert compiled_storage(fin) == np.int32
    assert array_storage(narrowed, "perm", fin) == np.int64

    # The checked point reads src as the compiled program stores it, so a
    # narrower src is refused by the check's own rule, not by the storage
    # rule of its sort, which is int64 for Nat today: under the rule before
    # #101, which took any signed integer of 32 bits or more for a Nat, the
    # compiled run refuses it all the same.
    for dtype in (np.int32, np.uint32, np.uint64):
        with pytest.raises(ValueError, match="Pass src as int64"):
            checked_storage(term, {"src": Arr.zeros(4, dtype=dtype)})
    checked_storage(term, {"src": Arr.zeros(4, dtype=np.int64)})

    def any_wide_signed(sort, dtype) -> bool:
        got = np.dtype(dtype)
        if contract.integral_sort(sort):
            return got.kind == "i" and got.itemsize >= 4
        return got == contract.native_storage(sort)

    monkeypatch.setattr(contract, "holds_natively", any_wide_signed)
    inputs = {
        **_permutation_inputs(),
        "src": Arr.zeros(4, dtype=np.int32),
    }
    with pytest.raises(ValueError) as caught:
        LoopyExecutor().run(wrong.clamped, **inputs)
    assert str(caught.value).startswith(
        "the argument src is stored as int32, and a checked point of the "
        "program reads src between two calls"
    )


def test_an_array_no_checked_point_reads_keeps_its_storage() -> None:
    # number's postcondition decides gather's requirement, so nothing reads
    # perm between the calls, and it is stored as Fin(n) is, 32 bits.
    assert travel.permuted.term.checked_arrays == frozenset()
    assert "int32_t *__restrict__ perm" in emit_code(travel.permuted)


def test_a_requirement_decided_under_an_axiom_is_checked_all_the_same() -> None:
    term = wrong.picked_on_a_citation.term
    (requirement,) = term.requirements
    assert requirement.decided
    assert any(
        h.source.startswith("scan_monotone_cited at") for h in requirement.used
    )
    assert "the cited claim scan_monotone_cited is assumed on its source" in (
        requirement.reason
    )
    assert term.checks
    inputs = {
        "cnt": Arr.from_numpy(np.array([1, 0, 1], dtype=np.int64)),
        "off": Arr.zeros(4, dtype=np.int64),
        "x": Arr.from_numpy(np.arange(4.0)),
        "y": Arr.zeros(4),
    }
    fact = LoopyExecutor().differential(
        wrong.picked_on_a_citation, Schedule(wrong.picked_on_a_citation), inputs
    )
    assert fact.status is Status.TESTED, fact.provenance


# }}}


def test_requirement_prerequisites_have_readable_labels_without_changing_identity():
    from lanky.ledger import Fact

    from loopty.verify.typing import requirement_facts

    requirements = requirement_facts(travel.flat.term, "flat")
    requirement = next(f for f in requirements if f.provenance["param"] == "off")
    result = Fact(
        "dependent", "in-bounds", "access is in bounds", owner="flat",
        status=Status.DECIDED, rests_on=(requirement.id,),
    )
    found = Ledger([requirement, result])
    label = requirement.provenance["label"]
    assert label == "flat.weigh_flat: layout off"
    assert f"decided under {label}" in found.render()
    assert found.support(result).effective is Status.ASSUMED
    assert found.to_dicts()[-1]["under"] == [requirement.id, *requirement.rests_on]


def test_nested_program_citations_apply_only_inside_the_enclosing_call():
    @program
    def wrapped(cnt, off, x, y):
        travel.picked(cnt, off, x, y)

    @program
    def beside(cnt, off, x, y, off2, y2):
        wrapped(cnt, off, x, y)
        travel.picked_alone(cnt, off2, x, y2)

    nested, sibling = beside.term.requirements
    assert nested.decided and nested.flag is None
    assert travel.scan_monotone_int.fact_id in {
        identifier for h in nested.used for identifier in h.rests_on
    }
    assert not sibling.decided and sibling.flag is not None
    assert all(
        travel.scan_monotone_int.fact_id not in h.rests_on for h in sibling.offered
    )
    inputs = travel.example_inputs()["picked"]
    fact = LoopyExecutor().differential(wrapped, Schedule(wrapped), inputs)
    assert fact.status is Status.TESTED, fact.provenance
