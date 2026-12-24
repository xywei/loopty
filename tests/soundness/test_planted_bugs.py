"""One bug planted for each transform and each kind of fact, to be refused.

The lists of transforms and of kinds are read from the code, so a new one without
a planted bug fails here until it has one, or a reason why it has none.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from lanky.ledger import Status

from loopty.verify.random_kernels.kernels import load
from soundness import planted_facts, planted_steps
from soundness.check import is_refusal, names
from soundness.fact_kinds import fact_kinds
from soundness.transforms import public_methods

pytest.importorskip("loopy")

#: Kinds whose false statement passes today, with the issue.
OPEN_FACTS: dict[str, int] = {}


def cases(table, open_issues) -> list:
    return [
        pytest.param(name, marks=pytest.mark.xfail(
            strict=True, reason=f"issue {open_issues[name]}")
        ) if name in open_issues else name
        for name in table
    ]


# {{{ transforms


@pytest.fixture(params=["first", "again"])
def start(request, tmp_path, monkeypatch) -> str:
    """The first schedule of a kernel, or one that starts from the build cache."""
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", str(tmp_path))
    return request.param


def take(pair: planted_steps.Pair, good: bool, start: str) -> None:
    from loopty import Schedule

    source, step = pair.version(good)
    knl = load(source)
    schedule = Schedule(knl, target=pair.target)
    if start == "again":
        schedule = Schedule(knl, target=pair.target)
        assert schedule.cached
    eval(step, names(schedule, knl, None))  # noqa: S307 - our own text


@pytest.mark.parametrize("method", planted_steps.PLANTED)
def test_a_step_without_the_bug_is_taken(method, start) -> None:
    if method == "tabulate":
        pytest.importorskip("mpmath")
    take(planted_steps.PLANTED[method], True, start)


@pytest.mark.parametrize("method", cases(planted_steps.PLANTED, planted_steps.OPEN))
def test_a_step_with_the_bug_is_refused(method, start) -> None:
    pair = planted_steps.PLANTED[method]
    with pytest.raises(Exception) as refusal:  # noqa: PT011 - says is the check
        take(pair, False, start)
    assert pair.says in str(refusal.value)


def test_every_public_method_has_a_planted_bug_or_a_reason() -> None:
    methods = set(public_methods())
    planted = {name.partition(",")[0] for name in planted_steps.PLANTED}
    excused = set(planted_steps.NO_BUG_TO_PLANT)
    assert not methods - planted - excused, "no planted bug, and no reason given"
    assert not (planted | excused) - methods, "no such method of Schedule"
    assert not planted & excused, "planted, and also excused"


# }}}


# {{{ facts


@pytest.mark.parametrize("kind", planted_facts.PLANTED)
def test_a_fact_that_holds_is_not_refuted(kind) -> None:
    if kind == "tabulation-table":
        pytest.importorskip("mpmath")
    facts = [fact for fact in planted_facts.PLANTED[kind](False) if fact.kind == kind]
    assert bool(facts) == (kind not in planted_facts.ONLY_REFUTED)
    assert not [fact for fact in facts if fact.status is Status.REFUTED]


@pytest.mark.parametrize("kind", cases(planted_facts.PLANTED, OPEN_FACTS))
def test_a_false_statement_is_refuted_or_refused(kind) -> None:
    try:
        facts = list(planted_facts.PLANTED[kind](True))
    except Exception as error:  # noqa: BLE001 - a refusal, or a slip in the case
        assert is_refusal(error), error
        fact = getattr(error, "fact", None)
        assert fact is None or fact.kind == kind
        return
    assert [f for f in facts if f.kind == kind and f.status is Status.REFUTED]


def test_every_kind_of_fact_has_a_planted_bug_or_a_reason() -> None:
    kinds, unread = fact_kinds()
    assert set(unread) == set(planted_facts.UNREAD), "where a kind cannot be read"
    made = set(kinds).union(*planted_facts.UNREAD.values())
    tables = [
        set(planted_facts.PLANTED), set(planted_facts.ELSEWHERE),
        set(planted_facts.NOTHING_TO_REFUTE),
    ]
    listed = set().union(*tables)
    assert not made - listed, "no planted bug, and no reason given"
    assert not listed - made, "loopty makes no such fact"
    assert len(listed) == sum(map(len, tables)), "listed twice"


@pytest.mark.parametrize("kind", planted_facts.ELSEWHERE)
def test_the_named_test_expects_a_refutation(kind) -> None:
    name, _, test = planted_facts.ELSEWHERE[kind].partition("::")
    text = (Path(__file__).parents[1] / name).read_text(encoding="utf-8")
    found = [
        node for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name == test
    ]
    assert found, "no such test"
    body = ast.get_source_segment(text, found[0]).lower()
    assert "refuted" in body or "raises(" in body or "check_candidate" in body


# }}}
