"""The TLA+ models of Loopty's plans: they pass, and a planted error is found.

``verified/Steps.tla`` says what the models mean and ``verified/plan_models.py``
makes them from the plans. Every model is explored here in Python. Where
``LOOPTY_TLC_JAR`` names ``tla2tools.jar``, TLC checks each of them too, and has
to come to the same answer and the same number of states.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("loopy")

ROOT = Path(__file__).resolve().parent.parent
sys.path += [
    str(ROOT / part)
    for part in ("verified", "tests/kernels")
    if str(ROOT / part) not in sys.path
]

import model_plans as plans  # noqa: E402
from plan_models import CannotModel, Model  # noqa: E402

from loopty import IllegalCast  # noqa: E402
from loopty.schedule.storage import UnsupportedStoragePlan  # noqa: E402

WRONG, RACE, STUCK, FINE = "RightReads", "NoRace", "stuck", "passes"


def explore(model: Model) -> tuple[str, int]:
    """Run the steps in every order they allow: the first failure, and the states."""
    steps = dict(enumerate(model.steps, 1))
    start = (frozenset(), tuple(sorted(dict.fromkeys(model.cells, "nothing").items())))
    seen, layer = {start}, [start]
    while layer:
        coming = []
        for done, cells in layer:
            memory = dict(cells)
            ready = [
                k for k, s in steps.items() if k not in done and s.after <= done
            ]
            for k in ready:
                if any(memory[cell] != value for cell, value in steps[k].reads):
                    return WRONG, len(seen)
            for a in ready:
                puts = {c for c, _ in steps[a].writes | steps[a].copies}
                for b in ready:
                    gets = {c for c, _ in steps[b].writes | steps[b].copies}
                    gets |= {c for c, _ in steps[b].reads}
                    gets |= {c for _, c in steps[b].copies}
                    if a != b and puts & gets:
                        return RACE, len(seen)
            if not ready and len(done) < len(steps):
                return STUCK, len(seen)
            for k in ready:
                after = {**memory, **dict(steps[k].writes)}
                after.update({to: memory[at] for to, at in steps[k].copies})
                state = (done | {k}, tuple(sorted(after.items())))
                if state not in seen:
                    seen.add(state)
                    coming.append(state)
        layer = coming
    return FINE, len(seen)


#: Each planted error with what has to notice it.
PLANTED: dict[str, tuple[Callable[[], Model], str]] = {
    "no barrier between write and read": (lambda: plans.without_barrier(1), WRONG),
    "no barrier before the row is reused": (lambda: plans.without_barrier(0), RACE),
    "an item that skips a barrier": (
        lambda: plans.work_group().waiting("barrier 2", more=["barrier 2"]), STUCK,
    ),
    "two windows on one cell": (plans.windows_on_one_cell, WRONG),
    "two live buffers on the same bytes": (
        lambda: plans.arena_with("b", offset=plans.offset("a")), WRONG,
    ),
    "a buffer given up one stage early": (
        lambda: plans.arena_with("total", last_read=4), WRONG,
    ),
    "a halo one cell short on the left": (lambda: plans.stream((0, 1)), WRONG),
    "a halo one cell short on the right": (lambda: plans.stream((1, 0)), WRONG),
    "a slot filled while it is in use": (
        lambda: plans.stream(engine=plans.NoReuseWait), RACE,
    ),
    "a copy that waits for its own reader": (
        lambda: plans.stream().waiting(
            "copy x of chunk 3 in", more=["compute chunk 3"]
        ),
        STUCK,
    ),
    "a ring one slot short": (plans.ring_one_short, WRONG),
}


@pytest.mark.parametrize("name", plans.MODELS)
def test_the_plan_passes(name: str) -> None:
    model = plans.MODELS[name]()
    assert model.name == name
    assert explore(model)[0] == FINE


def test_a_ring_read_before_it_is_written_needs_one_slot_less() -> None:
    """``ring_buffer`` keeps as many slots as reads after the write would need."""
    assert explore(plans.ring_one_short(plans.chebyshev))[0] == FINE


@pytest.mark.parametrize("name", PLANTED)
def test_a_planted_error_is_found(name: str) -> None:
    make, reason = PLANTED[name]
    assert explore(make())[0] == reason


@pytest.mark.parametrize("make", [plans.arena_of_late_zeros, plans.arena_of_rows])
def test_arenas_that_shared_a_buffer_in_use(make) -> None:
    """Issues 801 and 802, which these models found."""
    assert explore(make())[0] == FINE


#: Plans of open issues, as Loopty makes them. Once the issue is fixed, the plan is
#: right or it is refused.
OPEN = {
    "772": plans.windows_aliased,
    "762": lambda: plans.restarted_ring("registers"),
}


@pytest.mark.parametrize("issue", OPEN)
@pytest.mark.xfail(
    raises=AssertionError, reason="the plan is wrong, see the issue", strict=False
)
def test_the_plan_of_an_open_issue(issue: str) -> None:
    try:
        model = OPEN[issue]()
    except (IllegalCast, UnsupportedStoragePlan):
        return
    assert explore(model)[0] == FINE


def test_the_engine_asks_for_the_waits_that_the_proof_uses() -> None:
    """``Before`` in ``verified/Storage.lean`` has these four waits."""
    model, slots = plans.stream(), 2
    names = {
        "in": "copy x of chunk {} in", "run": "compute chunk {}",
        "out": "copy y of chunk {} out",
    }
    for before, after, apart in (
        ("in", "run", 0), ("run", "out", 0), ("run", "in", slots), ("out", "run", slots)
    ):
        for chunk in range(5 - apart):
            first = model.named(names[before].format(chunk))
            second = model.named(names[after].format(chunk + apart))
            assert first in model.steps[second - 1].after


def test_what_the_models_do_not_say_is_refused() -> None:
    with pytest.raises(CannotModel, match="reads data"):
        term = plans.Schedule(plans.gathered).term
        plans.plan_models.ring(term, term, {"n": 2})
    with pytest.raises(CannotModel, match="cannot be written"):
        Model('a"b', 'quoted "text"', ()).tla()


# {{{ TLC


@pytest.fixture(scope="module")
def tlc(tmp_path_factory: pytest.TempPathFactory) -> Callable[[Model, str], str]:
    """Run TLC on a model with one of its two configurations."""
    jar, java = os.environ.get("LOOPTY_TLC_JAR"), shutil.which("java")
    if not jar or java is None:
        if os.environ.get("LOOPTY_TLC_REQUIRED"):
            pytest.fail("LOOPTY_TLC_REQUIRED is set, but there is no TLC to run")
        pytest.skip("LOOPTY_TLC_JAR does not name tla2tools.jar, or there is no java")

    def run(model: Model, question: str) -> str:
        directory = tmp_path_factory.mktemp(model.name)
        model.write(directory)
        # Progress is a question of its own, so TLC's check for deadlock is off.
        done = subprocess.run(
            [java, "-Xmx512m", "-XX:+UseSerialGC", "-cp", str(Path(jar).resolve()),
             "tlc2.TLC", "-workers", "1", "-deadlock", "-metadir", "states",
             "-config", f"{model.name}.{question}.cfg", model.name],
            cwd=directory, capture_output=True, text=True, timeout=120,
        )
        assert re.search(r"\d+ distinct states found", done.stdout), done.stdout
        return done.stdout

    return run


@pytest.mark.parametrize("name", plans.MODELS)
def test_tlc_agrees_that_the_plan_passes(name: str, tlc: Any) -> None:
    model = plans.MODELS[name]()
    states = explore(model)[1]
    for question in ("safety", "progress"):
        said = tlc(model, question)
        assert "No error has been found" in said, said
        assert f" {states} distinct states found" in said, said


@pytest.mark.parametrize("name", PLANTED)
def test_tlc_gives_a_counterexample_to_a_planted_error(name: str, tlc: Any) -> None:
    make, reason = PLANTED[name]
    if reason == STUCK:
        assert "Temporal properties were violated" in tlc(make(), "progress")
        assert "No error has been found" in tlc(make(), "safety")
    else:
        said = tlc(make(), "safety")
        assert re.search(r"Invariant (RightReads|NoRace) is violated", said), said
        assert re.search(r"State \d+: ", said), said


# }}}
