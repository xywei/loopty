from dataclasses import replace

import pytest
from examples.accelerator import adapter
from examples.accelerator.ordering import ordering


@pytest.fixture(scope="module")
def program():
    return adapter.lower(19)


def test_prefetch_and_reuse(program):
    plan = ordering(program)
    assert [e.name for e in plan.events[:3]] == ["dma[0]", "dma[1]", "wait[0]"]
    plan.check().require()
    assert ordering(adapter.lower(0)).check().ok
    assert ordering(adapter.lower(42, layout=lambda i: i)).check().ok


def test_missing_release(program):
    plan = ordering(program)
    edges = tuple(edge for edge in plan.syncs if edge.after != "dma[2]")
    race = replace(plan, syncs=edges).check().witness
    assert (race.after, race.resource) == ("dma[2]", "sram[0]")


def test_missing_wait(program):
    code = tuple(op for op in program.code if (op.opcode, op.tile) != ("wait", 0))
    race = ordering(replace(program, code=code)).check().witness
    assert (race.before, race.reason) == ("dma[0]", "missing completion")


def test_overwriting_vector_before_store(program):
    code = list(program.code)
    store = code.pop(4)
    assert store.opcode == "square_store"
    code.insert(7, store)
    race = ordering(replace(program, code=code)).check().witness
    assert (race.before, race.after, race.resource) == (
        "square_store[0]",
        "load_release[1]",
        "rf",
    )


def test_reuse_before_release(program):
    code = list(program.code)
    code.insert(3, code.pop(5))
    race = ordering(replace(program, code=code)).check().witness
    assert (race.before, race.after) == ("load_release[0]", "dma[2]")


def test_wrong_bank(program):
    first, second, *rest = program.code
    code = (replace(first, writes=second.writes), second, *rest)
    with pytest.raises(ValueError, match="wrong SRAM bank"):
        ordering(replace(program, code=code))
