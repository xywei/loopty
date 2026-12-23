"""Effects follow the allocation and physical offset, across roles and tiles."""

from dataclasses import replace

import pytest
from examples.accelerator import adapter

from loopty.pipeline.effects import Event, Sync, check
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.physical import View, transfer_event


@pytest.fixture(scope="module")
def moves():
    return adapter.lower(19).moves


@pytest.fixture
def views(moves):
    dma, load = moves[0]
    return {
        dma.source.memory: View("input"),
        dma.destination.memory: View("cluster0/sram"),
        load.destination.memory: View("group0/rf"),
    }


def test_reuse_after_permuted_transfer(moves, views):
    dma, load = moves[0]
    issue = transfer_event("issue", "dma", dma, bindings=views, asynchronous=True)
    take = transfer_event("load", "worker", load, bindings=views)
    assert issue.writes == take.reads == View("cluster0/sram").resources(range(8))
    assert dma.writes != tuple(range(8))
    wait = Event("wait", "worker", completes=("issue",))
    agents = ("dma", "worker")
    prefix = ExecutionPlan(
        (issue, wait, take), (Sync("issue", "wait", participants=agents),)
    )
    for t in (1, 2):
        refill = transfer_event("next", "dma", moves[t][0], bindings=views)
        candidate = prefix.then(ExecutionPlan((refill,)))
        if t == 1:
            candidate.check().require()
        else:
            assert candidate.check().witness.resource == "cluster0/sram[0]"
            release = Sync("load", "next", participants=agents, resources=take.reads)
            prefix.then(ExecutionPlan((refill,)), syncs=(release,)).check().require()


def test_partial_alias_and_replica(moves, views):
    dma, load = moves[0]
    put = transfer_event("put", "a", dma, bindings=views)
    # A different pool maps its last stage to a shifted view of the first.
    remap = {
        **views,
        load.source.memory: View("cluster1/sram"),
        load.destination.memory: View("cluster0/sram", base=7),
    }
    write = transfer_event("write", "b", load, bindings=remap)
    assert check((put, write)).witness.resource == "cluster0/sram[7]"
    remap[load.destination.memory] = View("cluster1/rf")
    check((put, transfer_event("write", "b", load, bindings=remap))).require()


def test_fail_closed(moves, views):
    dma, _ = moves[0]
    with pytest.raises(ValueError, match="missing physical view"):
        transfer_event("copy", "a", dma, bindings={})
    with pytest.raises(ValueError, match="overlap"):
        transfer_event(
            "copy",
            "a",
            dma,
            bindings={**views, dma.source.memory: View("cluster0/sram")},
        )
    for writes in ((-1,), (0,) * 8, (False, *dma.writes[1:]), (16, *dma.writes[1:])):
        with pytest.raises(ValueError):
            transfer_event("copy", "a", replace(dma, writes=writes), bindings=views)
    with pytest.raises(ValueError):
        View("a", base=-1)
    assert View("a", base=3).resources([2, 1, 1]) == ("a[4]", "a[5]")
