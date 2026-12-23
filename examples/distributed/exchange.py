"""Exchange a boundary value using synchronous nonblocking sends and receives."""

from __future__ import annotations

import argparse

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.progress import check_progress

MATCHES = (("send0", "receive1"), ("send1", "receive0"))


def exchange(early_wait=False):
    events = []
    for rank in ("0", "1"):
        send = Event("send" + rank, rank, reads=("out" + rank,), asynchronous=True)
        receive = Event(
            "receive" + rank, rank, writes=("in" + rank,), asynchronous=True
        )
        sent = Event("sent" + rank, rank, completes=(send.name,))
        received = Event("received" + rank, rank, completes=(receive.name,))
        events.extend(
            (send, sent, receive, received)
            if early_wait
            else (send, receive, sent, received)
        )
    return ExecutionPlan(tuple(events))


def run_mpi():
    import numpy as np
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.size != 2:
        raise ValueError("run this example with exactly two ranks")
    plan = exchange()
    check_progress(plan, MATCHES).require()
    rank = str(comm.rank)
    peer = 1 - comm.rank
    outgoing = np.array([comm.rank + 10], dtype=np.int32)
    incoming = np.zeros_like(outgoing)
    requests = {}
    for event in plan.events:
        if event.agent != rank:
            continue
        if event.name == "send" + rank:
            requests[event.name] = comm.Issend(outgoing, dest=peer, tag=7)
        elif event.name == "receive" + rank:
            requests[event.name] = comm.Irecv(incoming, source=peer, tag=7)
        else:
            for name in event.completes:
                requests.pop(name).Wait()
    assert not requests and incoming[0] == peer + 10
    print(f"Rank {rank} received {incoming[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi", action="store_true")
    if parser.parse_args().mpi:
        run_mpi()
    else:
        for early in (True, False):
            result = check_progress(exchange(early), MATCHES)
            print(
                "Cycle" if result.cycle else "Complete", result.cycle or result.prefix
            )


def walkthrough():
    """Derive both interactive traces from the checked plans."""
    traces = {}
    for key, early in (("early", True), ("fixed", False)):
        plan = exchange(early)
        result = check_progress(plan, MATCHES)
        traces[key] = dict(
            ranks=[[e.name for e in plan.events if e.agent == r] for r in ("0", "1")],
            prefix=list(result.prefix),
            cycle=list(result.cycle),
        )
    return traces
