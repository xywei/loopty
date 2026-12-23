"""stop collective · Decide when to stop an iterative solver.

Install Loopty, Lanky and NumPy. Run python stop_collective.py on one CPU.
Optional experiments:
    python stop_collective.py --vector          (also needs GCC or Clang)
    mpiexec -n 4 python stop_collective.py --mpi  (also needs mpi4py and MPI)
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from operator import add

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.pipeline.instructions import Group
from loopty.stdlib.collectives import reduce
from loopty.stdlib.host_vectors import vectorize


# 1. Suppose four workers each own a row of errors. Stop when the length
# of the entire error vector is at most 6. Squaring both sides gives the
# equivalent test "sum of squared errors <= 36" for real, finite data.
@kernel
def energy(
    x: Arr[Fin[m], Fin[n], Real],
    y: Arr[Fin[m], Real],
):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] * x[i, j] for j in x.dom[i])


ERRORS = np.array(
    [
        [3.0, 4.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -2.0, 0.0, 0.0],
        [1.0, -1.0, 1.0, -1.0, 1.0],
        [0.0, 2.0, 0.0, -2.0, 0.0],
    ]
)
TEAM = Group("rows", ("a", "b", "c", "d"))


# 2. Deal with multiple workers. A reduction combines contributions
# until one worker has the result. A broadcast sends it back to the rest.
# Together they implement an all-reduce, so every worker can decide.
def decision(tree=True):
    # The default ordered fold adds (((a+b)+c)+d). A tree first adds
    # a+b and c+d independently, then combines the two. After each round
    # each surviving value represents a separate interval of workers.
    # Joining adjacent intervals covers every worker once and preserves
    # order. This proves equality for associative operations on exact
    # data. The permission below accepts regrouping of floating-point
    # sums, whose final bits may differ. All our small sums are exact.
    return reduce(TEAM, add, tree=tree, reassociate=tree).broadcast()


# 3. Optional local schedule. Four lanes handle four consecutive columns
# together. The fifth occupies one lane in the next group. masked=True
# excludes the three missing terms. Each lane adds its own squares before
# the lanes are combined. Permission for this regrouping belongs to the
# local kernel. The collective's permission covers only the worker sums.
def vectors():
    plan = Schedule(energy).realize(energy.y, tree=True)
    return vectorize(plan, energy.j, width=4, masked=True)


def local(rows, *, vector=False):
    out = np.empty(len(rows))
    if vector:
        vectors().compiled()(x=rows, y=out)
    else:
        energy(x=Arr.from_numpy(rows), y=Arr.from_numpy(out))
    return out


def simulate(vector=False):
    parts = dict(zip(TEAM.members, local(ERRORS, vector=vector), strict=True))
    assert all(total <= 36 for total in parts.values())
    ordered = decision(False).evaluate(parts)
    result = decision().evaluate(parts)
    expected = np.sum(ERRORS**2)
    assert result == ordered == dict.fromkeys(TEAM.members, expected)
    print("Local sums", list(map(float, parts.values())))
    print("Global sum", expected, "Stop?", bool(expected <= 36))
    return result


# 4. Optional MPI adapter. The checked protocol names participants,
# buffers, message partners and wait points. Walk the same events as
# the timeline and execute only those assigned to this rank.
def distributed(vector=False):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.size != len(TEAM.members):
        raise ValueError("run this example with four ranks")
    op = decision()
    who = TEAM.members[comm.rank]
    mine = ERRORS[comm.rank : comm.rank + 1]
    buffers = {op.slot(who): local(mine, vector=vector)}
    protocol = op.protocol
    protocol.check().require()
    events = {e.name: e for e in protocol.plan.events}
    requests = {}
    partners = {}
    for tag, (send, receive) in enumerate(protocol.matches):
        partners[send] = (TEAM.members.index(events[receive].agent), tag)
        partners[receive] = (TEAM.members.index(events[send].agent), tag)
    for e in protocol.plan.events:
        if e.agent != who:
            continue
        for issue in e.completes:
            requests.pop(issue).Wait()
        if e.asynchronous:
            peer, tag = partners[e.name]
            if e.reads:
                requests[e.name] = comm.Issend(buffers[e.reads[0]], dest=peer, tag=tag)
            else:
                data = np.empty(1, dtype=np.float64)
                buffers[e.writes[0]] = data
                requests[e.name] = comm.Irecv(data, source=peer, tag=tag)
        elif e.writes:
            # A merge reads the worker's subtotal and its completed inbox.
            left, right = e.reads
            buffers[e.writes[0]] = op.combine(buffers[left], buffers[right])
    assert not requests
    total = buffers[op.slot(who)][0]
    # Independent check using the built-in MPI collective, outside the plan.
    expected = comm.allreduce(float(np.sum(mine**2)), op=MPI.SUM)
    assert total == expected == 42
    print(who, "Global sum", total, "Stop?", bool(total <= 36))


def walkthrough():
    plan = vectors().schedule
    for i in (0, 3):
        yield plan.explain(point={"i": i}, sizes={"m": 4, "n": 5})


def timelines():
    yield "Left fold and broadcast", decision(False).protocol
    yield "Tree and broadcast", decision().protocol


def implementation():
    collective = decision()
    count = len(collective.transfers)
    return {
        "Communicated values": f"{count} doubles, {count * 8} bytes of payload.",
        "Owners": f"First {collective.root}, then all four workers.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector", action="store_true")
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    if args.mpi:
        distributed(args.vector)
    else:
        simulate(args.vector)
