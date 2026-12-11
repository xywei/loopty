"""The parity waits of a TMA pipeline mean what they say.

A pipeline of ``S`` shared-memory slots has, per slot, a *full* barrier the
producer's copies complete and an *empty* barrier the consumers' releases
complete. Each barrier counts its completed phases, and a wait names a phase
by one bit, its parity: it passes once the barrier's count of completed
phases has the other parity. One bit tells two phases apart, not three, so a
wait means "the copy I want has landed" only if the producer is never more
than one round ahead on the slot, ``S`` tiles ahead of the slowest consumer
over the whole pipeline. That is the claim below, by induction over the steps
of any interleaving.

The model is one slot, as its barriers see it. Six counters, each a function
of the step: ``loads``, the copies the producer has started into the slot;
``landed``, the copies that have landed, which are the full barrier's
completed phases; ``seen0`` and ``seen1``, the waits each consumer warpgroup
has passed; ``done0`` and ``done1``, the releases each has made. The empty
barrier counts both warpgroups' arrivals, so it has completed
``(done0 + done1) // 2`` phases (each warpgroup's arrivals counted as one;
loopty decides separately that the barrier's count is both warpgroups'
threads). At each step every counter either stays or moves up by one under
the guard its barrier sets at the start of the step, so any subset of them
may move at once; the executions the hardware has, one barrier event at a
time, are among these.

The slot's index, the tile a wait is for and the phase bit loopty emits are
decided by isl for each schedule; this file proves what no schedule can
decide, that the bits are enough. Liveness, that no wait blocks forever, is
not claimed here.
"""

from __future__ import annotations

from lanky import by, claim, condition
from lanky.prelude import Fn, Nat


@condition
def one_slot(
    loads: Fn[Nat, Nat],
    landed: Fn[Nat, Nat],
    seen0: Fn[Nat, Nat],
    seen1: Fn[Nat, Nat],
    done0: Fn[Nat, Nat],
    done1: Fn[Nat, Nat],
    start: (loads[0] == 0) & (landed[0] == 0) & (seen0[0] == 0) & (seen1[0] == 0)
    & (done0[0] == 0) & (done1[0] == 0),
    load: all(
        (loads[t + 1] == loads[t])
        | ((loads[t + 1] == loads[t] + 1)
           & (((done0[t] + done1[t]) // 2) % 2 != (loads[t] + 1) % 2))
        for t in Nat
    ),
    land: all(
        (landed[t + 1] == landed[t])
        | ((landed[t + 1] == landed[t] + 1) & (landed[t] < loads[t]))
        for t in Nat
    ),
    wait0: all(
        (seen0[t + 1] == seen0[t])
        | ((seen0[t + 1] == seen0[t] + 1) & (landed[t] % 2 != seen0[t] % 2))
        for t in Nat
    ),
    wait1: all(
        (seen1[t + 1] == seen1[t])
        | ((seen1[t + 1] == seen1[t] + 1) & (landed[t] % 2 != seen1[t] % 2))
        for t in Nat
    ),
    release0: all(
        (done0[t + 1] == done0[t])
        | ((done0[t + 1] == done0[t] + 1) & (done0[t] < seen0[t]))
        for t in Nat
    ),
    release1: all(
        (done1[t + 1] == done1[t])
        | ((done1[t + 1] == done1[t] + 1) & (done1[t] < seen1[t]))
        for t in Nat
    ),
):
    """One slot of a TMA pipeline with two consumer warpgroups, step by step."""


with one_slot as (loads, landed, seen0, seen1, done0, done1,
                  start, load, land, wait0, wait1, release0, release1):

    @claim
    def bounded_lead() -> all(
        (landed[t] <= loads[t])
        & (loads[t] <= (done0[t] + done1[t]) // 2 + 1)
        & (seen0[t] <= landed[t]) & (seen1[t] <= landed[t])
        & (done0[t] <= seen0[t]) & (done1[t] <= seen1[t])
        & ((done0[t] + done1[t]) // 2 <= done0[t])
        & (done0[t] <= (done0[t] + done1[t]) // 2 + 1)
        & ((done0[t] + done1[t]) // 2 <= done1[t])
        & (done1[t] <= (done0[t] + done1[t]) // 2 + 1)
        for t in Nat
    ):
        """The producer is never more than one round ahead on a slot.

        Over the whole pipeline that is ``S`` tiles ahead of the slowest
        warpgroup: no copy starts into a slot before both warpgroups have
        released the tile before it there, no warpgroup is past a copy that
        has not landed, and the two warpgroups are never a round apart.
        """
        for t in bounded_lead.conclusion.domain:
            if t == 0:
                yield by(start)
            else:
                yield by(load[t - 1], land[t - 1], wait0[t - 1], wait1[t - 1],
                         release0[t - 1], release1[t - 1],
                         bounded_lead.conclusion[t - 1])

    @claim
    def warpgroup0_wait_names_its_copy() -> all(
        landed[t] == seen0[t] + 1 for t in Nat if landed[t] % 2 != seen0[t] % 2
    ):
        """When warpgroup 0's parity wait passes, the copy it waits for has landed,
        and no later one."""
        for t in warpgroup0_wait_names_its_copy.conclusion.domain:
            yield by(bounded_lead.conclusion[t])

    @claim
    def warpgroup1_wait_names_its_copy() -> all(
        landed[t] == seen1[t] + 1 for t in Nat if landed[t] % 2 != seen1[t] % 2
    ):
        """When warpgroup 1's parity wait passes, the copy it waits for has landed,
        and no later one."""
        for t in warpgroup1_wait_names_its_copy.conclusion.domain:
            yield by(bounded_lead.conclusion[t])

    @claim
    def acquire_names_both_releases() -> all(
        (done0[t] == loads[t]) & (done1[t] == loads[t])
        for t in Nat
        if ((done0[t] + done1[t]) // 2) % 2 != (loads[t] + 1) % 2
    ):
        """When the producer's parity wait passes, both warpgroups have released the
        slot's last tile."""
        for t in acquire_names_both_releases.conclusion.domain:
            yield by(bounded_lead.conclusion[t])

    @claim
    def a_landed_copy_is_never_missed() -> all(
        (landed[t] % 2 != seen0[t] % 2) & (landed[t] % 2 != seen1[t] % 2)
        for t in Nat
        if (landed[t] > seen0[t]) & (landed[t] > seen1[t])
    ):
        """Once the copy both warpgroups wait for has landed, both parity waits pass."""
        for t in a_landed_copy_is_never_missed.conclusion.domain:
            yield by(bounded_lead.conclusion[t])


@condition
def one_slot_one_warpgroup(
    loads: Fn[Nat, Nat],
    landed: Fn[Nat, Nat],
    seen: Fn[Nat, Nat],
    done: Fn[Nat, Nat],
    start: (loads[0] == 0) & (landed[0] == 0) & (seen[0] == 0) & (done[0] == 0),
    load: all(
        (loads[t + 1] == loads[t])
        | ((loads[t + 1] == loads[t] + 1) & (done[t] % 2 != (loads[t] + 1) % 2))
        for t in Nat
    ),
    land: all(
        (landed[t + 1] == landed[t])
        | ((landed[t + 1] == landed[t] + 1) & (landed[t] < loads[t]))
        for t in Nat
    ),
    wait: all(
        (seen[t + 1] == seen[t])
        | ((seen[t + 1] == seen[t] + 1) & (landed[t] % 2 != seen[t] % 2))
        for t in Nat
    ),
    release: all(
        (done[t + 1] == done[t])
        | ((done[t + 1] == done[t] + 1) & (done[t] < seen[t]))
        for t in Nat
    ),
):
    """One slot of a TMA pipeline with one consumer warpgroup, step by step."""


with one_slot_one_warpgroup as (
    loads, landed, seen, done, start, load, land, wait, release
):

    @claim
    def bounded_lead_one_warpgroup() -> all(
        (done[t] <= seen[t]) & (seen[t] <= landed[t]) & (landed[t] <= loads[t])
        & (loads[t] <= done[t] + 1)
        for t in Nat
    ):
        """With one warpgroup, the producer is never more than one round ahead on a
        slot."""
        for t in bounded_lead_one_warpgroup.conclusion.domain:
            if t == 0:
                yield by(start)
            else:
                yield by(load[t - 1], land[t - 1], wait[t - 1], release[t - 1],
                         bounded_lead_one_warpgroup.conclusion[t - 1])

    @claim
    def the_wait_names_its_copy() -> all(
        landed[t] == seen[t] + 1 for t in Nat if landed[t] % 2 != seen[t] % 2
    ):
        """When the warpgroup's parity wait passes, the copy it waits for has landed,
        and no later one."""
        for t in the_wait_names_its_copy.conclusion.domain:
            yield by(bounded_lead_one_warpgroup.conclusion[t])

    @claim
    def the_acquire_names_its_release() -> all(
        done[t] == loads[t] for t in Nat if done[t] % 2 != (loads[t] + 1) % 2
    ):
        """When the producer's parity wait passes, the warpgroup has released the
        slot's last tile."""
        for t in the_acquire_names_its_release.conclusion.domain:
            yield by(bounded_lead_one_warpgroup.conclusion[t])
