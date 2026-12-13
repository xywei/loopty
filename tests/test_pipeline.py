"""The pipeline protocol checker: race freedom of a TMA pipeline under happens-before.

The controls model two protocols, CUTLASS's sm90 GEMM mainloop
and FlashAttention-3's K and V pipelines, at a range of stages, warpgroups and
MMAs in flight; each is accepted, every row decided (the phase bits, left
canonical, are assumed by construction), and the order found is exact (one
more hand-off adds nothing). Each seeded bug is a one-line edit of a control,
and is refused with the row it breaks and the two instances it leaves
unordered, named in the loop's own variable, at the smallest trip count that
shows it, however late that is. The last test runs ``lanky check`` on the
theorem a pipelined schedule cites, where Lean is installed.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from loopty import pipeline as pl
from loopty.schedule import IllegalCast
from loopty.stdlib.pipeline import attention, mainloop

WHERE = {
    "acquire": "gemm.py:30",
    "copy a": "gemm.py:31",
    "copy b": "gemm.py:32",
    "wait": "gemm.py:34",
    "read": "gemm.py:35",
    "retire": "gemm.py:36",
    "release": "gemm.py:37",
}


def gemm(**given):
    """The GEMM mainloop of the examples: a and b staged together, 16 KiB tiles."""
    return mainloop("p", "n", {"a": 16384, "b": 16384}, where=WHERE, **given)


def refused(protocol):
    """The refusal ``require`` raises."""
    with pytest.raises(IllegalCast) as caught:
        pl.require(protocol)
    return caught.value


# {{{ the controls


@pytest.mark.parametrize("stages", [2, 3, 4])
@pytest.mark.parametrize("in_flight", [0, 1])
@pytest.mark.parametrize("warpgroups", [1, 2])
def test_cutlass_mainloop_is_accepted_exactly(stages, in_flight, warpgroups) -> None:
    """CUTLASS's own mainloop pattern: every row decided, the order exact at two
    hand-offs; the canonical phase bits are assumed by construction."""
    report = pl.check(gemm(stages=stages, in_flight=in_flight, warpgroups=warpgroups))
    assert report.ok, report.refusal()
    assert report.exact and report.handoffs == 2
    decided = [row for row in report.rows if row.status.value == "decided"]
    assert len(decided) == 9
    (bits,) = [row for row in report.rows if row.name == "phase-bits"]
    assert (bits.status.value, bits.decided_by) == ("assumed", "loopty")


def test_the_gemm_ledger_reads_as_sentences() -> None:
    """The ledger of the GEMM of the examples, as printed."""
    report = pl.check(gemm())
    assert report.ledger() == "\n".join(
        [
            "assumed   loopty  every barrier call on a and b names its tile's stage, "
            "and every wait its tile's round (4 stages; by construction, the "
            "canonical PipelineState: no emitted code compared)",
            "decided   loopty  each fill of a slot of a and b expects exactly the "
            "bytes its copies bring (32768: a 16384, b 16384)",
            "decided   loopty  each round of releases of a and b brings the 256 "
            "arrivals the slot's barrier counts (2 warpgroups of 128 threads)",
            "decided   isl     every warpgroup waits for every a or b tile once and "
            "releases it once",
            "decided   isl     every read of a slot of a and b waits for the copy that "
            "filled it",
            "decided   isl     no a or b tile is overwritten before both consumer "
            "warpgroups have read it",
            "decided   isl     each copy into a slot of a and b starts after the "
            "previous copy into it has landed",
            "decided   isl     no two accesses to a slot of a or b race "
            "(happens-before within 2 hand-offs; exact for this pipeline)",
            "decided   isl     every read of a and b sees the tile its wait named (the "
            "window question under the pipeline's order)",
            "decided   isl     no warpgroup waits for a tile of a or b before "
            "releasing the slot that tile needs (no stall of this kind)",
            "assumed   -       on each slot, the producer is never more than one "
            "round ahead of the slowest warpgroup, so every parity wait tests the "
            "phase it means (two consumer warpgroups; induction over steps)",
            "assumed   cute    an mbarrier phase completes when its arrivals and bytes "
            "are in; a parity wait returns once the phase of the other parity has "
            "completed (CUTLASS 4.9.0 PipelineTmaAsync; PTX ISA 9.5)",
            "assumed   ptx     a wait that sees a phase complete sees the bytes "
            "counted in it, and a read retired before a release is ordered before the "
            "next copy into the slot",
            "not claimed       the pipeline never stalls; device runs are under a "
            "watchdog",
        ]
    )


@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("warpgroups", [1, 2])
def test_attention_k_and_v_pipelines_are_accepted(stages, warpgroups) -> None:
    """FlashAttention-3's order: K released after wait_group 1, V of j - 1 after
    wait_group 0."""
    report = pl.check(attention("j", "n", stages=stages, warpgroups=warpgroups))
    assert report.ok, report.refusal()
    assert report.exact and report.handoffs == 2
    said = report.ledger()
    assert "no k tile is overwritten before" in said
    assert "no v tile is overwritten before" in said


def test_more_slots_than_stages_is_wasteful_and_safe() -> None:
    """Five slots under four barrier stages: each slot is refilled later than it
    could be."""
    protocol = gemm()
    report = pl.check(
        replace(protocol, buffers=(replace(protocol.buffers[0], slots=5),))
    )
    assert report.ok, report.refusal()


def test_rows_are_lanky_facts() -> None:
    """Each row is a fact of lanky's ledger, keyed by the owner and the buffer."""
    facts = pl.check(gemm(), owner="gemm").facts
    assert [f.status.value for f in facts].count("decided") == 9
    assert facts[0].id == "pipeline:gemm:phase-bits:0"
    assert facts[-1].statement.startswith("the pipeline never stalls")


# }}}


# {{{ the seeded bugs


def test_bug_wrong_parity() -> None:
    """A consumer that waits on the other phase bit passes at once, before its copy
    lands."""
    protocol = gemm()
    wrong = replace(protocol.consumer[0], phase=lambda p: ((p // 4) + 1) % 2)
    error = refused(replace(protocol, consumer=(wrong, *protocol.consumer[1:])))
    assert error.fact.statement.startswith("every barrier call on a and b names")
    assert error.witness == (
        ("copy of a", {"p": 0, "slot": 0}),
        ("read of a", {"warpgroup": 0, "p": 0, "slot": 0}),
        {"n": 1},
    )
    assert error.instances == (
        "the copy of a at p = 0 into slot 0 (gemm.py:31)",
        "consumer warpgroup 0's read of a at p = 0 from slot 0 (gemm.py:35)",
    )
    assert "tests phase bit 1, but tile 0 is round 0 of stage 0 (bit 0)" in str(error)
    assert "Smallest case: 1 tile of p (n = 1)." in str(error)


def test_given_bits_are_decided_by_isl() -> None:
    """Stage and phase written out, even the canonical ones, are compared by isl."""
    protocol = gemm()
    given = replace(
        protocol.consumer[0], stage=lambda p: p % 4, phase=lambda p: (p // 4) % 2
    )
    report = pl.check(replace(protocol, consumer=(given, *protocol.consumer[1:])))
    assert report.ok, report.refusal()
    assert report.ledger().splitlines()[0] == (
        "decided   isl     every barrier call on a and b names its tile's stage, "
        "and every wait its tile's round (4 stages)"
    )


def test_bug_wrong_parity_only_from_a_late_tile() -> None:
    """A phase bit first wrong at p = 256: refused at n = 257, past any small window."""
    protocol = gemm()
    wrong = replace(protocol.consumer[0], phase=lambda p: (p // 4 + p // 256) % 2)
    error = refused(replace(protocol, consumer=(wrong, *protocol.consumer[1:])))
    assert error.fact.statement.startswith("every barrier call on a and b names")
    assert error.witness == (
        ("copy of a", {"p": 256, "slot": 0}),
        ("read of a", {"warpgroup": 0, "p": 256, "slot": 0}),
        {"n": 257},
    )


def test_bug_one_late_release_skipped() -> None:
    """Warpgroup 1 skips the release at p = 100: refused at n = 101."""
    protocol = gemm(in_flight=0)
    body = (*protocol.consumer[:-1], replace(protocol.consumer[-1], skip="p = 100"))
    error = refused(replace(protocol, override={1: (body, ())}))
    assert (
        error.fact.statement
        == "every warpgroup waits for every a or b tile once and releases it once"
    )
    assert (
        "consumer warpgroup 1 waits for a and b at p = 100 and never releases it"
        in str(error)
    )
    assert error.witness == (("tile", {"p": 100}), {"n": 101})


def test_bug_copy_on_the_wrong_stage_from_a_late_tile() -> None:
    """The copy of b on the next stage from p = 80 on: refused at n = 81."""
    protocol = gemm()
    producer = list(protocol.producer)
    producer[2] = replace(producer[2], stage=lambda p: (p + p // 80) % 4)
    error = refused(replace(protocol, producer=tuple(producer)))
    assert error.fact.statement.startswith("every barrier call on a and b names")
    assert "names stage 1, but tile 80 is in stage 0" in str(error)
    assert error.witness == (
        ("copy of b", {"p": 80, "slot": 0}),
        ("read of b", {"warpgroup": 0, "p": 80, "slot": 0}),
        {"n": 81},
    )


def test_bug_wrong_parity_in_attention() -> None:
    """The wait for v[j - 1] computing its bit from j's round: first wrong at j = 2."""
    protocol = attention("j", "n")
    consumer = list(protocol.consumer)
    consumer[2] = replace(consumer[2], phase=lambda j: (j // 2) % 2)
    error = refused(replace(protocol, consumer=tuple(consumer)))
    assert error.fact.statement.startswith("every barrier call on v names")
    assert error.witness == (
        ("copy of v", {"j": 1, "slot": 1}),
        ("read of v", {"warpgroup": 0, "j": 1, "slot": 1}),
        {"n": 3},
    )
    assert (
        "consumer warpgroup 0's wait for v at j = 1 (iteration j = 2) tests phase bit 1"
        in str(error)
    )
    assert "read of v at j = 1 from slot 1 (iteration j = 2)" in error.instances[1]


def test_bug_missing_release() -> None:
    """Warpgroup 1 skips the release of the last tile: the producer's drain waits for
    it."""
    protocol = gemm()
    tail = (
        protocol.consumer_tail[0],
        replace(protocol.consumer_tail[1], skip="p = n - 1"),
    )
    error = refused(replace(protocol, override={1: (protocol.consumer, tail)}))
    assert (
        error.fact.statement
        == "every warpgroup waits for every a or b tile once and releases it once"
    )
    assert (
        "consumer warpgroup 1 waits for a and b at p = 0 and never releases it"
        in str(error)
    )
    assert error.witness == (("tile", {"p": 0}), {"n": 1})


def test_bug_stage_count_off_by_one() -> None:
    """Three slots under four barrier stages: the copy at p = 3 waits on a stage no
    read of slot 0 releases."""
    protocol = gemm()
    report = pl.check(
        replace(protocol, buffers=(replace(protocol.buffers[0], slots=3),))
    )
    assert {"read-before-refill", "race"} <= report.refuted_names()
    error = report.refusal()
    assert (
        error.fact.statement
        == "no a or b tile is overwritten before both consumer warpgroups have read it"
    )
    assert error.witness == (
        ("read of a", {"warpgroup": 0, "p": 0, "slot": 0}),
        ("copy of a", {"p": 3, "slot": 0}),
        {"n": 4},
    )
    assert "reused every 3 tiles but its barriers every 4" in str(error)


def test_bug_read_before_its_wait() -> None:
    """The MMA issued before consumer_wait: the read is not ordered after the copy."""
    protocol = gemm()
    wait_, read_a, read_b, *rest = protocol.consumer
    error = refused(replace(protocol, consumer=(read_a, read_b, wait_, *rest)))
    assert (
        error.fact.statement
        == "every read of a slot of a and b waits for the copy that filled it"
    )
    assert error.witness == (
        ("copy of a", {"p": 0, "slot": 0}),
        ("read of a", {"warpgroup": 0, "p": 0, "slot": 0}),
        {"n": 1},
    )
    assert "comes before consumer warpgroup 0's wait for a and b at p = 0" in str(error)


def test_bug_one_release_count_for_two_warpgroups() -> None:
    """An empty barrier that counts one warpgroup's threads completes on warpgroup 0
    alone."""
    protocol = gemm()
    report = pl.check(
        replace(protocol, buffers=(replace(protocol.buffers[0], count=128),))
    )
    assert {"arrivals", "read-before-refill"} <= report.refuted_names()
    error = report.refusal()
    assert "counts 128 arrivals, but 2 warpgroups release it (256 threads)" in str(
        error
    )
    assert error.witness == (
        ("read of a", {"warpgroup": 1, "p": 0, "slot": 0}),
        ("copy of a", {"p": 4, "slot": 0}),
        {"n": 5},
    )


def test_bug_release_before_the_mma_retires() -> None:
    """With no MMA in flight, the release placed before wait_group hands the slot
    back early."""
    protocol = gemm(in_flight=0)
    wait_, read_a, read_b, retire_, release_ = protocol.consumer
    error = refused(
        replace(protocol, consumer=(wait_, read_a, read_b, release_, retire_))
    )
    assert (
        error.fact.statement
        == "no a or b tile is overwritten before both consumer warpgroups have read it"
    )
    assert error.witness == (
        ("read of a", {"warpgroup": 0, "p": 0, "slot": 0}),
        ("copy of a", {"p": 4, "slot": 0}),
        {"n": 5},
    )
    assert "the slot is handed back while the reads are in flight" in str(error)


def test_bug_wrong_byte_count() -> None:
    """One tile's bytes expected for two copies: the phase can complete before b
    lands."""
    protocol = gemm()
    error = refused(
        replace(protocol, buffers=(replace(protocol.buffers[0], expect=16384),))
    )
    assert error.fact.statement.startswith(
        "each fill of a slot of a and b expects exactly the bytes"
    )
    assert "expects 16384 bytes but its copies bring 32768" in str(error)
    assert error.witness == (
        ("copy of b", {"p": 0, "slot": 0}),
        ("read of b", {"warpgroup": 0, "p": 0, "slot": 0}),
        {"n": 1},
    )


def test_too_many_mmas_in_flight_is_a_certain_stall() -> None:
    """in_flight = stages: the wait for p = 4 comes before the release of p = 0 it
    needs."""
    error = refused(gemm(in_flight=4))
    assert error.fact.statement.startswith("no warpgroup waits for a tile of a or b")
    assert error.witness == (
        ("wait of a and b", {"warpgroup": 0, "p": 4}),
        ("release of a and b", {"warpgroup": 0, "p": 0}),
        {"n": 5},
    )


def test_a_barrier_that_counts_more_than_arrive_never_completes() -> None:
    """Too many arrivals counted, or too many bytes expected: refused as a stall, not
    a race."""
    protocol = gemm()
    report = pl.check(
        replace(protocol, buffers=(replace(protocol.buffers[0], count=384),))
    )
    assert report.refuted_names() == {"arrivals"}
    assert "its phase never completes" in str(report.refusal())
    report = pl.check(
        replace(protocol, buffers=(replace(protocol.buffers[0], expect=65536),))
    )
    assert report.refuted_names() == {"bytes"}
    assert "the phase never completes" in str(report.refusal())


def test_a_protocol_that_cannot_be_asked_is_said_so() -> None:
    """A step naming no staged array, or a tail step no loop step leaves tiles for."""
    protocol = gemm()
    with pytest.raises(pl.PipelineError, match="which no buffer stages"):
        pl.check(replace(protocol, producer=(pl.acquire("c"),)))
    with pytest.raises(
        pl.PipelineError, match="which no step in the loop leaves tiles for"
    ):
        pl.check(replace(protocol, consumer_tail=(pl.wait("a"),)))


# }}}


# {{{ the theorem, with Lean


@pytest.mark.lean
def test_the_bounded_lead_is_proved_by_lean() -> None:
    """``lanky check`` proves the invariant and its corollaries; the GEMM's row then
    reads proved."""
    from lanky.oracles.lean import LeanOracle

    available, reason = LeanOracle().availability()
    if not available or os.environ.get("LANKY_LEAN_DISABLE"):
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(f"no Lean oracle here: {reason}")
    statuses = pl.proved_by_lean()
    for name in (
        "bounded_lead",
        "warpgroup0_wait_names_its_copy",
        "warpgroup1_wait_names_its_copy",
        "acquire_names_both_releases",
        "a_landed_copy_is_never_missed",
        "bounded_lead_one_warpgroup",
        "the_wait_names_its_copy",
        "the_acquire_names_its_release",
    ):
        assert statuses.get(name) == "proved", (name, statuses)
    ledger = pl.check(gemm(), prove=True).ledger()
    assert (
        "proved    lean    on each slot, the producer is never more than one round "
        "ahead of the slowest warpgroup, so every parity wait tests the phase it "
        "means" in ledger
    )


# }}}

# vim: foldmethod=marker
