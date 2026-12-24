# ruff: noqa: F821
"""Barriers of the Hopper kernels: the emitted protocol, its check, and faults."""

from __future__ import annotations

import random
import shutil
import subprocess
from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from loopty import Arr, Fin, Where, dims, kernel, reduce_sum
from loopty.backends.cuda import tma_wgmma
from loopty.backends.cuda.tma_wgmma import emit_fa3_wgmma_cuda, fa3_protocol
from loopty.math import exp
from loopty.verify import mbarrier as mb

B, H, N, D = dims("B H N D")


@kernel
def attention(
    q: Arr[Fin[B], Fin[2 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[2 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[2 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[
        Where[b : Fin[B], h : Fin[2 * H], i : Fin[N], j : Fin[N], j <= i],
        np.float32,
    ]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i])
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


# {{{ an independent device: every thread by itself, in random order


def simulate(p: mb.Protocol, rounds: int, seed: int, sleeper=None) -> str:
    """Run single threads under the PTX rules and say what goes wrong, or ``""``."""
    rng = random.Random(seed)
    slots = [(b.name, i) for b in p.barriers for i in range(p.stages)]
    count = {(b.name, i): b.count for b in p.barriers for i in range(p.stages)}
    phase, pending, tx = dict.fromkeys(slots, 0), dict(count), dict.fromkeys(slots, 0)
    memory: dict = {}  # (buffer, slot, writer) to [round, bytes are there]
    reading: dict = {}  # (buffer, slot) to the readers that wgmma still serves
    copies: list = []  # what has not landed
    threads = [
        {"role": r, "i": i, "k": 0, "pc": 0, "mine": [], "wgmma": []}
        for r in p.roles for i in range(r.threads)]
    # A random speed for each thread makes some of them lag or lead by far.
    speed = [rng.choice((1, 1, 5, 40)) for _ in threads]
    speed[rng.randrange(len(threads)) if sleeper is None else sleeper] = 0.1

    @cache
    def value(text: str, k: int) -> int:
        env = {"iter": k, "STAGES": p.stages}
        for name, expr in p.names:
            env[name] = eval(expr.replace("/", "//"), env)
        return int(eval(text.replace("/", "//"), env))

    def finish(at) -> None:
        if pending[at] < 0:
            raise RuntimeError("surplus arrival")
        if pending[at] == 0 and tx[at] == 0:
            phase[at] += 1
            pending[at] = count[at]

    def step(t) -> bool:
        s, k = t["role"].body[t["pc"]], t["k"]
        skip = s.once and t["i"]
        if s.kind == "leave":
            pass  # not taken
        elif not skip and (not s.when or value(s.when, k)):
            at = (s.barrier, value(s.slot, k))
            me = (t["role"].name, t["i"])
            if s.kind == "wait" and phase[at] % 2 == value(s.parity, k) % 2:
                return False
            if s.kind in ("arrive", "expect_bytes"):
                tx[at] += s.count
                pending[at] -= 1
                finish(at)
            if s.kind == "arrive_after_copies":
                pending[at] += not s.noinc
                copies.append((at, 1, 0, t["mine"]))
                t["mine"] = []
            for buf in (*s.copies, *s.stores):
                if reading.get((buf, at[1])):
                    raise RuntimeError("overwritten while it is read")
                kind = "bulk" if s.kind == "bulk_copy" else (
                    "copy" if buf in s.copies else "store")
                cell = memory[buf, at[1], me, kind] = [k, kind == "store"]
                if kind == "copy":
                    t["mine"].append(cell)
                if kind == "bulk":
                    copies.append((at, 0, s.count, [cell]))
            for buf in s.multiplies:
                want = sum(
                    1 if x.once else r.threads for r in p.roles for x in r.body
                    if buf in x.copies + x.stores)
                have = [c for key, c in memory.items() if key[:2] == (buf, at[1])]
                if len(have) < want or any(c != [k, True] for c in have):
                    raise RuntimeError("wrong tile")
                reading.setdefault((buf, at[1]), []).append(me)
                t["wgmma"].append((buf, at[1], me))
            if s.kind == "wait_group" and s.count == 0:
                for buf, slot, who in t["wgmma"]:
                    reading[buf, slot].remove(who)
                t["wgmma"] = []
        t["pc"] += 1
        if t["pc"] == len(t["role"].body):
            t["pc"], t["k"] = 0, k + 1
        return True

    try:
        while any(t["k"] < rounds for t in threads):
            moved = False
            order = [n for n, t in enumerate(threads) if t["k"] < rounds]
            rng.shuffle(order)
            for n in order:
                if rng.random() > speed[n]:
                    moved = True  # it sleeps
                    continue
                for _ in range(max(1, int(speed[n]))):
                    if threads[n]["k"] >= rounds or not step(threads[n]):
                        break
                    moved = True
            rng.shuffle(copies)
            for _ in range(rng.randint(0 if moved else min(1, len(copies)),
                                       len(copies))):
                at, arrivals, nbytes, cells = copies.pop()
                for cell in cells:
                    cell[1] = True
                pending[at] -= arrivals
                tx[at] -= nbytes
                finish(at)
                moved = True
            if not moved:
                return "hang"
    except RuntimeError as wrong:
        return str(wrong)
    return ""


# }}}


GOOD = fa3_protocol(2)


def edit(role: str, change) -> mb.Protocol:
    return GOOD.change(role, lambda r: replace(r, body=tuple(change(list(r.body)))))


def swap(body: list, i: int, **changed) -> list:
    body[i] = replace(body[i], **changed)
    return body


def count(name: str, n: int) -> mb.Protocol:
    return replace(GOOD, barriers=tuple(
        replace(b, count=n) if b.name == name else b for b in GOOD.barriers))


# The producer: wait, load, cp.async.mbarrier.arrive, arrive.
# The consumer: wait 0, ..., wait_group 6, ..., wait_group 11, arrive 12.
AS_IT_WAS = edit("producer", lambda b: b[:3]).change(
    "consumer", lambda r: r.without("fence_shared_memory"))

FAULTS = {
    "the emitter as it was": (AS_IT_WAS, "hang"),
    "noinc, and no arrival for the zeros": (
        edit("producer", lambda b: [*b[:2], replace(b[2], noinc=True)]),
        "read too early"),
    "noinc and an arrival": (
        edit("producer", lambda b: swap(b, 2, noinc=True)), "unseen phase"),
    "too large a count": (count("bar_full", 33), "hang"),
    "too small a count": (count("bar_full", 31), "arrival count"),
    "a count of warps, not threads": (count("bar_empty", 4), "arrival count"),
    "the copies are not waited for": (
        edit("producer", lambda b: [*b[:2], b[3]]), "read too early"),
    "parity does not alternate": (
        edit("consumer", lambda b: swap(b, 0, parity="0")), "parity"),
    "parity alternates by round, not by slot": (
        edit("consumer", lambda b: swap(b, 0, parity="iter & 1")), "hang"),
    "parity is one phase ahead": (
        edit("producer", lambda b: swap(b, 0, parity="epoch & 1")), "overwritten"),
    "the first wait comes a round too late": (
        edit("producer", lambda b: swap(b, 0, when="iter > STAGES")), "overwritten"),
    "no wait for an empty slot": (
        edit("producer", lambda b: b[1:]), "overwritten"),
    "the wrong slot is awaited": (
        edit("consumer", lambda b: swap(b, 0, slot="(iter + 1) % STAGES")), "hang"),
    "a slot is given up before wgmma is done": (
        edit("consumer", lambda b: [*b[:10], b[12], b[10], b[11]]), "overwritten"),
    "wgmma is never waited for": (
        edit("consumer", lambda b: [*b[:6], *b[7:]]), "wgmma not finished"),
    "no fence between the proxies": (
        edit("consumer", lambda b: [b[0], *b[2:]]), "proxy fence"),
    "no fence for the registers": (
        edit("consumer", lambda b: [*b[:8], *b[9:]]), "register fence"),
    "the consumer may leave early": (
        edit("consumer", lambda b: [b[0], mb.leave("l_top > 1e30f"), *b[1:]]),
        "hang"),
    "the last slot is never given up": (
        edit("consumer", lambda b: swap(b, 12, slot="(iter + 1) % STAGES")), None),
    "the roles count their rounds differently": (
        GOOD.change("producer", lambda r: replace(r, loop=("blk_start", "n_blocks"))),
        "loops differ"),
    "no sync after mbarrier.init": (
        replace(GOOD, init_before_sync=False), "init"),
    "the warpgroup starts at warp 1": (
        replace(GOOD, roles=(replace(GOOD.role("producer"), first=0),
                             replace(GOOD.role("consumer"), first=32))), "warpgroup"),
    "an exit in the text": (
        edit("consumer", lambda b: swap(b, 7, text="if (done) break;")),
        "hidden step"),
}


@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("warpgroups", [1, 2])
def test_the_emitted_protocol_passes(stages: int, warpgroups: int) -> None:
    protocol = fa3_protocol(stages, warpgroups)
    report = mb.require(protocol)
    assert "for any number of rounds" in str(report)
    assert report.fact.status.value == "decided"
    for rounds in (0, 1, stages, 2 * stages + 1):
        assert simulate(protocol, rounds, seed=rounds) == ""


@pytest.mark.parametrize("name", FAULTS)
def test_each_fault_is_refused(name: str) -> None:
    protocol, kind = FAULTS[name]
    report = mb.check(protocol)
    assert not report.ok
    assert kind is None or report.kind == kind, str(report)
    assert report.fact.status.value == "refuted"
    with pytest.raises(mb.BarrierProtocolError):
        mb.require(protocol)


def test_a_first_wait_that_returns_at_once_is_fine() -> None:
    """Waiting for the phase before the first one is how CuTe starts its producer."""
    for when in ("", "iter >= 1"):
        protocol = edit("producer", lambda b, w=when: swap(
            b, 0, when=w, parity="(epoch + 1) & 1"))
        assert mb.check(protocol).ok
        assert simulate(protocol, 5, seed=3) == ""


def test_the_emitter_as_it_was_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The regression of #861: the message names the stop, the way and the cause."""
    monkeypatch.setattr(tma_wgmma, "fa3_protocol", lambda *a, **k: AS_IT_WAS)
    with pytest.raises(mb.BarrierProtocolError) as refused:
        emit_fa3_wgmma_cuda(attention)
    text = str(refused.value)
    assert ("consumer waits at bar_full[0] in round 0, whose phase 0 still lacks 32 "
            "arrivals" in text)
    assert "cp.async.mbarrier.arrive of producer at bar_full is no arrival" in text
    assert "with 1 round of the loops" in text
    assert text.index("1. producer, round 0: fills slot 0") < text.index("2. producer")
    assert simulate(AS_IT_WAS, 1, seed=0) == "hang"


def test_random_edits_agree_with_single_threads() -> None:
    """What the check accepts runs. What it refuses can go wrong, or is not sure to."""
    rng = random.Random(861)
    accepted = refused = broken = 0
    seen = {GOOD}
    for seed in range(400):
        role = rng.choice(("producer", "consumer"))
        body = list(GOOD.role(role).body)
        i, j = rng.randrange(len(body)), rng.randrange(len(body))
        match rng.randrange(4):
            case 0:
                del body[i]
            case 1:
                body[i], body[j] = body[j], body[i]
            case 2:
                body[i] = replace(body[i], slot=rng.choice(
                    ("(iter + 1) % STAGES", "(iter + 2) % STAGES", "0")))
            case 3:
                waits = [n for n, s in enumerate(body) if s.kind == "wait"]
                body[waits[0]] = replace(body[waits[0]], when=rng.choice(
                    ("iter >= STAGES", "iter > 0", "")), parity=rng.choice(
                    ("epoch & 1", "(epoch + 1) & 1", "(epoch - 1) & 1", "epoch")))
        protocol = GOOD.change(role, lambda r, body=body: replace(r, body=tuple(body)))
        if protocol in seen:
            continue
        seen.add(protocol)
        if mb.check(protocol).ok:
            accepted += 1
            fault = simulate(protocol, 4, seed)
            assert not fault, f"{body}: accepted, but {fault}"
        elif refused < 12:
            refused += 1
            broken += bool(simulate(protocol, 4, seed))
    assert accepted >= 20 and broken >= 8, (accepted, broken)


# {{{ bulk copies


def bulk(sent: int, announced: int, stages: int = 2) -> mb.Protocol:
    """Lane 0 announces and starts one TMA copy of a tile for each round."""
    producer = (
        mb.wait("empty", when="iter >= STAGES", parity="(epoch - 1) & 1", once=True),
        mb.expect_bytes("full", announced),
        mb.bulk_copy("tile", "full", sent),
    )
    consumer = (
        mb.wait("full", parity="epoch & 1"), mb.fence_registers(),
        mb.run("", multiplies=("tile",)), mb.commit_group(), mb.wait_group(0),
        mb.arrive("empty"),
    )
    return mb.Protocol(
        "bulk", stages, (mb.Barrier("full", 1), mb.Barrier("empty", 128)),
        (mb.Role("producer", 128, 32, producer), mb.Role("consumer", 0, 128, consumer)))


def test_bytes_expected_against_bytes_delivered() -> None:
    # A bulk copy is made visible to wgmma by the barrier alone: the same proxy.
    assert mb.check(bulk(8192, 8192)).ok
    assert simulate(bulk(8192, 8192), 5, 0) == ""
    short, long = mb.check(bulk(4096, 8192)), mb.check(bulk(8192, 4096))
    assert short.kind == long.kind == "hang"
    assert "lacks 4096 bytes that were announced" in short.reason
    assert "lacks the announcement of 4096 bytes that came" in long.reason
    assert simulate(bulk(4096, 8192), 1, 0) == "hang"
    every_lane = bulk(8192, 8192).change(
        "producer", lambda r: replace(r, body=tuple(
            replace(s, once=False) for s in r.body)))
    assert mb.check(every_lane).kind == "arrival count"
    # Lanes that only wait are not waited for. A slow one misses a whole phase.
    idle_lanes = bulk(8192, 8192).change("producer", lambda r: replace(
        r, body=(replace(r.body[0], once=False), *r.body[1:])))
    assert mb.check(idle_lanes).kind == "missed phase"
    assert simulate(idle_lanes, 9, seed=0, sleeper=5) == "hang"


# }}}


# {{{ the source


def test_the_source_is_that_of_the_protocol() -> None:
    kernel_ = emit_fa3_wgmma_cuda(attention)
    protocol = fa3_protocol(2)
    mb.check_source(kernel_.source, protocol, kernel_.name)
    assert kernel_.metadata["ring_protocol"]["verified"]
    copies = "cp_async_mbarrier_arrive(&bar_full[st]);\n            mbarrier_arrive("
    assert copies in kernel_.source
    for old, new, message in (
        ("mbarrier_arrive(&bar_full[st]);", "", "Call"),
        ("static_cast<uint32_t>(epoch & 1)", "static_cast<uint32_t>(0)", "Call"),
        ("mbarrier_init(&bar_full[st], 32u)", "mbarrier_init(&bar_full[st], 31u)",
         "Call"),
        ("    __syncthreads();\n", "", "__syncthreads"),
        ("const int kv_col_base", "if (tid == 3) return;\n const int kv_col_base",
         "early exit"),
        ("cp.async.mbarrier.arrive.shared", "cp.async.mbarrier.arrive.noinc.shared",
         "another cp_async_mbarrier_arrive"),
        ("const int blk_start = 0;", "const int blk_start = tid;", "thread"),
    ):
        head = kernel_.source.index(f" {kernel_.name}(")
        if "shared" in old:
            wrong = kernel_.source.replace(old, new, 1)
        else:
            wrong = kernel_.source[:head] + kernel_.source[head:].replace(old, new, 1)
        assert wrong != kernel_.source, old
        with pytest.raises(mb.BarrierProtocolError, match=message):
            mb.check_source(wrong, protocol, kernel_.name)


def test_what_a_round_does_not_decide_is_refused() -> None:
    for parity in ("n_kv & 1", "iter * iter"):
        protocol = edit("consumer", lambda b, p=parity: swap(b, 0, parity=p))
        with pytest.raises(mb.BarrierProtocolError, match="not decided by the round"):
            mb.check(protocol)


def _nvcc_knows(arch: str) -> bool:
    """Whether the help of the nvcc here has ``arch`` among the architectures."""
    nvcc = shutil.which("nvcc")
    return nvcc is not None and f"'{arch}'" in subprocess.run(
        [nvcc, "--help"], capture_output=True, text=True, check=False
    ).stdout


@pytest.mark.skipif(not _nvcc_knows("sm_90a"), reason="needs an nvcc for sm_90a")
def test_nvcc_builds_the_kernel_and_its_time_limit() -> None:
    from loopty.backends.cuda.launcher import compile_emitted_cuda

    for limit in (None, 10**9):
        built = compile_emitted_cuda(
            emit_fa3_wgmma_cuda(attention, wait_limit=limit), compile_now=True)
        assert built.ptxas_stats().zero_spills


# }}}
