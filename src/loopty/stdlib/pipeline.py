"""Example GEMM and attention protocols built from Loopty pipeline steps.

Pass either protocol to ``loopty.pipeline.check`` to inspect its evidence.
"""

from __future__ import annotations

from collections.abc import Mapping

from loopty.pipeline import (
    Protocol,
    Step,
    acquire,
    buffer,
    copy,
    read,
    release,
    retire,
    wait,
)

__all__ = ["attention", "mainloop"]


def mainloop(
    loop: str = "p",
    count: str = "n",
    arrays: Mapping[str, int] | None = None,
    *,
    stages: int = 4,
    warpgroups: int = 2,
    threads: int = 128,
    in_flight: int = 1,
    where: Mapping[str, str] | None = None,
) -> Protocol:
    """The protocol of a warp-specialized GEMM mainloop, as CUTLASS's sm90 one runs it.

    The producer acquires a stage and copies one tile of each array into it.
    Each consumer warpgroup waits for the stage, issues the MMA that reads
    every array, retires the MMA ``in_flight`` iterations later
    (``warpgroup_wait<in_flight>``) and then releases that stage; after the
    loop, ``warpgroup_wait<0>`` retires the rest and releases them.
    """
    arrays = dict(arrays or {"a": 16384, "b": 16384})
    names = tuple(arrays)
    first = names[0]
    at = dict(where or {})
    producer = (
        acquire(first, where=at.get("acquire", "")),
        *(copy(a, where=at.get(f"copy {a}", at.get("copy", ""))) for a in names),
    )
    consumer = (
        wait(first, where=at.get("wait", "")),
        *(read(a, where=at.get(f"read {a}", at.get("read", ""))) for a in names),
        retire(first, behind=in_flight, where=at.get("retire", "")),
        release(first, behind=in_flight, where=at.get("release", "")),
    )
    tail: tuple[Step, ...] = ()
    if in_flight:
        tail = (
            retire(first, where=at.get("tail retire", "")),
            release(first, where=at.get("tail release", "")),
        )
    return Protocol(
        loop,
        count,
        (buffer(*names, bytes=arrays, stages=stages),),
        producer,
        consumer,
        tail,
        warpgroups=warpgroups,
        threads=threads,
    )


def attention(
    loop: str = "j",
    count: str = "n",
    *,
    k_bytes: int = 16384,
    v_bytes: int = 16384,
    stages: int = 2,
    warpgroups: int = 2,
    threads: int = 128,
    where: Mapping[str, str] | None = None,
) -> Protocol:
    """The K and V pipelines of an attention forward pass, in FlashAttention-3's order.

    The producer copies the K tile of key block ``j`` and then its V tile,
    each into its own buffer. Each consumer warpgroup, in iteration ``j``:
    waits for K of ``j`` and issues ``S = Q K^T``; waits for V of ``j - 1``
    and issues ``O += P V`` with the probabilities of ``j - 1``;
    ``wait_group 1`` retires ``Q K^T`` and K of ``j`` is released; then the
    softmax of ``j``; ``wait_group 0`` retires ``P V`` and V of ``j - 1`` is
    released. After the loop, the last V tile is waited for, read, retired
    and released.
    """
    at = dict(where or {})
    producer = (
        acquire("k", where=at.get("acquire k", "")),
        copy("k", where=at.get("copy k", "")),
        acquire("v", where=at.get("acquire v", "")),
        copy("v", where=at.get("copy v", "")),
    )
    consumer = (
        wait("k", where=at.get("wait k", "")),
        read("k", where=at.get("read k", "")),
        wait("v", behind=1, where=at.get("wait v", "")),
        read("v", behind=1, where=at.get("read v", "")),
        retire("k", where=at.get("retire k", "")),
        release("k", where=at.get("release k", "")),
        retire("v", behind=1, where=at.get("retire v", "")),
        release("v", behind=1, where=at.get("release v", "")),
    )
    tail = (
        wait("v", where=at.get("tail wait v", "")),
        read("v", where=at.get("tail read v", "")),
        retire("v", where=at.get("tail retire v", "")),
        release("v", where=at.get("tail release v", "")),
    )
    return Protocol(
        loop,
        count,
        (
            buffer("k", bytes=k_bytes, stages=stages),
            buffer("v", bytes=v_bytes, stages=stages),
        ),
        producer,
        consumer,
        tail,
        warpgroups=warpgroups,
        threads=threads,
    )
