"""Example GEMM and attention protocols built from Loopty pipeline steps."""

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
    """Protocol of a warp-specialized GEMM mainloop (CUTLASS sm90 style)."""
    arrays = dict(arrays or {"a": 16384, "b": 16384})
    names, at = tuple(arrays), dict(where or {})
    first = names[0]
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
    tail: tuple[Step, ...] = (
        (
            retire(first, where=at.get("tail retire", "")),
            release(first, where=at.get("tail release", "")),
        )
        if in_flight
        else ()
    )
    return Protocol(
        loop, count, (buffer(*names, bytes=arrays, stages=stages),),
        producer, consumer, tail, warpgroups=warpgroups, threads=threads,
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
    """K and V pipelines of an attention forward pass (FlashAttention-3 order)."""
    at = dict(where or {})
    loc = lambda key: at.get(key, "")  # noqa: E731
    producer = (
        acquire("k", where=loc("acquire k")),
        copy("k", where=loc("copy k")),
        acquire("v", where=loc("acquire v")),
        copy("v", where=loc("copy v")),
    )
    consumer = (
        wait("k", where=loc("wait k")),
        read("k", where=loc("read k")),
        wait("v", behind=1, where=loc("wait v")),
        read("v", behind=1, where=loc("read v")),
        retire("k", where=loc("retire k")),
        release("k", where=loc("release k")),
        retire("v", behind=1, where=loc("retire v")),
        release("v", behind=1, where=loc("release v")),
    )
    tail = (
        wait("v", where=loc("tail wait v")),
        read("v", where=loc("tail read v")),
        retire("v", where=loc("tail retire v")),
        release("v", where=loc("tail release v")),
    )
    bufs = (
        buffer("k", bytes=k_bytes, stages=stages),
        buffer("v", bytes=v_bytes, stages=stages),
    )
    return Protocol(
        loop, count, bufs, producer, consumer, tail,
        warpgroups=warpgroups, threads=threads,
    )
