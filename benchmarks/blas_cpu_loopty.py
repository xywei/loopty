"""Loopty C schedules for the two passes of A @ (U @ B.T).

The e-graph discovers the retained intermediate. The manual variants change
the iteration order and storage after that same rewrite. Each ILP lane owns
one output and visits its reduction in order. A fused column panel computes
and consumes all rows of V before its n * width scratch cells are reused.

Use schedules(n) for square n by n inputs and check(plan) for each plan.
The latter checks the ledger and Loopty's C artifact on a small fixture.
A separate timing harness must check its actual inputs and any recompiled
artifact, especially when bypassing Loopty's checked call interface.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lanky.check import import_path
from lanky.ledger import Status

from benchmarks.experiments.egraphs import ContractionSearch, propose
from loopty import Schedule
from loopty.verify.proof_gate import proof_gate

demo = import_path(str(Path(__file__).with_name("sum_factorization.py")))
dense = demo.dense


def _complete(width):
    return (dense.n % width == 0) & (dense.m % width == 0)


def _tile(plan, height, width, *, fused=False, unroll=1, consumer_height=None):
    v = plan.V
    if height == 1:
        plan = plan.split(v.j, width).split(dense.j, width)
        rows = v.r, dense.i
    else:
        plan = plan.tile(v.r, v.j, height, width).tile(
            dense.i, dense.j, consumer_height or height, width
        )
        rows = v.r.outer, dense.i.outer
    if fused:
        plan = (
            plan.interchange(v.j.outer, rows[0])
            .interchange(dense.j.outer, rows[1])
            .fuse(v.j.outer, dense.j.outer)
            .contract(v)
        )
    tags = {v.j.inner: "ilp", dense.j.inner: "ilp"}
    if height > 1:
        tags.update({v.r.inner: "ilp", dense.i.inner: "ilp"})
    if unroll > 1:
        plan = plan.split(v.s, unroll).split(dense.r, unroll)
        tags.update({v.s.inner: "unr", dense.r.inner: "unr"})
    return plan.tag(tags)


def schedules(n):
    """Yield the discovered two-pass schedule and manual CPU variants."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    staged = propose(Schedule(dense, target="c"), ContractionSearch(dense.Y))
    if staged is None:
        raise RuntimeError("the dense contraction did not replay")
    yield "egraph", staged
    four = staged if n % 4 else staged.assume(_complete(4))
    yield "ilp4", _tile(four, 1, 4)
    yield "tile4x4", _tile(four, 4, 4)
    yield "fused4x4", _tile(four, 4, 4, fused=True)
    if n % 4 == 0:
        yield "fused4x4_u2", _tile(four, 4, 4, fused=True, unroll=2)
    if n % 8 == 0:
        eight = staged.assume(_complete(8))
        yield "fused2x8", _tile(eight, 2, 8, fused=True)
        right = _tile(eight, 4, 8, fused=True)
        yield "fused4x8", right
        # The producer reads both input rows along the reduction axis.
        # Expose eight independent rows to reuse B across a full FP64
        # AVX-512 vector, or unroll just that pass for adjacent loads.
        yield "fused8x8", _tile(eight, 8, 8, fused=True)
        yield "fused4x8_right_u4", right.split(right.V.s, 4).tag(right.V.s.inner, "unr")
        # The consumer already reads eight contiguous values from V.
        # Reuse that row across eight A rows without enlarging the producer.
        yield "fused4x8_left8", _tile(eight, 4, 8, fused=True, consumer_height=8)


def check(plan):
    """Check the schedule against the dense kernel under the same size contract."""
    plan.require_buildable()
    baseline = Schedule(dense, target="c")
    size = 5  # Exercise both a full group and the tail of a guarded split.
    if plan.assumptions:
        for width in (4, 8):
            candidate = baseline.assume(_complete(width))
            if candidate.assumptions == plan.assumptions:
                baseline = candidate
                size = 8
                break
        else:
            raise ValueError("unexpected size contract")

    args = demo.fixture(size, size)
    reason, weakest, _ = proof_gate(
        plan.example(**args), baseline.facts(), minimum="tested"
    )
    if reason:
        raise ValueError(reason)
    artifact, _ = plan.artifact_facts(args)
    if artifact.status is Status.REFUTED:
        raise ValueError(artifact.statement)
    expected = args["A"] @ (args["U"] @ args["B"].T)
    args["Y"].fill(np.nan)
    plan.compiled()(**args)
    np.testing.assert_allclose(args["Y"], expected, atol=1e-13, rtol=1e-13)
    return dict(
        weakest=weakest,
        artifact=artifact.status.value,
        shape=list(args["Y"].shape),
        max_abs_error=float(np.max(np.abs(args["Y"] - expected))),
        assumptions=list(map(str, plan.assumptions)),
    )
