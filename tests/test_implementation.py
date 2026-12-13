"""Library substitutions retain their explicit trust boundary through replay."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, library
from loopty.executor import emit_code
from loopty.proof_gate import proof_gate

pytest.importorskip("loopy")


@kernel
def combine(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        out[i] = x[i] * y[i] + z[i]


@library(c="fma", within=1e-14)
def fused_combine(x: Real, y: Real, z: Real) -> Real:
    return x * y + z


def test_implement_and_replay():
    k = combine
    base = Schedule(k, target="c")
    lowered = base.implement(k.out, using=fused_combine, inputs=(k.x, k.y, k.z))
    match, contract = lowered.facts()
    assert match.status is Status.DECIDED
    assert contract.status is Status.ASSUMED
    assert contract.rests_on == (match.id,)
    assert "1e-14" in contract.statement
    assert proof_gate(lowered, base.facts())[1] == "assumed"
    assert "using=fused_combine" in repr(lowered)
    assert "fma(" not in emit_code(base)
    assert "fma(x[i], y[i], z[i])" in emit_code(lowered)
    assert lowered.traced is base.traced
    scheduled = lowered.split(k.i, 2)
    assert scheduled.facts()[:2] == (match, contract)
    x = np.array([1.0, 2.0, -3.0])
    out = np.empty_like(x)
    scheduled.compiled()(x=x.copy(), y=x.copy(), z=x.copy(), out=out)
    np.testing.assert_allclose(out, x * x + x, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="no double precision symbol for opencl"):
        lowered.retarget("opencl")


def test_implement_refuses_wrong_order_or_late_step():
    k = combine
    base = Schedule(k, target="c")
    with pytest.raises(ValueError, match="does not match"):
        base.implement(k.out, using=fused_combine, inputs=(k.y, k.x, k.z))
    with pytest.raises(TypeError, match="comes before the loops"):
        base.split(k.i, 2).implement(k.out, using=fused_combine, inputs=(k.x, k.y, k.z))


@kernel
def chain(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real.exact],  # noqa: F821
):
    for i in x.dom:
        y[i] = x[i] * x[i] + x[i]
        z[i] = y[i] * y[i] + y[i]


def test_implement_protects_exact_and_internal_values():
    k = chain
    base = Schedule(k, target="c")
    with pytest.raises(ValueError, match="read again"):
        base.implement(k.y, using=fused_combine, inputs=(k.x,) * 3)
    with pytest.raises(ValueError, match="approximate"):
        base.implement(k.z, using=fused_combine, inputs=(k.y,) * 3)


@kernel
def neighbor(x: Arr[Fin[4], Real], out: Arr[Fin[4], Real]):
    for i in x.dom:
        out[i] = x[i] * x[i] + x[0]


def test_implement_refuses_ambiguous_reads():
    k = neighbor
    with pytest.raises(ValueError, match="one distinct read"):
        Schedule(k, target="c").implement(k.out, using=fused_combine, inputs=(k.x,) * 3)


def test_inspector_separates_mismatch_from_assumed_agreement():
    from scripts.inspect_recipes import inspect_recipes

    k = combine

    def use(*inputs):
        return lambda s: s.implement(k.out, using=fused_combine, inputs=inputs)

    report = inspect_recipes(
        Schedule(k), {"wrong": use(k.y, k.x, k.z), "match": use(k.x, k.y, k.z)}
    )
    refused, blocked = report["variants"]
    assert refused["state"] == "refused"
    assert blocked["state"] == "blocked"
    assert blocked["facts"][-1]["effective"] == "assumed"
