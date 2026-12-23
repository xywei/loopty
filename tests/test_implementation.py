"""Library substitutions retain their explicit trust boundary through replay."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, library
from loopty.backends.executor import emit_code
from loopty.math import exp
from loopty.verify.proof_gate import proof_gate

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


@kernel
def weighted_combine(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        out[i] = (x[i] * y[i] + z[i]) * x[0]


def test_subregion_keeps_context_and_separate_output_assumption():
    k = weighted_combine
    base = Schedule(k)
    region = k.out.read(k.x) * k.out.read(k.y) + k.out.read(k.z)
    candidate = base.implement(region, using=fused_combine, inputs=(k.x, k.y, k.z))
    match, local, context = candidate.facts()
    assert match.status is Status.DECIDED
    assert local.status is context.status is Status.ASSUMED
    assert context.kind == "implementation-output"
    assert context.rests_on == (local.id,)
    assert "original kernel" in context.statement
    assert "x[0]" not in match.statement
    assert "x[0]" in context.statement
    assert proof_gate(candidate, [local])[1] == "assumed"
    assert "fma(x[i], y[i], z[i])" in emit_code(candidate)
    x = np.array([2.0, -3.0, 4.0])
    y = np.array([1.0, 2.0, 3.0])
    z = np.array([0.0, 1.0, 2.0])
    out = np.empty_like(x)
    candidate.split(k.i, 2).compiled()(x=x, y=y, z=z, out=out)
    np.testing.assert_allclose(out, (x * y + z) * x[0])


@library(c="exp", opencl="exp", within=1e-14)
def regional_exp(x: Real) -> Real:
    return exp(x)


@kernel
def paired_exp(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        out[i] = exp(x[i]) + exp(y[i])


def test_reusable_scalar_regions_retarget_independently():
    k = paired_exp
    base = Schedule(k)
    with pytest.raises(ValueError, match="expected one occurrence"):
        base.implement(k.out.call(exp), using=regional_exp, inputs=(k.x,))
    with pytest.raises(ValueError, match="one distinct read"):
        base.implement(k.out.call(exp, reading=k.x), using=regional_exp, inputs=(k.y,))

    def lower(s, operand):
        where = k.out.call(exp, reading=operand)
        return s.implement(where, using=regional_exp, inputs=(operand,))

    left = lower(base, k.x)
    both = lower(left, k.y)
    assert len(both.facts()) == 6
    assert proof_gate(both, left.facts())[1] == "assumed"
    device = both.retarget("opencl")
    assert device.facts()[0].id == both.facts()[0].id
    assert device.facts()[2].id != both.facts()[2].id
    assert device.retarget("c").key == both.key
    assert "regional_exp(x[i])" in str(left.term.stmts[0].expr)
    assert "regional_exp(y[i])" not in str(left.term.stmts[0].expr)
    assert "regional_exp(y[i])" in str(both.term.stmts[0].expr)
