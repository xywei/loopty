"""CUDA warp sums can be checked and inspected without a GPU."""

from dataclasses import FrozenInstanceError, replace

import loopy as lp
import pymbolic.primitives as p
import pytest
from benchmarks.kernels.warp import WarpSum


def test_warp_sum_requires_explicit_permission():
    plan = WarpSum(5, 37)
    with pytest.raises(FrozenInstanceError):
        plan.allow_reassociation = True
    with pytest.raises(ValueError, match="allow_reassociation=True"):
        plan.build()
    with pytest.raises(ValueError, match="boolean"):
        replace(plan, allow_reassociation=1)
    assert replace(plan, allow_reassociation=True).build().launch == (5, 32)


@pytest.mark.parametrize(
    "rows,cols", [(0, 5), (3, False), (1, -1), (2**31, 1), (1, 2**61)]
)
def test_invalid_shape(rows, cols):
    with pytest.raises(ValueError):
        WarpSum(rows, cols)


@pytest.mark.parametrize("cols", [1, 31, 32, 33, 77])
def test_full_warp_even_for_tails(cols):
    plan = WarpSum(3, cols, allow_reassociation=True)
    kernel = plan.build()
    assert plan.check(kernel.unit) == kernel.checks
    assert kernel.launch == (3, 32)
    code = kernel.source()
    assert "__launch_bounds__(32) warp_sum" in code
    assert code.count("__shfl_down_sync") == 5
    assert code.rindex("__shfl_down_sync") < code.index("if (") < code.index("out[")
    for offset in (16, 8, 4, 2, 1):
        assert f"__shfl_down_sync(0xffffffffu, v{offset * 2}, {offset})" in code


def _mutate(unit, name, **changes):
    entry = unit.default_entrypoint
    insns = [i.copy(**changes) if i.id == name else i for i in entry.instructions]
    return unit.with_kernel(entry.copy(instructions=insns))


def test_reject_missing_tail_guard_and_bad_padding():
    plan = WarpSum(1, 33, allow_reassociation=True)
    unit = plan.build().unit
    expr = unit.default_entrypoint.id_to_insn["partial"].expression
    term = expr.expr
    for condition, neutral, reason in [
        (term.condition, 1.0, "zero-padded"),
        (p.Comparison(p.Variable("step"), "<", 2), 0.0, "warp input"),
    ]:
        bad = lp.Reduction(
            expr.operation, expr.inames, p.If(condition, term.then, neutral)
        )
        with pytest.raises(ValueError, match=reason):
            plan.check(_mutate(unit, "partial", expression=bad))


def test_reject_divergence_partial_mask_or_wrong_leader():
    plan = WarpSum(3, 37, allow_reassociation=True)
    unit = plan.build().unit
    only_one = frozenset([p.Comparison(p.Variable("lane"), "==", 1)])
    with pytest.raises(ValueError, match="unconditionally"):
        plan.check(_mutate(unit, "shuffle8", predicates=only_one))
    expr = unit.default_entrypoint.id_to_insn["shuffle4"].code
    with pytest.raises(ValueError, match="full-mask"):
        plan.check(
            _mutate(unit, "shuffle4", code=expr.replace("0xffffffffu", "0xffffu"))
        )
    for guard in (only_one, frozenset()):
        with pytest.raises(ValueError, match="warp leader"):
            plan.check(_mutate(unit, "store", predicates=guard))


def test_prepare_validates_bindings_before_cuda_submission(monkeypatch):
    import numpy as np
    from benchmarks.kernels import runtime

    monkeypatch.setattr(runtime, "_cupy", lambda: np)
    monkeypatch.setattr(runtime, "_cuda_call", lambda xp, k, args: lambda: args[-1])
    kernel = WarpSum(3, 7, allow_reassociation=True).build()
    a = np.ones((3, 7))
    run = kernel.prepare(a)
    assert run().shape == (3,) and run() is run()
    out = np.zeros(3)
    assert kernel.run(a, out=out) is out
    with pytest.raises(ValueError, match="disjoint"):
        kernel.prepare(a, out=a[0, :3])
    with pytest.raises(ValueError, match="C-contiguous"):
        kernel.prepare(a[:, ::-1])
    with pytest.raises(ValueError, match="float64"):
        kernel.prepare(a, out=out.astype(np.float32))
