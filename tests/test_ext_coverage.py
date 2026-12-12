"""Check access relations, including mutations that preserve total work."""

import pymbolic.primitives as p
import pytest

from loopty.loopy_ext import cpu, cuda
from loopty.loopy_ext.coverage import check_cpu, check_cuda


def _replace(unit, old, **changes):
    e = unit.default_entrypoint
    insns = [i.copy(**changes) if i.id == old.id else i for i in e.instructions]
    return unit.with_kernel(e.copy(instructions=insns))


def test_tail_and_padding():
    assert len(check_cpu(1, 3, 7, rows=4, width=4, pack=True)) == 2
    assert len(check_cpu(5, 8, 7, rows=3, width=4)) == 1


def test_missing_guard():
    unit = cpu.gemm(5, 7, 3, rows=2, width=4)
    store = next(
        i
        for i in unit.default_entrypoint.instructions
        if str(getattr(i, "expression", "")) == "out_1_3"
    )
    bad = _replace(unit, store, predicates=frozenset())
    with pytest.raises(ValueError, match="C slot out_1_3"):
        check_cpu(5, 7, 3, rows=2, width=4, unit=bad)


def test_reversed_panel_rows():
    unit = cpu.gemm(5, 7, 3, rows=2, width=4, pack=True)
    fill = unit.default_entrypoint.id_to_insn["fill"]
    expr = fill.expression
    s, j = expr.then.index_tuple
    bad = _replace(
        unit, fill, expression=p.If(expr.condition, p.Variable("B")[2 - s, j], 0.0)
    )
    with pytest.raises(ValueError, match="B panel source"):
        check_cpu(5, 7, 3, rows=2, width=4, pack=True, unit=bad)


@pytest.mark.parametrize(
    "m,n,k,warps", [(8, 8, 4, 1), (24, 48, 12, 3), (4096, 4096, 4096, 4)]
)
def test_fragment_coverage(m, n, k, warps):
    assert len(check_cuda(m, n, k, warps=warps)) == 2


def test_wrong_k_coordinate():
    unit = cuda.gemm(16, 32, 12, warps=2)
    load = unit.default_entrypoint.id_to_insn["load_b"]
    s, j = load.expression.index_tuple
    bad = _replace(unit, load, expression=p.Variable("B")[11 - s, j])
    with pytest.raises(ValueError, match="B fragment"):
        check_cuda(16, 32, 12, warps=2, unit=bad)


def test_duplicate_register():
    unit = cuda.gemm(16, 32, 12, warps=2)
    store = unit.default_entrypoint.id_to_insn["store1"]
    bad = _replace(unit, store, expression=p.Variable("c0"))
    with pytest.raises(ValueError, match="duplicate"):
        check_cuda(16, 32, 12, warps=2, unit=bad)


def test_divergent_mma():
    unit = cuda.gemm(16, 32, 12, warps=2)
    mma = unit.default_entrypoint.id_to_insn["mma"]
    partial = p.Comparison(p.Variable("tid"), "<", 31)
    bad = _replace(unit, mma, predicates=frozenset([partial]))
    with pytest.raises(ValueError, match="mma must run unconditionally"):
        check_cuda(16, 32, 12, warps=2, unit=bad)
