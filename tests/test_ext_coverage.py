"""Check access relations, including mutations that preserve total work."""

import pymbolic.primitives as p
import pytest
from benchmarks.kernels import cpu, cuda
from benchmarks.kernels.coverage import check_cpu, check_cuda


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


@pytest.mark.parametrize("block_k", [1, 4, 20])
def test_blocked_panel(block_k):
    facts = check_cpu(
        3,
        7,
        9,
        rows=2,
        width=4,
        pack=True,
        block_k=block_k,
        transpose_b=True,
        contract=True,
    )
    assert "per K block" in facts[0]


def test_lost_k_tail_guard():
    opts = dict(rows=2, width=4, pack=True, block_k=4)
    unit = cpu.gemm(3, 7, 9, **opts)
    fill = unit.default_entrypoint.id_to_insn["fill"]
    src = fill.expression.then
    _, j = src.index_tuple
    bad = _replace(unit, fill, expression=p.If(p.Comparison(j, "<", 7), src, 0.0))
    with pytest.raises(ValueError, match="B panel source"):
        check_cpu(3, 7, 9, **opts, unit=bad)


def test_partial_sum_missing_last_update():
    opts = dict(rows=2, width=4, pack=True, block_k=4)
    unit = cpu.gemm(3, 7, 9, **opts)
    store = next(
        i for i in unit.default_entrypoint.instructions if "C" in i.assignee_var_names()
    )
    bad = _replace(
        unit,
        store,
        predicates=store.predicates | {p.Comparison(p.Variable("tile_k"), "<", 2)},
    )
    with pytest.raises(ValueError, match="C slot .* missing"):
        check_cpu(3, 7, 9, **opts, unit=bad)


def test_warp_zero_stages_transposed_a():
    facts = check_cuda(16, 48, 12, warps=3, stage_a=True, transpose_a=True)
    assert "barrier" in facts[-1]


def test_every_warp_writes_panel():
    unit = cuda.gemm(16, 32, 12, warps=2, stage_a=True)
    fill = unit.default_entrypoint.id_to_insn["fill_a"]
    bad = _replace(unit, fill, predicates=frozenset())
    with pytest.raises(ValueError, match="A panel source"):
        check_cuda(16, 32, 12, warps=2, stage_a=True, unit=bad)


def test_wrong_panel_slot():
    unit = cuda.gemm(16, 32, 12, warps=2, stage_a=True)
    load = unit.default_entrypoint.id_to_insn["load_a"]
    bad = _replace(
        unit, load, expression=p.Variable("panel")[31 - p.Variable("tid") % 32]
    )
    with pytest.raises(ValueError, match="A panel read"):
        check_cuda(16, 32, 12, warps=2, stage_a=True, unit=bad)


@pytest.mark.parametrize("missing", ["ready_a", "release_a"])
def test_missing_barrier(missing):
    unit = cuda.gemm(16, 32, 12, warps=2, stage_a=True)
    entry = unit.default_entrypoint
    bad = unit.with_kernel(
        entry.copy(instructions=[i for i in entry.instructions if i.id != missing])
    )
    with pytest.raises(ValueError, match=f"barrier {missing}"):
        check_cuda(16, 32, 12, warps=2, stage_a=True, unit=bad)
