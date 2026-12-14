"""The fused benchmark schedule set is inspectable without a device."""

from pathlib import Path

import pytest
from benchmarks.kernels import Epilogue, Gemm
from lanky.check import import_path

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/fused_gemm.py")
)


def problem(m=1024, n=128, k=16):
    return Gemm(
        m, n, k, allow_mma=True, epilogue=Epilogue(scale=0.5, bias=True, relu=True)
    )


def test_default_candidates_are_stable():
    plans = dict(bench.proposals(problem()))
    assert list(plans) == [f"k{depth}_rows{g}" for depth in (8, 16) for g in (1, 4, 8)]
    assert all((s.tiles_m, s.tiles_n) == (4, 4) for s in plans.values())
    wider = dict(bench.proposals(problem(), geometry=True))
    assert len(wider) == 24
    assert all(wider[key] == s for key, s in plans.items())


@pytest.mark.parametrize(
    "shape,expected",
    [
        ((64, 32, 8), {(2, 2)}),
        ((128, 32, 8), {(2, 2), (4, 2)}),
        ((64, 64, 8), {(2, 2), (2, 4)}),
        ((65, 64, 8), set()),
        ((64, 31, 8), set()),
        ((64, 32, 9), set()),
    ],
)
def test_complete_tiles_only(shape, expected):
    p = problem(*shape)
    plans = list(bench.proposals(p, geometry=True))
    assert {(s.tiles_m, s.tiles_n) for _, s in plans} == expected
    for _, s in plans:
        assert s.group_rows == 1 and s.movement.depth == 8
        assert p.m * p.n % 256 == 0
        assert p.build(s).launch == (
            p.m // (s.tiles_m * 32) * (p.n // (s.tiles_n * 16)),
            128,
        )


def test_split_suffix_only_on_additional_passes():
    p = problem(64, 32, 8)
    assert list(bench.proposals(p)) == []
    plans = list(bench.proposals(p, geometry=True, placements=True))
    name = "k8_rows1_tiles2x2"
    assert plans[0][0] == name and plans[0][1].split_before is None
    assert {key for key, _ in plans} == {
        name,
        *(f"{name}_split_before_{op}" for op in ("scale", "bias", "relu")),
    }
    assert len(plans) == 4


def test_warp_grid_search_uses_actual_block_shape():
    p = problem(1024, 1024, 16)
    candidates = dict(bench.proposals(p, geometry=True, warp_grids=True))
    assert {s.grid for s in candidates.values()} == {(1, 4), (2, 2), (4, 1)}
    for s in candidates.values():
        k = p.build(s)
        assert (k.unit.block_m, k.unit.block_n) == s.block_shape
        assert k.unit.pitch_b == s.block_shape[1] + s.movement.padding[1]
    narrow = problem(128, 16, 8)
    assert all(
        s.grid == (4, 1)
        for _, s in bench.proposals(narrow, geometry=True, warp_grids=True)
    )
    assert list(bench.proposals(narrow, geometry=True, warp_grids=True))


def test_pipeline_pairs_change_only_the_unroll_hint():
    from dataclasses import replace

    p = problem(1024, 1024, 1024)
    pairs = dict(bench.pipeline_pairs(p))
    assert len(pairs) == 6
    for name, factor in (("three", 3), ("large", 2), ("small", 8)):
        before = pairs[f"k_{name}_u1"]
        after = pairs[f"k_{name}_u{factor}"]
        assert replace(after, movement=replace(after.movement, unroll=1)) == before
        assert p.build(before).launch == p.build(after).launch
    assert not dict(bench.pipeline_pairs(problem(65, 64, 8)))


def test_direct_baseline_binds_once_and_reverses_operands(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    lib = Mock()
    lib.cublasCreate_v2.return_value = 0
    lib.cublasSetStream_v2.return_value = 0
    lib.cublasDgemm_v2.side_effect = [0, 1]
    monkeypatch.setattr(ctypes, "CDLL", lambda _: lib)
    cp = Mock()
    cp.cuda.get_current_stream.return_value.ptr = 42

    def array(shape, ptr):
        return SimpleNamespace(shape=shape, data=SimpleNamespace(ptr=ptr))

    a, b, out = array((3, 5), 1), array((5, 7), 2), array((3, 7), 3)
    post = Mock()
    with pytest.raises(RuntimeError, match="DGEMM failed"):
        with bench._dgemm(cp, a, b, out, post) as call:
            assert call() is out
            call()
    lib.cublasSetStream_v2.assert_called_once()
    lib.cublasDestroy_v2.assert_called_once()
    post.assert_called_once()
    args = lib.cublasDgemm_v2.call_args.args
    assert args[1:6] == (0, 0, 7, 3, 5)
    assert (args[7].value, args[9].value, args[12].value) == (2, 1, 3)
    assert (args[8], args[10], args[13]) == (7, 5, 7)
