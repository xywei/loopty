"""The e-graph can move a launch boundary, without changing FP64 steps."""

import sys
from dataclasses import replace

import pytest
from benchmarks.kernels import Epilogue, Gemm, Mma
from benchmarks.kernels import placement_search as search

S = Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=2, instruction="m16n8k8")
S = S.stage("A", "B").copy_async(depth=16, padding=(0, 4), swizzle=("A",))
P = Gemm(
    128, 64, 32, allow_mma=True, epilogue=Epilogue(scale=-0.0, bias=True, relu=True)
)


@pytest.mark.parametrize("scale", [1.0, -0.5, -0.0])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("relu", [True, False])
def test_reachable_boundaries_agree_with_exhaustive_reference(scale, bias, relu):
    pytest.importorskip("egglog")
    p = replace(P, epilogue=Epilogue(scale=scale, bias=bias, relu=relu))
    exhaustive = set(p.placements(S))
    for seed in exhaustive:
        plans = search.egraph_placements(p, seed)
        assert plans[0] == seed
        assert len(plans) == len(exhaustive)
        assert set(plans) == exhaustive
    for plan in plans:
        k = p.build(plan)
        assert k.unit.epilogue.steps + k.post.steps == p.epilogue.steps
        if scale == 0:
            assert "-0.0" in "".join(stage.source() for stage in k.cuda_stages())


def test_local_search_respects_radius_and_does_not_grant_mma_permission():
    pytest.importorskip("egglog")
    p = replace(P, allow_mma=False)
    split = S.split_epilogue(before="bias")
    assert search.egraph_placements(p, split, rounds=0) == (split,)
    plans = search.egraph_placements(p, split, rounds=1)
    assert [s.split_before for s in plans] == ["bias", "relu", "scale"]
    for s in plans:
        with pytest.raises(ValueError, match="allow_mma"):
            p.build(s)
    assert search.egraph_placements(p, split, rounds=10**9) == (
        *plans,
        S,
    )


def test_optional_dependency_and_input_validation(monkeypatch):
    monkeypatch.setitem(sys.modules, "egglog", None)
    with pytest.raises(ImportError, match="egglog 14"):
        search.egraph_placements(P, S)
    assert len(list(P.placements(S))) == 4
    for rounds in (-1, True, 1.5):
        with pytest.raises(ValueError, match="rounds"):
            search.egraph_placements(P, S, rounds=rounds)
    with pytest.raises(ValueError, match="asynchronous"):
        search.egraph_placements(P, Mma(sm=90))
    with pytest.raises(ValueError, match="active"):
        search.egraph_placements(P, S.split_epilogue(before="sum"))


@pytest.mark.parametrize(
    "candidate",
    [
        (("bias",), ("relu",)),  # dropped scale
        (("bias", "scale=-0x0.0p+0"), ("relu",)),  # reordered
        (("scale=0x0.0p+0", "bias"), ("relu",)),  # signed zero changed
        (("scale=-0x0.0p+0", "bias"), ("bias", "relu")),  # duplicated
        (("scale=-0x0.0p+0",), ("bias", "relu")),  # two steps away
    ],
)
def test_reject_untrusted_extractions(monkeypatch, candidate):
    monkeypatch.setattr(search, "_boundaries", lambda *args: [candidate])
    with pytest.raises(ValueError, match="ordered epilogue"):
        search.egraph_placements(P, S, rounds=1)
