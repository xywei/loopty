"""Problem semantics cannot be dropped by a scheduling proposal or by replay."""

import json
from dataclasses import replace

import numpy as np
import pytest
from benchmarks.kernels import Epilogue, Gemm, Mma, Refusal, Simd, runtime
from benchmarks.kernels.tuning import schedules_from_report

TILE = Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
GROUPED = TILE.stage("A", "B").copy_async().group_blocks(rows=4)
FUSED = Epilogue(scale=-0.5, bias=True, relu=True)


@pytest.mark.parametrize(
    "scale", [True, "1", float("inf"), float("nan"), 2**53 + 1, 10**400]
)
def test_epilogue_invalid_scale(scale):
    with pytest.raises(ValueError, match="scale"):
        Epilogue(scale=scale)


def test_relu_semantics():
    a = np.array([-0.0, -1.0, 2.0, np.nan])
    out = Epilogue(relu=True).apply(np, a, None)
    assert np.signbit(out[0]) and not np.signbit(out[1])
    np.testing.assert_array_equal(out, [-0.0, 0.0, 2.0, np.nan])
    with pytest.raises(ValueError, match="boolean"):
        Epilogue(bias="column")


def test_schedule_cannot_drop_epilogue_or_traversal():
    p = Gemm(640, 192, 40, allow_mma=True, epilogue=FUSED)
    for rejection in p.explore([TILE, Simd(), TILE.stage("A", "B")]):
        assert isinstance(rejection, Refusal) and "epilogue" in rejection.reason
    k = p.build(GROUPED)
    assert k.unit.epilogue == FUSED and k.unit.group_rows == 4
    assert k.launch == (15, 128)
    assert "Fused store" in k.explain()
    assert "4 block rows" in k.explain()
    with pytest.raises(ValueError, match="copy_async"):
        replace(p, epilogue=Epilogue()).build(TILE.group_blocks(rows=2))
    with pytest.raises(ValueError, match="positive integer"):
        p.build(GROUPED.group_blocks(rows=True))


def test_vendor_measures_whole_problem_and_observes_changed_bias():
    p = Gemm(2, 3, 4, epilogue=FUSED)
    a = np.arange(8.0).reshape(2, 4)
    b = np.arange(12.0).reshape(4, 3)
    bias = np.array([30.0, 0.0, 500.0])
    expected = np.maximum(-0.5 * (a @ b) + bias, 0.0)
    sel = p.tune(
        [Simd()], a, b, bias=bias, reference=expected, include_blas=True, rounds=1
    )
    assert "epilogue" in sel.best.schedule
    assert "epilogue" in sel.refused[0].reason
    np.testing.assert_array_equal(sel.run(), expected)
    bias += 100
    np.testing.assert_array_equal(sel.run(), np.maximum(-0.5 * (a @ b) + bias, 0.0))
    assert schedules_from_report(json.loads(json.dumps(sel.to_json()))) == ()


def test_bias_is_an_explicit_disjoint_input():
    p = Gemm(2, 3, 4, epilogue=FUSED)
    a, b, out = np.ones((2, 4)), np.ones((4, 3)), np.zeros((2, 3))

    def bind(bias, problem=p):
        return runtime._buffers(problem, a, b, out, np, bias)

    assert bind(np.zeros(3)) is out
    for bad in (None, np.ones(2), np.ones(3, dtype=np.float32), np.ones(6)[::2]):
        with pytest.raises(ValueError, match="bias"):
            bind(bad)
    for alias in (out[0], b[0], a[0, :3]):
        with pytest.raises(ValueError, match="disjoint"):
            bind(alias)
    with pytest.raises(ValueError, match="unexpected"):
        bind(np.ones(3), replace(p, epilogue=Epilogue()))
