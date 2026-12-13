"""Exercise named, checked CUDA plans without a device."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from benchmarks.kernels import Epilogue, Gemm, Mma, Simd, graph, runtime
from benchmarks.kernels.execution import ExecutionPlan, GemmStep

TILE = (
    Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=2, instruction="m16n8k8")
    .stage("A", "B")
    .copy_async()
)


@pytest.fixture()
def plan():
    first = Gemm(64, 32, 16, allow_mma=True, epilogue=Epilogue(bias=True, relu=True))
    second = Gemm(64, 64, 32, allow_mma=True)
    kernel = first.build(TILE.split_epilogue(before="bias"))
    return ExecutionPlan((GemmStep(kernel, "x", "w", "t", "z"),)).then(
        second.build(TILE), left="t", right="v", output="y"
    )


def test_named_launch_metadata(plan):
    assert plan.inputs == ("x", "w", "z", "v")
    assert plan.outputs == ("t", "y")
    assert plan.shapes == {
        "x": (64, 16),
        "w": (16, 32),
        "z": (32,),
        "t": (64, 32),
        "v": (32, 64),
        "y": (64, 64),
    }
    with pytest.raises(TypeError):
        plan.shapes["t"] = (1,)
    stages = plan.cuda_stages()
    assert [s.arguments for s in stages] == [
        ("x", "w", "t"),
        ("z", "t"),
        ("t", "v", "y"),
    ]
    assert [s.launch for s in stages] == [(1, 128), (8, 256), (2, 128)]
    first, last = plan.steps
    fused = replace(first, kernel=first.kernel.problem.build(TILE))
    assert ExecutionPlan((fused, last)).cuda_stages()[0].arguments == (
        "x",
        "w",
        "z",
        "t",
    )
    transposed = Gemm(32, 16, 64, transpose_a=True, transpose_b=True, allow_mma=True)
    extended = plan.then(transposed.build(Mma(sm=90)), left="t", right="u", output="q")
    assert extended.shapes["u"] == (16, 64)
    assert extended.shapes["q"] == (32, 16)


def test_invalid_edges(plan):
    first, last = plan.steps
    with pytest.raises(ValueError, match="one or more"):
        ExecutionPlan(())
    with pytest.raises(ValueError, match="before"):
        ExecutionPlan((last, first))
    with pytest.raises(ValueError, match="one writer"):
        ExecutionPlan((first, first))
    with pytest.raises(ValueError, match="distinct"):
        replace(first, output="x")
    with pytest.raises(ValueError, match="nonempty"):
        replace(first, right="")
    with pytest.raises(ValueError, match="bias name"):
        replace(first, bias=None)
    with pytest.raises(ValueError, match="bias name"):
        replace(last, bias="v")
    with pytest.raises(ValueError, match="shaped"):
        ExecutionPlan((first, replace(last, left="x")))
    with pytest.raises(ValueError, match="shaped"):
        ExecutionPlan((first, replace(last, right="z")))
    with pytest.raises(ValueError, match="shaped"):
        wrong = Gemm(64, 64, 16, allow_mma=True).build(TILE)
        ExecutionPlan((first, replace(last, kernel=wrong)))
    with pytest.raises(ValueError, match="CUDA"):
        replace(last, kernel=Gemm(4, 4, 4).build(Simd()))
    with pytest.raises(ValueError, match="checked kernel"):
        replace(first, kernel=replace(first.kernel, launch=(2, 128)))
    with pytest.raises(ValueError, match="checked kernel"):
        replace(first, kernel=replace(first.kernel, post=Epilogue()))


class DeviceArray:
    device = SimpleNamespace(id=0)
    dtype = np.dtype("float64")
    flags = SimpleNamespace(c_contiguous=True)

    def __init__(self, shape, addr):
        self.shape = shape
        self.nbytes = 8 * np.prod(shape)
        self.data = SimpleNamespace(ptr=addr)


@pytest.fixture()
def gpu(monkeypatch, plan):
    launches = []
    allocated = []

    def empty(shape, dtype):
        a = DeviceArray(shape, (len(allocated) + 1) * 2**20)
        allocated.append(a)
        return a

    def raw(src, name):
        def submit(grid, block, args, **kwargs):
            launches.append((name, args))

        return submit

    device = SimpleNamespace(id=0, compute_capability="90")
    cuda = SimpleNamespace(
        Device=lambda: device, runtime=SimpleNamespace(getDevice=lambda: 0)
    )
    xp = SimpleNamespace(
        cuda=cuda, ndarray=DeviceArray, RawKernel=raw, empty=empty, __name__="cupy"
    )
    monkeypatch.setattr(runtime, "_cupy", lambda: xp)
    buffers = {n: empty(plan.shapes[n], float) for n in plan.inputs}
    return SimpleNamespace(launches=launches, buffers=buffers, allocated=allocated)


@pytest.mark.parametrize("preallocate", [True, False])
def test_order_and_ownership(gpu, plan, preallocate):
    arrays = gpu.buffers
    if preallocate:
        arrays["t"] = DeviceArray((64, 32), 9 * 2**20)
    call = plan.prepare(arrays)
    assert len(gpu.allocated) == 6 - int(preallocate)
    assert not gpu.launches
    result = call()
    if preallocate:
        assert result["t"] is arrays["t"]
    assert gpu.launches == [
        ("mma_gemm", (arrays["x"], arrays["w"], result["t"])),
        ("finish_gemm", (arrays["z"], result["t"])),
        ("mma_gemm", (result["t"], arrays["v"], result["y"])),
    ]
    assert result is call()
    assert len(gpu.allocated) == 6 - int(preallocate)
    with pytest.raises(TypeError):
        result["t"] = None


def test_sequence_capture(monkeypatch, gpu, plan):
    captured = []

    def capture(submit, *, out):
        captured.append(out)
        submit()
        return lambda: gpu.launches.append("replay")

    monkeypatch.setattr(graph, "capture", capture)
    call = plan.prepare(gpu.buffers, execution="cuda_graph")
    assert len(gpu.launches) == 3
    assert captured == [call()["y"]]
    assert gpu.launches[-1] == "replay"


def test_binding_errors_before_launch(plan, gpu):
    with pytest.raises(ValueError, match="missing input buffer z"):
        plan.prepare(dict(gpu.buffers, z=None))
    with pytest.raises(ValueError, match="missing input buffer x"):
        plan.prepare({})
    with pytest.raises(ValueError, match="output array"):
        plan.prepare(dict(gpu.buffers, t=None))
    with pytest.raises(ValueError, match="unknown"):
        plan.prepare(dict(gpu.buffers, typo=object()))
    with pytest.raises(ValueError, match="cuda_graph"):
        plan.prepare(gpu.buffers, execution="sometimes")
    # The final destination and an earlier external bias never occur
    # together in a single launch. Reject partial overlap across passes.
    y = DeviceArray((64, 64), gpu.buffers["z"].data.ptr + 16)
    with pytest.raises(ValueError, match="disjoint"):
        plan.prepare(dict(gpu.buffers, y=y), execution="cuda_graph")
    assert not gpu.launches


def test_rewrite_one_product_keeps_dependent_launches(plan):
    with pytest.raises(ValueError, match="unknown plan output"):
        plan.egraph_variants("x")
    pytest.importorskip("egglog")
    variants = plan.egraph_variants("t")
    assert variants[0] == plan
    assert len(variants) == 3
    assert [v.steps[0].kernel.schedule.split_before for v in variants] == [
        "bias",
        "relu",
        None,
    ]
    for variant in variants:
        assert variant.shapes == plan.shapes
        assert variant.steps[-1] is plan.steps[-1]
        assert variant.cuda_stages()[-1].arguments == ("t", "v", "y")
    assert len(variants[-1].cuda_stages()) == 2
