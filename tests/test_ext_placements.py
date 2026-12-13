"""Check every supported epilogue boundary without CUDA."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from benchmarks.kernels import Epilogue, Gemm, Mma, runtime

S = (
    Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=2, instruction="m16n8k8")
    .stage("A", "B")
    .copy_async()
)
P = Gemm(
    192, 96, 16, allow_mma=True, epilogue=Epilogue(scale=-0.5, bias=True, relu=True)
)


@pytest.mark.parametrize("scale", [1.0, -0.5])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("relu", [True, False])
def test_partition_includes_each_operation_once(scale, bias, relu):
    op = Epilogue(scale=scale, bias=bias, relu=relu)
    p = replace(P, epilogue=op)
    plans = list(p.placements(S))
    assert len(plans) == 1 + (scale != 1.0) + bias + relu
    z = np.array([-2.0, 1.0, 3.0]) if bias else None
    x = np.array([[3.0, 4.0, -5.0]])
    for s in plans:
        k = p.build(s)
        stages = k.cuda_stages()
        assert len(stages) == 1 + int(s.split_before is not None)
        assert sum("bias" in a.arguments for a in stages) == int(bias)
        if s.split_before:
            assert stages[1].launch == (72, 256)
            with pytest.raises(ValueError, match="two launches"):
                k.source()
        else:
            assert k.source() == stages[0].source()
        code = "".join(a.source() for a in stages)
        assert code.count("__dadd_rn") == int(bias)
        assert code.count("__dmul_rn") == int(scale != 1.0)
        assert code.count("value < 0.0") == int(relu)
        y = x.copy()
        for part in (k.unit.epilogue, k.post):
            part.apply(np, y, z if part.bias else None)
        np.testing.assert_array_equal(y, op.apply(np, x.copy(), z))


def test_refuse_missing_step_or_implicit_backend():
    with pytest.raises(ValueError, match="active"):
        replace(P, epilogue=Epilogue()).build(S.split_epilogue(before="bias"))
    with pytest.raises(ValueError, match="asynchronous"):
        list(P.placements(Mma(sm=90)))
    for mode in ("cuda_graph", "invalid"):
        with pytest.raises(ValueError, match="CUDA arrays|execution"):
            P.tune([S], np.eye(2), np.eye(2), reference=np.eye(2), execution=mode)


@pytest.mark.parametrize("cut", ["scale", "bias", "relu"])
def test_launch_binding(monkeypatch, cut):
    log = []

    def raw(source, name):
        def launch(grid, block, args, *, shared_mem):
            log.append((name, args))

        return launch

    device = SimpleNamespace(id=0, compute_capability="90")
    cuda = SimpleNamespace(
        Device=lambda: device, runtime=SimpleNamespace(getDevice=lambda: 0)
    )
    monkeypatch.setattr(
        runtime, "_cupy", lambda: SimpleNamespace(cuda=cuda, RawKernel=raw)
    )
    monkeypatch.setattr(runtime, "_buffers", lambda *args: args[3])
    a, b = (SimpleNamespace(data=SimpleNamespace(ptr=p)) for p in (16, 32))
    z, out = object(), object()
    run = P.build(S.split_epilogue(before=cut)).prepare(a, b, bias=z, out=out)
    assert run() is out
    assert log == [
        ("mma_gemm", (a, b, z, out) if cut == "relu" else (a, b, out)),
        ("finish_gemm", (out,) if cut == "relu" else (z, out)),
    ]
