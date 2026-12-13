"""Composition, refusals and device binding of asynchronous MMA schedules."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from benchmarks.kernels import AsyncCopy, Gemm, Mma, Refusal, runtime

DIRECT = Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
BOTH = DIRECT.stage("A", "B")
ASYNC = BOTH.copy_async(depth=16)
PROBLEM = Gemm(256, 192, 48, allow_mma=True)


def test_checked_pipeline_exports_launch_and_shared_allocation():
    assert DIRECT.movement is BOTH.movement is None
    assert ASYNC.movement == AsyncCopy(depth=16)
    kernel = PROBLEM.build(ASYNC.pipeline(stages=3))
    assert kernel.launch == (6, 128)
    assert kernel.shared_bytes == 82944
    assert "82944 dynamic shared bytes" in kernel.explain()
    assert "cp.async.commit_group" in kernel.source()
    assert kernel.entrypoint == "mma_gemm"
    assert ASYNC.movement.stages == 2
    with pytest.raises(ValueError, match="copy_async"):
        DIRECT.pipeline(stages=2)
    with pytest.raises(ValueError, match="allow_mma"):
        replace(PROBLEM, allow_mma=False).build(ASYNC)


@pytest.mark.parametrize(
    ("plan", "reason"),
    [
        (DIRECT.stage("B").copy_async(), "stage"),
        (replace(ASYNC, warps=8), "warps"),
        (replace(ASYNC, tiles_m=4.0), "tiles_m"),
        (BOTH.copy_async(bytes=8), "16 bytes"),
        (BOTH.copy_async(padding=(1, 2)), "padding"),
        (BOTH.copy_async(padding=(0, -2)), "padding"),
        (BOTH.copy_async(depth=4), "depth"),
        (ASYNC.pipeline(stages=True), "integers"),
        (ASYNC.pipeline(stages=4), "stages"),
    ],
)
def test_bad_movements_are_actionable_refusals(plan, reason):
    (result,) = PROBLEM.explore([plan])
    assert isinstance(result, Refusal) and reason in result.reason


def test_missing_tail_and_layout_support_are_explicit():
    for problem in (replace(PROBLEM, m=129), replace(PROBLEM, k=24)):
        with pytest.raises(ValueError, match="full tiles"):
            problem.build(ASYNC)
    with pytest.raises(ValueError, match="transposed"):
        replace(PROBLEM, transpose_b=True).build(ASYNC)


def test_opt_in_is_lazy_and_shared_size_reaches_every_launch(monkeypatch):
    log = []
    kernel = PROBLEM.build(ASYNC)

    class Raw:
        def __init__(self, source, name):
            assert name == "mma_gemm"

        def __setattr__(self, key, value):
            log.append((key, value))

        def __call__(self, grid, block, args, *, shared_mem):
            log.append((grid, block, shared_mem))

    device = SimpleNamespace(
        id=0,
        compute_capability="90",
        attributes={"MaxSharedMemoryPerBlockOptin": 96000},
    )
    cuda = SimpleNamespace(
        Device=lambda: device, runtime=SimpleNamespace(getDevice=lambda: 0)
    )
    xp = SimpleNamespace(cuda=cuda, RawKernel=Raw)
    monkeypatch.setattr(runtime, "_cupy", lambda: xp)
    monkeypatch.setattr(runtime, "_buffers", lambda *args: args[3])
    a, b = (SimpleNamespace(data=SimpleNamespace(ptr=p)) for p in (16, 40))
    with pytest.raises(ValueError, match="alignment for B"):
        kernel.prepare(a, b)
    b.data.ptr = 48
    out = object()
    call = kernel.prepare(a, b, out=out)
    assert log == []
    assert call() is call() is out
    assert log == [
        ("max_dynamic_shared_size_bytes", 55296),
        ((6,), (128,), 55296),
        ((6,), (128,), 55296),
    ]
    device.attributes["MaxSharedMemoryPerBlockOptin"] = 49152
    with pytest.raises(ValueError, match="device allows"):
        kernel.prepare(a, b)


def test_mixed_panel_layout_is_local_to_the_recipe():
    mixed = BOTH.copy_async(depth=16, padding=(0, 4), swizzle=("A",))
    kernel = PROBLEM.build(mixed.pipeline(stages=3))
    assert "XOR shared columns of A" in kernel.explain()
    assert kernel.shared_bytes == 8 * 3 * (128 * 16 + 16 * 68)
    assert kernel.unit.swizzle == ("A",)
    assert ASYNC.movement.swizzle == ()
    assert "XOR" not in PROBLEM.build(ASYNC).explain()
    (refused,) = PROBLEM.explore([BOTH.copy_async(swizzle=("C",))])
    assert "swizzle" in refused.reason


def test_named_chain_preserves_checks_and_permissions():
    from benchmarks.kernels import GemmChain, Product

    p = Gemm(128, 64, 16)
    q = Gemm(128, 64, 64)
    chain = GemmChain((Product("T", "X", "Y", p), Product("Z", "T", "D", q)))
    with pytest.raises(ValueError, match="allow_mma"):
        chain.plan(ASYNC)
    wide = replace(ASYNC, warps=4, tiles_n=2)
    plan = chain.plan({"T": wide, "Z": ASYNC}, allow_mma=True)
    assert plan.inputs == ("X", "Y", "D")
    assert plan.outputs == ("T", "Z")
    assert plan.shapes["T"] == (128, 64)
    assert [stage.arguments for stage in plan.cuda_stages()] == [
        ("X", "Y", "T"),
        ("T", "D", "Z"),
    ]
    assert replace(p, allow_mma=True).build(wide).plan().outputs == ("C",)
    with pytest.raises(ValueError, match="exact"):
        GemmChain((replace(chain[0], exact=True),)).plan(ASYNC, allow_mma=True)
