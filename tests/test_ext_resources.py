"""CUDA resource observations and their bounded influence on proposals."""

import json
from dataclasses import replace
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
from benchmarks.kernels import Gemm, Mma, tuning
from benchmarks.kernels.resources import inspect_launch

from evolution_driver import Evolution

S = (
    Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
    .stage("A", "B")
    .copy_async()
)


def observe(active=2):
    raw = SimpleNamespace(
        num_regs=245,
        local_size_bytes=0,
        shared_size_bytes=16,
        kernel=SimpleNamespace(ptr=7),
    )
    stage = SimpleNamespace(
        entrypoint="mma_gemm", launch=(128, 128), shared_bytes=50176
    )

    def resident(ptr, threads, dynamic):
        assert (ptr, threads, dynamic) == (7, 128, 50176)
        return active

    device = SimpleNamespace(attributes={"MultiProcessorCount": 132})
    driver = SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=resident)
    return inspect_launch(
        SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device, driver=driver)),
        stage,
        raw,
    )


def test_grid_capacity_and_replay():
    r = observe()
    assert r.grid_waves == 128 / 264
    assert r.dynamic_shared_bytes == 50176 and r.static_shared_bytes == 16
    t = tuning.Trial(S, 1, (0.1,), 0.0, (), resources=(r,))
    selection = tuning.Selection((t,), (), None, "cuda_graph")
    report = json.loads(json.dumps(selection.to_json()))
    assert report["trials"][0]["resources"][0]["registers_per_thread"] == 245
    assert report["execution"] == "cuda_graph"
    assert tuning.schedules_from_report(report) == (S,)
    with pytest.raises(ValueError, match="resident"):
        observe(0)


def test_resource_hint_preserves_budget_and_custom_proposals():
    t = tuning.Trial(S, 1, (0.1,), 0.0, (), resources=(observe(),))
    child = replace(S, tiles_m=2, tiles_n=2)
    policy = Evolution([S])
    for seed in range(5):
        assert policy.children((t,), [S], Random(seed), 1) == (child,)
        assert child not in policy.children((t,), [S, child], Random(seed), 3)
    custom = Evolution([S], propose=lambda parents, rng: [S.pipeline(stages=3)])
    assert custom.children((t,), [S], Random(0), 1) == (S.pipeline(stages=3),)


def test_cuda_observations_explicit():
    a = np.eye(2)
    for flag in (True, "yes"):
        with pytest.raises(ValueError, match="resources"):
            Gemm(2, 2, 2).tune([], a, a, reference=a, resources=flag)
