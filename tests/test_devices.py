"""Device selection and compilation without a GPU, network or OpenCL driver."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from examples.steps import step_43

from loopty.stdlib import devices
from loopty.stdlib.workers import Worker


def test_native_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", None)
    (cpu,) = devices.discover()
    assert cpu.key == "cpu" and cpu.queue() is None
    x = np.linspace(0, 1, 13)
    run = devices.bind(cpu, step_43.build)
    np.testing.assert_allclose(run(x), sum(np.exp(-x * k) for k in step_43.RATES))


def test_peer_chunks(monkeypatch):
    monkeypatch.setattr(step_43, "CHUNK", 4)
    x = np.linspace(0, 1, 17)
    with Worker(step_43.__file__).connect() as peer:
        (cpu,) = devices.discover(peer=peer)
        for cut in (0, 6, len(x)):
            run = step_43.prepare(len(x), cut, cpu, peer)
            np.testing.assert_allclose(
                run(x), sum(np.exp(-x * k) for k in step_43.RATES)
            )


def test_select_and_cache(monkeypatch):
    def gpu(name):
        return SimpleNamespace(
            name=name,
            driver_version="1",
            type=1,
            double_fp_config=1,
            max_work_group_size=128,
            global_mem_size=512,
        )

    hardware = [gpu("small"), gpu("large")]
    vendor = SimpleNamespace(name="example", get_devices=lambda: hardware)
    cl = SimpleNamespace(
        get_platforms=lambda: [vendor],
        device_type=SimpleNamespace(to_string=lambda code: "GPU"),
        Context=lambda devices: devices,
        CommandQueue=lambda context, device: (context, device),
    )
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    builds = []

    def build(device):
        builds.append(device)
        return lambda x: x + 1

    registered = devices.operations(build)

    class Peer:
        def invoke(self, name, *inputs):
            return registered[name](*inputs)

    peer = Peer()
    _, a, b = devices.discover(peer=peer, opencl=True)
    assert b.key == "opencl:0:1"
    assert b.queue() == ([hardware[1]], hardware[1])
    for device in (a, b, b):
        assert devices.bind(device, build, peer=peer)(np.array([1]))[0] == 2
    assert builds == [a, b]

    with pytest.raises(ValueError, match="requires FP64"):
        step_43.build(replace(a, fp64=False))
    with pytest.raises(ValueError, match="requires FP64"):
        step_43.build(replace(a, max_group=32))
    hardware.reverse()
    with pytest.raises(ValueError, match="changed"):
        a.queue()
    stale = replace(a, driver="old")
    with pytest.raises(ValueError, match="changed"):
        devices.bind(stale, build, peer=peer)(np.array([1]))
