"""Geometry and launch tests for the standalone FP64 OpenCL controls."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from lanky.check import import_path

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/blas_gpu_blocked.py")
)


def test_output_partition_and_bounds():
    assert not bench.variants(7)
    assert not bench.variants(4097)
    assert len(bench.variants(128)) == 4
    for n in (128, 129, 192, 4096):
        for name in bench.variants(n) + bench.extra_variants(n):
            grid, (x, y) = bench._geometry(n, name)
            rows, cols, depth, _, _ = (bench._PLANS | bench._EXTRA)[name]
            assert (rows + cols) * (depth + 1) * 8 <= 48 * 1024
            for size, lanes, tile in ((grid[0], x, cols), (grid[1], y, rows)):
                assert size % lanes == 0
                outputs = [
                    group * tile + lane + r * lanes
                    for group in range(size // lanes)
                    for lane in range(lanes)
                    for r in range(tile // lanes)
                ]
                assert sorted(p for p in outputs if p < n) == list(range(n))


@pytest.mark.parametrize("name", bench.variants(128))
def test_blocked_bindings(monkeypatch, name):
    cl = MagicMock()
    cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE = 1
    cl.Kernel.side_effect = [MagicMock(), MagicMock()]
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    queue = SimpleNamespace(context=None, properties=0)
    data = {
        key: SimpleNamespace(
            shape=(128, 128),
            flags=SimpleNamespace(c_contiguous=True),
            dtype=np.float64,
            offset=0,
            data=SimpleNamespace(int_ptr=i),
        )
        for i, key in enumerate("AUBVY")
    }
    specs = bench.build(queue, data, name)
    for (kernel, grid, local), keys, transpose, call in zip(
        specs, ("UBV", "AVY"), (1, 0), cl.Program.call_args_list, strict=True
    ):
        assert f"#define TRANSPOSE {transpose}" in call.args[1]
        assert (grid, local) == bench._geometry(128, name)
        kernel.set_args.assert_called_once_with(*(data[k].data for k in keys))


def test_opencl_frontend():
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("requires a Clang OpenCL frontend")
    for n in (128, 129):
        for name in bench.variants(n) + bench.extra_variants(n):
            for transpose in (True, False):
                subprocess.run(
                    [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-"],
                    input=bench._source(n, name, transpose),
                    text=True,
                    check=True,
                )


def test_dot_controls():
    extra = import_path(str(Path(bench.__file__).with_name("blas_gpu_extra.py")))
    assert not extra.variants(33)
    assert not extra.variants(2048)
    assert len(extra.variants(256)) == 2
    for name in extra.variants(256):
        code = extra._source(256, name)
        assert "barrier(" not in code
        assert "double2" in code
        clang = shutil.which("clang")
        if clang:
            subprocess.run(
                [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-"],
                input=code,
                text=True,
                check=True,
            )
