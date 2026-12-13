"""Exercise the packed and streamed panel edges, including unaligned tails."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/blas_cpu_blocked.py")
)


def test_panel_sizes():
    for n in (128, 160, 255, 256, 4096):
        plans = list(bench.variants(n))
        assert len(dict(plans)) == len(plans) == 6 + int(n % 16 != 0)
        assert all(name.startswith("panel-") for name, _ in plans)
    for n in (0, 7, 4097):
        assert not list(bench.variants(n))


@pytest.mark.parametrize("name,source", list(bench.variants(133)), ids=lambda x: x[:23])
def test_panel_outputs(tmp_path, name, source):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("GCC needed for panel tests")
    target = tmp_path / "plan.so"
    subprocess.run(
        [gcc, "-O3", "-march=native", "-shared", "-fPIC", "-x", "c", "-", "-o", target],
        input=source,
        text=True,
        check=True,
    )
    run = ctypes.CDLL(str(target)).run
    run.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 5
    run.restype = None
    rng = np.random.default_rng(28)
    buffers = np.full((5, 133 * 133 + 2), -21.0)
    a, u, b, v, y = [row[1:-1].reshape(133, 133) for row in buffers]
    v.fill(np.nan)
    y.fill(np.nan)
    for _ in range(2):
        inputs = rng.standard_normal((3, 133, 133))
        a[:], u[:], b[:] = inputs
        run(a, u, b, v, y)
        np.testing.assert_array_equal([a, u, b], inputs)
        np.testing.assert_array_equal(buffers[:, [0, -1]], -21.0)
        expected = u @ b.T
        np.testing.assert_allclose(v, expected, atol=1e-12, rtol=1e-13, err_msg=name)
        np.testing.assert_allclose(
            y, a @ expected, atol=2e-12, rtol=1e-13, err_msg=name
        )
