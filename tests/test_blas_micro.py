"""Check the standalone schedules on fresh, unaligned, guarded matrices."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path

micro = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/blas_micro.py")
)


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128, 256])
def test_all_tile_partitions(n):
    plans = list(micro.variants(n))
    assert 1 <= len(plans) <= 6
    assert len(dict(plans)) == len(plans)
    assert all("void run(" in source for _, source in plans)


def test_reject_bad_partitions():
    with pytest.raises(ValueError):
        list(micro.variants(12))
    with pytest.raises(ValueError):
        micro._check(32, 4, 12, 4)
    with pytest.raises(ValueError):
        micro._check(32, 8, 4, 8)


@pytest.mark.parametrize("n", [8, 32])
def test_manual_schedules(tmp_path, n):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("GCC needed for the standalone C benchmark")
    plans = list(micro.variants(n))
    source = tmp_path / "variants.c"
    source.write_text(
        "\n".join(
            f"#define run run_{i}\n{code}\n#undef run"
            for i, (_, code) in enumerate(plans)
        )
    )
    lib = tmp_path / "variants.so"
    subprocess.run(
        [gcc, "-O3", "-march=native", "-shared", "-fPIC", source, "-o", lib],
        check=True,
    )
    library = ctypes.CDLL(str(lib))
    rng = np.random.default_rng(232)
    buffers = np.full((5, n * n + 2), -71.0)
    matrices = [row[1:-1].reshape(n, n) for row in buffers]
    a, u, b, v, y = matrices
    for i, (name, _) in enumerate(plans):
        run = getattr(library, f"run_{i}")
        run.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 5
        run.restype = None
        v.fill(np.nan)
        y.fill(np.nan)
        for _ in range(2):
            inputs = rng.normal(size=(3, n, n))
            a[:], u[:], b[:] = inputs
            expected_v = u @ b.T
            expected_y = a @ expected_v
            run(*matrices)
            np.testing.assert_array_equal(matrices[:3], inputs, err_msg=name)
            np.testing.assert_array_equal(buffers[:, [0, -1]], -71.0, err_msg=name)
            for actual, expected in ((v, expected_v), (y, expected_y)):
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-13, atol=1e-12, err_msg=name
                )
