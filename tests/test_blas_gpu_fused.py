"""Panel ownership, reduction coverage and optional device correctness."""

from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/blas_gpu_fused.py")
)


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128, 256])
def test_fused_work_item_partition(n):
    names = list(bench.variants(n))
    assert 1 <= len(set(names)) == len(names) <= 8
    for variant in names:
        grid, local = bench._geometry(n, variant)
        assert grid[1] == local[1]
        assert local[0] * local[1] <= 512
        rows = [i for r in range(local[1]) for i in range(r, n, local[1])]
        assert sorted(rows) == list(range(n))
        groups = grid[0] // local[0]
        s = grid[0] // n
        w = local[0] // s
        assert grid[0] == groups * w * s
        assert 8 * n * w * (1 + s) <= 48 * 1024
        assert sorted(lane + q * s for lane in range(s) for q in range(n // s)) == list(
            range(n)
        )
        writers = [
            group * w + x // s
            for group in range(groups)
            for x in range(local[0])
            if x % s == 0
        ]
        assert writers == list(range(n))
        assert "panel[k*W+x]" in bench._source(n, variant)


def test_unsupported():
    assert list(bench.variants(17)) == []
    with pytest.raises(ValueError, match="unsupported"):
        bench._source(128, "fused-w8-s1")


@pytest.mark.parametrize(
    "n,variant",
    [
        (8, "fused-w8-s1"),
        (16, "fused-w2-s4"),
        (128, "fused-w1-s16"),
        (256, "fused-w1-s8"),
    ],
)
def test_fused_on_cpu_opencl(n, variant):
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    try:
        devices = [
            d
            for p in cl.get_platforms()
            for d in p.get_devices()
            if d.type & cl.device_type.CPU and "cl_khr_fp64" in d.extensions
        ]
    except cl.LogicError as exc:
        pytest.skip(f"no OpenCL platform: {exc}")
    if not devices:
        pytest.skip("needs a CPU OpenCL device with FP64")
    queue = cl.CommandQueue(cl.Context([devices[0]]))
    arrays = {k: cla.to_device(queue, np.full((n, n), np.nan)) for k in "AUBVY"}
    spec = bench.build(queue, arrays, variant)
    rng = np.random.default_rng(14)
    for _ in range(2):
        a, u, b = rng.normal(size=(3, n, n))
        for key, value in zip("AUB", (a, u, b), strict=True):
            arrays[key].set(value)
        cl.enqueue_nd_range_kernel(queue, *spec).wait()
        v = u @ b.T
        np.testing.assert_allclose(arrays["V"].get(), v, rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(arrays["Y"].get(), a @ v, rtol=1e-13, atol=1e-12)
    arrays["V"] = arrays["U"]
    with pytest.raises(ValueError, match="independent"):
        bench.build(queue, arrays, variant)


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128, 256])
def test_fused_index_bijections(n):
    """Decide coverage, ownership and scratch isolation for each fixed plan.

    Both passes use the same map. One writer per (i,j) has lane zero.
    Producer and consumer agree on group floor(j/w), independent of row.
    This checks the model of the indexing, not the emitted instructions.
    """
    isl = pytest.importorskip("islpy")
    for name in bench.variants(n):
        (gx, _), (lx, h) = bench._geometry(n, name)
        s = gx // n
        w = lx // s
        workers = (
            f"0 <= g < {gx // lx} and 0 <= x < {w} and 0 <= row < {h}"
            f" and 0 <= t < {n // h} and 0 <= l < {s}"
        )
        terms = isl.Map(
            f"{{ [g,x,row,t,l,q] -> [row + {h}t, {w}g + x, {s}q + l] : "
            f"{workers} and 0 <= q < {n // s} }}"
        )
        assert terms.is_bijective()
        assert terms.range().is_equal(isl.Set(f"{{ [i,j,k] : 0 <= i,j,k < {n} }}"))
        scratch = isl.Map(
            f"{{ [g,x,row,t,l] -> [g, {s * w}row + {s * w * h}t + {s}x + l] : "
            f"{workers} }}"
        )
        assert scratch.is_bijective()
        assert scratch.range().is_equal(
            isl.Set(f"{{ [g,c] : 0 <= g < {gx // lx} and 0 <= c < {n * w * s} }}")
        )
