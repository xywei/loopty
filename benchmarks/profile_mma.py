"""Generate or profile a single checked SM90 GEMM with bias and ReLU."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from lanky.check import import_path

from benchmarks.kernels import Mma, specialize
from loopty import Schedule

linear = import_path(
    str(Path(__file__).resolve().parents[1] / "examples/typed_gemm.py")
).linear


def build(shape, rows, tiles, depth, stages, group, swizzle, unroll=1):
    m, n, k = shape
    problem = specialize(Schedule(linear), m=m, n=n, k=k, allow_mma=True)
    tile = Mma(
        sm=90,
        warps=(rows, 4 // rows),
        tiles_m=tiles[0],
        tiles_n=tiles[1],
        instruction="m16n8k8",
    )
    panels = tile.stage("A", "B").copy_async(
        depth=depth,
        padding=tuple(0 if name in swizzle else 4 for name in "AB"),
        swizzle=tuple(swizzle),
    )
    return problem.build(
        panels.pipeline(stages=stages, unroll=unroll).group_blocks(rows=group)
    )


def profile(kernel):
    import cupy as cp

    m, n, k = kernel.problem.shape
    rng = np.random.default_rng(17)
    # Small integral inputs allow exact checking and keep initialization
    # and verification GEMMs out of the profiled CUDA stream.
    x, y, z = (
        rng.integers(-3, 4, size=shape).astype(np.float64)
        for shape in ((m, k), (k, n), n)
    )
    reference = np.maximum(x @ y + z, 0.0)
    a, b, bias = map(cp.asarray, (x, y, z))
    out = cp.empty((m, n), dtype=cp.float64)
    run = kernel.prepare(a, b, bias=bias, out=out)
    for _ in range(2):
        out.fill(cp.nan)
        run()
        np.testing.assert_array_equal(cp.asnumpy(out), reference)
    return dict(
        shape=kernel.problem.shape,
        schedule=asdict(kernel.schedule),
        block_shape=kernel.schedule.block_shape,
        launch=kernel.launch,
        shared_bytes=kernel.shared_bytes,
        checked_launches=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", nargs=3, type=int, metavar="DIM", help="M N K")
    parser.add_argument("--warp-rows", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--tiles", type=int, nargs=2, choices=(2, 4), default=(2, 2))
    parser.add_argument("--depth", type=int, choices=(8, 16), default=16)
    parser.add_argument("--stages", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--unroll", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--group", type=int, default=1)
    parser.add_argument("--swizzle", choices=("none", "A", "B", "AB"), default="A")
    parser.add_argument(
        "--emit", action="store_true", help="write CUDA source to stdout without a GPU"
    )
    args = parser.parse_args()
    candidate = build(
        args.shape,
        args.warp_rows,
        args.tiles,
        args.depth,
        args.stages,
        args.group,
        "" if args.swizzle == "none" else args.swizzle,
        args.unroll,
    )
    print(candidate.source() if args.emit else json.dumps(profile(candidate)))
