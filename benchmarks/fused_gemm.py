"""Compare full resident FP64 GEMM + bias workloads, including all output work."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
from lanky.check import import_path

from benchmarks.kernels import Epilogue, Gemm, Mma
from benchmarks.kernels import specialize as specialize_product
from benchmarks.kernels.tuning import warm_samples
from loopty import Schedule


def proposals(problem, *, geometry=False, placements=False, warp_grids=False):
    """Yield named full-tile candidates without compiling or importing CuPy."""
    m, n, k = problem.shape
    shapes = ((4, 4), (4, 2), (2, 4), (2, 2)) if geometry else ((4, 4),)
    grids = ((2, 2), (1, 4), (4, 1)) if warp_grids else ((2, 2),)
    for (tm, tn), grid in product(shapes, grids):
        tile = Mma(
            sm=90, warps=grid, tiles_m=tm, tiles_n=tn, instruction="m16n8k8"
        ).stage("A", "B")
        block_m, block_n = tile.block_shape
        if m % block_m or n % block_n:
            continue
        suffix = "" if (tm, tn) == (4, 4) else f"_tiles{tm}x{tn}"
        if grid != (2, 2):
            suffix += f"_warps{grid[0]}x{grid[1]}"
        for depth, pad, swizzle in ((8, (4, 4), ()), (16, (0, 4), ("A",))):
            if k % depth:
                continue
            copy = tile.copy_async(depth=depth, padding=pad, swizzle=swizzle)
            for g in (1, 4, 8):
                if g > m // block_m:
                    continue
                schedule = copy.group_blocks(rows=g)
                label = f"k{depth}_rows{g}{suffix}"
                if not placements:
                    yield label, schedule
                    continue
                for s in problem.placements(schedule):
                    split = f"_split_before_{s.split_before}" if s.split_before else ""
                    yield label + split, s


def pipeline_pairs(problem):
    """Three fixed controls, each paired with a single unroll change."""
    base = Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=2, instruction="m16n8k8").stage(
        "A", "B"
    )
    for name, tm, tn, depth, pad, swizzle, group, stages, factor in (
        ("small", 2, 2, 16, (0, 4), ("A",), 1, 2, 8),
        ("three", 2, 4, 8, (0, 0), ("A", "B"), 8, 3, 3),
        ("large", 4, 4, 8, (4, 4), (), 8, 2, 2),
    ):
        tile = replace(base, tiles_m=tm, tiles_n=tn)
        h, w = tile.block_shape
        if problem.m % h or problem.n % w or problem.k % depth:
            continue
        copy = tile.copy_async(depth=depth, padding=pad, swizzle=swizzle).group_blocks(
            rows=group
        )
        for u in (1, factor):
            yield f"k_{name}_u{u}", copy.pipeline(stages=stages, unroll=u)


def graph_samples(cp, calls, out, reference, *, rounds, batch, seed):
    """Time complete, validated graph replays in shuffled CUDA event batches."""
    from benchmarks.kernels.graph import _capture_warmed

    stream = cp.cuda.get_current_stream()
    graphs = {}
    for name, call in calls.items():
        graph = _capture_warmed(call, stream, cp.cuda)
        graphs[name] = graph
        out.fill(cp.nan)
        graph.launch(stream)
        stream.synchronize()
        np.testing.assert_allclose(cp.asnumpy(out), reference, rtol=1e-12, atol=1e-10)
    samples = {name: [] for name in graphs}
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    order = list(graphs)
    rng = Random(seed)
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            start.record(stream)
            for _ in range(batch):
                graphs[name].launch(stream)
            stop.record(stream)
            stop.synchronize()
            samples[name].append(cp.cuda.get_elapsed_time(start, stop) * 1e-3 / batch)
    return samples


def compare(shape, *, cuda_graph=False, **options):
    import cupy as cp

    # Vendor handles must be prepared and captured on the same stream.
    if cuda_graph:
        with cp.cuda.Stream(non_blocking=True):
            return _compare(shape, cuda_graph=True, **options)
    return _compare(shape, cuda_graph=False, **options)


def specialize(shape, *, scale, relu):
    if relu and scale == 1.0:
        source = Path(__file__).resolve().parents[1] / "examples/typed_gemm.py"
        m, n, k = shape
        return specialize_product(
            Schedule(import_path(str(source)).linear), m=m, n=n, k=k, allow_mma=True
        )
    return Gemm(
        *shape, allow_mma=True, epilogue=Epilogue(scale=scale, bias=True, relu=relu)
    )


@contextmanager
def _dgemm(cp, a, b, out, post):
    """Bind the handle once before capture. Inputs are dense row-major FP64."""
    import ctypes as ct

    lib = ct.CDLL("libcublas.so.13")
    handle = ct.c_void_p()
    if lib.cublasCreate_v2(ct.byref(handle)):
        raise RuntimeError("cuBLAS handle creation failed")
    try:
        stream = ct.c_void_p(cp.cuda.get_current_stream().ptr)
        if lib.cublasSetStream_v2(handle, stream):
            raise RuntimeError("cuBLAS stream binding failed")
        m, k = a.shape
        n = b.shape[1]
        if max(m, n, k) >= 2**31:
            raise ValueError("DGEMM baseline requires int32 dimensions")
        one, zero = ct.c_double(1), ct.c_double(0)
        # C^T = B^T A^T in column-major notation.
        args = (
            handle,
            0,
            0,
            n,
            m,
            k,
            ct.byref(one),
            ct.c_void_p(b.data.ptr),
            n,
            ct.c_void_p(a.data.ptr),
            k,
            ct.byref(zero),
            ct.c_void_p(out.data.ptr),
            n,
        )

        def run():
            if lib.cublasDgemm_v2(*args):
                raise RuntimeError("cuBLAS DGEMM failed")
            post()
            return out

        yield run
    finally:
        lib.cublasDestroy_v2(handle)


def _compare(
    shape,
    *,
    relu,
    seed,
    scale=1.0,
    rounds=11,
    lt=True,
    geometry=False,
    placements=False,
    warp_grids=False,
    pairs=False,
    dgemm=False,
    cuda_graph,
):
    import cupy as cp

    m, n, k = shape
    op = Epilogue(scale=scale, bias=True, relu=relu)
    problem = specialize(shape, scale=scale, relu=relu)
    if problem.epilogue != op:
        raise ValueError("typed output operations disagree with benchmark reference")
    if pairs and (geometry or placements or warp_grids):
        raise ValueError("pipeline pairs are a standalone schedule set")
    proposals_for_shape = (
        pipeline_pairs(problem)
        if pairs
        else proposals(
            problem, geometry=geometry, placements=placements, warp_grids=warp_grids
        )
    )
    plans = {name: problem.build(s) for name, s in proposals_for_shape}
    if not plans:
        raise ValueError("no complete block tiles and K panels for selected layouts")
    rng = np.random.default_rng(seed)
    x, y, z = rng.normal(size=(m, k)), rng.normal(size=(k, n)), rng.normal(size=n)
    ref = op.apply(np, x @ y, z)
    a, b, bias = map(cp.asarray, (x, y, z))
    out = cp.empty((m, n), dtype=cp.float64)
    sync = cp.cuda.get_current_stream().synchronize
    # A single elementwise kernel reads the completed matmul from the output.
    post = cp.ElementwiseKernel(
        "float64 x, raw float64 bias, int64 n, float64 scale",
        "float64 y",
        "double v = __dadd_rn(__dmul_rn(scale, x), bias[i%n]);"
        + ("y = v < 0.0 ? 0.0 : v;" if relu else "y = v;"),
        "bias_relu" if relu else "bias_only",
    )

    def separate():
        cp.matmul(a, b, out=out)
        post(out, bias, n, op.scale, out)
        return out

    calls = {} if cuda_graph else {"cupy_matmul_plus_one_kernel": separate}
    for name, kernel in plans.items():
        calls[name] = kernel.prepare(a, b, bias=bias, out=out)

    stack = ExitStack()
    vendor = split = None
    reason = None
    if lt:
        from benchmarks.lt_epilogue import LtUnsupported, prepare_lt

        try:
            vendor = prepare_lt(a, b, bias, out, relu=relu, scale=scale)
        except LtUnsupported as exc:
            reason = str(exc)
        else:
            calls["cuBLASLt_" + vendor.mode] = vendor
    try:
        if dgemm:
            baseline = _dgemm(cp, a, b, out, lambda: post(out, bias, n, op.scale, out))
            # Keep the same initial order as the seeded holdout benchmark.
            calls = {"dgemm_plus_post": stack.enter_context(baseline), **calls}
        # A fast bias-only algorithm plus a second launch can beat fused
        # ReLU. Include the extra read, write and dispatch in every sample.
        split_reason = None
        if lt and relu:
            try:
                split = prepare_lt(a, b, bias, out, relu=False, scale=scale)
            except LtUnsupported as exc:
                split_reason = str(exc)
            else:
                activate = cp.RawKernel(
                    r"""extern "C" __global__ void activate(double *p) {
                        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                        double v = p[i];
                        p[i] = v < 0.0 ? 0.0 : v;
                    }""",
                    "activate",
                )
                # Every supported full tile contains a multiple of 256 cells.
                grid, block, args = (m * n // 256,), (256,), (out,)

                def bias_then_relu():
                    split()
                    activate(grid, block, args)
                    return out

                calls["cuBLASLt_" + split.mode + "_then_relu"] = bias_then_relu

        first, errors = {}, {}
        for name, call in calls.items():
            out.fill(cp.nan)
            sync()
            start = perf_counter()
            call()
            sync()
            first[name] = perf_counter() - start
            host = cp.asnumpy(out)
            np.testing.assert_allclose(host, ref, rtol=1e-12, atol=1e-10)
            errors[name] = float(np.max(np.abs(host - ref)))
        if cuda_graph:
            batch = 16 if m * n < 4096 * 4096 else 3
            samples = graph_samples(
                cp, calls, out, ref, rounds=rounds, batch=batch, seed=seed
            )
        else:
            batch = max(1, min(32, 2**30 // (m * n * k)))
            samples = warm_samples(
                calls, sync, rounds=rounds, batch=batch, seed=seed, clock=perf_counter
            )
        return dict(
            shape=shape,
            seed=seed,
            scale=scale,
            relu=relu,
            batch=batch,
            timing="cuda_graph_events" if cuda_graph else "eager_wall",
            lt_requested=lt,
            lt_unavailable=reason,
            lt_candidates=vendor.candidates if vendor else 0,
            lt_algo_index=vendor.algo_index if vendor else None,
            split_unavailable=split_reason,
            split_candidates=split.candidates if split else 0,
            split_algo_index=split.algo_index if split else None,
            first_bound_call_s=first,
            max_abs_errors=errors,
            median_s={k: median(v) for k, v in samples.items()},
            samples_s=samples,
        )
    finally:
        stack.close()
        if vendor is not None:
            vendor.close()
        if split is not None:
            split.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", nargs="+", help="MxNxK")
    parser.add_argument("--relu", action="store_true")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument(
        "--dgemm",
        action="store_true",
        help="add CUDA 13 DGEMM plus a separate output kernel",
    )
    parser.add_argument("--no-lt", action="store_true")
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="try all four supported warp tile shapes",
    )
    parser.add_argument(
        "--placements", action="store_true", help="also time split epilogue placements"
    )
    parser.add_argument(
        "--warp-grids", action="store_true", help="try 1x4, 2x2 and 4x1 warp layouts"
    )
    parser.add_argument(
        "--pipeline-pairs",
        action="store_true",
        help="compare three fixed panels with and without unrolling",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="time captured operations with CUDA events, excluding CuPy matmul",
    )
    args = parser.parse_args()
    if args.pipeline_pairs and (args.warp_grids or args.placements or args.geometry):
        parser.error("--pipeline-pairs selects a standalone schedule set")
    for arg in args.shapes:
        shape = tuple(map(int, arg.split("x")))
        if len(shape) != 3 or min(shape) < 1:
            parser.error("expected positive MxNxK")
        print(
            json.dumps(
                compare(
                    shape,
                    relu=args.relu,
                    seed=args.seed,
                    cuda_graph=args.cuda_graph,
                    pairs=args.pipeline_pairs,
                    dgemm=args.dgemm,
                    scale=args.scale,
                    lt=not args.no_lt,
                    geometry=args.geometry,
                    warp_grids=args.warp_grids,
                    placements=args.placements,
                )
            ),
            flush=True,
        )
