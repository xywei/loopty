"""warp match. Match recorded signals against a bank of templates.

python warp_match.py                   # check indices and replay on a CPU
python warp_match.py --source 32       # inspect CUDA without a device
python warp_match.py --gpu 32 128 256  # FP64 tensor cores (SM80+), CuPy
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from statistics import median

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.fragments import fragment, split_sum
from loopty.stdlib.progress import Protocol
from loopty.stdlib.warp import WarpSum


# 1. Compare signal i against template j. Matching signs increase the score.
# The samples in each row are contiguous. For this experiment we take n
# signals, n templates and n samples, each with double precision.
@kernel
def score(
    signals: Arr[Fin[n], Fin[n], Real],
    templates: Arr[Fin[n], Fin[n], Real],
    matches: Arr[Fin[n], Fin[n], Real],
):
    for i, j in matches.dom:
        matches[i, j] = reduce_sum(
            signals[i, k] * templates[j, k] for k in signals.dom[i]
        )


def layout(n=16, parts=2):
    # 2. The instruction handles 8 signals by 8 templates by 4 samples.
    # Partition the samples into chunks of four, assigning contiguous
    # runs of chunks to parts. A part maps to one warp (32 threads).
    # split_sum records permission to regroup floating-point terms and
    # checks that every sample belongs to exactly one part.
    if type(n) is not int or not 8 <= n <= 32768 or n % 8:
        raise ValueError("choose a multiple of 8 from 8 to 32768")
    plan = Schedule(score).tile(score.i, score.j, 8, 8)
    division = split_sum(plan, of=score.matches, sizes={"n": n}, parts=parts, chunk=4)
    # 3. Four lanes share each input row. Each contributes one sample
    # and gets two adjacent output columns. For example lane 6 owns
    # sample 2 in row 1 and produces scores (1,4) and (1,5).
    inputs = fragment(
        (8, 4), lanes=32, slots=1, at=lambda lane, slot: (lane // 4, lane % 4)
    )
    output = fragment(
        (8, 8),
        lanes=32,
        slots=2,
        at=lambda lane, slot: (lane // 4, 2 * (lane % 4) + slot),
    )
    # One instruction tile per warp per chunk. Repeating on larger
    # grids would reuse signals across columns and templates across rows.
    grid = (1, 1)
    return (
        WarpSum(division, output.repeat(grid, axes=(0, 1))),
        inputs.repeat(grid, axes=(0, None)),
        inputs.repeat(grid, axes=(None, 0)),
    )


def mma(acc, signal, template):
    # 4. Target-specific part. A lane contributes one value from each
    # row. PTX treats the template rows as columns of the right matrix.
    # +d marks a double register that is both read and updated.
    a, b = acc
    (x,) = signal
    (y,) = template
    return f"""
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                             "{{%0,%1}}, {{%2}}, {{%3}}, {{%0,%1}};"
                             : "+d"({a}), "+d"({b}) : "d"({x}), "d"({y}));
"""


def source(n, parts=2):
    warp, left, right = layout(n, parts)
    # 5. The fragment maps generate the row and sample offsets. The
    # surrounding loop supplies i, j and k, the three tile origins.
    # With several warps, publish partial sums in shared memory and
    # wait at a barrier before reading them in increasing part order.
    body = warp.emit_registers(
        (left, lambda row, t: f"L[(i+{row})*N+k+{t}]"),
        (right, lambda row, t: f"R[(j+{row})*N+k+{t}]"),
        update=mma,
    )
    return f"""#define N {n}
{warp.header()}
extern "C" __global__ void correlate(const double *L, const double *R, double *C) {{
    int i=blockIdx.y*8, j=blockIdx.x*8;
    {body}
}}
"""


def walkthrough():
    warp, _, _ = layout()
    for i, j in ((1, 4), (1, 5), (9, 13)):
        yield warp.split.schedule.explain(
            of=score.matches, point={"i": i, "j": j}, sizes={"n": 16}
        )


def timelines():
    yield "Two partial sums", Protocol(layout()[0].handoff())


def check():
    # 6. Small integer inputs make regrouping exact. Simulate the
    # projected stores and term ownership before compiling for a device.
    n = 16
    rng = np.random.default_rng(121)
    a, b = rng.integers(-3, 4, (2, n, n)).astype(float)
    out = np.empty_like(a)
    score(*map(Arr.from_numpy, (a, b, out)))
    np.testing.assert_array_equal(out, a @ b.T)
    warp, left, right = layout()
    warp.handoff().check().require()
    replay = np.full_like(out, np.nan)
    for lane in range(32):
        assert left.at(lane, 0, 0, 0) == right.at(lane, 0, 0, 0) == divmod(lane, 4)
        for part in range(warp.split.parts):
            for pair in warp.stores(part, lane):
                for row, col in pair:
                    for i in range(row, n, 8):
                        for j in range(col, n, 8):
                            assert np.isnan(replay[i, j])
                            replay[i, j] = warp.split.evaluate(
                                lambda k: a[i, k] * b[j, k]
                            )
    np.testing.assert_array_equal(replay, out)
    print("First scores", out[0, :4])


def benchmark(n, parts):
    import cupy as cp

    if int(cp.cuda.Device().compute_capability) < 80:
        raise ValueError("use a device supporting FP64 m8n8k4 tensor instructions")
    kernel = cp.RawKernel(source(n, parts), "correlate")
    rng = np.random.default_rng(212)
    a, b = rng.uniform(-1, 1, (2, n, n))
    x, templates = cp.asarray(a), cp.asarray(b)
    y = templates.T
    out = cp.full_like(x, cp.nan)
    ref = cp.full_like(x, cp.nan)

    def generated():
        kernel((n // 8, n // 8), (32 * parts,), (x, templates, out))

    def library():
        cp.matmul(x, y, out=ref)

    # Check against an independent host calculation before timing.
    # This absolute tolerance is a test for these bounded inputs.
    expected = a @ b.T
    for run, buffer in ((generated, out), (library, ref)):
        run()
        np.testing.assert_allclose(
            buffer.get(), expected, atol=64 * n * np.finfo(float).eps, rtol=0
        )
    # Resident data. Time batches on the same CUDA stream, alternating
    # order. Compilation, allocation and the host reference are excluded.
    start, end = cp.cuda.Event(), cp.cuda.Event()
    timings = {generated: [], library: []}
    for r in range(31):
        for run in (generated, library) if r % 2 else (library, generated):
            start.record()
            for _ in range(20):
                run()
            end.record()
            end.synchronize()
            timings[run].append(cp.cuda.get_elapsed_time(start, end) * 1000 / 20)
    ours, baseline = median(timings[generated]), median(timings[library])
    print(
        f"{n=} {parts=} Loopty {ours:.3f} µs CuPy {baseline:.3f} µs "
        f"ratio {baseline / ours:.3f}x"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", type=int)
    mode.add_argument("--gpu", type=int, nargs="+")
    parser.add_argument("--parts", type=int, default=2)
    args = parser.parse_args()
    if args.source is not None:
        print(source(args.source, args.parts))
    else:
        check()
        for size in args.gpu or ():
            benchmark(size, args.parts)
