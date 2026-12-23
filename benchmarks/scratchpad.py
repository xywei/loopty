"""Compare direct, private and OpenCL local reads of the same FP64 input.

In a Loopty checkout:
    python -m benchmarks.scratchpad --emit scratchpad.json

On a GPU host with NumPy and PyOpenCL, copy this script and the trusted JSON:
    python scratchpad.py --run scratchpad.json --platform 0 --device 0

Indices are zero-based in get_platforms() and platform.get_devices() (all
device types). Each work item owns one slot and reuses its value four times.
The scale shapes exercise whole and partial groups of 128. A second
experiment permutes each 4 by 32 tile across lanes with a work-group barrier.
The transpose uses 16 by 16 tiles with 256 work items. Results measure
kernel event time only. Compilation, transfers and validation are excluded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

LANES = 128
N = 2048
T = 16
W = T * T
B = N // T


def emit():
    # The trace resolves annotations in module scope. Only emission needs Loopty.
    global Arr, Fin, Real
    from lanky.prelude import Real

    from loopty import Arr, Fin, Schedule, kernel, program
    from loopty.backends.executor import emit_code

    @kernel
    def scale(
        x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        w: Arr[Fin[k], Real],  # noqa: F821
        y: Arr[Fin[m], Fin[n], Fin[k], Real],  # noqa: F821
    ):
        for i, t, j in y.dom:
            y[i, t, j] = x[i, t] * w[j]

    base = Schedule(scale, target="opencl")
    axes = (scale.i, scale.t)
    sources = {}
    for name in ("direct", "private", "local"):
        schedule = base
        if name != "direct":
            plan = base.storage(base.part(scale.y.read(scale.x), over=axes))
            src = plan.stage(name="input", memory="global")
            plan.stage(
                name="cache",
                memory=name,
                source=src,
                at=axes,
                placement=(lambda i, t: t % LANES) if name == "local" else None,
            )
            schedule = base.materialize(plan)
        mapped = (
            schedule.split(scale.t, LANES).on_items(scale.t.inner).on_groups(scale.i)
        )
        sources[name] = emit_code(mapped)

    @kernel
    def direct(
        x: Arr[Fin[m], Fin[LANES], Real],  # noqa: F821
        y: Arr[Fin[m], Fin[LANES], Real],  # noqa: F821
    ):
        for i, j in y.dom:
            y[i, j] = x[i, (j % 4) * 32 + j // 4] * 2

    @kernel
    def fill(
        x: Arr[Fin[m], Fin[LANES], Real],  # noqa: F821
        buf: Arr[Fin[m], Fin[LANES], Real],  # noqa: F821
    ):
        for i, j in x.dom:
            buf[i, j] = x[i, j] * 2

    @kernel
    def read(
        buf: Arr[Fin[m], Fin[LANES], Real],  # noqa: F821
        y: Arr[Fin[m], Fin[LANES], Real],  # noqa: F821
    ):
        for i, t in y.dom:
            y[i, t] = buf[i, (t % 4) * 32 + t // 4]

    @program
    def permute(x, y):
        buf = Arr.zeros_like(x)
        fill(x, buf)
        read(buf, y)

    plain = Schedule(direct, target="opencl").on_items(direct.j).on_groups(direct.i)
    exchange = {"direct": emit_code(plain)}
    p = permute
    fused = Schedule(p, target="opencl").fuse(p.fill.i, p.read.i)
    for name, placement in (
        ("local", lambda i, j: j),
        ("padded", lambda i, j: j + j // 32),
    ):
        staged = fused.contract(p.buf, placement, memory="local")
        mapped = staged.tag({p.fill.j: "l.0", p.read.t: "l.0"}).on_groups(p.fill.i)
        exchange[name] = emit_code(mapped)
    return {"scale": sources, "permute": exchange, "transpose": _transpose()}


def _transpose():
    from loopty import Schedule, kernel, program
    from loopty.backends.executor import emit_code

    @kernel
    def direct(x: Arr[Fin[N], Fin[N], Real], y: Arr[Fin[N], Fin[N], Real]):
        for i, j in y.dom:
            y[i, j] = x[j, i]

    @kernel
    def fill(x: Arr[Fin[N], Fin[N], Real], buf: Arr[Fin[B], Fin[B], Fin[W], Real]):
        for i, j, t in buf.dom:
            buf[i, j, t] = x[i * T + t // T, j * T + t % T]

    @kernel
    def drain(buf: Arr[Fin[B], Fin[B], Fin[W], Real], y: Arr[Fin[N], Fin[N], Real]):
        for i, j, t in buf.dom:
            y[j * T + t // T, i * T + t % T] = buf[i, j, (t % T) * T + t // T]

    @program
    def transpose(x, y):
        buf = Arr.zeros((B, B, W))
        fill(x, buf)
        drain(buf, y)

    p = transpose
    s = Schedule(p, target="opencl")

    s = s.fuse(p.fill.j, p.drain.j)
    sources = {}
    sources["direct"] = emit_code(
        Schedule(direct, target="opencl")
        .split(direct.j, W)
        .on_items(direct.j.inner)
        .on_groups(direct.j.outer)
        .on_groups(direct.i, axis=1)
    )
    tile = Schedule(direct, target="opencl").tile(direct.i, direct.j, T, T)
    sources["tiled"] = emit_code(
        tile.tag(
            {
                direct.i.outer: "g.1",
                direct.j.outer: "g.0",
                direct.i.inner: "l.1",
                direct.j.inner: "l.0",
            }
        )
    )
    for name, f in [
        ("local", lambda i, j, t: t),
        ("padded", lambda i, j, t: t + t // T),
    ]:
        w = s.contract(p.buf, f, memory="local")
        w = w.tag({p.fill.t: "l.0", p.drain.t: "l.0", p.fill.i: "g.1", p.fill.j: "g.0"})
        sources[name] = emit_code(w)

    return sources


def run(sources, platform, device, repeats):
    import pyopencl as cl

    if (
        set(sources["scale"]) != {"direct", "private", "local"}
        or set(sources["permute"]) != {"direct", "local", "padded"}
        or set(sources["transpose"]) != {"direct", "tiled", "local", "padded"}
    ):
        raise ValueError("expected every variant of each operation")
    gpu = cl.get_platforms()[platform].get_devices()[device]
    if not (gpu.type & cl.device_type.GPU and gpu.double_fp_config):
        raise ValueError("select a GPU with FP64 support")
    ctx = cl.Context([gpu])
    q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    scale = {
        name: cl.Kernel(cl.Program(ctx, src).build(), "scale")
        for name, src in sources["scale"].items()
    }
    permute = {
        name: cl.Kernel(
            cl.Program(ctx, src).build(), "direct" if name == "direct" else "permute"
        )
        for name, src in sources["permute"].items()
    }
    transpose = {
        name: cl.Kernel(
            cl.Program(ctx, src).build(),
            "direct" if name in ("direct", "tiled") else "transpose",
        )
        for name, src in sources["transpose"].items()
    }
    results = []
    flags = cl.mem_flags
    rng = np.random.default_rng(0)
    for op, m, n, k in (
        ("scale", 4096, 128, 4),
        ("scale", 4096, 257, 4),
        ("permute", 32768, LANES, 0),
        ("transpose", N, N, 0),
    ):
        x = rng.uniform(-1, 1, (m, n))
        data = (x,)
        params = (np.int32(m),)
        grids = {}
        if op == "scale":
            kernels = scale
            w = rng.uniform(-1, 1, k)
            data = (x, w)
            params = (np.int32(k), np.int32(m), np.int32(n))
            expected = x[:, :, None] * w
        elif op == "permute":
            kernels = permute
            expected = x.reshape(m, 4, 32).transpose(0, 2, 1).reshape(m, n) * 2
        else:
            kernels = transpose
            expected = x.T
            params = ()
            grids = {
                "direct": ((N, N), (W, 1)),
                "tiled": ((N, N), (T, T)),
                "local": ((B * W, B), (W, 1)),
                "padded": ((B * W, B), (W, 1)),
            }
        actual = np.empty(expected.shape, dtype=x.dtype)
        inputs = [
            cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
            for a in data
        ]
        output = cl.Buffer(ctx, flags.WRITE_ONLY, actual.nbytes)
        args = (*params, *inputs, output)
        times = {name: [] for name in kernels}
        first = {}
        names = list(kernels)
        for i in range(repeats + 1):
            for name in names:
                cl.enqueue_fill_buffer(q, output, np.float64(np.nan), 0, actual.nbytes)
                grid = grids.get(name, ((m * LANES,), (LANES,)))
                event = kernels[name](q, *grid, *args)
                cl.enqueue_copy(q, actual, output).wait()
                if i:  # First pass warms up all kernels.
                    times[name].append((event.profile.end - event.profile.start) / 1000)
                else:
                    first[name] = (event.profile.end - event.profile.start) / 1000
                np.testing.assert_array_equal(actual, expected, err_msg=name)
            names = names[1:] + names[:1]
        results.append(
            dict(
                operation=op,
                lanes=W if op == "transpose" else LANES,
                shape=[m, n, k] if k else [m, n],
                first_us=first,
                median_us={name: median(t) for name, t in times.items()},
            )
        )
    print(json.dumps(dict(repeats=repeats, verified=True, results=results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", type=Path)
    mode.add_argument("--run", type=Path)
    parser.add_argument("--platform", type=int)
    parser.add_argument("--device", type=int)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.emit:
        args.emit.write_text(json.dumps(emit(), indent=2))
    else:
        if (
            any(i is None or i < 0 for i in (args.platform, args.device))
            or args.repeats < 1
        ):
            parser.error(
                "specify --platform and --device indices and a positive repeat count"
            )
        run(json.loads(args.run.read_text()), args.platform, args.device, args.repeats)
