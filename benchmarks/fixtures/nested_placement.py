"""Split solar panel output readings between machines and their devices.

python nested_placement.py                      # simulate all leaves with C kernels
python nested_placement.py --opencl             # select an FP64 device via PYOPENCL_CTX
python nested_placement.py --ssh lab --opencl   # lab is a trusted CPU worker (ssh call)
Install Loopty, NumPy, Lanky and a C compiler on each machine.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch


# 1. Convert a reading in watts to the energy delivered in watt-hours
# over one 15-minute interval. Every record is independent, so a local
# index can start at zero even when a worker receives the last few rows.
@kernel
def energy(power: Arr[Fin[n], Real], wh: Arr[Fin[n], Real]):
    for i in power.dom:
        wh[i] = power[i] * 0.25


def plan(device=False):
    # 2. Divide the worker's interval into groups of four. For OpenCL each
    # item computes one record. In C we invite the compiler to vectorize.
    i = energy.i
    parts = Schedule(energy, target="opencl" if device else "c").split(i, 4)
    if device:
        return parts.on_groups(i.outer).on_items(i.inner)
    return parts.simd(i.inner)


def cpu():
    call = plan().compiled()

    def run(x):
        out = np.empty_like(x)
        call(power=x, wh=out)
        return out

    return run


def accelerator():
    import pyopencl as cl
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    call = plan(device=True).compiled(queue)

    def run(x):
        inp = ca.to_device(queue, x)
        out = ca.empty_like(inp)
        call(power=inp, wh=out)
        return out.get()

    return run


def machines():
    return Batch(Group("cluster", ("lab", "desk")), (0, 5, 17))


def devices():
    return Batch(Group("desk", ("cpu", "accelerator")), (0, 3, 12))


def bind(lab, device):
    # 3. The desk receives 12 records. Use the first three on the CPU
    # and the remaining nine on the accelerator. Local cut 3 is global
    # cut 5 + 3 = 8. The whole desk now acts like one worker to its parent.
    desk = devices().bind({"cpu": cpu(), "accelerator": device})
    return machines().bind({"lab": lab, "desk": desk})


def walkthrough():
    for i in (0, 4, 8):
        yield plan(device=True).explain(point={"i": i}, sizes={"n": 9})


def timelines():
    yield "Machines", machines().protocol()
    yield "Inside the desk", devices().protocol()


def check(lab, device):
    execute = bind(lab, device)
    watts = np.arange(17.0) * 20
    result = execute(watts)
    print("Global slices", execute.leaves)
    # The three disjoint intervals concatenate to exactly [0, 17).
    assert list(execute.leaves.values()) == [slice(0, 5), slice(5, 8), slice(8, 17)]
    np.testing.assert_array_equal(result, watts / 4)
    print("Watt-hours", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--ssh")
    cli.add_argument("--opencl", action="store_true")
    args = cli.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(__file__, {"run": cpu()})
    else:
        device = accelerator() if args.opencl else cpu()
        if args.ssh:
            from loopty.stdlib.workers import Worker

            with Worker(__file__, host=args.ssh).connect() as link:
                check(lambda x: link.call("run", x), device)
        else:
            check(cpu(), device)
