"""Asks an OpenCL driver what it has and what it computes, in a process of its own.

A driver can crash or hang, so :mod:`loopty.backends.known_faults` starts this file
as a program. It imports nothing of loopty.

``list`` prints one device in each line. ``run PLATFORM DEVICE JOBS`` builds and runs
each ``[source, flags, count]`` of the JSON ``JOBS`` and prints its numbers in one
line, or ``null`` if it does not build. Its lines begin with ``loopty``, because a
driver can print too.
"""

import json
import os
import sys
import warnings


def devices(cl):
    for at, platform in enumerate(cl.get_platforms()):
        try:
            found = platform.get_devices()
        except cl.Error:
            continue
        for index, device in enumerate(found):
            yield {
                "platform": at,
                "index": index,
                "runtime": platform.name,
                "version": platform.version,
                "name": device.name,
                "driver": device.driver_version,
                "is_cpu": bool(device.type & cl.device_type.CPU),
                "has_doubles": "cl_khr_fp64" in device.extensions,
            }


def numbers(cl, np, context, queue, source, flags, count):
    try:
        program = cl.Program(context, source).build(flags.split())
    except cl.Error:
        return None
    check = cl.Kernel(program, "check")
    mode = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    out = []
    for i in range(count):
        cells = [np.zeros(8), np.zeros(8)]
        buffers = [cl.Buffer(context, mode, hostbuf=c) for c in cells]
        check(queue, (1,), None, np.int32(i), *buffers)
        for cell, buffer in zip(cells, buffers, strict=True):
            cl.enqueue_copy(queue, cell, buffer)
        out.append(int(cells[0].sum() + cells[1].sum()))
    return out


def say(answer):
    print("loopty", json.dumps(answer), flush=True)


def main(words):
    # an answer kept from an older driver says nothing about this one
    os.environ["PYOPENCL_NO_CACHE"] = "1"
    os.environ["POCL_KERNEL_CACHE"] = "0"
    os.environ.pop("PYOPENCL_BUILD_OPTIONS", None)
    warnings.simplefilter("ignore")
    try:
        import numpy as np
        import pyopencl as cl
    except ImportError:
        return
    try:
        if words[0] == "list":
            for device in devices(cl):
                say(device)
            return
        platform, index = int(words[1]), int(words[2])
        device = cl.get_platforms()[platform].get_devices()[index]
        # a driver need not keep a context that only its queue refers to
        context = cl.Context([device])
        queue = cl.CommandQueue(context)
        for job in json.loads(words[3]):
            say(numbers(cl, np, context, queue, *job))
    except cl.Error:
        return


if __name__ == "__main__":
    main(sys.argv[1:])
