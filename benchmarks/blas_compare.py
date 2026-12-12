"""Resident square FP64 A @ U @ B.T, fixed-size schedules vs two DGEMMs.

Use one CPU core, one BLAS thread and fresh processes for tuning and holdout.
Run from this directory with the two development source trees on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import random
import re
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
P, CInt, D = ct.c_void_p, ct.c_int, ct.c_double
ORDER = "AUBVY"


def library(folder, name, source, gpu=False):
    path = Path(folder) / (name + ".so")
    flags = []
    if gpu:
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        flags = [
            "-DUSE_GPU",
            f"-I{cuda}/include",
            f"-L{cuda}/lib64",
            "-lcudart",
            "-lcublas",
            "-lOpenCL",
        ]
    compiler = "gcc" if source.suffix == ".c" else "g++"
    subprocess.run(
        [
            compiler,
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            str(source),
            "-o",
            str(path),
            *flags,
        ],
        check=True,
    )
    return ct.CDLL(str(path))


def fixture(n, seed):
    rng = np.random.default_rng(seed)
    data = {k: rng.standard_normal((n, n)) for k in ORDER}
    a, u, b = (data[k].astype(np.longdouble) for k in "AUB")
    ref = (a @ (u @ b.T)).astype(np.float64)
    return data, ref


def checked_error(y, ref):
    if not np.isfinite(y).all():
        raise ValueError("non-finite output")
    err = float(np.max(np.abs(y - ref)) / max(np.max(np.abs(ref)), 1e-300))
    if err > 1e-12:
        raise ValueError(f"FP64 error {err} above tolerance")
    return err


def loopty_c(schedule, n):
    from loopty.executor import emit_code

    code = emit_code(schedule)
    signature = re.search(r"void dense\(([^)]+)\)", code)
    args = [arg.strip().split()[-1] for arg in signature.group(1).split(",")]
    if args not in (list("mnABUYV"), list("mnABUY")):
        raise ValueError(f"unexpected generated arguments {args}")
    # Let GCC propagate the known benchmark shape into the unchanged loop nest.
    body = code.replace("void dense(", "static inline void dense(")
    call = ",".join(str(n) if v in ("m", "n") else v for v in args)
    return (
        body
        + f"""
void run(const double *A,const double *U,const double *B,double *V,double *Y) {{
  dense({call});
}}
"""
    )


def cpu_candidates(n, folder, lib, data, args):
    import blas_cpu_loopty as plans
    import blas_micro

    lib.cpu.restype = D
    lib.cpu.argtypes = [P, P, CInt, CInt, CInt, *([P] * 5)]
    ptr = [data[k].ctypes.data for k in ORDER]

    def bind(run=None, gemm=None, left=0):
        def call(count, check):
            elapsed = lib.cpu(run, gemm, left, n, count, *ptr)
            return elapsed, elapsed

        return call

    for label, soname in (("openblas", "libopenblas.so.0"), ("mkl", "libmkl_rt.so.2")):
        if label not in args.blas:
            continue
        blas = ct.CDLL(soname)
        if label == "openblas":
            blas.openblas_get_config.restype = ct.c_char_p
            version = blas.openblas_get_config().decode()
            threads = blas.openblas_get_num_threads()
            if "USE64BITINT" in version:
                raise ValueError("LP64 OpenBLAS required")
        else:
            buf = ct.create_string_buffer(256)
            blas.MKL_Get_Version_String(buf, 256)
            version = buf.value.decode().strip()
            threads = blas.MKL_Get_Max_Threads()
        if threads != 1:
            raise ValueError(
                "set OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=1"
            )
        for left in (0, 1):
            yield (
                label + ("-left" if left else "-right"),
                bind(gemm=blas.cblas_dgemm, left=left),
                dict(version=version, threads=threads),
            )

    def compile_one(name, src):
        path = Path(folder) / (name + ".c")
        path.write_text(src)
        return bind(run=library(folder, f"{name}_{n}", path).run)

    for name, schedule in plans.schedules(n):
        t = time.perf_counter()
        evidence = plans.check(schedule)
        fn = compile_one(name, loopty_c(schedule, n))
        yield name, fn, dict(evidence=evidence, build_check_s=time.perf_counter() - t)
    if not args.no_manual:
        for name, src in blas_micro.variants(n):
            t = time.perf_counter()
            fn = compile_one(name, src)
            yield name, fn, dict(build_s=time.perf_counter() - t)


def gpu_candidates(n, stack, lib, data, args):
    import blas_gpu_loopty as plans
    import pyopencl as cl
    import pyopencl.array as cla

    if os.getenv("CUDA_VISIBLE_DEVICES") != "0" or os.getenv("PYOPENCL_CTX") != "0:0":
        raise ValueError("isolate a single NVIDIA GPU at CUDA 0 and OpenCL 0:0")
    context = cl.create_some_context(interactive=False)
    (device,) = context.devices
    if "NVIDIA" not in device.vendor or "cl_khr_fp64" not in device.extensions:
        raise ValueError("need an NVIDIA FP64 GPU")
    queue = cl.CommandQueue(
        context, properties=cl.command_queue_properties.PROFILING_ENABLE
    )
    arrays = {k: cla.to_device(queue, value) for k, value in data.items()}
    queue.finish()
    host = (P * 5)(*(data[k].ctypes.data for k in ORDER))
    lib.create.restype = P
    lib.create.argtypes = [CInt, CInt, P]
    lib.destroy.argtypes = [P]
    lib.destroy.restype = None
    version = CInt()
    ctx = lib.create(0, n, ct.byref(version))
    if not ctx:
        raise RuntimeError("cuBLAS unavailable")
    stack.callback(lib.destroy, ctx)
    lib.gpu.restype = D
    lib.gpu.argtypes = [P, CInt, CInt, CInt, P, P]
    lib.opencl.restype = D
    lib.opencl.argtypes = [P, CInt, CInt, P, P, P, P]

    def cublas(count, check, *, left):
        wall = D()
        elapsed = lib.gpu(ctx, left, n, count, host if check else None, ct.byref(wall))
        return elapsed, wall.value

    for left in range(4):
        yield (
            ("cublas-graph-" if left >= 2 else "cublas-")
            + ("left" if left % 2 else "right"),
            lambda r, c, left=left: cublas(r, c, left=left),
            dict(version=version.value, driver=device.driver_version),
        )

    def bind(specs):
        kernels = (P * len(specs))(*(k.int_ptr for k, _, _ in specs))

        def sizes(index):
            return (ct.c_size_t * (2 * len(specs)))(
                *(v for spec in specs for v in spec[index])
            )

        grid, local = sizes(1), sizes(2)

        def call(count, check):
            if check:
                for k in ORDER:
                    arrays[k].set(data[k])
            wall = D()
            elapsed = lib.opencl(
                queue.int_ptr, count, len(specs), kernels, grid, local, ct.byref(wall)
            )
            if check:
                arrays["Y"].get(ary=data["Y"])
            return elapsed, wall.value

        return call

    evidence = plans.evidence()
    for name in plans.eligible(n):
        t = time.perf_counter()
        launch = plans.build(queue, arrays, name)
        yield (
            name,
            bind(launch.enqueue_specs),
            dict(evidence=evidence, build_s=time.perf_counter() - t),
        )
    if not args.no_manual:
        import blas_gpu_fused as fused

        for name in fused.variants(n):
            t = time.perf_counter()
            yield (
                name,
                bind((fused.build(queue, arrays, name),)),
                dict(build_s=time.perf_counter() - t),
            )


def run(n, args, folder, lib):
    calls, results = {}, {}
    data, ref = fixture(n, args.seed)
    second, other = fixture(n, args.seed + 1)
    with ExitStack() as stack:
        options = (
            cpu_candidates(n, folder, lib, data, args)
            if args.device == "cpu"
            else gpu_candidates(n, stack, lib, data, args)
        )
        for name, fn, info in options:
            if name in calls:
                raise ValueError(name)
            for k in "VY":
                data[k].fill(np.nan)
            t = time.perf_counter()
            first, _ = fn(1, True)
            setup = time.perf_counter() - t
            if first <= 0:
                raise RuntimeError(name)
            err = checked_error(data["Y"], ref)
            calls[name] = fn
            results[name] = dict(
                **info,
                error=err,
                first_ns=first,
                first_host_s=setup,
                samples=[],
                wall=[],
            )
        # Change every input and poison both outputs before the validation run.
        for k in "AUB":
            np.copyto(data[k], second[k])

        # A long compile can let the GPU clock down. Warm the device before
        # sizing batches and again after validation of every candidate.
        def warm():
            if args.device == "gpu":
                deadline = time.perf_counter() + 0.3
                while time.perf_counter() < deadline:
                    if calls["cublas-right"](512, False)[0] <= 0:
                        raise RuntimeError("GPU warmup failed")

        warm()
        counts = {}
        for name, fn in calls.items():
            for k in "VY":
                data[k].fill(np.nan)
            if fn(1, True)[0] <= 0:
                raise RuntimeError(name)
            results[name]["error"] = max(
                results[name]["error"], checked_error(data["Y"], other)
            )
            for k in "AUB":
                np.testing.assert_array_equal(data[k], second[k])
            ns, _ = fn(5, False)
            if ns <= 0:
                raise RuntimeError(name)
            counts[name] = min(100000, max(2, int(args.batch_ms * 1e6 / ns)))
        warm()
        rng = random.Random(args.seed)
        names = list(calls)
        for _ in range(args.rounds):
            rng.shuffle(names)
            for name in names:
                ns, wall = calls[name](counts[name], False)
                if ns <= 0 or wall <= 0:
                    raise RuntimeError(name)
                results[name]["samples"].append(ns)
                results[name]["wall"].append(wall)
        for name, record in results.items():
            record["batch"] = counts[name]
            record["median_ns"] = median(record["samples"])
            record["wall_ns"] = median(record["wall"])
        print(
            json.dumps(
                dict(n=n, device=args.device, seed=args.seed, results=results),
                allow_nan=False,
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "gpu"])
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256]
    )
    parser.add_argument(
        "--blas", nargs="+", choices=["mkl", "openblas"], default=["openblas", "mkl"]
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--batch-ms", type=float, default=5)
    parser.add_argument("--no-manual", action="store_true")
    args = parser.parse_args()
    if (
        args.rounds < 1
        or args.batch_ms <= 0
        or not set(args.sizes) <= {8, 16, 32, 64, 128, 256}
    ):
        parser.error("use positive timings and powers of two between 8 and 256")
    with tempfile.TemporaryDirectory() as folder:
        lib = library(folder, "native", ROOT / "blas_native.cpp", args.device == "gpu")
        for n in args.sizes:
            run(n, args, folder, lib)


if __name__ == "__main__":
    main()
