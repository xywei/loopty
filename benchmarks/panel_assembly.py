"""Inspect SM90 panels offline or load the same cubins on the active GPU."""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from subprocess import STDOUT, check_output
from tempfile import TemporaryDirectory

from benchmarks.fused_gemm import pipeline_pairs, specialize
from benchmarks.kernels.resources import inspect_launch
from loopty.stdlib.resources import Amount, Resource, compare_resources


def summary(log, sass):
    """Count static sites, irrespective of runtime loop trips or predicates."""
    regs = re.search(r"Used (\d+) registers", log)
    spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if not regs or not spills:
        raise ValueError("unrecognized ptxas register report")
    sites = Counter(
        re.findall(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z0-9]+)", sass, re.M)
    )
    if not sites:
        raise ValueError("no instructions in cuobjdump output")
    return dict(
        registers=int(regs[1]),
        spill_stores=int(spills[1]),
        spill_loads=int(spills[2]),
        instructions=sum(sites.values()),
        opcodes={k: sites[k] for k in ("LDGSTS", "LDGDEPBAR", "DEPBAR", "BAR", "DMMA")},
    )


def _device_report(cp, stage, cubin):
    """Load the named artifact. Query the driver without launching the grid."""
    device = cp.cuda.Device()
    attrs = device.attributes
    module = cp.RawModule(path=str(cubin))
    raw = module.get_function(stage.entrypoint)
    shared_key = "MaxSharedMemoryPerBlock"
    if stage.shared_bytes + raw.shared_size_bytes > attrs[shared_key]:
        shared_key = "MaxSharedMemoryPerBlockOptin"
        if stage.shared_bytes + raw.shared_size_bytes > attrs[shared_key]:
            raise ValueError("panel exceeds device shared memory per block")
        raw.max_dynamic_shared_size_bytes = stage.shared_bytes
    observed = inspect_launch(cp, stage, raw)
    limits = [
        Amount(_THREADS, raw.max_threads_per_block, "RawKernel.max_threads_per_block"),
        Amount(_SHARED, attrs[shared_key], "Device." + shared_key),
    ]
    if "MaxRegistersPerBlock" in attrs:
        limits.append(
            Amount(_REGS, attrs["MaxRegistersPerBlock"], "Device.MaxRegistersPerBlock")
        )
    return dict(
        compute_capability=device.compute_capability,
        driver_version=cp.cuda.runtime.driverGetVersion(),
        cupy_version=cp.__version__,
        source="CuPy loaded cubin and CUDA driver occupancy query",
        **asdict(observed),
    ), limits


_THREADS = Resource("threads", "threads", "block")
_REGS = Resource("registers", "32-bit registers", "block")
_SHARED = Resource("shared memory", "bytes", "block")


def resource_rows(stage, assembly, device=None, limits=()):
    """Report nominal block requirements separately from driver residency."""
    threads = stage.launch[1]
    shared = stage.shared_bytes
    registers = assembly["registers"]
    shared_source = "launch dynamic allocation only"
    reg_source = "ptxas registers/thread × launch threads"
    if device is not None:
        shared += device["static_shared_bytes"]
        shared_source = "RawKernel.shared_size_bytes + launch dynamic allocation"
        registers = device["registers_per_thread"]
        reg_source = "RawKernel.num_regs × launch threads"
    demands = [
        Amount(_THREADS, threads, "launch block size"),
        Amount(_REGS, registers * threads, reg_source),
        Amount(_SHARED, shared, shared_source),
    ]
    rows = []
    for pair in compare_resources(demands, limits):
        limit = pair.limit
        rows.append(
            dict(
                **asdict(pair.demand.resource),
                demand=pair.demand.value,
                source=pair.demand.source,
                limit=limit.value if limit else None,
                limit_source=limit.source if limit else None,
                fits=pair.fits,
            )
        )
    return rows


def inspect_pairs(*, device=False):
    if device:
        import cupy as cp
    compiler = check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1]
    problem = specialize((1024, 1024, 1024), scale=1.0, relu=True)
    with TemporaryDirectory() as directory:
        for name, schedule in pipeline_pairs(problem):
            # A distinct path per module also avoids reusing a cached CuPy module.
            path = Path(directory) / name
            path.mkdir()
            (stage,) = problem.build(schedule).cuda_stages()
            source = stage.source().encode()
            (path / "panel.cu").write_bytes(source)
            log = check_output(
                [
                    "nvcc",
                    "-arch=sm_90",
                    "-cubin",
                    "-Xptxas=-v",
                    "panel.cu",
                    "-o",
                    "panel.cubin",
                ],
                cwd=path,
                text=True,
                stderr=STDOUT,
            )
            sass = check_output(
                ["cuobjdump", "-sass", "panel.cubin"], cwd=path, text=True
            )
            assembly = summary(log, sass)
            cubin = path / "panel.cubin"
            report, limits = _device_report(cp, stage, cubin) if device else (None, ())
            yield dict(
                name=name,
                shared_bytes=stage.shared_bytes,
                **assembly,
                compiler=compiler,
                target="sm_90",
                source_sha256=hashlib.sha256(source).hexdigest(),
                cubin_sha256=hashlib.sha256(cubin.read_bytes()).hexdigest(),
                device=report,
                resources=resource_rows(stage, assembly, report, limits),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", action="store_true", help="load each SM90 cubin via CuPy"
    )
    for row in inspect_pairs(device=parser.parse_args().device):
        print(json.dumps(row))
