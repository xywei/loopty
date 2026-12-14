"""Inspect the same SM90 schedule pairs as fused_gemm, without a device."""

import json
import re
from collections import Counter
from pathlib import Path
from subprocess import STDOUT, check_output
from tempfile import TemporaryDirectory

from benchmarks.fused_gemm import pipeline_pairs, specialize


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


def inspect_pairs():
    problem = specialize((1024, 1024, 1024), scale=1.0, relu=True)
    with TemporaryDirectory() as directory:
        path = Path(directory)
        for name, schedule in pipeline_pairs(problem):
            kernel = problem.build(schedule)
            (path / "panel.cu").write_text(kernel.source())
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
            yield dict(
                name=name, shared_bytes=kernel.shared_bytes, **summary(log, sass)
            )


if __name__ == "__main__":
    for row in inspect_pairs():
        print(json.dumps(row))
