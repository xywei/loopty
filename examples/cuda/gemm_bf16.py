"""A BF16 matrix product on a Hopper GPU: C = A B^T, the tile step by CuTe.

Experimental. This kernel is correct, and it is slow: about a fifth of
cuBLAS's speed on an H200 (21 to 24% at sizes 2048 to 8192, in one
session). Each step of the loop over K loads two tiles into shared memory,
waits for them, multiplies them on the tensor cores and waits again, so the
loads and the multiplications never overlap. Overlapping them (TMA loads and
a pipeline of stages) is the next step; ``docs/cuda.md`` says what is
checked and what is not.

``python examples/cuda/gemm_bf16.py``
    Prints the code loopy writes for the K loop, with the call to CuTe in
    it. Where nvcc, a Hopper GPU (sm_90a), CUTLASS, the ``cuda`` extra and
    CuPy are all present, it also builds the kernel, runs it at 2048 (or the
    size given, ``--size 4096``), checks it against a product on the host
    and times it. ``--json PATH`` writes what it ran and found, the launched
    cubin's SHA-256 among it.

What is worth reading here
--------------------------

*Everything but the tile step is loopy's.* The grid of 128 x 128 tiles of
C, the loop over K in steps of 64, the 16-byte loads of A and B into shared
memory, the zeroing of the accumulator and the stores of the result are
ordinary loopy statements. The tile step is one statement,
``[r]: acc[r] = mma_bf16_64x128([r]: acc[r], [k, m]: sA[k, m], [k, m]:
sB[k, m], tid // 128)``, which loopy writes as one call per thread with the
addresses of the tiles.

*The call has a contract, checked when loopy writes the kernel.* The tiles
must be in shared memory, of shape (8, 128), row-major and 16-byte aligned;
the kernel must be built for sm_90a; and every thread of each warpgroup must
reach the call: a block that is a whole number of warpgroups, the call under
no condition, and the warpgroup passed as ``tid // 128``. Break one and the
kernel is refused with what to change, instead of hanging on the device.

*The barriers are the kernel's.* The fence that makes the threads' stores
visible to the tensor cores and the two block barriers around the call are
written here, and loopy places them. Nothing checks yet that they are
enough: ``loopty.pipeline`` decides the protocol of the pipelined path's
barriers, and this synchronous loop is not one it reads.

*The tolerance is a model of the tensor core.* The tensor core adds the 64
products of each step in blocks of 16; the check allows ``(K / 16) 2^-22``
times ``sum_k |a_ik| |b_jk|`` (``loopty.cuda.accumulation_error_bound``),
and on integer inputs the result must be exact.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import loopy as lp
import numpy as np
from loopy.target.cuda import vec

from loopty.cuda import CudaTarget, mma_bf16_64x128

#: Where register r of thread tid holds its result: CuTe's accumulator layout
#: of the warpgroup MMA (the reference body's, ``loopty.cuda.collectives``).
ROW = ("128*bi + 64*(tid // 128) + (tid % 32) // 4 + 16*((tid % 128) // 32)"
       " + 8*((r // 2) % 2)")
COL = "128*bj + 2*(tid % 4) + r % 2 + 8*(r // 4)"


def gemm_kernel(name: str = "gemm_bf16") -> lp.TranslationUnit:
    """C (FP32, m x n) = A B^T, for A (m x k) and B (n x k) in BF16.

    A and B are read as ``uint4``, eight BF16 values each, so that every load
    is 16 bytes; m and n are multiples of 128 and k of 64. A block of 256
    threads (two warpgroups) computes one 128 x 128 tile of C.
    """
    knl = lp.make_kernel(
        "{ [bi, bj, kt, tid, v, z, r, r2, k1, m1, k2, m2]: "
        "0 <= bi < nbi and 0 <= bj < nbj and 0 <= kt < nkt and 0 <= tid < 256 "
        "and 0 <= v < 4 and 0 <= z < 64 and 0 <= r < 64 and 0 <= r2 < 64 "
        "and 0 <= k1, k2 < 8 and 0 <= m1, m2 < 128 }",
        [
            f"""
            for bi, bj, tid
                for z
                    acc[z] = 0 {{id=zero}}
                end
                for kt
                    for v
                        sA[(tid + 256*v) // 128, (tid + 256*v) % 128] = \
                            A4[128*bi + (tid + 256*v) % 128, \
                               8*kt + (tid + 256*v) // 128] {{id=lda}}
                        sB[(tid + 256*v) // 128, (tid + 256*v) % 128] = \
                            B4[128*bj + (tid + 256*v) % 128, \
                               8*kt + (tid + 256*v) // 128] {{id=ldb}}
                    end
                    ... lbarrier {{id=loaded, dep=fence}}
                    [r2]: acc[r2] = mma_bf16_64x128([r2]: acc[r2], \
                        [k1, m1]: sA[k1, m1], [k2, m2]: sB[k2, m2], tid // 128) \
                        {{id=mma, dep=loaded:zero}}
                    ... lbarrier {{id=used, dep=mma}}
                end
                for r
                    C[{ROW}, {COL}] = acc[r] {{id=store, dep=mma}}
                end
            end
            """,
            # The threads' stores to the tiles, made visible to the tensor
            # cores (the async proxy) before the barrier.
            lp.CInstruction(
                "", "loopty::sm90::fence_shared_to_async();",
                id="fence", depends_on=frozenset({"lda", "ldb"}),
                within_inames=frozenset({"bi", "bj", "tid", "kt"}),
            ),
        ],
        [
            lp.GlobalArg("A4", vec.uint4, shape=("128*nbi", "8*nkt"), order="C"),
            lp.GlobalArg("B4", vec.uint4, shape=("128*nbj", "8*nkt"), order="C"),
            lp.GlobalArg("C", np.float32, shape=("128*nbi", "128*nbj"), order="C"),
            lp.ValueArg("nbi", np.int32),
            lp.ValueArg("nbj", np.int32),
            lp.ValueArg("nkt", np.int32),
            lp.TemporaryVariable("sA", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("sB", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("acc", np.float32, shape=(64,),
                                 address_space=lp.AddressSpace.PRIVATE),
        ],
        target=CudaTarget("sm_90a"),
        name=name,
        lang_version=(2018, 2),
    )
    knl = lp.tag_inames(knl, {"bj": "g.0", "bi": "g.1", "tid": "l.0",
                              "v": "unr", "z": "unr", "r": "unr"})
    return mma_bf16_64x128.register(knl)


def k_loop(t_unit: lp.TranslationUnit) -> str:
    """The K loop of the code loopy writes, as text."""
    code = lp.generate_code_v2(t_unit).device_code()
    start = code.index("for (int kt")
    depth, end = 0, code.index("{", start)
    for end in range(end, len(code)):
        depth += {"{": 1, "}": -1}.get(code[end], 0)
        if depth == 0:
            break
    lines = code[start:end + 1].splitlines()
    indent = min(len(line) - len(line.lstrip()) for line in lines[1:] if line.strip())
    return "\n".join([lines[0], *(line[indent - 2:] for line in lines[1:])])


def _missing() -> list[str]:
    """What this machine lacks for a run on the device, in words."""
    out = []
    if shutil.which("nvcc") is None:
        out.append("nvcc")
    for module, what in (("cuda.core", 'the cuda extra (pip install "loopty[cuda]")'),
                         ("cupy", "CuPy, for the arrays")):
        try:
            __import__(module)
        except ImportError:
            out.append(what)
    if not out:
        from loopty.cuda import cutlass

        try:
            cutlass.find()
        except FileNotFoundError:
            out.append("CUTLASS (python -m loopty.cuda.cutlass)")
    return out


def run(size: int, record: dict) -> int:
    """Build, run, check and time the product at ``size``; 0 where it is right."""
    import cupy
    from cuda.core import Device

    from loopty.cuda import (
        accumulation_error_bound,
        bfloat16_bits,
        bfloat16_values,
        compiled,
    )

    device = Device(0)
    if device.compute_capability != (9, 0):
        print(f"device 0 is compute capability {device.compute_capability}; "
              "this kernel is for sm_90a (Hopper)")
        return 0
    gemm = compiled(gemm_kernel())
    record.update(cubin_sha256=gemm.cubin_sha256, build_key=gemm.build.key,
                  device=device.name, size=size, findings={})
    from loopty.cuda.build import ptxas_findings

    findings = ptxas_findings(gemm.build)
    record["findings"] = {"hgmma": findings.hgmma, "failures": findings.failures(),
                          "registers": list(findings.registers)}
    m = n = k = size
    rng = np.random.default_rng(20261211)
    ok = True
    for inputs in ("integers", "uniform"):
        if inputs == "integers":
            a_host = rng.integers(-2, 3, (m, k)).astype(np.float32)
            b_host = rng.integers(-2, 3, (n, k)).astype(np.float32)
        else:
            a_host = rng.uniform(-1, 1, (m, k)).astype(np.float32)
            b_host = rng.uniform(-1, 1, (n, k)).astype(np.float32)
        a_bits, b_bits = bfloat16_bits(a_host), bfloat16_bits(b_host)
        # (m, k) uint16, which the kernel reads as (m, k / 8) uint4
        a, b = cupy.asarray(a_bits), cupy.asarray(b_bits)
        c = cupy.full((m, n), np.nan, dtype=np.float32)
        gemm(A4=a, B4=b, C=c)
        got = cupy.asnumpy(c).astype(np.float64)
        a64 = bfloat16_values(a_bits).astype(np.float64)
        b64 = bfloat16_values(b_bits).astype(np.float64)
        exact = a64 @ b64.T
        if inputs == "integers":
            wrong = int(np.count_nonzero(got != exact))
            record[inputs] = {"mismatches": wrong}
            print(f"integer inputs at {size}: {wrong} results differ from the "
                  "exact product")
            ok &= wrong == 0
        else:
            bound = accumulation_error_bound(k, np.abs(a64) @ np.abs(b64).T)
            ratio = float(np.max(np.abs(got - exact) / bound))
            record[inputs] = {"max_error_over_bound": ratio}
            print(f"uniform inputs at {size}: largest error is {ratio:.3g} of "
                  "the bound")
            ok &= ratio <= 1.0
    # Twenty calls queued back to back between two events, three times: the
    # mean time a call takes on the device, with the calls' Python overhead
    # hidden behind the kernels where the kernels are the longer.
    start, stop = cupy.cuda.Event(), cupy.cuda.Event()
    for _ in range(3):
        gemm(A4=a, B4=b, C=c)
    rounds = []
    for _ in range(3):
        start.record()
        for _ in range(20):
            gemm(A4=a, B4=b, C=c)
        stop.record()
        stop.synchronize()
        rounds.append(cupy.cuda.get_elapsed_time(start, stop) / 20)
    best = float(min(rounds))
    record["ms_per_call"] = rounds
    print(f"{size}: {best:.3f} ms a call (best of three rounds of 20), "
          f"{2 * m * n * k / best / 1e9:.1f} TFLOP/s")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--json", default=None)
    options = parser.parse_args(argv)
    if options.size % 128:
        parser.error("the size must be a multiple of 128")

    print(k_loop(gemm_kernel()))
    missing = _missing()
    if missing:
        print(f"\nNot run on a device: this machine has no {', '.join(missing)}.")
        return 0
    record: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    status = run(options.size, record)
    record["status"] = status
    if options.json:
        with open(options.json, "w") as out:
            json.dump(record, out, indent=1)
    return status


if __name__ == "__main__":
    sys.exit(main())
