"""One stock Loopy CUDA kernel for D = A @ B + C with a single FP64 MMA.

Launch mma_tile<<<1, 32>>>(A, B, C, D) with separate contiguous row-major
double matrices of shapes (8,4), (4,8), (8,8), (8,8). Exactly one full
warp must execute the instruction. No tails, strides, batching, mixed
precision, or accumulation over additional tiles are handled here.

The fragment mapping follows NVIDIA PTX ISA §9.7.16.5.2, "Matrix Fragments
for mma.m8n8k4 with .f64 floating point type". Loopy generates the memory
operations and launch bounds. The inline PTX is opaque to Loopy and is
outside Loopty's proof and scheduling machinery.

To generate an executable smoke test for an SM80 device:

    python -m benchmarks.kernels.mma --sm 80 --smoke > check.cu
    nvcc -arch=sm_80 check.cu -o check
    ./check
"""

from __future__ import annotations

import argparse

import loopy as lp
import numpy as np


def tile():
    """Build the fixed one-warp translation unit with stock Loopy."""
    mma = lp.CInstruction(
        (),
        'asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 '
        '{%0,%1}, {%2}, {%3}, {%4,%5};" '
        ': "=d"(d0), "=d"(d1) : "d"(a), "d"(b), "d"(c0), "d"(c1));',
        read_variables=frozenset(("a", "b", "c0", "c1")),
        assignees=("d0", "d1"),
        within_inames=frozenset(("lane",)),
        id="mma",
    )
    insns = [
        "a = A[lane//4, lane%4]",
        "b = B[lane%4, lane//4]",
        "c0 = C[lane//4, 2*(lane%4)]",
        "c1 = C[lane//4, 2*(lane%4)+1]",
        mma,
        "D[lane//4, 2*(lane%4)] = d0",
        "D[lane//4, 2*(lane%4)+1] = d1",
    ]
    args = [
        lp.GlobalArg(name, np.float64, shape=shape, order="C")
        for name, shape in zip("ABCD", [(8, 4), (4, 8), (8, 8), (8, 8)], strict=True)
    ]
    args.extend(
        lp.TemporaryVariable(
            name, np.float64, shape=(), address_space=lp.AddressSpace.PRIVATE
        )
        for name in ("a", "b", "c0", "c1", "d0", "d1")
    )
    unit = lp.make_kernel(
        "{[lane]:0<=lane<32}",
        insns,
        args,
        target=lp.CudaTarget(),
        name="mma_tile",
        lang_version=(2018, 2),
    )
    return lp.tag_inames(unit, {"lane": "l.0"})


def source(sm: int = 80) -> str:
    """Emit CUDA C++ for the tile. The caller sets the compiler target."""
    if type(sm) is not int or sm < 80:
        raise ValueError("FP64 m8n8k4 requires SM 80 or later")
    return (
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800\n"
        '#error "FP64 m8n8k4 requires SM 80 or later"\n'
        "#endif\n" + lp.generate_code_v2(tile()).device_code()
    )


_SMOKE = r"""
#include <cuda_runtime.h>
#include <cstdio>
#define CHECK(expr) do { \
    const auto err = (expr); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

int main() {
    double h[192], *d;
    CHECK(cudaMalloc(&d, sizeof(h)));
    // Four isolated inner products and one dense case. Small integers give
    // exactly representable results regardless of accumulation order.
    for (int test = 0; test < 5; ++test) {
        for (int i = 0; i < 32; ++i) {
            h[i] = (test == 4 || i%4 == test) ? (7*i+3)%23-11 : 0;
            h[32+i] = (test == 4 || i/8 == test) ? (11*i+5)%29-14 : 0;
        }
        for (int i = 0; i < 64; ++i) {
            h[64+i] = i - 17;
            h[128+i] = -9999;
        }
        CHECK(cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice));
        mma_tile<<<1, 32>>>(d, d+32, d+64, d+128);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(h+128, d+128, 64*sizeof(double), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 64; ++i) {
            double expected = h[64+i];
            for (int k = 0; k < 4; ++k)
                expected += h[(i/8)*4+k] * h[32+k*8+i%8];
            if (h[128+i] != expected) {
                fprintf(stderr, "case %d cell %d expected %g got %g\n",
                        test, i, expected, h[128+i]);
                cudaFree(d);
                return 1;
            }
        }
    }
    CHECK(cudaFree(d));
    puts("mma_tile: all 320 FP64 values matched");
    return 0;
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", type=int, default=80)
    parser.add_argument(
        "--smoke", action="store_true", help="append a CUDA test driver"
    )
    args = parser.parse_args()
    print(source(args.sm))
    if args.smoke:
        print(_SMOKE)
