"""Full-tile FP64 GEMM using warp-level MMA on NVIDIA SM80 and later.

Generate a multi-warp smoke test with
`python -m benchmarks.kernels.cuda --smoke > check.cu`, then compile using
`nvcc -arch=sm_80 check.cu -o check` (adjust for the device) and run ./check.
Add ``--stage-a`` when generating the test to stage A in shared memory.
"""

from __future__ import annotations

import argparse

import loopy as lp
import numpy as np


def launch(m: int, n: int, *, warps: int = 1) -> tuple[int, int]:
    """Return (grid_x, block_x) for an exact, one-dimensional CUDA launch."""
    return _launch(m, n, warps, 8, 8)


def _launch(m, n, warps, rows, warp_width):
    if type(warps) is not int or not 1 <= warps <= 32:
        raise ValueError("warps must be an integer in [1, 32]")
    cols = warp_width * warps
    for name, size, divisor in (("m", m, rows), ("n", n, cols)):
        if type(size) is not int or size <= 0 or size % divisor:
            raise ValueError(f"{name} must be a positive multiple of {divisor}")
    grid = (m // rows) * (n // cols)
    if grid >= 2**31:
        raise ValueError("grid exceeds the CUDA x dimension limit")
    return grid, 32 * warps


def _arrays(m, n, k, transpose_a, transpose_b, *, step_k=4):
    if type(transpose_a) is not bool or type(transpose_b) is not bool:
        raise ValueError("transpose_a and transpose_b must be boolean")
    if type(k) is not int or k <= 0 or k % step_k:
        raise ValueError(f"k must be a positive multiple of {step_k}")
    if max(m, n) * k * 8 >= 2**64:
        raise ValueError("input exceeds the 64-bit address space")
    return [
        lp.GlobalArg(name, np.float64, shape=shape, order="C")
        for name, shape in zip(
            "ABC",
            [
                (k, m) if transpose_a else (m, k),
                (n, k) if transpose_b else (k, n),
                (m, n),
            ],
            strict=True,
        )
    ]


def _mma(a, b, c, *, name, init, instruction):
    """Bind immutable input vectors and in/out accumulators to PTX slots."""

    def slots(start, count):
        return "{" + ",".join(f"%{i}" for i in range(start, start + count)) + "}"

    accum = slots(0, len(c))
    lhs = slots(len(c), len(a))
    rhs = slots(len(c) + len(a), len(b))
    outputs = ", ".join(f'"+d"({reg})' for reg in c)
    inputs = ", ".join(f'"d"({reg})' for reg in (*a, *b))
    rounding = ".rn" if instruction == "m16n8k8" else ""
    return lp.CInstruction(
        (),
        f'asm volatile("mma.sync.aligned.{instruction}.row.col.'
        f"f64.f64.f64.f64{rounding} "
        f'{accum}, {lhs}, {rhs}, {accum};" : {outputs} : {inputs});',
        read_variables=frozenset((*a, *b, *c)),
        assignees=c,
        within_inames=frozenset(("block", "tid", "step")),
        depends_on=frozenset((*init, *(f"load_{reg}" for reg in (*a, *b)))),
        id=name,
    )


def _unit(grid, threads, steps, insns, args, names, *, stage_a=False):
    args.extend(
        lp.TemporaryVariable(
            name, np.float64, shape=(), address_space=lp.AddressSpace.PRIVATE
        )
        for name in names
    )
    if stage_a:
        args.append(
            lp.TemporaryVariable(
                "panel", np.float64, shape=(32,), address_space=lp.AddressSpace.LOCAL
            )
        )
    unit = lp.make_kernel(
        f"{{[block, tid, step]: 0<=block<{grid} and 0<=tid<{threads} "
        f"and 0<=step<{steps}}}",
        insns,
        args,
        target=lp.CudaTarget(),
        index_dtype=np.int64,
        name="mma_gemm",
        lang_version=(2018, 2),
    )
    return lp.tag_inames(unit, {"tid": "l.0", "block": "g.0"})


def gemm(
    m: int,
    n: int,
    k: int,
    *,
    warps: int = 1,
    stage_a: bool = False,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> lp.TranslationUnit:
    """Compute C[m,n] = A[m,k] @ B[k,n] on three disjoint row-major buffers.

    Launch with exactly the dimensions from launch(m, n, warps=warps).
    Each warp owns an 8 by 8 tile. Its lanes carry two private accumulators
    across the full reduction. The opaque PTX uses MMA rounding semantics.

    With stage_a=True the first warp fills one shared 8 by 4 panel (256 B)
    per reduction step. All warps wait before reading it and wait again
    after MMA so the next step can safely overwrite the same storage.
    """
    grid, threads = launch(m, n, warps=warps)
    if type(stage_a) is not bool:
        raise ValueError("stage_a must be boolean")
    args = _arrays(m, n, k, transpose_a, transpose_b)
    panels = n // (8 * warps)
    row = f"8*(block//{panels}) + (tid%32)//4"
    col = f"8*((block%{panels})*{warps} + tid//32)"
    inner = "4*step + tid%4"
    # PTX m8n8k4.f64 uses four consecutive lanes per output row.
    mma = _mma(
        ("a",),
        ("b",),
        ("c0", "c1"),
        name="mma",
        init=("zero0", "zero1"),
        instruction="m8n8k4",
    )
    ai = f"{inner}, {row}" if transpose_a else f"{row}, {inner}"
    bj = f"{col} + (tid%32)//4"
    bi = f"{bj}, {inner}" if transpose_b else f"{inner}, {bj}"
    if stage_a:
        fetch = [
            f"panel[tid%32] = A[{ai}] {{id=fill_a,if=tid<32}}",
            "... lbarrier {id=ready_a,dep=fill_a,inames=block:tid:step}",
            "a = panel[tid%32] {id=load_a,dep=ready_a,inames=block:tid:step}",
        ]
        release = ["... lbarrier {id=release_a,dep=mma,inames=block:tid:step}"]
    else:
        fetch = [f"a = A[{ai}] {{id=load_a}}"]
        release = []
    insns = [
        "c0 = 0.0 {id=zero0,inames=block:tid}",
        "c1 = 0.0 {id=zero1,inames=block:tid}",
        *fetch,
        f"b = B[{bi}] {{id=load_b}}",
        mma,
        *release,
        f"C[{row}, {col} + 2*(tid%4)] = c0 {{id=store0,dep=mma}}",
        f"C[{row}, {col} + 2*(tid%4)+1] = c1 {{id=store1,dep=mma}}",
    ]
    return _unit(
        grid, threads, k // 4, insns, args, ("a", "b", "c0", "c1"), stage_a=stage_a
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
    double h[M*K+K*N+M*N], *d;
    double *a = h, *b = h+M*K, *c = b+K*N;
    CHECK(cudaMalloc(&d, sizeof(h)));
    for (int p=0; p<M*K; ++p) a[p] = (p*7+11)%53-26;
    for (int p=0; p<K*N; ++p) b[p] = (p*13+3)%59-29;
    for (int p=0; p<M*N; ++p) c[p] = -99999;
    CHECK(cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice));
    mma_gemm<<<GRID, THREADS>>>(d, d+M*K, d+M*K+K*N);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(c, d+M*K+K*N, M*N*sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d));
    for (int i=0; i<M; ++i) {
        for (int j=0; j<N; ++j) {
            double expected = 0;
            for (int p=0; p<K; ++p)
                expected += a[i*K+p] * b[p*N+j];
            if (c[i*N+j] != expected) {
                fprintf(stderr, "(%d,%d) expected %g got %g\n",
                        i, j, expected, c[i*N+j]);
                return 1;
            }
        }
    }
    printf("mma_gemm: all %d FP64 values matched\n", M*N);
    return 0;
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="append a CUDA test driver"
    )
    parser.add_argument("--stage-a", action="store_true", help="share A across warps")
    args = parser.parse_args()
    m, n, k, warps = 16, 32, 12, 2
    grid, threads = launch(m, n, warps=warps)
    unit = gemm(m, n, k, warps=warps, stage_a=args.stage_a)
    print(lp.generate_code_v2(unit).device_code())
    if args.smoke:
        print(f"constexpr int M={m}, N={n}, K={k}, GRID={grid}, THREADS={threads};")
        print(_SMOKE)
