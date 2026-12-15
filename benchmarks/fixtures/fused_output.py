"""fused output. Multiply matrices, add a column bias and clamp negative outputs.

Copy this file anywhere with Loopty and NumPy installed. Run it with Python
to check a tiny example and inspect the schedule. The optional --gpu mode
also needs an SM90 GPU, CuPy, CUDA 13, nvcc, cuBLAS and cuBLASLt.

    python fused_output.py
    python fused_output.py --gpu --sizes 1024 4096 --seed 4041 --sweep
    python fused_output.py --gpu --sizes 1024 4096 --seed 4042 --pick three spare

Read sections 1–3 first. Section 4 gives the exact CUDA implementation.
The remaining sections let you challenge it with optimized library calls.
All timings are for complete, resident operations on finite FP64 inputs.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import subprocess
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.activations import relu
from loopty.stdlib.resources import Amount, Resource, occupancy
from loopty.stdlib.staging import Rotation


# 1. Mathematics. Fin[m] means indices 0 through m-1. An Arr is an array.
# Each output uses one row of A and one column of B. Add the same offset
# b[j] to every row in column j. ReLU(x) = max(0,x). Apply it only once
# after summing all k terms. Clamping partial sums would change the answer.
@kernel
def linear(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    b: Arr[Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        x = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i]) + b[j]
        C[i, j] = relu(x)


def tiny():
    a = np.arange(8.0).reshape(2, 4)
    b = np.arange(12.0).reshape(4, 3)
    bias = np.array([2.0, -80.0, -20.0])
    out = np.empty((2, 3))
    linear(*(Arr.from_numpy(x) for x in (a, b, bias, out)))
    np.testing.assert_array_equal(out, np.maximum(a @ b + bias, 0))
    np.testing.assert_array_equal(out[0], [44, 0, 34])
    return out


# 2. The schedule is a recipe for dividing the work. A block is a team of
# 128 threads. Its four groups of 32 (warps) are arranged as a 2 by 2 grid.
# The block owns rows by cols output cells and takes depth terms of every
# dot product at a time. One such step needs two rectangles of input, called
# panels. Stages counts how many panel pairs may be in flight. Unroll tells
# the compiler how many iterations to lay out in a row to expose independent
# work. Neither parameter changes the number of terms in a dot product.
@dataclass(frozen=True)
class Tile:
    rows: int = 64
    cols: int = 64
    depth: int = 8
    stages: int = 3
    unroll: int = 3
    spare: bool = False
    band: int = 8

    @property
    def slots(self):
        return self.stages + int(self.spare)

    @property
    def rotation(self):
        return Rotation(stages=self.stages, slots=self.slots)

    @property
    def shared_bytes(self):
        # Each panel pair occupies (rows*depth + depth*cols) doubles.
        return 8 * self.slots * self.depth * (self.rows + self.cols)


OPTIONS = {
    "three": Tile(),
    "spare": Tile(spare=True, unroll=4),
    "two": Tile(stages=2, spare=True, unroll=3),
    "deep": Tile(depth=16, stages=2, unroll=2),
    "wide": Tile(rows=128, stages=2, unroll=2),
    "wide_spare": Tile(rows=128, stages=2, spare=True, unroll=3),
    "wide_three": Tile(rows=128),
    "wide_six": Tile(rows=128, unroll=6),
    "wide_four": Tile(rows=128, stages=4, unroll=4),
    "four": Tile(stages=4, unroll=4),
    **{
        f"wide_s{s}u{u}": Tile(rows=128, stages=s, unroll=u)
        for s in (4, 5, 6)
        for u in (3, 5, 6)
    },
    **{f"s{s}u{u}": Tile(stages=s, unroll=u) for s in (4, 5) for u in (3, 5, 6)},
    **{f"band{b}": Tile(band=b) for b in (1, 2, 4, 16)},
    **{f"wide_band{b}": Tile(rows=128, unroll=6, band=b) for b in (1, 2, 4)},
    "small": Tile(cols=32, depth=16, stages=2, unroll=8),
}


def schedule(m, n, k, tile):
    """Specify exact sizes, cut into rectangles, then visit whole rectangles."""
    check_layout(m, n, k, tile)
    plan = Schedule(linear)
    # The launch below makes and checks these assumptions for each shape.
    plan = plan.assume(linear.m == m).assume(linear.n == n).assume(linear.k == k)

    # Split replaces i by i.outer * rows + i.inner. For rows=64, output
    # row 133 lives in block row 2, local row 5. Similarly for j and t.
    plan = plan.split(linear.i, tile.rows)
    plan = plan.split(linear.j, tile.cols)
    plan = plan.split(linear.t, tile.depth)

    # Visit a block row and column, then work inside that rectangle. Each
    # output reads immutable inputs, so different rectangles are independent.
    # The dot product keeps increasing order in t. Loopty checks bijectivity
    # (no omitted or duplicated work) and monotonicity (dependencies respected).
    return plan.interchange(
        linear.i.outer, linear.j.outer, linear.i.inner, linear.j.inner
    )


# 3. Extra obligations for the particular hardware implementation below.
# These finite checks complement the loop proofs. They do not verify the
# CUDA compiler, tensor instruction arithmetic or actual execution timing.
def check_layout(m, n, k, tile):
    h, w, depth = tile.rows, tile.cols, tile.depth
    if (
        tile not in OPTIONS.values()
        or min(m, n, k) <= 0
        or m % (tile.band * h)
        or n % w
        or k % depth
        or max(m * n, m * k, k * n) >= 2**31
    ):
        raise ValueError("need full bands of block rows, full panels and int32 offsets")

    # Number blocks down a band of block rows, then across. Neighbors
    # can reuse the same B data from cache. Division and remainder invert
    # this map. The set check also catches a repeated or missing rectangle.
    band = tile.band
    blocks = (m // h) * (n // w)
    coords = {
        (band * (z // (band * (n // w))) + z % band, (z // band) % (n // w))
        for z in range(blocks)
    }
    assert coords == {(i, j) for i in range(m // h) for j in range(n // w)}

    # A tensor instruction computes 16 rows by 8 columns. A lane is one
    # thread in a warp. Each lane owns four answers. Check ownership on
    # one fragment. Translation by 16 and 8 then tiles each warp exactly.
    assert h % 32 == w % 16 == 0
    cells = {
        (lane // 4 + 8 * (r // 2), 2 * (lane % 4) + r % 2)
        for lane in range(32)
        for r in range(4)
    }
    assert cells == {(i, j) for i in range(16) for j in range(8)}

    # Every thread copies a pair of doubles in each round. An XOR column
    # permutation spreads accesses across memory banks. Applying the same
    # XOR twice restores the original column. The low bit stays unchanged,
    # so aligned pairs stay together. Check every row pattern, repeated by 4.
    for rows, cols in ((h, depth), (depth, w)):
        assert rows * cols % 256 == 0
        for row in range(4):
            mask = (row & 2) << 1 if cols == 8 else (row & 3) << 2
            assert {j ^ mask for j in range(0, cols, 2)} == set(range(0, cols, 2))

    # At iteration q, wait_group(S-1) completes group q-S+1 and all older
    # groups. Each slot's last reader must finish before the next write.
    # With a spare slot there is an intervening block barrier. Otherwise
    # we need a second barrier immediately after reading.
    # The two disjoint rectangles in each copy group travel together.
    # Count their pair as one panel. Check the entire finite sequence,
    # including warmup and drain, against the declared barrier guarantees.
    ring = tile.rotation
    ring.plan(k // depth).check().require()

    # Match the CUDA read address and barrier condition below to this plan.
    assert ring.release_barrier == (tile.slots == tile.stages)
    for p in range(k // depth):
        q = p + ring.wait_depth
        assert (q + 1 + tile.slots - tile.stages) % tile.slots == ring.read_slot(q)


# 4. This is the hand-written lowering of our specific tiled linear kernel.
# The same Tile drives the Loopty schedule, layout checks and CUDA constants.
# This is a separate implementation boundary. Compare every result with NumPy.
def cuda_source(n, k, tile):
    fields = dict(
        N=n,
        K=k,
        H=tile.rows,
        W=tile.cols,
        D=tile.depth,
        S=tile.rotation.stages,
        L=tile.rotation.slots,
        U=tile.unroll,
        BAND=tile.band,
    )
    return (
        "".join(f"constexpr int {key} = {value};\n" for key, value in fields.items())
        + r"""
__device__ __forceinline__ int column(int row, int col, int width) {
    return col ^ (width == 8 ? (row & 2) << 1 : (row & 3) << 2);
}

// Divide the panel into consecutive 16-byte pairs, one per thread per round.
// Global memory holds the original row order. Shared memory uses column().
template<int rows, int cols, int stride>
__device__ __forceinline__ void copy(double *dst, const double *src) {
    #pragma unroll
    for (int r = 0; r < rows * cols / 256; ++r) {
        unsigned pair = 128 * r + threadIdx.x;
        int i = pair / (cols / 2), j = 2 * (pair % (cols / 2));
        unsigned addr = __cvta_generic_to_shared(dst+i*cols+column(i,j,cols));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(src + i*stride + j) : "memory");
    }
}

extern "C" __global__ void __launch_bounds__(128) linear_gpu(
    const double *A, const double *B, const double *bias, double *C) {
    extern __shared__ __align__(16) double pool[];
    auto sa = reinterpret_cast<double (*)[H][D]>(pool);
    auto sb = reinterpret_cast<double (*)[D][W]>(pool + L*H*D);
    // These coordinates are nonnegative. Unsigned division and remainder
    // avoid sign corrections when the divisor is a power of two.
    unsigned z = blockIdx.x, t = threadIdx.x, lane = t % 32;
    int i0 = (BAND * (z / (BAND*(N/W))) + z%BAND) * H;
    int j0 = ((z/BAND) % (N/W)) * W;
    int i = t/64 * (H/2) + lane/4, j = (t/32)%2 * (W/2) + lane/4;
    constexpr int X = H/32, Y = W/16;
    double c[X][Y][4] = {};  // four running sums per lane per fragment

    // Every thread commits, including empty groups while the pipeline drains.
    #pragma unroll U
    for (unsigned q = 0; q < K/D + S - 1; ++q) {
        if (q < K/D) {
            copy<H,D,K>(&sa[q%L][0][0], A + i0*K + q*D);
            copy<D,W,N>(&sb[q%L][0][0], B + q*D*N + j0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (q < S-1) continue;
        asm volatile("cp.async.wait_group %0;" :: "n"(S-1) : "memory");
        __syncthreads();  // now each thread can see every thread's completed copies
        int slot = (q + (1 + L-S)) % L;

        #pragma unroll
        for (int base = 0; base < D; base += 8) {
            // The instruction expects four A values and two B values per lane.
            // The lane number supplies the row of A and the column of B.
            double a[X][4], b[Y][2];
            #pragma unroll
            for (int x = 0; x < X; ++x) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int row = i + 16*x + 8*(r%2);
                    a[x][r] = sa[slot][row][column(row,base+lane%4+4*(r/2),D)];
                }
            }
            #pragma unroll
            for (int y = 0; y < Y; ++y) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int row = base + lane%4 + 4*r;
                    b[y][r] = sb[slot][row][column(row,j+8*y,W)];
                }
            }
            // Cooperatively add eight products into each of 128 outputs.
            #pragma unroll
            for (int x = 0; x < X; ++x) {
                #pragma unroll
                for (int y = 0; y < Y; ++y) {
                    double *d = c[x][y];
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64.rn "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                        : "d"(a[x][0]), "d"(a[x][1]), "d"(a[x][2]), "d"(a[x][3]),
                          "d"(b[y][0]), "d"(b[y][1]));
                }
            }
        }
        if (L == S) __syncthreads();  // protect the slot about to be reused
    }

    // The epilogue uses the final sums in registers. Each output is written
    // once, saving a read and a write of the intermediate product.
    #pragma unroll
    for (int x = 0; x < X; ++x) {
        #pragma unroll
        for (int y = 0; y < Y; ++y) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = i0 + i + 16*x + 8*(r/2);
                int col = j0 + (t/32)%2*(W/2) + 8*y + 2*(lane%4) + r%2;
                double v = __dadd_rn(c[x][y][r], bias[col]);
                C[row*N+col] = v < 0.0 ? 0.0 : v;
            }
        }
    }
}
"""
    )


# 5. Strong controls matter. First try ordinary DGEMM plus a single kernel
# for both remaining operations. Also try cuBLASLt with bias and ReLU
# together and with a separate ReLU. Each mode gets to search algorithms.
# We compile this tiny host adapter once so the CUDA headers supply the ABI.
VENDOR = r"""
// Host-only cuBLASLt binding. Python owns the stream and all device buffers.
#include <cublasLt.h>
#include <cstdint>
#include <memory>
#include <new>

struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t x{}, y{}, c{}, d{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choices[8]{};
    int count = 0;
    const double *a, *b, *input;
    double *out, alpha, beta;
    void *scratch;
    size_t bytes;
    cudaStream_t stream;

    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (d) cublasLtMatrixLayoutDestroy(d);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};

extern "C" void lt_destroy(Plan *p) { delete p; }

extern "C" int lt_run(Plan *p, int index) {
    if (index < 0 || index >= p->count ||
        p->choices[index].state != CUBLAS_STATUS_SUCCESS)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasLtMatmul(p->handle, p->op, &p->alpha, p->b, p->x, p->a, p->y,
                          &p->beta, p->input, p->c ? p->c : p->d, p->out, p->d,
                          &p->choices[index].algo, p->scratch, p->bytes, p->stream);
}

#define CHECK(call) do { auto status = (call); if (status) return status; } while (0)

extern "C" int lt_prepare(Plan **result, int m, int n, int k, const double *a,
                          const double *b, const double *bias, double *out,
                          double scale, bool relu, bool broadcast, void *scratch,
                          size_t bytes, cudaStream_t stream) {
    std::unique_ptr<Plan> p(new (std::nothrow) Plan{});
    if (!p) return CUBLAS_STATUS_ALLOC_FAILED;
    p->a = a;
    p->b = b;
    p->input = broadcast ? bias : out;
    p->out = out;
    p->alpha = scale;
    p->beta = broadcast ? 1.0 : 0.0;
    p->scratch = scratch;
    p->bytes = bytes;
    p->stream = stream;
    CHECK(cublasLtCreate(&p->handle));
    CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_64F, CUDA_R_64F));
    // Interpret row-major D = A B as column-major D^T = B^T A^T. Each
    // column of D^T gets the same length-N vector, including when ldc = 0.
    CHECK(cublasLtMatrixLayoutCreate(&p->x, CUDA_R_64F, n, k, n));
    CHECK(cublasLtMatrixLayoutCreate(&p->y, CUDA_R_64F, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&p->d, CUDA_R_64F, n, m, n));
    if (broadcast) {
        CHECK(cublasLtMatrixLayoutCreate(&p->c, CUDA_R_64F, n, m, 0));
    } else {
        CHECK(cublasLtMatmulDescSetAttribute(
            p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    auto epilogue = broadcast
        ? (relu ? CUBLASLT_EPILOGUE_RELU : CUBLASLT_EPILOGUE_DEFAULT)
        : (relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS);
    CHECK(cublasLtMatmulDescSetAttribute(
        p->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(
        p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
    // CuPy slices can be contiguous without the default 256-byte alignment.
    auto align = [&](cublasLtMatmulPreferenceAttributes_t key, const double *ptr) {
        uint32_t bytes = 256;
        while (reinterpret_cast<uintptr_t>(ptr) % bytes) bytes /= 2;
        return cublasLtMatmulPreferenceSetAttribute(
            p->pref, key, &bytes, sizeof(bytes));
    };
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, b));
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, a));
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, p->input));
    CHECK(align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, out));
    CHECK(cublasLtMatmulAlgoGetHeuristic(
        p->handle, p->op, p->x, p->y, p->c ? p->c : p->d, p->d,
        p->pref, 8, p->choices, &p->count));
    if (!p->count) return CUBLAS_STATUS_NOT_SUPPORTED;
    *result = p.release();
    return CUBLAS_STATUS_SUCCESS;
}
"""


@cache
def vendor_library():
    with tempfile.TemporaryDirectory() as tmp:
        src, so = Path(tmp) / "adapter.cpp", Path(tmp) / "adapter.so"
        src.write_text(VENDOR)
        subprocess.run(
            [
                os.environ.get("NVCC", "nvcc"),
                "-x",
                "c++",
                "-std=c++17",
                "-shared",
                "-O3",
                "-Xcompiler",
                "-fPIC",
                "-cudart=none",
                src,
                "-lcublasLt",
                "-o",
                so,
            ],
            check=True,
        )
        lib = ct.CDLL(str(so))
    p, i, flag = ct.c_void_p, ct.c_int, ct.c_bool
    lib.lt_prepare.argtypes = [
        ct.POINTER(p),
        i,
        i,
        i,
        p,
        p,
        p,
        p,
        ct.c_double,
        flag,
        flag,
        p,
        ct.c_size_t,
        p,
    ]
    lib.lt_run.argtypes = [p, i]
    lib.lt_destroy.argtypes = [p]
    lib.lt_destroy.restype = None
    return lib


def controls(cp, stack, stream, a, b, bias, out, workspace):
    m, k = a.shape
    n = b.shape[1]
    grid = (out.size // 256,)
    # All permitted shapes are full multiples of 256 elements.
    post = cp.RawKernel(
        r"""
        extern "C" __global__ void post(double *out, const double *b, int n) {
            int i = 256*blockIdx.x + threadIdx.x;
            double v = out[i] + b[i%n];
            out[i] = v < 0.0 ? 0.0 : v;
        }""",
        "post",
    )
    activate = cp.RawKernel(
        r"""
        extern "C" __global__ void activate(double *out) {
            int i = 256*blockIdx.x + threadIdx.x;
            double v = out[i];
            out[i] = v < 0.0 ? 0.0 : v;
        }""",
        "activate",
    )
    blas = ct.CDLL("libcublas.so.13")
    ptr = ct.c_void_p
    handle = ptr()
    if blas.cublasCreate_v2(ct.byref(handle)):
        raise RuntimeError("cuBLAS initialization failed")
    stack.callback(blas.cublasDestroy_v2, handle)
    if blas.cublasSetStream_v2(handle, ptr(stream.ptr)):
        raise RuntimeError("cuBLAS stream binding failed")
    one, zero = ct.c_double(1), ct.c_double(0)

    def dgemm():
        # The same bytes represent the transpose in column-major storage.
        # Reverse the order of A,B to obtain (A B)^T = B^T A^T.
        if blas.cublasDgemm_v2(
            handle,
            0,
            0,
            n,
            m,
            k,
            ct.byref(one),
            ptr(b.data.ptr),
            n,
            ptr(a.data.ptr),
            k,
            ct.byref(zero),
            ptr(out.data.ptr),
            n,
        ):
            raise RuntimeError("cuBLAS DGEMM failed")
        post(grid, (256,), (out, bias, np.int32(n)))

    yield "DGEMM+post", dgemm
    lib = vendor_library()

    def run(plan, index, fused):
        status = lib.lt_run(plan, index)
        if status:
            raise RuntimeError(f"cuBLASLt returned {status}")
        if not fused:
            activate(grid, (256,), (out,))

    # Try both supported ways to supply a bias vector. Skip only documented
    # unsupported algorithms and the rejected zero-stride ReLU combination.
    for fused in (False, True):
        count = 0
        for broadcast in (False, True):
            plan = ptr()
            status = lib.lt_prepare(
                ct.byref(plan),
                m,
                n,
                k,
                a.data.ptr,
                b.data.ptr,
                bias.data.ptr,
                out.data.ptr,
                1.0,
                fused,
                broadcast,
                workspace.data.ptr,
                workspace.nbytes,
                stream.ptr,
            )
            if status == 15:
                continue
            if status:
                raise RuntimeError(f"cuBLASLt setup returned {status}")
            stack.callback(lib.lt_destroy, plan)
            for idx in range(8):
                status = lib.lt_run(plan, idx)
                if status == 15 or (status == 7 and broadcast and fused):
                    continue
                if status:
                    raise RuntimeError(f"cuBLASLt warmup returned {status}")
                mode = "fused" if fused else "separate"
                layout = "broadcast" if broadcast else "bias"
                yield f"Lt_{mode}_{layout}_{idx}", partial(run, plan, idx, fused)
                count += 1
        if count == 0:
            raise RuntimeError("missing cuBLASLt baseline, comparison incomplete")


# How many copies of one block can fit on one processing unit (SM)?
# Each block has 128 threads. Each resident block needs its own allocation
# of registers and scratch storage. Divide each budget by that block's
# demand, round down, then take the smallest of those counts. Missing
# limits remain unknown. A real allocator can reserve or round up space.
def residency(
    tile,
    registers,
    *,
    threads_per_unit,
    registers_per_unit,
    shared_per_unit,
    static_bytes=0,
):
    threads = Resource("threads", "threads", "SM")
    regs = Resource("registers", "32-bit registers", "SM")
    shared = Resource("shared memory", "bytes", "SM")
    demands = [
        Amount(threads, 128, "block size"),
        Amount(regs, 128 * registers, "registers per thread × block size"),
        Amount(shared, static_bytes + tile.shared_bytes, "static + rotating slots"),
    ]
    capacities = [
        (threads, threads_per_unit),
        (regs, registers_per_unit),
        (shared, shared_per_unit),
    ]
    limits = [Amount(r, n, "supplied per SM") for r, n in capacities if n is not None]
    return occupancy(demands, limits, active=threads)


def device_resources(cp, raw, tile):
    # Inspect the exact compiled kernel outside the timed region. Keep
    # the driver's residency query separate from the arithmetic ceiling.
    attr = raw.attributes
    device = {k.lower(): v for k, v in cp.cuda.Device().attributes.items()}
    bound = residency(
        tile,
        attr["num_regs"],
        threads_per_unit=device.get("maxthreadspermultiprocessor"),
        registers_per_unit=device.get("maxregisterspermultiprocessor"),
        shared_per_unit=device.get("maxsharedmemorypermultiprocessor"),
        static_bytes=attr["shared_size_bytes"],
    )
    driver = getattr(cp.cuda, "driver", None)
    query = getattr(driver, "occupancyMaxActiveBlocksPerMultiprocessor", None)
    return dict(
        registers=attr["num_regs"],
        local_bytes=attr["local_size_bytes"],
        shared_bytes=tile.shared_bytes,
        static_shared_bytes=attr["shared_size_bytes"],
        ceilings={r.name: n for r, n in bound.ceilings.items()},
        limiting=[r.name for r in bound.limiting],
        unknown=[r.name for r in bound.unknown],
        blocks_per_sm_bound=bound.blocks,
        thread_fraction_bound=bound.fraction,
        driver_blocks_per_sm=(
            query(raw.kernel.ptr, 128, tile.shared_bytes) if query else None
        ),
    )


# 6. Verify first, then measure. Every method writes the same preallocated
# output. A CUDA graph records its entire sequence, including the post kernel
# when present. Replay avoids timing Python dispatch for individual kernels.
def compare(cp, stream, m, n, k, names, seed, rounds):
    for name in names:
        schedule(m, n, k, OPTIONS[name])
    rng = np.random.default_rng(seed)
    x, y, z = rng.normal(size=(m, k)), rng.normal(size=(k, n)), rng.normal(size=n)
    reference = np.maximum(x @ y + z, 0)
    a, b, bias = map(cp.asarray, (x, y, z))
    out = cp.empty((m, n), dtype=cp.float64)
    workspace = cp.empty(32 << 20, dtype=cp.uint8)
    if any(x.data.ptr % 16 for x in (a, b)):
        raise ValueError("pairs of doubles require 16-byte alignment")
    with ExitStack() as stack:
        calls = dict(controls(cp, stack, stream, a, b, bias, out, workspace))
        graphs, errors, first, resources = {}, {}, {}, {}
        for name in names:
            tile = OPTIONS[name]
            gpu = cp.RawKernel(cuda_source(n, k, tile), "linear_gpu")
            # Larger rings need the explicit dynamic shared memory opt-in.
            if tile.shared_bytes > 48 * 1024:
                gpu.max_dynamic_shared_size_bytes = tile.shared_bytes
            grid = (m // tile.rows * (n // tile.cols),)
            calls[name] = partial(
                gpu, grid, (128,), (a, b, bias, out), shared_mem=tile.shared_bytes
            )
        for name, call in calls.items():
            out.fill(cp.nan)
            stream.synchronize()
            start = perf_counter()
            call()
            stream.synchronize()
            first[name] = 1e6 * (perf_counter() - start)
            if name in names:
                resources[name] = device_resources(cp, call.func, OPTIONS[name])
            out.fill(cp.nan)
            stream.begin_capture()
            call()
            graph = graphs[name] = stream.end_capture()
            graph.launch(stream)
            stream.synchronize()
            actual = cp.asnumpy(out)
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-10)
            errors[name] = float(np.max(np.abs(actual - reference)))

        samples = {name: [] for name in calls}
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        batch = 3 if m >= 4096 else 16
        order = list(calls)
        shuffle = Random(seed)
        for _ in range(rounds):
            shuffle.shuffle(order)
            for name in order:
                start.record(stream)
                for _ in range(batch):
                    graphs[name].launch(stream)
                stop.record(stream)
                stop.synchronize()
                us = cp.cuda.get_elapsed_time(start, stop) * 1000 / batch
                samples[name].append(us)
        times = {name: median(row) for name, row in samples.items()}
        best = min(names, key=times.get)
        library = min(calls.keys() - set(names), key=times.get)
        return dict(
            shape=[m, n, k],
            seed=seed,
            batch=batch,
            median_us=times,
            candidate=best,
            library=library,
            speedup=times[library] / times[best],
            max_abs_error=errors,
            samples_us=samples,
            first_bound_us=first,
            resources=resources,
            cupy=cp.__version__,
            cuda=cp.cuda.runtime.runtimeGetVersion(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--depth", type=int, help="override K for thin products")
    parser.add_argument("--seed", type=int, default=4041)
    parser.add_argument("--rounds", type=int, default=13)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sweep", action="store_true", help="time every candidate")
    group.add_argument("--pick", nargs="+", choices=OPTIONS, help="one per size")
    args = parser.parse_args()
    if args.pick and len(args.sizes) != len(args.pick):
        parser.error("provide one choice for each size")
    if args.rounds <= 0:
        parser.error("rounds must be positive")
    answer = tiny()
    for tile in OPTIONS.values():
        check_layout(1024, 1024, 1024, tile)
    if not args.gpu:
        print("First row", answer[0])
        tile = OPTIONS["three"]
        plan = schedule(1024, 1024, 1024, tile)
        print(tile.slots, "slots using", tile.shared_bytes, "shared bytes per block")
        print("Barrier after reading:", tile.rotation.release_barrier)
        print(*plan.history, sep="\n")
        for fact in plan.facts():
            print(fact.kind, fact.status.value)
        return
    import cupy as cp

    if int(cp.cuda.Device().compute_capability) < 90:
        parser.error("this example uses SM90 FP64 matrix instructions")
    with cp.cuda.Stream(non_blocking=True) as stream:
        for idx, size in enumerate(args.sizes):
            k = args.depth if args.depth is not None else size
            default = "small" if k <= 256 else "three"
            pick = args.pick[idx] if args.pick else default
            names = list(OPTIONS) if args.sweep else [pick]
            result = compare(cp, stream, size, size, k, names, args.seed, args.rounds)
            print(json.dumps(result, allow_nan=False), flush=True)


def timelines():
    # Just five panels expose the first slot reuse and the final drain.
    from loopty.stdlib.progress import Protocol

    for name in ("three", "spare"):
        plan = OPTIONS[name].rotation.plan(5)
        copies = tuple(e.name for e in plan.events if e.asynchronous)
        yield f"Five panels · {name}", Protocol(plan, local=copies)


def implementation():
    tile = OPTIONS["three"]
    return {
        "Scratch allocation": f"{tile.shared_bytes} bytes across "
        f"{tile.slots} slots per block.",
        "Copy overlap": f"Start {tile.rotation.wait_depth} more copies "
        "before reading the first panel.",
    }


def walkthrough():
    """Follow individual cells in the online diagram or print each report."""
    plan = schedule(1024, 1024, 1024, OPTIONS["three"])
    for i, j in ((133, 70), (63, 63), (64, 64)):
        yield plan.explain(
            point={"i": i, "j": j}, sizes={"m": 1024, "n": 1024, "k": 1024}
        )


if __name__ == "__main__":
    main()
