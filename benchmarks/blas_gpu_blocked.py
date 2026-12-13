"""Hand-tuned OpenCL controls for V = U @ B.T followed by Y = A @ V.

A workgroup owns one rectangular output block. A lane owns a strided 2D
fragment of it in registers. Both operands are loaded in row-major strips,
including B in the first stage, so adjacent lanes read adjacent doubles.
Local storage for a row reduced over k has one extra column to spread the
banks when lanes read different rows at fixed k. There is no global
transpose. Both stages accumulate in increasing k, using explicit FP64 FMA.

These kernels are manual comparisons outside Loopty's proof checks. The
caller provides disjoint, resident buffers and enqueues both stages in order.
"""

from __future__ import annotations

import numpy as np

# Rows, columns, k depth, lanes in x, lanes in y.
_PLANS = {
    "blocked-32x32-k8": (32, 32, 8, 8, 8),
    "blocked-64x64-k16": (64, 64, 16, 16, 16),
    "blocked-128x64-k16": (128, 64, 16, 16, 16),
    "blocked-128x128-k16": (128, 128, 16, 16, 16),
}


_EXTRA = {
    "blocked-64x32-k8": (64, 32, 8, 8, 16),
    "blocked-32x64-k8": (32, 64, 8, 16, 8),
    "blocked-64x64-k8": (64, 64, 8, 16, 16),
    "blocked-64x64-k32": (64, 64, 32, 16, 16),
}


def extra_variants(n):
    if type(n) is int and 128 <= n <= 4096:
        return tuple(_EXTRA)
    return ()


def variants(n):
    """Use the smallest plan with guards when there are no complete tiles."""
    if type(n) is not int or not 8 <= n <= 4096:
        return ()
    return tuple(
        name
        for name, (rows, cols, depth, _, _) in _PLANS.items()
        if n % rows == n % cols == n % depth == 0
    ) or (next(iter(_PLANS)),)


def _geometry(n, name):
    if name not in variants(n) + extra_variants(n):
        raise ValueError(f"unsupported blocked schedule {name!r} for n={n}")
    rows, cols, _, x, y = (_PLANS | _EXTRA)[name]
    grid = ((n + cols - 1) // cols * x, (n + rows - 1) // rows * y)
    return grid, (x, y)


_KERNEL = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define RM (ROWS / LY)
#define RN (COLS / LX)
#if N % ROWS || N % COLS || N % DEPTH
#define VALID(i,j) ((i) < N && (j) < N)
#else
#define VALID(i,j) 1
#endif
__attribute__((reqd_work_group_size(LX, LY, 1)))
__kernel void product(__global const double * restrict a,
                      __global const double * restrict b,
                      __global double * restrict c)
{
    const int x = get_local_id(0), y = get_local_id(1);
    const int row = get_group_id(1) * ROWS, col = get_group_id(0) * COLS;
    const int lane = y * LX + x;
    __local double lhs[ROWS][DEPTH+1];
#if TRANSPOSE
    __local double rhs[COLS][DEPTH+1];
#else
    __local double rhs[DEPTH][COLS];
#endif
    double acc[RM][RN] = {{0.0}};
    for (int base = 0; base < N; base += DEPTH) {
        #pragma unroll
        for (int p = lane; p < ROWS * DEPTH; p += LX * LY) {
            int i = p / DEPTH, k = p % DEPTH;
            lhs[i][k] = VALID(row+i,base+k) ? a[(row+i)*N + base+k] : 0.0;
        }
        #pragma unroll
        for (int p = lane; p < COLS * DEPTH; p += LX * LY) {
#if TRANSPOSE
            int j = p / DEPTH, k = p % DEPTH;
            rhs[j][k] = VALID(col+j,base+k) ? b[(col+j)*N + base+k] : 0.0;
#else
            int k = p / COLS, j = p % COLS;
            rhs[k][j] = VALID(base+k,col+j) ? b[(base+k)*N + col+j] : 0.0;
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < DEPTH; ++k) {
            double r[RN];
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
#if TRANSPOSE
                r[j] = rhs[x+j*LX][k];
#else
                r[j] = rhs[k][x+j*LX];
#endif
            }
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                double l = lhs[y+i*LY][k];
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = fma(l, r[j], acc[i][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            int m = row + y + i*LY, n = col + x + j*LX;
            if (VALID(m,n)) c[m*N+n] = acc[i][j];
        }
    }
}
"""


def _source(n, name, transpose):
    _geometry(n, name)
    rows, cols, depth, x, y = (_PLANS | _EXTRA)[name]
    return (
        f"#define N {n}\n#define ROWS {rows}\n#define COLS {cols}\n"
        f"#define DEPTH {depth}\n#define LX {x}\n#define LY {y}\n"
        f"#define TRANSPOSE {int(transpose)}\n" + _KERNEL
    )


def build(queue, arrays, name):
    """Return two bound launches with 2D grid and local work-item counts."""
    import pyopencl as cl

    n = int(arrays["Y"].shape[0])
    grid, local = _geometry(n, name)
    if queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
        raise ValueError("blocked contractions need an in-order queue")
    for key in "AUBVY":
        a = arrays[key]
        if (
            a.shape != (n, n)
            or a.dtype != np.float64
            or not a.flags.c_contiguous
            or a.offset
        ):
            raise ValueError("expected C-order square FP64 arrays at offset zero")
    if len({arrays[k].data.int_ptr for k in "AUBVY"}) != 5:
        raise ValueError("expected independent allocations")

    def bind(keys, transpose):
        program = cl.Program(queue.context, _source(n, name, transpose)).build()
        kernel = cl.Kernel(program, "product")
        kernel.set_args(*(arrays[k].data for k in keys))
        return kernel, grid, local

    return bind("UBV", True), bind("AVY", False)
