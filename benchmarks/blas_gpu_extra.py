"""Barrier-free FP64 OpenCL controls for small, aligned square contractions.

Each lane writes two adjacent columns of two or four rows. In U @ B.T the
two vector elements separately accumulate even and odd reduction indices,
then merge on store. In A @ V each vector accumulates two output columns.
These are manual FMA kernels with different rounding from scalar sums.
"""

import numpy as np

_ROWS = {"blocked-dot16x32": 2, "blocked-dot32x32": 4}


def variants(n):
    """Only full groups and aligned pairs, with at least one group."""
    return tuple(_ROWS) if type(n) is int and 32 <= n <= 1024 and n % 32 == 0 else ()


_CODE = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define WIDTH (N / 2)

__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void right(__global const double2 * restrict u,
                    __global const double2 * restrict b,
                    __global double2 * restrict v)
{
    const int j = get_global_id(0);
    const int row = get_group_id(1)*8*RM + get_local_id(1);
    double2 even_col[RM] = {0}, odd_col[RM] = {0};
    #pragma unroll 4
    for (int k = 0; k < WIDTH; k++) {
        double2 p = b[(2*j)*WIDTH+k];
        double2 q = b[(2*j+1)*WIDTH+k];
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            double2 a = u[(row+8*i)*WIDTH+k];
            even_col[i] = fma(a, p, even_col[i]);
            odd_col[i] = fma(a, q, odd_col[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        v[(row+8*i)*WIDTH+j] = (double2)(even_col[i].x + even_col[i].y,
                                         odd_col[i].x + odd_col[i].y);
}

__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void left(__global const double2 * restrict a,
                   __global const double2 * restrict v,
                   __global double2 * restrict y)
{
    const int j = get_global_id(0);
    const int row = get_group_id(1)*8*RM + get_local_id(1);
    double2 acc[RM] = {0};
    #pragma unroll 4
    for (int k = 0; k < WIDTH; ++k) {
        double2 p = v[(2*k)*WIDTH+j];
        double2 q = v[(2*k+1)*WIDTH+j];
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            double2 r = a[(row+8*i)*WIDTH+k];
            acc[i] = fma(r.yy, q, fma(r.xx, p, acc[i]));
        }
    }
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        y[(row+8*i)*WIDTH+j] = acc[i];
}
"""


def _source(n, name):
    if name not in variants(n):
        raise ValueError(f"unsupported dot-product plan {name!r} for n={n}")
    return f"#define N {n}\n#define RM {_ROWS[name]}\n" + _CODE


def build(queue, arrays, name):
    """Bind the two kernels. The caller keeps the in-order queue and data."""
    import pyopencl as cl

    n = int(arrays["Y"].shape[0])
    source = _source(n, name)
    if queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
        raise ValueError("in-order queue required")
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
    program = cl.Program(queue.context, source).build()
    grid = (n // 2, n // _ROWS[name])

    def bind(stage, names):
        kernel = cl.Kernel(program, stage)
        kernel.set_args(*(arrays[key].data for key in names))
        return kernel, grid, (16, 8)

    return bind("right", "UBV"), bind("left", "AVY")
