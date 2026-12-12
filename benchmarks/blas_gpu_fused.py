"""Single-launch OpenCL alternatives for the two_passes contraction.

Each group owns all N rows of W consecutive columns. Its local column x
maps to j = group_id(0)*W + x. The group computes V[i,j] = U[i,:]·B[j,:]
for every such i,j, publishes V to the caller and retains the same values in
local memory. A local barrier suffices because Y[i,j] = A[i,:]·V[:,j] only
reads this group's column. No group reads global V. No work-item exits early.

S lanes cooperate on a dot product, partitioning k by its residue modulo S.
Only lane zero writes each output. All barriers are unconditional within a
specialization. For S>1 the panel publication barrier also ensures every
partial sum has been consumed before reusing its storage in the second pass.

These are manually derived kernels outside Loopty's schedule and proof
checks. Distributivity and finite-sum regrouping justify the real arithmetic.
FMA and partial sums can round differently. Check device results separately.
"""

from __future__ import annotations

import numpy as np


def _plans(n):
    if type(n) is not int or n not in (8, 16, 32, 64, 128, 256):
        return {}
    # Columns per group, lanes per dot. Limit a block to 512 work-items.
    shapes = (
        (min(n, 512 // n), 1),
        (4, 1),
        (2, 1),
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 8),
        (2, 4),
    )
    if n >= 128:
        shapes = ((4, 1), (2, 1), (1, 1), (1, 2), (1, 4), (1, 8), (2, 4), (1, 16))
    return {f"fused-w{w}-s{s}": (w, s) for w, s in shapes}


def variants(n):
    """Yield the specializations available at this square size."""
    yield from _plans(n)


def _geometry(n, variant):
    try:
        w, s = _plans(n)[variant]
    except KeyError:
        raise ValueError(f"unsupported fused schedule {variant!r} at n={n}") from None
    if n % w or n % s:
        raise ValueError("incomplete panel or reduction")
    # Strip-mine rows when the logical workgroup exceeds 512 items.
    height = min(n, 512 // (w * s))
    scratch = 8 * n * w * (1 + (s if s > 1 else 0))
    if n % height or scratch > 48 * 1024:
        raise ValueError("incomplete row strip or excessive local memory")
    return (n * s, height), (w * s, height)


_KERNEL = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__attribute__((reqd_work_group_size(W*S, H, 1)))
__kernel void fused(__global const double * restrict A,
                    __global const double * restrict U,
                    __global const double * restrict B,
                    __global double * restrict V,
                    __global double * restrict Y)
{
    const int row = get_local_id(1);
    const int x = get_local_id(0) / S;
    const int lane = get_local_id(0) % S;
    const int j = get_group_id(0) * W + x;
    __local double panel[N*W];
#if S > 1
    __local double partial[N*W*S];
#endif
    #pragma unroll
    for (int i = row; i < N; i += H) {
        const int cell = i*W + x;
        double v = 0;
        #pragma unroll 8
        for (int q = 0; q < N/S; ++q) {
            const int k = lane + q*S;
            v = fma(U[i*N+k], B[j*N+k], v);
        }
#if S > 1
        partial[cell*S+lane] = v;
#else
        panel[cell] = V[i*N+j] = v;
#endif
    }
#if S > 1
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        #pragma unroll
        for (int i = row; i < N; i += H) {
            const int cell = i*W + x;
            double total = partial[cell*S];
            #pragma unroll
            for (int l = 1; l < S; ++l)
                total += partial[cell*S+l];
            panel[cell] = V[i*N+j] = total;
        }
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int i = row; i < N; i += H) {
        const int cell = i*W + x;
        double y = 0;
        #pragma unroll 8
        for (int q = 0; q < N/S; ++q) {
            const int k = lane + q*S;
            y = fma(A[i*N+k], panel[k*W+x], y);
        }
#if S > 1
        partial[cell*S+lane] = y;
#else
        Y[i*N+j] = y;
#endif
    }
#if S > 1
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        #pragma unroll
        for (int i = row; i < N; i += H) {
            const int cell = i*W + x;
            double total = partial[cell*S];
            #pragma unroll
            for (int l = 1; l < S; ++l)
                total += partial[cell*S+l];
            Y[i*N+j] = total;
        }
    }
#endif
}
"""


def _source(n, variant):
    _, (_, height) = _geometry(n, variant)
    w, s = _plans(n)[variant]
    code = _KERNEL.replace("unroll 8", "unroll") if n // s <= 8 else _KERNEL
    return f"#define H {height}\n#define N {n}\n#define W {w}\n#define S {s}\n" + code


def build(queue, data, variant):
    """Bind a single launch. Caller owns disjoint allocations and ordering."""
    import pyopencl as cl

    n = int(data["Y"].shape[0])
    grid, local = _geometry(n, variant)
    buffers = []
    for name in "AUBVY":
        array = data[name]
        if (
            array.shape != (n, n)
            or array.dtype != np.float64
            or not array.flags.c_contiguous
            or array.offset
        ):
            raise ValueError(f"{name} must be C-order square FP64 at offset zero")
        buffers.append(array.data)
    if len({buf.int_ptr for buf in buffers}) != len(buffers):
        raise ValueError("expected independent allocations")
    program = cl.Program(queue.context, _source(n, variant)).build()
    bound = cl.Kernel(program, "fused")
    bound.set_args(*buffers)
    return bound, grid, local
