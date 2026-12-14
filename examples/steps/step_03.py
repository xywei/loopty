"""Step 03 · Give one row of B to several rows of A.

Requirements: a Loopty checkout or installation with Lanky, NumPy and GCC.
Run "python step_03.py" first. It checks the transformation on a tiny case,
including partial tiles. Print the generated loops with --source.

For a warm single-core comparison set OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1
and OMP_NUM_THREADS=1 BEFORE starting Python. Pick a free core with taskset.

    taskset -c 0 python step_03.py --bench 128 512 1024 --lanes 8
    taskset -c 0 python step_03.py --bench 513x769x257 --lanes 4 --rows 6 --vectors 2

Use eight doubles per vector on AVX-512 or four on AVX2. The compiler targets
the machine that runs this script. The --bench sizes are MxNxK or one side.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum


# 1. The mathematics. Fin[m] means the integers 0 through m-1. Reading
# A.dom[i] visits the k entries of row i. The sum consumes that coordinate.
@kernel
def matmul(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


def tile(rows, lanes, vectors):
    # 2. A tile is the rectangle of C we keep live at once. Four rows and
    # four vectors of eight doubles give 4 x 32 outputs in 16 registers.
    # The schedule splits i and j into (tile number, position inside it).
    # For example j=35 becomes tile 1, position 3 in a 32-column tile.
    # Since divmod is unique, every output still has exactly one owner.
    return Schedule(matmul).tile(matmul.i, matmul.j, rows, lanes * vectors)


def source(m, n, k, rows, lanes, vectors, depth):
    """A local C implementation of this schedule for fixed positive sizes."""
    if min(m, n, k, depth) <= 0 or max(m * n, m * k, n * k) >= 2**30:
        raise ValueError("use positive dimensions with fewer than 2**30 elements")
    cols = lanes * vectors
    depth = min(depth, k)
    if not (lanes in (2, 4, 8) and 1 <= rows <= 16 and 1 <= vectors <= 4):
        raise ValueError("unsupported register tile")
    if depth * cols * 8 > 512 * 1024:
        raise ValueError("panel exceeds 512 KiB, lower --depth")

    # 3. Traverse columns first. Copy a strip of B once, before visiting any
    # row tiles. A strip of 32 doubles per row is now one contiguous panel.
    # Adjacent loads are dense even when the full matrix is thousands wide.
    # The last strip is zero padded. The copy is included in every timing.
    #
    # 4. At each reduction step load a vector of B and broadcast ONE scalar
    # from each row of A. Unroll the short loops over rows and vectors so
    # the compiler can keep independent partial sums in vector registers.
    # memcpy is an unaligned load/store and never reads beyond an edge.
    #
    # Proof by induction: before step t the accumulator holds the sum for
    # 0 <= u < t. Each update adds exactly A[i,t]*B[t,j]. After the final
    # step this is C[i,j]. Across depth blocks the stored partial sum is
    # reloaded. Padding never contributes to a visible answer. This argument
    # is over reals. Fusing a multiply with an add may change FP64 rounding.
    return f"""
#include <string.h>
typedef double Vec __attribute__((vector_size({8 * lanes})));
enum {{ M={m}, N={n}, K={k}, R={rows}, L={lanes}, V={vectors}, D={depth}, W=L*V }};
static inline __attribute__((always_inline)) void update(
    const double *restrict a, double *restrict c, const double panel[D][W],
    int i, int j, int base, int length, int width, int height) {{
        Vec acc[R][V] = {{0}};
        if (base)
          for (int r=0; r<height; ++r)
            memcpy(acc[r], c+(i+r)*N+j, width*sizeof(double));
        #pragma GCC unroll 4
        for (int t=0; t<length; ++t) {{
          Vec bv[V];
          memcpy(bv, panel[t], sizeof bv);
          #pragma GCC unroll 16
          for (int r=0; r<height; ++r) {{
            double av = a[(i+r)*K+base+t];
            #pragma GCC unroll 4
            for (int v=0; v<V; ++v) acc[r][v] += av * bv[v];
          }}
        }}
        for (int r=0; r<height; ++r)
          memcpy(c+(i+r)*N+j, acc[r], width*sizeof(double));
}}
void product(const double *restrict a, const double *restrict b, double *restrict c) {{
  double panel[D][W] __attribute__((aligned(64)));
  for (int j=0; j<N; j+=W) {{
    int width = N-j < W ? N-j : W;
    for (int base=0; base<K; base+=D) {{
      int length = K-base < D ? K-base : D;
      for (int t=0; t<length; ++t) {{
        if (width<W) memset(panel[t], 0, sizeof panel[t]);
        memcpy(panel[t], b+(base+t)*N+j, width*sizeof(double));
      }}
      // Handle the last few rows separately. With a constant height
      // the inner loop has no boundary tests or out-of-range loads.
      int i=0;
      for (; i+R<=M; i+=R) update(a,c,panel,i,j,base,length,width,R);
      if (i<M) update(a,c,panel,i,j,base,length,width,M%R);
    }}
  }}
}}
"""


def bind(code, a, b, c):
    # All arrays are created below, contiguous, FP64 and disjoint.
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "step.so"
        subprocess.run(
            [
                "gcc",
                "-x",
                "c",
                "-",
                "-std=c11",
                "-O3",
                "-fPIC",
                "-shared",
                "-march=native",
                "-fno-fast-math",
                "-ffp-contract=fast",
                "-o",
                str(library),
            ],
            input=code,
            text=True,
            check=True,
        )
        fn = ct.CDLL(str(library)).product
    fn.argtypes = [ct.POINTER(ct.c_double)] * 3
    fn.restype = None
    args = [
        x.ctypes.data_as(kind) for x, kind in zip((a, b, c), fn.argtypes, strict=True)
    ]
    return lambda: fn(*args)


def example(shape, options, *, tiny=False):
    m, n, k = shape
    rows, lanes, vectors = options.rows, options.lanes, options.vectors
    code = source(m, n, k, rows, lanes, vectors, 3 if tiny else options.depth)
    if options.source:
        print(code)
    rng = np.random.default_rng(options.seed)
    a = rng.normal(size=(m, k))
    b = rng.normal(size=(k, n))
    c = np.empty((m, n))
    answer = a @ b
    if tiny:
        # 5. Compare the direct Python definition, checked tile schedule,
        # and hand-lowered C independently. The schedule checker covers
        # the tile map. It cannot certify our handwritten C emitter.
        matmul(**{s: Arr.from_numpy(x) for s, x in zip("ABC", (a, b, c), strict=True)})
        np.testing.assert_allclose(c, answer, atol=1e-12)
        c.fill(np.nan)
        plan = tile(rows, lanes, vectors)
        print(plan.history)
        plan.compiled()(A=a, B=b, C=c)
        np.testing.assert_allclose(c, answer, atol=1e-12)
    start = perf_counter()
    product = bind(code, a, b, c)
    product()
    first = perf_counter() - start
    # Independently test the identity C z = A (B z) in extended precision.
    z = rng.normal(size=(n, 2)).astype(np.longdouble)
    np.testing.assert_allclose(c @ z, a @ (b @ z), rtol=1e-10, atol=1e-9)
    calls = [product, lambda: np.matmul(a, b, out=c)]
    for call in calls:
        c.fill(np.nan)
        call()
        np.testing.assert_allclose(c, answer, rtol=1e-12, atol=1e-10)
    if tiny:
        print("Definition, tiled schedule, packed C and projections agree.")
        return

    # 6. Both paths overwrite the same preallocated destination. Reorder
    # the calls each round. Report losses too. Check for a threaded BLAS
    # before interpreting the speedup (see the settings at the top).
    times = [[], []]
    for _ in range(11):
        for index in rng.permutation(2):
            start = perf_counter()
            calls[index]()
            times[index].append((perf_counter() - start) * 1e6)
    packed, blas = map(np.median, times)
    print(
        f"{m}x{n}x{k} build+first={first:.5f}s packed={packed:.3f}us "
        f"numpy={blas:.3f}us speedup={blas / packed:.3f}x"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", nargs="+", default=[])
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--vectors", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--source", action="store_true")
    args = parser.parse_args()
    example((7, 35, 9), args, tiny=True)
    for spec in args.bench:
        dims = tuple(map(int, spec.split("x")))
        example(dims * 3 if len(dims) == 1 else dims, args)
