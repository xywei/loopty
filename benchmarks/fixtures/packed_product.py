"""packed product · Give one row of B to several rows of A.

Requirements: a Loopty checkout or installation with Lanky, NumPy and GCC.
Run "python packed_product.py" first. It checks the transformation on a tiny case,
including partial tiles. Print the generated loops with --source.

For a warm single-core comparison set OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1
and OMP_NUM_THREADS=1 BEFORE starting Python. Pick a free core with taskset.

    taskset -c 0 python packed_product.py --bench 128 512 1024 --lanes 8
    python packed_product.py --bench 513x769x257 --lanes 4 --rows 6 --vectors 2

Use eight doubles per vector on AVX-512 or four on AVX2. The compiler targets
the machine that runs this script. The --bench sizes are MxNxK or one side.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.tiles import register_tile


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


def packed_product(m, n, k, rows, lanes, vectors, depth):
    # 2. Give each axis a concrete size. Loopty will reject mismatched
    # arguments when we prepare the call. Allow the CPU to combine multiply
    # and add into a single rounding. Set contract=False to keep them apart.
    fixed = (
        Schedule(matmul)
        .assume(matmul.m == m)
        .assume(matmul.n == n)
        .assume(matmul.k == k)
        .with_host_isa(contract=True)
    )

    # 3. Keep a small rectangle of C live. Four rows times four vectors
    # of eight doubles each give 4 x 32 outputs in 16 vector accumulators.
    # Divide each index into a tile number and a position inside it. For
    # C[6,34], divmod(6,4) gives (1,2) and divmod(34,32) gives (1,2).
    # Both remainders are unique. Every output has exactly one owner.
    #
    # The tile schedule moves the column tile outside the row tile. Every
    # row can now use the same input strip before advancing to new columns.
    sums = register_tile(
        fixed, matmul.i, matmul.j, rows=rows, lanes=lanes, vectors=vectors
    )

    # 4. Copy a strip of B into contiguous storage. A strip with depth 3
    # and width 32 occupies 3 x 32 x 8 = 768 bytes. Each step loads four
    # vectors from that strip and broadcasts one scalar of A per row.
    # Padding at the right edge is never stored in the visible answer.
    #
    # Proof by induction: before step t the accumulator holds the sum for
    # 0 <= u < t. Each update adds exactly A[i,t]*B[t,j]. Across depth
    # blocks the completed prefix is stored and reloaded from C. The last
    # update therefore gives C[i,j] over the reals. FP64 may round differently.
    return sums.pack(matmul.B, depth=depth)


def example(shape, options, *, tiny=False):
    m, n, k = shape
    rows, lanes, vectors = options.rows, options.lanes, options.vectors
    rng = np.random.default_rng(options.seed)
    a = rng.normal(size=(m, k))
    b = rng.normal(size=(k, n))
    c = np.empty((m, n))
    answer = a @ b
    start = perf_counter()
    packed = packed_product(m, n, k, rows, lanes, vectors, 3 if tiny else options.depth)
    product = packed.compiled().prepare(A=a, B=b, C=c)
    first = perf_counter() - start
    np.testing.assert_allclose(c, answer, rtol=1e-12, atol=1e-10)
    if options.source:
        print(packed.source)
    if tiny:
        # 5. Compare the Python definition, checked scalar tile schedule
        # and vector implementation independently. The checker covers
        # the schedule. The C backend is tested against reference values.
        c.fill(np.nan)
        matmul(**{s: Arr.from_numpy(x) for s, x in zip("ABC", (a, b, c), strict=True)})
        np.testing.assert_allclose(c, answer, atol=1e-12)
        c.fill(np.nan)
        # Follow one output through every schedule edit. The last two
        # coordinates are the position of C[6,34] inside its tile.
        print(
            packed.schedule.explain(
                point={"i": 6, "j": 34}, sizes={"m": m, "n": n, "k": k}
            )
        )
        print("Panel storage:", packed.panel_bytes, "bytes")
        packed.schedule.compiled()(A=a, B=b, C=c)
        np.testing.assert_allclose(c, answer, atol=1e-12)
        c.fill(np.nan)
        product()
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

    # 6. All paths overwrite the same preallocated destination. Reorder
    # the calls each round. Report losses too. Check for a threaded BLAS
    # before interpreting the speedup (see the settings at the top).
    times = [[] for _ in calls]
    for _ in range(11):
        for index in rng.permutation(len(calls)):
            start = perf_counter()
            calls[index]()
            times[index].append((perf_counter() - start) * 1e6)
    checked, blas = map(np.median, times)
    print(
        f"{m}x{n}x{k} build+first={first:.5f}s packed={checked:.3f}us "
        f"numpy={blas:.3f}us speedup={blas / checked:.3f}x"
    )


def implementation():
    tile = packed_product(7, 35, 9, 4, 8, 4, 3)
    return {
        "Running sums": f"{tile.rows} rows by {tile.lanes * tile.vectors} columns.",
        "Packed input": f"{tile.panel_bytes} bytes hold "
        f"{tile.depth} terms for each column.",
    }


def walkthrough():
    """Follow individual cells in the online diagram or print each report."""
    plan = packed_product(7, 35, 9, 4, 8, 4, 3).schedule
    for i, j in ((6, 34), (0, 0), (3, 31), (4, 32)):
        yield plan.explain(point={"i": i, "j": j}, sizes={"m": 7, "n": 35, "k": 9})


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
