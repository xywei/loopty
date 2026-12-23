"""Step 6. Separable transforms on the GPU.

Run with Python, Loopty, Lanky, NumPy and GCC. No sibling examples needed.
  python step_6.py                        # filter a striped field in C
  python step_6.py --input image.npy --keep 4 --output filtered.npz
  python step_6.py --cuda-filter          # filter on a compatible GPU
  python step_6.py --lean                 # also verify the algebra in Lean 4
  OPENBLAS_NUM_THREADS=1 python step_6.py --cpu 8 16 32 64 128 256
  python step_6.py --emit-cuda 128         # inspect CUDA without a device
  python step_6.py --gpu 8 16 32 64 128 256

CPU timings need one core, LP64 libopenblas.so.0 and AVX2 with FMA.
Add --mkl for sequential LP64 libmkl_rt.so.2. GPU timings need CuPy
and an NVIDIA device with double-precision tensor cores (SM80 or later).
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import ctypes as ct
import random
import subprocess
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky import claim
from lanky.prelude import Fin, Fn, Nat, Real

from loopty import Arr, Schedule, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.fragments import fragment, split_sum
from loopty.stdlib.warp import WarpSum, address, exchange
from loopty.verify.proof_gate import proof_gate


# 1. Define the double sum. Fin[n] names the integers 0 through n-1.
# Each output needs every pair (r,s). Count m*n choices for (i,j) and
# n*m choices for (r,s), a total of m²n² terms.
@kernel
def dense(
    A: Arr[Fin[m], Fin[n], Real],
    B: Arr[Fin[n], Fin[m], Real],
    U: Arr[Fin[n], Fin[m], Real],
    Y: Arr[Fin[m], Fin[n], Real],
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
        )


# 2. Factor the inner sum. Fix i,j,r and distribute A[i,r] over the s sum.
# Every term is exactly A[i,r]*B[j,s]*U[r,s] by associativity. Summing
# over r proves the equality over the reals, including empty sums.
# Lanky's @claim records the proposition. It does not certify a proof.
@claim
def two_passes(
    m: Nat,
    n: Nat,
    A: Fn[Fin[m], Fin[n], Real],
    B: Fn[Fin[n], Fin[m], Real],
    U: Fn[Fin[n], Fin[m], Real],
    i: Fin[m],
    j: Fin[n],
) -> sum(A[i, r] * B[j, s] * U[r, s] for r in Fin[n] for s in Fin[m]) == sum(
    A[i, r] * sum(B[j, s] * U[r, s] for s in Fin[m]) for r in Fin[n]
):
    """Factor out the multiplier shared by every term of the inner sum."""


# A separate Lean proof of the mathematical identity, parameterized by
# the three arithmetic laws it needs. Lean checks this transcription.
# It cannot establish agreement with generated machine code or promote
# the recorded Loopty evidence above "tested".
PROOF = r"""
-- A finite sum starts at zero and adds the last term at each step.
variable {R : Type} [Zero R] [Add R] [Mul R]

def total : (n : Nat) → (Fin n → R) → R
  | 0, _ => 0
  | n+1, f => total n (fun i => f i.castSucc) + f (Fin.last n)

-- These three laws hold over the reals. They are assumptions here.
theorem factor
    (zero : ∀ a : R, a * 0 = 0)
    (dist : ∀ a b c : R, a * (b+c) = a*b + a*c)
    (assoc : ∀ a b c : R, a*b*c = a*(b*c))
    (m n : Nat) (A : Fin m → Fin n → R)
    (B U : Fin n → Fin m → R) (i : Fin m) (j : Fin n) :
    total n (fun r => total m (fun s => A i r * B j s * U r s)) =
    total n (fun r => A i r * total m (fun s => B j s * U r s)) := by
  -- Prove equality of the summands at each r.
  apply congrArg (total n)
  funext r
  -- Peel off one s at a time. The empty sum uses the zero law.
  have inner (a : R) (k : Nat) (b u : Fin k → R) :
      total k (fun s => a * b s * u s) = a * total k (fun s => b s * u s) := by
    induction k with
    | zero => exact (zero a).symm
    | succ k ih =>
      simp only [total, dist, ih (fun t => b t.castSucc) (fun t => u t.castSucc),
        assoc a (b (Fin.last k)) (u (Fin.last k))]
  exact inner (A i r) m (B j) (U r)
"""


def panels(plan):
    """Turn the two passes into a pipeline over groups of eight columns."""
    # The producer writes V. The consumer reads V to write Y. Both have
    # a column loop called j, so name the two loops by their owner.
    v = plan.V
    producer, consumer = v.j, dense.j

    # Only use this version for complete panels (no partial final group).
    # Split rewrites j as 8*outer + inner. Division and remainder by eight
    # recover that pair uniquely, so no original column is lost or repeated.
    plan = plan.assume(dense.n % 8 == 0)
    plan = plan.split(producer, 8)
    plan = plan.split(consumer, 8)

    # Move each panel loop outside its row loop. Before the interchange
    # the order was row -> panel -> column. Now it is panel -> row -> column.
    plan = plan.interchange(producer.outer, v.r)
    plan = plan.interchange(consumer.outer, dense.i)

    # Merge the two panel loops. Complete V[:,0:8], compute Y[:,0:8],
    # then move to columns 8:16. This respects every dependence because
    # Y[:,j] only reads column j of V. Once Y's panel is complete, no
    # future read needs those V entries. Contract reuses the same eight
    # columns of scratch space for the next panel.
    plan = plan.fuse(producer.outer, consumer.outer)
    return plan.contract(v)


def check():
    # 3. Check the rewrite. A schedule is a sequence of edits. Start with
    # the original loops. Replace Y's formula using the equality above.
    # "keep" allocates V[r,j] for the inner sum so all rows i can reuse it.
    # V = U @ B.T costs m*n² terms, then Y = A @ V costs m*n² more.
    original = Schedule(dense, target="c")
    plan = original.rewrite(dense.Y, by=two_passes, keep=("V",))

    # Give the checker a rectangular case so most index swaps are visible.
    rng = np.random.default_rng(5)
    a = rng.normal(size=(3, 4))
    b, u = rng.normal(size=(2, 4, 3))
    y = np.empty_like(a)
    args = dict(A=a, B=b, U=u, Y=y)
    expected = a @ (u @ b.T)
    dense(**{name: Arr.from_numpy(x) for name, x in args.items()})
    np.testing.assert_allclose(y, expected, atol=1e-13, rtol=1e-13)
    for p in (original, plan):
        y.fill(np.nan)
        p.compiled()(**args)
        np.testing.assert_allclose(y, expected, atol=1e-13, rtol=1e-13)
    reason, strength, _ = proof_gate(
        plan.example(**args), original.example(**args).facts(), minimum="tested"
    )
    if reason:
        raise ValueError(reason)
    print("Rewrite evidence:", strength)
    # Exercise two panels, including the overwrite of the first panel.
    a = rng.normal(size=(3, 16))
    b, u = rng.normal(size=(2, 16, 3))
    y = np.full_like(a, np.nan)
    streamed = panels(plan)
    streamed.compiled()(A=a, U=u, B=b, Y=y)
    np.testing.assert_allclose(y, a @ (u @ b.T), atol=1e-13, rtol=1e-13)
    # The GPU mapping is data. Check a partition on the CPU.
    first, second, left, right, out = gpu_layout(plan, 128)
    assert list(first.terms(3)) == list(range(48, 64))
    assert second.evaluate(lambda k: k) == sum(range(128))
    assert left.reuse == 2 and right.reuse == out.reuse == 1
    assert out.at(0, 2, 0, 1) == (8, 8)
    return plan


# 4. Apply the same operation twice to filter a square array. A separable
# basis uses a matrix on each axis. Here both axes use an orthonormal
# discrete cosine transform (DCT-II), with the constant mode in row zero.
SIDES = (8, 16, 32, 64, 128, 256)


def cosine_basis(n):
    frequency = np.arange(n)[:, None]
    position = np.arange(n) + 0.5
    basis = np.sqrt(2 / n) * np.cos(np.pi * frequency * position / n)
    basis[0] = 1 / np.sqrt(n)
    return basis


def sample():
    # A smooth background with a high-frequency stripe pattern. Frequencies
    # 0, 1 and 2 describe the background. Frequency 23 produces the stripes.
    y, x = np.mgrid[:32, :32] + 0.5
    return (
        50
        + 8 * np.cos(np.pi * y / 32)
        + 4 * np.cos(2 * np.pi * x / 32)
        + (3 * np.cos(23 * np.pi * x / 32))
    )


def low_pass(plan, image, keep, *, cuda=False):
    """Return low-frequency coefficients and the reconstructed square field."""
    if (
        image.ndim != 2
        or image.shape[0] != image.shape[1]
        or image.shape[0] not in SIDES
    ):
        raise ValueError(f"expected a square array with side in {SIDES}")
    if image.dtype.kind not in "iuf" or not np.isfinite(image).all():
        raise ValueError("expected finite real samples")
    n = image.shape[0]
    if not 1 <= keep <= n:
        raise ValueError(f"keep must lie between 1 and {n}")

    image = np.ascontiguousarray(image, dtype=np.float64)
    basis = cosine_basis(n)
    inverse = basis.T.copy()
    if cuda:
        import cupy as cp

        program = selected(plan, n)
        if n >= 128 and int(cp.cuda.Device().compute_capability) < 90:
            raise ValueError("the selected wide instructions require SM90 or later")

        def transform(matrix, values):
            a, u = cp.asarray(matrix), cp.asarray(values)
            v, y = cp.empty_like(u), cp.empty_like(u)
            program.bind(cp, a, u, a, v, y)()
            return y.get()

    else:
        execute = panels(plan).compiled()

        def transform(matrix, values):
            y = np.empty_like(values)
            execute(A=matrix, B=matrix, U=values, Y=y)
            return y

    # Keep low frequencies on BOTH axes. A square cutoff is convenient
    # for dense storage. It can also remove genuine image detail.
    coeff = transform(basis, image)
    low = np.zeros_like(coeff)
    low[:keep, :keep] = coeff[:keep, :keep]
    restored = transform(inverse, low)

    # D @ D.T = I, hence multiplication on either side preserves the
    # Frobenius norm. The error has exactly the discarded energy over the
    # reals. Check this invariant and both products independently in FP64.
    scale = max(1.0, np.linalg.norm(image))
    if not all(np.isfinite(x).all() for x in (scale, coeff, restored)):
        raise ValueError("rescale the input to avoid FP64 overflow")
    for actual, expected in (
        (coeff, basis @ image @ inverse),
        (restored, inverse @ low @ basis),
        (np.linalg.norm(restored - image), np.linalg.norm(coeff - low)),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12 * scale)
    return low[:keep, :keep].copy(), restored


# 5. CPU. The same two passes admit several schedules. For the first
# candidate, specialize Loopty's emitted C to the benchmark's known size.
# Other candidates implement the factored formula and panels by hand.
# Its vector lanes compute consecutive columns, never different terms of
# one sum. The code below is outside Loopty's proof checks.
CPU = r"""
#include <immintrin.h>
typedef const double *Input;
typedef void (*Kernel)(Input, Input, Input, double*, double*);
typedef void (*Gemm)(int,int,int,int,int,int,double,Input,int,Input,int,
                     double,double*,int);

void generated(Input A,Input U,Input B,double *V,double *Y) {
    dense(N,N,A,B,U,Y,V);
}

// Transpose B once per call. Each group of four rows supplies a 4x4 tile.
// Unpacking pairs of rows and then joining their halves makes four columns.
// The 4-step loops partition all entries because N is divisible by 8.
static inline void transpose(Input B, double *T) {
    for(int i=0;i<N;i+=4) for(int j=0;j<N;j+=4) {
        __m256d a = _mm256_loadu_pd(B+i*N+j);
        __m256d b = _mm256_loadu_pd(B+(i+1)*N+j);
        __m256d c = _mm256_loadu_pd(B+(i+2)*N+j);
        __m256d d = _mm256_loadu_pd(B+(i+3)*N+j);
        __m256d x = _mm256_unpacklo_pd(a,b), y = _mm256_unpackhi_pd(a,b);
        __m256d z = _mm256_unpacklo_pd(c,d), w = _mm256_unpackhi_pd(c,d);
        _mm256_storeu_pd(T+j*N+i,     _mm256_permute2f128_pd(x,z,0x20));
        _mm256_storeu_pd(T+(j+1)*N+i, _mm256_permute2f128_pd(y,w,0x20));
        _mm256_storeu_pd(T+(j+2)*N+i, _mm256_permute2f128_pd(x,z,0x31));
        _mm256_storeu_pd(T+(j+3)*N+i, _mm256_permute2f128_pd(y,w,0x31));
    }
}

// Select vector width at compilation. Load and store at arbitrary alignment.
#ifdef __AVX512F__
#define LANES 8
#define LOAD _mm512_loadu_pd
#define STORE _mm512_storeu_pd
#define SPLAT _mm512_set1_pd
#define FMA _mm512_fmadd_pd
typedef __m512d Vec;
#else
#define LANES 4
#define LOAD _mm256_loadu_pd
#define STORE _mm256_storeu_pd
#define SPLAT _mm256_set1_pd
#define FMA _mm256_fmadd_pd
typedef __m256d Vec;
#endif

// Compute four rows and W vectors of columns per tile. On AVX2, W=2
// holds eight running vector sums. Each right-hand vector feeds all four
// rows. Every lane visits k=0,...,N-1 exactly once in increasing order.
static inline void product(Input L, Input R, double *restrict C, int W) {
    for(int i=0;i<N;i+=4) for(int j=0;j<N;j+=W*LANES) {
        Vec sums[4][4] = {0};
        for(int k=0;k<N;++k) {
            Vec right[4];
            #pragma GCC unroll 4
            for(int v=0;v<W;++v) right[v] = LOAD(R+k*N+j+v*LANES);
            #pragma GCC unroll 4
            for(int r=0;r<4;++r) {
                Vec left = SPLAT(L[(i+r)*N+k]);
                #pragma GCC unroll 4
                for(int v=0;v<W;++v)
                    sums[r][v] = FMA(left,right[v],sums[r][v]);
            }
        }
        for(int r=0;r<4;++r) for(int v=0;v<W;++v)
            STORE(C+(i+r)*N+j+v*LANES,sums[r][v]);
    }
}

void tiled(Input A,Input U,Input B,double *V,double *Y) {
    enum { W = LANES==8 && N%32==0 ? 4 : N%(2*LANES)==0 ? 2 : 1 };
    transpose(B,Y);  // Y is free until pass two, so reuse its storage.
    product(U,Y,V,W);
    product(A,V,Y,W);
}

// Fuse both passes for a single panel of eight output columns. Copy eight
// B rows into T[k][0..7] so scanning k reads one cache line per step.
// Y uses N columns between rows while V uses just eight. Transposing this
// panel and immediately consuming it keeps both T and V close to the CPU.
static inline void pack(Input B, double *T) {
    for(int i=0;i<8;i+=4) for(int j=0;j<N;j+=4) {
        __m256d a = _mm256_loadu_pd(B+i*N+j);
        __m256d b = _mm256_loadu_pd(B+(i+1)*N+j);
        __m256d c = _mm256_loadu_pd(B+(i+2)*N+j);
        __m256d d = _mm256_loadu_pd(B+(i+3)*N+j);
        __m256d x = _mm256_unpacklo_pd(a,b), y = _mm256_unpackhi_pd(a,b);
        __m256d z = _mm256_unpacklo_pd(c,d), w = _mm256_unpackhi_pd(c,d);
        _mm256_storeu_pd(T+j*8+i,     _mm256_permute2f128_pd(x,z,0x20));
        _mm256_storeu_pd(T+(j+1)*8+i, _mm256_permute2f128_pd(y,w,0x20));
        _mm256_storeu_pd(T+(j+2)*8+i, _mm256_permute2f128_pd(x,z,0x31));
        _mm256_storeu_pd(T+(j+3)*8+i, _mm256_permute2f128_pd(y,w,0x31));
    }
}

// Six rows require twelve vector sums. Two vectors of right-hand values
// and one broadcast scalar bring that to 15 of the 16 AVX2 registers.
// Inline the short final tile with fewer rows to avoid reading any padding.
static inline __attribute__((always_inline)) void rows(
        Input L, Input R, double *C, int stride, int height, int ld, int prefetch) {
    __m256d lo[6]={0}, hi[6]={0};
    #pragma GCC unroll 4
    for(int k=0;k<N;++k) {
        // Optional lookahead. Fetch the next six rows of L while computing
        // this tile. At the bottom of the matrix the caller disables it.
        if(prefetch && k%8==0)
            for(int next=6;next<12;++next) __builtin_prefetch(L+next*ld+k);
        __m256d a=_mm256_loadu_pd(R+k*8), b=_mm256_loadu_pd(R+k*8+4);
        #pragma GCC unroll 6
        for(int r=0;r<height;++r) {
            __m256d x=_mm256_set1_pd(L[r*ld+k]);
            lo[r]=_mm256_fmadd_pd(x,a,lo[r]);
            hi[r]=_mm256_fmadd_pd(x,b,hi[r]);
        }
    }
    for(int r=0;r<height;++r) {
        _mm256_storeu_pd(C+r*stride,lo[r]);
        _mm256_storeu_pd(C+r*stride+4,hi[r]);
    }
}

static inline __attribute__((always_inline)) void panel(
        Input L, Input R, double *C, int stride, int height, int ld, int prefetch) {
    int i=0;
    for(;i+height<=N;i+=height)
        rows(L+i*ld,R,C+i*stride,stride,height,ld,prefetch && i+12<=N);
    if(i<N) rows(L+i*ld,R,C+i*stride,stride,N%height,ld,0);
}

static inline __attribute__((always_inline)) void stream(
        Input A,Input U,Input B,double *V,double *Y,int height,int ld,int prefetch) {
    _Alignas(64) double T[N*8];
    for(int j=0;j<N;j+=8) {
        pack(B+j*N,T);
        panel(U,T,V,8,height,ld,prefetch);
        panel(A,V,Y+j,N,height,ld,prefetch);
    }
}
void six(Input A,Input U,Input B,double *V,double *Y) {
    stream(A,U,B,V,Y,6,N,0);
}
void four(Input A,Input U,Input B,double *V,double *Y) {
    stream(A,U,B,V,Y,4,N,0);
}

// Power-of-two row strides can make many rows compete for a single
// cache set. Vary alignment, prefetch and row padding independently.
// All copies and packing are paid for on each call.
void aligned(Input A,Input U,Input B,double *V,double *Y) {
    _Alignas(64) double scratch[8*N];
    stream(A,U,B,scratch,Y,6,N,0);
}
void lookahead(Input A,Input U,Input B,double *V,double *Y) {
    _Alignas(64) double scratch[8*N];
    stream(A,U,B,scratch,Y,6,N,1);
}
void padded(Input A,Input U,Input B,double *V,double *Y) {
    _Alignas(64) double scratch[8*N], X[N*(N+8)], Z[N*(N+8)];
    for(int i=0;i<N;++i) {
        __builtin_memcpy(X+i*(N+8),A+i*N,N*sizeof(double));
        __builtin_memcpy(Z+i*(N+8),U+i*N,N*sizeof(double));
    }
    stream(X,Z,B,scratch,Y,6,N+8,0);
}

// One native repeat loop for all methods. 101 = row-major, 111 = normal,
// 112 = transpose. Recompute both stages on every repetition.
void batch(Kernel run, Gemm gemm, int left, int count,
           Input A,Input U,Input B,double *V,double *Y) {
    for(int q=0;q<count;++q)
        if(run) run(A,U,B,V,Y);
        else if(left) {
            gemm(101,111,111,N,N,N,1,A,N,U,N,0,V,N);
            gemm(101,111,112,N,N,N,1,V,N,B,N,0,Y,N);
        } else {
            gemm(101,111,112,N,N,N,1,U,N,B,N,0,V,N);
            gemm(101,111,111,N,N,N,1,A,N,V,N,0,Y,N);
        }
}
"""


def cpu(plan, n, data, mkl):
    code = emit_code(plan)
    # Refuse to assume a new argument order after a backend change.
    signature = code.split("void dense(")[1].split(")")[0]
    if [arg.split()[-1] for arg in signature.split(",")] != list("mnABUYV"):
        raise ValueError("unexpected C signature")
    source = code.replace("void dense(", "static inline void dense(") + CPU
    # Unrolling performs several consecutive k steps before the loop
    # jumps back. More work per jump can also increase register pressure.
    extra = (1, 2, 8) if n >= 128 else ()
    section = CPU[CPU.index("static inline __attribute__") : CPU.index("void four(")]
    for factor in extra:
        body = section.replace("#pragma GCC unroll 4", f"#pragma GCC unroll {factor}")
        for name in ("rows", "panel", "stream", "six"):
            body = body.replace(name + "(", f"{name}{factor}(")
        source += body
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "step.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-ffp-contract=fast",
                "-fPIC",
                "-shared",
                f"-DN={n}",
                "-xc",
                "-",
                "-o",
                so,
            ],
            input=source,
            text=True,
            check=True,
        )
        lib = ct.CDLL(str(so))
    ptr = ct.c_void_p
    lib.batch.argtypes = [ptr, ptr, ct.c_int, ct.c_int, *([ptr] * 5)]
    lib.batch.restype = None
    buffers = [x.ctypes.data for x in data]
    methods = {
        "generated": (lib.generated, None, 0),
        "tiled": (lib.tiled, None, 0),
        "panel6": (lib.six, None, 0),
        "panel4": (lib.four, None, 0),
    }
    for factor in extra:
        methods[f"panel6_u{factor}"] = getattr(lib, f"six{factor}"), None, 0
    if n >= 128:
        for name in ("aligned", "lookahead", "padded"):
            methods[name] = getattr(lib, name), None, 0
    blas = ct.CDLL("libopenblas.so.0")
    blas.openblas_get_config.restype = ct.c_char_p
    if (
        b"USE64BITINT" in blas.openblas_get_config()
        or blas.openblas_get_num_threads() != 1
    ):
        raise ValueError("use one LP64 OpenBLAS thread")
    for left in (0, 1):
        methods[f"OpenBLAS-{left}"] = None, blas.cblas_dgemm, left
    if mkl:
        vendor = ct.CDLL("libmkl_rt.so.2")
        if vendor.MKL_Get_Max_Threads() != 1:
            raise ValueError("use one LP64 oneMKL thread")
        for left in (0, 1):
            methods[f"oneMKL-{left}"] = None, vendor.cblas_dgemm, left

    def measure(name, count):
        start = perf_counter_ns()
        lib.batch(*methods[name], count, *buffers)
        return (perf_counter_ns() - start) / count

    def poison():
        data[-2].fill(np.nan)
        data[-1].fill(np.nan)

    return methods, measure, lambda: data[-1], poison


# 6. GPU. Store the first result transposed, T = B @ U.T = V.T. Now both
# passes are row dot row. The second computes A @ T.T = A @ V as before.
# A group of 32 CUDA threads (a warp) computes an 8-by-8 square. One
# matrix multiply-accumulate instruction adds four terms per entry.
def gpu_sums(plan, n, parts, chunk, order):
    # Both passes are square in the GPU study. Split each sum separately.
    # The first split records permission to reassociate V's sum. Start
    # the second from that schedule so both permissions are retained.
    if n % (parts * chunk):
        raise ValueError("the CUDA loops require complete chunks on every warp")
    options = dict(sizes={"m": n, "n": n}, parts=parts, chunk=chunk, order=order)
    first = split_sum(plan, of=plan.V, **options)
    second = split_sum(first.schedule, of=dense.Y, **options)
    return first, second


def gpu_layout(plan, n, *, parts=8, h=1, w=2, order="blocked"):
    """Place 16 x 8 x 8 instructions on an h by w grid within one warp."""
    first, second = gpu_sums(plan, n, parts, 8, order)
    # A fragment is the little rectangle held collectively by 32 threads.
    # Each lambda says which input or output cell belongs to one thread
    # (lane) and one of its registers (slot). Loopty checks every cell has
    # exactly one owner before we repeat an instruction. For example, the
    # first four threads in a group cover four consecutive reduction terms.
    left = fragment(
        (16, 8),
        lanes=32,
        slots=4,
        at=lambda lane, slot: (lane // 4 + 8 * (slot % 2), lane % 4 + 4 * (slot // 2)),
    )
    right = fragment(
        (8, 8),
        lanes=32,
        slots=2,
        at=lambda lane, slot: (lane // 4, lane % 4 + 4 * slot),
    )
    output = fragment(
        (16, 8),
        lanes=32,
        slots=4,
        at=lambda lane, slot: (lane // 4 + 8 * (slot // 2), 2 * (lane % 4) + slot % 2),
    )
    # The output grows along both axes. The left input changes only when
    # moving down and the right input only when moving across. None means
    # the same registers are read again for the other instruction.
    grid = (h, w)
    out = output.repeat(grid, axes=(0, 1))
    if n % out.shape[0] or n % out.shape[1]:
        raise ValueError("the CUDA loops require complete output tiles")
    return (
        first,
        second,
        left.repeat(grid, axes=(0, None)),
        right.repeat(grid, axes=(None, 0)),
        out,
    )


def _small_fragments():
    # In the 8 x 8 instruction each lane supplies one value per input.
    # Four lanes share a row. The output gives each lane a pair of columns.
    operand = fragment(
        (8, 4), lanes=32, slots=1, at=lambda lane, r: (lane // 4, lane % 4)
    )
    result = fragment(
        (8, 8),
        lanes=32,
        slots=2,
        at=lambda lane, r: (lane // 4, 2 * (lane % 4) + r),
    )
    return (
        operand.repeat((1, 1), axes=(0, None)),
        operand.repeat((1, 1), axes=(None, 0)),
        result.repeat((1, 1), axes=(0, 1)),
    )


# Each of these two instruction bodies performs ONE chunk of a sum. WarpSum
# supplies the loop over chunks and the final stores. It builds the address
# macros from the checked fragment maps. Inspect the exact code with
# python step_6.py --emit-cuda 128. You do not need CUDA to generate it.
_SMALL = r"""
        double a=L[LEFT(i,k,lane,0,0,0)], b=R[RIGHT(j,k,lane,0,0,0)];
        double *d=acc[0][0];
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
"""

# In the wider version a warp computes H rows by W columns of instruction
# tiles. Load each left fragment once per tile row and each right fragment
# once per tile column, then feed every pair to a tensor instruction.
_WIDE = r"""
        double a[H][4], b[W][2];
        #pragma unroll
        for (int x=0;x<H;x++) {
            #pragma unroll
            for (int r=0;r<4;r++)
                a[x][r]=L[LEFT(i,k,lane,r,x,0)];
        }
        #pragma unroll
        for (int y=0;y<W;y++) {
            #pragma unroll
            for (int r=0;r<2;r++)
                b[y][r]=R[RIGHT(j,k,lane,r,0,y)];
        }
        #pragma unroll
        for (int x=0;x<H;x++) {
            #pragma unroll
            for (int y=0;y<W;y++) {
                double *d=acc[x][y];
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64.rn "
                      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                      : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                      : "d"(a[x][0]), "d"(a[x][1]), "d"(a[x][2]), "d"(a[x][3]),
                        "d"(b[y][0]), "d"(b[y][1]));
            }
        }
"""


def _source(n, fold, left, right, *, fused=False):
    # Both passes read rows of L and R with pitch N. The CUDA grids cover
    # the output rectangle exactly, so no lane skips the collective.
    rows, cols = fold.output.shape
    if n != fold.split.extent or n % rows or n % cols:
        raise ValueError("require whole tiles and a reduction covering the row")
    _, slots, h, w = fold.extents
    chunk = fold.split.chunk
    if (
        (chunk, slots, rows, cols) not in ((4, 2, 8, 8), (8, 4, 16 * h, 8 * w))
        or left.shape != (rows, chunk)
        or right.shape != (cols, chunk)
    ):
        raise ValueError("expected matching FP64 instruction fragments")
    update = _SMALL if chunk == 4 else _WIDE
    code = "\n".join(
        (
            f"#define N {n}",
            fold.header(),
            address("LEFT", left),
            address("RIGHT", right),
        )
    )
    args = "(const double *L, const double *R, double *C)"
    body = fold.emit(update)
    if fused:
        # One block owns a whole panel. Every warp writes a disjoint
        # column strip of the transposed intermediate. The block barrier
        # orders those publications before all warps consume the panel.
        return (
            code
            + f"""
__device__ __forceinline__ void tile{args} {{
    const int i=0, j=0;
    {body}
}}
extern "C" __global__ void fused(
        const double *A, const double *U, const double *B, double *Y) {{
    __shared__ double panel[{cols}*N];
    int j=blockIdx.x*{cols}, i=(threadIdx.x/32)*{rows};
    tile(B+j*N,U+i*N,panel+i);
    __syncthreads();
    tile(A+i*N,panel,Y+i*N+j);
}}
"""
        )
    name = _entry(fold)
    return (
        code
        + f"""
extern "C" __global__ void {name}{args} {{
    unsigned i=blockIdx.y*{rows}, j=blockIdx.x*{cols};
    {body}
}}
"""
    )


def _entry(fold):
    if fold.split.chunk == 8:
        return "wide_partial"
    return "stage" if fold.split.parts == 1 else "partial"


def split_source(n, division, *layouts):
    """Inspect a two-launch kernel, with optional wider operand layouts."""
    left, right, out = layouts or _small_fragments()
    return _source(n, WarpSum(division, out), left, right)


@dataclass(frozen=True)
class GPUProgram:
    name: str
    source: str
    entry: str
    grid: tuple[int, ...]
    threads: int
    scratch_bytes: int
    handoff: ExecutionPlan

    def bind(self, cp, a, u, b, v, y):
        # The calls run on one stream. Each output has exactly one
        # owner. A second launch sees the entire previous result.
        kernel = cp.RawKernel(self.source, self.entry)
        args = ((a, u, b, y),) if self.entry == "fused" else ((b, u, v), (a, v, y))

        def run():
            for arrays in args:
                kernel(self.grid, (self.threads,), arrays)

        return run


@cache
def _factored_kernel():
    # This adapter implements exactly the two assignments derived above,
    # including the orientation of B, U and V. Reject other rewrites.
    return Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",)).kernel


def gpu_program(plan, n, *, tile=(8, 8), parts=1, order="cyclic", fused=False):
    """Lower this example's factored square product. No GPU is needed here."""
    if plan.kernel != _factored_kernel():
        raise ValueError("expected the factored schedule before panel tiling")
    if type(n) is not int or n not in SIDES:
        raise ValueError("choose a benchmark size from 8 through 256")
    if type(parts) is not int or parts < 1:
        raise ValueError("expected a positive warp count")
    if fused and (tile != (8, 8) or parts != 1):
        raise ValueError("the fused panel uses one warp per 8 x 8 tile")
    if tile == (8, 8):
        _, split = gpu_sums(plan, n, parts, 4, order)
        left, right, out = _small_fragments()
        name = "staged" if parts == 1 else f"split{parts}"
    elif tile in ((16, 16), (32, 16)):
        _, split, left, right, out = gpu_layout(
            plan, n, parts=parts, h=tile[0] // 16, w=tile[1] // 8, order=order
        )
        name = f"warp{tile[0]}x{tile[1]}s{parts}" + ("c" if order == "blocked" else "")
    else:
        raise ValueError("choose a tile of 8 x 8, 16 x 16 or 32 x 16")

    fold = WarpSum(split, out)
    rows, cols = out.shape
    # Divide the output into complete tiles. Each block is independent.
    # Fusing gives each block ALL the row tiles of a column panel.
    if fused:
        warps = n // rows
        users = tuple(range(warps))
        handoff = exchange("panel", (users,) * warps)
        handoff.check().require()
        return GPUProgram(
            "fused",
            _source(n, fold, left, right, fused=True),
            "fused",
            (n // cols,),
            32 * warps,
            cols * n * 8,
            handoff,
        )
    # Otherwise P warps compute partial sums. Each publishes its own
    # partials to shared memory. After the barrier, pair t belongs to
    # warp t % P. That warp adds all P contributions in part order.
    return GPUProgram(
        name,
        _source(n, fold, left, right),
        _entry(fold),
        (n // cols, n // rows),
        fold.threads,
        fold.scratch_bytes,
        fold.handoff(),
    )


def selected(plan, n):
    # Fixed choices from the Hopper study, selected before testing fresh
    # inputs. These are examples of tuning decisions, not portable defaults.
    if n <= 32:
        return gpu_program(plan, n, fused=True)
    if n == 64:
        return gpu_program(plan, n, parts=8)
    rows = 16 if n == 128 else 32
    return gpu_program(plan, n, tile=(rows, 16), parts=8, order="blocked")


def candidates(plan, n, wide):
    yield gpu_program(plan, n)
    yield gpu_program(plan, n, fused=True)
    if n >= 64:
        for parts in (2, 4, 8, 16):
            yield gpu_program(plan, n, parts=parts)
    if n >= 128 and wide:
        for tile in ((16, 16), (32, 16)):
            for parts in (4, 8):
                for order in ("cyclic", "blocked"):
                    yield gpu_program(plan, n, tile=tile, parts=parts, order=order)


@contextmanager
def gpu(plan, n, data):
    import cupy as cp

    # Bind each output in advance. All competitors receive identical
    # resident inputs. Both library orders use cuBLAS DGEMM (double).
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        a, u, b, v, y = map(cp.asarray, data)
        # CuPy's high-level wrappers can reject stream capture. Bind a
        # dedicated cuBLAS handle to this stream before recording the graph.
        major = cp.cuda.runtime.runtimeGetVersion() // 1000
        blas = ct.CDLL(f"libcublas.so.{major}")
        handle = ct.c_void_p()

        def success(status):
            if status:
                raise RuntimeError(f"cuBLAS error {status}")

        success(blas.cublasCreate_v2(ct.byref(handle)))
        try:
            success(blas.cublasSetStream_v2(handle, ct.c_void_p(stream.ptr)))
            one, zero = ct.c_double(1), ct.c_double(0)

            def product(x, z, out, transpose):
                # cuBLAS reads columns. Our row-major buffers appear transposed,
                # so reverse operand order to write (X @ op(Z)).T.
                success(
                    blas.cublasDgemm_v2(
                        handle,
                        int(transpose),
                        0,
                        n,
                        n,
                        n,
                        ct.byref(one),
                        ct.c_void_p(z.data.ptr),
                        n,
                        ct.c_void_p(x.data.ptr),
                        n,
                        ct.byref(zero),
                        ct.c_void_p(out.data.ptr),
                        n,
                    )
                )

            def left():
                product(a, u, v, False)
                product(v, b, y, True)

            def right():
                product(u, b, v, True)
                product(a, v, y, False)

            # A CUDA graph records an entire batch, keeping Python dispatch
            # outside the measured device interval. Keep kernels and arrays
            # alive in 'calls' until after the last graph replay.
            wide = int(cp.cuda.Device().compute_capability) >= 90
            programs = iter(candidates(plan, n, wide))
            # Preserve insertion order for the seeded timing comparison.
            staged, fused = next(programs), next(programs)
            calls = {
                staged.name: staged.bind(cp, a, u, b, v, y),
                fused.name: fused.bind(cp, a, u, b, v, y),
                "cuBLAS-1": left,
                "cuBLAS-0": right,
            }
            for candidate in programs:
                calls[candidate.name] = candidate.bind(cp, a, u, b, v, y)
            graphs = {}
            repeats = 64
            for name, call in calls.items():
                call()
                stream.synchronize()
                stream.begin_capture()
                try:
                    for _ in range(repeats):
                        call()
                finally:
                    graph = stream.end_capture()
                graphs[name] = graph
                graph.launch(stream=stream)
            stream.synchronize()
            start, end = cp.cuda.Event(), cp.cuda.Event()

            def measure(name, count):
                if name not in calls:
                    raise KeyError(name)
                start.record()
                for _ in range(count):
                    graphs[name].launch(stream=stream)
                end.record()
                end.synchronize()
                return cp.cuda.get_elapsed_time(start, end) * 1e6 / (repeats * count)

            def poison():
                v.fill(cp.nan)
                y.fill(cp.nan)

            yield calls, measure, y.get, poison
        finally:
            success(blas.cublasDestroy_v2(handle))


def compare(plan, args, n):
    rng = np.random.default_rng(args.seed)
    data = [rng.normal(size=(n, n)) for _ in range(5)]
    a, u, b = [x.astype(np.longdouble) for x in data[:3]]
    expected = a @ (u @ b.T)
    context = (
        nullcontext(cpu(plan, n, data, args.mkl)) if args.cpu else gpu(plan, n, data)
    )
    with context as methods:
        time_methods(args, n, expected, *methods)


def time_methods(args, n, expected, methods, measure, output, poison):
    # Reordering products and using FMA can change floating-point rounding.
    # Compare every method to an independent extended-precision reference.
    batch, times, errors = {}, {}, {}
    for name in methods:
        poison()
        measure(name, 1)
        result = output()
        error = np.max(np.abs(result - expected)) / np.max(np.abs(expected))
        if not error <= 1e-12:
            raise ValueError(f"{name}: relative error {error}")
        errors[name] = error
        duration = measure(name, 10)
        batch[name] = max(3, int(5_000_000 / duration)) if args.cpu else 1
        times[name] = []
    order = list(methods)
    shuffle = random.Random(args.seed)
    for _ in range(13):
        shuffle.shuffle(order)
        for name in order:
            times[name].append(measure(name, batch[name]))
    for name, samples in times.items():
        print(
            n,
            name,
            f"{median(samples):.2f} ns",
            f"error {errors[name]:.3g}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", nargs="+", type=int)
    mode.add_argument("--gpu", nargs="+", type=int)
    mode.add_argument("--emit-cuda", type=int, choices=SIDES)
    mode.add_argument(
        "--cuda-filter", action="store_true", help="use CUDA for the filter"
    )
    parser.add_argument(
        "--input", type=Path, help="square .npy array, default is the striped field"
    )
    parser.add_argument("--keep", type=int, help="modes per axis, default 4")
    parser.add_argument(
        "--output", type=Path, help="write coefficients and reconstruction to .npz"
    )
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--mkl", action="store_true")
    parser.add_argument(
        "--lean", action="store_true", help="check the finite-sum proof"
    )
    args = parser.parse_args()
    timing = args.cpu or args.gpu or args.emit_cuda
    if timing and (args.input or args.output or args.keep is not None):
        parser.error("use filter options separately from timing or code generation")
    if args.output and args.output.suffix != ".npz":
        parser.error("--output requires a .npz path")
    if args.lean and args.emit_cuda is not None:
        parser.error("run --lean separately to keep the CUDA output clean")
    if args.lean:
        subprocess.run(["lean", "--stdin"], input=PROOF, text=True, check=True)
        print("Lean accepted the algebra under the three stated laws.")
    if args.emit_cuda is not None:
        plan = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
        program = selected(plan, args.emit_cuda)
        print(f"// {program.name} grid={program.grid} threads={program.threads}")
        print(program.source)
        return
    plan = check()
    if not timing:
        image = np.load(args.input, allow_pickle=False) if args.input else sample()
        if not isinstance(image, np.ndarray):
            parser.error("--input requires a single .npy array")
        keep = 4 if args.keep is None else args.keep
        coeff, restored = low_pass(plan, image, keep, cuda=args.cuda_filter)
        print(f"Stored {coeff.size} of {image.size} coefficients")
        print(
            f"RMS change: {np.linalg.norm(restored - image) / np.sqrt(image.size):.6g}"
        )
        if args.output:
            np.savez(args.output, coefficients=coeff, restored=restored)
    for n in args.cpu or args.gpu or []:
        if n not in SIDES:
            parser.error("use 8, 16, 32, 64, 128 or 256")
        compare(plan, args, n)


def timelines():
    # The execution diagrams model one block. The small panel shares
    # every publication with every warp. The split at 64 sends each
    # warp's partial values to a single warp for final addition.
    from loopty.stdlib.progress import Protocol

    plan = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
    for n in (16, 64):
        program = selected(plan, n)
        yield f"Side {n} · {program.name}", Protocol(program.handoff)


def implementation():
    # The panel diagram uses a small rectangle. Here we separately
    # inspect the CUDA mapping for a full square product of side 128.
    plan = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
    first, _, left, right, output = gpu_layout(plan, 128)
    terms = tuple(first.terms(3))
    program = selected(plan, 128)
    return {
        "One block at side 128": f"{program.threads} threads and "
        f"{program.scratch_bytes:,} shared bytes.",
        "GPU mapping at side 128": f"Warp 3 adds "
        f"terms {min(terms)} through {max(terms)}.",
        "Operand reuse": f"Each left value feeds {left.reuse} instructions "
        f"and each right value feeds {right.reuse}.",
        "Output fragment": f"{output.shape[0]} rows by {output.shape[1]} columns "
        "per group of workers.",
    }


def walkthrough():
    """Follow individual cells in the online diagram or print each report."""
    plan = panels(Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",)))
    sizes = {"m": 4, "n": 24}
    for j in (13, 5, 21):
        yield plan.explain(of=plan.V, point={"r": 2, "j": j}, sizes=sizes)
    yield plan.explain(of=dense.Y, point={"i": 3, "j": 13}, sizes=sizes)


if __name__ == "__main__":
    main()
