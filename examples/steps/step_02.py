"""Step 02. Factor a double sum and schedule both passes.

Run with Python, Loopty, Lanky, NumPy and GCC. No sibling examples needed.
  python step_02.py                        # mathematical and C checks only
  python step_02.py --lean                 # also verify the algebra in Lean 4
  OPENBLAS_NUM_THREADS=1 python step_02.py --cpu 8 16 32 64 128 256
  python step_02.py --gpu 8 16 32 64 128 256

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
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky import claim
from lanky.prelude import Fin, Fn, Nat, Real

from loopty import Arr, Schedule, kernel, reduce_sum
from loopty.executor import emit_code
from loopty.proof_gate import proof_gate
from loopty.stdlib.fragments import fragment, split_sum


# 1. WHAT to compute. Fin[n] names the integers 0 through n-1.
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


# 2. WHY factoring works. Fix i,j,r and distribute A[i,r] over the s sum.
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
    # 3. HOW to compute it. A schedule is a sequence of edits. Start with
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
    # The GPU mapping is data. Inspect a winning partition on the CPU.
    first, second, left, right, out = gpu_layout(plan, 128)
    assert list(first.terms(3)) == list(range(48, 64))
    assert second.evaluate(lambda k: k) == sum(range(128))
    assert left.reuse == 2 and right.reuse == out.reuse == 1
    assert out.at(0, 2, 0, 1) == (8, 8)
    return plan


# 4. CPU. The same two passes admit several schedules. For the first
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


# 5. GPU. Store the first result transposed, T = B @ U.T = V.T. Now both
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


def _address(name, layout):
    # Let isl print the same index expressions it checked above, with the
    # bounds of the registers and instruction grid as its assumptions.
    import islpy as isl

    domain = layout.accesses.source
    param = isl.dim_type.param
    context = domain.move_dims(param, 0, isl.dim_type.set, 0, 4)
    builder = isl.AstBuild.from_context(context)
    row, col = (
        builder.expr_from_pw_aff(
            e.move_dims(param, 0, isl.dim_type.in_, 0, 4)
        ).to_C_str()
        for e in layout.indices
    )
    # Combine row offsets before multiplying by the leading dimension.
    # This reduces address arithmetic in the SM90 build of this example.
    return (
        f"#define {name}(base_i,base_j,lane,slot,tile0,tile1) "
        f"((base_i+({row}))*N+base_j+({col}))"
    )


def split_source(n, division, *layouts):
    # These constants set the actual CUDA loop starts, increments and trip
    # counts. A barrier and the final addition loop remain hand-written.
    defines = [
        f"#define N {n}",
        f"#define P {division.parts}",
        f"#define PART_STRIDE {division.part_stride}",
        f"#define STEP {division.step}",
        f"#define ROUNDS {division.rounds}",
    ]
    if layouts:
        left, right, output = layouts
        rows, cols = output.shape
        defines.extend(
            [
                f"#define H {rows // 16}",
                f"#define W {cols // 8}",
                _address("LEFT", left),
                _address("RIGHT", right),
                _address("OUT", output),
            ]
        )
    return "\n".join(defines) + "\n" + CUDA


CUDA = r"""
// Lane 4*g+q supplies position q in row g of each input fragment.
// It owns adjacent output columns 2*q and 2*q+1 of row g. Each row
// therefore has four owners writing disjoint pairs. Every lane must
// enter the instruction, even if its contribution happens to be zero.
__device__ __forceinline__ void tile(
        const double *L, const double *R, double *C) {
    int lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    double x=0, y=0;
    #pragma unroll
    for(int k=0;k<N;k+=4) {
        double a = L[g*N+k+q], b = R[g*N+k+q];
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+d"(x), "+d"(y) : "d"(a), "d"(b));
    }
    C[g*N+2*q]=x;
    C[g*N+2*q+1]=y;
}

// Two launches on one stream. The second starts only after the first
// finishes. Each block has one warp. Blocks can run in any order.
extern "C" __global__ void stage(
        const double *L, const double *R, double *C) {
    int i = blockIdx.y*8, j = blockIdx.x*8;
    tile(L+i*N, R+j*N, C+i*N+j);
}

// Alternative: one block per eight output columns j. Block-local scratch
// holds only the eight rows of T needed there. Each warp writes eight
// columns of that panel, then reads the whole panel to finish eight rows
// of Y. A block barrier makes every write visible to every reader.
extern "C" __global__ void fused(
        const double *A, const double *U, const double *B, double *Y) {
    __shared__ double panel[8*N];
    int j = blockIdx.x*8, i = (threadIdx.x/32)*8;
    tile(B+j*N, U+i*N, panel+i);
    __syncthreads();
    tile(A+i*N, panel, Y+i*N+j);
}
// For a long dot product, divide the terms among P warps. Each warp
// owns chunks numbered warp, warp+P, ... . Quotient and remainder
// prove that every group of four terms belongs to exactly one warp.
// Each lane writes two partial sums. The first warp combines them after
// a block barrier. This changes FP64 grouping, so check every result.
#if defined(P) && !defined(H)
extern "C" __global__ void partial(
        const double *L, const double *R, double *C) {
    unsigned warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4, q=lane%4;
    unsigned i=blockIdx.y*8+g, j=blockIdx.x*8;
    double x=0, y=0;
    #pragma unroll
    for (int k=warp*PART_STRIDE;k<N;k+=STEP) {
        double a=L[i*N+k+q], b=R[(j+g)*N+k+q];
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+d"(x), "+d"(y) : "d"(a), "d"(b));
    }
    __shared__ double sx[P][32], sy[P][32];
    sx[warp][lane]=x;
    sy[warp][lane]=y;
    __syncthreads();
    if (warp==0) {
        #pragma unroll
        for (int r=1;r<P;r++) {
            x+=sx[r][lane];
            y+=sy[r][lane];
        }
        C[i*N+j+2*q]=x;
        C[i*N+j+2*q+1]=y;
    }
}
#endif
#if defined(H) && defined(W)

// Reuse fragments. A warp loads a 16x8 A fragment and a B fragment
// for each group of 8 columns. H and W count fragments. Increasing W
// reuses each A value W times. Increasing H reuses each B value H times.
// With fewer tiles there are also fewer warps to keep the device busy.
extern "C" __global__ void wide_partial(
        const double *L, const double *R, double *C) {
    unsigned warp=threadIdx.x/32, lane=threadIdx.x%32;
    unsigned i=blockIdx.y*(16*H), j=blockIdx.x*(8*W);
    double acc[H][W][4] = {};
    // Compare interleaved chunks with consecutive intervals. Both cover
    // [0,N) exactly, as 8*P divides N. Consecutive intervals change
    // rounding again but can reuse neighboring memory transactions.
    #pragma unroll
    for (int z=0;z<ROUNDS;z++) {
        int k=warp*PART_STRIDE + z*STEP;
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
    }
    // Same split across warps as partial(). A fixed (x,y,r) is
    // contiguous across the 32 lanes of one warp in shared memory.
    __shared__ double sums[H][W][4][P][32];
    #pragma unroll
    for(int x=0;x<H;x++)
        for(int y=0;y<W;y++)
            for(int r=0;r<4;r++)
                sums[x][y][r][warp][lane]=acc[x][y][r];
    __syncthreads();
    // Share the final work too. Each pair number identifies one of
    // H*W fragments and one of its two groups of eight rows. Assign
    // pair numbers by remainder modulo P, exactly once per group.
    for(unsigned pair=warp;pair<H*W*2;pair+=P) {
        int x=pair/(2*W), y=(pair/2)%W, r=(pair%2)*2;
        double left=0, right=0;
        #pragma unroll
        for(int w=0;w<P;w++) {
            left+=sums[x][y][r][w][lane];
            right+=sums[x][y][r+1][w][lane];
        }
        unsigned pos=OUT(i,j,lane,r,x,y);
        // cudaMalloc is aligned and pos is even.
        *reinterpret_cast<double2 *>(C+pos)=make_double2(left,right);
    }
}
#endif
"""


@contextmanager
def gpu(plan, n, data):
    import cupy as cp

    # Bind each output in advance. All competitors receive identical
    # resident inputs. Both library orders use cuBLAS DGEMM (double).
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        a, u, b, v, y = map(cp.asarray, data)
        source = f"#define N {n}\n" + CUDA
        stage = cp.RawKernel(source, "stage")
        fused = cp.RawKernel(source, "fused")
        blocks = n // 8

        def staged():
            stage((blocks, blocks), (32,), (b, u, v))
            stage((blocks, blocks), (32,), (a, v, y))

        def together():
            fused((blocks,), (32 * blocks,), (a, u, b, y))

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
            calls = {
                "staged": staged,
                "fused": together,
                "cuBLAS-1": left,
                "cuBLAS-0": right,
            }
            if n >= 64:
                for warps in (2, 4, 8, 16):
                    _, division = gpu_sums(plan, n, warps, 4, "cyclic")
                    kernel = cp.RawKernel(split_source(n, division), "partial")

                    def split_k(fn=kernel, workers=32 * warps):
                        fn((blocks, blocks), (workers,), (b, u, v))
                        fn((blocks, blocks), (workers,), (a, v, y))

                    calls[f"split{warps}"] = split_k
            if n >= 128 and int(cp.cuda.Device().compute_capability) >= 90:
                for h, w in ((1, 2), (2, 2)):
                    for p in (4, 8):
                        if h * w * p > 48:
                            continue
                        for suffix, order in (("", "cyclic"), ("c", "blocked")):
                            _, division, left_map, right_map, out = gpu_layout(
                                plan, n, parts=p, h=h, w=w, order=order
                            )
                            code = split_source(n, division, left_map, right_map, out)
                            kernel = cp.RawKernel(code, "wide_partial")
                            rows, cols = out.shape
                            grid = (n // cols, n // rows)

                            def larger(fn=kernel, workers=32 * p, tiles=grid):
                                fn(tiles, (workers,), (b, u, v))
                                fn(tiles, (workers,), (a, v, y))

                            calls[f"warp{16 * h}x{8 * w}s{p}{suffix}"] = larger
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
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--mkl", action="store_true")
    parser.add_argument(
        "--lean", action="store_true", help="check the finite-sum proof"
    )
    args = parser.parse_args()
    if args.lean:
        subprocess.run(["lean", "--stdin"], input=PROOF, text=True, check=True)
        print("Lean accepted the algebra under the three stated laws.")
    plan = check()
    for n in args.cpu or args.gpu or []:
        if n not in (8, 16, 32, 64, 128, 256):
            parser.error("use 8, 16, 32, 64, 128 or 256")
        compare(plan, args, n)


def implementation():
    # The panel diagram uses a small rectangle. Here we separately
    # inspect the CUDA mapping for a full square product of side 128.
    plan = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
    first, _, left, right, output = gpu_layout(plan, 128)
    terms = tuple(first.terms(3))
    return {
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
