"""Manual fixed-size C schedules for the square two_passes benchmark.

Each run needs five disjoint C-order double[n,n] arrays, with no extra
alignment requirement. Both V and Y are outputs. The packing scratch space is
private to run. Compile with GCC -O3 -march=native -shared -fPIC.

For each column panel J, first pack P[s,j] = B[J+j,s]. Then
V[r,J+j] = sum_s U[r,s]*P[s,j] and Y[i,J+j] = sum_r A[i,r]*V[r,J+j].
The second pass only reads the completed panel of V. A packed copy, when
requested, is written alongside V. Different panels have disjoint writes.
Each vector lane owns a separate column and visits the reduction in order.

Lanky's two_passes proves the real-number identity, assuming its reading.
These independent C schedules are outside Loopty's proof ledger. The checks
below cover index partitions. They cannot certify the C compiler, the shuffle
instructions or numerical accuracy. Explicit FP64 FMA rounds once per step
and can differ from separate multiplication and addition, or a BLAS reduction.
"""

from __future__ import annotations

from itertools import product


def _blocks(n, rows):
    """Uniform row blocks and at most one smaller block."""
    end = n - n % rows
    yield 0, end, rows
    if end < n:
        yield end, n, n - end


def _check(n, rows, cols, lanes):
    """Check the exact row, panel and SIMD partitions used by the emitter."""
    if not (0 < rows <= n and 0 < cols <= n and cols % lanes == 0):
        raise ValueError("invalid register tile")
    # The transpose uses 4x4 tiles. Every source and destination index
    # is a product of two of these one-dimensional partitions.
    axis = list(range(n))
    for length in (n, cols):
        if [i + j for i in range(0, length, 4) for j in range(4)] != list(
            range(length)
        ):
            raise ValueError("incomplete transpose tile")
    r = [
        i + row
        for start, stop, height in _blocks(n, rows)
        for i in range(start, stop, height)
        for row in range(height)
    ]
    c = [
        j + offset + lane
        for j in range(0, n, cols)
        for offset in range(0, cols, lanes)
        for lane in range(lanes)
    ]
    if r != axis or c != axis:
        raise ValueError("register blocks do not partition the output")


_PACK = """
    for (int t = 0; t < NR; t += 4)
      for (int k = 0; k < N; k += 4) {
        const double *p = B + (j+t)*N + k;
        __m256d a = _mm256_loadu_pd(p), b = _mm256_loadu_pd(p+N);
        __m256d c = _mm256_loadu_pd(p+2*N), d = _mm256_loadu_pd(p+3*N);
        __m256d ac = _mm256_unpacklo_pd(a,b), bd = _mm256_unpackhi_pd(a,b);
        __m256d eg = _mm256_unpacklo_pd(c,d), fh = _mm256_unpackhi_pd(c,d);
        double *q = P + k*NR + t;
        _mm256_storeu_pd(q,      _mm256_permute2f128_pd(ac,eg,0x20));
        _mm256_storeu_pd(q+NR,   _mm256_permute2f128_pd(bd,fh,0x20));
        _mm256_storeu_pd(q+2*NR, _mm256_permute2f128_pd(ac,eg,0x31));
        _mm256_storeu_pd(q+3*NR, _mm256_permute2f128_pd(bd,fh,0x31));
      }
"""


def _pass(n, rows, cols, lanes, unroll, packed, first):
    left, dest = ("U", "V") if first else ("A", "Y")
    right = "P + k*NR" if first else ("Q + k*NR" if packed else "V + k*N + j")
    op = f"_mm{64 * lanes}"
    vec = f"__m{64 * lanes}d"
    parts = []
    for start, stop, height in _blocks(n, rows):
        offsets = range(0, cols, lanes)
        cells = list(product(range(height), offsets))
        parts.append(f"    for (int i = {start}; i < {stop}; i += {height}) {{")
        for r, c in cells:
            parts.append(f"      {vec} z{r}_{c} = {op}_setzero_pd();")
        parts.append(f"      #pragma GCC unroll {unroll}")
        parts.append("      for (int k = 0; k < N; ++k) {")
        for c in offsets:
            parts.append(f"        {vec} b{c} = {op}_loadu_pd({right} + {c});")
        for r in range(height):
            parts.append(f"        {vec} a{r} = {op}_set1_pd({left}[(i+{r})*N+k]);")
            for c in offsets:
                z = f"z{r}_{c}"
                parts.append(f"        {z} = {op}_fmadd_pd(a{r}, b{c}, {z});")
        parts.append("      }")
        for r, c in cells:
            address = f"{dest} + (i+{r})*N + j + {c}"
            parts.append(f"      {op}_storeu_pd({address}, z{r}_{c});")
            if first and packed:
                parts.append(f"      {op}_storeu_pd(Q + (i+{r})*NR + {c}, z{r}_{c});")
        parts.append("    }")
    return "\n".join(parts)


def _body(n, shape, lanes, unroll, packed):
    rows, cols = shape
    _check(n, rows, cols, lanes)
    args = n, rows, cols, lanes, unroll, packed
    return f"""
  enum {{ NR = {cols} }};
  _Alignas(64) double P[N*NR]{", Q[N*NR]" if packed else ""};
  for (int j = 0; j < N; j += NR) {{
{_PACK}
{_pass(*args, first=True)}
{_pass(*args, first=False)}
  }}
"""


def _source(n, wide, narrow, unroll, packed):
    return f"""
#if defined(__FAST_MATH__)
#error These schedules require compilation without fast-math.
#endif
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif
void run(const double *restrict A, const double *restrict U, const double *restrict B,
         double *restrict V, double *restrict Y) {{
  enum {{ N = {n} }};
#if defined(__AVX512F__)
{_body(n, wide, 8, unroll, packed)}
#elif defined(__AVX2__) && defined(__FMA__)
{_body(n, narrow, 4, unroll, packed)}
#else
  for (int j = 0; j < N; ++j) {{
    for (int r = 0; r < N; ++r) {{
      double v = 0;
      for (int s = 0; s < N; ++s) v += U[r*N+s] * B[j*N+s];
      V[r*N+j] = v;
    }}
    for (int i = 0; i < N; ++i) {{
      double y = 0;
      for (int r = 0; r < N; ++r) y += A[i*N+r] * V[r*N+j];
      Y[i*N+j] = y;
    }}
  }}
#endif
}}
"""


def variants(n):
    """Yield (name, source) pairs. Tile names list AVX-512 then AVX2 shapes.

    GCC selects the instruction set at build time. On machines without
    either instruction set all variants fall back to the same scalar loops.
    """
    if type(n) is not int or n not in (8, 16, 32, 64, 128, 256):
        raise ValueError("expected a power of two from 8 to 256")
    standard = (8, min(n, 16))
    plans = [
        (standard, (4, 8), 1, False),
        (standard, (6, 8), 2, False),
        ((6 if n == 8 else 12, min(n, 16)), (6, 8), 1, False),
        ((4, min(n, 32)), (2, min(n, 16)), min(n, 4), False),
        (standard, (4, 8), n if n <= 16 else 4, False),
    ]
    if n >= 32:
        plans.append((standard, (6, 8), 2, True))
    for wide, narrow, unroll, packed in plans:
        name = f"micro-{wide[0]}x{wide[1]}-{narrow[0]}x{narrow[1]}-u{unroll}" + (
            "-packV" if packed else ""
        )
        yield name, _source(n, wide, narrow, unroll, packed)
