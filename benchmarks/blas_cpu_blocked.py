"""Fixed-size, cache-blocked two-pass FP64 schedules. Compile with -O3 -march=native.

Each column panel of V = U B^T is independent. In the streamed plan, finish
just its rows r:r+KC, then add A[:,r:r+KC] times those rows to the matching
panel of Y before advancing r. The full-panel plan completes all rows first
and amortizes packing B across more rows. Both write V and Y from scratch.
Packing of B, V and optionally left microtiles happens inside each call.

The two_passes identity covers real arithmetic. These manual C schedules
are outside Loopty's proof checks. They preserve ascending reduction order
across K blocks but explicitly round each FP64 FMA once. Caller supplies
five disjoint C-order double[n,n] buffers. Panel tails use scalar cleanup or
a padded private tile.
"""

from __future__ import annotations


def _tile(rows, lanes, vectors=2):
    """Emit vector accumulators per row, including shorter final tiles."""
    op = f"_mm{64 * lanes}"
    vec = f"__m{64 * lanes}d"
    cols = vectors * lanes
    lines = [f"enum {{ MR={rows}, NR={cols} }};"]
    lines.append(
        """static inline void tile(const double *restrict X,
        const double *restrict P, double *restrict C, int first, int depth,
        int height, int stride) {"""
    )
    for r in range(rows):
        for c in range(0, cols, lanes):
            lines.append(
                f"  {vec} z{r}_{c} = first || {r} >= height ? {op}_setzero_pd()"
                f" : {op}_loadu_pd(C+{r}*stride+{c});"
            )
    lines.extend(["  #pragma GCC unroll 2", "  for(int k=0;k<depth;++k) {"])
    for c in range(0, cols, lanes):
        lines.append(f"    {vec} b{c} = {op}_loadu_pd(P+k*NR+{c});")
    for r in range(rows):
        lines.append(
            f"    {vec} a{r} = {op}_set1_pd(PACK ? X[k*MR+{r}]"
            f" : ({r}<height ? X[{r}*N+k] : 0.0));"
        )
        for c in range(0, cols, lanes):
            z = f"z{r}_{c}"
            lines.append(f"    {z} = {op}_fmadd_pd(a{r}, b{c}, {z});")
    lines.append("  }")
    for r in range(rows):
        for c in range(0, cols, lanes):
            lines.append(
                f"  if ({r}<height) {op}_storeu_pd(C+{r}*stride+{c}, z{r}_{c});"
            )
    lines.append("}")
    return "\n".join(lines)


_BODY = """
static inline int smaller(int a,int b) { return a<b ? a:b; }

// Update C[0:rows,0:width] with the next depth terms of this pass.
// R points at the origin of the current tile, in its original layout.
static inline void update(const double *restrict L, const double *restrict R,
      double *restrict C, int rows, int width, int depth, int transpose, int first) {
  int end = width - width%NR;
  _Alignas(64) double P[NC*KC], X[MR*KC];
  for (int j=0;j<end;j+=NR) {
    double *p = P+j*KC;
    for (int k=0;k<depth;++k) {
      #pragma GCC unroll 16
      for (int x=0;x<NR;++x)
        p[k*NR+x] = transpose ? R[(j+x)*N+k] : R[k*N+j+x];
    }
  }
  // Padding belongs to private storage. Never load or store past a matrix row.
  if (PAD && width>end)
    for (int k=0;k<depth;++k)
      for (int x=0;x<NR;++x)
        P[end*KC+k*NR+x] = end+x>=width ? 0.0 :
            (transpose ? R[(end+x)*N+k] : R[k*N+end+x]);
  for (int i=0;i<rows;i+=MR) {
    int height=smaller(MR,rows-i);
    if (PACK) {
      for (int k=0;k<depth;++k) {
        #pragma GCC unroll 12
        for (int r=0;r<MR;++r)
          X[k*MR+r] = r<height ? L[(i+r)*N+k] : 0.0;
      }
    }
    for (int j=0;j<end;j+=NR)
      tile(PACK ? X : L+i*N,P+j*KC,C+i*N+j,first,depth,height,N);
    if (PAD && width>end) {
      _Alignas(64) double tmp[MR*NR] = {0};
      if (!first)
        for (int r=0;r<height;++r)
          for (int x=0;x<width-end;++x)
            tmp[r*NR+x] = C[(i+r)*N+end+x];
      tile(PACK ? X : L+i*N,P+end*KC,tmp,first,depth,height,NR);
      for (int r=0;r<height;++r)
        for (int x=0;x<width-end;++x)
          C[(i+r)*N+end+x] = tmp[r*NR+x];
    }
  }
  if (PAD) return;
  for (int i=0;i<rows;++i)
    for (int j=end;j<width;++j) {
      double z=first ? 0.0 : C[i*N+j];
      for (int k=0;k<depth;++k)
        z += L[i*N+k] * (transpose ? R[j*N+k] : R[k*N+j]);
      C[i*N+j]=z;
    }
}

void run(const double *restrict A,const double *restrict U,const double *restrict B,
         double *restrict V,double *restrict Y) {
  for (int j=0;j<N;j+=NC) {
    int width=smaller(NC,N-j);
    for (int r=0;r<N;r+=RETAIN) {
      int rows=smaller(RETAIN,N-r);
      for (int s=0;s<N;s+=KC)
        update(U+r*N+s,B+j*N+s,V+r*N+j,rows,width,smaller(KC,N-s),1,s==0);
      for (int k=r;k<r+rows;k+=KC)
        update(A+k,V+k*N+j,Y+j,N,width,smaller(KC,r+rows-k),0,k==0);
    }
  }
}
"""


def _source(n, kc, nc, streamed, packed, tall, pad=False, vectors=2):
    if not (0 < n <= 4096 and 0 < kc <= 256 and 0 < nc <= 256 and nc % 16 == 0):
        raise ValueError("invalid matrix or panel bounds")
    if vectors not in (2, 3) or nc % (8 * vectors):
        raise ValueError("panel must contain complete vector tiles")
    return f"""
#ifdef __FAST_MATH__
#error Requires FP64 without fast-math
#endif
enum {{ N={n}, KC={kc}, NC={nc}, RETAIN={kc if streamed else n}, PACK={int(packed)} }};
#if defined(__AVX512F__)
#include <immintrin.h>
{_tile(12 if tall else 8, 8, vectors)}
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
{_tile(6 if tall else 4, 4, vectors)}
#else
// Let the scalar remainder loop handle the entire panel.
enum {{ MR=1, NR=NC+1 }};
#define tile(...) ((void)0)
#endif
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
enum {{ PAD={int(pad)} }};
#else
enum {{ PAD=0 }};
#endif
{_BODY}
"""


def variants(n):
    """Yield (name, C source) for square sizes from 8 to 4096 inclusive."""
    if type(n) is not int or not 8 <= n <= 4096:
        return
    for kc, nc, streamed, packed, tall in (
        (64, 64, True, False, False),
        (128, 128, True, True, True),
        (128, 128, False, False, True),
        (128, 256, False, True, True),
    ):
        mode = "stream" if streamed else "full"
        name = f"panel-{mode}-{kc}x{nc}" + ("-pack" if packed else "")
        yield name, _source(n, kc, nc, streamed, packed, tall)
    if n % 16:
        yield (
            "panel-full-128x128-pad",
            _source(n, 128, 128, False, False, True, pad=True),
        )

    if n >= 128:
        yield (
            "panel-full-128x192-v3",
            _source(n, 128, 192, False, False, False, pad=True, vectors=3),
        )
        yield "panel-full-256x128", _source(n, 256, 128, False, False, True, pad=True)
