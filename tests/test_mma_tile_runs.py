"""The program that ``mma_tile`` writes, run on the host against its kernel (#887).

No device is needed. The emitted CUDA is compiled as C++ with small stand-ins for the
functions of ``mma.h``, which say what each computes, and 32 threads for a warp. It
checks which numbers are read, added and stored, not the hardware.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from loopty import Arr, IllegalCast, Real, Schedule, dims, emit_code, kernel, reduce_sum
from loopty.backends.cuda.build import build_cubin
from loopty.backends.cuda.executor import CudaKernel

m, n, k = dims("m n k")
f16, f32, f64 = np.float16, np.float32, np.float64

CUDA = r"""
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#define __CUDA_ARCH__ 900
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(x)
struct int3 { int x, y, z; };
struct float4 { float x, y, z, w; };
struct double2 { double x, y; };
struct uint4 { unsigned x, y, z, w; };
static thread_local int3 blockIdx, threadIdx;
static std::barrier warp(32);
static void __syncwarp() { warp.arrive_and_wait(); }
typedef _Float16 half, __half;
struct __nv_bfloat16 { uint16_t bits; };
static half __float2half_rn(float x) { return (half) x; }
static __nv_bfloat16 __float2bfloat16(float x)
{ uint32_t u; std::memcpy(&u, &x, 4); return {(uint16_t) (u >> 16)}; }
static double wide(double x) { return x; }
static double wide(half x) { return x; }
static double wide(__nv_bfloat16 x)
{ uint32_t u = (uint32_t) x.bits << 16; float f; std::memcpy(&f, &u, 4); return f; }
namespace nvcuda { namespace wmma {
struct matrix_a {}; struct matrix_b {}; struct accumulator {};
struct row_major {}; struct col_major {};
enum { mem_row_major };
template <class Use, int M, int N, int K, class T, class L = row_major>
struct fragment {
  static constexpr int R = std::is_same_v<Use, matrix_b> ? K : M;
  static constexpr int C = std::is_same_v<Use, matrix_a> ? K : N;
  T at[R][C];
};
template <class U, int M, int N, int K, class T, class L>
void fill_fragment(fragment<U, M, N, K, T, L> &f, T x)
{ for (auto &row : f.at) for (auto &e : row) e = x; }
template <class U, int M, int N, int K, class T, class L>
void load_matrix_sync(fragment<U, M, N, K, T, L> &f, const T *p, int ld, int = 0)
{
  __syncwarp();
  for (int r = 0; r < f.R; ++r) for (int c = 0; c < f.C; ++c)
    f.at[r][c] = std::is_same_v<L, col_major> ? p[c * ld + r] : p[r * ld + c];
}
template <int M, int N, int K, class T, class S, class LA, class LB>
void mma_sync(fragment<accumulator, M, N, K, S> &d,
              const fragment<matrix_a, M, N, K, T, LA> &a,
              const fragment<matrix_b, M, N, K, T, LB> &b,
              const fragment<accumulator, M, N, K, S> &c)
{
  __syncwarp();
  for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
    S sum = c.at[i][j];
    for (int r = 0; r < K; ++r) sum += (S) (wide(a.at[i][r]) * wide(b.at[r][j]));
    d.at[i][j] = sum;
  }
}
template <int M, int N, int K, class S>
void store_matrix_sync(S *p, const fragment<accumulator, M, N, K, S> &f, int ld, int)
{
  __syncwarp();
  if (threadIdx.x == 0)
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) p[i * ld + j] = f.at[i][j];
  __syncwarp();
}
} }
"""

LAUNCH = """
extern "C" void launch(int gx, int gy, int gz, {params})
{{
  for (int z = 0; z < gz; ++z) for (int y = 0; y < gy; ++y) for (int x = 0; x < gx; ++x)
  {{
    std::vector<std::thread> warp_threads;
    for (int lane = 0; lane < 32; ++lane)
      warp_threads.emplace_back([=] {{
        blockIdx = {{x, y, z}}; threadIdx = {{lane, 0, 0}};
        {f}({names});
      }});
    for (auto &t : warp_threads) t.join();
  }}
}}
"""


def _product(factor, out, trans_b=False, batch=False):
    if batch:
        t = dims("t")

        @kernel
        def f(a: Arr[t, m, k, factor], b: Arr[t, k, n, factor], c: Arr[t, m, n, out]):
            for z, i, j in c.dom:
                c[z, i, j] = reduce_sum(a[z, i, r] * b[z, r, j] for r in a.dom[z, i])
    elif trans_b:

        @kernel
        def f(a: Arr[m, k, factor], b: Arr[n, k, factor], c: Arr[m, n, out]):
            for i, j in c.dom:
                c[i, j] = reduce_sum(a[i, r] * b[j, r] for r in a.dom[i])
    else:

        @kernel
        def f(a: Arr[m, k, factor], b: Arr[k, n, factor], c: Arr[m, n, out]):
            for i, j in c.dom:
                c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])

    return f


@kernel
def widened(a: Arr[m, k, f16], b: Arr[k, n, f16], c: Arr[m, n, f32]):
    for i, j in c.dom:
        c[i, j] = reduce_sum(
            (np.float32(0) + a[i, r]) * (np.float32(0) + b[r, j]) for r in a.dom[i]
        )


def _tiled(knl, dtype, trans_b=False) -> Schedule:
    s = Schedule(knl, target="cuda:sm_90a")
    for size in (knl.m, knl.n, knl.k):
        s = s.assume(size % 16 == 0)
    return s.mma_tile(knl.c, dtype=dtype, trans_b=trans_b)


CASES = {
    "float16": (_product(f16, f32), "float16", False),
    "float16, widened": (widened, "float16", False),
    "float16, trans_b": (_product(f16, f32, True), "float16", True),
    "float32 to float16": (_product(f32, f32), "float16", False),
    "float32 to float16, trans_b": (_product(f32, f32, True), "float16", True),
    "float32 to bfloat16": (_product(f32, f32), "bfloat16", False),
    "float64": (_product(f64, f64), "float64", False),
    "float64, trans_b": (_product(f64, f64, True), "float64", True),
    "float64, batch": (_product(f64, f64, batch=True), "float64", False),
}


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("case", CASES)
def test_the_program_computes_the_kernel_also_at_size_zero(case, tmp_path) -> None:
    knl, dtype, trans_b = CASES[case]
    code = emit_code(_tiled(knl, dtype, trans_b))
    # cp.async is PTX; its fallback in the same text copies the same 16 bytes
    code = re.sub(r"#if [^\n]*(?=\n[^\n]*_loopty_cp_async_cg_16\()", "#if 0", code)
    code = re.sub(r"#include <(mma|cuda_\w+)\.h>", "", code)
    params = re.search(rf"__global__.*?\b{knl.__name__}\((.*?)\)\n", code, re.S)[1]
    names = re.findall(r"(\w+)(?:,|$)", params)
    source = tmp_path / "f.cpp"
    source.write_text(
        CUDA + code + LAUNCH.format(
            f=knl.__name__, params=params, names=", ".join(names)
        )
    )
    library = tmp_path / "f.so"
    subprocess.run(
        ["g++", "-std=c++20", "-O1", "-shared", "-fPIC", "-pthread", "-w",
         str(source), "-o", str(library)], check=True,
    )
    launch = ctypes.CDLL(str(library)).launch
    tile = 8 if dtype == "float64" else 16
    factor, out = (np.dtype(dict(knl.term.params)[x].dtype) for x in "ac")
    rng = np.random.default_rng(804)
    for sizes in ((16, 32, 48), (32, 16, 0), (0, 16, 16), (16, 0, 16), (0, 0, 0)):
        rows, cols, terms = sizes
        first = (3,) if "batch" in case else ()
        a = rng.integers(-3, 4, (*first, rows, terms)).astype(factor)
        b = rng.integers(-3, 4, (*first, terms, cols)).astype(factor)
        # small whole numbers, so that nothing rounds in any order
        want = (a.astype(f64) @ b.astype(f64)).astype(out)
        if trans_b:
            b = b.T.copy()
        c = np.full((*first, rows, cols), 7, out)
        given = {"m": rows, "n": cols, "k": terms, "t": 3, "a": a, "b": b, "c": c}
        launch(cols // tile, rows // tile, *(first or (1,)), *(
            given[name] if isinstance(given[name], int)
            else given[name].ctypes.data_as(ctypes.c_void_p) for name in names
        ))
        np.testing.assert_array_equal(c, want, err_msg=f"m, n, k = {sizes}")


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc, no device")
@pytest.mark.parametrize("case", CASES)
def test_nvcc_builds_the_program(case) -> None:
    try:
        build_cubin(emit_code(_tiled(*CASES[case])), arch="sm_90a")
    except RuntimeError as error:
        if "No such file" in str(error):
            pytest.skip("nvcc is here without the headers of CUDA")
        raise


@pytest.mark.parametrize("grid", [(0, 1, 1), (2, 0, 1), (2, 3, 1)])
def test_no_launch_where_there_is_no_tile(grid) -> None:
    """CUDA refuses a grid with a 0 in it, which is what m = 0 or n = 0 gives."""
    launched = []
    knl = object.__new__(CudaKernel)
    knl.name, knl.arguments = "f", ()
    stream = SimpleNamespace(handle=1)
    core = SimpleNamespace(
        LEGACY_DEFAULT_STREAM=stream, LaunchConfig=lambda **shape: shape,
        launch=lambda _stream, shape, *_: launched.append(shape["grid"]),
    )
    knl._kernel = lambda: (core, SimpleNamespace(device_id=0), None)
    knl.pack = lambda *_, **__: SimpleNamespace(sizes={}, values=())
    knl.launch_shape = lambda _sizes: (grid, (32, 1, 1))
    knl()
    assert launched == ([] if 0 in grid else [grid])


# {{{ what the ledger says of the rounding


def _said(schedule: Schedule) -> str:
    (fact,) = (f for f in schedule.facts() if f.kind == "exactness")
    return fact.statement


def test_the_ledger_says_how_the_roundings_differ() -> None:
    said = _said(_tiled(_product(f16, f32), "float16"))
    assert "rounds each product and each partial sum to float16" in said
    assert "adds the exact products in float32" in said
    said = _said(_tiled(_product(f32, f32), "bfloat16"))
    assert "factors are rounded to bfloat16" in said
    for only_the_order in (_tiled(_product(f64, f64), "float64"),
                           _tiled(widened, "float16")):
        assert _said(only_the_order).endswith("it adds in another order")


def test_a_sum_in_another_type_than_the_tile_is_refused() -> None:
    @kernel
    def f(a: Arr[m, k, f16], b: Arr[k, n, f16], c: Arr[m, n, f32]):
        for i, j in c.dom:
            c[i, j] = reduce_sum(
                (np.float64(0) + a[i, r]) * b[r, j] for r in a.dom[i]
            )

    with pytest.raises(IllegalCast, match="the kernel adds in float64, and a tile of"):
        _tiled(f, "float16")


def test_the_kernel_does_round_in_float16() -> None:
    """What the ledger says of the kernel: 5000 terms of 0.07 stop at 256."""
    a, b = np.full((1, 5000), 0.1, f16), np.full((5000, 1), 0.7, f16)
    c = np.zeros((1, 1), f32)
    _product(f16, f32)(a, b, c)
    assert c[0, 0] == 256.0
    assert abs((a.astype(f32) @ b.astype(f32))[0, 0] - 350.0) < 0.1


@pytest.mark.parametrize(
    ("factor", "out"), [(Real.exact, Real.exact), (f64, Real.exact)], ids=str
)
def test_an_exact_kernel_is_refused(factor, out) -> None:
    with pytest.raises(IllegalCast, match="c is exact, and the tile adds rounded"):
        _tiled(_product(factor, out), "float64")


# }}}
