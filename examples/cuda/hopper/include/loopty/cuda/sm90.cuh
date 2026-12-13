// loopty's collectives on sm_90a, each a forced-inline function over CuTe.
//
// A collective is called by every thread of its group (here a warpgroup of
// 128 threads) at the same point, with the addresses of its tiles. Each
// function's meaning is that of the CuTe primitive it calls; loopty assumes
// it, names it with the CUTLASS version, and tests it on the device.
//
// Build with -arch=sm_90a and CUTLASS's include/ on the include path.
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/mma_sm90.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>

namespace loopty {
namespace sm90 {

// The shared layout of a 128 x 64 BF16 operand tile: CuTe's K-major
// interleaved (unswizzled) GMMA atom of 8 x 8 elements, tiled column-major.
// Element (m, k) is at (m % 8) 8 + k % 8 + 64 (m / 8) + 1024 (k / 8), which
// in 16-byte units (8 elements) is m + 128 (k / 8): the tile is the array
// a[k / 8][m] of uint4.
using TileLayoutK128x64 = decltype(cute::tile_to_shape(
    cute::GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
    cute::Shape<cute::_128, cute::_64>{}));

using MmaAtom64x128 =
    cute::SM90_64x128x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>;

// After a thread's ordinary stores to a shared tile and before a warpgroup
// MMA (an async-proxy read) reads it: fence.proxy.async.shared::cta.
// Every writer runs it; a block barrier follows.
__device__ __forceinline__ void fence_shared_to_async()
{
  cutlass::arch::fence_view_async_shared();
}

// acc += a b^T on warpgroup wg's 64 x 128 tile, BF16 in, FP32 accumulated.
//   acc: this thread's 64 registers of the 64 x 128 accumulator;
//   sa:  the block's 128 x 64 tile of A in TileLayoutK128x64 (8 x 128 uint4);
//   sb:  the block's 128 x 64 tile of B, the same layout;
//   wg:  the warpgroup (threadIdx.x / 128), whose rows 64 wg .. 64 wg + 63
//        of A it multiplies.
// Four k-blocks of 16; complete (wgmma.wait_group 0) when it returns.
__device__ __forceinline__ void
mma_bf16_64x128(float* acc, uint4 const* sa, uint4 const* sb, int wg)
{
  using namespace cute;
  Tensor A = make_tensor(make_smem_ptr(reinterpret_cast<bfloat16_t const*>(sa)),
                         TileLayoutK128x64{});
  Tensor B = make_tensor(make_smem_ptr(reinterpret_cast<bfloat16_t const*>(sb)),
                         TileLayoutK128x64{});
  Tensor Aw = local_tile(A, Shape<_64, _64>{}, make_coord(wg, 0));
  TiledMMA mma = make_tiled_mma(MmaAtom64x128{});
  ThrMMA thr = mma.get_slice(threadIdx.x % 128);
  Tensor tCrA = thr.make_fragment_A(thr.partition_A(Aw));   // (MMA, 1, 4)
  Tensor tCrB = thr.make_fragment_B(thr.partition_B(B));    // (MMA, 1, 4)
  Tensor tCrC = make_tensor(make_rmem_ptr(acc),
                            partition_fragment_C(mma, Shape<_64, _128>{}).layout());
  warpgroup_fence_operand(tCrC);
  warpgroup_arrive();
  cute::gemm(mma, tCrA, tCrB, tCrC);
  warpgroup_commit_batch();
  warpgroup_wait<0>();
  warpgroup_fence_operand(tCrC);
}

// For the fragment probe: the (row, col) of the block's 128 x 128 tile that
// register r of this thread holds after mma_bf16_64x128, as CuTe partitions
// it, written to rows[r] and cols[r] for r in 0..63.
__device__ __forceinline__ void
mma_bf16_64x128_fragment(int* rows, int* cols, int wg)
{
  using namespace cute;
  TiledMMA mma = make_tiled_mma(MmaAtom64x128{});
  ThrMMA thr = mma.get_slice(threadIdx.x % 128);
  Tensor coords = thr.partition_C(make_identity_tensor(Shape<_64, _128>{}));
  auto layout = partition_fragment_C(mma, Shape<_64, _128>{}).layout();
  CUTE_UNROLL
  for (int i = 0; i < size(coords); ++i) {
    int r = layout(i);
    rows[r] = 64 * wg + int(get<0>(coords(i)));
    cols[r] = int(get<1>(coords(i)));
  }
}

}  // namespace sm90
}  // namespace loopty
