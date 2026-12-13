#pragma once

namespace warp {
__device__ __forceinline__ void exchange(float *item, int warp) {
    const int mask = warp == 0 ? 1 : 16;
    *item = __shfl_xor_sync(0xffffffffu, *item, mask);
}
}  // namespace warp
