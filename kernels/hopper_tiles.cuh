#pragma once
#include "wgmma.cuh"

namespace narrow {

// One group is BatchK independent 64-wide TMA boxes. A single transaction
// barrier tracks their combined bytes; the hardware swizzle box stays 128B.
template <int BN, int Stages, int BatchK>
__device__ __forceinline__ void load_tma_batch(
    HopperStorage<BN, Stages, BatchK>& smem, int slot,
    const CUtensorMap* map_a, const CUtensorMap* map_b, int k, int n) {
  barrier_expect(&smem.full[slot], BatchK * (BM + BN) * HopperBK * sizeof(bf16));
  #pragma unroll
  for (int b = 0; b < BatchK; ++b) {
    tma_load_2d(smem.a[slot] + b * BM * HopperBK, map_a,
                k + b * HopperBK, 0, &smem.full[slot]);
    tma_load_2d(smem.b[slot] + b * BN * HopperBK, map_b,
                k + b * HopperBK, n, &smem.full[slot]);
  }
}

}  // namespace narrow
