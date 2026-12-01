#pragma once
#include "hopper_tiles.cuh"

namespace narrow {

// STAGE 7 — changes from stage 6:
// Retain the producer warp, buffered 2D TMA and drain-per-group WGMMA. Bound
// the grid by queried device occupancy, then let each CTA process more jobs.
// CHANGE: job += gridDim.x, with monotonically increasing ticks across jobs;
// resetting tick/phase at a job boundary would let a reused slot look ready.
template <int BN, int Stages, int BatchK>
__global__ __launch_bounds__(160) void tma_persistent_gemm(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b, float* out, int split) {
  static_assert(Stages == 2 || Stages == 4);
  static_assert(BatchK == 1 || BatchK == 2);
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& smem = *reinterpret_cast<HopperStorage<BN, Stages, BatchK>*>(storage);
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int s = 0; s < Stages; ++s) {
      barrier_init(&smem.full[s], 1);
      barrier_init(&smem.empty[s], 4);  // One release per consumer warp.
    }
    barrier_init_fence();
  }
  __syncthreads();
  const int jobs = (N / BN) * split;
  const int steps = (K / split) / (HopperBK * BatchK);

  if (threadIdx.x >= 128) {
    if (threadIdx.x == 128) {
      int tick = 0;
      for (int job = blockIdx.x; job < jobs; job += int(gridDim.x)) {
        const int n = (job % (N / BN)) * BN;
        const int first = (job / (N / BN)) * (K / split);
        for (int step = 0; step < steps; ++step, ++tick) {
          const int slot = tick & (Stages - 1);
          if (tick >= Stages)
            barrier_wait(&smem.empty[slot], ((tick / Stages) - 1) & 1);
          load_tma_batch(smem, slot, &map_a, &map_b,
                         first + step * HopperBK * BatchK, n);
        }
      }
    }
  } else {
    SteadyWgmmaAccumulators<BN> acc;
    int tick = 0;
    for (int job = blockIdx.x; job < jobs; job += int(gridDim.x)) {
      acc.clear();  // Outside every asynchronous WGMMA group.
      for (int step = 0; step < steps; ++step, ++tick) {
        const int slot = tick & (Stages - 1);
        barrier_wait(&smem.full[slot], (tick / Stages) & 1);
        acc.begin();
        #pragma unroll
        for (int atom = 0; atom < BatchK; ++atom)
          acc.issue(smem.a[slot] + atom * BM * HopperBK,
                    smem.b[slot] + atom * BN * HopperBK);
        acc.finish();  // wait_group 0: all operand reads have completed.
        // Each warp releases only after all its lanes finish the MMA wait.
        if ((threadIdx.x & 31) == 0) barrier_arrive(&smem.empty[slot]);
      }
      const int n = (job % (N / BN)) * BN, slice = job / (N / BN);
      acc.store(out + size_t(slice) * ElementsC + n);
    }
  }
  __syncthreads();
}

template <int BN, int Stages, int BatchK>
inline int configure_tma_persistent() {
  constexpr size_t bytes = sizeof(HopperStorage<BN, Stages, BatchK>);
  CUDA_CHECK(cudaFuncSetAttribute(tma_persistent_gemm<BN, Stages, BatchK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  // Inputs arrive through TMA rather than L1. Prefer shared capacity so the
  // occupancy calculation and worker grid can use several buffered CTAs.
  CUDA_CHECK(cudaFuncSetAttribute(tma_persistent_gemm<BN, Stages, BatchK>,
      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  int resident = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,
      tma_persistent_gemm<BN, Stages, BatchK>, 160, bytes));
  return resident;
}

template <int BN, int Stages, int BatchK>
inline void launch_tma_persistent(CUtensorMap a, CUtensorMap b, float* out,
                                int split, int workers, cudaStream_t stream) {
  tma_persistent_gemm<BN, Stages, BatchK><<<workers, 160,
      sizeof(HopperStorage<BN, Stages, BatchK>), stream>>>(a, b, out, split);
}

}  // namespace narrow
