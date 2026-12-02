#pragma once
#include "hopper_tiles.cuh"
#include "job_schedule.h"

namespace narrow {

constexpr int PersistentBM32Workspace = 32;
static_assert(M == 64 && BM == 64, "BM is the physical m64 WGMMA height");

// STAGE 9 — BM32 workspace: even workers traverse forwards, odd workers
// traverse their own job sequences backwards. Retain the stage-8 TMA/WGMMA pipeline.
// Changes from the stage-7 baseline:
// Schedule (M/32)*(N/BN)*split jobs, loading only 32 A rows per job. Retain
// physical m64 WGMMA operands and accumulators: rows 32..63 are zero padding,
// their arithmetic is intentionally wasted, and only rows 0..31 are stored.
// Each B weight tile is requested twice, once for each M half. This creates
// twice as many jobs, not shared-memory reuse between those two jobs.
template <int BN, int Stages, int BatchK>
__global__ __launch_bounds__(160) void tma_persistent_bm32_workspace_gemm(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b, float* out, int split) {
  static_assert(Stages == 2 || Stages == 4);
  static_assert(BatchK == 1 || BatchK == 2);
  constexpr int MTiles = M / PersistentBM32Workspace;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& smem = *reinterpret_cast<HopperStorage<BN, Stages, BatchK>*>(storage);

  // TMA writes only the first 32 rows of each physical 64-row A box. Initialize
  // the unused half once per CTA, for every slot and K atom. Whole rows stay
  // within their 128B swizzle region, so a contiguous zero fill is sufficient.
  constexpr int Padding = (BM - PersistentBM32Workspace) * HopperBK;
  for (int i = threadIdx.x; i < Stages * BatchK * Padding; i += 160) {
    const int slot = i / (BatchK * Padding);
    const int atom = (i / Padding) % BatchK;
    smem.a[slot][atom * BM * HopperBK + PersistentBM32Workspace * HopperBK + i % Padding] =
        __float2bfloat16_rn(0.f);
  }
  // Every writer publishes its generic shared stores to the async proxy
  // before the CTA rendezvous and before any consumer starts WGMMA.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int s = 0; s < Stages; ++s) {
      barrier_init(&smem.full[s], 1);
      barrier_init(&smem.empty[s], 4);
    }
    barrier_init_fence();
  }
  __syncthreads();
  const int jobs = MTiles * (N / BN) * split;
  const int steps = (K / split) / (HopperBK * BatchK);

  // Start each odd worker at the last job congruent to its worker ID.
  // jobs-gridDim.x+blockIdx.x can overlap even workers when the grid is odd.
  const BidirectionalJobSchedule order(int(blockIdx.x), int(gridDim.x), jobs);

  if (threadIdx.x == 128) {  // Producer leader issues every TMA transfer.
    int tick = 0;
    for (int job = order.first; order.valid(job); job += order.stride) {
      // Adjacent job IDs use the same B tile for the two M halves.
      const int m = (job % MTiles) * PersistentBM32Workspace;
      const int n = ((job / MTiles) % (N / BN)) * BN;
      const int first = (job / (MTiles * (N / BN))) * (K / split);
      for (int step = 0; step < steps; ++step, ++tick) {
        const int slot = tick & (Stages - 1);
        if (tick >= Stages)
          barrier_wait(&smem.empty[slot], ((tick / Stages) - 1) & 1);
        barrier_expect(&smem.full[slot],
            BatchK * (PersistentBM32Workspace + BN) * HopperBK * sizeof(bf16));
        #pragma unroll
        for (int atom = 0; atom < BatchK; ++atom) {
          const int k = first + (step * BatchK + atom) * HopperBK;
          tma_load_2d(smem.a[slot] + atom * BM * HopperBK,
                      &map_a, k, m, &smem.full[slot]);
          tma_load_2d(smem.b[slot] + atom * BN * HopperBK,
                      &map_b, k, n, &smem.full[slot]);
        }
      }
    }
  } else if (threadIdx.x < 128) {  // All four warps execute WGMMA.
    SteadyWgmmaAccumulators<BN> acc;
    int tick = 0;
    for (int job = order.first; order.valid(job); job += order.stride) {
      acc.clear();
      for (int step = 0; step < steps; ++step, ++tick) {
        const int slot = tick & (Stages - 1);
        barrier_wait(&smem.full[slot], (tick / Stages) & 1);
        acc.begin();
        #pragma unroll
        for (int atom = 0; atom < BatchK; ++atom)
          acc.issue(smem.a[slot] + atom * BM * HopperBK,
                    smem.b[slot] + atom * BN * HopperBK);
        acc.finish();
        // All four warps participate, including those whose output is dropped.
        if ((threadIdx.x & 31) == 0) barrier_arrive(&smem.empty[slot]);
      }
      const int m = (job % MTiles) * PersistentBM32Workspace;
      const int n = ((job / MTiles) % (N / BN)) * BN;
      const int slice = job / (MTiles * (N / BN));
      // Warps 0 and 1 own WGMMA rows 0..31. Warps 2 and 3 own padding.
      if (threadIdx.x < 64)
        acc.store(out + size_t(slice) * ElementsC + size_t(m) * N + n);
    }
  }
  __syncthreads();
}

template <int BN, int Stages, int BatchK>
inline int configure_tma_persistent_bm32_workspace() {
  constexpr size_t bytes = sizeof(HopperStorage<BN, Stages, BatchK>);
  CUDA_CHECK(cudaFuncSetAttribute(tma_persistent_bm32_workspace_gemm<BN, Stages, BatchK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  CUDA_CHECK(cudaFuncSetAttribute(tma_persistent_bm32_workspace_gemm<BN, Stages, BatchK>,
      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  int resident = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,
      tma_persistent_bm32_workspace_gemm<BN, Stages, BatchK>, 160, bytes));
  return resident;
}

template <int BN, int Stages, int BatchK>
inline void launch_tma_persistent_bm32_workspace(CUtensorMap a, CUtensorMap b, float* out,
                                     int split, int workers, cudaStream_t stream) {
  tma_persistent_bm32_workspace_gemm<BN, Stages, BatchK><<<workers, 160,
      sizeof(HopperStorage<BN, Stages, BatchK>), stream>>>(a, b, out, split);
}

}  // namespace narrow
