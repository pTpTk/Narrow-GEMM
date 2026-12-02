#pragma once
#include "07_persistent.cuh"
#include "08_persistent_bm32.cuh"
#include "09_persistent_bm32_workspace.cuh"
#include "split_k_reduce.cuh"
#include <algorithm>

namespace narrow {

inline int persistent_tile_m(int kernel) {
  if (kernel == 7) return BM;
  if (kernel == 8) return PersistentBM32;
  if (kernel == 9) return PersistentBM32Workspace;
  throw UnsupportedConfiguration("persistent kernel must be 7, 8, or 9");
}

template <int BN, int Stages, int BatchK>
inline Launch prepare_persistent_variant(int kernel, CUtensorMap map_a, CUtensorMap map_b,
    float* c, float* partial, int split, int workers_per_sm, cudaStream_t stream) {
  const int tile_m = persistent_tile_m(kernel);
  float* target = split == 1 ? c : partial;
  int device = 0;
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  constexpr size_t bytes = sizeof(HopperStorage<BN, Stages, BatchK>);
  if (bytes > size_t(properties.sharedMemPerBlockOptin))
    throw UnsupportedConfiguration("shared-memory requirement exceeds this device's per-CTA limit");
  int resident = 0;
  if (kernel == 7) resident = configure_tma_persistent<BN, Stages, BatchK>();
  else if (kernel == 8) resident = configure_tma_persistent_bm32<BN, Stages, BatchK>();
  else resident = configure_tma_persistent_bm32_workspace<BN, Stages, BatchK>();
  const int cap = workers_per_sm ? std::min(workers_per_sm, resident) : resident;
  if (cap < 1) throw UnsupportedConfiguration("no resident CTA for this configuration");
  const int jobs = (M / tile_m) * (N / BN) * split;
  const int workers = std::min(jobs, properties.multiProcessorCount * cap);
  std::fprintf(stderr,
      "kernel=%d BM=%d WGMMA_M=64 BN=%d jobs=%d workers=%d resident_ctas_per_sm=%d "
      "effective_cta_cap=%d tile_k=%d stages=%d shared_bytes=%zu\n",
      kernel, tile_m, BN, jobs, workers, resident, cap, HopperBK * BatchK, Stages, bytes);
  return [=] {
    if (kernel == 7)
      launch_tma_persistent<BN, Stages, BatchK>(map_a, map_b, target, split, workers, stream);
    else if (kernel == 8)
      launch_tma_persistent_bm32<BN, Stages, BatchK>(map_a, map_b, target, split, workers, stream);
    else
      launch_tma_persistent_bm32_workspace<BN, Stages, BatchK>(map_a, map_b, target, split, workers, stream);
    if (split > 1) launch_reduce(partial, c, split, stream);
  };
}

template <int BN>
inline Launch prepare_persistent(int kernel, const bf16* a, const bf16* b, float* c,
    float* partial, int split, int stages, int batch_k, int workers_per_sm, cudaStream_t stream) {
  if (split < 1 || (batch_k != 1 && batch_k != 2) || K % split != 0 ||
      K / split < HopperBK * batch_k || (K / split) % (HopperBK * batch_k) != 0)
    throw UnsupportedConfiguration("each split must contain whole 64*batch-k groups");
  const CUtensorMap map_a = encode_tensor_map(a, M, persistent_tile_m(kernel));
  const CUtensorMap map_b = encode_tensor_map(b, N, BN);
  if (stages == 2 && batch_k == 1)
    return prepare_persistent_variant<BN, 2, 1>(kernel, map_a, map_b, c, partial, split, workers_per_sm, stream);
  if (stages == 2 && batch_k == 2)
    return prepare_persistent_variant<BN, 2, 2>(kernel, map_a, map_b, c, partial, split, workers_per_sm, stream);
  if (stages == 4 && batch_k == 1)
    return prepare_persistent_variant<BN, 4, 1>(kernel, map_a, map_b, c, partial, split, workers_per_sm, stream);
  if (stages == 4 && batch_k == 2)
    return prepare_persistent_variant<BN, 4, 2>(kernel, map_a, map_b, c, partial, split, workers_per_sm, stream);
  throw UnsupportedConfiguration("persistent kernels support stages=2/4 and batch-k=1/2");
}

}  // namespace narrow
