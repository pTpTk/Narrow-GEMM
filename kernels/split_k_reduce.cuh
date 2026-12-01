#pragma once
#include "common.cuh"

namespace narrow {

// Common FP32 reduction used after any uniform split-K GEMM.
__global__ void reduce_split_k(const float* partial, float* c, int split) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.f;
  for (int s = 0; s < split; ++s) sum += partial[size_t(s) * ElementsC + i];
  c[i] = sum;
}

inline void launch_reduce(const float* partial, float* c, int split,
                          cudaStream_t stream) {
  reduce_split_k<<<ElementsC / 256, 256, 0, stream>>>(partial, c, split);
}

}  // namespace narrow
