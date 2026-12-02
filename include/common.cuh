#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>

namespace narrow {

// Shape-specialized problem: B is physically [N][K]. BM=64 is the physical WGMMA
// operand height; the BM32 variant schedules 32 useful rows per job.
#ifndef NARROW_N
#define NARROW_N 4096
#endif
#ifndef NARROW_K
#define NARROW_K 8192
#endif
constexpr int M = 64, N = NARROW_N, K = NARROW_K;
static_assert(N > 0 && N % 128 == 0 && K > 0 && K % 64 == 0);
#ifndef NARROW_WARP_BK
#define NARROW_WARP_BK 64
#endif
constexpr int BM = 64, BK = NARROW_WARP_BK, Threads = 128;
static_assert(BK == 32 || BK == 64 || BK == 128);
constexpr size_t ElementsC = size_t(M) * N;
using bf16 = __nv_bfloat16;
using Launch = std::function<void()>;

struct UnsupportedConfiguration : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline void cuda_check(cudaError_t status, const char* file, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s:%d: CUDA: %s\n", file, line,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}
#define CUDA_CHECK(call) ::narrow::cuda_check((call), __FILE__, __LINE__)

template <class T> struct DeviceBuffer {
  T* data = nullptr;
  explicit DeviceBuffer(size_t count) {
    if (count) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
  }
  ~DeviceBuffer() { if (data) cudaFree(data); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

}  // namespace narrow
