#pragma once
#include "common.cuh"
#include <algorithm>

namespace narrow {

// Read a disjoint buffer through L1/L2, with enough CTAs to cover the device.
// Explicit cached loads and an observable checksum prevent dead-load removal.
__global__ void evict_benchmark_cache(const uint4* data, size_t count,
                                     unsigned* checksums) {
  const size_t thread = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  unsigned sum = unsigned(thread);
  for (size_t i = thread; i < count; i += stride) {
    unsigned a, b, c, d;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(data + i) : "memory");
    sum ^= a ^ b ^ c ^ d;
  }
  checksums[thread] = sum;
}

class BenchmarkCacheFlush {
  static constexpr int Threads = 256;
  size_t bytes_;
  int blocks_;
  DeviceBuffer<uint4> buffer_;
  DeviceBuffer<unsigned> checksums_;

 public:
  BenchmarkCacheFlush(bool enabled, size_t l2_bytes, int sms, cudaStream_t stream)
      : bytes_(enabled ? (std::max(size_t(32) << 20, 4 * l2_bytes) + 127) / 128 * 128 : 0),
        blocks_(std::max(1, sms * 8)), buffer_(bytes_ / sizeof(uint4)),
        checksums_(enabled ? size_t(blocks_) * Threads : 0) {
    if (enabled && !l2_bytes)
      throw std::runtime_error("cannot size cache eviction: device reports zero L2 capacity");
    if (bytes_)
      CUDA_CHECK(cudaMemsetAsync(buffer_.data, 0, bytes_, stream));
  }

  size_t bytes() const { return bytes_; }

  void flush(cudaStream_t stream) const {
    if (bytes_)
      evict_benchmark_cache<<<blocks_, Threads, 0, stream>>>(
          buffer_.data, bytes_ / sizeof(uint4), checksums_.data);
  }
};

}  // namespace narrow
