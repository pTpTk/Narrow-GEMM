#pragma once
#include <algorithm>
#include <vector>

// The caller supplies CUDA types, CUDA_CHECK and narrow::Launch. Keeping the
// scheduling code here lets a CPU CUDA model test the actual measurement path.
namespace narrow {

struct Timing { double median_us, min_us; };

template <class Options, class CacheFlush>
inline Timing measure(const Launch& run, cudaStream_t stream, const Options& o,
                      const CacheFlush& cache) {
  // Allocation, warmup, eviction and capture are outside each timed interval.
  for (int i = 0; i < o.warmup; ++i) {
    cache.flush(stream);
    run();
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<cudaEvent_t> starts(o.iterations), stops(o.iterations);
  for (int i = 0; i < o.iterations; ++i) {
    CUDA_CHECK(cudaEventCreate(&starts[i]));
    CUDA_CHECK(cudaEventCreate(&stops[i]));
  }
  auto enqueue_timed = [&] {
    // External event records become real timestamp nodes during graph
    // capture. A flush before only the whole graph would leave later GEMMs hot.
    const unsigned flags = o.timing == "graph" ? cudaEventRecordExternal : cudaEventRecordDefault;
    for (int i = 0; i < o.iterations; ++i) {
      cache.flush(stream);
      CUDA_CHECK(cudaEventRecordWithFlags(starts[i], stream, flags));
      run();  // Includes split-K reduction when required.
      CUDA_CHECK(cudaEventRecordWithFlags(stops[i], stream, flags));
    }
  };

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  if (o.timing == "graph") {
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    enqueue_timed();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    // First replay / graph upload is untimed, with the same eviction policy.
    CUDA_CHECK(cudaGraphLaunch(executable, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  std::vector<double> times;
  for (int sample = 0; sample < o.samples; ++sample) {
    if (executable) CUDA_CHECK(cudaGraphLaunch(executable, stream));
    else enqueue_timed();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double total_us = 0.;
    for (int i = 0; i < o.iterations; ++i) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, starts[i], stops[i]));
      total_us += ms * 1000.;
    }
    times.push_back(total_us / o.iterations);
  }
  if (executable) CUDA_CHECK(cudaGraphExecDestroy(executable));
  if (graph) CUDA_CHECK(cudaGraphDestroy(graph));
  for (int i = 0; i < o.iterations; ++i) {
    CUDA_CHECK(cudaEventDestroy(starts[i]));
    CUDA_CHECK(cudaEventDestroy(stops[i]));
  }
  std::sort(times.begin(), times.end());
  const size_t middle = times.size() / 2;
  return {(times[(times.size() - 1) / 2] + times[middle]) / 2., times.front()};
}

}  // namespace narrow
