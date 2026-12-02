// CPU CUDA model: exercise the production timing code with a 100-us eviction
// and a 5-us complete GEMM, including a simulated split-K reduction.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using Operation = std::function<void()>;
struct Stream { bool capturing = false; std::vector<Operation> pending, captured; };
struct Event { double timestamp = -1.; };
struct Graph { std::vector<Operation> operations; };
using cudaStream_t = Stream*;
using cudaEvent_t = Event*;
using cudaGraph_t = Graph*;
using cudaGraphExec_t = Graph*;
constexpr int cudaStreamCaptureModeThreadLocal = 0;
constexpr unsigned cudaEventRecordDefault = 0, cudaEventRecordExternal = 1;
#define CUDA_CHECK(expression) do { const int status = (expression); assert(status == 0); } while (false)

static double gpu_time;
static bool cache_cold;
static int gemms, evictions;

static void enqueue(cudaStream_t stream, Operation operation) {
  (stream->capturing ? stream->captured : stream->pending).push_back(std::move(operation));
}
static int cudaGetLastError() { return 0; }
static int cudaStreamSynchronize(cudaStream_t stream) {
  assert(!stream->capturing);
  for (const auto& operation : stream->pending) operation();
  stream->pending.clear();
  return 0;
}
static int cudaEventCreate(cudaEvent_t* event) { *event = new Event; return 0; }
static int cudaEventDestroy(cudaEvent_t event) { delete event; return 0; }
static int cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned flags) {
  if (stream->capturing) assert(flags == cudaEventRecordExternal);
  enqueue(stream, [=] { event->timestamp = gpu_time; });
  return 0;
}
static int cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t stop) {
  assert(start->timestamp >= 0 && stop->timestamp >= start->timestamp);
  *ms = float((stop->timestamp - start->timestamp) / 1000.);
  return 0;
}
static int cudaStreamBeginCapture(cudaStream_t stream, int) {
  assert(stream->pending.empty());
  stream->capturing = true;
  stream->captured.clear();
  return 0;
}
static int cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
  assert(stream->capturing);
  *graph = new Graph{stream->captured};
  stream->capturing = false;
  return 0;
}
static int cudaGraphInstantiate(cudaGraphExec_t* executable, cudaGraph_t graph, void*, void*, unsigned long long) {
  *executable = new Graph(*graph);
  return 0;
}
static int cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
  for (const auto& operation : graph->operations) enqueue(stream, operation);
  return 0;
}
static int cudaGraphExecDestroy(cudaGraphExec_t graph) { delete graph; return 0; }
static int cudaGraphDestroy(cudaGraph_t graph) { delete graph; return 0; }
namespace narrow { using Launch = std::function<void()>; }
#include "benchmark_timing.h"

struct Options { std::string timing; int iterations = 3, samples = 2, warmup = 2; };
struct CacheFlush {
  bool enabled;
  void flush(cudaStream_t stream) const {
    if (enabled) enqueue(stream, [] { gpu_time += 100.; cache_cold = true; ++evictions; });
  }
};

static void check(const char* timing, bool cold) {
  gpu_time = 0;
  cache_cold = false;
  gemms = evictions = 0;
  Stream stream;
  Options options{timing};
  narrow::Launch run = [&] {
    enqueue(&stream, [=] {
      if (cold) assert(cache_cold);  // Every invocation, including graph replays.
      gpu_time += 3.;
    });
    enqueue(&stream, [] {
      gpu_time += 2.;  // Reduction must remain inside the timed interval.
      cache_cold = false;
      ++gemms;
    });
  };
  const auto result = narrow::measure(run, &stream, options, CacheFlush{cold});
  assert(std::abs(result.median_us - 5.) < 1e-5);
  assert(std::abs(result.min_us - 5.) < 1e-5);
  const int expected = options.warmup + options.iterations *
      (options.samples + (options.timing == "graph" ? 1 : 0));
  assert(gemms == expected);
  assert(evictions == (cold ? expected : 0));
  assert(std::abs(gpu_time - (gemms * 5. + evictions * 100.)) < 1e-5);
}

int main() {
  for (const char* timing : {"graph", "events"})
    for (bool cold : {false, true}) check(timing, cold);
  std::puts("PASS: graph/event timing; every cold GEMM preceded by eviction; eviction excluded and reduction included");
}
