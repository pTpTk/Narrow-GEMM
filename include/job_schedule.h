#pragma once

namespace narrow {

// Keep every worker's residue class when reversing its persistent traversal.
// This header also compiles as ordinary C++ for the CPU coverage regression.
struct BidirectionalJobSchedule {
  int first, stride, jobs;

#if defined(__CUDACC__)
  __host__ __device__
#endif
  constexpr BidirectionalJobSchedule(int worker, int workers, int total)
      : first(worker >= total ? total : (worker & 1)
                  ? worker + ((total - 1 - worker) / workers) * workers
                  : worker),
        stride((worker & 1) ? -workers : workers), jobs(total) {}

#if defined(__CUDACC__)
  __host__ __device__
#endif
  constexpr bool valid(int job) const { return job >= 0 && job < jobs; }
};

}  // namespace narrow
