#include "job_schedule.h"
#include <cassert>
#include <cstdio>
#include <vector>

static void check(int jobs, int workers) {
  std::vector<int> visits(jobs, 0);
  for (int worker = 0; worker < workers; ++worker) {
    narrow::BidirectionalJobSchedule order(worker, workers, jobs);
    int iterations = 0;
    int previous = (worker & 1) ? jobs : -1;
    for (int job = order.first; order.valid(job); job += order.stride) {
      assert(job % workers == worker);
      assert((worker & 1) ? job < previous : job > previous);
      assert(++iterations <= jobs);
      ++visits[job];
      previous = job;
    }
  }
  for (int count : visits) assert(count == 1);
}

int main() {
  // Original failing case: the odd worker visited 14,11,8,5,2, duplicating
  // worker 2 and omitting 1,4,7,10,13. Test the production schedule itself.
  check(16, 3);
  int cases = 1;
  for (int jobs = 1; jobs <= 129; ++jobs)
    for (int workers = 1; workers <= 65; ++workers) {
      check(jobs, workers);
      ++cases;
    }
  for (int jobs : {16, 32, 64, 128, 256, 512, 1024, 4096, 8192})
    for (int workers : {1, 2, 3, 7, 66, 84, 132, 148, 149, 256, 513}) {
      check(jobs, workers);
      ++cases;
    }
  std::printf("PASS: %d production bidirectional schedule cases; every job visited exactly once\n", cases);
}
