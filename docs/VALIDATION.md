# Validation status

Checks completed on 2026-12-02:

- Reviewed the edited kernel 9 and found that its reverse starting index could
  duplicate and omit jobs for odd worker grids. With 16 jobs and 3 workers,
  worker 1 repeated worker 2's `14,11,8,5,2` sequence and omitted
  `1,4,7,10,13`. Both producer and consumer now use the same production
  `BidirectionalJobSchedule`, preserving each worker's residue class.
- Passed 8,485 CPU cases against that actual C++ schedule, covering odd/even
  grids, partial waves, grids larger than the job count, and the failing case.
  Every job is visited exactly once and each worker retains its direction.
- Compiled the complete benchmark with CUDA 12.6.85 and the explicit
  `compute_90a` / `sm_90a` target for `(64,1024,1024)`, `(64,2048,2048)`,
  `(64,4096,4096)` and the original `(64,4096,8192)`. Each shape assembles 12
  configurations per kernel (`BN=32/64/128`, `Stages=2/4`, `BatchK=1/2`) for
  kernels 7/8/9, plus reduction and the cache-eviction kernel: 152 entries total,
  with no warnings or spills.
- Passed CPU store ownership, 108 M/N/split decompositions, padding/swizzle
  checks, and 1,760 randomized asynchronous-ring models. These include
  one-group jobs with four-slot rings, with ticks preserved across jobs.
- Passed ten integration tests in `scripts/test_sweep.py`, using synthetic
  executables: profile plans, all requested shapes and kernel 9, whole-K-group
  filtering, CSV/table output, wrong-binary-size rejection, original-size
  compatibility, skip handling, preservation of completed results and cache
  policy forwarding/validation. The production timing helper was tested
  against a CPU CUDA model with 100-us evictions and 5-us GEMMs: graph/event
  modes evict before every cold-cache invocation, exclude all eviction time
  and include reduction time. Warm mode performs no evictions.
- Exercised the real Makefile and Slurm script with a synthetic compiler,
  benchmark and `srun`: verified all four binary targets and their shape
  definitions, a successful multi-size batch, partial-result sweep failure
  and build failure. These are orchestration checks, not GPU measurements.

The environment has no NVIDIA GPU and no complete cuBLAS runtime installation.
Executable linking, GPU correctness, sanitizer checks and performance have
**not** been validated here. Compile and CPU checks do not establish GPU
runtime correctness or speedup. Cold-cache behavior on real hardware,
including graph timestamp nodes and eviction effectiveness, also needs GPU
validation. The default is now cold-cache timing for both cuBLAS and custom
kernels; use `--cache warm` for a warm-cache comparison.

## Checks to run on the target machine

From the project directory:

```bash
make
python3 scripts/check_schedules.py
python3 scripts/test_sweep.py

# All three kernels, across the three default shapes.
python3 scripts/sweep.py --bns 32,64,128 --splits 1,16,32 \
  --stages 2,4 --batch-k 1,2 --workers-per-sm 1 \
  --iterations 1 --samples 1 --warmup 1 --timing events \
  --csv ../bm32-correctness.csv 2> ../bm32-correctness.log

# Distinct row amplitudes expose incorrect selection of the second M half.
../build-bm32/narrow_gemm_64x1024x1024 --kernel all --pattern alternating
../build-bm32/narrow_gemm_64x1024x1024 --kernel all --pattern ones

# One group per job and four ring slots: phase continuity across jobs matters.
compute-sanitizer --tool memcheck ../build-bm32/narrow_gemm_64x1024x1024 \
  --kernel all --bn 128 --split 16 --stages 4 --batch-k 1 --workers-per-sm 1 \
  --iterations 1 --samples 1 --warmup 1 --timing events
compute-sanitizer --tool racecheck ../build-bm32/narrow_gemm_64x1024x1024 \
  --kernel 9 --bn 128 --split 16 --stages 4 --batch-k 1 --workers-per-sm 1 \
  --iterations 1 --samples 1 --warmup 1 --timing events
```

The sweep omits splits that cannot cover K with whole groups. A direct request
for one of these configurations returns `SKIP`/77 before any GEMM launch.

Each real benchmark invocation checks 32 cuBLAS outputs against CPU double
precision, then checks every custom output against cuBLAS before and after
timing. A final invocation re-poisons output and partial buffers, without
reinitializing the launch plan, to catch missing writes hidden by old results.
All required split-K reduction is included in timing. Use the
[tuning sweep](../README.md#sweep-on-the-target-machine) after correctness passes.
