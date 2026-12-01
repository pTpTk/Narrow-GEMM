# Validation status

Checks completed on 2026-12-01:

- Verified `kernels/07_persistent.cuh` is byte-for-byte identical to the
  requested original baseline.
- Compiled the entire benchmark to an object with CUDA 12.6.85 and the explicit
  `compute_90a` / `sm_90a` target. This assembles 12 configurations per variant
  (`BN=32/64/128`, `Stages=2/4`, `BatchK=1/2`), plus split-K reduction. All 25
  entries compiled with no warnings, stack frames or register spills.
- Passed CPU checks for accumulator store ownership, all 36 M/N/split job
  decompositions, persistent worker assignment, padding/swizzle boundaries,
  and 480 randomized asynchronous-ring models. These include groups spanning
  job boundaries when steps per job are smaller than the ring.
- Checked the benchmark option parser using a host-only extraction.
- Exercised sweep profile counts, parameter overrides, CSV and table output,
  invalid values, skip handling and preservation of completed cases after a
  failure using a temporary synthetic benchmark. These are script tests, not
  performance measurements.

The environment has no NVIDIA GPU and no complete cuBLAS runtime installation.
Executable linking, GPU correctness, sanitizer checks and performance have
**not** been validated here. The compile check does not establish runtime
correctness or speedup.

## Checks to run on the target machine

From the project directory:

```bash
make
python3 scripts/check_schedules.py
../build-bm32/narrow_gemm --kernel all --bn 64 --split 4

# Distinct row amplitudes help expose incorrect selection of the second M half.
../build-bm32/narrow_gemm --kernel all --pattern alternating
../build-bm32/narrow_gemm --kernel all --pattern ones

# Cover both K atom counts, ring depths and short jobs across persistent waves.
python3 scripts/sweep.py --bns 32,64,128 --splits 1,32 \
  --stages 2,4 --batch-k 1,2 --workers-per-sm 1 \
  --iterations 1 --samples 1 --warmup 1 --timing events \
  --csv ../bm32-correctness.csv 2> ../bm32-correctness.log

compute-sanitizer --tool memcheck ../build-bm32/narrow_gemm --kernel all \
  --bn 128 --split 32 --stages 4 --batch-k 2 --workers-per-sm 1 \
  --iterations 1 --samples 1 --warmup 1 --timing events
compute-sanitizer --tool racecheck ../build-bm32/narrow_gemm --kernel 8 \
  --bn 128 --split 32 --stages 4 --batch-k 2 --workers-per-sm 1 \
  --iterations 1 --samples 1 --warmup 1 --timing events
```

Each real benchmark invocation checks 32 cuBLAS outputs against CPU double
precision, then checks every custom output against cuBLAS before and after
timing. A final invocation re-poisons output and partial buffers, without
reinitializing the launch plan, to catch missing writes hidden by old results.
All split-K reduction work is included in timing. Use the
[tuning sweep](../README.md#sweep-on-the-target-machine) after correctness passes.
