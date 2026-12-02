# Persistent narrow GEMM: BM64, BM32 and bidirectional scheduling

BF16 inputs, FP32 accumulation/output, with M=64. Default sweeps compare
`(64,1024,1024)`, `(64,2048,2048)` and `(64,4096,4096)`. The original
`(64,4096,8192)` problem remains available. A is stored `[M][K]`, B weights
are `[N][K]`, and the result is `C = A * B^T`, stored `[M][N]`.

| Kernel | Entry | Logical BM | Behavior |
| --- | --- | --- | --- |
| 0 | cuBLAS | — | Correctness reference and timed comparison |
| 7 | [07_persistent.cuh](kernels/07_persistent.cuh) | 64 | Original persistent baseline |
| 8 | [08_persistent_bm32.cuh](kernels/08_persistent_bm32.cuh) | 32 | Two M jobs per N tile and split; retains `m64` WGMMA |
| 9 | [09_persistent_bm32_workspace.cuh](kernels/09_persistent_bm32_workspace.cuh) | 32 | BM32 workspace: even workers traverse forwards, odd workers backwards |

The folder is self-contained and can be copied to another machine. Kernel
numbering is local to this folder. `--kernel all` runs 7, 8 and 9; sweeps also
include all three by default.

## Build and compare

Use a Hopper H100/H200 (including MIG), CUDA Toolkit 12.6 or newer, cuBLAS,
and a compatible driver. The explicit build target is `sm_90a`.

```bash
cd Narrow-GEMM-BM32
make
../build-bm32/narrow_gemm_64x1024x1024 --kernel all --bn 64 --split 4
../build-bm32/narrow_gemm_64x2048x2048 --kernel 9 --bn 64 --split 2 --stages 4 --batch-k 1
../build-bm32/narrow_gemm_64x4096x4096 --kernel 9 --bn 64 --split 4
```

`make` builds separate binaries for each requested problem size, retaining
compile-time specialization of all kernels, tensor-map strides and output
indexing. It also builds `narrow_gemm` for the original `(64,4096,8192)` size.
`make NVCC=/path/to/nvcc OUT_DIR=/path/to/build` overrides compiler/output
location. `NVCCFLAGS=-Xptxas=-v` prints register/spill usage. The build uses
`-gencode=arch=compute_90a,code=sm_90a` to avoid generic Hopper PTX passes,
which cannot assemble WGMMA.

## Sweep on the target machine

Every measured case includes a local cuBLAS baseline and full-output
correctness checks. Progress and actual device occupancy/worker counts go to
stderr; one comparison table goes to stdout. CSV includes `m,n,k`, the cache
policy and the complete tuning configuration. The table groups rows by problem size.

```bash
# Default: 135 legal configurations across three sizes and kernels 7,8,9.
python3 scripts/sweep.py --csv ../bm32-results.csv 2> ../bm32-run.log

# 2,304 cases: also sweep slots, K batching and worker caps.
python3 scripts/sweep.py --profile tuning --csv ../bm32-tuning.csv \
  2> ../bm32-tuning.log

# Preview commands without CUDA or compiled binaries.
python3 scripts/sweep.py --profile tuning --dry-run

# Warm-cache comparison (the default is now cold).
python3 scripts/sweep.py --cache warm --csv ../bm32-warm.csv

# Only kernel 9, at two problem sizes.
python3 scripts/sweep.py --kernels 9 --sizes 64x1024x1024,64x4096x4096 \
  --bns 32,64,128 --splits 1,2,4,8 --stages 2,4 --batch-k 1,2 \
  --workers-per-sm 0,1,2,4 --csv ../workspace-results.csv

# Original shape, or a binary family built somewhere else.
python3 scripts/sweep.py --sizes 64x4096x8192 --kernels 7,8,9
python3 scripts/sweep.py --binary /path/to/build/narrow_gemm --profile h200-mig
```

`--binary` is the binary family's base path: for a requested shape the sweep
selects the sibling `narrow_gemm_MxNxK`. The original shape uses the base
`narrow_gemm` itself. An explicit suffixed binary also works when `--sizes`
selects its single matching shape. Every CSV row is checked against the
requested dimensions to catch a stale or incorrectly named binary.

`make sweep SWEEP_FLAGS='--profile tuning --csv ../bm32-tuning.csv'` uses the
Makefile's `OUT_DIR` automatically. The script's default binary family is
`../build-bm32/narrow_gemm` relative to this project, independent of shell cwd.

| Parameter | Supported values |
| --- | --- |
| `--sizes` | Comma-separated `64x1024x1024,64x2048x2048,64x4096x4096` (default); also `64x4096x8192` |
| `--kernels` | `0,7,8,9` (default `7,8,9`) |
| `--bns` / `--bn` | `32,64,128` |
| `--splits` / `--split` | `1,2,4,8,16,32`, filtered for whole K groups |
| `--stages` | `2,4` |
| `--batch-k` | `1,2` (64-wide K atoms per group) |
| `--workers-per-sm` | `0,1,2,4`; zero uses occupancy, others cap it |
| `--timing` | `graph` (default), `events` |
| `--cache` | `cold` (default): evict before each GEMM; `warm`: reuse cache across GEMMs |
| `--pattern` | `random` (default), `ones`, `alternating` |
| `--iterations`, `--samples`, `--warmup` | Default `20`, `5`, `3` |
| `--format` | `table` (default), `csv` |

Profile defaults; individual list flags override their dimension. Counts
include all three default shapes and kernels, after filtering illegal splits.

| Profile | BN | Splits | Stages | Batch K | CTA/SM cap | Cases |
| --- | --- | --- | --- | --- | --- | --- |
| `full` (default) | 32,64,128 | 1,2,4,8,16,32 | 2 | 2 | auto | 135 |
| `tuning` | 32,64,128 | 1,2,4,8,16,32 | 2,4 | 1,2 | auto,1,2,4 | 2,304 |
| `h200-mig` | 64,128 | 1,2,4 | 2,4 | 1,2 | auto,1,2 | 648 |

A configuration requires `K % (split * 64 * batch_k) == 0`. For example,
K=1024 and batch-k=2 supports splits through 8. The sweep omits invalid
combinations; a manually requested invalid benchmark configuration reports
`SKIP` and returns 77. An entirely empty sweep plan is an error.

`--csv PATH` writes and flushes each completed case immediately, including its
cuBLAS row. Existing files are overwritten. `--format csv` selects CSV on
stdout. Unsupported resource configurations are recorded as skipped;
correctness/CUDA failures stop the sweep and preserve completed results.

The CTA/SM field is the requested cap. Actual residency and worker grid are
logged per case. All timings include required split-K reduction; setup and
correctness checks are untimed. No configuration is a measured optimum yet.

## Cold-cache timing

Both the benchmark and sweep default to `--cache cold`. Before every GEMM,
including warmups and each iteration inside a graph replay, a separate kernel
reads an eviction buffer sized to four times the device-reported L2 capacity
(at least 32 MiB). The buffer is allocated and initialized once, outside timing.
The same policy is applied to cuBLAS and every custom kernel.

Each timed interval is `evict -> start event -> complete GEMM -> stop event`.
The flush is outside the interval; required split-K reduction remains inside.
Graph mode captures an eviction and explicit timestamp nodes for every GEMM,
so later GEMMs in the same replay also start after eviction. Sample times are
means of these per-GEMM intervals; the table reports their median and minimum.

Eviction occurs between complete GEMMs. Reuse of a weight tile within one
GEMM, including between the two M halves, remains part of the experiment.
This is an eviction-based cold-cache benchmark; profiler DRAM counters can
verify the actual miss behavior on the target GPU. `--cache warm` disables
eviction. CSV rows and tables identify the policy, and stderr records buffer
size and timing policy. Earlier results collected before this change used
warm repeated-address timing.

## BM32 and bidirectional scheduling

BM32 splits M=64 into two jobs, doubling job count and B weight-tile requests.
Each weight tile is requested once for each M half; there is no shared-memory
handoff between the jobs. Cache hits may reduce additional HBM traffic.

All 128 consumer threads execute `m64nBNk16`. TMA loads 32 A rows into physical
64-row shared storage, whose upper half is zero padding. Two warps store the
32 useful rows. The remaining arithmetic and accumulator capacity are
intentionally wasted; physical shared-memory requirements match the baseline.

Kernel 9 reverses the job order for odd workers. Each worker retains its own
residue class modulo the worker count, ensuring exactly one visit to every
job even when the job count is not divisible by the worker count. Both
producer and consumer use the same [schedule](include/job_schedule.h).
See [TUTORIAL.md](TUTORIAL.md) for indexing and synchronization details.

## Validation

```bash
python3 scripts/check_schedules.py
python3 scripts/test_sweep.py
```

These are CPU checks; the scheduling check uses a C++17 compiler. See
[docs/VALIDATION.md](docs/VALIDATION.md) for completed compile checks and GPU
correctness/sanitizer commands to run on the target machine.
