# Persistent narrow GEMM: BM64 and BM32

Standalone comparison for `(M,N,K) = (64,4096,8192)`, BF16 inputs and FP32
accumulation/output. A is stored `[M][K]`, B weights are stored `[N][K]`, and
the result is `C = A * B^T`, stored `[M][N]`.

| Kernel | Entry | Logical BM | Behavior |
| --- | --- | --- | --- |
| 0 | cuBLAS | — | Correctness reference and timed comparison |
| 7 | [07_persistent.cuh](kernels/07_persistent.cuh) | 64 | Unmodified copy of the original persistent baseline |
| 8 | [08_persistent_bm32.cuh](kernels/08_persistent_bm32.cuh) | 32 | Two M jobs per N tile and split; retains `m64` WGMMA |

The new folder contains its own headers, benchmark, Makefile and sweep script;
it can be copied to another machine without the original `Narrow-GEMM` folder.
Kernel 8 here is the BM32 experiment; its numbering is local to this folder.

## Build and compare

Use a Hopper H100/H200 (including MIG), CUDA Toolkit 12.6 or newer, cuBLAS,
and a compatible driver. The build explicitly targets `sm_90a`.

```bash
cd Narrow-GEMM-BM32
make
../build-bm32/narrow_gemm --kernel all --bn 64 --split 4
../build-bm32/narrow_gemm --kernel 8 --bn 64 --split 2 --stages 4 --batch-k 1
```

`make NVCC=/path/to/cuda/bin/nvcc OUT_DIR=/path/to/build` overrides the compiler
and output directory. `NVCCFLAGS=-Xptxas=-v` prints register/spill usage.
The explicit `-gencode=arch=compute_90a,code=sm_90a` target avoids generic
Hopper PTX passes, which cannot assemble WGMMA.

## Sweep on the target machine

The original parameter sweep workflow is retained, with independent controls
for every persistent-kernel parameter. Every measured case includes a local
cuBLAS baseline and full-output correctness checks. Progress and actual device
occupancy/worker counts go to stderr; one comparison table goes to stdout.

```bash
# Default: 36 cases across both kernels, BN and split-K.
python3 scripts/sweep.py --csv ../bm32-results.csv 2> ../bm32-run.log

# 576 cases: also sweep slots, K batching and worker caps.
python3 scripts/sweep.py --profile tuning --csv ../bm32-tuning.csv \
  2> ../bm32-tuning.log

# Inspect all commands without CUDA or a compiled binary.
python3 scripts/sweep.py --profile tuning --dry-run

# Sweep selected values; comma-separated lists form a Cartesian product.
python3 scripts/sweep.py --kernels 7,8 --bns 32,64,128 --splits 1,2,4,8 \
  --stages 2,4 --batch-k 1,2 --workers-per-sm 0,1,2,4 \
  --iterations 50 --samples 9 --csv ../bm32-custom.csv 2> ../bm32-custom.log

# Select a binary built somewhere else.
python3 scripts/sweep.py --binary /path/to/build/narrow_gemm \
  --profile h200-mig --csv ../bm32-mig.csv 2> ../bm32-mig.log
```

`make sweep SWEEP_FLAGS='--profile tuning --csv ../bm32-tuning.csv'` uses the
Makefile's `OUT_DIR` automatically. The script's default binary is
`../build-bm32/narrow_gemm` relative to this project, independent of shell cwd.

| Parameter | Supported values |
| --- | --- |
| `--kernels` | `0,7,8` (default `7,8`) |
| `--bns` / `--bn` | `32,64,128` |
| `--splits` / `--split` | `1,2,4,8,16,32` |
| `--stages` | `2,4` |
| `--batch-k` | `1,2` (64-wide K atoms per group) |
| `--workers-per-sm` | `0,1,2,4`; zero uses occupancy, others cap it |
| `--timing` | `graph` (default), `events` |
| `--pattern` | `random` (default), `ones`, `alternating` |
| `--iterations`, `--samples`, `--warmup` | Default `20`, `5`, `3` |
| `--format` | `table` (default), `csv` |

Profile defaults (individual list flags override their dimension):

| Profile | BN | Splits | Stages | Batch K | CTA/SM cap | Cases |
| --- | --- | --- | --- | --- | --- | --- |
| `full` (default) | 32,64,128 | 1,2,4,8,16,32 | 2 | 2 | auto | 36 |
| `tuning` | 32,64,128 | 1,2,4,8,16,32 | 2,4 | 1,2 | auto,1,2,4 | 576 |
| `h200-mig` | 64,128 | 1,2,4 | 2,4 | 1,2 | auto,1,2 | 144 |

CSV includes BM and the complete tuning configuration, timing, useful TFLOP/s,
speedup and skip status. `--csv PATH` writes each completed case immediately,
including its cuBLAS row, and flushes the file. Existing files are overwritten.
`--format csv` selects CSV on stdout. Unsupported resource configurations are
recorded as skipped; correctness/CUDA failures stop the sweep and preserve
completed results. Explicit skipped benchmark invocations return 77.

The CSV/table CTA/SM field is the **requested cap**. Actual residency and worker
grid are logged per case; occupancy can clamp caps or produce duplicate grids.
All timings include the split-K reduction when needed. Setup and correctness
checks are untimed. Repeated addresses may remain in cache; timings do not
promise cold HBM traffic. No configuration is a measured optimum yet.

## BM32 tradeoff

The full GEMM still has M=64. The new kernel splits it into M=0..31 and
M=32..63 jobs, doubling the job count and B weight-tile requests. The weight
tile is used once for each M half; there is no shared-memory handoff between
those jobs. Cache hits may reduce additional HBM traffic.

WGMMA still executes `m64nBNk16` with all 128 consumer threads. Each TMA A box
has 32 rows; its shared-memory allocation has 64 rows, with the upper half
zeroed once per CTA. Only the two warps owning rows 0..31 store results. The
remaining arithmetic and accumulator capacity are intentionally wasted.
Physical A storage remains the same size as the baseline, so BM32 does not
automatically improve shared-memory residency. See [TUTORIAL.md](TUTORIAL.md)
for the indexing and synchronization details.

## Validation

See [docs/VALIDATION.md](docs/VALIDATION.md) for checks actually performed and
GPU correctness/sanitizer commands to run on the target machine.
