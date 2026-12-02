# BM32 on an m64 WGMMA instruction

The starting point is an exact copy of
`../Narrow-GEMM/kernels/07_persistent.cuh`. Both variants retain one producer
warp, four consumer warps, buffered 2D TMA, split-K partials, and an
occupancy-bounded persistent grid. Each WGMMA group drains before its operand
slot is released. The separate [BM32 entry](kernels/08_persistent_bm32.cuh)
keeps its own producer/consumer loops so the experiment is directly readable.

The baseline has `(N/BN)*split` jobs. BM32 has `2*(N/BN)*split` jobs. For BM32,
decode a linear job as:

```text
m     = (job % 2) * 32
n     = ((job / 2) % (N / BN)) * BN
slice = job / (2 * (N / BN))
```

Adjacent job IDs cover the two M halves with the same weight tile. Each CTA
still advances by `gridDim.x`; the worker grid is bounded by actual device SM
count and queried residency, including on MIG devices. Grid size can stay the
same when occupancy already caps the baseline: doubling jobs increases the
available work but does not guarantee twice as many CTAs.

The A tensor map has a `[64,32]` K-by-M box, compared with `[64,64]` in the
baseline. Every shared-memory A box retains a physical 64-row stride, aligned
for the existing 128-byte swizzle and WGMMA descriptor. TMA overwrites rows
0..31; rows 32..63 are zero padding initialized across all slots and K atoms.
Every padding writer executes `fence.proxy.async.shared::cta` before the CTA
rendezvous. The transaction barrier expects only the transferred bytes:

```text
BatchK * (32 + BN) * 64 * sizeof(bf16)
```

Changing only this byte count without changing the A tensor-map box would be
incorrect. Changing only the logical BM without preserving the physical
64-row operand would let WGMMA read outside its tile.

All four consumer warps execute every `m64nBNk16` instruction and wait for the
group to complete. Every warp releases the empty-slot barrier, including the
two warps whose results are discarded. Restricting WGMMA participation or
barrier release to the storing warps would violate the collective protocol.

The existing WGMMA store mapping assigns rows 0..15 to warp 0, 16..31 to warp
1, 32..47 to warp 2, and 48..63 to warp 3. Thus `threadIdx.x < 64` safely
selects the valid output rows after the WGMMA wait. The output base includes
both `slice * ElementsC` and `m * N`; the existing reduction then sums the
same full `[64][4096]` partial planes as the baseline.

Producer and consumer ticks increase monotonically across persistent jobs.
This matters when a split has only two groups and the ring has four slots:
resetting phase at an M/job boundary can mistake an old completed transaction
for the next one.

BM32 doubles B tile requests and issued WGMMA FLOPs for the complete GEMM,
while total useful output and A transfer volume stay the same. Useful
TFLOP/s in the benchmark always uses `2*M*N*K`. Extra jobs can improve
utilization for small grids, but actual benefit depends on bandwidth, cache
reuse, split count and worker count. Use matched parameters for the first
comparison, then sweep both variants independently on the target device.

## Kernel 9: bidirectional workers

Even workers visit `worker, worker + workers, ...`. Odd workers start at
`worker + ((jobs - 1 - worker) / workers) * workers` and step by `-workers`.
The iteration uses signed indices and checks both bounds. The host caps workers
at the job count; the shared schedule also handles extra idle workers.

The earlier `jobs - workers + worker` starting point was not generally in
that worker's residue class. With 16 jobs and 3 workers, worker 1 visited
`14,11,8,5,2`, repeating worker 2 and omitting `1,4,7,10,13`. The corrected
schedule is shared by producer and consumer and tested directly as C++.
Ticks still increase across jobs even when job IDs decrease.

## Shape specialization and whole K groups

The Makefile builds the three requested shapes as separate executables by
setting `NARROW_N` and `NARROW_K`. This preserves compile-time tensor-map and
output strides for the original kernels. CSV rows include the compiled M/N/K;
the sweep rejects rows from a differently shaped binary.

The mainloops process complete `64 * BatchK` groups. Every split must contain
an integer number of those groups: `K % (split * 64 * BatchK) == 0`.
Otherwise integer division would silently truncate K. Sweep planning removes
these configurations, and launch preparation rejects manual requests. The
smallest legal split has one group, so slot phases must remain continuous
across job boundaries even for four-slot rings.
