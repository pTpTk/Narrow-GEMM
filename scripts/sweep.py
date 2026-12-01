#!/usr/bin/env python3
"""Tune the BM64 baseline and BM32 variant; emit one table and optional CSV."""
import argparse
import csv
import itertools
import math
from pathlib import Path
import shlex
import subprocess
import sys


PROFILES = {
    # BN, split, ring slots, K atoms per group, requested CTAs per SM.
    "full": ((32, 64, 128), (1, 2, 4, 8, 16, 32), (2,), (2,), (0,)),
    "tuning": ((32, 64, 128), (1, 2, 4, 8, 16, 32), (2, 4), (1, 2), (0, 1, 2, 4)),
    "h200-mig": ((64, 128), (1, 2, 4), (2, 4), (1, 2), (0, 1, 2)),
}
STAGE_NAMES = {0: "cuBLAS", 7: "BM64 baseline", 8: "BM32 WGMMA"}


def choices_csv(text, allowed):
    try:
        values = tuple(dict.fromkeys(int(value) for value in text.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not values or not set(values) <= set(allowed):
        raise argparse.ArgumentTypeError("choose comma-separated values from " + ",".join(map(str, allowed)))
    return values


def configurations(args):
    defaults = PROFILES[args.profile]
    dimensions = [override if override is not None else default for override, default in zip(
        (args.bns, args.splits, args.stages, args.batch_k, args.workers_per_sm), defaults)]
    return itertools.product(args.kernels, *dimensions)


def command(args, case):
    kernel, bn, split, stages, batch_k, workers = case
    return [str(args.binary.resolve()), "--kernel", str(kernel), "--bn", str(bn),
            "--split", str(split), "--stages", str(stages), "--batch-k", str(batch_k),
            "--workers-per-sm", str(workers), "--iterations", str(args.iterations),
            "--samples", str(args.samples), "--warmup", str(args.warmup),
            "--timing", args.timing, "--pattern", args.pattern, "--format", "csv"]


def print_table(measurements, timing):
    if not measurements:
        return
    headers = ("Kernel", "BM", "BN", "Split", "K tile", "Stages", "CTA/SM",
               "Median us", "Min us", "TFLOP/s", "cuBLAS us", "Speedup", "Status")
    rows = []
    for row, baseline in sorted(measurements, key=lambda item: tuple(
            int(item[0][key]) for key in ("kernel", "bn", "split", "tile_k", "stages", "workers_per_sm"))):
        kernel = int(row["kernel"])
        workers = row["workers_per_sm"] if int(row["workers_per_sm"]) else "auto"
        skipped = row["status"] == "skipped"
        rows.append((f"{kernel} {STAGE_NAMES[kernel]}", row["bm"], row["bn"], row["split"],
                     row["tile_k"], row["stages"], "-" if kernel == 0 else workers,
                     "SKIP" if skipped else f"{float(row['median_us']):.3f}",
                     "-" if skipped else f"{float(row['min_us']):.3f}",
                     "-" if skipped else f"{float(row['tflops']):.2f}", f"{baseline:.3f}",
                     "-" if skipped else f"{float(row['speedup_vs_cublas']):.3f}x", row["status"]))
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]

    def line(row):
        return "  ".join(value.ljust(width) if i == 0 else value.rjust(width)
                         for i, (value, width) in enumerate(zip(row, widths)))

    print(f"Performance summary ({timing}; M=64, N=4096, K=8192; useful FLOPs)")
    print(line(headers))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(line(row))


def read_result(result, case, expected_fields):
    reader = csv.DictReader(result.stdout.splitlines())
    if not reader.fieldnames or (expected_fields is not None and expected_fields != reader.fieldnames):
        raise ValueError("benchmark CSV header is missing or changed between cases")
    rows = list(reader)
    kernel, bn, split, stages, batch_k, workers = case
    baseline = next(row for row in rows if row["kernel"] == "0")
    measured = next(row for row in rows if row["kernel"] == str(kernel))
    baseline_us = float(baseline["median_us"])
    if baseline["status"] != "ok" or not math.isfinite(baseline_us) or baseline_us <= 0:
        raise ValueError("invalid cuBLAS baseline")
    if measured["status"] not in ("ok", "skipped"):
        raise ValueError("unknown benchmark status")
    if (result.returncode == 77) != (measured["status"] == "skipped"):
        raise ValueError("exit status does not match CSV skip status")
    if kernel != 0:
        expected = dict(bm=64 if kernel == 7 else 32, bn=bn, split=split,
                        tile_k=64 * batch_k, stages=stages, workers_per_sm=workers)
        if any(int(measured[key]) != value for key, value in expected.items()):
            raise ValueError("benchmark returned a different configuration")
    for column in ("median_us", "min_us", "tflops", "speedup_vs_cublas"):
        value = float(measured[column])
        if measured["status"] == "ok" and (not math.isfinite(value) or value <= 0):
            raise ValueError("invalid successful timing/throughput")
    return rows, reader.fieldnames, measured, baseline_us


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path,
                        default=Path(__file__).resolve().parents[2] / "build-bm32/narrow_gemm")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="full",
                        help="full: 36 cases; tuning: 576; h200-mig: 144 (with both kernels)")
    parser.add_argument("--kernels", type=lambda s: choices_csv(s, (0, 7, 8)), default=(7, 8))
    parser.add_argument("--bns", "--bn", type=lambda s: choices_csv(s, (32, 64, 128)))
    parser.add_argument("--splits", "--split", type=lambda s: choices_csv(s, (1, 2, 4, 8, 16, 32)))
    parser.add_argument("--stages", type=lambda s: choices_csv(s, (2, 4)))
    parser.add_argument("--batch-k", type=lambda s: choices_csv(s, (1, 2)))
    parser.add_argument("--workers-per-sm", type=lambda s: choices_csv(s, (0, 1, 2, 4)))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timing", choices=("graph", "events"), default="graph")
    parser.add_argument("--pattern", choices=("random", "ones", "alternating"), default="random")
    parser.add_argument("--format", choices=("table", "csv"), default="table")
    parser.add_argument("--csv", type=Path, help="save full-precision records, flushed after each completed case")
    parser.add_argument("--dry-run", action="store_true", help="print commands without requiring CUDA or a binary")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 10000 or not 1 <= args.samples <= 1000 or not 1 <= args.warmup <= 1000:
        parser.error("require iterations=1..10000, samples/warmup=1..1000")
    configs = list(configurations(args))
    # A cuBLAS-only measurement does not depend on tile parameters.
    configs = list(dict.fromkeys((0, 64, 1, 2, 2, 0) if case[0] == 0 else case for case in configs))
    print(f"{len(configs)} cases; profile={args.profile}; pattern={args.pattern}", file=sys.stderr, flush=True)
    if args.dry_run:
        for case in configs:
            print(shlex.join(command(args, case)))
        return 0

    records, measurements, fields = [], [], None
    failed, interrupted = False, False
    csv_stream, writer = None, None
    try:
        if args.csv:
            csv_stream = args.csv.open("w", newline="")
        for index, case in enumerate(configs, 1):
            kernel, bn, split, stages, batch_k, workers = case
            print(f"[{index}/{len(configs)}] kernel={kernel} BM={64 if kernel == 7 else 32 if kernel == 8 else '-'} "
                  f"BN={bn} split={split} stages={stages} batch_k={batch_k} workers_per_sm={workers}",
                  file=sys.stderr, flush=True)
            result = subprocess.run(command(args, case), check=False, text=True, stdout=subprocess.PIPE)
            if result.returncode not in (0, 77):
                raise subprocess.CalledProcessError(result.returncode, result.args)
            rows, fields, measured, baseline_us = read_result(result, case, fields)
            records.extend(rows)
            measurements.append((measured, baseline_us))
            if csv_stream:
                if writer is None:
                    writer = csv.DictWriter(csv_stream, fieldnames=fields)
                    writer.writeheader()
                writer.writerows(rows)
                csv_stream.flush()
    except KeyboardInterrupt:
        interrupted = True
        print("Sweep interrupted; summary contains completed cases only.", file=sys.stderr)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, StopIteration) as error:
        failed = True
        print(f"Sweep stopped: {error}. Summary contains completed cases only.", file=sys.stderr)
    finally:
        if csv_stream:
            csv_stream.close()
    if args.format == "csv":
        if fields:
            output = csv.DictWriter(sys.stdout, fieldnames=fields)
            output.writeheader()
            output.writerows(records)
    else:
        print_table(measurements, args.timing)
    return 130 if interrupted else int(failed)


if __name__ == "__main__":
    sys.exit(main())
