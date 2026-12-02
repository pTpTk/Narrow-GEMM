#!/usr/bin/env python3
"""CPU integration tests with synthetic benchmark executables; no GPU timings."""
import csv
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import textwrap
import unittest


SWEEP = Path(__file__).resolve().with_name("sweep.py")
SIZES = ("64x1024x1024", "64x2048x2048", "64x4096x4096")
FAKE = textwrap.dedent('''\
import argparse, csv, os
from pathlib import Path
import sys
p = argparse.ArgumentParser()
for key in ('kernel','bn','split','stages','batch-k','workers-per-sm','iterations','samples','warmup'):
    p.add_argument('--' + key, type=int)
for key in ('timing','cache','pattern','format'): p.add_argument('--' + key)
a = p.parse_args()
suffix = Path(sys.argv[0]).name.rsplit('_', 1)[-1]
size = tuple(map(int, suffix.split('x'))) if 'x' in suffix else (64,4096,8192)
mode = os.environ.get('SWEEP_TEST_MODE', '')
if mode == 'failure' and a.kernel == 9: sys.exit(9)
if mode == 'wrong-size' and size[1] == 2048: size = (64,1024,1024)
w = csv.writer(sys.stdout)
cache = 'warm' if mode == 'wrong-cache' else a.cache
w.writerow('kernel,bm,bn,split,timing,median_us,min_us,tflops,speedup_vs_cublas,tile_k,stages,workers_per_sm,status,decomposition,m,n,k,cache'.split(','))
w.writerow((0,0,0,1,a.timing,10,9,1,1,0,0,0,'ok','direct',*size,cache))
if a.kernel:
    skip = mode == 'skip' and a.kernel == 9
    value = 'nan' if skip else 5
    w.writerow((a.kernel,64 if a.kernel == 7 else 32,a.bn,a.split,a.timing,value,value,value,value,64*a.batch_k,a.stages,a.workers_per_sm,'skipped' if skip else 'ok','uniform',*size,cache))
    sys.exit(77 if skip else 0)
''')


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="bm32 sweep test ")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.base = self.root / "narrow_gemm"
        for suffix in ("", *("_" + size for size in SIZES)):
            binary = self.base.with_name(self.base.name + suffix)
            binary.write_text("#!" + sys.executable + "\n" + FAKE)
            binary.chmod(0o755)

    def invoke(self, *args, mode=""):
        return subprocess.run([sys.executable, str(SWEEP), "--binary", str(self.base), *args],
                              cwd=self.root, env=dict(os.environ, SWEEP_TEST_MODE=mode),
                              capture_output=True, text=True)

    def compact(self, *args, **kwargs):
        return self.invoke("--bns", "64", "--splits", "1", "--stages", "2",
                           "--batch-k", "1", "--workers-per-sm", "1", *args, **kwargs)

    def test_profile_plans_cover_requested_shapes_and_kernel9(self):
        for profile, count in (("full", 135), ("tuning", 2304), ("h200-mig", 648)):
            result = self.invoke("--profile", profile, "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            commands = [shlex.split(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(commands), count)
            self.assertEqual({command[command.index("--kernel") + 1] for command in commands}, {"7", "8", "9"})
            self.assertEqual({Path(command[0]).name.rsplit("_", 1)[-1] for command in commands}, set(SIZES))
            for command in commands:
                self.assertEqual(command[command.index("--cache") + 1], "cold")
                k = int(Path(command[0]).name.rsplit("x", 1)[-1])
                split = int(command[command.index("--split") + 1])
                batch = int(command[command.index("--batch-k") + 1])
                self.assertEqual(k % (split * 64 * batch), 0)

    def test_multisize_csv_and_summary(self):
        output = self.root / "results.csv"
        result = self.compact("--csv", str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 18)
        self.assertEqual({row["kernel"] for row in rows}, {"0", "7", "8", "9"})
        self.assertEqual({row["cache"] for row in rows}, {"cold"})
        for size in SIZES:
            self.assertIn(size, result.stdout)
        self.assertIn("9 BM32 bidirectional", result.stdout)

    def test_wrong_binary_size_fails_and_preserves_completed_case(self):
        output = self.root / "partial.csv"
        result = self.compact("--kernels", "9", "--csv", str(output), mode="wrong-size")
        self.assertEqual(result.returncode, 1)
        self.assertIn("different compiled problem size", result.stderr)
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["n"] == "1024" for row in rows))

    def test_sweep_failure_preserves_completed_cases(self):
        output = self.root / "partial.csv"
        result = self.compact("--csv", str(output), mode="failure")
        self.assertEqual(result.returncode, 1)
        with output.open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)

    def test_skip_status_and_csv_stdout(self):
        result = self.compact("--kernels", "9", "--format", "csv", mode="skip")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["status"] == "skipped" for row in rows if row["kernel"] == "9"))

    def test_cublas_is_measured_once_per_size(self):
        result = self.invoke("--kernels", "0", "--profile", "tuning", "--format", "csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(csv.DictReader(result.stdout.splitlines()))), 3)

    def test_original_size_and_explicit_shape_binary(self):
        result = self.compact("--sizes", "64x4096x8192", "--kernels", "9", "--format", "csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(next(csv.DictReader(result.stdout.splitlines()))["k"], "8192")
        result = self.compact("--sizes", SIZES[0], "--kernels", "9",
                              "--binary", str(self.base) + "_" + SIZES[0])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_empty_or_invalid_plans_fail(self):
        for args in (("--sizes", "64x1024x1024", "--splits", "32", "--batch-k", "2"),
                     ("--sizes", "64x123x456"), ("--splits", "3"), ("--cache", "invalid")):
            result = self.invoke(*args, "--dry-run")
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_warm_cache_option_and_policy_validation(self):
        result = self.compact("--cache", "warm", "--format", "csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({row["cache"] for row in csv.DictReader(result.stdout.splitlines())}, {"warm"})
        result = self.compact(mode="wrong-cache")
        self.assertEqual(result.returncode, 1)
        self.assertIn("different cache policy", result.stderr)

    def test_actual_timing_path_excludes_each_eviction(self):
        source = SWEEP.with_name("check_timing.cpp")
        binary = self.root / "timing-check"
        result = subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                                 "-I" + str(SWEEP.parents[1] / "include"),
                                 str(source), "-o", str(binary)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([str(binary)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
