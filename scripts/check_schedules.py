#!/usr/bin/env python3
"""CPU models of tile/store coverage and the persistent TMA ring, not GPU tests."""
from collections import Counter
from itertools import product
import os
from pathlib import Path
import random
import subprocess
import tempfile


M = 64


def check_stores(bm, bn):
    # PTX accumulator ownership, including the BM32 store mask.
    writes = Counter()
    for thread in range(128):
        if bm == 32 and thread >= 64:
            continue
        lane, warp = thread % 32, thread // 32
        row = warp * 16 + lane // 4
        for j in range(bn // 8):
            col = j * 8 + (lane % 4) * 2
            writes.update(((row, col), (row, col + 1), (row + 8, col), (row + 8, col + 1)))
    assert writes == Counter(product(range(bm), range(bn)))


def check_jobs(bm, bn, split, n):
    mtiles, ntiles = M // bm, n // bn
    jobs = mtiles * ntiles * split
    expected = set(product(range(split), range(0, M, bm), range(0, n, bn)))
    weights = Counter()
    coordinates = []
    for job in range(jobs):
        m = job % mtiles * bm
        n = (job // mtiles) % ntiles * bn
        slice_id = job // (mtiles * ntiles)
        coordinates.append((slice_id, m, n))
        weights[slice_id, n] += 1
    assert len(coordinates) == len(expected) and set(coordinates) == expected
    assert set(weights.values()) == {M // bm}
    for workers in (1, 3, 7, 132, 148):
        workers = min(jobs, workers)
        assigned = [job for cta in range(workers) for job in range(cta, jobs, workers)]
        assert sorted(assigned) == list(range(jobs))


def check_ring(stages, steps, seed):
    # Randomly interleave producer issues, out-of-order TMA completions and
    # consumer group completion. Keep ticks across five job boundaries, even
    # when each job contains only one group and the ring has four slots.
    rng = random.Random(seed)
    total = 5 * steps
    issued = consumed = 0
    slots = [None] * stages
    full_phase, empty_phase = [0] * stages, [0] * stages
    for _ in range(4 * total + 1):
        if consumed == total:
            assert issued == total
            return
        actions = []
        if issued < total:
            slot = issued % stages
            released = issued < stages or empty_phase[slot] != ((issued // stages - 1) & 1)
            if released:
                assert slots[slot] is None
                actions.append(("issue", slot))
        actions.extend(("complete", i) for i, entry in enumerate(slots) if entry and entry[1] == "loading")
        slot = consumed % stages
        if full_phase[slot] != ((consumed // stages) & 1):
            assert slots[slot] == (consumed, "ready")
            actions.append(("consume", slot))
        assert actions, "ring deadlock"
        action, slot = rng.choice(actions)
        if action == "issue":
            slots[slot] = (issued, "loading")
            issued += 1
        elif action == "complete":
            slots[slot] = (slots[slot][0], "ready")
            full_phase[slot] ^= 1
        else:
            slots[slot] = None
            empty_phase[slot] ^= 1  # All four warps have released this group.
            consumed += 1
    raise AssertionError("ring did not drain")


def check_padding(stages, batch_k):
    # Verify every padded element is initialized once, no TMA destination
    # overlaps padding, and swizzling never moves an element across a row.
    per_atom, padding = 64 * 64, 32 * 64
    zeroed = Counter()
    for thread in range(160):
        for i in range(thread, stages * batch_k * padding, 160):
            slot = i // (batch_k * padding)
            atom = (i // padding) % batch_k
            zeroed[slot, atom * per_atom + 32 * 64 + i % padding] += 1
    expected = Counter((slot, atom * per_atom + row * 64 + k)
                       for slot in range(stages) for atom in range(batch_k)
                       for row in range(32, 64) for k in range(64))
    assert zeroed == expected
    for row, k in product(range(64), range(64)):
        swizzled_byte = (row * 128 + k * 2) ^ ((row % 8) * 16)
        assert swizzled_byte // 128 == row


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="bm32-job-schedule-") as temporary:
        binary = str(Path(temporary) / "check")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I" + str(root / "include"),
                        str(root / "scripts/check_job_schedule.cpp"), "-o", binary], check=True)
        subprocess.run([binary], check=True)
    decompositions = 0
    for bm, bn in product((32, 64), (32, 64, 128)):
        check_stores(bm, bn)
        for n, split in product((1024, 2048, 4096), (1, 2, 4, 8, 16, 32)):
            check_jobs(bm, bn, split, n)
            decompositions += 1
    ring_cases = 0
    for stages, batch_k in product((2, 4), (1, 2)):
        check_padding(stages, batch_k)
        for k, split in product((1024, 2048, 4096, 8192), (1, 2, 4, 8, 16, 32)):
            if k % (split * 64 * batch_k):
                continue
            steps = k // split // (64 * batch_k)
            for seed in range(20):
                check_ring(stages, steps, seed)
                ring_cases += 1
    print(f"PASS: store ownership, {decompositions} job decompositions, padding/swizzle and {ring_cases} randomized ring models")
    print("CPU models only: run the benchmark and compute-sanitizer on a Hopper GPU.")


if __name__ == "__main__":
    main()
