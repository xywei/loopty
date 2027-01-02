#!/usr/bin/env python3
"""Deterministic, weight-balanced pytest file sharding for CI runners.

Partitions every ``tests/**/test_*.py`` file into ``--total`` disjoint shards
using Largest Processing Time (LPT) greedy bin packing. Known slow test modules
carry empirical weights so heavy C-compilation suites spread evenly across
runners; any newly added test file receives a deterministic size-based weight
and is automatically assigned to the lightest shard.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

#: Empirical relative weights (approximate single-worker seconds on CI) for the
#: heaviest test modules so LPT packing balances wall-clock runtime evenly.
KNOWN_WEIGHTS: dict[str, float] = {
    "tests/test_arithmetic.py": 180.0,
    "tests/test_examples.py": 140.0,
    "tests/soundness/test_random_kernels.py": 130.0,
    "tests/soundness/test_planted_bugs.py": 120.0,
    "tests/test_derive_wave_f.py": 115.0,
    "tests/test_derive_wave_e.py": 95.0,
    "tests/test_derive_series.py": 90.0,
    "tests/test_fusion.py": 85.0,
    "tests/test_program.py": 80.0,
    "tests/test_executor.py": 75.0,
    "tests/test_wasm.py": 75.0,
    "tests/test_hostile_names.py": 70.0,
    "tests/test_numpy_types_compiled.py": 65.0,
    "tests/test_domains.py": 65.0,
    "tests/test_store_and_math_intrinsics.py": 60.0,
    "tests/test_compiled.py": 60.0,
    "tests/test_library.py": 60.0,
    "tests/test_derive_approx_and_tricks.py": 55.0,
    "tests/test_presets_and_c_cache.py": 55.0,
    "tests/test_compile_c_ergonomics.py": 55.0,
    "tests/test_native_c_runtime.py": 55.0,
    "tests/test_aot_builder.py": 55.0,
    "tests/test_batch_complex_pipeline_parity.py": 55.0,
    "tests/test_schedule.py": 50.0,
    "tests/test_travel.py": 50.0,
    "tests/test_kernel_startup.py": 50.0,
    "tests/test_v0181_soundness_and_loopy_affine.py": 50.0,
    "tests/test_c_bf16_vnni.py": 45.0,
    "tests/test_ozaki_vnni_gemm.py": 45.0,
    "tests/test_syntax_sugar_and_atomics.py": 45.0,
    "tests/test_lower_traced.py": 45.0,
    "tests/test_calls.py": 45.0,
    "tests/test_math.py": 45.0,
    "tests/test_derive_accuracy.py": 45.0,
    "tests/test_derive_recurrence.py": 45.0,
    "tests/test_attention.py": 40.0,
    "tests/test_out_of_core.py": 40.0,
    "tests/test_mpi_distributed.py": 40.0,
    "tests/test_interchange_cache_simd.py": 40.0,
    "tests/test_quantize_waterfall.py": 40.0,
    "tests/test_stdlib_ml_primitives.py": 40.0,
    "tests/test_window.py": 40.0,
    "tests/test_declared_layout.py": 35.0,
    "tests/test_cross_check.py": 35.0,
    "tests/test_right_value.py": 35.0,
    "tests/test_showcases.py": 35.0,
    "tests/test_read_back.py": 35.0,
    "tests/test_table.py": 35.0,
    "tests/test_index_dtype_polymorphism.py": 35.0,
    "tests/test_pipeline_index_type.py": 30.0,
    "tests/test_split_complex.py": 30.0,
    "tests/test_lean_checks.py": 30.0,
    "tests/test_devex_quick_wins.py": 30.0,
    "tests/test_lir_transformed_schedule.py": 30.0,
    "tests/test_scalar_temporaries_and_let.py": 25.0,
    "tests/test_algebraic_rewrite_soundness.py": 25.0,
    "tests/soundness/test_hostile_proposers.py": 60.0,
    "tests/soundness/test_kernels_compile.py": 30.0,
    "tests/soundness/test_pipeline_steps.py": 30.0,
    "tests/soundness/test_remade_kernels.py": 25.0,
    "tests/soundness/test_approximate_steps.py": 25.0,
}


def discover_test_files(root: Path) -> list[str]:
    """Return every pytest test file under ``tests/`` as a sorted POSIX path."""
    tests_dir = root / "tests"
    files = [
        p.relative_to(root).as_posix()
        for p in tests_dir.rglob("test_*.py")
        if "__pycache__" not in p.parts
    ]
    return sorted(files)


def weight_of(rel_path: str, root: Path) -> float:
    """Return the scheduling weight for ``rel_path``."""
    if rel_path in KNOWN_WEIGHTS:
        return KNOWN_WEIGHTS[rel_path]
    size = (root / rel_path).stat().st_size
    return max(0.5, size / 12_000.0)


def build_shards(
    files: list[str], total: int, root: Path
) -> tuple[list[list[str]], list[float]]:
    """Partition ``files`` into ``total`` balanced shards via greedy LPT."""
    if total < 1:
        raise ValueError(f"--total must be >= 1, got {total}")
    weighted = sorted(
        ((weight_of(f, root), f) for f in files),
        key=lambda item: (-item[0], item[1]),
    )
    buckets: list[list[str]] = [[] for _ in range(total)]
    loads: list[float] = [0.0] * total
    for w, path in weighted:
        idx = min(range(total), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[idx].append(path)
        loads[idx] += w
    for bucket in buckets:
        bucket.sort()
    return buckets, loads


def verify_partition(root: Path, total: int) -> int:
    """Verify shards partition 100% of test files with 0 missing and 0 duplicates."""
    all_files = discover_test_files(root)
    buckets, loads = build_shards(all_files, total, root)
    seen: list[str] = []
    for i, bucket in enumerate(buckets, start=1):
        if not bucket:
            print(f"ERROR: shard {i}/{total} is empty", file=sys.stderr)
            return 1
        seen.extend(bucket)

    seen_set = set(seen)
    expected_set = set(all_files)
    if len(seen) != len(seen_set):
        dups = sorted(f for f in seen_set if seen.count(f) > 1)
        print(f"ERROR: duplicate files across shards: {dups}", file=sys.stderr)
        return 1
    if seen_set != expected_set:
        missing = sorted(expected_set - seen_set)
        extra = sorted(seen_set - expected_set)
        print(
            f"ERROR: shard partition mismatch (missing={missing}, extra={extra})",
            file=sys.stderr,
        )
        return 1

    total_weight = sum(loads) or 1.0
    print(f"Verified {len(all_files)} test files partitioned across {total} shards:")
    for i, (bucket, load) in enumerate(zip(buckets, loads, strict=True), start=1):
        pct = 100.0 * load / total_weight
        print(
            f"  shard {i}/{total}: {len(bucket):3d} files, "
            f"weight={load:7.1f} ({pct:4.1f}%)"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total", type=int, required=True, help="Total shard count")
    parser.add_argument(
        "--shard", type=int, help="1-indexed shard number to select (1..total)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that shards form an exact partition of tests/**/test_*.py",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Invoke pytest directly on the selected shard's files",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to CWD)",
    )
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    root = args.root.resolve()
    if args.verify:
        return verify_partition(root, args.total)

    if args.shard is None or not (1 <= args.shard <= args.total):
        parser.error(f"--shard must be between 1 and {args.total}")

    all_files = discover_test_files(root)
    buckets, loads = build_shards(all_files, args.total, root)
    selected = buckets[args.shard - 1]
    total_weight = sum(loads) or 1.0
    pct = 100.0 * loads[args.shard - 1] / total_weight

    if args.run:
        print(
            f"[shard {args.shard}/{args.total}] running {len(selected)} files "
            f"(est. weight {loads[args.shard - 1]:.1f}, {pct:.1f}%)",
            flush=True,
        )
        cmd = [sys.executable, "-m", "pytest", *extra, *selected]
        return subprocess.run(cmd, cwd=root, check=False).returncode

    for path in selected:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
