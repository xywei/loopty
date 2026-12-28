#!/usr/bin/env python3
"""Run every top-level example three ways in parallel across CPU workers.

Executes ``python <file>``, ``lanky check <file>``, and ``loopty run <file>``
for each ``examples/*.py`` using an isolated per-example build cache so workers
never contend on compiled artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _run_example(
    file: Path, root: Path, timeout: int
) -> tuple[str, bool, float, list[str]]:
    t0 = time.monotonic()
    rel = file.relative_to(root).as_posix()
    logs: list[str] = []
    commands = [
        [sys.executable, rel],
        [sys.executable, "-m", "lanky.cli", "check", rel],
        [sys.executable, "-m", "loopty.cli", "run", rel],
    ]
    with tempfile.TemporaryDirectory(prefix="loopty-example-cache-") as cache_dir:
        env = {**os.environ, "LOOPTY_BUILD_CACHE": cache_dir}
        for cmd in commands:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                logs.append(f"$ {' '.join(cmd)} (timed out after {timeout}s)")
                if exc.stdout:
                    out = (
                        exc.stdout.decode()
                        if isinstance(exc.stdout, bytes)
                        else exc.stdout
                    )
                    logs.append(out.rstrip())
                if exc.stderr:
                    err = (
                        exc.stderr.decode()
                        if isinstance(exc.stderr, bytes)
                        else exc.stderr
                    )
                    logs.append(err.rstrip())
                return rel, False, time.monotonic() - t0, logs
            if proc.returncode != 0:
                logs.append(f"$ {' '.join(cmd)} (exit {proc.returncode})")
                if proc.stdout:
                    logs.append(proc.stdout.rstrip())
                if proc.stderr:
                    logs.append(proc.stderr.rstrip())
                return rel, False, time.monotonic() - t0, logs
    return rel, True, time.monotonic() - t0, logs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="Maximum parallel workers (default: min(4, cpu_count))",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-command timeout in seconds (default: 600)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to CWD)",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    files = sorted((root / "examples").glob("*.py"))
    if not files:
        print("No examples/*.py files found", file=sys.stderr)
        return 1

    t_start = time.monotonic()
    results: list[tuple[str, bool, float, list[str]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        future_map = {
            pool.submit(_run_example, f, root, args.timeout): f for f in files
        }
        for fut in concurrent.futures.as_completed(future_map):
            results.append(fut.result())

    results.sort(key=lambda item: item[0])
    failed = 0
    for rel, ok, dt, logs in results:
        status = "OK" if ok else "FAIL"
        print(f"[{status:4s}] {dt:6.1f}s  {rel}")
        if not ok:
            failed += 1
            print(f"::group::{rel}")
            for line in logs:
                print(line)
            print("::endgroup::")

    wall = time.monotonic() - t_start
    print(
        f"Ran {len(results)} examples three ways with --jobs {args.jobs} "
        f"in {wall:.1f}s ({failed} failed)."
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
