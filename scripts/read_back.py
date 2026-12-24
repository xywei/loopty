#!/usr/bin/env python
"""Which of loopty's kernels are read back from their C, and which are not.

Every kernel, program and C schedule of ``src/loopty/stdlib``, ``examples`` and
``tests/kernels`` is lowered to C, and the text is read back and compared with the
scheduled kernel (:mod:`loopty.verify.read_back`). The last lines count them, and
every one that is not accepted is listed with its reason::

    uv run python scripts/read_back.py

It fails where the C and the kernel differ, and where plain C is not read.

``--addresses`` looks for subscripts that may leave their integer type instead
(:mod:`loopty.verify.address_reader`), in the C, the OpenCL and the CUDA of every
kernel and in the code of every schedule. It fails where it finds one, and where it
cannot read the text.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

#: What is not plain C: another target, and threads.
OUTSIDE = ("the target is ", "#pragma omp ")


def _load(path: Path) -> Any:
    if ROOT / "src" in path.parents:
        return importlib.import_module(f"loopty.stdlib.{path.stem}")
    name = f"read_back_{path.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def library() -> Iterator[tuple[str, Any]]:
    """Every kernel, program and schedule, by file and name, each once."""
    from loopty.cli import collect
    from loopty.ir.kernel import Kernel, Program

    sys.path[:0] = [str(ROOT), str(ROOT / "verified")]
    paths = [
        *ROOT.glob("src/loopty/stdlib/*.py"),
        *ROOT.glob("examples/**/*.py"),
        *ROOT.glob("tests/kernels/*.py"),
    ]
    seen: set[int] = set()
    for path in sorted(paths):
        if path.name == "__init__.py":
            continue
        module = _load(path)
        found = [
            (name, value) for name, value in vars(module).items()
            if isinstance(value, Kernel | Program)
        ]
        schedules, _ = collect(module, [])
        found += [(f"schedule {k}", each) for k, each in enumerate(schedules)]
        for name, value in found:
            if id(value) not in seen:
                seen.add(id(value))
                yield f"{path.relative_to(ROOT)}: {name}", value


def addresses() -> int:
    from loopty.backends.executor import emit_code
    from loopty.verify.address_reader import NotParsed, read_addresses

    warnings.simplefilter("ignore")
    count: Counter[str] = Counter()
    for name, value in library():
        own = getattr(value, "target", None)
        targets = [None] if own else ["c", "opencl", "cuda:sm_80"]
        for target in targets:
            where = f"{own or target}"
            if where == "wasm":  # its memory has 32-bit addresses
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = emit_code(value, target)
            except Exception as exc:  # noqa: BLE001 - this target does not take it
                count[f"{where}: no code"] += 1
                if "-v" in sys.argv:
                    print(f"no code: {where}: {name}: {str(exc).splitlines()[:1]}")
                continue
            try:
                found = read_addresses(value, target, code)
            except (NotParsed, IndexError, TypeError) as exc:
                verdict = "not read"
                print(f"not read: {where}: {name}: {exc}", flush=True)
            else:
                verdict = "narrow" if found else "wide enough"
                for each in found:
                    print(f"narrow: {where}: {name}: {each}", flush=True)
            count[f"{where}: {verdict}"] += 1
    for verdict, n in sorted(count.items()):
        print(f"{verdict} {n}")
    return int(any("narrow" in k or "not read" in k for k in count))


def main() -> int:
    from loopty.verify.read_back import read_back

    warnings.simplefilter("ignore")
    count: Counter[str] = Counter()
    needs: Counter[str] = Counter()
    failed = False
    for name, value in library():
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = read_back(value)
        except Exception as exc:  # noqa: BLE001 - it has no C to read
            verdict, reason = "no C", f"{type(exc).__name__}: {exc}"
        else:
            verdict, reason = result.verdict, result.reason
            needs.update(result.needs)
            failed |= not result.accepted and (
                verdict == "refused" or not any(part in reason for part in OUTSIDE)
            )
        count[verdict] += 1
        if verdict != "accepted":
            print(f"{verdict}: {name}: {reason.splitlines()[0][:300]}", flush=True)
    for need, times in needs.most_common():
        print(f"needs: {need} ({times})")
    print(", ".join(f"{verdict} {n}" for verdict, n in count.most_common()))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(addresses() if "--addresses" in sys.argv[1:] else main())
