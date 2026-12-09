"""A platform: what operations and memory traffic cost on one machine and build.

The design idea, after Chassis (Herbie 2.x): a platform is a table of target
operators, each tied to the real operation it implements, with a cost. Here
the costs are *measured*, by kernels loopy compiles on the machine itself
(:mod:`loopty.microbench`), and memory is first class: the rate of a stream
at each footprint, and of a gather from a table through an index array,
which is what reading a precomputed table costs. A search reads one to
order its candidates (:mod:`loopty.search`); the candidates are timed all the
same, and a platform's numbers are measurements, never facts.

One JSON file per machine class and build, schema ``loopty-platform/1``::

    {"schema": "loopty-platform/1", "label": "x86_64 avx2 fma", "key": "sha256:...",
     "identity": {...}, "measured": {...}, "derived": {...}}

``identity`` is what the costs are costs of: the target, the hardware's ISA
(``/proc/cpuinfo``), the ISA the build uses, read off the compiler's macros
under the exact flags, since Python's flags often build for the baseline ISA
and a machine with AVX-512 may run code without a multiply-add; the
compiler, its version and flags, the C library, the versions of loopty and
what it builds on, and the thread count. ``key`` hashes ``identity`` alone:
measuring the same class again keeps the key and replaces the numbers, and
any change of compiler, flags, C library, ISA or versions changes it. Two
platforms of different keys are never compared in one table.

``measured`` holds the operators, each with the real operation, what the
build calls, the range its argument was drawn in, the nanoseconds per
evaluation and the same in multiply-adds (the cost over ``fma.f64``'s, the
unit in which "a special function costs thirty multiply-adds" is said); the
cache sizes; the stream and gather rates by footprint; and the protocol.

A platform file names a processor's ISA and caches. It is its user's file:
keep it outside a repository. loopty's tests use a synthetic one.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform as _stdlib_platform
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SCHEMA",
    "Platform",
    "build_isa",
    "c_toolchain",
    "hardware_isa",
    "identity",
    "identity_key",
    "measure",
]

#: The schema a platform file declares.
SCHEMA = "loopty-platform/1"

#: The ISA features a platform names, where the hardware has them.
_FEATURES = (
    "sse2",
    "avx",
    "avx2",
    "fma",
    "avx512f",
    "avx512dq",
    "avx512vl",
    "asimd",
    "sve",
    "sve2",
)

#: The packages whose versions are part of a platform's identity.
_PACKAGES = ("loopty", "loopy", "islpy", "pymbolic", "numpy", "lanky", "codepy")


# {{{ the file


def identity_key(identity: Mapping[str, Any]) -> str:
    """``sha256:`` and the hash of ``identity``, its keys sorted."""
    text = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Platform:
    """One platform file, in memory; see the module."""

    label: str
    identity: dict[str, Any]
    measured: dict[str, Any] = field(default_factory=dict)
    derived: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return identity_key(self.identity)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "label": self.label,
            "key": self.key,
            "identity": self.identity,
            "measured": self.measured,
            "derived": self.derived,
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        Path(path).write_text(
            json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n"
        )

    @classmethod
    def load(cls, source: str | os.PathLike[str] | Mapping[str, Any]) -> Platform:
        """A platform from a file or a dictionary, its schema and key checked.

        Raises:
            ValueError: If the schema is not :data:`SCHEMA`, or the stored key
                is not the hash of the stored identity (the identity was
                edited, and the costs may be of another machine).
        """
        if isinstance(source, Mapping):
            data = dict(source)
        else:
            data = json.loads(Path(source).read_text())
        if data.get("schema") != SCHEMA:
            raise ValueError(
                f"a platform file declares schema {SCHEMA!r}, and this one "
                f"declares {data.get('schema')!r}"
            )
        found = cls(
            label=str(data.get("label", "")),
            identity=dict(data.get("identity", {})),
            measured=dict(data.get("measured", {})),
            derived=dict(data.get("derived", {})),
        )
        stored = data.get("key")
        if stored is not None and stored != found.key:
            raise ValueError(
                f"the platform {found.label!r} stores the key {stored}, and its "
                f"identity hashes to {found.key}: the identity was edited after "
                "it was measured; measure it again"
            )
        return found

    # {{{ reading the costs

    def operator(self, key: str) -> dict[str, Any] | None:
        return self.measured.get("operators", {}).get(key)

    def ns(self, key: str) -> float | None:
        """Nanoseconds per evaluation of the operator ``key`` (``exp.f64``)."""
        found = self.operator(key)
        if found is None:
            return None
        value = found.get("ns")
        return None if value is None else float(value)

    def madds(self, key: str) -> float | None:
        """The operator's cost in multiply-adds: over ``fma.f64``'s."""
        found = self.operator(key)
        if found is None:
            return None
        value = found.get("madds")
        return None if value is None else float(value)

    def _rate(self, table: str, size_key: str, footprint: float) -> float | None:
        rows = self.measured.get("memory", {}).get(table, [])
        points = sorted(
            (float(row[size_key]), float(row["gbps"]))
            for row in rows
            if row.get("gbps") is not None
        )
        if not points:
            return None
        if footprint <= points[0][0]:
            return points[0][1]
        if footprint >= points[-1][0]:
            return points[-1][1]
        for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
            if x0 <= footprint <= x1:
                t = (math.log(footprint) - math.log(x0)) / (math.log(x1) - math.log(x0))
                return y0 + t * (y1 - y0)
        return points[-1][1]

    def stream_gbps(self, footprint: float) -> float | None:
        """The stream's rate at ``footprint`` bytes, interpolated in log footprint."""
        return self._rate("stream", "bytes", footprint)

    def gather_gbps(self, table_bytes: float) -> float | None:
        """The gather's rate from a table of ``table_bytes``, interpolated."""
        return self._rate("gather", "table_bytes", table_bytes)

    # }}}


# }}}


# {{{ the identity


def _run(command: Sequence[str]) -> str:
    try:
        done = subprocess.run(
            list(command), capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout + done.stderr


def _toolchain() -> Any:
    from loopty.lower import _process_compiler

    return _process_compiler().toolchain


def _cc(toolchain: Any) -> list[str]:
    cc = toolchain.cc
    return list(cc) if isinstance(cc, list | tuple) else [str(cc)]


def c_toolchain(kernel: Any = None) -> dict[str, Any]:
    """The compiler and the flags loopty's C target builds with here.

    loopy's toolchain flags, then a kernel's own build options when a kernel
    is given (``-fwrapv`` always, ``-ffp-contract=off`` for an exact
    output), which is the command a build runs.
    """
    toolchain = _toolchain()
    cc = _cc(toolchain)
    version = _run([*cc, "--version"]).splitlines()
    options = []
    if kernel is not None:
        options = list(kernel.default_entrypoint.options.build_options or [])
    return {
        "cc": " ".join(cc),
        "version": version[0].strip() if version else "",
        "cflags": [str(flag) for flag in toolchain.cflags],
        "ldflags": [str(flag) for flag in getattr(toolchain, "ldflags", [])],
        "build_options": options,
    }


def compiler_kind(version: str) -> str:
    """``"clang"`` or ``"gcc"`` from a compiler's ``--version`` line; ``"cc"`` else."""
    text = version.lower()
    if "clang" in text:
        return "clang"
    if "gcc" in text or "free software foundation" in text or "(gcc)" in text:
        return "gcc"
    return "cc"


def build_isa(cc: Sequence[str], flags: Sequence[str]) -> dict[str, Any]:
    """The ISA a build under ``flags`` uses, read off the compiler's macros.

    ``march`` from ``-Q --help=target`` (GCC); ``fma`` and the width of a
    double vector from the predefined macros under the exact flags
    (``-dM -E``), which is decided, not measured.
    """
    macros = _run([*cc, *flags, "-dM", "-E", "-x", "c", os.devnull])
    defined = set(re.findall(r"#define (\w+)", macros))
    if "__AVX512F__" in defined:
        width = 8
    elif "__AVX__" in defined:
        width = 4
    elif "__SSE2__" in defined or "__ARM_NEON" in defined or "__aarch64__" in defined:
        width = 2
    else:
        width = 1
    march = None
    target = _run([*cc, *flags, "-Q", "--help=target"])
    found = re.search(r"-march=\s+(\S+)", target)
    if found:
        march = found.group(1)
    return {
        "march": march,
        "fma": "__FMA__" in defined or "__ARM_FEATURE_FMA" in defined,
        "vector_f64": width,
        "macros": sorted(
            name
            for name in defined
            if name
            in {
                "__SSE2__",
                "__AVX__",
                "__AVX2__",
                "__FMA__",
                "__AVX512F__",
                "__ARM_NEON",
                "__ARM_FEATURE_FMA",
                "__ARM_FEATURE_SVE",
                "__x86_64__",
                "__aarch64__",
                "__FAST_MATH__",
            }
        ),
    }


def hardware_isa() -> list[str]:
    """The ISA features of :data:`_FEATURES` the processor reports."""
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("flags", "Features")):
                have = set(line.split(":", 1)[1].split())
                return [feature for feature in _FEATURES if feature in have]
    return []


def cpu_model() -> str:
    """The processor's model name, from ``/proc/cpuinfo`` where there is one."""
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return _stdlib_platform.processor()


def libm() -> str:
    """The C library and its version, ``glibc 2.40``."""
    name, version = _stdlib_platform.libc_ver()
    return f"{name} {version}".strip() or "unknown"


def versions() -> dict[str, str]:
    out = {"python": _stdlib_platform.python_version()}
    for name in _PACKAGES:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            out[name] = importlib.metadata.version(name)
    return out


def identity(target: str = "c", threads: int = 1) -> dict[str, Any]:
    """What a platform's costs are costs of: hardware, build, versions, threads."""
    if target != "c":
        raise ValueError("a platform is measured on the C target in this pass")
    toolchain = c_toolchain()
    cc = toolchain["cc"].split()
    flags = [*toolchain["cflags"], "-fwrapv"]
    return {
        "target": target,
        "machine": _stdlib_platform.machine(),
        "cpu": cpu_model(),
        "hardware_isa": hardware_isa(),
        "build_isa": build_isa(cc, flags),
        "toolchain": {
            "cc": toolchain["cc"],
            "version": toolchain["version"],
            "cflags": toolchain["cflags"],
            "kernel_flags": ["-fwrapv"],
            "contraction": (
                "per kernel: off (-ffp-contract=off) where an output is exact, "
                "the compiler's default otherwise"
            ),
        },
        "libm": libm(),
        "versions": versions(),
        "threads": threads,
    }


def label_of(found: Mapping[str, Any]) -> str:
    """A label from the identity alone: the machine and the build's ISA."""
    build = found.get("build_isa", {})
    parts = [str(found.get("machine", ""))]
    if build.get("march"):
        parts.append(str(build["march"]))
    parts.append(f"{build.get('vector_f64', 1)}-wide")
    parts.append("fma" if build.get("fma") else "no fma")
    return " ".join(part for part in parts if part)


# }}}


# {{{ measuring


def caches() -> list[dict[str, Any]]:
    """The first processor's caches, from ``/sys``, where readable."""
    out = []
    base = Path("/sys/devices/system/cpu/cpu0/cache")
    with contextlib.suppress(OSError):
        for entry in sorted(base.glob("index*")):
            try:
                level = int((entry / "level").read_text().strip())
                kind = (entry / "type").read_text().strip()
                size = (entry / "size").read_text().strip()
            except (OSError, ValueError):
                continue
            match = re.fullmatch(r"(\d+)([KMG]?)", size)
            if not match:
                continue
            scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[match.group(2)]
            out.append(
                {"level": level, "type": kind, "bytes": int(match.group(1)) * scale}
            )
    return out


def _timed_one(
    prepared: Mapping[str, Any], rounds: int, repeat: int, seed: int
) -> dict[str, Any]:
    from loopty.timing import timed

    return timed(prepared, warmup=3, rounds=rounds, repeat=repeat, seed=seed)


def measure(
    target: str = "c",
    threads: int = 1,
    *,
    quick: bool = False,
    label: str | None = None,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> Platform:
    """The platform of this machine and build, measured with loopty kernels.

    Each operator over ``2**14`` elements (``2**12`` with ``quick``), its
    argument drawn in its range; the stream at footprints from ``2**12`` to
    ``2**28`` bytes, doubling (to ``2**22`` with ``quick``); the gather from
    tables of ``2**12`` to ``2**26`` bytes (to ``2**18``). A call of loopy's
    executor costs tens of microseconds in Python before the compiled code
    runs, which at a few kilobytes is all a stream call would measure: the
    call of the smallest stream, sixteen elements, is timed as that overhead
    and taken off every stream and gather time, and a footprint whose time is
    less than twice the overhead is not resolved (no rate, a note). An
    operator whose net time over the copy is less than the overhead is
    marked as not resolved too (``resolved`` false, a note): its cost is
    still given, but it is inside the noise of the call. Each kernel's first
    call is kept apart (its build, unless loopy's caches held it), it is
    called three times untimed,
    then timed in three rounds of fifteen calls with the kernels shuffled in
    each round (one round of five with ``quick``); per kernel the median of
    the rounds' medians and the interquartile range, and ``noisy`` where the
    calls vary by more than five percent. Single thread: the caller pins the
    process and sets ``OMP_NUM_THREADS=1``; the affinity and the load before
    and after are recorded.
    """
    from loopty.microbench import (
        kernels,
        micro_copy,
        micro_gather,
        micro_stream,
        operators,
    )
    from loopty.schedule import Schedule
    from loopty.timing import machine_state, prepare

    say = progress or (lambda _text: None)
    rng = np.random.default_rng(seed)
    rounds, repeat = (1, 5) if quick else (3, 15)
    count = 2**12 if quick else 2**14
    before = machine_state()
    found = identity(target, threads)
    listed = operators()
    built = kernels(
        [micro_copy, micro_stream, micro_gather, *(op.body for op in listed)]
    )

    def scheduled(name: str) -> Any:
        return Schedule(built[name], target=target)

    calls: dict[str, Any] = {}
    first_call_seconds: dict[str, float] = {}
    say("compiling the operators")
    x = rng.uniform(1.0, 2.0, size=count)
    calls["copy"] = prepare(scheduled("micro_copy"), {"x": x, "y": np.zeros(count)})
    first_call_seconds["copy"] = calls["copy"].first_call_seconds
    for op in listed:
        low, high = op.domain
        arguments = {"x": rng.uniform(low, high, size=count), "y": np.zeros(count)}
        try:
            calls[op.key] = prepare(scheduled(op.body.__name__), arguments)
        except Exception as exc:  # noqa: BLE001 - an operator that does not build is said
            say(f"{op.key}: not measured: {type(exc).__name__}: {exc}")
            continue
        first_call_seconds[op.key] = calls[op.key].first_call_seconds
    say("timing the operators")
    times = _timed_one(calls, rounds, repeat, seed)
    copy_ns = times["copy"].median_of_rounds
    operators_out: dict[str, Any] = {}
    for op in listed:
        timing = times.get(op.key)
        if timing is None:
            continue
        per = (timing.median_of_rounds - copy_ns) / (count * op.per)
        low, high = timing.iqr
        entry: dict[str, Any] = {
            "real": op.real,
            "impl": op.impl,
            "range": list(op.domain),
            "ns": max(per, 0.0),
            "iqr_ns": [low / (count * op.per), high / (count * op.per)],
            "per_element": op.per,
            "first_call_s": first_call_seconds.get(op.key),
        }
        if per <= 0:
            entry["note"] = "no slower than the copy at this size"
        if timing.variation > 0.05:
            entry["noisy"] = True
        operators_out[op.key] = entry
    unit = operators_out.get("fma.f64", {}).get("ns")
    for entry in operators_out.values():
        entry["madds"] = entry["ns"] / unit if unit else None

    def stream_call(n: int) -> Any:
        return prepare(
            scheduled("micro_stream"),
            {
                "a": rng.uniform(1.0, 2.0, size=n),
                "b": rng.uniform(1.0, 2.0, size=n),
                "s": 0.5,
                "y": np.zeros(n),
            },
        )

    say("timing the call's overhead")
    smallest = stream_call(16)
    overhead_ns = _timed_one({"call": smallest}, rounds, repeat, seed)[
        "call"
    ].median_of_rounds
    del smallest
    for entry in operators_out.values():
        # the operator's own time, the copy's taken off: where it is less
        # than the call's overhead, the noise of the call is of its size
        net_ns = entry["ns"] * count * entry["per_element"]
        entry["net_ns"] = net_ns
        if not net_ns >= overhead_ns:
            entry["resolved"] = False
            entry.setdefault(
                "note",
                "net time within the call's overhead: not resolved at this size",
            )

    def rate(moved: int, timing: Any) -> dict[str, Any]:
        """``moved`` bytes over the time of a call less the overhead."""
        net_ns = timing.median_of_rounds - overhead_ns
        if not net_ns >= overhead_ns:
            return {"gbps": None, "note": "within the call's overhead"}
        return {"gbps": moved / net_ns}

    say("timing the stream")
    stream = []
    top = 22 if quick else 28
    for power in range(12, top + 1):
        footprint = 2**power
        n = max(footprint // 24, 16)
        prepared = stream_call(n)
        timing = _timed_one({"stream": prepared}, rounds, repeat, seed)["stream"]
        stream.append(
            {
                "bytes": 24 * n,
                **rate(24 * n, timing),
                "call_ns": timing.median_of_rounds,
                "noisy": timing.variation > 0.05,
            }
        )
        del prepared
    say("timing the gather")
    gather = []
    lookups = 2**14 if quick else 2**20
    top = 18 if quick else 26
    for power in range(12, top + 1):
        cells = max(2**power // 8, 1)
        arguments = {
            "t": rng.uniform(1.0, 2.0, size=cells),
            "idx": rng.integers(0, cells, size=lookups).astype(np.int64),
            "y": np.zeros(lookups),
        }
        prepared = prepare(scheduled("micro_gather"), arguments)
        timing = _timed_one({"gather": prepared}, rounds, repeat, seed)["gather"]
        net_ns = timing.median_of_rounds - overhead_ns
        gather.append(
            {
                "table_bytes": 8 * cells,
                **rate(8 * lookups, timing),
                "lookup_ns": net_ns / lookups if net_ns > 0 else None,
                "call_ns": timing.median_of_rounds,
                "noisy": timing.variation > 0.05,
            }
        )
        del prepared
    after = machine_state()
    measured = {
        "when": _now(),
        "repetitions": {"rounds": rounds, "calls": repeat, "warmup": 3},
        "elements": count,
        "operators": operators_out,
        "memory": {
            "caches": caches(),
            "call_overhead_ns": overhead_ns,
            "stream": stream,
            "gather": gather,
        },
        "state": {"before": before, "after": after},
    }
    derived = _derived(operators_out, measured["memory"])
    return Platform(
        label=label or label_of(found),
        identity=found,
        measured=measured,
        derived=derived,
    )


def _now() -> str:
    import datetime

    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _derived(operators: Mapping[str, Any], memory: Mapping[str, Any]) -> dict[str, Any]:
    """The machine balance: flops a multiply-add rate does per byte the stream moves."""
    fma = operators.get("fma.f64", {}).get("ns")
    if not fma:
        return {}
    flops_per_ns = 2.0 / fma
    sizes = {
        entry["level"]: entry["bytes"]
        for entry in memory.get("caches", [])
        if entry.get("type") in ("Data", "Unified")
    }
    probe = Platform(label="", identity={}, measured={"memory": dict(memory)})
    balance = {}
    for level in sorted(sizes):
        rate = probe.stream_gbps(sizes[level] / 2)
        if rate:
            balance[f"L{level}"] = flops_per_ns / rate
    largest = probe.stream_gbps(float("inf"))
    if largest:
        balance["dram"] = flops_per_ns / largest
    return {"balance_flops_per_byte": balance}


def synthetic(label: str = "synthetic") -> Platform:
    """A platform with made-up numbers, for tests: no machine was measured."""
    identity = {
        "target": "c",
        "machine": "synthetic",
        "cpu": "synthetic",
        "hardware_isa": [],
        "build_isa": {"march": None, "fma": False, "vector_f64": 2, "macros": []},
        "toolchain": {"cc": "cc", "version": "", "cflags": [], "kernel_flags": []},
        "libm": "synthetic",
        "versions": {},
        "threads": 1,
    }
    operators = {
        "add.f64": {"real": "+", "impl": "instruction", "ns": 0.3},
        "mul.f64": {"real": "*", "impl": "instruction", "ns": 0.3},
        "fma.f64": {"real": "a*b+c", "impl": "two roundings", "ns": 0.33},
        "div.f64": {"real": "/", "impl": "instruction", "ns": 2.0},
        "sqrt.f64": {"real": "sqrt", "impl": "instruction", "ns": 2.5},
        "pow.f64": {"real": "pow", "impl": "libm pow", "ns": 15.0},
        "exp.f64": {"real": "exp", "impl": "libm exp", "ns": 5.0},
        "log.f64": {"real": "log", "impl": "libm log", "ns": 5.0},
        "erf.f64": {"real": "erf", "impl": "libm erf", "ns": 10.0},
    }
    for entry in operators.values():
        entry["madds"] = entry["ns"] / 0.33
    memory = {
        "caches": [
            {"level": 1, "type": "Data", "bytes": 49152},
            {"level": 2, "type": "Unified", "bytes": 1048576},
        ],
        "stream": [
            {"bytes": 16384, "gbps": 90.0},
            {"bytes": 1048576, "gbps": 50.0},
            {"bytes": 268435456, "gbps": 12.0},
        ],
        "gather": [
            {"table_bytes": 16384, "gbps": 25.0},
            {"table_bytes": 67108864, "gbps": 2.0},
        ],
    }
    return Platform(
        label=label,
        identity=identity,
        measured={"operators": operators, "memory": memory},
        derived=_derived(operators, memory),
    )


# }}}

# vim: foldmethod=marker
