# SPDX-License-Identifier: MIT
"""Unified GCC/nvcc-style single-toggle diagnostics, telemetry, and debug symbols.

Flip one toggle (compile kwarg, context manager, or environment variable) to
configure compiler debug/optimization-report flags, persistent source keeping,
sanitizer instrumentation, compiler vectorization/spill feedback parsing,
provenance metadata, and call-timing telemetry uniformly across Loopty backends.

Precedence (highest to lowest):
1. Explicit ``diagnostics=`` kwarg on ``Schedule.compile(...)``,
   ``Schedule.compile_c(...)``, or ``StageBundle.compile(...)``.
2. Active context manager: ``with loopty.diagnostics.enable("perf"): ...``.
3. Environment variables: ``LOOPTY_DIAGNOSTICS=off|perf|debug|full``,
   ``LOOPTY_TELEMETRY=1``, ``LOOPTY_DEBUG=1``, ``LOOPTY_SANITIZE=1``.

Design invariants:
- Imports only the Python standard library at module load time.
- Zero compiler flags, zero source-keeping I/O, and zero call-timing overhead
  when ``mode == "off"`` (the default).
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "CallTelemetry",
    "CompilerFeedback",
    "DiagnosticsConfig",
    "DiagnosticsInput",
    "DiagnosticsMode",
    "KernelDiagnostics",
    "apply_c_diagnostic_flags",
    "asan_preload_path",
    "asan_runtime_loaded",
    "build_kernel_diagnostics",
    "c_diagnostic_flags",
    "cuda_diagnostic_flags",
    "current_diagnostics",
    "diagnostics_from_env",
    "enable",
    "ensure_sanitizer_loadable",
    "extract_schedule_precision_floor",
    "format_evidence_tier",
    "parse_compiler_feedback",
    "read_cached_diag_meta",
    "resolve_diagnostics",
]

DiagnosticsMode = Literal["off", "perf", "debug", "full"]

_VALID_MODES: frozenset[str] = frozenset({"off", "perf", "debug", "full"})
_TRUE_ENV_TOKENS: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_ENV_TOKENS: frozenset[str] = frozenset({"0", "false", "no", "off", "none", ""})
_OPT_FLAG_RE = re.compile(r"^-O(?:[0-3sfg]|fast|z)?$")

_DIAGNOSTICS_CTX: contextvars.ContextVar[DiagnosticsConfig | None] = (
    contextvars.ContextVar("loopty_diagnostics", default=None)
)


def _normalize_mode(raw: str) -> DiagnosticsMode:
    token = str(raw).strip().lower()
    if token in ("0", "false", "no", "none", "off"):
        return "off"
    if token in ("1", "true", "yes", "on", "perf", "telemetry"):
        return "perf"
    if token == "debug":
        return "debug"
    if token == "full":
        return "full"
    raise ValueError(
        f"Invalid diagnostics mode {raw!r}; expected one of "
        "'off', 'perf', 'debug', 'full'"
    )


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE_ENV_TOKENS


@dataclass(frozen=True)
class DiagnosticsConfig:
    """Immutable configuration for Loopty's unified diagnostics toggle.

    Modes:
    - ``"off"``: Release default. Adds zero compiler flags and records zero call
      timings.
    - ``"perf"``: Keeps ``-O3``, adds minimal debug line info and vectorization
      reports, and records per-call ``min`` / ``median`` / ``p95`` telemetry.
    - ``"debug"``: Emits ``-g -Og`` debug symbols for ``gdb``/``lldb``/``perf``
      and preserves the generated ``.c`` source file on disk.
    - ``"full"``: Emits ``-g`` + vectorization reports (keeping ``-O3``), keeps
      generated ``.c`` source on disk, and records per-call telemetry.
    """

    mode: DiagnosticsMode = "off"
    sanitize: bool = False
    keep_source: bool = False
    record_calls: bool = False

    def __init__(
        self,
        mode: DiagnosticsMode | str = "off",
        sanitize: bool = False,
        keep_source: bool | None = None,
        record_calls: bool | None = None,
    ) -> None:
        norm = _normalize_mode(mode)
        eff_keep = (
            (norm in ("debug", "full")) if keep_source is None else bool(keep_source)
        )
        eff_rec = (
            (norm in ("perf", "full")) if record_calls is None else bool(record_calls)
        )
        object.__setattr__(self, "mode", norm)
        object.__setattr__(self, "sanitize", bool(sanitize))
        object.__setattr__(self, "keep_source", eff_keep)
        object.__setattr__(self, "record_calls", eff_rec)

    @property
    def is_active(self) -> bool:
        """Whether any diagnostic, sanitizer, source, or telemetry feature is on."""
        return bool(
            self.mode != "off"
            or self.sanitize
            or self.keep_source
            or self.record_calls
        )

    def cache_key(self) -> str:
        """Cache-isolation key separating diagnostic builds from release builds."""
        if self.mode == "off" and not self.sanitize and not self.keep_source:
            return "off"
        return f"{self.mode}|san={int(self.sanitize)}|src={int(self.keep_source)}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "sanitize": self.sanitize,
            "keep_source": self.keep_source,
            "record_calls": self.record_calls,
        }


DiagnosticsInput = bool | str | DiagnosticsConfig | None


def diagnostics_from_env() -> DiagnosticsConfig:
    """Resolve :class:`DiagnosticsConfig` from ``LOOPTY_*`` environment variables.

    Recognizes:
    - ``LOOPTY_DIAGNOSTICS=off|perf|debug|full``
    - ``LOOPTY_TELEMETRY=1`` -> ``"perf"``
    - ``LOOPTY_DEBUG=1`` -> ``"debug"`` (with ``LOOPTY_TELEMETRY=1`` -> ``"full"``)
    - ``LOOPTY_SANITIZE=1`` -> ``sanitize=True``
    """
    sanitize = _env_truthy("LOOPTY_SANITIZE")
    raw_diag = os.environ.get("LOOPTY_DIAGNOSTICS")
    if raw_diag is not None and raw_diag.strip() != "":
        mode = _normalize_mode(raw_diag)
        return DiagnosticsConfig(mode=mode, sanitize=sanitize)

    want_tel = _env_truthy("LOOPTY_TELEMETRY")
    want_dbg = _env_truthy("LOOPTY_DEBUG")
    if want_tel and want_dbg:
        return DiagnosticsConfig(mode="full", sanitize=sanitize)
    if want_dbg:
        return DiagnosticsConfig(mode="debug", sanitize=sanitize)
    if want_tel:
        return DiagnosticsConfig(mode="perf", sanitize=sanitize)
    if sanitize:
        return DiagnosticsConfig(mode="debug", sanitize=True)
    return DiagnosticsConfig(mode="off")


def current_diagnostics() -> DiagnosticsConfig:
    """Return the active :class:`DiagnosticsConfig` (context manager > env var)."""
    ctx = _DIAGNOSTICS_CTX.get()
    if ctx is not None:
        return ctx
    return diagnostics_from_env()


def resolve_diagnostics(
    diagnostics: DiagnosticsInput = None,
) -> DiagnosticsConfig:
    """Resolve a compile-time ``diagnostics`` toggle (explicit > context > env)."""
    if diagnostics is None:
        return current_diagnostics()
    if isinstance(diagnostics, DiagnosticsConfig):
        return diagnostics
    if isinstance(diagnostics, bool):
        return DiagnosticsConfig("perf" if diagnostics else "off")
    if isinstance(diagnostics, str):
        return DiagnosticsConfig(diagnostics)
    raise TypeError(
        "diagnostics must be bool, str ('off'|'perf'|'debug'|'full'), "
        f"DiagnosticsConfig, or None; got {type(diagnostics).__name__}"
    )


@contextlib.contextmanager
def enable(
    mode: bool | str | DiagnosticsConfig = "perf",
    *,
    sanitize: bool | None = None,
    keep_source: bool | None = None,
    record_calls: bool | None = None,
) -> Iterator[DiagnosticsConfig]:
    """Context manager enabling Loopty diagnostics for all builds in scope.

    Example::

        with loopty.diagnostics.enable("perf"):
            fn = sched.compile("c")
            fn(x, y)
            print(fn.diagnostics.summary())
    """
    base = resolve_diagnostics(mode)
    if (
        sanitize is not None
        or keep_source is not None
        or record_calls is not None
    ):
        cfg = DiagnosticsConfig(
            mode=base.mode,
            sanitize=base.sanitize if sanitize is None else bool(sanitize),
            keep_source=base.keep_source if keep_source is None else bool(keep_source),
            record_calls=(
                base.record_calls if record_calls is None else bool(record_calls)
            ),
        )
    else:
        cfg = base
    token = _DIAGNOSTICS_CTX.set(cfg)
    try:
        yield cfg
    finally:
        _DIAGNOSTICS_CTX.reset(token)


# ---------------------------------------------------------------------------
# Compiler Flag Generation (CPU C99 & CUDA) + Sanitizer Load Safety
# ---------------------------------------------------------------------------


def c_diagnostic_flags(cc: str, cfg: DiagnosticsConfig) -> tuple[str, ...]:
    """Return C99 compiler diagnostic/debug/sanitizer flags for ``cc`` and ``cfg``."""
    from loopty.backends.toolchain import detect_compiler_kind

    if cfg.mode == "off" and not cfg.sanitize:
        return ()

    kind = detect_compiler_kind(cc)
    flags: list[str] = []

    if cfg.mode == "perf":
        if kind == "clang":
            flags.extend(
                (
                    "-gline-tables-only",
                    "-Rpass=loop-vectorize",
                    "-Rpass-missed=loop-vectorize",
                )
            )
        elif kind == "gcc":
            flags.extend(
                ("-g1", "-fopt-info-vec-optimized", "-fopt-info-vec-missed")
            )
        else:
            flags.append("-g1")
    elif cfg.mode == "debug":
        flags.extend(("-g", "-Og"))
    elif cfg.mode == "full":
        if kind == "clang":
            flags.extend(
                (
                    "-g",
                    "-Rpass=loop-vectorize",
                    "-Rpass-missed=loop-vectorize",
                )
            )
        elif kind == "gcc":
            flags.extend(
                ("-g", "-fopt-info-vec-optimized", "-fopt-info-vec-missed")
            )
        else:
            flags.append("-g")

    if cfg.sanitize:
        flags.extend(
            ("-fsanitize=address,undefined", "-fno-sanitize-recover=undefined")
        )

    return tuple(flags)


def apply_c_diagnostic_flags(
    base_flags: Sequence[str],
    cc: str,
    cfg: DiagnosticsConfig,
) -> tuple[str, ...]:
    """Merge :func:`c_diagnostic_flags` onto ``base_flags`` cleanly.

    When ``cfg.mode == "off"`` and ``not cfg.sanitize``, returns ``base_flags``
    deduplicated with zero added flags. When ``-Og`` is selected (``"debug"``),
    replaces any existing ``-O<n>`` flag so optimization level is unambiguous.
    """
    diag_flags = c_diagnostic_flags(cc, cfg)
    if not diag_flags:
        return tuple(dict.fromkeys(base_flags))

    out = list(base_flags)
    if "-Og" in diag_flags:
        out = [f for f in out if not _OPT_FLAG_RE.match(f)]
    for f in diag_flags:
        if f not in out:
            out.append(f)
    return tuple(dict.fromkeys(out))


def cuda_diagnostic_flags(cfg: DiagnosticsConfig) -> tuple[str, ...]:
    """Return ``nvcc`` diagnostic/debug/ptxas flags for ``cfg``."""
    if cfg.mode == "off":
        return ()
    if cfg.mode == "perf":
        return ("-lineinfo", "-Xptxas", "-v,-warn-spills,-warn-lmem-usage")
    if cfg.mode == "debug":
        return ("-g", "-G", "-lineinfo")
    # cfg.mode == "full"
    return ("-g", "-lineinfo", "-Xptxas", "-v,-warn-spills,-warn-lmem-usage")


def asan_runtime_loaded() -> bool:
    """Return ``True`` when the AddressSanitizer runtime is active in this process."""
    if sys.platform == "win32":
        return False
    try:
        return hasattr(ctypes.CDLL(None), "__asan_init")
    except OSError:
        return False


def asan_preload_path(cc: str | None = None) -> str | None:
    """Locate the shared AddressSanitizer runtime library for ``LD_PRELOAD``."""
    if sys.platform == "win32":
        return None
    candidates: list[str] = []
    if cc:
        candidates.append(cc)
    for fallback in ("gcc", "clang"):
        if fallback not in candidates:
            candidates.append(fallback)
    lib_name = "libasan.dylib" if sys.platform == "darwin" else "libasan.so"
    for comp in candidates:
        try:
            proc = subprocess.run(
                [comp, f"-print-file-name={lib_name}"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        out = proc.stdout.strip()
        if out and out != lib_name and Path(out).is_file():
            return out
    return None


def ensure_sanitizer_loadable(
    cflags: Sequence[str],
    cc: str,
    *,
    so_path: Path | None = None,
) -> None:
    """Guard against hard ASan abort when dlopening an ASan-instrumented ``.so``.

    On Linux/macOS, ``dlopen``ing a shared library built with
    ``-fsanitize=address`` into an uninstrumented Python process terminates the
    interpreter immediately unless ``libasan`` was preloaded. Raise an
    actionable :class:`RuntimeError` before ``ctypes.CDLL`` when ASan is absent.
    """
    needs_asan = any(
        f.startswith("-fsanitize=") and "address" in f.split("=", 1)[1].split(",")
        for f in cflags
    )
    if not needs_asan or asan_runtime_loaded():
        return
    preload = asan_preload_path(cc)
    env_var = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    hint = (
        f"{env_var}={preload} ASAN_OPTIONS=detect_leaks=0 {sys.executable} ..."
        if preload
        else f"{env_var}=<libasan> ASAN_OPTIONS=detect_leaks=0 {sys.executable} ..."
    )
    loc = f" ({so_path})" if so_path is not None else ""
    raise RuntimeError(
        f"Sanitized shared library{loc} was compiled with -fsanitize=address, "
        f"but the ASan runtime is not preloaded in this Python process. "
        f"Run Python with: {hint}"
    )


# ---------------------------------------------------------------------------
# Compiler Feedback Parsing (GCC, Clang, nvcc/ptxas)
# ---------------------------------------------------------------------------

_GCC_OPT_VEC_RE = re.compile(
    r":(?P<line>\d+)(?::\d+)?:\s*optimized:\s*(?P<msg>.*vectoriz.*)",
    re.IGNORECASE,
)
_GCC_MISSED_VEC_RE = re.compile(
    r":(?P<line>\d+)(?::\d+)?:\s*missed:\s*(?P<reason>.*vectoriz.*)",
    re.IGNORECASE,
)
_GCC_WIDTH_RE = re.compile(r"using\s+(?P<bytes>\d+)\s+byte\s+vectors", re.IGNORECASE)

_CLANG_VEC_RE = re.compile(
    r":(?P<line>\d+):\d+:\s*remark:\s*vectorized loop"
    r"(?:\s*\(vectorization width:\s*(?P<width>\d+)"
    r"(?:,\s*interleaved count:\s*(?P<interleave>\d+))?[^)]*\))?",
    re.IGNORECASE,
)
_CLANG_MISSED_RE = re.compile(
    r":(?P<line>\d+):\d+:\s*remark:\s*loop not vectorized"
    r"(?::\s*(?P<reason>[^\[\n]+))?",
    re.IGNORECASE,
)

_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function\s+'([^']+)'")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_PTXAS_SPILL_RE = re.compile(
    r"(?P<stack>\d+)\s+bytes\s+stack\s+frame,\s*"
    r"(?P<stores>\d+)\s+bytes\s+spill\s+stores,\s*"
    r"(?P<loads>\d+)\s+bytes\s+spill\s+loads",
    re.IGNORECASE,
)
_PTXAS_SMEM_RE = re.compile(r"(\d+)(?:\+(\d+))?\s+bytes\s+smem", re.IGNORECASE)
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem\[\d+\]", re.IGNORECASE)
_WARN_LINE_RE = re.compile(r":\s*warning:\s*(.+)$", re.IGNORECASE)


@dataclass(frozen=True)
class CompilerFeedback:
    """Structured compiler diagnostics parsed from GCC, Clang, or ``ptxas`` stderr."""

    compiler: str
    kernel_name: str | None = None
    vectorized_loops: tuple[dict[str, Any], ...] = ()
    missed_vectorizations: tuple[dict[str, Any], ...] = ()
    registers: int | None = None
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    shared_mem_bytes: int = 0
    const_mem_bytes: int = 0
    stack_frame_bytes: int = 0
    warnings: tuple[str, ...] = ()
    raw_diagnostics: str = ""

    @property
    def zero_spills(self) -> bool | None:
        """``True`` if ``ptxas`` reported zero spills, ``None`` if unavailable."""
        if self.registers is None:
            return None
        return self.spill_stores_bytes == 0 and self.spill_loads_bytes == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "compiler": self.compiler,
            "kernel_name": self.kernel_name,
            "vectorized_loops": list(self.vectorized_loops),
            "missed_vectorizations": list(self.missed_vectorizations),
            "registers": self.registers,
            "spill_stores_bytes": self.spill_stores_bytes,
            "spill_loads_bytes": self.spill_loads_bytes,
            "shared_mem_bytes": self.shared_mem_bytes,
            "const_mem_bytes": self.const_mem_bytes,
            "stack_frame_bytes": self.stack_frame_bytes,
            "warnings": list(self.warnings),
            "raw_diagnostics": self.raw_diagnostics,
        }

    def summary(self) -> str:
        parts: list[str] = []
        if self.vectorized_loops or self.missed_vectorizations:
            parts.append(
                f"{len(self.vectorized_loops)} vectorized, "
                f"{len(self.missed_vectorizations)} missed"
            )
        if self.registers is not None:
            parts.append(
                f"{self.registers} regs, spills={self.spill_stores_bytes}B/"
                f"{self.spill_loads_bytes}B, smem={self.shared_mem_bytes}B"
            )
        if self.warnings:
            parts.append(f"{len(self.warnings)} warning(s)")
        return "; ".join(parts) if parts else "no remarks"


def parse_compiler_feedback(
    stderr: str,
    *,
    compiler: str,
    kernel_name: str | None = None,
) -> CompilerFeedback:
    """Parse real GCC, Clang, or ``ptxas`` stderr into :class:`CompilerFeedback`."""
    text = (stderr or "").strip()
    vectorized: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    warns: list[str] = []

    for line in text.splitlines():
        if m := _CLANG_VEC_RE.search(line):
            vectorized.append(
                {
                    "line": int(m.group("line")),
                    "width": int(m.group("width")) if m.group("width") else None,
                    "interleave": (
                        int(m.group("interleave")) if m.group("interleave") else None
                    ),
                    "message": line.strip(),
                }
            )
        elif m := _CLANG_MISSED_RE.search(line):
            reason = (m.group("reason") or "unspecified").strip()
            missed.append(
                {
                    "line": int(m.group("line")),
                    "reason": reason,
                    "message": line.strip(),
                }
            )
        elif m := _GCC_OPT_VEC_RE.search(line):
            msg = m.group("msg").strip()
            wm = _GCC_WIDTH_RE.search(msg)
            vectorized.append(
                {
                    "line": int(m.group("line")),
                    "vector_bytes": int(wm.group("bytes")) if wm else None,
                    "message": msg,
                }
            )
        elif m := _GCC_MISSED_VEC_RE.search(line):
            missed.append(
                {
                    "line": int(m.group("line")),
                    "reason": m.group("reason").strip(),
                    "message": line.strip(),
                }
            )
        elif m := _WARN_LINE_RE.search(line):
            warns.append(m.group(1).strip())

    # Optional ptxas fields when parsing nvcc stderr.
    m_entry = _PTXAS_ENTRY_RE.search(text)
    m_regs = _PTXAS_REGS_RE.search(text)
    m_smem = _PTXAS_SMEM_RE.search(text)
    stack_frame = spill_stores = spill_loads = 0
    for m in _PTXAS_SPILL_RE.finditer(text):
        stack_frame = max(stack_frame, int(m.group("stack")))
        spill_stores += int(m.group("stores"))
        spill_loads += int(m.group("loads"))
    smem = (
        int(m_smem.group(1)) + (int(m_smem.group(2)) if m_smem.group(2) else 0)
        if m_smem
        else 0
    )
    cmem = sum(int(m.group(1)) for m in _PTXAS_CMEM_RE.finditer(text))

    return CompilerFeedback(
        compiler=compiler,
        kernel_name=kernel_name or (m_entry.group(1) if m_entry else None),
        vectorized_loops=tuple(vectorized),
        missed_vectorizations=tuple(missed),
        registers=int(m_regs.group(1)) if m_regs else None,
        spill_stores_bytes=spill_stores,
        spill_loads_bytes=spill_loads,
        shared_mem_bytes=smem,
        const_mem_bytes=cmem,
        stack_frame_bytes=stack_frame,
        warnings=tuple(warns),
        raw_diagnostics=text,
    )


# ---------------------------------------------------------------------------
# CallTelemetry & KernelDiagnostics
# ---------------------------------------------------------------------------


class CallTelemetry:
    """Lightweight per-handle call-latency telemetry (active only when enabled).

    When ``enabled=False`` (e.g. ``mode="off"``), compiled handles bypass
    recording completely so hot kernel calls incur zero ``perf_counter`` cost.
    """

    __slots__ = (
        "_calls",
        "_enabled",
        "_lock",
        "_max_ms",
        "_max_samples",
        "_min_ms",
        "_parent",
        "_samples_ms",
        "_total_ms",
    )

    def __init__(
        self,
        *,
        enabled: bool = False,
        max_samples: int = 10_000,
        parent: CallTelemetry | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._max_samples = max(1, int(max_samples))
        self._parent = parent
        self._lock = threading.Lock()
        self._calls: int = 0
        self._total_ms: float = 0.0
        self._min_ms: float = math.inf
        self._max_ms: float = 0.0
        self._samples_ms: list[float] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def total_ms(self) -> float:
        return self._total_ms

    @property
    def min_ms(self) -> float:
        return 0.0 if self._calls == 0 else self._min_ms

    @property
    def max_ms(self) -> float:
        return 0.0 if self._calls == 0 else self._max_ms

    @property
    def mean_ms(self) -> float:
        return 0.0 if self._calls == 0 else (self._total_ms / self._calls)

    @property
    def median_ms(self) -> float:
        with self._lock:
            if not self._samples_ms:
                return 0.0
            return float(statistics.median(self._samples_ms))

    @property
    def p95_ms(self) -> float:
        with self._lock:
            if not self._samples_ms:
                return 0.0
            ordered = sorted(self._samples_ms)
            n = len(ordered)
            if n == 1:
                return float(ordered[0])
            idx = 0.95 * (n - 1)
            lo = int(math.floor(idx))
            hi = min(n - 1, lo + 1)
            frac = idx - lo
            return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))

    def record(self, elapsed_ms: float) -> None:
        """Record one kernel invocation duration in milliseconds."""
        val = max(0.0, float(elapsed_ms))
        with self._lock:
            self._calls += 1
            self._total_ms += val
            if val < self._min_ms:
                self._min_ms = val
            if val > self._max_ms:
                self._max_ms = val
            if len(self._samples_ms) >= self._max_samples:
                # Keep the most recent half so percentiles stay bounded & fresh.
                del self._samples_ms[: self._max_samples // 2]
            self._samples_ms.append(val)
        if self._parent is not None and self._parent._enabled:
            self._parent.record(val)

    def reset(self) -> None:
        """Clear all recorded call counts and latency samples."""
        with self._lock:
            self._calls = 0
            self._total_ms = 0.0
            self._min_ms = math.inf
            self._max_ms = 0.0
            self._samples_ms.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "calls": self.calls,
            "total_ms": self.total_ms,
            "min_ms": self.min_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
        }

    def __repr__(self) -> str:
        return (
            f"CallTelemetry(enabled={self._enabled}, calls={self._calls}, "
            f"total_ms={self._total_ms:.3f})"
        )


@dataclass
class KernelDiagnostics:
    """Structured diagnostics, provenance, and call telemetry for a compiled handle."""

    mode: DiagnosticsMode
    kernel_name: str
    backend: str
    compiler: str
    compile_flags: tuple[str, ...]
    compile_time_ms: float
    source_path: Path | None = None
    binary_path: Path | None = None
    compiler_feedback: CompilerFeedback | None = None
    evidence_tier: str | None = None
    precision_floor: float | None = None
    numeric_lint_count: int | None = None
    telemetry: CallTelemetry = field(default_factory=CallTelemetry)
    sanitize: bool = False
    cache_hit: bool = False
    cache_tier: str | None = None

    def summary(self) -> str:
        """Render a concise ~10-line engineering diagnostics report."""
        flags_str = " ".join(self.compile_flags) if self.compile_flags else "(none)"
        lines: list[str] = [
            f"Loopty Diagnostics: {self.kernel_name} "
            f"(mode={self.mode}, backend={self.backend})",
            f"  Compiler : {self.compiler} | compile={self.compile_time_ms:.2f} ms"
            + (f" (cache={self.cache_tier})" if self.cache_tier else ""),
            f"  Flags    : {flags_str}",
        ]
        if self.binary_path is not None:
            lines.append(f"  Binary   : {self.binary_path}")
        if self.source_path is not None:
            lines.append(f"  Source   : {self.source_path}")
        if self.compiler_feedback is not None:
            lines.append(f"  Feedback : {self.compiler_feedback.summary()}")
        prov: list[str] = []
        if self.evidence_tier is not None:
            prov.append(f"evidence={self.evidence_tier}")
        if self.precision_floor is not None:
            prov.append(f"precision_floor={self.precision_floor:.3e}")
        if self.numeric_lint_count is not None:
            prov.append(f"numeric_lint={self.numeric_lint_count}")
        if self.sanitize:
            prov.append("sanitize=asan+ubsan")
        if prov:
            lines.append(f"  Provenance: {', '.join(prov)}")
        tel = self.telemetry
        if not tel.enabled:
            lines.append("  Telemetry: disabled (mode='off' or 'debug')")
        elif tel.calls == 0:
            lines.append("  Telemetry: 0 calls recorded")
        else:
            lines.append(
                f"  Telemetry: {tel.calls} calls | total={tel.total_ms:.3f} ms | "
                f"min={tel.min_ms:.3f} ms | median={tel.median_ms:.3f} ms | "
                f"p95={tel.p95_ms:.3f} ms"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "kernel_name": self.kernel_name,
            "backend": self.backend,
            "compiler": self.compiler,
            "compile_flags": list(self.compile_flags),
            "compile_time_ms": float(self.compile_time_ms),
            "source_path": (
                str(self.source_path) if self.source_path is not None else None
            ),
            "binary_path": (
                str(self.binary_path) if self.binary_path is not None else None
            ),
            "compiler_feedback": (
                self.compiler_feedback.to_dict()
                if self.compiler_feedback is not None
                else None
            ),
            "evidence_tier": self.evidence_tier,
            "precision_floor": self.precision_floor,
            "numeric_lint_count": self.numeric_lint_count,
            "telemetry": self.telemetry.to_dict(),
            "sanitize": self.sanitize,
            "cache_hit": self.cache_hit,
            "cache_tier": self.cache_tier,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


# ---------------------------------------------------------------------------
# Shared Backend Wiring Helpers
# ---------------------------------------------------------------------------


def format_evidence_tier(evidence: Any) -> str | None:
    """Summarize Loopty evidence labels (sequence or stage mapping) into one string."""
    if evidence is None:
        return None
    if isinstance(evidence, str):
        return evidence or None
    labels: list[str] = []
    if isinstance(evidence, Mapping):
        for vals in evidence.values():
            if isinstance(vals, str):
                if vals and vals not in labels:
                    labels.append(vals)
            elif isinstance(vals, Sequence):
                for item in vals:
                    s = str(item)
                    if s and s not in labels:
                        labels.append(s)
    elif isinstance(evidence, Sequence):
        for item in evidence:
            s = str(item)
            if s and s not in labels:
                labels.append(s)
    return " + ".join(labels) if labels else None


def extract_schedule_precision_floor(schedule: Any) -> float | None:
    """Read an already-computed precision floor from ``schedule`` if present."""
    if schedule is None:
        return None
    rep = getattr(schedule, "__dict__", {}).get("_precision_report")
    if rep is not None and hasattr(rep, "worst_error_bound"):
        return float(rep.worst_error_bound)
    return None


def read_cached_diag_meta(
    meta_path: Path,
    cfg: DiagnosticsConfig,
) -> tuple[Path | None, str]:
    """Read persisted ``(source_path, compiler_stderr)`` from a cache ``.meta.json``."""
    if cfg.mode == "off" and not cfg.keep_source and not cfg.sanitize:
        return None, ""
    if not meta_path.is_file():
        return None, ""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, ""
    raw_src = data.get("source_path")
    src_path: Path | None = None
    if cfg.keep_source and isinstance(raw_src, str) and raw_src:
        cand = Path(raw_src)
        if cand.is_file():
            src_path = cand
    stderr = str(data.get("compiler_stderr") or "")
    return src_path, stderr


def build_kernel_diagnostics(
    *,
    kernel_name: str,
    backend: str,
    compiler: str,
    compile_flags: Sequence[str],
    compile_time_ms: float,
    config: DiagnosticsConfig | None = None,
    source_path: Path | None = None,
    binary_path: Path | None = None,
    compiler_stderr: str = "",
    evidence: Any = None,
    precision_floor: float | None = None,
    numeric_lint_count: int | None = None,
    cache_hit: bool = False,
    cache_tier: str | None = None,
    parent_telemetry: CallTelemetry | None = None,
) -> KernelDiagnostics:
    """Construct a complete :class:`KernelDiagnostics` for any compiled handle."""
    cfg = config if config is not None else DiagnosticsConfig()
    feedback: CompilerFeedback | None = None
    if cfg.mode in ("perf", "full") or (
        cfg.mode == "debug" and compiler_stderr.strip()
    ):
        feedback = parse_compiler_feedback(
            compiler_stderr,
            compiler=compiler,
            kernel_name=kernel_name,
        )
    eff_source = source_path if cfg.keep_source else None
    return KernelDiagnostics(
        mode=cfg.mode,
        kernel_name=kernel_name,
        backend=backend,
        compiler=compiler,
        compile_flags=tuple(str(f) for f in compile_flags),
        compile_time_ms=float(compile_time_ms),
        source_path=eff_source,
        binary_path=binary_path,
        compiler_feedback=feedback,
        evidence_tier=format_evidence_tier(evidence),
        precision_floor=precision_floor,
        numeric_lint_count=numeric_lint_count,
        telemetry=CallTelemetry(enabled=cfg.record_calls, parent=parent_telemetry),
        sanitize=cfg.sanitize,
        cache_hit=bool(cache_hit),
        cache_tier=cache_tier,
    )
