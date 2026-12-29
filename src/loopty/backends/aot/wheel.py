# SPDX-License-Identifier: MIT
"""Wheel-bundled pre-compiled AOT libraries with CPUID ISA dispatch & SHA-256.

At runtime, :func:`load_wheel_aot_bundle` detects the host CPU ISA via
:func:`~loopty.backends.c_isa_simd.detect_host_c_isa`, selects the highest
compatible pre-compiled shared library (e.g. ``x86_64_avx512 -> x86_64_avx2 ->
generic``), verifies its SHA-256 digest, and ``dlopen``s it in ``< 5 ms`` with
**zero ``cc`` invocation** and **zero ``loopy`` imports**. For editable/source
installs where pre-compiled wheel binaries are absent, it transparently falls
back to ``fallback_builder()`` with content-addressed on-disk caching.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module (eager or lazy).
- **Zero eager ``numpy``, ``islpy``, or ``c_isa_simd`` imports** at module load.
- **Fail-closed tamper detection**: a SHA-256 mismatch or missing manifest
  binary always raises :class:`~loopty.backends.aot.models.AOTVerificationError`
  and never silently falls back to recompilation.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import importlib.resources
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from loopty.backends.aot._wheel_build import (
        build_wheel_aot_artifacts as build_wheel_aot_artifacts,
    )
    from loopty.backends.aot._wheel_build import hatch_hook as hatch_hook
    from loopty.backends.aot._wheel_build import (
        make_hatch_build_hook as make_hatch_build_hook,
    )
    from loopty.backends.aot._wheel_build import (
        make_setuptools_build_ext as make_setuptools_build_ext,
    )
    from loopty.backends.aot._wheel_build import (
        run_build_ext_aot as run_build_ext_aot,
    )

from loopty.backends.aot.models import (
    _EXTERNAL_EVIDENCE_LABEL,
    _IDENT_RE,
    AOTBuildManifest,
    AOTCompilationError,
    AOTError,
    AOTExternalCModule,
    AOTExternalFuncEvidence,
    AOTExternalModuleEvidence,
    AOTKernelEvidence,
    AOTVerificationError,
    _sha256_file,
    _sha256_text,
)
from loopty.backends.aot.runtime import AOTLibrary

__all__ = [
    "AOTBundle",
    "LoadedWheelAOTBundle",
    "WHEEL_ISA_TARGETS",
    "WHEEL_MANIFEST_SCHEMA_VERSION",
    "WheelAOTBundleSpec",
    "WheelAOTManifest",
    "WheelBundleRecord",
    "WheelISAArtifact",
    "WheelISATarget",
    "build_wheel_aot_artifacts",
    "default_wheel_isa_targets",
    "hatch_hook",
    "load_wheel_aot_bundle",
    "make_hatch_build_hook",
    "make_setuptools_build_ext",
    "run_build_ext_aot",
    "select_wheel_isa",
]

#: Schema version written into wheel AOT ``manifest.json`` files.
WHEEL_MANIFEST_SCHEMA_VERSION: str = "1.0"

_ISA_PROBE_LOCK = threading.Lock()
_ISA_PROBE_CACHE: dict[tuple[str, tuple[str, ...]], bool] = {}

# ---------------------------------------------------------------------------
# ISA Target Profiles & Host CPUID Dispatch Ordering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WheelISATarget:
    """Named portable or ISA-specialized compilation target for wheel AOT builds."""

    name: str
    arch: str
    cflags: tuple[str, ...] = ()
    priority: int = 0
    description: str = ""

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"Invalid wheel ISA target name: {self.name!r}")

    def is_compatible(self, host: Any) -> bool:
        """Return whether ``host`` (:class:`HostCIsa`) can execute this target."""
        if self.name == "generic" or self.arch == "any":
            return True
        host_arch = str(getattr(host, "arch", "")).lower()
        if self.arch == "x86_64":
            if host_arch not in ("x86_64", "amd64"):
                return False
            if self.name == "x86_64_avx512":
                return bool(
                    getattr(host, "avx512f", False)
                    and getattr(host, "avx512bw", False)
                    and getattr(host, "avx512vl", False)
                    and getattr(host, "avx2", False)
                    and getattr(host, "fma", False)
                )
            if self.name == "x86_64_avx2":
                return bool(
                    getattr(host, "avx2", False) and getattr(host, "fma", False)
                )
            return True
        if self.arch == "aarch64":
            if host_arch not in ("aarch64", "arm64"):
                return False
            if self.name == "aarch64_dotprod":
                return bool(
                    getattr(host, "arm_neon", False)
                    and getattr(host, "arm_dotprod", False)
                )
            if self.name == "aarch64_neon":
                return bool(getattr(host, "arm_neon", False))
            return True
        return host_arch == self.arch


#: Canonical multi-ISA target registry ordered by ISA capability.
WHEEL_ISA_TARGETS: Mapping[str, WheelISATarget] = {
    "generic": WheelISATarget(
        name="generic",
        arch="any",
        cflags=(),
        priority=10,
        description="Portable baseline C99 (no host-specific SIMD flags)",
    ),
    "x86_64_avx2": WheelISATarget(
        name="x86_64_avx2",
        arch="x86_64",
        cflags=("-mavx2", "-mfma"),
        priority=50,
        description="x86-64 AVX2 + FMA",
    ),
    "x86_64_avx512": WheelISATarget(
        name="x86_64_avx512",
        arch="x86_64",
        cflags=("-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx2", "-mfma"),
        priority=80,
        description="x86-64 AVX-512 (F/BW/VL) + AVX2 + FMA",
    ),
    "aarch64_neon": WheelISATarget(
        name="aarch64_neon",
        arch="aarch64",
        cflags=(),
        priority=50,
        description="AArch64 baseline NEON",
    ),
    "aarch64_dotprod": WheelISATarget(
        name="aarch64_dotprod",
        arch="aarch64",
        cflags=("-march=armv8.2-a+dotprod",),
        priority=70,
        description="AArch64 NEON + DotProd",
    ),
}


def _detect_host_isa() -> Any:
    """Lazily query :func:`loopty.backends.c_isa_simd.detect_host_c_isa`."""
    from loopty.backends.c_isa_simd.common import detect_host_c_isa

    return detect_host_c_isa()


def _compiler_supports_flags(cc: str, flags: Sequence[str]) -> bool:
    """Probe whether ``cc`` can compile a minimal C99 unit with ``flags``."""
    key = (cc, tuple(flags))
    with _ISA_PROBE_LOCK:
        cached = _ISA_PROBE_CACHE.get(key)
        if cached is not None:
            return cached

    if not flags:
        ok = True
    else:
        with tempfile.TemporaryDirectory(prefix="loopty_isa_probe_") as tmp:
            src = Path(tmp) / "probe.c"
            obj = Path(tmp) / "probe.o"
            src.write_text(
                "int loopty_isa_probe(void) { return 0; }\n", encoding="utf-8"
            )
            res = subprocess.run(
                [cc, "-std=c99", "-fPIC", *flags, "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            ok = res.returncode == 0 and obj.is_file()

    with _ISA_PROBE_LOCK:
        _ISA_PROBE_CACHE[key] = ok
    return ok


def default_wheel_isa_targets(
    *,
    explicit_cc: str | None = None,
    host_arch: str | None = None,
) -> tuple[str, ...]:
    """Return host-appropriate ISA targets that the local C compiler can emit."""
    arch = (host_arch or platform.machine() or "unknown").lower()
    if arch in ("x86_64", "amd64"):
        candidates = ("generic", "x86_64_avx2", "x86_64_avx512")
    elif arch in ("aarch64", "arm64"):
        candidates = ("generic", "aarch64_neon")
    else:
        candidates = ("generic",)

    from loopty.backends.native_c import find_c_compiler

    cc = find_c_compiler(explicit_cc)
    if cc is None:
        return ("generic",)
    supported = [
        name
        for name in candidates
        if _compiler_supports_flags(cc, WHEEL_ISA_TARGETS[name].cflags)
    ]
    return tuple(supported) if supported else ("generic",)


def select_wheel_isa(
    available_isas: Sequence[str] | Mapping[str, Any],
    *,
    host_isa: Any = None,
    isa_override: str | None = None,
) -> str | None:
    """Select the highest compatible ISA from ``available_isas`` for ``host_isa``."""
    avail = (
        tuple(available_isas.keys())
        if isinstance(available_isas, Mapping)
        else tuple(available_isas)
    )
    if not avail:
        return None
    if isa_override is not None:
        if isa_override not in avail:
            raise AOTError(
                f"Requested ISA override {isa_override!r} not present in wheel "
                f"bundle (available: {sorted(avail)!r})"
            )
        return isa_override

    host = _detect_host_isa() if host_isa is None else host_isa
    compatible = [
        (WHEEL_ISA_TARGETS[name].priority, name)
        for name in avail
        if name in WHEEL_ISA_TARGETS and WHEEL_ISA_TARGETS[name].is_compatible(host)
    ]
    if not compatible:
        return None
    compatible.sort(key=lambda pair: (-pair[0], pair[1]))
    return compatible[0][1]


# ---------------------------------------------------------------------------
# Manifest, Bundle Spec & Loaded Runtime Handle Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WheelAOTBundleSpec:
    """Specification of one named AOT bundle compiled into wheel artifacts."""

    name: str
    kernels: Any = None
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule = ()
    openmp: bool = True
    opt_level: int = 3
    arena_bytes: int | None = None
    verify_readback: bool | Literal["strict"] = True
    certify: bool = False
    strict_soundness: bool | None = None
    minimum_proof: str | None = None
    simd: bool = True
    unroll_pragmas: bool = True
    restrict: bool = True
    extra_flags: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(
                f"Invalid wheel AOT bundle name {self.name!r}; expected C identifier"
            )
        object.__setattr__(
            self, "extra_flags", tuple(str(f) for f in self.extra_flags if str(f))
        )


#: Ergonomic alias for :class:`WheelAOTBundleSpec`.
AOTBundle = WheelAOTBundleSpec


@dataclass(frozen=True)
class WheelISAArtifact:
    """Manifest metadata for one per-ISA compiled shared library."""

    isa: str
    arch: str
    filename: str
    sha256: str
    compile_flags: tuple[str, ...] = ()
    compiler: str = ""
    compiler_version: str = ""
    openmp: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "isa": self.isa,
            "arch": self.arch,
            "filename": self.filename,
            "sha256": self.sha256,
            "compile_flags": list(self.compile_flags),
            "compiler": self.compiler,
            "compiler_version": self.compiler_version,
            "openmp": self.openmp,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WheelISAArtifact:
        return cls(
            isa=str(data["isa"]),
            arch=str(data.get("arch", "any")),
            filename=str(data["filename"]),
            sha256=str(data["sha256"]),
            compile_flags=tuple(str(f) for f in data.get("compile_flags", ())),
            compiler=str(data.get("compiler", "")),
            compiler_version=str(data.get("compiler_version", "")),
            openmp=bool(data.get("openmp", False)),
        )


@dataclass(frozen=True)
class WheelBundleRecord:
    """Manifest record for one wheel-bundled AOT library across ISA targets."""

    name: str
    loopty_version: str
    platform: str
    isa_artifacts: Mapping[str, WheelISAArtifact]
    kernels: tuple[AOTKernelEvidence, ...] = ()
    external_functions: tuple[AOTExternalFuncEvidence, ...] = ()
    external_modules: tuple[AOTExternalModuleEvidence, ...] = ()
    evidence_summary: tuple[str, ...] = ()
    arena_bytes: int | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "loopty_version": self.loopty_version,
            "platform": self.platform,
            "arena_bytes": self.arena_bytes,
            "evidence_summary": list(self.evidence_summary),
            "isa_artifacts": {
                k: self.isa_artifacts[k].to_dict() for k in sorted(self.isa_artifacts)
            },
            "kernels": [k.to_dict() for k in self.kernels],
            "external_functions": [ef.to_dict() for ef in self.external_functions],
            "external_modules": [em.to_dict() for em in self.external_modules],
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WheelBundleRecord:
        isa_map = {
            str(k): WheelISAArtifact.from_dict(v)
            for k, v in sorted(data.get("isa_artifacts", {}).items())
        }
        return cls(
            name=str(data["name"]),
            loopty_version=str(data.get("loopty_version", "")),
            platform=str(data.get("platform", "")),
            isa_artifacts=isa_map,
            kernels=tuple(
                AOTKernelEvidence.from_dict(k) for k in data.get("kernels", ())
            ),
            external_functions=tuple(
                AOTExternalFuncEvidence.from_dict(ef)
                for ef in data.get("external_functions", ())
            ),
            external_modules=tuple(
                AOTExternalModuleEvidence.from_dict(em)
                for em in data.get("external_modules", ())
            ),
            evidence_summary=tuple(
                str(lbl) for lbl in data.get("evidence_summary", ())
            ),
            arena_bytes=(
                None if data.get("arena_bytes") is None else int(data["arena_bytes"])
            ),
            description=str(data.get("description", "")),
        )

    def to_aot_manifest(self, isa: str) -> AOTBuildManifest:
        art = self.isa_artifacts[isa]
        return AOTBuildManifest(
            name=self.name,
            target="c",
            kind="library",
            loopty_version=self.loopty_version,
            openmp=art.openmp,
            opt_level=3,
            march_native=False,
            arena_bytes=self.arena_bytes,
            compiler=art.compiler,
            compiler_version=art.compiler_version,
            compile_flags=art.compile_flags,
            artifacts={art.filename: art.sha256},
            kernels=self.kernels,
            external_functions=self.external_functions,
            external_modules=self.external_modules,
        )


@dataclass(frozen=True)
class WheelAOTManifest:
    """Deterministic SHA-256 manifest for wheel-bundled AOT shared libraries."""

    loopty_version: str
    bundles: Mapping[str, WheelBundleRecord] = field(default_factory=dict)
    schema_version: str = WHEEL_MANIFEST_SCHEMA_VERSION

    @property
    def bundle_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.bundles))

    def get_bundle(self, name: str) -> WheelBundleRecord:
        if name not in self.bundles:
            raise KeyError(
                f"Bundle {name!r} not found in wheel AOT manifest "
                f"(available: {list(self.bundle_names)!r})"
            )
        return self.bundles[name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "loopty_version": self.loopty_version,
            "bundles": {k: self.bundles[k].to_dict() for k in sorted(self.bundles)},
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WheelAOTManifest:
        bundle_map = {
            str(k): WheelBundleRecord.from_dict(v)
            for k, v in sorted(data.get("bundles", {}).items())
        }
        return cls(
            schema_version=str(
                data.get("schema_version", WHEEL_MANIFEST_SCHEMA_VERSION)
            ),
            loopty_version=str(data.get("loopty_version", "")),
            bundles=bundle_map,
        )

    @classmethod
    def from_json(cls, text: str) -> WheelAOTManifest:
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> WheelAOTManifest:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def verify_bundle(
        self,
        base_dir: str | Path,
        bundle_name: str,
        *,
        isa: str | None = None,
    ) -> None:
        """Verify SHA-256 digests for one ISA (or all ISAs) of ``bundle_name``."""
        root = Path(base_dir)
        record = self.get_bundle(bundle_name)
        targets = (
            (record.isa_artifacts[isa],)
            if isa is not None
            else tuple(record.isa_artifacts.values())
        )
        for art in targets:
            so_path = root / art.filename
            if not so_path.is_file():
                raise AOTVerificationError(
                    f"Wheel AOT binary missing: {art.filename!r} (in {root})"
                )
            actual = _sha256_file(so_path)
            if not hmac.compare_digest(actual, art.sha256):
                raise AOTVerificationError(
                    f"SHA-256 mismatch for wheel AOT binary {art.filename!r}: "
                    f"expected {art.sha256}, got {actual}"
                )

    def verify_all(self, base_dir: str | Path) -> None:
        for bname in self.bundle_names:
            self.verify_bundle(base_dir, bname)


class LoadedWheelAOTBundle(AOTLibrary):
    """Pre-compiled wheel AOT library loaded via ``dlopen`` with zero ``cc``."""

    def __init__(
        self,
        path: Path,
        cdll: ctypes.CDLL,
        manifest: AOTBuildManifest,
        *,
        bundle_name: str,
        selected_isa: str,
        from_wheel: bool,
        sha256: str,
        sha256_verified: bool,
        load_time_ms: float,
        evidence_summary: tuple[str, ...],
        wheel_manifest: WheelAOTManifest | None = None,
    ) -> None:
        super().__init__(path, cdll, manifest)
        self.bundle_name = bundle_name
        self.selected_isa = selected_isa
        self.from_wheel = from_wheel
        self.sha256 = sha256
        self.sha256_verified = sha256_verified
        self.load_time_ms = load_time_ms
        self.evidence_summary = evidence_summary
        self.wheel_manifest = wheel_manifest

    def __repr__(self) -> str:
        return (
            f"LoadedWheelAOTBundle(bundle={self.bundle_name!r}, "
            f"isa={self.selected_isa!r}, from_wheel={self.from_wheel!r}, "
            f"kernels={list(self.function_names)!r})"
        )


def _collect_evidence_summary(
    kernels: Sequence[AOTKernelEvidence],
    external_functions: Sequence[AOTExternalFuncEvidence],
    external_modules: Sequence[AOTExternalModuleEvidence],
) -> tuple[str, ...]:
    labels: set[str] = set()
    for ke in kernels:
        labels.update(ke.evidence_labels)
        if ke.readback_evidence_label == "readback-checked":
            labels.add("readback-checked")
        if ke.lean_evidence_label == "Lean-proved":
            labels.add("Lean-proved")
    if external_functions or external_modules:
        labels.add(_EXTERNAL_EVIDENCE_LABEL)
    return tuple(sorted(lbl for lbl in labels if lbl))


# ---------------------------------------------------------------------------
# Runtime Loader: CPUID ISA Dispatch + SHA-256 Verification + Editable Fallback
# ---------------------------------------------------------------------------


def _resolve_package_or_dir(package_or_dir: str | Path | ModuleType) -> Path | None:
    if isinstance(package_or_dir, Path):
        return package_or_dir if package_or_dir.is_dir() else None
    if isinstance(package_or_dir, ModuleType):
        try:
            cand = Path(str(importlib.resources.files(package_or_dir)))
            if cand.is_dir():
                return cand
        except Exception:  # noqa: BLE001
            pass
        mod_file = getattr(package_or_dir, "__file__", None)
        if mod_file and Path(mod_file).parent.is_dir():
            return Path(mod_file).parent
        return None

    raw = str(package_or_dir)
    if Path(raw).is_dir():
        return Path(raw)
    has_sep = os.sep in raw or (os.altsep is not None and os.altsep in raw)
    if has_sep or raw.startswith((".", "/", "~")):
        expanded = Path(raw).expanduser()
        return expanded if expanded.is_dir() else None
    try:
        p = Path(str(importlib.resources.files(raw)))
        return p if p.is_dir() else None
    except Exception:  # noqa: BLE001
        return None


def _default_fallback_cache_root() -> Path:
    from loopty.backends.c_cache import c_cache_dir

    base = c_cache_dir()
    if base is not None:
        return base / "wheel_fallback"
    return Path(tempfile.gettempdir()) / "loopty_wheel_aot_fallback"


def _load_verified_from_dir(
    base_dir: Path,
    bundle_name: str,
    *,
    verify_sha256: bool,
    isa_override: str | None,
    host_isa: Any,
    from_wheel: bool,
) -> LoadedWheelAOTBundle | None:
    """Load ``bundle_name`` from ``base_dir/manifest.json`` with zero ``cc``."""
    t0 = time.perf_counter()
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        wheel_manifest = WheelAOTManifest.load(manifest_path)
    except Exception as exc:  # noqa: BLE001
        raise AOTVerificationError(
            f"Malformed wheel AOT manifest at {manifest_path}: {exc}"
        ) from exc

    if bundle_name not in wheel_manifest.bundles:
        return None
    record = wheel_manifest.bundles[bundle_name]
    selected_isa = select_wheel_isa(
        record.isa_artifacts, host_isa=host_isa, isa_override=isa_override
    )
    if selected_isa is None:
        return None

    art = record.isa_artifacts[selected_isa]
    so_path = base_dir / art.filename
    if not so_path.is_file():
        raise AOTVerificationError(
            f"Wheel AOT binary missing for bundle {bundle_name!r} "
            f"(isa={selected_isa!r}): expected {art.filename!r} in {base_dir}"
        )

    actual_sha = art.sha256
    if verify_sha256:
        actual_sha = _sha256_file(so_path)
        if not hmac.compare_digest(actual_sha, art.sha256):
            raise AOTVerificationError(
                f"SHA-256 mismatch for wheel AOT binary {art.filename!r}: "
                f"expected {art.sha256}, got {actual_sha}"
            )

    cdll = ctypes.CDLL(str(so_path))
    load_ms = (time.perf_counter() - t0) * 1000.0
    return LoadedWheelAOTBundle(
        so_path,
        cdll,
        record.to_aot_manifest(selected_isa),
        bundle_name=bundle_name,
        selected_isa=selected_isa,
        from_wheel=from_wheel,
        sha256=actual_sha,
        sha256_verified=verify_sha256,
        load_time_ms=load_ms,
        evidence_summary=record.evidence_summary,
        wheel_manifest=wheel_manifest,
    )


def _run_fallback_builder(
    bundle_name: str,
    fallback_builder: Callable[[], Any],
    *,
    verify_sha256: bool,
    host_isa: Any,
    cache_fallback: bool,
    fallback_cache_dir: str | Path | None,
) -> Any:
    """Invoke ``fallback_builder()`` for editable installs, caching on disk."""
    from loopty.backends.aot._wheel_build import (
        _compile_tu_for_isa,
        _prepare_aot_spec_for_wheel,
        _prepare_stage_bundle_for_wheel,
    )
    from loopty.backends.aot.models import AOTBuildArtifact
    from loopty.backends.aot.prepare import _loopty_version
    from loopty.backends.native_c import find_c_compiler
    from loopty.backends.stage_bundle import (
        CompiledStageBundle,
        StageBundle,
        StageKernel,
    )

    t0 = time.perf_counter()
    built = fallback_builder()

    if isinstance(built, LoadedWheelAOTBundle):
        return built
    if isinstance(built, AOTLibrary):
        ev = _collect_evidence_summary(
            built.manifest.kernels,
            built.manifest.external_functions,
            built.manifest.external_modules,
        )
        return LoadedWheelAOTBundle(
            built.path,
            built._cdll,
            built.manifest,
            bundle_name=bundle_name,
            selected_isa="fallback",
            from_wheel=False,
            sha256=_sha256_file(built.path) if built.path.is_file() else "",
            sha256_verified=False,
            load_time_ms=(time.perf_counter() - t0) * 1000.0,
            evidence_summary=ev,
            wheel_manifest=None,
        )
    if isinstance(built, AOTBuildArtifact):
        lib = built.load(verify_sha256=verify_sha256)
        ev = _collect_evidence_summary(
            lib.manifest.kernels,
            lib.manifest.external_functions,
            lib.manifest.external_modules,
        )
        return LoadedWheelAOTBundle(
            lib.path,
            lib._cdll,
            lib.manifest,
            bundle_name=bundle_name,
            selected_isa="fallback",
            from_wheel=False,
            sha256=_sha256_file(lib.path),
            sha256_verified=verify_sha256,
            load_time_ms=(time.perf_counter() - t0) * 1000.0,
            evidence_summary=ev,
            wheel_manifest=None,
        )
    if isinstance(built, CompiledStageBundle):
        return built

    if isinstance(built, StageKernel):
        spec_obj: Any = built.bundle(name=bundle_name)
    elif isinstance(built, (StageBundle, WheelAOTBundleSpec)):
        spec_obj = built
    else:
        spec_obj = WheelAOTBundleSpec(name=bundle_name, kernels=built)

    host = _detect_host_isa() if host_isa is None else host_isa
    host_arch = str(getattr(host, "arch", platform.machine())).lower()
    host_candidates = [
        name for name, spec in WHEEL_ISA_TARGETS.items() if spec.is_compatible(host)
    ]
    best_isa = select_wheel_isa(host_candidates, host_isa=host) or "generic"
    version = _loopty_version()
    tu = (
        _prepare_stage_bundle_for_wheel(bundle_name, spec_obj)
        if isinstance(spec_obj, StageBundle)
        else _prepare_aot_spec_for_wheel(spec_obj)
    )

    key_payload = json.dumps(
        {
            "schema": WHEEL_MANIFEST_SCHEMA_VERSION,
            "version": version,
            "bundle": bundle_name,
            "isa": best_isa,
            "arch": host_arch,
            "platform": sys.platform,
            "openmp": tu.openmp,
            "opt_level": tu.opt_level,
            "cflags": list(tu.extra_cflags),
            "links": list(tu.link_lib_flags),
            "source_sha256": _sha256_text(tu.header_text + "\n" + tu.source_text),
            "ext_sha256": [
                (m.name, _sha256_text(s)) for m, s in tu.separate_ext_sources
            ],
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:20]

    if cache_fallback:
        cache_root = (
            Path(fallback_cache_dir)
            if fallback_cache_dir is not None
            else _default_fallback_cache_root()
        )
        cache_dir = cache_root / f"{bundle_name}_{best_isa}_{digest}"
        existing = _load_verified_from_dir(
            cache_dir,
            bundle_name,
            verify_sha256=verify_sha256,
            isa_override=best_isa,
            host_isa=host,
            from_wheel=False,
        )
        if existing is not None:
            return existing
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = Path(tempfile.mkdtemp(prefix=f"loopty_wheel_fb_{bundle_name}_"))

    cc = find_c_compiler(None)
    if cc is None:
        raise AOTCompilationError(
            "No working C99 compiler (gcc/clang/cc) found for fallback build"
        )
    isa_spec = WHEEL_ISA_TARGETS[best_isa]
    if not _compiler_supports_flags(cc, isa_spec.cflags):
        isa_spec = WHEEL_ISA_TARGETS["generic"]

    art = _compile_tu_for_isa(
        tu, isa=isa_spec, out_dir=cache_dir, explicit_cc=cc, version=version
    )
    record = WheelBundleRecord(
        name=bundle_name,
        loopty_version=version,
        platform=sys.platform,
        isa_artifacts={isa_spec.name: art},
        kernels=tu.kernels,
        external_functions=tu.external_functions,
        external_modules=tu.external_modules,
        evidence_summary=tu.evidence_summary,
        arena_bytes=tu.arena_bytes,
        description=tu.description,
    )
    manifest = WheelAOTManifest(loopty_version=version, bundles={bundle_name: record})
    tmp_manifest = cache_dir / f".manifest.json.{os.getpid()}.tmp"
    tmp_manifest.write_text(manifest.to_json() + "\n", encoding="utf-8")
    os.replace(tmp_manifest, cache_dir / "manifest.json")

    loaded = _load_verified_from_dir(
        cache_dir,
        bundle_name,
        verify_sha256=verify_sha256,
        isa_override=isa_spec.name,
        host_isa=host,
        from_wheel=False,
    )
    assert loaded is not None
    return loaded


def load_wheel_aot_bundle(
    package_or_dir: str | Path | ModuleType,
    bundle_name: str,
    *,
    fallback_builder: Callable[[], Any] | None = None,
    verify_sha256: bool = True,
    isa_override: str | None = None,
    host_isa: Any = None,
    cache_fallback: bool = True,
    fallback_cache_dir: str | Path | None = None,
) -> LoadedWheelAOTBundle | Any:
    """Load a pre-compiled wheel AOT bundle in ``< 5 ms`` with zero ``cc``."""
    base_dir = _resolve_package_or_dir(package_or_dir)
    if base_dir is not None:
        loaded = _load_verified_from_dir(
            base_dir,
            bundle_name,
            verify_sha256=verify_sha256,
            isa_override=isa_override,
            host_isa=host_isa,
            from_wheel=True,
        )
        if loaded is not None:
            return loaded

    if fallback_builder is not None:
        return _run_fallback_builder(
            bundle_name,
            fallback_builder,
            verify_sha256=verify_sha256,
            host_isa=host_isa,
            cache_fallback=cache_fallback,
            fallback_cache_dir=fallback_cache_dir,
        )

    if base_dir is None:
        raise FileNotFoundError(
            f"Wheel AOT directory/package {package_or_dir!r} not found "
            f"for bundle {bundle_name!r} and no fallback_builder was provided"
        )
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Wheel AOT manifest not found at {manifest_path} for bundle "
            f"{bundle_name!r} and no fallback_builder was provided"
        )
    raise AOTError(
        f"Wheel AOT bundle {bundle_name!r} has no compatible pre-compiled "
        f"binary in {base_dir} and no fallback_builder was provided"
    )


_LAZY_BUILD_EXPORTS: frozenset[str] = frozenset(
    {
        "_cli_aot_wheel_build",
        "_register_cli_subparser",
        "build_wheel_aot_artifacts",
        "hatch_hook",
        "make_hatch_build_hook",
        "make_setuptools_build_ext",
        "run_build_ext_aot",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_BUILD_EXPORTS:
        import importlib

        mod = importlib.import_module("loopty.backends.aot._wheel_build")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
