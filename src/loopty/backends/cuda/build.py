"""nvcc-to-cubin content-addressed builder, keeping ptxas logs and SASS beside it.

Builds are keyed by SHA-256 over source, flags, nvcc/host compiler versions,
nvcc environment variables, and explicit include trees, cached under
``<build_cache>/cuda/`` (owner-only permissions; ``LOOPTY_BUILD_CACHE=off`` uses
a temporary directory).
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.backends.cuda.arch import CudaArchSpec, parse_cuda_sm, resolve_cuda_arch

if TYPE_CHECKING:
    from loopty.diagnostics import DiagnosticsConfig, DiagnosticsInput

__all__ = [
    "Build",
    "build_cubin",
    "build_kernel",
    "include_digest",
    "key",
    "parse_cuda_sm",
    "supports_wgmma_arch",
]


def supports_wgmma_arch(arch: str) -> bool:
    """Return ``True`` iff ``arch`` supports Hopper ``sm_90a`` WGMMA PTX."""
    return resolve_cuda_arch(arch).supports("wgmma")

#: The flags of every build, before the architecture and the include paths.
FLAGS = (
    "-cubin",
    "-std=c++17",
    "-O3",
    "-DNDEBUG",
    "--expt-relaxed-constexpr",
    "-Xptxas",
    "-v,-warn-spills,-warn-lmem-usage",
    "-lineinfo",
)

#: Bumped when what a kept build holds changes, so that no old one is read.
_FORMAT = 2

#: The environment variables nvcc, or the host compiler under it, reads flags
#: or header search paths from.
_NVCC_ENVIRONMENT = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH",
                     "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH")

_OPT_FLAG_RE = re.compile(r"^-O(?:[0-3sfg]|fast|z)?$")


def _has_flag_pair(flags: Sequence[str], opt: str, val: str) -> bool:
    """Return ``True`` when the adjacent pair ``(opt, val)`` already appears."""
    return any(
        flags[i] == opt and i + 1 < len(flags) and flags[i + 1] == val
        for i in range(len(flags))
    )


def _apply_cuda_diagnostic_flags(
    base_flags: Sequence[str],
    cfg: DiagnosticsConfig,
    *,
    extra_flags: Sequence[str] = (),
) -> tuple[str, ...]:
    """Merge ``cuda_diagnostic_flags(cfg)`` onto ``base_flags`` cleanly.

    Preserves paired ``-Xptxas <val>`` tokens without duplicating flags already
    present in ``base_flags`` or ``extra_flags``. When ``-G`` (device debug
    symbols) is enabled in ``"debug"`` mode, strips ``-O<n>`` and ``-DNDEBUG``
    so device debugging and device assertions are not suppressed.
    """
    from loopty.diagnostics import cuda_diagnostic_flags

    diag_flags = cuda_diagnostic_flags(cfg)
    if not diag_flags:
        return tuple(base_flags)

    out = list(base_flags)
    if "-G" in diag_flags:
        out = [f for f in out if not _OPT_FLAG_RE.match(f) and f != "-DNDEBUG"]

    existing = (*out, *extra_flags)
    i = 0
    while i < len(diag_flags):
        flag = diag_flags[i]
        if flag == "-Xptxas" and i + 1 < len(diag_flags):
            val = diag_flags[i + 1]
            if not _has_flag_pair(existing, "-Xptxas", val):
                out.extend(("-Xptxas", val))
                existing = (*existing, "-Xptxas", val)
            i += 2
            continue
        if flag not in existing:
            out.append(flag)
            existing = (*existing, flag)
        i += 1
    return tuple(out)


@dataclass(frozen=True)
class Build:
    """A cubin, what the compiler said about it, and where it is kept.

    ``cubin`` is the cubin's bytes, read once: what is launched is these
    bytes, and :attr:`sha256` is their digest. ``directory`` is ``None`` when
    the build was not kept (``LOOPTY_BUILD_CACHE=off``).
    """

    key: str
    directory: Path | None
    cubin: bytes
    command: tuple[str, ...]
    ptxas_log: str
    sass: str
    cached: bool
    compile_time_ms: float = 0.0

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.cubin).hexdigest()

    @property
    def source_path(self) -> Path | None:
        """Path to the kept ``kernel.cu`` source file, if cached on disk."""
        return None if self.directory is None else self.directory / "kernel.cu"

    @property
    def binary_path(self) -> Path | None:
        """Path to the kept ``kernel.cubin`` binary, if cached on disk."""
        return None if self.directory is None else self.directory / "kernel.cubin"


@functools.cache
def _version(program: str) -> str:
    """``program --version``, all of it."""
    done = subprocess.run([program, "--version"], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{program} --version failed:\n{done.stdout}{done.stderr}")
    return done.stdout + done.stderr


def _program(name: str, what: str) -> str:
    """The absolute path of ``name`` on ``PATH`` (or as given), refused in words."""
    found = shutil.which(name)
    if found is None:
        raise FileNotFoundError(
            f"no {what} named {name!r} on PATH; the CUDA target builds with "
            "the CUDA toolkit's nvcc and "
            "a host C++ compiler nvcc accepts"
        )
    return str(Path(found).resolve())


def _gcc_major_version(compiler_path: str) -> int | None:
    """Return the GCC major version from ``--version`` output, or ``None``."""
    try:
        text = _version(compiler_path)
    except Exception:  # noqa: BLE001
        return None
    first = text.splitlines()[0] if text else ""
    if "g++" not in first.lower() and "gcc" not in first.lower():
        return None
    m = re.search(r"\)\s+(\d+)\.\d+", first) or re.search(r"\b(\d+)\.\d+\.\d+", first)
    return int(m.group(1)) if m else None


def _nvcc_major_version(nvcc_path: str) -> int | None:
    """Return the CUDA toolkit major version from ``nvcc --version``, or ``None``."""
    try:
        text = _version(nvcc_path)
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"release\s+(\d+)\.\d+", text)
    return int(m.group(1)) if m else None


def host_compiler() -> str:
    """The host compiler nvcc is told to use: ``LOOPTY_NVCC_CCBIN``, else ``g++``."""
    explicit = os.environ.get("LOOPTY_NVCC_CCBIN", "").strip()
    if explicit:
        return _program(explicit, "host C++ compiler")
    default = _program("g++", "host C++ compiler")
    major = _gcc_major_version(default)
    if major is not None and major > 15 and shutil.which("g++-15") is not None:
        return _program("g++-15", "host C++ compiler")
    return default


def _select_host_compiler(nvcc_path: str) -> tuple[str, tuple[str, ...]]:
    """Return ``(ccbin_path, compat_flags)`` for ``nvcc_path``."""
    explicit = os.environ.get("LOOPTY_NVCC_CCBIN", "").strip()
    if explicit:
        return _program(explicit, "host C++ compiler"), ()
    ccbin = host_compiler()
    gcc_major, nvcc_major = _gcc_major_version(ccbin), _nvcc_major_version(nvcc_path)
    max_gcc = 14 if (nvcc_major is not None and nvcc_major <= 12) else 15
    flags = ("-allow-unsupported-compiler",) if (gcc_major or 0) > max_gcc else ()
    return ccbin, flags


def include_digest(include: Path) -> str:
    """SHA-256 over every file under ``include`` (its path and its bytes), in order."""
    if not include.is_dir():
        raise NotADirectoryError(include)
    digest = hashlib.sha256()
    for path in sorted(p for p in include.rglob("*") if p.is_file()):
        name = path.relative_to(include).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "little") + name)
        digest.update(len(data).to_bytes(8, "little") + data)
    return digest.hexdigest()


def key(source: str, flags: tuple[str, ...], *, nvcc: str, ccbin: str,
        include_dirs: tuple[Path, ...] = (),
        diagnostics_key: str = "off") -> str:
    """Hash the compiler inputs, including user-provided header trees."""
    digest = hashlib.sha256()

    parts: list[str] = [
        f"loopty cuda build {_FORMAT}",
        source,
        "\0".join(flags),
        nvcc,
        _version(nvcc),
        ccbin,
        _version(ccbin),
        *(f"{name}={os.environ.get(name, '')}" for name in _NVCC_ENVIRONMENT),
    ]
    if diagnostics_key and diagnostics_key != "off":
        parts.append(f"diagnostics={diagnostics_key}")
    for part in (*parts, *(include_digest(root) for root in include_dirs)):
        data = part.encode()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def _cache_root() -> Path | None:
    from loopty.backends import build_cache

    where = build_cache.location()
    return None if where is None else where / "cuda"


def _kept(directory: Path) -> Build | None:
    """The build kept in ``directory``, where every part of it is the user's alone."""
    from loopty.backends.build_cache import _not_alone

    names = ("kernel.cubin", "command.txt", "ptxas.log", "kernel.sass")
    try:
        if _not_alone(os.stat(directory)) is not None:
            return None
        values = {}
        for name in names:
            with (directory / name).open("rb") as file:
                if _not_alone(os.fstat(file.fileno())) is not None:
                    return None
                values[name] = file.read()
    except OSError:
        return None
    return Build(directory.name, directory, values["kernel.cubin"],
                 tuple(values["command.txt"].decode().split("\0")),
                 values["ptxas.log"].decode(), values["kernel.sass"].decode(),
                 cached=True)


def contraction_flags(source: str, given: tuple[str, ...] = ()) -> tuple[str, ...]:
    """``-fmad=false`` for the code of a kernel with an exact result.

    A flag in ``given`` that says it, or ``-use_fast_math``, which nvcc defines as
    ``-fmad=true`` and more, is left to the caller. The code guards itself then.
    """
    from loopty.backends.fast_math import CUDA_NO_CONTRACTION_NOTE

    says = any(re.match(r"--?(fmad|use_fast_math)", flag) for flag in given)
    exact = CUDA_NO_CONTRACTION_NOTE in source
    return ("-fmad=false",) if exact and not says else ()


def build_cubin(source: str, *, arch: str | CudaArchSpec, nvcc: str = "nvcc",
                include_dirs: tuple[Path, ...] = (),
                extra_flags: tuple[str, ...] = (),
                diagnostics: DiagnosticsInput = None,
                compiler_hints: Sequence[Any] = ()) -> Build:
    """Compile ``source`` to a cubin for ``arch``, or return the kept build."""
    from loopty.backends.build_cache import _alone
    from loopty.diagnostics import resolve_diagnostics

    eff_source = source
    eff_extra = tuple(extra_flags)
    if compiler_hints:
        from loopty.ir.compiler_hints import (
            apply_compiler_hints_to_source,
            collect_compiler_hint_cflags,
        )

        eff_source = apply_compiler_hints_to_source(
            eff_source, compiler_hints, target="cuda"
        )
        hint_flags = collect_compiler_hint_cflags(compiler_hints, target="cuda")
        if hint_flags:
            dedup_hints = tuple(f for f in hint_flags if f not in eff_extra)
            eff_extra = (*eff_extra, *dedup_hints)

    diag_cfg = resolve_diagnostics(diagnostics)
    roots = tuple(Path(d).resolve() for d in include_dirs)
    nvcc_path = _program(nvcc, "CUDA compiler")
    ccbin, compat_flags = _select_host_compiler(nvcc_path)
    compat = tuple(f for f in compat_flags if f not in eff_extra)
    exact = contraction_flags(eff_source, eff_extra)
    arch_spec = resolve_cuda_arch(arch)
    base_flags = _apply_cuda_diagnostic_flags(FLAGS, diag_cfg, extra_flags=eff_extra)
    flags = (
        *base_flags,
        *compat,
        *exact,
        *eff_extra,
        arch_spec.nvcc_arch_flag,
        "-ccbin",
        ccbin,
        *(flag for root in roots for flag in ("-I", str(root))),
    )
    name = key(
        eff_source,
        flags,
        nvcc=nvcc_path,
        ccbin=ccbin,
        include_dirs=roots,
        diagnostics_key=diag_cfg.cache_key(),
    )

    root = _cache_root()
    if root is not None:
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            root = None
    if root is not None and _alone(root) is None:
        root = None
    if root is not None:
        kept = _kept(root / name)
        if kept is not None:
            return kept

    parent = root if root is not None else None
    staging = Path(tempfile.mkdtemp(dir=parent, prefix=f".{name[:12]}-"))
    try:
        t0 = time.perf_counter()
        (staging / "kernel.cu").write_text(eff_source)
        command = (nvcc_path, *flags, "-o", str(staging / "kernel.cubin"),
                   str(staging / "kernel.cu"))
        done = subprocess.run(command, capture_output=True, text=True)
        log = done.stdout + done.stderr
        if done.returncode != 0:
            raise RuntimeError(f"nvcc failed (exit {done.returncode}):\n{log}")
        compile_ms = (time.perf_counter() - t0) * 1000.0
        cuobjdump_cand = Path(nvcc_path).with_name("cuobjdump")
        cuobjdump_bin = (
            str(cuobjdump_cand)
            if cuobjdump_cand.is_file()
            else shutil.which("cuobjdump")
        )
        if cuobjdump_bin is not None:
            sass = subprocess.run(
                [cuobjdump_bin, "-sass", str(staging / "kernel.cubin")],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        else:
            sass = ""
        cubin = (staging / "kernel.cubin").read_bytes()
        final = root / name if root is not None else None
        command = tuple(part.replace(str(staging), str(final or staging))
                        for part in command)
        if final is not None:
            (staging / "ptxas.log").write_text(log)
            (staging / "kernel.sass").write_text(sass)
            (staging / "command.txt").write_text("\0".join(command))
            for part in staging.iterdir():
                part.chmod(0o600)  # its owner's alone, whatever the umask
            try:
                staging.rename(final)
            except OSError:
                pass  # another process kept the same build first
            else:
                staging = None  # type: ignore[assignment]
        return Build(
            name,
            final,
            cubin,
            command,
            log,
            sass,
            cached=False,
            compile_time_ms=compile_ms,
        )
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def build_kernel(
    t_unit: Any,
    *,
    diagnostics: DiagnosticsInput = None,
    compiler_hints: Sequence[Any] = (),
    **kwargs: Any,
) -> Build:
    """The code loopy writes for ``t_unit``, built for its target's architecture.

    The target must name one (a :class:`~loopty.backends.cuda.target.CudaTarget`);
    loopy's own ``CudaTarget`` does not, and is refused in words.
    """
    import loopy as lp

    from loopty.verify.isl_reading import declining

    arch = getattr(t_unit.target, "arch", None)
    if arch is None:
        raise ValueError(
            "this kernel's target names no architecture to build for; make it "
            "with loopty.backends.cuda.CudaTarget(arch)"
        )
    if "arch" in kwargs:
        raise TypeError("build_kernel takes the architecture from the target")
    with declining():
        source = lp.generate_code_v2(t_unit).device_code()
    return build_cubin(
        source,
        arch=arch,
        diagnostics=diagnostics,
        compiler_hints=compiler_hints,
        **kwargs,
    )
