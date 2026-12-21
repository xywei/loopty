"""nvcc to a cubin, kept by content, with ptxas's log and the SASS beside it.

A build is keyed by a SHA-256 over everything that decides the cubin's bytes
and that loopty can read:

* the source, and the flags (:data:`FLAGS`, the architecture, the include
  paths);
* nvcc: its path and ``nvcc --version``; and the ``NVCC_PREPEND_FLAGS`` and
  ``NVCC_APPEND_FLAGS`` it reads from the environment, and the header search
  paths (``CPATH``, ``CPLUS_INCLUDE_PATH``, ``C_INCLUDE_PATH``) the host
  compiler under it reads;
* the host compiler: its path and ``--version``. loopty always names it to
  nvcc with ``-ccbin``: ``LOOPTY_NVCC_CCBIN`` where set (nvcc refuses a host
  compiler newer than it knows, so a machine whose ``g++`` is too new names
  an older one there), else the ``g++`` on ``PATH``;
* each explicit include directory and the paths and bytes of all its files.

The cubin, the command, ptxas's log (``-Xptxas -v``) and ``cuobjdump
-sass``'s output are kept together in a directory named by the key, in
``cuda/`` under the build cache's directory (:mod:`loopty.build_cache`:
``LOOPTY_BUILD_CACHE``, else ``$XDG_CACHE_HOME/loopty/builds``), so that diagnostics
can read a kept build exactly as they read a fresh one. The directory is made
for its owner alone, a directory or a file another user owns or may write is
not read, and ``LOOPTY_BUILD_CACHE=off`` builds in a temporary directory that
is removed after. A cubin is code the device runs, and is kept with the same
care as a pickle the host reads.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "Build",
    "build_cubin",
    "build_kernel",
    "include_digest",
    "key",
    "parse_cuda_sm",
    "supports_wgmma_arch",
]


def parse_cuda_sm(arch: str) -> int:
    """Return the numeric SM architecture version (e.g. ``'sm_90a' -> 90``)."""
    match = re.fullmatch(r"sm_([0-9]+)[a-z]?", arch)
    if match is None:
        raise ValueError(f"invalid CUDA architecture {arch!r}")
    return int(match.group(1))


def supports_wgmma_arch(arch: str) -> bool:
    """Return ``True`` iff ``arch`` supports Hopper ``sm_90a`` WGMMA PTX."""
    match = re.fullmatch(r"sm_([0-9]+)([a-z]?)", arch)
    if match is None:
        raise ValueError(f"invalid CUDA architecture {arch!r}")
    return int(match.group(1)) == 90 and match.group(2) == "a"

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

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.cubin).hexdigest()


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
    """Return ``(ccbin_path, compat_flags)`` for ``nvcc_path``.

    On CUDA 13.x hosts where default ``g++`` is GCC 16+, automatically selects
    ``g++-15`` if available on ``PATH``, or appends
    ``-allow-unsupported-compiler`` when no older ``g++-15`` is installed.
    """
    explicit = os.environ.get("LOOPTY_NVCC_CCBIN", "").strip()
    if explicit:
        return _program(explicit, "host C++ compiler"), ()
    ccbin = host_compiler()
    gcc_major = _gcc_major_version(ccbin)
    nvcc_major = _nvcc_major_version(nvcc_path)
    max_gcc = 14 if (nvcc_major is not None and nvcc_major <= 12) else 15
    if gcc_major is not None and gcc_major > max_gcc:
        return ccbin, ("-allow-unsupported-compiler",)
    return ccbin, ()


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
        include_dirs: tuple[Path, ...] = ()) -> str:
    """Hash the compiler inputs, including user-provided header trees."""
    digest = hashlib.sha256()

    parts = (
        f"loopty cuda build {_FORMAT}",
        source,
        "\0".join(flags),
        nvcc,
        _version(nvcc),
        ccbin,
        _version(ccbin),
        *(f"{name}={os.environ.get(name, '')}" for name in _NVCC_ENVIRONMENT),
    )
    for part in (*parts, *(include_digest(root) for root in include_dirs)):
        data = part.encode()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def _cache_root() -> Path | None:
    from loopty import build_cache

    where = build_cache.location()
    return None if where is None else where / "cuda"


def _kept(directory: Path) -> Build | None:
    """The build kept in ``directory``, where every part of it is the user's alone."""
    from loopty.build_cache import _not_alone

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


def build_cubin(source: str, *, arch: str, nvcc: str = "nvcc",
                include_dirs: tuple[Path, ...] = (),
                extra_flags: tuple[str, ...] = ()) -> Build:
    """Compile ``source`` to a cubin for ``arch``, or return the kept build."""
    from loopty.build_cache import _alone

    roots = tuple(Path(d).resolve() for d in include_dirs)
    nvcc_path = _program(nvcc, "CUDA compiler")
    ccbin, compat_flags = _select_host_compiler(nvcc_path)
    compat = tuple(f for f in compat_flags if f not in extra_flags)
    flags = (*FLAGS, *compat, *extra_flags, f"-arch={arch}", "-ccbin", ccbin,
             *(flag for root in roots for flag in ("-I", str(root))))
    name = key(source, flags, nvcc=nvcc_path, ccbin=ccbin, include_dirs=roots)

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
        (staging / "kernel.cu").write_text(source)
        command = (nvcc_path, *flags, "-o", str(staging / "kernel.cubin"),
                   str(staging / "kernel.cu"))
        done = subprocess.run(command, capture_output=True, text=True)
        log = done.stdout + done.stderr
        if done.returncode != 0:
            raise RuntimeError(f"nvcc failed (exit {done.returncode}):\n{log}")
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
        return Build(name, final, cubin, command, log, sass, cached=False)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def build_kernel(t_unit: Any, **kwargs: Any) -> Build:
    """The code loopy writes for ``t_unit``, built for its target's architecture.

    The target must name one (a :class:`~loopty.cuda.target.CudaTarget`);
    loopy's own ``CudaTarget`` does not, and is refused in words.
    """
    import loopy as lp

    arch = getattr(t_unit.target, "arch", None)
    if arch is None:
        raise ValueError(
            "this kernel's target names no architecture to build for; make it "
            "with loopty.cuda.CudaTarget(arch)"
        )
    if "arch" in kwargs:
        raise TypeError("build_kernel takes the architecture from the target")
    source = lp.generate_code_v2(t_unit).device_code()
    return build_cubin(source, arch=arch, **kwargs)
