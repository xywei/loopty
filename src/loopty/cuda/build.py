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
* CUTLASS: the digest of its ``include/`` and the commit loopty could show
  for it (:func:`loopty.cuda.cutlass.checkout`), never a name taken on trust;
* loopty's own headers, byte for byte.

The cubin, the command, ptxas's log (``-Xptxas -v``) and ``cuobjdump
-sass``'s output are kept together in a directory named by the key, in
``cuda/`` under the build cache's directory (:mod:`loopty.build_cache`:
``LOOPTY_BUILD_CACHE``, else ``$XDG_CACHE_HOME/loopty/builds``), so that the
checks on ptxas's words (:func:`ptxas_findings`) read a kept build exactly as
they read a fresh one. The rules are the build cache's: the directory is made
for its owner alone, a directory or a file another user owns or may write is
not read, and ``LOOPTY_BUILD_CACHE=off`` builds in a temporary directory that
is removed after. A cubin is code the device runs, and is kept with the same
care as a pickle the host reads.

``sm_90a``, not ``sm_90``: CuTe compiles ``wgmma`` and ``setmaxnreg`` only for
the architecture-specific feature set, and without it a warpgroup MMA is an
invalid path at run time.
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

from loopty.cuda import INCLUDE_DIR

__all__ = ["Build", "Findings", "build_cubin", "build_kernel", "key", "ptxas_findings"]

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
_FORMAT = 1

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
            "the CUDA toolkit's nvcc (12.8 or later for sm_90a with CuTe) and "
            "a host C++ compiler nvcc accepts"
        )
    return str(Path(found).resolve())


def host_compiler() -> str:
    """The host compiler nvcc is told to use: ``LOOPTY_NVCC_CCBIN``, else ``g++``."""
    return _program(os.environ.get("LOOPTY_NVCC_CCBIN", "").strip() or "g++",
                    "host C++ compiler")


def _headers_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(INCLUDE_DIR.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(INCLUDE_DIR)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def key(source: str, flags: tuple[str, ...], *, nvcc: str, ccbin: str,
        cutlass: Any) -> str:
    """The build's key: a SHA-256 over every part listed in this module's doc."""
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
        cutlass.key(),
        _headers_digest(),
    )
    for part in parts:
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


def build_cubin(source: str, *, arch: str = "sm_90a", nvcc: str = "nvcc",
                extra_flags: tuple[str, ...] = ()) -> Build:
    """Compile ``source`` to a cubin for ``arch``, or return the kept build."""
    from loopty.build_cache import _alone
    from loopty.cuda import cutlass

    found = cutlass.find()
    nvcc_path = _program(nvcc, "CUDA compiler")
    ccbin = host_compiler()
    flags = (*FLAGS, *extra_flags, f"-arch={arch}", "-ccbin", ccbin,
             "-I", str(found.include), "-I", str(INCLUDE_DIR))
    name = key(source, flags, nvcc=nvcc_path, ccbin=ccbin, cutlass=found)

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
        sass = subprocess.run(
            [str(Path(nvcc_path).with_name("cuobjdump")), "-sass",
             str(staging / "kernel.cubin")],
            check=True, capture_output=True, text=True,
        ).stdout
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
            "with loopty.cuda.CudaTarget('sm_90a')"
        )
    if "arch" in kwargs:
        raise TypeError("build_kernel takes the architecture from the target")
    source = lp.generate_code_v2(t_unit).device_code()
    return build_cubin(source, arch=arch, **kwargs)


#: ptxas's words for a warpgroup MMA it could not keep asynchronous.
_SERIALIZED = re.compile(
    r"wgmma\.mma_async instructions are serialized|C75(04|09|10|14|20)")


@dataclass(frozen=True)
class Findings:
    """What ptxas and the SASS say about a build, as the tests read it."""

    serialized: tuple[str, ...]
    spills: tuple[str, ...]
    hgmma: int
    local_memory: int
    setmaxreg: int
    registers: tuple[str, ...]

    def failures(self, *, needs_setmaxreg: bool = False) -> list[str]:
        out = []
        if self.serialized:
            out.append("ptxas serialized the warpgroup MMA: " + self.serialized[0])
        if self.spills:
            out.append("spills or local memory: " + self.spills[0])
        if self.hgmma == 0:
            out.append("no HGMMA in the SASS")
        if self.local_memory:
            out.append(f"{self.local_memory} local-memory instructions in the SASS")
        if needs_setmaxreg and self.setmaxreg == 0:
            out.append("setmaxnreg asked for and no SETMAXREG in the SASS")
        return out


def ptxas_findings(build: Build) -> Findings:
    lines = build.ptxas_log.splitlines()
    serialized = tuple(line for line in lines if _SERIALIZED.search(line))
    spills = tuple(
        line for line in lines
        if re.search(r"\b[1-9]\d* bytes (spill (stores|loads)|stack frame)", line)
    )
    registers = tuple(line.strip() for line in lines
                      if "Used " in line and "registers" in line)
    sass = build.sass
    return Findings(
        serialized=serialized,
        spills=spills,
        hgmma=len(re.findall(r"\bHGMMA\b", sass)),
        local_memory=len(re.findall(r"\b(LDL|STL)\b", sass)),
        setmaxreg=len(re.findall(r"\bUSETMAXREG\b|\bSETMAXREG\b", sass)),
        registers=registers,
    )
