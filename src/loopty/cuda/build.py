"""nvcc to a cubin, cached by content, with ptxas's log and the SASS kept.

A build is keyed by a SHA-256 over the source, the flags, ``nvcc
--version``, the CUTLASS headers' identity (``LOOPTY_CUTLASS_COMMIT`` when
set, else the path) and the text of loopty's own headers. The host
compiler is nvcc's default, or ``LOOPTY_NVCC_CCBIN``. The cubin, the
command, ptxas's log (``-Xptxas -v``) and ``cuobjdump -sass``'s output are
kept together under ``$XDG_CACHE_HOME/loopty/cuda/<key>/``, so the checks
on ptxas's warnings (:func:`ptxas_findings`) read a cached build exactly as
they read a fresh one.

``sm_90a``, not ``sm_90``: CuTe compiles ``wgmma`` and ``setmaxnreg`` only
for the architecture-specific feature set, and without it a warpgroup MMA is
an invalid path at run time.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from loopty.cuda import INCLUDE_DIR, cutlass_include_dir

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


@dataclass(frozen=True)
class Build:
    """A cubin and what the compiler said about it."""

    key: str
    directory: Path
    cubin: Path
    command: tuple[str, ...]
    ptxas_log: str
    sass: str
    cached: bool

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.cubin.read_bytes()).hexdigest()


@functools.cache
def nvcc_version(nvcc: str = "nvcc") -> str:
    return subprocess.run(
        [nvcc, "--version"], check=True, capture_output=True, text=True
    ).stdout


def _headers_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(INCLUDE_DIR.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(INCLUDE_DIR)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "loopty" / "cuda"


def build_cubin(source: str, *, arch: str = "sm_90a", nvcc: str = "nvcc",
                extra_flags: tuple[str, ...] = ()) -> Build:
    """Compile ``source`` to a cubin for ``arch``, or return the cached build."""
    cutlass = cutlass_include_dir()
    # nvcc refuses a host compiler newer than it knows; LOOPTY_NVCC_CCBIN
    # names one it accepts (g++-15 beside a default g++-16, say).
    ccbin = os.environ.get("LOOPTY_NVCC_CCBIN")
    flags = (*FLAGS, *extra_flags, f"-arch={arch}",
             *(("-ccbin", ccbin) if ccbin else ()),
             "-I", str(cutlass), "-I", str(INCLUDE_DIR))
    digest = hashlib.sha256()
    for part in (source, "\0".join(flags), nvcc_version(nvcc),
                 os.environ.get("LOOPTY_CUTLASS_COMMIT", str(cutlass)),
                 _headers_digest()):
        digest.update(part.encode())
        digest.update(b"\0")
    key = digest.hexdigest()
    directory = _cache_root() / key
    cubin = directory / "kernel.cubin"
    if cubin.is_file():
        return Build(key, directory, cubin,
                     tuple((directory / "command.txt").read_text().split("\0")),
                     (directory / "ptxas.log").read_text(),
                     (directory / "kernel.sass").read_text(), cached=True)

    staging = directory.with_name(key + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    (staging / "kernel.cu").write_text(source)
    command = (nvcc, *flags, "-o", str(staging / "kernel.cubin"), str(staging / "kernel.cu"))
    done = subprocess.run(command, capture_output=True, text=True)
    log = done.stdout + done.stderr
    (staging / "ptxas.log").write_text(log)
    if done.returncode != 0:
        raise RuntimeError(
            f"nvcc failed (exit {done.returncode}) on {staging / 'kernel.cu'}:\n{log}"
        )
    sass = subprocess.run(
        ["cuobjdump", "-sass", str(staging / "kernel.cubin")],
        check=True, capture_output=True, text=True,
    ).stdout
    (staging / "kernel.sass").write_text(sass)
    (staging / "command.txt").write_text("\0".join(command))
    shutil.rmtree(directory, ignore_errors=True)
    staging.rename(directory)
    return Build(key, directory, directory / "kernel.cubin",
                 tuple(c.replace(str(staging), str(directory)) for c in command),
                 log, sass, cached=False)


def build_kernel(t_unit: object, **kwargs: object) -> Build:
    """The code loopy writes for ``t_unit``, built for its target's architecture.

    The target must name one (a :class:`~loopty.cuda.target.CuteCudaTarget`);
    loopy's plain ``CudaTarget`` does not, and is refused in words.
    """
    import loopy as lp

    arch = getattr(t_unit.target, "arch", None)  # type: ignore[attr-defined]
    if arch is None:
        raise ValueError(
            "this kernel's target names no architecture to build for; make it "
            "with loopty.cuda.target.CuteCudaTarget('sm_90a')"
        )
    if "arch" in kwargs:
        raise TypeError("build_kernel takes the architecture from the target")
    source = lp.generate_code_v2(t_unit).device_code()
    return build_cubin(source, arch=arch, **kwargs)  # type: ignore[arg-type]


#: ptxas's words for a warpgroup MMA it could not keep asynchronous.
_SERIALIZED = re.compile(r"wgmma\.mma_async instructions are serialized|C75(04|09|10|14|20)")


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
    registers = tuple(line.strip() for line in lines if "Used " in line and "registers" in line)
    sass = build.sass
    return Findings(
        serialized=serialized,
        spills=spills,
        hgmma=len(re.findall(r"\bHGMMA\b", sass)),
        local_memory=len(re.findall(r"\b(LDL|STL)\b", sass)),
        setmaxreg=len(re.findall(r"\bUSETMAXREG\b|\bSETMAXREG\b", sass)),
        registers=registers,
    )
