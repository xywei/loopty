"""Backend compiler feedback parsing (ptxas, clang -Rpass, wasm32) and inspection."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from loopty.backends.toolchain import C_FLAGS
from loopty.perf.profiler.device import (
    _is_wasm_relaxed,
    _normalize_target,
    _wasm_raw_target,
)


def _resolve_find_clang_binary() -> Callable[[], str | None]:
    import sys

    pkg = sys.modules.get("loopty.perf.profiler")
    if pkg is not None:
        return getattr(pkg, "_find_clang_binary", _find_clang_binary)
    return _find_clang_binary


@dataclass(frozen=True)
class CompilerFeedback:
    """Structured backend compiler diagnostics from ``ptxas`` or ``clang``.

    ``ptxas`` counts the bytes that a kernel spills, ``clang`` the instructions that
    do it (``spills`` and ``reloads``). ``failure`` says why there is no report, where
    the compiler is missing or refused the source. Then the zeros mean nothing.
    """

    compiler: str
    kernel_name: str | None = None
    registers: int | None = None
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    shared_mem_bytes: int = 0
    const_mem_bytes: int = 0
    stack_frame_bytes: int = 0
    spills: int | None = None
    reloads: int | None = None
    failure: str | None = None
    vectorized_loops: tuple[dict[str, Any], ...] = ()
    missed_vectorizations: tuple[dict[str, Any], ...] = ()
    raw_diagnostics: str = ""
    #: What the build did otherwise than its options say, and why.
    note: str = ""

    @property
    def zero_spills(self) -> bool | None:
        """Whether all values stayed in registers; None if the compiler did not say."""
        if self.failure or (self.registers is None and self.spills is None):
            return None
        return not (
            self.spill_stores_bytes
            or self.spill_loads_bytes
            or self.spills
            or self.reloads
        )

    def summary(self) -> str:
        lines = [f"### Compiler Feedback (`{self.compiler}`)"]
        if self.kernel_name:
            lines.append(f"- Kernel: `{self.kernel_name}`")
        if self.failure:
            lines.append(f"- No report: {self.failure}")
        if self.note:
            lines.append(f"- {self.note}")
        if self.spills is not None:
            lines.append(
                f"- Spills: **{self.spills}** stores / **{self.reloads}** loads"
            )
        if self.registers is not None:
            lines.extend(
                [
                    f"- Registers: **{self.registers}**, shared mem: "
                    f"**{self.shared_mem_bytes} B**, const mem: "
                    f"**{self.const_mem_bytes} B**",
                    f"- Spills: **{self.spill_stores_bytes} B** stores / "
                    f"**{self.spill_loads_bytes} B** loads "
                    f"(stack frame: {self.stack_frame_bytes} B)",
                ]
            )
        if self.vectorized_loops or self.missed_vectorizations:
            lines.append(
                f"- Vectorized loops: **{len(self.vectorized_loops)}**, "
                f"missed: **{len(self.missed_vectorizations)}**"
            )
            lines.extend(
                f"  - L{it['line']}: width={it.get('width')}, "
                f"interleave={it.get('interleave')}"
                for it in self.vectorized_loops[:5]
            )
            lines.extend(
                f"  - L{it['line']} missed: {it['reason']}"
                for it in self.missed_vectorizations[:5]
            )
        return "\n".join(lines)


_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function\s+'([^']+)'")


_PTXAS_SPILL_RE = re.compile(
    r"(?P<stack>\d+)\s+bytes\s+stack\s+frame,\s*"
    r"(?P<stores>\d+)\s+bytes\s+spill\s+stores,\s*"
    r"(?P<loads>\d+)\s+bytes\s+spill\s+loads",
    re.IGNORECASE,
)


_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)


_PTXAS_SMEM_RE = re.compile(r"(\d+)(?:\+(\d+))?\s+bytes\s+smem", re.IGNORECASE)


_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem\[\d+\]", re.IGNORECASE)


def parse_ptxas_output(text: str) -> CompilerFeedback:
    """Parse ``nvcc --ptxas-options=-v`` / ``-Xptxas -v`` diagnostic output."""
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
    return CompilerFeedback(
        compiler="ptxas",
        kernel_name=m_entry.group(1) if m_entry else None,
        registers=int(m_regs.group(1)) if m_regs else None,
        spill_stores_bytes=spill_stores,
        spill_loads_bytes=spill_loads,
        shared_mem_bytes=smem,
        const_mem_bytes=sum(int(m.group(1)) for m in _PTXAS_CMEM_RE.finditer(text)),
        stack_frame_bytes=stack_frame,
        raw_diagnostics=text,
    )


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


_CLANG_REGALLOC_RE = re.compile(
    r"remark:.*generated in function \[-Rpass-missed=regalloc\]"
)


_CLANG_SPILLS_RE = re.compile(r"(\d+) (?:folded )?(spills|reloads)\b")


def parse_clang_rpass(text: str) -> CompilerFeedback:
    """Parse the ``loop-vectorize`` and ``regalloc`` remarks of ``clang``.

    ``regalloc`` counts are read from the lines "generated in function", which include
    the loops of the function. Without any ``regalloc`` line the counts are ``None``.
    """
    vectorized: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    counts = {"spills": 0, "reloads": 0}
    counted = False
    for line in text.splitlines():
        if _CLANG_REGALLOC_RE.search(line):
            counted = True
            for number, what in _CLANG_SPILLS_RE.findall(line):
                counts[what] += int(number)
        elif m := _CLANG_VEC_RE.search(line):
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
            missed.append({"line": int(m.group("line")), "reason": reason})
    return CompilerFeedback(
        compiler="clang",
        spills=counts["spills"] if counted else None,
        reloads=counts["reloads"] if counted else None,
        vectorized_loops=tuple(vectorized),
        missed_vectorizations=tuple(missed),
        raw_diagnostics=text,
    )


def _is_wasm_module(obj: Any) -> bool:
    return (
        hasattr(obj, "wasm_bytes")
        and hasattr(obj, "c_source")
        and hasattr(obj, "exports")
    )


def _is_wasm_compiled(obj: Any) -> bool:
    return hasattr(obj, "module") and _is_wasm_module(obj.module)


def _find_clang_binary() -> str | None:
    search_dirs = [
        d
        for env in ("LLVM_PATH", "LLVM_BIN")
        if (val := os.environ.get(env))
        for d in (val, os.path.join(val, "bin"))
        if d == val or os.path.isdir(d)
    ]
    path = os.pathsep.join([*search_dirs, os.environ.get("PATH", "")])
    return shutil.which("clang", path=path)


def _compile_and_diag(
    prefix: str, src_name: str, obj_name: str, source: str, cmd_prefix: list[str]
) -> tuple[str, str | None]:
    """Compile ``source`` in a temp directory: the diagnostics, and why it failed."""
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        src_p, obj_p = Path(td) / src_name, Path(td) / obj_name
        src_p.write_text(source)
        done = subprocess.run(
            [*cmd_prefix, str(src_p), "-o", str(obj_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        text = done.stdout + "\n" + done.stderr
        if done.returncode == 0:
            return text, None
        name = Path(cmd_prefix[0]).name
        why = next((ln for ln in text.splitlines() if "error" in ln), text.strip())
        code = done.returncode
        return text, f"{name} refused the source (exit {code}): {why.strip()}"


def _inspect_wasm_compiler_feedback(
    source: str,
    *,
    raw_target: str,
    kernel_name: str | None = None,
    wasm_bytes: bytes | None = None,
) -> CompilerFeedback:
    """Run ``clang --target=wasm32`` (or ``zig cc``) with ``-Rpass=loop-vectorize``."""
    relaxed = _is_wasm_relaxed(raw_target)
    binary_note = ""
    if wasm_bytes is not None:
        try:
            from loopty.backends.wasm import inspect_wasm_binary

            info = inspect_wasm_binary(wasm_bytes)
            top = ", ".join(
                f"{k}={v}" for k, v in list(info["simd_opcode_breakdown"].items())[:6]
            )
            binary_note = (
                f"\n[wasm binary] {info['size_bytes']} B total, "
                f"{info['code_bytes']} B code, "
                f"{info['simd_opcode_count']} SIMD128 opcodes"
                + (f" ({top})" if top else "")
            )
        except Exception:  # noqa: BLE001
            binary_note = ""

    cmd_builder: list[str] | None = None
    if (clang := _resolve_find_clang_binary()()) is not None:
        cmd_builder = [
            clang,
            "--target=wasm32",
            "-O3",
            *C_FLAGS,
            "-msimd128",
            *(["-mrelaxed-simd"] if relaxed else []),
            "-mnontrapping-fptoint",
            "-mbulk-memory",
            "-msign-ext",
            "-ffreestanding",
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-c",
        ]
    else:
        from loopty.backends.wasm import detect_wasm_toolchain

        tc = detect_wasm_toolchain()
        if tc is not None and tc.kind == "zig":
            ext = "+relaxed_simd" if relaxed else ""
            mcpu = f"generic+simd128{ext}+nontrapping_fptoint+bulk_memory+sign_ext"
            cmd_builder = [
                tc.compiler,
                "cc",
                "-target",
                "wasm32-freestanding",
                f"-mcpu={mcpu}",
                "-O3",
                *C_FLAGS,
                "-Rpass=loop-vectorize",
                "-Rpass-missed=loop-vectorize",
                "-c",
            ]

    if cmd_builder is None:
        return CompilerFeedback(
            compiler="clang-wasm32",
            kernel_name=kernel_name,
            failure="no clang or zig on PATH",
            raw_diagnostics=(
                "wasm32 compiler (clang/zig) not found on PATH; "
                "skipping wasm32 -Rpass inspection" + binary_note
            ),
        )

    text, failure = _compile_and_diag(
        "loopty_wasm_rpass_", "kernel.c", "kernel.o", source, cmd_builder
    )
    diag = text.strip() + binary_note
    parsed = parse_clang_rpass(diag)
    return CompilerFeedback(
        compiler="clang-wasm32",
        kernel_name=kernel_name,
        spills=parsed.spills,
        reloads=parsed.reloads,
        failure=failure,
        vectorized_loops=parsed.vectorized_loops,
        missed_vectorizations=parsed.missed_vectorizations,
        raw_diagnostics=diag,
    )


def inspect_compiler_feedback(
    sched_or_code: Any, *, target: str | None = None, arch: str | None = None
) -> CompilerFeedback:
    """Invoke ``clang`` (host or ``wasm32``) or ``nvcc`` for real diagnostics."""
    kernel_name: str | None = None
    wasm_bytes: bytes | None = None
    note = ""
    if _is_wasm_compiled(sched_or_code):
        mod = sched_or_code.module
        note = str(getattr(mod, "fast_math_note", ""))
        source, wasm_bytes = str(mod.c_source), bytes(mod.wasm_bytes)
        kernel_name = str(getattr(sched_or_code, "kernel_name", "") or "") or None
        raw_target = target or _wasm_raw_target(mod)
    elif _is_wasm_module(sched_or_code):
        note = str(getattr(sched_or_code, "fast_math_note", ""))
        source = str(sched_or_code.c_source)
        wasm_bytes = bytes(sched_or_code.wasm_bytes)
        kernel_name = next(iter(getattr(sched_or_code, "exports", {}) or {}), None)
        raw_target = target or _wasm_raw_target(sched_or_code)
    elif isinstance(sched_or_code, str):
        source, raw_target = sched_or_code, target or "c"
    else:
        raw_target = target or getattr(sched_or_code, "target", "c")
        term = getattr(sched_or_code, "term", None)
        kernel_name = getattr(term, "name", None) or getattr(
            sched_or_code, "name", None
        )
        if _normalize_target(raw_target) == "wasm":
            from loopty.backends.wasm import emit_wasm_c

            source = emit_wasm_c(
                sched_or_code, simd128=True, relaxed_simd=_is_wasm_relaxed(raw_target)
            )
        else:
            from loopty.backends.executor import emit_code

            source = emit_code(sched_or_code)

    eff_target = _normalize_target(raw_target)
    if eff_target == "wasm":
        said = _inspect_wasm_compiler_feedback(
            source,
            raw_target=raw_target,
            kernel_name=kernel_name,
            wasm_bytes=wasm_bytes,
        )
        return replace(said, note=note)
    if eff_target == "cuda":
        if (nvcc := shutil.which("nvcc")) is None:
            return CompilerFeedback(
                compiler="ptxas",
                failure="no nvcc on PATH",
                raw_diagnostics="nvcc not found on PATH; skipping ptxas inspection",
            )
        from loopty.backends.cuda.build import (
            _select_host_compiler,
            contraction_flags,
        )
        from loopty.backends.lower import cuda_arch_of

        sm = arch or cuda_arch_of(
            target or getattr(sched_or_code, "__dict__", {}).get("_raw_target", "cuda")
        )
        try:
            ccbin, compat = _select_host_compiler(nvcc)
        except FileNotFoundError as error:
            return CompilerFeedback(compiler="ptxas", failure=str(error))
        cmd = [nvcc, "-cubin", "-O3", f"-arch={sm}", "--ptxas-options=-v"]
        cmd += [*compat, *contraction_flags(source), "-ccbin", ccbin]
        text, failure = _compile_and_diag(
            "loopty_ptxas_", "kernel.cu", "kernel.cubin", source, cmd
        )
        return replace(parse_ptxas_output(text), failure=failure)
    if (clang := _resolve_find_clang_binary()()) is not None:
        cmd = [
            clang,
            "-O3",
            *C_FLAGS,
            "-march=native",
            *(["-fopenmp-simd"] if "#pragma omp" in source else []),
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-Rpass-missed=regalloc",
            "-c",
        ]
        text, failure = _compile_and_diag(
            "loopty_rpass_", "kernel.c", "kernel.o", source, cmd
        )
        found = parse_clang_rpass(text)
        if failure is None and found.spills is None:
            found = replace(found, spills=0, reloads=0)  # nothing to remark on
        return replace(found, failure=failure)
    return CompilerFeedback(
        compiler="clang",
        failure="no clang on PATH",
        raw_diagnostics="clang not found on PATH; skipping -Rpass inspection",
    )
