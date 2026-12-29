# SPDX-License-Identifier: MIT
"""Evidence-gated compiler quirks registry, source transforms, and ABBA benchmarks.

When to use / Gotchas:
    - Use after algorithmic and ``Schedule`` tiling/vectorization wins are
      exhausted to test opt-in backend compiler heuristics (e.g.
      ``c_ftz_daz``, ``c_funroll_loops``, ``c_ivdep_pragma``,
      ``c_restrict_aligned``, ``ptxas_cutlass_symbol``, ``cuda_launch_bounds``).
    - Every trial in :func:`benchmark_quirks` enforces numerical output parity
      and interleaved ABBA timing; quirks with ``semantics="fp_relaxed"`` are
      skipped unless ``allow_fp_relaxed=True`` is passed explicitly.
    - Zero heavy top-level imports (stdlib only at module load time).

Example::

    from loopty.perf.quirks import benchmark_quirks, c_ftz_daz, c_funroll_loops

    report = benchmark_quirks(
        sched,
        {"x": x, "y": y},
        quirks=(c_funroll_loops, c_ftz_daz),
        allow_fp_relaxed=True,
    )
    print(report.summary())

Evidence:
    Exact quirks (``semantics="exact"``) are parity-checked; relaxed quirks
    (e.g. ``c_ftz_daz``) carry explicit ``fp_relaxed`` provenance.
"""

from __future__ import annotations

import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "BUILTIN_QUIRKS", "QUIRK_CATEGORIES", "QUIRK_SEMANTICS", "QUIRK_TARGETS",
    "AsmSummary", "CompilerQuirk", "QuirkReport", "QuirkTrialResult", "SassDiff",
    "benchmark_quirks", "c_ftz_daz", "c_funroll_loops", "c_ivdep_pragma",
    "c_no_trapping_math", "c_restrict_aligned", "compile_c_with_quirk",
    "cuda_launch_bounds", "diff_cuobjdump_sass", "disassemble_cuobjdump_sass",
    "extract_cuda_global_symbol", "get_quirk", "list_quirks",
    "ptxas_cutlass_symbol", "ptxas_maxrregcount", "quirk_candidates_for_target",
    "register_quirk", "summarize_objdump_asm", "unregister_quirk",
]

QUIRK_TARGETS: tuple[str, ...] = ("c", "cuda", "opencl", "wasm")
QUIRK_CATEGORIES: tuple[str, ...] = (
    "symbol_naming", "pragma", "compiler_flag", "fp_env", "launch_bounds",
)
QUIRK_SEMANTICS: tuple[str, ...] = ("exact", "fp_relaxed")

_CUDA_GLOBAL_RE = re.compile(
    r'(?m)^(?P<lead>[ \t]*(?:extern\s+"C"\s+)?__global__\s+'
    r"(?:__launch_bounds__\s*\([^)]*\)\s+)?"
    r"void\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?)"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P<tail>\s*\()"
)
_LAUNCH_BOUNDS_RE = re.compile(r"__launch_bounds__\s*\([^)]*\)")
_C_ENTRY_RE = re.compile(r"(?m)^void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{")


# {{{ Target normalization & source-level transforms


def _normalize_target(target: str) -> str:
    base = str(target).strip().lower().split(":", 1)[0]
    if base not in QUIRK_TARGETS:
        raise ValueError(
            f"unsupported quirk target {target!r}; expected one of {QUIRK_TARGETS}"
        )
    return base


def extract_cuda_global_symbol(source: str) -> str | None:
    """Return the last top-level CUDA ``__global__`` kernel symbol in ``source``."""
    matches = list(_CUDA_GLOBAL_RE.finditer(source))
    return matches[-1].group("name") if matches else None


def _prefix_cuda_global_symbol(source: str, prefix: str) -> str:
    if not prefix:
        return source
    return _CUDA_GLOBAL_RE.sub(
        lambda m: m.group(0)
        if m.group("name").startswith(prefix)
        else f"{m.group('lead')}{prefix}{m.group('name')}{m.group('tail')}",
        source,
    )


def _inject_cuda_launch_bounds(
    source: str, max_threads: int, min_blocks: int | None
) -> str:
    lb = (
        f"__launch_bounds__({max_threads}, {min_blocks})"
        if min_blocks is not None
        else f"__launch_bounds__({max_threads})"
    )

    def _repl(m: re.Match[str]) -> str:
        lead, name, tail = m.group("lead"), m.group("name"), m.group("tail")
        if _LAUNCH_BOUNDS_RE.search(lead):
            return f"{_LAUNCH_BOUNDS_RE.sub(lb, lead, count=1)}{name}{tail}"
        return f"{lead}{lb} {name}{tail}"

    return _CUDA_GLOBAL_RE.sub(_repl, source)


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth, i, n, in_str, comment = 0, open_idx, len(text), None, ""
    while i < n:
        ch, nxt = text[i], text[i + 1] if i + 1 < n else ""
        if comment == "//":
            comment = "" if ch == "\n" else "//"
        elif comment == "/*":
            if ch == "*" and nxt == "/":
                comment, i = "", i + 1
        elif in_str is not None:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        elif ch == "/" and nxt in ("/", "*"):
            comment, i = ch + nxt, i + 1
        elif ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unbalanced braces in C source")


def _split_c_entrypoint(source: str) -> tuple[str, str, str, str, str] | None:
    matches = list(_C_ENTRY_RE.finditer(source))
    if not matches:
        return None
    m = matches[-1]
    open_idx = m.end() - 1
    close_idx = _find_matching_brace(source, open_idx)
    return (
        source[: m.start()], m.group(1), m.group(2).strip(),
        source[open_idx + 1 : close_idx], source[close_idx + 1 :],
    )


def _prefix_c_entrypoint(source: str, prefix: str) -> str:
    parts = _split_c_entrypoint(source) if prefix else None
    if parts is None or parts[1].startswith(prefix):
        return source
    before, name, params, body, after = parts
    return f"{before}void {prefix}{name}({params})\n{{{body}}}{after}"


def _parse_c_param_list(params_str: str) -> list[tuple[str, bool, str]]:
    if not params_str or params_str == "void":
        return []
    parsed: list[tuple[str, bool, str]] = []
    for raw in params_str.split(","):
        text = " ".join(raw.strip().split())
        if not text:
            continue
        if "*" in text:
            left, right = text.rsplit("*", 1)
            rhs = [
                t for t in right.replace("__restrict__", " ")
                .replace("restrict", " ").split() if t and t != "const"
            ]
            if not rhs:
                raise ValueError(f"cannot parse C pointer param from {raw!r}")
            parsed.append((rhs[-1], True, f"{left.strip()} *"))
        else:
            tokens = text.split()
            if len(tokens) < 2:
                raise ValueError(f"cannot parse C scalar param from {raw!r}")
            parsed.append((tokens[-1], False, " ".join(tokens[:-1])))
    return parsed


def _inject_c_ivdep_pragma(source: str) -> str:
    lines = source.splitlines(keepends=True)
    for_re = re.compile(r"^([ \t]*)for\s*\(")
    unbraced_re = re.compile(r"^[ \t]*(?:for|if|while|else)\b.*[^;{}]\s*$")
    omp_simd_re = re.compile(r"^[ \t]*#pragma\s+omp\s+simd\b")
    ivdep_re = re.compile(r"^[ \t]*#pragma\s+(?:GCC\s+ivdep|clang\s+loop\b)")

    def _is_innermost(idx: int) -> bool:
        indent = len(for_re.match(lines[idx]).group(1))  # type: ignore[union-attr]
        for j in range(idx + 1, len(lines)):
            stripped = lines[j].strip()
            if not stripped:
                continue
            if stripped == "{":
                depth = 1
                for k in range(j + 1, len(lines)):
                    if for_re.match(lines[k]):
                        return False
                    depth += lines[k].count("{") - lines[k].count("}")
                    if depth <= 0:
                        return True
                return True
            if for_re.match(lines[j]):
                return False
            if ";" in stripped or len(lines[j]) - len(lines[j].lstrip(" \t")) <= indent:
                return True
        return True

    def _block(ind: str) -> list[str]:
        return [
            "#if defined(__clang__)\n", f"{ind}#pragma clang loop vectorize(enable)\n",
            "#elif defined(__GNUC__)\n", f"{ind}#pragma GCC ivdep\n", "#endif\n",
        ]

    out: list[str] = []
    for idx, line in enumerate(lines):
        if (m := for_re.match(line)) is not None and _is_innermost(idx):
            indent, prev = m.group(1), len(out) - 1
            while prev >= 0 and not out[prev].strip():
                prev -= 1
            if prev >= 0 and ivdep_re.match(out[prev]):
                pass
            elif prev >= 0 and omp_simd_re.match(out[prev]):
                out[prev : prev + 1] = _block(indent)
            elif prev < 0 or not unbraced_re.match(out[prev]):
                out.extend(_block(indent))
        out.append(line)
    return "".join(out)


def _inject_c_restrict_aligned(source: str, align: int) -> str:
    parts = _split_c_entrypoint(source)
    if parts is None:
        return source
    before, fn_name, params_str, body, after = parts
    params = _parse_c_param_list(params_str)
    ptr_params = [(name, ctype) for name, is_ptr, ctype in params if is_ptr]
    if not ptr_params:
        return source

    header = "" if "<stdint.h>" in before else "#include <stdint.h>\n"
    arg_names = ", ".join(name for name, _, _ in params)
    hints = "\n".join(
        f"  {name} = ({ctype})__builtin_assume_aligned({name}, {align});"
        for name, ctype in ptr_params
    )
    align_expr = " | ".join(f"(uintptr_t)({name})" for name, _ in ptr_params)
    afn, ufn = f"__loopty_aligned_{fn_name}", f"__loopty_unaligned_{fn_name}"
    return (
        f"{header}{before}"
        f"static void {afn}({params_str})\n{{\n"
        f"#if defined(__GNUC__) || defined(__clang__)\n{hints}\n#endif\n"
        f"{body}}}\n\n"
        f"static void {ufn}({params_str})\n{{{body}}}\n\n"
        f"void {fn_name}({params_str})\n{{\n"
        f"  if ((({align_expr}) & ((uintptr_t){align}u - 1u)) == 0u)\n"
        f"    {afn}({arg_names});\n"
        f"  else\n    {ufn}({arg_names});\n"
        f"}}{after}"
    )


def _inject_c_ftz_daz(source: str) -> str:
    parts = _split_c_entrypoint(source)
    if parts is None:
        return source
    before, fn_name, params_str, body, after = parts
    arg_names = ", ".join(name for name, _, _ in _parse_c_param_list(params_str))
    body_fn = f"__loopty_ftz_body_{fn_name}"
    mxcsr_hdr = (
        "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
        "#include <xmmintrin.h>\n"
        "#if defined(__SSE3__)\n#include <pmmintrin.h>\n#endif\n#endif\n"
    )
    return (
        f"{mxcsr_hdr}{before}"
        f"static void {body_fn}({params_str})\n{{{body}}}\n\n"
        f"void {fn_name}({params_str})\n{{\n"
        "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
        "  unsigned int const __loopty_saved_mxcsr = _mm_getcsr();\n"
        "#if defined(__SSE3__)\n"
        "  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);\n"
        "  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);\n"
        "#else\n  _mm_setcsr(__loopty_saved_mxcsr | 0x8040u);\n#endif\n#endif\n"
        f"  {body_fn}({arg_names});\n"
        "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
        "  _mm_setcsr(__loopty_saved_mxcsr);\n#endif\n"
        f"}}{after}"
    )


# }}}


# {{{ CompilerQuirk dataclass, built-in factories & registry


@dataclass(frozen=True)
class CompilerQuirk:
    """Declarative, opt-in backend compiler quirk specification."""

    name: str
    target: str
    category: str
    semantics: str
    description: str
    cflags: tuple[str, ...] = ()
    symbol_prefix: str = ""
    source_transform: Callable[[str], str] | None = None
    provenance_tag: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("CompilerQuirk.name must be non-empty")
        for field_name, val, allowed in (
            ("target", self.target, QUIRK_TARGETS),
            ("category", self.category, QUIRK_CATEGORIES),
            ("semantics", self.semantics, QUIRK_SEMANTICS),
        ):
            if val not in allowed:
                raise ValueError(
                    f"CompilerQuirk.{field_name} must be in {allowed}, got {val!r}"
                )
        object.__setattr__(self, "cflags", tuple(str(f) for f in self.cflags))
        if not self.provenance_tag:
            object.__setattr__(
                self,
                "provenance_tag",
                f"quirk:{self.target}:{self.category}:{self.name}",
            )

    @property
    def is_exact(self) -> bool:
        """Return ``True`` iff this quirk preserves IEEE floating-point semantics."""
        return self.semantics == "exact"

    def apply_to_source(self, source: str) -> str:
        """Apply this quirk's source transform and/or symbol prefix to ``source``."""
        if self.source_transform is not None:
            return self.source_transform(source)
        if self.symbol_prefix:
            if self.target == "cuda":
                return _prefix_cuda_global_symbol(source, self.symbol_prefix)
            if self.target in ("c", "wasm"):
                return _prefix_c_entrypoint(source, self.symbol_prefix)
        return source


def cuda_launch_bounds(
    max_threads: int, min_blocks: int | None = None
) -> CompilerQuirk:
    """Create a CUDA quirk injecting ``__launch_bounds__`` on ``__global__``."""
    if max_threads < 1 or (min_blocks is not None and min_blocks < 1):
        raise ValueError(
            f"max_threads={max_threads}, min_blocks={min_blocks} must be >= 1"
        )
    sfx = f"{max_threads}_{min_blocks}" if min_blocks is not None else str(max_threads)
    lb = (
        f"__launch_bounds__({max_threads}, {min_blocks})"
        if min_blocks is not None else f"__launch_bounds__({max_threads})"
    )
    mt, mb = max_threads, min_blocks
    return CompilerQuirk(
        name=f"cuda_launch_bounds_{sfx}", target="cuda", category="launch_bounds",
        semantics="exact", description=f"Inject or override {lb} on __global__.",
        source_transform=lambda s: _inject_cuda_launch_bounds(s, mt, mb),
        provenance_tag=f"quirk:cuda:launch_bounds:{sfx}",
    )


def ptxas_maxrregcount(n: int) -> CompilerQuirk:
    """Create a CUDA quirk passing ``-maxrregcount=n`` to ``nvcc`` / ``ptxas``."""
    if n < 1:
        raise ValueError(f"maxrregcount must be >= 1, got {n}")
    return CompilerQuirk(
        name=f"ptxas_maxrregcount_{n}", target="cuda", category="compiler_flag",
        semantics="exact", cflags=(f"-maxrregcount={n}",),
        description=f"Cap ptxas per-thread registers at {n} via -maxrregcount={n}.",
        provenance_tag=f"quirk:cuda:compiler_flag:maxrregcount_{n}",
    )


ptxas_cutlass_symbol = CompilerQuirk(
    name="ptxas_cutlass_symbol", target="cuda", category="symbol_naming",
    semantics="exact", symbol_prefix="cutlass_",
    description="Prefix CUDA __global__ symbol with 'cutlass_' for ptxas A/B tests.",
    source_transform=lambda src: _prefix_cuda_global_symbol(src, "cutlass_"),
    provenance_tag="quirk:cuda:symbol_naming:ptxas_cutlass_symbol",
)


def c_restrict_aligned(align: int = 64) -> CompilerQuirk:
    """Create a C99 quirk adding a guarded ``__builtin_assume_aligned`` fast path."""
    if align < 8 or (align & (align - 1)) != 0:
        raise ValueError(f"alignment must be a power of two >= 8, got {align}")
    return CompilerQuirk(
        name=f"c_restrict_aligned_{align}", target="c", category="pragma",
        semantics="exact",
        description=f"Runtime-checked {align}-byte __builtin_assume_aligned fast path.",
        source_transform=lambda src: _inject_c_restrict_aligned(src, align),
        provenance_tag=f"quirk:c:pragma:restrict_aligned_{align}",
    )


c_ivdep_pragma = CompilerQuirk(
    name="c_ivdep_pragma", target="c", category="pragma", semantics="exact",
    description="Annotate inner C99 loops with #pragma GCC ivdep / clang vectorize.",
    source_transform=_inject_c_ivdep_pragma,
    provenance_tag="quirk:c:pragma:c_ivdep_pragma",
)
c_funroll_loops = CompilerQuirk(
    name="c_funroll_loops", target="c", category="compiler_flag", semantics="exact",
    description="Pass -funroll-loops to the host C99 compiler.",
    cflags=("-funroll-loops",),
    provenance_tag="quirk:c:compiler_flag:c_funroll_loops",
)
c_no_trapping_math = CompilerQuirk(
    name="c_no_trapping_math", target="c", category="compiler_flag", semantics="exact",
    description="Pass -fno-trapping-math -fno-math-errno to vectorize sqrt/exp loops.",
    cflags=("-fno-trapping-math", "-fno-math-errno"),
    provenance_tag="quirk:c:compiler_flag:c_no_trapping_math",
)
c_ftz_daz = CompilerQuirk(
    name="c_ftz_daz", target="c", category="fp_env", semantics="fp_relaxed",
    description="Scoped x86 MXCSR FTZ+DAZ subnormal flushing with restore on exit.",
    source_transform=_inject_c_ftz_daz,
    provenance_tag="quirk:c:fp_env:c_ftz_daz",
)

BUILTIN_QUIRKS: Mapping[str, CompilerQuirk] = MappingProxyType({
    q.name: q for q in (
        ptxas_cutlass_symbol, cuda_launch_bounds(256, 2), ptxas_maxrregcount(64),
        c_ivdep_pragma, c_restrict_aligned(64), c_funroll_loops,
        c_no_trapping_math, c_ftz_daz,
    )
})
_QUIRK_ALIASES: Mapping[str, str] = MappingProxyType({
    "c_restrict_aligned": "c_restrict_aligned_64",
    "cuda_launch_bounds": "cuda_launch_bounds_256_2",
    "ptxas_maxrregcount": "ptxas_maxrregcount_64",
})
_REGISTRY: dict[str, CompilerQuirk] = dict(BUILTIN_QUIRKS)


def register_quirk(quirk: CompilerQuirk, *, replace: bool = False) -> CompilerQuirk:
    """Register a custom :class:`CompilerQuirk` in the active registry."""
    if not isinstance(quirk, CompilerQuirk):
        raise TypeError(f"expected CompilerQuirk, got {type(quirk).__name__}")
    if quirk.name in _REGISTRY and not replace:
        raise ValueError(f"quirk {quirk.name!r} is already registered")
    _REGISTRY[quirk.name] = quirk
    return quirk


def unregister_quirk(name: str) -> None:
    """Remove a custom quirk from the registry (restores shadowed built-ins)."""
    if name in BUILTIN_QUIRKS:
        _REGISTRY[name] = BUILTIN_QUIRKS[name]
    else:
        _REGISTRY.pop(name, None)


def get_quirk(name: str) -> CompilerQuirk:
    """Look up a registered :class:`CompilerQuirk` by name or built-in alias."""
    canonical = _QUIRK_ALIASES.get(name, name)
    if canonical not in _REGISTRY:
        raise KeyError(f"unknown compiler quirk {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[canonical]


def list_quirks(
    *, target: str | None = None, category: str | None = None,
    allow_fp_relaxed: bool = True,
) -> tuple[CompilerQuirk, ...]:
    """List registered quirks filtered by target, category, and semantics."""
    norm_target = _normalize_target(target) if target is not None else None
    if category is not None and category not in QUIRK_CATEGORIES:
        raise ValueError(f"category must be in {QUIRK_CATEGORIES}, got {category!r}")
    return tuple(
        q for q in _REGISTRY.values()
        if (norm_target is None or q.target == norm_target)
        and (category is None or q.category == category)
        and (allow_fp_relaxed or q.is_exact)
    )


def quirk_candidates_for_target(
    target: str, *, allow_fp_relaxed: bool = False
) -> tuple[CompilerQuirk, ...]:
    """Return candidate quirks for ``target`` (exact semantics only by default)."""
    return list_quirks(target=target, allow_fp_relaxed=allow_fp_relaxed)


# }}}


# {{{ Assembly / SASS inspection helpers


@dataclass(frozen=True)
class AsmSummary:
    """Lightweight instruction summary extracted from ``objdump`` disassembly."""

    tool: str
    symbol: str
    total_instructions: int
    vector_instructions: int
    math_calls: tuple[str, ...]
    raw_excerpt: str = ""


@dataclass(frozen=True)
class SassDiff:
    """Structured diff between two CUDA cubin SASS disassemblies."""

    symbol_a: str
    symbol_b: str
    instructions_a: int
    instructions_b: int
    changed_lines: int
    diff_text: str


_OBJDUMP_FN_RE = re.compile(r"^[0-9a-f]+\s+<([^>]+)>:$")
_OBJDUMP_INSN_RE = re.compile(r"^\s*[0-9a-f]+:\s+([A-Za-z0-9_.]+)(?:\s+(.*))?$")
_MATH_CALL_RE = re.compile(
    r"<((?:sqrt|exp|exp2|log|log2|sin|cos|tan|tanh|pow|fma|cbrt)[fl]?(?:@plt)?)>"
)
_VEC_MNEMONIC_RE = re.compile(
    r"^(?:v[a-z0-9]+|[a-z]+(?:ps|pd)|(?:fadd|fmul|fsub|fmla|fsqrt)\b)"
)


def _run_tool(cmd: Sequence[str], *, timeout: int = 30) -> str | None:
    try:
        proc = subprocess.run(
            list(cmd), capture_output=True, text=True, check=False, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def summarize_objdump_asm(
    so_path: Path, symbol: str | None = None, *, objdump: str = "objdump"
) -> AsmSummary | None:
    """Summarize compiled machine instructions in ``so_path`` via ``objdump``."""
    exe = shutil.which(objdump)
    if exe is None or not Path(so_path).is_file():
        return None
    stdout = _run_tool((exe, "-d", "--no-show-raw-insn", str(so_path)), timeout=30)
    if stdout is None:
        return None

    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in stdout.splitlines():
        if m_fn := _OBJDUMP_FN_RE.match(line):
            current = sections.setdefault(m_fn.group(1), [])
        elif current is not None:
            current.append(line)

    target_sym = symbol
    if target_sym is None or target_sym not in sections:
        cands = [
            k for k in sections if symbol and (k == symbol or k.endswith(f"_{symbol}"))
        ] or [k for k in sections if "@plt" not in k and not k.startswith("_")]
        if not cands:
            return None
        target_sym = max(cands, key=lambda k: len(sections[k]))

    selected = list(sections.get(target_sym, ()))
    if symbol:
        for pfx in ("__loopty_aligned_", "__loopty_ftz_body_"):
            if (helper := f"{pfx}{symbol}") in sections and helper != target_sym:
                selected.extend(sections[helper])

    total = vec = 0
    math_calls: list[str] = []
    for line in selected:
        if (m_insn := _OBJDUMP_INSN_RE.match(line)) is None:
            continue
        total += 1
        mnem, rest = m_insn.group(1).lower(), m_insn.group(2) or ""
        vec += int(_VEC_MNEMONIC_RE.match(mnem) is not None)
        if mnem.startswith("call") and (m_call := _MATH_CALL_RE.search(rest)):
            math_calls.append(m_call.group(1))
    return AsmSummary(
        tool=objdump, symbol=target_sym, total_instructions=total,
        vector_instructions=vec, math_calls=tuple(math_calls),
        raw_excerpt="\n".join(selected[:40]),
    )


def disassemble_cuobjdump_sass(
    cubin: Path | bytes, *, cuobjdump: str = "cuobjdump"
) -> str | None:
    """Disassemble a CUDA cubin with ``cuobjdump -sass``, or ``None`` if absent."""
    exe = shutil.which(cuobjdump)
    if exe is None:
        return None
    if isinstance(cubin, bytes | bytearray):
        with tempfile.TemporaryDirectory(prefix="loopty_sass_") as tmpdir:
            p = Path(tmpdir) / "kernel.cubin"
            p.write_bytes(bytes(cubin))
            return _run_tool((exe, "-sass", str(p)), timeout=60)
    p = Path(cubin)
    return _run_tool((exe, "-sass", str(p)), timeout=60) if p.is_file() else None


def _parse_sass_instructions(sass_text: str) -> tuple[str, list[str]]:
    sym_m = re.search(r"Function\s*:\s*(\S+)", sass_text)
    pat = r"^\s*/\*[0-9a-fA-F]+\*/\s*(.*?)\s*;\s*(?:/\*.*\*/)?$"
    insns = [
        " ".join(m.group(1).split())
        for line in sass_text.splitlines() if (m := re.match(pat, line))
    ]
    return (sym_m.group(1) if sym_m else ""), insns


def diff_cuobjdump_sass(
    cubin_a: Path | bytes, cubin_b: Path | bytes, *, cuobjdump: str = "cuobjdump"
) -> SassDiff | None:
    """Compare SASS emitted for two CUDA cubins using ``cuobjdump -sass``."""
    import difflib

    sa = disassemble_cuobjdump_sass(cubin_a, cuobjdump=cuobjdump)
    sb = disassemble_cuobjdump_sass(cubin_b, cuobjdump=cuobjdump)
    if sa is None or sb is None:
        return None
    sym_a, ia = _parse_sass_instructions(sa)
    sym_b, ib = _parse_sass_instructions(sb)
    diff_lines = list(difflib.unified_diff(
        ia, ib, fromfile=sym_a or "baseline", tofile=sym_b or "quirk", lineterm="",
    ))
    changed = sum(
        1 for ln in diff_lines
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
    )
    return SassDiff(sym_a, sym_b, len(ia), len(ib), changed, "\n".join(diff_lines))


# }}}


# {{{ Native-C compilation helper for quirk variants


def compile_c_with_quirk(
    sched: Any, quirk: CompilerQuirk | None = None, **kwargs: Any
) -> Any:
    """Compile a Loopty ``Schedule`` for native C with an optional quirk.

    Keyword arguments mirror :func:`loopty.backends.native_c.compile_native_c`.
    """
    from loopty.backends.disk_cache import native_lib_key
    from loopty.backends.entry_check import build_entry_check_from_c_params
    from loopty.backends.native_c import build as nc_build
    from loopty.backends.native_c import compiler as nc_compiler
    from loopty.ir.size_conditions import assumed as assumed_size_conds

    if quirk is not None and quirk.target != "c":
        raise ValueError(
            f"compile_c_with_quirk requires a target='c' quirk, got {quirk.target!r}"
        )
    extra_flags = tuple(kwargs.pop("extra_flags", ()))
    if quirk is None or (quirk.source_transform is None and not quirk.symbol_prefix):
        merged = (*extra_flags, *(quirk.cflags if quirk is not None else ()))
        return nc_build.compile_native_c(sched, extra_flags=merged, **kwargs)

    openmp = kwargs.get("openmp", True)
    strided = kwargs.get("strided", False)
    backend = kwargs.get("backend", "loopy")

    if sched.target != "c":
        sched = sched.retarget("c")
    if backend == "loopy":
        ok, reason = sched.buildable
        if not ok:
            raise RuntimeError(f"Loopty C schedule is not buildable: {reason}")
    elif strided:
        raise NotImplementedError("backend='lir' does not support strided views yet")

    caps = nc_compiler.probe_c_compiler(
        kwargs.get("explicit_cc"), env_vars=kwargs.get("env_vars", ("LOOPTY_CC", "CC"))
    )
    if caps is None:
        raise nc_compiler.NativeCUnavailableError("No working C99 compiler found.")
    if backend == "lir":
        from loopty.backends.lir_lower import lower_schedule_to_lir
        from loopty.ir.lir import emit_c

        base_source = emit_c(
            lower_schedule_to_lir(sched, checked_by_calls=False), openmp=openmp
        )
    else:
        base_source = nc_build._emit_schedule_c_source(sched, strided=strided)

    transformed = quirk.apply_to_source(base_source)
    name, c_params = nc_compiler.parse_c_entrypoint(transformed)
    flags = nc_build._resolve_compile_flags(
        sched, transformed, caps,
        native=kwargs.get("native", True), openmp=openmp,
        contract=kwargs.get("contract"), opt_level=kwargs.get("opt_level", 3),
        fast_math=kwargs.get("fast_math"), math_policy=kwargs.get("math_policy"),
        extra_flags=(*extra_flags, *quirk.cflags),
    )
    symbol, shim, argtypes = nc_build._called(name, c_params)
    written_names = frozenset(getattr(sched.lowering, "results", ()) or ())
    ec_artifact = build_entry_check_from_c_params(
        name, c_params, term_params=dict(sched.term.params),
        written_names=written_names,
        size_conditions=assumed_size_conds(sched.term, sched.assumptions),
        call_symbol=symbol, emit_trampoline=True,
    )
    compiled_source = transformed + shim + "\n" + ec_artifact.c_source
    cpu_fp = (
        nc_compiler.host_cpu_fingerprint() if "-march=native" in flags else "generic"
    )
    key = native_lib_key(
        cc=caps.compiler, c_source=compiled_source, cflags=flags, libraries=("m",),
        fn_name=symbol, kind="native_c_so",
        extra={"cpu": cpu_fp, "backend": backend, "quirk": quirk.provenance_tag},
    )
    unit = nc_build._Unit(
        schedule=sched, compiler=caps, c_source=transformed, c_params=c_params,
        name=name, symbol=symbol, compiled_source=compiled_source,
        argtypes=argtypes, flags=flags, key=key, entry_check_artifact=ec_artifact,
    )
    loaded = (
        nc_build._in_this_process(unit)
        or nc_build._from_disk(unit)
        or nc_build._build_alone(unit)
    )
    return nc_build._handle(
        unit, loaded,
        checking_once=kwargs.get("checking_once", True),
        check_contract=kwargs.get("check_contract", True),
    )


# }}}


# {{{ Paired interleaved A/B benchmark & parity gate


@dataclass(frozen=True)
class QuirkTrialResult:
    """Measured parity and interleaved A/B timing outcome for one quirk."""

    quirk: CompilerQuirk
    compiled_ok: bool
    parity_ok: bool
    recommended: bool
    status: str
    baseline_median_s: float = 0.0
    quirk_median_s: float = 0.0
    speedup: float = 0.0
    noise_ratio: float = 0.0
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    reason: str = ""
    baseline_samples_s: tuple[float, ...] = ()
    quirk_samples_s: tuple[float, ...] = ()
    asm_summary: AsmSummary | None = None
    baseline_asm_summary: AsmSummary | None = None


@dataclass(frozen=True)
class QuirkReport:
    """Ranked parity- and evidence-gated report across candidate compiler quirks."""

    target: str
    kernel_name: str
    allow_fp_relaxed: bool
    min_speedup: float
    rtol: float
    atol: float
    trials: tuple[QuirkTrialResult, ...]
    recommended: tuple[QuirkTrialResult, ...]
    best: QuirkTrialResult | None

    def summary(self) -> str:
        """Render a concise tabular summary of all evaluated quirk trials."""
        lines = [
            f"QuirkReport(kernel={self.kernel_name!r}, target={self.target!r}, "
            f"allow_fp_relaxed={self.allow_fp_relaxed}, "
            f"min_speedup={self.min_speedup:.3f}x)"
        ]
        for t in self.trials:
            suffix = f" ({t.reason})" if t.reason else ""
            lines.append(
                f"  - {t.quirk.name:28s} [{t.quirk.semantics:10s}] "
                f"status={t.status:18s} speedup={t.speedup:6.3f}x "
                f"base={t.baseline_median_s * 1e6:8.1f}us "
                f"quirk={t.quirk_median_s * 1e6:8.1f}us "
                f"noise={t.noise_ratio * 100:4.1f}% "
                f"max_abs={t.max_abs_err:.2e} max_rel={t.max_rel_err:.2e}{suffix}"
            )
        return "\n".join(lines)


def _clone_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: (v.copy() if callable(getattr(v, "copy", None)) else v)
        for k, v in inputs.items()
    }


def _check_parity(
    ref_outputs: Mapping[str, Any], cand_outputs: Mapping[str, Any],
    names: Sequence[str], *, rtol: float, atol: float,
) -> tuple[bool, float, float, str]:
    import numpy as np

    worst_abs = worst_rel = 0.0
    inf = float("inf")
    for name in names:
        ref, got = np.asarray(ref_outputs[name]), np.asarray(cand_outputs[name])
        if ref.shape != got.shape:
            return False, inf, inf, f"output {name!r} shape mismatch"
        if ref.size == 0:
            continue
        rf, gf = ref.astype(np.float64, copy=False), got.astype(np.float64, copy=False)
        if not np.array_equal(np.isnan(rf), np.isnan(gf)):
            return False, inf, inf, f"output {name!r} NaN mismatch"
        rm, gm = rf[~np.isnan(rf)], gf[~np.isnan(rf)]
        fin = np.isfinite(rm)
        if not (np.array_equal(np.isfinite(gm), fin) and np.all(gm[~fin] == rm[~fin])):
            return False, inf, inf, f"output {name!r} Inf mismatch"
        if not np.any(fin):
            continue
        diff = np.abs(gm[fin] - rm[fin])
        abs_err = float(np.max(diff))
        denom = np.maximum(np.abs(rm[fin]), np.finfo(float).tiny)
        rel_err = float(np.max(diff / denom))
        worst_abs, worst_rel = max(worst_abs, abs_err), max(worst_rel, rel_err)
        if np.any(diff > atol + rtol * np.abs(rm[fin])):
            return (
                False, worst_abs, worst_rel,
                f"output {name!r} exceeded parity tolerance "
                f"(max_abs={abs_err:.3e}, max_rel={rel_err:.3e})",
            )
    return True, worst_abs, worst_rel, ""


def _iqr_noise_ratio(samples: Sequence[float]) -> float:
    if len(samples) < 2:
        return 0.0
    ordered = sorted(samples)
    med = statistics.median(ordered)
    q = len(ordered) // 4
    return 0.0 if med <= 0.0 else max(0.0, (ordered[-1 - q] - ordered[q]) / med)


def _interleaved_abba_time(
    baseline_fn: Callable[..., Any], quirk_fn: Callable[..., Any],
    inputs: Mapping[str, Any], *, warmup: int, reps: int, inner_iters: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    base_buf, quirk_buf = _clone_inputs(inputs), _clone_inputs(inputs)

    def _run(fn: Callable[..., Any], buf: dict[str, Any]) -> float:
        t0 = time.perf_counter()
        for _ in range(inner_iters):
            fn(**buf)
        return (time.perf_counter() - t0) / inner_iters

    for _ in range(warmup):
        baseline_fn(**base_buf)
        quirk_fn(**quirk_buf)
    base_s: list[float] = []
    quirk_s: list[float] = []
    for _ in range(reps):
        base_s.append(_run(baseline_fn, base_buf))
        quirk_s.append(_run(quirk_fn, quirk_buf))
        quirk_s.append(_run(quirk_fn, quirk_buf))
        base_s.append(_run(baseline_fn, base_buf))
    return tuple(base_s), tuple(quirk_s)


def _eval_one_quirk(
    sched: Any, baseline: Any, quirk: CompilerQuirk,
    inputs: Mapping[str, Any], ref_map: Mapping[str, Any], out_names: Sequence[str],
    *, allow_fp_relaxed: bool, min_speedup: float, rtol: float, atol: float,
    warmup: int, reps: int, inner_iters: int, capture_asm: bool,
    ckw: Mapping[str, Any], base_asm: AsmSummary | None,
) -> QuirkTrialResult:
    if not quirk.is_exact and not allow_fp_relaxed:
        return QuirkTrialResult(
            quirk=quirk, compiled_ok=False, parity_ok=False, recommended=False,
            status="skipped_fp_relaxed", baseline_asm_summary=base_asm,
            reason="fp_relaxed quirk excluded unless allow_fp_relaxed=True",
        )
    try:
        variant = compile_c_with_quirk(sched, quirk, **ckw)
    except Exception as exc:  # noqa: BLE001
        return QuirkTrialResult(
            quirk=quirk, compiled_ok=False, parity_ok=False, recommended=False,
            status="compile_failed", reason=str(exc),
            max_abs_err=float("inf"), max_rel_err=float("inf"),
            baseline_asm_summary=base_asm,
        )
    var_asm = (
        summarize_objdump_asm(variant.so_path, variant.name) if capture_asm else None
    )
    cand_buf = _clone_inputs(inputs)
    variant(**cand_buf)
    ok, max_abs, max_rel, reason = _check_parity(
        ref_map, cand_buf, out_names, rtol=rtol, atol=atol
    )
    if not ok:
        return QuirkTrialResult(
            quirk=quirk, compiled_ok=True, parity_ok=False, recommended=False,
            status="parity_failed", reason=reason, max_abs_err=max_abs,
            max_rel_err=max_rel, asm_summary=var_asm, baseline_asm_summary=base_asm,
        )
    base_s, quirk_s = _interleaved_abba_time(
        baseline, variant, inputs, warmup=warmup, reps=reps, inner_iters=inner_iters
    )
    base_med, quirk_med = statistics.median(base_s), statistics.median(quirk_s)
    speedup = (base_med / quirk_med) if quirk_med > 0.0 else 0.0
    noise = max(_iqr_noise_ratio(base_s), _iqr_noise_ratio(quirk_s))
    is_rec = bool(ok and speedup >= min_speedup)
    return QuirkTrialResult(
        quirk=quirk, compiled_ok=True, parity_ok=True, recommended=is_rec,
        status="recommended" if is_rec else "no_gain",
        baseline_median_s=base_med, quirk_median_s=quirk_med, speedup=speedup,
        noise_ratio=noise, max_abs_err=max_abs, max_rel_err=max_rel,
        reason="" if is_rec else f"speedup {speedup:.3f}x < {min_speedup:.3f}x",
        baseline_samples_s=base_s, quirk_samples_s=quirk_s,
        asm_summary=var_asm, baseline_asm_summary=base_asm,
    )


def benchmark_quirks(
    sched: Any, inputs: Mapping[str, Any],
    quirks: Sequence[CompilerQuirk] | None = None, *,
    allow_fp_relaxed: bool = False, min_speedup: float = 1.02,
    rtol: float = 1e-5, atol: float = 1e-8,
    warmup: int = 3, reps: int = 9, inner_iters: int = 1,
    capture_asm: bool = False, compile_kwargs: Mapping[str, Any] | None = None,
    reference_outputs: Mapping[str, Any] | None = None,
    check_outputs: Sequence[str] | None = None,
) -> QuirkReport:
    """Compile baseline + quirk variants, enforce parity, and run ABBA timing.

    When to use / Gotchas:
        - Evaluates candidate :class:`CompilerQuirk` transforms on ``target="c"``
          against the un-quirked baseline using interleaved ABBA timing and
          strict ``rtol``/``atol`` + NaN/Inf parity checks.
        - ``fp_relaxed`` quirks (such as ``c_ftz_daz``) are skipped unless
          ``allow_fp_relaxed=True`` is passed explicitly.
        - Only quirks passing parity *and* achieving ``speedup >= min_speedup``
          are marked ``recommended=True`` in the returned :class:`QuirkReport`.

    Example::

        report = benchmark_quirks(sched, inputs, min_speedup=1.05)
        if report.best is not None:
            print(report.best.quirk.name, report.best.speedup)

    Evidence:
        Parity-checked empirical benchmark; ``fp_relaxed`` quirks are tagged
        explicitly on ``QuirkTrialResult.quirk.semantics``.
    """
    if reps < 1 or inner_iters < 1 or warmup < 0:
        raise ValueError(
            f"invalid counts: warmup={warmup}, reps={reps}, inner_iters={inner_iters}"
        )
    target = _normalize_target(getattr(sched, "target", "c"))
    if target != "c":
        raise NotImplementedError(
            f"live benchmark_quirks supports target='c', got {target!r}"
        )
    candidates = (
        tuple(quirks) if quirks is not None
        else quirk_candidates_for_target(target, allow_fp_relaxed=allow_fp_relaxed)
    )
    for q in candidates:
        if q.target != target:
            raise ValueError(f"quirk {q.name!r} targets {q.target!r}, not {target!r}")
    ckw = dict(compile_kwargs or {})
    baseline = compile_c_with_quirk(sched, None, **ckw)
    kernel_name = str(getattr(baseline, "name", "kernel"))
    base_asm = (
        summarize_objdump_asm(baseline.so_path, baseline.name) if capture_asm else None
    )
    ref_map = (
        dict(reference_outputs) if reference_outputs is not None
        else _clone_inputs(inputs)
    )
    if reference_outputs is None:
        baseline(**ref_map)
    written = getattr(baseline, "_written_names", ())
    out_names = (
        tuple(check_outputs) if check_outputs is not None
        else tuple(sorted(k for k in written if k in ref_map))
        or tuple(k for k, v in ref_map.items() if hasattr(v, "shape"))
    )
    trials = [
        _eval_one_quirk(
            sched, baseline, q, inputs, ref_map, out_names,
            allow_fp_relaxed=allow_fp_relaxed, min_speedup=min_speedup,
            rtol=rtol, atol=atol, warmup=warmup, reps=reps,
            inner_iters=inner_iters, capture_asm=capture_asm,
            ckw=ckw, base_asm=base_asm,
        )
        for q in candidates
    ]
    def _tier(t: QuirkTrialResult) -> int:
        if t.recommended:
            return 0
        return 1 if t.parity_ok else (2 if t.status == "parity_failed" else 3)

    ranked = tuple(sorted(trials, key=lambda t: (_tier(t), -t.speedup)))
    rec = tuple(t for t in ranked if t.recommended)
    return QuirkReport(
        target=target, kernel_name=kernel_name, allow_fp_relaxed=allow_fp_relaxed,
        min_speedup=min_speedup, rtol=rtol, atol=atol,
        trials=ranked, recommended=rec, best=rec[0] if rec else None,
    )


# }}}
