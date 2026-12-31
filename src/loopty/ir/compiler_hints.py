# SPDX-License-Identifier: MIT
"""Declarative opt-in compiler-quirk & optimization-hint specifications (L0).

Single source of truth for :class:`CompilerQuirkSpec` (aliased as
:class:`CompilerQuirk` in :mod:`loopty.perf.quirks`), pure source transforms,
flag collection, and registry lookup across CPU (GCC/Clang), CUDA
(``nvcc``/``ptxas``), OpenCL, and WebAssembly targets.

Design invariants:
- **Zero heavy imports** (stdlib only at module load time).
- **Layer 0** (``loopty.ir``): importable by ``schedule``, ``backends``, and
  ``perf`` with zero upward edges.
- **Strictly opt-in & provenance-tagged**: exact hints preserve IEEE-754
  semantics; ``fp_relaxed`` hints require explicit ``allow_fp_relaxed=True``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "BUILTIN_QUIRKS",
    "QUIRK_CATEGORIES",
    "QUIRK_SEMANTICS",
    "QUIRK_TARGETS",
    "CompilerQuirk",
    "CompilerQuirkSpec",
    "apply_compiler_hints_to_source",
    "c_ftz_daz",
    "c_funroll_loops",
    "c_ivdep_pragma",
    "c_no_trapping_math",
    "c_restrict_aligned",
    "collect_compiler_hint_cflags",
    "compiler_hint_provenance",
    "cuda_fast_math_safe",
    "cuda_launch_bounds",
    "cuda_restrict_ptrs",
    "cuda_use_fast_math",
    "extract_cuda_global_symbol",
    "get_quirk",
    "list_quirks",
    "ptxas_cutlass_symbol",
    "ptxas_maxrregcount",
    "quirk_candidates_for_target",
    "register_quirk",
    "resolve_compiler_hint",
    "unregister_quirk",
]

QUIRK_TARGETS: tuple[str, ...] = ("c", "cuda", "opencl", "wasm")
QUIRK_CATEGORIES: tuple[str, ...] = (
    "symbol_naming",
    "pragma",
    "compiler_flag",
    "fp_env",
    "launch_bounds",
)
QUIRK_SEMANTICS: tuple[str, ...] = ("exact", "fp_relaxed")

_CUDA_GLOBAL_RE = re.compile(
    r'(?m)^(?P<lead>[ \t]*(?:extern\s+"C"\s+)?__global__\s+'
    r"(?:__launch_bounds__\s*\([^)]*\)\s+)?"
    r"void\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?)"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?P<tail>\s*\()"
)
_CUDA_GLOBAL_SIG_RE = re.compile(
    r'(?m)^(?P<lead>[ \t]*(?:extern\s+"C"\s+)?__global__\s+'
    r"(?:__launch_bounds__\s*\([^)]*\)\s+)?"
    r"void\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?"
    r"[A-Za-z_][A-Za-z0-9_]*\s*\()(?P<params>[^)]*)(?P<close>\))"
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


def _inject_cuda_restrict_ptrs(source: str) -> str:
    """Add ``__restrict__`` to pointer parameters of CUDA ``__global__`` kernels."""

    def _qualify_params(params: str) -> str:
        if not params.strip():
            return params
        parts: list[str] = []
        for raw in params.split(","):
            if "*" in raw and "__restrict__" not in raw and "restrict" not in raw:
                left, right = raw.rsplit("*", 1)
                parts.append(f"{left}*__restrict__ {right.lstrip()}")
            else:
                parts.append(raw)
        return ",".join(parts)

    def _repl_sig(m: re.Match[str]) -> str:
        params = _qualify_params(m.group("params"))
        return f"{m.group('lead')}{params}{m.group('close')}"

    return _CUDA_GLOBAL_SIG_RE.sub(_repl_sig, source)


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
        source[: m.start()],
        m.group(1),
        m.group(2).strip(),
        source[open_idx + 1 : close_idx],
        source[close_idx + 1 :],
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
                t
                for t in right.replace("__restrict__", " ")
                .replace("restrict", " ")
                .split()
                if t and t != "const"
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
            if (
                ";" in stripped
                or len(lines[j]) - len(lines[j].lstrip(" \t")) <= indent
            ):
                return True
        return True

    def _block(ind: str) -> list[str]:
        return [
            "#if defined(__clang__)\n",
            f"{ind}#pragma clang loop vectorize(enable)\n",
            "#elif defined(__GNUC__)\n",
            f"{ind}#pragma GCC ivdep\n",
            "#endif\n",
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


# {{{ CompilerQuirkSpec / CompilerQuirk dataclass, built-ins & registry


@dataclass(frozen=True)
class CompilerQuirkSpec:
    """Declarative, opt-in backend compiler quirk / optimization hint spec."""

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
        """Return ``True`` iff this hint preserves IEEE floating-point semantics."""
        return self.semantics == "exact"

    def apply_to_source(self, source: str) -> str:
        """Apply this hint's source transform and/or symbol prefix to ``source``."""
        if self.source_transform is not None:
            return self.source_transform(source)
        if self.symbol_prefix:
            if self.target == "cuda":
                return _prefix_cuda_global_symbol(source, self.symbol_prefix)
            if self.target in ("c", "wasm"):
                return _prefix_c_entrypoint(source, self.symbol_prefix)
        return source


#: Canonical alias shared with :mod:`loopty.perf.quirks`.
CompilerQuirk = CompilerQuirkSpec


def cuda_launch_bounds(
    max_threads: int, min_blocks: int | None = None
) -> CompilerQuirkSpec:
    """Create a CUDA hint injecting ``__launch_bounds__`` on ``__global__``."""
    if max_threads < 1 or (min_blocks is not None and min_blocks < 1):
        raise ValueError(
            f"max_threads={max_threads}, min_blocks={min_blocks} must be >= 1"
        )
    sfx = f"{max_threads}_{min_blocks}" if min_blocks is not None else str(max_threads)
    lb = (
        f"__launch_bounds__({max_threads}, {min_blocks})"
        if min_blocks is not None
        else f"__launch_bounds__({max_threads})"
    )
    mt, mb = max_threads, min_blocks
    return CompilerQuirkSpec(
        name=f"cuda_launch_bounds_{sfx}",
        target="cuda",
        category="launch_bounds",
        semantics="exact",
        description=f"Inject or override {lb} on __global__.",
        source_transform=lambda s: _inject_cuda_launch_bounds(s, mt, mb),
        provenance_tag=f"quirk:cuda:launch_bounds:{sfx}",
    )


def ptxas_maxrregcount(n: int) -> CompilerQuirkSpec:
    """Create a CUDA hint passing ``-maxrregcount=n`` to ``nvcc`` / ``ptxas``."""
    if n < 1:
        raise ValueError(f"maxrregcount must be >= 1, got {n}")
    return CompilerQuirkSpec(
        name=f"ptxas_maxrregcount_{n}",
        target="cuda",
        category="compiler_flag",
        semantics="exact",
        cflags=(f"-maxrregcount={n}",),
        description=f"Cap ptxas per-thread registers at {n} via -maxrregcount={n}.",
        provenance_tag=f"quirk:cuda:compiler_flag:maxrregcount_{n}",
    )


ptxas_cutlass_symbol = CompilerQuirkSpec(
    name="ptxas_cutlass_symbol",
    target="cuda",
    category="symbol_naming",
    semantics="exact",
    symbol_prefix="cutlass_",
    description="Prefix CUDA __global__ symbol with 'cutlass_' for ptxas A/B tests.",
    source_transform=lambda src: _prefix_cuda_global_symbol(src, "cutlass_"),
    provenance_tag="quirk:cuda:symbol_naming:ptxas_cutlass_symbol",
)

cuda_restrict_ptrs = CompilerQuirkSpec(
    name="cuda_restrict_ptrs",
    target="cuda",
    category="pragma",
    semantics="exact",
    description="Add __restrict__ to CUDA __global__ pointer parameters for LDG.",
    source_transform=_inject_cuda_restrict_ptrs,
    provenance_tag="quirk:cuda:pragma:cuda_restrict_ptrs",
)

cuda_fast_math_safe = CompilerQuirkSpec(
    name="cuda_fast_math_safe",
    target="cuda",
    category="compiler_flag",
    semantics="exact",
    cflags=(
        "--extra-device-vectorization",
        "-ftz=false",
        "-prec-div=true",
        "-prec-sqrt=true",
    ),
    description=(
        "Enable extra CUDA device vectorization while preserving IEEE div/sqrt/FTZ."
    ),
    provenance_tag="quirk:cuda:compiler_flag:cuda_fast_math_safe",
)

cuda_use_fast_math = CompilerQuirkSpec(
    name="cuda_use_fast_math",
    target="cuda",
    category="fp_env",
    semantics="fp_relaxed",
    cflags=("-use_fast_math",),
    description="Pass -use_fast_math to nvcc (opt-in fp_relaxed FTZ/approx math).",
    provenance_tag="quirk:cuda:fp_env:cuda_use_fast_math",
)


def c_restrict_aligned(align: int = 64) -> CompilerQuirkSpec:
    """Create a C99 hint adding a guarded ``__builtin_assume_aligned`` fast path."""
    if align < 8 or (align & (align - 1)) != 0:
        raise ValueError(f"alignment must be a power of two >= 8, got {align}")
    return CompilerQuirkSpec(
        name=f"c_restrict_aligned_{align}",
        target="c",
        category="pragma",
        semantics="exact",
        description=f"Runtime-checked {align}-byte __builtin_assume_aligned fast path.",
        source_transform=lambda src: _inject_c_restrict_aligned(src, align),
        provenance_tag=f"quirk:c:pragma:restrict_aligned_{align}",
    )


c_ivdep_pragma = CompilerQuirkSpec(
    name="c_ivdep_pragma",
    target="c",
    category="pragma",
    semantics="exact",
    description="Annotate inner C99 loops with #pragma GCC ivdep / clang vectorize.",
    source_transform=_inject_c_ivdep_pragma,
    provenance_tag="quirk:c:pragma:c_ivdep_pragma",
)
c_funroll_loops = CompilerQuirkSpec(
    name="c_funroll_loops",
    target="c",
    category="compiler_flag",
    semantics="exact",
    description="Pass -funroll-loops to the host C99 compiler.",
    cflags=("-funroll-loops",),
    provenance_tag="quirk:c:compiler_flag:c_funroll_loops",
)
c_no_trapping_math = CompilerQuirkSpec(
    name="c_no_trapping_math",
    target="c",
    category="compiler_flag",
    semantics="exact",
    description="Pass -fno-trapping-math -fno-math-errno to vectorize sqrt/exp loops.",
    cflags=("-fno-trapping-math", "-fno-math-errno"),
    provenance_tag="quirk:c:compiler_flag:c_no_trapping_math",
)
c_ftz_daz = CompilerQuirkSpec(
    name="c_ftz_daz",
    target="c",
    category="fp_env",
    semantics="fp_relaxed",
    description="Scoped x86 MXCSR FTZ+DAZ subnormal flushing with restore on exit.",
    source_transform=_inject_c_ftz_daz,
    provenance_tag="quirk:c:fp_env:c_ftz_daz",
)

BUILTIN_QUIRKS: Mapping[str, CompilerQuirkSpec] = MappingProxyType(
    {
        q.name: q
        for q in (
            ptxas_cutlass_symbol,
            cuda_launch_bounds(256, 2),
            ptxas_maxrregcount(64),
            cuda_restrict_ptrs,
            cuda_fast_math_safe,
            cuda_use_fast_math,
            c_ivdep_pragma,
            c_restrict_aligned(64),
            c_funroll_loops,
            c_no_trapping_math,
            c_ftz_daz,
        )
    }
)
_QUIRK_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "c_restrict_aligned": "c_restrict_aligned_64",
        "cuda_launch_bounds": "cuda_launch_bounds_256_2",
        "ptxas_maxrregcount": "ptxas_maxrregcount_64",
    }
)
_REGISTRY: dict[str, CompilerQuirkSpec] = dict(BUILTIN_QUIRKS)


def register_quirk(
    quirk: CompilerQuirkSpec, *, replace: bool = False
) -> CompilerQuirkSpec:
    """Register a custom :class:`CompilerQuirkSpec` in the active registry."""
    if not isinstance(quirk, CompilerQuirkSpec):
        raise TypeError(f"expected CompilerQuirk, got {type(quirk).__name__}")
    if quirk.name in _REGISTRY and not replace:
        raise ValueError(f"quirk {quirk.name!r} is already registered")
    _REGISTRY[quirk.name] = quirk
    return quirk


def unregister_quirk(name: str) -> None:
    """Remove a custom hint from the registry (restores shadowed built-ins)."""
    if name in BUILTIN_QUIRKS:
        _REGISTRY[name] = BUILTIN_QUIRKS[name]
    else:
        _REGISTRY.pop(name, None)


def get_quirk(name: str) -> CompilerQuirkSpec:
    """Look up a registered :class:`CompilerQuirkSpec` by name or built-in alias."""
    canonical = _QUIRK_ALIASES.get(name, name)
    if canonical not in _REGISTRY:
        raise KeyError(
            f"unknown compiler quirk {name!r}; known: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[canonical]


def list_quirks(
    *,
    target: str | None = None,
    category: str | None = None,
    allow_fp_relaxed: bool = True,
) -> tuple[CompilerQuirkSpec, ...]:
    """List registered hints filtered by target, category, and semantics."""
    norm_target = _normalize_target(target) if target is not None else None
    if category is not None and category not in QUIRK_CATEGORIES:
        raise ValueError(f"category must be in {QUIRK_CATEGORIES}, got {category!r}")
    return tuple(
        q
        for q in _REGISTRY.values()
        if (norm_target is None or q.target == norm_target)
        and (category is None or q.category == category)
        and (allow_fp_relaxed or q.is_exact)
    )


def quirk_candidates_for_target(
    target: str, *, allow_fp_relaxed: bool = False
) -> tuple[CompilerQuirkSpec, ...]:
    """Return candidate hints for ``target`` (exact semantics only by default)."""
    return list_quirks(target=target, allow_fp_relaxed=allow_fp_relaxed)


def resolve_compiler_hint(hint: CompilerQuirkSpec | str) -> CompilerQuirkSpec:
    """Resolve a :class:`CompilerQuirkSpec` or registered hint name string."""
    if isinstance(hint, CompilerQuirkSpec):
        return hint
    if isinstance(hint, str):
        return get_quirk(hint)
    raise TypeError(
        "with_compiler_hint expects a CompilerQuirkSpec or registered hint "
        f"name string, got {type(hint).__name__!r}"
    )


def _resolve_optional_hint(raw: Any) -> CompilerQuirkSpec | None:
    """Resolve a hint if it is a ``CompilerQuirkSpec`` or registered hint name."""
    if isinstance(raw, CompilerQuirkSpec):
        return raw
    if isinstance(raw, str):
        canonical = _QUIRK_ALIASES.get(raw, raw)
        return _REGISTRY.get(canonical)
    return None


def apply_compiler_hints_to_source(
    source: str,
    hints: Sequence[Any],
    *,
    target: str,
) -> str:
    """Apply all target-matching compiler hints sequentially to ``source``."""
    if not hints:
        return source
    norm_t = _normalize_target(target)
    out = source
    for raw in hints:
        hint = _resolve_optional_hint(raw)
        if hint is not None and hint.target == norm_t:
            out = hint.apply_to_source(out)
    return out


def collect_compiler_hint_cflags(
    hints: Sequence[Any],
    *,
    target: str,
) -> tuple[str, ...]:
    """Collect deduplicated compiler flags from target-matching hints."""
    if not hints:
        return ()
    norm_t = _normalize_target(target)
    out: list[str] = []
    for raw in hints:
        hint = _resolve_optional_hint(raw)
        if hint is not None and hint.target == norm_t:
            for flag in hint.cflags:
                if flag and flag not in out:
                    out.append(flag)
    return tuple(out)


def compiler_hint_provenance(hints: Sequence[Any]) -> tuple[str, ...]:
    """Return ordered provenance tags for ``hints``."""
    if not hints:
        return ()
    tags: list[str] = []
    for raw in hints:
        hint = _resolve_optional_hint(raw)
        if hint is not None:
            tags.append(hint.provenance_tag)
        else:
            tags.append(str(raw))
    return tuple(tags)


# }}}
