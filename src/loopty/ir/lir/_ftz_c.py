# SPDX-License-Identifier: MIT
"""Scoped x86 MXCSR FTZ+DAZ lowering helper and ``fp_relaxed`` provenance."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

__all__ = [
    "FTZ_EVIDENCE_LABEL",
    "FTZ_MODES",
    "normalize_ftz_mode",
    "resolve_ftz_enabled",
    "wrap_c_ftz_daz",
]

FTZ_MODES: tuple[str, ...] = ("on", "off", "auto")
FTZ_EVIDENCE_LABEL: str = "fp_relaxed"

_C_FUNC_RE = re.compile(
    r"(?m)^(?P<ret>(?:void|int64_t|int32_t|uint64_t|uint32_t|uint16_t|uint8_t|double|float|bool)"
    r"(?:\s+__attribute__\s*\(\([^)]*\)\))?)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<params>[^)]*)\)\s*\{"
)

_MXCSR_HEADER = (
    "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
    "#include <xmmintrin.h>\n"
    "#if defined(__SSE3__)\n"
    "#include <pmmintrin.h>\n"
    "#endif\n"
    "#endif\n"
)

_NARROW_FLOAT_TOKENS = frozenset(
    {
        "f32",
        "float32",
        "float",
        "f16",
        "float16",
        "bf16",
        "bfloat16",
        "c64",
        "complex64",
    }
)


def normalize_ftz_mode(mode: str) -> str:
    """Validate and normalize an FTZ mode (``'on'``, ``'off'``, or ``'auto'``)."""
    if not isinstance(mode, str):
        raise ValueError(
            f"with_ftz(mode=...): expected one of {FTZ_MODES}, got {mode!r}"
        )
    norm = mode.strip().lower()
    if norm not in FTZ_MODES:
        raise ValueError(
            f"with_ftz(mode=...): expected one of {FTZ_MODES}, got {mode!r}"
        )
    return norm


def _dtype_is_narrow_float(dtype: Any) -> bool:
    if dtype is None:
        return False
    for attr in ("scalar", "name", "__name__"):
        tok = getattr(dtype, attr, None)
        if isinstance(tok, str) and tok.lower() in _NARROW_FLOAT_TOKENS:
            return True
    return str(dtype).strip().lower() in _NARROW_FLOAT_TOKENS


def resolve_ftz_enabled(
    mode: str,
    dtypes: Iterable[Any] = (),
    *,
    float_cert: Any = None,
) -> bool:
    """Decide whether FTZ+DAZ lowering is active for ``mode`` and ``dtypes``."""
    norm = normalize_ftz_mode(mode)
    if norm == "on":
        return True
    if norm == "off":
        return False
    # `mode == "auto"`: honor an explicit FloatFormatCert if provided; otherwise
    # enable automatically for narrow floating-point formats (f32/c64/f16/bf16).
    if float_cert is not None:
        needs_ftz = getattr(float_cert, "needs_ftz_or_rescale", None)
        if isinstance(needs_ftz, bool):
            return needs_ftz
        subnormal_free = getattr(float_cert, "subnormal_free", None)
        if isinstance(subnormal_free, bool):
            return not subnormal_free
        status = str(
            getattr(float_cert, "status", getattr(float_cert, "verdict", ""))
        ).upper()
        if "SUBNORMAL" in status:
            return True
        if "NORMAL_SAFE" in status or status == "SAFE":
            return False
    return any(_dtype_is_narrow_float(dt) for dt in dtypes)


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    in_str: str | None = None
    comment = ""
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if comment == "//":
            if ch == "\n":
                comment = ""
        elif comment == "/*":
            if ch == "*" and nxt == "/":
                comment = ""
                i += 1
        elif in_str is not None:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        elif ch == "/" and nxt in ("/", "*"):
            comment = ch + nxt
            i += 1
        elif ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unbalanced braces in C99 source")


def _parse_param_names(params_str: str) -> list[str]:
    stripped = params_str.strip()
    if not stripped or stripped == "void":
        return []
    names: list[str] = []
    for raw in stripped.split(","):
        text = " ".join(raw.strip().split())
        if not text:
            continue
        if "*" in text:
            right = text.rsplit("*", 1)[1]
            tokens = [
                t
                for t in right.replace("__restrict__", " ")
                .replace("restrict", " ")
                .split()
                if t and t != "const"
            ]
            if not tokens:
                raise ValueError(f"cannot parse C pointer parameter name from {raw!r}")
            names.append(tokens[-1])
        else:
            tokens = text.split()
            if len(tokens) < 2:
                raise ValueError(f"cannot parse C scalar parameter name from {raw!r}")
            names.append(tokens[-1])
    return names


def wrap_c_ftz_daz(source: str, *, entry_name: str | None = None) -> str:
    """Wrap C99 entrypoint ``entry_name`` with scoped x86 MXCSR FTZ+DAZ save/restore.

    Guarantees exact MXCSR restoration before returning to the caller. On
    non-x86 architectures the MXCSR guards compile away cleanly as a no-op.
    """
    matches = list(_C_FUNC_RE.finditer(source))
    if not matches:
        return source
    target_match = None
    if entry_name is not None:
        for m in reversed(matches):
            if m.group("name") == entry_name:
                target_match = m
                break
    if target_match is None:
        target_match = matches[-1]

    open_idx = target_match.end() - 1
    close_idx = _find_matching_brace(source, open_idx)
    before = source[: target_match.start()]
    ret_decl = target_match.group("ret").strip()
    fn_name = target_match.group("name")
    params_str = target_match.group("params").strip()
    body = source[open_idx + 1 : close_idx]
    after = source[close_idx + 1 :]

    if f"__loopty_ftz_body_{fn_name}" in source:
        return source

    arg_names = ", ".join(_parse_param_names(params_str))
    body_fn = f"__loopty_ftz_body_{fn_name}"
    ret_base = ret_decl.split()[0]
    is_void = ret_base == "void"

    header = "" if "<xmmintrin.h>" in before else _MXCSR_HEADER
    call_line = (
        f"    {body_fn}({arg_names});\n"
        if is_void
        else f"    {ret_base} const __loopty_ftz_ret = {body_fn}({arg_names});\n"
    )
    ret_line = "" if is_void else "    return __loopty_ftz_ret;\n"

    return (
        f"{header}{before}"
        f"static {ret_decl} {body_fn}({params_str}) {{{body}}}\n\n"
        f"/* loopty: fp_relaxed (scoped MXCSR FTZ+DAZ with guaranteed restore) */\n"
        f"{ret_decl} {fn_name}({params_str}) {{\n"
        "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
        "    unsigned int const __loopty_saved_mxcsr = _mm_getcsr();\n"
        "#if defined(__SSE3__)\n"
        "    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);\n"
        "    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);\n"
        "#else\n"
        "    _mm_setcsr(__loopty_saved_mxcsr | 0x8040u);\n"
        "#endif\n"
        "#endif\n"
        f"{call_line}"
        "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
        "    _mm_setcsr(__loopty_saved_mxcsr);\n"
        "#endif\n"
        f"{ret_line}"
        f"}}{after}"
    )
