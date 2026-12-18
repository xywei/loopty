"""Tier 2 deterministic lifter: OpenCL C (``.cl``) and CUDA C (``.cu``) -> Loopty.

Uses a zero-external-dependency recursive/pattern parser for structured
``__kernel void`` (OpenCL) and ``__global__ void`` (CUDA) kernels. Recognizes
standard 1D/2D GPU grid idioms, bounds guards, row-major 2D linearized array
indexing (``i * stride + j``), inner accumulation/reduction loops, and
elementary C math expressions, lifting the math cleanly into a ``@kernel`` and
reconstructing a matching OpenCL GPU ``Schedule``.

Unsupported or low-level constructs (``__local``/``__shared__``,
``barrier``/``__syncthreads``, warp shuffles, atomics) are detected explicitly
and reported in ``draft.warnings`` with actionable Loopty hints.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from loopty.migrate.types import MigrationDraft, SourceKind

__all__ = [
    "CParam",
    "ParsedCKernel",
    "from_cuda",
    "from_opencl",
    "parse_c_kernel",
]


# {{{ C type & math maps

_C_SCALAR_TO_LOOPTY: dict[str, tuple[str, bool, str | None]] = {
    # c_type: (loopty_type_str, needs_numpy, loopty_import_or_None)
    "double": ("Real", False, "Real"),
    "float": ("np.float32", True, None),
    "half": ("np.float16", True, None),
    "int": ("np.int32", True, None),
    "int32_t": ("np.int32", True, None),
    "signed int": ("np.int32", True, None),
    "unsigned int": ("np.uint32", True, None),
    "uint": ("np.uint32", True, None),
    "uint32_t": ("np.uint32", True, None),
    "long": ("Int", False, "Int"),
    "long int": ("Int", False, "Int"),
    "long long": ("Int", False, "Int"),
    "int64_t": ("Int", False, "Int"),
    "ssize_t": ("Int", False, "Int"),
    "ptrdiff_t": ("Int", False, "Int"),
    "unsigned long": ("np.uint64", True, None),
    "unsigned long long": ("np.uint64", True, None),
    "uint64_t": ("np.uint64", True, None),
    "size_t": ("Int", False, "Int"),
    "short": ("np.int16", True, None),
    "int16_t": ("np.int16", True, None),
    "char": ("np.int8", True, None),
    "signed char": ("np.int8", True, None),
    "int8_t": ("np.int8", True, None),
    "unsigned char": ("np.uint8", True, None),
    "uchar": ("np.uint8", True, None),
    "uint8_t": ("np.uint8", True, None),
    "bool": ("Bool", False, "Bool"),
}

_C_INT_TYPES = frozenset(
    {
        "int",
        "int32_t",
        "signed int",
        "unsigned int",
        "uint",
        "uint32_t",
        "long",
        "long int",
        "long long",
        "int64_t",
        "unsigned long",
        "unsigned long long",
        "uint64_t",
        "size_t",
        "ssize_t",
        "ptrdiff_t",
        "short",
        "int16_t",
    }
)

_C_MATH_FUNCS: dict[str, str] = {
    "sqrt": "sqrt",
    "sqrtf": "sqrt",
    "sin": "sin",
    "sinf": "sin",
    "cos": "cos",
    "cosf": "cos",
    "tan": "tan",
    "tanf": "tan",
    "asin": "arcsin",
    "asinf": "arcsin",
    "acos": "arccos",
    "acosf": "arccos",
    "atan": "arctan",
    "atanf": "arctan",
    "atan2": "arctan2",
    "atan2f": "arctan2",
    "sinh": "sinh",
    "sinhf": "sinh",
    "cosh": "cosh",
    "coshf": "cosh",
    "tanh": "tanh",
    "tanhf": "tanh",
    "exp": "exp",
    "expf": "exp",
    "exp2": "exp2",
    "exp2f": "exp2",
    "expm1": "expm1",
    "log": "log",
    "logf": "log",
    "log2": "log2",
    "log2f": "log2",
    "log10": "log10",
    "log10f": "log10",
    "log1p": "log1p",
    "fabs": "abs",
    "fabsf": "abs",
    "abs": "abs",
    "floor": "floor",
    "floorf": "floor",
    "ceil": "ceil",
    "ceilf": "ceil",
    "rint": "rint",
    "erf": "erf",
    "erff": "erf",
    "erfc": "erfc",
    "erfcf": "erfc",
    "hypot": "hypot",
    "hypotf": "hypot",
    "fmax": "fmax",
    "fmaxf": "fmax",
    "fmin": "fmin",
    "fminf": "fmin",
    "pow": "pow",
    "powf": "pow",
}

_C_QUALIFIERS = frozenset(
    {
        "__global",
        "global",
        "__constant",
        "constant",
        "__local",
        "local",
        "__private",
        "private",
        "__restrict__",
        "__restrict",
        "restrict",
        "volatile",
        "const",
    }
)


@dataclass(frozen=True)
class CParam:
    """A parsed OpenCL/CUDA C kernel parameter."""

    name: str
    c_type: str
    is_pointer: bool
    is_const: bool
    is_local: bool
    is_integer: bool


@dataclass(frozen=True)
class _GridVar:
    name: str
    axis: int  # 0 (x), 1 (y), 2 (z)
    bound: str | None = None


@dataclass(frozen=True)
class ParsedCKernel:
    """Structured representation of a parsed OpenCL or CUDA kernel."""

    name: str
    dialect: Literal["opencl", "cuda"]
    params: tuple[CParam, ...]
    body: str


# }}}


# {{{ Preprocessing and kernel header/body extraction


def _strip_comments(source: str) -> str:
    """Remove C ``/* ... */`` and ``// ...`` comments while keeping string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                out.append(source[i])
                if source[i] == "\\" and i + 1 < n:
                    i += 1
                    out.append(source[i])
                elif source[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _preprocess_defines(source: str, warnings: list[str]) -> str:
    """Expand simple numeric ``#define NAME VALUE`` macros and drop directives."""
    defines: dict[str, str] = {}
    kept_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            m = re.match(
                r"#\s*define\s+([A-Za-z_]\w*)\s+([0-9]+(?:\.[0-9]+)?[fFuUlL]*)\s*$",
                stripped,
            )
            if m:
                defines[m.group(1)] = m.group(2)
            elif stripped.startswith("#define"):
                warnings.append(
                    f"Preprocessor macro {stripped!r} was not expanded automatically."
                )
            continue
        kept_lines.append(line)
    text = "\n".join(kept_lines)
    for name, val in defines.items():
        text = re.sub(rf"\b{re.escape(name)}\b", val, text)
    return text


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return index of ``}`` matching ``{`` at ``open_idx``."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("Unbalanced '{' in C kernel source")


def _parse_c_param(raw: str) -> CParam:
    """Parse one C parameter such as ``__global const double * restrict x``."""
    cleaned = raw.strip()
    is_pointer = "*" in cleaned
    # Normalize '*' with spaces around it
    spaced = re.sub(r"\*", " * ", cleaned)
    tokens = [tok for tok in spaced.split() if tok]
    if not tokens:
        raise ValueError(f"Empty C parameter declaration: {raw!r}")

    is_const = "const" in tokens
    is_local = "__local" in tokens or "local" in tokens

    # Last non-qualifier, non-* token is parameter name
    name = tokens[-1]
    if not name.isidentifier():
        raise ValueError(f"Could not parse parameter name from {raw!r}")

    type_tokens = [
        tok for tok in tokens[:-1] if tok != "*" and tok not in _C_QUALIFIERS
    ]
    c_type = " ".join(type_tokens) if type_tokens else "double"
    is_integer = (not is_pointer) and (c_type in _C_INT_TYPES)
    return CParam(
        name=name,
        c_type=c_type,
        is_pointer=is_pointer,
        is_const=is_const,
        is_local=is_local,
        is_integer=is_integer,
    )


def parse_c_kernel(
    source: str,
    dialect: Literal["opencl", "cuda"],
    *,
    kernel_name: str | None = None,
    warnings: list[str] | None = None,
) -> ParsedCKernel:
    """Parse an OpenCL C or CUDA C kernel header and body from ``source``."""
    warn_list = warnings if warnings is not None else []
    clean = _preprocess_defines(_strip_comments(source), warn_list)

    if dialect == "opencl":
        header_re = re.compile(
            r"\b(?:__kernel|kernel)\s+(?:__attribute__\s*\(\([^)]*\)\)\s*)?"
            r"void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{"
        )
    else:
        header_re = re.compile(
            r"\b__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?"
            r"void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{"
        )

    matches = list(header_re.finditer(clean))
    if not matches:
        expected = "__kernel void" if dialect == "opencl" else "__global__ void"
        raise ValueError(
            f"No {dialect.upper()} kernel definition found (expected {expected})"
        )

    chosen = None
    if kernel_name is not None:
        for m in matches:
            if m.group(1) == kernel_name:
                chosen = m
                break
        if chosen is None:
            available = ", ".join(m.group(1) for m in matches)
            raise ValueError(
                f"Kernel {kernel_name!r} not found in {dialect} source "
                f"(available: {available})"
            )
    else:
        chosen = matches[0]
        if len(matches) > 1:
            warn_list.append(
                f"Multiple kernels found ({', '.join(m.group(1) for m in matches)}); "
                f"lifted first kernel {chosen.group(1)!r}."
            )

    name = chosen.group(1)
    raw_params = chosen.group(2).strip()
    params: list[CParam] = []
    if raw_params and raw_params != "void":
        for piece in raw_params.split(","):
            piece = piece.strip()
            if piece:
                params.append(_parse_c_param(piece))

    open_brace = chosen.end() - 1
    close_brace = _find_matching_brace(clean, open_brace)
    body = clean[open_brace + 1 : close_brace]
    return ParsedCKernel(name=name, dialect=dialect, params=tuple(params), body=body)


# }}}


# {{{ Statement splitting & C expression translation


def _split_top_level_statements(block: str) -> list[str]:
    """Split a C block into top-level statements (preserving nested blocks)."""
    stmts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    paren_depth = 0
    i = 0
    n = len(block)

    while i < n:
        ch = block[i]
        if ch in ('"', "'"):
            quote = ch
            buf.append(ch)
            i += 1
            while i < n:
                buf.append(block[i])
                if block[i] == "\\" and i + 1 < n:
                    i += 1
                    buf.append(block[i])
                elif block[i] == quote:
                    i += 1
                    break
                i += 1
            continue

        if ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
            if brace_depth == 0 and paren_depth == 0:
                # Look ahead for an `else` clause attached to an `if (...) { ... }`
                rest = block[i + 1 :].lstrip()
                if rest.startswith("else"):
                    i += 1
                    continue
                stmt = "".join(buf).strip()
                if stmt:
                    stmts.append(stmt)
                buf = []
        elif ch == ";" and brace_depth == 0 and paren_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _split_top_level_args(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_top_level_ternary(expr: str) -> tuple[str, str, str] | None:
    """Split ``cond ? then_expr : else_expr`` at top level if present."""
    depth = 0
    q_idx = -1
    ternary_depth = 0
    for i, ch in enumerate(expr):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == "?":
                if q_idx == -1:
                    q_idx = i
                ternary_depth += 1
            elif ch == ":" and q_idx != -1:
                ternary_depth -= 1
                if ternary_depth == 0:
                    return (
                        expr[:q_idx].strip(),
                        expr[q_idx + 1 : i].strip(),
                        expr[i + 1 :].strip(),
                    )
    return None


def _translate_c_expr(
    expr: str,
    *,
    array_2d_strides: Mapping[str, str],
    math_imports: set[str],
    warnings: list[str],
) -> str:
    """Translate a C arithmetic/indexing expression into clean Python/Loopty."""
    s = expr.strip()
    if not s:
        return s

    # Unwrap outer redundant parens
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    matched = False
                    break
        if matched:
            s = s[1:-1].strip()
        else:
            break

    # Ternary operator -> where(cond, a, b)
    ternary = _find_top_level_ternary(s)
    if ternary is not None:
        cond, then_e, else_e = ternary
        math_imports.add("where")
        c_py = _translate_c_expr(
            cond,
            array_2d_strides=array_2d_strides,
            math_imports=math_imports,
            warnings=warnings,
        )
        t_py = _translate_c_expr(
            then_e,
            array_2d_strides=array_2d_strides,
            math_imports=math_imports,
            warnings=warnings,
        )
        e_py = _translate_c_expr(
            else_e,
            array_2d_strides=array_2d_strides,
            math_imports=math_imports,
            warnings=warnings,
        )
        return f"where({c_py}, {t_py}, {e_py})"

    # Strip C scalar type casts like `(double)`, `(float)`, `(int)`
    s = re.sub(
        r"\(\s*(?:const\s+)?(?:unsigned\s+)?(?:double|float|int|long|short|size_t)\s*\)\s*",
        "",
        s,
    )

    # Strip numeric suffixes: 1.0f -> 1.0, 2.5F -> 2.5, 0.0e0f -> 0.0e0, 1u -> 1
    s = re.sub(
        r"\b(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)[fFlL]\b",
        r"\1",
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)

    # Rewrite 2D linearized array accesses `arr[i * stride + j]` -> `arr[i, j]`
    if array_2d_strides:
        s = _rewrite_2d_subscripts(s, array_2d_strides)

    # Translate C logical operators (avoiding !=)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", "not ", s)

    # Translate fma(a, b, c) -> (a * b + c)
    s = _rewrite_c_calls(s, math_imports=math_imports, warnings=warnings)
    return re.sub(r"\s+", " ", s).strip()


def _match_2d_linear_index(idx_expr: str) -> tuple[str, str, str] | None:
    """Match ``row * stride + col`` (or commuted forms) -> ``(row, stride, col)``."""
    s = idx_expr.strip()
    # Pattern 1: a * stride + b  (or stride * a + b)
    m = re.match(
        r"^\(?([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*|\d+)\)?\s*\+\s*([A-Za-z_]\w*)$",
        s,
    )
    if m:
        return (m.group(1), m.group(2), m.group(3))
    # Pattern 2: b + a * stride
    m = re.match(
        r"^([A-Za-z_]\w*)\s*\+\s*\(?([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*|\d+)\)?$",
        s,
    )
    if m:
        return (m.group(2), m.group(3), m.group(1))
    return None


def _rewrite_2d_subscripts(expr: str, array_2d_strides: Mapping[str, str]) -> str:
    """Rewrite ``arr[row * stride + col]`` to ``arr[row, col]`` for lifted 2D arrays."""
    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        m = re.match(r"([A-Za-z_]\w*)\s*\[", expr[i:])
        if m and m.group(1) in array_2d_strides:
            arr_name = m.group(1)
            expected_stride = array_2d_strides[arr_name]
            bracket_start = i + m.end() - 1
            depth = 0
            j = bracket_start
            while j < n:
                if expr[j] == "[":
                    depth += 1
                elif expr[j] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = expr[bracket_start + 1 : j].strip()
            matched = _match_2d_linear_index(inner)
            if matched is not None:
                a, b, col = matched
                if b == expected_stride:
                    out.append(f"{arr_name}[{a}, {col}]")
                    i = j + 1
                    continue
                if a == expected_stride:
                    out.append(f"{arr_name}[{b}, {col}]")
                    i = j + 1
                    continue
            out.append(expr[i : j + 1])
            i = j + 1
            continue
        out.append(expr[i])
        i += 1
    return "".join(out)


def _rewrite_c_calls(
    expr: str,
    *,
    math_imports: set[str],
    warnings: list[str],
) -> str:
    """Map C math function calls to Loopty equivalents."""
    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        m = re.match(r"([A-Za-z_]\w*)\s*\(", expr[i:])
        if m:
            fname = m.group(1)
            paren_start = i + m.end() - 1
            depth = 0
            j = paren_start
            while j < n:
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = expr[paren_start + 1 : j]
            args = [
                _rewrite_c_calls(a, math_imports=math_imports, warnings=warnings)
                for a in _split_top_level_args(inner)
            ]
            if fname in ("fma", "fmaf") and len(args) == 3:
                out.append(f"({args[0]} * {args[1]} + {args[2]})")
                i = j + 1
                continue
            if fname in _C_MATH_FUNCS:
                mapped = _C_MATH_FUNCS[fname]
                if mapped != "abs":
                    math_imports.add(mapped)
                out.append(f"{mapped}({', '.join(args)})")
                i = j + 1
                continue
            if fname not in ("where", "reduce_sum", "reduce_max", "reduce_min"):
                out.append(f"{fname}({', '.join(args)})")
            else:
                out.append(f"{fname}({', '.join(args)})")
            i = j + 1
            continue
        out.append(expr[i])
        i += 1
    return "".join(out)


# }}}


# {{{ Grid idiom, guard, loop, and reduction extraction


def _detect_gpu_warnings(
    body: str, params: Sequence[CParam], warnings: list[str]
) -> None:
    """Detect low-level GPU constructs and emit actionable Loopty hints."""
    if re.search(r"\b(__local|__shared__)\b", body) or any(p.is_local for p in params):
        warnings.append(
            "Detected __local/__shared__ memory buffer; in Loopty use "
            "scratch(..., memory='local') or Schedule.cache_local(...) / "
            "Schedule.set_memory(..., 'local')."
        )
    if re.search(r"\b(barrier|__syncthreads|__syncwarp)\s*\(", body):
        warnings.append(
            "Detected explicit barrier/__syncthreads(); Loopty automatically inserts "
            "required work-group barriers for local memory schedules."
        )
    if re.search(
        r"\b(__shfl_\w+|sub_group_\w+|__ballot_sync|__any_sync|__all_sync)\s*\(", body
    ):
        warnings.append(
            "Detected warp/sub-group primitive; consider expressing the reduction "
            "declaratively with reduce_sum/reduce_max and "
            "Schedule.parallel_reduce(...)."
        )
    if re.search(
        r"\b(atomicAdd|atomicSub|atomicMax|atomicMin|atomicOr|atomicCAS|"
        r"atomic_add|atomic_sub|atomic_max|atomic_min|atomic_or|atomic_cmpxchg)\s*\(",
        body,
    ):
        warnings.append(
            "Detected atomic operation; Loopty supports "
            "atomic_max/atomic_min/atomic_or "
            "and Schedule.atomic(...) for verified atomic updates."
        )


def _extract_grid_var(stmt: str, dialect: Literal["opencl", "cuda"]) -> _GridVar | None:
    """Match a thread-index declaration statement into ``_GridVar``."""
    # Strip optional leading type declaration: `const int i = ...` / `size_t i = ...`
    m = re.match(
        r"^(?:const\s+)?(?:unsigned\s+)?(?:int|long(?:\s+long)?|size_t|ssize_t|uint|int32_t|int64_t)\s+"
        r"([A-Za-z_]\w*)\s*=\s*(.+)$",
        stmt.strip(),
    )
    if not m:
        return None
    vname, rhs = m.group(1), m.group(2).strip()

    if dialect == "opencl":
        gm = re.match(r"^get_global_id\s*\(\s*([012])\s*\)$", rhs)
        if gm:
            return _GridVar(name=vname, axis=int(gm.group(1)))
        gm2 = re.match(
            r"^(?:get_group_id\s*\(\s*([012])\s*\)\s*\*\s*get_local_size\s*\(\s*\1\s*\)\s*\+\s*get_local_id\s*\(\s*\1\s*\)|"
            r"get_local_id\s*\(\s*([012])\s*\)\s*\+\s*get_group_id\s*\(\s*\2\s*\)\s*\*\s*get_local_size\s*\(\s*\2\s*\))$",
            rhs,
        )
        if gm2:
            axis = int(gm2.group(1) if gm2.group(1) is not None else gm2.group(2))
            return _GridVar(name=vname, axis=axis)
    else:
        axis_map = {"x": 0, "y": 1, "z": 2}
        cm = re.match(
            r"^(?:blockIdx\.([xyz])\s*\*\s*blockDim\.\1\s*\+\s*threadIdx\.\1|"
            r"blockDim\.([xyz])\s*\*\s*blockIdx\.\2\s*\+\s*threadIdx\.\2|"
            r"threadIdx\.([xyz])\s*\+\s*blockIdx\.\3\s*\*\s*blockDim\.\3|"
            r"threadIdx\.([xyz])\s*\+\s*blockDim\.\4\s*\*\s*blockIdx\.\4)$",
            rhs,
        )
        if cm:
            ax_ch = next(g for g in cm.groups() if g is not None)
            return _GridVar(name=vname, axis=axis_map[ax_ch])
    return None


def _extract_bounds_from_cond(
    cond: str,
    grid_names: set[str],
    *,
    negated: bool,
) -> tuple[dict[str, str], list[str]]:
    """Extract ``{var: upper}`` from ``i < n && j < m`` or ``i >= n || j >= m``."""
    sep = "||" if negated else "&&"
    parts = [p.strip() for p in cond.split(sep)]
    bounds: dict[str, str] = {}
    leftover: list[str] = []
    for part in parts:
        p = part.strip("() ")
        if negated:
            m = re.match(r"^([A-Za-z_]\w*)\s*>=\s*([A-Za-z_]\w*|\d+)$", p)
            if m and m.group(1) in grid_names:
                bounds[m.group(1)] = m.group(2)
                continue
        else:
            m = re.match(r"^([A-Za-z_]\w*)\s*<\s*([A-Za-z_]\w*|\d+)$", p)
            if m and m.group(1) in grid_names:
                bounds[m.group(1)] = m.group(2)
                continue
        leftover.append(part)
    return bounds, leftover


@dataclass
class _ForLoop:
    var: str
    bound: str
    body_stmts: list[str]


def _parse_for_loop(stmt: str) -> _ForLoop | None:
    """Parse ``for (int k = 0; k < K; ++k) { ... }`` or single-statement body."""
    m = re.match(r"^for\s*\(([^;]*);([^;]*);([^)]*)\)\s*(.*)$", stmt.strip(), re.DOTALL)
    if not m:
        return None
    init, cond, step, rest = (
        m.group(1).strip(),
        m.group(2).strip(),
        m.group(3).strip(),
        m.group(4).strip(),
    )
    im = re.match(
        r"^(?:(?:unsigned\s+)?(?:int|long(?:\s+long)?|size_t|int32_t|int64_t)\s+)?([A-Za-z_]\w*)\s*=\s*0$",
        init,
    )
    if not im:
        return None
    var = im.group(1)
    cm = re.match(rf"^{re.escape(var)}\s*<\s*([A-Za-z_]\w*|\d+)$", cond)
    if not cm:
        return None
    bound = cm.group(1)
    # Verify unit increment
    if not re.match(
        rf"^(?:\+\+{re.escape(var)}|{re.escape(var)}\+\+|{re.escape(var)}\s*\+=\s*1|{re.escape(var)}\s*=\s*{re.escape(var)}\s*\+\s*1)$",
        step,
    ):
        return None
    if rest.startswith("{") and rest.endswith("}"):
        inner = rest[1:-1]
        body_stmts = _split_top_level_statements(inner)
    else:
        body_stmts = [rest.rstrip(";").strip()] if rest.strip() else []
    return _ForLoop(var=var, bound=bound, body_stmts=body_stmts)


def _unwrap_if_guard(stmt: str) -> tuple[str, list[str], list[str] | None] | None:
    """Parse ``if (cond) { then_stmts } [else { else_stmts }]``."""
    s = stmt.strip()
    if not s.startswith("if"):
        return None
    m = re.match(r"^if\s*\(", s)
    if not m:
        return None
    # Match condition paren
    depth = 0
    i = m.end() - 1
    while i < len(s):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0:
        return None
    cond = s[m.end() : i].strip()
    rest = s[i + 1 :].strip()
    if rest.startswith("{"):
        close = _find_matching_brace(rest, 0)
        then_stmts = _split_top_level_statements(rest[1:close])
        after = rest[close + 1 :].strip()
        else_stmts: list[str] | None = None
        if after.startswith("else"):
            after_else = after[4:].strip()
            if after_else.startswith("{"):
                eclose = _find_matching_brace(after_else, 0)
                else_stmts = _split_top_level_statements(after_else[1:eclose])
            else:
                else_stmts = [after_else.rstrip(";").strip()]
        return cond, then_stmts, else_stmts
    # Single-statement if (e.g. `if (i >= n) return`)
    return cond, [rest.rstrip(";").strip()], None


# }}}


# {{{ Main C lifter (`from_opencl`, `from_cuda`)


def _safe_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit() or keyword.iskeyword(clean):
        clean = f"k_{clean}"
    return clean


def _lift_c_kernel(
    source: str,
    dialect: Literal["opencl", "cuda"],
    *,
    kernel_name: str | None = None,
    block_size: int | None = None,
) -> MigrationDraft:
    warnings: list[str] = []
    parsed = parse_c_kernel(source, dialect, kernel_name=kernel_name, warnings=warnings)
    kname = _safe_ident(parsed.name)
    _detect_gpu_warnings(parsed.body, parsed.params, warnings)

    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    # 1. Parse top-level statements: extract grid variables and bounds guards
    raw_stmts = _split_top_level_statements(parsed.body)
    grid_vars: list[_GridVar] = []
    grid_bounds: dict[str, str] = {}
    body_stmts: list[str] = []
    extra_guards: list[str] = []

    def _consume_stmts(stmts: list[str]) -> None:
        grid_names = {gv.name for gv in grid_vars}
        for st in stmts:
            gv = _extract_grid_var(st, dialect)
            if gv is not None:
                grid_vars.append(gv)
                grid_names.add(gv.name)
                continue
            unwrapped = _unwrap_if_guard(st)
            if unwrapped is not None:
                cond, then_s, else_s = unwrapped
                # Early return guard: `if (i >= n) return`
                if (
                    else_s is None
                    and len(then_s) == 1
                    and then_s[0].strip() == "return"
                ):
                    found_b, leftover = _extract_bounds_from_cond(
                        cond, grid_names, negated=True
                    )
                    if found_b and not leftover:
                        grid_bounds.update(found_b)
                        continue
                # Enclosing bounds guard: `if (i < n && j < m) { ... }`
                if else_s is None:
                    found_b, leftover = _extract_bounds_from_cond(
                        cond, grid_names, negated=False
                    )
                    if found_b:
                        grid_bounds.update(found_b)
                        extra_guards.extend(leftover)
                        _consume_stmts(then_s)
                        continue
            body_stmts.append(st)

    _consume_stmts(raw_stmts)

    # Also collect inner `for` loop bounds so we can infer 2D shapes across reductions!
    all_var_bounds: dict[str, str] = dict(grid_bounds)
    for st in body_stmts:
        fl = _parse_for_loop(st)
        if fl is not None:
            all_var_bounds[fl.var] = fl.bound

    # 2. Scan array accesses across body_stmts to infer written arrays & 2D shapes!
    pointer_params = [p for p in parsed.params if p.is_pointer]
    pointer_names = {p.name for p in pointer_params}
    int_param_names = {p.name for p in parsed.params if p.is_integer}
    written_arrays: set[str] = set()

    full_body_text = "\n".join(body_stmts)
    for pname in pointer_names:
        if re.search(
            rf"\b{re.escape(pname)}\s*\[[^\]]+\]\s*(?:[+\-*/]?=(?!=))", full_body_text
        ):
            written_arrays.add(pname)

    # Collect all subscript expressions for each pointer parameter
    arr_subscripts: dict[str, list[str]] = {p.name: [] for p in pointer_params}
    i = 0
    n_text = len(full_body_text)
    while i < n_text:
        m = re.match(r"([A-Za-z_]\w*)\s*\[", full_body_text[i:])
        if m and m.group(1) in pointer_names:
            aname = m.group(1)
            bstart = i + m.end() - 1
            depth = 0
            j = bstart
            while j < n_text:
                if full_body_text[j] == "[":
                    depth += 1
                elif full_body_text[j] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            arr_subscripts[aname].append(full_body_text[bstart + 1 : j].strip())
            i = j + 1
            continue
        i += 1

    # Infer shape (1D or 2D) for each array parameter
    array_shapes: dict[str, tuple[str, ...]] = {}
    array_2d_strides: dict[str, str] = {}
    shape_size_names: set[str] = set()

    for p in pointer_params:
        subs = arr_subscripts[p.name]
        inferred_2d: tuple[str, str] | None = None
        stride_name: str | None = None
        all_2d = bool(subs)
        for sub in subs:
            matched = _match_2d_linear_index(sub)
            if matched is None:
                all_2d = False
                break
            a, b, col = matched
            # Identify which of (a, b) is the stride matching col's bound (or int param)
            col_b = all_var_bounds.get(col)
            if b == col_b or (b in int_param_names and a in all_var_bounds):
                row_var, str_sym = a, b
            elif a == col_b or (a in int_param_names and b in all_var_bounds):
                row_var, str_sym = b, a
            else:
                all_2d = False
                break
            row_b = all_var_bounds.get(row_var)
            if row_b is None:
                all_2d = False
                break
            cand = (row_b, str_sym)
            if inferred_2d is None:
                inferred_2d = cand
                stride_name = str_sym
            elif inferred_2d != cand:
                all_2d = False
                break

        if all_2d and inferred_2d is not None and stride_name is not None:
            array_shapes[p.name] = inferred_2d
            array_2d_strides[p.name] = stride_name
            for d in inferred_2d:
                if d.isidentifier():
                    shape_size_names.add(d)
        else:
            # 1D inference: look at simple `arr[v]` accesses
            dim_1d: str | None = None
            for sub in subs:
                if sub in all_var_bounds:
                    dim_1d = all_var_bounds[sub]
                    break
            if dim_1d is None and grid_vars:
                dim_1d = grid_bounds.get(grid_vars[0].name)
            if dim_1d is None:
                # Fallback to first integer parameter or 'n'
                dim_1d = next(iter(int_param_names), "n")
                warnings.append(
                    f"Could not infer exact length of array {p.name!r}; "
                    f"assumed Fin[{dim_1d}]."
                )
            array_shapes[p.name] = (dim_1d,)
            if dim_1d.isidentifier():
                shape_size_names.add(dim_1d)

    # 3. Determine natural outer loop order for grid_vars!
    # If a 2D written array is accessed as `out[row, col]`, order loops `(row, col)`
    # so the @kernel matches row-major indexing cleanly.
    ordered_grid_vars = list(grid_vars)
    if len(grid_vars) == 2:
        gv_by_name = {gv.name: gv for gv in grid_vars}
        for aname in sorted(written_arrays):
            if aname in array_2d_strides and arr_subscripts.get(aname):
                matched = _match_2d_linear_index(arr_subscripts[aname][0])
                if matched is not None:
                    a, b, col = matched
                    row = a if b == array_2d_strides[aname] else b
                    if row in gv_by_name and col in gv_by_name and row != col:
                        ordered_grid_vars = [gv_by_name[row], gv_by_name[col]]
                        break

    # 4. Classify parameters into Loopty @kernel parameters vs extracted sizes
    param_lines: list[str] = []
    extracted_args: list[str] = []
    extracted_sizes: list[str] = []
    scalar_param_names: set[str] = set()

    for p in parsed.params:
        if p.is_pointer:
            extracted_args.append(p.name)
            shape = array_shapes[p.name]
            axes_s = ", ".join(f"Fin[{d}]" for d in shape)
            lt_type, needs_np, lt_imp = _C_SCALAR_TO_LOOPTY.get(
                p.c_type, ("Real", False, "Real")
            )
            if needs_np:
                need_numpy.add(True)
            if lt_imp:
                loopty_imports.add(lt_imp)
            param_lines.append(f"    {p.name}: Arr[{axes_s}, {lt_type}],")
        elif p.is_integer and p.name in shape_size_names:
            extracted_sizes.append(p.name)
        else:
            extracted_args.append(p.name)
            scalar_param_names.add(p.name)
            lt_type, needs_np, lt_imp = _C_SCALAR_TO_LOOPTY.get(
                p.c_type, ("Real", False, "Real")
            )
            if needs_np:
                need_numpy.add(True)
            if lt_imp:
                loopty_imports.add(lt_imp)
            param_lines.append(f"    {p.name}: {lt_type},")

    # 5. Helper to pick `.dom` expression for a loop variable bound
    def _pick_dom(bound: str | None, in_scope: Mapping[str, str]) -> str:
        if bound is None:
            return "Fin[n]"
        ordered_arrs = sorted(
            array_shapes.items(),
            key=lambda kv: (0 if kv[0] in written_arrays else 1, kv[0]),
        )
        # Axis 0 match
        for aname, shape in ordered_arrs:
            if len(shape) >= 1 and shape[0] == bound:
                return f"{aname}.dom"
        # Axis 1 match with in-scope axis 0
        for aname, shape in ordered_arrs:
            if len(shape) >= 2 and shape[1] == bound:
                for vname, vbound in in_scope.items():
                    if vbound == shape[0]:
                        return f"{aname}.dom[{vname}]"
        if bound.isdigit() or bound in scalar_param_names:
            return f"Fin[{bound}]"
        for aname, shape in ordered_arrs:
            if len(shape) >= 2 and shape[1] == bound:
                return f"{aname}.dom[0]"
        return f"Fin[{bound}]"

    # 6. Emit @kernel body
    body_lines: list[str] = []
    indent_level = 1
    in_scope: dict[str, str] = {}

    if not ordered_grid_vars:
        warnings.append(
            f"No standard {dialect.upper()} thread-index idiom detected "
            "(get_global_id / blockIdx*blockDim+threadIdx)."
        )

    for gv in ordered_grid_vars:
        bound = grid_bounds.get(gv.name)
        if bound is None and len(pointer_params) >= 1:
            bound = array_shapes[pointer_params[0].name][0]
            warnings.append(
                f"No explicit upper bound guard found for {gv.name!r}; "
                f"inferred bound {bound!r} from array arguments."
            )
        dom_s = _pick_dom(bound, in_scope)
        body_lines.append(f"{'    ' * indent_level}for {gv.name} in {dom_s}:")
        if bound is not None:
            in_scope[gv.name] = bound
        indent_level += 1

    if extra_guards:
        cond_py = " and ".join(
            _translate_c_expr(
                g,
                array_2d_strides=array_2d_strides,
                math_imports=math_imports,
                warnings=warnings,
            )
            for g in extra_guards
        )
        body_lines.append(f"{'    ' * indent_level}if {cond_py}:")
        indent_level += 1

    def _emit_stmt_list(
        stmts: list[str],
        level: int,
        scope_bounds: dict[str, str],
    ) -> None:
        idx = 0
        while idx < len(stmts):
            st = stmts[idx].strip()
            if not st or st == "return":
                idx += 1
                continue

            # Pattern A: `double acc = 0.0;` + `for (int k = 0; k < K; ++k)` reduction
            decl_m = re.match(
                r"^(?:const\s+)?(?:unsigned\s+)?(?:double|float|int|long(?:\s+long)?|half)\s+"
                r"([A-Za-z_]\w*)\s*=\s*(.+)$",
                st,
            )
            if decl_m and idx + 1 < len(stmts):
                acc_var = decl_m.group(1)
                init_val = decl_m.group(2).strip()
                nxt_for = _parse_for_loop(stmts[idx + 1])
                if nxt_for is not None and len(nxt_for.body_stmts) == 1:
                    acc_stmt = nxt_for.body_stmts[0].strip()
                    red_kind: str | None = None
                    red_expr: str | None = None

                    # Sum accumulation: `acc += expr` or `acc = acc + expr`
                    if re.match(r"^(?:0|0\.0[fFlL]?|0\.0e[+-]?\d+[fFlL]?)$", init_val):
                        m_pluseq = re.match(
                            rf"^{re.escape(acc_var)}\s*\+=\s*(.+)$", acc_stmt
                        )
                        m_eqplus = re.match(
                            rf"^{re.escape(acc_var)}\s*=\s*{re.escape(acc_var)}\s*\+\s*(.+)$",
                            acc_stmt,
                        )
                        if m_pluseq:
                            red_kind = "reduce_sum"
                            red_expr = m_pluseq.group(1)
                        elif m_eqplus:
                            red_kind = "reduce_sum"
                            red_expr = m_eqplus.group(1)
                    # Max reduction: `m = -INFINITY; for (...) { m = fmax(m, expr); }`
                    elif (
                        "INFINITY" in init_val
                        or "FLT_MAX" in init_val
                        or "DBL_MAX" in init_val
                    ):
                        m_fmax = re.match(
                            rf"^{re.escape(acc_var)}\s*=\s*fmaxf?\s*\(\s*{re.escape(acc_var)}\s*,\s*(.+)\)$",
                            acc_stmt,
                        )
                        m_fmin = re.match(
                            rf"^{re.escape(acc_var)}\s*=\s*fminf?\s*\(\s*{re.escape(acc_var)}\s*,\s*(.+)\)$",
                            acc_stmt,
                        )
                        if m_fmax:
                            red_kind = "reduce_max"
                            red_expr = m_fmax.group(1)
                        elif m_fmin:
                            red_kind = "reduce_min"
                            red_expr = m_fmin.group(1)

                    if red_kind is not None and red_expr is not None:
                        loopty_imports.add(red_kind)
                        dom_s = _pick_dom(nxt_for.bound, scope_bounds)
                        expr_py = _translate_c_expr(
                            red_expr,
                            array_2d_strides=array_2d_strides,
                            math_imports=math_imports,
                            warnings=warnings,
                        )
                        red_call = f"{red_kind}({expr_py} for {nxt_for.var} in {dom_s})"
                        emit_level = level
                        if red_kind in ("reduce_max", "reduce_min"):
                            if not dom_s.startswith("Fin["):
                                body_lines.append(
                                    f"{'    ' * emit_level}if {dom_s}.size > 0:"
                                )
                                emit_level += 1
                            elif not (
                                dom_s[4:-1].isdigit() and int(dom_s[4:-1]) > 0
                            ):
                                body_lines.append(
                                    f"{'    ' * emit_level}if {dom_s[4:-1]} > 0:"
                                )
                                emit_level += 1
                        # Fuse directly into `out[...] = acc;` when immediately stored
                        if idx + 2 < len(stmts):
                            store_m = re.match(
                                rf"^(.+?)\s*=\s*{re.escape(acc_var)}$",
                                stmts[idx + 2].strip(),
                            )
                            if store_m and not re.search(
                                r"[=!<>+\-*/]$", store_m.group(1)
                            ):
                                lhs_py = _translate_c_expr(
                                    store_m.group(1),
                                    array_2d_strides=array_2d_strides,
                                    math_imports=math_imports,
                                    warnings=warnings,
                                )
                                body_lines.append(
                                    f"{'    ' * emit_level}{lhs_py} = {red_call}"
                                )
                                idx += 3
                                continue
                        body_lines.append(
                            f"{'    ' * emit_level}{acc_var} = {red_call}"
                        )
                        idx += 2
                        continue

            # Pattern B: direct `for` loop
            fl = _parse_for_loop(st)
            if fl is not None:
                dom_s = _pick_dom(fl.bound, scope_bounds)
                body_lines.append(f"{'    ' * level}for {fl.var} in {dom_s}:")
                child_scope = {**scope_bounds, fl.var: fl.bound}
                _emit_stmt_list(fl.body_stmts, level + 1, child_scope)
                idx += 1
                continue

            # Pattern C: `if (cond) { ... } [else { ... }]`
            unwrapped = _unwrap_if_guard(st)
            if unwrapped is not None:
                cond, then_s, else_s = unwrapped
                cond_py = _translate_c_expr(
                    cond,
                    array_2d_strides=array_2d_strides,
                    math_imports=math_imports,
                    warnings=warnings,
                )
                body_lines.append(f"{'    ' * level}if {cond_py}:")
                _emit_stmt_list(then_s, level + 1, scope_bounds)
                if else_s:
                    body_lines.append(f"{'    ' * level}else:")
                    _emit_stmt_list(else_s, level + 1, scope_bounds)
                idx += 1
                continue

            # Pattern D: local scalar variable declaration `double t = expr`
            if decl_m:
                vname = decl_m.group(1)
                rhs_py = _translate_c_expr(
                    decl_m.group(2),
                    array_2d_strides=array_2d_strides,
                    math_imports=math_imports,
                    warnings=warnings,
                )
                body_lines.append(f"{'    ' * level}{vname} = {rhs_py}")
                idx += 1
                continue

            # Skip __local/__shared__ declarations & barrier calls (already warned)
            if re.match(
                r"^(?:__local|__shared__|barrier|__syncthreads|__syncwarp)\b", st
            ):
                body_lines.append(f"{'    ' * level}# TODO (lifted warning): {st}")
                idx += 1
                continue

            # Pattern E: compound or plain assignment
            asgn_m = re.match(r"^(.+?)\s*(\+=|-=|\*=|/=|=)\s*(.+)$", st)
            if asgn_m and not re.search(r"[=!<>]$", asgn_m.group(1).strip()):
                lhs_py = _translate_c_expr(
                    asgn_m.group(1),
                    array_2d_strides=array_2d_strides,
                    math_imports=math_imports,
                    warnings=warnings,
                )
                op = asgn_m.group(2)
                rhs_py = _translate_c_expr(
                    asgn_m.group(3),
                    array_2d_strides=array_2d_strides,
                    math_imports=math_imports,
                    warnings=warnings,
                )
                body_lines.append(f"{'    ' * level}{lhs_py} {op} {rhs_py}")
                idx += 1
                continue

            warnings.append(f"Unrecognized C statement preserved as comment: {st!r}")
            body_lines.append(f"{'    ' * level}# TODO: {st}")
            idx += 1

    _emit_stmt_list(body_stmts, indent_level, in_scope)

    if len(body_lines) == indent_level - 1 or not body_lines:
        body_lines.append(f"{'    ' * indent_level}pass")

    kernel_lines = [
        "@kernel",
        f"def {kname}(",
        *param_lines,
        "):",
        *body_lines,
    ]
    kernel_source = "\n".join(kernel_lines)

    # 7. Reconstruct GPU Schedule (`split` + `on_groups` + `on_items`)
    sched_lines = [
        "def schedule() -> Schedule:",
        f"    sched = Schedule({kname}, target='opencl')",
    ]
    if len(ordered_grid_vars) == 1:
        gv = ordered_grid_vars[0]
        bs = block_size or 64
        sched_lines.append(f"    sched = sched.split({kname}.{gv.name}, {bs})")
        sched_lines.append(f"    sched = sched.on_groups({kname}.{gv.name}.outer)")
        sched_lines.append(f"    sched = sched.on_items({kname}.{gv.name}.inner)")
    elif len(ordered_grid_vars) >= 2:
        bs = block_size or 16
        # Map inner (contiguous row-major column) loop to axis=0 for coalescing,
        # outer row loop to axis=1.
        outer_gv, inner_gv = ordered_grid_vars[0], ordered_grid_vars[1]
        sched_lines.append(f"    sched = sched.split({kname}.{outer_gv.name}, {bs})")
        sched_lines.append(f"    sched = sched.split({kname}.{inner_gv.name}, {bs})")
        sched_lines.append(
            f"    sched = sched.on_groups({kname}.{outer_gv.name}.outer, axis=1)"
        )
        sched_lines.append(
            f"    sched = sched.on_groups({kname}.{inner_gv.name}.outer, axis=0)"
        )
        sched_lines.append(
            f"    sched = sched.on_items({kname}.{outer_gv.name}.inner, axis=1)"
        )
        sched_lines.append(
            f"    sched = sched.on_items({kname}.{inner_gv.name}.inner, axis=0)"
        )
    sched_lines.append("    return sched")
    schedule_source = "\n".join(sched_lines)

    # 8. Assemble full runnable Python module
    header_lines = ["from __future__ import annotations", ""]
    if need_numpy:
        header_lines.append("import numpy as np")
    header_lines.append(f"from loopty import {', '.join(sorted(loopty_imports))}")
    if math_imports:
        header_lines.append(
            f"from loopty.math import {', '.join(sorted(math_imports))}"
        )

    full_source = (
        "\n".join(header_lines)
        + "\n\n\n"
        + kernel_source
        + "\n\n\n"
        + schedule_source
        + "\n"
    )

    source_kind: SourceKind = dialect
    return MigrationDraft(
        kernel_name=kname,
        source_kind=source_kind,
        kernel_source=kernel_source,
        schedule_source=schedule_source,
        full_source=full_source,
        warnings=tuple(warnings),
        extracted_args=tuple(extracted_args),
        extracted_sizes=tuple(extracted_sizes),
    )


def from_opencl(
    source: str,
    *,
    kernel_name: str | None = None,
    block_size: int | None = None,
) -> MigrationDraft:
    """Deterministically lift an OpenCL C (``.cl``) kernel into a ``MigrationDraft``."""
    return _lift_c_kernel(
        source,
        "opencl",
        kernel_name=kernel_name,
        block_size=block_size,
    )


def from_cuda(
    source: str,
    *,
    kernel_name: str | None = None,
    block_size: int | None = None,
) -> MigrationDraft:
    """Deterministically lift a CUDA C (``.cu``) kernel into a ``MigrationDraft``."""
    return _lift_c_kernel(
        source,
        "cuda",
        kernel_name=kernel_name,
        block_size=block_size,
    )


# }}}
