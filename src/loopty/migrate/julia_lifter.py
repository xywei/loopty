"""Zero-external-dependency deterministic lifter: Julia (``.jl``) -> Loopty.

Parses idiomatic Julia numerical kernels (``function foo!(...) ... end`` and
one-liners ``foo(x, y) = ...``), strips performance macros (``@inbounds``,
``@simd``, ``@threads``, ``@turbo``, ``@fastmath``, ``@views``), converts
1-based Julia loops and indexing (``1:n``, ``1:size(A, 1)``, ``axes(A, 1)``)
into 0-based Loopty ``Fin[...]`` loops, handles dotted broadcasts
(``out .= alpha .* x .+ y``) and ``CUDA.jl`` thread-index idioms, and
reconstructs matching CPU/GPU ``Schedule``s.
"""

from __future__ import annotations

import keyword
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loopty.migrate.types import MigrationDraft

__all__ = ["JuliaParam", "from_julia"]


# {{{ Julia type & math tables

_JULIA_SCALAR_MAP: dict[str, tuple[str, bool, str | None]] = {
    "Float64": ("Real", False, "Real"),
    "Float32": ("np.float32", True, None),
    "Float16": ("np.float16", True, None),
    "Int64": ("Int", False, "Int"),
    "Int": ("Int", False, "Int"),
    "Int32": ("np.int32", True, None),
    "UInt32": ("np.uint32", True, None),
    "UInt64": ("np.uint64", True, None),
    "ComplexF64": ("Complex", False, "Complex"),
    "Complex{Float64}": ("Complex", False, "Complex"),
    "ComplexF32": ("np.complex64", True, None),
    "Complex{Float32}": ("np.complex64", True, None),
    "Bool": ("Bool", False, "Bool"),
    "Real": ("Real", False, "Real"),
}

_JULIA_MATH_FUNCS: dict[str, str] = {
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asinh": "asinh",
    "abs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "erf": "erf",
    "erfc": "erfc",
    "hypot": "hypot",
    "max": "fmax",
    "min": "fmin",
    "ifelse": "where",
    "real": "real",
    "imag": "imag",
    "conj": "conj",
    "isfinite": "isfinite",
}

_JULIA_SCALAR_HINT_NAMES = frozenset(
    {
        "a",
        "alpha",
        "b",
        "beta",
        "c",
        "dt",
        "dx",
        "dy",
        "eps",
        "gamma",
        "h",
        "s",
        "scale",
        "sigma",
        "val",
    }
)


@dataclass(frozen=True)
class JuliaParam:
    """A parsed Julia function parameter."""

    name: str
    elem_type: str | None
    rank: int | None  # 0 for scalar, >= 1 for typed array, None if untyped


def _safe_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name.rstrip("!"))
    if not clean or clean[0].isdigit() or keyword.iskeyword(clean):
        clean = f"k_{clean}"
    return clean


# }}}


# {{{ Julia source parsing helpers


def _strip_julia_comments(source: str) -> str:
    """Remove Julia ``#= ... =#`` block comments and ``# ...`` line comments."""
    s = re.sub(r"#=.*?=#", "", source, flags=re.DOTALL)
    out: list[str] = []
    for line in s.splitlines():
        # Strip `# ...` outside string literals
        in_str = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if ch == '"' and (idx == 0 or line[idx - 1] != "\\"):
                in_str = not in_str
            elif ch == "#" and not in_str:
                cut = idx
                break
        out.append(line[:cut])
    return "\n".join(out)


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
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


def _parse_julia_param(raw: str) -> JuliaParam:
    s = raw.strip()
    # Drop default value `= ...`
    if "=" in s:
        s = s.split("=", 1)[0].strip()
    if "::" not in s:
        return JuliaParam(name=s, elem_type=None, rank=None)
    name, tspec = (p.strip() for p in s.split("::", 1))

    # AbstractVector{T} / Vector{T} / CuDeviceVector{T}
    m1 = re.match(
        r"^(?:AbstractVector|Vector|DenseVector|CuDeviceVector|CuVector)\s*\{\s*([^,}]+)",
        tspec,
    )
    if m1:
        return JuliaParam(name=name, elem_type=m1.group(1).strip(), rank=1)

    # AbstractMatrix{T} / Matrix{T} / CuDeviceMatrix{T}
    m2 = re.match(
        r"^(?:AbstractMatrix|Matrix|DenseMatrix|CuDeviceMatrix|CuMatrix)\s*\{\s*([^,}]+)",
        tspec,
    )
    if m2:
        return JuliaParam(name=name, elem_type=m2.group(1).strip(), rank=2)

    # AbstractArray{T, N} / Array{T, N} / CuDeviceArray{T, N}
    mn = re.match(
        r"^(?:AbstractArray|Array|DenseArray|CuDeviceArray|CuArray)\s*\{\s*([^,}]+)\s*,\s*(\d+)",
        tspec,
    )
    if mn:
        return JuliaParam(
            name=name, elem_type=mn.group(1).strip(), rank=int(mn.group(2))
        )

    # Untyped AbstractVector / AbstractMatrix
    if tspec in ("AbstractVector", "Vector", "CuDeviceVector"):
        return JuliaParam(name=name, elem_type="Float64", rank=1)
    if tspec in ("AbstractMatrix", "Matrix", "CuDeviceMatrix"):
        return JuliaParam(name=name, elem_type="Float64", rank=2)

    return JuliaParam(name=name, elem_type=tspec, rank=0)


def _extract_julia_function(
    source: str,
    kernel_name: str | None,
    warnings: list[str],
) -> tuple[str, list[JuliaParam], list[str], bool]:
    """Extract ``(raw_name, params, body_lines, is_oneliner)`` from Julia source."""
    clean = textwrap.dedent(_strip_julia_comments(source))
    lines = clean.splitlines()

    # Search for `function name(params)` ... `end` blocks
    fn_header_re = re.compile(
        r"^\s*function\s+([A-Za-z_]\w*!?)\s*\(([^)]*)\)(?:\s*where\s*\{[^}]*\})?\s*$"
    )
    block_open_re = re.compile(
        r"^\s*(?:(?:@\S+\s+)*)(?:function|for|if|while|let|begin|try|struct|macro)\b"
    )
    found_fns: list[tuple[str, list[JuliaParam], list[str], bool]] = []

    i = 0
    while i < len(lines):
        if re.match(r"^\s*function\s+[A-Za-z_]\w*!?\s*\(", lines[i]):
            header_buf = lines[i].strip()
            while ")" not in header_buf and i + 1 < len(lines):
                i += 1
                header_buf += " " + lines[i].strip()
            m = fn_header_re.match(header_buf)
        else:
            m = None
        if m:
            raw_name = m.group(1)
            raw_params = m.group(2).strip()
            params = (
                [_parse_julia_param(p) for p in _split_top_level(raw_params)]
                if raw_params
                else []
            )
            depth = 1
            body: list[str] = []
            i += 1
            while i < len(lines) and depth > 0:
                st = lines[i].strip()
                if st == "end" or re.match(r"^end\b", st):
                    depth -= 1
                    if depth == 0:
                        break
                    body.append(lines[i])
                else:
                    if block_open_re.match(lines[i]):
                        depth += 1
                    body.append(lines[i])
                i += 1
            found_fns.append((raw_name, params, body, False))
        i += 1

    # Also check one-liner definitions: `foo(x, y) = expr`
    if not found_fns:
        oneliner_re = re.compile(r"^\s*([A-Za-z_]\w*!?)\s*\(([^)]*)\)\s*=\s*(.+)$")
        for line in lines:
            om = oneliner_re.match(line)
            if om:
                raw_name = om.group(1)
                raw_params = om.group(2).strip()
                params = (
                    [_parse_julia_param(p) for p in _split_top_level(raw_params)]
                    if raw_params
                    else []
                )
                rhs = om.group(3).strip()
                if rhs.startswith("(") and rhs.endswith(")"):
                    rhs = rhs[1:-1].strip()
                found_fns.append((raw_name, params, [rhs], True))

    if not found_fns:
        raise ValueError("No Julia function definition found in source")

    if kernel_name is not None:
        for fn in found_fns:
            if fn[0] == kernel_name or _safe_ident(fn[0]) == _safe_ident(kernel_name):
                return fn
        avail = ", ".join(fn[0] for fn in found_fns)
        raise ValueError(
            f"Julia function {kernel_name!r} not found (available: {avail})"
        )

    if len(found_fns) > 1:
        warnings.append(
            f"Multiple Julia functions found ({', '.join(f[0] for f in found_fns)}); "
            f"lifted first function {found_fns[0][0]!r}."
        )
    return found_fns[0]


# }}}


# {{{ Julia expression & statement translator


def _translate_julia_expr(
    expr: str,
    *,
    math_imports: set[str],
    warnings: list[str],
    is_broadcast: bool = False,
    index_map: Mapping[str, str] | None = None,
) -> str:
    """Translate a Julia arithmetic/indexing/broadcast expression into Python."""
    s = expr.strip()
    if not s:
        return s

    # Strip Julia Float32 literals: `0.0f0` -> `0.0`, `1.5f-2` -> `1.5e-2`
    s = re.sub(
        r"\b(\d+(?:\.\d*)?)f([+-]?\d+)\b",
        lambda m: (
            f"{m.group(1)}" if m.group(2) == "0" else f"{m.group(1)}e{m.group(2)}"
        ),
        s,
    )

    # `zero(eltype(x))` / `zero(Float64)` -> `0.0` (supports nested parens)
    s = re.sub(r"\bzero\s*\((?:[^()]|\([^()]*\))*\)", "0.0", s)
    s = re.sub(r"\bone\s*\((?:[^()]|\([^()]*\))*\)", "1.0", s)

    # Strip `@inbounds`, `@views`, `@view`, `@fastmath` inline prefixes
    s = re.sub(r"@(?:inbounds|views|view|fastmath|simd)\s+", "", s)

    # Dotted broadcast operators & function calls
    s = (
        s.replace(".+=", "+=")
        .replace(".-=", "-=")
        .replace(".*=", "*=")
        .replace("./=", "/=")
        .replace(".+", "+")
        .replace(".-", "-")
        .replace(".*", "*")
        .replace("./", "/")
        .replace(".^", "**")
        .replace("^", "**")
    )
    # `sin.(x)` -> `sin(x)`
    s = re.sub(r"\b([A-Za-z_]\w*)\.\s*\(", r"\1(", s)

    # Logical operators
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", "not ", s)

    # Map Julia math calls
    def _rewrite_calls(txt: str) -> str:
        out: list[str] = []
        i = 0
        n = len(txt)
        while i < n:
            m = re.match(r"([A-Za-z_]\w*)\s*\(", txt[i:])
            if m:
                fname = m.group(1)
                pstart = i + m.end() - 1
                depth = 0
                j = pstart
                while j < n:
                    if txt[j] == "(":
                        depth += 1
                    elif txt[j] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                inner = txt[pstart + 1 : j]
                args = [_rewrite_calls(a) for a in _split_top_level(inner)]
                if fname in _JULIA_MATH_FUNCS:
                    mapped = _JULIA_MATH_FUNCS[fname]
                    if mapped != "abs":
                        math_imports.add(mapped)
                    out.append(f"{mapped}({', '.join(args)})")
                else:
                    out.append(f"{fname}({', '.join(args)})")
                i = j + 1
                continue
            out.append(txt[i])
            i += 1
        return "".join(out)

    s = _rewrite_calls(s)

    if is_broadcast and index_map:
        for var, indexed in index_map.items():
            s = re.sub(rf"\b{re.escape(var)}\b", indexed, s)

    return re.sub(r"\s+", " ", s).strip()


@dataclass
class _JuliaFor:
    var: str
    bound_expr: str  # upper bound token (e.g. `n`, `size(A, 1)`, `axes(A, 1)`)
    is_simd: bool
    is_threads: bool
    body: list[Any]


@dataclass
class _JuliaIf:
    cond: str
    body: list[Any]
    else_body: list[Any]


def _parse_julia_block(
    lines: list[str],
    warnings: list[str],
) -> tuple[list[Any], set[str]]:
    """Parse Julia body lines into structured loop/if/statement nodes + seen macros."""
    seen_macros: set[str] = set()

    def _parse_range(start: int) -> tuple[list[Any], int]:
        nodes: list[Any] = []
        i = start
        while i < len(lines):
            raw = lines[i].strip()
            if not raw:
                i += 1
                continue
            if (
                raw == "end"
                or raw.startswith("end ")
                or raw in ("else", "elseif")
                or raw.startswith("elseif ")
            ):
                return nodes, i

            # Extract leading macros (`@inbounds`, `@simd`, `Threads.@threads`, etc.)
            is_simd = False
            is_threads = False
            rest = raw
            while True:
                mm = re.match(r"^(?:Threads\.)?@([A-Za-z_]\w*)\s+(.+)$", rest)
                if not mm:
                    break
                mname = mm.group(1)
                seen_macros.add(mname)
                if mname in ("simd", "turbo", "avx"):
                    is_simd = True
                if mname == "threads":
                    is_threads = True
                if mname == "fastmath":
                    warnings.append(
                        "Julia @fastmath stripped; Loopty preserves exact/IEEE "
                        "semantics by default."
                    )
                rest = mm.group(2).strip()

            # Check `for ...` (including multi-clause `for j in 1:n, i in 1:m`)
            fm = re.match(r"^for\s+(.+)$", rest)
            if fm:
                clauses = _split_top_level(fm.group(1), ",")
                inner_nodes, end_idx = _parse_range(i + 1)
                # Build nested `_JuliaFor` from innermost to outermost
                cur_body = inner_nodes
                for cl in reversed(clauses):
                    cm = re.match(r"^([A-Za-z_]\w*)\s*(?:in|=)\s*(.+)$", cl.strip())
                    if cm:
                        vname, rng = cm.group(1), cm.group(2).strip()
                        cur_body = [
                            _JuliaFor(
                                var=vname,
                                bound_expr=rng,
                                is_simd=is_simd,
                                is_threads=is_threads,
                                body=cur_body,
                            )
                        ]
                nodes.extend(cur_body)
                i = end_idx + 1
                continue

            # Check `if ...`
            im = re.match(r"^if\s+(.+)$", rest)
            if im:
                cond = im.group(1).strip()
                then_nodes, next_idx = _parse_range(i + 1)
                else_nodes: list[Any] = []
                if next_idx < len(lines) and lines[next_idx].strip() == "else":
                    else_nodes, next_idx = _parse_range(next_idx + 1)
                nodes.append(_JuliaIf(cond=cond, body=then_nodes, else_body=else_nodes))
                i = next_idx + 1
                continue

            # Standalone `@inbounds begin` -> just parse inner block
            if rest == "begin":
                inner_nodes, end_idx = _parse_range(i + 1)
                nodes.extend(inner_nodes)
                i = end_idx + 1
                continue

            nodes.append(rest)
            i += 1
        return nodes, i

    parsed, _ = _parse_range(0)
    return parsed, seen_macros


def _parse_julia_range_bound(rng: str) -> str:
    """Extract bound token from Julia ranges ``1:n``, ``1:size(A, 1)``, ``axes``."""
    s = rng.strip()
    # `axes(A, 1)` -> `A_d0`
    am = re.match(r"^axes\s*\(\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)$", s)
    if am:
        return f"{am.group(1)}_d{int(am.group(2)) - 1}"
    # `eachindex(x)` -> `x_d0`
    em = re.match(r"^eachindex\s*\(\s*([A-Za-z_]\w*)\s*\)$", s)
    if em:
        return f"{em.group(1)}_d0"
    # `1:expr`
    rm = re.match(r"^1\s*:\s*(.+)$", s)
    if rm:
        hi = rm.group(1).strip()
        sm = re.match(r"^size\s*\(\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)$", hi)
        if sm:
            return f"{sm.group(1)}_d{int(sm.group(2)) - 1}"
        lm = re.match(r"^length\s*\(\s*([A-Za-z_]\w*)\s*\)$", hi)
        if lm:
            return f"{lm.group(1)}_d0"
        return hi
    return s


# }}}


# {{{ Main Julia Lifter (`from_julia`)


def from_julia(
    source: str,
    *,
    kernel_name: str | None = None,
) -> MigrationDraft:
    """Deterministically lift a Julia (``.jl``) kernel into a ``MigrationDraft``."""
    warnings: list[str] = []
    raw_name, params, body_lines_raw, is_oneliner = _extract_julia_function(
        source, kernel_name, warnings
    )
    kname = _safe_ident(kernel_name or raw_name)
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    param_names = [p.name for p in params]
    param_set = set(param_names)

    nodes, _macros = _parse_julia_block(body_lines_raw, warnings)

    # 1. Extract CUDA.jl grid vars, size aliases, and top-level bounds guards
    size_aliases: dict[str, tuple[str, int]] = {}
    grid_vars: list[tuple[str, int]] = []  # (name, axis)
    grid_bounds: dict[str, str] = {}
    cleaned_nodes: list[Any] = []

    def _consume(items: list[Any]) -> None:
        gnames = {g for g, _ in grid_vars}
        for item in items:
            if isinstance(item, str):
                # `return nothing` / `return out`
                if item == "return" or item == "return nothing":
                    continue
                # `m, n = size(A)` or `(m, n) = size(A)`
                ms = re.match(
                    r"^\(?([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)+)\)?\s*=\s*size\s*\(\s*([A-Za-z_]\w*)\s*\)$",
                    item,
                )
                if ms:
                    arr_n = ms.group(2)
                    for ax_i, v in enumerate(p.strip() for p in ms.group(1).split(",")):
                        size_aliases[v] = (arr_n, ax_i)
                    continue
                # `n = length(x)` or `m = size(A, 1)`
                ms1 = re.match(
                    r"^([A-Za-z_]\w*)\s*=\s*length\s*\(\s*([A-Za-z_]\w*)\s*\)$",
                    item,
                )
                if ms1:
                    size_aliases[ms1.group(1)] = (ms1.group(2), 0)
                    continue
                ms2 = re.match(
                    r"^([A-Za-z_]\w*)\s*=\s*size\s*\(\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)$",
                    item,
                )
                if ms2:
                    size_aliases[ms2.group(1)] = (ms2.group(2), int(ms2.group(3)) - 1)
                    continue
                # CUDA.jl thread index: (blockIdx().x - 1) * blockDim().x + threadIdx()
                cm = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", item)
                if cm and "blockIdx()" in cm.group(2) and "threadIdx()" in cm.group(2):
                    rhs_c = cm.group(2)
                    for ax_i, ch in enumerate(("x", "y", "z")):
                        if f".{ch}" in rhs_c:
                            grid_vars.append((cm.group(1), ax_i))
                            gnames.add(cm.group(1))
                            break
                    continue
            elif isinstance(item, _JuliaIf) and not item.else_body and gnames:
                # 1-based Julia GPU guard: `if i <= n` or `if i <= m && j <= n`
                clauses = [p.strip() for p in item.cond.split("&&")]
                fb: dict[str, str] = {}
                ok = True
                for cl in clauses:
                    bm = re.match(r"^([A-Za-z_]\w*)\s*<=\s*(.+)$", cl)
                    if bm and bm.group(1) in gnames:
                        b_tok = _parse_julia_range_bound(f"1:{bm.group(2).strip()}")
                        fb[bm.group(1)] = b_tok
                    else:
                        ok = False
                if ok and fb:
                    grid_bounds.update(fb)
                    _consume(item.body)
                    continue
            cleaned_nodes.append(item)

    _consume(nodes)

    # 2. Check for pure broadcast (`out .= alpha .* x .+ y` or one-liner)
    if len(cleaned_nodes) == 1 and isinstance(cleaned_nodes[0], str):
        stmt = cleaned_nodes[0].strip()
        bm = re.match(r"^([A-Za-z_]\w*)\s*\.=\s*(.+)$", stmt)
        is_dot_expr = bool(re.search(r"\.[+\-*/^]|\.\(", stmt))
        if bm or (is_oneliner and is_dot_expr):
            if bm:
                out_name = bm.group(1)
                rhs_raw = bm.group(2)
                added_out = False
            else:
                out_name = "out" if "out" not in param_set else "result"
                rhs_raw = (
                    stmt[len("return ") :].strip()
                    if stmt.startswith("return ")
                    else stmt
                )
                added_out = True

            # Determine rank (default 1D unless any param is typed 2D)
            rank = max((p.rank or 0 for p in params), default=1)
            rank = max(1, rank)
            dims = ("n",) if rank == 1 else tuple(["m", "n", "p"][:rank])
            idx_vars = ["i", "j", "k"][:rank]

            param_lines: list[str] = []
            extracted_args: list[str] = []
            index_map: dict[str, str] = {}

            for p in params:
                extracted_args.append(p.name)
                et = p.elem_type or "Float64"
                dt_s, need_np, lt_imp = _JULIA_SCALAR_MAP.get(
                    et, ("Real", False, "Real")
                )
                if need_np:
                    need_numpy.add(True)
                if lt_imp:
                    loopty_imports.add(lt_imp)
                is_scalar = p.rank == 0 or (
                    p.rank is None and p.name in _JULIA_SCALAR_HINT_NAMES
                )
                if is_scalar:
                    param_lines.append(f"    {p.name}: {dt_s},")
                else:
                    axes_s = ", ".join(f"Fin[{d}]" for d in dims)
                    param_lines.append(f"    {p.name}: Arr[{axes_s}, {dt_s}],")
                    index_map[p.name] = f"{p.name}[{', '.join(idx_vars)}]"

            if added_out:
                extracted_args.append(out_name)
                loopty_imports.add("Real")
                axes_s = ", ".join(f"Fin[{d}]" for d in dims)
                param_lines.append(f"    {out_name}: Arr[{axes_s}, Real],")

            if rank >= 2:
                warnings.append(
                    "Julia arrays are column-major while Loopty/NumPy default to "
                    "row-major; verify memory layout if interoperating with "
                    "column-major buffers."
                )

            rhs_py = _translate_julia_expr(
                rhs_raw,
                math_imports=math_imports,
                warnings=warnings,
                is_broadcast=True,
                index_map=index_map,
            )
            body_out: list[str] = []
            lvl = 1
            for ax_i, iv in enumerate(idx_vars):
                dom_s = (
                    f"{out_name}.dom"
                    if ax_i == 0
                    else f"{out_name}.dom[{', '.join(idx_vars[:ax_i])}]"
                )
                body_out.append(f"{'    ' * lvl}for {iv} in {dom_s}:")
                lvl += 1
            body_out.append(
                f"{'    ' * lvl}{out_name}[{', '.join(idx_vars)}] = {rhs_py}"
            )
            kernel_source = "\n".join(
                ["@kernel", f"def {kname}(", *param_lines, "):", *body_out]
            )
            schedule_source = "\n".join(
                [
                    "def schedule() -> Schedule:",
                    f"    sched = Schedule({kname}, target='c')",
                    "    return sched",
                ]
            )
            header = ["from __future__ import annotations", ""]
            if need_numpy:
                header.append("import numpy as np")
            header.append(f"from loopty import {', '.join(sorted(loopty_imports))}")
            if math_imports:
                header.append(
                    f"from loopty.math import {', '.join(sorted(math_imports))}"
                )
            full_source = (
                "\n".join(header)
                + "\n\n\n"
                + kernel_source
                + "\n\n\n"
                + schedule_source
                + "\n"
            )
            return MigrationDraft(
                kernel_name=kname,
                source_kind="julia",
                kernel_source=kernel_source,
                schedule_source=schedule_source,
                full_source=full_source,
                warnings=tuple(warnings),
                extracted_args=tuple(extracted_args),
                extracted_sizes=dims,
            )

    # 3. General loop / CUDA.jl Julia kernel lifting
    written_arrays: set[str] = set()
    array_ranks: dict[str, int] = {
        p.name: p.rank for p in params if p.rank is not None and p.rank > 0
    }
    array_axis_vars: dict[tuple[str, int], set[str]] = {}
    var_bounds: dict[str, str] = dict(grid_bounds)
    simd_loops: list[str] = []
    thread_loops: list[str] = []

    def _scan_nodes(items: list[Any]) -> None:
        for item in items:
            if isinstance(item, _JuliaFor):
                var_bounds[item.var] = _parse_julia_range_bound(item.bound_expr)
                if item.is_simd and item.var not in simd_loops:
                    simd_loops.append(item.var)
                if item.is_threads and item.var not in thread_loops:
                    thread_loops.append(item.var)
                _scan_nodes(item.body)
            elif isinstance(item, _JuliaIf):
                _scan_nodes(item.body)
                _scan_nodes(item.else_body)
            elif isinstance(item, str):
                # Detect written arrays `A[...] = ...`
                wm = re.match(r"^([A-Za-z_]\w*)\s*\[[^\]]+\]\s*[+\-*/]?=(?!=)", item)
                if wm and wm.group(1) in param_set:
                    written_arrays.add(wm.group(1))
                # Scan all subscripts `arr[i, j]`
                for sm in re.finditer(r"\b([A-Za-z_]\w*)\s*\[([^\]]+)\]", item):
                    aname = sm.group(1)
                    if aname not in param_set:
                        continue
                    idx_parts = [p.strip() for p in _split_top_level(sm.group(2))]
                    array_ranks[aname] = max(array_ranks.get(aname, 0), len(idx_parts))
                    for ax_i, ip in enumerate(idx_parts):
                        if ip.isidentifier():
                            array_axis_vars.setdefault((aname, ax_i), set()).add(ip)

    _scan_nodes(cleaned_nodes)

    # Unify dimension names across size aliases & array accesses
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        a_syn, b_syn = ("_d" in ra), ("_d" in rb)
        if a_syn and not b_syn:
            parent[ra] = rb
        elif b_syn and not a_syn:
            parent[rb] = ra
        elif len(ra) <= len(rb):
            parent[rb] = ra
        else:
            parent[ra] = rb

    for alias_v, (aname, ax_i) in size_aliases.items():
        _union(alias_v, f"{aname}_d{ax_i}")

    for (aname, ax_i), vset in array_axis_vars.items():
        ax_tok = f"{aname}_d{ax_i}"
        for v in vset:
            if v in var_bounds:
                _union(ax_tok, var_bounds[v])

    default_dims = ["n", "m", "k", "p", "q", "r"]
    dim_i = 0
    rep_to_clean: dict[str, str] = {}

    def _clean_dim(tok: str) -> str:
        nonlocal dim_i
        rep = _find(tok)
        if rep in rep_to_clean:
            return rep_to_clean[rep]
        if rep.isdigit():
            rep_to_clean[rep] = rep
            return rep
        if "_d" not in rep and rep.isidentifier() and rep not in array_ranks:
            rep_to_clean[rep] = rep
            return rep
        while True:
            cand = default_dims[dim_i] if dim_i < len(default_dims) else f"n{dim_i}"
            dim_i += 1
            if cand not in param_set and cand not in rep_to_clean.values():
                rep_to_clean[rep] = cand
                return cand

    array_shapes: dict[str, tuple[str, ...]] = {}
    shape_sizes: set[str] = set()
    for p in params:
        rank = array_ranks.get(p.name, 0)
        if rank > 0:
            sh = tuple(_clean_dim(f"{p.name}_d{ax}") for ax in range(rank))
            array_shapes[p.name] = sh
            for d in sh:
                if d.isidentifier():
                    shape_sizes.add(d)

    if any(len(sh) >= 2 for sh in array_shapes.values()):
        warnings.append(
            "Julia arrays are column-major while Loopty/NumPy default to "
            "row-major; verify memory layout if interoperating with "
            "column-major buffers."
        )

    resolved_bounds = {v: _clean_dim(b) for v, b in var_bounds.items()}

    # Build @kernel parameters
    param_lines = []
    extracted_args = []
    extracted_sizes: list[str] = []
    for p in params:
        et = p.elem_type or "Float64"
        dt_s, need_np, lt_imp = _JULIA_SCALAR_MAP.get(et, ("Real", False, "Real"))
        if p.name in array_shapes:
            if need_np:
                need_numpy.add(True)
            if lt_imp:
                loopty_imports.add(lt_imp)
            extracted_args.append(p.name)
            axes_s = ", ".join(f"Fin[{d}]" for d in array_shapes[p.name])
            param_lines.append(f"    {p.name}: Arr[{axes_s}, {dt_s}],")
        elif p.name in shape_sizes:
            extracted_sizes.append(p.name)
        else:
            if need_np:
                need_numpy.add(True)
            if lt_imp:
                loopty_imports.add(lt_imp)
            extracted_args.append(p.name)
            param_lines.append(f"    {p.name}: {dt_s},")

    for sname in sorted(shape_sizes):
        if sname not in extracted_sizes:
            extracted_sizes.append(sname)

    def _pick_dom(dim_name: str, in_scope: Mapping[str, str]) -> str:
        ordered_arrs = sorted(
            array_shapes.items(),
            key=lambda kv: (0 if kv[0] in written_arrays else 1, kv[0]),
        )
        for aname, sh in ordered_arrs:
            if len(sh) >= 1 and sh[0] == dim_name:
                return f"{aname}.dom"
        for aname, sh in ordered_arrs:
            if len(sh) >= 2 and sh[1] == dim_name:
                for vn, vb in in_scope.items():
                    if vb == sh[0]:
                        return f"{aname}.dom[{vn}]"
        if dim_name.isdigit():
            return f"Fin[{dim_name}]"
        for aname, sh in ordered_arrs:
            if len(sh) >= 2 and sh[1] == dim_name:
                return f"{aname}.dom[0]"
        return f"Fin[{dim_name}]"

    # Emit @kernel body
    body_out = []
    lvl = 1
    in_scope: dict[str, str] = {}
    for gname, _ax in grid_vars:
        dim_b = resolved_bounds.get(gname, "n")
        dom_s = _pick_dom(dim_b, in_scope)
        body_out.append(f"{'    ' * lvl}for {gname} in {dom_s}:")
        in_scope[gname] = dim_b
        lvl += 1

    def _emit_items(items: list[Any], level: int, scope: dict[str, str]) -> None:
        idx = 0
        while idx < len(items):
            item = items[idx]

            # Pattern A: `acc = 0.0`/`zero(...)` + `for k in 1:K ... acc += expr`
            if (
                isinstance(item, str)
                and idx + 1 < len(items)
                and isinstance(items[idx + 1], _JuliaFor)
            ):
                am = re.match(
                    r"^([A-Za-z_]\w*)\s*=\s*"
                    r"(?:0(?:\.0)?(?:f0)?|zero\s*\((?:[^()]|\([^()]*\))*\))$",
                    item.strip(),
                )
                if am:
                    acc_var = am.group(1)
                    jfor = items[idx + 1]
                    assert isinstance(jfor, _JuliaFor)
                    if len(jfor.body) == 1 and isinstance(jfor.body[0], str):
                        inner_st = jfor.body[0].strip()
                        pm = re.match(rf"^{re.escape(acc_var)}\s*\+=\s*(.+)$", inner_st)
                        pm2 = re.match(
                            rf"^{re.escape(acc_var)}\s*=\s*{re.escape(acc_var)}\s*\+\s*(.+)$",
                            inner_st,
                        )
                        red_raw = pm.group(1) if pm else (pm2.group(1) if pm2 else None)
                        if red_raw is not None:
                            loopty_imports.add("reduce_sum")
                            kdim = resolved_bounds.get(jfor.var, "n")
                            kdom = _pick_dom(kdim, scope)
                            expr_py = _translate_julia_expr(
                                red_raw, math_imports=math_imports, warnings=warnings
                            )
                            red_call = f"reduce_sum({expr_py} for {jfor.var} in {kdom})"
                            if idx + 2 < len(items) and isinstance(items[idx + 2], str):
                                sm = re.match(
                                    rf"^(.+?)\s*=\s*{re.escape(acc_var)}$",
                                    items[idx + 2].strip(),
                                )
                                if sm and not re.search(r"[=!<>+\-*/]$", sm.group(1)):
                                    lhs_py = _translate_julia_expr(
                                        sm.group(1),
                                        math_imports=math_imports,
                                        warnings=warnings,
                                    )
                                    body_out.append(
                                        f"{'    ' * level}{lhs_py} = {red_call}"
                                    )
                                    idx += 3
                                    continue
                            body_out.append(f"{'    ' * level}{acc_var} = {red_call}")
                            idx += 2
                            continue

            if isinstance(item, _JuliaFor):
                dim_b = resolved_bounds.get(item.var, "n")
                dom_s = _pick_dom(dim_b, scope)
                body_out.append(f"{'    ' * level}for {item.var} in {dom_s}:")
                _emit_items(item.body, level + 1, {**scope, item.var: dim_b})
                idx += 1
                continue

            if isinstance(item, _JuliaIf):
                cond_py = _translate_julia_expr(
                    item.cond, math_imports=math_imports, warnings=warnings
                )
                body_out.append(f"{'    ' * level}if {cond_py}:")
                _emit_items(item.body, level + 1, scope)
                if item.else_body:
                    body_out.append(f"{'    ' * level}else:")
                    _emit_items(item.else_body, level + 1, scope)
                idx += 1
                continue

            if isinstance(item, str):
                st = item.strip()
                if not st or st.startswith("return"):
                    idx += 1
                    continue
                asgn = re.match(r"^(.+?)\s*(\+=|-=|\*=|/=|=)\s*(.+)$", st)
                if asgn and not re.search(r"[=!<>]$", asgn.group(1).strip()):
                    lhs_py = _translate_julia_expr(
                        asgn.group(1), math_imports=math_imports, warnings=warnings
                    )
                    rhs_py = _translate_julia_expr(
                        asgn.group(3), math_imports=math_imports, warnings=warnings
                    )
                    body_out.append(
                        f"{'    ' * level}{lhs_py} {asgn.group(2)} {rhs_py}"
                    )
                    idx += 1
                    continue
                warnings.append(f"Unrecognized Julia statement preserved: {st!r}")
                body_out.append(f"{'    ' * level}# TODO: {st}")
            idx += 1

    _emit_items(cleaned_nodes, lvl, in_scope)
    if not body_out:
        body_out.append("    pass")

    kernel_source = "\n".join(
        ["@kernel", f"def {kname}(", *param_lines, "):", *body_out]
    )

    # Reconstruct Schedule from CUDA.jl or @threads / @simd
    if grid_vars:
        sched_lines = [
            "def schedule() -> Schedule:",
            f"    sched = Schedule({kname}, target='opencl')",
        ]
        if len(grid_vars) == 1:
            g0 = grid_vars[0][0]
            sched_lines.append(f"    sched = sched.split({kname}.{g0}, 64)")
            sched_lines.append(f"    sched = sched.on_groups({kname}.{g0}.outer)")
            sched_lines.append(f"    sched = sched.on_items({kname}.{g0}.inner)")
        else:
            g0, g1 = grid_vars[0][0], grid_vars[1][0]
            sched_lines.append(f"    sched = sched.split({kname}.{g0}, 16)")
            sched_lines.append(f"    sched = sched.split({kname}.{g1}, 16)")
            sched_lines.append(
                f"    sched = sched.on_groups({kname}.{g0}.outer, axis=1)"
            )
            sched_lines.append(
                f"    sched = sched.on_groups({kname}.{g1}.outer, axis=0)"
            )
            sched_lines.append(
                f"    sched = sched.on_items({kname}.{g0}.inner, axis=1)"
            )
            sched_lines.append(
                f"    sched = sched.on_items({kname}.{g1}.inner, axis=0)"
            )
        sched_lines.append("    return sched")
    else:
        sched_lines = [
            "def schedule() -> Schedule:",
            f"    sched = Schedule({kname}, target='c')",
        ]
        # Only tag loops that still exist in the emitted kernel (not reduced away!)
        emitted_loops = set(
            re.findall(r"^\s*for\s+([A-Za-z_]\w*)\s+in\s+", kernel_source, re.M)
        )
        for tl in thread_loops:
            if tl in emitted_loops:
                sched_lines.append(f"    sched = sched.parallel({kname}.{tl})")
                break
        for sl in simd_loops:
            if sl in emitted_loops and sl not in thread_loops:
                sched_lines.append(f"    sched = sched.simd({kname}.{sl})")
                break
        sched_lines.append("    return sched")

    schedule_source = "\n".join(sched_lines)
    header = ["from __future__ import annotations", ""]
    if need_numpy:
        header.append("import numpy as np")
    header.append(f"from loopty import {', '.join(sorted(loopty_imports))}")
    if math_imports:
        header.append(f"from loopty.math import {', '.join(sorted(math_imports))}")

    full_source = (
        "\n".join(header) + "\n\n\n" + kernel_source + "\n\n\n" + schedule_source + "\n"
    )
    return MigrationDraft(
        kernel_name=kname,
        source_kind="julia",
        kernel_source=kernel_source,
        schedule_source=schedule_source,
        full_source=full_source,
        warnings=tuple(warnings),
        extracted_args=tuple(extracted_args),
        extracted_sizes=tuple(extracted_sizes),
    )


# }}}
