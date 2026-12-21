"""Tier 2 deterministic lifter: OpenCL C (``.cl``) and CUDA C (``.cu``) -> Loopty.

Parses structured ``__kernel void`` (OpenCL) and ``__global__ void`` (CUDA)
kernels without external dependencies, lifting thread-grid idioms, bounds
guards, 2D row-major indexing, inner reductions, and C math expressions into a
Loopty ``@kernel`` and matching OpenCL GPU ``Schedule``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from loopty.migrate._common import (
    C_INT_TYPES,
    C_MATH_FUNCS,
    C_TYPE_TO_CANONICAL,
    assemble_draft,
    build_gpu_schedule,
    find_matching_delim,
    nonempty_guard_for_dom,
    pick_domain_expr,
    resolve_loopty_dtype,
    rewrite_func_calls,
    safe_ident,
    select_named_item,
    skip_quoted_literal,
)
from loopty.migrate.types import MigrationDraft, SourceKind

__all__ = ["CParam", "ParsedCKernel", "from_cuda", "from_opencl", "parse_c_kernel"]

_C_QUALIFIERS = frozenset(
    (
        "__global global __constant constant __local local __private private "
        "__restrict__ __restrict restrict volatile const"
    ).split()
)
_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL
)
_GPU_WARNING_RULES: tuple[tuple[str, str], ...] = (
    (
        r"\b(barrier|__syncthreads|__syncwarp)\s*\(",
        "Detected explicit barrier/__syncthreads(); Loopty automatically inserts "
        "required work-group barriers for local memory schedules.",
    ),
    (
        r"\b(__shfl_\w+|sub_group_\w+|__ballot_sync|__any_sync|__all_sync)\s*\(",
        "Detected warp/sub-group primitive; consider expressing the reduction "
        "declaratively with reduce_sum/reduce_max and Schedule.parallel_reduce(...).",
    ),
    (
        r"\b(atomicAdd|atomicSub|atomicMax|atomicMin|atomicOr|atomicCAS|"
        r"atomic_add|atomic_sub|atomic_max|atomic_min|atomic_or|atomic_cmpxchg)\s*\(",
        "Detected atomic operation; Loopty supports atomic_max/atomic_min/atomic_or "
        "and Schedule.atomic(...) for verified atomic updates.",
    ),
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
    axis: int
    bound: str | None = None


@dataclass(frozen=True)
class ParsedCKernel:
    """Structured representation of a parsed OpenCL or CUDA kernel."""

    name: str
    dialect: Literal["opencl", "cuda"]
    params: tuple[CParam, ...]
    body: str


@dataclass
class _ForLoop:
    var: str
    bound: str
    body_stmts: list[str]


# {{{ Preprocessing and kernel header/body extraction


def _strip_comments(source: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok[0] in ('"', "'"):
            return tok
        return "\n" * tok.count("\n") if tok.startswith("/*") else ""

    return _COMMENT_OR_STRING_RE.sub(_repl, source)


def _preprocess_defines(source: str, warnings: list[str]) -> str:
    defines: dict[str, str] = {}
    kept: list[str] = []
    for line in source.splitlines():
        s = line.strip()
        if s.startswith("#"):
            m = re.match(
                r"#\s*define\s+([A-Za-z_]\w*)\s+([0-9]+(?:\.[0-9]+)?[fFuUlL]*)\s*$",
                s,
            )
            if m:
                defines[m.group(1)] = m.group(2)
            elif s.startswith("#define"):
                warnings.append(
                    f"Preprocessor macro {s!r} was not expanded automatically."
                )
            continue
        kept.append(line)
    text = "\n".join(kept)
    for name, val in defines.items():
        text = re.sub(rf"\b{re.escape(name)}\b", val, text)
    return text


def _parse_c_param(raw: str) -> CParam:
    cleaned = raw.strip()
    is_pointer = "*" in cleaned
    tokens = [tok for tok in re.sub(r"\*", " * ", cleaned).split() if tok]
    if not tokens:
        raise ValueError(f"Empty C parameter declaration: {raw!r}")
    name = tokens[-1]
    if not name.isidentifier():
        raise ValueError(f"Could not parse parameter name from {raw!r}")
    type_tokens = [t for t in tokens[:-1] if t != "*" and t not in _C_QUALIFIERS]
    c_type = " ".join(type_tokens) if type_tokens else "double"
    return CParam(
        name=name,
        c_type=c_type,
        is_pointer=is_pointer,
        is_const="const" in tokens,
        is_local="__local" in tokens or "local" in tokens,
        is_integer=(not is_pointer) and (c_type in C_INT_TYPES),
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
    prefix = (
        r"\b(?:__kernel|kernel)\s+(?:__attribute__\s*\(\([^)]*\)\)\s*)?"
        if dialect == "opencl"
        else r"\b__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?"
    )
    matches = list(
        re.finditer(prefix + r"void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{", clean)
    )
    if not matches:
        expected = "__kernel void" if dialect == "opencl" else "__global__ void"
        raise ValueError(
            f"No {dialect.upper()} kernel definition found (expected {expected})"
        )
    chosen = select_named_item(
        matches,
        kernel_name,
        get_name=lambda m: m.group(1),
        kind_label="Kernel",
        warnings=warn_list,
    )
    raw_params = chosen.group(2).strip()
    params = (
        tuple(_parse_c_param(p) for p in raw_params.split(",") if p.strip())
        if raw_params and raw_params != "void"
        else ()
    )
    open_brace = chosen.end() - 1
    close_brace = find_matching_delim(clean, open_brace, "{", "}", skip_quotes=True)
    return ParsedCKernel(
        name=chosen.group(1),
        dialect=dialect,
        params=params,
        body=clean[open_brace + 1 : close_brace],
    )


# }}}


# {{{ Statement splitting and C expression translation


def _split_top_level_statements(block: str) -> list[str]:
    stmts: list[str] = []
    buf: list[str] = []
    bdepth = pdepth = 0
    i, n = 0, len(block)
    while i < n:
        ch = block[i]
        if ch in ('"', "'"):
            nxt = skip_quoted_literal(block, i)
            buf.append(block[i:nxt])
            i = nxt
            continue
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth = max(0, pdepth - 1)
        elif ch == "{":
            bdepth += 1
        elif ch == "}":
            bdepth = max(0, bdepth - 1)
            buf.append(ch)
            if bdepth == 0 and pdepth == 0:
                if not block[i + 1 :].lstrip().startswith("else"):
                    if stmt := "".join(buf).strip():
                        stmts.append(stmt)
                    buf = []
            i += 1
            continue
        elif ch == ";" and bdepth == 0 and pdepth == 0:
            if stmt := "".join(buf).strip():
                stmts.append(stmt)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if tail := "".join(buf).strip():
        stmts.append(tail)
    return stmts


def _find_top_level_ternary(expr: str) -> tuple[str, str, str] | None:
    depth = tdepth = 0
    q_idx = -1
    for i, ch in enumerate(expr):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == "?":
                if q_idx == -1:
                    q_idx = i
                tdepth += 1
            elif ch == ":" and q_idx != -1:
                tdepth -= 1
                if tdepth == 0:
                    return (
                        expr[:q_idx].strip(),
                        expr[q_idx + 1 : i].strip(),
                        expr[i + 1 :].strip(),
                    )
    return None


def _match_2d_linear_index(idx_expr: str) -> tuple[str, str, str] | None:
    s = idx_expr.strip()
    m = re.match(
        r"^\(?([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*|\d+)\)?\s*\+\s*([A-Za-z_]\w*)$", s
    )
    if m:
        return (m.group(1), m.group(2), m.group(3))
    m = re.match(
        r"^([A-Za-z_]\w*)\s*\+\s*\(?([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*|\d+)\)?$", s
    )
    return (m.group(2), m.group(3), m.group(1)) if m else None


def _iter_array_subscripts(
    text: str, names: set[str]
) -> list[tuple[int, int, str, str]]:
    found: list[tuple[int, int, str, str]] = []
    i, n = 0, len(text)
    while i < n:
        m = re.match(r"([A-Za-z_]\w*)\s*\[", text[i:])
        if m and m.group(1) in names:
            bstart = i + m.end() - 1
            try:
                j = find_matching_delim(text, bstart, "[", "]")
            except ValueError:
                j = n
            found.append((i, j + 1, m.group(1), text[bstart + 1 : j].strip()))
            i = j + 1
            continue
        i += 1
    return found


def _rewrite_2d_subscripts(expr: str, array_2d_strides: Mapping[str, str]) -> str:
    hits = _iter_array_subscripts(expr, set(array_2d_strides))
    if not hits:
        return expr
    out: list[str] = []
    pos = 0
    for start, end, aname, inner in hits:
        out.append(expr[pos:start])
        matched = _match_2d_linear_index(inner)
        stride = array_2d_strides[aname]
        if matched is not None and stride in (matched[0], matched[1]):
            a, b, col = matched
            out.append(f"{aname}[{a if b == stride else b}, {col}]")
        else:
            out.append(expr[start:end])
        pos = end
    out.append(expr[pos:])
    return "".join(out)


def _translate_c_expr(
    expr: str,
    *,
    array_2d_strides: Mapping[str, str],
    math_imports: set[str],
) -> str:
    s = expr.strip()
    if not s:
        return s
    while s.startswith("(") and s.endswith(")"):
        try:
            if find_matching_delim(s, 0, "(", ")") == len(s) - 1:
                s = s[1:-1].strip()
                continue
        except ValueError:
            pass
        break

    if (ternary := _find_top_level_ternary(s)) is not None:
        math_imports.add("where")
        parts = [
            _translate_c_expr(
                part, array_2d_strides=array_2d_strides, math_imports=math_imports
            )
            for part in ternary
        ]
        return f"where({parts[0]}, {parts[1]}, {parts[2]})"

    s = re.sub(
        r"\(\s*(?:const\s+)?(?:unsigned\s+)?"
        r"(?:double|float|int|long|short|size_t)\s*\)\s*",
        "",
        s,
    )
    s = re.sub(
        r"\b(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|"
        r"\d+[eE][+-]?\d+)[fFlL]\b",
        r"\1",
        s,
    )
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    if array_2d_strides:
        s = _rewrite_2d_subscripts(s, array_2d_strides)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", "not ", s)

    def _fma(fname: str, args: list[str]) -> str | None:
        if fname in ("fma", "fmaf") and len(args) == 3:
            return f"({args[0]} * {args[1]} + {args[2]})"
        return None

    return re.sub(
        r"\s+", " ", rewrite_func_calls(s, C_MATH_FUNCS, math_imports, special=_fma)
    ).strip()


# }}}


# {{{ Grid idiom, guard, and loop extraction


def _detect_gpu_warnings(
    body: str, params: Sequence[CParam], warnings: list[str]
) -> None:
    if re.search(r"\b(__local|__shared__)\b", body) or any(p.is_local for p in params):
        warnings.append(
            "Detected __local/__shared__ memory buffer; in Loopty use "
            "scratch(..., memory='local') or Schedule.cache_local(...) / "
            "Schedule.set_memory(..., 'local')."
        )
    for pattern, msg in _GPU_WARNING_RULES:
        if re.search(pattern, body):
            warnings.append(msg)


def _extract_grid_var(stmt: str, dialect: Literal["opencl", "cuda"]) -> _GridVar | None:
    m = re.match(
        r"^(?:const\s+)?(?:unsigned\s+)?(?:int|long(?:\s+long)?|size_t|ssize_t|"
        r"uint|int32_t|int64_t)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
        stmt.strip(),
    )
    if not m:
        return None
    vname, rhs = m.group(1), m.group(2).strip()
    if dialect == "opencl":
        if gm := re.match(r"^get_global_id\s*\(\s*([012])\s*\)$", rhs):
            return _GridVar(name=vname, axis=int(gm.group(1)))
        gm2 = re.match(
            r"^(?:get_group_id\s*\(\s*([012])\s*\)\s*\*\s*get_local_size\s*\(\s*\1\s*\)"
            r"\s*\+\s*get_local_id\s*\(\s*\1\s*\)|get_local_id\s*\(\s*([012])\s*\)"
            r"\s*\+\s*get_group_id\s*\(\s*\2\s*\)\s*\*\s*"
            r"get_local_size\s*\(\s*\2\s*\))$",
            rhs,
        )
        if gm2:
            return _GridVar(name=vname, axis=int(gm2.group(1) or gm2.group(2)))
        return None

    cm = re.match(
        r"^(?:blockIdx\.([xyz])\s*\*\s*blockDim\.\1\s*\+\s*threadIdx\.\1|"
        r"blockDim\.([xyz])\s*\*\s*blockIdx\.\2\s*\+\s*threadIdx\.\2|"
        r"threadIdx\.([xyz])\s*\+\s*blockIdx\.\3\s*\*\s*blockDim\.\3|"
        r"threadIdx\.([xyz])\s*\+\s*blockDim\.\4\s*\*\s*blockIdx\.\4)$",
        rhs,
    )
    if cm:
        return _GridVar(name=vname, axis="xyz".index(next(g for g in cm.groups() if g)))
    return None


def _extract_bounds_from_cond(
    cond: str, grid_names: set[str], *, negated: bool
) -> tuple[dict[str, str], list[str]]:
    sep, op = ("||", ">=") if negated else ("&&", "<")
    pat = re.compile(rf"^([A-Za-z_]\w*)\s*{op}\s*([A-Za-z_]\w*|\d+)$")
    bounds: dict[str, str] = {}
    leftover: list[str] = []
    for part in (p.strip() for p in cond.split(sep)):
        m = pat.match(part.strip("() "))
        if m and m.group(1) in grid_names:
            bounds[m.group(1)] = m.group(2)
        else:
            leftover.append(part)
    return bounds, leftover


def _parse_for_loop(stmt: str) -> _ForLoop | None:
    m = re.match(r"^for\s*\(([^;]*);([^;]*);([^)]*)\)\s*(.*)$", stmt.strip(), re.DOTALL)
    if not m:
        return None
    init, cond, step, rest = (g.strip() for g in m.groups())
    im = re.match(
        r"^(?:(?:unsigned\s+)?(?:int|long(?:\s+long)?|size_t|int32_t|int64_t)\s+)?"
        r"([A-Za-z_]\w*)\s*=\s*0$",
        init,
    )
    if not im:
        return None
    var = im.group(1)
    esc = re.escape(var)
    cm = re.match(rf"^{esc}\s*<\s*([A-Za-z_]\w*|\d+)$", cond)
    if not cm or not re.match(
        rf"^(?:\+\+{esc}|{esc}\+\+|{esc}\s*\+=\s*1|{esc}\s*=\s*{esc}\s*\+\s*1)$",
        step,
    ):
        return None
    body_stmts = (
        _split_top_level_statements(rest[1:-1])
        if rest.startswith("{") and rest.endswith("}")
        else ([rest.rstrip(";").strip()] if rest else [])
    )
    return _ForLoop(var=var, bound=cm.group(1), body_stmts=body_stmts)


def _unwrap_if_guard(stmt: str) -> tuple[str, list[str], list[str] | None] | None:
    s = stmt.strip()
    m = re.match(r"^if\s*\(", s)
    if not m:
        return None
    try:
        close_p = find_matching_delim(s, m.end() - 1, "(", ")")
    except ValueError:
        return None
    cond, rest = s[m.end() : close_p].strip(), s[close_p + 1 :].strip()
    if not rest.startswith("{"):
        return cond, [rest.rstrip(";").strip()], None
    close_b = find_matching_delim(rest, 0, "{", "}", skip_quotes=True)
    then_stmts = _split_top_level_statements(rest[1:close_b])
    after = rest[close_b + 1 :].strip()
    else_stmts: list[str] | None = None
    if after.startswith("else"):
        ae = after[4:].strip()
        if ae.startswith("{"):
            ec = find_matching_delim(ae, 0, "{", "}", skip_quotes=True)
            else_stmts = _split_top_level_statements(ae[1:ec])
        else:
            else_stmts = [ae.rstrip(";").strip()]
    return cond, then_stmts, else_stmts


def extract_grid_and_bounds(
    body: str, dialect: Literal["opencl", "cuda"]
) -> tuple[list[_GridVar], dict[str, str], list[str], list[str]]:
    """Extract ``(grid_vars, grid_bounds, body_stmts, extra_guards)`` from a C body."""
    grid_vars: list[_GridVar] = []
    grid_bounds: dict[str, str] = {}
    body_stmts: list[str] = []
    extra_guards: list[str] = []

    def _consume(stmts: list[str]) -> None:
        gnames = {gv.name for gv in grid_vars}
        for st in stmts:
            if (gv := _extract_grid_var(st, dialect)) is not None:
                grid_vars.append(gv)
                gnames.add(gv.name)
                continue
            if (unwrapped := _unwrap_if_guard(st)) is not None:
                cond, then_s, else_s = unwrapped
                if else_s is None and then_s == ["return"]:
                    fb, leftover = _extract_bounds_from_cond(cond, gnames, negated=True)
                    if fb and not leftover:
                        grid_bounds.update(fb)
                        continue
                if else_s is None:
                    fb, leftover = _extract_bounds_from_cond(
                        cond, gnames, negated=False
                    )
                    if fb:
                        grid_bounds.update(fb)
                        extra_guards.extend(leftover)
                        _consume(then_s)
                        continue
            body_stmts.append(st)

    _consume(_split_top_level_statements(body))
    return grid_vars, grid_bounds, body_stmts, extra_guards


# }}}


# {{{ Main C lifter (`from_opencl`, `from_cuda`)


def _infer_c_array_shapes(
    pointer_params: Sequence[CParam],
    int_param_names: set[str],
    all_var_bounds: Mapping[str, str],
    grid_vars: Sequence[_GridVar],
    grid_bounds: Mapping[str, str],
    arr_subscripts: Mapping[str, list[str]],
    warnings: list[str],
) -> tuple[dict[str, tuple[str, ...]], dict[str, str], set[str]]:
    array_shapes: dict[str, tuple[str, ...]] = {}
    array_2d_strides: dict[str, str] = {}
    shape_sizes: set[str] = set()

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
            col_b = all_var_bounds.get(col)
            if b == col_b or (b in int_param_names and a in all_var_bounds):
                row_var, str_sym = a, b
            elif a == col_b or (a in int_param_names and b in all_var_bounds):
                row_var, str_sym = b, a
            else:
                all_2d = False
                break
            if (row_b := all_var_bounds.get(row_var)) is None:
                all_2d = False
                break
            cand = (row_b, str_sym)
            if inferred_2d is None:
                inferred_2d, stride_name = cand, str_sym
            elif inferred_2d != cand:
                all_2d = False
                break

        if all_2d and inferred_2d is not None and stride_name is not None:
            array_shapes[p.name] = inferred_2d
            array_2d_strides[p.name] = stride_name
            shape_sizes.update(d for d in inferred_2d if d.isidentifier())
        else:
            dim_1d = next(
                (all_var_bounds[s] for s in subs if s in all_var_bounds), None
            )
            if dim_1d is None and grid_vars:
                dim_1d = grid_bounds.get(grid_vars[0].name)
            if dim_1d is None:
                dim_1d = next(iter(int_param_names), "n")
                warnings.append(
                    f"Could not infer exact length of array {p.name!r}; "
                    f"assumed Fin[{dim_1d}]."
                )
            array_shapes[p.name] = (dim_1d,)
            if dim_1d.isidentifier():
                shape_sizes.add(dim_1d)
    return array_shapes, array_2d_strides, shape_sizes


def _match_c_reduction(
    acc_var: str, init_val: str, acc_stmt: str
) -> tuple[str, str] | None:
    esc = re.escape(acc_var)
    if re.match(r"^(?:0|0\.0[fFlL]?|0\.0e[+-]?\d+[fFlL]?)$", init_val):
        m = re.match(rf"^{esc}\s*\+=\s*(.+)$", acc_stmt) or re.match(
            rf"^{esc}\s*=\s*{esc}\s*\+\s*(.+)$", acc_stmt
        )
        return ("reduce_sum", m.group(1)) if m else None
    if any(tok in init_val for tok in ("INFINITY", "FLT_MAX", "DBL_MAX")):
        for fn, rk in (("fmax", "reduce_max"), ("fmin", "reduce_min")):
            m = re.match(rf"^{esc}\s*=\s*{fn}f?\s*\(\s*{esc}\s*,\s*(.+)\)$", acc_stmt)
            if m:
                return rk, m.group(1)
    return None


def _lift_c_kernel(
    source: str,
    dialect: Literal["opencl", "cuda"],
    *,
    kernel_name: str | None = None,
    block_size: int | None = None,
) -> MigrationDraft:
    warnings: list[str] = []
    parsed = parse_c_kernel(source, dialect, kernel_name=kernel_name, warnings=warnings)
    kname = safe_ident(parsed.name)
    _detect_gpu_warnings(parsed.body, parsed.params, warnings)

    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    grid_vars, grid_bounds, body_stmts, extra_guards = extract_grid_and_bounds(
        parsed.body, dialect
    )
    all_var_bounds = dict(grid_bounds)
    for st in body_stmts:
        if (fl := _parse_for_loop(st)) is not None:
            all_var_bounds[fl.var] = fl.bound

    pointer_params = [p for p in parsed.params if p.is_pointer]
    pointer_names = {p.name for p in pointer_params}
    int_param_names = {p.name for p in parsed.params if p.is_integer}
    full_body = "\n".join(body_stmts)
    written_arrays = {
        pn
        for pn in pointer_names
        if re.search(rf"\b{re.escape(pn)}\s*\[[^\]]+\]\s*(?:[+\-*/]?=(?!=))", full_body)
    }

    arr_subscripts: dict[str, list[str]] = {p.name: [] for p in pointer_params}
    for _s, _e, aname, inner in _iter_array_subscripts(full_body, pointer_names):
        arr_subscripts[aname].append(inner)

    array_shapes, array_2d_strides, shape_sizes = _infer_c_array_shapes(
        pointer_params,
        int_param_names,
        all_var_bounds,
        grid_vars,
        grid_bounds,
        arr_subscripts,
        warnings,
    )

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

    param_lines: list[str] = []
    extracted_args: list[str] = []
    extracted_sizes: list[str] = []
    scalar_param_names: set[str] = set()
    for p in parsed.params:
        if p.is_integer and p.name in shape_sizes:
            extracted_sizes.append(p.name)
            continue
        extracted_args.append(p.name)
        dt_s = resolve_loopty_dtype(
            p.c_type,
            need_numpy=need_numpy,
            loopty_imports=loopty_imports,
            aliases=C_TYPE_TO_CANONICAL,
        )
        if p.is_pointer:
            axes_s = ", ".join(f"Fin[{d}]" for d in array_shapes[p.name])
            param_lines.append(f"    {p.name}: Arr[{axes_s}, {dt_s}],")
        else:
            scalar_param_names.add(p.name)
            param_lines.append(f"    {p.name}: {dt_s},")

    def tr(expr: str) -> str:
        return _translate_c_expr(
            expr, array_2d_strides=array_2d_strides, math_imports=math_imports
        )

    def dom(bound: str | None, scope: Mapping[str, str]) -> str:
        return pick_domain_expr(
            bound, array_shapes, written_arrays, scope, scalar_params=scalar_param_names
        )[0]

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
        if bound is None and pointer_params:
            bound = array_shapes[pointer_params[0].name][0]
            warnings.append(
                f"No explicit upper bound guard found for {gv.name!r}; "
                f"inferred bound {bound!r} from array arguments."
            )
        pad = "    " * indent_level
        body_lines.append(f"{pad}for {gv.name} in {dom(bound, in_scope)}:")
        if bound is not None:
            in_scope[gv.name] = bound
        indent_level += 1

    if extra_guards:
        cond_s = " and ".join(tr(g) for g in extra_guards)
        body_lines.append(f"{'    ' * indent_level}if {cond_s}:")
        indent_level += 1

    decl_re = re.compile(
        r"^(?:const\s+)?(?:unsigned\s+)?(?:double|float|int|long(?:\s+long)?|half)\s+"
        r"([A-Za-z_]\w*)\s*=\s*(.+)$"
    )

    def _emit_stmt_list(stmts: list[str], level: int, scope: dict[str, str]) -> None:
        idx = 0
        while idx < len(stmts):
            st = stmts[idx].strip()
            if not st or st == "return":
                idx += 1
                continue
            pad = "    " * level
            decl_m = decl_re.match(st)
            if decl_m and idx + 1 < len(stmts):
                acc_var, init_val = decl_m.group(1), decl_m.group(2).strip()
                nxt_for = _parse_for_loop(stmts[idx + 1])
                if nxt_for is not None and len(nxt_for.body_stmts) == 1:
                    red = _match_c_reduction(
                        acc_var, init_val, nxt_for.body_stmts[0].strip()
                    )
                    if red is not None:
                        rk, rexpr = red
                        loopty_imports.add(rk)
                        dom_s = dom(nxt_for.bound, scope)
                        rcall = f"{rk}({tr(rexpr)} for {nxt_for.var} in {dom_s})"
                        elvl = level
                        if rk in ("reduce_max", "reduce_min"):
                            if guard := nonempty_guard_for_dom(dom_s):
                                body_lines.append(f"{'    ' * elvl}if {guard}:")
                                elvl += 1
                        epad = "    " * elvl
                        if idx + 2 < len(stmts):
                            sm = re.match(
                                rf"^(.+?)\s*=\s*{re.escape(acc_var)}$",
                                stmts[idx + 2].strip(),
                            )
                            if sm and not re.search(r"[=!<>+\-*/]$", sm.group(1)):
                                body_lines.append(f"{epad}{tr(sm.group(1))} = {rcall}")
                                idx += 3
                                continue
                        body_lines.append(f"{epad}{acc_var} = {rcall}")
                        idx += 2
                        continue

            if (fl := _parse_for_loop(st)) is not None:
                body_lines.append(f"{pad}for {fl.var} in {dom(fl.bound, scope)}:")
                _emit_stmt_list(fl.body_stmts, level + 1, {**scope, fl.var: fl.bound})
            elif (unwrapped := _unwrap_if_guard(st)) is not None:
                cond, then_s, else_s = unwrapped
                body_lines.append(f"{pad}if {tr(cond)}:")
                _emit_stmt_list(then_s, level + 1, scope)
                if else_s:
                    body_lines.append(f"{pad}else:")
                    _emit_stmt_list(else_s, level + 1, scope)
            elif decl_m:
                body_lines.append(f"{pad}{decl_m.group(1)} = {tr(decl_m.group(2))}")
            elif re.match(
                r"^(?:__local|__shared__|barrier|__syncthreads|__syncwarp)\b", st
            ):
                body_lines.append(f"{pad}# TODO (lifted warning): {st}")
            elif (
                am := re.match(r"^(.+?)\s*(\+=|-=|\*=|/=|=)\s*(.+)$", st)
            ) and not re.search(r"[=!<>]$", am.group(1).strip()):
                lhs_s, op_s, rhs_s = tr(am.group(1)), am.group(2), tr(am.group(3))
                body_lines.append(f"{pad}{lhs_s} {op_s} {rhs_s}")
            else:
                warnings.append(
                    f"Unrecognized C statement preserved as comment: {st!r}"
                )
                body_lines.append(f"{pad}# TODO: {st}")
            idx += 1

    _emit_stmt_list(body_stmts, indent_level, in_scope)
    if len(body_lines) == indent_level - 1 or not body_lines:
        body_lines.append(f"{'    ' * indent_level}pass")

    source_kind: SourceKind = dialect
    return assemble_draft(
        kname=kname,
        source_kind=source_kind,
        param_lines=param_lines,
        body_lines=body_lines,
        schedule_source=build_gpu_schedule(
            kname, [gv.name for gv in ordered_grid_vars], block_size=block_size
        ),
        loopty_imports=loopty_imports,
        math_imports=math_imports,
        need_numpy=need_numpy,
        warnings=warnings,
        extracted_args=extracted_args,
        extracted_sizes=extracted_sizes,
    )


def from_opencl(
    source: str,
    *,
    kernel_name: str | None = None,
    block_size: int | None = None,
) -> MigrationDraft:
    """Deterministically lift an OpenCL C (``.cl``) kernel into a ``MigrationDraft``."""
    return _lift_c_kernel(
        source, "opencl", kernel_name=kernel_name, block_size=block_size
    )


def from_cuda(
    source: str,
    *,
    kernel_name: str | None = None,
    block_size: int | None = None,
) -> MigrationDraft:
    """Deterministically lift a CUDA C (``.cu``) kernel into a ``MigrationDraft``."""
    return _lift_c_kernel(
        source, "cuda", kernel_name=kernel_name, block_size=block_size
    )


# }}}
