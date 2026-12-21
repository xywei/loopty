"""Zero-external-dependency deterministic lifter: Julia (``.jl``) -> Loopty."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loopty.migrate._common import (
    JULIA_MATH_FUNCS,
    JULIA_SCALAR_HINT_NAMES,
    JULIA_TYPE_TO_CANONICAL,
    assemble_draft,
    build_cpu_schedule,
    build_gpu_schedule,
    emit_dom_loops,
    pick_domain_expr,
    resolve_loopty_dtype,
    rewrite_func_calls,
    safe_ident,
    select_named_item,
    split_top_level,
    unify_array_shapes,
)
from loopty.migrate.types import MigrationDraft

__all__ = ["JuliaParam", "from_julia"]

_COL_MAJOR_WARNING = (
    "Julia arrays are column-major while Loopty/NumPy default to "
    "row-major; verify memory layout if interoperating with "
    "column-major buffers."
)
_DOT_OPS = (
    (".+=", "+="),
    (".-=", "-="),
    (".*=", "*="),
    ("./=", "/="),
    (".+", "+"),
    (".-", "-"),
    (".*", "*"),
    ("./", "/"),
    (".^", "**"),
    ("^", "**"),
)


@dataclass(frozen=True)
class JuliaParam:
    """A parsed Julia function parameter."""

    name: str
    elem_type: str | None
    rank: int | None


@dataclass
class _JuliaFor:
    var: str
    bound_expr: str
    is_simd: bool
    is_threads: bool
    body: list[Any]


@dataclass
class _JuliaIf:
    cond: str
    body: list[Any]
    else_body: list[Any]


# {{{ Julia source parsing helpers


def _strip_julia_comments(source: str) -> str:
    s = re.sub(r"#=.*?=#", "", source, flags=re.DOTALL)
    out: list[str] = []
    for line in s.splitlines():
        in_str, cut = False, len(line)
        for idx, ch in enumerate(line):
            if ch == '"' and (idx == 0 or line[idx - 1] != "\\"):
                in_str = not in_str
            elif ch == "#" and not in_str:
                cut = idx
                break
        out.append(line[:cut])
    return "\n".join(out)


def _parse_julia_param(raw: str) -> JuliaParam:
    s = raw.strip().split("=", 1)[0].strip()
    if "::" not in s:
        return JuliaParam(name=s, elem_type=None, rank=None)
    name, tspec = (p.strip() for p in s.split("::", 1))
    if m := re.match(
        r"^(?:Abstract|Dense|CuDevice|Cu)?(Vector|Matrix)\s*\{\s*([^,}]+)", tspec
    ):
        rk = 1 if m.group(1) == "Vector" else 2
        return JuliaParam(name=name, elem_type=m.group(2).strip(), rank=rk)
    if mn := re.match(
        r"^(?:Abstract|Dense|CuDevice|Cu)?Array\s*\{\s*([^,}]+)\s*,\s*(\d+)", tspec
    ):
        return JuliaParam(
            name=name, elem_type=mn.group(1).strip(), rank=int(mn.group(2))
        )
    if tspec in ("AbstractVector", "Vector", "CuDeviceVector"):
        return JuliaParam(name=name, elem_type="Float64", rank=1)
    if tspec in ("AbstractMatrix", "Matrix", "CuDeviceMatrix"):
        return JuliaParam(name=name, elem_type="Float64", rank=2)
    return JuliaParam(name=name, elem_type=tspec, rank=0)


def _parse_julia_params(raw_params: str) -> list[JuliaParam]:
    return (
        [_parse_julia_param(p) for p in split_top_level(raw_params)]
        if raw_params
        else []
    )


def _extract_julia_function(
    source: str,
    kernel_name: str | None,
    warnings: list[str],
) -> tuple[str, list[JuliaParam], list[str], bool]:
    """Extract ``(raw_name, params, body_lines, is_oneliner)`` from Julia source."""
    lines = textwrap.dedent(_strip_julia_comments(source)).splitlines()
    fn_header_re = re.compile(
        r"^\s*function\s+([A-Za-z_]\w*!?)\s*\(([^)]*)\)(?:\s*where\s*\{[^}]*\})?\s*$"
    )
    block_open_re = re.compile(
        r"^\s*(?:(?:@\S+\s+)*)(?:function|for|if|while|let|begin|try|struct|macro)\b"
    )
    found_fns: list[tuple[str, list[JuliaParam], list[str], bool]] = []

    i = 0
    while i < len(lines):
        m = None
        if re.match(r"^\s*function\s+[A-Za-z_]\w*!?\s*\(", lines[i]):
            header_buf = lines[i].strip()
            while ")" not in header_buf and i + 1 < len(lines):
                i += 1
                header_buf += " " + lines[i].strip()
            m = fn_header_re.match(header_buf)
        if m:
            depth, body = 1, []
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
            found_fns.append(
                (m.group(1), _parse_julia_params(m.group(2).strip()), body, False)
            )
        i += 1

    if not found_fns:
        oneliner_re = re.compile(r"^\s*([A-Za-z_]\w*!?)\s*\(([^)]*)\)\s*=\s*(.+)$")
        for line in lines:
            if om := oneliner_re.match(line):
                rhs = om.group(3).strip()
                if rhs.startswith("(") and rhs.endswith(")"):
                    rhs = rhs[1:-1].strip()
                found_fns.append(
                    (om.group(1), _parse_julia_params(om.group(2).strip()), [rhs], True)
                )

    if not found_fns:
        raise ValueError("No Julia function definition found in source")
    return select_named_item(
        found_fns,
        kernel_name,
        get_name=lambda fn: fn[0],
        kind_label="Julia function",
        warnings=warnings,
        match_safe=True,
    )


# }}}


# {{{ Julia expression and block translator


def _translate_julia_expr(
    expr: str,
    *,
    math_imports: set[str],
    is_broadcast: bool = False,
    index_map: Mapping[str, str] | None = None,
) -> str:
    s = expr.strip()
    if not s:
        return s
    s = re.sub(
        r"\b(\d+(?:\.\d*)?)f([+-]?\d+)\b",
        lambda m: m.group(1) if m.group(2) == "0" else f"{m.group(1)}e{m.group(2)}",
        s,
    )
    s = re.sub(r"\bzero\s*\((?:[^()]|\([^()]*\))*\)", "0.0", s)
    s = re.sub(r"\bone\s*\((?:[^()]|\([^()]*\))*\)", "1.0", s)
    s = re.sub(r"@(?:inbounds|views|view|fastmath|simd)\s+", "", s)
    for old, new in _DOT_OPS:
        s = s.replace(old, new)
    s = re.sub(r"\b([A-Za-z_]\w*)\.\s*\(", r"\1(", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", "not ", s)
    s = rewrite_func_calls(s, JULIA_MATH_FUNCS, math_imports)
    if is_broadcast and index_map:
        for var, indexed in index_map.items():
            s = re.sub(rf"\b{re.escape(var)}\b", indexed, s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_julia_block(
    lines: list[str], warnings: list[str]
) -> tuple[list[Any], set[str]]:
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

            is_simd = is_threads = False
            rest = raw
            while mm := re.match(r"^(?:Threads\.)?@([A-Za-z_]\w*)\s+(.+)$", rest):
                mname = mm.group(1)
                seen_macros.add(mname)
                is_simd |= mname in ("simd", "turbo", "avx")
                is_threads |= mname == "threads"
                if mname == "fastmath":
                    warnings.append(
                        "Julia @fastmath stripped; Loopty preserves exact/IEEE "
                        "semantics by default."
                    )
                rest = mm.group(2).strip()

            if fm := re.match(r"^for\s+(.+)$", rest):
                clauses = split_top_level(fm.group(1), ",")
                cur_body, end_idx = _parse_range(i + 1)
                for cl in reversed(clauses):
                    if cm := re.match(
                        r"^([A-Za-z_]\w*)\s*(?:in|=)\s*(.+)$", cl.strip()
                    ):
                        cur_body = [
                            _JuliaFor(
                                var=cm.group(1),
                                bound_expr=cm.group(2).strip(),
                                is_simd=is_simd,
                                is_threads=is_threads,
                                body=cur_body,
                            )
                        ]
                nodes.extend(cur_body)
                i = end_idx + 1
            elif im := re.match(r"^if\s+(.+)$", rest):
                then_nodes, next_idx = _parse_range(i + 1)
                else_nodes: list[Any] = []
                if next_idx < len(lines) and lines[next_idx].strip() == "else":
                    else_nodes, next_idx = _parse_range(next_idx + 1)
                cond_s = im.group(1).strip()
                nodes.append(
                    _JuliaIf(cond=cond_s, body=then_nodes, else_body=else_nodes)
                )
                i = next_idx + 1
            elif rest == "begin":
                inner_nodes, end_idx = _parse_range(i + 1)
                nodes.extend(inner_nodes)
                i = end_idx + 1
            else:
                nodes.append(rest)
                i += 1
        return nodes, i

    parsed, _ = _parse_range(0)
    return parsed, seen_macros


def _parse_julia_range_bound(rng: str) -> str:
    s = rng.strip()
    if am := re.match(r"^axes\s*\(\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)$", s):
        return f"{am.group(1)}_d{int(am.group(2)) - 1}"
    if em := re.match(r"^eachindex\s*\(\s*([A-Za-z_]\w*)\s*\)$", s):
        return f"{em.group(1)}_d0"
    if rm := re.match(r"^1\s*:\s*(.+)$", s):
        hi = rm.group(1).strip()
        if sm := re.match(r"^size\s*\(\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)$", hi):
            return f"{sm.group(1)}_d{int(sm.group(2)) - 1}"
        if lm := re.match(r"^length\s*\(\s*([A-Za-z_]\w*)\s*\)$", hi):
            return f"{lm.group(1)}_d0"
        return hi
    return s


# }}}


# {{{ Main Julia lifter (`from_julia`)


def _lift_julia_broadcast(
    stmt: str,
    *,
    kname: str,
    params: list[JuliaParam],
    param_set: set[str],
    is_oneliner: bool,
    warnings: list[str],
) -> MigrationDraft | None:
    bm = re.match(r"^([A-Za-z_]\w*)\s*\.=\s*(.+)$", stmt)
    if not (bm or (is_oneliner and re.search(r"\.[+\-*/^]|\.\(", stmt))):
        return None

    if bm:
        out_name, rhs_raw, added_out = bm.group(1), bm.group(2), False
    else:
        out_name = "out" if "out" not in param_set else "result"
        rhs_raw = stmt.removeprefix("return ").strip()
        added_out = True

    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    rank = max(1, max((p.rank or 0 for p in params), default=1))
    dims = ("n",) if rank == 1 else tuple(["m", "n", "p"][:rank])
    idx_vars = ["i", "j", "k"][:rank]
    axes_s = ", ".join(f"Fin[{d}]" for d in dims)

    param_lines: list[str] = []
    extracted_args: list[str] = []
    index_map: dict[str, str] = {}
    for p in params:
        extracted_args.append(p.name)
        dt_s = resolve_loopty_dtype(
            p.elem_type or "Float64",
            need_numpy=need_numpy,
            loopty_imports=loopty_imports,
            aliases=JULIA_TYPE_TO_CANONICAL,
        )
        is_scalar = p.rank == 0 or (
            p.rank is None and p.name in JULIA_SCALAR_HINT_NAMES
        )
        if is_scalar:
            param_lines.append(f"    {p.name}: {dt_s},")
        else:
            param_lines.append(f"    {p.name}: Arr[{axes_s}, {dt_s}],")
            index_map[p.name] = f"{p.name}[{', '.join(idx_vars)}]"

    if added_out:
        extracted_args.append(out_name)
        loopty_imports.add("Real")
        param_lines.append(f"    {out_name}: Arr[{axes_s}, Real],")
    if rank >= 2:
        warnings.append(_COL_MAJOR_WARNING)

    rhs_py = _translate_julia_expr(
        rhs_raw, math_imports=math_imports, is_broadcast=True, index_map=index_map
    )
    body_out = [
        *emit_dom_loops(out_name, idx_vars),
        f"{'    ' * (rank + 1)}{out_name}[{', '.join(idx_vars)}] = {rhs_py}",
    ]
    return assemble_draft(
        kname=kname,
        source_kind="julia",
        param_lines=param_lines,
        body_lines=body_out,
        schedule_source=build_cpu_schedule(kname),
        loopty_imports=loopty_imports,
        math_imports=math_imports,
        need_numpy=need_numpy,
        warnings=warnings,
        extracted_args=extracted_args,
        extracted_sizes=dims,
    )


def from_julia(source: str, *, kernel_name: str | None = None) -> MigrationDraft:
    """Deterministically lift a Julia (``.jl``) kernel into a ``MigrationDraft``."""
    warnings: list[str] = []
    raw_name, params, body_lines_raw, is_oneliner = _extract_julia_function(
        source, kernel_name, warnings
    )
    kname = safe_ident(kernel_name or raw_name, strip_bang=True)
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()
    param_set = {p.name for p in params}

    nodes, _macros = _parse_julia_block(body_lines_raw, warnings)
    size_aliases: dict[str, tuple[str, int]] = {}
    grid_vars: list[tuple[str, int]] = []
    grid_bounds: dict[str, str] = {}
    cleaned_nodes: list[Any] = []

    def _consume(items: list[Any]) -> None:
        gnames = {g for g, _ in grid_vars}
        for item in items:
            if isinstance(item, str):
                if item in ("return", "return nothing"):
                    continue
                if ms := re.match(
                    r"^\(?([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)+)\)?\s*=\s*"
                    r"size\s*\(\s*([A-Za-z_]\w*)\s*\)$",
                    item,
                ):
                    for ax_i, v in enumerate(p.strip() for p in ms.group(1).split(",")):
                        size_aliases[v] = (ms.group(2), ax_i)
                    continue
                if ms1 := re.match(
                    r"^([A-Za-z_]\w*)\s*=\s*length\s*\(\s*([A-Za-z_]\w*)\s*\)$", item
                ):
                    size_aliases[ms1.group(1)] = (ms1.group(2), 0)
                    continue
                if ms2 := re.match(
                    r"^([A-Za-z_]\w*)\s*=\s*size\s*\(\s*([A-Za-z_]\w*)\s*,\s*(\d+)\s*\)$",
                    item,
                ):
                    size_aliases[ms2.group(1)] = (ms2.group(2), int(ms2.group(3)) - 1)
                    continue
                cm = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", item)
                if cm and "blockIdx()" in cm.group(2) and "threadIdx()" in cm.group(2):
                    for ax_i, ch in enumerate(("x", "y", "z")):
                        if f".{ch}" in cm.group(2):
                            grid_vars.append((cm.group(1), ax_i))
                            gnames.add(cm.group(1))
                            break
                    continue
            elif isinstance(item, _JuliaIf) and not item.else_body and gnames:
                fb: dict[str, str] = {}
                ok = True
                for cl in (p.strip() for p in item.cond.split("&&")):
                    bm = re.match(r"^([A-Za-z_]\w*)\s*<=\s*(.+)$", cl)
                    if bm and bm.group(1) in gnames:
                        fb[bm.group(1)] = _parse_julia_range_bound(
                            f"1:{bm.group(2).strip()}"
                        )
                    else:
                        ok = False
                if ok and fb:
                    grid_bounds.update(fb)
                    _consume(item.body)
                    continue
            cleaned_nodes.append(item)

    _consume(nodes)

    if len(cleaned_nodes) == 1 and isinstance(cleaned_nodes[0], str):
        bcast = _lift_julia_broadcast(
            cleaned_nodes[0].strip(),
            kname=kname,
            params=params,
            param_set=param_set,
            is_oneliner=is_oneliner,
            warnings=warnings,
        )
        if bcast is not None:
            return bcast

    written_arrays: set[str] = set()
    array_ranks = {p.name: p.rank for p in params if p.rank and p.rank > 0}
    array_axis_vars: dict[tuple[str, int], set[str]] = {}
    var_bounds = dict(grid_bounds)
    simd_loops: list[str] = []
    thread_loops: list[str] = []

    def _scan(items: list[Any]) -> None:
        for item in items:
            if isinstance(item, _JuliaFor):
                var_bounds[item.var] = _parse_julia_range_bound(item.bound_expr)
                if item.is_simd and item.var not in simd_loops:
                    simd_loops.append(item.var)
                if item.is_threads and item.var not in thread_loops:
                    thread_loops.append(item.var)
                _scan(item.body)
            elif isinstance(item, _JuliaIf):
                _scan(item.body)
                _scan(item.else_body)
            elif isinstance(item, str):
                wm = re.match(r"^([A-Za-z_]\w*)\s*\[[^\]]+\]\s*[+\-*/]?=(?!=)", item)
                if wm and wm.group(1) in param_set:
                    written_arrays.add(wm.group(1))
                for sm in re.finditer(r"\b([A-Za-z_]\w*)\s*\[([^\]]+)\]", item):
                    aname = sm.group(1)
                    if aname not in param_set:
                        continue
                    idx_parts = [p.strip() for p in split_top_level(sm.group(2))]
                    array_ranks[aname] = max(array_ranks.get(aname, 0), len(idx_parts))
                    for ax_i, ip in enumerate(idx_parts):
                        if ip.isidentifier():
                            array_axis_vars.setdefault((aname, ax_i), set()).add(ip)

    _scan(cleaned_nodes)

    array_shapes, shape_sizes, resolved_bounds, _ = unify_array_shapes(
        [p.name for p in params],
        array_ranks,
        size_aliases,
        array_axis_vars,
        var_bounds,
    )
    if any(len(sh) >= 2 for sh in array_shapes.values()):
        warnings.append(_COL_MAJOR_WARNING)

    param_lines: list[str] = []
    extracted_args: list[str] = []
    extracted_sizes: list[str] = []
    for p in params:
        if p.name not in array_shapes and p.name in shape_sizes:
            extracted_sizes.append(p.name)
            continue
        dt_s = resolve_loopty_dtype(
            p.elem_type or "Float64",
            need_numpy=need_numpy,
            loopty_imports=loopty_imports,
            aliases=JULIA_TYPE_TO_CANONICAL,
        )
        extracted_args.append(p.name)
        if p.name in array_shapes:
            axes_s = ", ".join(f"Fin[{d}]" for d in array_shapes[p.name])
            param_lines.append(f"    {p.name}: Arr[{axes_s}, {dt_s}],")
        else:
            param_lines.append(f"    {p.name}: {dt_s},")
    extracted_sizes.extend(s for s in sorted(shape_sizes) if s not in extracted_sizes)

    def tr(expr: str) -> str:
        return _translate_julia_expr(expr, math_imports=math_imports)

    def dom(dim_name: str, scope: Mapping[str, str]) -> str:
        return pick_domain_expr(dim_name, array_shapes, written_arrays, scope)[0]

    body_out: list[str] = []
    lvl = 1
    in_scope: dict[str, str] = {}
    for gname, _ax in grid_vars:
        dim_b = resolved_bounds.get(gname, "n")
        body_out.append(f"{'    ' * lvl}for {gname} in {dom(dim_b, in_scope)}:")
        in_scope[gname] = dim_b
        lvl += 1

    zero_re = re.compile(
        r"^([A-Za-z_]\w*)\s*=\s*(?:0(?:\.0)?(?:f0)?|zero\s*\((?:[^()]|\([^()]*\))*\))$"
    )

    def _emit_items(items: list[Any], level: int, scope: dict[str, str]) -> None:
        idx = 0
        while idx < len(items):
            item, pad = items[idx], "    " * level
            if (
                isinstance(item, str)
                and idx + 1 < len(items)
                and isinstance(items[idx + 1], _JuliaFor)
                and (am := zero_re.match(item.strip()))
            ):
                acc_var, jfor = am.group(1), items[idx + 1]
                esc = re.escape(acc_var)
                if len(jfor.body) == 1 and isinstance(jfor.body[0], str):
                    inner_st = jfor.body[0].strip()
                    pm = re.match(rf"^{esc}\s*\+=\s*(.+)$", inner_st) or re.match(
                        rf"^{esc}\s*=\s*{esc}\s*\+\s*(.+)$", inner_st
                    )
                    if pm:
                        loopty_imports.add("reduce_sum")
                        kdom = dom(resolved_bounds.get(jfor.var, "n"), scope)
                        rexpr = tr(pm.group(1))
                        rcall = f"reduce_sum({rexpr} for {jfor.var} in {kdom})"
                        if idx + 2 < len(items) and isinstance(items[idx + 2], str):
                            nxt_s = items[idx + 2].strip()
                            sm = re.match(rf"^(.+?)\s*=\s*{esc}$", nxt_s)
                            if sm and not re.search(r"[=!<>+\-*/]$", sm.group(1)):
                                body_out.append(f"{pad}{tr(sm.group(1))} = {rcall}")
                                idx += 3
                                continue
                        body_out.append(f"{pad}{acc_var} = {rcall}")
                        idx += 2
                        continue

            if isinstance(item, _JuliaFor):
                dim_b = resolved_bounds.get(item.var, "n")
                body_out.append(f"{pad}for {item.var} in {dom(dim_b, scope)}:")
                _emit_items(item.body, level + 1, {**scope, item.var: dim_b})
            elif isinstance(item, _JuliaIf):
                body_out.append(f"{pad}if {tr(item.cond)}:")
                _emit_items(item.body, level + 1, scope)
                if item.else_body:
                    body_out.append(f"{pad}else:")
                    _emit_items(item.else_body, level + 1, scope)
            elif (
                isinstance(item, str)
                and (st := item.strip())
                and not st.startswith("return")
            ):
                asgn = re.match(r"^(.+?)\s*(\+=|-=|\*=|/=|=)\s*(.+)$", st)
                if asgn and not re.search(r"[=!<>]$", asgn.group(1).strip()):
                    body_out.append(
                        f"{pad}{tr(asgn.group(1))} {asgn.group(2)} {tr(asgn.group(3))}"
                    )
                else:
                    warnings.append(f"Unrecognized Julia statement preserved: {st!r}")
                    body_out.append(f"{pad}# TODO: {st}")
            idx += 1

    _emit_items(cleaned_nodes, lvl, in_scope)
    if not body_out:
        body_out.append("    pass")

    emitted_loops = set(
        re.findall(r"^\s*for\s+([A-Za-z_]\w*)\s+in\s+", "\n".join(body_out), re.M)
    )
    if grid_vars:
        schedule_source = build_gpu_schedule(kname, [g for g, _ in grid_vars])
    else:
        par_var = next((v for v in thread_loops if v in emitted_loops), None)
        simd_var = next(
            (v for v in simd_loops if v in emitted_loops and v not in thread_loops),
            None,
        )
        schedule_source = build_cpu_schedule(
            kname, parallel_var=par_var, simd_var=simd_var
        )

    return assemble_draft(
        kname=kname,
        source_kind="julia",
        param_lines=param_lines,
        body_lines=body_out,
        schedule_source=schedule_source,
        loopty_imports=loopty_imports,
        math_imports=math_imports,
        need_numpy=need_numpy,
        warnings=warnings,
        extracted_args=extracted_args,
        extracted_sizes=extracted_sizes,
    )


# }}}
