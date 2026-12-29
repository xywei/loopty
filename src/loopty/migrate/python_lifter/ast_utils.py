"""AST expression emission and Cython preprocessing utilities."""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass

from loopty.migrate._common import (
    PY_MATH_FUNCS,
    split_top_level,
)

_AST_BINOPS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}
_AST_CMPOPS: dict[type, str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_AST_AUGOPS: dict[type, str] = {
    ast.Add: "+=",
    ast.Sub: "-=",
    ast.Mult: "*=",
    ast.Div: "/=",
}


def _attr_tail(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""



@dataclass(frozen=True)
class _CythonParamInfo:
    name: str
    c_type: str
    rank: int


def _preprocess_cython(
    src: str, warnings: list[str]
) -> tuple[str, dict[str, _CythonParamInfo], bool]:
    param_info: dict[str, _CythonParamInfo] = {}
    used_prange = False
    lines = textwrap.dedent(src).splitlines()
    out_lines: list[str] = []
    nogil_stack: list[int] = []
    fn_pat = (
        r"^(?:cpdef|cdef|def)\s+(?:(?:void|int|long|double|float|Py_ssize_t|"
        r"bint|object|np\.\w+)\s+)?([A-Za-z_]\w*)\s*\((.*)"
    )

    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))
        while nogil_stack and stripped and indent <= nogil_stack[-1]:
            nogil_stack.pop()
        pad = " " * max(0, indent - 4 * len(nogil_stack))

        if re.match(r"^(?:from\s+\S+\s+)?cimport\b", stripped):
            used_prange |= "prange" in stripped
            i += 1
            continue
        if re.match(r"^@cython\.", stripped):
            i += 1
            continue
        if re.match(r"^with\s+(?:cython\.)?nogil\s*:\s*$", stripped):
            nogil_stack.append(indent)
            i += 1
            continue

        if re.match(fn_pat + "$", stripped) and (
            stripped.startswith(("cdef ", "cpdef "))
            or re.search(r"\[\s*:", stripped)
            or stripped.rstrip().endswith("nogil:")
        ):
            sig_buf = stripped
            while not re.search(
                r"\)\s*(?:nogil)?\s*(?:except\s+\S+)?\s*:\s*$", sig_buf
            ):
                i += 1
                if i >= len(lines):
                    break
                sig_buf += " " + lines[i].strip()
            hm = re.match(
                fn_pat + r"\)\s*(?:nogil)?\s*(?:except\s+\S+)?\s*:\s*$", sig_buf
            )
            if hm:
                clean_params: list[str] = []
                raw_ps = split_top_level(
                    hm.group(2).strip(), openers="[(", closers="])"
                )
                for p in raw_ps:
                    if mv_m := re.match(
                        r"^(?:const\s+)?([\w.\s]+?)\s*\[([^\]]+)\]\s+([A-Za-z_]\w*)$",
                        p,
                    ):
                        ctype, slices, pname = (
                            mv_m.group(1).strip(),
                            mv_m.group(2),
                            mv_m.group(3),
                        )
                        if ndim_m := re.search(r"ndim\s*=\s*(\d+)", slices):
                            rank = int(ndim_m.group(1))
                            ctype = slices.split(",")[0].strip()
                        else:
                            rank = slices.count(",") + 1
                        param_info[pname] = _CythonParamInfo(pname, ctype, rank)
                        clean_params.append(pname)
                    elif sc_m := re.match(
                        r"^(?:const\s+)?([\w.\s]+?)\s+([A-Za-z_]\w*)(?:\s*=\s*.+)?$",
                        p,
                    ):
                        pname = sc_m.group(2)
                        param_info[pname] = _CythonParamInfo(
                            pname, sc_m.group(1).strip(), 0
                        )
                        clean_params.append(pname)
                    else:
                        clean_params.append(p)
                out_lines.append(f"{pad}def {hm.group(1)}({', '.join(clean_params)}):")
                i += 1
                continue

        if stripped.startswith("cdef "):
            init_m = re.match(
                r"^(?:const\s+)?(?:unsigned\s+)?(?:Py_ssize_t|ssize_t|size_t|"
                r"long\s+long|double\s+complex|float\s+complex|double|float|"
                r"int|long|bint|np\.\w+)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
                stripped[5:].strip(),
            )
            if init_m:
                rhs = re.sub(r"<\s*[\w.\s]+\s*>", "", init_m.group(2))
                out_lines.append(f"{pad}{init_m.group(1)} = {rhs}")
            i += 1
            continue

        cleaned = re.sub(
            r"\bprange\s*\(([^,)]+)(?:\s*,\s*[^)]*)?\)", r"prange(\1)", stripped
        )
        used_prange |= "prange(" in cleaned
        cleaned = re.sub(r"<\s*(?:double|float|int|long|Py_ssize_t)\s*>", "", cleaned)
        out_lines.append(f"{pad}{cleaned}" if cleaned else "")
        i += 1

    return "\n".join(out_lines), param_info, used_prange



def _emit_ast_expr(
    node: ast.AST,
    *,
    math_imports: set[str],
    warnings: list[str],
    var_subst: Mapping[str, str] | None = None,
) -> str:
    subs = var_subst or {}

    def rec(n: ast.AST) -> str:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool):
                return "True" if n.value else "False"
            return repr(n.value)
        if isinstance(n, ast.Name):
            return subs.get(n.id, n.id)
        if isinstance(n, ast.Subscript):
            sl = n.slice
            idx_s = (
                ", ".join(rec(e) for e in sl.elts)
                if isinstance(sl, ast.Tuple)
                else rec(sl)
            )
            return f"{rec(n.value)}[{idx_s}]"
        if isinstance(n, ast.UnaryOp):
            op_s = rec(n.operand)
            if isinstance(n.op, ast.USub):
                return f"(-{op_s})"
            if isinstance(n.op, ast.UAdd):
                return op_s
            if isinstance(n.op, ast.Not):
                return f"(not {op_s})"
        if isinstance(n, ast.BinOp) and (sym := _AST_BINOPS.get(type(n.op))):
            return f"({rec(n.left)} {sym} {rec(n.right)})"
        if isinstance(n, ast.BoolOp):
            joiner = " and " if isinstance(n.op, ast.And) else " or "
            return f"({joiner.join(rec(v) for v in n.values)})"
        if isinstance(n, ast.Compare):
            parts = [rec(n.left)]
            for op, comp in zip(n.ops, n.comparators, strict=True):
                parts.extend((_AST_CMPOPS.get(type(op), "=="), rec(comp)))
            return f"({' '.join(parts)})"
        if isinstance(n, ast.IfExp):
            math_imports.add("where")
            return f"where({rec(n.test)}, {rec(n.body)}, {rec(n.orelse)})"
        if isinstance(n, ast.Call):
            tail = _attr_tail(n.func)
            args = [rec(a) for a in n.args]
            if tail == "expit" and len(args) == 1:
                math_imports.add("exp")
                return f"(1.0 / (1.0 + exp(-({args[0]}))))"
            if tail == "square" and len(args) == 1:
                return f"({args[0]} * {args[0]})"
            if tail == "reciprocal" and len(args) == 1:
                return f"(1.0 / {args[0]})"
            if tail == "clip" and len(args) == 3:
                math_imports.update({"fmax", "fmin"})
                return f"fmin(fmax({args[0]}, {args[1]}), {args[2]})"
            if tail in PY_MATH_FUNCS:
                mapped = PY_MATH_FUNCS[tail]
                if mapped != "abs":
                    math_imports.add(mapped)
                return f"{mapped}({', '.join(args)})"
            warnings.append(
                f"Call to {ast.unparse(n.func)!r} preserved verbatim; "
                "verify Loopty support."
            )
            return f"{ast.unparse(n.func)}({', '.join(args)})"
        return ast.unparse(n)

    return rec(node)


