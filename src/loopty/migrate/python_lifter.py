"""Deterministic Python AST lifter: NumPy, SciPy, JAX, Numba, and Cython -> Loopty.

Uses only the Python standard library (:mod:`ast`, :mod:`inspect`, :mod:`re`)
so importing this module pays zero startup cost and requires none of JAX,
Numba, Cython, or SciPy to be installed at lift time.

Exposes:
- :func:`from_numpy`
- :func:`from_scipy`
- :func:`from_jax`
- :func:`from_numba`
- :func:`from_cython`
"""

from __future__ import annotations

import ast
import inspect
import keyword
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.migrate.types import MigrationDraft, SourceKind

__all__ = [
    "from_cython",
    "from_jax",
    "from_numba",
    "from_numpy",
    "from_scipy",
]


# {{{ Dtype & math helpers

_PY_MATH_FUNCS: dict[str, str] = {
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
    "arcsin": "arcsin",
    "asin": "arcsin",
    "arccos": "arccos",
    "acos": "arccos",
    "arctan": "arctan",
    "atan": "arctan",
    "arctan2": "arctan2",
    "atan2": "arctan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asinh": "asinh",
    "abs": "abs",
    "fabs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "rint": "rint",
    "erf": "erf",
    "erfc": "erfc",
    "hypot": "hypot",
    "maximum": "fmax",
    "fmax": "fmax",
    "max": "fmax",
    "minimum": "fmin",
    "fmin": "fmin",
    "min": "fmin",
    "power": "pow",
    "pow": "pow",
    "where": "where",
    "real": "real",
    "imag": "imag",
    "conj": "conj",
    "isfinite": "isfinite",
    "jv": "bessel_j",
    "yv": "bessel_y",
}

_SCALAR_HINT_NAMES = frozenset(
    {
        "a",
        "alpha",
        "b",
        "beta",
        "c",
        "coeff",
        "const",
        "delta",
        "dt",
        "dx",
        "dy",
        "dz",
        "eps",
        "epsilon",
        "factor",
        "gamma",
        "h",
        "inv_dt",
        "k_const",
        "lam",
        "lambda_",
        "lr",
        "mu",
        "nu",
        "omega",
        "s",
        "scale",
        "shift",
        "sigma",
        "step",
        "tau",
        "theta",
        "val",
        "weight",
    }
)

_CYTHON_TYPE_MAP: dict[str, tuple[str, bool, str | None]] = {
    "double": ("Real", False, "Real"),
    "np.float64_t": ("Real", False, "Real"),
    "float64_t": ("Real", False, "Real"),
    "float": ("np.float32", True, None),
    "np.float32_t": ("np.float32", True, None),
    "float32_t": ("np.float32", True, None),
    "int": ("np.int32", True, None),
    "np.int32_t": ("np.int32", True, None),
    "int32_t": ("np.int32", True, None),
    "long": ("Int", False, "Int"),
    "long long": ("Int", False, "Int"),
    "Py_ssize_t": ("Int", False, "Int"),
    "ssize_t": ("Int", False, "Int"),
    "size_t": ("Int", False, "Int"),
    "np.int64_t": ("Int", False, "Int"),
    "int64_t": ("Int", False, "Int"),
    "double complex": ("Complex", False, "Complex"),
    "complex128_t": ("Complex", False, "Complex"),
    "float complex": ("np.complex64", True, None),
    "bint": ("Bool", False, "Bool"),
    "bool": ("Bool", False, "Bool"),
}


def _dtype_spec(
    dtype: Any,
    *,
    need_numpy: set[bool],
    loopty_imports: set[str],
) -> str:
    """Resolve user-supplied or default dtype into a Loopty annotation token."""
    if dtype is None or dtype == "float64" or dtype == "double":
        loopty_imports.add("Real")
        return "Real"
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in ("real", "float", "float64", "double", "np.float64"):
            loopty_imports.add("Real")
            return "Real"
        if key in ("float32", "np.float32", "f32"):
            need_numpy.add(True)
            return "np.float32"
        if key in ("float16", "np.float16", "f16"):
            need_numpy.add(True)
            return "np.float16"
        if key in ("complex", "complex128", "np.complex128"):
            loopty_imports.add("Complex")
            return "Complex"
        if key in ("complex64", "np.complex64"):
            need_numpy.add(True)
            return "np.complex64"
        if key in ("int", "int64", "np.int64"):
            loopty_imports.add("Int")
            return "Int"
        if key in ("int32", "np.int32"):
            need_numpy.add(True)
            return "np.int32"
        if key in ("bool", "np.bool_"):
            loopty_imports.add("Bool")
            return "Bool"
    name = getattr(dtype, "__name__", None) or getattr(dtype, "name", None)
    if name in ("float64", "Real"):
        loopty_imports.add("Real")
        return "Real"
    if name == "float32":
        need_numpy.add(True)
        return "np.float32"
    if name in ("complex128", "Complex"):
        loopty_imports.add("Complex")
        return "Complex"
    if name == "complex64":
        need_numpy.add(True)
        return "np.complex64"
    if name in ("int64", "Int"):
        loopty_imports.add("Int")
        return "Int"
    if name == "int32":
        need_numpy.add(True)
        return "np.int32"
    loopty_imports.add("Real")
    return "Real"


def _safe_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit() or keyword.iskeyword(clean):
        clean = f"k_{clean}"
    return clean


def _attr_tail(node: ast.AST) -> str | None:
    """Return dotted name tail (e.g. ``np.einsum`` -> ``'einsum'``)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


# }}}


# {{{ Cython `.pyx` preprocessor -> clean Python + extracted types


@dataclass(frozen=True)
class _CythonParamInfo:
    name: str
    c_type: str
    rank: int  # 0 for scalar, >= 1 for memoryview/ndarray


def _preprocess_cython(
    src: str, warnings: list[str]
) -> tuple[str, dict[str, _CythonParamInfo], bool]:
    """Strip Cython syntax into parseable Python while capturing memoryview types."""
    param_info: dict[str, _CythonParamInfo] = {}
    used_prange = False
    lines = textwrap.dedent(src).splitlines()
    out_lines: list[str] = []
    nogil_indent_stack: list[int] = []

    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))

        # Pop ended `with nogil:` blocks
        while nogil_indent_stack and stripped and indent <= nogil_indent_stack[-1]:
            nogil_indent_stack.pop()

        eff_indent = max(0, indent - 4 * len(nogil_indent_stack))
        pad = " " * eff_indent

        # Drop `cimport` lines
        if re.match(r"^(?:from\s+\S+\s+)?cimport\b", stripped):
            if "prange" in stripped:
                used_prange = True
            i += 1
            continue

        # Drop Cython directives/decorators
        if re.match(r"^@cython\.", stripped):
            i += 1
            continue

        # Unwrap `with nogil:` / `with cython.nogil:`
        if re.match(r"^with\s+(?:cython\.)?nogil\s*:\s*$", stripped):
            nogil_indent_stack.append(indent)
            i += 1
            continue

        # Function header: `cdef ... def` / `cpdef ...` / `def ...` (may span lines)
        fn_m = re.match(
            r"^(?:cpdef|cdef|def)\s+(?:(?:void|int|long|double|float|Py_ssize_t|"
            r"bint|object|np\.\w+)\s+)?([A-Za-z_]\w*)\s*\((.*)$",
            stripped,
        )
        if fn_m and (
            stripped.startswith("cdef ")
            or stripped.startswith("cpdef ")
            or re.search(r"\[\s*:", stripped)
            or stripped.rstrip().endswith("nogil:")
        ):
            # Collect full multi-line signature until matching `):`
            sig_buf = stripped
            while not re.search(
                r"\)\s*(?:nogil)?\s*(?:except\s+\S+)?\s*:\s*$", sig_buf
            ):
                i += 1
                if i >= len(lines):
                    break
                sig_buf += " " + lines[i].strip()
            hm = re.match(
                r"^(?:cpdef|cdef|def)\s+(?:(?:void|int|long|double|float|Py_ssize_t|"
                r"bint|object|np\.\w+)\s+)?([A-Za-z_]\w*)\s*\((.*)\)\s*"
                r"(?:nogil)?\s*(?:except\s+\S+)?\s*:\s*$",
                sig_buf,
            )
            if hm:
                fname = hm.group(1)
                raw_params = hm.group(2).strip()
                clean_params: list[str] = []
                if raw_params:
                    # Split top-level commas (outside `[...]`)
                    parts: list[str] = []
                    buf: list[str] = []
                    depth = 0
                    for ch in raw_params:
                        if ch in "[(":
                            depth += 1
                            buf.append(ch)
                        elif ch in "])":
                            depth = max(0, depth - 1)
                            buf.append(ch)
                        elif ch == "," and depth == 0:
                            parts.append("".join(buf).strip())
                            buf = []
                        else:
                            buf.append(ch)
                    if buf:
                        parts.append("".join(buf).strip())

                    for p in parts:
                        p = p.strip()
                        if not p:
                            continue
                        # Memoryview: `const double[:, ::1] A` or `double[:] x`
                        mv_m = re.match(
                            r"^(?:const\s+)?([\w.\s]+?)\s*\[([^\]]+)\]\s+([A-Za-z_]\w*)$",
                            p,
                        )
                        if mv_m:
                            ctype = mv_m.group(1).strip()
                            slices = mv_m.group(2)
                            pname = mv_m.group(3)
                            # Check `np.ndarray[np.float64_t, ndim=2] A`
                            ndim_m = re.search(r"ndim\s*=\s*(\d+)", slices)
                            if ndim_m:
                                rank = int(ndim_m.group(1))
                                dtype_tok = slices.split(",")[0].strip()
                                ctype = dtype_tok
                            else:
                                rank = slices.count(",") + 1
                            param_info[pname] = _CythonParamInfo(pname, ctype, rank)
                            clean_params.append(pname)
                            continue
                        # Typed scalar: `const double alpha` / `Py_ssize_t n`
                        sc_m = re.match(
                            r"^(?:const\s+)?([\w.\s]+?)\s+([A-Za-z_]\w*)(?:\s*=\s*.+)?$",
                            p,
                        )
                        if sc_m:
                            ctype = sc_m.group(1).strip()
                            pname = sc_m.group(2)
                            param_info[pname] = _CythonParamInfo(pname, ctype, 0)
                            clean_params.append(pname)
                            continue
                        # Plain untyped param
                        clean_params.append(p)
                out_lines.append(f"{pad}def {fname}({', '.join(clean_params)}):")
                i += 1
                continue

        # Local `cdef` declarations inside body
        if stripped.startswith("cdef "):
            rest = stripped[5:].strip()
            # `cdef double acc = 0.0` or `cdef Py_ssize_t n = A.shape[0]`
            init_m = re.match(
                r"^(?:const\s+)?(?:unsigned\s+)?(?:Py_ssize_t|ssize_t|size_t|"
                r"long\s+long|double\s+complex|float\s+complex|double|float|"
                r"int|long|bint|np\.\w+)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
                rest,
            )
            if init_m:
                vname, rhs = init_m.group(1), init_m.group(2)
                rhs = re.sub(r"<\s*[\w.\s]+\s*>", "", rhs)
                out_lines.append(f"{pad}{vname} = {rhs}")
            # Bare uninitialized `cdef Py_ssize_t i, j, k` -> drop cleanly
            i += 1
            continue

        # Clean up `prange(n, nogil=True, ...)` -> `prange(n)` and Cython casts
        cleaned = re.sub(
            r"\bprange\s*\(([^,)]+)(?:\s*,\s*[^)]*)?\)",
            r"prange(\1)",
            stripped,
        )
        if "prange(" in cleaned:
            used_prange = True
        cleaned = re.sub(r"<\s*(?:double|float|int|long|Py_ssize_t)\s*>", "", cleaned)
        out_lines.append(f"{pad}{cleaned}" if cleaned else "")
        i += 1

    return "\n".join(out_lines), param_info, used_prange


# }}}


# {{{ AST Expression emitter for scalar/indexed expressions


def _emit_ast_expr(
    node: ast.AST,
    *,
    math_imports: set[str],
    warnings: list[str],
    var_subst: Mapping[str, str] | None = None,
) -> str:
    """Render a scalar/indexed Python AST expression into Loopty Python source."""
    subs = var_subst or {}

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "True" if node.value else "False"
        return repr(node.value)

    if isinstance(node, ast.Name):
        return subs.get(node.id, node.id)

    if isinstance(node, ast.Subscript):
        val_s = _emit_ast_expr(
            node.value, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            idx_s = ", ".join(
                _emit_ast_expr(
                    e, math_imports=math_imports, warnings=warnings, var_subst=subs
                )
                for e in sl.elts
            )
        else:
            idx_s = _emit_ast_expr(
                sl, math_imports=math_imports, warnings=warnings, var_subst=subs
            )
        return f"{val_s}[{idx_s}]"

    if isinstance(node, ast.UnaryOp):
        op_s = _emit_ast_expr(
            node.operand, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        if isinstance(node.op, ast.USub):
            return f"(-{op_s})"
        if isinstance(node.op, ast.UAdd):
            return op_s
        if isinstance(node.op, ast.Not):
            return f"(not {op_s})"

    if isinstance(node, ast.BinOp):
        left = _emit_ast_expr(
            node.left, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        right = _emit_ast_expr(
            node.right, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
            ast.Pow: "**",
        }
        op_sym = op_map.get(type(node.op))
        if op_sym is not None:
            return f"({left} {op_sym} {right})"

    if isinstance(node, ast.BoolOp):
        joiner = " and " if isinstance(node.op, ast.And) else " or "
        parts = [
            _emit_ast_expr(
                v, math_imports=math_imports, warnings=warnings, var_subst=subs
            )
            for v in node.values
        ]
        return f"({joiner.join(parts)})"

    if isinstance(node, ast.Compare):
        op_map = {
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }
        parts = [
            _emit_ast_expr(
                node.left, math_imports=math_imports, warnings=warnings, var_subst=subs
            )
        ]
        for op, comp in zip(node.ops, node.comparators, strict=True):
            parts.append(op_map.get(type(op), "=="))
            parts.append(
                _emit_ast_expr(
                    comp, math_imports=math_imports, warnings=warnings, var_subst=subs
                )
            )
        return f"({' '.join(parts)})"

    if isinstance(node, ast.IfExp):
        math_imports.add("where")
        c = _emit_ast_expr(
            node.test, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        t = _emit_ast_expr(
            node.body, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        e = _emit_ast_expr(
            node.orelse, math_imports=math_imports, warnings=warnings, var_subst=subs
        )
        return f"where({c}, {t}, {e})"

    if isinstance(node, ast.Call):
        tail = _attr_tail(node.func)
        args = [
            _emit_ast_expr(
                a, math_imports=math_imports, warnings=warnings, var_subst=subs
            )
            for a in node.args
        ]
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
        if tail in _PY_MATH_FUNCS:
            mapped = _PY_MATH_FUNCS[tail]
            if mapped != "abs":
                math_imports.add(mapped)
            return f"{mapped}({', '.join(args)})"
        warnings.append(
            f"Call to {ast.unparse(node.func)!r} preserved verbatim; "
            "verify Loopty support."
        )
        return f"{ast.unparse(node.func)}({', '.join(args)})"

    return ast.unparse(node)


# }}}


# {{{ Loop-based kernel lifter (Numba @njit / @cuda.jit, Cython, explicit loops)


def _is_range_call(node: ast.AST) -> tuple[bool, list[ast.AST]] | None:
    """Return ``(is_parallel, args)`` for ``range(...)`` or ``prange(...)``."""
    if not isinstance(node, ast.Call):
        return None
    tail = _attr_tail(node.func)
    if tail == "prange":
        return True, list(node.args)
    if tail == "range":
        return False, list(node.args)
    return None


def _is_cuda_grid_call(node: ast.AST) -> int | None:
    """Return 1 or 2 if ``node`` is ``cuda.grid(1)`` / ``cuda.grid(2)``."""
    if not isinstance(node, ast.Call):
        return None
    dotted = _dotted_name(node.func)
    if dotted.endswith("cuda.grid") or dotted == "grid":
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            if isinstance(node.args[0].value, int):
                return int(node.args[0].value)
    return None


def _is_cuda_thread_expr(node: ast.AST) -> int | None:
    """Detect ``cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`` -> axis 0/1."""
    src = ast.unparse(node).replace(" ", "")
    for axis, ch in enumerate(("x", "y", "z")):
        if f"blockIdx.{ch}" in src and f"threadIdx.{ch}" in src:
            return axis
    return None


def _shape_ref(node: ast.AST) -> tuple[str, int] | None:
    """Match ``A.shape[0]`` or ``len(x)`` -> ``(arr_name, axis)``."""
    if isinstance(node, ast.Call) and _attr_tail(node.func) == "len":
        if len(node.args) == 1 and isinstance(node.args[0], ast.Name):
            return node.args[0].id, 0
    if isinstance(node, ast.Subscript):
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            return node.value.value.id, int(node.slice.value)
    return None


def _extract_loop_bounds_from_if(
    test: ast.AST,
    grid_names: set[str],
    size_aliases: Mapping[str, str],
) -> tuple[dict[str, str], list[ast.AST]]:
    """Extract ``{var: bound_sym}`` from ``i < n and j < m``."""
    clauses = (
        list(test.values)
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
        else [test]
    )
    bounds: dict[str, str] = {}
    leftover: list[ast.AST] = []
    for cl in clauses:
        if (
            isinstance(cl, ast.Compare)
            and len(cl.ops) == 1
            and isinstance(cl.ops[0], ast.Lt)
            and isinstance(cl.left, ast.Name)
            and cl.left.id in grid_names
        ):
            rhs = cl.comparators[0]
            sr = _shape_ref(rhs)
            if sr is not None:
                arr_name, ax = sr
                bounds[cl.left.id] = f"{arr_name}_d{ax}"
            elif isinstance(rhs, ast.Name):
                bounds[cl.left.id] = size_aliases.get(rhs.id, rhs.id)
            else:
                bounds[cl.left.id] = ast.unparse(rhs)
            continue
        leftover.append(cl)
    return bounds, leftover


def _lift_loop_function(
    fn_node: ast.FunctionDef,
    *,
    source_kind: SourceKind,
    kname: str,
    shapes: Mapping[str, Sequence[str | int]] | None,
    dtype: Any,
    cython_info: Mapping[str, _CythonParamInfo],
    used_prange: bool,
    warnings: list[str],
) -> MigrationDraft:
    """Lift a Numba/Cython/Python loop-based or ``@cuda.jit`` function."""
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()

    param_names = [a.arg for a in fn_node.args.args]
    param_set = set(param_names)

    # Check decorators for @cuda.jit / @njit(parallel=True, fastmath=True)
    is_cuda_jit = False
    is_parallel_dec = used_prange
    for dec in fn_node.decorator_list:
        dtxt = ast.unparse(dec)
        if "cuda.jit" in dtxt:
            is_cuda_jit = True
        if "parallel=True" in dtxt.replace(" ", ""):
            is_parallel_dec = True
        if "fastmath=True" in dtxt.replace(" ", ""):
            warnings.append(
                "Legacy decorator enabled fastmath=True; Loopty preserves exact/IEEE "
                "semantics by default (use Schedule.with_host_isa() for FMA)."
            )

    # 1. Scan body for shape aliases (`m, n = A.shape`, `n = x.shape[0]`),
    #    grid vars (`i, j = cuda.grid(2)`), loop bounds, and array accesses.
    size_aliases: dict[str, tuple[str, int]] = {}  # var -> (arr, axis)
    grid_vars: list[tuple[str, int]] = []  # (name, axis)
    grid_bounds: dict[str, str] = {}
    parallel_loops: set[str] = set()
    body_stmts: list[ast.stmt] = []
    extra_guards: list[ast.AST] = []

    def _preprocess_stmts(stmts: list[ast.stmt]) -> None:
        gnames = {g for g, _ in grid_vars}
        for st in stmts:
            # `n = x.shape[0]` / `n = len(x)`
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                tgt = st.targets[0]
                if isinstance(tgt, ast.Name):
                    sr = _shape_ref(st.value)
                    if sr is not None:
                        size_aliases[tgt.id] = sr
                        continue
                    gdim = _is_cuda_grid_call(st.value)
                    if gdim == 1:
                        grid_vars.append((tgt.id, 0))
                        gnames.add(tgt.id)
                        continue
                    cax = _is_cuda_thread_expr(st.value)
                    if cax is not None:
                        grid_vars.append((tgt.id, cax))
                        gnames.add(tgt.id)
                        continue
                elif isinstance(tgt, ast.Tuple):
                    # `m, n = A.shape`
                    if (
                        isinstance(st.value, ast.Attribute)
                        and st.value.attr == "shape"
                        and isinstance(st.value.value, ast.Name)
                    ):
                        arr_n = st.value.value.id
                        for ax_i, elt in enumerate(tgt.elts):
                            if isinstance(elt, ast.Name):
                                size_aliases[elt.id] = (arr_n, ax_i)
                        continue
                    # `i, j = cuda.grid(2)`
                    gdim = _is_cuda_grid_call(st.value)
                    if gdim is not None and len(tgt.elts) == gdim:
                        for ax_i, elt in enumerate(tgt.elts):
                            if isinstance(elt, ast.Name):
                                grid_vars.append((elt.id, ax_i))
                                gnames.add(elt.id)
                        continue

            # Early-return CUDA bounds guard: `if i >= n: return`
            if (
                isinstance(st, ast.If)
                and not st.orelse
                and len(st.body) == 1
                and isinstance(st.body[0], ast.Return)
                and gnames
            ):
                clauses = (
                    list(st.test.values)
                    if isinstance(st.test, ast.BoolOp)
                    and isinstance(st.test.op, ast.Or)
                    else [st.test]
                )
                matched_all = True
                found_b: dict[str, str] = {}
                for cl in clauses:
                    if (
                        isinstance(cl, ast.Compare)
                        and len(cl.ops) == 1
                        and isinstance(cl.ops[0], ast.GtE)
                        and isinstance(cl.left, ast.Name)
                        and cl.left.id in gnames
                    ):
                        rhs = cl.comparators[0]
                        sr = _shape_ref(rhs)
                        if sr is not None:
                            found_b[cl.left.id] = f"{sr[0]}_d{sr[1]}"
                        elif isinstance(rhs, ast.Name):
                            found_b[cl.left.id] = rhs.id
                        else:
                            found_b[cl.left.id] = ast.unparse(rhs)
                    else:
                        matched_all = False
                if matched_all and found_b:
                    grid_bounds.update(found_b)
                    continue

            # Enclosing CUDA bounds guard: `if i < n and j < m: ...`
            if isinstance(st, ast.If) and not st.orelse and gnames:
                fb, leftover = _extract_loop_bounds_from_if(st.test, gnames, {})
                if fb:
                    grid_bounds.update(fb)
                    extra_guards.extend(leftover)
                    _preprocess_stmts(st.body)
                    continue

            body_stmts.append(st)

    _preprocess_stmts(list(fn_node.body))

    # 2. Infer array ranks, written arrays, loop variable bounds, and shape unification
    written_arrays: set[str] = set()
    array_ranks: dict[str, int] = {}
    array_axis_vars: dict[tuple[str, int], set[str]] = {}
    var_bounds: dict[str, str] = {}

    # Seed from Cython info & explicit shapes
    for pname, cinfo in cython_info.items():
        if cinfo.rank > 0:
            array_ranks[pname] = cinfo.rank
    if shapes:
        for pname, sh in shapes.items():
            if len(sh) > 0:
                array_ranks[pname] = len(sh)

    # Record grid bounds
    for gname, _ax in grid_vars:
        if gname in grid_bounds:
            var_bounds[gname] = grid_bounds[gname]

    # Walk AST to find loop bounds and subscript accesses
    for node in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            rc = _is_range_call(node.iter)
            if rc is not None:
                is_par, rargs = rc
                if is_par:
                    parallel_loops.add(node.target.id)
                upper_node = rargs[0] if len(rargs) == 1 else rargs[1]
                sr = _shape_ref(upper_node)
                if sr is not None:
                    var_bounds[node.target.id] = f"{sr[0]}_d{sr[1]}"
                elif isinstance(upper_node, ast.Name):
                    var_bounds[node.target.id] = upper_node.id
                else:
                    var_bounds[node.target.id] = ast.unparse(upper_node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    if t.value.id in param_set:
                        written_arrays.add(t.value.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript) and isinstance(
                node.target.value, ast.Name
            ):
                if node.target.value.id in param_set:
                    written_arrays.add(node.target.value.id)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            aname = node.value.id
            if aname in param_set:
                elts = (
                    list(node.slice.elts)
                    if isinstance(node.slice, ast.Tuple)
                    else [node.slice]
                )
                array_ranks[aname] = max(array_ranks.get(aname, 0), len(elts))
                for ax_i, elt in enumerate(elts):
                    if isinstance(elt, ast.Name):
                        array_axis_vars.setdefault((aname, ax_i), set()).add(elt.id)

    # Unify symbolic dimension names across arrays & size_aliases
    # Union-find over axis tokens `(arr, ax)` and size variable names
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
        # Prefer short explicit size parameter/alias names over synthetic `arr_d0`
        a_syn = "_d" in ra
        b_syn = "_d" in rb
        if a_syn and not b_syn:
            parent[ra] = rb
        elif b_syn and not a_syn:
            parent[rb] = ra
        elif len(ra) <= len(rb):
            parent[rb] = ra
        else:
            parent[ra] = rb

    for alias_var, (aname, ax_i) in size_aliases.items():
        _union(alias_var, f"{aname}_d{ax_i}")

    for (aname, ax_i), vset in array_axis_vars.items():
        ax_tok = f"{aname}_d{ax_i}"
        for v in vset:
            if v in var_bounds:
                _union(ax_tok, var_bounds[v])

    # Assign clean dimension names for each array parameter
    default_dim_names = ["n", "m", "k", "p", "q", "r"]
    dim_counter = 0
    rep_to_clean: dict[str, str] = {}

    def _clean_dim(tok: str) -> str:
        nonlocal dim_counter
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
            cand = (
                default_dim_names[dim_counter]
                if dim_counter < len(default_dim_names)
                else f"n{dim_counter}"
            )
            dim_counter += 1
            if cand not in param_set and cand not in rep_to_clean.values():
                rep_to_clean[rep] = cand
                return cand

    array_shapes: dict[str, tuple[str, ...]] = {}
    shape_size_names: set[str] = set()
    for pname in param_names:
        if shapes and pname in shapes:
            sh = tuple(str(d) for d in shapes[pname])
            if sh:
                array_shapes[pname] = sh
                for d in sh:
                    if d.isidentifier():
                        shape_size_names.add(d)
                continue
        rank = array_ranks.get(pname, 0)
        if rank > 0:
            dims = tuple(_clean_dim(f"{pname}_d{ax}") for ax in range(rank))
            array_shapes[pname] = dims
            for d in dims:
                if d.isidentifier():
                    shape_size_names.add(d)

    # Resolve var_bounds to clean dim names
    resolved_var_bounds: dict[str, str] = {
        v: _clean_dim(b) for v, b in var_bounds.items()
    }

    # Check if function allocates output inside (`out = np.zeros(...)` + `return out`)
    internal_out_var: str | None = None
    filtered_stmts: list[ast.stmt] = []
    for st in body_stmts:
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.Call)
            and _attr_tail(st.value.func)
            in ("zeros", "empty", "zeros_like", "empty_like")
        ):
            out_v = st.targets[0].id
            internal_out_var = out_v
            written_arrays.add(out_v)
            # Infer rank & dims of internal output from its writes
            if out_v not in array_shapes:
                # Look at subscripts targeting out_v
                for sub_n in ast.walk(ast.Module(body=body_stmts, type_ignores=[])):
                    if (
                        isinstance(sub_n, ast.Subscript)
                        and isinstance(sub_n.value, ast.Name)
                        and sub_n.value.id == out_v
                    ):
                        elts = (
                            list(sub_n.slice.elts)
                            if isinstance(sub_n.slice, ast.Tuple)
                            else [sub_n.slice]
                        )
                        dims = []
                        for ax_i, elt in enumerate(elts):
                            if (
                                isinstance(elt, ast.Name)
                                and elt.id in resolved_var_bounds
                            ):
                                dims.append(resolved_var_bounds[elt.id])
                            else:
                                dims.append(_clean_dim(f"{out_v}_d{ax_i}"))
                        array_shapes[out_v] = tuple(dims)
                        for d in dims:
                            if d.isidentifier():
                                shape_size_names.add(d)
                        break
            continue
        if (
            isinstance(st, ast.Return)
            and isinstance(st.value, ast.Name)
            and st.value.id == internal_out_var
        ):
            continue
        filtered_stmts.append(st)
    body_stmts = filtered_stmts

    # 3. Build @kernel signature
    param_lines: list[str] = []
    extracted_args: list[str] = []
    extracted_sizes: list[str] = []

    def _param_dtype_str(pname: str) -> str:
        if pname in cython_info:
            c_t = cython_info[pname].c_type
            lt, need_np, imp = _CYTHON_TYPE_MAP.get(c_t, ("Real", False, "Real"))
            if need_np:
                need_numpy.add(True)
            if imp:
                loopty_imports.add(imp)
            return lt
        return _dtype_spec(dtype, need_numpy=need_numpy, loopty_imports=loopty_imports)

    for pname in param_names:
        if pname in array_shapes:
            extracted_args.append(pname)
            axes_s = ", ".join(f"Fin[{d}]" for d in array_shapes[pname])
            dt_s = _param_dtype_str(pname)
            param_lines.append(f"    {pname}: Arr[{axes_s}, {dt_s}],")
        elif pname in shape_size_names:
            extracted_sizes.append(pname)
        else:
            extracted_args.append(pname)
            dt_s = _param_dtype_str(pname)
            param_lines.append(f"    {pname}: {dt_s},")

    if internal_out_var is not None and internal_out_var not in param_set:
        extracted_args.append(internal_out_var)
        dims = array_shapes.get(internal_out_var, ("n",))
        axes_s = ", ".join(f"Fin[{d}]" for d in dims)
        dt_s = _dtype_spec(dtype, need_numpy=need_numpy, loopty_imports=loopty_imports)
        param_lines.append(f"    {internal_out_var}: Arr[{axes_s}, {dt_s}],")

    for sname in sorted(shape_size_names):
        if sname not in extracted_sizes:
            extracted_sizes.append(sname)

    # Helper to pick `.dom` for a bound dim name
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

    # 4. Emit @kernel body
    body_lines: list[str] = []
    indent_level = 1
    in_scope: dict[str, str] = {}

    for gname, _ax in grid_vars:
        dim_b = resolved_var_bounds.get(gname)
        if dim_b is None and written_arrays:
            w0 = next(iter(sorted(written_arrays)))
            dim_b = array_shapes[w0][0]
        dim_b = dim_b or "n"
        dom_s = _pick_dom(dim_b, in_scope)
        body_lines.append(f"{'    ' * indent_level}for {gname} in {dom_s}:")
        in_scope[gname] = dim_b
        indent_level += 1

    if extra_guards:
        cond_s = " and ".join(
            _emit_ast_expr(g, math_imports=math_imports, warnings=warnings)
            for g in extra_guards
        )
        body_lines.append(f"{'    ' * indent_level}if {cond_s}:")
        indent_level += 1

    def _emit_body(stmts: list[ast.stmt], level: int, scope: dict[str, str]) -> None:
        idx = 0
        while idx < len(stmts):
            st = stmts[idx]

            # Pattern A: `acc = 0.0` followed by `for k in range(K): acc += expr`
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Constant)
                and st.value.value in (0, 0.0)
                and idx + 1 < len(stmts)
                and isinstance(stmts[idx + 1], ast.For)
            ):
                acc_var = st.targets[0].id
                nxt_for = stmts[idx + 1]
                assert isinstance(nxt_for, ast.For)
                rc = _is_range_call(nxt_for.iter)
                if (
                    rc is not None
                    and isinstance(nxt_for.target, ast.Name)
                    and len(nxt_for.body) == 1
                ):
                    inner_st = nxt_for.body[0]
                    red_rhs: ast.AST | None = None
                    if (
                        isinstance(inner_st, ast.AugAssign)
                        and isinstance(inner_st.op, ast.Add)
                        and isinstance(inner_st.target, ast.Name)
                        and inner_st.target.id == acc_var
                    ):
                        red_rhs = inner_st.value
                    elif (
                        isinstance(inner_st, ast.Assign)
                        and len(inner_st.targets) == 1
                        and isinstance(inner_st.targets[0], ast.Name)
                        and inner_st.targets[0].id == acc_var
                        and isinstance(inner_st.value, ast.BinOp)
                        and isinstance(inner_st.value.op, ast.Add)
                        and isinstance(inner_st.value.left, ast.Name)
                        and inner_st.value.left.id == acc_var
                    ):
                        red_rhs = inner_st.value.right

                    if red_rhs is not None:
                        loopty_imports.add("reduce_sum")
                        kvar = nxt_for.target.id
                        kbound = resolved_var_bounds.get(kvar, "n")
                        kdom = _pick_dom(kbound, scope)
                        expr_s = _emit_ast_expr(
                            red_rhs, math_imports=math_imports, warnings=warnings
                        )
                        red_call = f"reduce_sum({expr_s} for {kvar} in {kdom})"
                        # Fuse with immediate `out[...] = acc`
                        if (
                            idx + 2 < len(stmts)
                            and isinstance(stmts[idx + 2], ast.Assign)
                            and len(stmts[idx + 2].targets) == 1
                            and isinstance(stmts[idx + 2].value, ast.Name)
                            and stmts[idx + 2].value.id == acc_var
                        ):
                            lhs_s = _emit_ast_expr(
                                stmts[idx + 2].targets[0],
                                math_imports=math_imports,
                                warnings=warnings,
                            )
                            body_lines.append(f"{'    ' * level}{lhs_s} = {red_call}")
                            idx += 3
                            continue
                        body_lines.append(f"{'    ' * level}{acc_var} = {red_call}")
                        idx += 2
                        continue

            # Pattern B: `for i in range/prange(...)`
            if isinstance(st, ast.For) and isinstance(st.target, ast.Name):
                rc = _is_range_call(st.iter)
                if rc is not None:
                    is_par, rargs = rc
                    ivar = st.target.id
                    if is_par:
                        parallel_loops.add(ivar)
                    ibound = resolved_var_bounds.get(ivar, "n")
                    idom = _pick_dom(ibound, scope)
                    body_lines.append(f"{'    ' * level}for {ivar} in {idom}:")
                    child_scope = {**scope, ivar: ibound}
                    child_level = level + 1
                    # Handle nonzero lower bound `range(lo, hi)`
                    if len(rargs) >= 2 and not (
                        isinstance(rargs[0], ast.Constant) and rargs[0].value == 0
                    ):
                        lo_s = _emit_ast_expr(
                            rargs[0], math_imports=math_imports, warnings=warnings
                        )
                        body_lines.append(f"{'    ' * child_level}if {ivar} >= {lo_s}:")
                        child_level += 1
                    _emit_body(st.body, child_level, child_scope)
                    idx += 1
                    continue

            # Pattern C: `if cond:`
            if isinstance(st, ast.If):
                cond_s = _emit_ast_expr(
                    st.test, math_imports=math_imports, warnings=warnings
                )
                body_lines.append(f"{'    ' * level}if {cond_s}:")
                _emit_body(st.body, level + 1, scope)
                if st.orelse:
                    body_lines.append(f"{'    ' * level}else:")
                    _emit_body(st.orelse, level + 1, scope)
                idx += 1
                continue

            # Pattern D: assignment / augmented assignment
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                lhs_s = _emit_ast_expr(
                    st.targets[0], math_imports=math_imports, warnings=warnings
                )
                rhs_s = _emit_ast_expr(
                    st.value, math_imports=math_imports, warnings=warnings
                )
                body_lines.append(f"{'    ' * level}{lhs_s} = {rhs_s}")
                idx += 1
                continue

            if isinstance(st, ast.AugAssign):
                op_map = {
                    ast.Add: "+=",
                    ast.Sub: "-=",
                    ast.Mult: "*=",
                    ast.Div: "/=",
                }
                lhs_s = _emit_ast_expr(
                    st.target, math_imports=math_imports, warnings=warnings
                )
                rhs_s = _emit_ast_expr(
                    st.value, math_imports=math_imports, warnings=warnings
                )
                body_lines.append(
                    f"{'    ' * level}{lhs_s} {op_map.get(type(st.op), '+=')} {rhs_s}"
                )
                idx += 1
                continue

            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
                # Docstring -> skip
                idx += 1
                continue

            warnings.append(
                f"Unrecognized statement in {kname!r} preserved as comment: "
                f"{ast.unparse(st)!r}"
            )
            body_lines.append(f"{'    ' * level}# TODO: {ast.unparse(st)}")
            idx += 1

    _emit_body(body_stmts, indent_level, in_scope)
    if not body_lines:
        body_lines.append("    pass")

    kernel_source = "\n".join(
        ["@kernel", f"def {kname}(", *param_lines, "):", *body_lines]
    )

    # 5. Reconstruct Schedule
    if is_cuda_jit or grid_vars:
        sched_lines = [
            "def schedule() -> Schedule:",
            f"    sched = Schedule({kname}, target='opencl')",
        ]
        if len(grid_vars) == 1:
            g0 = grid_vars[0][0]
            sched_lines.append(f"    sched = sched.split({kname}.{g0}, 64)")
            sched_lines.append(f"    sched = sched.on_groups({kname}.{g0}.outer)")
            sched_lines.append(f"    sched = sched.on_items({kname}.{g0}.inner)")
        elif len(grid_vars) >= 2:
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
        if parallel_loops:
            # Parallelize the outermost prange loop
            outer_p = sorted(parallel_loops)[0]
            sched_lines.append(f"    sched = sched.parallel({kname}.{outer_p})")
        elif is_parallel_dec:
            warnings.append(
                "Legacy kernel specified parallel=True; apply Schedule.parallel(...) "
                "on the outermost independent loop."
            )
        sched_lines.append("    return sched")

    schedule_source = "\n".join(sched_lines)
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


# }}}


# {{{ Vectorized Array-Expression Lifter (NumPy / SciPy / JAX)


def _parse_einsum_subscripts(spec: str) -> tuple[list[str], str]:
    """Parse ``'ik,kj->ij'`` or implicit ``'ik,kj'`` into ``(in_subs, out_sub)``."""
    clean = spec.replace(" ", "")
    if "->" in clean:
        lhs, rhs = clean.split("->", 1)
        return lhs.split(","), rhs
    in_subs = clean.split(",")
    counts: dict[str, int] = {}
    for sub in in_subs:
        for ch in sub:
            counts[ch] = counts.get(ch, 0) + 1
    out_sub = "".join(sorted(ch for ch, ct in counts.items() if ct == 1))
    return in_subs, out_sub


def _eval_int_ast(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return -int(node.operand.value)
    return None


def _extract_stencil_slices(
    node: ast.AST,
    param_set: set[str],
) -> dict[str, list[tuple[tuple[int, int], ...]]]:
    """Collect slice tuples ``((lo, hi), ...)`` for every sliced array param."""
    found: dict[str, list[tuple[tuple[int, int], ...]]] = {}
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Subscript) or not isinstance(sub.value, ast.Name):
            continue
        aname = sub.value.id
        if aname not in param_set:
            continue
        elts = list(sub.slice.elts) if isinstance(sub.slice, ast.Tuple) else [sub.slice]
        if not any(isinstance(e, ast.Slice) for e in elts):
            continue
        sl_tuple: list[tuple[int, int]] = []
        ok = True
        for e in elts:
            if isinstance(e, ast.Slice) and e.step is None:
                lo = _eval_int_ast(e.lower)
                hi = _eval_int_ast(e.upper)
                lo_v = 0 if lo is None else lo
                hi_v = 0 if hi is None else hi
                if lo_v < 0 or hi_v > 0:
                    ok = False
                    break
                sl_tuple.append((lo_v, hi_v))
            else:
                ok = False
                break
        if ok:
            found.setdefault(aname, []).append(tuple(sl_tuple))
    return found


def _get_kw_int(call: ast.Call, name: str) -> int | None:
    for kw in call.keywords:
        if kw.arg == name:
            return _eval_int_ast(kw.value)
    return None


def _get_kw_bool(call: ast.Call, name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant):
            return bool(kw.value.value)
    return False


def _lift_array_function(
    fn_node: ast.FunctionDef,
    *,
    source_kind: SourceKind,
    kname: str,
    shapes: Mapping[str, Sequence[str | int]] | None,
    dtype: Any,
    warnings: list[str],
) -> MigrationDraft:
    """Lift a vectorized NumPy / SciPy / JAX function into a Loopty ``@kernel``."""
    loopty_imports: set[str] = {"Arr", "Fin", "Schedule", "kernel"}
    math_imports: set[str] = set()
    need_numpy: set[bool] = set()
    dt_s = _dtype_spec(dtype, need_numpy=need_numpy, loopty_imports=loopty_imports)

    param_names = [a.arg for a in fn_node.args.args]
    param_set = set(param_names)

    # Check default values and type annotations for scalar hints
    n_defaults = len(fn_node.args.defaults)
    default_params = (
        set(param_names[len(param_names) - n_defaults :]) if n_defaults else set()
    )
    scalar_params: set[str] = set()
    for a in fn_node.args.args:
        if shapes and a.arg in shapes:
            if len(shapes[a.arg]) == 0:
                scalar_params.add(a.arg)
            continue
        if a.annotation is not None:
            ann_s = ast.unparse(a.annotation).lower()
            if ann_s in (
                "float",
                "int",
                "bool",
                "real",
                "complex",
                "np.float32",
                "np.float64",
            ):
                scalar_params.add(a.arg)
                continue
        if a.arg in default_params or a.arg in _SCALAR_HINT_NAMES:
            scalar_params.add(a.arg)

    # Filter out docstrings and collect assignments + final return expression
    assigns: list[tuple[str, ast.AST]] = []
    ret_expr: ast.AST | None = None
    for st in fn_node.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        ):
            assigns.append((st.targets[0].id, st.value))
        elif isinstance(st, ast.Return) and st.value is not None:
            ret_expr = st.value
        else:
            warnings.append(
                f"Statement {ast.unparse(st)!r} in vectorized function {kname!r} "
                "was not directly lowered; review output."
            )

    if ret_expr is None:
        raise ValueError(
            f"Vectorized function {kname!r} has no return expression to lift."
        )

    # Build helper for assembling final MigrationDraft
    def _build_draft(
        array_shapes: Mapping[str, tuple[str, ...]],
        out_shape: tuple[str, ...],
        body_lines: list[str],
        explicit_scalars: set[str],
    ) -> MigrationDraft:
        param_lines: list[str] = []
        extracted_args: list[str] = []
        extracted_sizes_set: list[str] = []

        def _rec_dim(d: str) -> None:
            for tok in re.findall(r"[A-Za-z_]\w*", d):
                if tok not in extracted_sizes_set:
                    extracted_sizes_set.append(tok)

        for pname in param_names:
            extracted_args.append(pname)
            if pname in explicit_scalars:
                param_lines.append(f"    {pname}: {dt_s},")
            else:
                sh = array_shapes[pname]
                axes_s = ", ".join(f"Fin[{d}]" for d in sh)
                for d in sh:
                    _rec_dim(d)
                param_lines.append(f"    {pname}: Arr[{axes_s}, {dt_s}],")

        out_name = "out" if "out" not in param_set else "result"
        extracted_args.append(out_name)
        out_axes = ", ".join(f"Fin[{d}]" for d in out_shape)
        for d in out_shape:
            _rec_dim(d)
        param_lines.append(f"    {out_name}: Arr[{out_axes}, {dt_s}],")

        kernel_source = "\n".join(
            ["@kernel", f"def {kname}(", *param_lines, "):", *body_lines]
        )
        sched_lines = [
            "def schedule() -> Schedule:",
            f"    sched = Schedule({kname}, target='c')",
            "    return sched",
        ]
        schedule_source = "\n".join(sched_lines)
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
        return MigrationDraft(
            kernel_name=kname,
            source_kind=source_kind,
            kernel_source=kernel_source,
            schedule_source=schedule_source,
            full_source=full_source,
            warnings=tuple(warnings),
            extracted_args=tuple(extracted_args),
            extracted_sizes=tuple(extracted_sizes_set),
        )

    out_name = "out" if "out" not in param_set else "result"

    # ---- Specializer 1: `np.einsum` / `jnp.einsum` ----
    if (
        not assigns
        and isinstance(ret_expr, ast.Call)
        and _attr_tail(ret_expr.func) == "einsum"
        and len(ret_expr.args) >= 2
        and isinstance(ret_expr.args[0], ast.Constant)
        and isinstance(ret_expr.args[0].value, str)
    ):
        spec = ret_expr.args[0].value
        operands = ret_expr.args[1:]
        in_subs, out_sub = _parse_einsum_subscripts(spec)
        if len(in_subs) == len(operands) and all(
            isinstance(o, ast.Name) for o in operands
        ):
            op_names = [o.id for o in operands if isinstance(o, ast.Name)]
            # Map each einsum index letter -> clean symbolic dimension name
            idx_to_dim: dict[str, str] = {}
            for sub in (*in_subs, out_sub):
                for ch in sub:
                    if ch not in idx_to_dim:
                        idx_to_dim[ch] = f"n_{ch}"
            # Override with user shapes if provided
            if shapes:
                for oname, sub in zip(op_names, in_subs, strict=True):
                    if oname in shapes and len(shapes[oname]) == len(sub):
                        for ch, d in zip(sub, shapes[oname], strict=True):
                            idx_to_dim[ch] = str(d)

            array_shapes = {
                oname: tuple(idx_to_dim[ch] for ch in sub)
                for oname, sub in zip(op_names, in_subs, strict=True)
            }
            # Any unused params default to scalar
            explicit_scalars = {p for p in param_names if p not in array_shapes}
            out_indices = list(out_sub)
            red_indices = []
            for sub in in_subs:
                for ch in sub:
                    if ch not in out_indices and ch not in red_indices:
                        red_indices.append(ch)

            out_shape = (
                tuple(idx_to_dim[ch] for ch in out_indices) if out_indices else ("1",)
            )

            # Build product of indexed operands
            term_parts = [
                f"{oname}[{', '.join(sub)}]"
                for oname, sub in zip(op_names, in_subs, strict=True)
            ]
            prod_expr = " * ".join(term_parts)

            def _dom_for_einsum_idx(ch: str, in_scope: dict[str, str]) -> str:
                dim = idx_to_dim[ch]
                # Prefer axis 0 of any operand or out
                if out_indices and idx_to_dim[out_indices[0]] == dim:
                    return f"{out_name}.dom"
                for oname, sh in array_shapes.items():
                    if sh and sh[0] == dim:
                        return f"{oname}.dom"
                for oname, sh in array_shapes.items():
                    for ax_i in range(1, len(sh)):
                        if sh[ax_i] == dim:
                            prefix = []
                            ok = True
                            for p_ax in range(ax_i):
                                match_v = next(
                                    (v for v, d in in_scope.items() if d == sh[p_ax]),
                                    None,
                                )
                                if match_v is None:
                                    ok = False
                                    break
                                prefix.append(match_v)
                            if ok:
                                return f"{oname}.dom[{', '.join(prefix)}]"
                return f"Fin[{dim}]"

            body_lines: list[str] = []
            in_scope: dict[str, str] = {}
            lvl = 1
            for ax_i, ch in enumerate(out_indices):
                if ax_i == 0:
                    dom_s = f"{out_name}.dom"
                else:
                    dom_s = f"{out_name}.dom[{', '.join(out_indices[:ax_i])}]"
                body_lines.append(f"{'    ' * lvl}for {ch} in {dom_s}:")
                in_scope[ch] = idx_to_dim[ch]
                lvl += 1

            lhs = (
                f"{out_name}[{', '.join(out_indices)}]"
                if out_indices
                else f"{out_name}[0]"
            )
            if red_indices:
                loopty_imports.add("reduce_sum")
                clauses = []
                red_scope = dict(in_scope)
                for rch in red_indices:
                    rdom = _dom_for_einsum_idx(rch, red_scope)
                    clauses.append(f"for {rch} in {rdom}")
                    red_scope[rch] = idx_to_dim[rch]
                rhs = f"reduce_sum({prod_expr} {' '.join(clauses)})"
            else:
                rhs = prod_expr
            body_lines.append(f"{'    ' * lvl}{lhs} = {rhs}")
            return _build_draft(array_shapes, out_shape, body_lines, explicit_scalars)

    # ---- Specializer 2: Matrix multiply (`A @ B`, matmul, dot, outer) ----
    if not assigns:
        mm_pair: tuple[str, str, str] | None = None
        if (
            isinstance(ret_expr, ast.BinOp)
            and isinstance(ret_expr.op, ast.MatMult)
            and isinstance(ret_expr.left, ast.Name)
            and isinstance(ret_expr.right, ast.Name)
        ):
            mm_pair = ("matmul", ret_expr.left.id, ret_expr.right.id)
        elif (
            isinstance(ret_expr, ast.Call)
            and _attr_tail(ret_expr.func) in ("matmul", "dot", "outer")
            and len(ret_expr.args) == 2
            and isinstance(ret_expr.args[0], ast.Name)
            and isinstance(ret_expr.args[1], ast.Name)
        ):
            mm_pair = (
                _attr_tail(ret_expr.func) or "matmul",
                ret_expr.args[0].id,
                ret_expr.args[1].id,
            )

        if mm_pair is not None:
            kind_mm, lhs_n, rhs_n = mm_pair
            if kind_mm == "outer":
                sh_a = (
                    tuple(str(d) for d in shapes[lhs_n])
                    if shapes and lhs_n in shapes
                    else ("m",)
                )
                sh_b = (
                    tuple(str(d) for d in shapes[rhs_n])
                    if shapes and rhs_n in shapes
                    else ("n",)
                )
                body_lines = [
                    f"    for i in {out_name}.dom:",
                    f"        for j in {out_name}.dom[i]:",
                    f"            {out_name}[i, j] = {lhs_n}[i] * {rhs_n}[j]",
                ]
                return _build_draft(
                    {lhs_n: sh_a, rhs_n: sh_b},
                    (sh_a[0], sh_b[0]),
                    body_lines,
                    {p for p in param_names if p not in (lhs_n, rhs_n)},
                )
            # Determine ranks from shapes or default 2D x 2D GEMM
            rank_a = len(shapes[lhs_n]) if shapes and lhs_n in shapes else 2
            rank_b = len(shapes[rhs_n]) if shapes and rhs_n in shapes else 2
            loopty_imports.add("reduce_sum")
            if rank_a == 2 and rank_b == 2:
                sh_a = (
                    tuple(str(d) for d in shapes[lhs_n])
                    if shapes and lhs_n in shapes
                    else ("m", "k")
                )
                sh_b = (
                    tuple(str(d) for d in shapes[rhs_n])
                    if shapes and rhs_n in shapes
                    else (sh_a[1], "n")
                )
                body_lines = [
                    f"    for i in {out_name}.dom:",
                    f"        for j in {out_name}.dom[i]:",
                    f"            {out_name}[i, j] = reduce_sum("
                    f"{lhs_n}[i, t] * {rhs_n}[t, j] for t in {rhs_n}.dom)",
                ]
                return _build_draft(
                    {lhs_n: sh_a, rhs_n: sh_b},
                    (sh_a[0], sh_b[1]),
                    body_lines,
                    {p for p in param_names if p not in (lhs_n, rhs_n)},
                )
            if rank_a == 2 and rank_b == 1:
                sh_a = (
                    tuple(str(d) for d in shapes[lhs_n])
                    if shapes and lhs_n in shapes
                    else ("m", "k")
                )
                sh_b = (
                    tuple(str(d) for d in shapes[rhs_n])
                    if shapes and rhs_n in shapes
                    else (sh_a[1],)
                )
                body_lines = [
                    f"    for i in {out_name}.dom:",
                    f"        {out_name}[i] = reduce_sum("
                    f"{lhs_n}[i, t] * {rhs_n}[t] for t in {rhs_n}.dom)",
                ]
                return _build_draft(
                    {lhs_n: sh_a, rhs_n: sh_b},
                    (sh_a[0],),
                    body_lines,
                    {p for p in param_names if p not in (lhs_n, rhs_n)},
                )

    # ---- Specializer 3: `scipy.special.softmax(x, axis=-1)` ----
    if (
        not assigns
        and isinstance(ret_expr, ast.Call)
        and _attr_tail(ret_expr.func) == "softmax"
        and len(ret_expr.args) == 1
        and isinstance(ret_expr.args[0], ast.Name)
    ):
        x_name = ret_expr.args[0].id
        sh_x = (
            tuple(str(d) for d in shapes[x_name])
            if shapes and x_name in shapes
            else ("m", "n")
        )
        loopty_imports.update({"reduce_max", "reduce_sum"})
        math_imports.add("exp")
        if len(sh_x) == 2:
            m_line = f"reduce_max({x_name}[i, t_m] for t_m in {x_name}.dom[i])"
            s_line = (
                f"reduce_sum(exp({x_name}[i, t_s] - m_val) for t_s in {x_name}.dom[i])"
            )
            body_lines = [
                f"    for i in {out_name}.dom:",
                f"        if {x_name}.dom[i].size > 0:",
                f"            m_val = {m_line}",
                f"            s_val = {s_line}",
                f"            for j in {out_name}.dom[i]:",
                f"                {out_name}[i, j] = "
                f"exp({x_name}[i, j] - m_val) / s_val",
            ]
            return _build_draft(
                {x_name: sh_x},
                sh_x,
                body_lines,
                {p for p in param_names if p != x_name},
            )

    # ---- Specializer 4: 1D / 2D Slice Stencils ----
    stencil_map = _extract_stencil_slices(ret_expr, param_set) if not assigns else {}
    if stencil_map:
        # Check all sliced arrays have consistent rank & total halo width per axis
        first_arr = next(iter(stencil_map))
        rank = len(stencil_map[first_arr][0])
        out_dims = tuple(["n", "m", "p"][:rank])
        idx_vars = ["i", "j", "k"][:rank]
        array_shapes: dict[str, tuple[str, ...]] = {}
        for aname, sl_list in stencil_map.items():
            dims: list[str] = []
            for ax_i in range(rank):
                # Halo width for slice (lo, hi) is lo + (-hi)
                halos = {sl[ax_i][0] - sl[ax_i][1] for sl in sl_list}
                halo = max(halos)
                dims.append(
                    f"{out_dims[ax_i]} + {halo}" if halo > 0 else out_dims[ax_i]
                )
            array_shapes[aname] = tuple(dims)

        # Rewrite each slice subscript `u[lo:hi, ...]` into `u[i + lo, j + lo2]`
        class _StencilRewriter(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                if isinstance(node.value, ast.Name) and node.value.id in stencil_map:
                    elts = (
                        list(node.slice.elts)
                        if isinstance(node.slice, ast.Tuple)
                        else [node.slice]
                    )
                    new_idx: list[ast.expr] = []
                    for ax_i, e in enumerate(elts):
                        assert isinstance(e, ast.Slice)
                        lo = _eval_int_ast(e.lower) or 0
                        ivar: ast.expr = ast.Name(id=idx_vars[ax_i], ctx=ast.Load())
                        if lo != 0:
                            ivar = ast.BinOp(
                                left=ivar,
                                op=ast.Add(),
                                right=ast.Constant(value=lo),
                            )
                        new_idx.append(ivar)
                    new_sl: ast.expr = (
                        ast.Tuple(elts=new_idx, ctx=ast.Load())
                        if len(new_idx) > 1
                        else new_idx[0]
                    )
                    return ast.Subscript(value=node.value, slice=new_sl, ctx=ast.Load())
                return self.generic_visit(node)

        rewritten = _StencilRewriter().visit(
            ast.parse(ast.unparse(ret_expr), mode="eval").body
        )
        rhs_s = _emit_ast_expr(rewritten, math_imports=math_imports, warnings=warnings)
        explicit_scalars = {p for p in param_names if p not in array_shapes}
        body_lines = []
        lvl = 1
        for ax_i, iv in enumerate(idx_vars):
            dom_s = (
                f"{out_name}.dom"
                if ax_i == 0
                else f"{out_name}.dom[{', '.join(idx_vars[:ax_i])}]"
            )
            body_lines.append(f"{'    ' * lvl}for {iv} in {dom_s}:")
            lvl += 1
        body_lines.append(f"{'    ' * lvl}{out_name}[{', '.join(idx_vars)}] = {rhs_s}")
        return _build_draft(array_shapes, out_dims, body_lines, explicit_scalars)

    # ---- Specializer 5: Axis reductions (`np.sum`, `np.max`, `np.min`, `np.mean`) ----
    def _match_reduction_call(
        node: ast.AST,
    ) -> tuple[str, ast.AST, int | None, bool] | None:
        if not isinstance(node, ast.Call):
            return None
        tail = _attr_tail(node.func)
        if tail not in ("sum", "max", "amax", "min", "amin", "mean"):
            return None
        # Method call `x.sum(axis=1)` vs module call `np.sum(x, axis=1)`
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in param_set
        ):
            target_expr: ast.AST = node.func.value
            axis = _get_kw_int(node, "axis")
            if axis is None and node.args:
                axis = _eval_int_ast(node.args[0])
        elif node.args:
            target_expr = node.args[0]
            axis = _get_kw_int(node, "axis")
            if axis is None and len(node.args) >= 2:
                axis = _eval_int_ast(node.args[1])
        else:
            return None
        keepdims = _get_kw_bool(node, "keepdims")
        norm_op = {"amax": "max", "amin": "min"}.get(tail, tail)
        return norm_op, target_expr, axis, keepdims

    red_match = _match_reduction_call(ret_expr) if not assigns else None
    if red_match is not None and isinstance(red_match[1], ast.Name):
        rop, target_node, axis, keepdims = red_match
        arr_n = target_node.id
        if shapes and arr_n in shapes:
            sh = tuple(str(d) for d in shapes[arr_n])
        elif axis is not None:
            sh = ("m", "n")
        else:
            sh = ("n",)
        rank = len(sh)
        explicit_scalars = {p for p in param_names if p != arr_n}

        if axis is None:
            # Full reduction -> 1-element output out[0]
            idx_vars = ["i", "j", "k"][:rank]
            clauses = [
                f"for {iv} in {arr_n}.dom"
                if ax_i == 0
                else f"for {iv} in {arr_n}.dom[{', '.join(idx_vars[:ax_i])}]"
                for ax_i, iv in enumerate(idx_vars)
            ]
            op_fn = {
                "sum": "reduce_sum",
                "max": "reduce_max",
                "min": "reduce_min",
                "mean": "reduce_sum",
            }[rop]
            loopty_imports.add(op_fn)
            call_s = f"{op_fn}({arr_n}[{', '.join(idx_vars)}] {' '.join(clauses)})"
            if rop == "mean":
                size_expr = " * ".join(
                    f"{arr_n}.dom.size" if ax_i == 0 else f"{arr_n}.dom[0].size"
                    for ax_i in range(rank)
                )
                body_lines = [
                    f"    if {arr_n}.dom.size > 0:",
                    f"        {out_name}[0] = {call_s} / ({size_expr})",
                ]
            elif rop in ("max", "min"):
                body_lines = [
                    f"    if {arr_n}.dom.size > 0:",
                    f"        {out_name}[0] = {call_s}",
                ]
            else:
                body_lines = [f"    {out_name}[0] = {call_s}"]
            return _build_draft({arr_n: sh}, ("1",), body_lines, explicit_scalars)

        # Normalize negative axis
        eff_ax = axis if axis >= 0 else rank + axis
        if rank == 2 and eff_ax in (0, 1):
            op_fn = {
                "sum": "reduce_sum",
                "max": "reduce_max",
                "min": "reduce_min",
                "mean": "reduce_sum",
            }[rop]
            loopty_imports.add(op_fn)
            if eff_ax == 1:
                out_sh = (sh[0], "1") if keepdims else (sh[0],)
                lhs = f"{out_name}[i, 0]" if keepdims else f"{out_name}[i]"
                red_s = f"{op_fn}({arr_n}[i, j] for j in {arr_n}.dom[i])"
                if rop == "mean":
                    body_lines = [
                        f"    for i in {out_name}.dom:",
                        f"        if {arr_n}.dom[i].size > 0:",
                        f"            {lhs} = {red_s} / {arr_n}.dom[i].size",
                    ]
                elif rop in ("max", "min"):
                    body_lines = [
                        f"    for i in {out_name}.dom:",
                        f"        if {arr_n}.dom[i].size > 0:",
                        f"            {lhs} = {red_s}",
                    ]
                else:
                    body_lines = [
                        f"    for i in {out_name}.dom:",
                        f"        {lhs} = {red_s}",
                    ]
            else:
                out_sh = ("1", sh[1]) if keepdims else (sh[1],)
                lhs = f"{out_name}[0, j]" if keepdims else f"{out_name}[j]"
                red_s = f"{op_fn}({arr_n}[i, j] for i in {arr_n}.dom)"
                outer_dom = f"{out_name}.dom[0]" if keepdims else f"{out_name}.dom"
                if rop == "mean":
                    body_lines = [
                        f"    for j in {outer_dom}:",
                        f"        if {arr_n}.dom.size > 0:",
                        f"            {lhs} = {red_s} / {arr_n}.dom.size",
                    ]
                elif rop in ("max", "min"):
                    body_lines = [
                        f"    for j in {outer_dom}:",
                        f"        if {arr_n}.dom.size > 0:",
                        f"            {lhs} = {red_s}",
                    ]
                else:
                    body_lines = [
                        f"    for j in {outer_dom}:",
                        f"        {lhs} = {red_s}",
                    ]
            return _build_draft({arr_n: sh}, out_sh, body_lines, explicit_scalars)

    # ---- General Path: Elementwise + Fused Row-Reductions (softmax, axpy, expit) ----
    # Determine output rank from explicit `shapes` or `keepdims=True` axis reductions
    has_row_keepdims = any(
        _match_reduction_call(rhs) is not None and _match_reduction_call(rhs)[3]  # type: ignore[index]
        for _, rhs in assigns
    )
    if shapes:
        max_rank = max((len(v) for v in shapes.values()), default=1)
        out_rank = max(1, max_rank)
    elif has_row_keepdims:
        out_rank = 2
    else:
        out_rank = 1

    default_out_shape = ("n",) if out_rank == 1 else tuple(["m", "n", "p"][:out_rank])
    out_shape = default_out_shape
    if shapes:
        for sh in shapes.values():
            if len(sh) == out_rank:
                out_shape = tuple(str(d) for d in sh)
                break

    array_shapes = {}
    explicit_scalars: set[str] = set()
    for pname in param_names:
        if shapes and pname in shapes:
            if len(shapes[pname]) == 0:
                explicit_scalars.add(pname)
            else:
                array_shapes[pname] = tuple(str(d) for d in shapes[pname])
        elif pname in scalar_params:
            explicit_scalars.add(pname)
        else:
            array_shapes[pname] = out_shape

    idx_vars = ["i", "j", "k"][:out_rank]

    # Map every array parameter to its indexed expression `x[i]` / `A[i, j]`
    def _index_for_param(pname: str, cur_idx: Sequence[str]) -> str:
        if pname in explicit_scalars:
            return pname
        sh = array_shapes[pname]
        if len(sh) == len(cur_idx):
            return f"{pname}[{', '.join(cur_idx)}]"
        if len(sh) == 1:
            # Broadcast 1D along matching axis
            for ax_i, od in enumerate(out_shape):
                if od == sh[0]:
                    return f"{pname}[{cur_idx[ax_i]}]"
            return f"{pname}[{cur_idx[-1]}]"
        return f"{pname}[{', '.join(cur_idx[: len(sh)])}]"

    # Lower intermediate assignments (row-reductions and elementwise locals)
    row_scalars: dict[str, str] = {}  # local_var -> emitted line inside outer `i` loop
    elem_locals: dict[
        str, str
    ] = {}  # local_var -> inlined expression in terms of cur_idx
    need_row_nonempty = False

    def _emit_vec_expr(node: ast.AST, cur_idx: Sequence[str]) -> str:
        subs = {p: _index_for_param(p, cur_idx) for p in param_names}
        for lv, lexpr in elem_locals.items():
            # Re-evaluate AST? Store AST instead of str!
            subs[lv] = lexpr
        for rv in row_scalars:
            subs[rv] = rv
        return _emit_ast_expr(
            node, math_imports=math_imports, warnings=warnings, var_subst=subs
        )

    elem_local_asts: dict[str, ast.AST] = {}

    def _emit_vec_expr_ast(node: ast.AST, cur_idx: Sequence[str]) -> str:
        # Inline elementwise locals with the current index variables
        class _Inliner(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if n.id in elem_local_asts:
                    return self.visit(
                        ast.parse(ast.unparse(elem_local_asts[n.id]), mode="eval").body
                    )
                return n

        inlined = _Inliner().visit(ast.parse(ast.unparse(node), mode="eval").body)
        subs = {p: _index_for_param(p, cur_idx) for p in param_names}
        for rv in row_scalars:
            subs[rv] = rv
        return _emit_ast_expr(
            inlined, math_imports=math_imports, warnings=warnings, var_subst=subs
        )

    row_scalar_lines: list[str] = []
    red_counter = 0

    def _hoist_row_reduction(lname: str, rop: str, target_ast: ast.AST) -> str:
        nonlocal need_row_nonempty, red_counter
        op_fn = {
            "sum": "reduce_sum",
            "max": "reduce_max",
            "min": "reduce_min",
            "mean": "reduce_sum",
        }[rop]
        loopty_imports.add(op_fn)
        if rop in ("max", "min", "mean"):
            need_row_nonempty = True
        r_var = f"t_r{red_counter}"
        red_counter += 1
        inner_expr = _emit_vec_expr_ast(target_ast, ("i", r_var))
        red_s = f"{op_fn}({inner_expr} for {r_var} in {out_name}.dom[i])"
        if rop == "mean":
            red_s = f"({red_s}) / {out_name}.dom[i].size"
        row_scalars[lname] = red_s
        row_scalar_lines.append(f"{lname} = {red_s}")
        return lname

    for lname, rhs_node in assigns:
        rm = _match_reduction_call(rhs_node)
        if rm is not None and out_rank == 2:
            rop, target_ast, axis, _kd = rm
            if axis in (1, -1):
                _hoist_row_reduction(lname, rop, target_ast)
                continue
        elem_local_asts[lname] = rhs_node

    # Also hoist inline axis=1/-1 reductions inside ret_expr (e.g. softmax denom)
    if out_rank == 2:

        class _RetReductionHoister(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                rm_in = _match_reduction_call(node)
                if rm_in is not None:
                    rop, target_ast, axis, _kd = rm_in
                    if axis in (1, -1):
                        tmp_name = f"_row_red_{red_counter}"
                        _hoist_row_reduction(tmp_name, rop, target_ast)
                        return ast.Name(id=tmp_name, ctx=ast.Load())
                return self.generic_visit(node)

        ret_expr = _RetReductionHoister().visit(
            ast.parse(ast.unparse(ret_expr), mode="eval").body
        )

    final_rhs = _emit_vec_expr_ast(ret_expr, idx_vars)

    body_lines = []
    if out_rank == 1:
        body_lines.append(f"    for i in {out_name}.dom:")
        body_lines.append(f"        {out_name}[i] = {final_rhs}")
    elif out_rank == 2:
        body_lines.append(f"    for i in {out_name}.dom:")
        lvl = 2
        if need_row_nonempty:
            body_lines.append(f"        if {out_name}.dom[i].size > 0:")
            lvl = 3
        for rline in row_scalar_lines:
            body_lines.append(f"{'    ' * lvl}{rline}")
        body_lines.append(f"{'    ' * lvl}for j in {out_name}.dom[i]:")
        body_lines.append(f"{'    ' * (lvl + 1)}{out_name}[i, j] = {final_rhs}")
    else:
        lvl = 1
        for ax_i, iv in enumerate(idx_vars):
            dom_s = (
                f"{out_name}.dom"
                if ax_i == 0
                else f"{out_name}.dom[{', '.join(idx_vars[:ax_i])}]"
            )
            body_lines.append(f"{'    ' * lvl}for {iv} in {dom_s}:")
            lvl += 1
        body_lines.append(
            f"{'    ' * lvl}{out_name}[{', '.join(idx_vars)}] = {final_rhs}"
        )

    return _build_draft(array_shapes, out_shape, body_lines, explicit_scalars)


# }}}


# {{{ Public Frontend Entrypoints


def _extract_python_source(
    fn_or_src: Callable[..., Any] | str,
) -> tuple[str, str | None]:
    if isinstance(fn_or_src, str):
        return textwrap.dedent(fn_or_src), None
    if callable(fn_or_src):
        src = textwrap.dedent(inspect.getsource(fn_or_src))
        return src, getattr(fn_or_src, "__name__", None)
    raise TypeError(
        f"Expected a Python source string or callable, got {type(fn_or_src).__name__}"
    )


def _find_function_def(
    tree: ast.Module,
    kernel_name: str | None,
    warnings: list[str],
) -> ast.FunctionDef:
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        raise ValueError("No Python function definition (`def ...`) found in source")
    if kernel_name is not None:
        for fn in funcs:
            if fn.name == kernel_name:
                return fn
        avail = ", ".join(f.name for f in funcs)
        raise ValueError(
            f"Function {kernel_name!r} not found in source (available: {avail})"
        )
    if len(funcs) > 1:
        warnings.append(
            f"Multiple functions found ({', '.join(f.name for f in funcs)}); "
            f"lifted first function {funcs[0].name!r}."
        )
    return funcs[0]


def _has_loop_or_cuda_body(fn_node: ast.FunctionDef) -> bool:
    for dec in fn_node.decorator_list:
        if "cuda.jit" in ast.unparse(dec):
            return True
    for node in ast.walk(fn_node):
        if isinstance(node, ast.For):
            return True
        if isinstance(node, ast.Call) and _is_cuda_grid_call(node) is not None:
            return True
    return False


def _lift_python_frontend(
    fn_or_src: Callable[..., Any] | str,
    *,
    source_kind: SourceKind,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
    is_cython: bool = False,
) -> MigrationDraft:
    warnings: list[str] = []
    raw_src, inferred_name = _extract_python_source(fn_or_src)
    cython_info: dict[str, _CythonParamInfo] = {}
    used_prange = False
    if is_cython:
        py_src, cython_info, used_prange = _preprocess_cython(raw_src, warnings)
    else:
        py_src = raw_src

    tree = ast.parse(py_src)
    fn_node = _find_function_def(tree, kernel_name or inferred_name, warnings)
    kname = _safe_ident(kernel_name or fn_node.name)

    if _has_loop_or_cuda_body(fn_node) or is_cython:
        return _lift_loop_function(
            fn_node,
            source_kind=source_kind,
            kname=kname,
            shapes=shapes,
            dtype=dtype,
            cython_info=cython_info,
            used_prange=used_prange,
            warnings=warnings,
        )
    return _lift_array_function(
        fn_node,
        source_kind=source_kind,
        kname=kname,
        shapes=shapes,
        dtype=dtype,
        warnings=warnings,
    )


def from_numpy(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a NumPy function or source string into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="numpy",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_scipy(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a SciPy function or source string into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="scipy",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_jax(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a JAX ``@jit`` / ``jnp.*`` function into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="jax",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_numba(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a Numba ``@njit`` / ``@cuda.jit`` kernel into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="numba",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_cython(
    src: str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a Cython ``.pyx`` / ``.pxd`` kernel into Loopty."""
    return _lift_python_frontend(
        src,
        source_kind="cython",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
        is_cython=True,
    )


# }}}
