"""Shared stdlib-only helpers for :mod:`loopty.migrate` lifters and verifiers.

All heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``pymbolic``,
``pyopencl``, ``scipy``) are intentionally absent here so every migrate module
keeps zero eager startup cost.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from loopty.migrate.types import MigrationDraft, SourceKind

# {{{ Math function, scalar-hint, and dtype tables

_IDENTITY_MATH = (
    "abs sqrt sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh asinh "
    "exp exp2 expm1 log log2 log10 log1p floor ceil rint erf erfc hypot "
    "fmax fmin pow real imag conj isfinite"
).split()

_BASE_MATH: dict[str, str] = {
    **{k: k for k in _IDENTITY_MATH},
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "atan2": "arctan2",
    "fabs": "abs",
}

_C_FLOAT_SRCS = (
    "sqrt sin cos tan asin acos atan atan2 sinh cosh tanh exp exp2 log log2 "
    "log10 fabs floor ceil erf erfc hypot fmax fmin pow"
).split()
_C_FLOAT_VARIANTS = {f"{k}f": _BASE_MATH[k] for k in _C_FLOAT_SRCS}

C_MATH_FUNCS: dict[str, str] = {
    **{k: _BASE_MATH[k] for k in (*_C_FLOAT_SRCS, "expm1", "log1p", "abs", "rint")},
    **_C_FLOAT_VARIANTS,
}
LOOPY_MATH_FUNCS: dict[str, str] = {
    **_BASE_MATH,
    **_C_FLOAT_VARIANTS,
    "max": "fmax",
    "min": "fmin",
}
PY_MATH_FUNCS: dict[str, str] = {
    **_BASE_MATH,
    "maximum": "fmax",
    "max": "fmax",
    "minimum": "fmin",
    "min": "fmin",
    "power": "pow",
    "where": "where",
    "jv": "bessel_j",
    "yv": "bessel_y",
}
JULIA_MATH_FUNCS: dict[str, str] = {
    **_BASE_MATH,
    "max": "fmax",
    "min": "fmin",
    "ifelse": "where",
}

REDUCTION_OP_TO_LOOPTY: dict[str, str] = {
    "sum": "reduce_sum",
    "max": "reduce_max",
    "min": "reduce_min",
    "mean": "reduce_sum",
}

PY_SCALAR_HINT_NAMES: frozenset[str] = frozenset(
    (
        "a alpha b beta c coeff const delta dt dx dy dz eps epsilon factor "
        "gamma h inv_dt k_const lam lambda_ lr mu nu omega s scale shift "
        "sigma step tau theta val weight"
    ).split()
)
JULIA_SCALAR_HINT_NAMES: frozenset[str] = frozenset(
    "a alpha b beta c dt dx dy eps gamma h s scale sigma val".split()
)


def _expand_aliases(groups: Mapping[str, str]) -> dict[str, str]:
    return {
        tok: canon for canon, names in groups.items() for tok in names.split(",")
    }


_BUILTIN_LOOPTY_DTYPES: dict[str, str] = {
    "float64": "Real",
    "complex128": "Complex",
    "int64": "Int",
    "bool": "Bool",
}
_NP_CANONICAL_DTYPES = frozenset(
    "float32 float16 complex64 int32 int16 int8 uint64 uint32 uint16 uint8".split()
)
CANONICAL_DTYPE_TO_LOOPTY: dict[str, tuple[str, bool, str | None]] = {
    **{k: (v, False, v) for k, v in _BUILTIN_LOOPTY_DTYPES.items()},
    **{k: (f"np.{k}", True, None) for k in _NP_CANONICAL_DTYPES},
}

C_TYPE_TO_CANONICAL: dict[str, str] = _expand_aliases(
    {
        "float64": "double",
        "float32": "float",
        "float16": "half",
        "int32": "int,int32_t,signed int",
        "uint32": "unsigned int,uint,uint32_t",
        "int64": "long,long int,long long,int64_t,ssize_t,ptrdiff_t,size_t",
        "uint64": "unsigned long,unsigned long long,uint64_t",
        "int16": "short,int16_t",
        "int8": "char,signed char,int8_t",
        "uint8": "unsigned char,uchar,uint8_t",
        "bool": "bool",
    }
)
C_INT_TYPES: frozenset[str] = frozenset(
    k
    for k, v in C_TYPE_TO_CANONICAL.items()
    if v in ("int32", "uint32", "int64", "uint64", "int16")
)
CYTHON_TYPE_TO_CANONICAL: dict[str, str] = {
    **C_TYPE_TO_CANONICAL,
    **_expand_aliases(
        {
            "float64": "np.float64_t,float64_t",
            "float32": "np.float32_t,float32_t",
            "int32": "np.int32_t",
            "int64": "Py_ssize_t,np.int64_t",
            "complex128": "double complex,complex128_t",
            "complex64": "float complex",
            "bool": "bint",
        }
    ),
}
JULIA_TYPE_TO_CANONICAL: dict[str, str] = _expand_aliases(
    {
        "float64": "Float64,Real",
        "float32": "Float32",
        "float16": "Float16",
        "int64": "Int64,Int",
        "int32": "Int32",
        "uint32": "UInt32",
        "uint64": "UInt64",
        "complex128": "ComplexF64,Complex{Float64}",
        "complex64": "ComplexF32,Complex{Float32}",
        "bool": "Bool",
    }
)
_PY_DTYPE_ALIASES: dict[str, str] = _expand_aliases(
    {
        "float64": "real,float,double",
        "float32": "f32",
        "float16": "f16",
        "complex128": "complex",
        "int64": "int",
        "bool": "bool_",
    }
)


def resolve_loopty_dtype(
    dtype: Any,
    *,
    need_numpy: set[bool],
    loopty_imports: set[str],
    aliases: Mapping[str, str] | None = None,
) -> str:
    """Resolve a C/Julia/Cython/NumPy/Loopy dtype into a Loopty type token."""
    canonical: str | None = None
    fallback_np_name: str | None = None

    if dtype is None:
        canonical = "float64"
    elif isinstance(dtype, str):
        raw = dtype.strip()
        if aliases and raw in aliases:
            canonical = aliases[raw]
        else:
            key = raw.lower().removeprefix("np.")
            canonical = _PY_DTYPE_ALIASES.get(key, key)
    else:
        obj = getattr(dtype, "numpy_dtype", dtype)
        raw_name = getattr(obj, "name", None) or getattr(obj, "__name__", None)
        if raw_name is not None:
            key = str(raw_name).lower()
            canonical = _PY_DTYPE_ALIASES.get(key, key)
            if canonical not in CANONICAL_DTYPE_TO_LOOPTY and hasattr(obj, "name"):
                fallback_np_name = str(obj.name)

    spec = CANONICAL_DTYPE_TO_LOOPTY.get(canonical or "float64")
    if spec is None:
        if fallback_np_name:
            need_numpy.add(True)
            return f"np.{fallback_np_name}"
        spec = CANONICAL_DTYPE_TO_LOOPTY["float64"]

    lt_type, needs_np, lt_imp = spec
    if needs_np:
        need_numpy.add(True)
    if lt_imp:
        loopty_imports.add(lt_imp)
    return lt_type


# }}}


# {{{ Identifier, delimiter, call-rewriting, and selection helpers


def safe_ident(name: str, *, strip_bang: bool = False) -> str:
    """Return a valid Python identifier derived from ``name``."""
    raw = name.rstrip("!") if strip_bang else name
    clean = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    if not clean or clean[0].isdigit() or keyword.iskeyword(clean):
        clean = f"k_{clean}"
    return clean


def skip_quoted_literal(text: str, start: int) -> int:
    """Given ``text[start]`` in ``('"', "'")``, return index past closing quote."""
    quote = text[start]
    i, n = start + 1, len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == quote:
            return i + 1
        i += 1
    return n


def find_matching_delim(
    text: str,
    open_idx: int,
    open_ch: str,
    close_ch: str,
    *,
    skip_quotes: bool = False,
) -> int:
    """Return index of ``close_ch`` matching ``open_ch`` at ``open_idx``."""
    depth, i, n = 0, open_idx, len(text)
    while i < n:
        ch = text[i]
        if skip_quotes and ch in ('"', "'"):
            i = skip_quoted_literal(text, i)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unbalanced {open_ch!r} in source")


def split_top_level(
    text: str,
    sep: str = ",",
    *,
    openers: str = "([{",
    closers: str = ")]}",
) -> list[str]:
    """Split ``text`` on top-level occurrences of ``sep`` outside delimiters."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in openers:
            depth += 1
            buf.append(ch)
        elif ch in closers:
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if tail := "".join(buf).strip():
        parts.append(tail)
    return parts


def rewrite_func_calls(
    expr: str,
    math_map: Mapping[str, str],
    math_imports: set[str],
    *,
    special: Callable[[str, list[str]], str | None] | None = None,
) -> str:
    """Recursively map function calls in ``expr`` using ``math_map``."""
    out: list[str] = []
    i, n = 0, len(expr)
    while i < n:
        m = re.match(r"([A-Za-z_]\w*)\s*\(", expr[i:])
        if not m:
            out.append(expr[i])
            i += 1
            continue
        fname = m.group(1)
        pstart = i + m.end() - 1
        try:
            j = find_matching_delim(expr, pstart, "(", ")")
        except ValueError:
            j = n
        args = [
            rewrite_func_calls(a, math_map, math_imports, special=special)
            for a in split_top_level(expr[pstart + 1 : j])
        ]
        if special is not None and (custom := special(fname, args)) is not None:
            out.append(custom)
        elif fname in math_map:
            mapped = math_map[fname]
            if mapped != "abs":
                math_imports.add(mapped)
            out.append(f"{mapped}({', '.join(args)})")
        else:
            out.append(f"{fname}({', '.join(args)})")
        i = j + 1
    return "".join(out)


def select_named_item[T](
    items: Sequence[T],
    kernel_name: str | None,
    *,
    get_name: Callable[[T], str],
    kind_label: str,
    warnings: list[str],
    match_safe: bool = False,
) -> T:
    """Select one item by optional name or default to the first with a warning."""
    if kernel_name is not None:
        target_safe = safe_ident(kernel_name, strip_bang=True)
        for item in items:
            name = get_name(item)
            if name == kernel_name or (
                match_safe and safe_ident(name, strip_bang=True) == target_safe
            ):
                return item
        avail = ", ".join(get_name(it) for it in items)
        raise ValueError(
            f"{kind_label} {kernel_name!r} not found (available: {avail})"
        )
    if len(items) > 1:
        names = ", ".join(get_name(it) for it in items)
        warnings.append(
            f"Multiple {kind_label.lower()}s found ({names}); "
            f"lifted first {kind_label.lower()} {get_name(items[0])!r}."
        )
    return items[0]


# }}}


# {{{ Symbolic dimension unifier and domain-expression selection


class DimUnifier:
    """Union-find unifying synthetic ``arr_d0`` axis tokens with size names."""

    _DEFAULT_DIMS = ("n", "m", "k", "p", "q", "r")

    def __init__(self, reserved_names: set[str], array_names: set[str]) -> None:
        self._parent: dict[str, str] = {}
        self._rep_to_clean: dict[str, str] = {}
        self._reserved = reserved_names
        self._array_names = array_names
        self._counter = 0

    def find(self, x: str) -> str:
        p = self._parent
        while p.get(x, x) != x:
            p[x] = p.get(p[x], p[x])
            x = p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        a_syn, b_syn = "_d" in ra, "_d" in rb
        if a_syn and not b_syn:
            self._parent[ra] = rb
        elif b_syn and not a_syn:
            self._parent[rb] = ra
        elif len(ra) <= len(rb):
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb

    def clean_dim(self, tok: str) -> str:
        rep = self.find(tok)
        if rep in self._rep_to_clean:
            return self._rep_to_clean[rep]
        if rep.isdigit() or (
            "_d" not in rep and rep.isidentifier() and rep not in self._array_names
        ):
            self._rep_to_clean[rep] = rep
            return rep
        while True:
            cand = (
                self._DEFAULT_DIMS[self._counter]
                if self._counter < len(self._DEFAULT_DIMS)
                else f"n{self._counter}"
            )
            self._counter += 1
            if cand not in self._reserved and cand not in self._rep_to_clean.values():
                self._rep_to_clean[rep] = cand
                return cand


def unify_array_shapes(
    param_names: Sequence[str],
    array_ranks: Mapping[str, int],
    size_aliases: Mapping[str, tuple[str, int]],
    array_axis_vars: Mapping[tuple[str, int], set[str]],
    var_bounds: Mapping[str, str],
    *,
    explicit_shapes: Mapping[str, Sequence[str | int]] | None = None,
) -> tuple[dict[str, tuple[str, ...]], set[str], dict[str, str], DimUnifier]:
    """Unify symbolic array dimensions and loop bounds across a lifted kernel."""
    unifier = DimUnifier(set(param_names), set(array_ranks))
    for alias_v, (aname, ax_i) in size_aliases.items():
        unifier.union(alias_v, f"{aname}_d{ax_i}")
    for (aname, ax_i), vset in array_axis_vars.items():
        for v in vset:
            if v in var_bounds:
                unifier.union(f"{aname}_d{ax_i}", var_bounds[v])

    array_shapes: dict[str, tuple[str, ...]] = {}
    shape_sizes: set[str] = set()
    for pname in param_names:
        if explicit_shapes and pname in explicit_shapes and explicit_shapes[pname]:
            sh = tuple(str(d) for d in explicit_shapes[pname])
        elif (rank := array_ranks.get(pname, 0)) > 0:
            sh = tuple(unifier.clean_dim(f"{pname}_d{ax}") for ax in range(rank))
        else:
            continue
        array_shapes[pname] = sh
        shape_sizes.update(d for d in sh if d.isidentifier())

    resolved_bounds = {v: unifier.clean_dim(b) for v, b in var_bounds.items()}
    return array_shapes, shape_sizes, resolved_bounds, unifier


def pick_domain_expr(
    dim_val: Any,
    array_shapes: Mapping[str, tuple[Any, ...]],
    written_arrays: set[str],
    in_scope: Mapping[str, Any],
    *,
    scalar_params: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, bool]:
    """Choose ``(dom_expr, matched)`` for ``dim_val`` across ``array_shapes``."""
    if dim_val is None:
        return "Fin[n]", False
    ordered = sorted(
        array_shapes.items(),
        key=lambda kv: (0 if kv[0] in written_arrays else 1, kv[0]),
    )
    for aname, shape in ordered:
        if shape and shape[0] == dim_val:
            return f"{aname}.dom", True
    for aname, shape in ordered:
        for ax in range(1, len(shape)):
            if shape[ax] != dim_val:
                continue
            prefix: list[str] = []
            for prev_ax in range(ax):
                match_v = next(
                    (vn for vn, vb in in_scope.items() if vb == shape[prev_ax]),
                    None,
                )
                if match_v is None:
                    break
                prefix.append(match_v)
            else:
                return f"{aname}.dom[{', '.join(prefix)}]", True
    if isinstance(dim_val, str) and (dim_val.isdigit() or dim_val in scalar_params):
        return f"Fin[{dim_val}]", True
    if isinstance(dim_val, int) and not isinstance(dim_val, bool) and dim_val >= 0:
        return f"Fin[{dim_val}]", True
    if getattr(dim_val, "name", None) in scalar_params:
        return f"Fin[{dim_val.name}]", True
    for aname, shape in ordered:
        for ax in range(1, len(shape)):
            if shape[ax] == dim_val:
                return f"{aname}.dom[{', '.join(['0'] * ax)}]", True
    return f"Fin[{dim_val}]", False


def nonempty_guard_for_dom(dom_s: str) -> str | None:
    """Return a non-empty guard string for ``dom_s``, or ``None`` if statically > 0."""
    if not dom_s.startswith("Fin["):
        return f"{dom_s}.size > 0"
    inner = dom_s[4:-1]
    return None if (inner.isdigit() and int(inner) > 0) else f"{inner} > 0"


def emit_dom_loops(
    out_name: str,
    idx_vars: Sequence[str],
    *,
    start_level: int = 1,
) -> list[str]:
    """Emit nested ``for iv in out_name.dom[...]`` header lines."""
    return [
        f"{'    ' * (start_level + ax_i)}for {iv} in "
        + (
            f"{out_name}.dom"
            if ax_i == 0
            else f"{out_name}.dom[{', '.join(idx_vars[:ax_i])}]"
        )
        + ":"
        for ax_i, iv in enumerate(idx_vars)
    ]


# }}}


# {{{ Schedule builders and MigrationDraft assembly


def build_gpu_schedule(
    kname: str,
    grid_var_names: Sequence[str],
    *,
    block_size: int | None = None,
) -> str:
    """Emit a standard 1D/2D OpenCL GPU ``schedule()`` function."""
    lines = [
        "def schedule() -> Schedule:",
        f"    sched = Schedule({kname}, target='opencl')",
    ]
    if len(grid_var_names) == 1:
        g0, bs = grid_var_names[0], block_size or 64
        lines.extend(
            [
                f"    sched = sched.split({kname}.{g0}, {bs})",
                f"    sched = sched.on_groups({kname}.{g0}.outer)",
                f"    sched = sched.on_items({kname}.{g0}.inner)",
            ]
        )
    elif len(grid_var_names) >= 2:
        g0, g1, bs = grid_var_names[0], grid_var_names[1], block_size or 16
        lines.extend(
            [
                f"    sched = sched.split({kname}.{g0}, {bs})",
                f"    sched = sched.split({kname}.{g1}, {bs})",
                f"    sched = sched.on_groups({kname}.{g0}.outer, axis=1)",
                f"    sched = sched.on_groups({kname}.{g1}.outer, axis=0)",
                f"    sched = sched.on_items({kname}.{g0}.inner, axis=1)",
                f"    sched = sched.on_items({kname}.{g1}.inner, axis=0)",
            ]
        )
    lines.append("    return sched")
    return "\n".join(lines)


def build_cpu_schedule(
    kname: str,
    *,
    parallel_var: str | None = None,
    simd_var: str | None = None,
) -> str:
    """Emit a standard CPU ``schedule()`` function with optional parallel/simd tags."""
    lines = [
        "def schedule() -> Schedule:",
        f"    sched = Schedule({kname}, target='c')",
    ]
    if parallel_var:
        lines.append(f"    sched = sched.parallel({kname}.{parallel_var})")
    if simd_var and simd_var != parallel_var:
        lines.append(f"    sched = sched.simd({kname}.{simd_var})")
    lines.append("    return sched")
    return "\n".join(lines)


def assemble_draft(
    *,
    kname: str,
    source_kind: SourceKind,
    param_lines: Sequence[str],
    body_lines: Sequence[str],
    schedule_source: str,
    loopty_imports: set[str],
    math_imports: set[str],
    need_numpy: set[bool],
    warnings: Sequence[str],
    extracted_args: Sequence[str],
    extracted_sizes: Sequence[str],
) -> MigrationDraft:
    """Assemble ``kernel_source``, ``full_source``, and a ``MigrationDraft``."""
    kernel_source = "\n".join(
        ["@kernel", f"def {kname}(", *param_lines, "):", *body_lines]
    )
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
        source_kind=source_kind,
        kernel_source=kernel_source,
        schedule_source=schedule_source,
        full_source=full_source,
        warnings=tuple(warnings),
        extracted_args=tuple(extracted_args),
        extracted_sizes=tuple(extracted_sizes),
    )


# }}}
