"""Reusable Term -> Python @kernel source synthesizer and obligation discharge."""

from __future__ import annotations

import itertools
import linecache
import math
import numbers
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact
from lanky.prelude import Bool, Complex, Int, Nat, Real

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    Select,
)
from loopty.schedule.fusion.exprs import _subscript_indices
from loopty.schedule.fusion.isl_helpers import _ExprSubstitutor, _rename_isl_set_params
from loopty.schedule.fusion.types import FusionError


def _dtype_to_annotation(dtype: Any) -> str:
    """Render a Loopty sort or NumPy dtype as a Python type annotation string."""
    if dtype is Real or dtype == Real:
        return "Real"
    if getattr(dtype, "name", None) == "Real.exact" or str(dtype) == "Real.exact":
        return "Real.exact"
    if dtype is Int or dtype == Int:
        return "Int"
    if dtype is Nat or dtype == Nat:
        return "Nat"
    if dtype is Bool or dtype == Bool:
        return "Bool"
    if dtype is Complex or dtype == Complex:
        return "Complex"
    if isinstance(dtype, type) and issubclass(dtype, np.generic):
        return f"np.{dtype.__name__}"
    if isinstance(dtype, np.dtype):
        return f"np.{dtype.name}"
    # Fin[k] element sort
    bound = getattr(dtype, "bound", None)
    if bound is not None:
        return f"Fin[{_render_expr(bound)}]"
    return str(dtype)


def _render_dtype_literal(val: Any) -> str:
    """Render a Python/NumPy literal preserving float32/int32 precision."""
    if isinstance(val, bool | np.bool_):
        return "True" if bool(val) else "False"
    if isinstance(val, np.float32):
        return f"np.float32({float(val)!r})"
    if isinstance(val, np.float64):
        return repr(float(val))
    if isinstance(val, np.integer):
        return f"np.{type(val).__name__}({int(val)})"
    if isinstance(val, numbers.Integral):
        return str(int(val))
    if isinstance(val, numbers.Real):
        f = float(val)
        if math.isfinite(f):
            return repr(f)
    return repr(val)


def _isl_dim_bounds(
    dom: isl.Set, dim_idx: int
) -> tuple[str | None, str | None]:
    """Extract affine lower and exclusive upper bound strings for ``dim_idx``.

    Returns ``(lo_expr, hi_excl_expr)`` (e.g. ``("0", "n")`` for ``0 <= i < n``).
    """
    n_set = dom.dim(isl.dim_type.set)
    if dim_idx < 0 or dim_idx >= n_set:
        return None, None
    # Project out dimensions after dim_idx
    proj = dom
    if dim_idx + 1 < n_set:
        proj = proj.project_out(isl.dim_type.set, dim_idx + 1, n_set - (dim_idx + 1))
    if dim_idx == 0:
        lo_pw = proj.dim_min(0)
        hi_pw = proj.dim_max(0)
    else:
        # Move outer set dims to param dims so dim_min(0)/dim_max(0) works directly
        shifted = proj
        for k in range(dim_idx):
            dname = proj.get_dim_name(isl.dim_type.set, k) or f"_d{k}"
            shifted = shifted.move_dims(
                isl.dim_type.param,
                shifted.dim(isl.dim_type.param),
                isl.dim_type.set,
                0,
                1,
            )
            shifted = shifted.set_dim_name(
                isl.dim_type.param, shifted.dim(isl.dim_type.param) - 1, dname
            )
        lo_pw = shifted.dim_min(0)
        hi_pw = shifted.dim_max(0)

    lo_str = _pw_aff_to_py(lo_pw)
    hi_str = _pw_aff_to_py(hi_pw)
    if lo_str is None or hi_str is None:
        return None, None
    hi_excl = _plus_one_expr(hi_str)
    return lo_str, hi_excl


def _pw_aff_to_py(pw: isl.PwAff) -> str | None:
    """Convert a single-piece ISL ``PwAff`` to a Python arithmetic string."""
    pieces: list[tuple[isl.Set, isl.Aff]] = []
    pw.foreach_piece(lambda s, a: pieces.append((s, a)))
    if len(pieces) != 1:
        return None
    _dom, aff = pieces[0]
    text = str(aff)
    # ISL prints "[n] -> { [(-1 + n)] }" or "{ [(0)] }"
    m = re.search(r"\{\s*\[([^\]]+)\]\s*\}", text)
    if not m:
        return None
    inner = m.group(1).strip()
    if inner.startswith("(") and inner.endswith(")"):
        # strip outer redundant parens if balanced
        depth = 0
        balanced = True
        for ch in inner[1:-1]:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if balanced and depth == 0:
            inner = inner[1:-1].strip()
    # Replace ISL floor(...) with //
    inner = re.sub(r"floor\(([^/]+)/(\d+)\)", r"((\1) // \2)", inner)
    # and its 2n with 2*n
    inner = re.sub(r"\b(\d+)([A-Za-z_(])", r"\1*\2", inner)
    # a remainder, or a floor of a floor, is not Python as isl writes it
    return None if re.search(r"\bfloor\b|\bmod\b", inner) else inner


def _plus_one_expr(hi_incl: str) -> str:
    """Simplify ``(hi_incl) + 1`` cleanly for common ISL bounds like ``-1 + n``."""
    s = hi_incl.strip()
    try:
        return str(int(s) + 1)
    except ValueError:
        pass
    m = re.fullmatch(r"-1\s*\+\s*(.+)", s)
    if m:
        return m.group(1).strip()
    m2 = re.fullmatch(r"(.+?)\s*-\s*1", s)
    if m2:
        return m2.group(1).strip()
    return f"({s} + 1)"


def _build_size_to_dom_expr(
    params: Sequence[tuple[str, Any]],
    scratch: Sequence[tuple[str, Any]] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """Build lookup tables from extent strings to ``arr.dom`` and ``arr.dom.size``.

    Returns ``(dom_lookup, size_lookup)``:
    - ``dom_lookup["n"] == "x.dom"`` (an iterable ``Fin[n]`` expression)
    - ``size_lookup["n"] == "x.dom.size"`` (an integer/symbolic size expression)
    """
    from loopty.ir.term import ArrType

    dom_lookup: dict[str, str] = {}
    size_lookup: dict[str, str] = {}
    all_arrays = [*params, *scratch]
    # Prefer 1D arrays and axis 0 first for clean `x.dom` expressions
    for pname, ptype in all_arrays:
        if not isinstance(ptype, ArrType) or not ptype.axes:
            continue
        ax0_str = _render_expr(ptype.axes[0])
        dom_lookup.setdefault(ax0_str, f"{pname}.dom")
        size_lookup.setdefault(ax0_str, f"{pname}.dom.size")
    for pname, ptype in all_arrays:
        if not isinstance(ptype, ArrType) or len(ptype.axes) < 2:
            continue
        for axis_i in range(1, len(ptype.axes)):
            ax_str = _render_expr(ptype.axes[axis_i])
            zeros = ", ".join("0" for _ in range(axis_i))
            dom_lookup.setdefault(ax_str, f"{pname}.dom[{zeros}]")
            size_lookup.setdefault(ax_str, f"{pname}.dom[{zeros}].size")
    return dom_lookup, size_lookup


def _resolve_loop_iterable(
    extent_str: str,
    dom_lookup: Mapping[str, str],
    size_lookup: Mapping[str, str],
) -> str:
    """Resolve a loop extent expression to a traceable/runnable Python iterable."""
    key = extent_str.strip()
    if key in dom_lookup:
        return dom_lookup[key]
    # Constant positive integer -> Fin.loop(N)
    try:
        n = int(key)
        return f"Fin.loop({n})"
    except ValueError:
        pass
    # Replace known size variable names in extent_str with `<arr>.dom.size`
    def repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        return size_lookup.get(tok, tok)

    substituted = re.sub(r"\b[A-Za-z_]\w*\b", repl, key)
    return f"Fin.loop({substituted})"


def _render_expr(
    expr: Any,
    *,
    dom_lookup: Mapping[str, str] | None = None,
    size_lookup: Mapping[str, str] | None = None,
    loops: Mapping[str, str] | None = None,
) -> str:
    """Render a Loopty/pymbolic/lanky expression into clean Python source.

    ``loops`` has the text of each loop around ``expr`` that is written in another way
    than by its name. The range of a sum is an isl set, where it still has its name.
    """
    from loopty.ir.term import Access, Difference, Reduction

    dom_lkp = dom_lookup or {}
    sz_lkp = size_lookup or {}
    range_lkp = {**sz_lkp, **(loops or {})}

    def rec(node: Any) -> str:
        if isinstance(node, numbers.Number | bool | np.bool_ | np.generic):
            return _render_dtype_literal(node)
        if isinstance(node, VAR_TYPES):
            if node.name in sz_lkp:
                return sz_lkp[node.name]
            return node.name
        if isinstance(node, Access):
            idx_s = ", ".join(rec(i) for i in node.indices)
            return f"{node.array}[{idx_s}]"
        if isinstance(node, SUBSCRIPT_TYPES):
            agg = (
                node.aggregate.name
                if isinstance(node.aggregate, VAR_TYPES)
                else rec(node.aggregate)
            )
            idx_s = ", ".join(rec(i) for i in _subscript_indices(node))
            return f"{agg}[{idx_s}]"
        if isinstance(node, Reduction):
            fn = {
                "sum": "reduce_sum",
                "max": "reduce_max",
                "min": "reduce_min",
            }.get(node.op, f"reduce_{node.op}")
            body_s = rec(node.body)
            n_total = node.domain.dim(isl.dim_type.set)
            offset = n_total - len(node.inames)
            for_parts: list[str] = []
            for k, vname in enumerate(node.inames):
                points = (
                    node.domain if node.loop_domain is None else node.loop_domain
                )
                lo, hi_excl = _isl_dim_bounds(points, offset + k)
                last = k + 1 == len(node.inames)
                if hi_excl is not None and (lo == "0" or not last):
                    it = _resolve_loop_iterable(hi_excl, dom_lkp, range_lkp)
                else:
                    raise FusionError(
                        f"cannot reconstruct reduction loop bound for {vname!r} "
                        f"in domain {node.domain}"
                    )
                for_parts.append(f"for {vname} in {it}")
            clause_s = f" if {rec(node.clause)}" if node.clause is not None else ""
            return f"{fn}({body_s} {' '.join(for_parts)}{clause_s})"
        if isinstance(node, Difference):
            head_parts = [rec(c) for c in node.children[:-1]]
            last = node.children[-1]
            # Loopty's tracer stores `a - b` as Difference((a, -1 * b)) or
            # Difference((a, -const)); strip the embedded negation before `-`.
            if (
                isinstance(last, PRODUCT_TYPES)
                and len(last.children) >= 2
                and isinstance(last.children[0], numbers.Integral)
                and int(last.children[0]) == -1
            ):
                unneg = (
                    last.children[1]
                    if len(last.children) == 2
                    else type(last)(last.children[1:])
                )
                last_s = rec(unneg)
            elif (
                isinstance(last, numbers.Real)
                and not isinstance(last, bool)
                and float(last) < 0
            ):
                last_s = _render_dtype_literal(-last)
            else:
                last_s = rec(last)
            if len(head_parts) == 1:
                return f"({head_parts[0]} - {last_s})"
            return f"({' + '.join(head_parts)} - {last_s})"
        if isinstance(node, ADD_TYPES):
            parts: list[str] = []
            for idx_c, c in enumerate(node.children):
                if (
                    idx_c > 0
                    and isinstance(c, PRODUCT_TYPES)
                    and len(c.children) >= 2
                    and isinstance(c.children[0], numbers.Integral)
                    and int(c.children[0]) == -1
                ):
                    rest = (
                        c.children[1]
                        if len(c.children) == 2
                        else type(c)(c.children[1:])
                    )
                    parts.append(f"- {rec(rest)}")
                else:
                    rendered = rec(c)
                    parts.append(rendered if idx_c == 0 else f"+ {rendered}")
            return "(" + " ".join(parts) + ")"
        if isinstance(node, PRODUCT_TYPES):
            if (
                len(node.children) == 2
                and isinstance(node.children[0], numbers.Integral)
                and int(node.children[0]) == -1
            ):
                return f"(-{rec(node.children[1])})"
            return "(" + " * ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, QUOTIENT_TYPES):
            return f"({rec(node.numerator)} / {rec(node.denominator)})"
        if isinstance(node, FLOORDIV_TYPES):
            return f"({rec(node.numerator)} // {rec(node.denominator)})"
        if isinstance(node, REMAINDER_TYPES):
            return f"({rec(node.numerator)} % {rec(node.denominator)})"
        if isinstance(node, POWER_TYPES):
            return f"({rec(node.base)} ** {rec(node.exponent)})"
        if isinstance(node, COMPARISON_TYPES):
            return f"({rec(node.left)} {node.operator} {rec(node.right)})"
        if isinstance(node, LOGICAL_AND_TYPES):
            return "(" + " & ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, LOGICAL_OR_TYPES):
            return "(" + " | ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, LOGICAL_NOT_TYPES):
            return f"(~({rec(node.child)}))"
        if isinstance(node, BITWISE_AND_TYPES):
            return "(" + " & ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, BITWISE_OR_TYPES):
            return "(" + " | ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, BITWISE_XOR_TYPES):
            return "(" + " ^ ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, LEFT_SHIFT_TYPES):
            return f"({rec(node.shiftee)} << {rec(node.shift)})"
        if isinstance(node, RIGHT_SHIFT_TYPES):
            return f"({rec(node.shiftee)} >> {rec(node.shift)})"
        if isinstance(node, BITWISE_NOT_TYPES):
            return f"(~({rec(node.child)}))"
        if type(node) in (prim.If, Select):
            # not of a trace: one value, and no path of a body
            parts = (node.condition, node.then, node.else_)
            return f"where({', '.join(rec(part) for part in parts)})"
        if isinstance(node, IF_TYPES):
            return f"({rec(node.then)} if {rec(node.condition)} else {rec(node.else_)})"
        if isinstance(node, CALL_TYPES):
            fname = (
                node.function.name
                if isinstance(node.function, VAR_TYPES)
                else str(node.function)
            )
            args_s = ", ".join(rec(p) for p in node.parameters)
            return f"{fname}({args_s})"
        # lanky Extremum / Abs fallbacks
        cls_name = type(node).__name__
        if cls_name == "Extremum":
            args_s = ", ".join(rec(c) for c in node.children)
            return f"{node.function}({args_s})"
        if cls_name == "Abs":
            operand = getattr(node, "operand", getattr(node, "child", None))
            return f"abs({rec(operand)})"
        return str(node)

    return rec(expr)


_SYNTH_COUNTER = itertools.count(1)
_SOURCE_HEAD = "from __future__ import annotations\n\n"
#: How many lines are before the source of a kernel that is written as text.
SOURCE_STARTS = _SOURCE_HEAD.count("\n")


def _format_param_sig(
    params: Sequence[tuple[str, Any]],
) -> str:
    """Format fused/remapped ``@kernel`` parameter list with type annotations."""
    from loopty.ir.term import ArrType

    parts: list[str] = []
    for pname, ptype in params:
        if isinstance(ptype, ArrType):
            axes_s = ", ".join(f"Fin[{_render_expr(ax)}]" for ax in ptype.axes)
            dt_s = _dtype_to_annotation(ptype.dtype)
            parts.append(f"    {pname}: Arr[{axes_s}, {dt_s}],")
        else:
            parts.append(f"    {pname}: {_dtype_to_annotation(ptype)},")
    return "\n".join(parts)


class _Body:
    """The lines of a body, with every statement in the loops it stands in.

    Two statements share a loop where they did in the term they come from. A
    loop of its own for each would run all of the first before the second.
    """

    def __init__(
        self,
        lines: list[str],
        extent: Callable[[str], str],
        terms: Sequence[tuple[Any, Mapping[str, str]]],
    ) -> None:
        self.lines = lines
        self.extent = extent
        self._open: list[tuple[Any, ...]] = []
        #: Where each loop runs: wherever one of the statements in it does.
        self._runs: dict[tuple[Any, ...], isl.Set] = {}
        for term, size_ren in terms:
            for stmt in term.stmts:
                points = stmt.domain if stmt.loop_domain is None else stmt.loop_domain
                points = _rename_isl_set_params(points, size_ren)
                for loop in reversed(self._loops(term, stmt)):
                    there = self._runs.get(loop)
                    self._runs[loop] = (
                        points if there is None else there.union(points).coalesce()
                    )
                    last = points.dim(isl.dim_type.set) - 1
                    points = points.project_out(isl.dim_type.set, last, 1)

    @staticmethod
    def _loops(term: Any, stmt: Any) -> list[tuple[Any, ...]]:
        from loopty.ir.term import own_places

        places = own_places(stmt)
        return [
            (id(term), tuple(places[: k + 1]), tuple(stmt.inames[: k + 1]))
            for k in range(len(stmt.inames))
        ]

    def enter(self, term: Any, stmt: Any) -> str:
        """Open the loops of ``stmt`` that are not open, and say how far in it is."""
        loops = self._loops(term, stmt)
        shared = 0
        while loops[shared:] and self._open[shared:][:1] == [loops[shared]]:
            shared += 1
        for k in range(shared, len(loops)):
            # A loop that starts later is caught when the new kernel is compared.
            runs = isl.Set.from_basic_set(self._runs[loops[k]].polyhedral_hull())
            _low, high = _isl_dim_bounds(runs, k)
            if high is None:
                raise FusionError(
                    f"cannot write the loop over {stmt.inames[k]!r} of {term.name!r} "
                    f"as Fin.loop(...): it runs over {self._runs[loops[k]]}"
                )
            self.lines.append(
                f"{'    ' * (k + 1)}for {stmt.inames[k]} in {self.extent(high)}:"
            )
        self._open = loops
        return "    " * (len(loops) + 1)


def _format_conditions(
    terms: Iterable[tuple[Any, Mapping[str, Any]]], size_lookup: Mapping[str, str]
) -> list[str]:
    """The ``require(...)`` lines of ``terms``, each read in its new sizes."""
    lines: list[str] = []
    for term, sizes in terms:
        for need in term.size_conditions:
            expr = _ExprSubstitutor(sizes)(need.expr)
            line = f"    require({_render_expr(expr, size_lookup=size_lookup)})"
            if line not in lines:
                lines.append(line)
    return lines


def _format_local_decls(scratch: Sequence[tuple[str, Any]]) -> list[str]:
    """Format body-level ``name: Arr[...]`` declarations for fused temporaries."""
    decls: list[str] = []
    for sname, stype in scratch:
        axes_s = ", ".join(f"Fin[{_render_expr(ax)}]" for ax in stype.axes)
        dt_s = _dtype_to_annotation(stype.dtype)
        decls.append(f"    {sname}: Arr[{axes_s}, {dt_s}]")
    return decls


def _compile_kernel_from_source(
    source: str, fn_name: str, extra_globals: Mapping[str, Any] | None = None
) -> Any:
    """Execute synthesized ``@kernel`` Python source and return the ``Kernel``."""
    from loopty import (
        Arr,
        Fin,
        kernel,
        let,
        reduce_max,
        reduce_min,
        reduce_sum,
        require,
    )
    from loopty import math as lmath

    ns: dict[str, Any] = {
        "__builtins__": __builtins__,
        "np": np,
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "Int": Int,
        "Nat": Nat,
        "Bool": Bool,
        "Complex": Complex,
        "kernel": kernel,
        "let": let,
        "reduce_sum": reduce_sum,
        "reduce_max": reduce_max,
        "reduce_min": reduce_min,
        "require": require,
        "exp": lmath.exp,
        "exp2": lmath.exp2,
        "sqrt": lmath.sqrt,
        "log": lmath.log,
        "sin": lmath.sin,
        "cos": lmath.cos,
        "tan": lmath.tan,
        "tanh": lmath.tanh,
        "fmax": lmath.fmax,
        "fmin": lmath.fmin,
        "rint": lmath.rint,
        "floor": lmath.floor,
        "ceil": lmath.ceil,
        "abs": lmath.abs,
        "where": lmath.where,
        "min": min,
        "max": max,
    }
    if extra_globals:
        for k, v in extra_globals.items():
            ns.setdefault(k, v)

    full_src = f"{_SOURCE_HEAD}{source}\n"
    filename = f"<loopty:{fn_name}:{next(_SYNTH_COUNTER)}>"
    linecache.cache[filename] = (
        len(full_src),
        None,
        full_src.splitlines(keepends=True),
        filename,
    )
    code = compile(full_src, filename, "exec")
    exec(code, ns)  # noqa: S102
    k = ns[fn_name]
    k._synthesized_source = source
    return k



def _discharge_obligations(term: Any) -> tuple[Fact, ...]:
    """Generate and discharge all Loopty obligations for ``term`` via ``IslOracle``."""
    from loopty.verify.decided import known_facts

    return known_facts(term)

