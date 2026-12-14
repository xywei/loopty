"""Register tiles and optional input panels for independent host sums.

A terminal C implementation for rectangular FP64 arithmetic. The checked
schedule retains the original scalar expressions, including reduction order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from textwrap import indent

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as p
from lanky.prelude import Real
from loopy.library.reduction import SumReductionOperation
from loopy.symbolic import Reduction

from loopty import Schedule
from loopty.executor import emit_code
from loopty.named import as_isl_set
from loopty.term import ArrType

__all__ = ["register_tile"]


def register_tile(
    schedule: Schedule, row, column, *, rows: int, lanes: int, vectors: int = 1
):
    """Keep rows × vectors independent running sums of lanes doubles each.

    Fix all sizes with assume before tiling. The final column tile uses
    bounded loads and stores. Add .pack(array, depth=...) to share an input
    strip across row tiles. Inspect .source or use .compiled() as usual.
    """
    if (
        type(rows) is not int
        or not 1 <= rows <= 16
        or type(vectors) is not int
        or not 1 <= vectors <= 4
        or type(lanes) is not int
        or lanes not in (2, 4, 8)
    ):
        raise ValueError("use 1–16 rows, 1–4 vectors and 2, 4 or 8 lanes")
    i = schedule._loop(row, "register_tile")
    j = schedule._loop(column, "register_tile")
    layout = _inspect(schedule, i, j)
    # Make columns outermost, so a panel remains live across all row tiles.
    tiled = schedule.tile(row, column, rows, lanes * vectors)
    tiled = tiled.interchange(column.outer, row.outer, row.inner, column.inner)
    tiled.require_buildable()
    return _Tile(tiled, layout, rows, lanes, vectors, (), layout.depth)


@dataclass(frozen=True)
class _Tile:
    schedule: Schedule
    _layout: _Layout
    rows: int
    lanes: int
    vectors: int
    _panels: tuple[str, ...]
    depth: int

    @property
    def panel_bytes(self):
        return len(self._panels) * self.depth * self.lanes * self.vectors * 8

    def pack(self, *arrays, depth: int):
        """Copy each named [reduction, column] strip once per depth block."""
        if self._panels:
            raise ValueError("specify every packed strip in one pack call")
        if not arrays or type(depth) is not int or depth < 1:
            raise ValueError("name at least one panel and a positive depth")
        names = tuple(self.schedule._array(a, "pack") for a in arrays)
        if len(set(names)) != len(names) or not set(names) <= self._layout.strips:
            raise ValueError("pack distinct [reduction, column] input arrays")
        result = replace(self, _panels=names, depth=min(depth, self._layout.depth))
        if result.panel_bytes > 512 * 1024:
            raise ValueError("panels exceed 512 KiB, reduce depth")
        return result

    @cached_property
    def _implementation(self):
        # Use the scalar kernel's checked ABI, assumptions and compiler
        # options. The explicit loop body is opaque to Loopy. Never offer
        # the lowered unit as the input to another schedule transformation.
        e = self.schedule.kernel.default_entrypoint
        out = self._layout.output
        body = lp.CInstruction(
            (),
            _emit(self),
            read_variables=frozenset(e.arg_dict) - {out},
            assignees=(p.Variable(out),),
            id="register_tile",
        )
        impl = self.schedule._clone()
        impl._code = lp.make_kernel(
            "{ : }",
            [body],
            list(e.args),
            name=e.name,
            target=e.target,
            assumptions=e.assumptions,
            options=e.options,
            preambles=e.preambles,
            index_dtype=np.int64,
            lang_version=(2018, 2),
        )
        return impl

    @property
    def source(self):
        return emit_code(self._implementation)

    def compiled(self):
        return self._implementation.compiled()


@dataclass(frozen=True)
class _Layout:
    output: str
    height: int
    width: int
    depth: int
    strips: frozenset[str]
    expression: str


def _inspect(schedule, i, j):
    """Prove the assumed footprints before substituting fixed address math."""
    if schedule.target != "c" or any(
        name not in ("assume", "with_host_isa") for name, _, _ in schedule._steps
    ):
        raise ValueError("start from a C schedule with only assumptions and ISA edits")
    entry = schedule.kernel.default_entrypoint
    if (
        len(entry.instructions) != 1
        or entry.temporary_variables
        or any(name.startswith("lt_") for name in entry.all_variable_names())
        or any(
            not isinstance(a, ArrType)
            or a.dtype != Real
            or a.domain is not None
            or a.layout is not None
            or any(a.ragged)
            or entry.arg_dict[name].dtype.numpy_dtype != np.float64
            for name, a in schedule.term.params
        )
    ):
        raise ValueError(
            "expected one assignment on dense Real arrays without lt_ names"
        )
    (insn,) = entry.instructions
    if (
        not isinstance(insn, lp.Assignment)
        or insn.predicates
        or insn.atomicity
        or not isinstance(insn.assignee, p.Subscript)
        or insn.assignee.index_tuple != (p.Variable(i), p.Variable(j))
        or insn.within_inames != {i, j}
        or not isinstance(insn.expression, Reduction)
        or not isinstance(insn.expression.operation, SumReductionOperation)
        or len(insn.expression.inames) != 1
    ):
        raise ValueError("expected a direct two-axis output of one unguarded sum")
    (t,) = insn.expression.inames
    if entry.all_inames() != {i, j, t}:
        raise ValueError("expected exactly two output axes and one sum axis")
    given = as_isl_set(entry.assumptions)
    sizes = {}
    for name, dim in given.get_var_dict().items():
        val = given.plain_get_val_if_fixed(*dim)
        if not val.is_int() or val.to_python() < 1:
            raise ValueError("fix positive sizes with schedule.assume before tiling")
        sizes[name] = val.to_python()
    domain = as_isl_set(entry.get_inames_domain(entry.all_inames())).intersect_params(
        given
    )
    if domain.is_empty() or not domain.is_box():
        raise ValueError("expected a nonempty rectangular domain")
    extents = {}
    for axis in (i, j, t):
        d = domain.find_dim_by_name(isl.dim_type.set, axis)
        if domain.dim_min_val(d).to_python() != 0:
            raise ValueError("tile axes must start at zero")
        extents[axis] = domain.dim_max_val(d).to_python() + 1
    m, n, k = (extents[a] for a in (i, j, t))
    if max(m * n, m * k, n * k) >= 2**30:
        raise ValueError("tile array too large for 32-bit indexing")

    out = insn.assignee.aggregate.name

    def shape(name):
        return tuple(
            sizes.get(d.name) if isinstance(d, p.Variable) else d
            for d in entry.arg_dict[name].shape
        )

    if shape(out) != (m, n):
        raise ValueError("tile must span the whole output")
    strips = set()

    def emit(x):
        if isinstance(x, p.Sum | p.Product):
            op = " + " if isinstance(x, p.Sum) else " * "
            return "(" + op.join(map(emit, x.children)) + ")"
        if isinstance(x, p.Subscript):
            name = x.aggregate.name
            if not all(isinstance(d, p.Variable) for d in x.index_tuple):
                raise ValueError("expected direct axis names as indices")
            indices = tuple(d.name for d in x.index_tuple)
            if (
                name == out
                or any(d not in extents for d in indices)
                or (shape(name) != tuple(extents[d] for d in indices))
            ):
                raise ValueError("expected direct, shape-matched immutable input reads")
            if indices == (t, j):
                strips.add(name)
                return f"lt_x_{name}[lt_v]"
            if indices == (i, t):
                return f"{name}[(lt_i+lt_r)*{k}+lt_base+lt_t]"
            if indices == (t,):
                return f"{name}[lt_base+lt_t]"
            if indices == (i,):
                return f"{name}[lt_i+lt_r]"
        if type(x) in (float, np.float64, int, np.int32, np.int64):
            if np.isfinite(x) and float(x) == (
                int(x) if isinstance(x, np.integer) else x
            ):
                return float(x).hex()
        raise ValueError(f"unsupported tile expression {x}")

    expression = emit(insn.expression.expr)
    if not strips:
        raise ValueError("need a [reduction, column] input")
    return _Layout(out, m, n, k, frozenset(strips), expression)


def _emit(tile):
    spec = tile._layout
    out, m, n, k = spec.output, spec.height, spec.width, spec.depth
    rows, vectors, d = tile.rows, tile.vectors, tile.depth
    width = vectors * tile.lanes
    declarations, fill, loads = [], [], []
    for x in sorted(spec.strips):
        src = f"{x}+(lt_base+lt_t)*{n}+lt_j"
        vec = f"lt_x_{x}"
        if x in tile._panels:
            buf = f"lt_p_{x}"
            declarations.append(
                f"double {buf}[{d}][{width}] __attribute__((aligned(64)));"
            )
            fill.append(f"""for(int lt_t=0; lt_t<lt_len; ++lt_t) {{
  if (lt_w<{width}) __builtin_memset({buf}[lt_t], 0, sizeof {buf}[lt_t]);
  __builtin_memcpy({buf}[lt_t], {src}, lt_w*sizeof(double));
}}""")
            loads.append(f"lt_vec {vec}[{vectors}];")
            loads.append(f"__builtin_memcpy({vec}, {buf}[lt_t], sizeof {vec});")
        else:
            loads.append(f"lt_vec {vec}[{vectors}] = {{0}};")
            loads.append(f"__builtin_memcpy({vec}, {src}, lt_w*sizeof(double));")

    def block(height):
        dest = f"{out}+(lt_i+lt_r)*{n}+lt_j"
        return f"""lt_vec lt_acc[{height}][{vectors}] = {{0}};
if (lt_base)
  for(int lt_r=0; lt_r<{height}; ++lt_r)
    __builtin_memcpy(lt_acc[lt_r], {dest}, lt_w*sizeof(double));
#pragma GCC unroll 4
for(int lt_t=0; lt_t<lt_len; ++lt_t) {{
{indent(chr(10).join(loads), "  ")}
  #pragma GCC unroll 16
  for(int lt_r=0; lt_r<{height}; ++lt_r) {{
    #pragma GCC unroll 4
    for(int lt_v=0; lt_v<{vectors}; ++lt_v)
      lt_acc[lt_r][lt_v] += {spec.expression};
  }}
}}
for(int lt_r=0; lt_r<{height}; ++lt_r)
  __builtin_memcpy({dest}, lt_acc[lt_r], lt_w*sizeof(double));"""

    blocks = []
    if m >= rows:
        blocks.append(f"""for(int lt_i=0; lt_i+{rows}<={m}; lt_i+={rows}) {{
{indent(block(rows), "  ")}
}}""")
    if tail := m % rows:
        blocks.append(f"""{{ int lt_i={m - tail};
{indent(block(tail), "  ")}
}}""")
    return f"""{{
typedef double lt_vec __attribute__((vector_size({8 * tile.lanes})));
{chr(10).join(declarations)}
for(int lt_j=0; lt_j<{n}; lt_j+={width}) {{
  int lt_w = {n}-lt_j < {width} ? {n}-lt_j : {width};
  for(int lt_base=0; lt_base<{k}; lt_base+={d}) {{
    int lt_len = {k}-lt_base < {d} ? {k}-lt_base : {d};
{indent(chr(10).join(fill + blocks), "    ")}
  }}
}}
}}"""
