"""Register tiling for one ordinary matrix product on stock Loopy.

The caller must supply a valid kernel with in-bounds accesses and an output
allocation disjoint from the inputs. The checks here recognize a rectangular
GEMM and distinct logical output cells. No external proof status is implied.
"""

from __future__ import annotations

import islpy as isl
import loopy as lp
import pymbolic.primitives as prim
from loopy.library.reduction import SumReductionOperation


def _access(kernel, expr):
    if not (
        isinstance(expr, prim.Subscript)
        and isinstance(expr.aggregate, prim.Variable)
        and len(expr.index_tuple) == 2
        and all(isinstance(i, prim.Variable) for i in expr.index_tuple)
    ):
        raise ValueError("expected a two-dimensional access indexed by loop axes")
    arg = kernel.arg_dict.get(expr.aggregate.name)
    if not isinstance(arg, lp.ArrayArg) or not isinstance(arg.shape, tuple):
        raise ValueError("expected an array argument with a known rank")
    if len(arg.shape) != 2:
        raise ValueError("expected a matrix argument")
    return arg, tuple(i.name for i in expr.index_tuple)


def _axes(unit):
    if not isinstance(unit, lp.TranslationUnit) or len(unit.entrypoints) != 1:
        raise ValueError("expected a Loopy translation unit with one entrypoint")
    kernel = unit.default_entrypoint
    if len(kernel.instructions) != 1 or len(unit.callables_table) != 1:
        raise ValueError("expected one assignment in one kernel")
    (insn,) = kernel.instructions
    if not isinstance(insn, lp.Assignment) or insn.predicates or insn.atomicity:
        raise ValueError("expected an unconditional, non-atomic assignment")
    reduction = insn.expression
    if not (
        isinstance(reduction, lp.Reduction)
        and isinstance(reduction.operation, SumReductionOperation)
        and len(reduction.inames) == 1
        and isinstance(reduction.expr, prim.Product)
        and len(reduction.expr.children) == 2
    ):
        raise ValueError("expected a sum of two-factor products over one axis")
    output, (i, j) = _access(kernel, insn.assignee)
    (k,) = reduction.inames
    if (
        len({i, j, k}) != 3
        or insn.within_inames != {i, j}
        or kernel.all_inames() != {i, j, k}
        or any(axis.tags for axis in kernel.inames.values())
    ):
        raise ValueError("expected two output axes and one sum axis, all untagged")
    if not any(
        output.dim_tags
        == lp.GlobalArg(output.name, shape=output.shape, order=o).dim_tags
        for o in ("C", "F")
    ):
        raise ValueError("expected a dense C- or Fortran-order output")
    pairs = set()
    for operand in reduction.expr.children:
        arg, indices = _access(kernel, operand)
        if arg.name == output.name:
            raise ValueError("the product must not read its output")
        pairs.add(frozenset(indices))
    if pairs != {frozenset((i, k)), frozenset((j, k))}:
        raise ValueError(
            "each input must pair a different output axis with the sum axis"
        )
    domain = kernel.get_inames_domain(kernel.all_inames())
    # New Loopy uses namedisl, released Loopy exposes islpy directly.
    if hasattr(domain, "as_isl"):
        domain = domain.as_isl()
    if isinstance(domain, isl.BasicSet):
        domain = domain.to_set()
    if not domain.is_bounded() or not domain.is_box():
        raise ValueError("expected a bounded rectangular iteration domain")
    return i, j


def register_tile(unit: lp.TranslationUnit, rows: int = 4, cols: int = 4):
    """Tile the output of C[i,j] = sum(k, A[i,k]*B[k,j]).

    Either operand may be transposed and the factors may appear in either
    order. The original iname names and matrix sizes need not be known to
    the caller. Split each output coordinate as tile*outer + inner, retaining
    Loopy's guards for partial tiles. Each pair of inner coordinates owns a
    distinct private accumulator during reduction realization. The sum axis
    and its arithmetic order stay intact. Actual register placement depends
    on the compiler and the selected tile size.
    """
    if any(type(size) is not int or size < 1 for size in (rows, cols)):
        raise ValueError("rows and cols must be positive integers")
    i, j = _axes(unit)
    unit = lp.split_iname(unit, i, rows, inner_tag="ilp")
    return lp.split_iname(unit, j, cols, inner_tag="ilp")
