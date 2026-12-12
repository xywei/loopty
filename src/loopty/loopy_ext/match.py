"""Identify individual dense matrix products in a Loopty term."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .plan import Gemm

if TYPE_CHECKING:
    from loopty.term import Term


@dataclass(frozen=True)
class Product:
    output: str
    left: str
    right: str
    problem: Gemm


def match_gemms(term: Term, **sizes: int) -> tuple[Product, ...]:
    """Identify dense Real products in statement order, including retained passes.

    Match only whole rectangular, unguarded sums with named extents. This
    describes individual statements. The caller owns graph ordering, layout
    conversions, rewrite permissions and checking the assembled result.
    """
    import islpy as isl
    from lanky.prelude import Real
    from lanky.terms import Product as Multiply
    from lanky.terms import Var, structurally_equal
    from pymbolic.primitives import Subscript

    from loopty.term import Reduction

    if set(sizes) != set(term.sizes) or any(
        type(v) is not int or v <= 0 for v in sizes.values()
    ):
        raise ValueError(f"provide positive integer sizes for {term.sizes}")

    def box(domain, axes, shape):
        if tuple(domain.get_var_names(isl.dim_type.set)) != axes:
            return False
        for i, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            if name not in sizes:
                return False
            domain = domain.fix_val(isl.dim_type.param, i, sizes[name])
        bounds = " and ".join(f"0<=x{i}<{n}" for i, n in enumerate(shape))
        coords = ",".join(f"x{i}" for i in range(len(shape)))
        return domain.project_out_all_params().is_equal(
            isl.Set(f"{{[{coords}]:{bounds}}}")
        )

    def shape_of(name):
        typ = term.array_types[name]
        if (
            typ.dtype != Real
            or typ.domain is not None
            or any(typ.ragged)
            or len(typ.axes) != 2
            or any(type(x) is not Var or x.name not in sizes for x in typ.axes)
        ):
            raise ValueError(f"{name} needs a dense Real matrix with named extents")
        return tuple(sizes[x.name] for x in typ.axes)

    products = []
    for stmt in term.stmts:
        output = stmt.assignee.array
        total = stmt.expr
        if (
            stmt.kind != "assign"
            or stmt.guard is not None
            or stmt.unnarrowed
            or len(stmt.inames) != 2
            or not structurally_equal(
                stmt.assignee.indices, tuple(map(Var, stmt.inames))
            )
            or not isinstance(total, Reduction)
            or total.op != "sum"
            or len(total.inames) != 1
            or total.loop_domain is not None
            or total.unnarrowed
            or type(total.body) is not Multiply
            or len(total.body.children) != 2
        ):
            raise ValueError(
                f"{output} needs an unguarded single-axis sum of two reads"
            )
        i, j = stmt.inames
        (s,) = total.inames
        m, n = shape_of(output)
        reads = {}
        for read in total.body.children:
            if (
                not isinstance(read, Subscript)
                or type(read.aggregate) is not Var
                or read.aggregate.name == output
                or len(read.index_tuple) != 2
                or any(type(x) is not Var for x in read.index_tuple)
            ):
                raise ValueError(f"{output} needs direct matrix reads")
            name = read.aggregate.name
            axes = tuple(x.name for x in read.index_tuple)
            reads[frozenset(axes)] = (name, axes, shape_of(name))

        def operand(pair):
            if frozenset(pair) not in reads:
                raise ValueError(f"{output} needs an operand over {pair}")
            name, axes, shape = reads[frozenset(pair)]
            return name, axes != pair, shape if axes == pair else shape[::-1]

        left, ta, (a, k) = operand((i, s))
        right, tb, (b, c) = operand((s, j))
        if (
            (a, b, c) != (m, k, n)
            or not box(stmt.domain, stmt.inames, (m, n))
            or not box(total.domain, (i, j, s), (m, n, k))
        ):
            raise ValueError(f"{output} requires a full rectangular product")
        products.append(
            Product(output, left, right, Gemm(m, n, k, transpose_a=ta, transpose_b=tb))
        )
    return tuple(products)
