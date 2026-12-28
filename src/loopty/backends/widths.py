"""How wide the integers of a generated kernel are, and why 32 bits are enough.

Sizes, strides, loop counters and the addresses made of them are 64 bits wide on
the C, OpenCL and CUDA targets. A device keeps one in 32 bits only where isl
bounds it: :class:`Widths` asks isl for the least and the largest value of each
loop counter and each size, over the kernel's domains and over what is assumed or
declared of its sizes, and works out sums and products of them by intervals.
A size nothing bounds is unbounded.

:class:`WideAddresses` writes the expressions. Where a sum or a product may leave
32 bits, its operands are converted before the operation and not after it.

WebAssembly addresses its memory in 32 bits and keeps 32-bit sizes; a call with
more cells is refused there.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from loopy.symbolic import (
    GroupHardwareAxisIndex,
    LocalHardwareAxisIndex,
    ResolvedFunction,
    TypeCast,
)
from loopy.types import NumpyType
from pytools import memoize_on_first_arg

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.verify.named import as_isl_set, to_named_set

__all__ = ["WideAddresses", "WideDeclarations", "Widths", "argument_dtype", "widths_of",
           "within_int"]

INT32, INT64 = np.dtype(np.int32), np.dtype(np.int64)

#: The least and the largest value of an integer, ``None`` where nothing bounds it.
Interval = tuple[int, int] | None

_LEAST, _MOST = -(2**31), 2**31 - 1
_WHOLE32: Interval = (_LEAST, _MOST)
_HARDWARE = (GroupHardwareAxisIndex, LocalHardwareAxisIndex)


def _fits(value: Interval) -> bool:
    return value is not None and _LEAST <= value[0] and value[1] <= _MOST


class Widths:
    """What isl knows of the integers of one loopy kernel."""

    def __init__(self, kernel: Any) -> None:
        import loopy as lp

        from loopty.backends.targets import ScalarArg

        self.kernel = kernel
        self.inames = kernel.all_inames()
        #: Sizes, offsets and strides: every integer that the kernel's author did
        #: not declare a type for.
        self.sizes = frozenset(
            arg.name for arg in kernel.args
            if isinstance(arg, lp.ValueArg) and not isinstance(arg, ScalarArg)
            and arg.dtype is not None and arg.dtype.numpy_dtype == INT32
        )
        self._ranges: dict[Any, Interval] = {}

    def of(self, name: str) -> Interval:
        """The values that a loop counter or a size takes."""
        if name not in self._ranges:
            points = as_isl_set(self.kernel.assumptions).params()
            if name in self.inames:
                inside = as_isl_set(self.kernel.get_inames_domain(frozenset([name])))
                points = inside.intersect_params(points)
                kind = isl.dim_type.set
            else:
                points, kind = isl.Set.from_params(points), isl.dim_type.param
            self._ranges[name] = _bounds(points, kind, name)
        return self._ranges[name]

    def narrow(self, name: str) -> bool:
        """Whether 32 bits hold ``name``, for a counter also one step past its end."""
        found = self.of(name)
        if found is not None and name in self.inames:
            found = (found[0], found[1] + 1)
        return _fits(found)

    def axis(self, index: Any) -> Interval:
        """The values of a work-group's or a work-item's number along one axis."""
        if index not in self._ranges:
            from loopy.kernel.data import GroupInameTag, LocalInameTag

            kind = (
                GroupInameTag if isinstance(index, GroupHardwareAxisIndex)
                else LocalInameTag
            )
            extents = []
            for iname in self.inames:
                for tag in self.kernel.iname_tags_of_type(iname, kind):
                    if tag.axis == index.axis:
                        extents.append(self.of(iname))
            self._ranges[index] = None if None in extents or not extents else (
                0, max(high for _, high in extents) - min(low for low, _ in extents)
            )
        return self._ranges[index]


def _bounds(points: isl.Set, kind: Any, name: str) -> Interval:
    at = points.find_dim_by_name(kind, name)
    if at < 0:
        return None
    if points.is_empty():
        return 0, 0
    if kind == isl.dim_type.param:
        points = points.add_dims(isl.dim_type.set, 1).equate(kind, at,
                                                              isl.dim_type.set, 0)
        at = 0
    points = points.project_out(
        isl.dim_type.set, at + 1, points.dim(isl.dim_type.set) - at - 1
    ).project_out(isl.dim_type.set, 0, at)
    points = points.project_out(isl.dim_type.param, 0, points.dim(isl.dim_type.param))
    low, high = points.dim_min_val(0), points.dim_max_val(0)
    if not low.is_int() or not high.is_int():
        return None
    return low.to_python(), high.to_python()


@memoize_on_first_arg
def widths_of(kernel: Any) -> Widths:
    """The :class:`Widths` of a loopy kernel, asked once."""
    return Widths(kernel)


def argument_dtype(arg: Any, kernel: Any) -> np.dtype:
    """The type ``kernel``'s target declares its scalar argument ``arg`` in.

    A number that the kernel's author declared keeps its own type. Every other
    integer is a size, an offset or a stride.
    """
    target, dtype = kernel.target, arg.dtype.numpy_dtype
    if not getattr(target, "wide_sizes", False):
        return dtype
    widths = widths_of(kernel)
    if arg.name not in widths.sizes:
        return dtype
    narrows = getattr(target, "narrows_sizes", False)
    return INT32 if narrows and widths.narrow(arg.name) else INT64


def assume_sizes(kernel: Any, text: str, sizes: Iterable[str]) -> Any:
    """``kernel`` with ``text`` assumed of ``sizes``.

    loopy's ``assume`` reads a text in the sizes its loops use alone, and an extent
    that no loop uses is a syntax error there.
    """
    import loopy as lp

    names = ", ".join(sorted(sizes))
    assumed = isl.BasicSet(f"[{names}] -> {{ : {text} }}")
    return lp.assume(kernel, to_named_set(assumed))


def within_int(kernel: Any, sizes: Iterable[Any], most: int = _MOST) -> Any:
    """``kernel``, for sizes up to ``most`` alone, which every call checks.

    For sizes passed to a helper that takes them as ``int``.
    """
    for size in sorted({str(size) for size in sizes if not _is_literal(size)}):
        names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", size))
        kernel = assume_sizes(kernel, f"0 <= {size} <= {most}", names)
    return kernel


def _is_literal(expr: Any) -> bool:
    return isinstance(expr, int | np.integer) and not isinstance(expr, bool | np.bool_)


def _children(expr: Any) -> tuple[Any, ...] | None:
    """The operands of integer arithmetic that Python ints and C agree on."""
    if isinstance(expr, ADD_TYPES | PRODUCT_TYPES | prim.Min | prim.Max):
        return expr.children
    if isinstance(expr, FLOORDIV_TYPES | REMAINDER_TYPES):
        return expr.numerator, expr.denominator
    if isinstance(expr, IF_TYPES):
        return expr.then, expr.else_
    if _extremum(expr):
        return expr.parameters
    return None


def _bitwise_operands(expr: Any) -> tuple[Any, ...]:
    """The operands of ``&``, ``|``, ``^`` and ``~``, whose widest one C computes in."""
    if isinstance(expr, BITWISE_AND_TYPES | BITWISE_OR_TYPES | BITWISE_XOR_TYPES):
        return expr.children
    return (expr.child,) if isinstance(expr, BITWISE_NOT_TYPES) else ()


def _extremum(expr: Any) -> str | None:
    """``"min"`` or ``"max"`` where ``expr`` is a call of one."""
    if not isinstance(expr, CALL_TYPES) or len(expr.parameters) != 2:
        return None
    called = expr.function
    name = called.name if isinstance(called, VAR_TYPES | ResolvedFunction) else None
    name = getattr(name, "name", name)
    return name if name in ("min", "max") else None


class WideAddresses:
    """Sizes, counters and addresses in 64 bits, or in the 32 that isl allows.

    Mixed into a target's expression mapper, before loopy's. An expression of
    counters and sizes alone stands for Python integers, which have no width, so it
    is written in whichever type holds it wherever it occurs. An expression that
    also reads data has numpy's type, except in a subscript: the sums and products
    that make up an address count cells.
    """

    #: Whether an operation is written in the type inferred for it, instead of the
    #: one that C's conversions give its operands.
    typed_operations = False

    #: How the target reads a work-group's and a work-item's number along an axis.
    axes: tuple[str, str] = ("", "")

    #: Whether the next expression written is the address of a cell.
    _address = False

    #: Whether the sum or product being written is a part of an address.
    _counting = False

    @property
    def _wide(self) -> bool:
        return self.codegen_state.ast_builder.target.wide_sizes

    @property
    def _widths(self) -> Widths:
        return widths_of(self.kernel)

    # {{{ what an expression holds

    def _bits(self, expr: Any) -> int:
        """The width C computes an integer expression in: 64, or 32 at the most."""
        narrows = self.codegen_state.ast_builder.target.narrows_sizes
        if _is_literal(expr):
            return 32 if _LEAST <= expr <= _MOST else 64
        if isinstance(expr, _HARDWARE):
            return 32 if _fits(self._widths.axis(expr)) else 64
        if isinstance(expr, VAR_TYPES):
            name = expr.name
            if name in self.codegen_state.var_subst_map:
                return self._bits(self.codegen_state.var_subst_map[name])
            if name in self._widths.inames or name in self._widths.sizes:
                return 32 if narrows and self._widths.narrow(name) else 64
        children = _children(expr)
        if children is not None and self._whole(expr):
            if any(self._bits(child) == 64 for child in children):
                return 64
            if isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
                return 32 if self._any_order_fits(expr, children) else 64
            return 32
        if isinstance(expr, IF_TYPES) or _extremum(expr):
            assert children is not None
            if any(self._bits(child) == 64 for child in children):
                return 64
        if any(self._bits(child) == 64 for child in _bitwise_operands(expr)):
            return 64
        dtype = getattr(super().infer_type(expr), "numpy_dtype", None)
        return 64 if dtype is not None and dtype.itemsize >= 8 else 32

    def _computed_bits(self, expr: Any) -> int:
        """:meth:`_bits`, of a sum or a product by the operands C is given."""
        if (
            isinstance(expr, ADD_TYPES | PRODUCT_TYPES) and not self.typed_operations
            and any(self._computed_bits(child) == 64 for child in expr.children)
        ):
            return 64
        return self._bits(expr)

    def _whole(self, expr: Any) -> bool:
        """Whether ``expr`` is made of counters, sizes and whole numbers alone."""
        if _is_literal(expr) or isinstance(expr, _HARDWARE):
            return True
        if isinstance(expr, VAR_TYPES):
            return expr.name in self._widths.inames or expr.name in self._widths.sizes
        children = _children(expr)
        return children is not None and all(map(self._whole, children))

    def _interval(self, expr: Any) -> Interval:
        """The least and the largest value of an integer expression."""
        if _is_literal(expr):
            return int(expr), int(expr)
        if isinstance(expr, _HARDWARE):
            return self._widths.axis(expr)
        if isinstance(expr, VAR_TYPES):
            name = expr.name
            if name in self.codegen_state.var_subst_map:
                return self._interval(self.codegen_state.var_subst_map[name])
            if name in self._widths.inames or name in self._widths.sizes:
                return self._widths.of(name)
        children = _children(expr) if self._whole(expr) else None
        if children is None:
            dtype = getattr(super().infer_type(expr), "numpy_dtype", None)
            if dtype is None or dtype.kind not in "iu" or dtype.itemsize > 4:
                return None
            info = np.iinfo(dtype)
            return int(info.min), int(info.max)
        parts = [self._interval(child) for child in children]
        if isinstance(expr, REMAINDER_TYPES):
            by = parts[1]
            return None if by is None or by[0] <= 0 else (0, by[1] - 1)
        if None in parts:
            return None
        if isinstance(expr, ADD_TYPES):
            return sum(low for low, _ in parts), sum(high for _, high in parts)
        if isinstance(expr, PRODUCT_TYPES):
            out = parts[0]
            for part in parts[1:]:
                ends = [a * b for a in out for b in part]
                out = min(ends), max(ends)
            return out
        if isinstance(expr, FLOORDIV_TYPES):
            over, by = parts
            if by[0] <= 0:
                return None
            ends = [a // b for a in over for b in by]
            return min(ends), max(ends)
        # a choice between them
        return min(low for low, _ in parts), max(high for _, high in parts)

    def _any_order_fits(self, expr: Any, children: tuple[Any, ...]) -> bool:
        """Whether 32 bits hold every partial result, in whatever order it is taken.

        loopy may still sort the terms of an affine subscript, and it leaves out a
        ``0`` that is added and a ``1`` that is multiplied by.
        """
        nothing = 0 if isinstance(expr, ADD_TYPES) else 1
        children = tuple(
            child for child in children if not (_is_literal(child) and child == nothing)
        )
        if len(children) <= 1:
            return True
        sizes = []
        for child in children:
            found = self._interval(child)
            if found is None:
                return False
            sizes.append(max(abs(found[0]), abs(found[1])))
        if isinstance(expr, ADD_TYPES):
            return sum(sizes) <= _MOST
        return math.prod(max(size, 1) for size in sizes) <= _MOST

    # }}}

    # {{{ what is written

    def infer_type(self, expr: Any) -> Any:
        """loopy's type, or 64 bits for the counters and sizes declared in 64."""
        out = super().infer_type(expr)
        if (
            self._wide and isinstance(out, NumpyType) and out.numpy_dtype == INT32
            and self._bits(expr) == 64
        ):
            out = NumpyType(INT64)
            self.codegen_state.seen_dtypes.add(out)
        return out

    def _converted(self, expr: Any, address: bool = False) -> Any:
        """A sum or a product, its operands converted where 32 bits may not do."""
        if not self._wide or not isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
            return expr
        if not address and not self._whole(expr):
            return expr if self._counting else self._as_data(expr)
        if super().infer_type(expr).numpy_dtype.kind != "i":
            return expr
        children = tuple(
            self._converted(child, address) if address else child
            for child in expr.children
        )
        bits = self._computed_bits if address else self._bits
        narrow = [child for child in children if bits(child) == 32]
        mixed = 0 < len(narrow) < len(children)
        enough = len(narrow) <= 1 or self._any_order_fits(expr, tuple(narrow))
        if not enough or (mixed and self.typed_operations):
            data = [k for k, child in enumerate(children)
                    if bits(child) == 32 and not _is_literal(child)]
            if not data and not enough:
                data = [k for k, child in enumerate(children) if _is_literal(child)][:1]
            children = tuple(
                TypeCast(INT64, child) if k in data else child
                for k, child in enumerate(children)
            )
        if all(a is b for a, b in zip(children, expr.children, strict=True)):
            return expr
        return type(expr)(children)

    def _as_data(self, expr: Any) -> Any:
        """A sum or a product with 32-bit data, which numpy wraps in 32 bits.

        ``z[i] * i`` has the type of ``z``, also where ``i`` is declared wider. In
        ``z[i] * i * y[i]`` that holds for the operands before the first wider one,
        because both C and numpy take them from the left.
        """
        if self.typed_operations:
            return expr
        wide = [self._bits(child) == 64 for child in expr.children]
        if not any(wide):
            return expr
        taken, dtype = 0, None
        for k in range(1, len(expr.children) + 1):
            front = expr.children[:k]
            if all(map(self._whole, front)):
                continue
            part = front[0] if k == 1 else type(expr)(front)
            found = getattr(super().infer_type(part), "numpy_dtype", None)
            if found is None or found.kind not in "iu" or found.itemsize != 4:
                break
            taken, dtype = k, found
        if taken < 2:
            return expr
        return type(expr)(tuple(
            TypeCast(dtype, child) if k < taken and wide[k] else child
            for k, child in enumerate(expr.children)
        ))

    def map_sum(self, expr: Any, type_context: Any) -> Any:
        return super().map_sum(self._converted(expr), type_context)

    def map_product(self, expr: Any, type_context: Any) -> Any:
        return super().map_product(self._converted(expr), type_context)

    def map_call(self, expr: Any, type_context: Any) -> Any:
        """The smaller of two integers, both in the wider of their types."""
        name = _extremum(expr) if self._wide else None
        if name and self._bits(expr) == 64:
            found = super().infer_type(expr).numpy_dtype
            if found.kind == "i":
                wide = NumpyType(INT64)
                a, b = (self.rec(each, "i", wide) for each in expr.parameters)
                return prim.If(prim.Comparison(a, "<" if name == "min" else ">", b),
                               a, b)
        return super().map_call(expr, type_context)

    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        address, counting = self._address, self._counting
        if address:
            self._address = False
            expr = self._converted(expr, address=True)
        self._counting = (
            (address or counting) and isinstance(expr, ADD_TYPES | PRODUCT_TYPES)
        )
        try:
            return super().rec(expr, *args, **kwargs)
        finally:
            self._counting = counting

    def map_subscript(self, expr: Any, type_context: Any) -> Any:
        # loopy hands the whole address, strides included, to the next rec
        self._address = self._wide and isinstance(expr.aggregate, VAR_TYPES)
        return super().map_subscript(expr, type_context)

    def map_linear_subscript(self, expr: Any, type_context: Any) -> Any:
        self._address = self._wide
        return super().map_linear_subscript(expr, type_context)

    def map_group_hw_index(self, expr: Any, type_context: Any) -> Any:
        if self._wide and self._bits(expr) == 64:
            return self._wide_axis(self.axes[0], expr)
        return super().map_group_hw_index(expr, type_context)

    def map_local_hw_index(self, expr: Any, type_context: Any) -> Any:
        if self._wide and self._bits(expr) == 64:
            return self._wide_axis(self.axes[1], expr)
        return super().map_local_hw_index(expr, type_context)

    def _wide_axis(self, spelled: str, expr: Any) -> Any:
        wide = self.kernel.target.dtype_to_typename(NumpyType(INT64))
        return prim.Variable(f"(({wide}) {spelled.format(self._axis_name(expr))})")

    def _axis_name(self, expr: Any) -> Any:
        return expr.axis

    def _index_arithmetic(self, dtype: Any, numerator: Any, denominator: Any) -> bool:
        if self._wide and dtype == INT64 and self._whole(numerator):
            dtype = self.kernel.index_dtype.numpy_dtype
        return super()._index_arithmetic(dtype, numerator, denominator)

    # }}}


class WideDeclarations:
    """Sizes and loop counters, declared as wide as :class:`WideAddresses` reads them.

    Mixed into a target's AST builder, before loopy's.
    """

    def _counter(self, codegen_state: Any, iname: str, dtype: Any, *ends: Any) -> Any:
        if not self.target.wide_sizes or dtype.numpy_dtype != INT32:
            return dtype
        mapper = self.get_expression_to_c_expression_mapper(codegen_state)
        if (
            self.target.narrows_sizes
            and widths_of(codegen_state.kernel).narrow(iname)
            and all(mapper._bits(end) == 32 for end in ends)
        ):
            return dtype
        return NumpyType(INT64)

    def emit_sequential_loop(
        self, codegen_state: Any, iname: str, iname_dtype: Any, lbound: Any,
        ubound: Any, inner: Any, hints: Any,
    ) -> Any:
        dtype = self._counter(codegen_state, iname, iname_dtype, lbound, ubound)
        return super().emit_sequential_loop(
            codegen_state, iname, dtype, lbound, ubound, inner, hints
        )

    def emit_initializer(
        self, codegen_state: Any, dtype: Any, name: str, val_str: Any, is_const: bool
    ) -> Any:
        """The one value of a loop that runs once."""
        dtype = self._counter(codegen_state, name, dtype)
        return super().emit_initializer(codegen_state, dtype, name, val_str, is_const)

    def arg_to_cgen_declarator(
        self, kernel: Any, passed_name: str, is_written: bool
    ) -> Any:
        import loopy as lp

        arg = kernel.arg_dict.get(passed_name)
        if isinstance(arg, lp.ValueArg):
            return self.get_value_arg_declarator(
                arg.name, NumpyType(argument_dtype(arg, kernel)), is_written
            )
        return super().arg_to_cgen_declarator(kernel, passed_name, is_written)
