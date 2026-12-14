"""Check the simultaneous reflection of two axes in a finite vector sum.

The checker works on the scheduled Loopy assignments. Its parity argument
is over reals where every operation is defined. A prepared specialization
also checks the concrete FP64 result at the chosen tolerances.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as p
from lanky.prelude import Real
from loopy.kernel.array import FixedStrideArrayDimTag

from loopty import Schedule
from loopty.named import as_isl_set
from loopty.term import ArrType

__all__ = ["Reflection", "reflect"]


def _shape(schedule, entry):
    """Two independent symbolic extents, dense one-dimensional storage."""
    term = schedule.term
    if len(term.sizes) != 2 or term.requirements or term.post or entry.substitutions:
        raise ValueError("expected two independent extents without extra conditions")
    shape = {}
    for name, typ in term.params + term.temporaries:
        if (
            not isinstance(typ, ArrType)
            or typ.domain is not None
            or len(typ.axes) != 1
            or any(typ.ragged)
            or not isinstance(typ.axes[0], p.Variable)
            or typ.axes[0].name not in term.sizes
        ):
            raise ValueError(f"{name} needs one symbolic axis")
        size = typ.axes[0].name
        arg = entry.arg_dict.get(name, entry.temporary_variables.get(name))
        if (
            arg is None
            or arg.shape != (p.Variable(size),)
            or arg.dtype.numpy_dtype != np.float64
            or arg.offset != 0
            or not arg.dim_tags
            or not isinstance(arg.dim_tags[0], FixedStrideArrayDimTag)
            or arg.dim_tags[0].stride != 1
            or getattr(arg, "base_storage", None) is not None
            or getattr(arg, "base_indices", (0,)) != (0,)
            or getattr(arg, "initializer", None) is not None
        ):
            raise ValueError(f"{name} needs dense, unaliased FP64 storage")
        shape[name] = size
    if set(shape) != (entry.arg_dict.keys() - set(term.sizes)) | set(
        entry.temporary_variables
    ):
        raise ValueError("unexpected extra storage")
    return shape


def _full(entry, insn, axes):
    """Every index in [0, extent) once, for all positive extents."""
    actual = as_isl_set(entry.get_inames_domain(insn.within_inames))
    space = actual.get_space()
    v = isl.affs_from_space(space)
    expected = isl.Set.universe(space)
    for index, size in axes.items():
        if size not in v or index not in v:
            raise ValueError(f"{insn.id} has no full axis for {size}")
        expected = expected & v[index].ge_set(v[0]) & v[index].lt_set(v[size])
    if not actual.is_equal(expected):
        raise ValueError(f"{insn.id} does not cover the full rectangle")


def _access(expr):
    if (
        not isinstance(expr, p.Subscript)
        or not isinstance(expr.aggregate, p.Variable)
        or len(expr.index_tuple) != 1
        or not isinstance(expr.index_tuple[0], p.Variable)
    ):
        raise ValueError("expected a direct one-dimensional access")
    return expr.aggregate.name, expr.index_tuple[0].name


def _sign(expr, read):
    """Return +1 for even and -1 for odd under simultaneous index reversal."""
    if isinstance(expr, p.Subscript):
        return read(*_access(expr))
    if isinstance(expr, (int, float, np.integer, np.floating)) and math.isfinite(expr):
        return 1
    if isinstance(expr, p.Sum):
        signs = {_sign(term, read) for term in expr.children}
        if len(signs) != 1:
            raise ValueError("sum mixes odd and even terms")
        return signs.pop()
    if isinstance(expr, p.Product):
        return math.prod(_sign(term, read) for term in expr.children)
    if isinstance(expr, p.Quotient):
        return _sign(expr.numerator, read) * _sign(expr.denominator, read)
    if isinstance(expr, p.Call) and isinstance(expr.function, p.Variable):
        if len(expr.parameters) == 1:
            sign = _sign(expr.parameters[0], read)
            if expr.function.name in {"sinh", "sin"}:
                return sign
            if expr.function.name in {"cosh", "cos", "abs"}:
                return 1
            if expr.function.name in {"sqrt", "exp", "log"} and sign == 1:
                return 1
    raise ValueError(f"cannot establish parity for {expr}")


def _check(schedule, output):
    if schedule.target != "c" or any(
        step not in {"simd", "with_host_isa", "realize", "interchange"}
        for step, _, _ in schedule._steps
    ):
        raise ValueError("expected a dense host schedule with unchanged axes")
    schedule.require_buildable()
    entry = schedule.kernel.default_entrypoint
    shape = _shape(schedule, entry)
    params = dict(schedule.term.params)
    if output not in schedule.reassociated:
        raise ValueError("reflection requires realize(output, tree=True)")
    if output not in params or params[output].dtype not in (Real, Real.reassoc):
        raise ValueError("expected a reassociable floating-point output")
    column = shape[output]
    (row,) = set(schedule.term.sizes) - {column}
    signs = dict.fromkeys(params.keys() - {output}, -1)
    producers = {}
    init = update = None
    for insn in entry.instructions:
        if (
            not isinstance(insn, lp.Assignment)
            or insn.predicates
            or insn.atomicity
            or insn.reduction_inames()
        ):
            raise ValueError("expected unguarded pointwise assignments")
        name, index = _access(insn.assignee)
        if name not in shape or index not in insn.within_inames:
            raise ValueError("unrecognized storage map")
        axes = {index: shape[name]}
        expr = insn.expression
        if name == output and init is not None:
            if (
                update is not None
                or init not in insn.depends_on
                or len(insn.within_inames) != 2
                or not isinstance(expr, p.Sum)
                or len(expr.children) != 2
                or expr.children[0] != insn.assignee
            ):
                raise ValueError("expected one additive update after initialization")
            (other,) = insn.within_inames - {index}
            axes[other] = row
            expr = expr.children[1]
            update = insn.id
        elif len(insn.within_inames) != 1:
            raise ValueError("expected a pointwise producer or zero initializer")
        _full(entry, insn, axes)

        def read(array, axis):
            if array not in signs or axes.get(axis) != shape[array]:
                raise ValueError(f"cannot reflect {array}[{axis}]")
            if array in producers and producers[array] not in insn.depends_on:
                raise ValueError(f"missing dependency on {array}")
            return signs[array]

        if name == output and init is None:
            if not isinstance(expr, (int, float, np.number)) or expr != 0:
                raise ValueError("output needs a full zero initialization")
            init = insn.id
        elif name == output:
            if _sign(expr, read) != 1:
                raise ValueError("the summand must be even under joint reversal")
        else:
            if name in signs or name not in entry.temporary_variables:
                raise ValueError("each local array must have one defining assignment")
            signs[name] = _sign(expr, read)
            producers[name] = insn.id
    if update is None or set(producers) != set(entry.temporary_variables):
        raise ValueError("expected one sum with fully defined local arrays")
    return shape, tuple(sorted(signs.items()))


@dataclass(frozen=True)
class Reflection:
    """A checked parity derivation, conditional on antisymmetric input vectors."""

    schedule: Schedule
    output: str
    parity: tuple[tuple[str, int], ...] = field(init=False)
    _shape: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        shape, parity = _check(self.schedule, self.output)
        object.__setattr__(self, "_shape", MappingProxyType(shape))
        object.__setattr__(self, "parity", parity)

    def prepare(self, *, rtol, atol, **buffers):
        """Check fixed inputs and compare one full call before reusing a half call."""
        if any(not math.isfinite(t) or t < 0 for t in (rtol, atol)):
            raise ValueError("expected finite nonnegative tolerances")
        if buffers.keys() != dict(self.schedule.term.params).keys():
            raise ValueError("supply every array in the kernel signature")
        sizes = {}
        fixed = {}
        for name, a in buffers.items():
            if type(a) is not np.ndarray or a.dtype != np.float64 or a.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional FP64 array")
            if not a.size or sizes.setdefault(self._shape[name], a.size) != a.size:
                raise ValueError(f"{name} needs a positive, matching extent")
            if name != self.output:
                # Test the actual copy we keep, never the caller's mutable view.
                x = a.copy()
                if not np.isfinite(x).all() or not np.array_equal(x, -x[::-1]):
                    raise ValueError(f"{name} must equal its negated reversal")
                x.flags.writeable = False
                fixed[name] = x
        out = buffers[self.output]
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("output needs contiguous writable storage")
        width = out.size
        split = (width + 1) // 2
        whole = np.empty(width)
        kernel = self.schedule.compiled()
        kernel(**fixed, **{self.output: whole})
        prefix = {
            name: x[:split] if self._shape[name] == self._shape[self.output] else x
            for name, x in fixed.items()
        }
        half = np.empty(split)
        step = kernel.prepare(**prefix, **{self.output: half})
        if not np.isfinite(whole).all() or not np.allclose(
            whole,
            np.concatenate((half, half[: width // 2][::-1])),
            rtol=rtol,
            atol=atol,
        ):
            raise ValueError("reflected FP64 result failed the full comparison")

        def store():
            if (
                out.shape != (width,)
                or out.dtype != np.float64
                or not out.flags.c_contiguous
                or not out.flags.writeable
            ):
                raise ValueError("output changed layout or permissions")
            out[:split] = half
            out[split:] = half[: width // 2][::-1]
            return {self.output: out}

        def run():
            step()
            return store()

        store()
        return run


def reflect(schedule: Schedule, output) -> Reflection:
    """Specialize a jointly even vector sum for reflected input grids."""
    return Reflection(schedule, schedule._array(output, "reflect"))
