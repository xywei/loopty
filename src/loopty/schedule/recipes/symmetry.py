"""Check a joint permutation of two axes in a finite vector sum."""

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
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.schedule.recipes._common import check_real, is_dense_arr
from loopty.verify.named import as_isl_set

__all__ = ["Permutation", "Reflection", "permute", "reflect"]


def _shape(schedule, entry):
    term = schedule.term
    if len(term.sizes) != 2 or term.requirements or term.post or entry.substitutions:
        raise ValueError("expected two independent extents without extra conditions")
    shape = {}
    for name, typ in term.params + term.temporaries:
        if (
            not is_dense_arr(typ)
            or len(typ.axes) != 1
            or not isinstance(typ.axes[0], VAR_TYPES)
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
    actual = as_isl_set(entry.get_inames_domain(insn.within_inames))
    space = actual.get_space()
    v, expected = isl.affs_from_space(space), isl.Set.universe(space)
    for index, size in axes.items():
        if size not in v or index not in v:
            raise ValueError(f"{insn.id} has no full axis for {size}")
        expected = expected & v[index].ge_set(v[0]) & v[index].lt_set(v[size])
    if not actual.is_equal(expected):
        raise ValueError(f"{insn.id} does not cover the full rectangle")


def _access(expr):
    if (
        not isinstance(expr, SUBSCRIPT_TYPES)
        or not isinstance(expr.aggregate, VAR_TYPES)
        or len(expr.index_tuple) != 1
        or not isinstance(expr.index_tuple[0], VAR_TYPES)
    ):
        raise ValueError("expected a direct one-dimensional access")
    return expr.aggregate.name, expr.index_tuple[0].name


def _sign(expr, read):
    if isinstance(expr, SUBSCRIPT_TYPES):
        return read(*_access(expr))
    if isinstance(expr, (int, float, np.integer, np.floating)) and math.isfinite(expr):
        return 1
    if isinstance(expr, ADD_TYPES):
        signs = {_sign(term, read) for term in expr.children}
        if len(signs) != 1:
            raise ValueError("sum mixes odd and even terms")
        return signs.pop()
    if isinstance(expr, PRODUCT_TYPES):
        return math.prod(_sign(term, read) for term in expr.children)
    if isinstance(expr, QUOTIENT_TYPES):
        return _sign(expr.numerator, read) * _sign(expr.denominator, read)
    if (
        isinstance(expr, CALL_TYPES)
        and isinstance(expr.function, VAR_TYPES)
        and len(expr.parameters) == 1
    ):
        sign = _sign(expr.parameters[0], read)
        fn = expr.function.name
        if fn in {"sinh", "sin"}:
            return sign
        if fn in {"cosh", "cos", "abs"} or (fn in {"sqrt", "exp", "log"} and sign == 1):
            return 1
    raise ValueError(f"cannot establish parity for {expr}")


def _check(schedule, output, inputs):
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
        raise ValueError("a permutation requires realize(output, tree=True)")
    if output not in params or params[output].dtype not in (Real, Real.reassoc):
        raise ValueError("expected a reassociable floating-point output")
    column = shape[output]
    (row,) = set(schedule.term.sizes) - {column}
    signs = dict(inputs)
    if len(signs) != len(inputs) or signs.keys() != params.keys() - {output}:
        raise ValueError("give each input array exactly one sign")
    if any(type(s) is not int or s not in (-1, 1) for s in signs.values()):
        raise ValueError("each sign must be +1 or -1")
    producers, init, update = {}, None, None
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
        axes, expr = {index: shape[name]}, insn.expression
        if name == output and init is not None:
            if (
                update is not None
                or init not in insn.depends_on
                or len(insn.within_inames) != 2
                or not isinstance(expr, ADD_TYPES)
                or len(expr.children) != 2
                or expr.children[0] != insn.assignee
            ):
                raise ValueError("expected one additive update after initialization")
            (other,) = insn.within_inames - {index}
            axes[other], expr, update = row, expr.children[1], insn.id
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
            output_sign = _sign(expr, read)
        else:
            if name in signs or name not in entry.temporary_variables:
                raise ValueError("each local array must have one defining assignment")
            signs[name] = _sign(expr, read)
            producers[name] = insn.id
    if update is None or set(producers) != set(entry.temporary_variables):
        raise ValueError("expected one sum with fully defined local arrays")
    return shape, tuple(sorted(signs.items())), output_sign


@dataclass(frozen=True)
class Permutation:
    """A bijection of a finite axis. Index i moves to image[i]."""

    image: tuple[int, ...]

    def __post_init__(self):
        image = tuple(self.image)
        if (
            not image
            or any(type(i) is not int and not isinstance(i, np.integer) for i in image)
            or set(image) != set(range(len(image)))
        ):
            raise ValueError("expected a nonempty permutation of 0 through n-1")
        object.__setattr__(self, "image", tuple(map(int, image)))

    def then(self, other: Permutation) -> Permutation:
        """Move each index by self, then by other."""
        if len(other.image) != len(self.image):
            raise ValueError("permutations must have the same extent")
        return Permutation(tuple(other.image[i] for i in self.image))

    def cycles(self) -> tuple[tuple[int, ...], ...]:
        """Each index once, with the smallest index first in each cycle."""
        seen, cycles = set(), []
        for start in range(len(self.image)):
            if start in seen:
                continue
            i, cycle = start, []
            while i not in seen:
                cycle.append(i)
                seen.add(i)
                i = self.image[i]
            cycles.append(tuple(cycle))
        return tuple(cycles)


@dataclass(frozen=True)
class _SignedSum:
    schedule: Schedule
    output: str
    parity: tuple[tuple[str, int], ...] = field(init=False)
    output_sign: int = field(init=False)
    _shape: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def _derive(self, inputs):
        shape, parity, output_sign = _check(self.schedule, self.output, inputs)
        object.__setattr__(self, "_shape", MappingProxyType(shape))
        object.__setattr__(self, "parity", parity)
        object.__setattr__(self, "output_sign", output_sign)

    def prepare(self, *, rtol, atol, **buffers):
        """Check fixed inputs and validate reconstruction against a full call."""
        for t in (rtol, atol):
            check_real(t, "expected finite nonnegative tolerances", strict=False)
        if buffers.keys() != dict(self.schedule.term.params).keys():
            raise ValueError("supply every array in the kernel signature")
        sizes, fixed = {}, {}
        for name, a in buffers.items():
            if type(a) is not np.ndarray or a.dtype != np.float64 or a.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional FP64 array")
            if not a.size or sizes.setdefault(self._shape[name], a.size) != a.size:
                raise ValueError(f"{name} needs a positive, matching extent")
            if name != self.output:
                x = a.copy()
                self._validate_input(name, x)
                x.flags.writeable = False
                fixed[name] = x
        out = buffers[self.output]
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("output needs contiguous writable storage")
        width = out.size
        indices, count, expand = self._reconstruction(width)
        whole, kernel = np.empty(width), self.schedule.compiled()
        kernel(**fixed, **{self.output: whole})
        reduced = {
            name: x[indices] if self._shape[name] == self._shape[self.output] else x
            for name, x in fixed.items()
        }
        values = np.empty(count)
        step = kernel.prepare(**reduced, **{self.output: values})
        check = np.empty_like(whole)
        expand(values, check)
        if (
            not np.isfinite(whole).all()
            or not np.isfinite(check).all()
            or not np.allclose(check, whole, rtol=rtol, atol=atol)
        ):
            raise ValueError("reconstructed FP64 result failed the full comparison")

        def store():
            if (
                out.shape != (width,)
                or out.dtype != np.float64
                or not out.flags.c_contiguous
                or not out.flags.writeable
            ):
                raise ValueError("output changed layout or permissions")
            expand(values, out)
            return {self.output: out}

        store()
        return lambda: (step(), store())[1]


@dataclass(frozen=True)
class Reflection(_SignedSum):
    """A jointly even sum with antisymmetric inputs and a contiguous half-grid."""

    def __post_init__(self):
        self._derive(
            tuple((n, -1) for n, _ in self.schedule.term.params if n != self.output)
        )
        if self.output_sign != 1:
            raise ValueError("the summand must be even under joint reversal")

    def _validate_input(self, name, x):
        if not np.isfinite(x).all() or not np.array_equal(x, -x[::-1]):
            raise ValueError(f"{name} must equal its negated reversal")

    def _reconstruction(self, width):
        split = (width + 1) // 2

        def expand(values, out):
            out[:split] = values
            out[split:] = values[: width // 2][::-1]

        return slice(split), split, expand


def reflect(schedule: Schedule, output) -> Reflection:
    """Specialize a jointly even vector sum for reflected input grids."""
    return Reflection(schedule, schedule._array(output, "reflect"))


@dataclass(frozen=True)
class _PermutedSum(_SignedSum):
    reduction: Permutation
    columns: Permutation
    inputs: tuple[tuple[str, int], ...]

    def __post_init__(self):
        if not all(isinstance(p, Permutation) for p in (self.reduction, self.columns)):
            raise TypeError("supply a Permutation for both reduction and columns")
        self._derive(self.inputs)

    @property
    def representatives(self) -> tuple[int, ...]:
        """One output index for each orbit of the column permutation."""
        return tuple(cycle[0] for cycle in self.columns.cycles())

    def _validate_input(self, name, x):
        action = (
            self.columns
            if self._shape[name] == self._shape[self.output]
            else self.reduction
        )
        if len(action.image) != len(x):
            raise ValueError(f"{name} extent differs from its permutation")
        if not np.isfinite(x).all() or not np.array_equal(
            x[list(action.image)], dict(self.parity)[name] * x
        ):
            raise ValueError(f"{name} fails the signed permutation")

    def _reconstruction(self, width):
        if width != len(self.columns.image):
            raise ValueError("output extent differs from the column permutation")
        cycles = self.columns.cycles()
        owners, factors = np.empty(width, dtype=np.intp), np.ones(width)
        for slot, cycle in enumerate(cycles):
            indices = list(cycle)
            owners[indices] = slot
            if self.output_sign < 0:
                if len(cycle) % 2:
                    factors[indices] = 0
                else:
                    factors[indices[1::2]] = -1

        def expand(values, out):
            np.take(values, owners, out=out, mode="clip")
            if self.output_sign < 0:
                np.multiply(out, factors, out=out)

        return [c[0] for c in cycles], len(cycles), expand


def permute(
    schedule: Schedule,
    output,
    *,
    reduction: Permutation,
    columns: Permutation,
    signs: Mapping,
) -> _PermutedSum:
    """Specialize a vector sum by a simultaneous signed permutation."""
    return _PermutedSum(
        schedule,
        schedule._array(output, "permute"),
        reduction,
        columns,
        tuple((schedule._array(a, "permute"), sign) for a, sign in signs.items()),
    )
