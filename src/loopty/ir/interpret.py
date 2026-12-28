"""The term interpreter: what a traced term computes, run with numpy semantics."""

from __future__ import annotations

import builtins
import functools
import operator
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import (
    Abs,
    Extremum,
    init_args,
    render,
    structurally_equal,
)

from loopty.ir.arr import Arr
from loopty.ir.contract import (
    CONVERSIONS,
    convert_scalar,
    counts_family,
    native_copy,
    native_scalar,
    native_storage,
    read_storage,
    resolve_sizes,
    stored_row_counts,
)
from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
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
    Cast,
)
from loopty.ir.flow import _bound_rows, bounds_dimension, ragged_bound_params
from loopty.ir.library import native_function
from loopty.ir.names import check_names, rename
from loopty.ir.promotion import closed_constant
from loopty.ir.term import (
    Access,
    ArrType,
    Reduction,
    Stmt,
    Term,
    declared_layout,
    subtracted,
)
from loopty.ir.trace import Masked, accesses_in, reductions_in
from loopty.ir.trace.guards import asked_first
from loopty.math import (
    bit_and_native,
    bit_or_native,
    bit_xor_native,
    clz32_native,
    clz64_native,
    clz_native,
    erf_native,
    erfc_native,
    exp1_native,
    from_bf16_native,
    integer_power,
    lshift_native,
    popcount32_native,
    popcount64_native,
    popcount_native,
    rshift_native,
)

__all__ = ["CheckFailed", "InterpretError", "TooLarge", "Touch", "interpret"]


class InterpretError(RuntimeError):
    """A term the interpreter cannot give a meaning to, with the reason."""


class TooLarge(InterpretError):
    """More statement instances than the caller allowed."""


class CheckFailed(ValueError):
    """A checked point of a program found a cell its requirement excludes."""


class _Unknown(Exception):
    """A name with no value yet: a loop variable of a level not reached."""


#: The most points a reduction's domain is enumerated in one go to be read
#: from a table (:meth:`_Run._table`) when no limit bounds the run.
TABLE_POINTS = 200_000


#: The functions a term may call, by the name loopy resolves against the
#: target's math library, and the numpy function that computes the same thing.
_FUNCTIONS = {
    "sqrt": np.sqrt,
    "exp": np.exp,
    "exp2": np.exp2,
    "log": np.log,
    "log2": np.log2,
    "log10": np.log10,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    # The C library's error functions, which numpy lacks: loopty.math's, cell
    # by cell, as the native run computes them.
    "erf": erf_native,
    "erfc": erfc_native,
    "exp1": exp1_native,
    "isfinite": np.isfinite,
    "rint": np.rint,
    "bit_and": bit_and_native,
    "bit_or": bit_or_native,
    "bit_xor": bit_xor_native,
    "lshift": lshift_native,
    "rshift": rshift_native,
    "popcount": popcount_native,
    "popcount32": popcount32_native,
    "popcount64": popcount64_native,
    "clz": clz_native,
    "clz32": clz32_native,
    "clz64": clz64_native,
    "from_bf16": from_bf16_native,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "fabs": np.fabs,
    # Python's, as a body calls it: a Python int, a loop variable's, stays
    # one, and a numpy scalar's is numpy's.
    "abs": builtins.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "pow": np.power,
    "fmin": np.fmin,
    "fmax": np.fmax,
    # loopty.math's complex parts, which numpy gives a number that is not
    # complex too: itself, 0 and itself.
    "real": np.real,
    "imag": np.imag,
    "conj": np.conj,
    # loopty.math's integer power, multiplied out as loopy multiplies it.
    "ipow": integer_power,
    # Explicit scalar cast: loopty.math.cast(value, dtype_prototype)
    "cast": lambda value, proto: convert_scalar(proto.dtype, value),
    # A scalar a called kernel converts into its sort's storage, as its
    # contract does natively (loopty.ir.calls): np.float32 and the rest.
    **{
        name: functools.partial(convert_scalar, dtype)
        for name, dtype in CONVERSIONS.items()
    },
}

_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}

_BINARY = (
    (QUOTIENT_TYPES, operator.truediv),
    (FLOORDIV_TYPES, operator.floordiv),
    (REMAINDER_TYPES, operator.mod),
)


def _is_row(expr: Any, counts: str, row: Any) -> bool:
    """Whether ``expr`` is ``counts[row]``, compared as syntax trees."""
    if not (
        isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES)
    ):
        return False
    index = expr.index
    if isinstance(index, tuple):
        if len(index) != 1:
            return False
        index = index[0]
    return expr.aggregate.name == counts and structurally_equal(index, row)


def interpret(
    term: Term,
    arguments: Mapping[str, Any],
    limit: int | None = None,
    *,
    log: list[Touch] | None = None,
) -> dict[str, np.ndarray]:
    """Run ``term`` on ``arguments``, in place, and return what it wrote."""
    return _Run(term, arguments, log).run(limit)


@dataclass(frozen=True)
class Touch:
    """One cell one statement instance touched, as :func:`interpret` logs it."""

    stmt: str
    coords: tuple[int, ...]
    array: str
    cell: tuple[Any, ...]
    kind: str
    value: Any = None
    # The source subscript identifies one of several reads of the same array.
    indices: tuple[Any, ...] | None = field(default=None, compare=False, repr=False)


def _storage(value: Any, typ: ArrType, written: bool) -> Arr:
    """The runtime array the interpreter reads and writes for one argument."""
    if isinstance(value, np.ndarray) and not isinstance(value, Arr):
        value = Arr(value)
    if not isinstance(value, Arr):
        raise InterpretError(f"an array parameter was given {value!r}")
    want = None if written else read_storage(typ.dtype, value.numpy().dtype)
    return value if want is None else native_copy(value, want)


def _key(indices: Sequence[Any], array: Arr | None = None) -> Any:
    """A source subscript, removing the fixed-rank padding of a union piece."""
    if array is not None and array.domain is not None and array.domain.union:
        rank = array._point_rank(indices)
        if any(indices[rank:]):
            raise InterpretError(
                f"the union point {tuple(indices)} has nonzero padding"
            )
        indices = indices[:rank]
    return indices[0] if len(indices) == 1 else tuple(indices)


@dataclass
class _Member:
    """One statement as the walk of the loop tree has reached it."""

    index: int
    stmt: Stmt
    order: tuple[int, ...]
    env: dict[str, int]
    space: isl.Set | None
    pending: dict[str, Any]
    levels: dict[str, int]
    points: list[tuple[int, ...]] | None = None
    read: dict[str, int] = field(default_factory=dict)

    def at(
        self,
        env: dict[str, int],
        *,
        space: isl.Set | None = None,
        points: list[tuple[int, ...]] | None = None,
    ) -> _Member:
        """This statement one iteration further down, at ``env``."""
        return replace(
            self,
            env=env,
            space=space,
            pending=dict(self.pending),
            points=points,
            read=dict(self.read),
        )


class _Run:
    """One interpretation: the arguments, the sizes, and the values of names."""

    def __init__(
        self,
        term: Term,
        arguments: Mapping[str, Any],
        log: list[Touch] | None = None,
    ) -> None:
        self.term = term
        #: Where the cells touched are logged (see :func:`interpret`), and
        #: the instance running now, ``(statement id, coordinates)``.
        self.log = log
        self.current: tuple[str, tuple[int, ...]] | None = None
        self._subgroup_lane: int = 0
        self._subgroup_ballot_values: dict[int, np.uint32] = {}
        written = {stmt.assignee.array for stmt in term.stmts}
        self.arrays: dict[str, Arr] = {}
        self.scalars: dict[str, Any] = {}
        #: The dtype each written array's elements are read in where it is
        #: stored otherwise: an ``int32`` array of ``Fin[m]`` is read as
        #: ``int64``, as the native run reads it (#121).
        self.read_as: dict[str, np.dtype] = {}
        for name, typ in term.params:
            if name not in arguments:
                raise InterpretError(f"no argument was given for {name}")
            value = arguments[name]
            if isinstance(typ, ArrType):
                self.arrays[name] = _storage(value, typ, name in written)
                if name in written:
                    want = read_storage(typ.dtype, self.arrays[name].numpy().dtype)
                    if want is not None:
                        self.read_as[name] = want
            else:
                self.scalars[name] = native_scalar(typ, value)
        for name, owner in term.stored_counts:
            physical = stored_row_counts(owner, arguments, written)
            self.arrays[name] = Arr.from_numpy(physical)
        layouts = declared_layout(term.params, term.offsets)
        for name, (counts, offsets) in layouts.items():
            array = self.arrays[name]
            if array.is_ragged or offsets is not None:
                self.arrays[name] = array.through(
                    self.arrays.get(counts) if counts else None,
                    self.arrays.get(offsets) if offsets else None,
                )
        self.sizes = resolve_sizes(dict(term.params), arguments)
        # A size no array gives alone, d of Fin[n + d], given by name.
        for name in set(term.sizes) & set(arguments):
            raw_size = arguments[name]
            if isinstance(raw_size, bool | np.bool_) or not isinstance(
                raw_size, int | np.integer
            ):
                raise TypeError(
                    f"size argument {name!r} must be an integer, "
                    f"got {type(raw_size).__name__}"
                )
            ival = int(raw_size)
            if ival < 0:
                raise ValueError(
                    f"size argument {name!r} must be non-negative, got {ival}"
                )
            if name in self.sizes and self.sizes[name] != ival:
                raise ValueError(
                    f"size argument {name!r}={ival} disagrees with "
                    f"inferred {name!r}={self.sizes[name]}"
                )
            self.sizes[name] = ival
        for name, typ in term.temporaries:
            self.arrays[name] = self._temporary(name, typ)
        for name, values in term.tables:
            self.arrays[name] = Arr(values.values)
        self.reflected = dict(term.reflected)
        # Hand-written terms spell a ragged length as cnt_r without recording
        # the reflection. Read it from the same live layout as the lowering.
        families = {
            counts_family(typ): name for name, typ in term.params
            if isinstance(typ, ArrType) and any(typ.ragged)
        }
        bounds = ragged_bound_params(term) if families else {}
        from lanky.ir import Subscript, Var

        rows = {
            symbol: (counts, Var(iname))
            for symbol, (counts, iname) in bounds.items()
        }
        #: The row lengths the body reads as values, ``val.dom[r].size``,
        #: which are read from the same layout at any row (:meth:`variable`).
        self.lengths = term.lengths_read
        if families and self.lengths:
            found = _bound_rows(term)
            rows.update(
                (symbol, found[symbol])
                for symbol in sorted(self.lengths)
                if symbol not in rows
            )
        for symbol, (counts, row) in rows.items():
            # Built and compared as trees: a row the body spells, r + 1, is a
            # lanky term, whose == is a proposition and not a bool.
            entry = Subscript(Var(counts), row)
            if symbol in self.reflected and (
                counts in self.arrays
                or not _is_row(self.reflected[symbol], counts, row)
            ):
                continue
            array = families[counts]
            _count_arg, offsets = layouts.get(array, (None, None))
            if counts in self.arrays:
                length = entry
            elif offsets is not None:
                starts = Var(offsets)
                length = Subscript(starts, row + 1) - Subscript(starts, row)
            elif self.arrays[array].is_ragged:
                self.arrays[counts] = Arr(self.arrays[array].counts)
                length = entry
            else:
                continue
            self.reflected[symbol] = length
        #: The arrays the term writes, which a bound can read.
        self.written = written
        #: The work allowed (see :func:`interpret`) and the work done so far.
        self.limit: int | None = None
        self.spent = 0
        #: The sizes and scalars a domain may name (:meth:`_known`), which
        #: do not change while the term runs.
        self.known: dict[str, Any] | None = None
        #: A reduction's points, by the cells of its domain each statement
        #: instance fixes (:meth:`_table`), for each domain and each value of
        #: its parameters: the domain, and the table or ``None`` for none.
        self.tables: dict[tuple[Any, ...], tuple[isl.Set, Any]] = {}

    def _temporary(self, name: str, typ: ArrType) -> Arr:
        """A buffer for one of a program's own arrays, at the arguments' sizes."""
        if any(typ.ragged):
            raise InterpretError(f"the temporary {name} is ragged")
        dtype = native_storage(typ.dtype) or np.dtype(np.float64)
        if typ.domain is not None:
            # The interpreter reads the same logical points in either layout.
            needed = typ.domain.size_names()
            missing = sorted(needed - set(self.sizes))
            if missing:
                raise InterpretError(
                    f"the temporary {name} is over {typ.domain}, and the arguments "
                    f"fix no {', '.join(missing)}"
                )
            sizes = {size: int(self.sizes[size]) for size in needed}
            storage = dict(self.term.temporary_storage).get(name, typ.layout or "box")
            return Arr.zeros(typ.domain, dtype=dtype, storage=storage, **sizes)
        try:
            from loopty.ir.expr import eval_expr

            shape = tuple(int(eval_expr(axis, dict(self.sizes))) for axis in typ.axes)
        except Exception as exc:  # noqa: BLE001 - said as the reason
            raise InterpretError(
                f"the temporary {name} has no shape at the sizes "
                f"{dict(self.sizes)}: {exc}"
            ) from exc
        return Arr(np.zeros(shape, dtype=dtype))

    # {{{ running

    def spend(self) -> None:
        """Count one statement instance or one reduction term against the limit."""
        self.spent += 1
        if self.limit is not None and self.spent > self.limit:
            raise TooLarge(
                f"more than {self.limit} statement instances and reduction terms"
            )

    def enumerate(
        self, space: isl.Set, positions: Sequence[int]
    ) -> list[tuple[int, ...]]:
        """:func:`_enumerate` under the limit, checked before a point is visited."""
        if self.limit is not None and not space.is_empty() and space.is_bounded():
            if _box_volume(space) > self.limit - self.spent:
                raise TooLarge(
                    f"more than {self.limit} statement instances and reduction terms"
                )
        return _enumerate(space, positions)

    def run(self, limit: int | None) -> dict[str, np.ndarray]:
        """Every instance of every statement, in the order of the source schedule."""
        self.limit = limit
        known = self._known()
        members = [
            self.member(index, stmt, known)
            for index, stmt in enumerate((*self.term.stmts, *self.term.evaluations))
        ]
        if limit is not None:
            # The domains no array bounds have their points fixed by the sizes,
            # so their boxes bound the work before anything runs, as they
            # always did; the others are counted as their loops are reached.
            boxes = sum(
                _box_volume(member.space)
                for member in members
                if not member.pending
                and not member.space.is_empty()
                and member.space.is_bounded()
            )
            if boxes > limit:
                raise TooLarge(
                    f"more than {limit} statement instances and reduction terms"
                )
        self.block(members, 0)
        for flag, message in self.term.checks:
            # A checked point of a program (loopty.ir.compose): its statement set
            # the flag where a cell failed, every later statement was guarded
            # by it, and the run stops here as the compiled one does.
            if self.arrays[flag].numpy().reshape(-1)[0]:
                raise CheckFailed(message)
        return {
            name: self.arrays[name].numpy()
            for name in dict.fromkeys(stmt.assignee.array for stmt in self.term.stmts)
        }

    def member(self, index: int, stmt: Stmt, known: Mapping[str, Any]) -> _Member:
        """One statement at the start of the run: its domain at the known sizes."""
        names = tuple(stmt.domain.get_var_names(isl.dim_type.set))
        if names != tuple(stmt.inames):
            raise InterpretError(
                f"the domain of {stmt.id} has the dimensions {', '.join(names)}, "
                f"and the statement runs in the loops {', '.join(stmt.inames)}"
            )
        stmt, given = self.read_apart(stmt)
        domain = stmt.domain
        space = domain
        for position, name in enumerate(names):
            if name in known:
                space = space.fix_val(isl.dim_type.set, position, int(known[name]))
        pending: dict[str, Any] = {}
        levels: dict[str, int] = {}
        for position, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            if name in known:
                space = _fix_param(space, name, known[name])
            elif name in self.reflected:
                expr = self.reflected[name]
                bounded = [
                    level
                    for level in range(len(names))
                    if bounds_dimension(domain, level, position)
                ]
                pending[name] = expr
                levels[name] = given.get(
                    name, bounded[0] if bounded else len(names)
                )
            else:
                raise InterpretError(
                    f"the domain {domain} has a parameter {name} that no argument "
                    "gives a value"
                )
        return _Member(
            index=index,
            stmt=stmt,
            order=stmt.order or (0,) * (len(stmt.inames) + 1),
            env={},
            space=space,
            pending=pending,
            levels=levels,
        )

    def read_apart(self, stmt: Stmt) -> tuple[Stmt, dict[str, int]]:
        """``stmt`` with a written bound read where each loop and sum starts."""
        domain = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
        names = tuple(stmt.inames)
        sums = reductions_in((stmt.expr, stmt.guard))
        # The parameter each loop reads a bound as, by depth, and the sums'.
        loops: dict[str, dict[int, str]] = {}
        summed: dict[str, str] = {}
        for position, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            expr = self.reflected.get(name)
            if expr is None:
                continue
            if not {access.array for access in accesses_in(expr)} & self.written:
                continue
            bounded = [
                level
                for level in range(len(names))
                if bounds_dimension(domain, level, position)
            ]
            if not bounded:
                continue
            loops[name] = {bounded[0]: name}
            for level in bounded[1:]:
                loops[name][level] = self.copy_of(name, f"{name}__{names[level]}")
            if sums:
                summed[name] = self.copy_of(name, f"{name}__sum")
        if not loops:
            return stmt, {}
        levels = {
            reading: level
            for copies in loops.values()
            for level, reading in copies.items()
        }

        def of_loops(domain: isl.Set) -> isl.Set:
            for name, copies in loops.items():

                def of_loop(
                    constraint: isl.Constraint, name: str = name, copies: Any = copies
                ) -> str:
                    level = _innermost(constraint)
                    return name if level is None else copies.get(level, name)

                domain = _read_apart(domain, name, of_loop)
            return domain

        domain = of_loops(domain)
        if stmt.loop_domain is not None:
            domain = _intersected(
                domain, _narrowing(stmt.domain, stmt.loop_domain, loops, stmt.id)
            )
        if not summed:
            return replace(stmt, domain=domain), levels

        known = {*self.sizes, *self.scalars, *self.reflected}

        def rewrite(node: Reduction) -> isl.Set:
            """The domain of one sum of the statement, its readings apart."""
            out = node.domain if node.loop_domain is None else node.loop_domain
            own = out.dim(isl.dim_type.set) - len(node.inames)
            binders = [
                position
                for position, param in enumerate(out.get_var_names(isl.dim_type.param))
                if param not in known
            ]
            for name in summed:
                if out.find_dim_by_name(isl.dim_type.param, name) < 0:
                    continue
                copies = loops[name]

                def of_sum(
                    constraint: isl.Constraint, name: str = name, copies: Any = copies
                ) -> str:
                    level = _innermost(constraint)
                    if level is not None:
                        return summed[name] if level >= own else copies.get(level, name)
                    # A binder of an enclosing sum is a parameter here, and the
                    # bound of it is that sum's reading.
                    if any(
                        not constraint.get_coefficient_val(
                            isl.dim_type.param, k
                        ).is_zero()
                        for k in binders
                    ):
                        return summed[name]
                    return name

                out = _read_apart(out, name, of_sum)
            if node.loop_domain is not None:
                out = _intersected(
                    out,
                    _narrowing(
                        node.domain,
                        node.loop_domain,
                        {name: {} for name in summed},
                        f"the sum over {', '.join(node.inames)} in {stmt.id}",
                    ),
                )
            return out

        return (
            replace(
                stmt,
                domain=domain,
                expr=_with_domains(stmt.expr, rewrite),
                guard=_with_domains(stmt.guard, rewrite),
            ),
            levels,
        )

    def copy_of(self, name: str, spelled: str) -> str:
        """A fresh parameter that reads what the reflected bound ``name`` reads."""
        taken = {*self.sizes, *self.scalars, *self.reflected, *self._bound_names()}
        while spelled in taken:
            spelled += "_"
        self.reflected[spelled] = self.reflected[name]
        return spelled

    def _bound_names(self) -> set[str]:
        """Every loop variable and sum binder of the term."""
        names: set[str] = set()
        for stmt in self.term.stmts:
            names.update(stmt.inames)
            for node in reductions_in((stmt.expr, stmt.guard)):
                names.update(node.inames)
        return names

    def block(self, members: Sequence[_Member], level: int) -> None:
        """The statements and loops of one level of the loop tree, in order."""
        items: dict[tuple[int, bool], list[_Member]] = {}
        for member in members:
            nested = len(member.stmt.inames) > level
            position = member.order[level] if level < len(member.order) else 0
            items.setdefault((position, nested), []).append(member)
        for (_position, nested), group in sorted(items.items(), key=lambda i: i[0]):
            if nested:
                self.loop(group, level)
            else:
                for member in group:
                    self.instance(member)

    def loop(self, members: Sequence[_Member], level: int) -> None:
        """One loop, from where it starts: its bounds, then its iterations."""
        values: set[int] = set()
        prepared: list[tuple[_Member, Any]] = []
        for member in members:
            if member.points is None:
                self.read_bounds(member, level)
            if member.points is None and not member.pending:
                count = member.space.dim(isl.dim_type.set)
                member.points = self.enumerate(member.space, range(level, count))
                member.space = None
            if member.points is not None:
                tails: dict[int, list[tuple[int, ...]]] = {}
                for point in member.points:
                    tails.setdefault(point[0], []).append(point[1:])
                values.update(tails)
                prepared.append((member, tails))
                continue
            assert member.space is not None
            shadow = member.space.project_out(
                isl.dim_type.set,
                level + 1,
                member.space.dim(isl.dim_type.set) - level - 1,
            )
            for name in member.pending:
                shadow = shadow.project_out(
                    isl.dim_type.param,
                    shadow.find_dim_by_name(isl.dim_type.param, name),
                    1,
                )
            candidates = {value for (value,) in self.enumerate(shadow, [level])}
            values.update(candidates)
            prepared.append((member, candidates))
        sorted_values = sorted(values)
        if self._is_subgroup_lane_loop(members, level):
            self._run_subgroup_loop(prepared, sorted_values, level)
            return
        for value in sorted_values:
            inside: list[_Member] = []
            for member, at in prepared:
                if value not in at:
                    continue
                env = {**member.env, member.stmt.inames[level]: value}
                if isinstance(at, dict):
                    inside.append(member.at(env, points=at[value]))
                else:
                    assert member.space is not None
                    space = member.space.fix_val(isl.dim_type.set, level, value)
                    inside.append(member.at(env, space=space))
            self.block(inside, level + 1)

    @staticmethod
    def _subgroup_ballot_calls(expr: Any) -> list[prim.Call]:
        if expr is None:
            return []
        from loopty.backends.exprs import walk

        return [
            node
            for node in walk(expr)
            if isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name == "subgroup_ballot"
            and len(node.parameters) == 1
        ]

    @staticmethod
    def _is_subgroup_lane_loop(members: Sequence[_Member], level: int) -> bool:
        from loopty.ir.subgroup import _expr_uses_subgroup

        return any(
            len(member.stmt.inames) == level + 1
            and (
                _expr_uses_subgroup(member.stmt.expr)
                or _expr_uses_subgroup(member.stmt.guard)
            )
            for member in members
        )

    def _run_subgroup_loop(
        self,
        prepared: Sequence[tuple[_Member, Any]],
        sorted_values: Sequence[int],
        level: int,
    ) -> None:
        """Execute a subgroup lane loop in 32-lane lockstep chunks."""
        from loopty.ir.subgroup import SUBGROUP_SIZE

        ordered_members = sorted(
            prepared,
            key=lambda item: (
                item[0].order[level + 1]
                if level + 1 < len(item[0].order)
                else 0
            ),
        )
        prev_lane = self._subgroup_lane
        prev_ballots = self._subgroup_ballot_values
        try:
            for start in range(0, len(sorted_values), SUBGROUP_SIZE):
                chunk = sorted_values[start : start + SUBGROUP_SIZE]
                for member, at in ordered_members:
                    active_lanes: list[tuple[int, _Member]] = []
                    for lane_idx, value in enumerate(chunk):
                        if value not in at:
                            continue
                        env = {**member.env, member.stmt.inames[level]: value}
                        if isinstance(at, dict):
                            sub = member.at(env, points=at[value])
                        else:
                            assert member.space is not None
                            space = member.space.fix_val(isl.dim_type.set, level, value)
                            sub = member.at(env, space=space)
                        active_lanes.append((lane_idx, sub))
                    if not active_lanes:
                        continue
                    ballots = [
                        *self._subgroup_ballot_calls(member.stmt.expr),
                        *self._subgroup_ballot_calls(member.stmt.guard),
                    ]
                    masks: dict[int, np.uint32] = {}
                    for call_node in ballots:
                        if id(call_node) in masks:
                            continue
                        pred_expr = call_node.parameters[0]
                        mask = 0
                        for lane_idx, sub in active_lanes:
                            self._subgroup_lane = lane_idx & 31
                            point = {**sub.read, **sub.env}
                            if self.truth(pred_expr, point):
                                mask |= 1 << (lane_idx & 31)
                        masks[id(call_node)] = np.uint32(mask)
                    self._subgroup_ballot_values = masks
                    for lane_idx, sub in active_lanes:
                        self._subgroup_lane = lane_idx & 31
                        self.block([sub], level + 1)
        finally:
            self._subgroup_lane = prev_lane
            self._subgroup_ballot_values = prev_ballots

    def read_bounds(self, member: _Member, level: int) -> None:
        """Read the reflected bounds of ``member`` that are due at ``level``."""
        assert member.space is not None
        for name, expr in list(member.pending.items()):
            if member.levels[name] > level:
                continue
            try:
                value = self.value(expr, member.env)
            except _Unknown:
                continue
            member.space = _fix_param(member.space, name, value)
            member.read[name] = value
            del member.pending[name]

    def instance(self, member: _Member) -> None:
        """Run one statement at the point the walk has reached, if it has one."""
        if member.points is not None:
            if not member.points:
                return
        else:
            assert member.space is not None
            self.read_bounds(member, len(member.stmt.inames))
            if member.pending:
                raise InterpretError(
                    "the domain parameters "
                    + ", ".join(member.pending)
                    + " are still unknown once every loop variable has a value"
                )
            if member.space.is_empty():
                return
        self.spend()
        stmt, point = member.stmt, {**member.read, **member.env}
        if self.log is not None:
            self.current = (stmt.id, tuple(int(point[name]) for name in stmt.inames))
        try:
            if stmt.guard is not None and not self.truth(stmt.guard, point):
                return
            value = self.value(stmt.expr, point)
            if stmt.kind == "evaluate":
                return
            indices = [self.index(i, point) for i in stmt.assignee.indices]
            array = self.arrays[stmt.assignee.array]
            array[_key(indices, array)] = value
            if self.current is not None:
                self._touched(
                    stmt.assignee.array, indices, "write", value, stmt.assignee.indices
                )
        finally:
            self.current = None

    def _touched(
        self, array: str, indices: Sequence[Any], kind: str, value: Any,
        subscript: Sequence[Any],
    ) -> None:
        """Log one cell the running instance touched (see :func:`interpret`)."""
        assert self.log is not None and self.current is not None
        cell = tuple(
            int(index) if isinstance(index, int | np.integer) else index
            for index in indices
        )
        self.log.append(
            Touch(*self.current, array, cell, kind, value, tuple(subscript))
        )

    def _known(self) -> dict[str, Any]:
        """The sizes and the numeric scalars, which a domain may name."""
        if self.known is None:
            self.known = self._sizes_and_scalars()
        return self.known

    def _sizes_and_scalars(self) -> dict[str, Any]:
        """:meth:`_known`, worked out."""
        out: dict[str, Any] = dict(self.sizes)
        for name, value in self.scalars.items():
            if isinstance(value, bool | np.bool_):
                continue
            if isinstance(value, int | np.integer):
                out.setdefault(name, int(value))
            elif isinstance(value, float | np.floating):
                out.setdefault(name, value)
        return out

    # }}}

    # {{{ the points of a domain

    def points(
        self, domain: isl.Set, known: Mapping[str, int]
    ) -> Iterator[dict[str, int]]:
        """The points of ``domain`` in lexicographic order, as name-value maps."""
        names = domain.get_var_names(isl.dim_type.set)
        params = domain.get_var_names(isl.dim_type.param)
        if all(name in known for name in params):
            table = self._table(domain, names, params, known)
            if table is not None:
                yield from table
                return
        space = domain
        env = dict(known)
        for position, name in enumerate(names):
            if name in env:
                space = space.fix_val(isl.dim_type.set, position, int(env[name]))
        pending: dict[str, Any] = {}
        for name in params:
            if name in env:
                space = _fix_param(space, name, env[name])
            elif name in self.reflected:
                pending[name] = self.reflected[name]
            else:
                raise InterpretError(
                    f"the domain {domain} has a parameter {name} that no argument "
                    "gives a value"
                )
        free = [k for k, name in enumerate(names) if name not in env]
        if pending:
            # _known supplied Python integers to fix isl parameters. Reflected
            # bounds such as cnt[s + 1] must compute in s's native dtype.
            for name, value in self.scalars.items():
                if name in env and isinstance(value, np.integer):
                    env[name] = value
        yield from self._walk(space, names, free, 0, env, pending)

    def _table(
        self,
        domain: isl.Set,
        names: Sequence[str],
        params: Sequence[str],
        known: Mapping[str, Any],
    ) -> list[dict[str, Any]] | None:
        """:meth:`points` of a domain all of whose parameters ``known`` gives."""
        fixed = tuple(k for k, name in enumerate(names) if name in known)
        try:
            key = (id(domain), fixed, tuple(known[name] for name in params))
            entry = self.tables.get(key)
        except TypeError:  # a value that cannot be hashed
            return None
        if entry is None or entry[0] is not domain:
            entry = (domain, self._group(domain, params, known, fixed))
            self.tables[key] = entry
        groups = entry[1]
        if groups is None:
            return None
        found = groups.get(tuple(int(known[names[k]]) for k in fixed))
        if found is None:
            return []
        volume, tails = found
        if (
            self.limit is not None
            and len(fixed) < len(names)
            and volume > self.limit - self.spent
        ):
            raise TooLarge(
                f"more than {self.limit} statement instances and reduction terms"
            )
        free = [name for k, name in enumerate(names) if k not in fixed]
        out = []
        for tail in tails:
            values = dict(zip(free, tail, strict=True))
            out.append(
                {
                    name: known[name] if name in known else values[name]
                    for name in names
                }
            )
        return out

    def _group(
        self,
        domain: isl.Set,
        params: Sequence[str],
        known: Mapping[str, Any],
        fixed: Sequence[int],
    ) -> dict[tuple[int, ...], tuple[int, list[tuple[int, ...]]]] | None:
        """What :meth:`_table` reads: each instance's box and points, or ``None``."""
        space = domain
        for name in params:
            space = _fix_param(space, name, known[name])
        if space.is_empty():
            return {}
        if not space.is_bounded():
            return None
        room = TABLE_POINTS if self.limit is None else self.limit - self.spent
        if _box_volume(space) > room:
            return None
        count = space.dim(isl.dim_type.set)
        free = [k for k in range(count) if k not in fixed]
        leading = list(fixed) == list(range(len(fixed)))
        split = _product(space, len(fixed)) if leading else None
        if split is not None:
            # the sum's points are the same at every instance: two short
            # enumerations instead of one of every pair
            head, tail = split
            tails = _enumerate(tail, range(len(free)))
            entry = (_volume(tails, len(free)), tails)
            return {key: entry for key in _enumerate(head, range(len(fixed)))}
        found: dict[tuple[int, ...], set[tuple[int, ...]]] = {}

        def visit(point: Any) -> None:
            coordinates = [
                point.get_coordinate_val(isl.dim_type.set, k).to_python()
                for k in range(count)
            ]
            found.setdefault(tuple(coordinates[k] for k in fixed), set()).add(
                tuple(coordinates[k] for k in free)
            )

        space.foreach_point(visit)
        return {
            at: (_volume(tails, len(free)), sorted(tails))
            for at, tails in found.items()
        }

    def _walk(
        self,
        space: isl.Set,
        names: Sequence[str],
        free: Sequence[int],
        level: int,
        env: dict[str, int],
        pending: dict[str, Any],
    ) -> Iterator[dict[str, int]]:
        """The points below one level of the walk; see :meth:`points`."""
        still: dict[str, Any] = {}
        for name, expr in pending.items():
            try:
                value = self.value(expr, env)
            except _Unknown:
                still[name] = expr
                continue
            space = _fix_param(space, name, value)
        if level == len(free):
            if still:
                raise InterpretError(
                    "the domain parameters "
                    + ", ".join(still)
                    + " are still unknown once every loop variable has a value"
                )
            if not space.is_empty():
                yield {name: env[name] for name in names}
            return
        if not still:
            for coordinates in self.enumerate(space, free[level:]):
                point = dict(env)
                point.update(
                    (names[k], value)
                    for k, value in zip(free[level:], coordinates, strict=True)
                )
                yield {name: point[name] for name in names}
            return
        # The dimensions after this one, and the parameters not known yet, are
        # projected out: what is left bounds this dimension alone, and bounds
        # it loosely, because a candidate the exact set does not have is
        # dropped at the leaf.
        position = free[level]
        shadow = space.project_out(
            isl.dim_type.set, position + 1, len(names) - position - 1
        )
        for name in still:
            shadow = shadow.project_out(
                isl.dim_type.param,
                shadow.find_dim_by_name(isl.dim_type.param, name),
                1,
            )
        for (value,) in self.enumerate(shadow, [position]):
            yield from self._walk(
                space.fix_val(isl.dim_type.set, position, value),
                names,
                free,
                level + 1,
                {**env, names[position]: value},
                still,
            )

    # }}}

    # {{{ expressions

    def truth(self, condition: Any, env: Mapping[str, Any]) -> bool:
        """Whether a guard holds at one instance."""
        return bool(self.value(condition, env))

    def index(self, expr: Any, env: Mapping[str, Any]) -> Any:
        """One subscript, as the body would compute it."""
        return self.value(expr, env)

    def read(self, array: str, indices: Sequence[Any], env: Mapping[str, Any]) -> Any:
        """One array element, read the way the native run reads it."""
        if array not in self.arrays:
            raise InterpretError(f"{array} is subscripted and is not an array")
        computed = [self.index(i, env) for i in indices]
        key = _key(computed, self.arrays[array])
        value = self.arrays[array][key]
        if self.current is not None:
            self._touched(array, computed, "read", value, indices)
        read_in = self.read_as.get(array)
        if read_in is not None and isinstance(value, np.generic):
            return read_in.type(value)
        return value

    def value(self, node: Any, env: Mapping[str, Any]) -> Any:
        """The value of one expression at one point, by numpy's arithmetic."""
        kind = type(node)
        rule = _RULES.get(kind, _UNSEEN)
        if rule is _UNSEEN:
            rule = _RULES[kind] = _rule_of(node)
        if rule is not None:
            return rule(self, node, env)
        if isinstance(node, BITWISE_AND_TYPES):
            return _fold(operator.and_, [self.value(c, env) for c in node.children])
        if isinstance(node, BITWISE_OR_TYPES):
            return _fold(operator.or_, [self.value(c, env) for c in node.children])
        if isinstance(node, BITWISE_XOR_TYPES):
            return _fold(operator.xor, [self.value(c, env) for c in node.children])
        if isinstance(node, BITWISE_NOT_TYPES):
            return operator.invert(self.value(node.child, env))
        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            shift = (
                operator.lshift
                if isinstance(node, LEFT_SHIFT_TYPES)
                else operator.rshift
            )
            return shift(self.value(node.shiftee, env), self.value(node.shift, env))
        for kind, apply in _BINARY:
            if isinstance(node, kind):
                return apply(
                    self.value(node.numerator, env), self.value(node.denominator, env)
                )
        if isinstance(node, POWER_TYPES):
            return self.value(node.base, env) ** self.value(node.exponent, env)
        if isinstance(node, COMPARISON_TYPES):
            compare = _COMPARISONS.get(node.operator)
            if compare is None:
                raise InterpretError(f"no meaning for the comparison {node.operator}")
            return compare(self.value(node.left, env), self.value(node.right, env))
        if isinstance(node, LOGICAL_AND_TYPES):
            return all(self.truth(child, env) for child in node.children)
        if isinstance(node, LOGICAL_OR_TYPES):
            return any(self.truth(child, env) for child in node.children)
        if isinstance(node, LOGICAL_NOT_TYPES):
            return not self.truth(node.child, env)
        if isinstance(node, IF_TYPES):
            branch = node.then if self.truth(node.condition, env) else node.else_
            return self.value(branch, env)
        if isinstance(node, Cast):
            return convert_scalar(np.dtype(node.dtype), self.value(node.operand, env))
        if isinstance(node, Extremum):
            pick = builtins.min if node.function == "min" else builtins.max
            return pick(self.value(child, env) for child in node.arguments)
        if isinstance(node, prim.Min | prim.Max):
            pick = builtins.min if isinstance(node, prim.Min) else builtins.max
            return pick(self.value(child, env) for child in node.children)
        if isinstance(node, Abs):
            return builtins.abs(self.value(node.operand, env))
        if isinstance(node, CALL_TYPES):
            return self.call(node, env)
        if isinstance(node, tuple):
            return tuple(self.value(item, env) for item in node)
        raise InterpretError(
            f"no numpy meaning for {type(node).__name__} in the term: "
            f"{_text(node)}"
        )

    def product(self, node: prim.Product, env: Mapping[str, Any]) -> Any:
        """A product from the left, as the body wrote it."""
        from loopty.ir.promotion import _subtrahend

        negated = _subtrahend(node)
        if negated is not None:
            # pymbolic builds -u as -1 * u, which numpy refuses of an
            # unsigned u and the native run negates.
            return -self.value(negated, env)
        return _fold(operator.mul, [self.value(c, env) for c in node.children])

    def sum(self, node: prim.Sum, env: Mapping[str, Any]) -> Any:
        """A sum from the left, as the body wrote it."""
        from loopty.ir.promotion import _integer_literal, _subtrahend

        children = node.children
        total = self.value(children[0], env)
        for position, child in enumerate(children[1:], start=1):
            if subtracted(node, position):
                subtrahend = _subtrahend(child)
                if subtrahend is not None:
                    total = total - self.value(subtrahend, env)
                    continue
                if _integer_literal(child):
                    total = total - -child
                    continue
            total = total + self.value(child, env)
        return total

    def variable(self, name: str, env: Mapping[str, Any]) -> Any:
        """A loop or binder variable, a scalar argument, or a size."""
        if name in env:
            value = env[name]
            return int(value) if name in self.lengths else value
        if name in self.scalars:
            return self.scalars[name]
        if name in self.sizes:
            return self.sizes[name]
        if name in self.lengths:
            return int(self.value(self.reflected[name], env))
        raise _Unknown(name)

    def call(self, node: prim.Call, env: Mapping[str, Any]) -> Any:
        """A call of a library function, by the name the term gives it."""
        function = node.function
        name = function.name if isinstance(function, VAR_TYPES) else None
        if name == "subgroup_lane_id" and not node.parameters:
            return np.int32(self._subgroup_lane & 31)
        if name == "subgroup_size" and not node.parameters:
            return np.int32(32)
        if name == "subgroup_ballot" and len(node.parameters) == 1:
            if id(node) in self._subgroup_ballot_values:
                return self._subgroup_ballot_values[id(node)]
            return np.uint32(1 if self.truth(node.parameters[0], env) else 0)
        given = self.scalars.get(name) if name is not None else None
        if callable(given) and not isinstance(given, np.generic):
            return given(*(self.value(arg, env) for arg in node.parameters))
        numpy_function = _FUNCTIONS.get(name) if name is not None else None
        if numpy_function is None:
            # A function of a target's library: its Python reference.
            numpy_function = native_function(name)
        if numpy_function is None:
            raise InterpretError(
                f"no numpy counterpart for the call {_text(node)}; the "
                f"interpreter knows {', '.join(sorted(_FUNCTIONS))}"
            )
        value = numpy_function(*(self.value(arg, env) for arg in node.parameters))
        if closed_constant(node) and isinstance(value, np.floating):
            # A constant a math step wrote, log2(exp(1)): weak, as a Python
            # float is (loopty.ir.promotion.closed_constant).
            return float(value)
        return value

    def _asks_conditions(
        self, node: Reduction, known: Mapping[str, Any], env: Mapping[str, Any]
    ) -> None:
        """Read what the conditions of a sum read outside of the loops isl keeps."""
        early = asked_first(node)
        if not early:
            return
        for point in self.points(node.loop_domain, known):
            self.spend()
            at = {**env, **point}
            for part, why in early:
                try:
                    if not self.truth(part, at):
                        break
                except IndexError as error:
                    if why is None:
                        raise
                    raise IndexError(f"{error}. {why}") from error

    def reduction(self, node: Reduction, env: Mapping[str, Any]) -> Any:
        """A reduction, summed in the order the native ``reduce_sum`` sums it."""
        if node.op not in ("sum", "max", "min", "argmin", "argmax"):
            raise InterpretError(f"no meaning for a reduction of kind {node.op!r}")
        known = {**self._known(), **env}
        self._asks_conditions(node, known, env)
        body = node.body
        # A term masked by the part of the clause isl cannot state is added
        # only at the points where that part holds, and evaluated nowhere
        # else, as the native run skips them: an index valid only under the
        # condition is never read. Not numpy's where, which computes both.
        condition = body.condition if isinstance(body, Masked) else None
        summand = body.then if condition is not None else body
        if node.op in ("argmin", "argmax"):
            if len(node.inames) != 1:
                raise InterpretError(
                    f"{node.op} expects a single 1-D index binder, got {node.inames!r}"
                )
            binder = node.inames[0]
            is_min = node.op == "argmin"
            best_idx: int | None = None
            best_val: Any = None
            for point in self.points(node.domain, known):
                self.spend()
                at = {**env, **point}
                if condition is not None and not self.truth(condition, at):
                    continue
                val = self.value(summand, at)
                idx = int(point[binder])
                if best_idx is None:
                    best_idx = idx
                    best_val = val
                elif (val < best_val) if is_min else (val > best_val):
                    best_idx = idx
                    best_val = val
            if best_idx is None:
                raise InterpretError(
                    f"the {node.op} over {binder} has no term at "
                    f"{dict(env)}: a {node.op} of nothing has no value"
                )
            return best_idx
        terms = []
        for point in self.points(node.domain, known):
            self.spend()
            at = {**env, **point}
            if condition is not None and not self.truth(condition, at):
                continue
            terms.append(self.value(summand, at))
        if node.op != "sum":
            from loopty.ir.reduction import _folded

            if not terms:
                raise InterpretError(
                    f"the {node.op} over {', '.join(node.inames)} has no term at "
                    f"{dict(env)}: a {node.op} of nothing has no value"
                )
            # As the native reduce_max folds them: C's fmax from -inf.
            return _folded(terms, node.op, f"reduce_{node.op}")
        if node.dtype is not None:
            from loopty.ir.contract import compiled_storage, convert_scalar

            target = compiled_storage(node.dtype)
            assert target is not None
            total: Any = target.type(0)
            for item in terms:
                total = total + convert_scalar(target, item)
            return total
        return builtins.sum(terms)

    # }}}


def _itself(run: _Run, node: Any, env: Mapping[str, Any]) -> Any:
    """A number's value: the number."""
    return node


def _access(run: _Run, node: Access, env: Mapping[str, Any]) -> Any:
    """An access's value: the element it reads."""
    return run.read(node.array, node.indices, env)


def _subscript(run: _Run, node: Any, env: Mapping[str, Any]) -> Any:
    """A subscript's value: the element of the array it names."""
    aggregate = node.aggregate
    if not isinstance(aggregate, VAR_TYPES):
        raise InterpretError(f"cannot subscript {render(aggregate)}")
    index = node.index
    indices = index if isinstance(index, tuple) else (index,)
    return run.read(aggregate.name, indices, env)


def _variable(run: _Run, node: Any, env: Mapping[str, Any]) -> Any:
    """A variable's value (:meth:`_Run.variable`)."""
    return run.variable(node.name, env)


def _rule_of(node: Any) -> Any:
    """How :meth:`_Run.value` evaluates a node of this type; ``None`` for its tests."""
    if isinstance(node, bool | int | float | complex | np.generic):
        return _itself
    if isinstance(node, Reduction):
        return _Run.reduction
    if isinstance(node, Access):
        return _access
    if isinstance(node, SUBSCRIPT_TYPES):
        return _subscript
    if isinstance(node, VAR_TYPES):
        return _variable
    if isinstance(node, ADD_TYPES):
        return _Run.sum
    if isinstance(node, PRODUCT_TYPES):
        return _Run.product
    return None


#: The rule :meth:`_Run.value` takes for each type of node it has met
#: (:func:`_rule_of`), and the mark of a type it has not.
_RULES: dict[type, Any] = {}
_UNSEEN = object()


def _innermost(constraint: isl.Constraint) -> int | None:
    """The innermost set dimension a constraint mentions, or ``None``."""
    mentioned = [
        level
        for level in range(constraint.get_space().dim(isl.dim_type.set))
        if not constraint.get_coefficient_val(isl.dim_type.set, level).is_zero()
    ]
    return max(mentioned, default=None)


def _narrowing(
    narrowed: isl.Set,
    loops: isl.Set,
    apart: Mapping[str, Any],
    where: str,
) -> isl.Set:
    """What a guard or a clause adds to ``loops``: ``narrowed``'s gist in it."""
    narrowed = narrowed.align_params(loops.get_space())
    loops = loops.align_params(narrowed.get_space())
    gist = narrowed.gist(loops)
    for name in apart:
        position = gist.find_dim_by_name(isl.dim_type.param, name)
        if position >= 0 and gist.involves_dims(isl.dim_type.param, position, 1):
            raise InterpretError(
                f"the guard of {where} narrows it by {gist}, which names the "
                f"bound {name}: the term writes what {name} reads, the loops "
                "it bounds read it apart, and the interpreter cannot tell which "
                "reading the guard is about"
            )
    return gist


def _intersected(first: isl.Set, second: isl.Set) -> isl.Set:
    """``first`` intersected with ``second``, their parameters aligned."""
    first = first.align_params(second.get_space())
    return first.intersect(second.align_params(first.get_space()))


def _read_apart(domain: isl.Set, name: str, reading: Any) -> isl.Set:
    """``domain`` with the parameter ``name`` read as ``reading(constraint)``."""
    position = domain.find_dim_by_name(isl.dim_type.param, name)
    targets: dict[str, None] = {}
    local = False

    def survey(basic: isl.BasicSet) -> None:
        nonlocal local
        local = local or basic.dim(isl.dim_type.div) > 0
        for constraint in basic.get_constraints():
            if constraint.get_coefficient_val(isl.dim_type.param, position).is_zero():
                continue
            target = reading(constraint)
            if target != name:
                targets[target] = None

    domain.foreach_basic_set(survey)
    if not targets:
        return domain
    if local:
        raise InterpretError(
            f"the domain {domain} reads the bound {name} where more than one "
            "loop or sum starts, and its constraints have local variables, "
            "which the interpreter cannot state of each reading apart"
        )
    count = domain.dim(isl.dim_type.param)
    widened = domain.add_dims(isl.dim_type.param, len(targets))
    index: dict[str, int] = {}
    for offset, target in enumerate(targets):
        widened = widened.set_dim_name(isl.dim_type.param, count + offset, target)
        index[target] = count + offset
    pieces: list[isl.BasicSet] = []

    def rebuild(basic: isl.BasicSet) -> None:
        piece = isl.BasicSet.universe(basic.get_space())
        for constraint in basic.get_constraints():
            coefficient = constraint.get_coefficient_val(isl.dim_type.param, position)
            if not coefficient.is_zero():
                target = reading(constraint)
                if target != name:
                    constraint = constraint.set_coefficient_val(
                        isl.dim_type.param, position, 0
                    )
                    constraint = constraint.set_coefficient_val(
                        isl.dim_type.param, index[target], coefficient
                    )
            piece = piece.add_constraint(constraint)
        pieces.append(piece)

    widened.foreach_basic_set(rebuild)
    out = isl.Set.empty(widened.get_space())
    for piece in pieces:
        out = out.union(piece)
    return check_names(out, f"a domain with the bound {name} read apart")


def _with_domains(node: Any, rewrite: Any) -> Any:
    """``node`` with each reduction's domain replaced by ``rewrite(reduction)``."""
    if isinstance(node, Reduction):
        return replace(
            node, domain=rewrite(node), body=_with_domains(node.body, rewrite)
        )
    if isinstance(node, EXPR_NODE_TYPES):
        args = init_args(node)
        rebuilt = tuple(_with_domains(arg, rewrite) for arg in args)
        if all(new is old for new, old in zip(rebuilt, args, strict=True)):
            return node
        return type(node)(*rebuilt)
    if isinstance(node, tuple):
        return tuple(_with_domains(item, rewrite) for item in node)
    return node


def _fold(apply: Any, values: Sequence[Any]) -> Any:
    """``((a op b) op c) ...``: Python's order for a chain of one operator."""
    out = values[0]
    for value in values[1:]:
        out = apply(out, value)
    return out


def _fix_param(space: isl.Set, name: str, value: Any) -> isl.Set:
    """``space`` with the parameter ``name`` replaced by an integer value."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        if isinstance(value, float | np.floating) and float(value).is_integer():
            value = int(value)
        else:
            shown = value.item() if isinstance(value, np.generic) else value
            raise InterpretError(
                f"the domain parameter {name} is {shown!r}, which is not an integer"
            )
    return rename(space, exprs={name: int(value)}, what=f"a domain at {name}")


def _enumerate(space: isl.Set, positions: Sequence[int]) -> list[tuple[int, ...]]:
    """The distinct values of the dimensions at ``positions``, sorted."""
    if space.is_empty():
        return []
    if not space.is_bounded():
        raise InterpretError(
            f"the domain {space} is unbounded at these sizes, so its points "
            "cannot be enumerated"
        )
    found: set[tuple[int, ...]] = set()

    def visit(point: Any) -> None:
        found.add(
            tuple(
                point.get_coordinate_val(isl.dim_type.set, k).to_python()
                for k in positions
            )
        )

    space.foreach_point(visit)
    return sorted(found)


def _product(space: isl.Set, count: int) -> tuple[isl.Set, isl.Set] | None:
    """``space`` as its first ``count`` dimensions times the rest, when it is that."""
    total = space.dim(isl.dim_type.set)
    if not 0 < count < total:
        return None
    head = space.project_out(isl.dim_type.set, count, total - count)
    tail = space.project_out(isl.dim_type.set, 0, count)
    try:
        product = head.flat_product(tail)
        same = product.reset_tuple_id().is_equal(space.reset_tuple_id())
    except isl.Error:
        return None
    return (head, tail) if same else None


def _volume(points: Any, count: int) -> int:
    """How many points the box around ``points``, ``count`` coordinates each, holds."""
    volume = 1
    for position in range(count):
        values = [point[position] for point in points]
        volume *= max(values) - min(values) + 1
    return volume


def _box_volume(space: isl.Set) -> int:
    """How many points the bounding box of a bounded, non-empty set holds."""
    volume = 1
    for position in range(space.dim(isl.dim_type.set)):
        low = space.dim_min_val(position).to_python()
        high = space.dim_max_val(position).to_python()
        volume *= high - low + 1
    return volume


def _text(node: Any) -> str:
    """A node rendered for a message, or its ``repr`` when lanky cannot."""
    try:
        return render(node)
    except Exception:  # noqa: BLE001 - a message, not a result
        return repr(node)
