"""Loop-nest execution runner and top-level ``interpret`` entry point."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.arr import Arr
from loopty.ir.contract import (
    counts_family,
    native_scalar,
    native_storage,
    read_storage,
    resolve_sizes,
    stored_row_counts,
)
from loopty.ir.expr import CALL_TYPES, VAR_TYPES
from loopty.ir.flow import _bound_rows, bounds_dimension, ragged_bound_params
from loopty.ir.interpret.domains import (
    TABLE_POINTS,
    CheckFailed,
    InterpretError,
    TooLarge,
    Touch,
    _box_volume,
    _call_enumerate,
    _fix_param,
    _innermost,
    _intersected,
    _is_row,
    _key,
    _Member,
    _narrowing,
    _product,
    _read_apart,
    _storage,
    _Unknown,
    _volume,
    _with_domains,
)
from loopty.ir.interpret.eval import _EvalMixin
from loopty.ir.term import ArrType, Reduction, Stmt, Term, declared_layout
from loopty.ir.trace import accesses_in, reductions_in


def interpret(
    term: Term,
    arguments: Mapping[str, Any],
    limit: int | None = None,
    *,
    log: list[Touch] | None = None,
) -> dict[str, np.ndarray]:
    """Run ``term`` on ``arguments``, in place, and return what it wrote."""
    return _Run(term, arguments, log).run(limit)


class _Run(_EvalMixin):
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
        return _call_enumerate(space, positions)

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
        pkg = sys.modules.get(__package__ or "")
        table_points = (
            getattr(pkg, "TABLE_POINTS", TABLE_POINTS)
            if pkg is not None
            else TABLE_POINTS
        )
        room = table_points if self.limit is None else self.limit - self.spent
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
            tails = _call_enumerate(tail, range(len(free)))
            entry = (_volume(tails, len(free)), tails)
            return {key: entry for key in _call_enumerate(head, range(len(fixed)))}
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
