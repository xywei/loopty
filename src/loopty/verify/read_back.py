"""The generated C, read back and compared with the kernel it was printed from.

:func:`read_back` prints the C of a kernel or a schedule, reads the text with
:mod:`loopty.verify.c_reader`, and compares it with the scheduled loopy kernel,
statement by statement and for every size:

- the loops nest the same way, and each statement runs at the same points of
  them, in the same order;
- each statement writes the same cell of the same array and computes the same
  tree of operations, on the same cells, in the same types;
- no loop counter, bound or subscript leaves the integer type C computes it in.

The answer is a :class:`ReadBack`: ``accepted``, ``refused`` where the two differ,
or ``not read back`` where one of them holds something this module does not take.
:meth:`ReadBack.lean` writes both as programs of ``verified/Program.lean``, for the
checker proved there. ``docs/lean-meaning.md`` says what all of this rests on.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.expr import (
    CALL_TYPES,
    COMPARISON_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.verify import c_reader as c
from loopty.verify.named import as_isl_set

__all__ = ["ReadBack", "read_back"]


class _Differs(Exception):
    """Where the C and the kernel differ."""


class _NotTaken(Exception):
    """What the comparison does not take."""


@dataclass(frozen=True)
class ReadBack:
    """What came of reading one kernel's C back.

    Attributes:
        name: The kernel.
        verdict: ``"accepted"``, ``"refused"`` or ``"not read back"``.
        reason: Why, where it is not accepted.
        needs: Integer arithmetic on sizes and on data alone that has to fit its C
            type. Nothing about the kernel says that it does, so the acceptance
            holds where it does.
        statements: How many statements were paired.
    """

    name: str
    verdict: str
    reason: str = ""
    needs: tuple[str, ...] = ()
    statements: int = 0
    pairs: tuple[_Pair, ...] = field(default=(), repr=False)
    function: c.Function | None = field(default=None, repr=False)

    @property
    def accepted(self) -> bool:
        return self.verdict == "accepted"

    def lean(self, name: str, sizes: Mapping[str, int]) -> str:
        """Both programs in the syntax of ``verified/Program.lean`` at ``sizes``.

        ``{name}_kernel`` is the schedule and ``{name}_c`` is what was read. A
        :class:`~loopty.ir.lean_program.NotExpressible` names what has no place
        there, such as a subscript read from data.
        """
        from loopty.verify.read_back_lean import programs

        if self.function is None:
            raise ValueError(f"{self.name} was {self.verdict}: {self.reason}")
        return programs(name, self.function, self.pairs, sizes)


def read_back(
    obj: Any,
    code: str | None = None,
    *,
    strict_param_order: bool = True,
    allow_lir_syntax: bool = False,
    expected_name: str | None = None,
    c_names: Mapping[str, str] | None = None,
) -> ReadBack:
    """Read back the C of ``obj``, a kernel or a schedule for the C target.

    ``code`` is the text to read in place of the one loopty prints for ``obj``.
    """
    from loopty.backends.executor import emit_code

    name = str(getattr(obj, "name", None) or getattr(obj, "__name__", "kernel"))
    target = getattr(obj, "target", None)
    if isinstance(target, str) and target not in ("c", "c-source"):
        return ReadBack(name, "not read back", f"the target is {target}")
    if code is None:
        code = emit_code(obj) if isinstance(target, str) else emit_code(obj, "c")
    try:
        function = c.read_c(code, allow_lir_syntax=allow_lir_syntax)
        kernel = _Scheduled(obj)
        name = kernel.name
        if c_names is not None:
            lmap = kernel.loopy_from_logical
            c_to_loopy = {
                c_names.get(k, k): lmap.get(k, k)
                for k in (*c_names, *lmap)
                if c_names.get(k, k) != lmap.get(k, k)
            }
            if c_to_loopy:
                function = c.remap_names(function, c_to_loopy)
        found = _Comparison(
            function, kernel, strict_param_order=strict_param_order,
            expected_name=expected_name,
        )
        pairs = found.run()
    except (c.NotRead, _NotTaken) as exc:
        return ReadBack(name, "not read back", str(exc))
    except _Differs as exc:
        return ReadBack(name, "refused", str(exc))
    return ReadBack(
        name, "accepted", "", tuple(found.needs), len(pairs), tuple(pairs), function
    )


# {{{ the scheduled kernel


@dataclass(frozen=True, eq=False)
class _Around:
    """One loop of the schedule. Two loops over one name are two of these."""

    iname: str


@dataclass(frozen=True, eq=False)
class _Statement:
    """An instruction of the kernel per unrolled/slab-split copy."""

    insn: Any
    loops: tuple[_Around, ...]
    fixed: Mapping[str, int]
    slabs: tuple[tuple[str, str, int, int], ...] = ()


#: More cells than any machine has bytes to address. No size of an array in memory,
#: offset into one or stride of one is larger.
CELLS = 2**57

#: What loopy calls a function of C's library.
_CALLED = {"abs": "fabs", "max": "fmax", "min": "fmin", "real": "creal",
           "imag": "cimag"}


class _Scheduled:
    """The loopy kernel after loopy's scheduler, whose order the C has to keep."""

    def __init__(self, obj: Any) -> None:
        import loopy as lp

        from loopty.backends.executor import _off_the_stack, _resolve
        from loopty.backends.targets import ScalarArg
        from loopty.backends.widths import argument_dtype
        from loopty.ir.flow import direct_bounds
        from loopty.verify.isl_reading import declining

        term, unit, lowering, _ = _resolve(obj, None, running=False)
        unit, _ = _off_the_stack(unit, term)
        with declining():
            self.unit = lp.linearize(lp.preprocess_program(unit))
        self.kernel = self.unit.default_entrypoint
        self.name = self.kernel.name
        self.contraction = lowering.contraction
        self.assumptions = isl.Set(str(self.kernel.assumptions))
        self.scalars = {
            arg.name: argument_dtype(arg, self.kernel).name
            for arg in self.kernel.args if not hasattr(arg, "shape")
        }
        #: The scalars that come from the arrays passed, not from the caller.
        self.of_arrays = {
            arg.name for arg in self.kernel.args
            if not hasattr(arg, "shape") and not isinstance(arg, ScalarArg)
        }
        #: The temporaries that hold how long a row is. ``Arr`` refuses a length
        #: below zero, and the row's cells are in memory.
        self.lengths = lowering.row_length_inits.keys() - {
            site.name for stmt in term.stmts for site in direct_bounds(stmt, term)
        }
        self.loopy_from_logical: dict[str, str] = {}
        for tag, text in self.kernel.preambles:
            if tag == "00_loopty_names":
                self.loopy_from_logical.update(c.parse_alias_comment(text))

    def statements(self) -> list[_Statement]:
        """The instructions in the order of the schedule."""
        from loopy.kernel.instruction import NoOpInstruction
        from loopy.schedule import (
            CallKernel,
            EnterLoop,
            LeaveLoop,
            ReturnFromKernel,
            RunInstruction,
        )

        tree: list[Any] = []
        nest = [tree]
        for item in self.kernel.linearization:
            if isinstance(item, EnterLoop):
                inside: list[Any] = []
                nest[-1].append((item.iname, inside))
                nest.append(inside)
            elif isinstance(item, LeaveLoop):
                nest.pop()
            elif isinstance(item, RunInstruction):
                insn = self.kernel.id_to_insn[item.insn_id]
                if not isinstance(insn, NoOpInstruction):
                    nest[-1].append(insn)
            elif not isinstance(item, CallKernel | ReturnFromKernel):
                raise _NotTaken(f"the schedule holds a {type(item).__name__}")
        return list(self._copies(tree, (), {}))

    def _copies(
        self,
        tree: Sequence[Any],
        loops: tuple[_Around, ...],
        fixed: dict[str, int],
        slabs: tuple[tuple[str, str, int, int], ...] = (),
    ) -> Iterator[_Statement]:
        from loopy.kernel.data import (
            ConcurrentTag,
            UnrolledIlpTag,
            UnrollTag,
            filter_iname_tags_by_type,
        )

        for item in tree:
            if not isinstance(item, tuple):
                yield _Statement(item, loops, fixed, slabs)
                continue
            iname, inside = item
            tags = self.kernel.inames[iname].tags
            if filter_iname_tags_by_type(tags, (UnrollTag, UnrolledIlpTag)):
                for value in self._values(iname):
                    yield from self._copies(
                        inside, loops, {**fixed, iname: value}, slabs
                    )
            elif filter_iname_tags_by_type(tags, ConcurrentTag):
                raise _NotTaken(f"the loop {iname} runs in parallel: {sorted(tags)}")
            else:
                inc = self.kernel.iname_slab_increments.get(iname, (0, 0))
                if inc != (0, 0):
                    start_inc, stop_inc = inc
                    parts: list[str] = []
                    if start_inc > 0:
                        parts.append("initial")
                    parts.append("bulk")
                    if stop_inc > 0:
                        parts.append("final")
                    for kind in parts:
                        yield from self._copies(
                            inside,
                            (*loops, _Around(iname)),
                            fixed,
                            (*slabs, (iname, kind, start_inc, stop_inc)),
                        )
                else:
                    yield from self._copies(
                        inside, (*loops, _Around(iname)), fixed, slabs
                    )

    def _values(self, iname: str) -> range:
        """The values of an unrolled loop."""
        points = as_isl_set(self.kernel.get_inames_domain(iname))
        at = points.find_dim_by_name(isl.dim_type.set, iname)
        points = points.project_out(
            isl.dim_type.set, at + 1, points.dim(isl.dim_type.set) - at - 1
        ).project_out(isl.dim_type.set, 0, at)
        points = points.project_out(
            isl.dim_type.param, 0, points.dim(isl.dim_type.param)
        )
        low, high = points.dim_min_val(0), points.dim_max_val(0)
        if not low.is_int() or not high.is_int():
            raise _NotTaken(f"the unrolled loop {iname} has no fixed bounds")
        return range(low.to_python(), high.to_python() + 1)

    def points(self, statement: _Statement) -> isl.Set:
        """Where the instruction runs, over its loops ``L0, L1, ...``."""
        within = statement.insn.within_inames
        order = [loop.iname for loop in statement.loops]
        if {*order, *statement.fixed} != set(within):
            raise _NotTaken(
                f"{statement.insn.id} is scheduled inside other loops than its own"
            )
        points = as_isl_set(self.kernel.get_inames_domain(frozenset(within)))
        for iname, kind, start_inc, stop_inc in statement.slabs:
            points = self._apply_slab(points, iname, kind, start_inc, stop_inc)
        for iname, value in statement.fixed.items():
            at = points.find_dim_by_name(isl.dim_type.set, iname)
            points = points.fix_val(isl.dim_type.set, at, value)
        old = points.dim(isl.dim_type.set)
        points = points.add_dims(isl.dim_type.set, len(order))
        for k, iname in enumerate(order):
            at = points.find_dim_by_name(isl.dim_type.set, iname)
            points = points.equate(isl.dim_type.set, at, isl.dim_type.set, old + k)
        points = points.project_out(isl.dim_type.set, 0, old)
        for k in range(len(order)):
            points = points.set_dim_name(isl.dim_type.set, k, f"L{k}")
        return points.reset_tuple_id() if points.has_tuple_id() else points

    def _apply_slab(
        self,
        points: isl.Set,
        iname: str,
        kind: str,
        start_inc: int,
        stop_inc: int,
    ) -> isl.Set:
        """Restrict ``points`` to loopy's initial/bulk/final slab for ``iname``."""
        bounds = self.kernel.get_iname_bounds(iname)
        lo_raw = isl.PwAff(str(bounds.lower_bound_pw_aff))
        hi_raw = isl.PwAff(str(bounds.upper_bound_pw_aff))
        points = points.align_params(lo_raw.get_space()).align_params(
            hi_raw.get_space()
        )
        lo = lo_raw.align_params(points.get_space())
        hi = hi_raw.align_params(points.get_space())
        at = points.find_dim_by_name(isl.dim_type.set, iname)
        if at < 0:
            return points
        space = points.get_space()
        var_aff = isl.PwAff.from_aff(
            isl.Aff.var_on_domain(
                isl.LocalSpace.from_space(space), isl.dim_type.set, at
            )
        )

        # Lift lo/hi from parameter space (possibly with parent inames) into points.
        def _lift(pa: isl.PwAff) -> isl.PwAff:
            if pa.dim(isl.dim_type.in_) == 0:
                p_map = isl.Map.from_domain_and_range(
                    isl.Set.universe(space), isl.Set.universe(pa.domain().get_space())
                )
                return pa.pullback_pw_multi_aff(isl.PwMultiAff.from_map(p_map))
            p_in_names = [
                pa.get_dim_name(isl.dim_type.in_, k)
                for k in range(pa.dim(isl.dim_type.in_))
            ]
            ls = isl.LocalSpace.from_space(space)
            affs = []
            for nm in p_in_names:
                s_idx = points.find_dim_by_name(isl.dim_type.set, nm)
                if s_idx >= 0:
                    affs.append(isl.Aff.var_on_domain(ls, isl.dim_type.set, s_idx))
                else:
                    p_idx = points.find_dim_by_name(isl.dim_type.param, nm)
                    affs.append(isl.Aff.var_on_domain(ls, isl.dim_type.param, p_idx))
            pma = isl.PwMultiAff.from_multi_aff(
                isl.MultiAff.from_aff_list(
                    space.map_from_domain_and_range(pa.domain().get_space()),
                    affs,
                )
            )
            return pa.pullback_pw_multi_aff(pma)

        lo_lifted = _lift(lo)
        hi_lifted = _lift(hi)
        one = isl.PwAff.from_aff(
            isl.Aff.zero_on_domain(isl.LocalSpace.from_space(space)).add_constant_val(1)
        )
        start_pw = lo_lifted + one.scale_val(isl.Val(start_inc))
        stop_pw = hi_lifted - one.scale_val(isl.Val(stop_inc))
        if kind == "initial":
            slab_set = var_aff.ge_set(lo_lifted) & var_aff.lt_set(start_pw)
        elif kind == "bulk":
            slab_set = var_aff.ge_set(start_pw) & var_aff.le_set(stop_pw)
        else:
            slab_set = (
                var_aff.ge_set(start_pw)
                & var_aff.gt_set(stop_pw)
                & var_aff.le_set(hi_lifted)
            )
        return points.intersect(slab_set)

    # {{{ expressions

    def shape_of(self, name: str) -> Any:
        found = self.kernel.arg_dict.get(name)
        return self.kernel.temporary_variables[name] if found is None else found

    def value(self, node: Any, fixed: Mapping[str, int]) -> c.Expr:
        """An expression of the kernel, with the conversions C's rules ask for.

        A Python float has no type of its own. It takes that of the other operand,
        and until then its type here is ``"real"``.
        """

        def value(child: Any) -> c.Expr:
            return self.value(child, fixed)

        def chain(op: str, children: Sequence[Any]) -> c.Expr:
            out = value(children[0])
            for child in children[1:]:
                out = _joined(op, out, value(child))
            return out

        if hasattr(node, "value") and hasattr(node, "child"):  # a ScalarLiteral
            return value(node.value)
        if isinstance(node, np.generic):
            kind = node.dtype.name
            if kind not in c.RANGES and kind not in ("float32", "float64"):
                raise _NotTaken(f"the literal {node!r}")
            return c.Num(kind, node.item())
        if isinstance(node, bool | int):
            small = -(1 << 31) <= node < 1 << 31
            return c.Num("int32" if small else "int64", int(node))
        if isinstance(node, float):
            return c.Num("real", node)
        if isinstance(node, VAR_TYPES):
            return self.name_of(node.name, fixed)
        if isinstance(node, SUBSCRIPT_TYPES):
            return self.cell(node, fixed)
        if type(node).__name__ == "TypeCast":
            return c.convert(_settled(value(node.child)), node.type.numpy_dtype.name)
        for kind, op in _CHAINS:
            if isinstance(node, kind):
                return chain(op, node.children)
        for kind, op in _PAIRS:
            if isinstance(node, kind):
                out = chain(op, (node.numerator, node.denominator))
                if (op == "/") == (out.type in c.RANGES):
                    raise _NotTaken(f"{node} in {out.type}")
                return out
        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            return self.shift(
                "<<" if isinstance(node, LEFT_SHIFT_TYPES) else ">>",
                node.shiftee, node.shift, fixed,
            )
        if isinstance(node, POWER_TYPES):
            base = _settled(value(node.base))
            if isinstance(node.exponent, int | float | np.generic):
                if node.exponent == 0:
                    whole = base.type in c.RANGES
                    return c.Num("int32", 1) if whole else c.Num("real", 1.0)
                if node.exponent == 1:
                    return base
                if node.exponent == 2:
                    return c.binary("*", base, base)
            kind = base.type if base.type not in c.RANGES else "float64"
            exponent = _settled(value(node.exponent))
            return c.Op(kind, "**", (c.convert(base, kind), exponent))
        if isinstance(node, COMPARISON_TYPES):
            return chain(node.operator, (node.left, node.right))
        if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            op = "&&" if isinstance(node, LOGICAL_AND_TYPES) else "||"
            parts = [c.truth(value(child)) for child in node.children]
            out = parts[0]
            for part in parts[1:]:
                out = c.Op("int32", op, (out, part))
            return out
        if isinstance(node, LOGICAL_NOT_TYPES):
            return c.Op("int32", "!", (c.truth(value(node.child)),))
        if isinstance(node, IF_TYPES):
            then, other = _alike(value(node.then), value(node.else_))
            kind = then.type if then.type == other.type else c.usual(
                then.type, other.type
            )
            return c.Choice(
                kind, c.truth(value(node.condition)),
                c.convert(then, kind), c.convert(other, kind),
            )
        if isinstance(node, CALL_TYPES):
            return self.call(node, [_settled(value(p)) for p in node.parameters])
        raise _NotTaken(f"{node}, a {type(node).__name__}")

    def shift(self, op: str, a: Any, b: Any, fixed: Mapping[str, int]) -> c.Expr:
        """A shift in the type numpy computes it in, however narrow."""
        left, right = self.value(a, fixed), self.value(b, fixed)
        kinds = [np.dtype(node.type) for node, given in ((left, a), (right, b))
                 if not isinstance(given, int)]
        kind = np.result_type(*kinds).name if kinds else "int64"
        return c.Op(kind, op, (c.convert(left, kind), c.convert(right, kind)))

    def name_of(self, name: str, fixed: Mapping[str, int]) -> c.Expr:
        if name in fixed:
            return c.Num("int32", fixed[name])
        if name in self.kernel.inames:
            return c.Var("int64", name)
        if self.scalars.get(name) in c.RANGES:
            return c.Var(self.scalars[name], name)
        kind = self.shape_of(name).dtype.numpy_dtype.name
        return c.Read(kind, name)

    def cell(self, node: Any, fixed: Mapping[str, int]) -> c.Read:
        """A subscript as one address, by the strides of the array."""
        from loopy.kernel.array import FixedStrideArrayDimTag

        name = node.aggregate.name
        array = self.shape_of(name)
        kind = array.dtype.numpy_dtype.name
        if getattr(array, "offset", 0) or getattr(array, "base_storage", None):
            raise _NotTaken(f"{name} does not start at its own address")
        if array.shape is None and len(node.index_tuple) == 1:
            return c.Read(kind, name, self.value(node.index_tuple[0], fixed))
        address: c.Expr = c.Num("int64", 0)
        for index, tag in zip(node.index_tuple, array.dim_tags, strict=True):
            if not isinstance(tag, FixedStrideArrayDimTag):
                raise _NotTaken(f"{name} has an axis of {tag}")
            step = c.binary(
                "*", self.value(tag.stride, {}), self.value(index, fixed)
            )
            address = c.binary("+", address, step)
        return c.Read(kind, name, address)

    def call(self, node: Any, args: Sequence[c.Expr]) -> c.Expr:
        called = node.function
        known = self.unit.callables_table.get(called.name)
        name = getattr(known, "name_in_target", None) or called.name
        library = c.library(_CALLED.get(name, name))
        if library is None:
            raise _NotTaken(f"the function {name}")
        plain, takes, gives = library
        for arg in args:
            if arg.type not in c.RANGES and c.usual(arg.type, takes) != takes:
                raise _Differs(f"{node} is computed in {takes}")
        return c.Call(gives, plain, tuple(c.convert(arg, takes) for arg in args))

    # }}}


_CHAINS = (
    (prim.Sum, "+"), (prim.Product, "*"),
    (prim.BitwiseAnd, "&"), (prim.BitwiseOr, "|"), (prim.BitwiseXor, "^"),
)
_PAIRS = ((prim.Quotient, "/"), (prim.FloorDiv, "//"), (prim.Remainder, "mod"))


def _alike(a: c.Expr, b: c.Expr) -> tuple[c.Expr, c.Expr]:
    """``a`` and ``b``, a Python float given the type of the other."""
    kinds = [node.type for node in (a, b) if node.type not in (*c.RANGES, "real")]
    kind = c.COMPLEX.get(kinds[0], kinds[0]) if kinds else "float64"
    return _settled(a, kind), _settled(b, kind)


def _settled(node: c.Expr, kind: str = "float64") -> c.Expr:
    if node.type != "real":
        return node
    return c.Num(kind, float(np.dtype(kind).type(node.value)))


def _joined(op: str, a: c.Expr, b: c.Expr) -> c.Expr:
    return c.binary(op, *_alike(a, b))


# }}}


# {{{ integers, exactly


#: An integer expression: a sum of products of names, each with a coefficient
#: that isl knows as a piecewise affine function of the loops and the names.
_Sum = dict[tuple[str, ...], isl.PwAff]


class _NotAffine(Exception):
    """An integer expression isl has no form for."""


class _Integers:
    """Integer expressions at the points of one statement, as functions on them."""

    def __init__(self, depth: int, assumed: isl.Set) -> None:
        self.depth = depth
        self.names = [f"L{k}" for k in range(depth)]
        space = isl.Space.create_from_names(isl.DEFAULT_CONTEXT, set=self.names)
        self.points = isl.Set.universe(space).intersect_params(assumed.params())
        #: The cells and the quotients that stand as names of their own.
        self.cells: list[tuple[str, str, _Sum]] = []
        self.quotients: list[tuple[str, isl.PwAff]] = []
        #: The halves of ``u * (u + odd)``, by their two factors.
        self.halves: list[tuple[str, isl.PwAff, isl.PwAff]] = []

    # {{{ isl's functions

    def constant(self, value: int) -> isl.PwAff:
        space = isl.Space.create_from_names(isl.DEFAULT_CONTEXT, set=self.names)
        zero = isl.Aff.zero_on_domain(isl.LocalSpace.from_space(space))
        return isl.PwAff.from_aff(zero.add_constant_val(value))

    def named(self, name: str) -> isl.PwAff:
        loop = name in self.names
        space = isl.Space.create_from_names(
            isl.DEFAULT_CONTEXT, set=self.names, params=[] if loop else [name]
        )
        kind = isl.dim_type.set if loop else isl.dim_type.param
        at = self.names.index(name) if loop else 0
        return isl.PwAff.from_aff(
            isl.Aff.var_on_domain(isl.LocalSpace.from_space(space), kind, at)
        )

    def vanishes(self, value: isl.PwAff) -> bool:
        """Whether ``value`` is 0 at every point."""
        return value.ne_set(self.constant(0)).intersect(self.points).is_empty()

    # }}}

    # {{{ sums of products

    def linear(self, value: isl.PwAff) -> dict[str, int] | None:
        """``value`` as whole multiples of names, or ``None``."""
        pieces = value.get_pieces()
        if len(pieces) != 1:
            return None
        aff = pieces[0][1]
        if aff.dim(isl.dim_type.div) or not aff.get_denominator_val().is_one():
            return None
        out = {"": aff.get_constant_val().to_python()}
        for kind in (isl.dim_type.param, isl.dim_type.in_):
            for k in range(aff.dim(kind)):
                factor = aff.get_coefficient_val(kind, k).to_python()
                if factor:
                    out[aff.get_dim_name(kind, k)] = factor
        return out

    def plus(self, a: _Sum, b: _Sum, scale: int = 1) -> _Sum:
        out = dict(a)
        for names, value in b.items():
            value = value.scale_val(scale)
            out[names] = out[names].add(value) if names in out else value
        return out

    def times(self, a: _Sum, b: _Sum) -> _Sum:
        out: _Sum = {}
        for left, x in a.items():
            for right, y in b.items():
                names = tuple(sorted((*left, *right)))
                out = self.plus(out, {
                    tuple(sorted((*names, *more))): value
                    for more, value in self.product(x, y).items()
                })
        return out

    def product(self, x: isl.PwAff, y: isl.PwAff) -> _Sum:
        for a, b in ((x, y), (y, x)):
            split = self.linear(a)
            if split is None or any(name in self.names for name in split):
                continue
            out: _Sum = {}
            for name, factor in split.items():
                if factor:
                    out = self.plus(
                        out, {(name,) if name else (): b.scale_val(factor)}
                    )
            return out
        for a, b in ((x, y), (y, x)):
            if not a.involves_dims(isl.dim_type.in_, 0, self.depth):
                return {(self.quotient(a),): b}
        raise _NotAffine

    def quotient(self, value: isl.PwAff) -> str:
        """The name of a function of the sizes alone."""
        for name, known in self.quotients:
            if self.vanishes(known.sub(value)):
                return name
        self.quotients.append((f"q__{len(self.quotients)}", value))
        return self.quotients[-1][0]

    def is_zero(self, value: _Sum) -> bool:
        """Whether a sum of products is 0 at every point. ``False`` may be unsure."""
        if all(map(self.vanishes, value.values())):
            return True
        # a size may stand in a coefficient or among the names: put it in one place
        out: _Sum = {}
        for names, coefficient in value.items():
            split = self.linear(coefficient)
            if split is None:
                out = self.plus(out, {names: coefficient})
                continue
            for name, factor in split.items():
                loop = name in self.names
                key = names if loop or not name else tuple(sorted((*names, name)))
                part = self.named(name) if loop else self.constant(1)
                out = self.plus(out, {key: part.scale_val(factor)})
        if all(map(self.vanishes, out.values())):
            return True
        try:
            return self.vanishes(self.whole(out))
        except _NotAffine:
            return False

    def whole(self, value: _Sum) -> isl.PwAff:
        """The sum as one function of isl's."""
        out = self.constant(0)
        for names, coefficient in value.items():
            if names:
                split = self.linear(coefficient)
                if len(names) > 1 or split is None or {*split} != {""}:
                    raise _NotAffine
                coefficient = self.named(names[0]).scale_val(split[""])
            out = out.add(coefficient)
        return out

    # }}}

    def of(self, node: c.Expr, loops: Mapping[str, int]) -> _Sum:
        """``node``, whose loop counters stand at the places ``loops`` gives."""
        if node.type not in c.RANGES:
            raise _NotAffine
        if isinstance(node, c.Num):
            return {(): self.constant(int(node.value))}
        if isinstance(node, c.Var):
            at = loops.get(node.name)
            return {(): self.named(node.name if at is None else f"L{at}")}
        if isinstance(node, c.Read):
            if node.index is None:
                return {(): self.named(node.name)}
            return {(): self.named(self.cell(node, loops))}
        if isinstance(node, c.Cast):
            return self.of(node.arg, loops)
        if isinstance(node, c.Choice):
            test = self.condition(node.test, loops)
            then = self.whole(self.of(node.then, loops)).intersect_domain(test)
            other = self.whole(self.of(node.other, loops))
            return {(): then.union_add(other.intersect_domain(test.complement()))}
        if not isinstance(node, c.Op):
            raise _NotAffine
        if node.op in ("/", "%", "//", "mod"):
            return self.divided(node, loops)
        args = [self.of(arg, loops) for arg in node.args]
        if node.op == "neg":
            return self.plus({}, args[0], -1)
        if node.op in ("+", "-"):
            return self.plus(args[0], args[1], 1 if node.op == "+" else -1)
        if node.op == "*":
            return self.times(*args)
        raise _NotAffine

    def divided(self, node: c.Op, loops: Mapping[str, int]) -> _Sum:
        """A quotient or a remainder by a positive literal."""
        by = self.linear(self.whole(self.of(node.args[1], loops)))
        if by is None or {*by} != {""} or by[""] <= 0:
            raise _NotAffine
        try:
            over = self.whole(self.of(node.args[0], loops))
        except _NotAffine:
            if node.op in ("/", "//") and by[""] == 2:
                return {(): self.named(self.half(node.args[0], loops))}
            raise
        divisor = self.constant(by[""])
        if node.op == "/":
            out = over.tdiv_q(divisor)
        elif node.op == "%":
            out = over.tdiv_r(divisor)
        else:
            out = over.scale_down_val(by[""]).floor()
            if node.op == "mod":
                out = over.sub(out.scale_val(by[""]))
        # valid at the points kept so far, which hold every point asked about
        return {(): out.gist(self.points).coalesce()}

    def half(self, node: c.Expr, loops: Mapping[str, int]) -> str:
        """The name of ``u * v / 2``, where ``u - v`` is an odd number.

        One of the two is even, so the division leaves nothing: C's quotient and the
        kernel's floor are the same number, whatever its sign. Packed rows start there.
        """
        if not isinstance(node, c.Op) or node.op != "*":
            raise _NotAffine
        u, v = (self.whole(self.of(arg, loops)) for arg in node.args)
        apart = self.linear(u.sub(v))
        if apart is None or {*apart} != {""} or apart[""] % 2 == 0:
            raise _NotAffine
        for name, x, y in self.halves:
            for a, b in ((x, y), (y, x)):
                if self.vanishes(u.sub(a)) and self.vanishes(v.sub(b)):
                    return name
        self.halves.append((f"half__{len(self.halves)}", u, v))
        return self.halves[-1][0]

    def cell(self, node: c.Read, loops: Mapping[str, int]) -> str:
        """The name of a cell read inside an integer expression."""
        index = self.of(node.index, loops)
        for name, array, known in self.cells:
            if array == node.name and self.is_zero(self.plus(index, known, -1)):
                return name
        self.cells.append((f"cell__{len(self.cells)}", node.name, index))
        return self.cells[-1][0]

    def condition(self, node: c.Expr, loops: Mapping[str, int]) -> isl.Set:
        """The points where an integer condition holds."""
        if not isinstance(node, c.Op) or node.op not in c.TESTS:
            raise _NotAffine
        if node.op in ("&&", "||", "!"):
            parts = [self.condition(arg, loops) for arg in node.args]
            if node.op == "!":
                return parts[0].complement()
            return parts[0] & parts[1] if node.op == "&&" else parts[0] | parts[1]
        left, right = (self.of(arg, loops) for arg in node.args)
        value, zero = self.whole(self.plus(left, right, -1)), self.constant(0)
        return {
            "==": value.eq_set, "!=": value.ne_set, "<": value.lt_set,
            "<=": value.le_set, ">": value.gt_set, ">=": value.ge_set,
        }[node.op](zero)

    def keep(self, points: isl.Set) -> None:
        self.points = (self.points & points).coalesce()


# }}}


# {{{ integers, in the types C has


class _Fitting:
    """Whether C's integer arithmetic stays inside its types."""

    def __init__(
        self, sizes: Mapping[str, tuple[int, int]], lengths: Collection[str],
        needs: dict[str, None],
    ) -> None:
        self.ranges = dict(sizes) | dict.fromkeys(lengths, (0, CELLS))
        self.sizes = frozenset(sizes)
        self.needs = needs

    def counts(self, node: c.Expr) -> bool:
        """Whether a loop counter enters ``node`` other than through a subscript."""
        if isinstance(node, c.Var):
            return node.name not in self.sizes
        return not isinstance(node, c.Read) and any(map(self.counts, _parts(node)))

    def check(self, node: c.Expr, *, address: bool = False) -> tuple[int, int]:
        """The least and the largest value of ``node``.

        What a loop counter takes part in has to fit. What only sizes and data
        enter is noted in :attr:`needs` where its own types do not bound it.

        An ``address`` counts cells in ``int64``. Its sums and products wrap
        (``-fwrapv``), so they are right whatever they pass through, since every
        cell of an array is below :data:`CELLS`.
        """
        if isinstance(node, c.Num):
            return int(node.value), int(node.value)
        if isinstance(node, c.Var):
            return self.ranges[node.name]
        if isinstance(node, c.Read):
            if node.index is not None:
                self.check(node.index, address=True)
                return c.RANGES[node.type]
            return self.ranges.get(node.name, c.RANGES[node.type])
        if isinstance(node, c.Choice):
            self.check(node.test)
            (a, b), (x, y) = self.check(node.then), self.check(node.other)
            return min(a, x), max(b, y)
        address = address and node.type == "int64"
        inside = address and getattr(node, "op", None) in ("+", "-", "*", "neg")
        args = [self.check(arg, address=inside) for arg in getattr(node, "args", ())]
        if isinstance(node, c.Cast):
            low, high = self.check(node.arg, address=address)
        elif node.op in c.TESTS:
            return 0, 1
        elif node.op == "neg":
            low, high = -args[0][1], -args[0][0]
        else:
            low, high = self.combined(node.op, *args)
        least, most = c.RANGES[node.type]
        if least <= low and high <= most:
            return low, high
        said = f"{c.show(node)} in {node.type}"
        if node.type != "int64" and self.counts(node):
            raise _Differs(f"{said} may reach {low} to {high}")
        if not address:
            self.needs[said] = None
        return max(least, low), min(most, high)

    @staticmethod
    def combined(op: str, a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        if op == "+":
            return a[0] + b[0], a[1] + b[1]
        if op == "-":
            return a[0] - b[1], a[1] - b[0]
        if op == "*":
            ends = [x * y for x in a for y in b]
            return min(ends), max(ends)
        by = b[0]
        if by != b[1] or by <= 0:
            raise _NotTaken(f"{op} by something other than a positive literal")
        if op == "//":
            return a[0] // by, a[1] // by
        if op == "mod":
            return 0, by - 1
        if op == "/":
            low, high = (abs(x) // by * (1 if x >= 0 else -1) for x in a)
            return low, high
        if op == "%":
            return (1 - by if a[0] < 0 else 0), (by - 1 if a[1] > 0 else 0)
        raise _NotTaken(f"{op} in a subscript")


def _parts(node: c.Expr) -> tuple[c.Expr, ...]:
    if isinstance(node, c.Op | c.Call):
        return node.args
    if isinstance(node, c.Cast):
        return (node.arg,)
    if isinstance(node, c.Choice):
        return node.test, node.then, node.other
    if isinstance(node, c.Read) and node.index is not None:
        return (node.index,)
    return ()


def _inside(node: c.Expr) -> Iterator[c.Expr]:
    yield node
    for part in _parts(node):
        yield from _inside(part)


# }}}


# {{{ the comparison


@dataclass(frozen=True, eq=False)
class _Leaf:
    """An assignment of the C with the loops and guards around it, outermost first."""

    steps: tuple[c.Loop | c.If, ...]
    assign: c.Assign

    @property
    def loops(self) -> tuple[c.Loop, ...]:
        return tuple(step for step in self.steps if isinstance(step, c.Loop))


def _leaves(body: Sequence[c.Stmt], steps: tuple = ()) -> Iterator[_Leaf]:
    for stmt in body:
        if isinstance(stmt, c.Assign):
            yield _Leaf(steps, stmt)
        else:
            yield from _leaves(stmt.body, (*steps, stmt))


def _shared(a: Sequence[Any], b: Sequence[Any]) -> int:
    """How many loops two statements are inside of together."""
    count = 0
    for x, y in zip(a, b, strict=False):
        if x is not y:
            break
        count += 1
    return count


def _conjuncts(test: c.Expr) -> Iterator[c.Expr]:
    yield from _chain(test, "&&")


def _chain(node: c.Expr, op: str) -> Iterator[c.Expr]:
    if isinstance(node, c.Op) and node.op == op:
        for arg in node.args:
            yield from _chain(arg, op)
    else:
        yield node


def _of_data(node: c.Expr) -> bool:
    """Whether a condition or a value depends on an array or on a real number."""
    return any(
        isinstance(part, c.Read) and part.index is not None
        or part.type not in c.RANGES
        for part in _inside(node)
    )


@dataclass(frozen=True, eq=False)
class _Pair:
    """A statement of the C and the instruction it was found to be."""

    leaf: _Leaf
    statement: _Statement
    points: isl.Set
    target: c.Read
    value: c.Expr
    #: The conditions on data the instruction is under.
    asked: tuple[c.Expr, ...] = ()


class _Comparison:
    def __init__(
        self, function: c.Function, kernel: _Scheduled, *,
        strict_param_order: bool = True, expected_name: str | None = None,
    ) -> None:
        self.function = function
        self.kernel = kernel
        self.strict_param_order = strict_param_order
        self.expected_name = expected_name
        self.needs: dict[str, None] = {}
        self.sizes = {}
        for name, kind in kernel.scalars.items():
            if kind in c.RANGES:
                least, most = c.RANGES[kind]
                if name in kernel.of_arrays:
                    least, most = max(least, -CELLS), min(most, CELLS)
                at = kernel.assumptions.find_dim_by_name(isl.dim_type.param, name)
                if at >= 0 and kernel.assumptions.upper_bound_val(
                    isl.dim_type.param, at, -1
                ).is_empty():
                    least = 0
                self.sizes[name] = least, most
        #: The two parts that differ, found while two values were compared.
        self.unlike: tuple[c.Expr, c.Expr] | None = None

    def fitting(self) -> _Fitting:
        return _Fitting(self.sizes, self.kernel.lengths, self.needs)

    def run(self) -> list[_Pair]:
        self.declarations()
        self.steady(self.function.body)
        leaves = list(_leaves(self.function.body))
        pairs: list[_Pair] = []
        for statement in self.kernel.statements():
            points, asked = self.wanted(statement)
            if points.is_empty():
                continue
            pair = None
            while pair is None:
                if not leaves:
                    raise _Differs(f"{statement.insn.id} is not in the C")
                pair = self.paired(leaves.pop(0), statement, points, asked)
            if pairs:
                here = _shared(pairs[-1].leaf.loops, pair.leaf.loops)
                there = _shared(pairs[-1].statement.loops, statement.loops)
                if here != there:
                    raise _Differs(
                        f"line {pair.leaf.assign.line}: {statement.insn.id} is inside "
                        f"{here} of the loops of the statement before it, and the "
                        f"schedule puts it inside {there}"
                    )
            pairs.append(pair)
        for leaf in leaves:
            if not self.around(leaf)[0].points.is_empty():
                raise _Differs(
                    f"line {leaf.assign.line}: a statement the schedule does not have"
                )
        return pairs

    # {{{ declarations

    def declarations(self) -> None:
        function, kernel = self.function, self.kernel.kernel
        if function.name != (self.expected_name or kernel.name):
            raise _Differs(f"the function is called {function.name}")
        wanted = [
            (
                arg.name,
                self.kernel.scalars.get(arg.name) or arg.dtype.numpy_dtype.name,
                hasattr(arg, "shape"),
            )
            for arg in kernel.args
        ]
        found = [(p.name, p.type, p.pointer) for p in function.params]
        if self.strict_param_order:
            params_ok = found == wanted
        else:
            # LIR C ABI may reorder parameters and carry unused scalar integer
            # size parameters (e.g. 1D array extents not referenced in body).
            wanted_set = set(wanted)
            found_set = set(found)
            if len(found) != len(found_set) or not wanted_set.issubset(found_set):
                params_ok = False
            else:
                extra = found_set - wanted_set
                if not extra:
                    params_ok = True
                else:
                    used_names = _used_names_in_function(function)
                    params_ok = all(
                        not ptr and ptype in c.RANGES and pname not in used_names
                        for pname, ptype, ptr in extra
                    )
        if not params_ok:
            lhs = found if self.strict_param_order else sorted(found)
            rhs = wanted if self.strict_param_order else sorted(wanted)
            unlike = next(
                (pair for pair in zip(lhs, rhs, strict=False)
                 if pair[0] != pair[1]),
                (len(found), len(wanted)),
            )
            raise _Differs(f"the parameters differ: {unlike[0]} for {unlike[1]}")
        if not self.kernel.contraction and not function.contraction_off:
            raise _Differs("the C lets a * b + c be rounded once")
        declared = {local.name: local for local in function.locals}
        tables = {table.name: table for table in function.tables}
        for name, temporary in kernel.temporary_variables.items():
            kind = temporary.dtype.numpy_dtype.name
            if temporary.initializer is not None:
                table = tables.pop(name, None)
                if table is None or table.type != kind:
                    raise _Differs(f"the table {name} is not a {kind} one")
                self.table(table, temporary)
                continue
            local = declared.pop(name, None)
            if local is None:
                raise _Differs(f"{name} is not declared in the C")
            if local.type != kind:
                raise _Differs(f"{name} is a {local.type}, and {kind} in the kernel")
            self.room(local, temporary)
        for name in (*declared, *tables):
            raise _Differs(f"{name} is declared in the C alone")

    def room(self, local: c.Param, temporary: Any) -> None:
        """A local array has the cells the kernel gives it."""
        shape = temporary.storage_shape or temporary.shape
        if (local.size is None) != (not shape):
            raise _Differs(f"{local.name} is an array on one side alone")
        if not shape:
            return
        ints = _Integers(0, self.kernel.assumptions)
        cells: c.Expr = c.Num("int64", 1)
        for extent in shape:
            cells = c.binary("*", cells, self.kernel.value(extent, {}))
        self.fitting().check(local.size)
        try:
            same = ints.is_zero(ints.plus(ints.of(local.size, {}),
                                          ints.of(cells, {}), -1))
        except _NotAffine:
            raise _NotTaken(f"the size of {local.name}") from None
        if not same:
            raise _Differs(
                f"{local.name} has {c.show(local.size)} cells for {c.show(cells)}"
            )

    def table(self, table: c.Table, temporary: Any) -> None:
        values = np.asarray(temporary.initializer)
        strides = [tag.stride for tag in temporary.dim_tags]
        if table.size != values.size:
            raise _Differs(f"the table {table.name} has {table.size} cells")
        for index in np.ndindex(values.shape):
            at = sum(i * stride for i, stride in zip(index, strides, strict=True))
            wanted = values[index].item()
            kept = table.values[at].value
            if not _one_value(kept, wanted):
                raise _Differs(f"{table.name}[{at}] is {kept}, and {wanted} is meant")

    def steady(self, body: Sequence[c.Stmt]) -> None:
        """What a guard or a bound reads does not change while it is relied on.

        C asks a loop's bound again before each iteration, and may ask a guard
        once for several statements. The schedule asks each at its own place.
        """
        for stmt in body:
            if isinstance(stmt, c.Assign):
                continue
            asked = stmt.test if isinstance(stmt, c.If) else stmt.high
            read = {part.name for part in _inside(asked) if isinstance(part, c.Read)}
            written = [leaf.assign.target.name for leaf in _leaves(stmt.body)]
            if isinstance(stmt, c.If) and isinstance(stmt.body[-1], c.Assign):
                written.pop()
            if changed := read.intersection(written):
                raise _Differs(
                    f"line {stmt.line}: {c.show(asked)} reads {min(changed)}, which "
                    "the statements inside write"
                )
            self.steady(stmt.body)

    # }}}

    # {{{ one statement

    def around(self, leaf: _Leaf) -> tuple[_Integers, _Fitting, list[c.Expr]]:
        """Where a statement of the C runs, and the guards on data it is under."""
        ints = _Integers(len(leaf.loops), self.kernel.assumptions)
        fitting = self.fitting()
        places: dict[str, int] = {}
        guards: list[c.Expr] = []
        for step in leaf.steps:
            where = f"line {step.line}"
            try:
                if isinstance(step, c.If):
                    for test in _conjuncts(step.test):
                        if _of_data(test):
                            self.subscripts(test, fitting)
                            guards.append(test)
                        else:
                            fitting.check(test)
                            ints.keep(ints.condition(test, places))
                    continue
                low, high = fitting.check(step.low), fitting.check(step.high)
                least, most = c.RANGES[step.type]
                first = ints.whole(ints.of(step.low, places))
                last = ints.whole(ints.of(step.high, places))
                if high[1] >= most and self.stays_under(last, most, ints):
                    high = high[0], most - 1
                if low[0] < least or high[1] >= most:
                    raise _Differs(
                        f"the counter {step.var} is an {step.type}, and may "
                        f"reach {max(high[1] + 1, low[1])}"
                    )
                place = ints.named(f"L{len(places)}")
                ints.keep(place.ge_set(first) & place.le_set(last))
                fitting.ranges[step.var] = low[0], max(high[1], low[0])
                places[step.var] = len(places)
            except _NotAffine:
                asked = step.test if isinstance(step, c.If) else step.high
                raise _NotTaken(f"{where}: {c.show(asked)} is not affine") from None
            except _Differs as exc:
                raise _Differs(f"{where}: {exc}") from None
        return ints, fitting, guards

    def stays_under(self, value: isl.PwAff, most: int, ints: _Integers) -> bool:
        """Whether ``value < most`` for sizes of their types, asked of isl.

        A choice between two bounds is the smaller one, which its range alone does
        not show.
        """
        past = value.ge_set(ints.constant(most)).intersect(ints.points)
        for name, (least, greatest) in self.sizes.items():
            size = ints.named(name)
            past &= size.ge_set(ints.constant(least))
            past &= size.le_set(ints.constant(greatest))
        return past.is_empty()

    def wanted(self, statement: _Statement) -> tuple[isl.Set, list[c.Expr]]:
        """Where the schedule runs an instruction, and its conditions on data."""
        ints = _Integers(len(statement.loops), self.kernel.assumptions)
        ints.keep(self.kernel.points(statement))
        places = {loop.iname: k for k, loop in enumerate(statement.loops)}
        guards: list[c.Expr] = []
        for predicate in sorted(statement.insn.predicates, key=str):
            for test in _conjuncts(
                c.truth(self.kernel.value(predicate, statement.fixed))
            ):
                try:
                    if _of_data(test):
                        guards.append(test)
                    elif any(map(_narrows, _inside(test))):
                        raise _NotAffine
                    else:
                        ints.keep(ints.condition(test, places))
                except _NotAffine:
                    raise _NotTaken(f"{c.show(test)} is not affine") from None
        return ints.points, guards

    def paired(
        self, leaf: _Leaf, statement: _Statement, points: isl.Set,
        wanted: list[c.Expr],
    ) -> _Pair | None:
        """The pair, or ``None`` where the C's statement runs nowhere."""
        ints, fitting, guards = self.around(leaf)
        if ints.points.is_empty():
            return None
        insn = statement.insn
        where = f"line {leaf.assign.line}: {insn.id}"
        if type(insn).__name__ != "Assignment":
            raise _NotTaken(f"{insn.id} is a {type(insn).__name__}")
        if getattr(insn, "atomicity", ()):
            raise _NotTaken(f"{insn.id} is atomic")
        if len(leaf.loops) != len(statement.loops):
            raise _Differs(
                f"{where} is inside {len(leaf.loops)} loops, and the schedule has "
                f"{len(statement.loops)}"
            )
        here = {loop.var: k for k, loop in enumerate(leaf.loops)}
        there = {loop.iname: k for k, loop in enumerate(statement.loops)}

        if not ints.points.is_equal(points):
            more = ints.points.subtract(points)
            side = "the C also runs" if not more.is_empty() else "the C does not run"
            at = more if not more.is_empty() else points.subtract(ints.points)
            raise _Differs(f"{where}: {side} it at {_example(at)}")
        for one, others in ((guards, wanted), (wanted, guards)):
            for test in one:
                if not any(
                    self.same(*((test, other) if one is guards else (other, test)),
                              ints, fitting, here, there)
                    for other in others
                ):
                    raise _Differs(f"{where}: only one side asks {c.show(test)}")

        # what it does
        target = self.kernel.value(insn.assignee, statement.fixed)
        value = self.kernel.value(insn.expression, statement.fixed)
        assert isinstance(target, c.Read)
        value = c.convert(
            _settled(value, target.type if target.type in _REAL else "float64"),
            target.type,
        )
        try:
            self.subscripts(leaf.assign.target, fitting)
            self.subscripts(leaf.assign.value, fitting)
        except _Differs as exc:
            raise _Differs(f"{where}: {exc}") from None
        for mine, its in ((leaf.assign.target, target), (leaf.assign.value, value)):
            self.unlike = None
            if not self.same(mine, its, ints, fitting, here, there):
                a, b = self.unlike or (mine, its)
                raise _Differs(
                    f"{where}: {_typed(a)} in the C, {_typed(b)} in the kernel"
                )
        return _Pair(leaf, statement, points, target, value, tuple(wanted))

    def subscripts(self, node: c.Expr, fitting: _Fitting) -> None:
        """Every subscript in ``node`` is worked out inside its types."""
        for part in _inside(node):
            if isinstance(part, c.Read) and part.index is not None:
                fitting.check(part.index, address=True)

    def same(
        self, a: c.Expr, b: c.Expr, ints: _Integers, fitting: _Fitting,
        here: Mapping[str, int], there: Mapping[str, int],
    ) -> bool:
        """Whether the C's ``a`` is the kernel's ``b``."""

        def same(x: c.Expr, y: c.Expr) -> bool:
            return self.same(x, y, ints, fitting, here, there)

        def equal(x: c.Expr, y: c.Expr) -> bool:
            if any(map(_narrows, _inside(y))):
                return False
            try:
                return ints.is_zero(ints.plus(ints.of(x, here), ints.of(y, there), -1))
            except _NotAffine:
                return False

        a, b = _negated(a), _negated(b)
        if isinstance(b, c.Op) and b.op == "**" and self.power(a, b, same):
            return True
        if (
            isinstance(a, c.Call) and a.name == "pow" and a.type in _REAL
            and isinstance(a.args[1], c.Num) and a.args[1].value == 2.0
            and isinstance(b, c.Op) and b.op == "*" and a.type == b.type
            and same(a.args[0], b.args[0]) and same(a.args[0], b.args[1])
        ):
            return True
        if type(a) is type(b) and a.type == b.type:
            if isinstance(a, c.Num) and isinstance(b, c.Num):
                alike = _one_value(a.value, b.value)
            elif isinstance(a, c.Var):
                alike = here.get(a.name, a.name) == there.get(b.name, b.name)
            elif isinstance(a, c.Read):
                alike = a.name == b.name and (
                    a.index is b.index is None or equal(a.index, b.index)
                )
            elif isinstance(a, c.Op) and a.op in ("&&", "||"):
                mine, its = list(_chain(a, a.op)), list(_chain(b, a.op))
                alike = len(mine) == len(its) and all(map(same, mine, its))
            else:
                alike = (
                    getattr(a, "op", None) == getattr(b, "op", None)
                    and getattr(a, "name", None) == getattr(b, "name", None)
                    and len(_parts(a)) == len(_parts(b))
                    and all(map(same, _parts(a), _parts(b)))
                )
            if alike:
                return True
        if not _of_data(a) and not _of_data(b) and equal(a, b):
            fitting.check(a)
            return True
        if self.unlike is None:
            self.unlike = a, b
        return False

    @staticmethod
    def power(a: c.Expr, b: c.Op, same: Any) -> bool:
        """The ways C writes ``x ** n``, whose rounding is not compared."""
        base, exponent = b.args
        if a.type != b.type:
            return False
        if isinstance(a, c.Call) and a.name == "pow":
            return same(a.args[0], base) and same(
                a.args[1], c.convert(exponent, a.type)
            )
        return isinstance(a, c.Op) and a.op == "**" and same(a.args[0], base) and (
            same(a.args[1], exponent)
        )

    # }}}


def _used_names_in_function(function: c.Function) -> set[str]:
    """Return every identifier referenced in ``function``'s locals and body."""
    names: set[str] = set()

    def _visit_expr(expr: c.Expr | None) -> None:
        if expr is None:
            return
        for part in _inside(expr):
            if isinstance(part, c.Var | c.Read):
                names.add(part.name)

    def _visit_stmts(stmts: Sequence[c.Stmt]) -> None:
        for st in stmts:
            if isinstance(st, c.Assign):
                _visit_expr(st.target)
                _visit_expr(st.value)
            elif isinstance(st, c.If):
                _visit_expr(st.test)
                _visit_stmts(st.body)
            elif isinstance(st, c.Loop):
                _visit_expr(st.low)
                _visit_expr(st.high)
                _visit_stmts(st.body)

    for loc in function.locals:
        _visit_expr(loc.size)
    _visit_stmts(function.body)
    return names


def _one_value(a: Any, b: Any) -> bool:
    """Whether two literals are one value: ``-0.0`` is not ``0.0``."""
    return repr(a) == repr(b) if isinstance(a, float) and isinstance(b, float) else (
        a == b
    )


def _narrows(node: c.Expr) -> bool:
    """Whether the kernel itself asks for an integer type that may cut a value."""
    if not isinstance(node, c.Cast) or node.type not in c.RANGES:
        return False
    least, most = c.RANGES.get(node.arg.type, (-1 << 64, 1 << 64))
    return least < c.RANGES[node.type][0] or most > c.RANGES[node.type][1]


def _negated(node: c.Expr) -> c.Expr:
    """Normalize exact IEEE-754/signed-int negation and subtraction forms."""
    if isinstance(node, c.Cast):
        inside = _negated(node.arg)
        return c.convert(inside, node.type) if isinstance(inside, c.Num) else node
    signed = node.type in _REAL or node.type in ("int32", "int64")
    if not (isinstance(node, c.Op) and signed):
        return node
    if node.op == "*":
        one, other = node.args
        if isinstance(one, c.Num) and one.value == -1:
            return _negated(c.Op(node.type, "neg", (other,)))
    elif node.op == "neg":
        arg = _negated(node.args[0])
        if isinstance(arg, c.Num):
            return c.Num(node.type, -arg.value)
        if isinstance(arg, c.Op) and arg.op == "neg":
            return arg.args[0]
        if isinstance(arg, c.Op) and arg.op == "*":
            u, v = arg.args
            if isinstance(u, c.Num) and u.value != 0 and u.value == u.value:
                return _negated(c.Op(node.type, "*", (c.Num(node.type, -u.value), v)))
        return c.Op(node.type, "neg", (arg,))
    elif node.op == "-":
        lhs, rhs = node.args
        return c.Op(node.type, "+", (lhs, _negated(c.Op(node.type, "neg", (rhs,)))))
    return node


_REAL = ("float32", "float64")


def _typed(node: c.Expr) -> str:
    text = c.show(node)
    return f"{text if len(text) < 200 else text[:200] + '...'} ({node.type})"


def _example(points: isl.Set) -> str:
    """One point of a set, with the sizes."""
    point = points.sample_point()
    space = point.get_space()
    return ", ".join(
        f"{space.get_dim_name(kind, k)} = {point.get_coordinate_val(kind, k)}"
        for kind in (isl.dim_type.param, isl.dim_type.set)
        for k in range(space.dim(kind))
    ) or "its one point"


# }}}
