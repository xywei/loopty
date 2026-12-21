"""A sum's operands that read none of its binders, computed once before it."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as prim
from loopy.diagnostic import LoopyError
from loopy.symbolic import Reduction as LoopyReduction
from loopy.symbolic import TypeCast, get_dependencies

from loopty.lower import walk
from loopty.named import as_isl, as_isl_set, slab, to_named_set

__all__ = ["hoist_invariants"]

#: The nodes whose operands are always evaluated where they are, and are
_OPERATIONS = (prim.Sum, prim.Product, prim.Quotient, prim.Power, TypeCast, prim.Call)

#: The nodes that compute something, and are worth a temporary: not a load,
_COMPUTING = (
    prim.Sum,
    prim.Product,
    prim.Quotient,
    prim.FloorDiv,
    prim.Remainder,
    prim.Power,
    prim.Call,
    prim.If,
)


def hoist_invariants(kernel: Any) -> Any:
    """``kernel`` with each sum's operands that read none of its binders before it."""
    if kernel is None:
        return None
    entry = kernel.default_entrypoint
    candidates = [
        insn
        for insn in entry.instructions
        if isinstance(insn, lp.Assignment)
        and _has_reduction(insn.expression)
        and not _summed_on_hardware(entry, insn)
    ]
    if not candidates:
        return kernel
    substs = entry.substitutions
    candidates = [insn for insn in candidates if _may_hoist(insn.expression, substs)]
    if not candidates:
        return kernel
    try:
        typed = lp.infer_unknown_types(kernel, expect_completion=False)
    except Exception:  # noqa: BLE001 - code generation refuses it, with its message
        return kernel
    typed_entry = typed.default_entrypoint

    taken = entry.get_var_name_generator()
    numbers = itertools.count()

    def fresh() -> str:
        """``invariant_0``, ``invariant_1``, ...: the next name the kernel has not."""
        while True:
            name = f"invariant_{next(numbers)}"
            if not taken.is_name_conflicting(name):
                taken.add_name(name)
                return name

    ids = entry.get_instruction_id_generator()
    temporaries = dict(entry.temporary_variables)
    rewritten: dict[str, list[Any]] = {}
    for insn in candidates:
        typed_insn = typed_entry.id_to_insn.get(insn.id)
        if typed_insn is None:  # pragma: no cover - type inference keeps the ids
            continue
        operands = _Operands(entry, typed, insn, fresh)
        expression = operands.outside(insn.expression, typed_insn.expression)
        if not operands.found:
            continue
        before = []
        for name, (operand, dtype) in operands.found.items():
            temporaries[name] = lp.TemporaryVariable(
                name, dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
            )
            before.append(
                insn.copy(
                    id=ids(f"{insn.id}_{name}"),
                    assignee=prim.Variable(name),
                    expression=operand,
                    atomicity=(),
                    temp_var_type=lp.Optional(),
                )
            )
        rewritten[insn.id] = [
            *before,
            insn.copy(
                expression=expression,
                depends_on=insn.depends_on | {each.id for each in before},
            ),
        ]
    if not rewritten:
        return kernel
    instructions = [
        new for insn in entry.instructions for new in rewritten.get(insn.id, [insn])
    ]
    return kernel.with_kernel(
        entry.copy(instructions=instructions, temporary_variables=temporaries)
    )


def _has_reduction(expr: Any) -> bool:
    """Whether a sum is anywhere in ``expr``."""
    return any(isinstance(node, LoopyReduction) for node in walk(expr))


def _is_invariant_syntax(expr: Any, bound: frozenset[str], substs: Any) -> bool:
    if get_dependencies(expr) & bound:
        return False
    return not any(
        isinstance(node, LoopyReduction)
        or (
            isinstance(node, prim.Call)
            and getattr(node.function, "name", None) in substs
        )
        for node in walk(expr)
    )


def _may_hoist(expr: Any, substs: Any) -> bool:
    """Syntactic fast-path: could any reduction in ``expr`` hoist an operand?"""
    def _outside(node: Any) -> bool:
        if isinstance(node, LoopyReduction):
            return _inside(node.expr, frozenset(node.inames))
        return _descend(node, _outside)

    def _inside(node: Any, bound: frozenset[str]) -> bool:
        if isinstance(node, LoopyReduction):
            return _inside(node.expr, bound | set(node.inames))
        if _computes(node) and _is_invariant_syntax(node, bound, substs):
            return True
        if isinstance(node, prim.Sum | prim.Product):
            children = node.children
            count = 0
            while count < len(children) and _is_invariant_syntax(
                children[count], bound, substs
            ):
                count += 1
            if 2 <= count < len(children):
                return True
        return _descend(node, lambda c: _inside(c, bound))

    def _descend(node: Any, fn: Callable[[Any], bool]) -> bool:
        if isinstance(node, prim.Sum | prim.Product):
            return any(fn(c) for c in node.children)
        if isinstance(node, prim.Quotient):
            return fn(node.numerator) or fn(node.denominator)
        if isinstance(node, prim.Power):
            return fn(node.base) or fn(node.exponent)
        if isinstance(node, TypeCast):
            return fn(node.child)
        if isinstance(node, prim.Call):
            if getattr(node.function, "name", None) in substs:
                return False
            return any(fn(p) for p in node.parameters)
        return False

    return _outside(expr)


def _summed_on_hardware(entry: Any, insn: Any) -> bool:
    """Whether a sum of ``insn`` runs on a hardware axis, ``l.0`` say."""
    from loopy.kernel.data import HardwareConcurrentTag

    return any(
        entry.iname_tags_of_type(name, HardwareConcurrentTag)
        for name in insn.reduction_inames()
    )


class _Operands:
    """The operands of one instruction's sums that read none of their binders."""

    def __init__(
        self, entry: Any, typed: Any, insn: Any, fresh: Callable[[], str]
    ) -> None:
        from loopy.type_inference import TypeReader

        self.entry = entry
        self.insn = insn
        self.fresh = fresh
        self.typed_entry = typed.default_entrypoint
        self.callables = typed.callables_table
        self.reader = TypeReader(self.typed_entry, self.callables)
        self.found: dict[str, tuple[Any, Any]] = {}
        self._by_operand: dict[Any, str] = {}
        self._always: dict[frozenset[str], bool] = {}
        #: The instruction's instances, once :meth:`_domain` has asked.
        self._instances: tuple[Any] | None = None
        self._memory = set(entry.temporary_variables) | {
            arg.name for arg in entry.args if isinstance(arg, lp.ArrayArg)
        }


    def outside(self, expr: Any, typed: Any) -> Any:
        """``expr``, outside every sum, with the sums in it rewritten."""
        if isinstance(expr, LoopyReduction):
            context = self._context(typed)
            if context is None:
                return expr
            return self._reduction(expr, typed, frozenset(), context)
        return self._children(
            expr, typed, lambda child, other, _ctx: self.outside(child, other), None
        )

    def _reduction(
        self, expr: Any, typed: Any, bound: frozenset[str], context: str
    ) -> Any:
        """A sum, its body rewritten with its binders and the enclosing ones bound."""
        if not isinstance(typed, LoopyReduction) or typed.inames != expr.inames:
            return expr
        body = self._inside(expr.expr, typed.expr, bound | set(expr.inames), context)
        if body is expr.expr:
            return expr
        return LoopyReduction(
            expr.operation, expr.inames, body, expr.allow_simultaneous
        )

    def _inside(
        self, expr: Any, typed: Any, bound: frozenset[str], context: str
    ) -> Any:
        """``expr`` in a sum over ``bound``, written in ``context``."""
        if self._context(typed) != context:
            return expr
        if isinstance(expr, LoopyReduction):
            return self._reduction(expr, typed, bound, context)
        if self._invariant(expr, bound):
            if _computes(expr):
                moved = self._move(expr, typed, bound)
                if moved is not None:
                    return moved
            # A leaf, or an operand that cannot move as a whole: a part of it
            # may.
        if isinstance(expr, prim.Sum | prim.Product) and self._real(typed):
            led = self._leading(expr, typed, bound, context)
            if led is not None:
                return led
        return self._children(
            expr,
            typed,
            lambda child, other, ctx: self._inside(child, other, bound, ctx),
            context,
        )

    def _leading(
        self, expr: Any, typed: Any, bound: frozenset[str], context: str
    ) -> Any:
        """A real sum or product whose leading operands read no binder, them moved."""
        children = expr.children
        if len(typed.children) != len(children):
            return None
        count = 0
        while count < len(children) and self._invariant(children[count], bound):
            count += 1
        if count < 2 or count == len(children):
            return None
        kind = type(expr)
        lead, typed_lead = kind(children[:count]), kind(typed.children[:count])
        if self._dtype(typed_lead) != self._dtype(typed):
            return None
        moved = self._move(lead, typed_lead, bound)
        if moved is None:
            return None
        rest = [
            self._inside(child, other, bound, context)
            for child, other in zip(
                children[count:], typed.children[count:], strict=True
            )
        ]
        return kind((moved, *rest))

    def _children(
        self,
        expr: Any,
        typed: Any,
        rec: Callable[[Any, Any, str | None], Any],
        context: str | None,
    ) -> Any:
        """``expr`` with ``rec`` applied to each operand :data:`_OPERATIONS` evalu..."""
        if not isinstance(expr, _OPERATIONS) or type(typed) is not type(expr):
            return expr
        if isinstance(expr, prim.Sum | prim.Product):
            if len(typed.children) != len(expr.children):
                return expr
            children = tuple(
                rec(child, other, context)
                for child, other in zip(expr.children, typed.children, strict=True)
            )
            if all(
                new is old for new, old in zip(children, expr.children, strict=True)
            ):
                return expr
            return type(expr)(children)
        if isinstance(expr, prim.Quotient):
            numerator = rec(expr.numerator, typed.numerator, context)
            denominator = rec(expr.denominator, typed.denominator, context)
            if numerator is expr.numerator and denominator is expr.denominator:
                return expr
            return prim.Quotient(numerator, denominator)
        if isinstance(expr, prim.Power):
            base = rec(expr.base, typed.base, context)
            exponent = rec(expr.exponent, typed.exponent, context)
            if base is expr.base and exponent is expr.exponent:
                return expr
            return prim.Power(base, exponent)
        if isinstance(expr, TypeCast):
            child = rec(expr.child, typed.child, context)
            return expr if child is expr.child else TypeCast(expr.type, child)
        return self._call(expr, typed, rec, context)

    def _call(
        self,
        expr: Any,
        typed: Any,
        rec: Callable[[Any, Any, str | None], Any],
        context: str | None,
    ) -> Any:
        """A call, its arguments each in the type context of its parameter."""
        name = getattr(typed.function, "name", None)
        if (
            name is None
            or name in self.entry.substitutions
            or name not in self.callables
            or len(typed.parameters) != len(expr.parameters)
        ):
            return expr
        dtypes = self.callables[name].arg_id_to_dtype or {}
        parameters = []
        for position, (parameter, other) in enumerate(
            zip(expr.parameters, typed.parameters, strict=True)
        ):
            dtype = dtypes.get(position)
            if dtype is None:
                parameters.append(parameter)
                continue
            inner = _type_context(self.entry, dtype)
            if context is not None and inner != context:
                parameters.append(parameter)
                continue
            parameters.append(rec(parameter, other, inner))
        if all(
            new is old for new, old in zip(parameters, expr.parameters, strict=True)
        ):
            return expr
        return type(expr)(expr.function, tuple(parameters))


    def _move(self, expr: Any, typed: Any, bound: frozenset[str]) -> Any:
        """The temporary ``expr`` is moved into, or ``None`` where it may not move."""
        name = self._by_operand.get(expr)
        if name is not None:
            return prim.Variable(name)
        dtype = self._dtype(typed)
        if dtype is None or dtype.numpy_dtype.kind not in "fc":
            return None
        if (
            get_dependencies(expr) & self._memory
            and not self._reads_in_bounds(expr)
            and not self._always_a_term(bound)
        ):
            return None
        name = self.fresh()
        self._by_operand[expr] = name
        self.found[name] = (expr, dtype)
        return prim.Variable(name)

    def _invariant(self, expr: Any, bound: frozenset[str]) -> bool:
        """Whether ``expr`` reads no binder, and holds no sum and no substitution."""
        if get_dependencies(expr) & bound:
            return False
        return not any(
            isinstance(node, LoopyReduction)
            or (
                isinstance(node, prim.Call)
                and getattr(node.function, "name", None) in self.entry.substitutions
            )
            for node in walk(expr)
        )

    def _reads_in_bounds(self, expr: Any) -> bool:
        """Whether every cell ``expr`` reads is in its array at every instance."""
        domain = self._domain()
        if domain is None:
            return False
        for name in get_dependencies(expr) & set(self.entry.temporary_variables):
            if not self.entry.temporary_variables[name].shape:
                return False
        return all(
            self._in_bounds(node, domain)
            for node in walk(expr)
            if isinstance(node, prim.Subscript)
        )

    def _domain(self) -> Any:
        """The instruction's instances, as loopy checks its reads over them."""
        if self._instances is None:
            from loopy.kernel.instruction import get_insn_domain

            try:
                domain = as_isl(get_insn_domain(self.insn, self.entry))
                # As a set on both loopies (loopy 2025.2 keeps a basic set):
                # isl asks a set only whether it is plainly the universe.
                assumptions = as_isl_set(self.entry.assumptions)
                if not assumptions.plain_is_universe():
                    domain, assumptions = isl.align_two(domain, assumptions)
                    domain = domain & assumptions
                self._instances = (domain,)
            except (LoopyError, isl.Error):  # pragma: no cover - none in bounds
                self._instances = (None,)
        return self._instances[0]

    def _in_bounds(self, node: Any, domain: Any) -> bool:
        """Whether the cells subscript ``node`` reads are inside its array's shape."""
        from loopy.symbolic import get_access_map

        if not isinstance(node.aggregate, prim.Variable):
            return False
        name = node.aggregate.name
        array = self.entry.arg_dict.get(name) or self.entry.temporary_variables.get(
            name
        )
        shape = getattr(array, "shape", None)
        index = node.index if isinstance(node.index, tuple) else (node.index,)
        if (
            not isinstance(shape, tuple)
            or len(shape) != len(index)
            or any(axis is None for axis in shape)
        ):
            return False
        sizes = set().union(*(get_dependencies(axis) for axis in shape))
        missing = sizes - set(domain.get_var_dict())
        values = {arg.name for arg in self.entry.args if isinstance(arg, lp.ValueArg)}
        if not missing <= values:
            return False
        for size in sorted(missing):
            position = domain.dim(isl.dim_type.param)
            domain = domain.add_dims(isl.dim_type.param, 1).set_dim_name(
                isl.dim_type.param, position, size
            )
        if not get_dependencies(index) <= set(domain.get_var_dict()):
            return False
        try:
            cells = as_isl(get_access_map(to_named_set(domain), index)).range()
            box = isl.Set.universe(cells.get_space())
            for axis, extent in enumerate(shape):
                box = box & slab(box.get_space(), axis, extent)
            return cells.is_subset(box)
        except (LoopyError, isl.Error):
            return False

    def _always_a_term(self, bound: frozenset[str]) -> bool:
        """Whether the sums over ``bound`` have a term at every instance."""
        known = self._always.get(bound)
        if known is not None:
            return known
        loops = sorted(self.insn.within_inames)
        try:
            whole = as_isl(
                self.entry.get_inames_domain(frozenset(self.insn.within_inames) | bound)
            )
            nest = as_isl(
                self.entry.get_inames_domain(frozenset(self.insn.within_inames))
            )
            whole = whole.project_out_except(loops, [isl.dim_type.set])
            nest = nest.project_out_except(loops, [isl.dim_type.set])
            nest, whole = isl.align_two(nest, whole)
            whole = isl.align_spaces(whole, nest)
            always = nest.is_subset(whole)
        except (LoopyError, isl.Error):  # pragma: no cover - the reads stay
            always = False
        self._always[bound] = always
        return always


    def _dtype(self, typed: Any) -> Any:
        """The type loopy infers for a node of the typed kernel, or ``None``."""
        try:
            found = self.reader(typed)
        except Exception:  # noqa: BLE001 - a node loopy cannot type stays put
            return None
        if not isinstance(found, list | tuple):
            # A sum's type comes back on its own, any other node's in a list.
            return found
        if len(found) != 1:
            return None
        return found[0]

    def _context(self, typed: Any) -> str | None:
        """The type context loopy writes a node of the typed kernel in, if any."""
        dtype = self._dtype(typed)
        return None if dtype is None else _type_context(self.entry, dtype)

    def _real(self, typed: Any) -> bool:
        """Whether a node is real-valued: loopy groups a complex product's factors."""
        dtype = self._dtype(typed)
        return dtype is not None and dtype.numpy_dtype.kind == "f"


def _type_context(entry: Any, dtype: Any) -> str | None:
    """loopy's type context for ``dtype``: ``"d"``, ``"f"``, ``"i"`` or ``"b"``."""
    from loopy.expression import dtype_to_type_context

    return dtype_to_type_context(entry.target, dtype)


def _computes(expr: Any) -> bool:
    """Whether ``expr`` computes something, outside its subscripts."""
    if isinstance(expr, TypeCast):
        return _computes(expr.child)
    if (
        isinstance(expr, prim.Product)
        and len(expr.children) == 2
        and _is_minus_one(expr.children[0])
    ):
        return _computes(expr.children[1])
    return isinstance(expr, _COMPUTING)


def _is_minus_one(value: Any) -> bool:
    """Whether ``value`` is the literal ``-1``, of any numeric type."""
    import numpy as np

    return (
        isinstance(value, int | float | np.number)
        and not isinstance(value, bool)
        and value == -1
    )
