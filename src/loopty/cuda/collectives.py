"""A step a group of threads takes together, on tiles, written as one call.

Each thread passes the address of its sub-array to a function in a
caller-provided header. The collective declaration specifies argument
types, memory spaces, shapes, strides, alignment, architecture and group
size. The decorated Python body is a reference for the whole group.
The C++ implementation is trusted and must be verified by its author.

Who reaches the call is checked when loopy writes it, because a call that
only some threads of a group reach compiles, and hangs on the device. The
block must be a whole number of groups within any declared group count.
The default uses one thread axis (``l.0``). A collective opting into linear
thread order can use up to three thread axes, with x varying fastest.
The call must be inside the loop over threads, under no condition, and in
loops every thread of the block runs alike. The group index must be passed
as ``tid // threads``.
The caller is responsible for the barriers and fences around the call, which the
kernel writes and loopy places (the block's threads must finish writing a
tile before the call reads it, and the call must finish before the tile is
written again).

The class behind it, :class:`CollectiveCallable`, derives from loopy's
``ScalarCallable`` although it takes arrays: loopy 2025.2's passes know two
kinds of callable, a kernel and a scalar function, and refuse any other.
Every method a scalar callable has that would read its arguments as scalars
is overridden here. It is a pretence loopy does not promise to keep working.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import numbers
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from constantdict import constantdict
from loopy.diagnostic import LoopyError
from loopy.kernel.data import AddressSpace
from loopy.kernel.function_interface import (
    ArrayArgDescriptor,
    ScalarCallable,
    ValueArgDescriptor,
)
from loopy.types import NumpyType

__all__ = [
    "Collective",
    "CollectiveCallable",
    "Operand",
    "collective",
    "group_index",
    "registers",
    "shared",
    "value",
]

#: The memory spaces an operand may be in, as loopy's address spaces.
SPACES = {
    "registers": AddressSpace.PRIVATE,
    "shared": AddressSpace.LOCAL,
    "global": AddressSpace.GLOBAL,
}

#: The spaces of an operand passed by value.
VALUES = ("value", "group index")


@dataclass(frozen=True)
class Operand:
    """One argument of a collective: its name, element type, space and layout.

    ``space`` is ``"registers"``, ``"shared"``, ``"global"``, ``"value"`` (a
    scalar passed by value) or ``"group index"`` (the index of the calling
    thread's group in the block, which must be passed as ``tid // threads``);
    ``shape`` is the sub-array's shape as loopy sees it, ``()`` for a value.
    ``written`` marks an operand the call writes in place (an accumulator).

    The function behind a collective receives only the address of the
    sub-array's first element and reads the rest with a layout of its own,
    so the sub-array must be laid out as that layout says:

    * ``strides``: the sub-array's strides, in elements, one per axis of
      ``shape``; row-major (C order) over ``shape`` when not given;
    * ``align``: the byte alignment its first element must have.

    A ``"group index"`` may say ``count``, how many groups the function has
    tiles for: the call reads the tile of group ``wg`` at an offset of its
    own and checks nothing, so a block with more groups than that would read
    outside the tiles.
    """

    name: str
    dtype: str
    space: str
    shape: tuple[int, ...] = ()
    written: bool = False
    strides: tuple[int, ...] | None = None
    align: int = 1
    count: int | None = None

    @property
    def expected_strides(self) -> tuple[int, ...]:
        if self.strides is not None:
            return tuple(self.strides)
        out, step = [], 1
        for extent in reversed(self.shape):
            out.append(step)
            step *= extent
        return tuple(reversed(out))

    @property
    def numpy_dtype(self) -> np.dtype:
        from loopy.target.cuda import vec

        if hasattr(vec, self.dtype):
            return np.dtype(getattr(vec, self.dtype))
        return np.dtype(self.dtype)


# {{{ the operands, in words


def registers(dtype: str, *shape: int, written: bool = False) -> Operand:
    """Each thread's own registers: ``shape`` elements of ``dtype`` per thread."""
    return Operand("", dtype, "registers", tuple(shape), written=written)


def shared(dtype: str, shape: tuple[int, ...], *,
           strides: tuple[int, ...] | None = None, align: int = 1,
           written: bool = False) -> Operand:
    """A tile in shared memory, one for the block, read from its first element."""
    return Operand("", dtype, "shared", tuple(shape), written=written,
                   strides=strides, align=align)


def value(dtype: str) -> Operand:
    """A scalar passed by value."""
    return Operand("", dtype, "value")


def group_index(count: int | None = None) -> Operand:
    """The calling thread's group in the block: ``tid // threads``, as it is.

    ``count`` is the most groups a block may have, where the function has
    tiles for that many and no more.
    """
    return Operand("", "int32", "group index", count=count)


# }}}


def _shape(descr: ArrayArgDescriptor) -> tuple[Any, ...]:
    return tuple(descr.shape) if descr.shape is not None else ()


def _strides(descr: ArrayArgDescriptor) -> tuple[Any, ...] | None:
    if descr.dim_tags is None:
        return None
    return tuple(getattr(tag, "stride", None) for tag in descr.dim_tags)


def _start_offset(kernel: Any, sub_array: Any) -> Any:
    """The offset of a sub-array's first element in its array, in elements."""
    from loopy.symbolic import SubArrayRef, get_start_subscript_from_sar

    if not isinstance(sub_array, SubArrayRef):
        return None
    start = get_start_subscript_from_sar(sub_array, kernel)
    array = kernel.get_var_descriptor(sub_array.subscript.aggregate.name)
    return sum(tag.stride * index
               for tag, index in zip(array.dim_tags, start.index_tuple, strict=True))


def _is_aligned(offset: Any, itemsize: int, align: int) -> bool:
    """Whether ``offset`` elements of ``itemsize`` bytes is a multiple of
    ``align`` bytes for every value of the inames it depends on."""
    if isinstance(offset, numbers.Integral):
        return (int(offset) * itemsize) % align == 0
    from pymbolic.mapper.coefficient import CoefficientCollector

    try:
        coefficients = CoefficientCollector()(offset)
    except Exception:  # noqa: BLE001 (not linear: alignment not shown)
        return False
    return all(isinstance(c, numbers.Integral) and (int(c) * itemsize) % align == 0
               for c in coefficients.values())


def _number(expr: Any) -> int | None:
    """``expr`` as an int, where it is a number."""
    if isinstance(expr, numbers.Integral):
        return int(expr)
    return None


@dataclass(frozen=True, init=False)
class CollectiveCallable(ScalarCallable):
    """The loopy callable of a collective: contract, function and header.

    ``group`` is the number of threads that call it together.
    """

    name: str
    name_in_target: str
    header: str
    group: int
    operands: tuple[Operand, ...]
    archs: tuple[str, ...]
    thread_order: str

    def __init__(
        self,
        name: str,
        name_in_target: str,
        header: str,
        group: int,
        operands: tuple[Operand, ...],
        arg_id_to_dtype: Mapping | None = None,
        arg_id_to_descr: Mapping | None = None,
        *, archs: tuple[str, ...], thread_order: str = "x",
    ) -> None:
        _check_group(group, thread_order)
        if not archs:
            raise ValueError("provide the architectures supported by the collective")
        super().__init__(name, arg_id_to_dtype=arg_id_to_dtype,
                         arg_id_to_descr=arg_id_to_descr,
                         name_in_target=name_in_target)
        object.__setattr__(self, "header", header)
        object.__setattr__(self, "group", group)
        object.__setattr__(self, "operands", tuple(operands))
        object.__setattr__(self, "archs", tuple(archs))
        object.__setattr__(self, "thread_order", thread_order)

    # {{{ the contract

    def _written(self) -> list[int]:
        return [i for i, op in enumerate(self.operands) if op.written]

    def with_types(self, arg_id_to_dtype: Mapping, clbl_inf_ctx: Any) -> tuple:
        typed: dict[int, Any] = {}
        for position, operand in enumerate(self.operands):
            given = arg_id_to_dtype.get(position)
            want = operand.numpy_dtype
            if given is not None and given.numpy_dtype != want:
                raise LoopyError(
                    f"{self.name} takes {operand.name} as {operand.dtype}; "
                    f"the kernel passes {given.numpy_dtype}. Convert it before "
                    "the call, or stage it in the type the contract names"
                )
            typed[position] = NumpyType(want)
        # The outputs are the operands written in place, in their order, as
        # loopy numbers a call's assignees: -1, -2, ...
        for k, position in enumerate(self._written()):
            typed[-1 - k] = typed[position]
        return self.copy(arg_id_to_dtype=constantdict(typed)), clbl_inf_ctx

    def with_descrs(self, arg_id_to_descr: Mapping, clbl_inf_ctx: Any) -> tuple:
        for position, operand in enumerate(self.operands):
            descr = arg_id_to_descr.get(position)
            if descr is None:
                continue
            if operand.space in VALUES:
                if not isinstance(descr, ValueArgDescriptor):
                    raise LoopyError(
                        f"{self.name} takes {operand.name} as a value; the "
                        "kernel passes an array"
                    )
                continue
            if not isinstance(descr, ArrayArgDescriptor):
                raise LoopyError(
                    f"{self.name} takes {operand.name} as a tile in "
                    f"{operand.space}; the kernel passes a value. Pass it as "
                    f"a sub-array, [i, j]: {operand.name}[i, j]"
                )
            if descr.address_space != SPACES[operand.space]:
                raise LoopyError(
                    f"{self.name} reads {operand.name} in {operand.space} "
                    f"memory; the kernel's array is in {descr.address_space}. "
                    f"Stage it into {operand.space} first"
                )
            shape = _shape(descr)
            if shape != tuple(operand.shape):
                raise LoopyError(
                    f"{self.name} takes {operand.name} of shape "
                    f"{tuple(operand.shape)}; the kernel passes {shape}"
                )
            strides = _strides(descr)
            if strides is not None:
                strides = tuple(int(s) if isinstance(s, numbers.Integral) else s
                                for s in strides)
            want = operand.expected_strides
            # Loopy infers zero stride when the swept index is constant.
            # A singleton axis contributes only coordinate zero to the address.
            if strides is None or len(strides) != len(want) or any(
                stride != expected and extent != 1
                for stride, expected, extent in zip(strides, want, shape, strict=True)
            ):
                raise LoopyError(
                    f"{self.name} reads {operand.name} from the address of its "
                    f"first element, as a {tuple(operand.shape)} tile with "
                    f"strides {want}; the kernel's sub-array has strides "
                    f"{strides}. Sweep the axes in the array's own order, over "
                    "an array whose last axes have exactly the tile's extents"
                )
        return self.copy(arg_id_to_descr=constantdict(arg_id_to_descr)), clbl_inf_ctx

    def _check_who_reaches(self, kernel: Any, insn: Any, callables_table: Any) -> None:
        """Refuse, in words, a call that not every thread of its group reaches."""
        import islpy as isl
        from loopy.kernel.data import LocalInameTag

        from loopty.named import as_isl_set, guarded_domain

        name, group = self.name, self.group
        _, lsize = kernel.get_grid_size_upper_bounds_as_exprs(callables_table)
        sizes = [_number(extent) for extent in lsize]
        if not sizes or any(extent is None for extent in sizes):
            raise LoopyError(
                f"{name} is called by groups of {group} threads together, so "
                "the block's size must be a number loopy knows when it writes "
                f"the kernel; this kernel's block is {tuple(lsize)}"
            )
        if len(sizes) > 3 or any(extent <= 0 for extent in sizes):
            raise LoopyError(f"{name} needs a valid CUDA block, got {tuple(sizes)}")
        if self.thread_order == "x" and any(extent != 1 for extent in sizes[1:]):
            raise LoopyError(
                f"{name} is called by groups of {group} consecutive threads; "
                f"lay the block out along one thread axis (l.0). This kernel's "
                f"block is {tuple(sizes)}"
            )
        block = math.prod(sizes)
        if block % group:
            raise LoopyError(
                f"{name} is called by groups of {group} threads together; this "
                f"kernel's block of {block} threads is not a whole number of "
                f"groups. Make the block a multiple of {group}"
            )
        for operand in self.operands:
            if (operand.space == "group index" and operand.count is not None
                    and block // group > operand.count):
                raise LoopyError(
                    f"{name} has tiles for {operand.count} groups of {group} "
                    f"threads and does not check which group's tile it reads; "
                    f"this kernel's block of {block} threads is "
                    f"{block // group} groups, and the threads past the first "
                    f"{operand.count * group} would read outside the tiles. "
                    f"Make the block {operand.count * group} threads or fewer"
                )
        # Recover the physical axes from hardware tags, independently of
        # the order of the loop nest. CUDA enumerates x, then y, then z.
        axes = {}
        for iname in sorted(insn.within_inames):
            for tag in kernel.iname_tags_of_type(iname, LocalInameTag):
                if (tag.axis in axes or iname in axes.values()
                        or not 0 <= tag.axis < len(sizes)):
                    raise LoopyError(f"{name} needs one loop per thread axis")
                axes[tag.axis] = iname
        for axis, extent in enumerate(sizes):
            if axis not in axes and (axis == 0 or extent != 1):
                raise LoopyError(
                    f"{name} must be reached by every thread of its group, each "
                    f"calling it once; put the call inside the loop tagged l.{axis}"
                )
        if insn.predicates:
            conditions = " and ".join(str(p) for p in insn.predicates)
            raise LoopyError(
                f"{name} must be reached by every thread of its group, and this "
                f"call is under a condition ({conditions}); threads that skip "
                "it leave the others waiting forever. Move the condition off "
                "the call"
            )
        within = frozenset(insn.within_inames)
        domain = as_isl_set(guarded_domain(kernel, within, ()))
        names = domain.get_var_names(isl.dim_type.set)
        for position in reversed(range(len(names))):
            if names[position] not in within:
                domain = domain.project_out(isl.dim_type.set, position, 1)
        names = domain.get_var_names(isl.dim_type.set)
        # For each point of the other loops require the *product* of all
        # thread ranges. Checking the projection on each axis misses holes.
        every = domain
        for thread in axes.values():
            every = every.eliminate(isl.dim_type.set, names.index(thread), 1)
        space = every.get_space()
        for axis, thread in axes.items():
            every = (every
                     .add_constraint(isl.Constraint.ineq_from_names(space, {thread: 1}))
                     .add_constraint(isl.Constraint.ineq_from_names(
                         space, {1: sizes[axis] - 1, thread: -1})))
        if not every.is_equal(domain):
            threads = ", ".join(axes.values())
            raise LoopyError(
                f"{name} must be reached by every thread of its group; in this "
                f"kernel the loop over threads ({threads}) does not cover the "
                f"whole block of {block} at every point of the loops around the "
                f"call (missing: {every.subtract(domain)}, outside the block: "
                f"{domain.subtract(every)}). Use the full block at each iteration"
            )
        for operand, parameter in zip(self.operands, insn.expression.parameters,
                                      strict=False):
            if operand.space != "group index":
                continue
            from pymbolic import var

            # Match the spelling exactly. Algebraic simplification could
            # accept a larger intermediate that overflows before division.
            linear = var(axes[0])
            for axis in range(1, len(sizes)):
                if axis in axes and sizes[axis] > 1:
                    linear = linear + math.prod(sizes[:axis]) * var(axes[axis])
            expected = linear // group
            if block == group and _number(parameter) == 0:
                continue
            if parameter != expected:
                raise LoopyError(
                    f"{name} takes {operand.name}, the calling thread's group, "
                    f"as {expected}; the call passes {parameter}"
                )

    # }}}

    # {{{ loopy's interface

    def is_ready_for_codegen(self) -> bool:
        return self.arg_id_to_dtype is not None and self.arg_id_to_descr is not None

    def get_hw_axes_sizes(self, arg_id_to_arg: Any, space: Any,
                          callables_table: Any) -> tuple:
        # The call runs inside the thread axes it is given; it owns none.
        return {}, {}

    def get_used_hw_axes(self, callables_table: Any) -> tuple:
        return frozenset(), frozenset()

    def generate_preambles(self, target: Any) -> Iterator[tuple[str, str]]:
        arch = getattr(target, "arch", None)
        if arch not in self.archs:
            raise LoopyError(
                f"{self.name} is written for {', '.join(self.archs)}; the "
                f"kernel's target is for {arch or 'no named architecture'}. "
                f"Build it with loopty.cuda.CudaTarget({self.archs[0]!r})"
            )
        yield (f"01_loopty_collective_{self.header}", f'#include "{self.header}"')

    def emit_call(self, expression_to_code_mapper: Any, expression: Any,
                  target: Any) -> Any:
        raise LoopyError(
            f"{self.name} is a collective: it is a statement of its own, "
            "[i]: acc[i] = f([i]: acc[i], ...), and not part of an expression"
        )

    def emit_call_insn(self, insn: Any, target: Any,
                       expression_to_code_mapper: Any) -> tuple:
        from loopy.expression import dtype_to_type_context
        from pymbolic import var
        from pymbolic.mapper.stringifier import PREC_NONE

        ecm = expression_to_code_mapper
        parameters = list(insn.expression.parameters)
        if len(parameters) != len(self.operands):
            raise LoopyError(
                f"{self.name} takes {len(self.operands)} arguments; the call "
                f"passes {len(parameters)}"
            )
        # The native function mutates its inputs. Loopy tracks writes using
        # the assignees, so even a different slice of the same array would
        # make the dependency analysis describe a different operation.
        outputs = self._written()
        if len(insn.assignees) != len(outputs):
            raise LoopyError(f"{self.name} needs {len(outputs)} in-place outputs")
        for dest, position in zip(insn.assignees, outputs, strict=True):
            if dest != parameters[position]:
                raise LoopyError(
                    f"{self.name} updates {self.operands[position].name} in place; "
                    f"assign to exactly {parameters[position]}, got {dest}"
                )
        kernel = ecm.kernel
        self._check_who_reaches(kernel, insn, ecm.codegen_state.callables_table)
        for operand, parameter in zip(self.operands, parameters, strict=True):
            if operand.space in VALUES or operand.align <= 1:
                continue
            offset = _start_offset(kernel, parameter)
            if offset is None:
                continue  # not a sub-array: with_descrs has refused it
            array = kernel.get_var_descriptor(parameter.subscript.aggregate.name)
            itemsize = operand.numpy_dtype.itemsize
            base = max(getattr(array, "alignment", None) or 0, itemsize)
            if base % operand.align != 0:
                raise LoopyError(
                    f"{self.name} needs {operand.name} to start on a "
                    f"{operand.align}-byte boundary; {array.name} is declared "
                    f"with {base}. Declare it with alignment={operand.align}"
                )
            if not _is_aligned(offset, itemsize, operand.align):
                raise LoopyError(
                    f"{self.name} needs {operand.name} to start on a "
                    f"{operand.align}-byte boundary; the kernel's sub-array "
                    f"starts {offset} elements of {itemsize} bytes into "
                    f"{array.name}"
                )
        # The in-place outputs are passed as arguments; the assignees name the
        # same arrays and are not written by the statement itself.
        code = [
            ecm(
                parameter,
                PREC_NONE,
                dtype_to_type_context(target, self.arg_id_to_dtype[i]),
                self.arg_id_to_dtype[i],
            ).expr
            for i, parameter in enumerate(parameters)
        ]
        return var(self.name_in_target)(*code), False

    def with_added_arg(self, arg_dtype: Any, arg_descr: Any) -> Any:
        raise LoopyError(f"{self.name} is a collective; it takes no added arguments")

    def get_called_callables(self, callables_table: Any,
                             recursive: bool = True) -> frozenset:
        return frozenset()

    def with_name(self, name: Any) -> CollectiveCallable:
        return self.copy(name=name)

    def is_type_specialized(self) -> bool:
        return self.arg_id_to_dtype is not None and -1 in self.arg_id_to_dtype

    # }}}


# {{{ @collective


@dataclass(frozen=True)
class Collective:
    """A collective: the function it calls, its contract and its reference body.

    Made by :func:`collective`. ``register(t_unit)`` lets a loopy kernel call
    it by :attr:`name`; calling it in Python runs the reference body on the
    group's operands (:meth:`__call__`).
    """

    name: str
    function: str
    header: str
    threads: int
    operands: tuple[Operand, ...]
    archs: tuple[str, ...]
    reference: Callable[..., Any]
    thread_order: str = "x"

    def callable(self) -> CollectiveCallable:
        """The loopy callable a kernel's call statement resolves to."""
        return CollectiveCallable(self.name, self.function, self.header,
                                  self.threads, self.operands, archs=self.archs,
                                  thread_order=self.thread_order)

    def register(self, t_unit: Any) -> Any:
        """``t_unit`` with this collective callable by its name."""
        import loopy as lp

        return lp.register_callable(t_unit, self.name, self.callable())

    def __call__(self, *arguments: Any) -> Any:
        """The reference body, on the whole group's operands.

        A ``registers`` operand is an array of shape ``(threads, *shape)``,
        row ``t`` thread ``t``'s registers; a ``shared`` operand is the tile,
        of its shape; a value and the group's index are numbers. Each is
        checked against the contract and copied; the reference body returns
        the operands it writes, in their order (one array, or a tuple).
        """
        if len(arguments) != len(self.operands):
            raise TypeError(
                f"{self.name} takes {len(self.operands)} operands "
                f"({', '.join(op.name for op in self.operands)}); "
                f"{len(arguments)} were given"
            )
        given = []
        for operand, argument in zip(self.operands, arguments, strict=True):
            if operand.space in VALUES:
                if (operand.space == "group index" and operand.count is not None
                        and not 0 <= argument < operand.count):
                    raise ValueError(
                        f"{self.name} has tiles for {operand.count} groups; "
                        f"{operand.name} is {argument}, and must be from 0 to "
                        f"{operand.count - 1}"
                    )
                given.append(argument)
                continue
            array = np.asarray(argument)
            shape = ((self.threads, *operand.shape) if operand.space == "registers"
                     else tuple(operand.shape))
            if array.shape != shape or array.dtype != operand.numpy_dtype:
                raise ValueError(
                    f"{self.name}'s reference body takes {operand.name} as "
                    f"{operand.dtype} of shape {shape} (the whole group's); it "
                    f"was given {array.dtype} of shape {array.shape}"
                )
            given.append(array.copy())
        return self.reference(*given)


def _check_group(threads: int, thread_order: str) -> None:
    if type(threads) is not int or threads <= 0:
        raise ValueError("collective threads must be a positive integer")
    if thread_order not in ("x", "linear"):
        raise ValueError("thread_order must be 'x' or 'linear'")


def collective(function: str, *, header: str, threads: int,
               archs: tuple[str, ...], thread_order: str = "x",
               **operands: Operand) -> Callable[[Callable[..., Any]], Collective]:
    """Declare a collective: ``function`` of ``header``, called by ``threads`` at once.

    Each keyword names one argument of the decorated function, the reference
    body, and says what it is: :func:`registers`, :func:`shared`,
    :func:`value` or :func:`group_index`. The arguments come in the reference
    body's order, which is the call's. Set ``thread_order="linear"`` only for
    functions that group threads by ``x + nx*y + nx*ny*z`` across a block.
    The default ``"x"`` requires one-dimensional blocks.
    """
    _check_group(threads, thread_order)

    def declare(reference: Callable[..., Any]) -> Collective:
        names = list(inspect.signature(reference).parameters)
        if sorted(names) != sorted(operands):
            raise TypeError(
                f"@collective names {', '.join(operands) or 'no operands'}; "
                f"{reference.__name__} takes {', '.join(names) or 'none'}. "
                "Name each argument once"
            )
        ordered = tuple(dataclasses.replace(operands[n], name=n) for n in names)
        return Collective(reference.__name__, function, header, threads,
                          ordered, tuple(archs), reference, thread_order)

    return declare


# }}}
