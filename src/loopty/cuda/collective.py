"""A step a group of threads takes together, on tiles, written as one call.

A collective is what a tensor-core instruction is from a kernel's side: a
warpgroup (128 threads) multiplies two tiles in shared memory into an
accumulator spread over its registers, and every thread of the group calls
it, at the same point, with the same tiles. loopy has no word for that; it
has a call instruction whose arguments are sub-arrays (``[k, m]: a[k, m]``),
which it writes as the address of the sub-array's first element. A
:class:`CollectiveCallable` is the loopy callable behind such a call:

* **its contract** is a :class:`Operand` per argument (element type, memory
  space, shape, strides, alignment of the start), checked when loopy types
  the call (:meth:`with_types`), when it describes the arrays passed
  (:meth:`with_descrs`: space, shape, strides) and when it writes the call
  (:meth:`emit_call_insn`: the start's alignment), and refused in words when
  it does not hold; and the architectures its header is written for,
  checked against the kernel's target;
* **its lowering** is one statement per thread,
  ``name_in_target(&acc[0], &sA[0], &sB[0], wg)``, with the outputs written
  in place through their addresses and nothing returned, and the header that
  defines the function included before the kernel.

What the function computes is not loopy's business and not decided here: it
is the meaning of a CuTe primitive, assumed, pinned to a CUTLASS version, and
tested on the device. Who reaches the call (every thread of the group, with
no guard between, the group's index passed as it is) is the schedule's to
decide, and nothing here checks it yet: a call that only some threads of a
group reach compiles, and hangs on the device.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numbers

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

#: The memory spaces an operand may be in, as loopy's address spaces.
SPACES = {
    "registers": AddressSpace.PRIVATE,
    "shared": AddressSpace.LOCAL,
    "global": AddressSpace.GLOBAL,
}


@dataclass(frozen=True)
class Operand:
    """One argument of a collective: its name, element type, space and layout.

    ``space`` is ``"registers"``, ``"shared"``, ``"global"`` or ``"value"``
    (a scalar passed by value); ``shape`` is the sub-array's shape as loopy
    sees it, ``()`` for a value. ``written`` marks an operand the call writes
    in place (an accumulator).

    The function behind a collective receives only the address of the
    sub-array's first element and reads the rest with a layout of its own,
    so the sub-array must be laid out as that layout says:

    * ``strides``: the sub-array's strides, in elements, one per axis of
      ``shape``; row-major (C order) over ``shape`` when not given;
    * ``align``: the byte alignment its first element must have.
    """

    name: str
    dtype: str
    space: str
    shape: tuple[int, ...] = ()
    written: bool = False
    strides: tuple[int, ...] | None = None
    align: int = 1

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


@dataclass(frozen=True, init=False)
class CollectiveCallable(ScalarCallable):
    """The loopy callable of a collective: contract, function and header.

    It derives from loopy's ``ScalarCallable`` although it takes arrays:
    loopy 2025.2's passes (resolving calls, preprocessing, checks,
    linearization) know two kinds of callable, a kernel and a scalar
    function, and refuse any other. Every method a scalar callable has that
    would read its arguments as scalars is overridden here.
    """

    name: str
    name_in_target: str
    header: str
    group: int
    operands: tuple[Operand, ...]
    archs: tuple[str, ...]

    def __init__(
        self,
        name: str,
        name_in_target: str,
        header: str,
        group: int,
        operands: tuple[Operand, ...],
        arg_id_to_dtype: Mapping | None = None,
        arg_id_to_descr: Mapping | None = None,
        archs: tuple[str, ...] = ("sm_90a",),
    ) -> None:
        super().__init__(name, arg_id_to_dtype=arg_id_to_dtype,
                         arg_id_to_descr=arg_id_to_descr,
                         name_in_target=name_in_target)
        object.__setattr__(self, "header", header)
        object.__setattr__(self, "group", group)
        object.__setattr__(self, "operands", tuple(operands))
        object.__setattr__(self, "archs", tuple(archs))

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
            if operand.space == "value":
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
            if strides != want:
                raise LoopyError(
                    f"{self.name} reads {operand.name} from the address of its "
                    f"first element, as a {tuple(operand.shape)} tile with "
                    f"strides {want}; the kernel's sub-array has strides "
                    f"{strides}. Sweep the axes in the array's own order, over "
                    "an array whose last axes have exactly the tile's extents"
                )
        return self.copy(arg_id_to_descr=constantdict(arg_id_to_descr)), clbl_inf_ctx

    # }}}

    # {{{ loopy's interface

    def is_ready_for_codegen(self) -> bool:
        return self.arg_id_to_dtype is not None and self.arg_id_to_descr is not None

    def get_hw_axes_sizes(self, arg_id_to_arg: Any, space: Any, callables_table: Any) -> tuple:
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
                "Build it with loopty.cuda.target.CuteCudaTarget"
                f"({self.archs[0]!r})"
            )
        yield (f"01_loopty_collective_{self.header}", f'#include "{self.header}"')

    def emit_call(self, expression_to_code_mapper: Any, expression: Any, target: Any) -> Any:
        raise LoopyError(
            f"{self.name} is a collective: it is a statement of its own, "
            "[i]: acc[i] = f([i]: acc[i], ...), and not part of an expression"
        )

    def emit_call_insn(self, insn: Any, target: Any, expression_to_code_mapper: Any) -> tuple:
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
        kernel = ecm.kernel
        for operand, parameter in zip(self.operands, parameters, strict=True):
            if operand.space == "value" or operand.align <= 1:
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

    def get_called_callables(self, callables_table: Any, recursive: bool = True) -> frozenset:
        return frozenset()

    def with_name(self, name: Any) -> CollectiveCallable:
        return self.copy(name=name)

    def is_type_specialized(self) -> bool:
        return self.arg_id_to_dtype is not None and -1 in self.arg_id_to_dtype

    # }}}


def mma_bf16_64x128(name: str = "mma_bf16_64x128") -> CollectiveCallable:
    """acc += a b^T on one warpgroup's 64 x 128 tile, BF16 in, FP32 accumulated.

    The operands, as the call passes them:

    * ``acc``: this thread's 64 float32 registers of the warpgroup's 64 x 128
      accumulator, written in place;
    * ``a``: the block's 128 x 64 BF16 tile of A in shared memory, as 8 x 128
      ``uint4`` (eight BF16 each): element (m, k) is lane ``k % 8`` of
      ``a[k // 8, m]`` (CuTe's K-major interleaved layout, no swizzle);
    * ``b``: the 128 x 64 tile of B, laid out as ``a``;
    * both tiles: row-major ``(8, 128)`` sub-arrays (strides ``(128, 1)``),
      starting on a 16-byte boundary (the shared-memory descriptor holds the
      start address in 16-byte units; this layout has no swizzle);
    * ``wg``: the warpgroup (0 or 1), whose rows ``64 wg`` to ``64 wg + 63``
      of ``a`` it multiplies.

    The function is ``loopty::sm90::mma_bf16_64x128`` of
    ``loopty/cuda/sm90.cuh``: CuTe's ``SM90_64x128x16_F32BF16BF16_SS``, four
    k-blocks of 16, completed (``wgmma.wait_group 0``) before it returns.
    """
    return CollectiveCallable(
        name=name,
        name_in_target="loopty::sm90::mma_bf16_64x128",
        header="loopty/cuda/sm90.cuh",
        group=128,
        operands=(
            Operand("acc", "float32", "registers", (64,), written=True),
            Operand("a", "uint4", "shared", (8, 128), align=16),
            Operand("b", "uint4", "shared", (8, 128), align=16),
            Operand("wg", "int32", "value"),
        ),
    )
