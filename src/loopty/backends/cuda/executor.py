"""CUDA kernel executor: build once via :func:`compiled`, launch on device arrays.

Accepts ``__cuda_array_interface__`` or DLPack arrays (CuPy, PyTorch, JAX,
Numba, ``cuda.core``) without copying or converting, validating element types,
shapes, strides, alignment, and writeability before launching via ``cuda.core``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import islpy as isl
import numpy as np

from loopty.backends.cuda.build import Build
from loopty.backends.executor import require_cells

__all__ = ["ArrayView", "CudaKernel", "compiled"]


def _cuda_core() -> Any:
    """``cuda.core``, or the extra to install, in words."""
    try:
        import cuda.core as core
        from cuda.core.utils import StridedMemoryView  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "launching a CUDA kernel needs NVIDIA's cuda.core, the cuda "
            'extra: pip install "loopty[cuda]"'
        ) from error
    return core


@dataclass(frozen=True)
class ArrayView:
    """What a call reads of an array: where it is and how it is laid out.

    ``strides`` are in elements of ``itemsize`` bytes; ``device`` is the
    CUDA device's ordinal, ``None`` for memory no device can read.
    """

    pointer: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    itemsize: int
    kind: str
    readonly: bool
    device: int | None

    def reread(self, itemsize: int) -> ArrayView | None:
        """The same memory read in elements of ``itemsize`` bytes along its last axis.

        ``None`` where the last axis is not contiguous or does not pack whole.
        """
        if not self.shape or self.strides[-1] != 1:
            return None
        if itemsize % self.itemsize:
            return None
        ratio = itemsize // self.itemsize
        if self.shape[-1] % ratio or any(s % ratio for s in self.strides[:-1]):
            return None
        return ArrayView(
            self.pointer, (*self.shape[:-1], self.shape[-1] // ratio),
            (*(s // ratio for s in self.strides[:-1]), 1), itemsize,
            "V", self.readonly, self.device,
        )


def _view(value: Any, stream_handle: int) -> ArrayView:
    """``value``'s memory, through ``cuda.core``'s reader of both protocols."""
    _cuda_core()
    from cuda.core.utils import StridedMemoryView

    # cuda.core 1.3.1 reads either protocol through from_any_interface and
    # deprecates the constructor that did it before.
    read = getattr(StridedMemoryView, "from_any_interface", StridedMemoryView)
    view = read(value, stream_ptr=stream_handle)
    try:
        dtype = np.dtype(view.dtype)
    except Exception as error:  # noqa: BLE001 - an element type numpy cannot name
        raise TypeError(
            f"loopty cannot read the element type of {type(value).__name__}; "
            "pass the array viewed as an integer type of the same width"
        ) from error
    shape = tuple(int(n) for n in view.shape)
    strides = view.strides
    if strides is None:
        strides, step = [], 1
        for extent in reversed(shape):
            strides.append(step)
            step *= extent
        strides = tuple(reversed(strides))
    return ArrayView(
        int(view.ptr), shape, tuple(int(s) for s in strides), dtype.itemsize,
        dtype.kind, bool(view.readonly),
        int(view.device_id) if view.is_device_accessible else None,
    )


@dataclass(frozen=True)
class _Argument:
    """One argument of the kernel, as loopy declares it."""

    name: str
    dtype: np.dtype
    array: bool
    shape: tuple[Any, ...] = ()
    strides: tuple[Any, ...] = ()
    written: bool = False


def _arguments(kernel: Any) -> tuple[_Argument, ...]:
    import loopy as lp

    from loopty.backends.widths import argument_dtype

    out = []
    for arg in kernel.args:
        dtype = np.dtype(arg.dtype.numpy_dtype)
        if isinstance(arg, lp.ValueArg):
            out.append(_Argument(arg.name, argument_dtype(arg, kernel), False))
            continue
        if getattr(arg, "address_space", None) not in (None, lp.AddressSpace.GLOBAL):
            raise ValueError(f"{arg.name} is not in global memory; a call passes it")
        if arg.offset not in (0, None):
            raise ValueError(
                f"{arg.name} is declared with an offset; a CUDA call passes the "
                "start of each array, with none"
            )
        strides = tuple(getattr(tag, "stride", None) for tag in arg.dim_tags)
        if any(stride is None for stride in strides):
            raise ValueError(f"{arg.name}'s layout has an axis with no stride")
        written = arg.name in kernel.get_written_variables()
        out.append(_Argument(arg.name, dtype, True, tuple(arg.shape), strides, written))
    return tuple(out)


def _signature(t_unit: Any, name: str,
               arguments: tuple[_Argument, ...]) -> tuple[str, ...]:
    """The parameters of the device function loopy writes for ``name``, in order.

    Read from the declaration in loopy's generated device program, not from
    the kernel's argument list: loopy leaves out an argument the body does
    not read. A parameter that is not one of ``arguments`` is refused, with
    the generated declaration.
    """
    import loopy as lp
    from cgen import Collection, FunctionBody, FunctionDeclaration

    from loopty.backends.names import safe_arguments

    programs = [p for p in lp.generate_code_v2(t_unit).device_programs
                if p.name == name]
    if len(programs) != 1:
        raise ValueError(
            f"loopy writes {len(programs)} device functions named {name}; a "
            "CUDA call launches one"
        )
    node = programs[0].ast
    if isinstance(node, Collection):
        node = next(part for part in node.contents if isinstance(part, FunctionBody))
    node = node.fdecl
    while not isinstance(node, FunctionDeclaration):
        node = node.subdecl
    named = safe_arguments(t_unit.default_entrypoint, "cuda")
    original = {new: old for old, new in named.items()}
    written = [str(decl.name) for decl in node.arg_decls]
    params = tuple(original.get(param, param) for param in written)
    declared = {a.name for a in arguments}
    extra = [p for p in params if p not in declared]
    if extra:
        line = " ".join(" ".join(node.generate()).split())
        raise ValueError(
            f"the device function loopy writes for {name} takes "
            f"{', '.join(extra)}, which is not an argument of the kernel, so a "
            f"call has nothing to pass there: {line}. A temporary in global "
            "memory is one such parameter; declare it an argument, or keep it "
            "in private or local memory"
        )
    return params


def _evaluate(expr: Any, sizes: Mapping[str, int]) -> int:
    from loopty.ir.expr import eval_expr

    return int(eval_expr(expr, dict(sizes)))


def _solve(expr: Any, extent: int) -> tuple[str, int] | None:
    """The size an extent names, ``n`` or ``c * n``, and its value; else ``None``.

    A size the extent is not a whole multiple of comes back as ``(name, -1)``.
    """
    from loopty.ir.expr import PRODUCT_TYPES, VAR_TYPES

    if isinstance(expr, VAR_TYPES):
        return expr.name, extent
    if isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2:
        factor, variable = expr.children
        if isinstance(variable, numbers.Integral):
            factor, variable = variable, factor
        if isinstance(factor, numbers.Integral) and isinstance(variable, VAR_TYPES):
            factor = int(factor)
            if factor > 0 and extent % factor == 0:
                return variable.name, extent // factor
            return variable.name, -1
    return None


class CudaKernel:
    """A loopy kernel for the CUDA target: built once, loaded once, called by name.

    Made by :func:`compiled`. ``build`` is the
    :class:`~loopty.backends.cuda.build.Build`,
    with the cubin's bytes, ptxas's log and the SASS.
    """

    def __init__(self, t_unit: Any, *, device: int = 0,
                 include_dirs: tuple[Path, ...] = ()) -> None:
        from loopty.backends.cuda.build import build_kernel
        from loopty.verify.isl_reading import declining

        self.t_unit = t_unit
        kernel = t_unit.default_entrypoint
        self.name: str = kernel.name
        self.arguments = _arguments(kernel)
        #: The parameters of the generated device function, in its order:
        #: what a launch passes (loopy leaves out an argument the body does
        #: not read).
        with declining():
            self.signature: tuple[str, ...] = _signature(
                t_unit, self.name, self.arguments
            )
            self.device = device
            gsize, lsize = kernel.get_grid_size_upper_bounds_as_exprs(
                t_unit.callables_table
            )
            self._sizes_exprs = (tuple(gsize), tuple(lsize))
            self.build: Build = build_kernel(t_unit, include_dirs=include_dirs)
        self._loaded: Any = None

    @property
    def cubin_sha256(self) -> str:
        """The SHA-256 of the cubin this kernel launches."""
        return self.build.sha256

    def launch_shape(self, sizes: Mapping[str, int]
                     ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """loopy's grid and block at ``sizes``, each three numbers."""
        def three(exprs: tuple[Any, ...]) -> tuple[int, ...]:
            out = tuple(_evaluate(e, sizes) for e in exprs)
            return out + (1,) * (3 - len(out))

        gsize, lsize = self._sizes_exprs
        return three(gsize), three(lsize)

    def _kernel(self) -> Any:
        if self._loaded is None:
            core = _cuda_core()
            device = core.Device(self.device)
            device.set_current()
            code = core.ObjectCode.from_cubin(self.build.cubin, name=self.name)
            self._loaded = (core, device, code.get_kernel(self.name))
        return self._loaded

    def __call__(self, *, stream: Any = None, **given: Any) -> None:
        unknown = sorted(set(given) - {a.name for a in self.arguments})
        if unknown:
            raise TypeError(
                f"{self.name} takes {', '.join(a.name for a in self.arguments)}; "
                f"it has no argument {', '.join(unknown)}"
            )
        core, device, kernel = self._kernel()
        if stream is None:
            launch_stream = core.LEGACY_DEFAULT_STREAM
        elif isinstance(stream, core.Stream):
            launch_stream = stream
        else:
            launch_stream = device.create_stream(stream)
        # The legacy default stream is 1 to DLPack and CAI, where 0 means none.
        handle = int(launch_stream.handle) or 1
        views = {
            a.name: _view(given[a.name], handle)
            for a in self.arguments if a.array and a.name in given
        }
        packed = self.pack(views, given, device=device.device_id)
        grid, block = self.launch_shape(packed.sizes)
        if 0 in grid or 0 in block:
            return  # no thread has anything to do, and CUDA refuses an empty launch
        core.launch(launch_stream, core.LaunchConfig(grid=grid, block=block),
                    kernel, *packed.values)

    @property
    def _wide(self) -> bool:
        """Whether addresses are worked out in 64 bits.

        They are by loopty's own target, and in a loopy kernel with a wide index type.
        """
        kernel = self.t_unit.default_entrypoint
        return (
            getattr(kernel.target, "wide_sizes", False)
            or kernel.index_dtype.numpy_dtype.itemsize == 8
        )

    def pack(self, views: Mapping[str, ArrayView], given: Mapping[str, Any], *,
             device: int | None) -> _Packed:
        """Check each array against its argument and lay out the launch's values.

        Every refusal names the argument and says what differs. The values are
        those of :attr:`signature`, in its order. Separate from the launch, so
        that the checks are tested without a device.
        """
        missing = [a.name for a in self.arguments if a.array and a.name not in views]
        if missing:
            raise TypeError(f"{self.name} needs the array {', '.join(missing)}")
        read = {}
        for argument in self.arguments:
            if not argument.array:
                continue
            view = views[argument.name]
            if not self._wide:
                require_cells(argument.name, math.prod(view.shape), "this CUDA kernel")
            read[argument.name] = self._as_read(argument, view, device)
        sizes = self._sizes(read, given)
        self._check_assumed(sizes)
        scalars = self._scalars(given)
        value_of: dict[str, Any] = {}
        for argument in self.arguments:
            if argument.array:
                view = read[argument.name]
                self._check_layout(argument, view, sizes)
                value_of[argument.name] = np.uint64(view.pointer)
            elif argument.dtype.kind in ("i", "u", "b"):
                value_of[argument.name] = argument.dtype.type(sizes[argument.name])
            else:
                value_of[argument.name] = scalars[argument.name]
        # Every argument is checked; only the generated function's are passed.
        return _Packed(tuple(value_of[name] for name in self.signature), sizes)

    def _check_assumed(self, sizes: Mapping[str, int]) -> None:
        """Refuse sizes outside what the code was generated for."""
        from loopty.verify.named import as_isl_set

        assumed = as_isl_set(self.t_unit.default_entrypoint.assumptions).params()
        here = assumed
        for name, value in sizes.items():
            at = assumed.find_dim_by_name(isl.dim_type.param, name)
            if at >= 0:
                here = here.fix_val(
                    isl.dim_type.param, at, isl.Val.int_from_si(here.get_ctx(), value)
                )
        if here.is_empty():
            raise ValueError(
                f"{self.name} was generated for sizes in {assumed}, and here "
                f"{_sizes_text(sizes)}. Drop the assumption, or pass sizes it allows"
            )

    def _as_read(self, argument: _Argument, view: ArrayView,
                 device: int | None) -> ArrayView:
        name, want = argument.name, argument.dtype
        if view.device is None or (device is not None and view.device != device):
            where = "the host" if view.device is None else f"device {view.device}"
            raise ValueError(
                f"{self.name} reads {name} on device {device}; the array "
                f"passed is on {where}. Copy it there first"
            )
        if argument.written and view.readonly:
            raise ValueError(
                f"{self.name} writes {name}; the array passed is read-only")
        same_kind = want.kind == "V" or view.kind == want.kind
        if view.itemsize == want.itemsize and same_kind:
            return view
        if want.kind == "V":  # one of loopy's vector types: a reading allowed
            reread = view.reread(want.itemsize)
            if reread is not None:
                return reread
            raise ValueError(
                f"{self.name} reads {name} as {_type_name(want)} ({want.itemsize} "
                f"bytes); the array passed has {view.itemsize}-byte elements whose "
                f"last axis does not pack into it: it must be contiguous with an "
                f"extent that is a multiple of {want.itemsize // max(view.itemsize, 1)}"
            )
        raise ValueError(
            f"{self.name} reads {name} as {_type_name(want)}; the array passed "
            f"has {view.itemsize}-byte elements of kind {view.kind!r}. Pass it "
            "as the type the kernel reads: nothing is converted"
        )

    def _scalars(self, given: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and marshal non-integer (float/complex) scalar ``ValueArg``s."""
        scalars: dict[str, Any] = {}
        for arg in self.arguments:
            if arg.array or arg.dtype.kind in ("i", "u", "b"):
                continue
            if arg.name not in given:
                raise TypeError(
                    f"{self.name} needs the scalar {arg.name}; pass it by name"
                )
            val = given[arg.name]
            if isinstance(val, np.ndarray) and not val.ndim:
                val = val[()]
            kind = arg.dtype.kind
            if kind == "f" and (
                isinstance(val, bool)
                or not isinstance(val, numbers.Real | np.floating | np.integer)
            ):
                raise TypeError(f"{self.name} takes {arg.name} as a real number")
            if kind == "c" and (
                isinstance(val, bool)
                or not isinstance(val, numbers.Complex | np.number)
            ):
                raise TypeError(f"{self.name} takes {arg.name} as a complex number")
            scalars[arg.name] = arg.dtype.type(val)
        return scalars

    def _sizes(self, read: Mapping[str, ArrayView],
               given: Mapping[str, Any]) -> dict[str, int]:
        sizes: dict[str, int] = {}
        for argument in self.arguments:
            if (
                argument.array
                or argument.dtype.kind not in ("i", "u", "b")
                or argument.name not in given
            ):
                continue
            value = given[argument.name]
            if isinstance(value, np.ndarray) and not value.ndim:
                value = value[()]
            if not isinstance(value, numbers.Integral):
                raise TypeError(f"{self.name} takes {argument.name} as an integer")
            info = np.iinfo(argument.dtype)
            if not info.min <= int(value) <= info.max:
                raise ValueError(
                    f"{self.name} takes {argument.name} as {argument.dtype}; "
                    f"{value} does not fit"
                )
            sizes[argument.name] = int(value)
        for argument in self.arguments:
            if not argument.array:
                continue
            view = read[argument.name]
            if len(view.shape) != len(argument.shape):
                raise ValueError(
                    f"{self.name} reads {argument.name} with {len(argument.shape)} "
                    f"axes; the array passed has {len(view.shape)}"
                )
            for axis, (expr, extent) in enumerate(zip(argument.shape, view.shape,
                                                      strict=True)):
                solved = _solve(expr, extent)
                if solved is None:
                    continue
                size, number = solved
                if size in sizes:
                    continue
                if number < 0:
                    raise ValueError(
                        f"{self.name} reads {argument.name} with axis {axis} of "
                        f"extent {expr}; the array passed has {extent}, which is "
                        "not a whole multiple"
                    )
                sizes[size] = number
        missing = [
            a.name
            for a in self.arguments
            if not a.array
            and a.dtype.kind in ("i", "u", "b")
            and a.name not in sizes
        ]
        if missing:
            raise TypeError(
                f"{self.name} needs {', '.join(missing)}, which no array's shape "
                "names; pass it by name"
            )
        return sizes

    def _check_layout(self, argument: _Argument, view: ArrayView,
                      sizes: Mapping[str, int]) -> None:
        name = argument.name
        shape = tuple(_evaluate(e, sizes) for e in argument.shape)
        if view.shape != shape:
            raise ValueError(
                f"{self.name} reads {name} of shape {shape} at "
                f"{_sizes_text(sizes)}; the array passed has shape {view.shape}"
            )
        strides = tuple(_evaluate(e, sizes) for e in argument.strides)
        if any(extent > 1 and a != b for extent, a, b in
               zip(shape, view.strides, strides, strict=True)):
            raise ValueError(
                f"{self.name} reads {name} with strides {strides} (in elements); "
                f"the array passed has strides {view.strides}. Pass a "
                "contiguous array laid out as the kernel reads it"
            )
        align = min(argument.dtype.itemsize, 16) if argument.dtype.kind != "V" \
            else argument.dtype.itemsize
        if view.pointer % align:
            raise ValueError(
                f"{self.name} reads {name} as {_type_name(argument.dtype)}, whose "
                f"start must be on a {align}-byte boundary; the array passed "
                f"starts at an address {view.pointer % align} bytes past one"
            )


@dataclass(frozen=True)
class _Packed:
    """A launch's values, in the generated function's order, and its sizes."""

    values: tuple[Any, ...]
    sizes: dict[str, int]


def _type_name(dtype: np.dtype) -> str:
    if dtype.kind == "V" and dtype.names:
        from loopy.target.cuda import vec

        for name in dir(vec):
            candidate = getattr(vec, name)
            if isinstance(candidate, np.dtype) and candidate == dtype:
                return name
        return f"a {dtype.itemsize}-byte vector"
    return str(dtype)


def _sizes_text(sizes: Mapping[str, int]) -> str:
    return ", ".join(f"{k} = {v}" for k, v in sorted(sizes.items())) or "no sizes"


def compiled(t_unit: Any, *, device: int = 0,
             include_dirs: tuple[Path, ...] = ()) -> CudaKernel:
    """``t_unit`` built for its target's architecture, to be called on device arrays."""
    return CudaKernel(t_unit, device=device, include_dirs=include_dirs)
