"""CUDA kernel executor: build once via :func:`compiled`, launch on device arrays.

Accepts ``__cuda_array_interface__`` or DLPack arrays (CuPy, PyTorch, JAX,
Numba, ``cuda.core``) without copying or converting, validating element types
(including native ``bfloat16``, ``float8_e4m3fn``, and ``float8_e5m2``),
shapes, strides, alignment, and writeability before launching via ``cuda.core``.
"""

from __future__ import annotations

import ast
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import islpy as isl
import numpy as np

from loopty.backends.cuda.build import Build
from loopty.backends.cuda.launcher import (
    _extract_stream_ptr,
    _normalize_dtype_name,
)
from loopty.backends.executor import require_cells

__all__ = ["ArrayView", "CudaKernel", "PreparedLaunch", "compiled"]


#: Narrow floating-point storage formats not natively represented by NumPy.
#: Maps canonical name -> ``(itemsize_bytes, kind)``.
_EXTENDED_FLOAT_DTYPES: dict[str, tuple[int, str]] = {
    "bfloat16": (2, "f"),
    "float8_e4m3fn": (1, "f"),
    "float8_e5m2": (1, "f"),
}

#: Standard DLPack ``(type_code, bits)`` -> ``(itemsize, kind, canonical_name)``
#: for scalar ``lanes == 1`` arrays.
_DLPACK_DTYPES: dict[tuple[int, int], tuple[int, str, str]] = {
    (0, 8): (1, "i", "int8"), (0, 16): (2, "i", "int16"),
    (0, 32): (4, "i", "int32"), (0, 64): (8, "i", "int64"),
    (1, 8): (1, "u", "uint8"), (1, 16): (2, "u", "uint16"),
    (1, 32): (4, "u", "uint32"), (1, 64): (8, "u", "uint64"),
    (2, 16): (2, "f", "float16"), (2, 32): (4, "f", "float32"),
    (2, 64): (8, "f", "float64"), (4, 16): (2, "f", "bfloat16"),
    (5, 64): (8, "c", "complex64"), (5, 128): (16, "c", "complex128"),
    (6, 8): (1, "b", "bool"),
    (10, 8): (1, "f", "float8_e4m3fn"), (12, 8): (1, "f", "float8_e5m2"),
}

_DTYPE_PREFIXES = (
    "torch.", "jax.numpy.", "jnp.", "ml_dtypes.", "numpy.", "np.", "cupy.", "cp.",
)


def _is_vector_dtype(dtype: np.dtype[Any]) -> bool:
    """True for structured CUDA vector dtypes (e.g. ``uint4``, ``float4``)."""
    return dtype.kind == "V" and bool(dtype.names)


def _from_dlpack_dtype(obj: Any) -> tuple[int, str, str] | None:
    """Decode a DLPack ``(code, bits, lanes)`` tuple or struct, if recognized."""
    if isinstance(obj, tuple) and len(obj) == 3:
        code, bits, lanes = obj
    elif hasattr(obj, "bits") and (hasattr(obj, "code") or hasattr(obj, "type_code")):
        code = getattr(obj, "code", getattr(obj, "type_code", None))
        bits = getattr(obj, "bits", None)
        lanes = getattr(obj, "lanes", 1)
    else:
        return None
    if (
        isinstance(code, bool)
        or isinstance(bits, bool)
        or isinstance(lanes, bool)
        or not isinstance(code, numbers.Integral)
        or not isinstance(bits, numbers.Integral)
        or not isinstance(lanes, numbers.Integral)
    ):
        return None
    if int(lanes) != 1:
        return None
    return _DLPACK_DTYPES.get((int(code), int(bits)))


def _resolve_dtype_candidate(candidate: Any) -> tuple[int, str, str] | None:
    """Resolve one dtype representation to ``(itemsize, kind, dtype_name)``.

    Never calls ``np.dtype(None)`` (which NumPy silently turns into ``float64``).
    Recognizes standard NumPy dtypes, ``ml_dtypes`` dtypes, DLPack tuples/structs,
    PyTorch dtype objects (``torch.bfloat16``, ``torch.float8_e4m3fn``,
    ``torch.float8_e5m2``), and canonical string names.
    """
    if candidate is None:
        return None

    dlpack = _from_dlpack_dtype(candidate)
    if dlpack is not None:
        return dlpack

    if isinstance(candidate, np.dtype) or (
        isinstance(candidate, type) and issubclass(candidate, np.generic)
    ):
        dt = np.dtype(candidate)
        norm = _normalize_dtype_name(dt.name)
        if norm in _EXTENDED_FLOAT_DTYPES:
            size, kind = _EXTENDED_FLOAT_DTYPES[norm]
            return size, kind, norm
        return dt.itemsize, dt.kind, norm

    raw_name = (
        candidate
        if isinstance(candidate, str)
        else getattr(candidate, "name", None) or str(candidate)
    )
    if isinstance(raw_name, str):
        norm = _normalize_dtype_name(raw_name)
        if norm in _EXTENDED_FLOAT_DTYPES:
            size, kind = _EXTENDED_FLOAT_DTYPES[norm]
            return size, kind, norm
        # Handle torch / framework scalar names like "torch.float16", "torch.uint8"
        if isinstance(candidate, str) or any(
            raw_name.strip().lower().startswith(p) for p in _DTYPE_PREFIXES
        ):
            parsed_dt: np.dtype[Any] | None
            try:
                parsed_dt = np.dtype(norm)
            except Exception:  # noqa: BLE001
                parsed_dt = None
            if parsed_dt is not None:
                return (
                    parsed_dt.itemsize,
                    parsed_dt.kind,
                    _normalize_dtype_name(parsed_dt.name),
                )

    try:
        dt = np.dtype(candidate)
    except Exception:  # noqa: BLE001
        return None
    norm = _normalize_dtype_name(dt.name)
    if norm in _EXTENDED_FLOAT_DTYPES:
        size, kind = _EXTENDED_FLOAT_DTYPES[norm]
        return size, kind, norm
    return dt.itemsize, dt.kind, norm


def _resolve_view_dtype(view_dtype: Any, value: Any) -> tuple[int, str, str]:
    """Resolve ``(itemsize, kind, dtype_name)`` from a ``StridedMemoryView`` + value."""
    resolved = _resolve_dtype_candidate(view_dtype)
    # Some cuda.core versions surface unsupported DLPack dtypes (e.g. kDLBfloat
    # or kDLFloat8_*) as None or an opaque void (V1/V2) dtype when ml_dtypes is
    # absent. Upgrade from value.dtype whenever it names an exact extended float.
    value_dtype = getattr(value, "dtype", None)
    if resolved is None:
        resolved = _resolve_dtype_candidate(value_dtype)
    elif resolved[1] == "V" and resolved[2].startswith("void"):
        alt = _resolve_dtype_candidate(value_dtype)
        if (
            alt is not None
            and alt[2] in _EXTENDED_FLOAT_DTYPES
            and alt[0] == resolved[0]
        ):
            resolved = alt

    if resolved is None:
        iface = getattr(value, "__cuda_array_interface__", None)
        if isinstance(iface, dict) and "typestr" in iface:
            resolved = _resolve_dtype_candidate(iface["typestr"])

    if resolved is None:
        raise TypeError(
            f"loopty cannot read the element type of {type(value).__name__}; "
            "pass the array viewed as an integer type of the same width"
        )
    return resolved


def _torch_extended_float_view(value: Any) -> ArrayView | None:
    """Zero-copy view extraction for PyTorch ``bfloat16``/``float8`` tensors.

    Used only if ``cuda.core.utils.StridedMemoryView`` refuses a narrow float
    DLPack dtype on an older ``cuda.core`` release.
    """
    resolved = _resolve_dtype_candidate(getattr(value, "dtype", None))
    if resolved is None or resolved[2] not in _EXTENDED_FLOAT_DTYPES:
        return None
    data_ptr: Any = getattr(value, "data_ptr", None)
    stride_fn: Any = getattr(value, "stride", None)
    if not (
        callable(data_ptr)
        and callable(stride_fn)
        and hasattr(value, "shape")
        and hasattr(value, "device")
    ):
        return None

    itemsize, kind, dtype_name = resolved
    shape = tuple(int(n) for n in value.shape)
    raw_strides: Any = value.stride()
    strides = tuple(int(s) for s in raw_strides)
    dev = value.device
    dev_type = getattr(dev, "type", None)
    is_cuda = bool(getattr(value, "is_cuda", dev_type == "cuda"))
    if is_cuda:
        dev_index = getattr(dev, "index", None)
        device_id: int | None = 0 if dev_index is None else int(dev_index)
    else:
        device_id = None
    readonly = bool(getattr(value, "_readonly", False))
    raw_ptr: Any = value.data_ptr()
    return ArrayView(
        int(raw_ptr),
        shape,
        strides,
        itemsize,
        kind,
        readonly,
        device_id,
        dtype_name=dtype_name,
    )


def _cuda_core() -> Any:
    """``cuda.core``, or the extra to install, in words."""
    try:
        import cuda.core as core  # pyright: ignore[reportMissingImports]
        from cuda.core.utils import (  # noqa: F401  # pyright: ignore[reportMissingImports]
            StridedMemoryView,
        )
    except ImportError as error:
        raise ImportError(
            "launching a CUDA kernel needs NVIDIA's cuda.core, the cuda "
            'extra: pip install "loopty[cuda]"'
        ) from error
    return core


class _ForeignStream:
    """Minimal ``__cuda_stream__`` protocol wrapper around a raw CUstream handle."""

    __slots__ = ("_ptr",)

    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def __cuda_stream__(self) -> tuple[int, int]:
        return (0, self._ptr)


def _resolve_stream(core: Any, device: Any, stream: Any) -> tuple[Any, int]:
    """Return ``(cuda_core_stream, dlpack_stream_handle)`` for any supported stream."""
    if stream is None:
        launch_stream = core.LEGACY_DEFAULT_STREAM
        # The legacy default stream is 1 to DLPack and CAI, where 0 means none.
        return launch_stream, int(launch_stream.handle) or 1
    if isinstance(stream, core.Stream):
        return stream, int(stream.handle) or 1

    ptr = _extract_stream_ptr(stream)
    if ptr == 0:
        launch_stream = core.LEGACY_DEFAULT_STREAM
        return launch_stream, int(launch_stream.handle) or 1

    from_handle = getattr(core.Stream, "from_handle", None)
    if callable(from_handle):
        launch_stream = from_handle(ptr)
    elif callable(getattr(stream, "__cuda_stream__", None)):
        launch_stream = device.create_stream(stream)
    else:
        launch_stream = device.create_stream(_ForeignStream(ptr))
    handle = int(getattr(launch_stream, "handle", ptr)) or ptr or 1
    return launch_stream, handle


@dataclass(frozen=True)
class ArrayView:
    """What a call reads of an array: where it is and how it is laid out.

    ``strides`` are in elements of ``itemsize`` bytes; ``device`` is the
    CUDA device's ordinal, ``None`` for memory no device can read.
    ``dtype_name`` holds the canonical element type name (e.g. ``"float16"``,
    ``"bfloat16"``, ``"float8_e4m3fn"``, ``"float8_e5m2"``, ``"float32"``) when
    known, distinguishing formats that share ``(itemsize, kind)``.
    """

    pointer: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    itemsize: int
    kind: str
    readonly: bool
    device: int | None
    dtype_name: str = ""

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
            self.pointer,
            (*self.shape[:-1], self.shape[-1] // ratio),
            (*(s // ratio for s in self.strides[:-1]), 1),
            itemsize,
            "V",
            self.readonly,
            self.device,
        )


def _view(value: Any, stream_handle: int) -> ArrayView:
    """``value``'s memory, through ``cuda.core``'s reader of both protocols."""
    if isinstance(value, ArrayView):
        return value
    _cuda_core()
    from cuda.core.utils import (  # pyright: ignore[reportMissingImports]
        StridedMemoryView,
    )

    # cuda.core 1.3.1 reads either protocol through from_any_interface and
    # deprecates the constructor that did it before.
    read = getattr(StridedMemoryView, "from_any_interface", StridedMemoryView)
    try:
        view = read(value, stream_ptr=stream_handle)
    except (TypeError, ValueError, BufferError, NotImplementedError, RuntimeError):
        fallback = _torch_extended_float_view(value)
        if fallback is not None:
            return fallback
        raise

    itemsize, kind, dtype_name = _resolve_view_dtype(view.dtype, value)
    shape = tuple(int(n) for n in view.shape)
    strides = view.strides
    if strides is None:
        computed, step = [], 1
        for extent in reversed(shape):
            computed.append(step)
            step *= extent
        strides = tuple(reversed(computed))
    return ArrayView(
        int(view.ptr),
        shape,
        tuple(int(s) for s in strides),
        itemsize,
        kind,
        bool(view.readonly),
        int(view.device_id) if view.is_device_accessible else None,
        dtype_name=dtype_name,
    )


@dataclass(frozen=True)
class PreparedLaunch:
    """Validated launch payload for zero-overhead repeated or CUDA-Graph launches.

    Produced by :meth:`CudaKernel.prepare_launch`. Holds the pre-packed device
    arguments in :attr:`CudaKernel.signature` order, the resolved ``(grid, block)``
    launch dimensions, and the validated dimension sizes.
    """

    kernel_name: str
    signature: tuple[str, ...]
    values: tuple[Any, ...]
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    sizes: dict[str, int]
    empty: bool = False


@dataclass(frozen=True)
class _Argument:
    """One argument of the kernel, as loopy declares it."""

    name: str
    dtype: np.dtype[Any]
    array: bool
    shape: tuple[Any, ...] = ()
    strides: tuple[Any, ...] = ()
    written: bool = False
    dtype_name: str = ""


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
        dtype_name = (
            "" if _is_vector_dtype(dtype) else _normalize_dtype_name(dtype.name)
        )
        out.append(
            _Argument(
                arg.name, dtype, True, tuple(arg.shape), strides, written, dtype_name
            )
        )
    return tuple(out)


def _signature(
    t_unit: Any, name: str, arguments: tuple[_Argument, ...]
) -> tuple[str, ...]:
    """The parameters of the device function loopy writes for ``name``, in order.

    Read from the declaration in loopy's generated device program, not from
    the kernel's argument list: loopy leaves out an argument the body does
    not read. A parameter that is not one of ``arguments`` is refused, with
    the generated declaration.
    """
    import loopy as lp
    from cgen import Collection, FunctionBody, FunctionDeclaration

    from loopty.backends.names import safe_arguments

    programs = [
        p for p in lp.generate_code_v2(t_unit).device_programs if p.name == name
    ]
    if len(programs) != 1:
        raise ValueError(
            f"loopy writes {len(programs)} device functions named {name}; a "
            "CUDA call launches one"
        )
    node = programs[0].ast
    if isinstance(node, Collection):
        node = next(part for part in node.contents if isinstance(part, FunctionBody))
    decl_node: Any = node.fdecl
    while not isinstance(decl_node, FunctionDeclaration):
        decl_node = decl_node.subdecl
    named = safe_arguments(t_unit.default_entrypoint, "cuda")
    original = {new: old for old, new in named.items()}
    written = [str(getattr(decl, "name", "")) for decl in decl_node.arg_decls]
    params = tuple(original.get(param, param) for param in written)
    declared = {a.name for a in arguments}
    extra = [p for p in params if p not in declared]
    if extra:
        line = " ".join(" ".join(decl_node.generate()).split())
        raise ValueError(
            f"the device function loopy writes for {name} takes "
            f"{', '.join(extra)}, which is not an argument of the kernel, so a "
            f"call has nothing to pass there: {line}. A temporary in global "
            "memory is one such parameter; declare it an argument, or keep it "
            "in private or local memory"
        )
    return params


# {{{ Compile-time ISL & expression bytecode codegen (zero runtime ISL overhead)


class _UnsupportedAstExpr(Exception):
    """Raised when an ISL or symbolic expression node requires interpreter fallback."""


_COMPILED_BUILTINS: dict[str, Any] = {
    "bool": bool,
    "int": int,
    "min": min,
    "max": max,
    "abs": abs,
}


def _size_lookup_ast(name: str) -> ast.Subscript:
    return ast.Subscript(
        value=ast.Name(id="_sizes", ctx=ast.Load()),
        slice=ast.Constant(value=name),
        ctx=ast.Load(),
    )


def _call_builtin_ast(name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(
        func=ast.Name(id=name, ctx=ast.Load()),
        args=args,
        keywords=[],
    )


def _compile_py_expr_fn(
    body: ast.expr, *, fn_name: str, filename: str
) -> Callable[[Mapping[str, int]], Any]:
    """Compile a single-expression ``def <fn_name>(_sizes): return <body>`` callable."""
    fn_def = ast.FunctionDef(
        name=fn_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="_sizes")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=body)],
        decorator_list=[],
    )
    mod = ast.Module(body=[fn_def], type_ignores=[])
    ast.fix_missing_locations(mod)
    code = compile(mod, filename, "exec")
    ns: dict[str, Any] = {"__builtins__": _COMPILED_BUILTINS}
    exec(code, ns)  # noqa: S102 - AST built exclusively from ISL/pymbolic IR
    return ns[fn_name]


def _isl_ast_expr_to_py_ast(expr: Any) -> ast.expr:
    """Lower an ``isl.AstExpr`` tree into an exact Python ``ast.expr``.

    Matches ISL's exact integer arithmetic and Euclidean/floor division
    semantics (``fdiv_q``, ``pdiv_q``, ``pdiv_r``, ``zdiv_r``, ``div``).
    """
    etype = expr.get_type()
    if etype == isl.ast_expr_type.int:
        return ast.Constant(value=int(expr.get_val().to_python()))
    if etype == isl.ast_expr_type.id:
        return _size_lookup_ast(str(expr.get_id().get_name()))
    if etype != isl.ast_expr_type.op:
        raise _UnsupportedAstExpr(f"unsupported isl ast_expr_type: {etype}")

    op = expr.get_op_type()
    n_args = expr.get_op_n_arg()
    args = [_isl_ast_expr_to_py_ast(expr.get_op_arg(i)) for i in range(n_args)]
    op_t: Any = isl.ast_expr_op_type

    if op in (op_t.and_, op_t.and_then):
        return _call_builtin_ast("bool", [ast.BoolOp(op=ast.And(), values=args)])
    if op in (op_t.or_, op_t.or_else):
        return _call_builtin_ast("bool", [ast.BoolOp(op=ast.Or(), values=args)])
    if op == op_t.minus and n_args == 1:
        return ast.UnaryOp(op=ast.USub(), operand=args[0])
    if op in (op_t.select, op_t.cond) and n_args == 3:
        return ast.IfExp(test=args[0], body=args[1], orelse=args[2])
    if op == op_t.min and n_args >= 1:
        return args[0] if n_args == 1 else _call_builtin_ast("min", args)
    if op == op_t.max and n_args >= 1:
        return args[0] if n_args == 1 else _call_builtin_ast("max", args)

    if n_args == 2:
        lhs, rhs = args[0], args[1]
        cmp_ops: dict[Any, ast.cmpop] = {
            op_t.eq: ast.Eq(),
            op_t.le: ast.LtE(),
            op_t.lt: ast.Lt(),
            op_t.ge: ast.GtE(),
            op_t.gt: ast.Gt(),
        }
        if op in cmp_ops:
            return ast.Compare(left=lhs, ops=[cmp_ops[op]], comparators=[rhs])
        bin_ops: dict[Any, ast.operator] = {
            op_t.add: ast.Add(),
            op_t.sub: ast.Sub(),
            op_t.mul: ast.Mult(),
            op_t.pdiv_q: ast.FloorDiv(),
            op_t.fdiv_q: ast.FloorDiv(),
            op_t.div: ast.FloorDiv(),
            op_t.pdiv_r: ast.Mod(),
            op_t.zdiv_r: ast.Mod(),
        }
        if op in bin_ops:
            return ast.BinOp(left=lhs, op=bin_ops[op], right=rhs)

    raise _UnsupportedAstExpr(f"unsupported isl ast_expr_op_type: {op} (n={n_args})")


def _compile_assumed_check(
    t_unit: Any,
) -> tuple[Callable[[Mapping[str, int]], bool] | None, frozenset[str], str]:
    """Compile ``kernel.assumptions`` ONCE into a zero-ISL Python predicate.

    Returns ``(predicate_or_none, required_param_names, assumed_text)``.
    ``predicate_or_none`` is ``None`` only when an exotic ISL AST operator is
    encountered and runtime ISL fallback is needed.
    """
    from loopty.verify.named import as_isl_set

    assumed_raw = as_isl_set(t_unit.default_entrypoint.assumptions).params()
    assumed_text = str(assumed_raw)
    assumed = assumed_raw.coalesce()
    param_names = tuple(
        str(assumed.get_dim_name(isl.dim_type.param, axis))
        for axis in range(assumed.dim(isl.dim_type.param))
    )
    required = frozenset(param_names)

    universe = isl.Set.universe(assumed.get_space())
    if universe.is_subset(assumed):
        return (lambda _sizes: True), required, assumed_text
    if assumed.is_empty():
        return (lambda _sizes: False), required, assumed_text

    extents = universe
    for axis in range(len(param_names)):
        extents = extents.lower_bound_val(
            isl.dim_type.param, axis, isl.Val.zero(assumed.get_ctx())
        )
    nonneg_ok = bool(extents.is_subset(assumed))
    nonneg_node: ast.expr | None = None
    if nonneg_ok and param_names:
        checks: list[ast.expr] = [
            ast.Compare(
                left=_size_lookup_ast(name),
                ops=[ast.GtE()],
                comparators=[ast.Constant(value=0)],
            )
            for name in param_names
        ]
        nonneg_node = (
            checks[0]
            if len(checks) == 1
            else ast.BoolOp(op=ast.And(), values=checks)
        )
        if bool(extents.is_equal(assumed)):
            pred = _compile_py_expr_fn(
                _call_builtin_ast("bool", [nonneg_node]),
                fn_name="_check_assumed_compiled",
                filename="<loopty:assumed>",
            )
            return pred, required, assumed_text

    build = isl.AstBuild.from_context(isl.Set.universe(assumed.get_space()))
    ast_expr = build.expr_from_set(assumed)
    try:
        body = _isl_ast_expr_to_py_ast(ast_expr)
    except _UnsupportedAstExpr:
        return None, required, assumed_text

    if nonneg_node is not None:
        body = ast.BoolOp(op=ast.Or(), values=[nonneg_node, body])
    pred = _compile_py_expr_fn(
        _call_builtin_ast("bool", [body]),
        fn_name="_check_assumed_compiled",
        filename="<loopty:assumed>",
    )
    return pred, required, assumed_text


def _node_children(node: Any) -> tuple[Any, ...]:
    raw: Any = node.children
    seq: Any = raw() if callable(raw) else raw
    return tuple(seq)


def _fold_binop(nodes: list[ast.expr], op: ast.operator) -> ast.expr:
    acc = nodes[0]
    for nxt in nodes[1:]:
        acc = ast.BinOp(left=acc, op=op, right=nxt)
    return acc


def _expr_to_py_ast(expr: Any) -> ast.expr:
    """Lower a pymbolic or lanky integer expression into a Python ``ast.expr``."""
    from lanky.ir import Abs, Extremum

    from loopty.ir import expr as ex

    abs_cls: Any = Abs
    extremum_cls: Any = Extremum
    node: Any = expr

    if isinstance(node, bool):
        return ast.Constant(value=node)
    if isinstance(node, numbers.Integral):
        return ast.Constant(value=int(node))
    if isinstance(node, numbers.Real):
        return ast.Constant(value=float(node))
    if isinstance(node, ex.VAR_TYPES):
        return _size_lookup_ast(str(node.name))
    nary_specs: tuple[tuple[Any, type[ast.operator], int | None], ...] = (
        (ex.ADD_TYPES, ast.Add, 0),
        (ex.PRODUCT_TYPES, ast.Mult, 1),
        (ex.BITWISE_AND_TYPES, ast.BitAnd, None),
        (ex.BITWISE_OR_TYPES, ast.BitOr, None),
        (ex.BITWISE_XOR_TYPES, ast.BitXor, None),
    )
    for nary_types, nary_op, identity in nary_specs:
        if isinstance(node, nary_types):
            children = [_expr_to_py_ast(c) for c in _node_children(node)]
            if not children:
                if identity is None:
                    raise _UnsupportedAstExpr(f"empty {type(node).__name__}")
                return ast.Constant(value=identity)
            return _fold_binop(children, nary_op())
    div_specs: tuple[tuple[Any, type[ast.operator]], ...] = (
        (ex.FLOORDIV_TYPES, ast.FloorDiv),
        (ex.REMAINDER_TYPES, ast.Mod),
        (ex.QUOTIENT_TYPES, ast.Div),
    )
    for div_types, div_op in div_specs:
        if isinstance(node, div_types):
            return ast.BinOp(
                _expr_to_py_ast(node.numerator),
                div_op(),
                _expr_to_py_ast(node.denominator),
            )
    if isinstance(node, ex.POWER_TYPES):
        return ast.BinOp(
            _expr_to_py_ast(node.base), ast.Pow(), _expr_to_py_ast(node.exponent)
        )
    if isinstance(node, extremum_cls):
        fn = str(node.function)
        if fn not in ("min", "max") or not node.arguments:
            raise _UnsupportedAstExpr(f"unsupported Extremum: {fn}")
        args = [_expr_to_py_ast(c) for c in node.arguments]
        return args[0] if len(args) == 1 else _call_builtin_ast(fn, args)
    ext_specs: tuple[tuple[Any, str], ...] = (
        (ex.MIN_TYPES, "min"),
        (ex.MAX_TYPES, "max"),
    )
    for ext_types, fn_name in ext_specs:
        if isinstance(node, ext_types):
            args = [_expr_to_py_ast(c) for c in _node_children(node)]
            if not args:
                raise _UnsupportedAstExpr(f"empty {fn_name}")
            return args[0] if len(args) == 1 else _call_builtin_ast(fn_name, args)
    if isinstance(node, ex.IF_TYPES):
        return ast.IfExp(
            _expr_to_py_ast(node.condition),
            _expr_to_py_ast(node.then),
            _expr_to_py_ast(node.else_),
        )
    if isinstance(node, ex.COMPARISON_TYPES):
        cmp_op = {
            "==": ast.Eq, "!=": ast.NotEq, "<": ast.Lt,
            "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE,
        }.get(str(node.operator))
        if cmp_op is None:
            raise _UnsupportedAstExpr(f"unsupported comparison: {node.operator}")
        return ast.Compare(
            _expr_to_py_ast(node.left), [cmp_op()], [_expr_to_py_ast(node.right)]
        )
    if isinstance(node, ex.LOGICAL_AND_TYPES):
        return ast.BoolOp(ast.And(), [_expr_to_py_ast(c) for c in _node_children(node)])
    if isinstance(node, ex.LOGICAL_OR_TYPES):
        return ast.BoolOp(ast.Or(), [_expr_to_py_ast(c) for c in _node_children(node)])
    if isinstance(node, ex.LOGICAL_NOT_TYPES):
        return ast.UnaryOp(ast.Not(), _expr_to_py_ast(node.child))
    if isinstance(node, ex.LEFT_SHIFT_TYPES):
        return ast.BinOp(
            _expr_to_py_ast(node.shiftee), ast.LShift(), _expr_to_py_ast(node.shift)
        )
    if isinstance(node, ex.RIGHT_SHIFT_TYPES):
        return ast.BinOp(
            _expr_to_py_ast(node.shiftee), ast.RShift(), _expr_to_py_ast(node.shift)
        )
    if isinstance(node, ex.BITWISE_NOT_TYPES):
        return ast.UnaryOp(ast.Invert(), _expr_to_py_ast(node.child))
    if isinstance(node, abs_cls):
        return _call_builtin_ast("abs", [_expr_to_py_ast(node.operand)])
    raise _UnsupportedAstExpr(f"unsupported expression node: {type(node).__name__}")


def _compile_int_tuple(
    exprs: tuple[Any, ...], *, fn_name: str
) -> Callable[[Mapping[str, int]], tuple[int, ...]]:
    """Compile a tuple of symbolic integer expressions into a fast Python callable."""
    try:
        elts: list[ast.expr] = [
            _call_builtin_ast("int", [_expr_to_py_ast(e)]) for e in exprs
        ]
        body = ast.Tuple(elts=elts, ctx=ast.Load())
        return _compile_py_expr_fn(
            body, fn_name=fn_name, filename=f"<loopty:{fn_name}>"
        )
    except _UnsupportedAstExpr:
        return lambda sizes: tuple(_evaluate(e, sizes) for e in exprs)


def _compile_launch_shape(
    gsize: tuple[Any, ...], lsize: tuple[Any, ...]
) -> Callable[[Mapping[str, int]], tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Compile ``(grid, block)`` symbolic expressions ONCE into a Python callable."""
    g_padded = gsize + (1,) * max(0, 3 - len(gsize))
    l_padded = lsize + (1,) * max(0, 3 - len(lsize))
    try:
        g_tuple = ast.Tuple(
            elts=[_call_builtin_ast("int", [_expr_to_py_ast(e)]) for e in g_padded[:3]],
            ctx=ast.Load(),
        )
        l_tuple = ast.Tuple(
            elts=[_call_builtin_ast("int", [_expr_to_py_ast(e)]) for e in l_padded[:3]],
            ctx=ast.Load(),
        )
        body = ast.Tuple(elts=[g_tuple, l_tuple], ctx=ast.Load())
        return _compile_py_expr_fn(
            body, fn_name="_launch_shape_compiled", filename="<loopty:launch_shape>"
        )
    except _UnsupportedAstExpr:

        def _fallback(
            sizes: Mapping[str, int],
        ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
            g = tuple(_evaluate(e, sizes) for e in gsize)
            g = g + (1,) * (3 - len(g))
            bl = tuple(_evaluate(e, sizes) for e in lsize)
            bl = bl + (1,) * (3 - len(bl))
            return (g[0], g[1], g[2]), (bl[0], bl[1], bl[2])

        return _fallback


# }}}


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

    def __init__(
        self,
        t_unit: Any,
        *,
        device: int = 0,
        include_dirs: tuple[Path, ...] = (),
    ) -> None:
        from loopty.backends.cuda.build import build_kernel
        from loopty.verify.isl_reading import declining

        self.t_unit = t_unit
        kernel = t_unit.default_entrypoint
        self.name: str = kernel.name
        self.arguments = _arguments(kernel)
        self._arg_names: frozenset[str] = frozenset(a.name for a in self.arguments)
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
            self._assumed_pred, self._assumed_params, self._assumed_text = (
                _compile_assumed_check(t_unit)
            )
            self._launch_shape_fn = _compile_launch_shape(
                self._sizes_exprs[0], self._sizes_exprs[1]
            )
            self._layout_fns: dict[
                str,
                tuple[
                    Callable[[Mapping[str, int]], tuple[int, ...]],
                    Callable[[Mapping[str, int]], tuple[int, ...]],
                ],
            ] = {
                arg.name: (
                    _compile_int_tuple(arg.shape, fn_name=f"_shape_{arg.name}"),
                    _compile_int_tuple(arg.strides, fn_name=f"_strides_{arg.name}"),
                )
                for arg in self.arguments
                if arg.array
            }
            self.build: Build = build_kernel(t_unit, include_dirs=include_dirs)
        self._loaded: Any = None
        self._object_code: Any = None

    @property
    def cubin_sha256(self) -> str:
        """The SHA-256 of the cubin this kernel launches."""
        return self.build.sha256

    def launch_shape(
        self, sizes: Mapping[str, int]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """loopy's grid and block at ``sizes``, each three numbers."""
        fn = getattr(self, "_launch_shape_fn", None)
        if fn is not None:
            return fn(sizes)
        gsize, lsize = self._sizes_exprs
        g = tuple(_evaluate(e, sizes) for e in gsize)
        bl = tuple(_evaluate(e, sizes) for e in lsize)
        return g + (1,) * (3 - len(g)), bl + (1,) * (3 - len(bl))

    def _kernel(self) -> Any:
        """Load the cubin once on ``self.device``; skip context switch once loaded."""
        loaded = getattr(self, "_loaded", None)
        if loaded is None:
            core = _cuda_core()
            device = core.Device(self.device)
            device.set_current()
            code = core.ObjectCode.from_cubin(self.build.cubin, name=self.name)
            self._object_code = code
            loaded = (core, device, code.get_kernel(self.name))
            self._loaded = loaded
        return loaded

    def _reject_unknown(self, given: Mapping[str, Any]) -> None:
        arg_names = getattr(self, "_arg_names", None)
        if arg_names is None:
            arg_names = frozenset(a.name for a in self.arguments)
        unknown = sorted(set(given) - arg_names)
        if unknown:
            raise TypeError(
                f"{self.name} takes {', '.join(a.name for a in self.arguments)}; "
                f"it has no argument {', '.join(unknown)}"
            )

    def prepare_launch(
        self,
        views_or_arrays: Mapping[str, Any] | None = None,
        *,
        stream: Any = None,
        device: int | None = None,
        load: bool = True,
        **given: Any,
    ) -> PreparedLaunch:
        """Validate arrays/views once and return a reusable :class:`PreparedLaunch`.

        Accepts live device arrays (PyTorch/CuPy/JAX/DLPack/CAI) or pre-built
        :class:`ArrayView` objects via ``views_or_arrays`` and/or keyword
        arguments. When ``load=True`` (the default), ensures the cubin is loaded
        up front so subsequent :meth:`launch_raw` calls inside CUDA Graph
        capture trigger zero context switches or module loads.
        """
        if views_or_arrays is not None:
            overlap = sorted(set(views_or_arrays) & set(given))
            if overlap:
                raise TypeError(
                    f"{self.name} got duplicate arguments: {', '.join(overlap)}"
                )
            merged: dict[str, Any] = {**views_or_arrays, **given}
        else:
            merged = dict(given)
        self._reject_unknown(merged)

        has_raw_arrays = any(
            a.array and a.name in merged and not isinstance(merged[a.name], ArrayView)
            for a in self.arguments
        )
        if load or has_raw_arrays:
            core, dev, _ = self._kernel()
            eff_device: int | None = dev.device_id if device is None else device
            handle = _resolve_stream(core, dev, stream)[1] if has_raw_arrays else 1
        else:
            eff_device = self.device if device is None else device
            handle = 1

        views = {
            a.name: (
                merged[a.name]
                if isinstance(merged[a.name], ArrayView)
                else _view(merged[a.name], handle)
            )
            for a in self.arguments
            if a.array and a.name in merged
        }
        packed = self.pack(views, merged, device=eff_device)
        grid, block = self.launch_shape(packed.sizes)
        g3 = (grid[0], grid[1], grid[2])
        b3 = (block[0], block[1], block[2])
        return PreparedLaunch(
            kernel_name=self.name,
            signature=self.signature,
            values=packed.values,
            grid=g3,
            block=b3,
            sizes=dict(packed.sizes),
            empty=(0 in g3 or 0 in b3),
        )

    def launch_raw(
        self,
        prepared_or_values: PreparedLaunch | Sequence[Any],
        *,
        grid: tuple[int, int, int] | None = None,
        block: tuple[int, int, int] | None = None,
        stream: Any = None,
    ) -> None:
        """Launch with pre-packed args and zero ISL / layout overhead.

        Accepts either a :class:`PreparedLaunch` from :meth:`prepare_launch` or
        an explicit sequence of launch values in :attr:`signature` order with
        ``grid`` and ``block``. Safe inside CUDA Graph capture once loaded.
        """
        if isinstance(prepared_or_values, PreparedLaunch):
            if prepared_or_values.kernel_name != self.name:
                raise ValueError(
                    f"PreparedLaunch is for kernel {prepared_or_values.kernel_name!r}, "
                    f"not {self.name!r}"
                )
            if prepared_or_values.empty:
                return
            values = prepared_or_values.values
            eff_grid = prepared_or_values.grid if grid is None else grid
            eff_block = prepared_or_values.block if block is None else block
        else:
            if grid is None or block is None:
                raise TypeError(
                    "launch_raw requires grid and block when not given a PreparedLaunch"
                )
            values = tuple(prepared_or_values)
            if len(values) != len(self.signature):
                raise ValueError(
                    f"{self.name} expects {len(self.signature)} launch values "
                    f"({', '.join(self.signature)}), got {len(values)}"
                )
            eff_grid = grid
            eff_block = block

        if 0 in eff_grid or 0 in eff_block:
            return
        core, device, kernel = self._kernel()
        launch_stream, _ = _resolve_stream(core, device, stream)
        core.launch(
            launch_stream,
            core.LaunchConfig(grid=eff_grid, block=eff_block),
            kernel,
            *values,
        )

    def __call__(self, *, stream: Any = None, **given: Any) -> None:
        self._reject_unknown(given)
        core, device, kernel = self._kernel()
        launch_stream, handle = _resolve_stream(core, device, stream)
        views = {
            a.name: (
                given[a.name]
                if isinstance(given[a.name], ArrayView)
                else _view(given[a.name], handle)
            )
            for a in self.arguments
            if a.array and a.name in given
        }
        packed = self.pack(views, given, device=device.device_id)
        grid, block = self.launch_shape(packed.sizes)
        if 0 in grid or 0 in block:
            return  # no thread has anything to do, and CUDA refuses an empty launch
        core.launch(
            launch_stream,
            core.LaunchConfig(grid=grid, block=block),
            kernel,
            *packed.values,
        )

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

    def pack(
        self,
        views: Mapping[str, ArrayView],
        given: Mapping[str, Any],
        *,
        device: int | None,
    ) -> _Packed:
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
        pred = getattr(self, "_assumed_pred", None)
        if pred is not None and self._assumed_params.issubset(sizes):
            if not pred(sizes):
                raise ValueError(
                    f"{self.name} was generated for sizes in {self._assumed_text}, "
                    f"and here {_sizes_text(sizes)}. Drop the assumption, or pass "
                    "sizes it allows"
                )
            return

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

    def _as_read(
        self, argument: _Argument, view: ArrayView, device: int | None
    ) -> ArrayView:
        name, want = argument.name, argument.dtype
        if view.device is None or (device is not None and view.device != device):
            where = "the host" if view.device is None else f"device {view.device}"
            raise ValueError(
                f"{self.name} reads {name} on device {device}; the array "
                f"passed is on {where}. Copy it there first"
            )
        if argument.written and view.readonly:
            raise ValueError(
                f"{self.name} writes {name}; the array passed is read-only"
            )

        is_vec = _is_vector_dtype(want) and not argument.dtype_name
        want_name = (
            _normalize_dtype_name(argument.dtype_name)
            if argument.dtype_name
            else _normalize_dtype_name(want.name)
        )
        view_name = _normalize_dtype_name(view.dtype_name) if view.dtype_name else ""

        if is_vec:
            if view.itemsize == want.itemsize and view.kind == "V":
                return view
            reread = view.reread(want.itemsize)
            if reread is not None:
                return reread
            raise ValueError(
                f"{self.name} reads {name} as {_type_name(want)} ({want.itemsize} "
                f"bytes); the array passed has {view.itemsize}-byte elements whose "
                "last axis does not pack into it: it must be contiguous with an "
                f"extent that is a multiple of {want.itemsize // max(view.itemsize, 1)}"
            )

        if want_name in _EXTENDED_FLOAT_DTYPES:
            want_itemsize = _EXTENDED_FLOAT_DTYPES[want_name][0]
            if (
                view.itemsize == want_itemsize
                and view_name == want_name
                and view.kind in ("f", "V")
            ):
                return view
        elif view_name:
            if (
                view.itemsize == want.itemsize
                and view_name == want_name
                and view.kind == want.kind
            ):
                return view
        elif view.itemsize == want.itemsize and view.kind == want.kind:
            return view

        want_label = argument.dtype_name or _type_name(want)
        got_label = (
            f"{view.dtype_name} ({view.itemsize}-byte elements of kind {view.kind!r})"
            if view.dtype_name
            else f"{view.itemsize}-byte elements of kind {view.kind!r}"
        )
        raise ValueError(
            f"{self.name} reads {name} as {want_label}; the array passed "
            f"has {got_label}. Pass it "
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

    def _sizes(
        self, read: Mapping[str, ArrayView], given: Mapping[str, Any]
    ) -> dict[str, int]:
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
            for axis, (expr, extent) in enumerate(
                zip(argument.shape, view.shape, strict=True)
            ):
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

    def _check_layout(
        self, argument: _Argument, view: ArrayView, sizes: Mapping[str, int]
    ) -> None:
        name = argument.name
        layout_fns = getattr(self, "_layout_fns", None)
        layout_fn = None if layout_fns is None else layout_fns.get(name)
        if layout_fn is not None:
            shape = layout_fn[0](sizes)
            strides = layout_fn[1](sizes)
        else:
            shape = tuple(_evaluate(e, sizes) for e in argument.shape)
            strides = tuple(_evaluate(e, sizes) for e in argument.strides)
        if view.shape != shape:
            raise ValueError(
                f"{self.name} reads {name} of shape {shape} at "
                f"{_sizes_text(sizes)}; the array passed has shape {view.shape}"
            )
        if any(
            extent > 1 and a != b
            for extent, a, b in zip(shape, view.strides, strides, strict=True)
        ):
            raise ValueError(
                f"{self.name} reads {name} with strides {strides} (in elements); "
                f"the array passed has strides {view.strides}. Pass a "
                "contiguous array laid out as the kernel reads it"
            )
        align = (
            min(argument.dtype.itemsize, 16)
            if argument.dtype.kind != "V"
            else argument.dtype.itemsize
        )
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


def _type_name(dtype: np.dtype[Any]) -> str:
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


def compiled(
    t_unit: Any, *, device: int = 0, include_dirs: tuple[Path, ...] = ()
) -> CudaKernel:
    """``t_unit`` built for its target's architecture, to be called on device arrays."""
    return CudaKernel(t_unit, device=device, include_dirs=include_dirs)
