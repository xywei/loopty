# SPDX-License-Identifier: MIT
"""Zero-codegen ``ctypes`` runtime loader for AOT libraries and arenas."""

from __future__ import annotations

import ast
import contextlib
import ctypes
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loopty.backends._atomic_io import file_lock
from loopty.backends.aot.models import (
    _AFFINE_DIM_RE,
    _EXTERNAL_EVIDENCE_LABEL,
    _IDENT_RE,
    _LIR_SCALAR_TO_NUMPY,
    _NUMPY_TO_CTYPES,
    AOTBuildManifest,
    AOTError,
    AOTExternalFuncEvidence,
    AOTKernelEvidence,
    AOTParamSpec,
    AOTVerificationError,
    _sha256_file,
)

# Bounded in-process registry for concrete (non-fast-serializable) RuntimeBoundsCheckers
# keyed by ``(resolved_so_path, kernel_name, c_source_sha256)`` so both
# ``artifact.load()`` and ``AOTLibrary.load(so_path)`` enforce complex guarded or
# non-affine index checks in-process without weakening zero-loopy disk loading.
_LIVE_BOUNDS_CHECKERS: OrderedDict[tuple[str, str, str], Any] = OrderedDict()
_LIVE_BOUNDS_CHECKERS_MAX = 256


def _register_live_bounds_checkers(
    so_path: Path | None,
    kernels: Any,
    checkers: Mapping[str, Any],
) -> None:
    if so_path is None or not checkers:
        return
    resolved = str(so_path.resolve())
    for ke in kernels:
        bc = checkers.get(ke.name)
        if bc is None:
            continue
        key = (resolved, ke.name, ke.c_source_sha256)
        _LIVE_BOUNDS_CHECKERS[key] = bc
        _LIVE_BOUNDS_CHECKERS.move_to_end(key)
        while len(_LIVE_BOUNDS_CHECKERS) > _LIVE_BOUNDS_CHECKERS_MAX:
            _LIVE_BOUNDS_CHECKERS.popitem(last=False)


def _eval_size_int_ast(node: ast.AST, sizes: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return None
        return int(node.value)
    if isinstance(node, ast.Name):
        val = sizes.get(node.id)
        return int(val) if val is not None else None
    if isinstance(node, ast.UnaryOp):
        inner = _eval_size_int_ast(node.operand, sizes)
        if inner is None:
            return None
        if isinstance(node.op, ast.USub):
            return -inner
        if isinstance(node.op, ast.UAdd):
            return inner
        return None
    if isinstance(node, ast.BinOp):
        lv = _eval_size_int_ast(node.left, sizes)
        rv = _eval_size_int_ast(node.right, sizes)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, (ast.FloorDiv, ast.Div)):
            return None if rv == 0 else lv // rv
        if isinstance(node.op, ast.Mod):
            return None if rv == 0 else lv % rv
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("min", "max") and len(node.args) >= 2 and not node.keywords:
            vals = [_eval_size_int_ast(a, sizes) for a in node.args]
            if any(v is None for v in vals):
                return None
            ints = [int(v) for v in vals if v is not None]
            return min(ints) if node.func.id == "min" else max(ints)
    return None


def _eval_size_bool_ast(node: ast.AST, sizes: Mapping[str, int]) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_size_bool_ast(node.operand, sizes)
        return None if inner is None else (not inner)
    if isinstance(node, ast.BoolOp):
        vals = [_eval_size_bool_ast(v, sizes) for v in node.values]
        if any(v is None for v in vals):
            return None
        if isinstance(node.op, ast.And):
            return all(bool(v) for v in vals)
        if isinstance(node.op, ast.Or):
            return any(bool(v) for v in vals)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        lb = _eval_size_bool_ast(node.left, sizes)
        rb = _eval_size_bool_ast(node.right, sizes)
        if lb is None or rb is None:
            return None
        return (lb and rb) if isinstance(node.op, ast.BitAnd) else (lb or rb)
    if isinstance(node, ast.Compare):
        left = _eval_size_int_ast(node.left, sizes)
        if left is None:
            return None
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval_size_int_ast(comp, sizes)
            if right is None:
                return None
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            else:
                return None
            if not ok:
                return False
            left = right
        return True
    return None


def _check_aot_size_conditions(
    kernel_name: str,
    size_conditions: tuple[str, ...],
    sizes: Mapping[str, int],
) -> None:
    for cond_text in size_conditions:
        try:
            tree = ast.parse(cond_text.strip(), mode="eval").body
        except SyntaxError as exc:
            raise ValueError(
                f"{kernel_name} needs {cond_text}, which could not be parsed for "
                f"call-time validation"
            ) from exc
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - {
            "min",
            "max",
        }
        missing = sorted(names - set(sizes))
        if missing:
            raise ValueError(
                f"{kernel_name} needs {cond_text}, and the arguments do not say "
                f"what {', '.join(missing)} is, so it cannot be checked"
            )
        verdict = _eval_size_bool_ast(tree, sizes)
        if verdict is None:
            raise ValueError(
                f"{kernel_name} needs {cond_text}, which could not be evaluated "
                f"against sizes {dict(sorted(sizes.items()))}"
            )
        if not verdict:
            given = ", ".join(
                f"{nm} = {sizes[nm]}" for nm in sorted(names) if nm in sizes
            )
            raise ValueError(
                f"{kernel_name} needs {cond_text}, and this call has {given}"
            )

# ---------------------------------------------------------------------------
# Zero-Codegen ctypes Runtime Loader: AOTLibrary / AOTKernelHandle / AOTArena
# ---------------------------------------------------------------------------


class _LooptyArenaStruct(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_void_p),
        ("capacity", ctypes.c_size_t),
        ("offset", ctypes.c_size_t),
        ("peak", ctypes.c_size_t),
    ]


class AOTArena:
    """Thin ``ctypes`` wrapper over a compiled ``loopty_arena_t`` workspace."""

    def __init__(
        self,
        cdll: ctypes.CDLL,
        capacity_bytes: int,
        *,
        use_static: bool = False,
    ) -> None:
        self._cdll = cdll
        self._struct = _LooptyArenaStruct()
        self._backing: Any = None

        self._init_fn = cdll.loopty_arena_init
        self._init_fn.argtypes = [
            ctypes.POINTER(_LooptyArenaStruct),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._init_fn.restype = None

        self._alloc_fn = cdll.loopty_arena_alloc
        self._alloc_fn.argtypes = [
            ctypes.POINTER(_LooptyArenaStruct),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._alloc_fn.restype = ctypes.c_void_p

        self._reset_fn = cdll.loopty_arena_reset
        self._reset_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._reset_fn.restype = None

        self._used_fn = cdll.loopty_arena_used
        self._used_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._used_fn.restype = ctypes.c_size_t

        self._rem_fn = cdll.loopty_arena_remaining
        self._rem_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._rem_fn.restype = ctypes.c_size_t

        self._peak_fn = cdll.loopty_arena_peak
        self._peak_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._peak_fn.restype = ctypes.c_size_t

        if use_static:
            init_static = getattr(cdll, "loopty_arena_init_static", None)
            if init_static is None:
                raise AOTError(
                    "Shared library was built without a static arena "
                    "(pass arena_bytes > 0 to build_library)"
                )
            init_static.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
            init_static.restype = None
            init_static(ctypes.byref(self._struct))
        else:
            if capacity_bytes < 0:
                raise ValueError(f"capacity_bytes must be >= 0, got {capacity_bytes}")
            self._backing = (ctypes.c_uint8 * max(1, capacity_bytes))()
            self._init_fn(
                ctypes.byref(self._struct),
                ctypes.cast(self._backing, ctypes.c_void_p),
                capacity_bytes,
            )

    @property
    def capacity(self) -> int:
        return int(self._struct.capacity)

    @property
    def used(self) -> int:
        return int(self._used_fn(ctypes.byref(self._struct)))

    @property
    def remaining(self) -> int:
        return int(self._rem_fn(ctypes.byref(self._struct)))

    @property
    def peak(self) -> int:
        return int(self._peak_fn(ctypes.byref(self._struct)))

    def alloc(self, nbytes: int, alignment: int = 16) -> int | None:
        """Allocate ``nbytes`` at ``alignment``; return pointer or ``None`` if full."""
        if nbytes < 0 or alignment < 0:
            raise ValueError("nbytes and alignment must be non-negative")
        ptr = self._alloc_fn(ctypes.byref(self._struct), nbytes, alignment)
        return None if not ptr else int(ptr)

    def reset(self) -> None:
        self._reset_fn(ctypes.byref(self._struct))


class AOTKernelHandle:
    """Zero-codegen callable handle for one kernel inside an :class:`AOTLibrary`."""

    __slots__ = (
        "_bounds_checker",
        "_c_bounds_check_fn",
        "_dummy_ptrs",
        "_evidence",
        "_fn",
        "_param_index",
        "_params",
        "_requires_concrete_bounds_check",
        "_scalar_names",
        "_size_conditions",
        "_value_checked_params",
    )

    def __init__(
        self,
        fn: Any,
        evidence: AOTKernelEvidence | AOTExternalFuncEvidence,
        *,
        bounds_checker: Any = None,
        c_bounds_check_fn: Any = None,
    ) -> None:
        self._fn = fn
        self._c_bounds_check_fn = c_bounds_check_fn
        self._evidence = evidence
        self._params = evidence.params
        self._param_index = {p.name: idx for idx, p in enumerate(self._params)}
        self._scalar_names = frozenset(
            p.name for p in self._params if not p.is_buffer
        )
        self._dummy_ptrs: dict[str, Any] = {}
        self._size_conditions: tuple[str, ...] = (
            evidence.size_conditions
            if isinstance(evidence, AOTKernelEvidence)
            else ()
        )
        self._requires_concrete_bounds_check: bool = bool(
            isinstance(evidence, AOTKernelEvidence)
            and evidence.requires_concrete_bounds_check
        )
        self._value_checked_params: tuple[AOTParamSpec, ...] = tuple(
            p
            for p in self._params
            if p.is_buffer and p.value_check_kind in ("fin", "nat", "distinct")
        )
        if bounds_checker is not None:
            self._bounds_checker = bounds_checker
        elif (
            isinstance(evidence, AOTKernelEvidence) and evidence.runtime_bounds_checks
        ):
            from loopty.backends._runtime_bounds import (
                FastIndirectCheck,
                RuntimeBoundsChecker,
            )

            self._bounds_checker = RuntimeBoundsChecker(
                None,
                tuple(
                    FastIndirectCheck(
                        stmt_id=c.stmt_id,
                        target_array=c.target_array,
                        axis=c.axis,
                        index_array=c.index_array,
                        offset=c.offset,
                        scale=c.scale,
                    )
                    for c in evidence.runtime_bounds_checks
                ),
                term_name=evidence.name,
            )
        else:
            self._bounds_checker = None

        argtypes: list[Any] = []
        for p in self._params:
            if p.is_buffer:
                argtypes.append(ctypes.c_void_p)
            elif p.numpy_dtype == "complex64":
                argtypes.extend((ctypes.c_float, ctypes.c_float))
            elif p.numpy_dtype == "complex128":
                argtypes.extend((ctypes.c_double, ctypes.c_double))
            else:
                argtypes.append(_NUMPY_TO_CTYPES[p.numpy_dtype])
        fn.argtypes = argtypes
        if evidence.return_type is None:
            fn.restype = None
        else:
            np_ret = _LIR_SCALAR_TO_NUMPY.get(
                evidence.return_type, evidence.return_type
            )
            fn.restype = _NUMPY_TO_CTYPES[np_ret]
        if c_bounds_check_fn is not None:
            c_bounds_check_fn.argtypes = list(argtypes)
            c_bounds_check_fn.restype = ctypes.c_int32

    @property
    def name(self) -> str:
        return self._evidence.name

    @property
    def evidence(self) -> AOTKernelEvidence | AOTExternalFuncEvidence:
        return self._evidence

    @property
    def params(self) -> tuple[AOTParamSpec, ...]:
        return self._params

    def _dummy_ptr(self, np_dtype: str) -> int:
        buf = self._dummy_ptrs.get(np_dtype)
        if buf is None:
            import numpy as np

            dt = np.dtype("uint8") if np_dtype == "void" else np.dtype(np_dtype)
            buf = np.zeros(1, dtype=dt)
            self._dummy_ptrs[np_dtype] = buf
        return int(buf.ctypes.data)

    def _collect_all_sizes(self, bound: Mapping[str, Any]) -> dict[str, int]:
        """Collect all explicit scalar sizes and all symbolic buffer axis sizes."""
        sizes: dict[str, int] = {}
        for p in self._params:
            if not p.is_buffer and p.name in bound:
                val = bound[p.name]
                if not isinstance(val, bool) and (
                    isinstance(val, int) or hasattr(val, "__index__")
                ):
                    with contextlib.suppress(TypeError, ValueError):
                        sizes[p.name] = int(val)
        # Pass 1: direct symbolic dimension identifiers (even if not C scalar args).
        for p in self._params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            shape = getattr(arr, "shape", None)
            if shape is None:
                continue
            for axis, expr in enumerate(p.shape_exprs):
                if axis >= len(shape):
                    break
                text = expr.strip()
                if _IDENT_RE.match(text) and text not in sizes:
                    sizes[text] = int(shape[axis])
        # Pass 2: simple affine dim +/- const.
        for p in self._params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            shape = getattr(arr, "shape", None)
            if shape is None:
                continue
            for axis, expr in enumerate(p.shape_exprs):
                if axis >= len(shape):
                    break
                m = _AFFINE_DIM_RE.match(expr.strip())
                if m is None:
                    continue
                ident, op, raw_c = m.group(1), m.group(2), int(m.group(3))
                if ident not in sizes:
                    sizes[ident] = (
                        int(shape[axis]) - raw_c
                        if op == "+"
                        else int(shape[axis]) + raw_c
                    )
        return sizes

    def _validate_param_values(
        self, bound: Mapping[str, Any], sizes: Mapping[str, int]
    ) -> None:
        if not self._value_checked_params:
            return
        import numpy as np

        from loopty.ir._lir_shapes import eval_shape_str_expr

        for p in self._value_checked_params:
            arr = bound.get(p.name)
            if not isinstance(arr, np.ndarray) or arr.size == 0:
                continue
            mn = int(arr.min())
            mx = int(arr.max())
            if p.value_check_kind == "nat":
                if mn < 0:
                    raise ValueError(
                        f"{self.name}(): argument {p.name!r} has negative value "
                        f"{mn} for Nat element sort"
                    )
            elif p.value_check_kind in ("fin", "distinct"):
                hi: int | None = None
                if p.value_bound_expr is not None:
                    hi = eval_shape_str_expr(p.value_bound_expr, sizes)
                    if hi is None:
                        raise ValueError(
                            f"{self.name}(): cannot resolve bound "
                            f"{p.value_bound_expr!r} for index array {p.name!r}"
                        )
                if mn < 0 or (hi is not None and mx >= hi):
                    bad = mn if mn < 0 else mx
                    raise IndexError(
                        f"{self.name}(): argument {p.name!r} has index {bad} out "
                        f"of bounds for Fin({hi})"
                    )
                if p.value_check_kind == "distinct":
                    flat = arr.reshape(-1)
                    if np.unique(flat).size != flat.size:
                        raise ValueError(
                            f"{self.name}(): argument {p.name!r} has duplicate "
                            f"entries for Distinct element sort"
                        )

    def _infer_scalars(self, bound: dict[str, Any]) -> None:
        # Pass 1: direct symbolic identifier matches (e.g. shape_expr == "nz").
        for p in self._params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            if not hasattr(arr, "ndim"):
                continue
            for axis, expr in enumerate(p.shape_exprs):
                if axis >= arr.ndim:
                    break
                if expr in self._scalar_names and expr not in bound:
                    bound[expr] = int(arr.shape[axis])

        # Pass 2: simple affine dim +/- const (e.g. "(nz + 2)").
        for p in self._params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            if not hasattr(arr, "ndim"):
                continue
            for axis, expr in enumerate(p.shape_exprs):
                if axis >= arr.ndim:
                    break
                m = _AFFINE_DIM_RE.match(expr.strip())
                if m is None:
                    continue
                ident, op, raw_c = m.group(1), m.group(2), int(m.group(3))
                if ident in self._scalar_names and ident not in bound:
                    bound[ident] = (
                        int(arr.shape[axis]) - raw_c
                        if op == "+"
                        else int(arr.shape[axis]) + raw_c
                    )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import numpy as np

        bound: dict[str, Any] = {}
        if len(args) > len(self._params):
            raise TypeError(
                f"{self.name}() takes at most {len(self._params)} positional "
                f"argument(s), got {len(args)}"
            )
        for p, val in zip(self._params, args, strict=False):
            bound[p.name] = val
        for k, v in kwargs.items():
            if k not in self._param_index:
                raise TypeError(
                    f"{self.name}() got unexpected keyword argument {k!r}; "
                    f"expected {[p.name for p in self._params]}"
                )
            if k in bound:
                raise TypeError(
                    f"{self.name}() got multiple values for argument {k!r}"
                )
            bound[k] = v

        # Validate buffers first so scalar sizes can be inferred from their shapes.
        for p in self._params:
            if not p.is_buffer:
                continue
            if p.name not in bound:
                raise TypeError(
                    f"{self.name}() missing required array argument {p.name!r}"
                )
            arr = bound[p.name]
            if p.numpy_dtype == "void":
                if arr is None or isinstance(arr, (int, ctypes.c_void_p)):
                    continue
                if isinstance(arr, AOTArena):
                    continue
                if isinstance(arr, np.ndarray):
                    if not arr.flags.c_contiguous:
                        raise ValueError(
                            f"{self.name}() argument {p.name!r} must be C-contiguous"
                        )
                    continue
                raise TypeError(
                    f"{self.name}() void* argument {p.name!r} must be a numpy.ndarray, "
                    f"int pointer, ctypes.c_void_p, AOTArena, or None; "
                    f"got {type(arr).__name__}"
                )
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"{self.name}() argument {p.name!r} must be a numpy.ndarray, "
                    f"got {type(arr).__name__}"
                )
            expected_dt = np.dtype(p.numpy_dtype)
            if arr.dtype != expected_dt:
                raise TypeError(
                    f"{self.name}() argument {p.name!r} has dtype {arr.dtype}, "
                    f"expected {expected_dt}"
                )
            if not arr.flags.c_contiguous:
                raise ValueError(
                    f"{self.name}() argument {p.name!r} must be C-contiguous"
                )
            if not p.readonly and not arr.flags.writeable:
                raise ValueError(
                    f"{self.name}() output argument {p.name!r} must be writeable"
                )

        self._infer_scalars(bound)

        # Strict runtime array-rank & per-axis shape validation BEFORE calling C!
        from loopty.ir._lir_shapes import validate_aot_buffer_shapes

        validate_aot_buffer_shapes(self.name, self._params, bound)

        # Enforce assumed/required size conditions, typed index-array bounds, and
        # undecided indirect-access bounds BEFORE invoking native C code.
        if (
            self._size_conditions
            or self._value_checked_params
            or self._bounds_checker is not None
            or self._requires_concrete_bounds_check
        ):
            sizes = self._collect_all_sizes(bound)
            if self._size_conditions:
                _check_aot_size_conditions(self.name, self._size_conditions, sizes)
            if self._value_checked_params:
                self._validate_param_values(bound, sizes)
            if self._bounds_checker is not None:
                self._bounds_checker.check(bound, sizes)
            elif (
                self._c_bounds_check_fn is None
                and self._requires_concrete_bounds_check
            ):
                raise AOTVerificationError(
                    f"{self.name}(): kernel has unwaived non-affine/guarded "
                    "in-bounds facts that require concrete call-time verification "
                    "and cannot be checked from a standalone shared library without "
                    "its originating schedule"
                )

        c_args: list[Any] = []
        for p in self._params:
            if p.name not in bound:
                raise TypeError(
                    f"{self.name}() missing required scalar argument {p.name!r}"
                )
            val = bound[p.name]
            if p.is_buffer:
                if p.numpy_dtype == "void":
                    if val is None:
                        c_args.append(0)
                    elif isinstance(val, int):
                        c_args.append(val)
                    elif isinstance(val, ctypes.c_void_p):
                        c_args.append(val.value or 0)
                    elif isinstance(val, AOTArena):
                        c_args.append(ctypes.addressof(val._struct))
                    else:
                        ptr = (
                            int(val.ctypes.data)
                            if val.size > 0
                            else self._dummy_ptr("void")
                        )
                        c_args.append(ptr)
                else:
                    ptr = (
                        int(val.ctypes.data)
                        if val.size > 0
                        else self._dummy_ptr(p.numpy_dtype)
                    )
                    c_args.append(ptr)
            else:
                if p.numpy_dtype in ("complex64", "complex128"):
                    z = complex(val)
                    c_args.append(float(z.real))
                    c_args.append(float(z.imag))
                elif p.numpy_dtype == "bool":
                    c_args.append(bool(val))
                elif p.numpy_dtype.startswith("float"):
                    c_args.append(float(val))
                else:
                    c_args.append(int(val))

        if self._c_bounds_check_fn is not None:
            rc = int(self._c_bounds_check_fn(*c_args))
            if rc != 0:
                if rc == 2:
                    raise MemoryError(
                        f"{self.name}(): temporary allocation failed during "
                        "runtime bounds verification"
                    )
                raise IndexError(
                    f"{self.name}(): index out of bounds during runtime "
                    "bounds verification"
                )

        return self._fn(*c_args)

    def __repr__(self) -> str:
        return f"AOTKernelHandle(name={self.name!r}, params={len(self._params)})"


class AOTExternalFuncHandle(AOTKernelHandle):
    """Zero-codegen typed ``ctypes`` handle for one external C99 helper function.

    Exposes the same automatic NumPy array/scalar marshalling as
    :class:`AOTKernelHandle` while keeping its honest
    ``evidence="external-c-unverified"`` metadata distinct from checked Loopty
    kernels.
    """

    __slots__ = ()

    @property
    def module_name(self) -> str:
        assert isinstance(self._evidence, AOTExternalFuncEvidence)
        return self._evidence.module_name

    def __repr__(self) -> str:
        return (
            f"AOTExternalFuncHandle(name={self.name!r}, "
            f"module={self.module_name!r}, evidence={_EXTERNAL_EVIDENCE_LABEL!r})"
        )


class AOTLibrary:
    """Zero-codegen ``ctypes`` loader for prebuilt Loopty AOT shared libraries.

    Calling a kernel through :class:`AOTKernelHandle` enforces array ranks and
    shapes, ``.assume(...)`` size conditions, typed index-array values, and
    undecided indirect/guarded subscript bounds before entering native C code.
    Direct C or raw ``ctypes`` callers invoking the exported C symbol bypass
    these Python checks and must call the exported ``*_loopty_entry_check(...)``
    (and, when present, ``*_loopty_bounds_check(...)``) function or validate
    inputs themselves.
    """

    def __init__(
        self,
        path: Path,
        cdll: ctypes.CDLL,
        manifest: AOTBuildManifest,
        *,
        _runtime_bounds_checkers: Mapping[str, Any] | None = None,
    ) -> None:
        self._path = path
        self._cdll = cdll
        self._manifest = manifest
        self._kernel_handles: dict[str, AOTKernelHandle] = {}
        self._external_handles: dict[str, AOTExternalFuncHandle] = {}
        self._handles: dict[str, AOTKernelHandle] = {}
        resolved_path = str(path.resolve())
        for ke in manifest.kernels:
            fn = getattr(cdll, ke.name)
            c_bc_fn = (
                getattr(cdll, ke.bounds_check_fn, None)
                if ke.bounds_check_fn
                else None
            )
            bc = None
            if c_bc_fn is None:
                bc = (
                    _runtime_bounds_checkers.get(ke.name)
                    if _runtime_bounds_checkers is not None
                    else None
                )
                if bc is None and ke.requires_concrete_bounds_check:
                    bc = _LIVE_BOUNDS_CHECKERS.get(
                        (resolved_path, ke.name, ke.c_source_sha256)
                    )
            handle = AOTKernelHandle(
                fn, ke, bounds_checker=bc, c_bounds_check_fn=c_bc_fn
            )
            self._kernel_handles[ke.name] = handle
            self._handles[ke.name] = handle
        for ef in manifest.external_functions:
            fn = getattr(cdll, ef.name)
            ext_handle = AOTExternalFuncHandle(fn, ef)
            self._external_handles[ef.name] = ext_handle
            self._handles[ef.name] = ext_handle

    @classmethod
    def load(
        cls,
        so_path: str | Path,
        *,
        manifest_path: str | Path | None = None,
        verify_sha256: bool = False,
        _runtime_bounds_checkers: Mapping[str, Any] | None = None,
    ) -> AOTLibrary:
        """Load a prebuilt AOT shared library with 0 ms cold codegen.

        Discovers kernel signatures and evidence metadata either from
        ``manifest_path`` (or a sibling ``manifest.json``) or directly from
        the library's embedded ``loopty_aot_manifest_json()`` C symbol.
        """
        lib_path = Path(so_path)
        lock_path = lib_path.parent / ".loopty_aot.lock"
        with file_lock(lock_path, shared=True, best_effort=True):
            if not lib_path.is_file():
                raise FileNotFoundError(f"AOT shared library not found: {lib_path}")

            disk_manifest: AOTBuildManifest | None = None
            cand_manifest = (
                Path(manifest_path)
                if manifest_path is not None
                else lib_path.parent / "manifest.json"
            )
            if cand_manifest.is_file():
                disk_manifest = AOTBuildManifest.from_json(
                    cand_manifest.read_text(encoding="utf-8")
                )
                if verify_sha256:
                    expected = disk_manifest.artifacts.get(lib_path.name)
                    if expected is None:
                        raise AOTVerificationError(
                            f"Manifest {cand_manifest} has no SHA-256 entry for "
                            f"{lib_path.name!r}"
                        )
                    actual = _sha256_file(lib_path)
                    if actual != expected:
                        raise AOTVerificationError(
                            f"SHA-256 mismatch for {lib_path.name!r}: "
                            f"expected {expected}, got {actual}"
                        )
            elif verify_sha256:
                raise AOTVerificationError(
                    f"verify_sha256=True requires manifest.json next to {lib_path}"
                )

            cdll = ctypes.CDLL(str(lib_path))

            embedded_manifest: AOTBuildManifest | None = None
            manifest_sym = getattr(cdll, "loopty_aot_manifest_json", None)
            if manifest_sym is not None:
                manifest_sym.argtypes = []
                manifest_sym.restype = ctypes.c_char_p
                raw = manifest_sym()
                if raw:
                    embedded_manifest = AOTBuildManifest.from_json(raw.decode("utf-8"))

            manifest = disk_manifest if disk_manifest is not None else embedded_manifest
            if manifest is None:
                raise AOTError(
                    f"Could not find manifest metadata for {lib_path}: neither "
                    "manifest.json nor embedded loopty_aot_manifest_json() was present"
                )
            return cls(
                lib_path,
                cdll,
                manifest,
                _runtime_bounds_checkers=_runtime_bounds_checkers,
            )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def manifest(self) -> AOTBuildManifest:
        return self._manifest

    @property
    def kernel_names(self) -> tuple[str, ...]:
        return tuple(self._kernel_handles)

    @property
    def external_function_names(self) -> tuple[str, ...]:
        return tuple(self._external_handles)

    @property
    def function_names(self) -> tuple[str, ...]:
        return tuple(self._handles)

    @property
    def arena_bytes(self) -> int | None:
        return self._manifest.arena_bytes

    def embedded_manifest_json(self) -> str | None:
        sym = getattr(self._cdll, "loopty_aot_manifest_json", None)
        if sym is None:
            return None
        sym.argtypes = []
        sym.restype = ctypes.c_char_p
        raw = sym()
        return None if not raw else raw.decode("utf-8")

    def create_arena(
        self,
        capacity_bytes: int | None = None,
        *,
        use_static: bool = False,
    ) -> AOTArena:
        """Create a zero-``malloc`` :class:`AOTArena` bound to this library."""
        if use_static:
            cap = self._manifest.arena_bytes or 0
            return AOTArena(self._cdll, cap, use_static=True)
        eff_cap = (
            capacity_bytes
            if capacity_bytes is not None
            else (self._manifest.arena_bytes or 0)
        )
        return AOTArena(self._cdll, eff_cap, use_static=False)

    def __getitem__(self, name: str) -> AOTKernelHandle:
        return self._handles[name]

    def __contains__(self, name: object) -> bool:
        return name in self._handles

    def __getattr__(self, name: str) -> Any:
        handles = object.__getattribute__(self, "_handles")
        if name in handles:
            return handles[name]
        from loopty.ir.lir._c_ident import sanitize_c_kernel_name

        san = sanitize_c_kernel_name(name)
        if san != name and san in handles:
            return handles[san]
        raise AttributeError(
            f"AOTLibrary {self._manifest.name!r} has no kernel {name!r}"
        )

    def __repr__(self) -> str:
        return (
            f"AOTLibrary(name={self._manifest.name!r}, "
            f"kernels={list(self._handles)!r})"
        )
