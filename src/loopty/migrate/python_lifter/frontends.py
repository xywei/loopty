"""Public frontend entry points for NumPy, SciPy, JAX, Numba, and Cython lifting."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from loopty.migrate._common import (
    safe_ident,
    select_named_item,
)
from loopty.migrate.types import MigrationDraft, SourceKind

from .array_lift import _lift_array_function
from .ast_utils import _CythonParamInfo, _preprocess_cython
from .loop_lift import _is_cuda_grid_call, _lift_loop_function


def _extract_python_source(
    fn_or_src: Callable[..., Any] | str,
) -> tuple[str, str | None]:
    if isinstance(fn_or_src, str):
        return textwrap.dedent(fn_or_src), None
    if callable(fn_or_src):
        return textwrap.dedent(inspect.getsource(fn_or_src)), getattr(
            fn_or_src, "__name__", None
        )
    raise TypeError(
        f"Expected a Python source string or callable, got {type(fn_or_src).__name__}"
    )


def _has_loop_or_cuda_body(fn_node: ast.FunctionDef) -> bool:
    if any("cuda.jit" in ast.unparse(d) for d in fn_node.decorator_list):
        return True
    return any(
        isinstance(n, ast.For)
        or (isinstance(n, ast.Call) and _is_cuda_grid_call(n) is not None)
        for n in ast.walk(fn_node)
    )


def _lift_python_frontend(
    fn_or_src: Callable[..., Any] | str,
    *,
    source_kind: SourceKind,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
    is_cython: bool = False,
) -> MigrationDraft:
    warnings: list[str] = []
    raw_src, inferred_name = _extract_python_source(fn_or_src)
    cython_info: dict[str, _CythonParamInfo] = {}
    used_prange = False
    if is_cython:
        py_src, cython_info, used_prange = _preprocess_cython(raw_src, warnings)
    else:
        py_src = raw_src

    funcs = [n for n in ast.parse(py_src).body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        raise ValueError("No Python function definition (`def ...`) found in source")
    fn_node = select_named_item(
        funcs,
        kernel_name or inferred_name,
        get_name=lambda f: f.name,
        kind_label="Function",
        warnings=warnings,
    )
    kname = safe_ident(kernel_name or fn_node.name)

    if _has_loop_or_cuda_body(fn_node) or is_cython:
        return _lift_loop_function(
            fn_node,
            source_kind=source_kind,
            kname=kname,
            shapes=shapes,
            dtype=dtype,
            cython_info=cython_info,
            used_prange=used_prange,
            warnings=warnings,
        )
    return _lift_array_function(
        fn_node,
        source_kind=source_kind,
        kname=kname,
        shapes=shapes,
        dtype=dtype,
        warnings=warnings,
    )


def from_numpy(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a NumPy function or source string into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="numpy",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_scipy(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a SciPy function or source string into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="scipy",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_jax(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a JAX ``@jit`` / ``jnp.*`` function into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="jax",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_numba(
    fn_or_src: Callable[..., Any] | str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a Numba ``@njit`` / ``@cuda.jit`` kernel into Loopty."""
    return _lift_python_frontend(
        fn_or_src,
        source_kind="numba",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
    )


def from_cython(
    src: str,
    *,
    kernel_name: str | None = None,
    shapes: Mapping[str, Sequence[str | int]] | None = None,
    dtype: Any = None,
) -> MigrationDraft:
    """Deterministically lift a Cython ``.pyx`` / ``.pxd`` kernel into Loopty."""
    return _lift_python_frontend(
        src,
        source_kind="cython",
        kernel_name=kernel_name,
        shapes=shapes,
        dtype=dtype,
        is_cython=True,
    )


