"""Dimension-independent (``deal.II``-style) primitives for Loopty.

Write dimension-parametric math and ``@kernel`` builders once in terms of
``dim: int`` (1D, 2D, 3D, ..., dD) and lower them to zero-branching,
``Real``-polymorphic Loopty kernels and pipelines with flat index-space
arithmetic:

- :class:`DimSpec`, :func:`nd_domain`, :func:`nd_strides`,
  :func:`flat_to_multi`, :func:`multi_to_flat`: row-major multi-index
  encoding/decoding, axis unrolling, and ``q**dim`` hypercube tensor grids.
- :func:`make_tensor_apply_kernel`, :func:`make_tensor_apply_pipeline`,
  :func:`tensor_apply`: separable ``d``-stage Kronecker contraction
  ``(F_0 ⊗ F_1 ⊗ ... ⊗ F_{d-1}) x`` in ``O(d * q**(d + 1))`` work.
- :class:`HypercubeButterfly`, :func:`hypercube_butterfly`,
  :func:`make_hypercube_butterfly_kernel`: ``B_d`` (``2**d``-orthant)
  Walsh--Hadamard parity butterfly in ``d * 2**d`` adds, zero muls.
- :class:`MultiIndex`: full total-degree Taylor basis of size ``C(p + d, d)``
  with exact ``2**d``-orthant parity bitmasks.
- :class:`Cone`, :class:`ConePartition`, :func:`cone_partition`: canonical
  ``2*dim``-cone List-2 offset partition of ``[-3..3]^d \\ [-1..1]^d``.

Heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky``, ``pymbolic``)
are imported lazily inside functions so importing this module preserves
Loopty's zero-heavy-import startup boundary.
"""

from __future__ import annotations

import functools
import itertools
import linecache
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.ir._dim_iter import (
    MultiFin,
    axis_offset,
    nd_in_bounds,
    nd_is_interior,
    nd_shift,
    stencil_offsets,
    unroll_axes,
    unroll_dim,
    unroll_prod,
    unroll_reduce,
    unroll_sum,
)

__all__ = [
    "Cone",
    "ConePartition",
    "DERIVE_METHODS",
    "DimSpec",
    "HypercubeButterfly",
    "MultiFin",
    "MultiIndex",
    "axis_offset",
    "cone_partition",
    "flat_to_multi",
    "hypercube_butterfly",
    "make_hypercube_butterfly_kernel",
    "make_tensor_apply_kernel",
    "make_tensor_apply_pipeline",
    "multi_to_flat",
    "nd_domain",
    "nd_in_bounds",
    "nd_is_interior",
    "nd_shift",
    "nd_strides",
    "stencil_offsets",
    "tensor_apply",
    "unroll_axes",
    "unroll_dim",
    "unroll_prod",
    "unroll_reduce",
    "unroll_sum",
]


# ---------------------------------------------------------------------------
# Internal lightweight helpers (no heavy imports)
# ---------------------------------------------------------------------------


def _check_dim(dim: int, *, context: str = "dim") -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"{context} must be an integer >= 1, got {dim!r}")
    return dim


def _is_int_literal(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _mul_expr(a: Any, b: Any) -> Any:
    if _is_int_literal(a):
        if a == 0:
            return 0
        if a == 1:
            return b
    if _is_int_literal(b):
        if b == 0:
            return 0
        if b == 1:
            return a
    return a * b


def _add_expr(a: Any, b: Any) -> Any:
    if _is_int_literal(a) and a == 0:
        return b
    if _is_int_literal(b) and b == 0:
        return a
    return a + b


def _default_axis_names(dim: int) -> tuple[str, ...]:
    return tuple(f"i{a}" for a in range(dim))


def _register_and_exec_kernel(
    source: str,
    fn_name: str,
    namespace: dict[str, Any],
    *,
    tag: str,
) -> Any:
    """Compile generated ``@kernel`` source with ``linecache`` registration."""
    filename = f"<loopty.ir.dim_generic:{tag}:{fn_name}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    code = compile(source, filename, "exec")
    exec(code, namespace)  # noqa: S102
    return namespace[fn_name]


def _resolve_dtype_binding(dtype: Any) -> tuple[str, dict[str, Any]]:
    """Return ``(dtype_expr, extra_namespace)`` for generated ``@kernel``s."""
    if dtype is None:
        from loopty import Real

        return "Real", {"Real": Real}
    return "_T", {"_T": dtype}


# ---------------------------------------------------------------------------
# 1. DimSpec, nd_domain, nd_strides, flat_to_multi, multi_to_flat
# ---------------------------------------------------------------------------


def nd_strides(extents: Sequence[Any]) -> tuple[Any, ...]:
    """Return row-major (C-order) strides for ``extents = (n_0, ..., n_{d-1})``.

    Works uniformly on concrete ``int`` extents and symbolic Loopty / ``lanky``
    dimension symbols without introducing redundant ``* 1`` factors.
    """
    ext_tuple = tuple(extents)
    if not ext_tuple:
        raise ValueError("extents must be a nonempty sequence")
    for e in ext_tuple:
        if _is_int_literal(e) and e < 0:
            raise ValueError(f"extent must be non-negative, got {e!r}")
    dim = len(ext_tuple)
    strides: list[Any] = [1] * dim
    acc: Any = 1
    for axis in range(dim - 1, -1, -1):
        strides[axis] = acc
        acc = _mul_expr(acc, ext_tuple[axis])
    return tuple(strides)


def multi_to_flat(indices: Sequence[Any], extents: Sequence[Any]) -> Any:
    """Encode row-major multi-index ``(i_0, ..., i_{d-1})`` to a flat index.

    Works on both concrete ``int``s and symbolic loop-variable expressions.
    """
    idx_tuple = tuple(indices)
    ext_tuple = tuple(extents)
    if len(idx_tuple) != len(ext_tuple) or not idx_tuple:
        raise ValueError(
            f"indices (len={len(idx_tuple)}) and extents (len={len(ext_tuple)}) "
            "must have equal length >= 1"
        )
    strides = nd_strides(ext_tuple)
    acc: Any = 0
    for idx, stride in zip(idx_tuple, strides, strict=True):
        acc = _add_expr(acc, _mul_expr(idx, stride))
    return acc


def flat_to_multi(flat_idx: Any, extents: Sequence[Any]) -> tuple[Any, ...]:
    """Decode row-major flat index ``flat_idx`` to ``(i_0, ..., i_{d-1})``.

    Exact left/right inverse of :func:`multi_to_flat` on
    ``0 <= flat_idx < prod(extents)``. Works on both ``int``s and symbolic
    expressions (using ``//`` and ``%``).
    """
    ext_tuple = tuple(extents)
    if not ext_tuple:
        raise ValueError("extents must be a nonempty sequence")
    dim = len(ext_tuple)
    if dim == 1:
        return (flat_idx,)
    strides = nd_strides(ext_tuple)
    coords: list[Any] = []
    for axis in range(dim):
        stride = strides[axis]
        extent = ext_tuple[axis]
        if axis == 0:
            coord = flat_idx // stride
        elif axis == dim - 1:
            coord = flat_idx % extent
        else:
            coord = (flat_idx // stride) % extent
        coords.append(coord)
    return tuple(coords)


@dataclass(frozen=True)
class DimSpec:
    """Dimension-parametric specification of a ``d``-dimensional tensor grid.

    Enables ``deal.II``-style dimension-independent kernel generation with
    compile-time axis unrolling and zero runtime dimension branching.
    """

    dim: int
    extents: tuple[Any, ...]
    axis_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        d = _check_dim(self.dim, context="DimSpec.dim")
        ext = tuple(self.extents)
        if len(ext) != d:
            raise ValueError(
                f"DimSpec(dim={d}) expects {d} extents, got {len(ext)}: {ext!r}"
            )
        for e in ext:
            if _is_int_literal(e) and e < 0:
                raise ValueError(f"DimSpec extent must be non-negative, got {e!r}")
        names = tuple(self.axis_names) if self.axis_names else _default_axis_names(d)
        if len(names) != d or any(
            not isinstance(n, str) or not n.isidentifier() for n in names
        ):
            raise ValueError(
                f"DimSpec.axis_names must be {d} valid identifiers, got {names!r}"
            )
        if len(set(names)) != d:
            raise ValueError(f"DimSpec.axis_names must be distinct, got {names!r}")
        object.__setattr__(self, "extents", ext)
        object.__setattr__(self, "axis_names", names)

    @classmethod
    def hypercube(
        cls,
        dim: int,
        q: Any,
        *,
        axis_names: Sequence[str] | None = None,
    ) -> DimSpec:
        """Construct a ``q**dim`` hypercube tensor grid specification."""
        d = _check_dim(dim, context="hypercube dim")
        return cls(
            dim=d,
            extents=(q,) * d,
            axis_names=tuple(axis_names) if axis_names is not None else (),
        )

    @property
    def axes(self) -> tuple[int, ...]:
        """Tuple of axis indices ``(0, 1, ..., dim - 1)``."""
        return tuple(range(self.dim))

    @property
    def strides(self) -> tuple[Any, ...]:
        """Row-major strides for this grid."""
        return nd_strides(self.extents)

    @property
    def total_size(self) -> Any:
        """Total number of grid points ``prod(extents)`` (``q**dim`` on a cube)."""
        acc: Any = 1
        for e in self.extents:
            acc = _mul_expr(acc, e)
        return acc

    @property
    def orthant_count(self) -> int:
        """Number of orthants ``2**dim`` (2 in 1D, 4 in 2D, 8 in 3D, ...)."""
        return 1 << self.dim

    @property
    def cone_count(self) -> int:
        """Number of canonical coordinate cones ``2 * dim``."""
        return 2 * self.dim

    def multi_to_flat(self, indices: Sequence[Any]) -> Any:
        """Encode ``indices`` into a row-major flat index for this domain."""
        return multi_to_flat(indices, self.extents)

    def flat_to_multi(self, flat_idx: Any) -> tuple[Any, ...]:
        """Decode ``flat_idx`` into a row-major multi-index for this domain."""
        return flat_to_multi(flat_idx, self.extents)

    def unroll_axes(self, fn: Callable[[int], Any]) -> tuple[Any, ...]:
        """Unroll ``fn(axis)`` statically across ``0 .. dim - 1``."""
        return tuple(fn(axis) for axis in range(self.dim))

    def arr_type(self, dtype: Any = None) -> Any:
        """Return Loopty ``Arr[Fin[e_0], ..., Fin[e_{d-1}], dtype]`` spec."""
        from loopty import Arr, Fin, Real

        dt = Real if dtype is None else dtype
        axes = tuple(Fin[e] for e in self.extents)
        return Arr[(*axes, dt)]

    def iter_points(self) -> Iterator[tuple[int, ...]]:
        """Yield every concrete multi-index in row-major order."""
        if not all(_is_int_literal(e) for e in self.extents):
            raise TypeError(
                "iter_points requires concrete integer extents, "
                f"got {self.extents!r}"
            )
        return itertools.product(*(range(int(e)) for e in self.extents))


def nd_domain(
    dim: int,
    extents: Any,
    *,
    axis_names: Sequence[str] | None = None,
) -> DimSpec:
    """Create a :class:`DimSpec` for ``dim`` axes.

    If ``extents`` is a single scalar (``int`` or symbolic dimension) rather
    than a sequence, it is broadcast to a ``q**dim`` hypercube.
    """
    d = _check_dim(dim, context="nd_domain dim")
    if isinstance(extents, str) or not isinstance(extents, Sequence):
        ext_tuple = (extents,) * d
    else:
        ext_tuple = tuple(extents)
    return DimSpec(
        dim=d,
        extents=ext_tuple,
        axis_names=tuple(axis_names) if axis_names is not None else (),
    )


# ---------------------------------------------------------------------------
# 2. Separable d-D Kronecker tensor contraction: (F_0 ⊗ ... ⊗ F_{d-1}) x
# ---------------------------------------------------------------------------


def _build_tensor_apply_source(dim: int, fn_name: str, dtype_expr: str) -> str:
    """Generate clean, idiomatic Loopty ``@kernel`` source for ``dim``-D contraction.

    Performs ``dim`` separable 1D contractions (sum-factorization), reducing
    work from ``O(q**(2*dim))`` (dense Kronecker) to ``O(dim * q**(dim + 1))``:

    - ``dim == 1``: ``y[i0] = reduce_sum(F0[i0, j0] * x[j0] for j0 in F0.dom[i0])``
    - ``dim == 2``: 2 stages with body-local ``t0: Arr[Fin[M0], Fin[N1], T]``
    - ``dim == 3``: 3 stages with ``t0``, ``t1``
    - general ``dim``: ``dim`` stages with ``dim - 1`` body-local temporaries.
    """
    lines: list[str] = ["from __future__ import annotations", ""]
    lines.append("@kernel")

    # Signature: F0, ..., F_{d-1}, x, y
    params: list[str] = []
    for a in range(dim):
        params.append(f"    F{a}: Arr[Fin[M{a}], Fin[N{a}], {dtype_expr}],")
    x_axes = ", ".join(f"Fin[N{a}]" for a in range(dim))
    y_axes = ", ".join(f"Fin[M{a}]" for a in range(dim))
    params.append(f"    x: Arr[{x_axes}, {dtype_expr}],")
    params.append(f"    y: Arr[{y_axes}, {dtype_expr}],")

    lines.append(f"def {fn_name}(")
    lines.extend(params)
    lines.append("):")

    # Body-local temporaries t0 .. t_{d-2}
    for s in range(dim - 1):
        t_axes = [f"Fin[M{a}]" for a in range(s + 1)] + [
            f"Fin[N{a}]" for a in range(s + 1, dim)
        ]
        lines.append(f"    t{s}: Arr[{', '.join(t_axes)}, {dtype_expr}]")

    # Stage s contracts axis s: j_s -> i_s
    for s in range(dim):
        src_name = "x" if s == 0 else f"t{s - 1}"
        dst_name = "y" if s == dim - 1 else f"t{s}"
        out_vars = [f"i{a}" for a in range(s + 1)] + [
            f"j{a}" for a in range(s + 1, dim)
        ]
        src_vars = (
            [f"i{a}" for a in range(s)]
            + [f"j{s}"]
            + [f"j{a}" for a in range(s + 1, dim)]
        )
        loop_header = ", ".join(out_vars)
        dst_idx = ", ".join(out_vars)
        src_idx = ", ".join(src_vars)
        lines.append(f"    for {loop_header} in {dst_name}.dom:")
        lines.append(
            f"        {dst_name}[{dst_idx}] = reduce_sum("
            f"F{s}[i{s}, j{s}] * {src_name}[{src_idx}] for j{s} in F{s}.dom[i{s}])"
        )

    return "\n".join(lines) + "\n"


@functools.lru_cache(maxsize=32)
def _cached_tensor_apply_kernel(dim: int, dtype_key: Any, name: str) -> Any:
    from loopty import Arr, Fin, kernel, reduce_sum

    dtype_expr, extra_ns = _resolve_dtype_binding(dtype_key)
    source = _build_tensor_apply_source(dim, name, dtype_expr)
    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "kernel": kernel,
        "reduce_sum": reduce_sum,
        **extra_ns,
    }
    return _register_and_exec_kernel(source, name, ns, tag=f"tensor_apply_{dim}d")


def make_tensor_apply_kernel(
    dim: int,
    *,
    dtype: Any = None,
    name: str | None = None,
) -> Any:
    """Return a verified, ``Real``-polymorphic Loopty ``@kernel`` for
    ``(F_0 ⊗ F_1 ⊗ ... ⊗ F_{d-1}) x`` using ``dim`` separable contractions.

    Parameters
    ----------
    dim:
        Spatial/tensor dimension ``>= 1``.
    dtype:
        Element dtype (defaults to symbolic :data:`loopty.Real`).
    name:
        Optional kernel function name (defaults to ``f"tensor_apply_{dim}d"``).
    """
    d = _check_dim(dim, context="make_tensor_apply_kernel dim")
    fn_name = name or f"tensor_apply_{d}d"
    if not fn_name.isidentifier():
        raise ValueError(f"kernel name must be a valid identifier, got {fn_name!r}")
    return _cached_tensor_apply_kernel(d, dtype, fn_name)


def _make_stage_kernel(
    dim: int,
    stage: int,
    *,
    dtype: Any = None,
    name: str | None = None,
) -> Any:
    """Single-axis contraction kernel used by :func:`make_tensor_apply_pipeline`."""
    from loopty import Arr, Fin, kernel, reduce_sum

    dtype_expr, extra_ns = _resolve_dtype_binding(dtype)
    fn_name = name or f"tensor_stage_{dim}d_s{stage}"

    in_axes = [f"Fin[M{a}]" for a in range(stage)] + [
        f"Fin[N{a}]" for a in range(stage, dim)
    ]
    out_axes = [f"Fin[M{a}]" for a in range(stage + 1)] + [
        f"Fin[N{a}]" for a in range(stage + 1, dim)
    ]
    out_vars = [f"i{a}" for a in range(stage + 1)] + [
        f"j{a}" for a in range(stage + 1, dim)
    ]
    in_vars = (
        [f"i{a}" for a in range(stage)]
        + [f"j{stage}"]
        + [f"j{a}" for a in range(stage + 1, dim)]
    )

    lines = [
        "from __future__ import annotations",
        "",
        "@kernel",
        f"def {fn_name}(",
        f"    F: Arr[Fin[M{stage}], Fin[N{stage}], {dtype_expr}],",
        f"    src: Arr[{', '.join(in_axes)}, {dtype_expr}],",
        f"    dst: Arr[{', '.join(out_axes)}, {dtype_expr}],",
        "):",
        f"    for {', '.join(out_vars)} in dst.dom:",
        (
            f"        dst[{', '.join(out_vars)}] = reduce_sum("
            f"F[i{stage}, j{stage}] * src[{', '.join(in_vars)}] "
            f"for j{stage} in F.dom[i{stage}])"
        ),
        "",
    ]
    source = "\n".join(lines)
    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "kernel": kernel,
        "reduce_sum": reduce_sum,
        **extra_ns,
    }
    return _register_and_exec_kernel(source, fn_name, ns, tag=f"stage_{dim}d_{stage}")


def make_tensor_apply_pipeline(
    dim: int,
    *,
    dtype: Any = None,
    target: str = "c",
    name_prefix: str = "tensor_apply",
) -> Any:
    """Build a ``dim``-stage Loopty :class:`~loopty.Schedule` for
    ``(F_0 ⊗ ... ⊗ F_{d-1}) x`` with auto-inferred internal buffers.
    """
    import importlib

    from loopty import Schedule

    arena_mod = importlib.import_module("loopty.pipeline.arena")
    d = _check_dim(dim, context="make_tensor_apply_pipeline dim")
    stages = []
    for s in range(d):
        knl = _make_stage_kernel(
            d, s, dtype=dtype, name=f"{name_prefix}_{d}d_stage{s}"
        )
        src_buf = "x" if s == 0 else f"t{s - 1}"
        dst_buf = "y" if s == d - 1 else f"t{s}"
        stages.append(
            arena_mod.Stage(
                Schedule(knl, target=target),
                {"F": f"F{s}", "src": src_buf, "dst": dst_buf},
                name=f"contract_axis_{s}",
            )
        )
    pipe = arena_mod.Pipeline(
        f"{name_prefix}_{d}d",
        stages,
        inputs=(*(f"F{a}" for a in range(d)), "x"),
        outputs=("y",),
    )
    return Schedule._from_internal_pipeline(pipe, target=target)


@functools.lru_cache(maxsize=32)
def _cached_compiled_tensor_apply(dim: int, dtype_key: Any) -> Any:
    from loopty import Schedule

    knl = make_tensor_apply_kernel(dim, dtype=dtype_key)
    return Schedule(knl, target="c").compiled()


def tensor_apply(
    dim: int,
    factors: Any,
    x: Any = None,
    *,
    backend: str = "c",
    dtype: Any = None,
    out: Any = None,
) -> Any:
    """Apply separable Kronecker operator ``(F_0 ⊗ F_1 ⊗ ... ⊗ F_{d-1}) x``.

    Parameters
    ----------
    dim:
        Tensor dimension ``>= 1``.
    factors:
        Sequence of ``dim`` 2D matrices ``(F_0, ..., F_{d-1})`` with
        ``F_a.shape == (M_a, N_a)``, or a single 2D matrix broadcast across
        all ``dim`` axes (isotropic ``F^{\\otimes d}``).
    x:
        Optional input array of shape ``(N_0, ..., N_{d-1})`` (or flat 1D of
        length ``prod(N_a)``). If omitted, returns a bound callable
        ``apply(x, out=None)``.
    backend:
        ``"c"`` (default, verified compiled Native C kernel) or ``"native"``
        (direct Python/NumPy reference kernel).
    dtype:
        Optional Loopty kernel dtype (defaults to ``Real`` / FP64 when ``x``
        is FP64, or matching input float dtype).
    out:
        Optional pre-allocated output array of shape ``(M_0, ..., M_{d-1})``.
    """
    import numpy as np

    d = _check_dim(dim, context="tensor_apply dim")
    if backend not in ("c", "native"):
        raise ValueError(f"backend must be 'c' or 'native', got {backend!r}")

    if isinstance(factors, np.ndarray) and factors.ndim == 2:
        factor_list = [np.ascontiguousarray(factors)] * d
    else:
        factor_list = [np.ascontiguousarray(np.asarray(f)) for f in factors]
    if len(factor_list) != d:
        raise ValueError(
            f"tensor_apply(dim={d}) expects {d} factor matrices, "
            f"got {len(factor_list)}"
        )
    for axis, mat in enumerate(factor_list):
        if mat.ndim != 2:
            raise ValueError(
                f"factor F{axis} must be 2D, got shape {mat.shape}"
            )

    in_shape = tuple(int(f.shape[1]) for f in factor_list)
    out_shape = tuple(int(f.shape[0]) for f in factor_list)

    def _run(x_arr: Any, out_arr: Any = None) -> Any:
        x_np = np.asarray(x_arr)
        flat_input = x_np.ndim == 1 and d > 1
        if flat_input:
            if x_np.size != math.prod(in_shape):
                raise ValueError(
                    f"flat input size {x_np.size} does not match expected "
                    f"shape {in_shape} (size {math.prod(in_shape)})"
                )
            x_nd = np.ascontiguousarray(x_np.reshape(in_shape))
        else:
            if x_np.shape != in_shape:
                raise ValueError(
                    f"input shape {x_np.shape} does not match factor input "
                    f"extents {in_shape}"
                )
            x_nd = np.ascontiguousarray(x_np)

        target_np_dtype = np.result_type(
            *(f.dtype for f in factor_list), x_nd.dtype, np.float64
        )
        if dtype is not None and isinstance(dtype, type) and issubclass(
            dtype, np.generic
        ):
            target_np_dtype = np.dtype(dtype)
        elif x_nd.dtype == np.float32 and all(
            f.dtype == np.float32 for f in factor_list
        ):
            target_np_dtype = np.dtype(np.float32)

        f_cast = [
            np.ascontiguousarray(f, dtype=target_np_dtype) for f in factor_list
        ]
        x_cast = np.ascontiguousarray(x_nd, dtype=target_np_dtype)

        if out_arr is None:
            y_nd = np.empty(out_shape, dtype=target_np_dtype)
        else:
            if flat_input and out_arr.ndim == 1:
                y_nd = out_arr.reshape(out_shape)
            else:
                y_nd = out_arr
            if y_nd.shape != out_shape:
                raise ValueError(
                    f"out shape {y_nd.shape} does not match expected {out_shape}"
                )

        knl_dtype = (
            dtype
            if dtype is not None
            else (np.float32 if target_np_dtype == np.float32 else None)
        )
        kwargs: dict[str, Any] = {f"F{a}": f_cast[a] for a in range(d)}
        kwargs["x"] = x_cast
        kwargs["y"] = y_nd

        if backend == "c":
            compiled = _cached_compiled_tensor_apply(d, knl_dtype)
            compiled(**kwargs)
        else:
            knl = make_tensor_apply_kernel(d, dtype=knl_dtype)
            knl(**kwargs)

        return y_nd.reshape(-1) if flat_input else y_nd

    if x is None:
        return _run
    return _run(x, out)


# ---------------------------------------------------------------------------
# 3. B_d (2^d-orthant) Walsh-Hadamard Parity Butterfly
# ---------------------------------------------------------------------------


def _build_hypercube_butterfly_source(
    dim: int,
    fn_name: str,
    dtype_expr: str,
    *,
    batched: bool,
) -> str:
    """Generate zero-branch ``d``-stage Walsh--Hadamard butterfly ``@kernel``.

    Emits exact ``d * 2**d`` additions/subtractions and ``0`` multiplications,
    using :func:`loopty.let` SSA bindings so every intermediate stage stays
    in scalar registers with zero expression blowup.
    """
    n_orth = 1 << dim
    lines: list[str] = ["from __future__ import annotations", ""]
    lines.append("@kernel")
    if batched:
        lines.append(
            f"def {fn_name}("
            f"x: Arr[Fin[N], Fin[{n_orth}], {dtype_expr}], "
            f"y: Arr[Fin[N], Fin[{n_orth}], {dtype_expr}]):"
        )
        lines.append("    for idx in y.dom:")
        indent = "        "
        cur = [f"x[idx, {k}]" for k in range(n_orth)]
        out_lhs = [f"y[idx, {k}]" for k in range(n_orth)]
    else:
        lines.append(
            f"def {fn_name}("
            f"x: Arr[Fin[{n_orth}], {dtype_expr}], "
            f"y: Arr[Fin[{n_orth}], {dtype_expr}]):"
        )
        indent = "    "
        cur = [f"x[{k}]" for k in range(n_orth)]
        out_lhs = [f"y[{k}]" for k in range(n_orth)]

    for stage in range(dim):
        bit = 1 << stage
        is_last = stage == dim - 1
        nxt = [""] * n_orth
        for k in range(n_orth):
            if (k & bit) == 0:
                hi = k | bit
                a = cur[k]
                b = cur[hi]
                if is_last:
                    lines.append(f"{indent}{out_lhs[k]} = {a} + {b}")
                    lines.append(f"{indent}{out_lhs[hi]} = {a} - {b}")
                else:
                    v_lo = f"s{stage}_{k}"
                    v_hi = f"s{stage}_{hi}"
                    lines.append(f"{indent}{v_lo} = let({a} + {b})")
                    lines.append(f"{indent}{v_hi} = let({a} - {b})")
                    nxt[k] = v_lo
                    nxt[hi] = v_hi
        cur = nxt

    return "\n".join(lines) + "\n"


@functools.lru_cache(maxsize=64)
def _cached_hypercube_butterfly_kernel(
    dim: int, batched: bool, dtype_key: Any, name: str
) -> Any:
    from loopty import Arr, Fin, kernel, let

    dtype_expr, extra_ns = _resolve_dtype_binding(dtype_key)
    source = _build_hypercube_butterfly_source(
        dim, name, dtype_expr, batched=batched
    )
    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "kernel": kernel,
        "let": let,
        **extra_ns,
    }
    tag = f"butterfly_{dim}d_{'batched' if batched else 'single'}"
    return _register_and_exec_kernel(source, name, ns, tag=tag)


def make_hypercube_butterfly_kernel(
    dim: int,
    *,
    batched: bool = False,
    dtype: Any = None,
    name: str | None = None,
) -> Any:
    """Return a verified, ``Real``-polymorphic Loopty ``@kernel`` for the
    ``B_d`` (``2**d``-orthant) Walsh--Hadamard parity butterfly.

    Performs exactly ``dim * 2**dim`` additions/subtractions and ``0``
    multiplications, satisfying ``H_d^2 = 2**dim * I``.
    """
    d = _check_dim(dim, context="make_hypercube_butterfly_kernel dim")
    suffix = "_batched" if batched else ""
    fn_name = name or f"hypercube_butterfly_{d}d{suffix}"
    if not fn_name.isidentifier():
        raise ValueError(f"kernel name must be a valid identifier, got {fn_name!r}")
    return _cached_hypercube_butterfly_kernel(d, batched, dtype, fn_name)


@functools.lru_cache(maxsize=64)
def _cached_compiled_butterfly(dim: int, batched: bool, dtype_key: Any) -> Any:
    from loopty import Schedule

    knl = make_hypercube_butterfly_kernel(dim, batched=batched, dtype=dtype_key)
    return Schedule(knl, target="c").compiled()


@dataclass(frozen=True)
class HypercubeButterfly:
    """``B_d`` (``2**d``-orthant) Walsh--Hadamard symmetry butterfly.

    Attributes
    ----------
    dim:
        Spatial dimension ``d >= 1``.
    size:
        Number of orthants ``2**d``.
    symmetry_factor:
        Symmetry reduction factor ``2**d`` (2x in 1D, 4x in 2D, 8x in 3D).
    num_stages:
        Number of butterfly stages ``d``.
    add_count:
        Exact addition/subtraction count ``d * 2**d``.
    mul_count:
        Always ``0``.
    """

    dim: int

    def __post_init__(self) -> None:
        _check_dim(self.dim, context="HypercubeButterfly.dim")

    @property
    def size(self) -> int:
        return 1 << self.dim

    @property
    def symmetry_factor(self) -> int:
        return 1 << self.dim

    @property
    def num_stages(self) -> int:
        return self.dim

    @property
    def add_count(self) -> int:
        return self.dim * (1 << self.dim)

    @property
    def mul_count(self) -> int:
        return 0

    @property
    def parity_masks(self) -> tuple[int, ...]:
        """All ``2**d`` parity bitmasks ``0 .. 2**d - 1``."""
        return tuple(range(1 << self.dim))

    @property
    def orthant_signs(self) -> tuple[tuple[int, ...], ...]:
        """Coordinate sign tuples ``(s_0, ..., s_{d-1}) in {+1, -1}^d`` per orthant."""
        return tuple(
            tuple(-1 if (mask >> a) & 1 else 1 for a in range(self.dim))
            for mask in range(1 << self.dim)
        )

    def matrix(self) -> Any:
        """Return the exact ``2**d x 2**d`` Walsh--Hadamard matrix ``H_d``."""
        import numpy as np

        n = 1 << self.dim
        mat = np.empty((n, n), dtype=np.float64)
        for p in range(n):
            for o in range(n):
                mat[p, o] = -1.0 if (p & o).bit_count() & 1 else 1.0
        return mat

    def kernel(self, *, batched: bool = False, dtype: Any = None) -> Any:
        """Build the Loopty ``@kernel`` for this butterfly."""
        return make_hypercube_butterfly_kernel(
            self.dim, batched=batched, dtype=dtype
        )

    def apply(
        self,
        x: Any,
        *,
        inverse: bool = False,
        backend: str = "c",
        out: Any = None,
    ) -> Any:
        """Apply ``H_d`` (or ``H_d^{-1} = 2^{-d} H_d``) to a 1D or 2D array."""
        import numpy as np

        if backend not in ("c", "native"):
            raise ValueError(f"backend must be 'c' or 'native', got {backend!r}")
        arr = np.ascontiguousarray(np.asarray(x))
        n = 1 << self.dim
        if arr.ndim == 1:
            if arr.shape[0] != n:
                raise ValueError(f"expected length {n}, got {arr.shape}")
            batched = False
        elif arr.ndim == 2:
            if arr.shape[1] != n:
                raise ValueError(f"expected trailing dim {n}, got {arr.shape}")
            batched = True
        else:
            raise ValueError(f"expected 1D or 2D array, got shape {arr.shape}")

        np_dtype = (
            np.float32 if arr.dtype == np.float32 else np.float64
        )
        knl_dtype = np.float32 if np_dtype == np.float32 else None
        x_cast = np.ascontiguousarray(arr, dtype=np_dtype)
        y_out = (
            np.empty_like(x_cast)
            if out is None
            else out
        )
        if y_out.shape != x_cast.shape:
            raise ValueError(
                f"out shape {y_out.shape} does not match input {x_cast.shape}"
            )

        if backend == "c":
            compiled = _cached_compiled_butterfly(self.dim, batched, knl_dtype)
            compiled(x=x_cast, y=y_out)
        else:
            knl = self.kernel(batched=batched, dtype=knl_dtype)
            knl(x=x_cast, y=y_out)

        if inverse:
            y_out /= float(n)
        return y_out

    def __call__(
        self,
        x: Any,
        *,
        inverse: bool = False,
        backend: str = "c",
        out: Any = None,
    ) -> Any:
        return self.apply(x, inverse=inverse, backend=backend, out=out)


def hypercube_butterfly(
    dim: int,
    x: Any = None,
    *,
    inverse: bool = False,
    backend: str = "c",
    out: Any = None,
) -> Any:
    """Return a :class:`HypercubeButterfly` for ``dim``, or apply it to ``x``."""
    bf = HypercubeButterfly(_check_dim(dim, context="hypercube_butterfly dim"))
    if x is None:
        return bf
    return bf.apply(x, inverse=inverse, backend=backend, out=out)


# ---------------------------------------------------------------------------
# 4. MultiIndex(dim, order) and canonical 2d-cone List-2 cone_partition(dim)
# ---------------------------------------------------------------------------


def _enumerate_multi_indices(
    dim: int, order: int
) -> tuple[tuple[int, ...], ...]:
    """Enumerate all ``alpha in N_0^dim`` with ``sum(alpha) <= order``,
    ordered by ascending total degree ``|alpha|`` then lexicographically.
    """
    result: list[tuple[int, ...]] = []

    def _gen_degree(axis: int, rem: int, prefix: list[int]) -> None:
        if axis == dim - 1:
            result.append((*prefix, rem))
            return
        for k in range(rem + 1):
            prefix.append(k)
            _gen_degree(axis + 1, rem - k, prefix)
            prefix.pop()

    for deg in range(order + 1):
        _gen_degree(0, deg, [])
    return tuple(result)


class MultiIndex:
    """Dimension-generic total-degree Taylor multi-index basis ``|alpha| <= p``.

    Contains exactly ``C(order + dim, dim)`` multi-indices with O(1) lookup,
    exact ``2**dim``-orthant parity bitmasks, factorial / multinomial /
    binomial coefficients, and parity / degree groupings.
    """

    __slots__ = (
        "_dim",
        "_order",
        "_indices",
        "_index_map",
        "_parity_masks",
    )

    def __init__(self, dim: int, order: int) -> None:
        d = _check_dim(dim, context="MultiIndex.dim")
        if isinstance(order, bool) or not isinstance(order, int) or order < 0:
            raise ValueError(f"MultiIndex.order must be an int >= 0, got {order!r}")
        self._dim = d
        self._order = order
        self._indices = _enumerate_multi_indices(d, order)
        self._index_map: dict[tuple[int, ...], int] = {
            alpha: i for i, alpha in enumerate(self._indices)
        }
        self._parity_masks = tuple(
            self._compute_parity_mask(alpha) for alpha in self._indices
        )

    @staticmethod
    def _compute_parity_mask(alpha: Sequence[int]) -> int:
        mask = 0
        for axis, k in enumerate(alpha):
            if k & 1:
                mask |= 1 << axis
        return mask

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def order(self) -> int:
        return self._order

    @property
    def indices(self) -> tuple[tuple[int, ...], ...]:
        return self._indices

    @property
    def parity_masks(self) -> tuple[int, ...]:
        """Exact ``2**dim``-orthant parity bitmask for each multi-index."""
        return self._parity_masks

    def __len__(self) -> int:
        return len(self._indices)

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        return iter(self._indices)

    def __getitem__(self, idx: int) -> tuple[int, ...]:
        return self._indices[idx]

    def __contains__(self, alpha: object) -> bool:
        if not isinstance(alpha, tuple):
            return False
        return alpha in self._index_map

    def __repr__(self) -> str:
        return (
            f"MultiIndex(dim={self._dim}, order={self._order}, "
            f"size={len(self._indices)})"
        )

    def index_of(self, alpha: Sequence[int]) -> int:
        """Return canonical flat position of multi-index ``alpha``."""
        key = tuple(int(a) for a in alpha)
        if key not in self._index_map:
            raise KeyError(
                f"multi-index {key} not in MultiIndex(dim={self._dim}, "
                f"order={self._order})"
            )
        return self._index_map[key]

    def parity_mask(self, alpha: Sequence[int]) -> int:
        """Return exact ``2**dim``-orthant parity bitmask for ``alpha``."""
        if len(alpha) != self._dim:
            raise ValueError(
                f"expected length-{self._dim} multi-index, got {alpha!r}"
            )
        return self._compute_parity_mask(alpha)

    def by_parity(self) -> dict[int, tuple[tuple[int, ...], ...]]:
        """Partition all multi-indices into the ``2**dim`` parity classes."""
        buckets: dict[int, list[tuple[int, ...]]] = {
            mask: [] for mask in range(1 << self._dim)
        }
        for alpha, mask in zip(self._indices, self._parity_masks, strict=True):
            buckets[mask].append(alpha)
        return {mask: tuple(items) for mask, items in buckets.items()}

    def by_degree(self) -> dict[int, tuple[tuple[int, ...], ...]]:
        """Partition all multi-indices by total degree ``0 .. order``."""
        buckets: dict[int, list[tuple[int, ...]]] = {
            deg: [] for deg in range(self._order + 1)
        }
        for alpha in self._indices:
            buckets[sum(alpha)].append(alpha)
        return {deg: tuple(items) for deg, items in buckets.items()}

    @staticmethod
    def factorial(alpha: Sequence[int]) -> int:
        """Multi-index factorial ``alpha! = prod_a (alpha_a!)``."""
        return math.prod(math.factorial(int(k)) for k in alpha)

    @staticmethod
    def multinomial(alpha: Sequence[int]) -> int:
        """Multinomial coefficient ``|alpha|! / alpha!``."""
        total = sum(int(k) for k in alpha)
        return math.factorial(total) // MultiIndex.factorial(alpha)

    @staticmethod
    def binomial(alpha: Sequence[int], beta: Sequence[int]) -> int:
        """Multi-index binomial ``prod_a C(alpha_a, beta_a)``."""
        if len(alpha) != len(beta):
            raise ValueError("alpha and beta must have the same dimension")
        return math.prod(
            math.comb(int(a), int(b)) if 0 <= int(b) <= int(a) else 0
            for a, b in zip(alpha, beta, strict=True)
        )


@dataclass(frozen=True)
class Cone:
    """One directional cone ``(axis, sign)`` of a canonical ``2d``-cone partition."""

    axis: int
    sign: int
    name: str
    offsets: tuple[tuple[int, ...], ...]

    def __len__(self) -> int:
        return len(self.offsets)


@dataclass(frozen=True)
class ConePartition:
    """Canonical ``2*dim``-cone List-2 offset partition of
    ``[-outer..outer]^d \\ [-inner..inner]^d``.
    """

    dim: int
    outer_radius: int
    inner_radius: int
    cones: tuple[Cone, ...]

    @property
    def num_cones(self) -> int:
        return len(self.cones)

    @property
    def total_offsets(self) -> int:
        return sum(len(c) for c in self.cones)

    @property
    def all_offsets(self) -> tuple[tuple[int, ...], ...]:
        return tuple(off for c in self.cones for off in c.offsets)

    def cone_of(self, offset: Sequence[int]) -> Cone:
        """Return the unique :class:`Cone` containing ``offset``."""
        off = tuple(int(v) for v in offset)
        if len(off) != self.dim:
            raise ValueError(
                f"expected length-{self.dim} offset, got {off!r}"
            )
        max_abs = max(abs(v) for v in off)
        if not (self.inner_radius < max_abs <= self.outer_radius):
            raise ValueError(
                f"offset {off} lies outside the List-2 shell "
                f"[-{self.outer_radius}..{self.outer_radius}]^{self.dim} \\ "
                f"[-{self.inner_radius}..{self.inner_radius}]^{self.dim}"
            )
        for axis, v in enumerate(off):
            if abs(v) == max_abs:
                sign_idx = 1 if v > 0 else 0
                return self.cones[2 * axis + sign_idx]
        raise AssertionError("unreachable")

    def verify_exact_coverage(self) -> bool:
        """Verify disjointness, separation, and exact shell coverage."""
        expected_total = (2 * self.outer_radius + 1) ** self.dim - (
            2 * self.inner_radius + 1
        ) ** self.dim
        if len(self.cones) != 2 * self.dim:
            return False
        seen: set[tuple[int, ...]] = set()
        for cone in self.cones:
            for off in cone.offsets:
                if off in seen:
                    return False
                if cone.sign * off[cone.axis] <= self.inner_radius:
                    return False
                if max(abs(v) for v in off) > self.outer_radius:
                    return False
                seen.add(off)
        if len(seen) != expected_total:
            return False
        full_shell = {
            pt
            for pt in itertools.product(
                range(-self.outer_radius, self.outer_radius + 1),
                repeat=self.dim,
            )
            if max(abs(v) for v in pt) > self.inner_radius
        }
        return seen == full_shell


def _cone_label(dim: int, axis: int, sign: int) -> str:
    prefix = "+" if sign > 0 else "-"
    if dim <= 3:
        axis_name = ("x", "y", "z")[axis]
    else:
        axis_name = f"x{axis}"
    return f"{prefix}{axis_name}"


def cone_partition(
    dim: int,
    *,
    outer_radius: int = 3,
    inner_radius: int = 1,
) -> ConePartition:
    """Construct the canonical ``2*dim``-cone List-2 offset partition of
    ``[-outer_radius..outer_radius]^d \\ [-inner_radius..inner_radius]^d``.

    Defaults (``outer_radius=3, inner_radius=1``) give the exact FMM List-2
    well-separated interaction shell:

    - ``dim == 1``: 2 cones, ``4`` offsets (``7^1 - 3^1``)
    - ``dim == 2``: 4 cones, ``40`` offsets (``7^2 - 3^2``)
    - ``dim == 3``: 6 cones, ``316`` offsets (``7^3 - 3^3``)
    - ``dim == 4``: 8 cones, ``2320`` offsets (``7^4 - 3^4``)

    Each offset is assigned to the unique cone ``(axis, sign)`` whose
    coordinate ``axis`` is the smallest axis attaining ``max_a |delta_a|``,
    guaranteeing ``sign * delta[axis] >= inner_radius + 1`` and exact
    disjoint coverage.
    """
    d = _check_dim(dim, context="cone_partition dim")
    if (
        isinstance(outer_radius, bool)
        or not isinstance(outer_radius, int)
        or isinstance(inner_radius, bool)
        or not isinstance(inner_radius, int)
        or inner_radius < 0
        or outer_radius <= inner_radius
    ):
        raise ValueError(
            "require integer 0 <= inner_radius < outer_radius, got "
            f"inner_radius={inner_radius!r}, outer_radius={outer_radius!r}"
        )

    buckets: dict[tuple[int, int], list[tuple[int, ...]]] = {
        (axis, sign): [] for axis in range(d) for sign in (-1, 1)
    }
    for pt in itertools.product(
        range(-outer_radius, outer_radius + 1), repeat=d
    ):
        max_abs = max(abs(v) for v in pt)
        if max_abs <= inner_radius:
            continue
        for axis, v in enumerate(pt):
            if abs(v) == max_abs:
                sign = 1 if v > 0 else -1
                buckets[(axis, sign)].append(pt)
                break

    cones = tuple(
        Cone(
            axis=axis,
            sign=sign,
            name=_cone_label(d, axis, sign),
            offsets=tuple(buckets[(axis, sign)]),
        )
        for axis in range(d)
        for sign in (-1, 1)
    )
    return ConePartition(
        dim=d,
        outer_radius=outer_radius,
        inner_radius=inner_radius,
        cones=cones,
    )


DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "nd_domain": nd_domain,
    "nd_strides": nd_strides,
    "flat_to_multi": flat_to_multi,
    "multi_to_flat": multi_to_flat,
    "tensor_apply": tensor_apply,
    "make_tensor_apply_kernel": make_tensor_apply_kernel,
    "make_tensor_apply_pipeline": make_tensor_apply_pipeline,
    "hypercube_butterfly": hypercube_butterfly,
    "make_hypercube_butterfly_kernel": make_hypercube_butterfly_kernel,
    "multi_index": MultiIndex,
    "multi_fin": MultiFin,
    "cone_partition": cone_partition,
    "stencil_offsets": stencil_offsets,
    "unroll_dim": unroll_dim,
    "unroll_sum": unroll_sum,
    "unroll_prod": unroll_prod,
    "unroll_reduce": unroll_reduce,
    "unroll_axes": unroll_axes,
    "axis_offset": axis_offset,
    "nd_shift": nd_shift,
    "nd_in_bounds": nd_in_bounds,
    "nd_is_interior": nd_is_interior,
}
