"""Verified structured-grid stencil methods (1D 3-point & 2D 5-point Jacobi).

Both stencils ship with checked tiled C schedule presets verified by ISL.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    jacobi_2d: Any
    stencil_1d: Any

__all__ = [
    "METHODS",
    "jacobi_2d",
    "make_jacobi_2d_kernel",
    "make_stencil_1d_kernel",
    "register_methods",
    "stencil_1d",
]


@lru_cache(maxsize=1)
def _stencil_kernels() -> dict[str, Any]:
    """Lazily define and cache the 1D and 2D stencil ``@kernel`` specs."""
    from loopty import Arr, Fin, Real, dims, kernel

    m, n = dims("m n")

    @kernel
    def stencil_1d(
        u: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
        c_left: Real,
        c_center: Real,
        c_right: Real,
    ):
        """1D 3-point stencil with Dirichlet boundary preservation."""
        for i in out.dom:
            if i > 0 and i + 1 < out.dom.size:
                out[i] = c_left * u[i - 1] + c_center * u[i] + c_right * u[i + 1]
            else:
                out[i] = u[i]

    @kernel
    def jacobi_2d(
        u: Arr[Fin[m], Fin[n], Real],
        out: Arr[Fin[m], Fin[n], Real],
    ):
        """2D 5-point Jacobi smoothing sweep with Dirichlet boundaries."""
        for i, j in out.dom:
            if i > 0 and i + 1 < m and j > 0 and j + 1 < n:
                out[i, j] = 0.25 * (
                    u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1]
                )
            else:
                out[i, j] = u[i, j]

    return {"stencil_1d": stencil_1d, "jacobi_2d": jacobi_2d}


def make_stencil_1d_kernel() -> Any:
    """Return the cached declarative 3-point ``stencil_1d`` ``@kernel``."""
    return _stencil_kernels()["stencil_1d"]


def make_jacobi_2d_kernel() -> Any:
    """Return the cached declarative 5-point ``jacobi_2d`` ``@kernel``."""
    return _stencil_kernels()["jacobi_2d"]


def _schedule_stencil_1d(
    target: str = "c",
    *,
    tile_i: int = 8,
    **opts: Any,
) -> Any:
    from loopty import Schedule

    knl = make_stencil_1d_kernel()
    sched = Schedule(knl, target=target, **opts)
    if tile_i > 1:
        sched = sched.split(knl.i, tile_i)
    return sched


def _schedule_jacobi_2d(
    target: str = "c",
    *,
    tile_i: int = 8,
    tile_j: int = 8,
    **opts: Any,
) -> Any:
    from loopty import Schedule

    knl = make_jacobi_2d_kernel()
    sched = Schedule(knl, target=target, **opts)
    if tile_i > 1 and tile_j > 1:
        sched = sched.tile(knl.i, knl.j, tile_i, tile_j)
    return sched


@lru_cache(maxsize=8)
def _compiled_stencil(name: str, target: str = "c") -> Any:
    return METHODS[name].compile(target=target)


def _run_stencil_1d(
    u: Any,
    c_left: float = 0.25,
    c_center: float = 0.5,
    c_right: float = 0.25,
    *,
    target: str = "c",
) -> Any:
    import numpy as np

    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr)
    _compiled_stencil("stencil_1d", target)(
        u=u_arr,
        out=out,
        c_left=float(c_left),
        c_center=float(c_center),
        c_right=float(c_right),
    )
    return out


def _ref_stencil_1d(
    u: Any,
    c_left: float = 0.25,
    c_center: float = 0.5,
    c_right: float = 0.25,
) -> Any:
    import numpy as np

    u_arr = np.asarray(u, dtype=np.float64)
    out = u_arr.copy()
    if u_arr.shape[0] > 2:
        out[1:-1] = c_left * u_arr[:-2] + c_center * u_arr[1:-1] + c_right * u_arr[2:]
    return out


def _run_jacobi_2d(u: Any, *, target: str = "c") -> Any:
    import numpy as np

    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr)
    _compiled_stencil("jacobi_2d", target)(u=u_arr, out=out)
    return out


def _ref_jacobi_2d(u: Any) -> Any:
    import numpy as np

    u_arr = np.asarray(u, dtype=np.float64)
    out = u_arr.copy()
    if u_arr.shape[0] > 2 and u_arr.shape[1] > 2:
        out[1:-1, 1:-1] = 0.25 * (
            u_arr[:-2, 1:-1]
            + u_arr[2:, 1:-1]
            + u_arr[1:-1, :-2]
            + u_arr[1:-1, 2:]
        )
    return out


METHODS: dict[str, Method] = {
    "stencil_1d": Method(
        name="stencil_1d",
        domain="stencil",
        summary="1D 3-point weighted stencil with Dirichlet boundaries and tiling.",
        kernel=make_stencil_1d_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.hpc.tiled_remainder_coverage",
            lanky_fallbacks=("lanky.known.blocks_and_a_remainder",),
            preconditions=("u is a 1D array of length n",),
            invariants=(
                "interior: out[i] = c_left*u[i-1] + c_center*u[i] + c_right*u[i+1]",
                "boundary points i in {0, n - 1} are preserved verbatim",
            ),
        ),
        reference=_ref_stencil_1d,
        schedule_builder=_schedule_stencil_1d,
        complexity="O(5 n) flops, O(2 n) bytes",
        runner=_run_stencil_1d,
    ),
    "jacobi_2d": Method(
        name="jacobi_2d",
        domain="stencil",
        summary="2D 5-point Jacobi sweep with Dirichlet boundaries and 2D tiling.",
        kernel=make_jacobi_2d_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.hpc.tiled_remainder_coverage",
            lanky_fallbacks=("lanky.known.rows_covered_once",),
            preconditions=("u is a 2D grid of shape (m, n)",),
            invariants=(
                "interior cells average their 4 axial neighbours",
                "boundary cells are preserved verbatim",
                "out-of-place sweep has zero loop-carried dependences and tiles freely",
            ),
        ),
        reference=_ref_jacobi_2d,
        schedule_builder=_schedule_jacobi_2d,
        complexity="O(4 m n) flops, O(2 m n) bytes",
        runner=_run_jacobi_2d,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all stencil methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name in METHODS:
        knl = _stencil_kernels()[name]
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
