"""Verified product-weight singular quadrature via backward-stable Legendre moments.

Constructs modified quadrature weights on ordinary ``N``-point Gauss-Legendre
nodes on ``[0, 1]`` for singular product factors ``x^alpha``, ``log(x)``, and
``x^alpha * log(x)`` (for ``alpha > -1``) using exact 2-term recurrences
directly in the shifted Legendre basis ``P_k(2 x - 1)``.

Unlike monomial-moment conversion (whose monomial-to-Legendre matrix condition
number grows as ``~5.83^N`` and loses all digits by ``N ~ 24``), the direct
Legendre-basis recurrences have zero subtractive cancellation and map through
the orthogonal discrete Legendre transform (``kappa_2 = 1``), achieving
machine-precision accuracy (``< 1e-13``) at ``N = 32`` and beyond.

Module import is strictly lazy and loads neither ``loopy`` nor ``islpy``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    legendre_weights_from_moments: Any
    weighted_quadrature: Any

__all__ = [
    "METHODS",
    "legendre_moments_log",
    "legendre_moments_power",
    "legendre_moments_power_log",
    "legendre_weights_from_moments",
    "make_legendre_weights_kernel",
    "make_quadrature_kernels",
    "make_weighted_quadrature_kernel",
    "register_methods",
    "shifted_legendre_table",
    "singular_quadrature",
    "singular_quadrature_rule",
    "weighted_quadrature",
]

_KERNEL_NAMES: frozenset[str] = frozenset(
    {"legendre_weights_from_moments", "weighted_quadrature"}
)


@lru_cache(maxsize=1)
def make_quadrature_kernels() -> dict[str, Any]:
    """Lazily define and cache the singular/weighted quadrature ``@kernel`` specs."""
    from loopty import Arr, Fin, Real, dims, kernel, reduce_sum

    m, n = dims("m n")

    @kernel
    def legendre_weights_from_moments(
        gl_w: Arr[Fin[n], Real],
        P: Arr[Fin[n], Fin[n], Real],
        moments: Arr[Fin[n], Real],
        weights: Arr[Fin[n], Real],
    ):
        """Map shifted Legendre moments to product-quadrature weights on GL nodes."""
        for j in weights.dom:
            weights[j] = gl_w[j] * reduce_sum(
                (2 * k + 1) * P[k, j] * moments[k] for k in Fin[n]
            )

    @kernel
    def weighted_quadrature(
        f: Arr[Fin[m], Fin[n], Real],
        weights: Arr[Fin[n], Real],
        out: Arr[Fin[m], Real],
    ):
        """Batched weighted quadrature ``out[b] = sum_j weights[j] * f[b, j]``."""
        for b in out.dom:
            out[b] = reduce_sum(weights[j] * f[b, j] for j in weights.dom)

    return {
        "legendre_weights_from_moments": legendre_weights_from_moments,
        "weighted_quadrature": weighted_quadrature,
    }


def make_legendre_weights_kernel() -> Any:
    """Return the cached declarative ``legendre_weights_from_moments`` ``@kernel``."""
    return make_quadrature_kernels()["legendre_weights_from_moments"]


def make_weighted_quadrature_kernel() -> Any:
    """Return the cached declarative ``weighted_quadrature`` ``@kernel``."""
    return make_quadrature_kernels()["weighted_quadrature"]


def _schedule_plain(factory: Any) -> Any:
    def _build(target: str = "c", **opts: Any) -> Any:
        from loopty import Schedule

        return Schedule(factory(), target=target, **opts)

    return _build


def _schedule_quad_bundle(target: str = "c", **opts: Any) -> dict[str, Any]:
    from loopty import Schedule

    return {
        name: Schedule(knl, target=target, **opts)
        for name, knl in make_quadrature_kernels().items()
    }


@lru_cache(maxsize=8)
def _compiled_quad_kernel(name: str, target: str = "c") -> Any:
    knl = make_quadrature_kernels()[name]
    if target == "native":
        return knl
    from loopty import Schedule

    return Schedule(knl, target=target).compile()


def _validate_n(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    return n


def _validate_alpha(alpha: float) -> float:
    a = float(alpha)
    if not (a > -1.0):
        raise ValueError(
            f"alpha must satisfy alpha > -1 for integrability on [0, 1], got {alpha!r}"
        )
    return a


def legendre_moments_power(n: int, alpha: float) -> Any:
    """Exact shifted Legendre moments ``m_k = int_0^1 x^alpha P_k(2x - 1) dx``.

    Uses the cancellation-free 2-term recurrence:
    ``m_0 = 1 / (alpha + 1)``,
    ``m_k = ((alpha - k + 1) / (alpha + k + 1)) * m_{k-1}``.
    """
    import numpy as np

    n_int = _validate_n(n)
    a = _validate_alpha(alpha)
    m = np.empty(n_int, dtype=np.float64)
    m[0] = 1.0 / (a + 1.0)
    for k in range(1, n_int):
        m[k] = ((a - k + 1.0) / (a + k + 1.0)) * m[k - 1]
    return m


def legendre_moments_log(n: int) -> Any:
    """Exact shifted Legendre moments ``m_k = int_0^1 log(x) P_k(2x - 1) dx``.

    Closed form: ``m_0 = -1``, ``m_k = (-1)^{k-1} / (k * (k + 1))`` for ``k >= 1``.
    """
    import numpy as np

    n_int = _validate_n(n)
    m = np.empty(n_int, dtype=np.float64)
    m[0] = -1.0
    sign = 1.0
    for k in range(1, n_int):
        m[k] = sign / (k * (k + 1.0))
        sign = -sign
    return m


def legendre_moments_power_log(n: int, alpha: float) -> Any:
    """Exact shifted Legendre moments ``m_k = int_0^1 x^alpha log(x) P_k(2x - 1) dx``.

    Computed by exact differentiation of the 2-term power-moment recurrence:
    ``I_0 = 1 / (alpha + 1)``, ``L_0 = -1 / (alpha + 1)^2``,
    ``L_k = r_k L_{k-1} + (2k / (alpha + k + 1)^2) I_{k-1}``,
    ``I_k = r_k I_{k-1}`` with ``r_k = (alpha - k + 1) / (alpha + k + 1)``.
    Smooth and cancellation-free for every ``alpha > -1`` including integers.
    """
    import numpy as np

    n_int = _validate_n(n)
    a = _validate_alpha(alpha)
    L = np.empty(n_int, dtype=np.float64)
    i_prev = 1.0 / (a + 1.0)
    l_prev = -1.0 / ((a + 1.0) ** 2)
    L[0] = l_prev
    for k in range(1, n_int):
        denom = a + k + 1.0
        ratio = (a - k + 1.0) / denom
        l_cur = ratio * l_prev + (2.0 * k / (denom * denom)) * i_prev
        i_cur = ratio * i_prev
        L[k] = l_cur
        i_prev = i_cur
        l_prev = l_cur
    return L


def shifted_legendre_table(nodes_01: Any, n: int) -> Any:
    """Evaluate ``P[k, j] = P_k(2 * nodes_01[j] - 1)`` for ``k in 0..n-1``."""
    import numpy as np

    x = np.asarray(nodes_01, dtype=np.float64)
    t = 2.0 * x - 1.0
    n_int = _validate_n(n)
    P = np.empty((n_int, x.shape[0]), dtype=np.float64)
    P[0, :] = 1.0
    if n_int > 1:
        P[1, :] = t
    for k in range(1, n_int - 1):
        P[k + 1, :] = ((2.0 * k + 1.0) * t * P[k, :] - k * P[k - 1, :]) / (k + 1.0)
    return np.ascontiguousarray(P, dtype=np.float64)


def singular_quadrature_rule(
    n: int,
    *,
    kind: str = "power",
    alpha: float = 0.0,
    target: str = "c",
) -> tuple[Any, Any]:
    """Return ``(nodes, weights)`` on ``[0, 1]`` for product singular quadrature.

    Parameters
    ----------
    n:
        Number of Gauss-Legendre nodes on ``[0, 1]``. Exact for smooth factors
        of degree ``<= n - 1`` (polynomials times the singular factor).
    kind:
        Singular weight family: ``"power"`` (``x^alpha``), ``"log"``
        (``log(x)``), or ``"power_log"`` (``x^alpha * log(x)``).
    alpha:
        Exponent for ``"power"`` and ``"power_log"`` (must satisfy ``alpha > -1``).
    target:
        Compilation target for ``legendre_weights_from_moments`` (default ``"c"``).
    """
    import numpy as np

    from loopty.methods.ode import gauss_legendre_nodes_weights

    n_int = _validate_n(n)
    t_nodes, gl_w_m11 = gauss_legendre_nodes_weights(n_int)
    nodes = np.ascontiguousarray(0.5 * (t_nodes + 1.0), dtype=np.float64)
    gl_w = np.ascontiguousarray(0.5 * gl_w_m11, dtype=np.float64)
    P = shifted_legendre_table(nodes, n_int)

    if kind == "power":
        moments = legendre_moments_power(n_int, alpha)
    elif kind == "log":
        moments = legendre_moments_log(n_int)
    elif kind == "power_log":
        moments = legendre_moments_power_log(n_int, alpha)
    else:
        raise ValueError(
            f"Unknown singular weight kind {kind!r}; "
            "expected 'power', 'log', or 'power_log'"
        )

    weights = np.zeros(n_int, dtype=np.float64)
    op = _compiled_quad_kernel("legendre_weights_from_moments", target)
    if target == "native":
        from loopty import Arr

        w_arr = Arr.from_numpy(weights)
        op(
            gl_w=Arr.from_numpy(gl_w),
            P=Arr.from_numpy(P),
            moments=Arr.from_numpy(moments),
            weights=w_arr,
        )
        weights = w_arr.numpy()
    else:
        op(gl_w=gl_w, P=P, moments=moments, weights=weights)
    return nodes, weights


def _run_weighted_quadrature(f: Any, weights: Any, *, target: str = "c") -> Any:
    import numpy as np

    f_arr = np.ascontiguousarray(f, dtype=np.float64)
    is_1d = f_arr.ndim == 1
    if is_1d:
        f_2d = f_arr[np.newaxis, :]
    elif f_arr.ndim == 2:
        f_2d = f_arr
    else:
        raise ValueError(
            f"weighted_quadrature expects a 1D or 2D array, got shape {f_arr.shape}"
        )
    w_arr = np.ascontiguousarray(weights, dtype=np.float64)
    out = np.zeros(f_2d.shape[0], dtype=np.float64)
    op = _compiled_quad_kernel("weighted_quadrature", target)
    if target == "native":
        from loopty import Arr

        out_arr = Arr.from_numpy(out)
        op(f=Arr.from_numpy(f_2d), weights=Arr.from_numpy(w_arr), out=out_arr)
        out = out_arr.numpy()
    else:
        op(f=f_2d, weights=w_arr, out=out)
    return float(out[0]) if is_1d else out


def _ref_weighted_quadrature(f: Any, weights: Any) -> Any:
    import numpy as np

    f_arr = np.asarray(f, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    if f_arr.ndim == 1:
        return float(np.dot(f_arr, w_arr))
    return f_arr @ w_arr


def singular_quadrature(
    f_vals: Any,
    *,
    kind: str = "power",
    alpha: float = 0.0,
    weights: Any | None = None,
    target: str = "c",
) -> Any:
    """Integrate smooth values ``f_vals`` against a singular weight on ``[0, 1]``.

    ``f_vals`` has shape ``(n,)`` or ``(m, n)`` evaluated at the ``n``-point
    Gauss-Legendre nodes on ``[0, 1]`` returned by :func:`singular_quadrature_rule`.
    """
    import numpy as np

    f_arr = np.asarray(f_vals, dtype=np.float64)
    n = f_arr.shape[-1]
    if weights is None:
        _, weights = singular_quadrature_rule(n, kind=kind, alpha=alpha, target=target)
    return _run_weighted_quadrature(f_arr, weights, target=target)


def _ref_singular_quadrature(
    f_vals: Any,
    *,
    kind: str = "power",
    alpha: float = 0.0,
    weights: Any | None = None,
) -> Any:
    import numpy as np

    from loopty.methods.ode import gauss_legendre_nodes_weights

    f_arr = np.asarray(f_vals, dtype=np.float64)
    n = f_arr.shape[-1]
    if weights is None:
        t_nodes, gl_w_m11 = gauss_legendre_nodes_weights(n)
        nodes = 0.5 * (t_nodes + 1.0)
        gl_w = 0.5 * gl_w_m11
        P = shifted_legendre_table(nodes, n)
        if kind == "power":
            moments = legendre_moments_power(n, alpha)
        elif kind == "log":
            moments = legendre_moments_log(n)
        elif kind == "power_log":
            moments = legendre_moments_power_log(n, alpha)
        else:
            raise ValueError(f"Unknown singular weight kind {kind!r}")
        k_scale = 2.0 * np.arange(n, dtype=np.float64) + 1.0
        weights = gl_w * ((k_scale * moments) @ P)
    return _ref_weighted_quadrature(f_arr, weights)


METHODS: dict[str, Method] = {
    "singular_quadrature": Method(
        name="singular_quadrature",
        domain="quadrature",
        summary=(
            "Product-weight singular quadrature for x^alpha, log(x), and "
            "x^alpha log(x) on [0, 1] via backward-stable Legendre moments."
        ),
        kernel=make_quadrature_kernels,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_exchange",
            preconditions=(
                "alpha > -1 for x^alpha and x^alpha log(x) weights on [0, 1]",
                "f_vals are evaluated at the n-point Gauss-Legendre nodes on [0, 1]",
            ),
            invariants=(
                "exact for int_0^1 w(x) p(x) dx for every polynomial p of degree < n",
                "orthogonal discrete Legendre map (kappa_2 = 1); stable to N = 32+",
            ),
        ),
        reference=_ref_singular_quadrature,
        schedule_builder=_schedule_quad_bundle,
        complexity="O(n^2) weight construction + O(2 m n) flops per evaluation batch",
        runner=singular_quadrature,
    ),
    "weighted_quadrature": Method(
        name="weighted_quadrature",
        domain="quadrature",
        summary="Compiled batched weighted quadrature dot product.",
        kernel=make_weighted_quadrature_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.distribute",
            preconditions=("f has shape (m, n) and weights has shape (n,)",),
            invariants=(
                "out[b] = sum_{j=0}^{n-1} weights[j] * f[b, j] for every b in Fin[m]",
            ),
        ),
        reference=_ref_weighted_quadrature,
        schedule_builder=_schedule_plain(make_weighted_quadrature_kernel),
        complexity="O(2 m n) flops, O(m n) bytes",
        runner=_run_weighted_quadrature,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all quadrature methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name in _KERNEL_NAMES:
        knl = make_quadrature_kernels()[name]
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
