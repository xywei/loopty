"""Verified polynomial evaluation and special-function methods.

Provides declarative Loopty ``@kernel`` realizations of Horner's and Estrin's
polynomial evaluation schemes explicitly cross-linked to
``lanky.known.horner_rounding_bound`` and ``lanky.known.estrin_rounding_bound``,
plus clean catalogue wrappers for :mod:`loopty.stdlib.special`
(``exp1``, ``ein``, ``owens_t``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    ein: Any
    estrin: Any
    exp1: Any
    horner: Any
    owens_t: Any

__all__ = [
    "METHODS",
    "ein",
    "estrin",
    "exp1",
    "horner",
    "make_ein_kernel",
    "make_estrin_kernel",
    "make_exp1_kernel",
    "make_horner_kernel",
    "make_owens_t_kernel",
    "owens_t",
    "register_methods",
]


@lru_cache(maxsize=1)
def make_horner_kernel() -> Any:
    """Lazily define and cache the symbolic-degree ``horner`` ``@kernel``."""
    from loopty import Arr, Fin, Real, dims, kernel, local

    d, n = dims("d n")

    @kernel
    def horner(
        coeffs: Arr[Fin[d], Real],
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ):
        """Evaluate ``sum_{k=0}^{d-1} coeffs[k] * x[i]^k`` by Horner's rule."""
        for i in out.dom:
            acc = local(Fin[d], Real, init=None)
            for step in Fin[d]:
                if step == 0:
                    acc[0] = coeffs[d - 1]
                else:
                    acc[step] = acc[step - 1] * x[i] + coeffs[d - 1 - step]
            if d > 0:
                out[i] = acc[d - 1]
            else:
                out[i] = 0.0

    return horner


@lru_cache(maxsize=32)
def make_estrin_kernel(degree: int = 7) -> Any:
    """Build and cache an ILP-friendly binary-tree Estrin ``@kernel`` for ``degree``."""
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError(f"degree must be a non-negative integer, got {degree!r}")
    from loopty import Arr, Fin, Real, dims, kernel

    ncoeffs = degree + 1
    (n,) = dims("n")

    lines = [
        "@kernel",
        f"def estrin_deg{degree}(",
        f"    coeffs: Arr[Fin[{ncoeffs}], Real],",
        "    x: Arr[Fin[n], Real],",
        "    out: Arr[Fin[n], Real],",
        "):",
        "    for i in out.dom:",
    ]
    if ncoeffs == 1:
        lines.append("        out[i] = coeffs[0] + 0.0 * x[i]")
    else:
        lines.append("        p0 = x[i]")
        level_vars = [f"coeffs[{k}]" for k in range(ncoeffs)]
        level = 0
        while len(level_vars) > 1:
            pow_var = f"p{level}"
            if level > 0:
                lines.append(f"        {pow_var} = p{level - 1} * p{level - 1}")
            next_vars: list[str] = []
            for idx in range(0, len(level_vars), 2):
                if idx + 1 < len(level_vars):
                    vname = f"t_{level}_{idx // 2}"
                    lines.append(
                        f"        {vname} = {level_vars[idx]} + "
                        f"{level_vars[idx + 1]} * {pow_var}"
                    )
                    next_vars.append(vname)
                else:
                    next_vars.append(level_vars[idx])
            level_vars = next_vars
            level += 1
        lines.append(f"        out[i] = {level_vars[0]}")

    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "kernel": kernel,
        "n": n,
    }
    exec("\n".join(lines), ns)
    return ns[f"estrin_deg{degree}"]


@lru_cache(maxsize=1)
def make_exp1_kernel() -> Any:
    """Return a vectorized 1D ``@kernel`` wrapping ``loopty.stdlib.special.exp1``."""
    from loopty import Arr, Fin, Real, dims, kernel
    from loopty.stdlib.special import exp1 as _scalar_exp1

    (n,) = dims("n")

    @kernel
    def exp1_vec(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        for i in out.dom:
            out[i] = _scalar_exp1(x[i])

    return exp1_vec


@lru_cache(maxsize=1)
def make_ein_kernel() -> Any:
    """Return a vectorized 1D ``@kernel`` wrapping :func:`loopty.stdlib.special.ein`."""
    from loopty import Arr, Fin, Real, dims, kernel
    from loopty.stdlib.special import ein as _scalar_ein

    (n,) = dims("n")

    @kernel
    def ein_vec(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        for i in out.dom:
            out[i] = _scalar_ein(x[i])

    return ein_vec


@lru_cache(maxsize=1)
def make_owens_t_kernel() -> Any:
    """Return a vectorized 1D ``@kernel`` wrapping ``loopty.stdlib.special.owens_t``."""
    from loopty import Arr, Fin, Real, dims, kernel
    from loopty.stdlib.special import owens_t as _scalar_owens_t

    (n,) = dims("n")

    @kernel
    def owens_t_vec(
        h: Arr[Fin[n], Real],
        a: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in out.dom:
            out[i] = _scalar_owens_t(h[i], a[i])

    return owens_t_vec


def _schedule_horner(target: str = "c", **opts: Any) -> Any:
    from loopty import Schedule

    return Schedule(make_horner_kernel(), target=target, **opts)


def _schedule_estrin(target: str = "c", *, degree: int = 7, **opts: Any) -> Any:
    from loopty import Schedule

    return Schedule(make_estrin_kernel(degree), target=target, **opts)


def _schedule_vec(factory: Any) -> Any:
    def _build(target: str = "c", **opts: Any) -> Any:
        from loopty import Schedule

        return Schedule(factory(), target=target, **opts)

    return _build


@lru_cache(maxsize=32)
def _compiled_horner(target: str = "c") -> Any:
    return METHODS["horner"].compile(target=target)


@lru_cache(maxsize=32)
def _compiled_estrin(degree: int, target: str = "c") -> Any:
    from loopty import Schedule

    return Schedule(make_estrin_kernel(degree), target=target).compile()


@lru_cache(maxsize=8)
def _compiled_special_vec(name: str, target: str = "c") -> Any:
    return METHODS[name].compile(target=target)


def _run_horner(coeffs: Any, x: Any, *, target: str = "c") -> Any:
    import numpy as np

    c_arr = np.ascontiguousarray(coeffs, dtype=np.float64)
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr)
    _compiled_horner(target)(coeffs=c_arr, x=x_arr, out=out)
    return out


def _run_estrin(coeffs: Any, x: Any, *, target: str = "c") -> Any:
    import numpy as np

    c_arr = np.ascontiguousarray(coeffs, dtype=np.float64)
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    if c_arr.size == 0:
        return np.zeros_like(x_arr)
    out = np.zeros_like(x_arr)
    _compiled_estrin(int(c_arr.size - 1), target)(coeffs=c_arr, x=x_arr, out=out)
    return out


def _ref_poly(coeffs: Any, x: Any) -> Any:
    import numpy as np

    c_arr = np.asarray(coeffs, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    if c_arr.size == 0:
        return np.zeros_like(x_arr)
    return np.polyval(c_arr[::-1], x_arr)


def _run_exp1(x: Any, *, target: str = "c") -> Any:
    import numpy as np

    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr)
    _compiled_special_vec("exp1", target)(x=x_arr, out=out)
    return out


def _ref_exp1(x: Any) -> Any:
    import numpy as np

    from loopty.stdlib.special import exp1 as _scalar_exp1

    x_arr = np.asarray(x, dtype=np.float64)
    return np.array([float(_scalar_exp1(float(v))) for v in x_arr], dtype=np.float64)


def _run_ein(x: Any, *, target: str = "c") -> Any:
    import numpy as np

    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr)
    _compiled_special_vec("ein", target)(x=x_arr, out=out)
    return out


def _ref_ein(x: Any) -> Any:
    import numpy as np

    from loopty.stdlib.special import ein as _scalar_ein

    x_arr = np.asarray(x, dtype=np.float64)
    return np.array([float(_scalar_ein(float(v))) for v in x_arr], dtype=np.float64)


def _run_owens_t(h: Any, a: Any, *, target: str = "c") -> Any:
    import numpy as np

    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    a_arr = np.ascontiguousarray(a, dtype=np.float64)
    out = np.zeros_like(h_arr)
    _compiled_special_vec("owens_t", target)(h=h_arr, a=a_arr, out=out)
    return out


def _ref_owens_t(h: Any, a: Any) -> Any:
    import numpy as np

    from loopty.stdlib.special import owens_t as _scalar_owens_t

    h_arr = np.asarray(h, dtype=np.float64)
    a_arr = np.asarray(a, dtype=np.float64)
    return np.array(
        [
            float(_scalar_owens_t(float(hv), float(av)))
            for hv, av in zip(h_arr, a_arr, strict=True)
        ],
        dtype=np.float64,
    )


METHODS: dict[str, Method] = {
    "horner": Method(
        name="horner",
        domain="special",
        summary="Horner polynomial evaluation sum_{k=0}^{d-1} c_k x^k.",
        kernel=make_horner_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.horner_rounding_bound",
            lanky_fallbacks=("lanky.known.downward_recurrence_rounding",),
            preconditions=(
                "coeffs has ascending power order [c_0, c_1, ..., c_{d-1}]",
            ),
            invariants=(
                "evaluates p(x) with d - 1 fused multiply-adds per point",
                "backward error bounded by Higham gamma_{2(d-1)} * p_tilde(|x|)",
            ),
        ),
        reference=_ref_poly,
        schedule_builder=_schedule_horner,
        complexity="O(2 d n) flops, O(d + 2 n) bytes",
        runner=_run_horner,
    ),
    "estrin": Method(
        name="estrin",
        domain="special",
        summary="Estrin logarithmic-depth binary-tree polynomial evaluation.",
        kernel=make_estrin_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.estrin_rounding_bound",
            lanky_fallbacks=("lanky.known.downward_recurrence_rounding",),
            preconditions=("coeffs has ascending power order [c_0, c_1, ..., c_d]",),
            invariants=(
                "exact algebraic equivalence to Horner's rule over Real",
                "critical-path latency O(log2(d)) exposing FMA ILP",
            ),
        ),
        reference=_ref_poly,
        schedule_builder=_schedule_estrin,
        complexity="O(2 d n) flops, O(log2 d) latency depth",
        runner=_run_estrin,
    ),
    "exp1": Method(
        name="exp1",
        domain="special",
        summary="Exponential integral E_1(x) wrapped from loopty.stdlib.special.",
        kernel=make_exp1_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.rest_of_a_series",
            preconditions=("x[i] > 0 for every i in Fin[n]",),
            invariants=(
                "branchless fixed-depth rational/series approximation accurate to fp64",
            ),
        ),
        reference=_ref_exp1,
        schedule_builder=_schedule_vec(make_exp1_kernel),
        complexity="O(n) fixed-depth evaluations",
        runner=_run_exp1,
    ),
    "ein": Method(
        name="ein",
        domain="special",
        summary="Entire exponential integral Ein(x) = E_1(x) + gamma + log(x).",
        kernel=make_ein_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.rest_of_a_series",
            preconditions=("x[i] >= 0 for every i in Fin[n]",),
            invariants=(
                "entire at x = 0 with Ein(0) = 0",
                "branchless fixed-depth evaluation over loopty.math",
            ),
        ),
        reference=_ref_ein,
        schedule_builder=_schedule_vec(make_ein_kernel),
        complexity="O(n) fixed-depth evaluations",
        runner=_run_ein,
    ),
    "owens_t": Method(
        name="owens_t",
        domain="special",
        summary="Owen's T function T(h, a) via fixed-order Gauss-Legendre quadrature.",
        kernel=make_owens_t_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.triangle_inequality_for_sums",
            preconditions=("h and a are 1D real arrays of equal length n",),
            invariants=(
                "T(-h, a) = T(h, a) and T(h, -a) = -T(h, a)",
                "branchless fixed-depth quadrature over loopty.math",
            ),
        ),
        reference=_ref_owens_t,
        schedule_builder=_schedule_vec(make_owens_t_kernel),
        complexity="O(20 n) quadrature evaluations",
        runner=_run_owens_t,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all special-function and polynomial evaluation methods."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name == "horner":
        knl = make_horner_kernel()
        globals()[name] = knl
        return knl
    if name == "estrin":
        knl = make_estrin_kernel()
        globals()[name] = knl
        return knl
    if name in ("exp1", "ein", "owens_t"):
        from loopty.stdlib import special as _stdlib_special

        val = getattr(_stdlib_special, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
