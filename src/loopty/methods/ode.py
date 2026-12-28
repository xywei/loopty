"""Verified ODE time-stepping and Gauss-Legendre quadrature methods.

Provides ISL-verified (``0 REFUTED``) Loopty ``@kernel`` realizations of:

- :data:`rk4_step` & :func:`rk4_integrate`: classical 4th-order Runge-Kutta
- :data:`velocity_verlet_step` & :func:`velocity_verlet_integrate`: symplectic
  Hamiltonian Velocity Verlet integrator with bounded long-time energy error
- :data:`gauss_legendre_quad` & :func:`integrate_gauss_legendre`: batched
  high-order Gauss-Legendre quadrature

Module import is strictly lazy and loads neither ``loopy`` nor ``islpy``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    gauss_legendre_quad: Any
    rk4_stage_state: Any
    rk4_step: Any
    velocity_verlet_position: Any
    velocity_verlet_step: Any

__all__ = [
    "METHODS",
    "gauss_legendre_nodes_weights",
    "gauss_legendre_quad",
    "integrate_gauss_legendre",
    "make_gauss_legendre_quad_kernel",
    "make_ode_kernels",
    "make_rk4_stage_state_kernel",
    "make_rk4_step_kernel",
    "make_velocity_verlet_position_kernel",
    "make_velocity_verlet_step_kernel",
    "register_methods",
    "rk4_integrate",
    "rk4_stage_state",
    "rk4_step",
    "velocity_verlet_integrate",
    "velocity_verlet_position",
    "velocity_verlet_step",
]

_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "rk4_stage_state",
        "rk4_step",
        "velocity_verlet_position",
        "velocity_verlet_step",
        "gauss_legendre_quad",
    }
)


@lru_cache(maxsize=1)
def make_ode_kernels() -> dict[str, Any]:
    """Lazily define and cache the ODE and Gauss-Legendre ``@kernel`` specs."""
    from loopty import Arr, Fin, Real, dims, kernel, reduce_sum

    m, n, p = dims("m n p")

    @kernel
    def rk4_stage_state(
        y: Arr[Fin[n], Real],
        k: Arr[Fin[n], Real],
        alpha: Real,
        out: Arr[Fin[n], Real],
    ):
        """Intermediate RK4 stage state ``out[i] = y[i] + alpha * k[i]``."""
        for i in out.dom:
            out[i] = y[i] + alpha * k[i]

    @kernel
    def rk4_step(
        y: Arr[Fin[n], Real],
        k1: Arr[Fin[n], Real],
        k2: Arr[Fin[n], Real],
        k3: Arr[Fin[n], Real],
        k4: Arr[Fin[n], Real],
        dt: Real,
        y_next: Arr[Fin[n], Real],
    ):
        """Classical 4th-order Runge-Kutta state update."""
        for i in y_next.dom:
            y_next[i] = y[i] + (dt / 6.0) * (
                k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]
            )

    @kernel
    def velocity_verlet_position(
        q: Arr[Fin[n], Real],
        v: Arr[Fin[n], Real],
        a: Arr[Fin[n], Real],
        dt: Real,
        q_next: Arr[Fin[n], Real],
    ):
        """Velocity Verlet position drift ``q_next = q + dt*v + 0.5*dt^2*a``."""
        for i in q_next.dom:
            q_next[i] = q[i] + dt * v[i] + 0.5 * dt * dt * a[i]

    @kernel
    def velocity_verlet_step(
        q: Arr[Fin[n], Real],
        v: Arr[Fin[n], Real],
        a_old: Arr[Fin[n], Real],
        a_new: Arr[Fin[n], Real],
        dt: Real,
        q_next: Arr[Fin[n], Real],
        v_next: Arr[Fin[n], Real],
    ):
        """Symplectic Velocity Verlet full position and velocity update."""
        for i in q_next.dom:
            q_next[i] = q[i] + dt * v[i] + 0.5 * dt * dt * a_old[i]
            v_next[i] = v[i] + 0.5 * dt * (a_old[i] + a_new[i])

    @kernel
    def gauss_legendre_quad(
        f: Arr[Fin[m], Fin[p], Real],
        w: Arr[Fin[p], Real],
        scale: Arr[Fin[m], Real],
        out: Arr[Fin[m], Real],
    ):
        """Batched Gauss-Legendre quadrature over ``m`` panels of order ``p``."""
        for panel in out.dom:
            out[panel] = scale[panel] * reduce_sum(
                w[k] * f[panel, k] for k in w.dom
            )

    return {
        "rk4_stage_state": rk4_stage_state,
        "rk4_step": rk4_step,
        "velocity_verlet_position": velocity_verlet_position,
        "velocity_verlet_step": velocity_verlet_step,
        "gauss_legendre_quad": gauss_legendre_quad,
    }


def make_rk4_stage_state_kernel() -> Any:
    """Return the cached declarative ``rk4_stage_state`` ``@kernel``."""
    return make_ode_kernels()["rk4_stage_state"]


def make_rk4_step_kernel() -> Any:
    """Return the cached declarative ``rk4_step`` ``@kernel``."""
    return make_ode_kernels()["rk4_step"]


def make_velocity_verlet_position_kernel() -> Any:
    """Return the cached declarative ``velocity_verlet_position`` ``@kernel``."""
    return make_ode_kernels()["velocity_verlet_position"]


def make_velocity_verlet_step_kernel() -> Any:
    """Return the cached declarative ``velocity_verlet_step`` ``@kernel``."""
    return make_ode_kernels()["velocity_verlet_step"]


def make_gauss_legendre_quad_kernel() -> Any:
    """Return the cached declarative ``gauss_legendre_quad`` ``@kernel``."""
    return make_ode_kernels()["gauss_legendre_quad"]


def _schedule_plain(factory: Any) -> Any:
    def _build(target: str = "c", **opts: Any) -> Any:
        from loopty import Schedule

        return Schedule(factory(), target=target, **opts)

    return _build


@lru_cache(maxsize=16)
def _compiled_ode_kernel(name: str, target: str = "c") -> Any:
    knl = make_ode_kernels()[name]
    if target == "native":
        return knl
    from loopty import Schedule

    return Schedule(knl, target=target).compile()


def _run_rk4_step(
    y: Any,
    k1: Any,
    k2: Any,
    k3: Any,
    k4: Any,
    dt: float,
    *,
    target: str = "c",
) -> Any:
    import numpy as np

    y_a = np.ascontiguousarray(y, dtype=np.float64)
    k1_a = np.ascontiguousarray(k1, dtype=np.float64)
    k2_a = np.ascontiguousarray(k2, dtype=np.float64)
    k3_a = np.ascontiguousarray(k3, dtype=np.float64)
    k4_a = np.ascontiguousarray(k4, dtype=np.float64)
    out = np.zeros_like(y_a)
    op = _compiled_ode_kernel("rk4_step", target)
    if target == "native":
        from loopty import Arr

        out_arr = Arr.from_numpy(out)
        op(
            y=Arr.from_numpy(y_a),
            k1=Arr.from_numpy(k1_a),
            k2=Arr.from_numpy(k2_a),
            k3=Arr.from_numpy(k3_a),
            k4=Arr.from_numpy(k4_a),
            dt=float(dt),
            y_next=out_arr,
        )
        return out_arr.numpy()
    op(y=y_a, k1=k1_a, k2=k2_a, k3=k3_a, k4=k4_a, dt=float(dt), y_next=out)
    return out


def _ref_rk4_step(
    y: Any, k1: Any, k2: Any, k3: Any, k4: Any, dt: float
) -> Any:
    import numpy as np

    return np.asarray(y, dtype=np.float64) + (float(dt) / 6.0) * (
        np.asarray(k1, dtype=np.float64)
        + 2.0 * np.asarray(k2, dtype=np.float64)
        + 2.0 * np.asarray(k3, dtype=np.float64)
        + np.asarray(k4, dtype=np.float64)
    )


def rk4_integrate(
    rhs: Any,
    y0: Any,
    t0: float,
    t1: float,
    n_steps: int,
    *,
    target: str = "c",
) -> Any:
    """Integrate ``dy/dt = rhs(t, y)`` over ``[t0, t1]`` with compiled RK4 kernels."""
    import numpy as np

    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    y = np.ascontiguousarray(y0, dtype=np.float64).copy()
    dt = (float(t1) - float(t0)) / int(n_steps)
    stage_op = _compiled_ode_kernel("rk4_stage_state", target)
    step_op = _compiled_ode_kernel("rk4_step", target)
    tmp = np.empty_like(y)
    y_next = np.empty_like(y)

    def _stage(base: Any, slope: Any, alpha: float) -> Any:
        if target == "native":
            from loopty import Arr

            out_arr = Arr.from_numpy(tmp)
            stage_op(
                y=Arr.from_numpy(base),
                k=Arr.from_numpy(slope),
                alpha=float(alpha),
                out=out_arr,
            )
            return out_arr.numpy()
        stage_op(y=base, k=slope, alpha=float(alpha), out=tmp)
        return tmp.copy()

    t = float(t0)
    for _ in range(int(n_steps)):
        k1 = np.ascontiguousarray(rhs(t, y), dtype=np.float64)
        k2 = np.ascontiguousarray(
            rhs(t + 0.5 * dt, _stage(y, k1, 0.5 * dt)), dtype=np.float64
        )
        k3 = np.ascontiguousarray(
            rhs(t + 0.5 * dt, _stage(y, k2, 0.5 * dt)), dtype=np.float64
        )
        k4 = np.ascontiguousarray(
            rhs(t + dt, _stage(y, k3, dt)), dtype=np.float64
        )
        if target == "native":
            from loopty import Arr

            out_arr = Arr.from_numpy(y_next)
            step_op(
                y=Arr.from_numpy(y),
                k1=Arr.from_numpy(k1),
                k2=Arr.from_numpy(k2),
                k3=Arr.from_numpy(k3),
                k4=Arr.from_numpy(k4),
                dt=float(dt),
                y_next=out_arr,
            )
            y = out_arr.numpy()
        else:
            step_op(y=y, k1=k1, k2=k2, k3=k3, k4=k4, dt=float(dt), y_next=y_next)
            y, y_next = y_next, y
        t += dt
    return y


def _run_velocity_verlet_step(
    q: Any,
    v: Any,
    a_old: Any,
    a_new: Any,
    dt: float,
    *,
    target: str = "c",
) -> tuple[Any, Any]:
    import numpy as np

    q_a = np.ascontiguousarray(q, dtype=np.float64)
    v_a = np.ascontiguousarray(v, dtype=np.float64)
    ao_a = np.ascontiguousarray(a_old, dtype=np.float64)
    an_a = np.ascontiguousarray(a_new, dtype=np.float64)
    q_next = np.zeros_like(q_a)
    v_next = np.zeros_like(v_a)
    op = _compiled_ode_kernel("velocity_verlet_step", target)
    if target == "native":
        from loopty import Arr

        qn_arr = Arr.from_numpy(q_next)
        vn_arr = Arr.from_numpy(v_next)
        op(
            q=Arr.from_numpy(q_a),
            v=Arr.from_numpy(v_a),
            a_old=Arr.from_numpy(ao_a),
            a_new=Arr.from_numpy(an_a),
            dt=float(dt),
            q_next=qn_arr,
            v_next=vn_arr,
        )
        return qn_arr.numpy(), vn_arr.numpy()
    op(
        q=q_a,
        v=v_a,
        a_old=ao_a,
        a_new=an_a,
        dt=float(dt),
        q_next=q_next,
        v_next=v_next,
    )
    return q_next, v_next


def _ref_velocity_verlet_step(
    q: Any, v: Any, a_old: Any, a_new: Any, dt: float
) -> tuple[Any, Any]:
    import numpy as np

    dt_f = float(dt)
    q_a = np.asarray(q, dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64)
    ao_a = np.asarray(a_old, dtype=np.float64)
    an_a = np.asarray(a_new, dtype=np.float64)
    return (
        q_a + dt_f * v_a + 0.5 * dt_f * dt_f * ao_a,
        v_a + 0.5 * dt_f * (ao_a + an_a),
    )


def velocity_verlet_integrate(
    accel: Any,
    q0: Any,
    v0: Any,
    dt: float,
    n_steps: int,
    *,
    target: str = "c",
) -> tuple[Any, Any]:
    """Integrate ``q'' = accel(q)`` for ``n_steps`` symplectic Velocity Verlet steps."""
    import numpy as np

    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    q = np.ascontiguousarray(q0, dtype=np.float64).copy()
    v = np.ascontiguousarray(v0, dtype=np.float64).copy()
    a = np.ascontiguousarray(accel(q), dtype=np.float64)
    pos_op = _compiled_ode_kernel("velocity_verlet_position", target)
    step_op = _compiled_ode_kernel("velocity_verlet_step", target)
    q_next = np.empty_like(q)
    v_next = np.empty_like(v)
    dt_f = float(dt)

    for _ in range(int(n_steps)):
        if target == "native":
            from loopty import Arr

            qn_arr = Arr.from_numpy(q_next)
            pos_op(
                q=Arr.from_numpy(q),
                v=Arr.from_numpy(v),
                a=Arr.from_numpy(a),
                dt=dt_f,
                q_next=qn_arr,
            )
            q_trial = qn_arr.numpy()
            a_new = np.ascontiguousarray(accel(q_trial), dtype=np.float64)
            qn_arr2 = Arr.from_numpy(q_next)
            vn_arr = Arr.from_numpy(v_next)
            step_op(
                q=Arr.from_numpy(q),
                v=Arr.from_numpy(v),
                a_old=Arr.from_numpy(a),
                a_new=Arr.from_numpy(a_new),
                dt=dt_f,
                q_next=qn_arr2,
                v_next=vn_arr,
            )
            q = qn_arr2.numpy()
            v = vn_arr.numpy()
        else:
            pos_op(q=q, v=v, a=a, dt=dt_f, q_next=q_next)
            a_new = np.ascontiguousarray(accel(q_next), dtype=np.float64)
            step_op(
                q=q,
                v=v,
                a_old=a,
                a_new=a_new,
                dt=dt_f,
                q_next=q_next,
                v_next=v_next,
            )
            q, q_next = q_next, q
            v, v_next = v_next, v
        a = a_new
    return q, v


def gauss_legendre_nodes_weights(order: int) -> tuple[Any, Any]:
    """Compute ``order``-point Gauss-Legendre nodes and weights on ``[-1, 1]``.

    Uses the Golub-Welsch symmetric tridiagonal Jacobi matrix eigendecomposition.
    """
    import numpy as np

    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")
    if order == 1:
        return np.array([0.0], dtype=np.float64), np.array([2.0], dtype=np.float64)
    k = np.arange(1, order, dtype=np.float64)
    beta = k / np.sqrt(4.0 * k * k - 1.0)
    J = np.diag(beta, 1) + np.diag(beta, -1)
    nodes, vecs = np.linalg.eigh(J)
    weights = 2.0 * (vecs[0, :] ** 2)
    return (
        np.ascontiguousarray(nodes, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64),
    )


def _run_gauss_legendre_quad(
    f: Any, w: Any, scale: Any, *, target: str = "c"
) -> Any:
    import numpy as np

    f_arr = np.ascontiguousarray(f, dtype=np.float64)
    w_arr = np.ascontiguousarray(w, dtype=np.float64)
    s_arr = np.ascontiguousarray(scale, dtype=np.float64)
    out = np.zeros(f_arr.shape[0], dtype=np.float64)
    op = _compiled_ode_kernel("gauss_legendre_quad", target)
    if target == "native":
        from loopty import Arr

        out_arr = Arr.from_numpy(out)
        op(
            f=Arr.from_numpy(f_arr),
            w=Arr.from_numpy(w_arr),
            scale=Arr.from_numpy(s_arr),
            out=out_arr,
        )
        return out_arr.numpy()
    op(f=f_arr, w=w_arr, scale=s_arr, out=out)
    return out


def _ref_gauss_legendre_quad(f: Any, w: Any, scale: Any) -> Any:
    import numpy as np

    return np.asarray(scale, dtype=np.float64) * (
        np.asarray(f, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
    )


def integrate_gauss_legendre(
    func: Any,
    a: float,
    b: float,
    *,
    order: int = 16,
    n_panels: int = 1,
    target: str = "c",
) -> float:
    """Integrate ``func`` over ``[a, b]`` via composite Gauss-Legendre quadrature."""
    import numpy as np

    if n_panels < 1:
        raise ValueError(f"n_panels must be >= 1, got {n_panels}")
    nodes, weights = gauss_legendre_nodes_weights(order)
    edges = np.linspace(float(a), float(b), int(n_panels) + 1, dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    halves = 0.5 * (edges[1:] - edges[:-1])
    pts = mids[:, np.newaxis] + halves[:, np.newaxis] * nodes[np.newaxis, :]
    f_vals = np.ascontiguousarray(func(pts), dtype=np.float64)
    panel_integrals = _run_gauss_legendre_quad(f_vals, weights, halves, target=target)
    return float(np.sum(panel_integrals))


METHODS: dict[str, Method] = {
    "rk4_step": Method(
        name="rk4_step",
        domain="ode",
        summary="Classical 4th-order Runge-Kutta state update kernel and integrator.",
        kernel=make_rk4_step_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_of_sums",
            preconditions=(
                "y, k1, k2, k3, k4 share length n; dt is a finite real step size",
            ),
            invariants=(
                "y_next = y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)",
                "local truncation error O(dt^5), global error O(dt^4) on smooth RHS",
            ),
        ),
        reference=_ref_rk4_step,
        schedule_builder=_schedule_plain(make_rk4_step_kernel),
        complexity="O(7 n) flops per combine step, O(n) memory",
        runner=_run_rk4_step,
    ),
    "velocity_verlet_step": Method(
        name="velocity_verlet_step",
        domain="ode",
        summary=(
            "Symplectic 2nd-order Velocity Verlet step for separable Hamiltonians."
        ),
        kernel=make_velocity_verlet_step_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_of_sums",
            preconditions=(
                "q, v, a_old, a_new share length n; a = -grad V(q) is conservative",
            ),
            invariants=(
                "time-reversible and symplectic (phase-space volume preserving)",
                "2nd-order accurate with bounded oscillatory Hamiltonian energy error",
            ),
        ),
        reference=_ref_velocity_verlet_step,
        schedule_builder=_schedule_plain(make_velocity_verlet_step_kernel),
        complexity="O(7 n) flops per step, O(n) memory",
        runner=_run_velocity_verlet_step,
    ),
    "gauss_legendre_quad": Method(
        name="gauss_legendre_quad",
        domain="ode",
        summary="Batched high-order Gauss-Legendre quadrature kernel.",
        kernel=make_gauss_legendre_quad_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.distribute",
            preconditions=(
                "f has shape (m, p), w has shape (p,), scale has shape (m,)",
                "nodes and weights are p-point Gauss-Legendre on [-1, 1]",
            ),
            invariants=(
                "exact for all polynomials of degree <= 2p - 1 on every panel",
                "out[panel] = scale[panel] * sum_k w[k] * f[panel, k]",
            ),
        ),
        reference=_ref_gauss_legendre_quad,
        schedule_builder=_schedule_plain(make_gauss_legendre_quad_kernel),
        complexity="O(2 m p) flops, O(m p) bytes",
        runner=_run_gauss_legendre_quad,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all ODE and Gauss-Legendre methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name in _KERNEL_NAMES:
        knl = make_ode_kernels()[name]
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
