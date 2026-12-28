"""PDE classifier and radial Green's-function recurrence specification builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sympy as sp

from loopty.derive.pde_recurrence.operators import (
    PDEOperator,
    laplace_3d,
)


@dataclass(frozen=True)
class _RadialSpec:
    """Internal specification of a recognized radial Green's function PDE family."""

    kind: str
    dim: int
    elimination_order: int
    is_complex: bool
    param_names: tuple[str, ...]
    param_exprs: tuple[sp.Expr, ...]
    green_expr: sp.Expr
    aux_expr: sp.Expr | None
    recurrence_equations: tuple[sp.Eq, ...]
    kernel_source: str
    kernel_name: str
    ring_buffer_hint: dict[str, Any]


def _normalize_poly_by_leading(
    operator: PDEOperator,
) -> tuple[dict[tuple[int, ...], sp.Expr], int]:
    ax = operator.dim - 1
    lead = operator.leading_axis_term(ax)
    if lead is None:
        raise ValueError(
            f"operator {operator.name!r} has no leading pure derivative along "
            f"{operator.var_names[ax]}"
        )
    m, c_m = lead
    normed = {
        alpha: sp.simplify(coeff / c_m) for alpha, coeff in operator.coeffs.items()
    }
    return normed, m


def _classify_pde(
    operator: PDEOperator,
    green_function: str | sp.Expr | None = None,
) -> tuple[str, tuple[sp.Expr, ...]]:
    """Identify the canonical radial Green's function family and symbolic parameters."""
    normed, m = _normalize_poly_by_leading(operator)
    dim = operator.dim

    if green_function is not None and isinstance(green_function, str):
        gf_clean = green_function.replace(" ", "").lower()
        alias_map = {
            "1/r": "laplace_3d",
            "laplace_3d": "laplace_3d",
            "exp(-kappa*r)/r": "yukawa_3d",
            "yukawa_3d": "yukawa_3d",
            "exp(i*k*r)/r": "helmholtz_3d",
            "helmholtz_3d": "helmholtz_3d",
            "r": "biharmonic_3d",
            "biharmonic_3d": "biharmonic_3d",
            "exp(-kappa*r)": "screened_biharmonic_3d",
            "screened_biharmonic_3d": "screened_biharmonic_3d",
            "(1-exp(-kappa*r))/(kappa**2*r)": "modified_biharmonic_3d",
            "modified_biharmonic_3d": "modified_biharmonic_3d",
            "ln(r)": "laplace_2d",
            "log(r)": "laplace_2d",
            "laplace_2d": "laplace_2d",
            "h0(k*r)": "helmholtz_2d",
            "hankel1(0,k*r)": "helmholtz_2d",
            "helmholtz_2d": "helmholtz_2d",
        }
        if gf_clean in alias_map:
            kind = alias_map[gf_clean]
            params = operator.params
            if kind in (
                "yukawa_3d",
                "modified_biharmonic_3d",
                "screened_biharmonic_3d",
            ):
                p0 = params[0] if params else sp.Symbol("kappa", positive=True)
                return kind, (p0,)
            if kind in ("helmholtz_3d", "helmholtz_2d"):
                p0 = params[0] if params else sp.Symbol("k", positive=True)
                return kind, (p0,)
            return kind, ()

    # Structural match on normalized operator polynomial
    if dim == 3 and m == 2:
        lap3 = {
            (2, 0, 0): sp.Integer(1),
            (0, 2, 0): sp.Integer(1),
            (0, 0, 2): sp.Integer(1),
        }
        non_const = {a: c for a, c in normed.items() if a != (0, 0, 0)}
        if non_const == lap3:
            c0 = normed.get((0, 0, 0), sp.Integer(0))
            if c0 == 0:
                return "laplace_3d", ()
            if operator.green_kind == "yukawa_3d":
                kap = operator.params[0] if operator.params else sp.sqrt(-c0)
                return "yukawa_3d", (kap,)
            if operator.green_kind == "helmholtz_3d":
                kv = operator.params[0] if operator.params else sp.sqrt(c0)
                return "helmholtz_3d", (kv,)
            # Infer sign of c0: Delta - kappa^2 vs Delta + k^2
            if c0.is_negative or (c0.is_Mul and any(arg == -1 for arg in c0.args)):
                kap = sp.simplify(sp.sqrt(-c0))
                return "yukawa_3d", (kap,)
            kv = sp.simplify(sp.sqrt(c0))
            return "helmholtz_3d", (kv,)

    if dim == 3 and m == 4:
        bih3 = laplace_3d() ** 2
        if normed == dict(bih3.coeffs):
            return "biharmonic_3d", ()
        # Check Delta * (Delta - kappa^2) = Delta^2 - kappa^2 * Delta
        lap3_c = dict(laplace_3d().coeffs)
        rem = {
            a: sp.simplify(
                normed.get(a, sp.Integer(0)) - bih3.coeffs.get(a, sp.Integer(0))
            )
            for a in set(normed) | set(bih3.coeffs)
        }
        rem = {a: c for a, c in rem.items() if c != 0}
        if set(rem.keys()) == set(lap3_c.keys()):
            c_lap = rem[(2, 0, 0)]
            if all(sp.simplify(rem[a] - c_lap) == 0 for a in lap3_c):
                kap = (
                    operator.params[0]
                    if operator.params
                    else sp.simplify(sp.sqrt(-c_lap))
                )
                return "modified_biharmonic_3d", (kap,)
        # Check (Delta - kappa^2)^2 = Delta^2 - 2*kappa^2*Delta + kappa^4
        if set(rem.keys()) == set(lap3_c.keys()) | {(0, 0, 0)}:
            c_lap = rem[(2, 0, 0)]
            c0 = rem[(0, 0, 0)]
            if all(sp.simplify(rem[a] - c_lap) == 0 for a in lap3_c):
                if sp.simplify(c_lap**2 - 4 * c0) == 0:
                    kap = (
                        operator.params[0]
                        if operator.params
                        else sp.simplify(sp.sqrt(-c_lap / 2))
                    )
                    return "screened_biharmonic_3d", (kap,)

    if dim == 2 and m == 2:
        lap2 = {(2, 0): sp.Integer(1), (0, 2): sp.Integer(1)}
        non_const = {a: c for a, c in normed.items() if a != (0, 0)}
        if non_const == lap2:
            c0 = normed.get((0, 0), sp.Integer(0))
            if c0 == 0:
                return "laplace_2d", ()
            if operator.green_kind == "helmholtz_2d":
                kv = operator.params[0] if operator.params else sp.sqrt(c0)
                return "helmholtz_2d", (kv,)
            if not (
                c0.is_negative or (c0.is_Mul and any(arg == -1 for arg in c0.args))
            ):
                kv = sp.simplify(sp.sqrt(c0))
                return "helmholtz_2d", (kv,)

    raise ValueError(
        f"cannot derive closed-form radial Taylor recurrence for PDE {operator.name!r} "
        f"(dim={dim}, leading order={m}). Supported canonical families: "
        "3D Laplace (1/r), Yukawa (exp(-kappa*r)/r), Helmholtz (exp(i*k*r)/r), "
        "Biharmonic (r), Modified Biharmonic ((1-exp(-kappa*r))/(kappa^2*r)), "
        "Screened Biharmonic (exp(-kappa*r)), 2D Laplace (ln r), "
        "and 2D Helmholtz (H_0^(1)(k*r))."
    )


def _build_radial_spec(
    operator: PDEOperator,
    kind: str,
    param_exprs: tuple[sp.Expr, ...],
    kernel_name: str | None = None,
) -> _RadialSpec:
    """Build symbolic recurrence equations and Loopty ``@kernel`` source."""
    x, y, z = sp.symbols("x y z", real=True)
    n, a, b, c = sp.symbols("n a b c", integer=True, nonnegative=True)
    r3 = sp.sqrt(x**2 + y**2 + z**2)
    r2 = sp.sqrt(x**2 + y**2)
    D = sp.Function("D")
    E = sp.Function("E")

    kname = kernel_name or f"{kind}_taylor_recurrence"

    if kind == "laplace_3d":
        r2_expr = x**2 + y**2 + z**2
        eq = sp.Eq(
            n * r2_expr * D(a, b, c)
            + (2 * n - 1)
            * (x * D(a - 1, b, c) + y * D(a, b - 1, c) + z * D(a, b, c - 1))
            + (n - 1) * (D(a - 2, b, c) + D(a, b - 2, c) + D(a, b, c - 2)),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    z: Real,
    D: Arr[Fin[p + 1], Fin[p + 1], Fin[2], Real],
):
    buf: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    for n, a, c in buf.dom:
        buf[n, a, c] = 0.0
    inv_r2 = 1.0 / (x * x + y * y + z * z)
    buf[2, 2, 2] = sqrt(inv_r2)
    for n in Fin[p + 1]:
        if n >= 1:
            for c in Fin[2]:
                for a in Fin[p + 1]:
                    s1 = (
                        x * buf[n + 1, a + 1, c + 2]
                        + y * buf[n + 1, a + 2, c + 2]
                        + z * buf[n + 1, a + 2, c + 1]
                    )
                    s2 = (
                        buf[n, a, c + 2]
                        + buf[n, a + 2, c + 2]
                        + buf[n, a + 2, c]
                    )
                    buf[n + 2, a + 2, c + 2] = (
                        -((2.0 * n - 1.0) * s1 + (n - 1.0) * s2) * inv_r2 / n
                    )
    for n, a, c in D.dom:
        D[n, a, c] = buf[n + 2, a + 2, c + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=3,
            elimination_order=2,
            is_complex=False,
            param_names=(),
            param_exprs=(),
            green_expr=1 / r3,
            aux_expr=None,
            recurrence_equations=(eq,),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={"buffers": ("buf",), "axis": 0, "window": 3},
        )

    if kind == "biharmonic_3d":
        r2_expr = x**2 + y**2 + z**2
        eq = sp.Eq(
            n * r2_expr * D(a, b, c)
            + (2 * n - 3)
            * (x * D(a - 1, b, c) + y * D(a, b - 1, c) + z * D(a, b, c - 1))
            + (n - 3) * (D(a - 2, b, c) + D(a, b - 2, c) + D(a, b, c - 2)),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    z: Real,
    D: Arr[Fin[p + 1], Fin[p + 1], Fin[4], Real],
):
    buf: Arr[Fin[p + 3], Fin[p + 3], Fin[6], Real]
    for n, a, c in buf.dom:
        buf[n, a, c] = 0.0
    r2 = x * x + y * y + z * z
    inv_r2 = 1.0 / r2
    buf[2, 2, 2] = sqrt(r2)
    for n in Fin[p + 1]:
        if n >= 1:
            for c in Fin[4]:
                for a in Fin[p + 1]:
                    s1 = (
                        x * buf[n + 1, a + 1, c + 2]
                        + y * buf[n + 1, a + 2, c + 2]
                        + z * buf[n + 1, a + 2, c + 1]
                    )
                    s2 = (
                        buf[n, a, c + 2]
                        + buf[n, a + 2, c + 2]
                        + buf[n, a + 2, c]
                    )
                    buf[n + 2, a + 2, c + 2] = (
                        -((2.0 * n - 3.0) * s1 + (n - 3.0) * s2) * inv_r2 / n
                    )
    for n, a, c in D.dom:
        D[n, a, c] = buf[n + 2, a + 2, c + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=3,
            elimination_order=4,
            is_complex=False,
            param_names=(),
            param_exprs=(),
            green_expr=r3,
            aux_expr=None,
            recurrence_equations=(eq,),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={"buffers": ("buf",), "axis": 0, "window": 3},
        )

    if kind == "yukawa_3d":
        kap = param_exprs[0]
        pname = kap.name if isinstance(kap, sp.Symbol) else "kappa"
        r2_expr = x**2 + y**2 + z**2
        eq_e = sp.Eq(
            n * E(a, b, c)
            + kap
            * (
                x * D(a - 1, b, c)
                + y * D(a, b - 1, c)
                + z * D(a, b, c - 1)
                + D(a - 2, b, c)
                + D(a, b - 2, c)
                + D(a, b, c - 2)
            ),
            0,
        )
        eq_d = sp.Eq(
            n * r2_expr * D(a, b, c)
            + (2 * n - 1)
            * (x * D(a - 1, b, c) + y * D(a, b - 1, c) + z * D(a, b, c - 1))
            + (n - 1) * (D(a - 2, b, c) + D(a, b - 2, c) + D(a, b, c - 2))
            + kap
            * (
                x * E(a - 1, b, c)
                + y * E(a, b - 1, c)
                + z * E(a, b, c - 1)
                + E(a - 2, b, c)
                + E(a, b - 2, c)
                + E(a, b, c - 2)
            ),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    z: Real,
    {pname}: Real,
    D: Arr[Fin[p + 1], Fin[p + 1], Fin[2], Real],
):
    dbuf: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    ebuf: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    for n, a, c in dbuf.dom:
        dbuf[n, a, c] = 0.0
        ebuf[n, a, c] = 0.0
    r2 = x * x + y * y + z * z
    inv_r2 = 1.0 / r2
    r = sqrt(r2)
    e0 = exp(-{pname} * r)
    ebuf[2, 2, 2] = e0
    dbuf[2, 2, 2] = e0 / r
    for n in Fin[p + 1]:
        if n >= 1:
            for c in Fin[2]:
                for a in Fin[p + 1]:
                    sd1 = (
                        x * dbuf[n + 1, a + 1, c + 2]
                        + y * dbuf[n + 1, a + 2, c + 2]
                        + z * dbuf[n + 1, a + 2, c + 1]
                    )
                    sd2 = (
                        dbuf[n, a, c + 2]
                        + dbuf[n, a + 2, c + 2]
                        + dbuf[n, a + 2, c]
                    )
                    se = (
                        x * ebuf[n + 1, a + 1, c + 2]
                        + y * ebuf[n + 1, a + 2, c + 2]
                        + z * ebuf[n + 1, a + 2, c + 1]
                        + ebuf[n, a, c + 2]
                        + ebuf[n, a + 2, c + 2]
                        + ebuf[n, a + 2, c]
                    )
                    ebuf[n + 2, a + 2, c + 2] = -{pname} * (sd1 + sd2) / n
                    dbuf[n + 2, a + 2, c + 2] = (
                        -(
                            (2.0 * n - 1.0) * sd1
                            + (n - 1.0) * sd2
                            + {pname} * se
                        )
                        * inv_r2
                        / n
                    )
    for n, a, c in D.dom:
        D[n, a, c] = dbuf[n + 2, a + 2, c + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=3,
            elimination_order=2,
            is_complex=False,
            param_names=(pname,),
            param_exprs=(kap,),
            green_expr=sp.exp(-kap * r3) / r3,
            aux_expr=sp.exp(-kap * r3),
            recurrence_equations=(eq_e, eq_d),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={"buffers": ("dbuf", "ebuf"), "axis": 0, "window": 3},
        )

    if kind == "screened_biharmonic_3d":
        kap = param_exprs[0]
        pname = kap.name if isinstance(kap, sp.Symbol) else "kappa"
        r2_expr = x**2 + y**2 + z**2
        eq_e = sp.Eq(
            n * E(a, b, c)
            + kap
            * (
                x * D(a - 1, b, c)
                + y * D(a, b - 1, c)
                + z * D(a, b, c - 1)
                + D(a - 2, b, c)
                + D(a, b - 2, c)
                + D(a, b, c - 2)
            ),
            0,
        )
        eq_d = sp.Eq(
            n * r2_expr * D(a, b, c)
            + (2 * n - 1)
            * (x * D(a - 1, b, c) + y * D(a, b - 1, c) + z * D(a, b, c - 1))
            + (n - 1) * (D(a - 2, b, c) + D(a, b - 2, c) + D(a, b, c - 2))
            + kap
            * (
                x * E(a - 1, b, c)
                + y * E(a, b - 1, c)
                + z * E(a, b, c - 1)
                + E(a - 2, b, c)
                + E(a, b - 2, c)
                + E(a, b, c - 2)
            ),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    z: Real,
    {pname}: Real,
    D: Arr[Fin[p + 1], Fin[p + 1], Fin[4], Real],
):
    dbuf: Arr[Fin[p + 3], Fin[p + 3], Fin[6], Real]
    ebuf: Arr[Fin[p + 3], Fin[p + 3], Fin[6], Real]
    for n, a, c in dbuf.dom:
        dbuf[n, a, c] = 0.0
        ebuf[n, a, c] = 0.0
    r2 = x * x + y * y + z * z
    inv_r2 = 1.0 / r2
    r = sqrt(r2)
    e0 = exp(-{pname} * r)
    ebuf[2, 2, 2] = e0
    dbuf[2, 2, 2] = e0 / r
    for n in Fin[p + 1]:
        if n >= 1:
            for c in Fin[4]:
                for a in Fin[p + 1]:
                    sd1 = (
                        x * dbuf[n + 1, a + 1, c + 2]
                        + y * dbuf[n + 1, a + 2, c + 2]
                        + z * dbuf[n + 1, a + 2, c + 1]
                    )
                    sd2 = (
                        dbuf[n, a, c + 2]
                        + dbuf[n, a + 2, c + 2]
                        + dbuf[n, a + 2, c]
                    )
                    se = (
                        x * ebuf[n + 1, a + 1, c + 2]
                        + y * ebuf[n + 1, a + 2, c + 2]
                        + z * ebuf[n + 1, a + 2, c + 1]
                        + ebuf[n, a, c + 2]
                        + ebuf[n, a + 2, c + 2]
                        + ebuf[n, a + 2, c]
                    )
                    ebuf[n + 2, a + 2, c + 2] = -{pname} * (sd1 + sd2) / n
                    dbuf[n + 2, a + 2, c + 2] = (
                        -(
                            (2.0 * n - 1.0) * sd1
                            + (n - 1.0) * sd2
                            + {pname} * se
                        )
                        * inv_r2
                        / n
                    )
    for n, a, c in D.dom:
        D[n, a, c] = ebuf[n + 2, a + 2, c + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=3,
            elimination_order=4,
            is_complex=False,
            param_names=(pname,),
            param_exprs=(kap,),
            green_expr=sp.exp(-kap * r3),
            aux_expr=sp.exp(-kap * r3) / r3,
            recurrence_equations=(eq_e, eq_d),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={"buffers": ("dbuf", "ebuf"), "axis": 0, "window": 3},
        )

    if kind == "modified_biharmonic_3d":
        kap = param_exprs[0]
        pname = kap.name if isinstance(kap, sp.Symbol) else "kappa"
        r2_expr = x**2 + y**2 + z**2
        H = sp.Function("H")
        eq_e = sp.Eq(
            n * E(a, b, c)
            + kap
            * (
                x * D(a - 1, b, c)
                + y * D(a, b - 1, c)
                + z * D(a, b, c - 1)
                + D(a - 2, b, c)
                + D(a, b - 2, c)
                + D(a, b, c - 2)
            ),
            0,
        )
        eq_h = sp.Eq(
            n * r2_expr * H(a, b, c)
            + (2 * n - 1)
            * (x * H(a - 1, b, c) + y * H(a, b - 1, c) + z * H(a, b, c - 1))
            + (n - 1) * (H(a - 2, b, c) + H(a, b - 2, c) + H(a, b, c - 2))
            - (1 / kap)
            * (
                x * E(a - 1, b, c)
                + y * E(a, b - 1, c)
                + z * E(a, b, c - 1)
                + E(a - 2, b, c)
                + E(a, b - 2, c)
                + E(a, b, c - 2)
            ),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    z: Real,
    {pname}: Real,
    D: Arr[Fin[p + 1], Fin[p + 1], Fin[4], Real],
):
    hbuf: Arr[Fin[p + 3], Fin[p + 3], Fin[6], Real]
    ybuf: Arr[Fin[p + 3], Fin[p + 3], Fin[6], Real]
    ebuf: Arr[Fin[p + 3], Fin[p + 3], Fin[6], Real]
    for n, a, c in hbuf.dom:
        hbuf[n, a, c] = 0.0
        ybuf[n, a, c] = 0.0
        ebuf[n, a, c] = 0.0
    r2 = x * x + y * y + z * z
    inv_r2 = 1.0 / r2
    r = sqrt(r2)
    inv_kap = 1.0 / {pname}
    e0 = exp(-{pname} * r)
    ebuf[2, 2, 2] = e0
    ybuf[2, 2, 2] = e0 / r
    hbuf[2, 2, 2] = -expm1(-{pname} * r) * inv_kap * inv_kap / r
    for n in Fin[p + 1]:
        if n >= 1:
            for c in Fin[4]:
                for a in Fin[p + 1]:
                    sy1 = (
                        x * ybuf[n + 1, a + 1, c + 2]
                        + y * ybuf[n + 1, a + 2, c + 2]
                        + z * ybuf[n + 1, a + 2, c + 1]
                    )
                    sy2 = (
                        ybuf[n, a, c + 2]
                        + ybuf[n, a + 2, c + 2]
                        + ybuf[n, a + 2, c]
                    )
                    se = (
                        x * ebuf[n + 1, a + 1, c + 2]
                        + y * ebuf[n + 1, a + 2, c + 2]
                        + z * ebuf[n + 1, a + 2, c + 1]
                        + ebuf[n, a, c + 2]
                        + ebuf[n, a + 2, c + 2]
                        + ebuf[n, a + 2, c]
                    )
                    sh1 = (
                        x * hbuf[n + 1, a + 1, c + 2]
                        + y * hbuf[n + 1, a + 2, c + 2]
                        + z * hbuf[n + 1, a + 2, c + 1]
                    )
                    sh2 = (
                        hbuf[n, a, c + 2]
                        + hbuf[n, a + 2, c + 2]
                        + hbuf[n, a + 2, c]
                    )
                    ebuf[n + 2, a + 2, c + 2] = -{pname} * (sy1 + sy2) / n
                    ybuf[n + 2, a + 2, c + 2] = (
                        -((2.0 * n - 1.0) * sy1 + (n - 1.0) * sy2 + {pname} * se)
                        * inv_r2
                        / n
                    )
                    hbuf[n + 2, a + 2, c + 2] = (
                        -((2.0 * n - 1.0) * sh1 + (n - 1.0) * sh2 - inv_kap * se)
                        * inv_r2
                        / n
                    )
    for n, a, c in D.dom:
        D[n, a, c] = hbuf[n + 2, a + 2, c + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=3,
            elimination_order=4,
            is_complex=False,
            param_names=(pname,),
            param_exprs=(kap,),
            green_expr=(1 - sp.exp(-kap * r3)) / (kap**2 * r3),
            aux_expr=sp.exp(-kap * r3),
            recurrence_equations=(eq_e, eq_h),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={
                "buffers": ("hbuf", "ybuf", "ebuf"),
                "axis": 0,
                "window": 3,
            },
        )

    if kind == "helmholtz_3d":
        kv = param_exprs[0]
        pname = kv.name if isinstance(kv, sp.Symbol) else "k"
        r2_expr = x**2 + y**2 + z**2
        lam = -sp.I * kv
        eq_e = sp.Eq(
            n * E(a, b, c)
            + lam
            * (
                x * D(a - 1, b, c)
                + y * D(a, b - 1, c)
                + z * D(a, b, c - 1)
                + D(a - 2, b, c)
                + D(a, b - 2, c)
                + D(a, b, c - 2)
            ),
            0,
        )
        eq_d = sp.Eq(
            n * r2_expr * D(a, b, c)
            + (2 * n - 1)
            * (x * D(a - 1, b, c) + y * D(a, b - 1, c) + z * D(a, b, c - 1))
            + (n - 1) * (D(a - 2, b, c) + D(a, b - 2, c) + D(a, b, c - 2))
            + lam
            * (
                x * E(a - 1, b, c)
                + y * E(a, b - 1, c)
                + z * E(a, b, c - 1)
                + E(a - 2, b, c)
                + E(a, b - 2, c)
                + E(a, b, c - 2)
            ),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    z: Real,
    {pname}: Real,
    D_re: Arr[Fin[p + 1], Fin[p + 1], Fin[2], Real],
    D_im: Arr[Fin[p + 1], Fin[p + 1], Fin[2], Real],
):
    dr: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    di: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    er: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    ei: Arr[Fin[p + 3], Fin[p + 3], Fin[4], Real]
    for n, a, c in dr.dom:
        dr[n, a, c] = 0.0
        di[n, a, c] = 0.0
        er[n, a, c] = 0.0
        ei[n, a, c] = 0.0
    r2 = x * x + y * y + z * z
    inv_r2 = 1.0 / r2
    r = sqrt(r2)
    inv_r = 1.0 / r
    er[2, 2, 2] = cos({pname} * r)
    ei[2, 2, 2] = sin({pname} * r)
    dr[2, 2, 2] = er[2, 2, 2] * inv_r
    di[2, 2, 2] = ei[2, 2, 2] * inv_r
    for n in Fin[p + 1]:
        if n >= 1:
            for c in Fin[2]:
                for a in Fin[p + 1]:
                    sr1 = (
                        x * dr[n + 1, a + 1, c + 2]
                        + y * dr[n + 1, a + 2, c + 2]
                        + z * dr[n + 1, a + 2, c + 1]
                    )
                    sr2 = dr[n, a, c + 2] + dr[n, a + 2, c + 2] + dr[n, a + 2, c]
                    si1 = (
                        x * di[n + 1, a + 1, c + 2]
                        + y * di[n + 1, a + 2, c + 2]
                        + z * di[n + 1, a + 2, c + 1]
                    )
                    si2 = di[n, a, c + 2] + di[n, a + 2, c + 2] + di[n, a + 2, c]
                    er[n + 2, a + 2, c + 2] = -{pname} * (si1 + si2) / n
                    ei[n + 2, a + 2, c + 2] = {pname} * (sr1 + sr2) / n
                    ter = (
                        x * er[n + 1, a + 1, c + 2]
                        + y * er[n + 1, a + 2, c + 2]
                        + z * er[n + 1, a + 2, c + 1]
                        + er[n, a, c + 2]
                        + er[n, a + 2, c + 2]
                        + er[n, a + 2, c]
                    )
                    tei = (
                        x * ei[n + 1, a + 1, c + 2]
                        + y * ei[n + 1, a + 2, c + 2]
                        + z * ei[n + 1, a + 2, c + 1]
                        + ei[n, a, c + 2]
                        + ei[n, a + 2, c + 2]
                        + ei[n, a + 2, c]
                    )
                    dr[n + 2, a + 2, c + 2] = (
                        -((2.0 * n - 1.0) * sr1 + (n - 1.0) * sr2 + {pname} * tei)
                        * inv_r2
                        / n
                    )
                    di[n + 2, a + 2, c + 2] = (
                        -((2.0 * n - 1.0) * si1 + (n - 1.0) * si2 - {pname} * ter)
                        * inv_r2
                        / n
                    )
    for n, a, c in D_re.dom:
        D_re[n, a, c] = dr[n + 2, a + 2, c + 2]
        D_im[n, a, c] = di[n + 2, a + 2, c + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=3,
            elimination_order=2,
            is_complex=True,
            param_names=(pname,),
            param_exprs=(kv,),
            green_expr=sp.exp(sp.I * kv * r3) / r3,
            aux_expr=sp.exp(sp.I * kv * r3),
            recurrence_equations=(eq_e, eq_d),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={
                "buffers": ("dr", "di", "er", "ei"),
                "axis": 0,
                "window": 3,
            },
        )

    if kind == "laplace_2d":
        r2_expr = x**2 + y**2
        eq = sp.Eq(
            n * r2_expr * D(a, b)
            + (2 * n - 2) * (x * D(a - 1, b) + y * D(a, b - 1))
            + (n - 2) * (D(a - 2, b) + D(a, b - 2)),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    D: Arr[Fin[p + 1], Fin[2], Real],
):
    buf: Arr[Fin[p + 3], Fin[4], Real]
    for n, b in buf.dom:
        buf[n, b] = 0.0
    r2 = x * x + y * y
    inv_r2 = 1.0 / r2
    buf[2, 2] = 0.5 * log(r2)
    for n in Fin[p + 1]:
        if n == 1:
            buf[3, 2] = x * inv_r2
            buf[3, 3] = y * inv_r2
        if n == 2:
            buf[4, 2] = (1.0 - 2.0 * x * buf[3, 2]) * inv_r2 * 0.5
            buf[4, 3] = -(x * buf[3, 3] + y * buf[3, 2]) * inv_r2
        if n >= 3:
            for b in Fin[2]:
                s1 = x * buf[n + 1, b + 2] + y * buf[n + 1, b + 1]
                s2 = buf[n, b + 2] + buf[n, b]
                buf[n + 2, b + 2] = (
                    -((2.0 * n - 2.0) * s1 + (n - 2.0) * s2) * inv_r2 / n
                )
    for n, b in D.dom:
        D[n, b] = buf[n + 2, b + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=2,
            elimination_order=2,
            is_complex=False,
            param_names=(),
            param_exprs=(),
            green_expr=sp.log(r2),
            aux_expr=None,
            recurrence_equations=(eq,),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={"buffers": ("buf",), "axis": 0, "window": 3},
        )

    if kind == "helmholtz_2d":
        kv = param_exprs[0]
        pname = kv.name if isinstance(kv, sp.Symbol) else "k"
        r2_expr = x**2 + y**2
        eq_e = sp.Eq(
            n * E(a, b)
            + kv**2 * (x * D(a - 1, b) + y * D(a, b - 1) + D(a - 2, b) + D(a, b - 2)),
            0,
        )
        eq_d = sp.Eq(
            n * r2_expr * D(a, b)
            + (2 * n - 2) * (x * D(a - 1, b) + y * D(a, b - 1))
            + (n - 2) * (D(a - 2, b) + D(a, b - 2))
            - (x * E(a - 1, b) + y * E(a, b - 1) + E(a - 2, b) + E(a, b - 2)),
            0,
        )
        src = f"""from __future__ import annotations

@kernel
def {kname}(
    x: Real,
    y: Real,
    {pname}: Real,
    D_re: Arr[Fin[p + 1], Fin[2], Real],
    D_im: Arr[Fin[p + 1], Fin[2], Real],
):
    dr: Arr[Fin[p + 3], Fin[4], Real]
    di: Arr[Fin[p + 3], Fin[4], Real]
    er: Arr[Fin[p + 3], Fin[4], Real]
    ei: Arr[Fin[p + 3], Fin[4], Real]
    for n, b in dr.dom:
        dr[n, b] = 0.0
        di[n, b] = 0.0
        er[n, b] = 0.0
        ei[n, b] = 0.0
    r2 = x * x + y * y
    inv_r2 = 1.0 / r2
    r = sqrt(r2)
    kr = {pname} * r
    k2 = {pname} * {pname}
    dr[2, 2] = bessel_j(0, kr)
    di[2, 2] = bessel_y(0, kr)
    er[2, 2] = -kr * bessel_j(1, kr)
    ei[2, 2] = -kr * bessel_y(1, kr)
    for n in Fin[p + 1]:
        if n >= 1:
            for b in Fin[2]:
                sr1 = x * dr[n + 1, b + 2] + y * dr[n + 1, b + 1]
                sr2 = dr[n, b + 2] + dr[n, b]
                si1 = x * di[n + 1, b + 2] + y * di[n + 1, b + 1]
                si2 = di[n, b + 2] + di[n, b]
                ter = (
                    x * er[n + 1, b + 2]
                    + y * er[n + 1, b + 1]
                    + er[n, b + 2]
                    + er[n, b]
                )
                tei = (
                    x * ei[n + 1, b + 2]
                    + y * ei[n + 1, b + 1]
                    + ei[n, b + 2]
                    + ei[n, b]
                )
                er[n + 2, b + 2] = -k2 * (sr1 + sr2) / n
                ei[n + 2, b + 2] = -k2 * (si1 + si2) / n
                dr[n + 2, b + 2] = (
                    (ter - (2.0 * n - 2.0) * sr1 - (n - 2.0) * sr2) * inv_r2 / n
                )
                di[n + 2, b + 2] = (
                    (tei - (2.0 * n - 2.0) * si1 - (n - 2.0) * si2) * inv_r2 / n
                )
    for n, b in D_re.dom:
        D_re[n, b] = dr[n + 2, b + 2]
        D_im[n, b] = di[n + 2, b + 2]
"""
        return _RadialSpec(
            kind=kind,
            dim=2,
            elimination_order=2,
            is_complex=True,
            param_names=(pname,),
            param_exprs=(kv,),
            green_expr=sp.hankel1(0, kv * r2),
            aux_expr=-kv * r2 * sp.hankel1(1, kv * r2),
            recurrence_equations=(eq_e, eq_d),
            kernel_source=src,
            kernel_name=kname,
            ring_buffer_hint={
                "buffers": ("dr", "di", "er", "ei"),
                "axis": 0,
                "window": 3,
            },
        )

    raise ValueError(f"unsupported radial kind {kind!r}")
