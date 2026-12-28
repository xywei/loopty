"""Symbolic 6-cone (4-cone in 2D) decaying-exponential dispersion derivation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import sympy as sp

from loopty.derive.pde_recurrence.operators import (
    PDEOperator,
    _evalf_num,
)


@dataclass(frozen=True)
class DispersionMode:
    """One decaying mode :math:`\\sum_{s=0}^{\\mu-1} c_s(\\xi) z^s e^{-\\lambda z}`."""

    root: sp.Expr
    multiplicity: int
    residues: tuple[sp.Expr, ...]
    spectral_density: sp.Expr
    regime: Literal["evanescent", "evanescent_and_propagating", "propagating"] = (
        "evanescent"
    )
    evanescent_root: sp.Expr | None = None
    propagating_root: sp.Expr | None = None
    cutoff: sp.Expr | None = None


@dataclass(frozen=True)
class LiftedDispersion:
    """Exact differential-operator lifting in cone Fourier-Laplace space."""

    diff_op: PDEOperator
    symbol_factors: tuple[sp.Expr, ...]
    lifted_spectral_density: sp.Expr
    mode_coefficients: tuple[tuple[sp.Expr, ...], ...]


@dataclass(frozen=True)
class ConeDispersionResult:
    """Result of :func:`derive_cone_dispersion`.

    When ``status == "analytic"``, contains the exact characteristic polynomial,
    decaying roots, multiplicities, partial-fraction residues, total spectral
    Green's function :math:`\\widehat{G}(\\xi; z)`, and any requested lifted
    differential-operator factors.

    When ``status == "fallback_numerical_svd"``, cleanly diagnoses why exact
    analytic cone dispersion does not apply (order ``>= 5`` Abel--Ruffini
    boundary or non-constant coefficients) and recommends numerical cone SVD.
    """

    operator: PDEOperator
    status: Literal["analytic", "fallback_numerical_svd"]
    reason: str | None
    diagnostic: str | None
    recommendation: str | None
    dim: int
    order: int
    cone_axes: tuple[str, ...]
    freq_vars: tuple[sp.Symbol, ...]
    normal_var: sp.Symbol
    decay_var: sp.Symbol
    characteristic_poly: sp.Expr | None
    modes: tuple[DispersionMode, ...] = ()
    spectral_green: sp.Expr | None = None
    lifted_factors: Mapping[Any, LiftedDispersion] = field(default_factory=dict)

    @property
    def supported(self) -> bool:
        return self.status == "analytic"

    def lift(
        self, diff_op: PDEOperator | Mapping[Any, PDEOperator]
    ) -> LiftedDispersion | dict[Any, LiftedDispersion]:
        """Compute exact symbolic cone lifting for ``diff_op`` on this dispersion."""
        if not self.supported:
            raise ValueError(
                f"cannot symbolically lift on non-analytic dispersion ({self.reason})"
            )
        if isinstance(diff_op, PDEOperator):
            return _lift_single_dispersion(self, diff_op)
        return {key: _lift_single_dispersion(self, op) for key, op in diff_op.items()}


def _lift_single_dispersion(
    disp: ConeDispersionResult, diff_op: PDEOperator
) -> LiftedDispersion:
    """Apply ``diff_op(i*xi_x, i*xi_y, d/dz)`` to every mode of ``disp``."""
    if diff_op.dim != disp.dim:
        raise ValueError(
            f"lifting operator dim={diff_op.dim} does not match PDE dim={disp.dim}"
        )
    z_sym = disp.normal_var
    ax = disp.dim - 1
    tangential = [sp.I * xi for xi in disp.freq_vars]

    symbol_factors: list[sp.Expr] = []
    mode_coeffs: list[tuple[sp.Expr, ...]] = []
    total_lifted = sp.Integer(0)

    for mode in disp.modes:
        # Algebraic symbol D(i*xi_x, i*xi_y, -lambda_j)
        sym_vals = [*tangential, -mode.root]
        symbol_factors.append(sp.simplify(diff_op.eval_symbol(sym_vals)))

        # Exact operator action D(i*xi_x, i*xi_y, d/dz) on mode.spectral_density
        lifted_mode = sp.Integer(0)
        for alpha, coeff in diff_op.coeffs.items():
            tang_factor = sp.Integer(1)
            for idx_t, xi_val in enumerate(tangential):
                if alpha[idx_t]:
                    tang_factor *= xi_val ** alpha[idx_t]
            nz = alpha[ax]
            dz_term = (
                sp.diff(mode.spectral_density, z_sym, nz)
                if nz
                else mode.spectral_density
            )
            lifted_mode += coeff * tang_factor * dz_term

        exp_factor = sp.exp(-mode.root * z_sym)
        poly_part = sp.expand(sp.simplify(lifted_mode / exp_factor))
        z_poly = sp.Poly(poly_part, z_sym)
        coeffs_z = tuple(
            sp.simplify(z_poly.coeff_monomial(z_sym**s))
            for s in range(mode.multiplicity)
        )
        mode_coeffs.append(coeffs_z)
        total_lifted += (
            sum(c_s * (z_sym**s) for s, c_s in enumerate(coeffs_z)) * exp_factor
        )

    return LiftedDispersion(
        diff_op=diff_op,
        symbol_factors=tuple(symbol_factors),
        lifted_spectral_density=total_lifted,
        mode_coefficients=tuple(mode_coeffs),
    )


def _is_decaying_root(
    root: sp.Expr,
    freq_vars: tuple[sp.Symbol, ...],
    params: tuple[sp.Symbol, ...],
) -> tuple[bool, bool, sp.Expr | None, sp.Expr | None, sp.Expr | None]:
    """Classify a characteristic root ``lambda(xi)`` as decaying in ``+z``.

    Returns:
        ``(is_decaying, has_propagating, evanescent_root, propagating_root, cutoff)``.
    """
    # Check high-frequency real part at large |xi| >> params
    param_subs = {p: sp.Float(1.0 + 0.3 * i) for i, p in enumerate(params)}
    high_freq_subs = {
        **param_subs,
        **{xi: sp.Float(25.0 + 7.0 * i) for i, xi in enumerate(freq_vars)},
    }
    val_high = complex(_evalf_num(root.subs(high_freq_subs), is_complex=True))
    if val_high.real <= 1e-9:
        return False, False, None, None, None

    # Check whether root^2 changes sign at small |xi| (Helmholtz propagating split)
    low_freq_subs = {
        **param_subs,
        **{xi: sp.Float(0.1 + 0.05 * i) for i, xi in enumerate(freq_vars)},
    }
    root_sq = sp.simplify(root**2)
    val_low_sq = complex(_evalf_num(root_sq.subs(low_freq_subs), is_complex=True))
    if abs(val_low_sq.imag) < 1e-9 and val_low_sq.real < -1e-9:
        # Evanescent for root_sq > 0; outgoing -I*sqrt(-root_sq) for root_sq < 0
        # Solve root_sq == 0 for |xi| cutoff if isotropic
        xi_sq = sum(xi**2 for xi in freq_vars)
        diff_iso = sp.simplify(root_sq - xi_sq)
        cutoff = (
            sp.simplify(sp.sqrt(-diff_iso))
            if not (diff_iso.free_symbols & set(freq_vars))
            else None
        )
        prop_root = -sp.I * sp.sqrt(sp.simplify(-root_sq))
        return True, True, root, prop_root, cutoff

    return True, False, root, None, None


def _residue_at_root(
    leading_coeff: sp.Expr,
    all_roots: Sequence[tuple[sp.Expr, int]],
    target_index: int,
    lam: sp.Symbol,
    z_sym: sp.Symbol,
) -> tuple[sp.Expr, ...]:
    """Compute exact Cauchy residues of ``-exp(-lam * z) / Q(lam)`` at target root.

    Uses the exact factored quotient ``leading_coeff * prod_{j != i} (lam - r_j)^{m_j}``
    so radical roots never suffer ``0/0`` cancellation issues.
    """
    root, multiplicity = all_roots[target_index]
    quotient = leading_coeff
    for j, (other_root, other_mult) in enumerate(all_roots):
        if j != target_index:
            quotient = quotient * (lam - other_root) ** other_mult
    g_lam = sp.exp(-lam * z_sym) / quotient
    if multiplicity == 1:
        res_expr = -g_lam.subs(lam, root)
    else:
        deriv = sp.diff(g_lam, lam, multiplicity - 1)
        res_expr = -deriv.subs(lam, root) / math.factorial(multiplicity - 1)
    poly_part = sp.expand(sp.simplify(res_expr * sp.exp(root * z_sym)))
    z_poly = sp.Poly(poly_part, z_sym)
    return tuple(
        sp.simplify(z_poly.coeff_monomial(z_sym**s)) for s in range(multiplicity)
    )


def derive_cone_dispersion(
    operator: PDEOperator,
    *,
    lift: PDEOperator | Mapping[Any, PDEOperator] | None = None,
    axis: int | None = None,
) -> ConeDispersionResult:
    """Derive exact 6-cone (4-cone in 2D) decaying-exponential dispersion relations.

    Substitutes the tangential Fourier transform
    :math:`(\\partial_x, \\partial_y, \\partial_z) \\mapsto
    (i\\xi_x, i\\xi_y, -\\lambda)` into :math:`P(\\nabla) G = \\delta`, solves
    :math:`P(i\\xi_x, i\\xi_y, -\\lambda) = 0`
    symbolically for decaying (:math:`\\operatorname{Re}(\\lambda_j) > 0`) roots,
    computes exact multiplicities and Cauchy residues, and optionally lifts a
    differential operator :math:`D(\\nabla)`.

    For PDEs of order :math:`\\ge 5` (Abel--Ruffini boundary) or with
    non-constant coefficients, returns a structured ``ConeDispersionResult``
    with ``status="fallback_numerical_svd"`` and a clear recommendation.
    """
    dim = operator.dim
    ax = dim - 1 if axis is None else axis
    if not 0 <= ax < dim:
        raise ValueError(f"axis {ax} out of range for dim={dim}")
    cone_axes = (
        ("+z", "-z", "+x", "-x", "+y", "-y")
        if dim == 3
        else ("+y", "-y", "+x", "-x")
        if dim == 2
        else ("+x", "-x")
    )
    tang_names = [operator.var_names[i] for i in range(dim) if i != ax]
    freq_vars = tuple(sp.Symbol(f"xi_{name}", real=True) for name in tang_names)
    normal_var = sp.Symbol(operator.var_names[ax], positive=True)
    decay_var = sp.Symbol("lam")

    # 1. Check non-constant coefficients (non-autonomous boundary)
    if not operator.has_constant_coefficients:
        return ConeDispersionResult(
            operator=operator,
            status="fallback_numerical_svd",
            reason="non_constant_coefficients",
            diagnostic=(
                f"PDE operator {operator.name!r} has spatially varying "
                f"(non-constant) coefficients depending on {operator.var_names}; "
                "tangential Fourier diagonalization does not apply."
            ),
            recommendation=(
                "Use numerical cone SVD / adaptive skeletonization fallback "
                "for spatially varying PDEs."
            ),
            dim=dim,
            order=operator.order,
            cone_axes=cone_axes,
            freq_vars=freq_vars,
            normal_var=normal_var,
            decay_var=decay_var,
            characteristic_poly=None,
        )

    # Form characteristic polynomial Q(lam) = P(i*xi_0, ..., -lam)
    sym_args: list[sp.Expr] = []
    f_iter = iter(freq_vars)
    for i in range(dim):
        if i == ax:
            sym_args.append(-decay_var)
        else:
            sym_args.append(sp.I * next(f_iter))
    q_expr = sp.expand(operator.eval_symbol(sym_args))
    q_poly = sp.Poly(q_expr, decay_var)
    deg_lam = q_poly.degree()

    # 2. Check order >= 5 (Abel-Ruffini boundary)
    if operator.order >= 5 or deg_lam >= 5:
        return ConeDispersionResult(
            operator=operator,
            status="fallback_numerical_svd",
            reason="abel_ruffini_order_ge_5",
            diagnostic=(
                f"PDE operator {operator.name!r} has differential order "
                f"{operator.order} (characteristic degree {deg_lam} >= 5 in "
                f"{decay_var}): exceeds the degree-4 radical solvability "
                "(Abel-Ruffini) boundary for general characteristic polynomials."
            ),
            recommendation=(
                "Use numerical cone SVD / companion-matrix eigensolver fallback "
                "to construct cone exponential approximations."
            ),
            dim=dim,
            order=operator.order,
            cone_axes=cone_axes,
            freq_vars=freq_vars,
            normal_var=normal_var,
            decay_var=decay_var,
            characteristic_poly=q_expr,
        )

    if deg_lam == 0:
        return ConeDispersionResult(
            operator=operator,
            status="fallback_numerical_svd",
            reason="degenerate_normal_symbol",
            diagnostic=(
                f"Characteristic polynomial {q_expr} has degree 0 in normal "
                f"decay variable {decay_var}; no decaying normal modes exist."
            ),
            recommendation=(
                "Choose a non-characteristic cone axis or use numerical cone SVD."
            ),
            dim=dim,
            order=operator.order,
            cone_axes=cone_axes,
            freq_vars=freq_vars,
            normal_var=normal_var,
            decay_var=decay_var,
            characteristic_poly=q_expr,
        )

    # 3. Solve Q(lam) = 0 symbolically via factorization + sp.roots
    try:
        roots_dict = sp.roots(q_poly, decay_var)
    except Exception:
        roots_dict = {}
    if sum(roots_dict.values()) != deg_lam or any(
        r.has(sp.CRootOf) for r in roots_dict
    ):
        return ConeDispersionResult(
            operator=operator,
            status="fallback_numerical_svd",
            reason="unsolvable_characteristic_polynomial",
            diagnostic=(
                f"Symbolic roots of characteristic polynomial {q_expr} could not "
                "be expressed in closed radical form."
            ),
            recommendation="Use numerical cone SVD fallback.",
            dim=dim,
            order=operator.order,
            cone_axes=cone_axes,
            freq_vars=freq_vars,
            normal_var=normal_var,
            decay_var=decay_var,
            characteristic_poly=q_expr,
        )

    # 4. Filter decaying roots (Re(lam) > 0 at high |xi|) and compute residues
    modes: list[DispersionMode] = []
    total_green = sp.Integer(0)
    # Deterministic ordering of simplified roots
    ordered_roots = [
        (sp.simplify(raw_root), mult)
        for raw_root, mult in sorted(roots_dict.items(), key=lambda kv: str(kv[0]))
    ]
    leading_coeff = sp.simplify(q_poly.LC())
    for idx_r, (root, mult) in enumerate(ordered_roots):
        is_dec, has_prop, evan_r, prop_r, cutoff = _is_decaying_root(
            root, freq_vars, operator.params
        )
        if not is_dec:
            continue
        residues = _residue_at_root(
            leading_coeff, ordered_roots, idx_r, decay_var, normal_var
        )
        density = sum(c_s * (normal_var**s) for s, c_s in enumerate(residues)) * sp.exp(
            -root * normal_var
        )
        regime: Literal["evanescent", "evanescent_and_propagating", "propagating"] = (
            "evanescent_and_propagating" if has_prop else "evanescent"
        )
        modes.append(
            DispersionMode(
                root=root,
                multiplicity=mult,
                residues=residues,
                spectral_density=density,
                regime=regime,
                evanescent_root=evan_r,
                propagating_root=prop_r,
                cutoff=cutoff,
            )
        )
        total_green += density

    base_result = ConeDispersionResult(
        operator=operator,
        status="analytic",
        reason=None,
        diagnostic=None,
        recommendation=None,
        dim=dim,
        order=operator.order,
        cone_axes=cone_axes,
        freq_vars=freq_vars,
        normal_var=normal_var,
        decay_var=decay_var,
        characteristic_poly=q_expr,
        modes=tuple(modes),
        spectral_green=total_green,
        lifted_factors={},
    )

    if lift is None:
        return base_result

    lifted_out = base_result.lift(lift)
    lifted_map: dict[Any, LiftedDispersion] = (
        {None: lifted_out} if isinstance(lifted_out, LiftedDispersion) else lifted_out
    )
    return ConeDispersionResult(
        operator=base_result.operator,
        status=base_result.status,
        reason=base_result.reason,
        diagnostic=base_result.diagnostic,
        recommendation=base_result.recommendation,
        dim=base_result.dim,
        order=base_result.order,
        cone_axes=base_result.cone_axes,
        freq_vars=base_result.freq_vars,
        normal_var=base_result.normal_var,
        decay_var=base_result.decay_var,
        characteristic_poly=base_result.characteristic_poly,
        modes=base_result.modes,
        spectral_green=base_result.spectral_green,
        lifted_factors=lifted_map,
    )
