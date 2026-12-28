"""PDE-conforming Taylor basis compression and differential-operator lifting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from loopty.derive.pde_recurrence.operators import (
    PDEOperator,
    _build_param_subs,
    _enumerate_multi_indices,
    _evalf_num,
    _multi_index_factorial,
)


@dataclass(frozen=True)
class LiftedBasis:
    """Exact derivatives of :math:`D(\\nabla) G` in a compressed PDE basis.

    Attributes:
        base_basis: The :class:`CompressedBasis` of order ``order + deg(D)``.
        diff_op: Scalar :class:`PDEOperator` or mapping of component operators.
        order: Target Taylor expansion order for :math:`D(\\nabla) G`.
        scaled: Whether target and base derivatives are scaled by ``1 / alpha!``.
        required_base_order: Required order of the underlying scalar PDE basis.
        component_maps: Mapping ``component_key -> {alpha: {base_beta: coeff}}``
            (key ``None`` for a scalar :class:`PDEOperator`).
    """

    base_basis: CompressedBasis
    diff_op: PDEOperator | Mapping[Any, PDEOperator]
    order: int
    scaled: bool
    required_base_order: int
    component_maps: Mapping[
        Any, Mapping[tuple[int, ...], Mapping[tuple[int, ...], sp.Expr]]
    ]


@dataclass(frozen=True)
class CompressedBasis:
    """PDE-conforming Taylor basis from highest-:math:`\\partial_z^m` elimination.

    Attributes:
        operator: The constant-coefficient PDE operator :math:`P(\\partial)`.
        order: Maximum Taylor total degree :math:`p`.
        dim: Spatial dimension :math:`d`.
        elimination_axis: Eliminated derivative axis (default ``dim - 1``).
        elimination_order: Leading order :math:`m` along ``elimination_axis``.
        scaled: Whether ``reduction_map`` expresses scaled Taylor coefficients
            :math:`D_\\alpha = \\partial^\\alpha u / \\alpha!` (``True``) or raw
            unscaled derivatives :math:`\\partial^\\alpha u` (``False``).
        full_basis: All :math:`\\binom{p+d}{d}` multi-indices up to degree ``p``.
        compressed_basis: Minimal PDE-conforming multi-indices with
            ``alpha[elimination_axis] < m``.
        elimination_rule: Unscaled rewrite rule
            :math:`\\partial_{axis}^m = \\sum_\\gamma r_\\gamma \\partial^\\gamma`.
        reduction_map: For every ``alpha`` in ``full_basis``, exact linear
            combination over ``compressed_basis``.
    """

    operator: PDEOperator
    order: int
    dim: int
    elimination_axis: int
    elimination_order: int
    scaled: bool
    full_basis: tuple[tuple[int, ...], ...]
    compressed_basis: tuple[tuple[int, ...], ...]
    elimination_rule: Mapping[tuple[int, ...], sp.Expr]
    reduction_map: Mapping[tuple[int, ...], Mapping[tuple[int, ...], sp.Expr]]

    @property
    def full_size(self) -> int:
        return len(self.full_basis)

    @property
    def compressed_size(self) -> int:
        return len(self.compressed_basis)

    @property
    def compression_ratio(self) -> float:
        return self.full_size / max(self.compressed_size, 1)

    def reduce_multi_index(
        self, alpha: Sequence[int], *, scaled: bool | None = None
    ) -> dict[tuple[int, ...], sp.Expr]:
        """Express derivative ``alpha`` in the compressed basis."""
        idx = tuple(int(k) for k in alpha)
        use_scaled = self.scaled if scaled is None else scaled
        if idx in self.reduction_map and use_scaled == self.scaled:
            return dict(self.reduction_map[idx])
        unscaled = _reduce_unscaled_multi_index(
            idx, self.elimination_axis, self.elimination_order, self.elimination_rule
        )
        if not use_scaled:
            return unscaled
        a_fact = _multi_index_factorial(idx)
        return {
            beta: _fast_clean(coeff * sp.Rational(_multi_index_factorial(beta), a_fact))
            for beta, coeff in unscaled.items()
            if coeff != 0
        }

    def reconstruct(
        self,
        compressed_values: Mapping[tuple[int, ...], float | complex],
        *,
        params: Mapping[str | sp.Symbol, float | complex] | None = None,
    ) -> dict[tuple[int, ...], float | complex]:
        """Reconstruct every multi-index in ``full_basis`` from compressed values."""
        subs = _build_param_subs(self.operator, params)
        out: dict[tuple[int, ...], float | complex] = {}
        is_complex = any(
            isinstance(v, complex | np.complexfloating)
            for v in compressed_values.values()
        )
        for alpha in self.full_basis:
            terms = self.reduction_map[alpha]
            acc: float | complex = 0.0j if is_complex else 0.0
            for beta, coeff in terms.items():
                c_eval = coeff.subs(subs) if subs else coeff
                c_num = _evalf_num(c_eval, is_complex=is_complex or c_eval.has(sp.I))
                acc = acc + c_num * compressed_values[beta]
            out[alpha] = acc
        return out

    def lift_operator(
        self,
        diff_op: PDEOperator | Mapping[Any, PDEOperator],
        *,
        order: int | None = None,
        scaled: bool | None = None,
    ) -> LiftedBasis:
        """Lift differential operator :math:`D(\\nabla)` onto the compressed basis."""
        return lift_differential_operator(
            self,
            diff_op,
            order=self.order if order is None else order,
            scaled=self.scaled if scaled is None else scaled,
        )


def _fast_clean(expr: sp.Expr) -> sp.Expr:
    """Fast algebraic canonicalization avoiding costly ``sp.simplify`` calls."""
    expanded = sp.expand(expr)
    if expanded == 0:
        return sp.Integer(0)
    if expanded.has(sp.Pow):
        # Only invoke cancel when negative powers (rational denominators) appear
        if any(
            isinstance(p, sp.Pow) and p.exp.is_number and p.exp < 0
            for p in expanded.atoms(sp.Pow)
        ):
            return sp.cancel(expanded)
    return expanded


def _reduce_unscaled_multi_index(
    alpha: tuple[int, ...],
    axis: int,
    m: int,
    rule: Mapping[tuple[int, ...], sp.Expr],
    memo: dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]] | None = None,
) -> dict[tuple[int, ...], sp.Expr]:
    """Recursively eliminate ``alpha[axis] >= m`` in unscaled derivative coordinates."""
    if memo is None:
        memo = {}
    if alpha in memo:
        return memo[alpha]
    if alpha[axis] < m:
        res = {alpha: sp.Integer(1)}
        memo[alpha] = res
        return res
    shift = tuple(alpha[i] - (m if i == axis else 0) for i in range(len(alpha)))
    acc: dict[tuple[int, ...], sp.Expr] = {}
    for gamma, r_coeff in rule.items():
        next_idx = tuple(s + g for s, g in zip(shift, gamma, strict=True))
        sub = _reduce_unscaled_multi_index(next_idx, axis, m, rule, memo)
        for beta, s_coeff in sub.items():
            acc[beta] = acc.get(beta, sp.Integer(0)) + r_coeff * s_coeff
    cleaned: dict[tuple[int, ...], sp.Expr] = {}
    for beta, val in acc.items():
        c = _fast_clean(val)
        if c != 0:
            cleaned[beta] = c
    memo[alpha] = cleaned
    return cleaned


def pde_compress_basis(
    operator: PDEOperator,
    order: int,
    *,
    scaled: bool = True,
    axis: int | None = None,
) -> CompressedBasis:
    """Derive exact :math:`\\partial_z^m` elimination and minimal PDE basis.

    Args:
        operator: Constant-coefficient linear :class:`PDEOperator`.
        order: Maximum Taylor expansion total degree :math:`p \\ge 0`.
        scaled: If ``True`` (default), express ``reduction_map`` in scaled Taylor
            coordinates :math:`D_\\alpha = \\frac{1}{\\alpha!}\\partial^\\alpha u`;
            otherwise in unscaled coordinates :math:`\\partial^\\alpha u`.
        axis: Elimination axis index (defaults to ``operator.dim - 1``, i.e. ``z``
            in 3D and ``y`` in 2D).

    Returns:
        :class:`CompressedBasis` containing the full basis, minimal compressed
        basis, exact elimination rule, and reduction map.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    if not operator.has_constant_coefficients:
        raise ValueError(
            "pde_compress_basis requires a constant-coefficient PDE operator"
        )
    ax = operator.dim - 1 if axis is None else axis
    if not 0 <= ax < operator.dim:
        raise ValueError(f"axis {ax} out of range for dim={operator.dim}")
    lead = operator.leading_axis_term(ax)
    if lead is None:
        raise ValueError(
            f"operator {operator.name!r} has no pure leading derivative along "
            f"axis {ax} ({operator.var_names[ax]})"
        )
    m, c_m = lead
    pure = tuple(m if i == ax else 0 for i in range(operator.dim))
    # Verify termination: every other term must have strictly smaller
    # (total_order, axis_degree) lexicographically.
    for alpha in operator.coeffs:
        if alpha == pure:
            continue
        if (sum(alpha), alpha[ax]) >= (m, m):
            raise ValueError(
                f"operator term {alpha} does not strictly decrease "
                f"(total_order, axis_degree) below pure leading term {pure}"
            )

    rule: dict[tuple[int, ...], sp.Expr] = {
        alpha: sp.simplify(-coeff / c_m)
        for alpha, coeff in operator.coeffs.items()
        if alpha != pure
    }
    full_basis = _enumerate_multi_indices(operator.dim, order)
    compressed_basis = tuple(alpha for alpha in full_basis if alpha[ax] < m)

    memo: dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]] = {}
    reduction_map: dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]] = {}
    for alpha in full_basis:
        unscaled = _reduce_unscaled_multi_index(alpha, ax, m, rule, memo)
        if scaled:
            a_fact = _multi_index_factorial(alpha)
            reduction_map[alpha] = {
                beta: _fast_clean(
                    coeff * sp.Rational(_multi_index_factorial(beta), a_fact)
                )
                for beta, coeff in unscaled.items()
                if coeff != 0
            }
        else:
            reduction_map[alpha] = dict(unscaled)

    return CompressedBasis(
        operator=operator,
        order=order,
        dim=operator.dim,
        elimination_axis=ax,
        elimination_order=m,
        scaled=scaled,
        full_basis=full_basis,
        compressed_basis=compressed_basis,
        elimination_rule=rule,
        reduction_map=reduction_map,
    )


def lift_differential_operator(
    basis_or_op: CompressedBasis | PDEOperator,
    diff_op: PDEOperator | Mapping[Any, PDEOperator],
    *,
    order: int | None = None,
    scaled: bool = True,
    axis: int | None = None,
) -> LiftedBasis:
    """Lift differential operator :math:`D(\\nabla) G` onto the compressed basis.

    For each component operator :math:`D_k(\\partial) = \\sum_\\gamma d_\\gamma
    \\partial^\\gamma` and each target derivative :math:`\\alpha` up to ``order``,
    computes the exact linear combination over the compressed basis of :math:`G`
    up to order ``order + deg(D)``.
    """
    if isinstance(basis_or_op, CompressedBasis):
        pde_op = basis_or_op.operator
        target_order = basis_or_op.order if order is None else order
        ax = basis_or_op.elimination_axis if axis is None else axis
    else:
        pde_op = basis_or_op
        if order is None:
            raise ValueError("order is required when passing a PDEOperator directly")
        target_order = order
        ax = pde_op.dim - 1 if axis is None else axis

    if isinstance(diff_op, PDEOperator):
        components: dict[Any, PDEOperator] = {None: diff_op}
    else:
        components = dict(diff_op)

    max_diff_order = max((op.order for op in components.values()), default=0)
    required_base_order = target_order + max_diff_order
    base_basis = pde_compress_basis(pde_op, required_base_order, scaled=scaled, axis=ax)

    target_indices = _enumerate_multi_indices(pde_op.dim, target_order)
    component_maps: dict[
        Any, dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]]
    ] = {}

    for comp_key, comp_op in components.items():
        if comp_op.dim != pde_op.dim:
            raise ValueError(
                f"lifting operator component {comp_key!r} has dim={comp_op.dim}, "
                f"expected {pde_op.dim}"
            )
        comp_map: dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]] = {}
        for alpha in target_indices:
            a_fact = _multi_index_factorial(alpha) if scaled else 1
            acc: dict[tuple[int, ...], sp.Expr] = {}
            for gamma, d_coeff in comp_op.coeffs.items():
                shifted = tuple(a + g for a, g in zip(alpha, gamma, strict=True))
                # Unscaled d^shifted G = sum_beta c_beta d^beta G
                unscaled_red = base_basis.reduce_multi_index(shifted, scaled=False)
                for beta, r_coeff in unscaled_red.items():
                    factor = (
                        sp.Rational(_multi_index_factorial(beta), a_fact)
                        if scaled
                        else sp.Integer(1)
                    )
                    acc[beta] = (
                        acc.get(beta, sp.Integer(0)) + d_coeff * r_coeff * factor
                    )
            comp_map[alpha] = {
                beta: cleaned_val
                for beta, val in acc.items()
                if (cleaned_val := _fast_clean(val)) != 0
            }
        component_maps[comp_key] = comp_map

    return LiftedBasis(
        base_basis=base_basis,
        diff_op=diff_op,
        order=target_order,
        scaled=scaled,
        required_base_order=required_base_order,
        component_maps=component_maps,
    )
