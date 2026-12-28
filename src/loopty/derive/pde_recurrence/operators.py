"""Symbolic PDE operators, expression helpers, and standard physics constructors."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp


def _evalf_num(
    expr: sp.Expr,
    *,
    prec: int = 30,
    is_complex: bool = False,
) -> float | complex:
    """Numerically evaluate a constant SymPy expression safely."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="bitcount function is deprecated",
            category=DeprecationWarning,
        )
        raw = expr.evalf(prec)
        return complex(raw) if is_complex or raw.has(sp.I) else float(sp.re(raw))


def _to_sympy(value: Any) -> sp.Expr:
    """Convert a Python number, SymPy object, or pymbolic expression to SymPy."""
    if isinstance(value, sp.Basic):
        return sp.sympify(value)
    if isinstance(value, bool):
        raise TypeError(f"expected scalar or symbolic expression, got bool {value!r}")
    if isinstance(value, int | np.integer):
        return sp.Integer(int(value))
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    if isinstance(value, float | np.floating):
        return sp.nsimplify(float(value), rational=False)
    if isinstance(value, complex | np.complexfloating):
        return _to_sympy(value.real) + sp.I * _to_sympy(value.imag)
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    if isinstance(value, VAR_TYPES):
        return sp.Symbol(value.name)
    if isinstance(value, ADD_TYPES):
        return sp.Add(*(_to_sympy(child) for child in value.children))
    if isinstance(value, PRODUCT_TYPES):
        return sp.Mul(*(_to_sympy(child) for child in value.children))
    if isinstance(value, QUOTIENT_TYPES):
        return _to_sympy(value.numerator) / _to_sympy(value.denominator)
    if isinstance(value, POWER_TYPES):
        return sp.Pow(_to_sympy(value.base), _to_sympy(value.exponent))
    if isinstance(value, FLOORDIV_TYPES):
        return sp.floor(_to_sympy(value.numerator) / _to_sympy(value.denominator))
    return sp.sympify(value)


def _multi_index_factorial(alpha: Sequence[int]) -> int:
    """Return :math:`\\alpha! = \\prod_i \\alpha_i!`."""
    out = 1
    for entry in alpha:
        out *= math.factorial(entry)
    return out


def _enumerate_multi_indices(dim: int, max_order: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate all multi-indices ``alpha`` in ``N_0^dim`` up to ``max_order``.

    Ordered by increasing total degree ``n = sum(alpha)``, then lexicographically
    by the last axis (normal axis) increasing, then earlier axes.
    """
    if max_order < 0:
        return ()
    result: list[tuple[int, ...]] = []
    for degree in range(max_order + 1):
        result.extend(_multi_indices_of_degree(dim, degree))
    return tuple(result)


def _multi_indices_of_degree(dim: int, degree: int) -> list[tuple[int, ...]]:
    """Return all multi-indices in ``N_0^dim`` with exact total degree ``degree``."""
    if dim == 1:
        return [(degree,)]
    out: list[tuple[int, ...]] = []
    for last in range(degree + 1):
        for prefix in _multi_indices_of_degree(dim - 1, degree - last):
            out.append((*prefix, last))
    return out


def _default_var_names(dim: int) -> tuple[str, ...]:
    if dim == 1:
        return ("x",)
    if dim == 2:
        return ("x", "y")
    if dim == 3:
        return ("x", "y", "z")
    return tuple(f"x{i}" for i in range(dim))


def _default_diff_names(dim: int) -> tuple[str, ...]:
    return tuple(f"d{name}" for name in _default_var_names(dim))


@dataclass(frozen=True)
class PDEOperator:
    """Linear partial differential operator :math:`P(\\partial)` over multi-indices.

    Attributes:
        coeffs: Mapping from multi-index ``(a_0, ..., a_{d-1})`` to SymPy
            coefficient :math:`c_\\alpha`. Zero entries are stripped.
        dim: Spatial dimension :math:`d` (typically 2 or 3).
        name: Human-readable label (e.g., ``"laplace_3d"``).
        var_names: Spatial coordinate names, e.g. ``("x", "y", "z")``.
        params: Symbolic parameters appearing in the PDE (e.g., ``(kappa,)``).
        green_kind: Optional canonical radial Green's function identifier.
    """

    coeffs: Mapping[tuple[int, ...], sp.Expr]
    dim: int = 3
    name: str = "custom"
    var_names: tuple[str, ...] = ()
    params: tuple[sp.Symbol, ...] = ()
    green_kind: str | None = None

    def __post_init__(self) -> None:
        cleaned: dict[tuple[int, ...], sp.Expr] = {}
        inferred_dim: int | None = None
        for key, raw_val in self.coeffs.items():
            idx = tuple(int(k) for k in key)
            if any(k < 0 for k in idx):
                raise ValueError(f"negative derivative multi-index: {idx}")
            if inferred_dim is None:
                inferred_dim = len(idx)
            elif len(idx) != inferred_dim:
                raise ValueError(
                    f"inconsistent multi-index dimension {len(idx)} vs {inferred_dim}"
                )
            val = sp.simplify(_to_sympy(raw_val))
            if val != 0:
                cleaned[idx] = val
        dim = inferred_dim if inferred_dim is not None else int(self.dim)
        if dim < 1:
            raise ValueError(f"spatial dimension must be >= 1, got {dim}")
        var_names = self.var_names if self.var_names else _default_var_names(dim)
        if len(var_names) != dim:
            raise ValueError(
                f"var_names length {len(var_names)} does not match dim {dim}"
            )
        var_set = set(var_names)
        if self.params:
            params = tuple(self.params)
        else:
            found_syms: set[sp.Symbol] = set()
            for val in cleaned.values():
                for sym in val.free_symbols:
                    if isinstance(sym, sp.Symbol) and sym.name not in var_set:
                        found_syms.add(sym)
            params = tuple(sorted(found_syms, key=lambda s: s.name))
        object.__setattr__(self, "coeffs", cleaned)
        object.__setattr__(self, "dim", dim)
        object.__setattr__(self, "var_names", var_names)
        object.__setattr__(self, "params", params)

    @classmethod
    def from_expr(
        cls,
        expr: Any,
        diff_vars: Sequence[Any] | None = None,
        *,
        dim: int | None = None,
        name: str = "custom",
        var_names: tuple[str, ...] | None = None,
        green_kind: str | None = None,
    ) -> PDEOperator:
        """Construct a :class:`PDEOperator` from a SymPy or pymbolic polynomial.

        Args:
            expr: Polynomial in derivative symbols (e.g., ``dx**2 + dy**2 + dz**2``).
            diff_vars: Sequence of derivative symbols ``(dx, dy, dz)`` (SymPy or
                pymbolic ``Variable``). If omitted, defaults to ``(dx, dy, dz)``
                for 3D or ``(dx, dy)`` for 2D inferred from free symbols.
            dim: Explicit spatial dimension when ``diff_vars`` is omitted.
            name: Optional operator name.
            var_names: Optional spatial variable names.
            green_kind: Optional canonical Green's function tag.
        """
        sym_expr = sp.expand(_to_sympy(expr))
        if diff_vars is not None:
            gens = tuple(_to_sympy(v) for v in diff_vars)
            inferred_dim = len(gens)
        else:
            free_names = {s.name for s in sym_expr.free_symbols}
            if dim is not None:
                inferred_dim = dim
            elif "dz" in free_names or "d_z" in free_names or "partial_z" in free_names:
                inferred_dim = 3
            elif "dy" in free_names or "d_y" in free_names or "partial_y" in free_names:
                inferred_dim = 2
            else:
                inferred_dim = 3
            if "d_x" in free_names:
                gens = tuple(
                    sp.Symbol(f"d_{v}") for v in _default_var_names(inferred_dim)
                )
            elif "partial_x" in free_names:
                gens = tuple(
                    sp.Symbol(f"partial_{v}") for v in _default_var_names(inferred_dim)
                )
            else:
                gens = tuple(sp.Symbol(n) for n in _default_diff_names(inferred_dim))

        poly = sp.Poly(sym_expr, *gens)
        coeffs: dict[tuple[int, ...], sp.Expr] = {}
        for monom, coeff in poly.terms():
            coeffs[tuple(int(e) for e in monom)] = sp.simplify(coeff)
        return cls(
            coeffs=coeffs,
            dim=inferred_dim,
            name=name,
            var_names=var_names or _default_var_names(inferred_dim),
            green_kind=green_kind,
        )

    @property
    def order(self) -> int:
        """Total differential order :math:`\\max_{\\alpha} |\\alpha|`."""
        if not self.coeffs:
            return 0
        return max(sum(alpha) for alpha in self.coeffs)

    @property
    def has_constant_coefficients(self) -> bool:
        """Whether all coefficients are independent of the spatial coordinates."""
        spatial = set(self.var_names)
        for coeff in self.coeffs.values():
            if any(sym.name in spatial for sym in coeff.free_symbols):
                return False
        return True

    def axis_degree(self, axis: int | None = None) -> int:
        """Highest derivative order along ``axis`` (defaults to last axis)."""
        ax = self.dim - 1 if axis is None else axis
        if not self.coeffs:
            return 0
        return max(alpha[ax] for alpha in self.coeffs)

    def leading_axis_term(self, axis: int | None = None) -> tuple[int, sp.Expr] | None:
        """Return ``(m, c_m)`` for the pure highest-order term ``c_m * d_axis^m``.

        Returns ``None`` if no pure ``d_axis^m`` term exists at the maximal
        derivative order along ``axis``.
        """
        ax = self.dim - 1 if axis is None else axis
        m = self.axis_degree(ax)
        if m == 0:
            return None
        pure = tuple(m if i == ax else 0 for i in range(self.dim))
        coeff = self.coeffs.get(pure)
        if coeff is None or sp.simplify(coeff) == 0:
            return None
        return m, coeff

    def to_sympy(self, diff_vars: Sequence[sp.Symbol] | None = None) -> sp.Expr:
        """Render :math:`P(\\partial)` as a SymPy polynomial in ``diff_vars``."""
        if diff_vars is None:
            diff_vars = tuple(sp.Symbol(n) for n in _default_diff_names(self.dim))
        total = sp.Integer(0)
        for alpha, coeff in self.coeffs.items():
            monom = sp.Integer(1)
            for sym, power in zip(diff_vars, alpha, strict=True):
                if power:
                    monom *= sym**power
            total += coeff * monom
        return sp.expand(total)

    def eval_symbol(self, values: Sequence[sp.Expr]) -> sp.Expr:
        """Evaluate the operator symbol :math:`P(v_0, \\dots, v_{d-1})`."""
        if len(values) != self.dim:
            raise ValueError(f"expected {self.dim} symbol entries, got {len(values)}")
        total = sp.Integer(0)
        for alpha, coeff in self.coeffs.items():
            monom = sp.Integer(1)
            for val, power in zip(values, alpha, strict=True):
                if power:
                    monom *= val**power
            total += coeff * monom
        return sp.expand(total)

    def apply_sympy(self, expr: sp.Expr, coords: Sequence[sp.Symbol]) -> sp.Expr:
        """Apply :math:`P(\\partial)` directly to a SymPy expression ``expr``."""
        if len(coords) != self.dim:
            raise ValueError(f"expected {self.dim} coordinates, got {len(coords)}")
        total = sp.Integer(0)
        for alpha, coeff in self.coeffs.items():
            diff_args: list[Any] = []
            for sym, power in zip(coords, alpha, strict=True):
                if power:
                    diff_args.extend([sym, power])
            term = sp.diff(expr, *diff_args) if diff_args else expr
            total += coeff * term
        return total

    def __add__(self, other: PDEOperator | Any) -> PDEOperator:
        if not isinstance(other, PDEOperator):
            val = _to_sympy(other)
            zero_idx = (0,) * self.dim
            merged = dict(self.coeffs)
            merged[zero_idx] = merged.get(zero_idx, sp.Integer(0)) + val
            return PDEOperator(merged, dim=self.dim, var_names=self.var_names)
        if self.dim != other.dim:
            raise ValueError(f"dimension mismatch: {self.dim} vs {other.dim}")
        merged = dict(self.coeffs)
        for alpha, coeff in other.coeffs.items():
            merged[alpha] = merged.get(alpha, sp.Integer(0)) + coeff
        return PDEOperator(merged, dim=self.dim, var_names=self.var_names)

    def __radd__(self, other: Any) -> PDEOperator:
        return self.__add__(other)

    def __neg__(self) -> PDEOperator:
        return PDEOperator(
            {alpha: -coeff for alpha, coeff in self.coeffs.items()},
            dim=self.dim,
            var_names=self.var_names,
        )

    def __sub__(self, other: PDEOperator | Any) -> PDEOperator:
        if isinstance(other, PDEOperator):
            return self + (-other)
        return self + (-_to_sympy(other))

    def __rsub__(self, other: Any) -> PDEOperator:
        return (-self) + other

    def __mul__(self, other: PDEOperator | Any) -> PDEOperator:
        if isinstance(other, PDEOperator):
            if self.dim != other.dim:
                raise ValueError(f"dimension mismatch: {self.dim} vs {other.dim}")
            if not self.has_constant_coefficients:
                raise ValueError(
                    "operator composition via '*' requires constant coefficients"
                )
            prod: dict[tuple[int, ...], sp.Expr] = {}
            for a1, c1 in self.coeffs.items():
                for a2, c2 in other.coeffs.items():
                    idx = tuple(x + y for x, y in zip(a1, a2, strict=True))
                    prod[idx] = prod.get(idx, sp.Integer(0)) + c1 * c2
            return PDEOperator(prod, dim=self.dim, var_names=self.var_names)
        scalar = _to_sympy(other)
        return PDEOperator(
            {alpha: scalar * coeff for alpha, coeff in self.coeffs.items()},
            dim=self.dim,
            var_names=self.var_names,
        )

    def __rmul__(self, other: Any) -> PDEOperator:
        return self.__mul__(other)

    def __pow__(self, exponent: int) -> PDEOperator:
        if not isinstance(exponent, int) or exponent < 0:
            raise ValueError(
                f"operator power must be a non-negative int, got {exponent}"
            )
        if exponent == 0:
            return PDEOperator(
                {(0,) * self.dim: sp.Integer(1)},
                dim=self.dim,
                var_names=self.var_names,
            )
        result = self
        for _ in range(exponent - 1):
            result = result * self
        return result


def laplace_3d() -> PDEOperator:
    """3D Laplace operator :math:`\\Delta`."""
    return PDEOperator(
        {(2, 0, 0): sp.Integer(1), (0, 2, 0): sp.Integer(1), (0, 0, 2): sp.Integer(1)},
        dim=3,
        name="laplace_3d",
        green_kind="laplace_3d",
    )


def yukawa_3d(kappa: Any = None) -> PDEOperator:
    """3D Yukawa (screened Laplace) operator :math:`\\Delta - \\kappa^2`."""
    kap = sp.Symbol("kappa", positive=True) if kappa is None else _to_sympy(kappa)
    return PDEOperator(
        {
            (2, 0, 0): sp.Integer(1),
            (0, 2, 0): sp.Integer(1),
            (0, 0, 2): sp.Integer(1),
            (0, 0, 0): -(kap**2),
        },
        dim=3,
        name="yukawa_3d",
        params=(kap,) if isinstance(kap, sp.Symbol) else (),
        green_kind="yukawa_3d",
    )


def helmholtz_3d(k: Any = None) -> PDEOperator:
    """3D Helmholtz operator :math:`\\Delta + k^2`."""
    kv = sp.Symbol("k", positive=True) if k is None else _to_sympy(k)
    return PDEOperator(
        {
            (2, 0, 0): sp.Integer(1),
            (0, 2, 0): sp.Integer(1),
            (0, 0, 2): sp.Integer(1),
            (0, 0, 0): kv**2,
        },
        dim=3,
        name="helmholtz_3d",
        params=(kv,) if isinstance(kv, sp.Symbol) else (),
        green_kind="helmholtz_3d",
    )


def biharmonic_3d() -> PDEOperator:
    """3D Biharmonic operator :math:`\\Delta^2`."""
    op = laplace_3d() ** 2
    return PDEOperator(
        op.coeffs, dim=3, name="biharmonic_3d", green_kind="biharmonic_3d"
    )


def modified_biharmonic_3d(kappa: Any = None) -> PDEOperator:
    """3D Modified Biharmonic operator :math:`\\Delta(\\Delta - \\kappa^2)`."""
    kap = sp.Symbol("kappa", positive=True) if kappa is None else _to_sympy(kappa)
    op = laplace_3d() * yukawa_3d(kap)
    return PDEOperator(
        op.coeffs,
        dim=3,
        name="modified_biharmonic_3d",
        params=(kap,) if isinstance(kap, sp.Symbol) else (),
        green_kind="modified_biharmonic_3d",
    )


def screened_biharmonic_3d(kappa: Any = None) -> PDEOperator:
    """3D Screened Biharmonic operator :math:`(\\Delta - \\kappa^2)^2`."""
    kap = sp.Symbol("kappa", positive=True) if kappa is None else _to_sympy(kappa)
    op = yukawa_3d(kap) ** 2
    return PDEOperator(
        op.coeffs,
        dim=3,
        name="screened_biharmonic_3d",
        params=(kap,) if isinstance(kap, sp.Symbol) else (),
        green_kind="screened_biharmonic_3d",
    )


def laplace_2d() -> PDEOperator:
    """2D Laplace operator :math:`\\Delta = \\partial_x^2 + \\partial_y^2`."""
    return PDEOperator(
        {(2, 0): sp.Integer(1), (0, 2): sp.Integer(1)},
        dim=2,
        name="laplace_2d",
        green_kind="laplace_2d",
    )


def helmholtz_2d(k: Any = None) -> PDEOperator:
    """2D Helmholtz operator :math:`\\Delta + k^2`."""
    kv = sp.Symbol("k", positive=True) if k is None else _to_sympy(k)
    return PDEOperator(
        {
            (2, 0): sp.Integer(1),
            (0, 2): sp.Integer(1),
            (0, 0): kv**2,
        },
        dim=2,
        name="helmholtz_2d",
        params=(kv,) if isinstance(kv, sp.Symbol) else (),
        green_kind="helmholtz_2d",
    )


def yukawa_2d(kappa: Any = None) -> PDEOperator:
    """2D Yukawa operator :math:`\\Delta - \\kappa^2`."""
    kap = sp.Symbol("kappa", positive=True) if kappa is None else _to_sympy(kappa)
    return PDEOperator(
        {
            (2, 0): sp.Integer(1),
            (0, 2): sp.Integer(1),
            (0, 0): -(kap**2),
        },
        dim=2,
        name="yukawa_2d",
        params=(kap,) if isinstance(kap, sp.Symbol) else (),
        green_kind="yukawa_2d",
    )


def biharmonic_2d() -> PDEOperator:
    """2D Biharmonic operator :math:`\\Delta^2`."""
    op = laplace_2d() ** 2
    return PDEOperator(
        op.coeffs, dim=2, name="biharmonic_2d", green_kind="biharmonic_2d"
    )


def _unit_diff(dim: int, axis: int) -> PDEOperator:
    idx = tuple(1 if i == axis else 0 for i in range(dim))
    return PDEOperator({idx: sp.Integer(1)}, dim=dim)


def gradient_op(dim: int = 3) -> dict[str, PDEOperator]:
    """Gradient operator :math:`(\\partial_x, \\partial_y[, \\partial_z])`."""
    names = _default_var_names(dim)
    return {names[i]: _unit_diff(dim, i) for i in range(dim)}


def hessian_op(dim: int = 3) -> dict[tuple[str, str], PDEOperator]:
    """Hessian tensor operator :math:`\\partial_i \\partial_j`."""
    names = _default_var_names(dim)
    out: dict[tuple[str, str], PDEOperator] = {}
    for i in range(dim):
        for j in range(dim):
            out[(names[i], names[j])] = _unit_diff(dim, i) * _unit_diff(dim, j)
    return out


def stokeslet_op(dim: int = 3) -> dict[tuple[str, str], PDEOperator]:
    """Stokeslet operator :math:`\\delta_{ij} \\Delta - \\partial_i \\partial_j`.

    Acting on the 3D biharmonic fundamental solution :math:`G(r) = r`, produces
    :math:`S_{ij} r = \\delta_{ij}/r + r_i r_j / r^3`.
    """
    names = _default_var_names(dim)
    lap = laplace_3d() if dim == 3 else laplace_2d()
    out: dict[tuple[str, str], PDEOperator] = {}
    for i in range(dim):
        for j in range(dim):
            didj = _unit_diff(dim, i) * _unit_diff(dim, j)
            op = (lap - didj) if i == j else (-didj)
            out[(names[i], names[j])] = op
    return out


def stresslet_op(dim: int = 3) -> dict[tuple[str, str, str], PDEOperator]:
    """Stresslet lifting operator on biharmonic :math:`G(r) = r`.

    :math:`T_{ijk} = -2\\partial_i\\partial_j\\partial_k +
    (\\delta_{ij}\\partial_k + \\delta_{ik}\\partial_j +
    \\delta_{jk}\\partial_i)\\Delta`,
    producing :math:`T_{ijk} r = -6 r_i r_j r_k / r^5`.
    """
    if dim != 3:
        raise ValueError("stresslet_op currently supports dim=3")
    names = _default_var_names(3)
    lap = laplace_3d()
    d = [_unit_diff(3, i) for i in range(3)]
    out: dict[tuple[str, str, str], PDEOperator] = {}
    for i in range(3):
        for j in range(3):
            for k in range(3):
                op = -2 * (d[i] * d[j] * d[k])
                if i == j:
                    op = op + d[k] * lap
                if i == k:
                    op = op + d[j] * lap
                if j == k:
                    op = op + d[i] * lap
                out[(names[i], names[j], names[k])] = op
    return out


def kelvin_op(
    mu: Any = None, nu: Any = None, dim: int = 3
) -> dict[tuple[str, str], PDEOperator]:
    """Navier/Kelvin elasticity lifting operator on biharmonic :math:`G(r) = r`.

    :math:`K_{ij} = \\frac{1}{2\\mu}\\left(\\delta_{ij}\\Delta -
    \\frac{1}{2(1-\\nu)} \\partial_i\\partial_j\\right)`, producing
    :math:`K_{ij} r = \\frac{1}{4\\mu(1-\\nu)}\\left((3-4\\nu)\\frac{\\delta_{ij}}{r}
    + \\frac{r_i r_j}{r^3}\\right)`.
    """
    mu_s = sp.Symbol("mu", positive=True) if mu is None else _to_sympy(mu)
    nu_s = sp.Symbol("nu", real=True) if nu is None else _to_sympy(nu)
    names = _default_var_names(dim)
    lap = laplace_3d() if dim == 3 else laplace_2d()
    c_div = sp.Integer(1) / (2 * (1 - nu_s))
    scale = sp.Integer(1) / (2 * mu_s)
    out: dict[tuple[str, str], PDEOperator] = {}
    for i in range(dim):
        for j in range(dim):
            didj = _unit_diff(dim, i) * _unit_diff(dim, j)
            inner = (lap - c_div * didj) if i == j else (-c_div * didj)
            out[(names[i], names[j])] = scale * inner
    return out


def maxwell_curl_op() -> dict[tuple[str, str], PDEOperator]:
    """3D Maxwell curl dyadic :math:`\\sum_j \\varepsilon_{ijm} \\partial_j`."""
    names = ("x", "y", "z")
    d = [_unit_diff(3, i) for i in range(3)]
    levi_civita = {
        (0, 1, 2): 1,
        (1, 2, 0): 1,
        (2, 0, 1): 1,
        (0, 2, 1): -1,
        (2, 1, 0): -1,
        (1, 0, 2): -1,
    }
    out: dict[tuple[str, str], PDEOperator] = {}
    for i in range(3):
        for m in range(3):
            op = PDEOperator({}, dim=3)
            for j in range(3):
                eps = levi_civita.get((i, j, m), 0)
                if eps != 0:
                    op = op + eps * d[j]
            out[(names[i], names[m])] = op
    return out


def _build_param_subs(
    operator: PDEOperator,
    params: Mapping[str | sp.Symbol, float | complex] | None,
) -> dict[sp.Symbol, Any]:
    if not params:
        return {}
    by_name = {s.name: s for s in operator.params}
    subs: dict[sp.Symbol, Any] = {}
    for k, v in params.items():
        if isinstance(k, sp.Symbol):
            subs[k] = v
        elif k in by_name:
            subs[by_name[k]] = v
        else:
            subs[sp.Symbol(str(k))] = v
    return subs
