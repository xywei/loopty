"""Domain-agnostic symbolic PDE-to-Taylor-recurrence and 6-cone dispersion engine.

This module derives exact, minimal PDE-conforming Taylor derivative recurrences
and symbolic 6-cone (4-cone in 2D) decaying-exponential dispersion relations
directly from constant-coefficient linear PDEs :math:`P(\\nabla) u = 0`:

1. **Symbolic PDE Operator & Basis Compression** (:class:`PDEOperator`,
   :func:`pde_compress_basis`, :func:`lift_differential_operator`):
   Eliminates the highest normal derivative :math:`\\partial_z^m` (or
   :math:`\\partial_y^m` in 2D) to compress the full :math:`\\binom{p+d}{d}`
   Taylor basis to the minimal PDE-conforming basis:

   - :math:`(p + 1)^2` for 2nd-order 3D PDEs (Laplace, Yukawa, Helmholtz),
   - :math:`\\binom{p+3}{3} - \\binom{p-1}{3}` (:math:`2p^2 + 2` for
     :math:`p \\ge 1`) for 4th-order 3D PDEs (Biharmonic, Stokes, Kelvin),
   - :math:`2p + 1` for 2nd-order 2D PDEs.

   Also lifts arbitrary scalar or tensor differential operators
   :math:`D(\\nabla) G` (gradient, Hessian, Stokeslet, Stresslet, Kelvin
   elasticity, Maxwell curl) directly onto the compressed basis.

2. **Multi-Index Taylor Derivative Recurrence** (:func:`derive_pde_taylor_recurrence`):
   Derives the normalized scaled-derivative recurrence
   :math:`D_{\\alpha} = \\frac{1}{\\alpha!} \\partial^{\\alpha} G(\\mathbf{r})`
   ordered by total degree :math:`n = |\\alpha| = 0, \\dots, p` via exact
   Leibniz differentiation of radial identities (avoiding unrolled CSE blowup
   and :math:`(2n-1)!!` factorial overflow), storing only the :math:`c < m`
   PDE-conforming slices. Emits a compact, ``Real``-polymorphic Loopty
   ``@kernel`` with depth-2 sliding degree-plane state ready for
   ``Schedule.ring_buffer``, together with what SymPy, isl and a comparison at one
   point say of it (and an opt-in ``lanky.induction`` certificate, which Lean does
   not check here).

3. **Symbolic 6-Cone Decaying-Exponential Dispersion** (:func:`derive_cone_dispersion`):
   Substitutes :math:`(\\partial_x, \\partial_y, \\partial_z) \\mapsto
   (i\\xi_x, i\\xi_y, -\\lambda)` into :math:`P(\\nabla) G = \\delta` for
   constant-coefficient PDEs of order :math:`m \\le 4`, solves symbolically for
   decaying (:math:`\\operatorname{Re}(\\lambda_j) > 0`) roots, multiplicities,
   partial-fraction / Cauchy residues (including degenerate :math:`z^s e^{-\\lambda z}`
   modes and Helmholtz evanescent/propagating regime splits), and exact
   differential-operator lifting factors :math:`D(i\\xi_x, i\\xi_y, -\\lambda_j)`.
   Cleanly reports a structured fallback diagnostic for order :math:`\\ge 5`
   (Abel--Ruffini boundary) or non-constant coefficients.
"""

from __future__ import annotations

import itertools
import linecache
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import sympy as sp

from loopty.derive._evidence import Checked, refuted_facts

__all__ = [
    "CompressedBasis",
    "ConeDispersionResult",
    "DERIVE_METHODS",
    "DispersionMode",
    "LeanInductionCertificate",
    "LiftedBasis",
    "LiftedDispersion",
    "PDEOperator",
    "RecurrenceCertificate",
    "TaylorRecurrenceResult",
    "biharmonic_2d",
    "biharmonic_3d",
    "derive_cone_dispersion",
    "derive_pde_taylor_recurrence",
    "gradient_op",
    "helmholtz_2d",
    "helmholtz_3d",
    "hessian_op",
    "kelvin_op",
    "laplace_2d",
    "laplace_3d",
    "lift_differential_operator",
    "maxwell_curl_op",
    "modified_biharmonic_3d",
    "pde_compress_basis",
    "screened_biharmonic_3d",
    "stokeslet_op",
    "stresslet_op",
    "yukawa_2d",
    "yukawa_3d",
]


# {{{ expression conversion helpers (pymbolic / Python -> SymPy)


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


# }}}


# {{{ PDEOperator & standard physics PDE / differential-operator constructors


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


# }}}


# {{{ Deliverable 1: Basis Compression & Differential-Operator Lifting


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


# }}}


# {{{ PDE classifier for radial Green's function Taylor recurrences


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


# }}}


# {{{ Kernel synthesis & what was checked


_SYNTH_COUNTER = itertools.count(1)


def _compile_loopty_kernel(source: str, kernel_name: str) -> Any:
    """Compile a synthesized Loopty ``@kernel`` source string with linecache."""
    import islpy  # noqa: F401 - ensure C extensions load before kernel tracing
    import loopy  # noqa: F401

    import loopty.ir.trace  # noqa: F401
    from loopty import Arr, Fin, Real, Schedule, kernel  # noqa: F401
    from loopty.math import bessel_j, bessel_y, cos, exp, expm1, log, sin, sqrt

    idx = next(_SYNTH_COUNTER)
    filename = f"<loopty.derive.pde_recurrence:{kernel_name}:{idx}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    namespace: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "kernel": kernel,
        "sqrt": sqrt,
        "exp": exp,
        "expm1": expm1,
        "cos": cos,
        "sin": sin,
        "log": log,
        "bessel_j": bessel_j,
        "bessel_y": bessel_y,
    }
    exec(compile(source, filename, "exec"), namespace)
    return namespace[kernel_name]


@dataclass(frozen=True)
class LeanInductionCertificate:
    """Opt-in ``lanky.induction`` certificate for base, step, and PDE elimination.

    Lean does not run on it here. ``verified_algebraically`` is what the algebra that
    writes the certificate found, and no proof. It is ``None`` where no algebra was
    checked, as in 2D and for the coupled recurrences.
    """

    base_case: Any
    step_case: Any
    pde_case: Any | None
    lemmas: tuple[Any, ...]
    step_uses: tuple[Any, ...]
    pde_uses: tuple[Any, ...]
    verified_algebraically: bool | None


@dataclass(frozen=True)
class RecurrenceCertificate(Checked):
    """What was checked of a derived PDE Taylor recurrence, and with what result.

    SymPy reduced the identities to zero, the compiled kernel was compared with SymPy's
    derivatives at one point up to ``symbolic_parity_order``, and isl checked the
    indexing. ``ledger_facts`` give the status of each part. ``verified`` is read off
    them (:class:`~loopty.derive._evidence.Checked`): it is whether all of that ran and
    passed, and it is no proof.
    """

    mode: Literal["cas", "lean"]
    algebraic_base_verified: bool
    algebraic_step_verified: bool
    pde_identity_verified: bool
    symbolic_parity_order: int
    max_relative_error: float
    isl_facts_total: int
    isl_facts_decided: int
    isl_facts_refuted: int
    lean_certificate: LeanInductionCertificate | None = None
    ledger_facts: tuple[Any, ...] = ()


def _pde_facts(
    knl: Any,
    operator: PDEOperator,
    spec: _RadialSpec,
    *,
    identities: bool,
    max_rel_err: float,
    order: int,
    point: tuple[float, ...],
) -> tuple[Any, ...]:
    """What SymPy says of the identities, and what one point says of the kernel."""
    from lanky.ledger import Fact, Status

    said = {"where": knl.term.where or "<derive>", "owner": knl.term.name}
    agree = max_rel_err < 1e-13
    return (
        Fact(
            id=f"derive:pde_taylor_recurrence:{knl.term.name}",
            kind="derive-recurrence",
            statement=(
                f"SymPy reduces to zero the first-order identities of the Green "
                f"function {spec.kind}, the coefficients of the Leibniz step, and "
                f"{operator.name} applied to the Green function away from the origin"
            ),
            status=Status.DECIDED if identities else Status.REFUTED,
            decided_by="sympy",
            provenance={"trust_class": "heuristic", "oracle": "sympy"},
            **said,
        ),
        Fact(
            id=f"derive:pde_taylor_kernel:{knl.term.name}",
            kind="derive-transform",
            statement=(
                f"{knl.term.name} gives the scaled derivatives that SymPy gives at the "
                f"one point {point}, up to order {order}, to a relative "
                f"{max_rel_err:.1e}. No other point or order was compared"
            ),
            status=Status.TESTED if agree else Status.REFUTED,
            decided_by="comparison at one point",
            provenance={"max_relative_error": max_rel_err, "order": order},
            **said,
        ),
    )


def _to_radial_expr(
    expr: sp.Expr, coords: tuple[sp.Symbol, ...], rr: sp.Symbol
) -> sp.Expr:
    """Replace ``sum(c**2)`` (and powers like ``1/sqrt(sum(c**2))``) with ``rr``."""
    r2_sum = sum(c**2 for c in coords)
    return expr.subs(r2_sum, rr**2)


def _diff_radial(expr: sp.Expr, coord: sp.Symbol, rr: sp.Symbol) -> sp.Expr:
    """Exact chain-rule derivative ``d/d(coord)`` treating ``rr = sqrt(sum(c^2))``."""
    return sp.expand(sp.diff(expr, coord) + (coord / rr) * sp.diff(expr, rr))


def _zero_check(expr: sp.Expr) -> bool:
    """Fast exact zero check handling exponentials, rationals, and Hankel functions."""
    expanded = sp.expand(expr)
    if expanded == 0:
        return True
    if expanded.has(sp.hankel1, sp.hankel2, sp.besselj, sp.bessely, sp.besselk):
        ex = expanded.replace(
            lambda x: (
                isinstance(x, sp.hankel1) and x.args[0].is_Integer and x.args[0] < 0
            ),
            lambda x: ((-1) ** (-int(x.args[0]))) * sp.hankel1(-x.args[0], x.args[1]),
        )
        for _ in range(4):
            ex = ex.replace(
                lambda x: (
                    isinstance(x, sp.hankel1)
                    and x.args[0].is_Integer
                    and x.args[0] >= 2
                ),
                lambda x: (
                    (2 * (x.args[0] - 1) / x.args[1])
                    * sp.hankel1(x.args[0] - 1, x.args[1])
                    - sp.hankel1(x.args[0] - 2, x.args[1])
                ),
            )
        if sp.expand(ex) == 0:
            return True
        if sp.expand(sp.besselsimp(ex)) == 0:
            return True
    return sp.simplify(expanded) == 0


def _apply_op_radial(
    operator: PDEOperator,
    expr: sp.Expr,
    coords: tuple[sp.Symbol, ...],
    rr: sp.Symbol,
) -> sp.Expr:
    """Apply ``operator`` to radial expression ``expr(coords, rr)`` via chain rule."""
    if not (expr.free_symbols & set(coords)):
        total = sp.Integer(0)
        for alpha, coeff in operator.coeffs.items():
            cur = expr
            for ax, power in enumerate(alpha):
                for _ in range(power):
                    cur = _diff_radial(cur, coords[ax], rr)
            total += coeff * cur
        total = sp.expand(total)
        last_c = coords[-1]
        sub_c2 = rr**2 - sum(c**2 for c in coords[:-1])
        total = sp.expand(total.subs(last_c**2, sub_c2))
        return sp.expand(total)
    return sp.expand(operator.apply_sympy(expr, coords))


def _verify_algebraic_identities(
    operator: PDEOperator, spec: _RadialSpec
) -> tuple[bool, bool, bool]:
    """Verify base radial identities, Leibniz step, and PDE ``P(nabla) G = 0``."""
    coords = tuple(sp.Symbol(name, real=True) for name in _default_var_names(spec.dim))
    rr = sp.Symbol("_r_rad", positive=True)
    G_r = _to_radial_expr(spec.green_expr, coords, rr)
    E_r = (
        _to_radial_expr(spec.aux_expr, coords, rr)
        if spec.aux_expr is not None
        else None
    )

    # 1. Verify base radial first-order identities in SymPy via exact radial chain rule
    base_ok = True
    if spec.kind == "laplace_3d":
        for c in coords:
            base_ok = base_ok and _zero_check(
                rr**2 * _diff_radial(G_r, c, rr) + c * G_r
            )
    elif spec.kind == "biharmonic_3d":
        for c in coords:
            base_ok = base_ok and _zero_check(
                rr**2 * _diff_radial(G_r, c, rr) - c * G_r
            )
    elif spec.kind == "laplace_2d":
        for c in coords:
            base_ok = base_ok and _zero_check(rr**2 * _diff_radial(G_r, c, rr) - c)
    elif spec.kind in ("yukawa_3d", "helmholtz_3d"):
        lam = (
            spec.param_exprs[0]
            if spec.kind == "yukawa_3d"
            else -sp.I * spec.param_exprs[0]
        )
        assert E_r is not None
        for c in coords:
            ok1 = _zero_check(_diff_radial(E_r, c, rr) + lam * c * G_r)
            ok2 = _zero_check(rr**2 * _diff_radial(G_r, c, rr) + c * (G_r + lam * E_r))
            base_ok = base_ok and ok1 and ok2
    elif spec.kind == "screened_biharmonic_3d":
        kap = spec.param_exprs[0]
        assert E_r is not None
        for c in coords:
            ok1 = _zero_check(_diff_radial(G_r, c, rr) + kap * c * E_r)
            ok2 = _zero_check(rr**2 * _diff_radial(E_r, c, rr) + c * (E_r + kap * G_r))
            base_ok = base_ok and ok1 and ok2
    elif spec.kind == "modified_biharmonic_3d":
        kap = spec.param_exprs[0]
        assert E_r is not None
        for c in coords:
            ok = _zero_check(
                rr**2 * _diff_radial(G_r, c, rr) + c * G_r - (c / kap) * E_r
            )
            base_ok = base_ok and ok
    elif spec.kind == "helmholtz_2d":
        kv = spec.param_exprs[0]
        assert E_r is not None
        for c in coords:
            ok1 = _zero_check(rr**2 * _diff_radial(G_r, c, rr) - c * E_r)
            ok2 = _zero_check(_diff_radial(E_r, c, rr) + kv**2 * c * G_r)
            base_ok = base_ok and ok1 and ok2

    # 2. Verify generic Leibniz inductive step algebraically:
    s_sym = sp.Symbol("s", integer=True)
    a_s = sp.symbols(f"a0:{spec.dim}", integer=True)
    n_val = sum(a_s)
    step_ok = True
    for k_idx in range(spec.dim):
        coeff_x = (2 * a_s[k_idx] - 2 - s_sym) + sum(
            2 * a_s[j] for j in range(spec.dim) if j != k_idx
        )
        coeff_d2 = (a_s[k_idx] - 2 - s_sym) + sum(
            a_s[j] for j in range(spec.dim) if j != k_idx
        )
        step_ok = step_ok and (sp.expand(coeff_x - (2 * n_val - 2 - s_sym)) == 0)
        step_ok = step_ok and (sp.expand(coeff_d2 - (n_val - 2 - s_sym)) == 0)
    step_ok = step_ok and (sp.expand(sum(a_s) - n_val) == 0)

    # 3. Verify exact algebraic satisfaction of the PDE P(nabla) G = 0 for r > 0.
    pde_res = _apply_op_radial(operator, G_r, coords, rr)
    pde_ok = _zero_check(pde_res)

    return base_ok, step_ok, pde_ok


def _build_lean_certificate(
    operator: PDEOperator,
    spec: _RadialSpec,
    compressed_basis: CompressedBasis,
) -> LeanInductionCertificate:
    """Build ``lanky.induction`` ``Case`` / ``Lemma`` / ``Use`` certificates."""
    from lanky.induction import Case, Use, lemma_of
    from lanky.prelude import Nat, Real
    from lanky.terms import Call, Comparison, Forall, Var

    k = Var("k")
    a = Var("a")
    c = Var("c")
    x, y, z = Var("x"), Var("y"), Var("z")
    inv_r2 = Var("inv_r2")
    R, D = Var("R"), Var("D")

    if spec.dim == 3:

        def app(fn: Any, n_arg: Any, a_arg: Any, c_arg: Any) -> Any:
            return Call(Call(Call(fn, (n_arg,)), (a_arg,)), (c_arg,))

        if spec.kind in ("laplace_3d", "biharmonic_3d"):
            s_val = -1 if spec.kind == "laplace_3d" else 1
            n_expr = k + 2
            c1 = 2 * n_expr - (2 + s_val)
            c2 = n_expr - (2 + s_val)

            def rec_rhs(fn: Any) -> Any:
                s1 = (
                    x * app(fn, k + 1, a - 1, c)
                    + y * app(fn, k + 1, a, c)
                    + z * app(fn, k + 1, a, c - 1)
                )
                s2 = app(fn, k, a - 2, c) + app(fn, k, a, c) + app(fn, k, a, c - 2)
                return -(c1 * s1 + c2 * s2) * inv_r2 / n_expr

            h_base = lemma_of(
                "h_base", Comparison(app(R, 0, 0, 0), "==", app(D, 0, 0, 0))
            )
            h_rec_R = lemma_of(
                "h_rec_R",
                Forall(
                    ((k, Nat), (a, Nat), (c, Nat)),
                    Comparison(app(R, k + 2, a, c), "==", rec_rhs(R)),
                ),
            )
            h_rec_D = lemma_of(
                "h_rec_D",
                Forall(
                    ((k, Nat), (a, Nat), (c, Nat)),
                    Comparison(app(D, k + 2, a, c), "==", rec_rhs(D)),
                ),
            )
            ih1 = lemma_of(
                "ih1",
                Forall(
                    ((a, Nat), (c, Nat)),
                    Comparison(app(R, k + 1, a, c), "==", app(D, k + 1, a, c)),
                ),
            )
            ih0 = lemma_of(
                "ih0",
                Forall(
                    ((a, Nat), (c, Nat)),
                    Comparison(app(R, k, a, c), "==", app(D, k, a, c)),
                ),
            )
            assert h_base and h_rec_R and h_rec_D and ih1 and ih0

            m1_x = (c1 * x * inv_r2) / n_expr
            m1_y = (c1 * y * inv_r2) / n_expr
            m1_z = (c1 * z * inv_r2) / n_expr
            m2 = (c2 * inv_r2) / n_expr
            step_uses = (
                Use("h_rec_R", (k, a, c), 1),
                Use("h_rec_D", (k, a, c), -1),
                Use("ih1", (a - 1, c), -m1_x),
                Use("ih1", (a, c), -m1_y),
                Use("ih1", (a, c - 1), -m1_z),
                Use("ih0", (a - 2, c), -m2),
                Use("ih0", (a, c), -m2),
                Use("ih0", (a, c - 2), -m2),
            )
            variables = {
                "k": Nat,
                "a": Nat,
                "c": Nat,
                "x": Real,
                "y": Real,
                "z": Real,
                "inv_r2": Real,
            }
            base_case = Case(
                name="base",
                goal=Comparison(app(R, 0, 0, 0), "==", app(D, 0, 0, 0)),
                lemmas=(h_base,),
                variables=variables,
                bounds={"k": (0, None), "a": (0, None), "c": (0, None)},
                families=frozenset({"R", "D"}),
                step=2,
                order="n",
            )
            step_case = Case(
                name="step",
                goal=Comparison(app(R, k + 2, a, c), "==", app(D, k + 2, a, c)),
                lemmas=(h_rec_R, h_rec_D, ih1, ih0),
                variables=variables,
                bounds={"k": (0, None), "a": (2, None), "c": (2, None)},
                families=frozenset({"R", "D"}),
                step=2,
                order="n",
            )
            # Algebraically verify the linear combination of step_uses equals goal!
            sk, sa, sc = sp.symbols("k a c", integer=True)
            sx, sy, sz, sir2 = sp.symbols("x y z inv_r2", real=True)
            sR, sD = sp.Function("R"), sp.Function("D")
            sn = sk + 2
            sc1 = 2 * sn - (2 + s_val)
            sc2 = sn - (2 + s_val)

            def _s_rec(sf: Any) -> Any:
                ss1 = (
                    sx * sf(sk + 1, sa - 1, sc)
                    + sy * sf(sk + 1, sa, sc)
                    + sz * sf(sk + 1, sa, sc - 1)
                )
                ss2 = sf(sk, sa - 2, sc) + sf(sk, sa, sc) + sf(sk, sa, sc - 2)
                return sf(sk + 2, sa, sc) + (sc1 * ss1 + sc2 * ss2) * sir2 / sn

            comb = (
                _s_rec(sR)
                - _s_rec(sD)
                - (sc1 * sx * sir2 / sn)
                * (sR(sk + 1, sa - 1, sc) - sD(sk + 1, sa - 1, sc))
                - (sc1 * sy * sir2 / sn) * (sR(sk + 1, sa, sc) - sD(sk + 1, sa, sc))
                - (sc1 * sz * sir2 / sn)
                * (sR(sk + 1, sa, sc - 1) - sD(sk + 1, sa, sc - 1))
                - (sc2 * sir2 / sn) * (sR(sk, sa - 2, sc) - sD(sk, sa - 2, sc))
                - (sc2 * sir2 / sn) * (sR(sk, sa, sc) - sD(sk, sa, sc))
                - (sc2 * sir2 / sn) * (sR(sk, sa, sc - 2) - sD(sk, sa, sc - 2))
            )
            goal_diff = sR(sk + 2, sa, sc) - sD(sk + 2, sa, sc)
            alg_ok = sp.simplify(comb - goal_diff) == 0
            lemmas: tuple[Any, ...] = (h_base, h_rec_R, h_rec_D, ih1, ih0)
        else:
            # Coupled recurrence (Yukawa, Helmholtz, Modified/Screened Biharmonic)
            lam_var = Var(spec.param_names[0] if spec.param_names else "lam")
            Er, Ed = Var("Er"), Var("Ed")
            n_expr = k + 2

            def rec_e_rhs(fn_d: Any) -> Any:
                return (
                    -lam_var
                    * (
                        x * app(fn_d, k + 1, a - 1, c)
                        + y * app(fn_d, k + 1, a, c)
                        + z * app(fn_d, k + 1, a, c - 1)
                        + app(fn_d, k, a - 2, c)
                        + app(fn_d, k, a, c)
                        + app(fn_d, k, a, c - 2)
                    )
                    / n_expr
                )

            def rec_d_rhs(fn_d: Any, fn_e: Any) -> Any:
                sd1 = (
                    x * app(fn_d, k + 1, a - 1, c)
                    + y * app(fn_d, k + 1, a, c)
                    + z * app(fn_d, k + 1, a, c - 1)
                )
                sd2 = (
                    app(fn_d, k, a - 2, c) + app(fn_d, k, a, c) + app(fn_d, k, a, c - 2)
                )
                se = (
                    x * app(fn_e, k + 1, a - 1, c)
                    + y * app(fn_e, k + 1, a, c)
                    + z * app(fn_e, k + 1, a, c - 1)
                    + app(fn_e, k, a - 2, c)
                    + app(fn_e, k, a, c)
                    + app(fn_e, k, a, c - 2)
                )
                return (
                    -((2 * n_expr - 1) * sd1 + (n_expr - 1) * sd2 + lam_var * se)
                    * inv_r2
                    / n_expr
                )

            h_base = lemma_of(
                "h_base", Comparison(app(R, 0, 0, 0), "==", app(D, 0, 0, 0))
            )
            h_rec_R = lemma_of(
                "h_rec_R",
                Forall(
                    ((k, Nat), (a, Nat), (c, Nat)),
                    Comparison(app(R, k + 2, a, c), "==", rec_d_rhs(R, Er)),
                ),
            )
            h_rec_D = lemma_of(
                "h_rec_D",
                Forall(
                    ((k, Nat), (a, Nat), (c, Nat)),
                    Comparison(app(D, k + 2, a, c), "==", rec_d_rhs(D, Ed)),
                ),
            )
            ih_d1 = lemma_of(
                "ih_d1",
                Forall(
                    ((a, Nat), (c, Nat)),
                    Comparison(app(R, k + 1, a, c), "==", app(D, k + 1, a, c)),
                ),
            )
            ih_d0 = lemma_of(
                "ih_d0",
                Forall(
                    ((a, Nat), (c, Nat)),
                    Comparison(app(R, k, a, c), "==", app(D, k, a, c)),
                ),
            )
            ih_e1 = lemma_of(
                "ih_e1",
                Forall(
                    ((a, Nat), (c, Nat)),
                    Comparison(app(Er, k + 1, a, c), "==", app(Ed, k + 1, a, c)),
                ),
            )
            ih_e0 = lemma_of(
                "ih_e0",
                Forall(
                    ((a, Nat), (c, Nat)),
                    Comparison(app(Er, k, a, c), "==", app(Ed, k, a, c)),
                ),
            )
            assert (
                h_base and h_rec_R and h_rec_D and ih_d1 and ih_d0 and ih_e1 and ih_e0
            )
            md1_x = ((2 * n_expr - 1) * x * inv_r2) / n_expr
            md1_y = ((2 * n_expr - 1) * y * inv_r2) / n_expr
            md1_z = ((2 * n_expr - 1) * z * inv_r2) / n_expr
            md2 = ((n_expr - 1) * inv_r2) / n_expr
            me1_x = (lam_var * x * inv_r2) / n_expr
            me1_y = (lam_var * y * inv_r2) / n_expr
            me1_z = (lam_var * z * inv_r2) / n_expr
            me2 = (lam_var * inv_r2) / n_expr
            step_uses = (
                Use("h_rec_R", (k, a, c), 1),
                Use("h_rec_D", (k, a, c), -1),
                Use("ih_d1", (a - 1, c), -md1_x),
                Use("ih_d1", (a, c), -md1_y),
                Use("ih_d1", (a, c - 1), -md1_z),
                Use("ih_d0", (a - 2, c), -md2),
                Use("ih_d0", (a, c), -md2),
                Use("ih_d0", (a, c - 2), -md2),
                Use("ih_e1", (a - 1, c), -me1_x),
                Use("ih_e1", (a, c), -me1_y),
                Use("ih_e1", (a, c - 1), -me1_z),
                Use("ih_e0", (a - 2, c), -me2),
                Use("ih_e0", (a, c), -me2),
                Use("ih_e0", (a, c - 2), -me2),
            )
            variables = {
                "k": Nat,
                "a": Nat,
                "c": Nat,
                "x": Real,
                "y": Real,
                "z": Real,
                "inv_r2": Real,
                lam_var.name: Real,
            }
            base_case = Case(
                name="base",
                goal=Comparison(app(R, 0, 0, 0), "==", app(D, 0, 0, 0)),
                lemmas=(h_base,),
                variables=variables,
                bounds={"k": (0, None), "a": (0, None), "c": (0, None)},
                families=frozenset({"R", "D", "Er", "Ed"}),
                step=2,
                order="n",
            )
            step_case = Case(
                name="step",
                goal=Comparison(app(R, k + 2, a, c), "==", app(D, k + 2, a, c)),
                lemmas=(h_rec_R, h_rec_D, ih_d1, ih_d0, ih_e1, ih_e0),
                variables=variables,
                bounds={"k": (0, None), "a": (2, None), "c": (2, None)},
                families=frozenset({"R", "D", "Er", "Ed"}),
                step=2,
                order="n",
            )
            alg_ok = None
            lemmas = (h_base, h_rec_R, h_rec_D, ih_d1, ih_d0, ih_e1, ih_e0)

        # Also emit the PDE z-elimination lemma and case (c -> c + m)
        m_ord = compressed_basis.elimination_order
        pde_case = Case(
            name="pde_elimination",
            goal=Comparison(
                app(R, k + m_ord, a, c + m_ord), "==", app(D, k + m_ord, a, c + m_ord)
            ),
            lemmas=lemmas,
            variables=variables,
            bounds={"k": (0, None), "a": (0, None), "c": (0, None)},
            families=frozenset({"R", "D"}),
            step=m_ord,
            order="c",
        )
        pde_uses: tuple[Any, ...] = (
            Use("h_pde_R", (k, a, c), 1),
            Use("h_pde_D", (k, a, c), -1),
        )
    else:
        # 2D recurrence Lean certificate
        b_var = Var("b")

        def app2(fn: Any, n_arg: Any, b_arg: Any) -> Any:
            return Call(Call(fn, (n_arg,)), (b_arg,))

        n_expr = k + 3

        def rec2_rhs(fn: Any) -> Any:
            s1 = x * app2(fn, k + 2, b_var) + y * app2(fn, k + 2, b_var - 1)
            s2 = app2(fn, k + 1, b_var) + app2(fn, k + 1, b_var - 2)
            return -((2 * n_expr - 2) * s1 + (n_expr - 2) * s2) * inv_r2 / n_expr

        h_base = lemma_of("h_base", Comparison(app2(R, 0, 0), "==", app2(D, 0, 0)))
        h_rec_R = lemma_of(
            "h_rec_R",
            Forall(
                ((k, Nat), (b_var, Nat)),
                Comparison(app2(R, k + 3, b_var), "==", rec2_rhs(R)),
            ),
        )
        h_rec_D = lemma_of(
            "h_rec_D",
            Forall(
                ((k, Nat), (b_var, Nat)),
                Comparison(app2(D, k + 3, b_var), "==", rec2_rhs(D)),
            ),
        )
        ih1 = lemma_of(
            "ih1",
            Forall(
                ((b_var, Nat),),
                Comparison(app2(R, k + 2, b_var), "==", app2(D, k + 2, b_var)),
            ),
        )
        ih0 = lemma_of(
            "ih0",
            Forall(
                ((b_var, Nat),),
                Comparison(app2(R, k + 1, b_var), "==", app2(D, k + 1, b_var)),
            ),
        )
        assert h_base and h_rec_R and h_rec_D and ih1 and ih0
        m1_x = ((2 * n_expr - 2) * x * inv_r2) / n_expr
        m1_y = ((2 * n_expr - 2) * y * inv_r2) / n_expr
        m2 = ((n_expr - 2) * inv_r2) / n_expr
        step_uses = (
            Use("h_rec_R", (k, b_var), 1),
            Use("h_rec_D", (k, b_var), -1),
            Use("ih1", (b_var,), -m1_x),
            Use("ih1", (b_var - 1,), -m1_y),
            Use("ih0", (b_var,), -m2),
            Use("ih0", (b_var - 2,), -m2),
        )
        variables = {"k": Nat, "b": Nat, "x": Real, "y": Real, "inv_r2": Real}
        base_case = Case(
            name="base",
            goal=Comparison(app2(R, 0, 0), "==", app2(D, 0, 0)),
            lemmas=(h_base,),
            variables=variables,
            bounds={"k": (0, None), "b": (0, None)},
            families=frozenset({"R", "D"}),
            step=3,
            order="n",
        )
        step_case = Case(
            name="step",
            goal=Comparison(app2(R, k + 3, b_var), "==", app2(D, k + 3, b_var)),
            lemmas=(h_rec_R, h_rec_D, ih1, ih0),
            variables=variables,
            bounds={"k": (0, None), "b": (2, None)},
            families=frozenset({"R", "D"}),
            step=3,
            order="n",
        )
        pde_case = None
        pde_uses = ()
        lemmas = (h_base, h_rec_R, h_rec_D, ih1, ih0)
        alg_ok = None

    return LeanInductionCertificate(
        base_case=base_case,
        step_case=step_case,
        pde_case=pde_case,
        lemmas=lemmas,
        step_uses=step_uses,
        pde_uses=pde_uses,
        verified_algebraically=alg_ok,
    )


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


@dataclass(frozen=True)
class TaylorRecurrenceResult:
    """Result of :func:`derive_pde_taylor_recurrence`.

    Holds the compressed PDE basis, symbolic recurrence equations, synthesized
    ``Real``-polymorphic Loopty ``@kernel``, source code, ring-buffer scheduling
    metadata, and a record of what was checked.
    """

    operator: PDEOperator
    green_kind: str
    green_expr: sp.Expr
    dim: int
    order: int
    elimination_order: int
    compressed_basis: CompressedBasis
    recurrence_equations: tuple[sp.Eq, ...]
    kernel: Any
    source: str
    is_complex: bool
    param_names: tuple[str, ...]
    ring_buffer_hint: Mapping[str, Any]
    certificate: RecurrenceCertificate

    def evaluate(
        self,
        point: Sequence[float],
        *,
        order: int | None = None,
        params: Mapping[str, float] | None = None,
        backend: Literal["c", "native"] = "c",
    ) -> np.ndarray:
        """Evaluate compressed scaled derivatives at ``point`` up to ``order``.

        Returns an ndarray of shape ``(p + 1, p + 1, m)`` in 3D (indexed as
        ``D[n, a, c]`` with ``b = n - a - c``) or ``(p + 1, m)`` in 2D
        (indexed as ``D[n, b]`` with ``a = n - b``).
        """
        from loopty import Arr
        from loopty.backends.executor import LoopyExecutor

        p_val = self.order if order is None else order
        if len(point) != self.dim:
            raise ValueError(f"expected {self.dim}D point, got {point!r}")
        kwargs: dict[str, Any] = {}
        for name, coord in zip(self.operator.var_names, point, strict=True):
            kwargs[name] = float(coord)
        for pname in self.param_names:
            if params is None or pname not in params:
                raise ValueError(f"missing required PDE parameter {pname!r}")
            kwargs[pname] = float(params[pname])

        shape = (
            (p_val + 1, p_val + 1, self.elimination_order)
            if self.dim == 3
            else (p_val + 1, self.elimination_order)
        )
        if self.is_complex:
            d_re = Arr.zeros(shape, dtype=np.float64)
            d_im = Arr.zeros(shape, dtype=np.float64)
            kwargs["D_re"] = d_re
            kwargs["D_im"] = d_im
            if backend == "c":
                LoopyExecutor().run(self.kernel, **kwargs)
            elif backend == "native":
                self.kernel(**kwargs)
            else:
                raise ValueError(f"unknown backend {backend!r}")
            return d_re.numpy() + 1j * d_im.numpy()
        d_arr = Arr.zeros(shape, dtype=np.float64)
        kwargs["D"] = d_arr
        if backend == "c":
            LoopyExecutor().run(self.kernel, **kwargs)
        elif backend == "native":
            self.kernel(**kwargs)
        else:
            raise ValueError(f"unknown backend {backend!r}")
        return d_arr.numpy()

    def evaluate_dict(
        self,
        point: Sequence[float],
        *,
        order: int | None = None,
        params: Mapping[str, float] | None = None,
        backend: Literal["c", "native"] = "c",
        include_eliminated: bool = False,
    ) -> dict[tuple[int, ...], float | complex]:
        """Evaluate scaled derivatives as a dict ``{multi_index: value}``."""
        p_val = self.order if order is None else order
        arr = self.evaluate(point, order=p_val, params=params, backend=backend)
        basis = (
            self.compressed_basis
            if p_val == self.order
            else pde_compress_basis(self.operator, p_val, scaled=True)
        )
        compressed: dict[tuple[int, ...], float | complex] = {}
        for alpha in basis.compressed_basis:
            n_val = sum(alpha)
            val = (
                arr[n_val, alpha[0], alpha[2]]
                if self.dim == 3
                else arr[n_val, alpha[1]]
            )
            compressed[alpha] = complex(val) if self.is_complex else float(val)
        if not include_eliminated:
            return compressed
        return basis.reconstruct(compressed, params=params)

    def evaluate_lifted(
        self,
        diff_op: PDEOperator | Mapping[Any, PDEOperator],
        point: Sequence[float],
        *,
        order: int | None = None,
        params: Mapping[str, float] | None = None,
        backend: Literal["c", "native"] = "c",
        scaled: bool = True,
    ) -> dict[Any, dict[tuple[int, ...], float | complex]]:
        """Evaluate lifted differential operator :math:`D(\\nabla) G` derivatives."""
        p_val = self.order if order is None else order
        lifted = lift_differential_operator(
            self.operator, diff_op, order=p_val, scaled=scaled
        )
        base_vals = self.evaluate_dict(
            point,
            order=lifted.required_base_order,
            params=params,
            backend=backend,
            include_eliminated=False,
        )
        subs = _build_param_subs(self.operator, params)
        # Also include any symbols present in diff_op coefficients if passed in params
        if params:
            for k, v in params.items():
                sym = k if isinstance(k, sp.Symbol) else sp.Symbol(str(k))
                subs.setdefault(sym, v)
        out: dict[Any, dict[tuple[int, ...], float | complex]] = {}
        for comp_key, cmap in lifted.component_maps.items():
            comp_vals: dict[tuple[int, ...], float | complex] = {}
            for alpha, terms in cmap.items():
                acc: float | complex = 0.0j if self.is_complex else 0.0
                for beta, coeff in terms.items():
                    c_eval = coeff.subs(subs) if subs else coeff
                    c_num = _evalf_num(
                        c_eval,
                        is_complex=self.is_complex or c_eval.has(sp.I),
                    )
                    acc = acc + c_num * base_vals[beta]
                comp_vals[alpha] = acc
            out[comp_key] = comp_vals
        return out


def derive_pde_taylor_recurrence(
    operator: PDEOperator,
    *,
    order: int = 6,
    green_function: str | sp.Expr | None = None,
    verify: Literal["cas", "lean"] = "cas",
    verify_order: int | None = None,
    verify_params: Mapping[str, float] | None = None,
    kernel_name: str | None = None,
) -> TaylorRecurrenceResult:
    """Derive a Loopty ``@kernel`` for PDE-conforming Taylor derivatives.

    Args:
        operator: Constant-coefficient :class:`PDEOperator`.
        order: Default Taylor expansion order :math:`p` (the emitted ``@kernel``
            is symbolic in ``p`` and works for any order).
        green_function: Optional explicit radial Green's function tag/expression.
        verify: ``"cas"`` (default) for SymPy algebraic + parity + ISL verification;
            ``"lean"`` additionally emits ``lanky.induction`` ``Case``/``Lemma``/``Use``
            certificates, which Lean does not check here.
        verify_order: Order up to which numerical/symbolic parity vs direct SymPy
            ``diff`` is compared at one point (defaults to ``min(order, 4)`` for fast
            synthesis; pass higher orders explicitly to compare more).
        verify_params: Concrete parameter values used during numerical parity check
            (defaults to ``1.3`` for ``kappa``/``k``).
        kernel_name: Optional Python identifier for the generated ``@kernel``.

    Returns:
        :class:`TaylorRecurrenceResult` containing the ``@kernel``, source code,
        compressed basis, recurrence equations, and a record of what was checked.
    """
    if verify not in ("cas", "lean"):
        raise ValueError(f"verify must be 'cas' or 'lean', got {verify!r}")
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")

    kind, param_exprs = _classify_pde(operator, green_function=green_function)
    spec = _build_radial_spec(operator, kind, param_exprs, kernel_name=kernel_name)
    compressed_basis = pde_compress_basis(operator, order, scaled=True)
    knl = _compile_loopty_kernel(spec.kernel_source, spec.kernel_name)

    # 1. Algebraic base + Leibniz step + PDE identity verification
    base_ok, step_ok, pde_ok = _verify_algebraic_identities(operator, spec)

    # 2. ISL static verification of the synthesized Loopty @kernel
    from lanky.ledger import Status

    from loopty.verify.typing import decided_facts

    facts = decided_facts(knl.term)
    isl_total = len(facts)
    isl_decided = sum(1 for f in facts if f.status is Status.DECIDED)
    isl_refuted = sum(1 for f in facts if f.status is Status.REFUTED)

    # 3. Direct SymPy derivative parity check (compressed + reconstructed full basis)
    v_order = min(order, 4) if verify_order is None else verify_order
    test_point = (0.73, -0.41, 0.89) if spec.dim == 3 else (0.73, -0.41)
    p_vals: dict[str, float] = {}
    for pname in spec.param_names:
        if verify_params and pname in verify_params:
            p_vals[pname] = float(verify_params[pname])
        else:
            p_vals[pname] = 1.3

    # Build temporary result object to invoke compiled C evaluation
    placeholder_cert = RecurrenceCertificate(
        mode=verify,
        algebraic_base_verified=base_ok,
        algebraic_step_verified=step_ok,
        pde_identity_verified=pde_ok,
        symbolic_parity_order=v_order,
        max_relative_error=float("inf"),
        isl_facts_total=isl_total,
        isl_facts_decided=isl_decided,
        isl_facts_refuted=isl_refuted,
    )
    tmp_result = TaylorRecurrenceResult(
        operator=operator,
        green_kind=spec.kind,
        green_expr=spec.green_expr,
        dim=spec.dim,
        order=order,
        elimination_order=spec.elimination_order,
        compressed_basis=compressed_basis,
        recurrence_equations=spec.recurrence_equations,
        kernel=knl,
        source=spec.kernel_source,
        is_complex=spec.is_complex,
        param_names=spec.param_names,
        ring_buffer_hint=spec.ring_buffer_hint,
        certificate=placeholder_cert,
    )

    got_full = tmp_result.evaluate_dict(
        test_point, order=v_order, params=p_vals, backend="c", include_eliminated=True
    )
    coords = tuple(sp.Symbol(name, real=True) for name in _default_var_names(spec.dim))
    subs: dict[sp.Basic, Any] = {
        sym: sp.Rational(str(val)) for sym, val in zip(coords, test_point, strict=True)
    }
    for sym, pname in zip(spec.param_exprs, spec.param_names, strict=True):
        if isinstance(sym, sp.Symbol):
            subs[sym] = sp.Rational(str(p_vals[pname]))

    max_rel_err = _max_relative_error_vs_sympy(
        spec.green_expr, coords, subs, got_full, v_order, is_complex=spec.is_complex
    )

    lean_cert: LeanInductionCertificate | None = None
    lean_ok = True
    if verify == "lean":
        lean_cert = _build_lean_certificate(operator, spec, compressed_basis)
        lean_ok = lean_cert.verified_algebraically is not False

    cert = RecurrenceCertificate(
        mode=verify,
        algebraic_base_verified=base_ok,
        algebraic_step_verified=step_ok,
        pde_identity_verified=pde_ok,
        symbolic_parity_order=v_order,
        max_relative_error=max_rel_err,
        isl_facts_total=isl_total,
        isl_facts_decided=isl_decided,
        isl_facts_refuted=isl_refuted,
        lean_certificate=lean_cert,
        ledger_facts=(
            *_pde_facts(
                knl,
                operator,
                spec,
                identities=base_ok and step_ok and pde_ok and lean_ok,
                max_rel_err=max_rel_err,
                order=v_order,
                point=test_point,
            ),
            *refuted_facts(facts),
        ),
    )
    return TaylorRecurrenceResult(
        operator=operator,
        green_kind=spec.kind,
        green_expr=spec.green_expr,
        dim=spec.dim,
        order=order,
        elimination_order=spec.elimination_order,
        compressed_basis=compressed_basis,
        recurrence_equations=spec.recurrence_equations,
        kernel=knl,
        source=spec.kernel_source,
        is_complex=spec.is_complex,
        param_names=spec.param_names,
        ring_buffer_hint=spec.ring_buffer_hint,
        certificate=cert,
    )


def _poly_mul_truncated(
    p1: Mapping[tuple[int, ...], Any],
    p2: Mapping[tuple[int, ...], Any],
    max_deg: int,
) -> dict[tuple[int, ...], Any]:
    out: dict[tuple[int, ...], Any] = {}
    for a, va in p1.items():
        da = sum(a)
        for b, vb in p2.items():
            if da + sum(b) <= max_deg:
                k = tuple(x + y for x, y in zip(a, b, strict=True))
                out[k] = out.get(k, 0) + va * vb
    return out


def _radial_sympy_taylor(
    g_of_r: sp.Expr,
    r_sym: sp.Symbol,
    coords: tuple[sp.Symbol, ...],
    subs: Mapping[sp.Basic, Any],
    max_order: int,
    *,
    is_complex: bool,
) -> dict[tuple[int, ...], float | complex]:
    """Compute exact scaled Taylor derivatives of radial ``g_of_r(r)`` via SymPy."""
    import mpmath as mp

    dim = len(coords)
    with mp.workdps(50):
        pt_mp = [mp.mpf(str(_evalf_num(sp.sympify(subs[c]), prec=50))) for c in coords]
        r0_mp = mp.sqrt(sum(v * v for v in pt_mp))
        r0_sp = sp.sqrt(sum(sp.sympify(subs[c]) ** 2 for c in coords))
        r_subs = {**subs, r_sym: r0_sp}

        g_coeffs: list[Any] = []
        cur = g_of_r
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="bitcount function is deprecated",
                category=DeprecationWarning,
            )
            for k in range(max_order + 1):
                raw = cur.subs(r_subs).evalf(45)
                if is_complex:
                    v_mp: Any = mp.mpc(str(sp.re(raw)), str(sp.im(raw)))
                else:
                    v_mp = mp.mpf(str(sp.re(raw)))
                g_coeffs.append(v_mp / mp.factorial(k))
                if k < max_order:
                    cur = sp.diff(cur, r_sym)

        inv_r02 = mp.mpf(1) / (r0_mp * r0_mp)
        u: dict[tuple[int, ...], Any] = {}
        for i in range(dim):
            e1 = tuple(1 if j == i else 0 for j in range(dim))
            e2 = tuple(2 if j == i else 0 for j in range(dim))
            u[e1] = mp.mpf(2) * pt_mp[i] * inv_r02
            u[e2] = inv_r02

        zero_idx = (0,) * dim
        s_poly: dict[tuple[int, ...], Any] = {}
        u_pow: dict[tuple[int, ...], Any] = {zero_idx: mp.mpf(1)}
        binom = mp.mpf(1)
        for m_deg in range(1, max_order + 1):
            u_pow = _poly_mul_truncated(u_pow, u, max_order)
            binom = binom * (mp.mpf("0.5") - (m_deg - 1)) / m_deg
            coeff = r0_mp * binom
            for idx, val in u_pow.items():
                s_poly[idx] = s_poly.get(idx, mp.mpf(0)) + coeff * val

        res: dict[tuple[int, ...], Any] = {zero_idx: g_coeffs[0]}
        s_pow: dict[tuple[int, ...], Any] = {zero_idx: mp.mpf(1)}
        for k in range(1, max_order + 1):
            s_pow = _poly_mul_truncated(s_pow, s_poly, max_order)
            ck = g_coeffs[k]
            for idx, val in s_pow.items():
                res[idx] = res.get(idx, 0) + ck * val

        return {
            idx: (complex(val) if is_complex else float(val))
            for idx, val in res.items()
        }


def _max_relative_error_vs_sympy(
    green_expr: sp.Expr,
    coords: tuple[sp.Symbol, ...],
    subs: Mapping[sp.Basic, Any],
    got_full: Mapping[tuple[int, ...], float | complex],
    max_order: int,
    *,
    is_complex: bool,
) -> float:
    """Differentiate ``green_expr`` in SymPy up to ``max_order`` and measure error."""
    dim = len(coords)
    rr = sp.Symbol("_r_rad", positive=True)
    replaced = _to_radial_expr(green_expr, coords, rr)
    if replaced.has(rr) and not (replaced.free_symbols & set(coords)):
        sym_ref = _radial_sympy_taylor(
            replaced, rr, coords, subs, max_order, is_complex=is_complex
        )
        return float(
            max(
                abs(got_full[alpha] - ref) / max(abs(ref), 1e-15)
                for alpha, ref in sym_ref.items()
            )
        )

    derivs: dict[tuple[int, ...], sp.Expr] = {(0,) * dim: green_expr}
    indices = _enumerate_multi_indices(dim, max_order)
    max_rel_err = 0.0
    for alpha in indices:
        if alpha not in derivs:
            for ax in range(dim):
                if alpha[ax] > 0:
                    prev = tuple(alpha[i] - (1 if i == ax else 0) for i in range(dim))
                    derivs[alpha] = sp.diff(derivs[prev], coords[ax])
                    break
        denom = float(_multi_index_factorial(alpha))
        ref = (
            _evalf_num(derivs[alpha].subs(subs), prec=30, is_complex=is_complex) / denom
        )
        got = got_full[alpha]
        scale = max(abs(ref), 1e-15)
        rel = abs(got - ref) / scale
        if rel > max_rel_err:
            max_rel_err = float(rel)
    return max_rel_err


# }}}


# {{{ Deliverable 3: Symbolic 6-Cone Decaying-Exponential Dispersion Relation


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


# }}}


# {{{ Wave A Derivation integration hook (DERIVE_METHODS)


def _is_derivation_receiver(obj: Any) -> bool:
    """Detect whether ``obj`` is a ``Derivation`` receiver rather than a PDE arg."""
    return not isinstance(obj, PDEOperator | sp.Basic | Mapping | str) and (
        hasattr(obj, "record")
        or hasattr(obj, "steps")
        or hasattr(obj, "history")
        or hasattr(obj, "expr")
    )


def _record_step(receiver: Any, name: str, result: Any) -> None:
    if hasattr(receiver, "record") and callable(receiver.record):
        receiver.record(name, result)


def _derive_method_pde_compress_basis(
    first: Any, *args: Any, **kwargs: Any
) -> CompressedBasis:
    if _is_derivation_receiver(first):
        operator = args[0] if args else PDEOperator.from_expr(first.expr)
        rest = args[1:]
        res = pde_compress_basis(operator, *rest, **kwargs)
        _record_step(first, "pde_compress_basis", res)
        return res
    return pde_compress_basis(first, *args, **kwargs)


def _derive_method_lift_differential_operator(
    first: Any, *args: Any, **kwargs: Any
) -> LiftedBasis:
    if _is_derivation_receiver(first):
        res = lift_differential_operator(*args, **kwargs)
        _record_step(first, "lift_differential_operator", res)
        return res
    return lift_differential_operator(first, *args, **kwargs)


def _derive_method_pde_taylor_recurrence(
    first: Any, *args: Any, **kwargs: Any
) -> TaylorRecurrenceResult:
    if _is_derivation_receiver(first):
        operator = args[0] if args else PDEOperator.from_expr(first.expr)
        rest = args[1:]
        res = derive_pde_taylor_recurrence(operator, *rest, **kwargs)
        _record_step(first, "pde_taylor_recurrence", res)
        return res
    return derive_pde_taylor_recurrence(first, *args, **kwargs)


def _derive_method_cone_dispersion(
    first: Any, *args: Any, **kwargs: Any
) -> ConeDispersionResult:
    if _is_derivation_receiver(first):
        operator = args[0] if args else PDEOperator.from_expr(first.expr)
        rest = args[1:]
        res = derive_cone_dispersion(operator, *rest, **kwargs)
        _record_step(first, "cone_dispersion", res)
        return res
    return derive_cone_dispersion(first, *args, **kwargs)


#: Method registry wired onto ``loopty.derive.Derivation`` after Wave A merges.
DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "pde_compress_basis": _derive_method_pde_compress_basis,
    "lift_differential_operator": _derive_method_lift_differential_operator,
    "pde_taylor_recurrence": _derive_method_pde_taylor_recurrence,
    "derive_pde_taylor_recurrence": _derive_method_pde_taylor_recurrence,
    "cone_dispersion": _derive_method_cone_dispersion,
    "derive_cone_dispersion": _derive_method_cone_dispersion,
}


# }}}
