"""Multi-index Taylor derivative recurrence derivation and Loopty kernel synthesis."""

from __future__ import annotations

import itertools
import linecache
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import sympy as sp

from loopty.derive._evidence import refuted_facts
from loopty.derive.pde_recurrence.basis import (
    CompressedBasis,
    lift_differential_operator,
    pde_compress_basis,
)
from loopty.derive.pde_recurrence.certificates import (
    LeanInductionCertificate,
    RecurrenceCertificate,
    _build_lean_certificate,
    _pde_facts,
    _to_radial_expr,
    _verify_algebraic_identities,
)
from loopty.derive.pde_recurrence.classifier import (
    _build_radial_spec,
    _classify_pde,
)
from loopty.derive.pde_recurrence.operators import (
    PDEOperator,
    _build_param_subs,
    _default_var_names,
    _enumerate_multi_indices,
    _evalf_num,
    _multi_index_factorial,
)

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
