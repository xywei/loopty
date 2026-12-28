# ruff: noqa: F821
"""Orthogonal polynomial families and Christoffel–Darboux sum compaction."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from lanky.induction import Case, Lemma, Use
from lanky.ledger import Status
from lanky.prelude import Nat, Real
from lanky.terms import Add, Call, Comparison, Product, Var

from loopty import Arr, Fin, Kernel, kernel
from loopty.math import abs as l_abs
from loopty.schedule.batch_lift import TermKernel

from .core import (
    DerivedKernel,
    SoundnessTier,
    TransformEvidence,
    _isl_facts_checked,
    _make_fact,
    _unwrap_kernel,
)
from .eft import kahan_diff_of_products

# ---------------------------------------------------------------------------
# 2. christoffel_darboux (DLMF Ch. 18 §18.2(v) & Ch. 14, Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrthogonalPolyFamily:
    """Orthogonal polynomial family defined by its 3-term recurrence.

    Recurrence convention (DLMF §18.2(iii)):
        ``p_{k+1}(x) = (A(k) * x + B(k)) * p_k(x) - C(k) * p_{k-1}(x)``
    with ``p_0(x) = p0``, ``p_1(x) = (A(0) * x + B(0)) * p0``, and squared
    norms ``h(k) = int p_k(x)^2 w(x) dx``.
    """

    name: str
    A: Callable[[int], float]
    B: Callable[[int], float]
    C: Callable[[int], float]
    h: Callable[[int], float]
    p0: float = 1.0
    domain: tuple[float, float] = (-1.0, 1.0)
    params: dict[str, float] = field(default_factory=dict)

    def cd_prefactor(self, n: int) -> float:
        """Exact Christoffel–Darboux prefactor ``k_n / (k_{n+1} h_n) = 1/(A_n h_n)``."""
        return 1.0 / (self.A(n) * self.h(n))

    def recurrence_tables(
        self, degree: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(A_arr, B_arr, C_arr, h_arr)`` for ``k = 0..degree``."""
        ks = range(degree + 1)
        a_arr = np.array([float(self.A(k)) for k in ks], dtype=np.float64)
        b_arr = np.array([float(self.B(k)) for k in ks], dtype=np.float64)
        c_arr = np.array([float(self.C(k)) for k in ks], dtype=np.float64)
        h_arr = np.array([float(self.h(k)) for k in ks], dtype=np.float64)
        return a_arr, b_arr, c_arr, h_arr

    def evaluate_all(self, x: np.ndarray, degree: int) -> np.ndarray:
        """Evaluate ``p_0(x), ..., p_degree(x)`` -> shape ``(degree + 1, *x.shape)``."""
        x_arr = np.asarray(x, dtype=np.float64)
        vals = np.empty((degree + 1, *x_arr.shape), dtype=np.float64)
        vals[0] = self.p0
        if degree >= 1:
            vals[1] = (self.A(0) * x_arr + self.B(0)) * self.p0
        for k in range(1, degree):
            vals[k + 1] = (
                (self.A(k) * x_arr + self.B(k)) * vals[k]
                - self.C(k) * vals[k - 1]
            )
        return vals

    def evaluate_with_derivs(
        self, x: np.ndarray, degree: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(p_n(x), p_{n+1}(x), p'_n(x), p'_{n+1}(x))``."""
        x_arr = np.asarray(x, dtype=np.float64)
        p_prev = np.zeros_like(x_arr)
        p_curr = np.full_like(x_arr, self.p0)
        dp_prev = np.zeros_like(x_arr)
        dp_curr = np.zeros_like(x_arr)
        for k in range(degree + 1):
            ak = self.A(k)
            bk = self.B(k)
            ck = self.C(k) if k > 0 else 0.0
            p_next = (ak * x_arr + bk) * p_curr - ck * p_prev
            dp_next = (ak * x_arr + bk) * dp_curr + ak * p_curr - ck * dp_prev
            p_prev, p_curr = p_curr, p_next
            dp_prev, dp_curr = dp_curr, dp_next
        return p_prev, p_curr, dp_prev, dp_curr

    def naive_kernel_sum(
        self, x: np.ndarray, y: np.ndarray, degree: int
    ) -> np.ndarray:
        """Reference O(n) reproducing kernel sum ``sum_{k=0}^n p_k(x) p_k(y) / h_k``."""
        px = self.evaluate_all(x, degree)
        py = self.evaluate_all(y, degree)
        acc = np.zeros_like(px[0], dtype=np.float64)
        for k in range(degree + 1):
            acc = acc + (px[k] * py[k]) / self.h(k)
        return acc


def orthogonal_family(
    name: str | OrthogonalPolyFamily,
    *,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> OrthogonalPolyFamily:
    """Look up a classical orthogonal polynomial family (DLMF Ch. 18)."""
    if isinstance(name, OrthogonalPolyFamily):
        return name
    key = name.strip().lower().replace("-", "_")
    if key == "legendre":
        return OrthogonalPolyFamily(
            name="Legendre",
            A=lambda k: (2 * k + 1) / (k + 1),
            B=lambda k: 0.0,
            C=lambda k: k / (k + 1),
            h=lambda k: 2.0 / (2 * k + 1),
            domain=(-1.0, 1.0),
        )
    if key in ("chebyshev_t", "chebyshev", "chebyshev_1st", "chebt"):
        return OrthogonalPolyFamily(
            name="ChebyshevT",
            A=lambda k: 1.0 if k == 0 else 2.0,
            B=lambda k: 0.0,
            C=lambda k: 0.0 if k == 0 else 1.0,
            h=lambda k: math.pi if k == 0 else 0.5 * math.pi,
            domain=(-1.0, 1.0),
        )
    if key in ("chebyshev_u", "chebyshev_2nd", "chebu"):
        return OrthogonalPolyFamily(
            name="ChebyshevU",
            A=lambda k: 2.0,
            B=lambda k: 0.0,
            C=lambda k: 0.0 if k == 0 else 1.0,
            h=lambda k: 0.5 * math.pi,
            domain=(-1.0, 1.0),
        )
    if key in ("hermite", "hermite_phys"):
        return OrthogonalPolyFamily(
            name="Hermite",
            A=lambda k: 2.0,
            B=lambda k: 0.0,
            C=lambda k: 2.0 * k,
            h=lambda k: math.sqrt(math.pi) * (2.0**k) * math.factorial(k),
            domain=(-math.inf, math.inf),
        )
    if key in ("hermite_prob", "hermite_e"):
        return OrthogonalPolyFamily(
            name="HermiteProb",
            A=lambda k: 1.0,
            B=lambda k: 0.0,
            C=lambda k: float(k),
            h=lambda k: math.sqrt(2.0 * math.pi) * math.factorial(k),
            domain=(-math.inf, math.inf),
        )
    if key == "laguerre":
        if alpha <= -1.0:
            raise ValueError(f"Laguerre parameter alpha must be > -1; got {alpha}")
        return OrthogonalPolyFamily(
            name="Laguerre",
            A=lambda k: -1.0 / (k + 1),
            B=lambda k: (2 * k + 1 + alpha) / (k + 1),
            C=lambda k: (k + alpha) / (k + 1),
            h=lambda k: math.exp(
                math.lgamma(k + alpha + 1.0) - math.lgamma(k + 1.0)
            ),
            domain=(0.0, math.inf),
            params={"alpha": float(alpha)},
        )
    if key == "jacobi":
        if alpha <= -1.0 or beta <= -1.0:
            raise ValueError(
                f"Jacobi parameters must satisfy alpha, beta > -1; "
                f"got alpha={alpha}, beta={beta}"
            )
        ab = alpha + beta

        def _jacobi_a(k: int) -> float:
            if k == 0:
                return 0.5 * (ab + 2.0)
            t = 2 * k + ab
            return (t * (t + 1.0) * (t + 2.0)) / (
                2.0 * (k + 1) * (k + ab + 1.0) * t
            )

        def _jacobi_b(k: int) -> float:
            if k == 0:
                return 0.5 * (alpha - beta)
            t = 2 * k + ab
            return ((t + 1.0) * (alpha * alpha - beta * beta)) / (
                2.0 * (k + 1) * (k + ab + 1.0) * t
            )

        def _jacobi_c(k: int) -> float:
            if k == 0:
                return 0.0
            t = 2 * k + ab
            return (2.0 * (k + alpha) * (k + beta) * (t + 2.0)) / (
                2.0 * (k + 1) * (k + ab + 1.0) * t
            )

        def _jacobi_h(k: int) -> float:
            if k == 0:
                return math.exp(
                    (ab + 1.0) * math.log(2.0)
                    + math.lgamma(alpha + 1.0)
                    + math.lgamma(beta + 1.0)
                    - math.lgamma(ab + 2.0)
                )
            return math.exp(
                (ab + 1.0) * math.log(2.0)
                - math.log(2 * k + ab + 1.0)
                + math.lgamma(k + alpha + 1.0)
                + math.lgamma(k + beta + 1.0)
                - math.lgamma(k + 1.0)
                - math.lgamma(k + ab + 1.0)
            )

        return OrthogonalPolyFamily(
            name="Jacobi",
            A=_jacobi_a,
            B=_jacobi_b,
            C=_jacobi_c,
            h=_jacobi_h,
            domain=(-1.0, 1.0),
            params={"alpha": float(alpha), "beta": float(beta)},
        )
    raise ValueError(
        f"Unknown orthogonal polynomial family {name!r}; expected one of "
        "'legendre', 'chebyshev_t', 'chebyshev_u', 'hermite', 'hermite_prob', "
        "'laguerre', 'jacobi', or an OrthogonalPolyFamily instance."
    )


def _verify_cd_induction(
    fam: OrthogonalPolyFamily, degree: int
) -> tuple[bool, float, dict[str, Any]]:
    """Compare the coefficients of the telescoping sum, and write its induction down.

    The certificate is written by hand. Neither lanky.induction nor Lean checks it.
    """
    max_favard_err = 0.0
    for k in range(1, degree + 1):
        lhs = fam.C(k) / (fam.A(k) * fam.h(k))
        rhs = 1.0 / (fam.A(k - 1) * fam.h(k - 1))
        rel = abs(lhs - rhs) / max(1.0, abs(rhs))
        if rel > max_favard_err:
            max_favard_err = rel

    base_ok = (fam.A(0) != 0.0) and (fam.h(0) > 0.0)
    step_ok = max_favard_err <= 1e-12

    k_var = Var("k")
    x_var, y_var = Var("x"), Var("y")
    s_fn, t_fn = Var("S"), Var("T")
    ih_lemma = Lemma(
        name="ih",
        binders=((k_var, Nat),),
        premises=(("value", "k"),),
        equation=Comparison(Call(s_fn, (k_var,)), "==", Call(t_fn, (k_var,))),
    )
    tele_lemma = Lemma(
        name="favard_telescope",
        binders=((k_var, Nat),),
        premises=(("value", "k"),),
        equation=Comparison(
            Add((Call(s_fn, (Add((k_var, 1)),)), Product((-1, Call(s_fn, (k_var,)))))),
            "==",
            Add((Call(t_fn, (Add((k_var, 1)),)), Product((-1, Call(t_fn, (k_var,)))))),
        ),
    )
    step_case = Case(
        name="step",
        goal=Comparison(
            Call(s_fn, (Add((k_var, 1)),)), "==", Call(t_fn, (Add((k_var, 1)),))
        ),
        lemmas=(ih_lemma, tele_lemma),
        variables={"k": Nat, "x": Real, "y": Real},
        bounds={"k": (0, None)},
        families=frozenset({"S", "T"}),
        step=1,
    )
    certificate = (
        Use(lemma="ih", arguments=(k_var,), multiplier=1),
        Use(lemma="favard_telescope", arguments=(k_var,), multiplier=1),
    )
    cert_info = {
        "case": step_case,
        "certificate": certificate,
        "base_case_verified": base_ok,
        "max_favard_rel_error": max_favard_err,
        "off_diag_guard": f"{x_var.name} != {y_var.name}",
    }
    return (base_ok and step_ok), max_favard_err, cert_info


@kernel
def _cd_closed_form_kernel(
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
    pn_x: Arr[Fin[m], Real],  # noqa: F821
    pn1_x: Arr[Fin[m], Real],  # noqa: F821
    dpn_x: Arr[Fin[m], Real],  # noqa: F821
    dpn1_x: Arr[Fin[m], Real],  # noqa: F821
    pn_y: Arr[Fin[m], Real],  # noqa: F821
    pn1_y: Arr[Fin[m], Real],  # noqa: F821
    dpn_y: Arr[Fin[m], Real],  # noqa: F821
    dpn1_y: Arr[Fin[m], Real],  # noqa: F821
    prefactor: Real,
    eps_guard: Real,
    out: Arr[Fin[m], Real],  # noqa: F821
):
    for i in out.dom:
        dx = x[i] - y[i]
        if l_abs(dx) <= eps_guard:
            conf_x = kahan_diff_of_products(
                dpn1_x[i], pn_x[i], dpn_x[i], pn1_x[i]
            )
            conf_y = kahan_diff_of_products(
                dpn1_y[i], pn_y[i], dpn_y[i], pn1_y[i]
            )
            out[i] = prefactor * 0.5 * (conf_x + conf_y)
        else:
            num = kahan_diff_of_products(
                pn1_x[i], pn_y[i], pn_x[i], pn1_y[i]
            )
            out[i] = prefactor * (num / dx)


@kernel
def _cd_self_contained_kernel(
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
    a_coef: Arr[Fin[d], Real],  # noqa: F821
    b_coef: Arr[Fin[d], Real],  # noqa: F821
    c_coef: Arr[Fin[d], Real],  # noqa: F821
    p0_val: Real,
    prefactor: Real,
    eps_guard: Real,
    out: Arr[Fin[m], Real],  # noqa: F821
):
    px_prev: Arr[Fin[m], Real]  # noqa: F821
    px_curr: Arr[Fin[m], Real]  # noqa: F821
    px_nxt: Arr[Fin[m], Real]  # noqa: F821
    py_prev: Arr[Fin[m], Real]  # noqa: F821
    py_curr: Arr[Fin[m], Real]  # noqa: F821
    py_nxt: Arr[Fin[m], Real]  # noqa: F821
    d_prev: Arr[Fin[m], Real]  # noqa: F821
    d_curr: Arr[Fin[m], Real]  # noqa: F821
    d_nxt: Arr[Fin[m], Real]  # noqa: F821
    for i in out.dom:
        dx = x[i] - y[i]
        px_prev[i] = 0.0
        px_curr[i] = p0_val
        py_prev[i] = 0.0
        py_curr[i] = p0_val
        if l_abs(dx) <= eps_guard:
            mid = 0.5 * (x[i] + y[i])
            d_prev[i] = 0.0
            d_curr[i] = 0.0
            for k in a_coef.dom:
                ak = a_coef[k]
                bk = b_coef[k]
                ck = c_coef[k]
                px_nxt[i] = (ak * x[i] + bk) * px_curr[i] - ck * px_prev[i]
                py_nxt[i] = (ak * y[i] + bk) * py_curr[i] - ck * py_prev[i]
                d_nxt[i] = (
                    (ak * mid + bk) * d_curr[i]
                    + ak * 0.5 * (px_curr[i] + py_curr[i])
                    - ck * d_prev[i]
                )
                px_prev[i] = px_curr[i]
                px_curr[i] = px_nxt[i]
                py_prev[i] = py_curr[i]
                py_curr[i] = py_nxt[i]
                d_prev[i] = d_curr[i]
                d_curr[i] = d_nxt[i]
            avg_pn = 0.5 * (px_prev[i] + py_prev[i])
            avg_pn1 = 0.5 * (px_curr[i] + py_curr[i])
            out[i] = prefactor * kahan_diff_of_products(
                d_curr[i], avg_pn, d_prev[i], avg_pn1
            )
        else:
            for k in a_coef.dom:
                ak = a_coef[k]
                bk = b_coef[k]
                ck = c_coef[k]
                px_nxt[i] = (ak * x[i] + bk) * px_curr[i] - ck * px_prev[i]
                py_nxt[i] = (ak * y[i] + bk) * py_curr[i] - ck * py_prev[i]
                px_prev[i] = px_curr[i]
                px_curr[i] = px_nxt[i]
                py_prev[i] = py_curr[i]
                py_curr[i] = py_nxt[i]
            num = kahan_diff_of_products(
                px_curr[i], py_prev[i], px_prev[i], py_curr[i]
            )
            out[i] = prefactor * (num / dx)


def christoffel_darboux(
    target: Kernel | TermKernel | str | OrthogonalPolyFamily = "legendre",
    *,
    family: str | OrthogonalPolyFamily | None = None,
    degree: int = 8,
    alpha: float = 0.0,
    beta: float = 0.0,
    near_diag_eps: float = 1e-6,
    mode: str = "closed_form",
    verify: str = "cas",
) -> DerivedKernel:
    """Rewrite bilinear orthogonal-polynomial kernel sum ``O(n) -> O(1)`` via
    the Christoffel–Darboux identity with confluent derivative diagonal guard
    and Kahan/Dekker exact ``ab - cd``.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0; got {degree}")

    src_kernel = _unwrap_kernel(target)
    if family is None:
        if isinstance(target, (str, OrthogonalPolyFamily)):
            family = target
        else:
            family = "legendre"
    fam = orthogonal_family(family, alpha=alpha, beta=beta)
    prefactor = float(fam.cd_prefactor(degree))
    eps_guard = float(near_diag_eps)
    n_deg = int(degree)

    if mode == "closed_form":
        derived_knl = _cd_closed_form_kernel
        bound_args: dict[str, Any] = {
            "prefactor": prefactor,
            "eps_guard": eps_guard,
        }
    elif mode == "self_contained":
        a_tbl, b_tbl, c_tbl, _ = fam.recurrence_tables(n_deg)
        derived_knl = _cd_self_contained_kernel
        bound_args = {
            "a_coef": a_tbl,
            "b_coef": b_tbl,
            "c_coef": c_tbl,
            "p0_val": float(fam.p0),
            "prefactor": prefactor,
            "eps_guard": eps_guard,
        }
    else:
        raise ValueError(
            f"Unsupported christoffel_darboux mode {mode!r}; "
            "expected 'closed_form' or 'self_contained'."
        )

    ind_ok, favard_err, cert_info = _verify_cd_induction(fam, n_deg)
    isl_facts = _isl_facts_checked(derived_knl)
    ind_fact = _make_fact(
        "christoffel-darboux-induction",
        f"cd_{fam.name}_deg{n_deg}",
        "the Christoffel-Darboux sum telescopes: its recurrence coefficients satisfy "
        f"C_k / (A_k h_k) = 1 / (A_(k-1) h_(k-1)) to {favard_err:.1e} in floating "
        f"point for {fam.name} and k = 1..{n_deg}. The sum itself is not proved from "
        "that here",
        status=Status.TESTED if ind_ok else Status.REFUTED,
        decided_by="comparison in floating point",
        provenance={
            "family": fam.name,
            "degree": n_deg,
            "verify": verify,
            "prefactor": prefactor,
            "max_favard_rel_error": favard_err,
            "certificate_uses": len(cert_info["certificate"]),
        },
    )
    sum_fact = _make_fact(
        "derive-transform",
        f"christoffel_darboux:{fam.name}:deg{n_deg}",
        f"the kernel computes the sum of p_k(x) p_k(y) / h_k over k = 0..{n_deg} for "
        f"{fam.name}, by the Christoffel-Darboux identity",
        provenance={"family": fam.name, "degree": n_deg, "mode": mode},
    )
    evidence = TransformEvidence(
        name="christoffel_darboux",
        tier=SoundnessTier.EXACT_ACCURACY_RESCUE.value,
        max_error_bound=max(favard_err, 1e-14),
        ledger_facts=(*isl_facts, ind_fact, sum_fact),
        summary=(
            f"Christoffel-Darboux O(n)->O(1) compaction for {fam.name} "
            f"(degree={n_deg}, near_diag_eps={eps_guard:g}, Kahan EFT ab-cd)"
        ),
        metadata={
            "family": fam.name,
            "degree": n_deg,
            "prefactor": prefactor,
            "near_diag_eps": eps_guard,
            "mode": mode,
            "induction_certificate": cert_info,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "family": fam,
            "degree": n_deg,
            "prefactor": prefactor,
            "induction_certificate": cert_info,
        },
        bound_args=bound_args,
    )
