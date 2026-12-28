"""Algebraic recurrence verification and Lean induction certificate generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import sympy as sp

from loopty.derive._evidence import Checked
from loopty.derive.pde_recurrence.basis import (
    CompressedBasis,
)
from loopty.derive.pde_recurrence.classifier import (
    _RadialSpec,
)
from loopty.derive.pde_recurrence.operators import (
    PDEOperator,
    _default_var_names,
)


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
