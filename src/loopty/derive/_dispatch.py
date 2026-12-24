"""Lazy dispatch of the verbs, result ingestion, and inspection for ``loopty.derive``.

Keeps ``loopty.derive`` 100% free of eager heavy imports (``loopy``, ``islpy``,
``numpy``, ``scipy``, ``sympy``, ``pyopencl``, ``lanky``, ``pymbolic``) by
importing each Wave B--F / Clifford submodule strictly inside the specific verb
branch invoked by the caller.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.derive._core import (
    Derivation,
    DerivationError,
    DerivationRefusal,
    DerivationReport,
    DerivationStep,
    ErrorBound,
    SoundnessTier,
)
from loopty.derive._evidence import bound_fact, refuted_facts, weakest_evidence

if TYPE_CHECKING:
    pass

__all__ = [
    "audit_derivation",
    "dispatch_accelerate",
    "dispatch_approximate",
    "dispatch_compensated_sum",
    "dispatch_evaluate",
    "dispatch_factor",
    "dispatch_integrate",
    "dispatch_parallelize_math",
    "dispatch_recurrence",
    "dispatch_reduce_domain",
    "dispatch_solve_structured",
    "dispatch_stabilize",
    "explain_derivation",
    "ingest_result",
]

_KNOWN_ORTHO_FAMILIES = frozenset(
    {
        "legendre",
        "chebyshev_t",
        "chebyshev_u",
        "chebyshev1",
        "chebyshev2",
        "jacobi",
        "laguerre",
        "hermite",
    }
)

_KNOWN_SHEWCHUK_PREDICATES = frozenset(
    {"orient2d", "orient3d", "incircle", "insphere"}
)

#: The statuses of lanky that a step may have and pass an audit.
_AUDITED_STATUSES = frozenset(
    {"assumed", "tested", "runtime-checked", "decided", "proved", "certified"}
)


def _normalize_tier(raw: Any) -> SoundnessTier:
    if isinstance(raw, SoundnessTier):
        return raw
    text = (
        str(raw)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("+", "_")
    )
    if "bounded" in text or "approx" in text:
        return SoundnessTier.BOUNDED_APPROX
    if "accuracy" in text or "rescue" in text:
        return SoundnessTier.ACCURACY_RESCUE
    if "exact" in text:
        return SoundnessTier.EXACT
    raise DerivationRefusal(f"unrecognized soundness tier {raw!r}")


def _label(obj: Any, default: str = "*") -> str:
    if obj is None:
        return default
    if isinstance(obj, str):
        return obj
    for attr in ("made", "name", "array", "__name__"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            return val
    binder = getattr(obj, "binder", None)
    if binder is not None and isinstance(getattr(binder, "name", None), str):
        return binder.name
    return default


def _term_of(kern: Any) -> Any:
    term = getattr(kern, "term", None)
    if term is not None:
        return term
    trace_fn = getattr(kern, "trace", None)
    if callable(trace_fn):
        return trace_fn()
    raise DerivationError(
        f"derived object {type(kern).__name__!r} does not expose a Loopty Term"
    )


def ingest_result(
    deriv: Derivation,
    result: Any,
    *,
    verb: str,
    method: str,
    target: Any = None,
    axis: Any = None,
    tol: float | None = None,
) -> Derivation:
    """Convert any Wave A--F derivation result into an immutable :class:`Derivation`."""
    if isinstance(result, Derivation):
        return result

    proof_mode: str = "algebraic"
    extra_meta: dict[str, Any] = {"verb": verb, "method": method}
    if tol is not None:
        extra_meta["tol"] = float(tol)

    if hasattr(result, "kernel") and hasattr(result, "evidence"):
        # Wave B DerivedResult or Wave E/F DerivedKernel
        kern = result.kernel
        ev = result.evidence
        new_term = _term_of(kern)
        step_name = str(getattr(ev, "name", None) or f"{verb}:{method}")
        tier = _normalize_tier(ev.tier)
        max_err = getattr(ev, "max_error_bound", None)
        facts = tuple(getattr(ev, "ledger_facts", ()))
        summary = str(
            getattr(ev, "summary", "")
            or getattr(ev, "notes", "")
            or f"{verb}({method})"
        )
        dom_obj = getattr(ev, "domain", None)
        domain_str = str(dom_obj) if dom_obj is not None else ""
        ev_meta = getattr(ev, "metadata", None)
        if isinstance(ev_meta, Mapping):
            extra_meta.update(ev_meta)
        higham = getattr(ev, "higham_report", None)
        if isinstance(higham, Mapping) and higham:
            extra_meta["higham_report"] = dict(higham)
        extra_meta["evidence"] = ev
        extra_meta["derived_result"] = result
        for attr in ("aux", "bound_args", "auxiliary"):
            val = getattr(result, attr, None)
            if isinstance(val, Mapping) and val:
                extra_meta[attr] = dict(val)
        post_hook = getattr(result, "post_hook", None)
        if post_hook is not None:
            extra_meta["post_hook"] = post_hook
    elif (
        hasattr(result, "kernel")
        and hasattr(result, "tier")
        and hasattr(result, "ledger_facts")
    ):
        # Wave D SeriesDerivationResult
        kern = result.kernel
        new_term = _term_of(kern)
        step_name = f"{verb}:{method}"
        tier = _normalize_tier(result.tier)
        max_err = getattr(result, "max_error_bound", None)
        facts = tuple(result.ledger_facts)
        smeta = dict(getattr(result, "metadata", {}) or {})
        summary = str(
            smeta.get("summary")
            or smeta.get("description")
            or f"{verb}({method})"
        )
        dom_obj = smeta.get("domain")
        domain_str = str(dom_obj) if dom_obj is not None else ""
        extra_meta.update(smeta)
        extra_meta["series_result"] = result
        if getattr(result, "expr", None) is not None:
            extra_meta["expr"] = result.expr
    elif hasattr(result, "kernel") and hasattr(result, "certificate"):
        # Wave C TaylorRecurrenceResult
        kern = result.kernel
        new_term = _term_of(kern)
        cert = result.certificate
        step_name = "pde_taylor_recurrence"
        tier = SoundnessTier.EXACT
        max_err = None
        facts = tuple(getattr(cert, "ledger_facts", ()))
        op = getattr(result, "operator", None)
        op_name = getattr(op, "name", "pde")
        pde_dim = getattr(result, "dim", "?")
        pde_ord = getattr(result, "order", "?")
        summary = (
            f"PDE Taylor recurrence for {op_name} (dim={pde_dim}, order={pde_ord})"
        )
        domain_str = ""
        # lanky.induction may have found a certificate, but Lean does not run here
        proof_mode = "cas"
        extra_meta["pde_result"] = result
        rb_hint = getattr(result, "ring_buffer_hint", None)
        if isinstance(rb_hint, Mapping):
            extra_meta["ring_buffer_hint"] = dict(rb_hint)
    else:
        raise DerivationError(
            f"{verb}({method!r}) returned unsupported derivation result "
            f"{type(result).__name__!r}"
        )

    # an assumed step goes on and says so; only a check that failed stops it
    if refuted := refuted_facts(facts):
        raise DerivationRefusal(
            f"{step_name} failed a check: {refuted[0].statement}", fact=refuted[0]
        )

    eb: ErrorBound | None = None
    if tier is SoundnessTier.BOUNDED_APPROX:
        if (
            max_err is None
            or isinstance(max_err, bool)
            or not isinstance(max_err, int | float)
            or not math.isfinite(float(max_err))
            or float(max_err) < 0.0
        ):
            raise DerivationRefusal(
                f"{step_name} has tier=BOUNDED_APPROX without a finite "
                f"non-negative error bound (got {max_err!r})"
            )
        bound_val = float(max_err)
        if tol is not None and bound_val > float(tol):
            raise DerivationRefusal(
                f"{step_name} error {bound_val:.3e} exceeds "
                f"requested tol={float(tol):.3e}"
            )
        report = extra_meta.get("higham_report", {})
        err_mode = str(
            extra_meta.get("error_mode", report.get("error_mode", "abs"))
        ).lower()
        own = bound_fact(facts)
        known = "assumed" if own is None else own.status.value
        if err_mode == "rel":
            eb = ErrorBound(
                max_rel=bound_val, domain=domain_str, notes=summary, evidence=known
            )
        else:
            eb = ErrorBound(
                max_abs=bound_val, domain=domain_str, notes=summary,
                per=str(report.get("bound_per", "")),
                evidence=known,
            )

    status, heuristic = weakest_evidence(facts)
    step_meta: dict[str, Any] = {"verb": verb, "method": method}
    if tol is not None:
        step_meta["tol"] = float(tol)
    if max_err is not None and isinstance(max_err, int | float):
        step_meta["max_error_bound"] = float(max_err)

    step = DerivationStep(
        name=step_name,
        tier=tier,
        target=_label(target),
        axis=_label(axis, default="") or None if axis is not None else None,
        proof_mode=proof_mode,  # type: ignore[arg-type]
        status=status,
        summary=summary,
        facts=facts,
        error_bound=eb,
        metadata=step_meta,
        heuristic=heuristic,
    )
    return deriv._with_step(
        new_term,
        step,
        qualname_suffix=f"{verb}({method})",
        extra_metadata=extra_meta,
    )


# ---------------------------------------------------------------------------
# Inspection & Audit
# ---------------------------------------------------------------------------


def explain_derivation(deriv: Derivation) -> str:
    """Format a readable audit table for all steps in ``deriv``."""
    headers = ("Step", "Method", "Tier", "Evidence", "Max Error Bound", "Notes")
    rows: list[tuple[str, str, str, str, str, str]] = []
    for idx, step in enumerate(deriv.steps, start=1):
        if step.error_bound is not None:
            err_str = step.error_bound.text()
        else:
            err_str = "none claimed"
        method_label = step.name
        if step.target and step.target != "*":
            method_label = f"{step.name}({step.target}" + (
                f", {step.axis})" if step.axis else ")"
            )
        notes = step.summary.replace("\n", " ").strip()
        if len(notes) > 72:
            notes = notes[:69] + "..."
        rows.append(
            (str(idx), method_label, step.tier.value, step.evidence, err_str, notes)
        )

    if not rows:
        return (
            f"Derivation({deriv.term.name!r}): 0 steps applied "
            f"(tier={deriv.soundness_tier.value}, facts={len(deriv.facts)})"
        )

    widths = [
        max(len(h), *(len(r[col]) for r in rows))
        for col, h in enumerate(headers)
    ]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for r in rows:
        lines.append(fmt.format(*r))
    return "\n".join(lines)


def audit_derivation(
    deriv: Derivation,
    *,
    check_conditioning: bool = False,
    dynamic_range_warn: float = 1e8,
    dynamic_range_fail: float | None = None,
    check_dead_columns: bool = False,
    check_dead_rows: bool = False,
    dtype: Any | None = None,
) -> DerivationReport:
    """Audit all ledger facts, error bounds, and optional operator conditioning.

    A step that is only tested, such as ``split_complex``, or that rests on an
    assumption is no failure. The report has ``all_proved`` false then, and
    ``explain()`` names the step.
    """
    from dataclasses import replace

    report = deriv.report()
    if report.refuted_count > 0:
        refuted_facts = [
            f
            for f in report.facts
            if getattr(getattr(f, "status", None), "value", getattr(f, "status", None))
            == "refuted"
        ]
        first = refuted_facts[0] if refuted_facts else None
        raise DerivationRefusal(
            f"Derivation audit failed: {report.refuted_count} REFUTED ledger fact(s)",
            fact=first,
        )

    for step in report.steps:
        if step.status not in _AUDITED_STATUSES:
            raise DerivationRefusal(
                f"Derivation audit failed: step {step.name!r} has the "
                f"status {step.status!r}, which is none of lanky's"
            )
        if step.tier is SoundnessTier.BOUNDED_APPROX:
            if step.error_bound is None:
                raise DerivationRefusal(
                    f"Derivation audit failed: BOUNDED_APPROX step {step.name!r} "
                    "is missing an ErrorBound"
                )
            tol = step.metadata.get("tol")
            if tol is not None:
                tol_f = float(tol)
                bound_val = (
                    step.error_bound.max_abs
                    if step.error_bound.max_abs is not None
                    else step.error_bound.max_rel
                )
                if bound_val is None or bound_val > tol_f:
                    raise DerivationRefusal(
                        f"Derivation audit failed: BOUNDED_APPROX step {step.name!r} "
                        f"error bound {bound_val!r} exceeds tol={tol_f:.3e}"
                    )

    if check_conditioning:
        from loopty.verify.precision import check_conditioning as _check_cond

        cond_report = _check_cond(
            deriv.term,
            name=deriv.term.name,
            dynamic_range_warn=dynamic_range_warn,
            dynamic_range_fail=dynamic_range_fail,
            check_dead_columns=check_dead_columns,
            check_dead_rows=check_dead_rows,
            dtype=dtype,
        )
        report = replace(report, conditioning=cond_report)
        if not cond_report.ok:
            first_fact = cond_report.facts[0] if cond_report.facts else None
            raise DerivationRefusal(
                f"Derivation conditioning audit failed:\n{cond_report.summary()}",
                fact=first_fact,
            )

    return report


# ---------------------------------------------------------------------------
# Direct shortcut: compensated_sum
# ---------------------------------------------------------------------------


def dispatch_compensated_sum(
    deriv: Derivation,
    target: Any = None,
    *,
    method: str = "neumaier",
    n_est: int = 1024,
) -> Derivation:
    from loopty.derive import accuracy

    res = accuracy.compensated_sum(
        deriv.kernel, target=target, method=method, n_est=n_est  # type: ignore[arg-type]
    )
    return ingest_result(
        deriv,
        res,
        verb="compensated_sum",
        method=method,
        target=target,
    )


# ---------------------------------------------------------------------------
# Verb 1: evaluate
# ---------------------------------------------------------------------------


def dispatch_evaluate(
    deriv: Derivation,
    target: Any = None,
    axis: Any = None,
    *,
    method: str = "horner",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "horner":
        return deriv.horner(target, axis, **kwargs)
    if m == "estrin":
        return deriv.estrin(target, axis, **kwargs)
    if m == "paterson_stockmeyer":
        return deriv.paterson_stockmeyer(target, axis, **kwargs)
    if m == "clenshaw":
        return deriv.clenshaw(target, axis, **kwargs)
    if m == "goertzel":
        from loopty.derive.recurrence import FourierCosSin

        fam = kwargs.pop("family", FourierCosSin)
        return deriv.clenshaw(target, axis, family=fam, **kwargs)
    if m == "horner_with_derivs":
        from loopty.derive import series

        coeffs = kwargs.pop("coeffs", None)
        if coeffs is None:
            if isinstance(target, Sequence) and not isinstance(target, str | bytes):
                coeffs = target
            else:
                raise DerivationError(
                    "evaluate(method='horner_with_derivs') requires `coeffs`"
                )
        res = series.horner_with_derivs(coeffs, **kwargs)
        return ingest_result(
            deriv, res, verb="evaluate", method=m, target=target, axis=axis
        )
    if m in ("lentz", "continued_fraction"):
        from loopty.derive import series

        recipe = kwargs.pop("recipe", None)
        a_fn = kwargs.pop("a_fn", None)
        b_fn = kwargs.pop("b_fn", None)
        if recipe is None and a_fn is None:
            if isinstance(target, series.CFRecipe) or callable(target):
                recipe = target
            elif isinstance(target, str):
                t_low = target.strip().lower()
                if t_low == "exp1":
                    recipe = series.exp1_cf()
                elif t_low == "erfc":
                    recipe = series.erfc_cf()
                elif t_low == "incomplete_gamma":
                    recipe = series.incomplete_gamma_cf(kwargs.pop("a"))
                elif t_low == "incomplete_beta":
                    recipe = series.incomplete_beta_cf(
                        kwargs.pop("a"), kwargs.pop("b")
                    )
                elif t_low == "bessel_ratio":
                    recipe = series.bessel_ratio_cf(kwargs.pop("nu"))
        if recipe is not None:
            res = series.continued_fraction(recipe, **kwargs)
        elif a_fn is not None:
            res = series.continued_fraction(a_fn, b_fn, **kwargs)
        else:
            raise DerivationError(
                "evaluate(method='lentz') requires a CFRecipe (`recipe=...` or "
                "`target='exp1'|'erfc'`) or `(a_fn, b_fn)`"
            )
        return ingest_result(
            deriv, res, verb="evaluate", method="lentz", target=target, axis=axis
        )
    if m == "barycentric":
        from loopty.derive import predicates

        res = predicates.barycentric_interp(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="evaluate", method=m, target=target, axis=axis
        )
    if m == "decasteljau":
        from loopty.derive import tricks

        res = tricks.decasteljau(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="evaluate", method=m, target=target, axis=axis
        )

    raise DerivationError(
        f"unknown evaluate() method {method!r}; expected one of "
        "'horner', 'estrin', 'paterson_stockmeyer', 'horner_with_derivs', "
        "'clenshaw', 'goertzel', 'lentz', 'continued_fraction', "
        "'barycentric', 'decasteljau'"
    )


# ---------------------------------------------------------------------------
# Verb 2: recurrence
# ---------------------------------------------------------------------------


def dispatch_recurrence(
    deriv: Derivation,
    target: Any = None,
    axis: Any = None,
    *,
    family: Any = None,
    solver: str = "auto",
    direction: str | None = None,
    verify: str = "cas",
    domain: Any = None,
    **kwargs: Any,
) -> Derivation:
    s = solver.strip().lower()
    if s in ("auto", "up", "down", "miller"):
        if s == "miller":
            eff_dir = "down"
        elif s in ("up", "down"):
            eff_dir = s
        else:
            eff_dir = direction or "auto"
        return deriv.to_recurrence(
            target,
            axis,
            family=family,
            direction=eff_dir,  # type: ignore[arg-type]
            verify=verify,  # type: ignore[arg-type]
            domain=domain,
        )
    if s == "olver":
        from loopty.derive import series

        a_fn = kwargs.pop("a_fn", None)
        b_fn = kwargs.pop("b_fn", None)
        if domain is not None and "domain" not in kwargs:
            kwargs["domain"] = domain
        if a_fn is not None and b_fn is not None:
            res = series.olver_recurrence(a_fn, b_fn, **kwargs)
        else:
            fam_label = (
                family.strip().lower()
                if isinstance(family, str)
                else (target.strip().lower() if isinstance(target, str) else "")
            )
            if fam_label in ("bessel_j", "besselj", "j"):
                res = series.bessel_j_olver(**kwargs)
            elif fam_label in ("spherical_bessel_i", "sphericalbesseli", "i"):
                res = series.spherical_bessel_i_olver(**kwargs)
            else:
                raise DerivationError(
                    "recurrence(solver='olver') requires `(a_fn, b_fn)` or "
                    "family='bessel_j' | 'spherical_bessel_i'"
                )
        return ingest_result(
            deriv, res, verb="recurrence", method="olver", target=target, axis=axis
        )
    if s == "pde_taylor":
        from loopty.derive import pde_recurrence

        operator = kwargs.pop("operator", None)
        if operator is None:
            cand = family if family is not None else target
            if isinstance(cand, pde_recurrence.PDEOperator):
                operator = cand
            elif isinstance(cand, str):
                op_map = {
                    "laplace_3d": pde_recurrence.laplace_3d,
                    "yukawa_3d": pde_recurrence.yukawa_3d,
                    "helmholtz_3d": pde_recurrence.helmholtz_3d,
                    "biharmonic_3d": pde_recurrence.biharmonic_3d,
                    "modified_biharmonic_3d": pde_recurrence.modified_biharmonic_3d,
                    "screened_biharmonic_3d": pde_recurrence.screened_biharmonic_3d,
                    "laplace_2d": pde_recurrence.laplace_2d,
                    "helmholtz_2d": pde_recurrence.helmholtz_2d,
                    "yukawa_2d": pde_recurrence.yukawa_2d,
                    "biharmonic_2d": pde_recurrence.biharmonic_2d,
                }
                factory = op_map.get(cand.strip().lower())
                if factory is None:
                    raise DerivationError(
                        f"unknown PDE operator {cand!r}; pass a PDEOperator or "
                        f"one of {sorted(op_map)}"
                    )
                operator = factory()
            else:
                raise DerivationError(
                    "recurrence(solver='pde_taylor') requires `operator=` or "
                    "a PDEOperator/name in `family` or `target`"
                )
        res = pde_recurrence.derive_pde_taylor_recurrence(
            operator, verify=verify, **kwargs  # type: ignore[arg-type]
        )
        return ingest_result(
            deriv,
            res,
            verb="recurrence",
            method="pde_taylor",
            target=operator.name,
            axis=axis,
        )

    raise DerivationError(
        f"unknown recurrence() solver {solver!r}; expected one of "
        "'auto', 'up', 'down', 'miller', 'olver', 'pde_taylor'"
    )


# ---------------------------------------------------------------------------
# Verb 3: stabilize
# ---------------------------------------------------------------------------


def dispatch_stabilize(
    deriv: Derivation,
    target: Any = None,
    *,
    method: str = "auto",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "auto":
        from loopty.derive import accuracy

        cur = deriv
        try:
            res_c = accuracy.cancellation_rescue(
                cur.kernel, target=target, **kwargs
            )
            cur = ingest_result(
                cur,
                res_c,
                verb="stabilize",
                method="cancellation",
                target=target,
            )
        except (DerivationError, accuracy.DerivationError):
            pass
        try:
            res_k = accuracy.kahan_diff_of_products(cur.kernel, target=target)
            cur = ingest_result(
                cur,
                res_k,
                verb="stabilize",
                method="kahan_fma",
                target=target,
            )
        except (DerivationError, accuracy.DerivationError):
            pass
        return cur

    if m == "cancellation":
        from loopty.derive import accuracy

        res = accuracy.cancellation_rescue(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="cancellation", target=target
        )
    if m in ("kahan_fma", "kahan_diff_of_products"):
        from loopty.derive import accuracy

        res = accuracy.kahan_diff_of_products(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="stabilize", method="kahan_fma", target=target
        )
    if m in ("compensated_sum", "kahan", "neumaier", "klein"):
        from loopty.derive import accuracy

        scheme = (
            m
            if m in ("kahan", "neumaier", "klein")
            else kwargs.pop("scheme", kwargs.pop("variant", "neumaier"))
        )
        res = accuracy.compensated_sum(
            deriv.kernel, target=target, method=scheme, **kwargs
        )
        return ingest_result(
            deriv,
            res,
            verb="stabilize",
            method=f"compensated_sum:{scheme}",
            target=target,
        )
    if m in ("dot2", "compensated_dot"):
        from loopty.derive import accuracy

        res = accuracy.compensated_dot(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="dot2", target=target
        )
    if m == "cody_waite":
        from loopty.derive import accuracy

        res = accuracy.cody_waite(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="cody_waite", target=target
        )
    if m == "double_double":
        from loopty.derive import accuracy

        accumulators = kwargs.pop("accumulators", target)
        res = accuracy.double_double(deriv.kernel, accumulators=accumulators)
        return ingest_result(
            deriv, res, verb="stabilize", method="double_double", target=target
        )
    if m == "shewchuk":
        from loopty.derive import predicates

        if "predicate" in kwargs:
            res = predicates.shewchuk_predicate(deriv.kernel, **kwargs)
        elif (
            isinstance(target, str)
            and target.strip().lower() in _KNOWN_SHEWCHUK_PREDICATES
        ):
            res = predicates.shewchuk_predicate(target.strip().lower(), **kwargs)
        else:
            res = predicates.shewchuk_predicate(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="shewchuk", target=target
        )
    if m == "log_semiring":
        from loopty.derive import predicates

        res = predicates.log_semiring(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="log_semiring", target=target
        )
    if m in ("qr", "qr_least_squares"):
        from loopty.derive import predicates

        qr_method = kwargs.pop("qr_method", kwargs.pop("solver", "householder"))
        res = predicates.qr_least_squares(
            deriv.kernel, method=qr_method, **kwargs
        )
        return ingest_result(
            deriv, res, verb="stabilize", method="qr", target=target
        )
    if m == "welford":
        from loopty.derive import tricks

        res = tricks.welford_variance(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="welford", target=target
        )
    if m == "online_softmax":
        from loopty.derive import tricks

        res = tricks.online_softmax(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="stabilize", method="online_softmax", target=target
        )
    if m == "erfcx":
        from loopty.derive import tricks

        res = tricks.erfcx_tail_safe(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="erfcx", target=target
        )
    if m == "kahan_angle":
        from loopty.derive import tricks

        res = tricks.kahan_vector_angle(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="stabilize", method="kahan_angle", target=target
        )
    if m == "kahan_heron":
        from loopty.derive import tricks

        res = tricks.kahan_heron_area(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="stabilize", method="kahan_heron", target=target
        )
    if m == "stable_givens":
        from loopty.derive import tricks

        res = tricks.stable_givens(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="stabilize", method="stable_givens", target=target
        )
    if m == "equilibrate":
        from loopty.derive import accuracy

        res = accuracy.equilibrate(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="stabilize", method="equilibrate", target=target
        )

    raise DerivationError(
        f"unknown stabilize() method {method!r}; expected one of 'auto', "
        "'cancellation', 'kahan_fma', 'compensated_sum', 'dot2', 'cody_waite', "
        "'double_double', 'shewchuk', 'log_semiring', 'qr', 'welford', "
        "'online_softmax', 'erfcx', 'kahan_angle', 'kahan_heron', "
        "'stable_givens', 'equilibrate'"
    )


# ---------------------------------------------------------------------------
# Verb 4: approximate
# ---------------------------------------------------------------------------


def _require_tol(tol: float | None, method: str) -> float:
    if (
        tol is None
        or isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(float(tol))
        or float(tol) <= 0.0
    ):
        raise DerivationRefusal(
            f"approximate(method={method!r}) requires a finite positive "
            f"tolerance `tol`, got {tol!r}"
        )
    return float(tol)


def _names_a_call(kernel: Any, target: Any) -> bool:
    """Whether ``target`` is a function the kernel calls, and nothing of its own."""
    from loopty.derive.accuracy import _all_term_names, _resolve_term
    from loopty.derive.approx_calls import CALLS

    return target in CALLS and target not in _all_term_names(_resolve_term(kernel)[0])


def dispatch_approximate(
    deriv: Derivation,
    target: Any = None,
    tol: float | None = None,
    *,
    method: str = "auto",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "auto":
        if "matrix" in kwargs:
            m = "sparsify"
        elif "coeffs" in kwargs or (
            isinstance(target, Sequence) and not isinstance(target, str | bytes)
        ):
            m = "economize"
        elif "regimes" in kwargs:
            m = "stitch"
        elif "op" in kwargs:
            m = "newton"
        elif "num_deg" in kwargs or "den_deg" in kwargs:
            m = "pade"
        elif _names_a_call(deriv.kernel, target) and "func" not in kwargs:
            m = "call"
        else:
            m = "minimax"

    if m == "base_change":
        from loopty.derive import approx

        res = approx.base_change(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target
        )
    if m == "strength_reduce":
        from loopty.derive import approx

        res = approx.strength_reduce(deriv.kernel, target=target)
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target
        )
    if m in ("sparsify", "sparse_pack"):
        from loopty.derive import structured

        if "matrix" in kwargs and kwargs["matrix"] is not None:
            raise DerivationRefusal(
                "approximate(method='sparsify') on a Derivation rewrites a "
                "constant Table embedded in the kernel in-place and refuses "
                "external `matrix=...` (which would discard the kernel body). "
                "Call standalone sparse_matvec(matrix=...) to synthesize a new "
                "kernel from a raw matrix."
            )
        kwargs.pop("matrix", None)
        sparse_mode = str(kwargs.get("mode", "relative")).strip().lower()
        if sparse_mode == "structural":
            tol_eff = 0.0 if tol is None else float(tol)
            res_sp = structured.sparsify_table(
                deriv.kernel, target=target, tol=tol_eff, **kwargs
            )
            return ingest_result(
                deriv, res_sp, verb="approximate", method="sparsify", target=target
            )
        tol_f = _require_tol(tol, m)
        res_sp = structured.sparsify_table(
            deriv.kernel, target=target, tol=tol_f, **kwargs
        )
        return ingest_result(
            deriv,
            res_sp,
            verb="approximate",
            method="sparsify",
            target=target,
            tol=tol_f,
        )

    tol_f = _require_tol(tol, m)

    if m == "call":
        from loopty.derive.approx_calls import approximate_calls

        res = approximate_calls(deriv.kernel, target, tol_f, **kwargs)
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target, tol=tol_f
        )
    if m == "minimax":
        from loopty.derive import approx

        res = approx.minimax_approx(
            deriv.kernel, target=target, tol=tol_f, **kwargs
        )
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target, tol=tol_f
        )
    if m == "pade":
        from loopty.derive import approx

        res = approx.pade_approx(
            deriv.kernel, target=target, tol=tol_f, **kwargs
        )
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target, tol=tol_f
        )
    if m in ("newton", "halley"):
        from loopty.derive import approx

        res = approx.newton_refine(
            deriv.kernel, target=target, method=m, tol=tol_f, **kwargs  # type: ignore[arg-type]
        )
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target, tol=tol_f
        )
    if m == "economize":
        from loopty.derive import series

        coeffs = kwargs.pop("coeffs", None)
        if coeffs is None:
            if isinstance(target, Sequence) and not isinstance(target, str | bytes):
                coeffs = target
            else:
                raise DerivationError(
                    "approximate(method='economize') requires `coeffs`"
                )
        res = series.economize(coeffs, tol=tol_f, **kwargs)
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target, tol=tol_f
        )
    if m == "stitch":
        from loopty.derive import series

        regimes = kwargs.pop("regimes", None)
        func = kwargs.pop("func", None)
        if regimes is not None:
            res = series.stitch_regimes(regimes, tol=tol_f, **kwargs)
        else:
            fn_label = (
                func.strip().lower()
                if isinstance(func, str)
                else (target.strip().lower() if isinstance(target, str) else "")
            )
            if fn_label == "exp1":
                res = series.derive_exp1_stitched(tol=tol_f, **kwargs)
            elif fn_label == "erfc":
                res = series.derive_erfc_stitched(tol=tol_f, **kwargs)
            else:
                raise DerivationError(
                    "approximate(method='stitch') requires `regimes=...` or "
                    "`func='exp1'|'erfc'`"
                )
        return ingest_result(
            deriv, res, verb="approximate", method=m, target=target, tol=tol_f
        )

    raise DerivationError(
        f"unknown approximate() method {method!r}; expected one of 'auto', 'call', "
        "'minimax', 'economize', 'pade', 'newton', 'halley', 'stitch', "
        "'base_change', 'strength_reduce', 'sparsify'"
    )


# ---------------------------------------------------------------------------
# Verb 5: factor
# ---------------------------------------------------------------------------


def dispatch_factor(
    deriv: Derivation,
    target: Any = None,
    *,
    method: str = "symmetric",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "symmetric":
        axis = kwargs.pop("axis", target)
        return deriv.fold_symmetric(axis, **kwargs)
    if m == "complex_split":
        return deriv.split_complex()
    if m == "gauss_3m":
        from loopty.derive import tricks

        res = tricks.gauss_3m(deriv.kernel, target=target)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "winograd":
        from loopty.derive import tricks

        res = tricks.winograd_conv1d(deriv.kernel, target=target, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "karatsuba":
        from loopty.derive import tricks

        res = tricks.karatsuba_poly(deriv.kernel, target=target, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "butterfly":
        from loopty.derive import tricks

        res = tricks.factor_butterfly(deriv.kernel, target=target, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "real_fft":
        from loopty.derive import series

        res = series.real_fft_pack(**kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "two_real_fft":
        from loopty.derive import series

        res = series.two_real_fft(**kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "dct_via_fft":
        from loopty.derive import spectral

        mode = kwargs.pop("mode", "dct2")
        res = spectral.dct_bluestein_reduce(deriv.kernel, mode=mode, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "bluestein":
        from loopty.derive import spectral

        res = spectral.dct_bluestein_reduce(
            deriv.kernel, mode="bluestein", **kwargs
        )
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "wavelet_lifting":
        from loopty.derive import spectral

        res = spectral.wavelet_lifting(deriv.kernel, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "christoffel_darboux":
        from loopty.derive import predicates

        if (
            "family" not in kwargs
            and isinstance(target, str)
            and target.strip().lower() in _KNOWN_ORTHO_FAMILIES
        ):
            kwargs["family"] = target.strip().lower()
        res = predicates.christoffel_darboux(deriv.kernel, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "addition_theorem":
        from loopty.derive import spectral

        res = spectral.addition_theorem_factor(deriv.kernel, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "ozaki":
        from loopty.derive import accuracy

        res = accuracy.ozaki_slice(deriv.kernel, target=target, **kwargs)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)
    if m == "regge_racah":
        from loopty.derive import spectral

        res = spectral.regge_racah_fold(deriv.kernel)
        return ingest_result(deriv, res, verb="factor", method=m, target=target)

    raise DerivationError(
        f"unknown factor() method {method!r}; expected one of 'symmetric', "
        "'complex_split', 'gauss_3m', 'winograd', 'karatsuba', 'butterfly', "
        "'real_fft', 'two_real_fft', 'dct_via_fft', 'bluestein', "
        "'wavelet_lifting', 'christoffel_darboux', 'addition_theorem', "
        "'ozaki', 'regge_racah'"
    )


# ---------------------------------------------------------------------------
# Verb 6: accelerate
# ---------------------------------------------------------------------------


def dispatch_accelerate(
    deriv: Derivation,
    target: Any = None,
    *,
    method: str = "auto",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "auto":
        m = "levin_u"
    if m in ("euler", "aitken", "wynn", "levin_u", "richardson"):
        from loopty.derive import series

        res = series.accelerate(m, **kwargs)  # type: ignore[arg-type]
        return ingest_result(
            deriv, res, verb="accelerate", method=m, target=target
        )
    if m == "euler_maclaurin":
        from loopty.derive import spectral

        res = spectral.euler_maclaurin(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="accelerate", method=m, target=target
        )
    if m == "poisson_ewald":
        from loopty.derive import spectral

        res = spectral.poisson_ewald_split(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="accelerate", method=m, target=target
        )

    raise DerivationError(
        f"unknown accelerate() method {method!r}; expected one of 'auto', "
        "'euler', 'aitken', 'wynn', 'levin_u', 'richardson', "
        "'euler_maclaurin', 'poisson_ewald'"
    )


# ---------------------------------------------------------------------------
# Verb 7: reduce_domain
# ---------------------------------------------------------------------------

_DOMAIN_RULE_ALIASES: dict[str, str] = {
    "kummer": "kummer_first",
    "kummer_first": "kummer_first",
    "pfaff": "hypergeom_pfaff",
    "hypergeom_pfaff": "hypergeom_pfaff",
    "euler_2f1": "hypergeom_euler",
    "hypergeom_euler": "hypergeom_euler",
    "mobius": "hypergeom_mobius",
    "hypergeom_mobius": "hypergeom_mobius",
    "gamma_reflection": "gamma_reflection",
    "reflection": "gamma_reflection",
    "gamma_duplication": "gamma_duplication",
    "duplication": "gamma_duplication",
    "exp_scale": "exponential_scale_factor",
    "exponential_scale_factor": "exponential_scale_factor",
}


def dispatch_reduce_domain(
    deriv: Derivation,
    target: Any = None,
    *,
    rule: str = "kummer",
    **kwargs: Any,
) -> Derivation:
    r = rule.strip().lower()
    if r in _DOMAIN_RULE_ALIASES:
        from loopty.derive import spectral

        canonical = _DOMAIN_RULE_ALIASES[r]
        res = spectral.functional_reduce(
            deriv.kernel, rule=canonical, **kwargs  # type: ignore[arg-type]
        )
        return ingest_result(
            deriv, res, verb="reduce_domain", method=r, target=target
        )
    if r == "agm":
        from loopty.derive import series

        res = series.agm_reduce(**kwargs)
        return ingest_result(
            deriv, res, verb="reduce_domain", method="agm", target=target
        )
    if r == "carlson":
        from loopty.derive import series

        res = series.carlson_rf(**kwargs)
        return ingest_result(
            deriv, res, verb="reduce_domain", method="carlson", target=target
        )
    if r == "cody_waite":
        from loopty.derive import accuracy

        res = accuracy.cody_waite(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="reduce_domain", method="cody_waite", target=target
        )

    raise DerivationError(
        f"unknown reduce_domain() rule {rule!r}; expected one of 'kummer', "
        "'pfaff', 'euler_2f1', 'mobius', 'gamma_reflection', "
        "'gamma_duplication', 'agm', 'carlson', 'exp_scale', 'cody_waite'"
    )


# ---------------------------------------------------------------------------
# Verb 8: solve_structured
# ---------------------------------------------------------------------------

_LOW_RANK_MODES = frozenset(
    {
        "woodbury",
        "sherman_morrison",
        "cyclic_tridiag",
        "broyden",
        "broyden_inverse",
        "lbfgs",
    }
)


def dispatch_solve_structured(
    deriv: Derivation,
    target: Any = None,
    *,
    structure: str = "low_rank",
    **kwargs: Any,
) -> Derivation:
    from loopty.derive import structured

    s = structure.strip().lower()
    if s == "low_rank":
        mode = kwargs.pop("mode", "woodbury")
        res = structured.low_rank_update(deriv.kernel, mode=mode, **kwargs)
        return ingest_result(
            deriv, res, verb="solve_structured", method=mode, target=target
        )
    if s in _LOW_RANK_MODES:
        res = structured.low_rank_update(deriv.kernel, mode=s, **kwargs)  # type: ignore[arg-type]
        return ingest_result(
            deriv, res, verb="solve_structured", method=s, target=target
        )
    if s == "toeplitz":
        mode = kwargs.pop("mode", "symmetric")
        res = structured.levinson_toeplitz(deriv.kernel, mode=mode, **kwargs)
        return ingest_result(
            deriv, res, verb="solve_structured", method="toeplitz", target=target
        )
    if s == "vandermonde":
        res = structured.levinson_toeplitz(
            deriv.kernel, mode="vandermonde", **kwargs
        )
        return ingest_result(
            deriv,
            res,
            verb="solve_structured",
            method="vandermonde",
            target=target,
        )
    if s == "cyclic_reduction":
        res = structured.cyclic_reduction(deriv.kernel, **kwargs)
        return ingest_result(
            deriv,
            res,
            verb="solve_structured",
            method="cyclic_reduction",
            target=target,
        )
    if s == "householder":
        res = structured.householder_reflect(deriv.kernel, **kwargs)
        return ingest_result(
            deriv,
            res,
            verb="solve_structured",
            method="householder",
            target=target,
        )
    if s == "iterative_refine":
        res = structured.iterative_refine(deriv.kernel, **kwargs)
        return ingest_result(
            deriv,
            res,
            verb="solve_structured",
            method="iterative_refine",
            target=target,
        )

    raise DerivationError(
        f"unknown solve_structured() structure {structure!r}; expected one of "
        "'low_rank', 'woodbury', 'sherman_morrison', 'cyclic_tridiag', "
        "'broyden', 'broyden_inverse', 'lbfgs', 'toeplitz', 'vandermonde', "
        "'cyclic_reduction', 'householder', 'iterative_refine'"
    )


# ---------------------------------------------------------------------------
# Verb 9a: integrate
# ---------------------------------------------------------------------------


def dispatch_integrate(
    deriv: Derivation,
    target: Any = None,
    *,
    method: str = "de_tanh_sinh",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "de_tanh_sinh":
        from loopty.derive import series

        integrand = kwargs.pop("integrand", None)
        if integrand is None:
            if callable(target):
                integrand = target
            else:
                raise DerivationError(
                    "integrate(method='de_tanh_sinh') requires a callable "
                    "`integrand` (or callable `target`)"
                )
        res = series.de_quadrature(integrand, **kwargs)
        return ingest_result(
            deriv, res, verb="integrate", method=m, target=target
        )
    if m == "golub_welsch":
        from loopty.derive import predicates

        if (
            "family" not in kwargs
            and isinstance(target, str)
            and target.strip().lower() in _KNOWN_ORTHO_FAMILIES
        ):
            kwargs["family"] = target.strip().lower()
        res = predicates.golub_welsch(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="integrate", method=m, target=target
        )
    if m in ("filon", "filon_cc"):
        from loopty.derive import spectral

        res = spectral.oscillatory_quadrature(
            deriv.kernel, method="filon_cc", **kwargs
        )
        return ingest_result(
            deriv, res, verb="integrate", method="filon", target=target
        )
    if m == "levin":
        from loopty.derive import spectral

        res = spectral.oscillatory_quadrature(
            deriv.kernel, method="levin", **kwargs
        )
        return ingest_result(
            deriv, res, verb="integrate", method="levin", target=target
        )
    if m == "singularity_subtract":
        from loopty.derive import predicates

        res = predicates.singularity_subtract(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="integrate", method=m, target=target
        )
    if m in ("verlet", "strang", "yoshida4", "adi", "adi_peaceman_rachford"):
        from loopty.derive import dynamics

        scheme = "adi_peaceman_rachford" if m == "adi" else m
        res = dynamics.symplectic_split(
            deriv.kernel, scheme=scheme, **kwargs  # type: ignore[arg-type]
        )
        return ingest_result(
            deriv, res, verb="integrate", method=m, target=target
        )
    if m == "phase_amplitude":
        from loopty.derive import dynamics

        res = dynamics.phase_amplitude_ode(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="integrate", method=m, target=target
        )

    raise DerivationError(
        f"unknown integrate() method {method!r}; expected one of "
        "'de_tanh_sinh', 'golub_welsch', 'filon', 'levin', "
        "'singularity_subtract', 'verlet', 'strang', 'yoshida4', 'adi', "
        "'phase_amplitude'"
    )


# ---------------------------------------------------------------------------
# Verb 9b: parallelize_math
# ---------------------------------------------------------------------------


def dispatch_parallelize_math(
    deriv: Derivation,
    target: Any = None,
    *,
    method: str = "counter_rng",
    **kwargs: Any,
) -> Derivation:
    m = method.strip().lower()
    if m == "counter_rng":
        from loopty.derive import dynamics

        res = dynamics.counter_rng(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "sobol_gray":
        from loopty.derive import dynamics

        res = dynamics.sobol_gray_recurrence(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "sorting_network":
        from loopty.derive import dynamics

        res = dynamics.sorting_network_branchless(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "branchless_bsearch":
        from loopty.derive import predicates

        res = predicates.branchless_bsearch(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "morton_encode":
        from loopty.derive import tricks

        res = tricks.morton_encode(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "morton_decode":
        from loopty.derive import tricks

        res = tricks.morton_decode(deriv.kernel, target=target, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "montgomery":
        from loopty.derive import dynamics

        res = dynamics.montgomery_mul(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )
    if m == "bit_reversal":
        from loopty.derive import dynamics

        res = dynamics.bit_reversal_permute(deriv.kernel, **kwargs)
        return ingest_result(
            deriv, res, verb="parallelize_math", method=m, target=target
        )

    raise DerivationError(
        f"unknown parallelize_math() method {method!r}; expected one of "
        "'counter_rng', 'sobol_gray', 'sorting_network', 'branchless_bsearch', "
        "'morton_encode', 'morton_decode', 'montgomery', 'bit_reversal'"
    )
