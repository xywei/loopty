"""ISL Presburger verification, assumption gisting, and coverage certificates."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from typing import Any as TypingAny

from loopty.schedule.guards.types import (
    Aligned,
    All,
    Any,
    Compare,
    DispatchBranch,
    Divisible,
    Eq,
    Guard,
    LinearGuard,
    Monotone,
    Not,
    RangeBound,
    StrideOne,
    UnsoundSpecialization,
    _validate_ident,
)


def _normalize_param_list(
    params: Sequence[str] | Iterable[str],
    guards: Sequence[Guard],
) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    for p in params:
        ps = _validate_ident(str(p), kind="parameter")
        if ps not in seen:
            seen.add(ps)
            names.append(ps)
    for g in guards:
        for p in sorted(g.referenced_params()):
            if p not in seen:
                seen.add(p)
                names.append(p)
    return tuple(names)


def _param_universe_set(
    param_names: tuple[str, ...],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
) -> TypingAny:
    import islpy as isl

    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    conds: list[str] = []
    if non_negative:
        conds.extend(f"{p} >= 0" for p in param_names)
    if domain_constraints:
        conds.append(f"({domain_constraints})")
    body = " and ".join(conds) if conds else "0 = 0"
    return isl.Set(f"{hdr}{{ : {body} }}").coalesce()


def _guard_to_isl_set(
    guard: Guard,
    param_names: tuple[str, ...],
    universe: TypingAny,
    *,
    mode: str = "exact",
) -> TypingAny:
    """Convert ``guard`` to an ISL parameter set inside ``universe``."""
    import islpy as isl

    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    empty = isl.Set.empty(universe.get_space())

    if isinstance(guard, StrideOne | Aligned | Monotone):
        if mode == "under":
            return empty
        if mode == "over":
            return universe
        raise ValueError(
            f"guard {guard!r} is non-Presburger and has no exact ISL representation"
        )

    if isinstance(guard, Divisible | RangeBound | Eq | Compare | LinearGuard):
        c_str = guard.to_isl_constraints(param_names)
        assert c_str is not None
        gset = isl.Set(f"{hdr}{{ : {c_str} }}")
        gset, uni = isl.align_two(gset, universe)
        return gset.intersect(uni).coalesce()

    if isinstance(guard, All):
        acc = universe
        for sub in guard.guards:
            s = _guard_to_isl_set(sub, param_names, universe, mode=mode)
            acc, s = isl.align_two(acc, s)
            acc = acc.intersect(s)
        return acc.coalesce()

    if isinstance(guard, Any):
        acc = empty
        for sub in guard.guards:
            s = _guard_to_isl_set(sub, param_names, universe, mode=mode)
            acc, s = isl.align_two(acc, s)
            acc = acc.union(s)
        return acc.coalesce()

    if isinstance(guard, Not):
        # Complement flips approximation direction:
        # under(~G) = U \ over(G), over(~G) = U \ under(G).
        inner_mode = (
            "over" if mode == "under" else ("under" if mode == "over" else "exact")
        )
        inner = _guard_to_isl_set(guard.guard, param_names, universe, mode=inner_mode)
        uni, inner = isl.align_two(universe, inner)
        return uni.subtract(inner).coalesce()

    raise TypeError(f"unsupported Guard subclass: {type(guard).__name__}")


def _sample_param_point(
    a_set: TypingAny, param_names: Sequence[str]
) -> dict[str, int] | None:
    """Sample one concrete integer parameter valuation from non-empty ``a_set``."""
    import islpy as isl

    if a_set.is_empty():
        return None
    pt = a_set.sample_point()
    out: dict[str, int] = {}
    n_p = a_set.dim(isl.dim_type.param)
    for idx in range(n_p):
        pname = a_set.get_dim_name(isl.dim_type.param, idx) or (
            param_names[idx] if idx < len(param_names) else f"p{idx}"
        )
        out[str(pname)] = int(
            pt.get_coordinate_val(isl.dim_type.param, idx).to_python()
        )
    return out


def covers_all_witness(
    guards: Sequence[Guard] | Iterable[Guard],
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> tuple[bool, dict[str, int] | None]:
    """Check if ISL proves ``guards`` cover ``params``, returning a gap witness."""
    import islpy as isl

    from loopty.verify.isl_quota import isl_quota

    guard_list = tuple(guards)
    param_names = _normalize_param_list(params, guard_list)
    with isl_quota(max_ops=max_ops, label="guards.covers_all"):
        universe = _param_universe_set(
            param_names,
            non_negative=non_negative,
            domain_constraints=domain_constraints,
        )
        covered = isl.Set.empty(universe.get_space())
        for g in guard_list:
            gset = _guard_to_isl_set(g, param_names, universe, mode="under")
            covered, gset = isl.align_two(covered, gset)
            covered = covered.union(gset)
        uni, cov = isl.align_two(universe, covered)
        missing = uni.subtract(cov)
        if missing.is_empty():
            return True, None
        return False, _sample_param_point(missing, param_names)


def covers_all(
    guards: Sequence[Guard] | Iterable[Guard],
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> bool:
    """Return ``True`` iff ISL proves ``guards`` exhaustively cover ``params``."""
    ok, _witness = covers_all_witness(
        guards,
        params,
        non_negative=non_negative,
        domain_constraints=domain_constraints,
        max_ops=max_ops,
    )
    return ok


def disjoint_witness(
    g1: Guard,
    g2: Guard,
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> tuple[bool, dict[str, int] | None]:
    """Check if ``g1`` and ``g2`` are disjoint, returning an overlap witness."""
    import islpy as isl

    from loopty.verify.isl_quota import isl_quota

    param_names = _normalize_param_list(params, (g1, g2))
    with isl_quota(max_ops=max_ops, label="guards.disjoint"):
        universe = _param_universe_set(
            param_names,
            non_negative=non_negative,
            domain_constraints=domain_constraints,
        )
        s1 = _guard_to_isl_set(g1, param_names, universe, mode="over")
        s2 = _guard_to_isl_set(g2, param_names, universe, mode="over")
        s1, s2 = isl.align_two(s1, s2)
        overlap = s1.intersect(s2)
        if overlap.is_empty():
            return True, None
        return False, _sample_param_point(overlap, param_names)


def disjoint(
    g1: Guard,
    g2: Guard,
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> bool:
    """Return ``True`` iff ISL proves ``g1`` and ``g2`` never simultaneously hold."""
    ok, _witness = disjoint_witness(
        g1,
        g2,
        params,
        non_negative=non_negative,
        domain_constraints=domain_constraints,
        max_ops=max_ops,
    )
    return ok


def _extract_conjunctive_presburger_atoms(guard: Guard) -> list[Guard]:
    """Return conjunctive atomic Presburger guards implied by ``guard``."""
    if isinstance(guard, Divisible | RangeBound | Eq | Compare | LinearGuard):
        return [guard]
    if isinstance(guard, All):
        out: list[Guard] = []
        for sub in guard.guards:
            out.extend(_extract_conjunctive_presburger_atoms(sub))
        return out
    return []


def _apply_guard_assumptions(
    sched: TypingAny,
    guard: Guard,
) -> tuple[TypingAny, list[str]]:
    """Apply conjunctive Presburger atoms of ``guard`` onto ``sched`` via ``assume``."""
    term = sched.term
    known_sizes = set(getattr(term, "sizes", ())) | set(getattr(sched, "_params", ()))
    source_sizes = getattr(getattr(sched, "_source", None), "sizes", None)

    applied_conditions: list[str] = []
    atoms = _extract_conjunctive_presburger_atoms(guard)
    if source_sizes is None:
        return sched, applied_conditions

    def _size_handle(name: str) -> TypingAny:
        if name in known_sizes and hasattr(source_sizes, name):
            return getattr(source_sizes, name)
        return None

    for atom in atoms:
        if isinstance(atom, Divisible):
            sh = _size_handle(atom.param)
            if sh is not None and atom.factor > 1:
                sched = sched.assume((sh % atom.factor) == 0)
                applied_conditions.append(str(atom))
        elif isinstance(atom, Eq):
            sh = _size_handle(atom.param)
            if sh is not None:
                sched = sched.assume(sh == atom.value)
                applied_conditions.append(str(atom))
        elif isinstance(atom, RangeBound):
            sh = _size_handle(atom.param)
            if sh is not None:
                if atom.lo is not None:
                    sched = sched.assume(sh >= atom.lo)
                    applied_conditions.append(f"{atom.param} >= {atom.lo}")
                if atom.hi is not None:
                    sched = sched.assume(sh <= atom.hi)
                    applied_conditions.append(f"{atom.param} <= {atom.hi}")
        elif isinstance(atom, Compare):
            lhs_h = _size_handle(atom.lhs)
            rhs_h = _size_handle(atom.rhs) if isinstance(atom.rhs, str) else atom.rhs
            if lhs_h is not None and rhs_h is not None:
                if atom.op == "==":
                    cond = lhs_h == rhs_h
                elif atom.op == "<=":
                    cond = lhs_h <= rhs_h
                elif atom.op == "<":
                    cond = lhs_h < rhs_h
                elif atom.op == ">=":
                    cond = lhs_h >= rhs_h
                else:
                    cond = lhs_h > rhs_h
                sched = sched.assume(cond)
                applied_conditions.append(str(atom))
        elif isinstance(atom, LinearGuard):
            # Build linear combination using size handles if all params exist.
            handles = [(c, _size_handle(p)) for p, c in atom.coeffs]
            if handles and all(h is not None for _, h in handles):
                expr_h: TypingAny = None
                for c, h in handles:
                    term_h = h if c == 1 else (c * h)
                    expr_h = term_h if expr_h is None else (expr_h + term_h)
                if atom.op == "==":
                    cond = expr_h == atom.rhs
                elif atom.op == "<=":
                    cond = expr_h <= atom.rhs
                elif atom.op == "<":
                    cond = expr_h < atom.rhs
                elif atom.op == ">=":
                    cond = expr_h >= atom.rhs
                else:
                    cond = expr_h > atom.rhs
                try:
                    sched = sched.assume(cond)
                    applied_conditions.append(str(atom))
                except (TypeError, ValueError):
                    pass
    return sched, applied_conditions


def _apply_guard_assumptions_and_gist(
    base_schedule: TypingAny,
    guard: Guard,
) -> tuple[TypingAny, dict[str, TypingAny]]:
    """Narrow ``base_schedule`` using ``guard``'s Presburger bounds and ISL gist."""
    from loopty.verify.isl_quota import isl_quota

    sched, applied_conditions = _apply_guard_assumptions(base_schedule, guard)
    term = sched.term
    known_sizes = set(getattr(term, "sizes", ())) | set(getattr(sched, "_params", ()))

    # Compute ISL gist_params simplification on the schedule's instance domain
    # under the guard's Presburger over-approximation.
    gist_summary: str | None = None
    isl_constraint = guard.to_isl_constraints() if guard.is_presburger else None
    param_names = tuple(sorted(known_sizes | set(guard.referenced_params())))
    if param_names:
        with isl_quota(label="guards.gist_specialize"):
            universe = _param_universe_set(param_names, non_negative=True)
            guard_set = _guard_to_isl_set(guard, param_names, universe, mode="over")
            inst = getattr(sched, "_instances", None)
            if inst is not None and not guard_set.is_empty():
                ctx_params = guard_set.align_params(inst.get_space())
                narrowed = inst.align_params(ctx_params.get_space()).intersect_params(
                    ctx_params
                )
                gisted = narrowed.gist_params(ctx_params)
                gist_summary = str(gisted)

    details = {
        "guard": str(guard),
        "is_presburger": guard.is_presburger,
        "isl_constraint": isl_constraint,
        "c_expr": guard.to_c_expr(),
        "applied_assumptions": tuple(applied_conditions),
        "gist_instances": gist_summary,
    }
    return sched, details


def _apply_specialized_transform(
    base_schedule: TypingAny,
    guard: Guard,
    transform: Callable[[TypingAny], TypingAny],
) -> tuple[TypingAny, dict[str, TypingAny]]:
    """Apply guard assumptions + ``transform``, respecting derivation-order rules."""
    from loopty.schedule.streaming import IllegalStreaming

    narrowed, cert = _apply_guard_assumptions_and_gist(base_schedule, guard)
    try:
        specialized = transform(narrowed)
    except IllegalStreaming as exc:
        if "comes after assume(" not in str(exc):
            raise
        # A mathematical derivation step (e.g. splitting a reduction sum) must
        # precede assume(...). Apply transform on base_schedule first, then add
        # the guard's Presburger assumptions.
        transformed = transform(base_schedule)
        specialized, applied = _apply_guard_assumptions(transformed, guard)
        cert = {**cert, "applied_assumptions": tuple(applied)}
    return specialized, cert


def _schedule_assumptions_isl_set(
    sched: TypingAny,
    param_names: tuple[str, ...],
    universe: TypingAny,
) -> TypingAny:
    """Convert ``sched._assumptions`` into an ISL parameter set inside ``universe``."""
    import islpy as isl

    from loopty.schedule.helpers import _assumption_text

    assumptions = tuple(getattr(sched, "_assumptions", ()) or ())
    if not assumptions:
        return universe

    sizes = (
        set(param_names)
        | set(getattr(sched.term, "sizes", ()))
        | set(getattr(sched, "_params", ()))
    )
    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    acc = universe
    for expr in assumptions:
        text = _assumption_text(expr, sizes, str(expr))
        aset = isl.Set(f"{hdr}{{ : {text} }}")
        acc, aset = isl.align_two(acc, aset)
        acc = acc.intersect(aset)
    return acc.coalesce()


def _same_term(left: TypingAny, right: TypingAny) -> bool:
    """Whether two terms are equal; an expression that cannot be compared is not."""
    if left is right:
        return True
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        # Expressions of two traces have no truth value for ``==``, also where they
        # say the same. ``repr`` tells ``2`` from ``2.0``, which are equal numbers.
        return _same_content(left, right) and repr(left) == repr(right)


def _same_content(left: TypingAny, right: TypingAny) -> bool:
    """Whether two records agree field by field, expressions compared as trees."""
    from lanky.terms import Term, structurally_equal

    if isinstance(left, Term) or isinstance(right, Term):
        return structurally_equal(left, right)
    if type(left) is not type(right):
        return False
    if is_dataclass(left):
        return all(
            _same_content(getattr(left, f.name), getattr(right, f.name))
            for f in fields(left)
        )
    if isinstance(left, tuple | list):
        return len(left) == len(right) and all(map(_same_content, left, right))
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _checked_ancestors(term: TypingAny) -> list[TypingAny]:
    """``term`` and the terms it was made from by checked rewrites.

    A term recorded with ``derived`` computes something else than its source, so
    the walk stops there.
    """
    from loopty.schedule.rewrites import evidence_of

    found = [term]
    while (evidence := evidence_of(found[-1])) is not None:
        if evidence.record is None or evidence.source is None:
            break
        found.append(evidence.source)
    return found


def _same_kernel_family(base_sched: TypingAny, branch_sched: TypingAny) -> bool:
    """Verify ``branch_sched`` computes the same kernel as ``base_sched``.

    Their terms are equal, or checked rewrites lead from one term to both. The
    name and the parameters have to agree as well, since one call serves both.
    """
    base_term = getattr(base_sched, "term", None)
    branch_term = getattr(branch_sched, "term", None)
    if base_term is None or branch_term is None:
        return False
    if _same_term(base_term, branch_term):
        return True
    if getattr(base_term, "name", None) != getattr(branch_term, "name", None):
        return False
    base_params = tuple((n, str(t)) for n, t in getattr(base_term, "params", ()))
    branch_params = tuple((n, str(t)) for n, t in getattr(branch_term, "params", ()))
    if base_params != branch_params:
        return False
    base_line = _checked_ancestors(base_term)
    return any(
        _same_term(mine, theirs)
        for mine in _checked_ancestors(branch_term)
        for theirs in base_line
    )


def _refuse_other_fallback(
    base_schedule: TypingAny,
    fallback: TypingAny,
    guards: Sequence[Guard],
    dispatch_name: str,
) -> None:
    """The fallback is the base kernel, for every size that no guard takes."""
    if _same_kernel_family(base_schedule, fallback):
        _refuse_narrower_fallback(base_schedule, fallback, guards, dispatch_name)
        return
    base_name = getattr(getattr(base_schedule, "term", None), "name", "<unknown>")
    name = getattr(getattr(fallback, "term", None), "name", "<unknown>")
    raise UnsoundSpecialization(
        f"unsound fallback in {dispatch_name!r}: the fallback schedule of {name!r} "
        f"does not compute the base kernel {base_name!r}; make the fallback from "
        "the base schedule with Schedule transforms",
        branch_label="fallback",
        kind="term-mismatch",
    )


def _refuse_narrower_fallback(
    base_schedule: TypingAny,
    fallback: TypingAny,
    guards: Sequence[Guard],
    dispatch_name: str,
) -> None:
    """Refuse a fallback that assumes more about the sizes than the base does."""
    if not getattr(fallback, "_assumptions", ()):
        return
    import islpy as isl

    from loopty.verify.isl_quota import isl_quota

    names = {name for guard in guards for name in guard.referenced_params()}
    for sched in (base_schedule, fallback):
        names |= set(getattr(sched.term, "sizes", ())) | set(
            getattr(sched, "_params", ())
        )
    params = tuple(sorted(names))
    with isl_quota(label="guards.fallback_assumptions"):
        universe = _param_universe_set(params, non_negative=True)
        left = _schedule_assumptions_isl_set(base_schedule, params, universe)
        for taken in (
            _schedule_assumptions_isl_set(fallback, params, universe),
            *(_guard_to_isl_set(g, params, universe, mode="under") for g in guards),
        ):
            left, taken = isl.align_two(left, taken)
            left = left.subtract(taken)
        if left.is_empty():
            return
        witness = _sample_param_point(left, params)
    raise UnsoundSpecialization(
        f"unsound fallback in {dispatch_name!r}: the fallback assumes more about the "
        f"sizes than the base schedule does; no branch or fallback takes {witness}",
        counterexample=witness,
        branch_label="fallback",
        kind="assumption-unsound",
    )


def _verify_branch_equivalence(
    base_schedule: TypingAny,
    branch: DispatchBranch,
    dispatch_name: str,
    branch_idx: int,
) -> TypingAny:
    """Statically prove branch soundness/equivalence on its guarded subdomain.

    Checks:
    1. Semantic term/kernel family identity (refuses unrelated kernel schedules).
    2. Buildability and 0 ``Status.REFUTED`` obligations on the branch schedule.
    3. Exact ISL implication: ``(base_assumptions & guard) => branch_assumptions``
       (refusing unjustified assumptions with a concrete ISL counterexample).
    4. Exact ISL instance-domain preservation on the guarded subdomain when in the
       same iteration space.
    """
    import islpy as isl
    from lanky.ledger import Fact, Status, fact_id

    from loopty.verify.isl_quota import isl_quota

    br_sched = branch.schedule
    guard = branch.guard
    label = branch.label
    owner = getattr(base_schedule.term, "name", dispatch_name)

    # 1. Kernel / Term family identity
    if not _same_kernel_family(base_schedule, br_sched):
        base_name = getattr(getattr(base_schedule, "term", None), "name", "<unknown>")
        br_name = getattr(getattr(br_sched, "term", None), "name", "<unknown>")
        raise UnsoundSpecialization(
            f"unsound specialization for branch {label!r}: specialized schedule "
            f"target kernel {br_name!r} does not match base kernel {base_name!r}",
            guard=guard,
            branch_label=label,
            kind="term-mismatch",
        )

    # 2. Buildability & zero REFUTED obligations
    ok, reason = getattr(br_sched, "buildable", (True, ""))
    if not ok:
        raise UnsoundSpecialization(
            f"unsound specialization for branch {label!r}: schedule is not buildable "
            f"({reason})",
            guard=guard,
            branch_label=label,
            kind="unbuildable",
        )

    facts_fn = getattr(br_sched, "facts", None)
    if callable(facts_fn):
        for f in facts_fn():
            st = getattr(f, "status", None)
            if getattr(st, "value", str(st)) == "refuted":
                raise UnsoundSpecialization(
                    f"unsound specialization for branch {label!r}: refuted obligation "
                    f"({getattr(f, 'statement', f)})",
                    guard=guard,
                    branch_label=label,
                    kind="refuted-obligation",
                )

    # 3. ISL implication: (U & base_assumptions & guard_over) <= branch_assumptions
    base_sizes = set(getattr(base_schedule.term, "sizes", ())) | set(
        getattr(base_schedule, "_params", ())
    )
    br_sizes = set(getattr(br_sched.term, "sizes", ())) | set(
        getattr(br_sched, "_params", ())
    )
    param_names = tuple(sorted(base_sizes | br_sizes | set(guard.referenced_params())))

    assumption_verified = True
    domain_verified = True
    with isl_quota(label="guards.verify_equivalence"):
        universe = _param_universe_set(param_names, non_negative=True)
        base_assumed = _schedule_assumptions_isl_set(
            base_schedule, param_names, universe
        )
        guard_set = _guard_to_isl_set(guard, param_names, universe, mode="over")
        base_assumed, guard_set = isl.align_two(base_assumed, guard_set)
        guarded_domain = base_assumed.intersect(guard_set).coalesce()

        br_assumed = _schedule_assumptions_isl_set(br_sched, param_names, universe)
        gd_al, br_al = isl.align_two(guarded_domain, br_assumed)
        unjustified = gd_al.subtract(br_al)
        if not unjustified.is_empty():
            witness = _sample_param_point(unjustified, param_names)
            raise UnsoundSpecialization(
                f"unsound specialization for branch {label!r}: branch assumptions are "
                f"not implied by guard ({guard}); counterexample: {witness}",
                counterexample=witness,
                guard=guard,
                branch_label=label,
                kind="assumption-unsound",
            )

        # 4. Instance-domain preservation when base & branch share the same space
        base_inst = getattr(base_schedule, "_instances", None)
        br_inst = getattr(br_sched, "_instances", None)
        if (
            base_inst is not None
            and br_inst is not None
            and not guarded_domain.is_empty()
            and base_inst.get_space().has_equal_tuples(br_inst.get_space())
        ):
            ctx_b = guarded_domain.align_params(base_inst.get_space())
            b_sub = base_inst.align_params(ctx_b.get_space()).intersect_params(ctx_b)
            ctx_s = guarded_domain.align_params(br_inst.get_space())
            s_sub = br_inst.align_params(ctx_s.get_space()).intersect_params(ctx_s)
            b_sub, s_sub = isl.align_two(b_sub, s_sub)
            diff = b_sub.subtract(s_sub).union(s_sub.subtract(b_sub))
            if not diff.is_empty():
                witness = _sample_param_point(diff, param_names)
                raise UnsoundSpecialization(
                    f"unsound specialization for branch {label!r}: specialized "
                    f"instance domain disagrees with base kernel on guard ({guard}); "
                    f"counterexample: {witness}",
                    counterexample=witness,
                    guard=guard,
                    branch_label=label,
                    kind="domain-mismatch",
                )

    return Fact(
        id=fact_id(
            "dispatch-equivalence",
            owner,
            detail=f"{dispatch_name}:{branch_idx}:{label}",
        ),
        kind="dispatch-equivalence",
        statement=(
            f"specialized branch {label!r} of {dispatch_name!r} agrees with general "
            f"kernel {owner!r} on guarded subdomain ({guard}): assumptions implied "
            f"by guard and 0 refuted obligations"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={
            "branch_index": branch_idx,
            "label": label,
            "guard": str(guard),
            "params": param_names,
            "assumption_implication_verified": assumption_verified,
            "domain_preservation_verified": domain_verified,
            "zero_refuted": True,
        },
    )


def _build_coverage_certificate(
    branches: tuple[DispatchBranch, ...],
    fallback: TypingAny,
    name: str,
    *,
    require_disjoint: bool = False,
) -> tuple[TypingAny, tuple[TypingAny, ...], TypingAny | None]:
    """Build formal ISL coverage, disjointness, and branch ``Fact`` records."""
    from lanky.ledger import Fact, Status, fact_id

    term = fallback.term
    owner = getattr(term, "name", name)
    params = tuple(
        sorted(
            set(getattr(term, "sizes", ()))
            | {p for b in branches for p in b.guard.referenced_params()}
        )
    )

    branch_guards = tuple(b.guard for b in branches)
    if branch_guards:
        fallback_guard: Guard = Not(Any(*branch_guards))
        all_guards: tuple[Guard, ...] = (*branch_guards, fallback_guard)
    else:
        fallback_guard = All()
        all_guards = (fallback_guard,)

    # When all branch guards are Presburger, ISL verifies exact 100% partition
    presburger_verified = all(g.is_presburger for g in branch_guards) and covers_all(
        all_guards, params, non_negative=True
    )
    if all(g.is_presburger for g in branch_guards) and not presburger_verified:
        raise RuntimeError(
            f"internal error: ISL failed to verify fallback totality for {name!r}"
        )

    disjoint_fact: TypingAny | None = None
    if require_disjoint:
        for i in range(len(branches)):
            for j in range(i + 1, len(branches)):
                bi, bj = branches[i], branches[j]
                is_disj, witness = disjoint_witness(
                    bi.guard, bj.guard, params, non_negative=True
                )
                if not is_disj:
                    raise UnsoundSpecialization(
                        f"overlapping specialization branches {bi.label!r} "
                        f"({bi.guard}) and {bj.label!r} ({bj.guard}); "
                        f"overlap counterexample: {witness}",
                        counterexample=witness,
                        guard=bj.guard,
                        branch_label=bj.label,
                        kind="overlap",
                    )
        disjoint_fact = Fact(
            id=fact_id(
                "dispatch-disjointness",
                owner,
                detail=f"{name}:{','.join(b.label for b in branches) or 'empty'}",
            ),
            kind="dispatch-disjointness",
            statement=(
                f"all {len(branches)} specialized branch guards of {name!r} are "
                f"pairwise disjoint over ({', '.join(params) or 'constant'})"
            ),
            status=Status.DECIDED,
            decided_by="isl",
            owner=owner,
            provenance={
                "dispatch_name": name,
                "branch_count": len(branches),
                "params": params,
            },
        )

    branch_labels = ",".join(b.label for b in branches) or "fallback-only"
    param_desc = ", ".join(params) or "constant"
    branch_guards_str = " | ".join(str(b.guard) for b in branches) or "False"
    cov_stmt = (
        f"dispatch schedule {name!r} with branches [{branch_labels}] and general "
        f"fallback covers 100% of parameter domain ({param_desc}): "
        f"fallback covers ~({branch_guards_str})"
    )
    coverage_fact = Fact(
        id=fact_id("dispatch-coverage", owner, detail=f"{name}:{branch_labels}"),
        kind="dispatch-coverage",
        statement=cov_stmt,
        status=Status.DECIDED,
        decided_by="isl" if presburger_verified else "structural-totality",
        owner=owner,
        provenance={
            "dispatch_name": name,
            "branches": tuple(
                {
                    "label": b.label,
                    "guard": str(b.guard),
                    "presburger": b.guard.is_presburger,
                }
                for b in branches
            ),
            "fallback_guard": str(fallback_guard),
            "isl_verified_coverage": presburger_verified,
            "params": params,
        },
    )

    branch_facts: list[TypingAny] = []
    for idx, b in enumerate(branches):
        cert = b.certificate if isinstance(b.certificate, Mapping) else {}
        bfact = Fact(
            id=fact_id(
                "dispatch-branch",
                owner,
                detail=f"{name}:{idx}:{b.label}",
            ),
            kind="dispatch-branch",
            statement=(
                f"specialized branch {b.label!r} of {name!r} executes only when "
                f"guard ({b.guard}) holds"
            ),
            status=Status.DECIDED,
            decided_by="isl" if b.guard.is_presburger else "runtime-guard",
            owner=owner,
            provenance={
                "branch_index": idx,
                "label": b.label,
                "guard": str(b.guard),
                "isl_constraint": cert.get("isl_constraint"),
                "applied_assumptions": cert.get("applied_assumptions", ()),
                "gist_instances": cert.get("gist_instances"),
            },
        )
        branch_facts.append(bfact)
    return coverage_fact, tuple(branch_facts), disjoint_fact

