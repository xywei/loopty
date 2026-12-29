"""Dispatch mutation, crossover, workload scoring, and evolution loop."""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.schedule.guards import (
    All,
    Compare,
    DispatchBranch,
    DispatchSchedule,
    Divisible,
    Eq,
    Guard,
    LinearGuard,
    RangeBound,
    UnsoundSpecialization,
)

from .ledger import (
    EvolutionLedger,
    ParityCheck,
    _as_numpy,
    _clone_inputs,
    _resolve_callable,
    verify_parity,
)
from .moves import (
    LegalMove,
    _schedule_is_legally_valid,
    legal_moves,
)
from .workloads import (
    WorkloadCase,
    WorkloadSuite,
    _normalize_profile_name,
)

# {{{ Verified Fast-Path Evolutionary Search (Mutation, Crossover, Fitness)


def _guard_specificity_key(guard: Guard) -> tuple[int, int, str]:
    """Sort key placing narrower/more specific guards before broader ones."""
    if isinstance(guard, Eq):
        return (0, 0, str(guard))
    if isinstance(guard, All):
        has_eq = any(isinstance(g, Eq) for g in guard.guards)
        has_rt = any(not g.is_presburger for g in guard.guards)
        return (1 if (has_eq or has_rt) else 2, -len(guard.guards), str(guard))
    if isinstance(guard, Compare | LinearGuard):
        return (2, 0, str(guard))
    if isinstance(guard, RangeBound):
        span = (
            (guard.hi - (guard.lo or 0))
            if guard.hi is not None
            else 10**9
        )
        return (3, span, str(guard))
    if isinstance(guard, Divisible):
        return (4, -guard.factor, str(guard))
    return (5, 0, str(guard))


def _order_branches_by_specificity(
    branches: Sequence[DispatchBranch],
) -> tuple[DispatchBranch, ...]:
    """Deduplicate by guard string and sort narrower fast-path guards first."""
    dedup: dict[str, DispatchBranch] = {}
    for br in branches:
        key = str(br.guard)
        if key not in dedup:
            dedup[key] = br
    return tuple(
        sorted(dedup.values(), key=lambda b: _guard_specificity_key(b.guard))
    )


def _as_dispatch(sched_or_dispatch: Any) -> DispatchSchedule:
    if isinstance(sched_or_dispatch, DispatchSchedule):
        return sched_or_dispatch
    return DispatchSchedule(
        branches=(),
        fallback=sched_or_dispatch,
        base_schedule=sched_or_dispatch,
    )


def _dispatch_signature(disp: DispatchSchedule) -> tuple[Any, ...]:
    br_sig = tuple(
        (str(b.guard), tuple(getattr(b.schedule, "history", ())))
        for b in disp.branches
    )
    fb_sig = tuple(getattr(disp.fallback, "history", ()))
    return (br_sig, fb_sig)


def _active_branch_for_case(
    sched_or_dispatch: Any, case: WorkloadCase
) -> tuple[str, Any]:
    if not isinstance(sched_or_dispatch, DispatchSchedule):
        return "general", sched_or_dispatch
    for br in sched_or_dispatch.branches:
        if br.guard.eval_runtime(case.shapes):
            return br.label, br.schedule
    return "fallback", sched_or_dispatch.fallback


def mutate_dispatch(
    sched_or_dispatch: Any,
    *,
    suite: WorkloadSuite | None = None,
    target: str = "cpu",
    rng: random.Random | None = None,
    max_branches: int = 4,
    candidate_moves: Sequence[LegalMove] | None = None,
    device: Any = None,
) -> DispatchSchedule | None:
    """Apply one verified mutation operator to ``sched_or_dispatch``.

    Mutation operators (all guaranteed buildable, ISL-verified, 0 ``REFUTED``):
      1. ``add_branch``: attach a legal guarded fast-path branch from ``legal_moves``
      2. ``refine_branch``: apply a legal unguarded transform to an existing branch
      3. ``refine_fallback``: apply a legal unguarded transform to the fallback
      4. ``prune_branch``: drop one specialized branch to simplify dispatch
      5. ``swap_priority``: swap priority order of two specialized branches
    """
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    gen = rng if rng is not None else random.Random()
    disp = _as_dispatch(sched_or_dispatch)
    base = disp._base_schedule

    moves = (
        list(candidate_moves)
        if candidate_moves is not None
        else legal_moves(
            base, target=target, include_guarded=True, suite=suite, device=device
        )
    )
    guarded_moves = [m for m in moves if m.category == "guarded_specialization"]
    existing_guards = {str(b.guard) for b in disp.branches}

    ops: list[str] = []
    if len(disp.branches) < max_branches and guarded_moves:
        ops.extend(["add_branch", "add_branch", "add_branch"])
    if disp.branches:
        ops.extend(["refine_branch", "refine_branch"])
    ops.append("refine_fallback")
    if len(disp.branches) >= 2:
        ops.extend(["prune_branch", "swap_priority"])
    gen.shuffle(ops)

    tried: set[str] = set()
    for op in ops:
        if op in tried:
            continue
        tried.add(op)
        try:
            if op == "add_branch":
                avail = [
                    m
                    for m in guarded_moves
                    if m.guard is not None and str(m.guard) not in existing_guards
                ]
                if not avail:
                    continue
                mv = gen.choice(avail)
                single_disp = mv.apply(base)
                if (
                    not isinstance(single_disp, DispatchSchedule)
                    or not single_disp.branches
                ):
                    continue
                merged_branches = _order_branches_by_specificity(
                    (*disp.branches, single_disp.branches[0])
                )[:max_branches]
                child = DispatchSchedule(
                    branches=merged_branches,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            elif op == "refine_branch":
                b_idx = gen.randrange(len(disp.branches))
                br = disp.branches[b_idx]
                br_moves = legal_moves(
                    br.schedule,
                    target=target,
                    include_guarded=False,
                    max_moves=24,
                )
                if not br_moves:
                    continue
                # Prioritize high-leverage transforms (parallel, SIMD, unroll)
                hi_moves = [
                    m
                    for m in br_moves
                    if m.category in ("parallelism", "vectorization", "unrolling")
                ]
                use_hi = bool(hi_moves) and gen.random() < 0.75
                mv = gen.choice(hi_moves if use_hi else br_moves)
                new_sched = mv.apply(br.schedule)
                new_branches = list(disp.branches)
                new_branches[b_idx] = DispatchBranch(
                    guard=br.guard,
                    schedule=new_sched,
                    label=br.label,
                    certificate=br.certificate,
                )
                child = DispatchSchedule(
                    branches=new_branches,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            elif op == "refine_fallback":
                fb_moves = legal_moves(
                    disp.fallback,
                    target=target,
                    include_guarded=False,
                    max_moves=12,
                )
                if not fb_moves:
                    continue
                mv = gen.choice(fb_moves)
                new_fb = mv.apply(disp.fallback)
                child = DispatchSchedule(
                    branches=disp.branches,
                    fallback=new_fb,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            elif op == "prune_branch":
                drop_idx = gen.randrange(len(disp.branches))
                kept = tuple(
                    b for i, b in enumerate(disp.branches) if i != drop_idx
                )
                child = DispatchSchedule(
                    branches=kept,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
            else:  # swap_priority
                i, j = gen.sample(range(len(disp.branches)), 2)
                swapped = list(disp.branches)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                child = DispatchSchedule(
                    branches=swapped,
                    fallback=disp.fallback,
                    name=disp.name,
                    base_schedule=base,
                    verify_equivalence=True,
                )
        except (
            IllegalCast,
            UnbuildableSchedule,
            UnsoundSpecialization,
            ValueError,
            TypeError,
            RuntimeError,
        ):
            continue

        if _schedule_is_legally_valid(child) and _dispatch_signature(
            child
        ) != _dispatch_signature(disp):
            return child
    return None


def crossover_dispatch(
    parent_a: DispatchSchedule,
    parent_b: DispatchSchedule,
    *,
    max_branches: int = 4,
    rng: random.Random | None = None,
) -> DispatchSchedule | None:
    """Combine specialized branches from two parent :class:`DispatchSchedule`s.

    Deduplicates matching guards, orders narrower fast paths first, and
    re-verifies ISL coverage + equivalence + ``0 REFUTED`` obligations.
    """
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    gen = rng if rng is not None else random.Random()
    pa = _as_dispatch(parent_a)
    pb = _as_dispatch(parent_b)
    base = pa._base_schedule

    by_guard: dict[str, list[DispatchBranch]] = {}
    for br in (*pa.branches, *pb.branches):
        by_guard.setdefault(str(br.guard), []).append(br)

    chosen: list[DispatchBranch] = []
    for variants in by_guard.values():
        chosen.append(variants[0] if len(variants) == 1 else gen.choice(variants))

    ordered = _order_branches_by_specificity(chosen)[:max_branches]
    fallback = gen.choice((pa.fallback, pb.fallback))

    try:
        child = DispatchSchedule(
            branches=ordered,
            fallback=fallback,
            name=pa.name,
            base_schedule=base,
            verify_equivalence=True,
        )
    except (
        IllegalCast,
        UnbuildableSchedule,
        UnsoundSpecialization,
        ValueError,
        TypeError,
        RuntimeError,
    ):
        return None
    return child if _schedule_is_legally_valid(child) else None


@dataclass(frozen=True)
class WorkloadFitness:
    """Workload-profiled evaluation of a schedule or :class:`DispatchSchedule`."""

    weighted_score_us: float
    per_case_us: dict[str, float]
    per_case_branch: dict[str, str]
    parity_passed: bool
    max_abs_error: float
    zero_refuted: bool
    mode: str
    branch_hits: dict[str, int] = field(default_factory=dict)


def _check_outputs_against_reference(
    cand_out: Any,
    cand_in: Mapping[str, Any],
    ref_outputs: Mapping[str, Any],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> ParityCheck:
    """Compare candidate outputs against precomputed reference arrays."""
    import numpy as np

    per_output: dict[str, float] = {}
    max_err = 0.0
    all_ok = True
    failed: list[str] = []
    for name in sorted(ref_outputs):
        c_val = (
            cand_out[name]
            if isinstance(cand_out, Mapping) and name in cand_out
            else cand_in[name]
        )
        c_arr, r_arr = _as_numpy(c_val), _as_numpy(ref_outputs[name])
        if c_arr.shape != r_arr.shape:
            all_ok = False
            per_output[name] = float("inf")
            failed.append(f"{name} (shape {c_arr.shape} != {r_arr.shape})")
            continue
        if c_arr.size == 0:
            per_output[name] = 0.0
            continue
        err = float(
            np.max(np.abs(c_arr.astype(np.float64) - r_arr.astype(np.float64)))
        )
        per_output[name] = err
        max_err = max(max_err, err)
        if not bool(np.allclose(c_arr, r_arr, rtol=rtol, atol=atol)):
            all_ok = False
            failed.append(f"{name} (max_abs_err={err:.3e})")
    return ParityCheck(
        passed=all_ok,
        max_abs_error=max_err,
        per_output_error=per_output,
        reason="" if all_ok else f"parity mismatch on {', '.join(failed)}",
    )


def _capture_reference_outputs(
    reference: Any,
    base_inputs: Mapping[str, Any],
    term: Any = None,
    *,
    target: str | None = None,
) -> dict[str, Any]:
    """Run ``reference`` once on a copy of ``base_inputs`` and capture numpy outputs."""
    ref_in = _clone_inputs(base_inputs)
    ref_out = _resolve_callable(reference, target, "reference")(**ref_in)
    out_names: set[str] = set()
    if isinstance(ref_out, Mapping):
        out_names.update(ref_out.keys())
    if not out_names and term is not None:
        out_names.update(stmt.assignee.array for stmt in getattr(term, "stmts", ()))
    captured: dict[str, Any] = {}
    for name in sorted(out_names):
        val = (
            ref_out[name]
            if isinstance(ref_out, Mapping) and name in ref_out
            else ref_in[name]
        )
        captured[name] = _as_numpy(val).copy()
    return captured


def score_dispatch_on_suite(
    sched_or_dispatch: Any,
    suite: WorkloadSuite,
    *,
    target: str = "cpu",
    mode: str = "measured",
    repeats: int = 15,
    warmup: int = 3,
    reference: Any = None,
    verify_parity_check: bool = True,
    use_native_c: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    seed: int = 0,
    profile: Any = None,
    precomputed_inputs: Mapping[str, Mapping[str, Any]] | None = None,
    precomputed_refs: Mapping[str, Mapping[str, Any]] | None = None,
) -> WorkloadFitness:
    """Evaluate weighted latency (measured CPU or static roofline) + parity + proofs."""
    if mode not in ("measured", "roofline"):
        raise ValueError(f"mode must be 'measured' or 'roofline', got {mode!r}")

    zero_refuted = _schedule_is_legally_valid(sched_or_dispatch)
    if not zero_refuted:
        return WorkloadFitness(
            weighted_score_us=float("inf"),
            per_case_us={},
            per_case_branch={},
            parity_passed=False,
            max_abs_error=float("inf"),
            zero_refuted=False,
            mode=mode,
            branch_hits={},
        )

    per_case_branch: dict[str, str] = {}
    branch_hits: dict[str, int] = {}
    for case in suite.cases:
        blbl, _ = _active_branch_for_case(sched_or_dispatch, case)
        per_case_branch[case.name] = blbl
        branch_hits[blbl] = branch_hits.get(blbl, 0) + 1

    if mode == "roofline":
        from loopty.perf.roofline import analyze_roofline

        prof_arg = _normalize_profile_name(target, profile)
        per_case_us: dict[str, float] = {}
        for case in suite.cases:
            _blbl, active_sched = _active_branch_for_case(sched_or_dispatch, case)
            rep = analyze_roofline(active_sched, prof_arg, shapes=case.shapes)
            per_case_us[case.name] = float(rep.scheduled_ceiling.estimated_time_us)
        return WorkloadFitness(
            weighted_score_us=suite.weighted_score(per_case_us),
            per_case_us=per_case_us,
            per_case_branch=per_case_branch,
            parity_passed=True,
            max_abs_error=0.0,
            zero_refuted=True,
            mode=mode,
            branch_hits=branch_hits,
        )

    # Measured execution mode on CPU ("c")
    eff_target = "c" if str(target).strip().lower() in ("cpu", "c") else target
    runner: Callable[..., Any]
    if isinstance(sched_or_dispatch, DispatchSchedule):
        all_c_expr = all(
            br.guard.to_c_expr() is not None for br in sched_or_dispatch.branches
        )
        if use_native_c and eff_target == "c" and all_c_expr:
            runner = sched_or_dispatch.compile_c()
        else:
            runner = sched_or_dispatch.compiled(target=eff_target)
    else:
        s_t = (
            sched_or_dispatch
            if getattr(sched_or_dispatch, "target", None) == eff_target
            else sched_or_dispatch.retarget(eff_target)
        )
        if use_native_c and eff_target == "c":
            runner = _as_dispatch(s_t).compile_c()
        else:
            runner = s_t.compiled()

    ref = reference
    if ref is None:
        if isinstance(sched_or_dispatch, DispatchSchedule):
            ref = getattr(
                sched_or_dispatch.fallback, "_source", sched_or_dispatch.fallback
            )
        else:
            ref = getattr(sched_or_dispatch, "_source", sched_or_dispatch)

    max_err = 0.0
    parity_ok = True
    per_case_us = {}

    for idx, case in enumerate(suite.cases):
        if precomputed_inputs is not None and case.name in precomputed_inputs:
            base_in = precomputed_inputs[case.name]
        else:
            base_in = case.make_inputs(sched_or_dispatch, seed=seed + idx)
        if verify_parity_check:
            if precomputed_refs is not None and case.name in precomputed_refs:
                cand_in = _clone_inputs(base_in)
                cand_out = runner(**cand_in)
                chk = _check_outputs_against_reference(
                    cand_out,
                    cand_in,
                    precomputed_refs[case.name],
                    rtol=rtol,
                    atol=atol,
                )
            else:
                chk = verify_parity(
                    runner, ref, base_in, rtol=rtol, atol=atol, seed=seed + idx
                )
            max_err = max(max_err, chk.max_abs_error)
            if not chk.passed:
                parity_ok = False
                return WorkloadFitness(
                    weighted_score_us=float("inf"),
                    per_case_us=per_case_us,
                    per_case_branch=per_case_branch,
                    parity_passed=False,
                    max_abs_error=max_err,
                    zero_refuted=True,
                    mode=mode,
                    branch_hits=branch_hits,
                )

        # Warm up then measure median wall-clock time per invocation
        timing_in = _clone_inputs(base_in)
        for _ in range(max(1, warmup)):
            runner(**timing_in)
        samples_us: list[float] = []
        n_rep = max(1, repeats)
        for _ in range(n_rep):
            t0 = time.perf_counter()
            runner(**timing_in)
            samples_us.append((time.perf_counter() - t0) * 1e6)
        per_case_us[case.name] = float(statistics.median(samples_us))

    return WorkloadFitness(
        weighted_score_us=suite.weighted_score(per_case_us),
        per_case_us=per_case_us,
        per_case_branch=per_case_branch,
        parity_passed=parity_ok,
        max_abs_error=max_err,
        zero_refuted=True,
        mode=mode,
        branch_hits=branch_hits,
    )


@dataclass(frozen=True)
class EvolutionResult:
    """Summary of an evolutionary fast-path specialization search run."""

    best_dispatch: DispatchSchedule
    baseline_fitness: WorkloadFitness
    best_fitness: WorkloadFitness
    speedup: float
    ledger: EvolutionLedger
    generation_history: tuple[dict[str, Any], ...]
    candidates_evaluated: int
    candidates_rejected: int
    proof_summary: dict[str, Any]


def _summarize_dispatch_proofs(disp: DispatchSchedule) -> dict[str, Any]:
    facts = disp.facts()
    refuted = sum(
        1
        for f in facts
        if getattr(getattr(f, "status", None), "value", str(getattr(f, "status", "")))
        == "refuted"
    )
    return {
        "total_facts": len(facts),
        "refuted_facts": refuted,
        "coverage_decided_by": getattr(disp.coverage_fact, "decided_by", "unknown"),
        "equivalence_facts": len(disp.equivalence_facts),
        "branch_count": len(disp.branches),
        "branch_guards": tuple((b.label, str(b.guard)) for b in disp.branches),
    }


def evolve_fast_paths(
    base_schedule: Any,
    suite: WorkloadSuite,
    *,
    generations: int = 4,
    population_size: int = 6,
    max_branches: int = 4,
    target: str = "cpu",
    mode: str = "measured",
    repeats: int = 15,
    warmup: int = 3,
    seed: int = 0,
    reference: Any = None,
    use_native_c: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    name: str | None = None,
    device: Any = None,
) -> EvolutionResult:
    """Discover verified guarded fast paths over ``suite`` via evolutionary search.

    Combines workload-informed ``legal_moves`` seeding, verified mutation
    (:func:`mutate_dispatch`), verified crossover (:func:`crossover_dispatch`),
    workload-weighted fitness scoring, and strict ``0 REFUTED`` + parity gates.
    """
    if generations < 0:
        raise ValueError(f"generations must be >= 0, got {generations}")
    if population_size < 2:
        raise ValueError(f"population_size must be >= 2, got {population_size}")

    rng = random.Random(seed)
    base_disp = _as_dispatch(base_schedule)
    if name is not None:
        base_disp = DispatchSchedule(
            branches=base_disp.branches,
            fallback=base_disp.fallback,
            name=name,
            base_schedule=base_disp._base_schedule,
            verify_equivalence=True,
        )

    ledger = EvolutionLedger(default_metric="weighted_us")
    evaluated_sigs: set[tuple[Any, ...]] = set()
    candidates_evaluated = 0
    candidates_rejected = 0

    # Precompute deterministic case inputs and reference outputs ONCE so
    # multi-generation evolutionary search never re-runs slow native Python loops.
    pre_inputs: dict[str, dict[str, Any]] | None = None
    pre_refs: dict[str, dict[str, Any]] | None = None
    if mode == "measured":
        eff_ref = (
            reference
            if reference is not None
            else (
                base_disp.fallback
                if getattr(base_disp.fallback, "compiled", None) is not None
                else getattr(base_disp.fallback, "_source", base_disp.fallback)
            )
        )
        eff_target = "c" if str(target).strip().lower() in ("cpu", "c") else target
        pre_inputs = {}
        pre_refs = {}
        for idx, case in enumerate(suite.cases):
            cin = case.make_inputs(base_disp, seed=seed + idx)
            pre_inputs[case.name] = cin
            pre_refs[case.name] = _capture_reference_outputs(
                eff_ref,
                cin,
                term=base_disp.term,
                target=eff_target if hasattr(eff_ref, "compiled") else None,
            )

    def _eval(
        cand: DispatchSchedule,
    ) -> tuple[DispatchSchedule, WorkloadFitness] | None:
        nonlocal candidates_evaluated, candidates_rejected
        sig = _dispatch_signature(cand)
        if sig in evaluated_sigs:
            return None
        evaluated_sigs.add(sig)
        candidates_evaluated += 1
        fit = score_dispatch_on_suite(
            cand,
            suite,
            target=target,
            mode=mode,
            repeats=repeats,
            warmup=warmup,
            reference=reference,
            verify_parity_check=True,
            use_native_c=use_native_c,
            rtol=rtol,
            atol=atol,
            seed=seed,
            precomputed_inputs=pre_inputs,
            precomputed_refs=pre_refs,
        )
        if not (
            fit.zero_refuted
            and fit.parity_passed
            and math.isfinite(fit.weighted_score_us)
        ):
            candidates_rejected += 1
            return None
        ledger.record(
            "suite_weighted",
            cand,
            metric="weighted_us",
            score=fit.weighted_score_us,
            higher_is_better=False,
            label=f"branches={len(cand.branches)}",
            metrics={"weighted_us": fit.weighted_score_us, **fit.per_case_us},
            provenance={"branch_guards": tuple(str(b.guard) for b in cand.branches)},
        )
        return cand, fit

    # Evaluate baseline
    base_res = _eval(base_disp)
    assert base_res is not None, "baseline schedule failed verification or parity"
    _, baseline_fitness = base_res
    population: list[tuple[DispatchSchedule, WorkloadFitness]] = [base_res]

    # Seed Gen 0 with workload-informed guarded specializations from legal_moves
    all_moves = legal_moves(
        base_disp._base_schedule,
        target=target,
        include_guarded=True,
        suite=suite,
        device=device,
    )
    guarded_moves = [m for m in all_moves if m.category == "guarded_specialization"]

    # Prefer distinct guards in initial seeding, round-robin across parameters
    # and prioritizing narrow exact/small-N guards so no loop dimension is starved.
    by_param: dict[str, list[LegalMove]] = {}
    for mv in guarded_moves:
        if mv.guard is None:
            continue
        p_key = ",".join(sorted(mv.guard.referenced_params())) or "_other"
        by_param.setdefault(p_key, []).append(mv)
    for bucket in by_param.values():
        bucket.sort(
            key=lambda m: _guard_specificity_key(m.guard) if m.guard else (9, 0, "")
        )

    interleaved: list[LegalMove] = []
    param_keys = sorted(by_param.keys())
    max_bucket = max((len(v) for v in by_param.values()), default=0)
    for r in range(max_bucket):
        for pk in param_keys:
            if r < len(by_param[pk]):
                interleaved.append(by_param[pk][r])

    seen_seed_guards: set[str] = set()
    seed_dispatches: list[DispatchSchedule] = []
    seed_cap = max(population_size * 2, 8)
    for mv in interleaved:
        if mv.guard is None:
            continue
        gk = str(mv.guard)
        if gk in seen_seed_guards:
            continue
        seen_seed_guards.add(gk)
        try:
            d = mv.apply(base_disp._base_schedule)
            if isinstance(d, DispatchSchedule) and _schedule_is_legally_valid(d):
                seed_dispatches.append(d)
        except Exception:  # noqa: BLE001
            continue
        if len(seed_dispatches) >= seed_cap:
            break

    # Evaluate individual seeds and also synthesize a combined multi-branch
    # candidate from the best per-case specialized branches!
    evaluated_seeds: list[tuple[DispatchSchedule, WorkloadFitness]] = []
    for sd in seed_dispatches:
        ev = _eval(sd)
        if ev is not None:
            evaluated_seeds.append(ev)
            population.append(ev)

    # Greedy per-case best-branch synthesis (Timsort multi-branch composition)
    per_case_best_branches: list[DispatchBranch] = []
    for case in suite.cases:
        best_case_us = baseline_fitness.per_case_us.get(case.name, float("inf"))
        best_case_br: DispatchBranch | None = None
        for sd, sfit in evaluated_seeds:
            if not sd.branches:
                continue
            br = sd.branches[0]
            if br.guard.eval_runtime(case.shapes):
                cus = sfit.per_case_us.get(case.name, float("inf"))
                if cus < best_case_us * 0.98:
                    best_case_us = cus
                    best_case_br = br
        if best_case_br is not None:
            per_case_best_branches.append(best_case_br)

    if len(per_case_best_branches) >= 2:
        merged_seed = _order_branches_by_specificity(per_case_best_branches)[
            :max_branches
        ]
        try:
            combo = DispatchSchedule(
                branches=merged_seed,
                fallback=base_disp.fallback,
                name=base_disp.name,
                base_schedule=base_disp._base_schedule,
                verify_equivalence=True,
            )
            ev_combo = _eval(combo)
            if ev_combo is not None:
                population.append(ev_combo)
        except Exception:  # noqa: BLE001
            pass

    population.sort(key=lambda item: item[1].weighted_score_us)
    population = population[:population_size]

    gen_history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "best_us": population[0][1].weighted_score_us,
            "speedup": (
                baseline_fitness.weighted_score_us / population[0][1].weighted_score_us
                if population[0][1].weighted_score_us > 0.0
                else 1.0
            ),
            "branches": tuple(
                (b.label, str(b.guard)) for b in population[0][0].branches
            ),
        }
    ]

    for gen_idx in range(1, generations + 1):
        elites = population[: min(2, len(population))]
        offspring: list[DispatchSchedule] = []

        # Verified crossover across top parents
        if len(population) >= 2:
            for i in range(min(2, len(population))):
                for j in range(i + 1, min(4, len(population))):
                    child = crossover_dispatch(
                        population[i][0],
                        population[j][0],
                        max_branches=max_branches,
                        rng=rng,
                    )
                    if child is not None:
                        offspring.append(child)

        # Verified mutation from elites and population
        attempts = 0
        while len(offspring) < population_size and attempts < population_size * 3:
            attempts += 1
            parent = rng.choice(population[: min(4, len(population))])[0]
            mutated = mutate_dispatch(
                parent,
                suite=suite,
                target=target,
                rng=rng,
                max_branches=max_branches,
                candidate_moves=all_moves,
            )
            if mutated is not None:
                offspring.append(mutated)

        new_pop = list(elites)
        for child in offspring:
            ev = _eval(child)
            if ev is not None:
                new_pop.append(ev)
        # Keep existing population members if fewer new candidates survived
        for item in population:
            if item not in new_pop:
                new_pop.append(item)
        new_pop.sort(key=lambda item: item[1].weighted_score_us)
        population = new_pop[:population_size]

        best_d, best_f = population[0]
        gen_history.append(
            {
                "generation": gen_idx,
                "best_us": best_f.weighted_score_us,
                "speedup": (
                    baseline_fitness.weighted_score_us / best_f.weighted_score_us
                    if best_f.weighted_score_us > 0.0
                    else 1.0
                ),
                "branches": tuple((b.label, str(b.guard)) for b in best_d.branches),
            }
        )

    best_dispatch, best_fitness = population[0]
    speedup = (
        baseline_fitness.weighted_score_us / best_fitness.weighted_score_us
        if best_fitness.weighted_score_us > 0.0
        else 1.0
    )

    # Also record per-case winning branch entries in the ledger
    for case in suite.cases:
        blbl, bsched = _active_branch_for_case(best_dispatch, case)
        matched_guard = next(
            (b.guard for b in best_dispatch.branches if b.label == blbl),
            None,
        )
        ledger.record(
            case.name,
            bsched,
            metric="latency_us",
            score=best_fitness.per_case_us[case.name],
            higher_is_better=False,
            guard=matched_guard,
            label=blbl,
        )

    return EvolutionResult(
        best_dispatch=best_dispatch,
        baseline_fitness=baseline_fitness,
        best_fitness=best_fitness,
        speedup=speedup,
        ledger=ledger,
        generation_history=tuple(gen_history),
        candidates_evaluated=candidates_evaluated,
        candidates_rejected=candidates_rejected,
        proof_summary=_summarize_dispatch_proofs(best_dispatch),
    )


# }}}
