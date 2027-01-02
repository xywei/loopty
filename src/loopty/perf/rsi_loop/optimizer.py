# SPDX-License-Identifier: MIT
"""TieredRSIOptimizer: 4-tier screening, caching, parity, and proof loop."""

from __future__ import annotations

import atexit
import ctypes
import dataclasses
import hashlib
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from loopty.backends.lir_emitters import (
    emit_for_target,
    validate_target_compatibility,
)
from loopty.backends.protocol import (
    DEFAULT_REGISTRY,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.arena import (
    NodeId,
    TermArena,
)
from loopty.ir.lir import (
    LIRKernel,
    emit_c,
    lower_term_to_lir,
    verify_lir,
)

from .candidates import (
    _STRATEGY_LEMMAS,
    _contract_fma_in_arena,
    _generate_factored_candidates,
    _generate_polynomial_candidates,
    _RawCandidate,
    _rewrite_pow_strength_reduce,
)
from .certification import (
    _certify_with_egraph,
    _certify_with_fallback,
)
from .egraph import (
    _EGraphSession,
    _run_egraph_generation,
)
from .models import (
    RSICandidate,
    RSICostModel,
    RSIReport,
    Tier1CacheEntry,
    _effective_has_lanky_egraph,
    structural_hash_arena,
)
from .runtime import (
    _benchmark_c_kernel,
    _compile_c99_shared,
    _extract_term_and_stmt,
    _find_c_compiler,
    _invoke_c_kernel,
    _merge_c99_units,
    _prepare_tier2_call_args,
    _replace_term_stmt_expr,
)

# ---------------------------------------------------------------------------
# TieredRSIOptimizer: 4-Tier Screening, Caching, Parity & Proof Loop
# ---------------------------------------------------------------------------


class TieredRSIOptimizer:
    """4-tier proof-carrying RSI micro-optimizer loop over ``TermArena`` + ``LIR``.

    Tiers:
    - **Tier 0 (µs)**: Flat-arena hash-consing deduplication + ``TargetCaps``-aware
      analytical scoring + Pareto top-$K$ pruning.
    - **Tier 1 (ms)**: Direct zero-``loopy`` ``lower_term_to_lir()`` +
      ``verify_lir()`` + ``validate_target_compatibility()``, memoized across
      iterations by ``(structural_hash, target)``.
    - **Tier 2 (ms)**: Zero-``loopy`` ``emit_c()`` + host ``cc -O2`` compilation,
      exact numerical parity verification, and latency micro-benchmarking.
    - **Tier 3**: Proof-carrying receipt via ``lanky.egraph.EquivalenceProof`` +
      ``verify_proof_with_lanky`` (or lightweight fallback proof adapter when
      ``lanky.egraph`` is not installed).
    """

    def __init__(
        self,
        *,
        target: str = "c",
        registry: BackendRegistry | None = None,
        cost_model: RSICostModel | None = None,
        top_k: int = 8,
        parity_rtol: float = 1e-13,
        parity_atol: float = 1e-13,
        bench_repeats: int = 15,
        bench_warmup: int = 3,
        egraph_max_iters: int = 8,
        egraph_max_nodes: int = 1500,
        use_egraph: bool = True,
        selection_policy: Literal["hybrid", "cost", "latency"] = "hybrid",
        cc: str | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        self.registry: BackendRegistry = (
            DEFAULT_REGISTRY if registry is None else registry
        )
        self.target: str = target
        self.target_caps: TargetCaps = self.registry.caps(target)
        self.cost_model: RSICostModel = (
            RSICostModel.for_target_caps(self.target_caps)
            if cost_model is None
            else cost_model
        )
        self.top_k: int = top_k
        self.parity_rtol: float = parity_rtol
        self.parity_atol: float = parity_atol
        self.bench_repeats: int = bench_repeats
        self.bench_warmup: int = bench_warmup
        self.egraph_max_iters: int = egraph_max_iters
        self.egraph_max_nodes: int = egraph_max_nodes
        self.use_egraph: bool = use_egraph
        self.selection_policy: Literal["hybrid", "cost", "latency"] = selection_policy
        self._cc_override: str | None = cc

        # Persistent flat arena and Tier 1/Tier 2 caches across RSI rounds.
        self.arena: TermArena = TermArena(constant_fold=True)
        self.tier1_cache: dict[tuple[str, str], Tier1CacheEntry] = {}
        self._compiled_fns: dict[str, tuple[ctypes.CDLL, Any]] = {}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def _get_build_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="loopty_rsi_")
            atexit.register(self._cleanup)
        return Path(self._temp_dir.name)

    def _cleanup(self) -> None:
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None

    def clear_cache(self) -> None:
        """Clear Tier 1 structural verification cache and compiled library handles."""
        self.tier1_cache.clear()
        self._compiled_fns.clear()

    # ------------------------------------------------------------------
    # Tier 0: Candidate Generation & Flat-Arena Pareto Screening (µs)
    # ------------------------------------------------------------------

    def generate_candidates(
        self,
        baseline_root: NodeId,
        *,
        extra_candidates: Sequence[Any] = (),
    ) -> tuple[list[_RawCandidate], _EGraphSession | None]:
        """Generate algebraic rewrite candidates in ``self.arena``."""
        raw: list[_RawCandidate] = [
            _RawCandidate(baseline_root, "baseline", ()),
        ]

        # 1. Power strength reduction.
        pow_reduced = _rewrite_pow_strength_reduce(self.arena, baseline_root)
        raw.append(
            _RawCandidate(
                pow_reduced,
                "pow_strength_reduce",
                _STRATEGY_LEMMAS["pow_strength_reduce"],
            )
        )

        # 2. Polynomial rewrites (Horner, commuted, Horner+FMA, Estrin, Estrin+FMA).
        poly_cands = _generate_polynomial_candidates(
            self.arena,
            baseline_root,
            fma_supported=self.cost_model.fma_supported,
        )
        raw.extend(poly_cands)

        # 3. Common-factor & rational scale factoring (stencils & linear combinations).
        factored_cands = _generate_factored_candidates(
            self.arena,
            pow_reduced,
            fma_supported=self.cost_model.fma_supported,
        )
        raw.extend(factored_cands)

        # 4. General FMA contraction over baseline / strength-reduced / factored forms.
        if self.cost_model.fma_supported:
            seen_for_fma: set[NodeId] = set()
            for base_cand in list(raw):
                if base_cand.root_id in seen_for_fma:
                    continue
                seen_for_fma.add(base_cand.root_id)
                contracted = _contract_fma_in_arena(self.arena, base_cand.root_id)
                if contracted != base_cand.root_id:
                    raw.append(
                        _RawCandidate(
                            contracted,
                            "fma_contract",
                            _STRATEGY_LEMMAS["fma_contract"],
                        )
                    )

        # 5. Optional lanky.egraph equality saturation.
        egraph_session: _EGraphSession | None = None
        if self.use_egraph and _effective_has_lanky_egraph():
            eg_cands, egraph_session = _run_egraph_generation(
                self.arena,
                baseline_root,
                self.cost_model,
                max_iters=self.egraph_max_iters,
                max_nodes=self.egraph_max_nodes,
            )
            raw.extend(eg_cands)

        # 6. User-supplied extra candidates.
        for extra in extra_candidates:
            if isinstance(extra, int) and not isinstance(extra, bool):
                nid = extra
            else:
                nid = self.arena.intern_expr(extra)
            raw.append(_RawCandidate(nid, "custom", _STRATEGY_LEMMAS["custom"]))

        return raw, egraph_session

    def screen_tier0(
        self,
        baseline_root: NodeId,
        raw_candidates: Sequence[_RawCandidate],
        *,
        context_tag: str = "",
    ) -> tuple[RSICandidate, list[RSICandidate], dict[str, int]]:
        """Deduplicate via $O(1)$ ``NodeId``, score, and Pareto-prune."""
        # Deduplicate by NodeId (preserving first strategy name, preferring baseline).
        unique_by_id: dict[NodeId, _RawCandidate] = {}
        for rc in raw_candidates:
            if rc.root_id not in unique_by_id:
                unique_by_id[rc.root_id] = rc
            elif rc.strategy == "baseline":
                unique_by_id[rc.root_id] = rc

        scored: list[RSICandidate] = []
        for idx, (nid, rc) in enumerate(unique_by_id.items()):
            metrics = self.cost_model.score(self.arena, nid)
            shash = structural_hash_arena(self.arena, nid, context_tag=context_tag)
            expr_obj = self.arena.to_expr(nid, dialect="lanky")
            cid = f"{rc.strategy}_{idx}" if rc.strategy != "baseline" else "baseline"
            scored.append(
                RSICandidate(
                    candidate_id=cid,
                    arena_root_id=nid,
                    expr=expr_obj,
                    lir_kernel=None,
                    target=self.target,
                    tier0_cost=metrics.total_cost,
                    structural_hash=shash,
                    proof_certificate=None,
                    compiled_parity_err=None,
                    median_us=None,
                    strategy=rc.strategy,
                    mul_count=metrics.mul_count,
                    add_count=metrics.add_count,
                    fma_count=metrics.fma_count,
                    pow_count=metrics.pow_count,
                    depth=metrics.depth,
                )
            )

        baseline_cand = next(
            c for c in scored if c.arena_root_id == baseline_root
        )

        # Pareto-optimal screening in (tier0_cost, depth): keep all non-dominated
        # candidates first, then fill up to top_k by (tier0_cost, depth, mul_count).
        others = [c for c in scored if c.arena_root_id != baseline_root]
        pareto: list[RSICandidate] = []
        dominated: list[RSICandidate] = []
        for c in others:
            is_dom = any(
                (o.tier0_cost <= c.tier0_cost and o.depth <= c.depth)
                and (o.tier0_cost < c.tier0_cost or o.depth < c.depth)
                for o in others
                if o.arena_root_id != c.arena_root_id
            )
            if is_dom:
                dominated.append(c)
            else:
                pareto.append(c)

        pareto.sort(key=lambda c: (c.tier0_cost, c.depth, c.mul_count, c.candidate_id))
        dominated.sort(
            key=lambda c: (c.tier0_cost, c.depth, c.mul_count, c.candidate_id)
        )

        ordered_others = pareto + dominated
        max_others = max(self.top_k - 1, 0)
        surviving_others = ordered_others[:max_others]
        surviving = [baseline_cand, *surviving_others]

        stats = {
            "total_explored": len(raw_candidates),
            "unique_arena": len(unique_by_id),
            "deduplicated": len(raw_candidates) - len(unique_by_id),
            "pruned": len(scored) - len(surviving),
        }
        return baseline_cand, surviving, stats

    # ------------------------------------------------------------------
    # Tier 1: Structural Cache, LIR Lowering & Verifier Gate (ms)
    # ------------------------------------------------------------------

    def verify_tier1(
        self,
        candidate: RSICandidate,
        *,
        base_term: Any,
        stmt_index: int,
    ) -> tuple[RSICandidate, bool, bool]:
        """Lower ``candidate`` via ``lower_term_to_lir``, verify, and check caps.

        Returns ``(updated_candidate, passed, cache_hit)``.
        """
        cache_key = (candidate.structural_hash, self.target)
        cached = self.tier1_cache.get(cache_key)
        if cached is not None:
            updated = dataclasses.replace(candidate, lir_kernel=cached.lir_kernel)
            return updated, cached.passed, True

        cand_term = _replace_term_stmt_expr(base_term, stmt_index, candidate.expr)
        lir_kernel: LIRKernel | None = None
        verify_errs: tuple[str, ...] = ()
        compat_errs: tuple[str, ...] = ()
        emitted_source: str | None = None
        passed = False

        try:
            lir_kernel = lower_term_to_lir(cand_term)
            verify_errs = tuple(verify_lir(lir_kernel))
            compat_errs = tuple(
                validate_target_compatibility(lir_kernel, self.target_caps)
            )
            if not verify_errs and not compat_errs:
                # Validate zero-loopy target source emission for requested target.
                emitted_source = emit_for_target(
                    lir_kernel, self.target, registry=self.registry
                )
                passed = True
        except Exception as exc:
            verify_errs = (*verify_errs, f"lowering/emission error: {exc}")
            passed = False

        entry = Tier1CacheEntry(
            structural_hash=candidate.structural_hash,
            target=self.target,
            lir_kernel=lir_kernel,
            verify_errors=verify_errs,
            compat_errors=compat_errs,
            passed=passed,
            emitted_source=emitted_source,
        )
        self.tier1_cache[cache_key] = entry
        updated = dataclasses.replace(candidate, lir_kernel=lir_kernel)
        return updated, passed, False

    # ------------------------------------------------------------------
    # Tier 2: Zero-loopy Compiled C99 Parity & Micro-Bench (ms)
    # ------------------------------------------------------------------

    def _compile_kernels_batch_c99(
        self, kernels: Sequence[LIRKernel], cc: str
    ) -> dict[str, Any]:
        """Compile uncached LIR kernels via ``emit_c()`` in a single ``cc -O2`` call."""
        resolved: dict[str, Any] = {}
        pending_sources: list[str] = []
        pending_keys: list[tuple[str, str]] = []
        seen_pending: set[str] = set()

        for kernel in kernels:
            raw_source = emit_c(kernel)
            src_hash = hashlib.sha256(raw_source.encode("utf-8")).hexdigest()[:20]
            cached = self._compiled_fns.get(src_hash)
            if cached is not None:
                resolved[src_hash] = cached[1]
                continue
            if src_hash in seen_pending:
                continue
            seen_pending.add(src_hash)
            unique_name = f"rsi_{src_hash}"
            renamed = dataclasses.replace(kernel, name=unique_name)
            pending_sources.append(emit_c(renamed))
            pending_keys.append((src_hash, unique_name))

        if pending_sources:
            merged_c = _merge_c99_units(pending_sources)
            batch_hash = hashlib.sha256(merged_c.encode("utf-8")).hexdigest()[:20]
            lib = _compile_c99_shared(
                merged_c, self._get_build_dir(), f"rsi_batch_{batch_hash}", cc
            )
            for src_hash, unique_name in pending_keys:
                fn = getattr(lib, unique_name)
                self._compiled_fns[src_hash] = (lib, fn)
                resolved[src_hash] = fn

        return resolved

    def _kernel_source_hash(self, lir_kernel: LIRKernel) -> str:
        return hashlib.sha256(emit_c(lir_kernel).encode("utf-8")).hexdigest()[:20]

    def benchmark_tier2(
        self,
        baseline: RSICandidate,
        candidates: Sequence[RSICandidate],
        *,
        inputs: Mapping[str, Any] | None = None,
        sample_size: int = 1024,
        seed: int = 0,
    ) -> tuple[RSICandidate, list[RSICandidate], int, int]:
        """Compile via zero-``loopy`` ``emit_c()`` + ``cc -O2``, verify, and bench."""
        import numpy as np

        cc = _find_c_compiler(self._cc_override)
        if cc is None or baseline.lir_kernel is None:
            return baseline, list(candidates), 0, 0

        argtypes, base_values, output_names = _prepare_tier2_call_args(
            baseline.lir_kernel, inputs, sample_size=sample_size, seed=seed
        )

        # Batch-compile baseline + all Tier 1-passing candidates in ONE cc -O2 call.
        all_kernels = [baseline.lir_kernel] + [
            c.lir_kernel for c in candidates if c.lir_kernel is not None
        ]
        compiled_fns = self._compile_kernels_batch_c99(all_kernels, cc)

        # Run baseline to establish reference outputs & latency.
        base_fn = compiled_fns[self._kernel_source_hash(baseline.lir_kernel)]
        ref_outputs = _invoke_c_kernel(
            base_fn, baseline.lir_kernel, argtypes, base_values, output_names
        )
        base_median = _benchmark_c_kernel(
            base_fn,
            baseline.lir_kernel,
            argtypes,
            base_values,
            output_names,
            warmup=self.bench_warmup,
            repeats=self.bench_repeats,
        )
        verified_baseline = dataclasses.replace(
            baseline, compiled_parity_err=0.0, median_us=base_median
        )

        verified_list: list[RSICandidate] = []
        n_verified = 0
        n_failed = 0

        for cand in candidates:
            if cand.arena_root_id == baseline.arena_root_id:
                verified_list.append(verified_baseline)
                n_verified += 1
                continue
            if cand.lir_kernel is None:
                n_failed += 1
                continue

            try:
                fn = compiled_fns[self._kernel_source_hash(cand.lir_kernel)]
                cand_outputs = _invoke_c_kernel(
                    fn, cand.lir_kernel, argtypes, base_values, output_names
                )
            except Exception:
                n_failed += 1
                continue

            max_err = 0.0
            parity_ok = True
            for out_name in output_names:
                ref_arr = ref_outputs[out_name]
                got_arr = cand_outputs[out_name]
                if not np.all(np.isfinite(got_arr)):
                    parity_ok = False
                    max_err = float("inf")
                    break
                diff = np.abs(got_arr - ref_arr)
                err = float(np.max(diff)) if diff.size else 0.0
                max_err = max(max_err, err)
                if not np.allclose(
                    got_arr, ref_arr, rtol=self.parity_rtol, atol=self.parity_atol
                ):
                    parity_ok = False
                    break

            if not parity_ok:
                n_failed += 1
                continue

            median_us = _benchmark_c_kernel(
                fn,
                cand.lir_kernel,
                argtypes,
                base_values,
                output_names,
                warmup=self.bench_warmup,
                repeats=self.bench_repeats,
            )
            verified_list.append(
                dataclasses.replace(
                    cand,
                    compiled_parity_err=max_err,
                    median_us=median_us,
                )
            )
            n_verified += 1

        return verified_baseline, verified_list, n_verified, n_failed

    # ------------------------------------------------------------------
    # Tier 3: Proof Receipt (lanky.egraph + Fallback Adapter)
    # ------------------------------------------------------------------

    def certify_tier3(
        self,
        baseline: RSICandidate,
        winner: RSICandidate,
        *,
        egraph_session: _EGraphSession | None = None,
        search_proof: bool = True,
    ) -> tuple[RSICandidate, Any]:
        """Attach and verify an equivalence proof from ``baseline`` to ``winner``."""
        proof, ver = _certify_with_fallback(self.arena, baseline, winner)
        if (
            search_proof
            and (ver.verified or ver.status == "tested")
            and self.use_egraph
            and _effective_has_lanky_egraph()
        ):
            eg_result = _certify_with_egraph(
                self.arena,
                baseline,
                winner,
                egraph_session,
                cost_model=self.cost_model,
                max_iters=self.egraph_max_iters,
                max_nodes=self.egraph_max_nodes,
            )
            if eg_result is not None and eg_result[1].verified:
                proof, ver = eg_result

        certified = dataclasses.replace(
            winner,
            proof_certificate=proof,
            proof_verified=bool(ver.verified),
        )
        return certified, ver

    def _select_certified(
        self,
        baseline: RSICandidate,
        candidates: Sequence[RSICandidate],
        *,
        egraph_session: _EGraphSession | None = None,
        search_proof: bool = True,
    ) -> tuple[RSICandidate, Any, list[RSICandidate]]:
        """The best candidate that is proved equal to the baseline, and the proof.

        The ranking only chooses the order in which candidates are checked. The
        baseline equals itself, so there always is an answer. Returns the
        candidates as well, those that were checked with their verdict.
        """
        listed = {c.arena_root_id: c for c in candidates}
        left = dict(listed)
        while True:
            best = self._select_winner(baseline, list(left.values()))
            certified, ver = self.certify_tier3(
                baseline,
                best,
                egraph_session=egraph_session,
                search_proof=search_proof,
            )
            if best.arena_root_id in listed:
                listed[best.arena_root_id] = certified
            if ver.verified:
                return certified, ver, list(listed.values())
            del left[best.arena_root_id]

    # ------------------------------------------------------------------
    # Winner Selection & End-to-End 4-Tier Orchestration
    # ------------------------------------------------------------------

    def _select_winner(
        self, baseline: RSICandidate, verified_candidates: Sequence[RSICandidate]
    ) -> RSICandidate:
        if not verified_candidates:
            return baseline

        measured = [c for c in verified_candidates if c.median_us is not None]
        if self.selection_policy == "cost" or not measured:
            return min(
                verified_candidates,
                key=lambda c: (c.tier0_cost, c.mul_count, c.depth, c.candidate_id),
            )

        if self.selection_policy == "latency":
            return min(
                measured,
                key=lambda c: (
                    float(c.median_us or float("inf")),
                    c.tier0_cost,
                    c.mul_count,
                ),
            )

        # Hybrid policy: prefer strictly lower Tier 0 cost among candidates within
        # a wall-clock noise band of the fastest measured latency; prefer a
        # genuinely faster candidate when latency clearly beats the noise floor.
        best_lat = min(float(c.median_us or float("inf")) for c in measured)
        within_band = [
            c for c in measured if float(c.median_us or float("inf")) <= best_lat * 1.35
        ]
        if within_band:
            return min(
                within_band,
                key=lambda c: (
                    c.tier0_cost,
                    c.mul_count,
                    float(c.median_us or float("inf")),
                ),
            )
        return min(
            measured,
            key=lambda c: (float(c.median_us or float("inf")), c.tier0_cost),
        )

    def optimize(
        self,
        target_spec: Any,
        *,
        inputs: Mapping[str, Any] | None = None,
        extra_candidates: Sequence[Any] = (),
        stmt_index: int | None = None,
        run_tier2: bool = True,
        run_tier3: bool = True,
        array_vars: Sequence[str] | None = None,
        sample_size: int = 1024,
        seed: int = 0,
    ) -> RSIReport:
        """Run the 4-tier RSI optimization loop on a ``@kernel``, ``Term``, or expr.

        ``extra_candidates``, the cost model and the measurements only propose.
        The winner is always proved equal to the baseline over the reals; a
        candidate that is not proved is passed over, whatever it costs.
        """
        # --- Tier 0: Flat-Arena Generation, Hash-Cons Dedup, Analytical Screening ---
        t0_start = time.perf_counter_ns()
        base_term, resolved_stmt_idx, baseline_root, ctx_tag = _extract_term_and_stmt(
            target_spec,
            self.arena,
            self.cost_model,
            stmt_index=stmt_index,
            array_vars=array_vars,
        )
        raw_candidates, egraph_session = self.generate_candidates(
            baseline_root, extra_candidates=extra_candidates
        )
        baseline_t0, surviving_t0, t0_stats = self.screen_tier0(
            baseline_root, raw_candidates, context_tag=ctx_tag
        )
        tier0_us = (time.perf_counter_ns() - t0_start) / 1_000.0

        # --- Tier 1: Structural Cache, LIR Lowering, Verifier & Caps Gate ---
        t1_start = time.perf_counter_ns()
        t1_passed_list: list[RSICandidate] = []
        t1_passed = 0
        t1_failed = 0
        t1_hits = 0
        t1_misses = 0
        baseline_t1 = baseline_t0

        for cand in surviving_t0:
            updated, passed, hit = self.verify_tier1(
                cand, base_term=base_term, stmt_index=resolved_stmt_idx
            )
            if hit:
                t1_hits += 1
            else:
                t1_misses += 1
            if cand.arena_root_id == baseline_root:
                baseline_t1 = updated
            if passed:
                t1_passed += 1
                t1_passed_list.append(updated)
            else:
                t1_failed += 1
        tier1_ms = (time.perf_counter_ns() - t1_start) / 1_000_000.0

        # --- Tier 2: Zero-loopy Compiled C99 Parity & Micro-Bench ---
        t2_start = time.perf_counter_ns()
        if run_tier2 and t1_passed_list:
            baseline_t2, t2_candidates, t2_verified, t2_failed = self.benchmark_tier2(
                baseline_t1,
                t1_passed_list,
                inputs=inputs,
                sample_size=sample_size,
                seed=seed,
            )
        else:
            baseline_t2 = baseline_t1
            t2_candidates = list(t1_passed_list)
            t2_verified = 0
            t2_failed = 0
        tier2_ms = (time.perf_counter_ns() - t2_start) / 1_000_000.0

        # --- Tier 3: Proof Gate ---
        # No winner without a proof, whatever the ranking, the inputs or the flags
        # say. ``run_tier3`` only asks for the e-graph's step-by-step receipt.
        t3_start = time.perf_counter_ns()
        winner, proof_ver, t2_candidates = self._select_certified(
            baseline_t2,
            t2_candidates,
            egraph_session=egraph_session,
            search_proof=run_tier3,
        )
        tier3_ms = (time.perf_counter_ns() - t3_start) / 1_000_000.0

        cost_reduction = (
            (baseline_t2.tier0_cost - winner.tier0_cost) / baseline_t2.tier0_cost
            if baseline_t2.tier0_cost > 0.0
            else 0.0
        )
        # Effective multiply reduction counts power lowering + pure mul drop.
        base_muls = baseline_t2.mul_count + baseline_t2.pow_count * 2
        win_muls = winner.mul_count + winner.pow_count * 2
        mul_reduction = (
            (base_muls - win_muls) / base_muls if base_muls > 0 else 0.0
        )
        speedup = (
            baseline_t2.median_us / winner.median_us
            if (
                baseline_t2.median_us is not None
                and winner.median_us is not None
                and winner.median_us > 0.0
            )
            else None
        )

        return RSIReport(
            target=self.target,
            baseline=baseline_t2,
            winner=winner,
            candidates=tuple(t2_candidates),
            total_candidates_explored=t0_stats["total_explored"],
            unique_arena_candidates=t0_stats["unique_arena"],
            deduplicated_at_tier0=t0_stats["deduplicated"],
            pruned_at_tier0=t0_stats["pruned"],
            tier1_passed=t1_passed,
            tier1_failed=t1_failed,
            tier1_cache_hits=t1_hits,
            tier1_cache_misses=t1_misses,
            tier2_verified=t2_verified,
            tier2_failed=t2_failed,
            tier3_proof_attached=winner.proof_certificate is not None,
            tier3_proof_verified=bool(winner.proof_verified),
            proof_verification=proof_ver,
            cost_reduction_ratio=cost_reduction,
            mul_reduction_ratio=mul_reduction,
            speedup=speedup,
            tier0_us=tier0_us,
            tier1_ms=tier1_ms,
            tier2_ms=tier2_ms,
            tier3_ms=tier3_ms,
            used_egraph=egraph_session is not None,
        )
