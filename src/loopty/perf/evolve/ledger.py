"""Numerical parity verification and MAP-Elites evolution ledger."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.schedule.guards import DispatchBranch, DispatchSchedule, Guard

from .moves import _schedule_is_legally_valid
from .workloads import (
    _LOWER_IS_BETTER_TOKENS,
    WorkloadCase,
    WorkloadSuite,
)

# {{{ Parity verification & MAP-Elites EvolutionLedger


@dataclass(frozen=True)
class ParityCheck:
    """Result of numerical parity verification between candidate and reference."""

    passed: bool
    max_abs_error: float
    per_output_error: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def __bool__(self) -> bool:
        return self.passed


def _clone_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    import numpy as np

    from loopty.ir.arr import Arr

    cloned: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, Arr):
            cloned[k] = Arr.from_numpy(np.array(v.numpy(), copy=True))
        elif isinstance(v, np.ndarray):
            cloned[k] = np.array(v, copy=True)
        else:
            cloned[k] = copy.deepcopy(v)
    return cloned


def _as_numpy(val: Any) -> Any:
    import numpy as np

    return (
        np.asarray(val.numpy())
        if callable(getattr(val, "numpy", None))
        else np.asarray(val)
    )


def _resolve_callable(obj: Any, target: str | None, role: str) -> Callable[..., Any]:
    if isinstance(obj, DispatchSchedule):
        return obj.compiled(target=target) if target else obj.compiled()
    if callable(getattr(obj, "compiled", None)):
        sched = (
            obj.retarget(target)
            if target is not None and getattr(obj, "target", None) != target
            else obj
        )
        return sched.compiled()
    if callable(obj):
        return obj
    raise TypeError(f"unsupported {role} type {type(obj).__name__}")


def verify_parity(
    candidate: Any,
    reference: Any,
    inputs: Mapping[str, Any] | WorkloadCase,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    target: str | None = None,
    seed: int = 0,
) -> ParityCheck:
    """Verify numerical parity of ``candidate`` against ``reference`` on ``inputs``."""
    import numpy as np

    if isinstance(inputs, WorkloadCase):
        term_src = (
            candidate
            if hasattr(candidate, "term") or hasattr(candidate, "params")
            else reference
        )
        base_inputs = inputs.make_inputs(term_src, seed=seed)
    else:
        base_inputs = dict(inputs)

    cand_in, ref_in = _clone_inputs(base_inputs), _clone_inputs(base_inputs)
    cand_out = _resolve_callable(candidate, target, "candidate")(**cand_in)
    ref_out = _resolve_callable(reference, target, "reference")(**ref_in)

    term = getattr(candidate, "term", getattr(reference, "term", None))
    out_names: set[str] = set()
    for ret in (cand_out, ref_out):
        if isinstance(ret, Mapping):
            out_names.update(ret.keys())
    if not out_names and term is not None:
        out_names.update(stmt.assignee.array for stmt in getattr(term, "stmts", ()))
    if not out_names:
        out_names.update(
            k
            for k, v in cand_in.items()
            if hasattr(v, "numpy") or isinstance(v, np.ndarray)
        )

    per_output: dict[str, float] = {}
    max_err = 0.0
    all_ok = True
    failed: list[str] = []

    for name in sorted(out_names):
        c_val = (
            cand_out[name]
            if isinstance(cand_out, Mapping) and name in cand_out
            else cand_in[name]
        )
        r_val = (
            ref_out[name]
            if isinstance(ref_out, Mapping) and name in ref_out
            else ref_in[name]
        )
        c_arr, r_arr = _as_numpy(c_val), _as_numpy(r_val)
        if c_arr.shape != r_arr.shape:
            all_ok = False
            per_output[name] = float("inf")
            failed.append(f"{name} (shape {c_arr.shape} != {r_arr.shape})")
            continue
        if c_arr.size == 0:
            per_output[name] = 0.0
            continue
        err = float(np.max(np.abs(c_arr.astype(np.float64) - r_arr.astype(np.float64))))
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


def _infer_higher_is_better(metric: str) -> bool:
    m = metric.strip().lower()
    return not any(tok in m for tok in _LOWER_IS_BETTER_TOKENS)


@dataclass(frozen=True)
class EvolutionEntry:
    """One verified candidate entry in a MAP-Elites :class:`EvolutionLedger`."""

    regime_key: str
    metric: str
    schedule: Any
    score: float
    higher_is_better: bool = True
    guard: Guard | None = None
    label: str = ""
    parity_verified: bool = False
    max_abs_error: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    recorded_at: float = field(default_factory=time.time)

    def beats(self, other: EvolutionEntry) -> bool:
        return (
            self.score > other.score
            if self.higher_is_better
            else self.score < other.score
        )


class EvolutionLedger:
    """MAP-Elites ledger for verified schedules across ``(regime, metric)`` cells."""

    def __init__(self, *, default_metric: str = "latency_ms") -> None:
        self._default_metric = default_metric
        self._cells: dict[tuple[str, str], EvolutionEntry] = {}
        self._history: list[EvolutionEntry] = []

    @property
    def default_metric(self) -> str:
        return self._default_metric

    @property
    def cells(self) -> dict[tuple[str, str], EvolutionEntry]:
        return dict(self._cells)

    @property
    def history(self) -> tuple[EvolutionEntry, ...]:
        return tuple(self._history)

    def __len__(self) -> int:
        return len(self._cells)

    def record(
        self,
        regime_key: str,
        schedule: Any,
        *,
        metric: str | None = None,
        score: float,
        higher_is_better: bool | None = None,
        guard: Guard | None = None,
        label: str = "",
        metrics: Mapping[str, float] | None = None,
        provenance: Mapping[str, Any] | None = None,
        verify_against: Any = None,
        verify_inputs: Mapping[str, Any] | WorkloadCase | None = None,
        rtol: float = 1e-4,
        atol: float = 1e-5,
        require_parity: bool = False,
    ) -> EvolutionEntry | None:
        """Record a candidate schedule into the ``(regime_key, metric)`` cell."""
        if not _schedule_is_legally_valid(schedule):
            return None

        eff_metric = metric or self._default_metric
        hib = (
            _infer_higher_is_better(eff_metric)
            if higher_is_better is None
            else bool(higher_is_better)
        )

        parity_ok = False
        max_err: float | None = None
        if verify_inputs is not None:
            ref = verify_against
            if ref is None:
                ref = getattr(schedule, "_source", None)
                if ref is None and isinstance(schedule, DispatchSchedule):
                    ref = getattr(schedule.fallback, "_source", schedule.fallback)
            if ref is None:
                raise ValueError(
                    "verify_inputs provided but no reference could be inferred; "
                    "pass verify_against=..."
                )
            chk = verify_parity(schedule, ref, verify_inputs, rtol=rtol, atol=atol)
            if not chk.passed:
                return None
            parity_ok, max_err = True, chk.max_abs_error
        elif require_parity:
            raise ValueError(
                "require_parity=True requires verify_inputs "
                "(and optionally verify_against)"
            )

        all_metrics = {str(k): float(v) for k, v in (metrics or {}).items()}
        all_metrics.setdefault(eff_metric, float(score))
        prov = dict(provenance or {})
        if hasattr(schedule, "history"):
            prov.setdefault("schedule_history", tuple(getattr(schedule, "history", ())))
        if hasattr(schedule, "target"):
            prov.setdefault("target", str(schedule.target))
        if guard is not None:
            prov.setdefault("guard", str(guard))

        entry = EvolutionEntry(
            regime_key=str(regime_key),
            metric=eff_metric,
            schedule=schedule,
            score=float(score),
            higher_is_better=hib,
            guard=guard,
            label=label or f"{regime_key}:{eff_metric}",
            parity_verified=parity_ok,
            max_abs_error=max_err,
            metrics=all_metrics,
            provenance=prov,
        )
        self._history.append(entry)
        cell_key = (entry.regime_key, entry.metric)
        existing = self._cells.get(cell_key)
        if existing is None or entry.beats(existing):
            self._cells[cell_key] = entry
        return entry

    def best_for(
        self,
        case: WorkloadCase | str,
        *,
        metric: str | None = None,
    ) -> EvolutionEntry | None:
        """Return the winning elite entry for ``case`` (by name or matching guard)."""
        key = case.name if isinstance(case, WorkloadCase) else str(case)
        eff_metric = metric or self._default_metric

        direct = self._cells.get((key, eff_metric))
        if direct is not None:
            return direct
        if metric is None:
            for (rk, _m), entry in self._cells.items():
                if rk == key:
                    return entry
        if isinstance(case, WorkloadCase):
            matching = [
                entry
                for (_rk, m), entry in self._cells.items()
                if (metric is None or m == metric)
                and entry.guard is not None
                and entry.guard.eval_runtime(case.shapes)
            ]
            if matching:
                best = matching[0]
                for cand in matching[1:]:
                    if cand.metric == best.metric and cand.beats(best):
                        best = cand
                return best
        return None

    def pareto_front(
        self,
        *,
        regime_key: str | None = None,
        objectives: Sequence[tuple[str, bool]] | Mapping[str, bool] | None = None,
    ) -> list[EvolutionEntry]:
        """Return the non-dominated Pareto front across recorded elite entries."""
        pool = [
            e
            for e in self._cells.values()
            if regime_key is None or e.regime_key == regime_key
        ]
        if not pool:
            return []

        if objectives is None:
            obj_map: dict[str, bool] = {}
            for e in pool:
                obj_map.setdefault(e.metric, e.higher_is_better)
                for mname in e.metrics:
                    obj_map.setdefault(mname, _infer_higher_is_better(mname))
            obj_list = list(obj_map.items())
        elif isinstance(objectives, Mapping):
            obj_list = [(str(k), bool(v)) for k, v in objectives.items()]
        else:
            obj_list = [(str(k), bool(v)) for k, v in objectives]

        if not obj_list:
            return list(pool)
        eligible = [e for e in pool if all(m in e.metrics for m, _ in obj_list)]

        def _dominates(a: EvolutionEntry, b: EvolutionEntry) -> bool:
            better = False
            for m, hib in obj_list:
                va, vb = a.metrics[m], b.metrics[m]
                if (va < vb) if hib else (va > vb):
                    return False
                if (va > vb) if hib else (va < vb):
                    better = True
            return better

        return [
            cand
            for i, cand in enumerate(eligible)
            if not any(
                _dominates(other, cand) for j, other in enumerate(eligible) if j != i
            )
        ]

    def compile_dispatcher(
        self,
        suite: WorkloadSuite,
        base_schedule: Any,
        *,
        metric: str | None = None,
        name: str | None = None,
        fallback_transform: Callable[[Any], Any] | None = None,
    ) -> DispatchSchedule:
        """Synthesize a verified :class:`DispatchSchedule` for ``suite``."""
        if not isinstance(suite, WorkloadSuite):
            raise TypeError(
                "compile_dispatcher expects a WorkloadSuite, "
                f"got {type(suite).__name__}"
            )
        fallback = (
            fallback_transform(base_schedule)
            if fallback_transform is not None
            else base_schedule
        )
        ordered_cases = sorted(
            enumerate(suite.cases), key=lambda item: (-item[1].weight, item[0])
        )
        branches: list[DispatchBranch] = []
        seen_guard_keys: set[str] = set()

        for _idx, case in ordered_cases:
            winner = self.best_for(case, metric=metric)
            if winner is None:
                continue
            win_sched = winner.schedule
            if isinstance(win_sched, DispatchSchedule):
                matched = next(
                    (
                        br
                        for br in win_sched.branches
                        if br.guard.eval_runtime(case.shapes)
                    ),
                    None,
                )
                if matched is not None:
                    guard, branch_sched, cert = (
                        matched.guard,
                        matched.schedule,
                        matched.certificate,
                    )
                else:
                    guard = (
                        winner.guard if winner.guard is not None else case.to_guard()
                    )
                    branch_sched, cert = win_sched.fallback, None
            else:
                guard = (
                    winner.guard
                    if winner.guard is not None
                    and winner.guard.eval_runtime(case.shapes)
                    else case.to_guard()
                )
                branch_sched = win_sched
                cert = {
                    "regime_key": winner.regime_key,
                    "metric": winner.metric,
                    "score": winner.score,
                    "parity_verified": winner.parity_verified,
                    "max_abs_error": winner.max_abs_error,
                }

            g_key = str(guard)
            if g_key in seen_guard_keys:
                continue
            seen_guard_keys.add(g_key)
            branches.append(
                DispatchBranch(
                    guard=guard,
                    schedule=branch_sched,
                    label=winner.label or case.name,
                    certificate=cert,
                )
            )

        return DispatchSchedule(
            branches=branches,
            fallback=fallback,
            name=name or f"{getattr(fallback.term, 'name', 'kernel')}_evolved_dispatch",
            base_schedule=base_schedule,
        )
