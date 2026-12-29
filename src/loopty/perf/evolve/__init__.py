"""Agent-evolution primitives: WorkloadSuite, diff_roofline, legal_moves, MAP-Elites.

Sits in core :mod:`loopty` with zero heavy top-level imports (no ``loopy``,
``islpy``, ``pyopencl``, ``lanky``, or ``numpy`` at import time)."""

from __future__ import annotations

from .ledger import (
    EvolutionEntry as EvolutionEntry,
)
from .ledger import (
    EvolutionLedger as EvolutionLedger,
)
from .ledger import (
    ParityCheck as ParityCheck,
)
from .ledger import (
    _as_numpy as _as_numpy,
)
from .ledger import (
    _clone_inputs as _clone_inputs,
)
from .ledger import (
    _infer_higher_is_better as _infer_higher_is_better,
)
from .ledger import (
    _resolve_callable as _resolve_callable,
)
from .ledger import (
    verify_parity as verify_parity,
)
from .moves import (
    LegalMove as LegalMove,
)
from .moves import (
    _active_loop_handles as _active_loop_handles,
)
from .moves import (
    _array_read_reused_at as _array_read_reused_at,
)
from .moves import (
    _has_refuted_fact as _has_refuted_fact,
)
from .moves import (
    _iname_extent_and_params as _iname_extent_and_params,
)
from .moves import (
    _is_gpu_hw_tag as _is_gpu_hw_tag,
)
from .moves import (
    _is_unit_stride_gpu_loop as _is_unit_stride_gpu_loop,
)
from .moves import (
    _linear_unit_stride_coeff as _linear_unit_stride_coeff,
)
from .moves import (
    _move_result_is_legally_valid as _move_result_is_legally_valid,
)
from .moves import (
    _schedule_is_legally_valid as _schedule_is_legally_valid,
)
from .moves import (
    legal_moves as legal_moves,
)
from .search import (
    EvolutionResult as EvolutionResult,
)
from .search import (
    WorkloadFitness as WorkloadFitness,
)
from .search import (
    _active_branch_for_case as _active_branch_for_case,
)
from .search import (
    _as_dispatch as _as_dispatch,
)
from .search import (
    _capture_reference_outputs as _capture_reference_outputs,
)
from .search import (
    _check_outputs_against_reference as _check_outputs_against_reference,
)
from .search import (
    _dispatch_signature as _dispatch_signature,
)
from .search import (
    _guard_specificity_key as _guard_specificity_key,
)
from .search import (
    _order_branches_by_specificity as _order_branches_by_specificity,
)
from .search import (
    _summarize_dispatch_proofs as _summarize_dispatch_proofs,
)
from .search import (
    crossover_dispatch as crossover_dispatch,
)
from .search import (
    evolve_fast_paths as evolve_fast_paths,
)
from .search import (
    mutate_dispatch as mutate_dispatch,
)
from .search import (
    score_dispatch_on_suite as score_dispatch_on_suite,
)
from .workloads import (
    _LOWER_IS_BETTER_TOKENS as _LOWER_IS_BETTER_TOKENS,
)
from .workloads import (
    RooflineDelta as RooflineDelta,
)
from .workloads import (
    WorkloadCase as WorkloadCase,
)
from .workloads import (
    WorkloadSuite as WorkloadSuite,
)
from .workloads import (
    _cost_model_device_for as _cost_model_device_for,
)
from .workloads import (
    _eval_axis_extent as _eval_axis_extent,
)
from .workloads import (
    _has_spill_risk as _has_spill_risk,
)
from .workloads import (
    _normalize_profile_name as _normalize_profile_name,
)
from .workloads import (
    _read_array_names as _read_array_names,
)
from .workloads import (
    _resolve_param_dtype as _resolve_param_dtype,
)
from .workloads import (
    _unwrap_dispatch as _unwrap_dispatch,
)
from .workloads import (
    diff_roofline as diff_roofline,
)

__all__ = [
    "EvolutionEntry",
    "EvolutionLedger",
    "EvolutionResult",
    "LegalMove",
    "ParityCheck",
    "RooflineDelta",
    "WorkloadCase",
    "WorkloadFitness",
    "WorkloadSuite",
    "crossover_dispatch",
    "diff_roofline",
    "evolve_fast_paths",
    "legal_moves",
    "mutate_dispatch",
    "score_dispatch_on_suite",
    "verify_parity",
]
