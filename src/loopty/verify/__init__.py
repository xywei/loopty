"""Loopty verification: ISL bridge, oracle, obligations, precision, proof/TCB gates,
contracts."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_SUBMODULES = frozenset(
    {
        "array_witness",
        "artifact",
        "backend_evidence",
        "claim_bounds",
        "contracts",
        "cooperative",
        "cross_check",
        "dataflow",
        "decided",
        "exact_run",
        "execution_evidence",
        "faithful",
        "hypotheses",
        "isl_bridge",
        "isl_fastpaths",
        "isl_quota",
        "isl_reading",
        "lean_files",
        "materialization",
        "named",
        "obligations",
        "oracle",
        "precision",
        "proof_gate",
        "proofs",
        "random_kernels",
        "read_equivalence",
        "read_versions",
        "reals",
        "reduction_endpoints",
        "reference",
        "refusal",
        "rewriting",
        "right_value",
        "roundoff",
        "selection",
        "storage_evidence",
        "storage_input",
        "summands",
        "tactic_strategies",
        "tcb_gate",
        "tested",
        "tolerance",
        "typing",
        "unfolding",
        "upstream",
        "who_is_at_fault",
        "window",
    }
)

_LAZY_EXPORTS: dict[str, str] = {
    "ConditioningReport": "loopty.verify.precision",
    "check_conditioning": "loopty.verify.precision",
    "check_sparse_pack": "loopty.verify.precision",
}

__all__ = sorted({*_SUBMODULES, *_LAZY_EXPORTS})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.verify.{name}")
        globals()[name] = mod
        return mod
    modname = _LAZY_EXPORTS.get(name)
    if modname is not None:
        mod = importlib.import_module(modname)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from loopty.verify.precision import (
        ConditioningReport as ConditioningReport,
    )
    from loopty.verify.precision import (
        check_conditioning as check_conditioning,
    )
    from loopty.verify.precision import (
        check_sparse_pack as check_sparse_pack,
    )
