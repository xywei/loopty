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
        "c_readback",
        "check_reading",
        "claim_bounds",
        "contracts",
        "cooperative",
        "dataflow",
        "decided",
        "edited",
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
        "numeric_lint",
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
        "window",
    }
)

_LAZY_EXPORTS: dict[str, str] = {
    "CReadbackReport": "loopty.verify.c_readback",
    "ConditioningReport": "loopty.verify.precision",
    "NumericLintError": "loopty.verify.numeric_lint",
    "NumericLintFinding": "loopty.verify.numeric_lint",
    "NumericLintReport": "loopty.verify.numeric_lint",
    "check_conditioning": "loopty.verify.precision",
    "check_sparse_pack": "loopty.verify.precision",
    "lint_numerics": "loopty.verify.numeric_lint",
    "parse_c99_kernel": "loopty.verify.c_readback",
    "verify_c_readback": "loopty.verify.c_readback",
    "verify_numerics": "loopty.verify.numeric_lint",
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
    from loopty.verify.c_readback import (
        CReadbackReport as CReadbackReport,
    )
    from loopty.verify.c_readback import (
        parse_c99_kernel as parse_c99_kernel,
    )
    from loopty.verify.c_readback import (
        verify_c_readback as verify_c_readback,
    )
    from loopty.verify.numeric_lint import (
        NumericLintError as NumericLintError,
    )
    from loopty.verify.numeric_lint import (
        NumericLintFinding as NumericLintFinding,
    )
    from loopty.verify.numeric_lint import (
        NumericLintReport as NumericLintReport,
    )
    from loopty.verify.numeric_lint import (
        lint_numerics as lint_numerics,
    )
    from loopty.verify.numeric_lint import (
        verify_numerics as verify_numerics,
    )
    from loopty.verify.precision import (
        ConditioningReport as ConditioningReport,
    )
    from loopty.verify.precision import (
        check_conditioning as check_conditioning,
    )
    from loopty.verify.precision import (
        check_sparse_pack as check_sparse_pack,
    )
