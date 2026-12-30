"""Coordinator, worker, device, checkpoint, billing, and execution-plan runtime.

This package holds the 17 orchestration and execution-modeling modules separated
from :mod:`loopty.stdlib`:

- :mod:`~loopty.runtime.batches` — Batched task schedules, profiles, and links.
- :mod:`~loopty.runtime.billing` — Metered rate offers, quotes, and reservations.
- :mod:`~loopty.runtime.calibration` — Timing samples and link/device calibration.
- :mod:`~loopty.runtime.checkpoints` — Atomic checkpoint persistence.
- :mod:`~loopty.runtime.contracts` — Order comparisons and transform contracts.
- :mod:`~loopty.runtime.coordinates` — Schedule-to-schedule point correspondences.
- :mod:`~loopty.runtime.devices` — Worker device discovery and binding.
- :mod:`~loopty.runtime.execution` — Host evaluation and execution-plan sequencing.
- :mod:`~loopty.runtime.observations` — Output comparisons, error budgets, and reports.
- :mod:`~loopty.runtime.physical` — Physical views, bank/pitch layouts, and routing.
- :mod:`~loopty.runtime.placement` — Strip/region/tile placement and redistribution.
- :mod:`~loopty.runtime.progress` — Handoff protocols, credits, and deadlock checks.
- :mod:`~loopty.runtime.resources` — Hardware resource budgets, chunks, and occupancy.
- :mod:`~loopty.runtime.synchronization` — Sync coalescing, narrowing, and substitution.
- :mod:`~loopty.runtime.timing` — Critical-path timing analysis over protocols.
- :mod:`~loopty.runtime.topology` — Worker group topologies and link graphs.
- :mod:`~loopty.runtime.workers` — Local/SSH worker sessions and resident services.

Submodules are imported lazily on first attribute access so importing
``loopty.runtime`` does not eagerly import ``loopy`` or heavy compiler state.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES: frozenset[str] = frozenset(
    {
        "batches",
        "billing",
        "calibration",
        "checkpoints",
        "contracts",
        "coordinates",
        "devices",
        "dispatch_bundle",
        "execution",
        "observations",
        "physical",
        "placement",
        "progress",
        "resources",
        "synchronization",
        "threads",
        "timing",
        "topology",
        "workers",
    }
)

_EXPORTS: dict[str, str] = {
    "BoundDispatchCall": "loopty.runtime.dispatch_bundle",
    "DispatchBundle": "loopty.runtime.dispatch_bundle",
    "NumThreadsGuard": "loopty.runtime.threads",
    "OpenMPRuntimeInfo": "loopty.runtime.threads",
    "get_num_threads": "loopty.runtime.threads",
    "num_threads": "loopty.runtime.threads",
    "openmp_runtime_info": "loopty.runtime.threads",
    "set_num_threads": "loopty.runtime.threads",
}

__all__ = sorted({*_SUBMODULES, *_EXPORTS})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"loopty.runtime.{name}")
        globals()[name] = mod
        return mod
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_SUBMODULES, *_EXPORTS})
