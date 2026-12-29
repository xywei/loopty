# SPDX-License-Identifier: MIT
"""Checked transform packages (presets) for ``Schedule`` and ``LIRSchedule``.

Every preset in this module is strictly a named, composable sequence of
**checked** :class:`~loopty.schedule.Schedule` or
:class:`~loopty.ir.lir_schedule.LIRSchedule` transforms — never an unchecked
C template. Each applied step flows through Loopty's real soundness checks
(ISL dependence/reindexing verification, structural LIR verification, Lanky
disjoint-write contracts, optional L2 Lean certification, and optional L3
C99 readback) and records exact evidence labels:

- ``"ISL-decided"``
- ``"Lean-proved"``
- ``"readback-checked"``
- ``"structural-checked"``
- ``"Lanky-contract"``
- ``"numerically tested"``
- ``"waived"``

Design invariants:
- **Zero ``loopy`` imports** (eager or lazy).
- **Zero ``loopty.backends`` imports** (preserves the strict L2 downward DAG).
- **Zero eager ``islpy`` or ``numpy`` imports** at module load time.
"""

from __future__ import annotations

from .apply import apply_preset
from .lir_passes import (
    _apply_cpu_ragged_csr_lir as _apply_cpu_ragged_csr_lir,
)
from .lir_passes import (
    _apply_generic_lir_preset as _apply_generic_lir_preset,
)
from .lir_passes import (
    _find_lir_gather_and_ragged_loops as _find_lir_gather_and_ragged_loops,
)
from .lir_passes import (
    _make_inner_region_schedule_fn as _make_inner_region_schedule_fn,
)
from .registry import (
    _PRESETS as _PRESETS,
)
from .registry import (
    PRESET_NAMES,
    PresetReport,
    PresetStepRecord,
    TransformPreset,
    get_preset,
    list_presets,
)
from .schedule_passes import (
    _apply_cpu_fast_schedule as _apply_cpu_fast_schedule,
)
from .schedule_passes import (
    _apply_cpu_recurrence_schedule as _apply_cpu_recurrence_schedule,
)
from .schedule_passes import (
    _apply_cpu_tensor_sweep_schedule as _apply_cpu_tensor_sweep_schedule,
)
from .schedule_passes import (
    _apply_gpu_schedule as _apply_gpu_schedule,
)
from .schedule_passes import (
    _array_handle as _array_handle,
)
from .schedule_passes import (
    _attach_preset_report as _attach_preset_report,
)
from .schedule_passes import (
    _is_lir_schedule as _is_lir_schedule,
)
from .schedule_passes import (
    _is_schedule as _is_schedule,
)
from .schedule_passes import (
    _loop_handle as _loop_handle,
)
from .schedule_passes import (
    _normalize_tile_sizes as _normalize_tile_sizes,
)
from .schedule_passes import (
    _try_schedule_step as _try_schedule_step,
)

__all__ = [
    "PRESET_NAMES",
    "PresetReport",
    "PresetStepRecord",
    "TransformPreset",
    "apply_preset",
    "get_preset",
    "list_presets",
]
