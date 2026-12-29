# SPDX-License-Identifier: MIT
"""Built-in checked transform preset registry and report/descriptor dataclasses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

#: Canonical ordered names of all built-in checked transform presets.
PRESET_NAMES: tuple[str, ...] = (
    "cpu_fast",
    "cpu_ragged_csr",
    "cpu_tensor_sweep",
    "cpu_recurrence",
    "gpu_opencl",
    "gpu_cuda",
    "aot_native",
    "aot_wasm",
)


@dataclass(frozen=True)
class PresetStepRecord:
    """One checked transform step attempted during :func:`apply_preset`."""

    step: str
    status: Literal["applied", "skipped", "hint"]
    evidence: str
    details: str = ""

    def format_line(self) -> str:
        tail = f" -- {self.details}" if self.details else ""
        return f"  [{self.status}] {self.step} ({self.evidence}){tail}"


@dataclass(frozen=True)
class PresetReport:
    """Immutable audit record attached to a preset-scheduled target."""

    preset: str
    target: str
    overrides: dict[str, Any] = field(default_factory=dict)
    steps: tuple[PresetStepRecord, ...] = ()
    compile_hints: dict[str, Any] = field(default_factory=dict)

    @property
    def history(self) -> tuple[PresetStepRecord, ...]:
        """Exact sequence of checked transforms applied (or cleanly skipped)."""
        return self.steps

    @property
    def applied_steps(self) -> tuple[PresetStepRecord, ...]:
        """Only the checked transforms that modified the schedule."""
        return tuple(s for s in self.steps if s.status == "applied")

    @property
    def evidence_summary(self) -> tuple[str, ...]:
        """Deduplicated evidence labels recorded across applied steps."""
        seen: list[str] = []
        for s in self.steps:
            if s.status == "applied" and s.evidence and s.evidence not in seen:
                seen.append(s.evidence)
        return tuple(seen)

    def explain(self) -> str:
        """Return a human-readable summary of applied transforms and evidence."""
        lines = [
            f"Preset: {self.preset!r} (target={self.target!r})",
            f"Overrides: {dict(self.overrides)}",
            f"Evidence: {', '.join(self.evidence_summary) or 'none'}",
            "Checked transform history:",
        ]
        if self.steps:
            lines.extend(s.format_line() for s in self.steps)
        else:
            lines.append("  (no transforms recorded)")
        if self.compile_hints:
            lines.append(f"Compile hints: {dict(self.compile_hints)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class TransformPreset:
    """Declarative descriptor for a named checked transform package."""

    name: str
    description: str
    target: str
    supported_inputs: tuple[str, ...]
    default_overrides: Mapping[str, Any]
    evidence_classes: tuple[str, ...]
    planned_steps: tuple[str, ...]

    @property
    def history(self) -> tuple[str, ...]:
        """Canonical checked transform steps composed by this preset."""
        return self.planned_steps

    def explain(self, **overrides: Any) -> str:
        """Explain what checked transforms and evidence this preset composes."""
        merged = {**dict(self.default_overrides), **overrides}
        lines = [
            f"TransformPreset({self.name!r})",
            f"  Description: {self.description}",
            f"  Target: {self.target!r}",
            f"  Supported inputs: {', '.join(self.supported_inputs)}",
            f"  Evidence classes: {', '.join(self.evidence_classes)}",
            f"  Effective options: {merged}",
            "  Planned checked transforms:",
            *(f"    - {step}" for step in self.planned_steps),
        ]
        return "\n".join(lines)

    def apply(self, target: Any, **overrides: Any) -> Any:
        """Apply this preset's checked transforms to ``Schedule`` or ``LIRSchedule``."""
        from loopty.schedule.presets import apply_preset

        return apply_preset(target, self, **overrides)


# ---------------------------------------------------------------------------
# Built-in Preset Registry
# ---------------------------------------------------------------------------

_PRESETS: dict[str, TransformPreset] = {
    "cpu_fast": TransformPreset(
        name="cpu_fast",
        description=(
            "Default CPU C99 preset: auto-tiles 2D/3D compute and reduction nests "
            "(expand_reduction + tile/split + interchange + unroll + simd/vectorize "
            "+ parallel where ISL-legal) and enables optimize_lir() 4x12 register-"
            "accumulator hoisting into zero-loopy disk-cached C99."
        ),
        target="c",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "mr": 4,
            "nr": 12,
            "kc": None,
            "vector_width": 8,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "expand_reduction (for 2D/3D reduction nests)",
            "tile / split (4x12 register tile for reductions or spatial cache tiles)",
            "interchange (hoist reduction loop / unit-stride inner axis)",
            "unroll + simd/vectorize (ISL-checked inner register & SIMD loops)",
            "parallel (ISL-checked outer OpenMP threads when openmp=True)",
            "optimize_lir() (full-tile specialization + register-accumulator hoisting)",
        ),
    ),
    "cpu_ragged_csr": TransformPreset(
        name="cpu_ragged_csr",
        description=(
            "Checked CSR / FMM ragged-loop preset: composes LIRSchedule "
            "stage_gather + chunk_ragged + parallelize_disjoint + on_region "
            "inner tile/unroll/vectorize + optimize_lir()."
        ),
        target="c",
        supported_inputs=("LIRSchedule", "Schedule"),
        default_overrides={
            "chunk_size": 4,
            "tile_size": 4,
            "vector_width": 4,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "structural-checked",
            "ISL-decided",
            "Lanky-contract",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "stage_gather (stage indirect array reads into contiguous scratch)",
            "chunk_ragged (strip-mine ragged loop into fixed affine chunks + epilogue)",
            "parallelize_disjoint (structural or Lanky-contract outer row parallelism)",
            "on_region (lift chunk island -> unroll/tile/vectorize -> splice)",
            "optimize_lir() (zero-loopy LIR tile and accumulator optimization)",
        ),
    ),
    "cpu_tensor_sweep": TransformPreset(
        name="cpu_tensor_sweep",
        description=(
            "Checked separable tensor-sweep preset: composes fold_symmetric "
            "even/odd parity folding (when symmetric contraction is present) + "
            "cache-resident X -> Y -> Z sweep scheduling + optimize_lir() FMA hoisting."
        ),
        target="c",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "parity": "even_odd",
            "fold_axes": None,
            "tile_size": 8,
            "vector_width": 4,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "fold_symmetric (even/odd parity folding with compile/runtime witness)",
            "separable X -> Y -> Z loop ordering + cache-resident tiling/splitting",
            "unroll + simd on innermost sweep axis (ISL-checked)",
            "parallel on outermost independent batch/sweep axis (ISL-checked)",
            "optimize_lir() (register-accumulator & FMA hoisting)",
        ),
    ),
    "cpu_recurrence": TransformPreset(
        name="cpu_recurrence",
        description=(
            "Checked recurrence preset: keeps scalar-carry recurrence loops "
            "sequential and register-resident, hoists invariants, parallelizes "
            "independent outer loops where legal, and runs optimize_lir()."
        ),
        target="c",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "vector_width": 4,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "preserve carried scalar recurrence loop order (register-resident carry)",
            "hoist_invariant (on LIRSchedule loops with zero-trip speculation guards)",
            "simd on independent inner vector axis (only where ISL-legal)",
            "parallel / parallelize_disjoint on outermost independent batch loop",
            "optimize_lir() (zero-loopy LIR optimization)",
        ),
    ),
    "gpu_opencl": TransformPreset(
        name="gpu_opencl",
        description=(
            "Checked OpenCL GPU preset: retargets to 'opencl', applies checked "
            "workgroup parallel_for tagging and optional __local / add_prefetch "
            "staging, lazily dispatching through LoopyBackend / loopy_outline."
        ),
        target="opencl",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": (16, 16),
            "local_size": None,
            "prefetch_arrays": (),
            "certify": False,
            "verify_readback": False,
        },
        evidence_classes=("ISL-decided", "structural-checked", "Lean-proved"),
        planned_steps=(
            "retarget('opencl')",
            "parallel_for (ISL-checked workgroup g.0/l.0 mapping)",
            "__local staging / add_prefetch (via lazy LoopyBackend / loopy_outline)",
        ),
    ),
    "gpu_cuda": TransformPreset(
        name="gpu_cuda",
        description=(
            "Checked CUDA GPU preset: retargets to 'cuda', applies checked "
            "block/thread parallel_for tagging and optional __shared / add_prefetch "
            "staging, lazily dispatching through LoopyBackend / loopy_outline."
        ),
        target="cuda",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": (16, 16),
            "local_size": None,
            "prefetch_arrays": (),
            "certify": False,
            "verify_readback": False,
        },
        evidence_classes=("ISL-decided", "structural-checked", "Lean-proved"),
        planned_steps=(
            "retarget('cuda')",
            "parallel_for (ISL-checked CUDA block/thread grid mapping)",
            "__shared staging / add_prefetch (via lazy LoopyBackend / loopy_outline)",
        ),
    ),
    "aot_native": TransformPreset(
        name="aot_native",
        description=(
            "Checked native AOT bundle preset: composes cpu_fast checked transforms "
            "and targets loopty.aot.build_library(..., target='native') for a "
            "self-contained .so/.a + AOTArena with zero loopy or Python deps."
        ),
        target="native",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "openmp": True,
            "certify": False,
            "verify_readback": True,
            "arena_bytes": None,
            "lib_name": None,
            "output_dir": None,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "apply cpu_fast checked CPU transforms",
            "optimize_lir() (zero-loopy LIR optimization)",
            "loopty.aot.build_library(..., target='native') -> .so/.a + AOTArena",
        ),
    ),
    "aot_wasm": TransformPreset(
        name="aot_wasm",
        description=(
            "Checked WebAssembly AOT bundle preset: composes single-threaded "
            "cpu_fast checked transforms (openmp=False) and targets "
            "loopty.aot.build_library(..., target='wasm') for .wasm/.wat + AOTArena."
        ),
        target="wasm",
        supported_inputs=("Schedule", "LIRSchedule"),
        default_overrides={
            "tile_size": None,
            "openmp": False,
            "certify": False,
            "verify_readback": True,
            "arena_bytes": None,
            "lib_name": None,
            "output_dir": None,
        },
        evidence_classes=(
            "ISL-decided",
            "structural-checked",
            "readback-checked",
            "Lean-proved",
        ),
        planned_steps=(
            "apply single-threaded cpu_fast checked transforms (openmp=False)",
            "optimize_lir() (zero-loopy LIR optimization)",
            "loopty.aot.build_library(..., target='wasm') -> .wasm/.wat + AOTArena",
        ),
    ),
}


def list_presets() -> tuple[str, ...]:
    """Return the canonical tuple of registered checked transform preset names."""
    return PRESET_NAMES


def get_preset(name: str | TransformPreset) -> TransformPreset:
    """Resolve a preset by name (or return an existing :class:`TransformPreset`)."""
    if isinstance(name, TransformPreset):
        return name
    if not isinstance(name, str):
        raise TypeError(
            f"preset must be a string or TransformPreset, got {type(name).__name__}"
        )
    key = name.strip()
    preset = _PRESETS.get(key)
    if preset is None:
        avail = ", ".join(PRESET_NAMES)
        raise ValueError(
            f"Unknown transform preset {name!r}; available presets: {avail}"
        )
    return preset
