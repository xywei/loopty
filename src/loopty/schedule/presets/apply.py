# SPDX-License-Identifier: MIT
"""Unified ``apply_preset`` entry point for ``Schedule`` and ``LIRSchedule``."""

from __future__ import annotations

from typing import Any

from .lir_passes import _apply_cpu_ragged_csr_lir, _apply_generic_lir_preset
from .registry import PresetReport, PresetStepRecord, TransformPreset, get_preset
from .schedule_passes import (
    _apply_cpu_fast_schedule,
    _apply_cpu_recurrence_schedule,
    _apply_cpu_tensor_sweep_schedule,
    _apply_gpu_schedule,
    _attach_preset_report,
    _is_lir_schedule,
    _is_schedule,
)


def apply_preset(
    target: Any,
    preset: str | TransformPreset,
    **overrides: Any,
) -> Any:
    """Apply a checked :class:`TransformPreset` to a ``Schedule`` or ``LIRSchedule``.

    Also accepts a ``@kernel`` (automatically wrapped in :class:`Schedule`) or
    an :class:`~loopty.ir.lir.LIRKernel` (automatically wrapped in
    :class:`~loopty.ir.lir_schedule.LIRSchedule`).

    Returns the transformed ``Schedule`` or ``LIRSchedule`` with an immutable
    :class:`PresetReport` attached (accessible via ``.preset`` and ``.explain()``).
    """
    spec = get_preset(preset)
    if overrides:
        from loopty.schedule.helpers import _KNOWN_PRESET_OVERRIDE_KEYS

        allowed_ov = _KNOWN_PRESET_OVERRIDE_KEYS | set(spec.default_overrides)
        unknown_ov = sorted(k for k in overrides if k not in allowed_ov)
        if unknown_ov:
            raise TypeError(
                f"apply_preset({spec.name!r}) got unexpected override(s): "
                f"{', '.join(repr(k) for k in unknown_ov)}"
            )
    opts: dict[str, Any] = {**dict(spec.default_overrides), **overrides}
    steps: list[PresetStepRecord] = []

    # Normalize raw @kernel -> Schedule or raw LIRKernel -> LIRSchedule.
    if not _is_schedule(target) and not _is_lir_schedule(target):
        from loopty.ir.lir import LIRKernel

        if isinstance(target, LIRKernel):
            from loopty.ir.lir_schedule import LIRSchedule

            target = LIRSchedule(target)
        elif hasattr(target, "term") and callable(target):
            from loopty.schedule.schedule import Schedule

            init_target = (
                spec.target if spec.target in ("c", "opencl", "cuda", "wasm") else "c"
            )
            target = Schedule(
                target,
                target=init_target,
                strict_soundness=opts.get("strict_soundness"),
            )
        else:
            raise TypeError(
                "apply_preset() expects a Schedule, LIRSchedule, @kernel, or "
                f"LIRKernel; got {type(target).__name__}"
            )

    compile_hints: dict[str, Any] = {
        "preset": spec.name,
        "openmp": bool(opts.get("openmp", spec.target != "wasm")),
        "certify": bool(opts.get("certify", False)),
        "verify_readback": opts.get("verify_readback", True),
        "optimize_lir": True,
    }
    if opts.get("strict_soundness") is not None:
        compile_hints["strict_soundness"] = bool(opts["strict_soundness"])

    if _is_lir_schedule(target):
        if spec.name == "cpu_ragged_csr":
            out = _apply_cpu_ragged_csr_lir(target, opts, steps)
            compile_hints["backend"] = "lir"
        elif spec.name in ("cpu_fast", "cpu_tensor_sweep", "cpu_recurrence"):
            out = _apply_generic_lir_preset(target, spec.name, opts, steps)
            compile_hints["backend"] = "lir"
        elif spec.name == "aot_native":
            out = _apply_generic_lir_preset(target, "cpu_fast", opts, steps)
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "native",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        elif spec.name == "aot_wasm":
            compile_hints["openmp"] = False
            out = _apply_generic_lir_preset(
                target, "cpu_fast", opts, steps, force_openmp=False
            )
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "wasm",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        elif spec.name in ("gpu_opencl", "gpu_cuda"):
            gpu_tgt = "opencl" if spec.name == "gpu_opencl" else "cuda"
            out = target
            compile_hints.update(
                {
                    "backend": "loopy",
                    "target": gpu_tgt,
                    "openmp": False,
                    "verify_readback": False,
                    "local_size": opts.get("local_size") or opts.get("tile_size"),
                    "prefetch_arrays": tuple(opts.get("prefetch_arrays") or ()),
                }
            )
            steps.append(
                PresetStepRecord(
                    step=f"gpu_outline_target({gpu_tgt!r})",
                    status="hint",
                    evidence="structural-checked",
                    details=(
                        "lazily specializes affine regions via LoopyBackend / "
                        "loopy_outline on compile"
                    ),
                )
            )
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported preset {spec.name!r}")
    else:
        # Schedule path (affine schedules lower through `loopy` with disk-cached C99).
        if spec.name == "cpu_fast":
            out = _apply_cpu_fast_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name == "cpu_ragged_csr":
            # On a Schedule, apply checked inner split/SIMD + outer parallel.
            out = _apply_cpu_fast_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name == "cpu_tensor_sweep":
            out = _apply_cpu_tensor_sweep_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name == "cpu_recurrence":
            out = _apply_cpu_recurrence_schedule(target, opts, steps)
            compile_hints["backend"] = "loopy"
        elif spec.name in ("gpu_opencl", "gpu_cuda"):
            gpu_tgt = "opencl" if spec.name == "gpu_opencl" else "cuda"
            out = _apply_gpu_schedule(target, gpu_tgt, opts, steps)
            compile_hints.update(
                {
                    "backend": "loopy",
                    "target": gpu_tgt,
                    "openmp": False,
                    "verify_readback": False,
                    "local_size": opts.get("local_size") or opts.get("tile_size"),
                    "prefetch_arrays": tuple(opts.get("prefetch_arrays") or ()),
                }
            )
        elif spec.name == "aot_native":
            out = _apply_cpu_fast_schedule(target, opts, steps)
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "native",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        elif spec.name == "aot_wasm":
            compile_hints["openmp"] = False
            out = _apply_cpu_fast_schedule(target, opts, steps, force_openmp=False)
            compile_hints.update(
                {
                    "backend": "aot",
                    "aot_target": "wasm",
                    "lib_name": opts.get("lib_name"),
                    "output_dir": opts.get("output_dir"),
                    "arena_bytes": opts.get("arena_bytes"),
                    "external_modules": tuple(opts.get("external_modules") or ()),
                }
            )
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported preset {spec.name!r}")

    report = PresetReport(
        preset=spec.name,
        target=spec.target,
        overrides=opts,
        steps=tuple(steps),
        compile_hints=compile_hints,
    )
    return _attach_preset_report(out, report)
