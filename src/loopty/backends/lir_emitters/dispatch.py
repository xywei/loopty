# SPDX-License-Identifier: MIT
"""Capability-gated target dispatcher and :class:`LIRTargetAdapter`.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from loopty.backends.lir_emitters.common import (
    LIRCapabilityError,
    _require_valid_lir,
    analyze_kernel_features,
    validate_target_compatibility,
)
from loopty.backends.lir_emitters.cuda import emit_cuda
from loopty.backends.lir_emitters.opencl import emit_opencl
from loopty.backends.lir_emitters.wasm_c import emit_wasm_c
from loopty.backends.lir_emitters.wasm_wat import emit_wasm_wat
from loopty.backends.protocol import (
    DEFAULT_REGISTRY,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.lir import LIRKernel, emit_c

# ---------------------------------------------------------------------------
# 5. Capability-Gated Dispatcher & Backend Protocol Adapter
# ---------------------------------------------------------------------------


def emit_for_target(
    kernel: LIRKernel,
    target: str,
    *,
    registry: BackendRegistry | None = None,
    caps: TargetCaps | None = None,
    emitters: Mapping[str, Callable[..., str]] | None = None,
    **kwargs: Any,
) -> str:
    """Validate ``kernel`` against target :class:`TargetCaps` and emit source.

    Resolves ``target`` (canonical name, alias, or parameterized spec like
    ``"cuda:sm_90a"`` or ``"wasm_simd128"``) through ``registry`` (defaults to
    :data:`~loopty.backends.protocol.DEFAULT_REGISTRY`), verifies LIR invariants
    and capability compatibility, and dispatches to the matching zero-``loopy``
    emitter.
    """
    _require_valid_lir(kernel)

    reg = DEFAULT_REGISTRY if registry is None else registry
    resolved_caps = reg.caps(target) if caps is None else caps

    features = analyze_kernel_features(kernel)
    incompat = validate_target_compatibility(
        kernel, resolved_caps, features=features
    )
    if incompat:
        raise LIRCapabilityError(kernel.name, resolved_caps.name, incompat)

    canonical = resolved_caps.name.strip().lower()
    if emitters is not None and canonical in emitters:
        return emitters[canonical](kernel, **kwargs)

    if canonical in ("c", "c-source"):
        return emit_c(
            kernel,
            openmp=bool(kwargs.get("openmp", True)),
            simd=bool(kwargs.get("simd", True)),
            unroll_pragmas=bool(kwargs.get("unroll_pragmas", True)),
            restrict=bool(kwargs.get("restrict", True)),
            callees=kwargs.get("callees", ()),
            emit_callee_defs=bool(kwargs.get("emit_callee_defs", False)),
        )
    if canonical == "opencl":
        return emit_opencl(
            kernel, map_parallel=bool(kwargs.get("map_parallel", True))
        )
    if canonical == "cuda":
        return emit_cuda(
            kernel, map_parallel=bool(kwargs.get("map_parallel", True))
        )
    if canonical == "wasm":
        fmt = kwargs.get("format", "c")
        if fmt == "wat":
            return emit_wasm_wat(kernel)
        if fmt == "c":
            return emit_wasm_c(
                kernel, simd128=bool(kwargs.get("simd128", True))
            )
        raise ValueError(
            f"Unsupported WASM emission format {fmt!r}; expected 'c' or 'wat'"
        )

    raise NotImplementedError(
        f"no LIR emitter registered for target {resolved_caps.name!r}"
    )


#: Convenience alias for :func:`emit_for_target`.
emit_target = emit_for_target


class LIRTargetAdapter:
    """Lightweight :class:`~loopty.backends.protocol.Backend` for zero-``loopy`` LIR.

    Wraps a target name (resolved via :class:`BackendRegistry`) or an explicit
    :class:`TargetCaps` and provides direct ``LIRKernel`` (or ``Term``-bearing
    object) source emission without importing ``loopy``.
    """

    __slots__ = ("_caps", "_emit_kwargs", "_registry")

    def __init__(
        self,
        target_or_caps: str | TargetCaps,
        *,
        registry: BackendRegistry | None = None,
        **emit_kwargs: Any,
    ) -> None:
        self._registry = DEFAULT_REGISTRY if registry is None else registry
        if isinstance(target_or_caps, TargetCaps):
            self._caps = target_or_caps
        else:
            self._caps = self._registry.caps(target_or_caps)
        self._emit_kwargs = dict(emit_kwargs)

    @property
    def name(self) -> str:
        return self._caps.name

    @property
    def caps(self) -> TargetCaps:
        return self._caps

    def is_available(self) -> tuple[bool, str]:
        return (
            True,
            f"zero-loopy LIR source emitter available for {self._caps.name!r}",
        )

    def emit(self, kernel: LIRKernel, **kwargs: Any) -> str:
        """Emit target source code for ``kernel`` gated by ``self.caps``."""
        merged = {**self._emit_kwargs, **kwargs}
        return emit_for_target(
            kernel,
            self._caps.name,
            registry=self._registry,
            caps=self._caps,
            **merged,
        )

    def compile_schedule(
        self, schedule: Any, *args: Any, **kwargs: Any
    ) -> str:
        """Emit source for an ``LIRKernel``, ``Schedule``, or ``Term`` object."""
        if isinstance(schedule, LIRKernel):
            lir_kernel = schedule
        elif hasattr(schedule, "term") or hasattr(schedule, "_term"):
            from loopty.backends.lir_lower import lower_schedule_to_lir

            strict_soundness = kwargs.pop("strict_soundness", None)
            minimum_proof = kwargs.pop("minimum_proof", None)
            certify = bool(kwargs.pop("certify", False))
            lir_kernel = lower_schedule_to_lir(
                schedule,
                checked_by_calls=False,
                strict_soundness=strict_soundness,
                minimum_proof=minimum_proof,
                certify=certify,
            )
        else:
            raise TypeError(
                "LIRTargetAdapter.compile_schedule expects an LIRKernel, Schedule, "
                "LIRScheduleSpec, or an object with a .term attribute; "
                f"got {type(schedule).__name__}"
            )
        return self.emit(lir_kernel, **kwargs)

    def hardware_profile(self, device: Any = None) -> Any:
        return None

    def __repr__(self) -> str:
        return (
            f"LIRTargetAdapter(name={self._caps.name!r}, "
            f"kind={self._caps.kind!r})"
        )
