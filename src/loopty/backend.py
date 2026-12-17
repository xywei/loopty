"""Internal loopy operations, with explicit requests and support limits.

Schedule owns the source obligations. This adapter owns storage realization;
additional operations can accept their own request types without exposing
backend-specific constructors to the user. Capability absence is different
from a failed check: failures never select a weaker implementation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as p

from loopty import window as win
from loopty.named import as_isl_set


@dataclass(frozen=True)
class WindowRequest:
    """An already checked source window to realize on the supported backend."""

    kernel: Any
    array: str
    removed: tuple[str, ...]
    placement: win.Placement
    extents: tuple[Any, ...]
    private: bool
    target: str
    registers: bool | None
    producers: tuple[str, ...]
    shown: Mapping[str, str]
    strides: frozenset[str]
    nest: tuple[str, ...]
    description: str
    scratchpad: bool = False


@dataclass(frozen=True)
class StorageResult:
    kernel: Any
    reason: str | None = None
    evidence: Any = None
    evidence_limit: str | None = None


def bounded_extents(
    assumptions: Any, extents: Sequence[Any]
) -> tuple[int, ...] | None:
    """Resolve finite constant upper bounds for ``extents`` under ``assumptions``."""
    from loopty.flow import NonAffine, expr_text, free_names

    assumed = as_isl_set(assumptions)
    shape: list[int] = []
    for extent in extents:
        if isinstance(extent, int):
            # OpenCL C has no zero-sized array, including an always-empty row.
            shape.append(max(1, extent))
            continue
        if isinstance(extent, p.Variable):
            axis = assumed.find_dim_by_name(isl.dim_type.param, extent.name)
            if axis < 0:
                return None
            values = assumed.move_dims(isl.dim_type.set, 0, isl.dim_type.param, axis, 1)
            largest = values.dim_max_val(0)
            if not largest.is_int():
                return None
            shape.append(max(1, int(largest.to_python())))
            continue
        try:
            text = expr_text(extent, None, None)
        except (NonAffine, TypeError, ValueError):
            return None
        params = sorted(free_names(text))
        if not params or any(
            assumed.find_dim_by_name(isl.dim_type.param, name) < 0 for name in params
        ):
            return None
        head = f"[{', '.join(params)}] -> "
        bound_set = isl.Set(f"{head}{{ [v_] : v_ = {text} }}")
        bound_set = bound_set.align_params(assumed.get_space())
        bound_set = bound_set.intersect_params(
            assumed.align_params(bound_set.get_space())
        )
        largest = bound_set.dim_max_val(0)
        if not largest.is_int():
            return None
        shape.append(max(1, int(largest.to_python())))
    return tuple(shape)


def _bounded_shape(request: WindowRequest) -> tuple[int, ...] | None:
    """OpenCL private and local arrays need a constant allocation bound."""
    return bounded_extents(
        request.kernel.default_entrypoint.assumptions, request.extents
    )


def lower_window(request: WindowRequest) -> StorageResult:
    """Realize a window using the existing released-loopy implementation.

    Preserve automatic register selection and target buildability reporting.
    No optional compute import or version-dependent default dispatch occurs.
    """
    entry = request.kernel.default_entrypoint
    name = win.window_name(request.array, set(entry.all_variable_names()))
    space = (
        lp.AddressSpace.GLOBAL
        if request.target == "opencl" and not request.private
        else lp.AddressSpace.PRIVATE
    )
    if request.scratchpad:
        if request.target != "opencl" or request.private or request.registers:
            raise ValueError("invalid scratchpad address space or owner")
        space = lp.AddressSpace.LOCAL
    shape = request.extents
    if request.target == "opencl" and (request.private or request.scratchpad):
        shape = _bounded_shape(request)
        if shape is None:
            return StorageResult(
                None,
                f"{request.description}: OpenCL "
                f"{'local' if request.scratchpad else 'private'} storage needs a "
                "finite constant bound per symbolic extent; "
                "use a checked size assumption",
            )
    register = None
    if request.registers or (
        request.registers is None
        and request.target == "opencl"
        and not request.scratchpad
    ):
        plan = win.register_plan(
            request.kernel,
            request.array,
            request.producers,
            request.placement,
            request.removed,
            request.shown,
        )
        if not isinstance(plan, str) and plan[0] in request.strides:
            plan = (
                f"the loop {plan[0]} steps over a lattice, and a shift "
                "register shifts once per step of a loop over every value"
            )
        if isinstance(plan, str):
            if request.registers:
                raise ValueError(f"{request.description}: {plan}")
        else:
            register = plan
    outer = (
        request.nest[: request.nest.index(register[0])]
        if register is not None and register[0] in request.nest
        else ()
    )
    kernel, reason = win.windowed_kernel(
        request.kernel,
        request.array,
        request.removed,
        request.placement,
        shape,
        name,
        space,
        register,
        outer,
    )
    if reason is not None:
        return StorageResult(kernel, reason)
    if register is not None:
        return StorageResult(
            kernel,
            evidence_limit="register-shift correspondence is not checked",
        )
    from loopty.backend_evidence import check_modulo_window

    evidence = check_modulo_window(request, kernel, name, space)
    return StorageResult(kernel, evidence=evidence)
