# SPDX-License-Identifier: MIT
"""Soundness-gated ``Schedule -> LIR`` lowering routed through ``LIRTarget``.

Connects Loopty's checked polyhedral :class:`~loopty.schedule.Schedule`
representation to the structured :class:`~loopty.ir.lir.LIRKernel` dialect via
``loopy -> LIRTarget`` (:func:`~loopty.backends.lir_target.compose.lower_loopy_to_lir`)
followed by :func:`~loopty.ir.lir.optimize_lir`, while enforcing the exact same
S2 soundness gates (:func:`~loopty.verify.decided.check_basis`,
:func:`~loopty.verify.proof_gate.proof_gate`, ``strict_soundness`` / ``waive``)
and optional L2 Lean certification (:meth:`Schedule.certify`).

Pure :class:`~loopty.ir.lir.LIRKernel`, :class:`~loopty.ir.term.Term`, and
:class:`LIRScheduleSpec` inputs lower with **zero** ``loopy`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    LIRKernel,
    lower_term_to_lir,
    lower_transformed_term_to_lir,
    optimize_lir,
    verify_lir,
)

if TYPE_CHECKING:
    from loopty.ir.term import Term

__all__ = [
    "LIRScheduleSpec",
    "build_schedule_aot",
    "compile_lir_backed_schedule",
    "lower_schedule_to_lir",
    "resolve_origin_schedule",
]


@dataclass(frozen=True)
class LIRScheduleSpec:
    """Zero-``loopy`` polyhedral schedule snapshot for :func:`lower_schedule_to_lir`.

    Holds a lightweight polyhedral snapshot for zero-``loopy`` subprocesses and
    standalone AOT specs that never construct a ``loopy``-backed ``Schedule``.
    """

    term: Term
    layout_coords: Mapping[str, tuple[str, ...]]
    order: tuple[str, ...]
    domains: Mapping[str, Any]
    reindex: Any | None = None
    origin_stmt_ids: tuple[str, ...] | None = None
    origin_coords: Mapping[str, tuple[str, ...]] | None = None
    ordered_stmt_ids: tuple[str, ...] | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    windows: Mapping[str, Any] = field(default_factory=dict)
    gone: frozenset[str] = frozenset()
    sums: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    reduction_splits: tuple[tuple[str, str, str, int], ...] = ()
    _assumptions: tuple[Any, ...] = ()
    _waivers: Mapping[str, str] = field(default_factory=dict)
    _strict_soundness: bool | None = None


def _check_schedule_soundness(
    schedule: Any,
    *,
    checked_by_calls: bool,
    strict_soundness: bool | None,
    minimum_proof: str | None,
    certify: bool,
) -> bool:
    """Enforce S2 ``check_basis``, ``proof_gate``, and optional L2 ``certify()``.

    Returns ``True`` iff ``certify=True`` and Lean actually executed and
    certified at least one transformation step.
    """
    from loopty.verify.decided import check_basis, known_facts, refuse_refuted_basis

    basis = check_basis(
        schedule,
        checked_by_calls=checked_by_calls,
        strict_soundness=strict_soundness,
    )
    from lanky.ledger import Status

    refuse_refuted_basis(basis, context="LIR lowering")

    if hasattr(schedule, "facts") and callable(schedule.facts):
        from loopty.ir.term import Term
        from loopty.verify.proof_gate import proof_gate

        raw_traced = getattr(schedule, "_traced", None)
        traced = (
            raw_traced
            if isinstance(raw_traced, Term)
            else getattr(schedule, "term", None)
        )
        assumed = tuple(getattr(schedule, "_assumptions", ()) or ())
        baseline = (
            list(known_facts(traced, assumed)) if isinstance(traced, Term) else []
        )
        # Explicit Schedule.assume(...) size preconditions are checked at runtime
        # on every compiled call; include them in baseline so proof_gate does not
        # confuse them with unproved rewrite/derivation assumptions.
        baseline.extend(
            f
            for f in schedule.facts()
            if getattr(f, "kind", None) == "assumption"
            and getattr(f, "status", None) is Status.ASSUMED
        )
        reason, weakest, _facts = proof_gate(
            schedule, baseline, minimum=minimum_proof
        )
        if reason is not None:
            name = getattr(getattr(schedule, "term", None), "name", repr(schedule))
            raise ValueError(
                f"proof_gate refused LIR lowering for {name!r} "
                f"(weakest={weakest}): {reason}"
            )

    lean_proved = False
    if certify:
        from loopty.schedule.certificate.certify import lean_proved_certificate

        if not hasattr(schedule, "certify") or not callable(schedule.certify):
            raise TypeError(
                f"certify=True requires a Schedule with .certify(); "
                f"got {type(schedule).__name__}"
            )
        cert = schedule.certify()
        is_certified = getattr(cert, "certified", None)
        if is_certified is None:
            is_certified = bool(cert)
        if not is_certified:
            steps = getattr(cert, "steps", ())
            uncertified = [
                st for st in steps if not getattr(st, "certified", False)
            ]
            details = "; ".join(str(st) for st in uncertified) or str(cert)
            raise RuntimeError(
                f"L2 Lean certification did not certify every step: {details}"
            )
        lean_proved = lean_proved_certificate(cert)
    return lean_proved


def _lower_schedule_to_lir_with_cert(
    schedule: Any,
    *,
    check_soundness: bool = True,
    checked_by_calls: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    certify: bool = False,
) -> tuple[LIRKernel, bool]:
    """Lower ``schedule`` to :class:`LIRKernel` and report if Lean proved >= 1 step."""
    if isinstance(schedule, LIRKernel):
        errors = verify_lir(schedule)
        if errors:
            from loopty.backends.lir_emitters import LIRVerificationError

            raise LIRVerificationError(schedule.name, errors)
        return schedule, False

    # Unwrap unified LIR-backed Schedule (non-polyhedral @kernel(non_polyhedral=True)).
    lir_sched = getattr(schedule, "_lir_schedule", None)
    if lir_sched is not None and isinstance(
        getattr(lir_sched, "kernel", None), LIRKernel
    ):
        lir_kernel = lir_sched.kernel
        errors = verify_lir(lir_kernel)
        if errors:
            from loopty.backends.lir_emitters import LIRVerificationError

            raise LIRVerificationError(lir_kernel.name, errors)
        return lir_kernel, False

    lean_proved = False
    if check_soundness:
        lean_proved = _check_schedule_soundness(
            schedule,
            checked_by_calls=checked_by_calls,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
        )

    if isinstance(schedule, LIRScheduleSpec):
        lir_kernel = lower_transformed_term_to_lir(
            schedule.term,
            layout_coords=schedule.layout_coords,
            order=schedule.order,
            domains=schedule.domains,
            reindex=schedule.reindex,
            origin_stmt_ids=schedule.origin_stmt_ids,
            origin_coords=schedule.origin_coords,
            ordered_stmt_ids=schedule.ordered_stmt_ids,
            tags=schedule.tags,
            windows=schedule.windows,
            gone=schedule.gone,
            sums=schedule.sums,
            reduction_splits=schedule.reduction_splits,
        )
    elif (
        hasattr(schedule, "_term")
        and hasattr(schedule, "_layout")
        and hasattr(schedule, "_order")
        and hasattr(schedule, "_domains")
    ):
        try:
            from loopty.backends.lir_target.compose import lower_loopy_to_lir

            lir_kernel = lower_loopy_to_lir(schedule, verify=True)
            lir_kernel = optimize_lir(lir_kernel)
        except ModuleNotFoundError as exc:
            if exc.name and (exc.name == "loopy" or exc.name.startswith("loopy.")):
                layout = schedule._layout
                origin_layout = getattr(schedule, "_origin_layout", None)
                lir_kernel = lower_transformed_term_to_lir(
                    schedule._term,
                    layout_coords=layout.coords,
                    order=schedule._order,
                    domains=schedule._domains,
                    reindex=getattr(schedule, "_reindex", None),
                    origin_stmt_ids=(
                        origin_layout.stmt_ids
                        if origin_layout is not None
                        else layout.stmt_ids
                    ),
                    origin_coords=(
                        origin_layout.coords
                        if origin_layout is not None
                        else layout.coords
                    ),
                    ordered_stmt_ids=layout.ordered_stmt_ids,
                    tags=getattr(schedule, "_tags", {}),
                    windows=getattr(schedule, "_windows", {}),
                    gone=getattr(schedule, "_gone", ()),
                    sums=getattr(schedule, "_sums", {}),
                )
            else:
                raise
    elif hasattr(schedule, "term"):
        lir_kernel = lower_term_to_lir(schedule.term)
    else:
        from loopty.ir.term import Term

        if isinstance(schedule, Term):
            lir_kernel = lower_term_to_lir(schedule)
        else:
            raise TypeError(
                "lower_schedule_to_lir expects a Schedule, LIRScheduleSpec, "
                f"LIRKernel, @kernel, or Term; got {type(schedule).__name__}"
            )

    from dataclasses import replace

    from loopty.ir.lir._c_ident import sanitize_c_kernel_name

    safe_name = sanitize_c_kernel_name(lir_kernel.name)
    if safe_name != lir_kernel.name:
        lir_kernel = replace(lir_kernel, name=safe_name)

    errors = verify_lir(lir_kernel)
    if errors:
        from loopty.backends.lir_emitters import LIRVerificationError

        raise LIRVerificationError(lir_kernel.name, errors)
    return lir_kernel, lean_proved


def lower_schedule_to_lir(
    schedule: Any,
    *,
    check_soundness: bool = True,
    checked_by_calls: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    certify: bool = False,
) -> LIRKernel:
    """Lower a checked :class:`~loopty.schedule.Schedule` to :class:`LIRKernel`.

    Routes transformed polyhedral :class:`~loopty.schedule.Schedule` objects
    directly through ``loopy -> LIRTarget``
    (:func:`~loopty.backends.lir_target.compose.lower_loopy_to_lir`) so
    ``substitute``, ``fuse(..., shift=...)``, ``split``, ``tile``,
    ``interchange``, ``reorder``, ``skew``, ``window``/``contract``,
    ``expand_reduction``, and ``tile_sums`` all receive exact ISL domain
    guards, followed by :func:`~loopty.ir.lir.optimize_lir`.

    Enforces the exact same soundness gates as the ``loopy`` backend:

    1. S2 :func:`~loopty.verify.decided.check_basis` (honoring ``strict_soundness``,
       ``Schedule.waive()``, and ambient ``waive()``).
    2. :func:`~loopty.verify.proof_gate.proof_gate` (rejecting any refuted fact
       or insufficient rewrite/derivation evidence).
    3. Optional L2 :meth:`~loopty.schedule.Schedule.certify` all-size Lean 4
       ``omega`` check when ``certify=True``.
    4. Structural LIR verification via :func:`~loopty.ir.lir.verify_lir`.
    """
    lir_kernel, _lean_proved = _lower_schedule_to_lir_with_cert(
        schedule,
        check_soundness=check_soundness,
        checked_by_calls=checked_by_calls,
        strict_soundness=strict_soundness,
        minimum_proof=minimum_proof,
        certify=certify,
    )
    return lir_kernel


def resolve_origin_schedule(
    sched: Any,
    *,
    strict_soundness: bool | None = None,
) -> Any | None:
    """Return the originating polyhedral ``Schedule`` with merged waivers/strictness."""
    origin = getattr(sched, "_origin_schedule", None)
    if origin is None:
        return None
    eff_strict = strict_soundness
    if eff_strict is None:
        eff_strict = getattr(sched, "_strict_soundness", None)
    if eff_strict is None:
        eff_strict = getattr(origin, "_strict_soundness", None)
    own_waivers = getattr(sched, "_waivers", None) or {}
    origin_waivers = getattr(origin, "_waivers", None) or {}
    merged_waivers = {**origin_waivers, **own_waivers}
    if (
        merged_waivers == dict(origin_waivers)
        and getattr(origin, "_strict_soundness", None) == eff_strict
    ):
        return origin
    cloned = origin._clone()
    cloned._waivers = merged_waivers
    cloned._strict_soundness = eff_strict
    return cloned


def build_schedule_aot(
    sched: Any,
    *,
    kernel_name: str,
    target: str | None,
    hints: Mapping[str, Any],
    overrides: Mapping[str, Any],
    openmp: bool,
    native: bool | None,
    opt_level: int,
    extra_flags: Any,
    explicit_cc: str | None,
    verify_readback: Any,
    certify: bool,
    strict_soundness: bool | None,
    minimum_proof: str | None = None,
) -> Any:
    """Shared AOT library builder for plain and LIR-backed ``Schedule.compile()``."""
    import tempfile
    from pathlib import Path

    from loopty.backends.aot import AOTKernelSpec, build_library

    aot_target = hints.get("aot_target") or (
        "wasm" if target == "aot_wasm" else "native"
    )
    builder_target = "wasm" if aot_target == "wasm" else "c"
    lib_name = overrides.get("lib_name") or hints.get("lib_name") or kernel_name
    out_dir = overrides.get("output_dir") or hints.get("output_dir")
    if out_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix=f"loopty_aot_{lib_name}_"))
    arena_bytes = (
        overrides.get("arena_bytes")
        if "arena_bytes" in overrides
        else hints.get("arena_bytes")
    )
    ext_mods = overrides.get("external_modules") or hints.get("external_modules") or ()
    spec = AOTKernelSpec(
        source=sched,
        name=kernel_name,
        strict_soundness=strict_soundness,
        minimum_proof=minimum_proof,
        certify=certify,
        verify_readback=verify_readback,
    )
    build_kw: dict[str, Any] = {
        "name": lib_name,
        "target": builder_target,
        "openmp": False if builder_target == "wasm" else openmp,
        "march_native": True if native is None else bool(native),
        "opt_level": opt_level,
        "extra_flags": extra_flags,
        "explicit_cc": explicit_cc,
        "verify_readback": verify_readback,
        "certify": certify,
        "strict_soundness": strict_soundness,
        "minimum_proof": minimum_proof,
    }
    if arena_bytes is not None:
        build_kw["arena_bytes"] = int(arena_bytes)
    if ext_mods:
        build_kw["external_modules"] = ext_mods
    return build_library([spec], out_dir, **build_kw)


def compile_lir_backed_schedule(
    sched: Any,
    *,
    target: str | None = None,
    preset: Any = None,
    cache: bool = True,
    backend: str | None = None,
    openmp: bool | None = None,
    native: bool | None = True,
    opt_level: int = 3,
    extra_flags: Any = (),
    explicit_cc: str | None = None,
    certify: bool = False,
    verify_readback: Any = None,
    static_inputs: Any = (),
    checking_once: Any = (),
    auto_check_once: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    diagnostics: Any = None,
    preset_overrides: Mapping[str, Any] = (),  # type: ignore[assignment]
) -> Any:
    """Compile an LIR-backed ``Schedule`` while enforcing full soundness & evidence."""
    overrides = dict(preset_overrides) if preset_overrides else {}
    eff_target = target or "c"
    if eff_target not in ("c", "native", "aot_native", "aot_wasm"):
        raise ValueError(
            f"compile(target={eff_target!r}): expected 'c', 'aot_native', or 'aot_wasm'"
        )

    from loopty.backends.fast_math import refuse_fast_math_flags
    from loopty.verify.tolerance_claim import check_claim

    check_claim(sched)
    lir_sched = sched._lir_schedule
    refuse_fast_math_flags([(sched, lir_sched.kernel.name)], extra_flags)
    eff_preset = preset
    if eff_target in ("aot_native", "aot_wasm") and eff_preset is None:
        eff_preset = eff_target
    if eff_preset is not None:
        ov = dict(overrides)
        if openmp is not None:
            ov["openmp"] = openmp
        if certify:
            ov["certify"] = True
        if verify_readback is not None:
            ov["verify_readback"] = verify_readback
        if strict_soundness is not None:
            ov["strict_soundness"] = strict_soundness
        lir_sched = lir_sched.apply_preset(eff_preset, **ov)
        sched = sched._wrap_lir_schedule(lir_sched)

    preset_report = getattr(lir_sched, "preset", None) or getattr(
        sched, "_preset_report", None
    )
    hints = (
        dict(preset_report.compile_hints)
        if preset_report is not None and hasattr(preset_report, "compile_hints")
        else {}
    )
    eff_backend = backend or hints.get("backend")
    if eff_backend not in (None, "lir", "loopy", "aot"):
        raise ValueError(
            f"compile(backend={eff_backend!r}): expected 'lir', 'loopy', 'aot', or None"
        )
    if eff_backend == "loopy":
        raise ValueError(
            "compile(backend='loopy') cannot compile a schedule lowered to LIR; "
            "use backend='lir' or backend=None"
        )

    eff_openmp = (
        bool(openmp) if openmp is not None else bool(hints.get("openmp", False))
    )
    eff_certify = bool(certify or hints.get("certify", False))
    eff_readback: Any = (
        verify_readback
        if verify_readback is not None
        else (
            hints.get("verify_readback", False) if preset_report is not None else False
        )
    )
    origin_sched = resolve_origin_schedule(sched, strict_soundness=strict_soundness)
    eff_strict = (
        strict_soundness
        if strict_soundness is not None
        else hints.get(
            "strict_soundness",
            getattr(sched, "_strict_soundness", None)
            if getattr(sched, "_strict_soundness", None) is not None
            else getattr(origin_sched, "_strict_soundness", None),
        )
    )

    if eff_backend == "aot" or eff_target in ("aot_native", "aot_wasm"):
        return build_schedule_aot(
            sched,
            kernel_name=lir_sched.kernel.name,
            target=eff_target,
            hints=hints,
            overrides=overrides,
            openmp=eff_openmp,
            native=native,
            opt_level=opt_level,
            extra_flags=extra_flags,
            explicit_cc=explicit_cc,
            verify_readback=eff_readback,
            certify=eff_certify,
            strict_soundness=eff_strict,
            minimum_proof=minimum_proof,
        )

    from loopty.backends.c_cache import compile_lir_c_cached
    from loopty.backends.verdict.gather import remember

    built = compile_lir_c_cached(
        sched,
        cache=cache,
        openmp=eff_openmp,
        native=True if native is None else bool(native),
        opt_level=opt_level,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        optimize=False,
        check_soundness=True,
        strict_soundness=eff_strict,
        minimum_proof=minimum_proof,
        certify=eff_certify,
        verify_readback=eff_readback,
        static_inputs=static_inputs,
        checking_once=checking_once,
        auto_check_once=auto_check_once,
        preset_record=preset_report,
        diagnostics=diagnostics,
    )
    return remember(built, sched)
