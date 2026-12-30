# SPDX-License-Identifier: MIT
"""Spec normalization, soundness metrics, L2 Lean certification, and L3 readback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from loopty.backends.aot.models import (
    _EXTERNAL_EVIDENCE_LABEL,
    _IDENT_RE,
    _LIR_SCALAR_TO_NUMPY,
    AOTError,
    AOTExternalCModule,
    AOTExternalFuncEvidence,
    AOTExternalModuleEvidence,
    AOTKernelEvidence,
    AOTKernelSpec,
    AOTParamSpec,
    AOTRuntimeBoundsCheck,
    AOTVerificationError,
    _sha256_text,
)
from loopty.backends.lir_emitters import (
    LIRCapabilityError,
    emit_wasm_c,
    emit_wasm_wat,
    validate_target_compatibility,
)
from loopty.backends.lir_lower import (
    LIRScheduleSpec,
    _lower_schedule_to_lir_with_cert,
)
from loopty.backends.protocol import WASM_CAPS
from loopty.ir.lir import (
    AddressSpace,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRUnary,
    LIRVar,
    emit_c,
    verify_lir,
)


def _loopty_version() -> str:
    import loopty

    return str(getattr(loopty, "__version__", "unknown"))


def _format_shape_expr(expr: LIRExpr) -> str:
    if isinstance(expr, LIRVar):
        return expr.name
    if isinstance(expr, LIRConst):
        return str(int(expr.value)) if expr.dtype.is_int else repr(expr.value)
    if isinstance(expr, LIRUnary):
        return f"({expr.op}{_format_shape_expr(expr.operand)})"
    if isinstance(expr, LIRBinary):
        return (
            f"({_format_shape_expr(expr.left)} {expr.op} "
            f"{_format_shape_expr(expr.right)})"
        )
    return str(expr)


def _param_specs_from_lir(
    kernel: LIRKernel,
    *,
    term_params: Mapping[str, Any] | None = None,
) -> tuple[AOTParamSpec, ...]:
    tparams = dict(term_params or {})
    out: list[AOTParamSpec] = []
    for p in kernel.params:
        np_dt = _LIR_SCALAR_TO_NUMPY.get(p.dtype.scalar)
        if np_dt is None:
            raise AOTError(
                f"Unsupported LIR scalar type {p.dtype.scalar!r} on parameter "
                f"{p.name!r} of kernel {kernel.name!r}"
            )
        vkind = "none"
        vbound: str | None = None
        if p.is_buffer and p.name in tparams:
            from loopty.backends.entry_check import _classify_param_value_check
            from loopty.ir.expr import render_expr

            ck, bound = _classify_param_value_check(
                p.name,
                tparams[p.name],
                wide_indices=frozenset(),
                static_inputs=frozenset(),
            )
            if ck in ("fin", "nat", "distinct"):
                vkind = ck
                if bound is not None:
                    vbound = render_expr(bound)
        out.append(
            AOTParamSpec(
                name=p.name,
                dtype=p.dtype.scalar,
                c_type=p.dtype.c_type,
                numpy_dtype=np_dt,
                is_buffer=p.is_buffer,
                readonly=bool(p.readonly or p.address_space is AddressSpace.CONSTANT),
                rank=len(p.shape),
                shape_exprs=tuple(_format_shape_expr(s) for s in p.shape),
                value_check_kind=vkind,
                value_bound_expr=vbound,
            )
        )
    return tuple(out)


def _c_signature_from_lir(kernel: LIRKernel, *, restrict: bool = True) -> str:
    from loopty.ir.lir._c_ident import build_lir_c_ident_map

    c_names = build_lir_c_ident_map(kernel)
    ret_c = "void" if kernel.return_type is None else kernel.return_type.c_type
    sig_params: list[str] = []
    for p in kernel.params:
        cname = c_names.get(p.name, p.name)
        if p.is_buffer:
            qual = (
                "const "
                if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                else ""
            )
            r_qual = "__restrict__ " if restrict else ""
            sig_params.append(f"{qual}{p.dtype.c_type} *{r_qual}{cname}")
        elif p.dtype.is_complex:
            comp_c = p.dtype.component_type.c_type
            sig_params.append(f"{comp_c} {cname}_re")
            sig_params.append(f"{comp_c} {cname}_im")
        else:
            sig_params.append(f"{p.dtype.c_type} {cname}")
    param_str = ", ".join(sig_params) if sig_params else "void"
    return f"{ret_c} {kernel.name}({param_str})"


def _normalize_kernel_specs(
    kernels: Any, *, allow_empty: bool = False
) -> tuple[AOTKernelSpec, ...]:
    if kernels is None:
        specs: list[AOTKernelSpec] = []
    elif isinstance(kernels, AOTKernelSpec):
        specs = [kernels]
    elif isinstance(kernels, Mapping):
        specs = []
        for export_name, item in kernels.items():
            if isinstance(item, AOTKernelSpec):
                specs.append(
                    AOTKernelSpec(
                        source=item.source,
                        name=item.name or str(export_name),
                        strict_soundness=item.strict_soundness,
                        minimum_proof=item.minimum_proof,
                        certify=item.certify,
                        verify_readback=item.verify_readback,
                        c_source_override=item.c_source_override,
                        description=item.description,
                    )
                )
            else:
                specs.append(AOTKernelSpec(source=item, name=str(export_name)))
    elif isinstance(kernels, Sequence) and not isinstance(kernels, str | bytes):
        specs = [
            item if isinstance(item, AOTKernelSpec) else AOTKernelSpec(source=item)
            for item in kernels
        ]
    else:
        specs = [AOTKernelSpec(source=kernels)]

    if not specs and not allow_empty:
        raise ValueError("AOT build requires at least one kernel")
    return tuple(specs)


def _normalize_external_modules(
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule,
) -> tuple[AOTExternalCModule, ...]:
    if isinstance(external_modules, AOTExternalCModule):
        mods = (external_modules,)
    else:
        mods = tuple(external_modules)
    seen_mods: set[str] = set()
    for mod in mods:
        if not isinstance(mod, AOTExternalCModule):
            raise TypeError(
                "external_modules entries must be AOTExternalCModule, "
                f"got {type(mod).__name__}"
            )
        if mod.name in seen_mods:
            raise ValueError(f"Duplicate AOTExternalCModule name {mod.name!r}")
        seen_mods.add(mod.name)
    return mods


def _format_c_include(inc: str) -> str:
    s = inc.strip()
    if s.startswith("#include"):
        return s
    if (s.startswith("<") and s.endswith(">")) or (
        s.startswith('"') and s.endswith('"')
    ):
        return f"#include {s}"
    return f"#include <{s}>"


def _normalize_link_lib(lib: str) -> str:
    s = lib.strip()
    if s.startswith("-") or "/" in s or s.endswith((".a", ".so", ".dylib", ".lib")):
        return s
    return f"-l{s}"


def _build_external_evidence(
    ext_modules: Sequence[AOTExternalCModule],
    seen_symbol_names: set[str],
) -> tuple[tuple[AOTExternalFuncEvidence, ...], tuple[AOTExternalModuleEvidence, ...]]:
    func_records: list[AOTExternalFuncEvidence] = []
    mod_records: list[AOTExternalModuleEvidence] = []
    for mod in ext_modules:
        mod_sha = mod.source_sha256
        mod_fn_names: list[str] = []
        for fn in mod.functions:
            if fn.name in seen_symbol_names:
                raise ValueError(
                    f"Duplicate exported symbol name {fn.name!r} across AOT kernels "
                    f"and external C module {mod.name!r}"
                )
            seen_symbol_names.add(fn.name)
            mod_fn_names.append(fn.name)
            func_records.append(
                AOTExternalFuncEvidence(
                    name=fn.name,
                    module_name=mod.name,
                    params=fn.to_param_specs(),
                    return_type=fn.restype,
                    c_signature=fn.c_signature(),
                    c_source_sha256=mod_sha,
                    evidence=_EXTERNAL_EVIDENCE_LABEL,
                    evidence_labels=(_EXTERNAL_EVIDENCE_LABEL,),
                    description=fn.description,
                )
            )
        mod_records.append(
            AOTExternalModuleEvidence(
                name=mod.name,
                c_source_sha256=mod_sha,
                functions=tuple(mod_fn_names),
                includes=mod.includes,
                extra_cflags=mod.extra_cflags,
                link_libs=mod.link_libs,
                evidence=_EXTERNAL_EVIDENCE_LABEL,
                description=mod.description,
            )
        )
    return tuple(func_records), tuple(mod_records)


def _rename_lir_kernel(kernel: LIRKernel, new_name: str) -> LIRKernel:
    from loopty.ir.lir._c_ident import sanitize_c_kernel_name

    if not _IDENT_RE.match(new_name):
        raise ValueError(f"Invalid C/WASM kernel identifier: {new_name!r}")
    safe_name = sanitize_c_kernel_name(new_name)
    if kernel.name == safe_name:
        return kernel
    return LIRKernel(
        name=safe_name,
        params=kernel.params,
        body=kernel.body,
        return_type=kernel.return_type,
    )


def _source_kind(source: Any) -> str:
    if isinstance(source, LIRKernel):
        return "LIRKernel"
    if isinstance(source, LIRScheduleSpec):
        return "LIRScheduleSpec"
    cls_name = type(source).__name__
    if cls_name == "Schedule":
        return "Schedule"
    if cls_name == "Term":
        return "Term"
    if hasattr(source, "term"):
        return "Kernel"
    return cls_name


# ---------------------------------------------------------------------------
# Soundness, L2 Lean Certification, and L3 Zero-Loopy C99 Readback Pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PreparedKernel:
    lir: LIRKernel
    c_source: str
    plain_c_source: str
    wasm_c_source: str | None
    wat_source: str | None
    evidence: AOTKernelEvidence
    entry_check_fn_name: str = ""
    entry_check_c: str = ""
    entry_check_wasm_c: str = ""
    bounds_check_fn_name: str = ""
    bounds_check_sig: str = ""
    bounds_check_c: str = ""
    bounds_checker: Any = None


def _collect_soundness_metrics(
    source: Any,
    *,
    strict_soundness: bool | None,
) -> tuple[bool, int, tuple[str, ...], int, int, Any]:
    """Return ``(checked, undecided, waived_ids, isl_decided, isl_refuted, basis)``."""
    if isinstance(source, LIRKernel):
        return False, 0, (), 0, 0, None

    from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX
    from loopty.verify.decided import basis_of

    _skip_tok = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
    try:
        basis = basis_of(source, checked_by_calls=False)
        undecided_cnt = len(basis.open)
        waived_ids = tuple(fact.id for fact, _reason in basis.waived)

        decided_cnt = 0
        refuted_cnt = 0
        facts_fn = getattr(source, "facts", None)
        if callable(facts_fn):
            for fact in facts_fn():
                status = getattr(fact, "status", None)
                status_val = getattr(status, "value", str(status)).lower()
                if status_val == "proved":
                    decided_cnt += 1
                elif status_val == "refuted":
                    refuted_cnt += 1
        else:
            from loopty.ir.term import Term
            from loopty.verify.decided import Outcome, known_facts

            term = (
                source if isinstance(source, Term) else getattr(source, "term", None)
            )
            if isinstance(term, Term):
                assumed = tuple(getattr(source, "_assumptions", ()) or ())
                for df in known_facts(term, assumed):
                    if df.outcome is Outcome.PROVED:
                        decided_cnt += 1
                    elif df.outcome is Outcome.REFUTED:
                        refuted_cnt += 1
    finally:
        _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok)

    return True, undecided_cnt, waived_ids, decided_cnt, refuted_cnt, basis


def _prepare_kernel(
    spec: AOTKernelSpec,
    *,
    target: str,
    openmp: bool,
    simd: bool,
    unroll_pragmas: bool,
    restrict: bool,
    simd128: bool,
    default_verify_readback: bool | Literal["strict"],
    default_certify: bool,
    default_strict_soundness: bool | None,
    default_minimum_proof: str | None,
) -> _PreparedKernel:
    eff_strict = (
        spec.strict_soundness
        if spec.strict_soundness is not None
        else default_strict_soundness
    )
    eff_min_proof = (
        spec.minimum_proof if spec.minimum_proof is not None else default_minimum_proof
    )
    eff_certify = spec.certify if spec.certify is not None else default_certify
    eff_readback = (
        spec.verify_readback
        if spec.verify_readback is not None
        else default_verify_readback
    )

    # Preserve originating polyhedral Schedule before unwrapping LIRSchedule.
    from loopty.backends.lir_lower import (
        _check_schedule_soundness,
        resolve_origin_schedule,
    )

    src_obj = spec.source
    origin_sched = resolve_origin_schedule(src_obj, strict_soundness=eff_strict)
    if getattr(src_obj, "_lir_schedule", None) is not None:
        src_obj = src_obj._lir_schedule
    callees: tuple[LIRKernel, ...] = ()
    if type(src_obj).__name__ == "LIRSchedule" and isinstance(
        src_obj.kernel, LIRKernel
    ):
        callees = tuple(getattr(src_obj, "callees", ()))
        src_for_lower: Any = src_obj.kernel
    else:
        src_for_lower = src_obj

    # 1. Soundness-gated zero-loopy lowering (S2 check_basis + ISL proof_gate +
    #    optional L2 Lean Schedule.certify() + verify_lir).
    origin_lean_proved = False
    if origin_sched is not None and isinstance(src_for_lower, LIRKernel):
        from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX

        _skip_tok = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
        try:
            origin_lean_proved = _check_schedule_soundness(
                origin_sched,
                checked_by_calls=False,
                strict_soundness=eff_strict,
                minimum_proof=eff_min_proof,
                certify=eff_certify,
            )
        finally:
            _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok)
    elif eff_certify and isinstance(src_for_lower, LIRKernel):
        raise TypeError(
            f"certify=True requires a Schedule with .certify(); "
            f"got {type(spec.source).__name__}"
        )

    lir_kernel, lir_lean_proved = _lower_schedule_to_lir_with_cert(
        src_for_lower,
        check_soundness=True,
        checked_by_calls=False,
        strict_soundness=eff_strict,
        minimum_proof=eff_min_proof,
        certify=eff_certify,
    )
    lean_proved = bool(origin_lean_proved or lir_lean_proved)
    if spec.name is not None:
        lir_kernel = _rename_lir_kernel(lir_kernel, spec.name)
        errs = verify_lir(lir_kernel)
        if errs:
            raise AOTVerificationError(
                f"Renamed LIR kernel {lir_kernel.name!r} failed verify_lir: {errs}"
            )

    soundness_src = (
        origin_sched
        if (origin_sched is not None and isinstance(src_for_lower, LIRKernel))
        else src_for_lower
    )
    (
        s2_checked,
        s2_undecided_cnt,
        s2_waived,
        isl_decided_cnt,
        isl_refuted_cnt,
        s2_basis,
    ) = _collect_soundness_metrics(soundness_src, strict_soundness=eff_strict)

    if isl_refuted_cnt != 0:
        raise AOTVerificationError(
            f"Kernel {lir_kernel.name!r} has {isl_refuted_cnt} refuted fact(s)"
        )

    # 2. Emit target source code (zero loopy).
    plain_c_source = emit_c(
        lir_kernel,
        openmp=False,
        simd=False,
        unroll_pragmas=False,
        restrict=restrict,
        callees=callees,
        emit_callee_defs=bool(callees),
    )
    if spec.c_source_override is not None:
        emitted_c = spec.c_source_override
    else:
        emitted_c = emit_c(
            lir_kernel,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            callees=callees,
            emit_callee_defs=bool(callees),
        )

    wasm_c_source: str | None = None
    wat_source: str | None = None
    if target == "wasm":
        incompat = validate_target_compatibility(lir_kernel, WASM_CAPS)
        if incompat:
            raise LIRCapabilityError(lir_kernel.name, "wasm", incompat)
        wasm_c_source = (
            spec.c_source_override
            if spec.c_source_override is not None
            else emit_wasm_c(lir_kernel, simd128=simd128)
        )
        try:
            wat_source = emit_wasm_wat(lir_kernel)
        except LIRCapabilityError:
            wat_source = None

    # 3. Proof L3 zero-loopy C99 readback verification.
    readback_verdict = "not run"
    readback_label = "not run"
    readback_reason = ""
    plain_rb_verdict = "not run"
    plain_rb_label = "not run"

    if eff_readback:
        from loopty.verify.c_readback import verify_c_readback

        rb_orig_term = getattr(soundness_src, "_term", None)
        rb_schedule = soundness_src if rb_orig_term is not None else None

        if target == "c":
            report = verify_c_readback(
                lir_kernel,
                code=emitted_c,
                original_term=rb_orig_term,
                schedule=rb_schedule,
            )
            if report.verdict == "refused":
                raise AOTVerificationError(
                    f"Proof L3 C99 readback refused kernel {lir_kernel.name!r}: "
                    f"{report.reason}"
                )
            readback_verdict = report.verdict
            readback_label = report.evidence_label
            readback_reason = report.reason
            if report.verdict == "accepted":
                plain_rb_verdict = "accepted"
                plain_rb_label = "readback-checked"
            else:
                # Pragma-annotated OpenMP/SIMD/unroll C99 is honestly marked
                # "not read back", while we still readback-verify the pragma-free
                # sequential C99 lowering so structural/semantic bugs cannot slip.
                if eff_readback == "strict":
                    raise AOTVerificationError(
                        f"Strict Proof L3 C99 readback refused non-plain C99 for "
                        f"kernel {lir_kernel.name!r}: {report.reason}"
                    )
                if spec.c_source_override is None:
                    plain_report = verify_c_readback(
                        lir_kernel,
                        code=plain_c_source,
                        original_term=rb_orig_term,
                        schedule=rb_schedule,
                    )
                    if plain_report.verdict == "refused":
                        raise AOTVerificationError(
                            f"Proof L3 plain-C99 readback refused kernel "
                            f"{lir_kernel.name!r}: {plain_report.reason}"
                        )
                    plain_rb_verdict = plain_report.verdict
                    plain_rb_label = plain_report.evidence_label
        else:
            # Target is WASM: verify the plain-C99 LIR projection honestly while
            # recording that WASM output itself is not directly C99-readback-parsed.
            plain_report = verify_c_readback(
                lir_kernel,
                code=plain_c_source,
                original_term=rb_orig_term,
                schedule=rb_schedule,
            )
            if plain_report.verdict == "refused":
                raise AOTVerificationError(
                    f"Proof L3 plain-C99 readback refused kernel "
                    f"{lir_kernel.name!r}: {plain_report.reason}"
                )
            plain_rb_verdict = plain_report.verdict
            plain_rb_label = plain_report.evidence_label
            readback_verdict = "not read back"
            readback_label = "not read back"
            readback_reason = (
                "target is 'wasm'; plain C99 projection checked separately"
            )
            if eff_readback == "strict":
                raise AOTVerificationError(
                    f"Strict C99 readback is not available for target='wasm' "
                    f"on kernel {lir_kernel.name!r}"
                )

    # 4. Assemble strictly honest evidence labels.
    from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL
    from loopty.ir.lir._foreign_c import has_foreign_calls

    has_ffi = has_foreign_calls(lir_kernel, callees)
    labels: list[str] = []
    if has_ffi:
        labels.append(FOREIGN_EVIDENCE_LABEL)
        s2_checked = False
        eff_certify = False
        lean_proved = False
    else:
        if eff_certify and lean_proved:
            labels.append("Lean-proved")
        if s2_checked and isl_refuted_cnt == 0:
            labels.append("ISL-decided")
            labels.append("0 refuted")
        if readback_label == "readback-checked":
            labels.append("readback-checked")

    # 4b. Collect runtime call-time guards (size conditions + undecided bounds).
    from loopty.backends._runtime_bounds import build_runtime_bounds_checker

    ec_term = getattr(soundness_src, "_term", None) or getattr(
        soundness_src, "term", None
    )
    ec_term_params = dict(ec_term.params) if ec_term is not None else {}
    ec_written = frozenset(
        p.name for p in lir_kernel.params if p.is_buffer and not p.readonly
    )
    ec_raw_sc = getattr(soundness_src, "_size_conditions", None)
    if ec_raw_sc is not None and not callable(ec_raw_sc):
        ec_size_conds = tuple(ec_raw_sc)
    elif ec_term is not None and hasattr(soundness_src, "assumptions"):
        from loopty.ir.size_conditions import assumed as _assumed_size_conds

        ec_size_conds = tuple(_assumed_size_conds(ec_term, soundness_src.assumptions))
    elif ec_term is not None and getattr(ec_term, "size_conditions", ()):
        ec_size_conds = tuple(ec_term.size_conditions)
    else:
        ec_size_conds = ()
    size_condition_texts = tuple(c.text for c in ec_size_conds)

    bounds_checker = build_runtime_bounds_checker(soundness_src, s2_basis)
    runtime_bounds_checks: tuple[AOTRuntimeBoundsCheck, ...] = ()
    requires_concrete_bounds_check = False
    bounds_check_fn_name = ""
    bounds_check_sig = ""
    bounds_check_c = ""
    if bounds_checker is not None:
        ser = bounds_checker.serialize_fast()
        if ser is not None:
            runtime_bounds_checks = tuple(
                AOTRuntimeBoundsCheck(*row) for row in ser[1]
            )
        else:
            requires_concrete_bounds_check = True
        if target == "c":
            from loopty.backends.aot._bounds_c import emit_aot_bounds_check_c

            bc_art = emit_aot_bounds_check_c(
                lir_kernel, callees=callees, restrict=restrict
            )
            if bc_art is not None:
                bounds_check_fn_name = bc_art.fn_name
                bounds_check_sig = bc_art.c_signature
                bounds_check_c = bc_art.c_source

    lean_label = (
        "Lean-proved"
        if (eff_certify and lean_proved)
        else ("no-steps" if eff_certify else "not run")
    )
    primary_src = wasm_c_source if target == "wasm" and wasm_c_source else emitted_c
    evidence = AOTKernelEvidence(
        name=lir_kernel.name,
        source_kind=_source_kind(spec.source),
        params=_param_specs_from_lir(lir_kernel, term_params=ec_term_params),
        return_type=(
            None if lir_kernel.return_type is None else lir_kernel.return_type.scalar
        ),
        c_signature=_c_signature_from_lir(lir_kernel, restrict=restrict),
        c_source_sha256=_sha256_text(primary_src),
        wat_source_sha256=(
            None if wat_source is None else _sha256_text(wat_source)
        ),
        s2_soundness_checked=s2_checked,
        s2_strict=eff_strict,
        s2_undecided_count=s2_undecided_cnt,
        s2_waived_facts=s2_waived,
        isl_refuted_count=isl_refuted_cnt,
        isl_decided_facts=isl_decided_cnt,
        evidence_labels=tuple(labels),
        lean_certified=True if (eff_certify and lean_proved) else None,
        lean_evidence_label=lean_label,
        readback_verdict=readback_verdict,
        readback_evidence_label=readback_label,
        readback_reason=readback_reason,
        plain_c99_readback_verdict=plain_rb_verdict,
        plain_c99_readback_label=plain_rb_label,
        description=spec.description,
        size_conditions=size_condition_texts,
        runtime_bounds_checks=runtime_bounds_checks,
        requires_concrete_bounds_check=requires_concrete_bounds_check,
        bounds_check_fn=bounds_check_fn_name,
    )
    # 5. Generate companion freestanding C99/WASM entry-check function.
    from loopty.backends.entry_check import build_entry_check_lir

    ec_art_c = build_entry_check_lir(
        lir_kernel.name,
        lir_kernel,
        term_params=ec_term_params,
        written_names=ec_written,
        size_conditions=ec_size_conds,
        emit_trampoline=False,
        wasm_compat=False,
    )
    ec_wasm_code = ""
    if target == "wasm":
        ec_art_w = build_entry_check_lir(
            lir_kernel.name,
            lir_kernel,
            term_params=ec_term_params,
            written_names=ec_written,
            size_conditions=ec_size_conds,
            emit_trampoline=False,
            wasm_compat=True,
        )
        ec_wasm_code = ec_art_w.c_source

    return _PreparedKernel(
        lir=lir_kernel,
        c_source=emitted_c,
        plain_c_source=plain_c_source,
        wasm_c_source=wasm_c_source,
        wat_source=wat_source,
        evidence=evidence,
        entry_check_fn_name=ec_art_c.check_fn_name,
        entry_check_c=ec_art_c.c_source,
        entry_check_wasm_c=ec_wasm_code,
        bounds_check_fn_name=bounds_check_fn_name,
        bounds_check_sig=bounds_check_sig,
        bounds_check_c=bounds_check_c,
        bounds_checker=bounds_checker,
    )

