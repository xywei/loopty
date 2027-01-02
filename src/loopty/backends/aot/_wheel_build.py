# SPDX-License-Identifier: MIT
"""Multi-ISA compilation, Hatchling/setuptools hooks, and CLI for ``loopty.aot.wheel``.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module (eager or lazy).
- **Zero eager ``numpy`` or ``islpy`` imports** at module load.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from loopty.backends.aot.models import (
    _EXTERNAL_EVIDENCE_LABEL,
    _IDENT_RE,
    _SHARED_LIB_SUFFIX,
    AOTBuildManifest,
    AOTCompilationError,
    AOTError,
    AOTExternalCModule,
    AOTExternalFuncEvidence,
    AOTExternalModuleEvidence,
    AOTKernelEvidence,
    _sha256_file,
    _sha256_text,
)
from loopty.backends.aot.wheel import (
    WHEEL_ISA_TARGETS,
    WheelAOTBundleSpec,
    WheelAOTManifest,
    WheelBundleRecord,
    WheelISAArtifact,
    WheelISATarget,
    _collect_evidence_summary,
    _compiler_supports_flags,
    default_wheel_isa_targets,
)


@dataclass(frozen=True)
class _PreparedWheelTU:
    """Prepared single-TU C99 source + honest evidence ready to compile per ISA."""

    name: str
    header_text: str
    source_text: str
    separate_ext_sources: tuple[tuple[AOTExternalCModule, str], ...]
    link_lib_flags: tuple[str, ...]
    extra_cflags: tuple[str, ...]
    openmp: bool
    opt_level: int
    arena_bytes: int | None
    kernels: tuple[AOTKernelEvidence, ...]
    external_functions: tuple[AOTExternalFuncEvidence, ...]
    external_modules: tuple[AOTExternalModuleEvidence, ...]
    evidence_summary: tuple[str, ...]
    description: str = ""


def _normalize_isa_targets(
    isa_targets: Sequence[str | WheelISATarget] | None,
    *,
    cc: str,
    skip_unsupported_isa: bool,
) -> tuple[WheelISATarget, ...]:
    if isa_targets is None:
        names = default_wheel_isa_targets(explicit_cc=cc)
        return tuple(WHEEL_ISA_TARGETS[n] for n in names)

    resolved: list[WheelISATarget] = []
    seen: set[str] = set()
    for item in isa_targets:
        if isinstance(item, WheelISATarget):
            target = item
        elif isinstance(item, str):
            target = WHEEL_ISA_TARGETS.get(item)
            if target is None:
                known = ", ".join(sorted(WHEEL_ISA_TARGETS))
                raise ValueError(
                    f"Unknown wheel ISA target {item!r}; expected one of: {known}"
                )
        else:
            raise TypeError(
                f"ISA target must be str or WheelISATarget, got {type(item).__name__}"
            )
        if target.name in seen:
            continue
        if not _compiler_supports_flags(cc, target.cflags):
            if skip_unsupported_isa:
                continue
            raise AOTCompilationError(
                f"Local C compiler {Path(cc).name!r} does not support ISA target "
                f"{target.name!r} (flags={list(target.cflags)!r})"
            )
        seen.add(target.name)
        resolved.append(target)

    if not resolved:
        raise AOTCompilationError(
            "No compatible wheel ISA targets could be compiled by the local C compiler"
        )
    return tuple(resolved)


def _prepare_stage_bundle_for_wheel(
    bundle_name: str,
    stage_bundle: Any,
    *,
    openmp_override: bool | None = None,
    opt_level_override: int | None = None,
    extra_flags: Sequence[str] = (),
) -> _PreparedWheelTU:
    """Lower a :class:`StageBundle` into one C99 TU + honest evidence metadata."""
    from loopty.backends._stage_bundle_helpers import (
        _emit_helper_defs,
        _emit_lir_entry_with_shared_ffi,
    )
    from loopty.backends.aot.codegen import _emit_arena_header, _emit_arena_impl
    from loopty.backends.aot.prepare import (
        _build_external_evidence,
        _c_signature_from_lir,
        _format_c_include,
        _normalize_link_lib,
        _param_specs_from_lir,
        _rename_lir_kernel,
    )
    from loopty.backends.fast_math import refuse_fast_math_flags
    from loopty.ir.lir._foreign_c import (
        collect_foreign_calls,
        collect_foreign_cflags,
        collect_foreign_link_flags,
        emit_foreign_preamble,
    )

    entries = stage_bundle._prepare()
    eff_omp = stage_bundle._openmp if openmp_override is None else openmp_override
    eff_opt = (
        stage_bundle._opt_level if opt_level_override is None else opt_level_override
    )
    eff_arena = stage_bundle._arena_bytes

    all_foreign_specs: list[Any] = []
    for entry in entries:
        if entry.kind == "lir" and entry.lir_kernel is not None:
            for fc in collect_foreign_calls(entry.lir_kernel, entry.callees):
                all_foreign_specs.append(fc.spec)
        elif entry.kind == "foreign" and entry.foreign_spec is not None:
            all_foreign_specs.append(entry.foreign_spec)

    ffi_includes, ffi_decls, dlopen_vars, ffi_resolver = emit_foreign_preamble(
        all_foreign_specs
    )
    emitted_ext_keys: set[tuple[str, str]] = {
        (s.external_module.name, s.external_module.source_sha256)
        for s in all_foreign_specs
        if s.library_kind == "external_module" and s.external_module is not None
    }

    extra_includes: list[str] = []
    seen_inc: set[str] = {
        "#include <limits.h>",
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
    }
    for inc in ffi_includes:
        if inc not in seen_inc:
            seen_inc.add(inc)
            extra_includes.append(inc)

    given_flags = (*stage_bundle._extra_flags, *(str(f) for f in extra_flags))
    refuse_fast_math_flags(
        ((entry.source, entry.export_name) for entry in entries), given_flags
    )
    merged_cflags: list[str] = [
        *given_flags,
        *collect_foreign_cflags(all_foreign_specs),
    ]
    merged_links: list[str] = list(collect_foreign_link_flags(all_foreign_specs))

    unique_ext_mods: list[AOTExternalCModule] = []
    seen_mod_keys: set[tuple[str, str]] = set()
    for entry in entries:
        if entry.kind == "external_c" and entry.ext_module is not None:
            mkey = (entry.ext_module.name, entry.ext_module.source_sha256)
            if mkey not in seen_mod_keys:
                seen_mod_keys.add(mkey)
                unique_ext_mods.append(entry.ext_module)
                for inc in entry.ext_module.includes:
                    fmt = _format_c_include(inc)
                    if fmt not in seen_inc:
                        seen_inc.add(fmt)
                        extra_includes.append(fmt)
                merged_cflags.extend(entry.ext_module.extra_cflags)
                for lib in entry.ext_module.link_libs:
                    nlib = _normalize_link_lib(lib)
                    if nlib != "-lm" and nlib not in merged_links:
                        merged_links.append(nlib)

    shared_helpers: set[str] = set()
    body_sections: list[str] = []
    kernel_evidences: list[AOTKernelEvidence] = []
    seen_sym_names: set[str] = set()

    for mod in unique_ext_mods:
        mkey = (mod.name, mod.source_sha256)
        if mkey not in emitted_ext_keys:
            emitted_ext_keys.add(mkey)
            sec = [
                f"/* External C99 Module: {mod.name} [{_EXTERNAL_EVIDENCE_LABEL}] */"
            ]
            if mod.header_decls.strip():
                sec.append(mod.header_decls.strip())
            sec.append(mod.c_source.strip())
            sec.append("")
            body_sections.append("\n".join(sec))

    for entry in entries:
        if entry.kind == "lir" and entry.lir_kernel is not None:
            knl = entry.lir_kernel
            if knl.name != entry.export_name:
                knl = _rename_lir_kernel(knl, entry.export_name)
            knl_c = _emit_lir_entry_with_shared_ffi(
                knl,
                callees=entry.callees,
                dlopen_vars=dlopen_vars,
                ffi_resolver_name=ffi_resolver,
                openmp=eff_omp,
                simd=stage_bundle._simd,
                unroll_pragmas=stage_bundle._unroll_pragmas,
                restrict=stage_bundle._restrict,
                shared_helpers=shared_helpers,
            )
            if entry.ftz_enabled:
                from loopty.ir.lir._ftz_c import wrap_c_ftz_daz

                knl_c = wrap_c_ftz_daz(knl_c, entry_name=knl.name)
            body_sections.append(f"/* --- Stage: {entry.export_name} --- */\n{knl_c}")
            seen_sym_names.add(knl.name)
            kernel_evidences.append(
                AOTKernelEvidence(
                    name=knl.name,
                    source_kind="StageBundle",
                    params=_param_specs_from_lir(knl),
                    return_type=(
                        None if knl.return_type is None else knl.return_type.scalar
                    ),
                    c_signature=_c_signature_from_lir(
                        knl, restrict=stage_bundle._restrict
                    ),
                    c_source_sha256=_sha256_text(knl_c),
                    evidence_labels=tuple(entry.evidence),
                    readback_verdict="not run",
                    readback_evidence_label="not run",
                )
            )
        elif entry.kind == "foreign" and entry.foreign_spec is not None:
            raise AOTError(
                f"Standalone ForeignFunc entry {entry.export_name!r} inside "
                f"StageBundle {bundle_name!r} cannot be exported directly as a "
                "wheel AOT symbol; wrap it in a @kernel(non_polyhedral=True) or "
                "@loopty.stage function"
            )

    ext_func_ev, ext_mod_ev = _build_external_evidence(unique_ext_mods, seen_sym_names)
    tu_lines: list[str] = [
        f"/* Loopty Wheel AOT StageBundle C99 TU: {bundle_name} */",
        "#include <limits.h>",
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        *extra_includes,
        "",
        _emit_arena_header(eff_arena),
        "",
        _emit_arena_impl(eff_arena),
        "",
        *_emit_helper_defs(shared_helpers),
    ]
    if ffi_decls:
        tu_lines.extend(ffi_decls)
        tu_lines.append("")
    tu_lines.extend(body_sections)
    source_text = "\n".join(tu_lines) + "\n"

    summary = _collect_evidence_summary(kernel_evidences, ext_func_ev, ext_mod_ev)
    return _PreparedWheelTU(
        name=bundle_name,
        header_text="",
        source_text=source_text,
        separate_ext_sources=(),
        link_lib_flags=tuple(merged_links),
        extra_cflags=tuple(merged_cflags),
        openmp=bool(eff_omp),
        opt_level=int(eff_opt),
        arena_bytes=eff_arena,
        kernels=tuple(kernel_evidences),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
        evidence_summary=summary,
    )


def _prepare_aot_spec_for_wheel(
    spec: WheelAOTBundleSpec,
    *,
    openmp_override: bool | None = None,
    opt_level_override: int | None = None,
    verify_readback_override: bool | Literal["strict"] | None = None,
    extra_flags: Sequence[str] = (),
) -> _PreparedWheelTU:
    """Lower a :class:`WheelAOTBundleSpec` once into C99 + honest evidence."""
    from loopty.backends.aot.codegen import (
        _emit_bundle_c_source,
        _emit_bundle_header,
        _emit_external_module_c_unit,
    )
    from loopty.backends.aot.prepare import (
        _build_external_evidence,
        _normalize_external_modules,
        _normalize_kernel_specs,
        _normalize_link_lib,
        _prepare_kernel,
    )
    from loopty.backends.fast_math import refuse_fast_math_flags

    eff_omp = spec.openmp if openmp_override is None else openmp_override
    eff_opt = spec.opt_level if opt_level_override is None else opt_level_override
    eff_rb = (
        spec.verify_readback
        if verify_readback_override is None
        else verify_readback_override
    )

    ext_mods = _normalize_external_modules(spec.external_modules)
    kernel_specs = _normalize_kernel_specs(spec.kernels, allow_empty=bool(ext_mods))
    refuse_fast_math_flags(
        ((each.source, each.name or "the kernel") for each in kernel_specs),
        (*spec.extra_flags, *extra_flags),
    )
    prepared = []
    seen_names: set[str] = set()
    for kspec in kernel_specs:
        item = _prepare_kernel(
            kspec,
            target="c",
            openmp=eff_omp,
            simd=spec.simd,
            unroll_pragmas=spec.unroll_pragmas,
            restrict=spec.restrict,
            simd128=False,
            default_verify_readback=eff_rb,
            default_certify=spec.certify,
            default_strict_soundness=spec.strict_soundness,
            default_minimum_proof=spec.minimum_proof,
        )
        if item.evidence.name in seen_names:
            raise ValueError(
                f"Duplicate kernel name {item.evidence.name!r} in wheel AOT "
                f"bundle {spec.name!r}"
            )
        seen_names.add(item.evidence.name)
        prepared.append(item)

    ext_func_ev, ext_mod_ev = _build_external_evidence(ext_mods, seen_names)
    header_name = f"{spec.name}.h"
    header_text = _emit_bundle_header(
        spec.name,
        prepared,
        arena_bytes=spec.arena_bytes,
        include_manifest_symbol=False,
        external_modules=ext_mods,
    )
    inline_ext = tuple(m for m in ext_mods if not m.extra_cflags)
    separate_ext = tuple(m for m in ext_mods if m.extra_cflags)
    source_text = _emit_bundle_c_source(
        spec.name,
        header_name,
        prepared,
        arena_bytes=spec.arena_bytes,
        embedded_manifest_json=None,
        inline_external_modules=inline_ext,
    )
    separate_sources = tuple(
        (m, _emit_external_module_c_unit(header_name, m)) for m in separate_ext
    )

    link_libs: list[str] = []
    seen_libs: set[str] = {"-lm"}
    for mod in ext_mods:
        for lib in mod.link_libs:
            nlib = _normalize_link_lib(lib)
            if nlib not in seen_libs:
                seen_libs.add(nlib)
                link_libs.append(nlib)

    kernel_ev = tuple(item.evidence for item in prepared)
    summary = _collect_evidence_summary(kernel_ev, ext_func_ev, ext_mod_ev)
    return _PreparedWheelTU(
        name=spec.name,
        header_text=header_text,
        source_text=source_text,
        separate_ext_sources=separate_sources,
        link_lib_flags=tuple(link_libs),
        extra_cflags=(*spec.extra_flags, *(str(f) for f in extra_flags if str(f))),
        openmp=bool(eff_omp),
        opt_level=int(eff_opt),
        arena_bytes=spec.arena_bytes,
        kernels=kernel_ev,
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
        evidence_summary=summary,
        description=spec.description,
    )


def _normalize_wheel_bundle_inputs(bundles: Any) -> list[tuple[str, Any]]:
    """Normalize ``bundles`` into ``[(name, StageBundle | WheelAOTBundleSpec)]``."""
    from loopty.backends.stage_bundle import StageBundle, StageKernel

    items: list[tuple[str, Any]] = []
    if isinstance(bundles, Mapping):
        for raw_name, val in bundles.items():
            bname = str(raw_name)
            if not _IDENT_RE.match(bname):
                raise ValueError(
                    f"Invalid wheel AOT bundle name {bname!r}; expected C identifier"
                )
            if isinstance(val, StageKernel):
                items.append((bname, val.bundle(name=bname)))
            elif isinstance(val, (StageBundle, WheelAOTBundleSpec)):
                items.append((bname, val))
            else:
                items.append((bname, WheelAOTBundleSpec(name=bname, kernels=val)))
    elif isinstance(bundles, Sequence) and not isinstance(bundles, (str, bytes)):
        for elem in bundles:
            if isinstance(elem, StageKernel):
                sb = elem.bundle()
                items.append((sb.name, sb))
            elif isinstance(elem, (StageBundle, WheelAOTBundleSpec)):
                items.append((elem.name, elem))
            else:
                raise TypeError(
                    "Sequence entries in bundles must be StageBundle, StageKernel, "
                    "or WheelAOTBundleSpec (or pass a {name: kernels} mapping); "
                    f"got {type(elem).__name__}"
                )
    elif isinstance(bundles, StageKernel):
        sb = bundles.bundle()
        items.append((sb.name, sb))
    elif isinstance(bundles, (StageBundle, WheelAOTBundleSpec)):
        items.append((bundles.name, bundles))
    else:
        raise TypeError(
            "bundles must be a StageBundle, StageKernel, WheelAOTBundleSpec, "
            "sequence of bundles, or mapping {name: bundle_or_kernels}; "
            f"got {type(bundles).__name__}"
        )

    if not items:
        raise ValueError("build_wheel_aot_artifacts requires at least one bundle")
    seen: set[str] = set()
    for bname, _ in items:
        if bname in seen:
            raise ValueError(f"Duplicate wheel AOT bundle name: {bname!r}")
        seen.add(bname)
    return items


def _compile_tu_for_isa(
    tu: _PreparedWheelTU,
    *,
    isa: WheelISATarget,
    out_dir: Path,
    explicit_cc: str | None,
    version: str,
) -> WheelISAArtifact:
    """Compile one prepared C99 TU into ``<out_dir>/<name>_<isa><suffix>``."""
    from loopty.backends.aot.codegen import _c_string_chunks, _resolve_c_compiler

    cc, cc_name, cc_ver, base_flags, omp_enabled = _resolve_c_compiler(
        explicit_cc=explicit_cc,
        openmp=tu.openmp,
        opt_level=tu.opt_level,
        march_native=False,
        extra_flags=(*isa.cflags, *tu.extra_cflags),
    )

    so_name = f"{tu.name}_{isa.name}{_SHARED_LIB_SUFFIX}"
    so_path = out_dir / so_name
    embedded = AOTBuildManifest(
        name=tu.name,
        target="c",
        kind="library",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=tu.opt_level,
        march_native=False,
        arena_bytes=tu.arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=base_flags,
        artifacts={},
        kernels=tu.kernels,
        external_functions=tu.external_functions,
        external_modules=tu.external_modules,
    )
    manifest_fn_c = (
        "\nconst char *loopty_aot_manifest_json(void) {\n"
        "    static const char k_manifest[] =\n"
        f"{_c_string_chunks(embedded.to_json(indent=None))};\n"
        "    return k_manifest;\n"
        "}\n"
    )

    with tempfile.TemporaryDirectory(prefix="loopty_wheel_aot_") as tmpdir:
        tmp = Path(tmpdir)
        if tu.header_text:
            (tmp / f"{tu.name}.h").write_text(tu.header_text, encoding="utf-8")
        c_path = tmp / f"{tu.name}.c"
        c_path.write_text(tu.source_text + manifest_fn_c, encoding="utf-8")

        obj_paths: list[Path] = []
        main_obj = tmp / f"{tu.name}.o"
        res = subprocess.run(
            [
                cc,
                *base_flags,
                "-fPIC",
                f"-I{tmp}",
                "-c",
                str(c_path),
                "-o",
                str(main_obj),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if res.returncode != 0:
            raise AOTCompilationError(
                f"Wheel AOT C99 compilation failed for bundle {tu.name!r} "
                f"(isa={isa.name!r}, cc={cc_name}):\n{res.stderr}"
            )
        obj_paths.append(main_obj)

        for mod, mod_src in tu.separate_ext_sources:
            mod_c = tmp / f"{tu.name}_ext_{mod.name}.c"
            mod_c.write_text(mod_src, encoding="utf-8")
            mod_obj = tmp / f"{tu.name}_ext_{mod.name}.o"
            mod_res = subprocess.run(
                [
                    cc,
                    *base_flags,
                    *mod.extra_cflags,
                    "-fPIC",
                    f"-I{tmp}",
                    "-c",
                    str(mod_c),
                    "-o",
                    str(mod_obj),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=180,
            )
            if mod_res.returncode != 0:
                raise AOTCompilationError(
                    f"Wheel AOT external module {mod.name!r} compilation failed "
                    f"(isa={isa.name!r}, cc={cc_name}):\n{mod_res.stderr}"
                )
            obj_paths.append(mod_obj)

        tmp_so = out_dir / f".{so_name}.{os.getpid()}.tmp"
        link_res = subprocess.run(
            [
                cc,
                "-shared",
                "-fPIC",
                *(["-fopenmp"] if omp_enabled else []),
                *(str(p) for p in obj_paths),
                "-o",
                str(tmp_so),
                *tu.link_lib_flags,
                "-lm",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if link_res.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise AOTCompilationError(
                f"Wheel AOT shared library link failed for bundle {tu.name!r} "
                f"(isa={isa.name!r}, cc={cc_name}):\n{link_res.stderr}"
            )
        os.replace(tmp_so, so_path)

    return WheelISAArtifact(
        isa=isa.name,
        arch=isa.arch,
        filename=so_name,
        sha256=_sha256_file(so_path),
        compile_flags=base_flags,
        compiler=cc_name,
        compiler_version=cc_ver,
        openmp=omp_enabled,
    )


def build_wheel_aot_artifacts(
    bundles: Any,
    out_dir: str | Path,
    *,
    isa_targets: Sequence[str | WheelISATarget] | None = None,
    openmp: bool | None = None,
    opt_level: int | None = None,
    verify_readback: bool | Literal["strict"] | None = None,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    skip_unsupported_isa: bool = False,
) -> WheelAOTManifest:
    """Compile bundles into multi-ISA ``<bundle>_<isa>.so`` + ``manifest.json``."""
    from loopty.backends.aot.prepare import _loopty_version
    from loopty.backends.native_c import find_c_compiler
    from loopty.backends.stage_bundle import StageBundle

    cc = find_c_compiler(explicit_cc)
    if cc is None:
        raise AOTCompilationError(
            "No working C99 compiler (gcc/clang/cc) found on PATH"
        )

    target_specs = _normalize_isa_targets(
        isa_targets, cc=cc, skip_unsupported_isa=skip_unsupported_isa
    )
    normalized_bundles = _normalize_wheel_bundle_inputs(bundles)

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    version = _loopty_version()

    bundle_records: dict[str, WheelBundleRecord] = {}
    for bname, obj in normalized_bundles:
        if isinstance(obj, StageBundle):
            tu = _prepare_stage_bundle_for_wheel(
                bname,
                obj,
                openmp_override=openmp,
                opt_level_override=opt_level,
                extra_flags=extra_flags,
            )
        else:
            assert isinstance(obj, WheelAOTBundleSpec)
            tu = _prepare_aot_spec_for_wheel(
                obj,
                openmp_override=openmp,
                opt_level_override=opt_level,
                verify_readback_override=verify_readback,
                extra_flags=extra_flags,
            )

        isa_map = {
            isa.name: _compile_tu_for_isa(
                tu, isa=isa, out_dir=dest, explicit_cc=cc, version=version
            )
            for isa in target_specs
        }
        bundle_records[bname] = WheelBundleRecord(
            name=bname,
            loopty_version=version,
            platform=sys.platform,
            isa_artifacts=isa_map,
            kernels=tu.kernels,
            external_functions=tu.external_functions,
            external_modules=tu.external_modules,
            evidence_summary=tu.evidence_summary,
            arena_bytes=tu.arena_bytes,
            description=tu.description,
        )

    manifest = WheelAOTManifest(loopty_version=version, bundles=bundle_records)
    tmp_manifest = dest / f".manifest.json.{os.getpid()}.tmp"
    tmp_manifest.write_text(manifest.to_json() + "\n", encoding="utf-8")
    os.replace(tmp_manifest, dest / "manifest.json")
    return manifest


# ---------------------------------------------------------------------------
# Zero-Extra-Dep Build Hooks (Hatchling, Setuptools) & CLI Subcommand
# ---------------------------------------------------------------------------


def hatch_hook(
    bundles: Any,
    out_dir: str | Path,
    build_data: dict[str, Any] | None = None,
    *,
    package_prefix: str | None = None,
    isa_targets: Sequence[str | WheelISATarget] | None = None,
    **build_kwargs: Any,
) -> WheelAOTManifest:
    """Build wheel AOT artifacts and populate Hatchling ``build_data`` in-place."""
    dest = Path(out_dir)
    manifest = build_wheel_aot_artifacts(
        bundles, dest, isa_targets=isa_targets, **build_kwargs
    )
    if build_data is not None:
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        if package_prefix is not None:
            prefix = package_prefix.strip("/")
            force_inc = build_data.setdefault("force_include", {})
            force_inc[str(dest / "manifest.json")] = f"{prefix}/manifest.json"
            for record in manifest.bundles.values():
                for art in record.isa_artifacts.values():
                    force_inc[str(dest / art.filename)] = f"{prefix}/{art.filename}"
    return manifest


def make_hatch_build_hook(
    bundles_factory: Callable[[], Any] | Any,
    *,
    package_subpath: str,
    build_dir_name: str = ".loopty_wheel_aot",
    isa_targets: Sequence[str | WheelISATarget] | None = None,
    **build_kwargs: Any,
) -> type[Any]:
    """Return a ready-to-use Hatchling ``BuildHookInterface`` subclass."""
    try:
        from hatchling.builders.hooks.plugin.interface import (
            BuildHookInterface as _BaseHook,
        )
    except ImportError:
        _BaseHook = object  # type: ignore[assignment,misc]

    class _LooptyWheelBuildHook(_BaseHook):  # type: ignore[valid-type,misc]
        PLUGIN_NAME = "loopty-aot-wheel"

        def initialize(self, version: str, build_data: dict[str, Any]) -> None:
            if getattr(self, "target_name", "wheel") != "wheel":
                return
            out_dir = Path(getattr(self, "root", ".")) / build_dir_name
            spec = bundles_factory() if callable(bundles_factory) else bundles_factory
            hatch_hook(
                spec,
                out_dir,
                build_data,
                package_prefix=package_subpath,
                isa_targets=isa_targets,
                **build_kwargs,
            )

        def clean(self, versions: list[str]) -> None:
            out_dir = Path(getattr(self, "root", ".")) / build_dir_name
            if out_dir.is_dir():
                shutil.rmtree(out_dir, ignore_errors=True)

    return _LooptyWheelBuildHook


def run_build_ext_aot(
    bundles: Any,
    build_lib: str | Path,
    package_subpath: str,
    *,
    isa_targets: Sequence[str | WheelISATarget] | None = None,
    **build_kwargs: Any,
) -> WheelAOTManifest:
    """Compile wheel AOT artifacts directly into a setuptools ``build_lib`` dir."""
    target_dir = Path(build_lib) / package_subpath.strip("/")
    return build_wheel_aot_artifacts(
        bundles, target_dir, isa_targets=isa_targets, **build_kwargs
    )


def make_setuptools_build_ext(
    bundles_factory: Callable[[], Any] | Any,
    *,
    package_subpath: str,
    isa_targets: Sequence[str | WheelISATarget] | None = None,
    **build_kwargs: Any,
) -> type[Any]:
    """Return a setuptools ``build_ext`` command subclass for wheel AOT builds."""
    try:
        from setuptools.command.build_ext import build_ext as _BaseBuildExt
    except ImportError:
        _BaseBuildExt = object  # type: ignore[assignment,misc]

    class _LooptyAOTBuildExt(_BaseBuildExt):  # type: ignore[valid-type,misc]
        def run(self) -> None:
            super_run = getattr(super(), "run", None)
            if callable(super_run):
                super_run()
            spec = bundles_factory() if callable(bundles_factory) else bundles_factory
            run_build_ext_aot(
                spec,
                getattr(self, "build_lib", "."),
                package_subpath,
                isa_targets=isa_targets,
                **build_kwargs,
            )

    return _LooptyAOTBuildExt


def _load_bundle_spec_from_ref(ref: str) -> Any:
    """Resolve ``module.path:attr`` or ``/path/to/file.py:attr``."""
    if ":" not in ref:
        raise ValueError(
            f"Bundle spec reference must have form 'module:attr' or "
            f"'path/to/file.py:attr', got {ref!r}"
        )
    mod_part, attr_part = ref.rsplit(":", 1)
    if not mod_part or not attr_part:
        raise ValueError(f"Invalid bundle spec reference: {ref!r}")

    cand_path = Path(mod_part)
    if cand_path.is_file():
        spec = importlib.util.spec_from_file_location("_loopty_aot_spec", cand_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot import bundle spec file: {cand_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_part)

    obj: Any = mod
    for part in attr_part.split("."):
        obj = getattr(obj, part)
    return obj() if callable(obj) else obj


def _register_cli_subparser(verbs: Any) -> None:
    """Register the ``loopty aot-wheel-build`` subcommand on the CLI parser."""
    p = verbs.add_parser(
        "aot-wheel-build",
        help="compile StageBundle/AOTBundle specs into wheel multi-ISA .so + manifest",
    )
    p.add_argument(
        "spec",
        help="bundle spec reference 'module.path:factory' or 'path/to/file.py:factory'",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="output directory for <bundle>_<isa>.so and manifest.json",
    )
    p.add_argument(
        "--isa",
        default=None,
        help="comma-separated ISA targets (default: host compiler-supported targets)",
    )
    p.add_argument("--no-openmp", action="store_true", help="disable OpenMP")
    p.add_argument(
        "--opt-level",
        type=int,
        default=None,
        choices=(0, 1, 2, 3),
        help="C compiler optimization level (0..3)",
    )
    p.add_argument(
        "--skip-unsupported-isa",
        action="store_true",
        help="skip ISA targets unsupported by the local C compiler",
    )
    p.add_argument("--json", action="store_true", help="print manifest JSON to stdout")


def _cli_aot_wheel_build(args: Any) -> int:
    """Execute ``loopty aot-wheel-build``."""
    try:
        bundles = _load_bundle_spec_from_ref(args.spec)
        isa_targets = (
            tuple(tok.strip() for tok in str(args.isa).split(",") if tok.strip())
            if getattr(args, "isa", None)
            else None
        )
        openmp = False if getattr(args, "no_openmp", False) else None
        manifest = build_wheel_aot_artifacts(
            bundles,
            args.out_dir,
            isa_targets=isa_targets,
            openmp=openmp,
            opt_level=getattr(args, "opt_level", None),
            skip_unsupported_isa=bool(getattr(args, "skip_unsupported_isa", False)),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}")
        return 1

    if getattr(args, "json", False):
        print(manifest.to_json())
    else:
        print(f"Built {len(manifest.bundles)} wheel AOT bundle(s) in {args.out_dir}:")
        for bname, rec in manifest.bundles.items():
            isas = ", ".join(sorted(rec.isa_artifacts))
            ev = ", ".join(rec.evidence_summary) or "none"
            print(
                f"  {bname}: isas=[{isas}] kernels={len(rec.kernels)} evidence=[{ev}]"
            )
    return 0
