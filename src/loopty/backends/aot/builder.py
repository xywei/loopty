# SPDX-License-Identifier: MIT
"""Public AOT builder entrypoints: :func:`build_library` and :func:`build_binary`."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from loopty.backends._atomic_io import (
    atomic_commit_staged,
    file_lock,
)
from loopty.backends.aot.codegen import (
    _compile_wasm_binary,
    _emit_bundle_c_source,
    _emit_bundle_header,
    _emit_bundle_wasm_c,
    _emit_external_module_c_unit,
    _merge_wat_modules,
    _resolve_c_compiler,
)
from loopty.backends.aot.models import (
    _EXE_SUFFIX,
    _IDENT_RE,
    _SHARED_LIB_SUFFIX,
    AOTBuildArtifact,
    AOTBuildManifest,
    AOTCompilationError,
    AOTExternalCModule,
    _sha256_file,
)
from loopty.backends.aot.prepare import (
    _build_external_evidence,
    _loopty_version,
    _normalize_external_modules,
    _normalize_kernel_specs,
    _normalize_link_lib,
    _prepare_kernel,
    _PreparedKernel,
)
from loopty.backends.fast_math import refuse_fast_math_flags


def _verdict_beside(
    specs: Sequence[Any],
    prepared: Sequence[_PreparedKernel],
    manifest: AOTBuildManifest,
    out_dir: Path,
    *,
    wanted: bool,
    main: str | None = None,
) -> tuple[Any, Path | None]:
    """Write ``NAME.verdict.json`` next to the files of a build, where wanted."""
    from loopty.backends.verdict.gather import of_library, write_beside
    from loopty.backends.verdict.record import SUFFIX

    if not wanted:
        # That of an earlier build would speak of files that are gone.
        (out_dir / f"{manifest.name}{SUFFIX}").unlink(missing_ok=True)
        return None, None
    looked_at = {
        item.evidence.name for item in prepared if item.bounds_checker is not None
    }
    return write_beside(
        lambda: of_library(specs, manifest, looked_at, main),
        out_dir,
        manifest.name,
    )


# ---------------------------------------------------------------------------
# Public Builder Entrypoints: build_library & build_binary
# ---------------------------------------------------------------------------


def build_library(
    kernels: Any,
    output_dir: str | Path,
    *,
    name: str,
    target: Literal["c", "wasm"] = "c",
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    arena_bytes: int | None = None,
    verify_readback: bool | Literal["strict"] = True,
    certify: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    simd: bool = True,
    unroll_pragmas: bool = True,
    restrict: bool = True,
    simd128: bool = True,
    build_shared: bool = True,
    build_static: bool = True,
    include_manifest_symbol: bool = True,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    require_wasm_binary: bool = False,
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule = (),
    verdict: bool = True,
) -> AOTBuildArtifact:
    """Build checked Loopty kernels and optional external C99 helpers into one library.

    Emits a clean C99 header (``<name>.h``), a translation unit (``<name>.c``)
    with an optional zero-``malloc`` fixed-capacity arena helper
    (``loopty_arena_t``) and ``loopty_aot_manifest_json()``, compiles to
    ``lib<name>.so`` (``.dylib``/``.dll``) and/or ``lib<name>.a`` with zero
    Python / ``loopy`` / ``islpy`` / OpenCL runtime dependencies, and writes
    a SHA-256-verified ``manifest.json``.

    ``<name>.verdict.json`` says what the library assumes, trusts and has checked
    (:mod:`loopty.backends.verdict`). ``verdict=False`` leaves it out.

    Any bundled :class:`AOTExternalCModule` helpers are linked into the exact
    same shared/static library or ``.wasm.c`` bundle while recorded strictly
    separately in ``manifest.json`` with ``evidence="external-c-unverified"``.

    When ``target="wasm"``, emits freestanding ``<name>.wasm.c``, validated
    ``<name>.wat`` (when WAT-compatible and no external C modules are bundled),
    and ``<name>.wasm`` when a wasm32 toolchain (``clang+wasm-ld``, ``zig``,
    ``emcc``, or ``wat2wasm``) is available.
    """
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid AOT library name {name!r}; expected C identifier")
    if target == "native":
        target = "c"
    if target not in ("c", "wasm"):
        raise ValueError(
            f"Unsupported AOT target {target!r}; expected 'c', 'native', or 'wasm'"
        )
    if arena_bytes is not None and arena_bytes < 0:
        raise ValueError(f"arena_bytes must be >= 0, got {arena_bytes!r}")

    ext_mods = _normalize_external_modules(external_modules)
    specs = _normalize_kernel_specs(kernels, allow_empty=bool(ext_mods))
    refuse_fast_math_flags(
        ((each.source, each.name or "the kernel") for each in specs), extra_flags
    )
    prepared: list[_PreparedKernel] = []
    seen_names: set[str] = set()
    for spec in specs:
        item = _prepare_kernel(
            spec,
            target=target,
            openmp=openmp if target == "c" else False,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            simd128=simd128,
            default_verify_readback=verify_readback,
            default_certify=certify,
            default_strict_soundness=strict_soundness,
            default_minimum_proof=minimum_proof,
        )
        if item.evidence.name in seen_names:
            raise ValueError(
                f"Duplicate kernel name {item.evidence.name!r} in AOT bundle; "
                "pass unique names via a mapping or AOTKernelSpec(name=...)"
            )
        seen_names.add(item.evidence.name)
        prepared.append(item)

    ext_func_ev, ext_mod_ev = _build_external_evidence(ext_mods, seen_names)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    version = _loopty_version()
    lock_path = out_dir / ".loopty_aot.lock"

    if target == "wasm":
        wasm_c_text = _emit_bundle_wasm_c(
            name,
            prepared,
            arena_bytes=arena_bytes,
            external_modules=ext_mods,
        )
        wat_text: str | None = None
        if not ext_mods and prepared:
            wat_text = _merge_wat_modules(name, prepared, arena_bytes=arena_bytes)

        wasm_extra_flags = list(extra_flags)
        for mod in ext_mods:
            wasm_extra_flags.extend(mod.extra_cflags)

        wasm_c_path = out_dir / f"{name}.wasm.c"
        wat_path: Path | None = (
            (out_dir / f"{name}.wat") if wat_text is not None else None
        )
        manifest_path = out_dir / "manifest.json"

        with (
            file_lock(lock_path),
            tempfile.TemporaryDirectory(
                prefix=f".tmp_aot_{name}_", dir=str(out_dir)
            ) as stage_str,
        ):
            stage_dir = Path(stage_str)
            staged_wasm_c = stage_dir / wasm_c_path.name
            staged_wasm_c.write_text(wasm_c_text, encoding="utf-8")

            staged_wat: Path | None = None
            if wat_text is not None and wat_path is not None:
                staged_wat = stage_dir / wat_path.name
                staged_wat.write_text(wat_text, encoding="utf-8")

            staged_wasm_cand = stage_dir / f"{name}.wasm"
            compiled, compiler_name, note = _compile_wasm_binary(
                wasm_c_path=staged_wasm_c,
                wat_path=staged_wat,
                wasm_out_path=staged_wasm_cand,
                simd128=simd128,
                opt_level=opt_level,
                extra_flags=wasm_extra_flags,
            )
            staged_wasm: Path | None = staged_wasm_cand if compiled else None
            wasm_path: Path | None = (out_dir / f"{name}.wasm") if compiled else None
            if require_wasm_binary and not compiled:
                raise AOTCompilationError(note)

            artifacts: dict[str, str] = {
                wasm_c_path.name: _sha256_file(staged_wasm_c),
            }
            staged_commits: list[tuple[Path, Path]] = [(staged_wasm_c, wasm_c_path)]
            if staged_wat is not None and wat_path is not None:
                artifacts[wat_path.name] = _sha256_file(staged_wat)
                staged_commits.append((staged_wat, wat_path))
            if staged_wasm is not None and wasm_path is not None:
                artifacts[wasm_path.name] = _sha256_file(staged_wasm)
                staged_commits.append((staged_wasm, wasm_path))

            manifest = AOTBuildManifest(
                name=name,
                target="wasm",
                kind="library",
                loopty_version=version,
                openmp=False,
                opt_level=opt_level,
                march_native=False,
                arena_bytes=arena_bytes,
                compiler=compiler_name,
                compile_flags=tuple(str(f) for f in wasm_extra_flags),
                wasm_binary_compiled=compiled,
                wasm_note=note,
                artifacts=artifacts,
                kernels=tuple(item.evidence for item in prepared),
                external_functions=ext_func_ev,
                external_modules=ext_mod_ev,
            )
            staged_manifest = stage_dir / "manifest.json"
            staged_manifest.write_text(manifest.to_json() + "\n", encoding="utf-8")
            atomic_commit_staged(
                staged_commits, manifest_pair=(staged_manifest, manifest_path)
            )

        found, verdict_path = _verdict_beside(
            specs, prepared, manifest, out_dir, wanted=verdict
        )
        return AOTBuildArtifact(
            name=name,
            target="wasm",
            kind="library",
            output_dir=out_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            wasm_path=wasm_path,
            wat_path=wat_path,
            wasm_c_path=wasm_c_path,
            verdict=found,
            verdict_path=verdict_path,
        )

    # Target == "c"
    cc, cc_name, cc_ver, c_flags, omp_enabled = _resolve_c_compiler(
        explicit_cc=explicit_cc,
        openmp=openmp,
        opt_level=opt_level,
        march_native=march_native,
        extra_flags=extra_flags,
    )

    header_path = out_dir / f"{name}.h"
    source_path = out_dir / f"{name}.c"
    header_text = _emit_bundle_header(
        name,
        prepared,
        arena_bytes=arena_bytes,
        include_manifest_symbol=include_manifest_symbol,
        external_modules=ext_mods,
    )

    # Separate external modules with custom extra_cflags into their own .c/.o units
    # so per-module flags stay isolated; inline zero-extra_cflags modules directly
    # into <name>.c to preserve single-TU convenience.
    inline_ext_mods = tuple(m for m in ext_mods if not m.extra_cflags)
    separate_ext_mods = tuple(m for m in ext_mods if m.extra_cflags)

    embedded_manifest = AOTBuildManifest(
        name=name,
        target="c",
        kind="library",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=opt_level,
        march_native=bool("-march=native" in c_flags),
        arena_bytes=arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=c_flags,
        artifacts={},
        kernels=tuple(item.evidence for item in prepared),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
    )
    source_text = _emit_bundle_c_source(
        name,
        header_path.name,
        prepared,
        arena_bytes=arena_bytes,
        embedded_manifest_json=(
            embedded_manifest.to_json(indent=None) if include_manifest_symbol else None
        ),
        inline_external_modules=inline_ext_mods,
    )

    link_lib_flags: list[str] = []
    seen_libs: set[str] = {"-lm"}
    for mod in ext_mods:
        for lib in mod.link_libs:
            norm_lib = _normalize_link_lib(lib)
            if norm_lib not in seen_libs:
                seen_libs.add(norm_lib)
                link_lib_flags.append(norm_lib)

    shared_lib_path: Path | None = (
        out_dir / f"lib{name}{_SHARED_LIB_SUFFIX}" if build_shared else None
    )
    static_lib_path: Path | None = (
        out_dir / f"lib{name}.a" if build_static else None
    )
    manifest_path = out_dir / "manifest.json"

    with (
        file_lock(lock_path),
        tempfile.TemporaryDirectory(
            prefix=f".tmp_aot_{name}_", dir=str(out_dir)
        ) as stage_str,
    ):
        stage_dir = Path(stage_str)
        staged_header = stage_dir / header_path.name
        staged_source = stage_dir / source_path.name
        staged_header.write_text(header_text, encoding="utf-8")
        staged_source.write_text(source_text, encoding="utf-8")

        separate_ext_staged: list[tuple[AOTExternalCModule, Path, Path]] = []
        for mod in separate_ext_mods:
            mod_fname = f"{name}_ext_{mod.name}.c"
            staged_mod_c = stage_dir / mod_fname
            staged_mod_c.write_text(
                _emit_external_module_c_unit(header_path.name, mod),
                encoding="utf-8",
            )
            separate_ext_staged.append((mod, staged_mod_c, out_dir / mod_fname))

        staged_shared: Path | None = None
        staged_static: Path | None = None
        if build_shared or build_static:
            obj_dir = stage_dir / "obj"
            obj_dir.mkdir(parents=True, exist_ok=True)
            obj_paths: list[Path] = []
            obj_path = obj_dir / f"{name}.o"
            compile_cmd = [
                cc,
                *c_flags,
                "-fPIC",
                f"-I{stage_dir}",
                "-c",
                str(staged_source),
                "-o",
                str(obj_path),
            ]
            res = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if res.returncode != 0:
                raise AOTCompilationError(
                    f"AOT C99 compilation failed ({cc_name}):\n{res.stderr}"
                )
            obj_paths.append(obj_path)

            for mod, staged_mod_c, _final_mod_c in separate_ext_staged:
                mod_obj = obj_dir / f"{name}_ext_{mod.name}.o"
                mod_cmd = [
                    cc,
                    *c_flags,
                    *mod.extra_cflags,
                    "-fPIC",
                    f"-I{stage_dir}",
                    "-c",
                    str(staged_mod_c),
                    "-o",
                    str(mod_obj),
                ]
                mod_res = subprocess.run(
                    mod_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                if mod_res.returncode != 0:
                    raise AOTCompilationError(
                        f"AOT external module {mod.name!r} C99 compilation failed "
                        f"({cc_name}):\n{mod_res.stderr}"
                    )
                obj_paths.append(mod_obj)

            if build_shared and shared_lib_path is not None:
                staged_shared = stage_dir / shared_lib_path.name
                link_cmd = [
                    cc,
                    "-shared",
                    "-fPIC",
                    *(["-fopenmp"] if omp_enabled else []),
                    *(str(p) for p in obj_paths),
                    "-o",
                    str(staged_shared),
                    *link_lib_flags,
                    "-lm",
                ]
                link_res = subprocess.run(
                    link_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                if link_res.returncode != 0:
                    raise AOTCompilationError(
                        f"AOT shared library link failed ({cc_name}):\n"
                        f"{link_res.stderr}"
                    )

            if build_static and static_lib_path is not None:
                ar_bin = shutil.which("ar")
                if ar_bin is None:
                    raise AOTCompilationError(
                        "Static archive requested (build_static=True), "
                        "but 'ar' was not found on PATH"
                    )
                staged_static = stage_dir / static_lib_path.name
                ar_res = subprocess.run(
                    [
                        ar_bin,
                        "rcs",
                        str(staged_static),
                        *(str(p) for p in obj_paths),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                if ar_res.returncode != 0:
                    raise AOTCompilationError(
                        f"AOT static archive creation failed (ar):\n{ar_res.stderr}"
                    )

        artifacts = {
            header_path.name: _sha256_file(staged_header),
            source_path.name: _sha256_file(staged_source),
        }
        staged_commits = [
            (staged_header, header_path),
            (staged_source, source_path),
        ]
        for _mod, staged_mod_c, final_mod_c in separate_ext_staged:
            artifacts[final_mod_c.name] = _sha256_file(staged_mod_c)
            staged_commits.append((staged_mod_c, final_mod_c))
        if staged_shared is not None and shared_lib_path is not None:
            artifacts[shared_lib_path.name] = _sha256_file(staged_shared)
            staged_commits.append((staged_shared, shared_lib_path))
        if staged_static is not None and static_lib_path is not None:
            artifacts[static_lib_path.name] = _sha256_file(staged_static)
            staged_commits.append((staged_static, static_lib_path))

        manifest = AOTBuildManifest(
            name=name,
            target="c",
            kind="library",
            loopty_version=version,
            openmp=omp_enabled,
            opt_level=opt_level,
            march_native=bool("-march=native" in c_flags),
            arena_bytes=arena_bytes,
            compiler=cc_name,
            compiler_version=cc_ver,
            compile_flags=c_flags,
            artifacts=artifacts,
            kernels=tuple(item.evidence for item in prepared),
            external_functions=ext_func_ev,
            external_modules=ext_mod_ev,
        )
        staged_manifest = stage_dir / "manifest.json"
        staged_manifest.write_text(manifest.to_json() + "\n", encoding="utf-8")
        atomic_commit_staged(
            staged_commits, manifest_pair=(staged_manifest, manifest_path)
        )

    runtime_checkers = {
        item.evidence.name: item.bounds_checker
        for item in prepared
        if item.bounds_checker is not None
    }
    if shared_lib_path is not None and runtime_checkers:
        from loopty.backends.aot.runtime import _register_live_bounds_checkers

        _register_live_bounds_checkers(
            shared_lib_path, manifest.kernels, runtime_checkers
        )

    found, verdict_path = _verdict_beside(
        specs, prepared, manifest, out_dir, wanted=verdict
    )
    return AOTBuildArtifact(
        name=name,
        target="c",
        kind="library",
        output_dir=out_dir,
        manifest=manifest,
        manifest_path=manifest_path,
        header_path=header_path,
        source_path=source_path,
        shared_lib_path=shared_lib_path,
        static_lib_path=static_lib_path,
        verdict=found,
        verdict_path=verdict_path,
        _runtime_bounds_checkers=runtime_checkers,
    )


def build_binary(
    kernels: Any,
    main_c_or_driver: str | Path,
    output_path: str | Path,
    *,
    name: str | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    arena_bytes: int | None = None,
    verify_readback: bool | Literal["strict"] = True,
    certify: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    simd: bool = True,
    unroll_pragmas: bool = True,
    restrict: bool = True,
    include_manifest_symbol: bool = True,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    verify_execution: bool = True,
    verify_args: Sequence[str] = (),
    verify_timeout: float = 30.0,
    keep_sources: bool = True,
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule = (),
    verdict: bool = True,
) -> AOTBuildArtifact:
    """Compile checked kernels (plus optional external C99 helpers) and a C99
    ``main()`` into a standalone native binary.

    The resulting executable links only standard C/math (and optional OpenMP or
    declared ``link_libs``) libraries with **zero Python, ``loopy``, ``islpy``,
    or OpenCL runtime dependencies**. When ``verify_execution=True``, executes
    the built binary directly and verifies exit code ``0``.
    """
    exe_path = Path(output_path)
    if _EXE_SUFFIX and exe_path.suffix != _EXE_SUFFIX:
        exe_path = exe_path.with_suffix(_EXE_SUFFIX)
    out_dir = exe_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_name = (
        name if name is not None else re.sub(r"[^A-Za-z0-9_]", "_", exe_path.stem)
    )
    if not raw_name or not _IDENT_RE.match(raw_name):
        raw_name = f"aot_{raw_name}"
    if not _IDENT_RE.match(raw_name):
        raise ValueError(f"Invalid AOT binary name {raw_name!r}")

    if arena_bytes is not None and arena_bytes < 0:
        raise ValueError(f"arena_bytes must be >= 0, got {arena_bytes!r}")

    ext_mods = _normalize_external_modules(external_modules)
    specs = _normalize_kernel_specs(kernels, allow_empty=bool(ext_mods))
    refuse_fast_math_flags(
        ((each.source, each.name or "the kernel") for each in specs), extra_flags
    )
    prepared: list[_PreparedKernel] = []
    seen_names: set[str] = set()
    for spec in specs:
        item = _prepare_kernel(
            spec,
            target="c",
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            simd128=False,
            default_verify_readback=verify_readback,
            default_certify=certify,
            default_strict_soundness=strict_soundness,
            default_minimum_proof=minimum_proof,
        )
        if item.evidence.name in seen_names:
            raise ValueError(
                f"Duplicate kernel name {item.evidence.name!r} in AOT binary"
            )
        seen_names.add(item.evidence.name)
        prepared.append(item)

    ext_func_ev, ext_mod_ev = _build_external_evidence(ext_mods, seen_names)

    cc, cc_name, cc_ver, c_flags, omp_enabled = _resolve_c_compiler(
        explicit_cc=explicit_cc,
        openmp=openmp,
        opt_level=opt_level,
        march_native=march_native,
        extra_flags=extra_flags,
    )
    version = _loopty_version()

    if isinstance(main_c_or_driver, Path):
        driver_source = main_c_or_driver.read_text(encoding="utf-8")
    elif isinstance(main_c_or_driver, str):
        cand = Path(main_c_or_driver)
        if "\n" not in main_c_or_driver and cand.is_file():
            driver_source = cand.read_text(encoding="utf-8")
        else:
            driver_source = main_c_or_driver
    else:
        raise TypeError(
            "main_c_or_driver must be a C99 source string or Path; "
            f"got {type(main_c_or_driver).__name__}"
        )

    inline_ext_mods = tuple(m for m in ext_mods if not m.extra_cflags)
    separate_ext_mods = tuple(m for m in ext_mods if m.extra_cflags)

    embedded_manifest = AOTBuildManifest(
        name=raw_name,
        target="c",
        kind="binary",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=opt_level,
        march_native=bool("-march=native" in c_flags),
        arena_bytes=arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=c_flags,
        artifacts={},
        kernels=tuple(item.evidence for item in prepared),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
    )

    header_filename = f"{raw_name}.h"
    header_text = _emit_bundle_header(
        raw_name,
        prepared,
        arena_bytes=arena_bytes,
        include_manifest_symbol=include_manifest_symbol,
        external_modules=ext_mods,
    )
    kernels_c_text = _emit_bundle_c_source(
        raw_name,
        header_filename,
        prepared,
        arena_bytes=arena_bytes,
        embedded_manifest_json=(
            embedded_manifest.to_json(indent=None) if include_manifest_symbol else None
        ),
        inline_external_modules=inline_ext_mods,
    )

    link_lib_flags: list[str] = []
    seen_libs: set[str] = {"-lm"}
    for mod in ext_mods:
        for lib in mod.link_libs:
            norm_lib = _normalize_link_lib(lib)
            if norm_lib not in seen_libs:
                seen_libs.add(norm_lib)
                link_lib_flags.append(norm_lib)

    lock_path = out_dir / ".loopty_aot.lock"
    manifest_path = out_dir / f"{raw_name}.manifest.json"
    kept_header: Path | None = (out_dir / header_filename) if keep_sources else None
    kept_source: Path | None = (out_dir / f"{raw_name}.c") if keep_sources else None
    exec_verified = False
    exec_output = ""

    with (
        file_lock(lock_path),
        tempfile.TemporaryDirectory(
            prefix=f".tmp_aot_bin_{raw_name}_", dir=str(out_dir)
        ) as stage_str,
    ):
        stage_dir = Path(stage_str)
        obj_dir = stage_dir / "obj"
        obj_dir.mkdir(parents=True, exist_ok=True)
        hdr_path = stage_dir / header_filename
        kern_c_path = stage_dir / f"{raw_name}.c"
        driver_c_path = stage_dir / f"{raw_name}_main.c"
        staged_exe = stage_dir / exe_path.name
        hdr_path.write_text(header_text, encoding="utf-8")
        kern_c_path.write_text(kernels_c_text, encoding="utf-8")
        driver_c_path.write_text(driver_source, encoding="utf-8")

        extra_objs: list[Path] = []
        staged_ext_pairs: list[tuple[Path, Path]] = []
        for mod in separate_ext_mods:
            mod_fname = f"{raw_name}_ext_{mod.name}.c"
            mod_c_path = stage_dir / mod_fname
            mod_c_path.write_text(
                _emit_external_module_c_unit(header_filename, mod),
                encoding="utf-8",
            )
            if keep_sources:
                staged_ext_pairs.append((mod_c_path, out_dir / mod_fname))
            mod_obj = obj_dir / f"{raw_name}_ext_{mod.name}.o"
            mod_cmd = [
                cc,
                *c_flags,
                *mod.extra_cflags,
                f"-I{stage_dir}",
                "-c",
                str(mod_c_path),
                "-o",
                str(mod_obj),
            ]
            mod_res = subprocess.run(
                mod_cmd, capture_output=True, text=True, check=False, timeout=120
            )
            if mod_res.returncode != 0:
                raise AOTCompilationError(
                    f"AOT external module {mod.name!r} C99 compilation failed "
                    f"({cc_name}):\n{mod_res.stderr}"
                )
            extra_objs.append(mod_obj)

        cmd = [
            cc,
            *c_flags,
            f"-I{stage_dir}",
            str(kern_c_path),
            *(str(o) for o in extra_objs),
            str(driver_c_path),
            "-o",
            str(staged_exe),
            *link_lib_flags,
            "-lm",
        ]
        res = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
        if res.returncode != 0:
            raise AOTCompilationError(
                f"AOT native binary build failed ({cc_name}):\n{res.stderr}"
            )

        if verify_execution:
            run_res = subprocess.run(
                [str(staged_exe), *(str(a) for a in verify_args)],
                capture_output=True,
                text=True,
                check=False,
                timeout=verify_timeout,
            )
            if run_res.returncode != 0:
                raise AOTCompilationError(
                    f"Built AOT binary {exe_path.name!r} exited with code "
                    f"{run_res.returncode}:\nstdout:\n{run_res.stdout}\n"
                    f"stderr:\n{run_res.stderr}"
                )
            exec_verified = True
            exec_output = run_res.stdout

        artifacts: dict[str, str] = {exe_path.name: _sha256_file(staged_exe)}
        staged_commits: list[tuple[Path, Path]] = [(staged_exe, exe_path)]
        if keep_sources and kept_header is not None and kept_source is not None:
            artifacts[kept_header.name] = _sha256_file(hdr_path)
            artifacts[kept_source.name] = _sha256_file(kern_c_path)
            staged_commits.append((hdr_path, kept_header))
            staged_commits.append((kern_c_path, kept_source))
            staged_commits.append((driver_c_path, out_dir / driver_c_path.name))
            for staged_mod_c, final_mod_c in staged_ext_pairs:
                artifacts[final_mod_c.name] = _sha256_file(staged_mod_c)
                staged_commits.append((staged_mod_c, final_mod_c))

        manifest = AOTBuildManifest(
            name=raw_name,
            target="c",
            kind="binary",
            loopty_version=version,
            openmp=omp_enabled,
            opt_level=opt_level,
            march_native=bool("-march=native" in c_flags),
            arena_bytes=arena_bytes,
            compiler=cc_name,
            compiler_version=cc_ver,
            compile_flags=c_flags,
            artifacts=artifacts,
            kernels=tuple(item.evidence for item in prepared),
            external_functions=ext_func_ev,
            external_modules=ext_mod_ev,
        )
        staged_manifest = stage_dir / manifest_path.name
        staged_manifest.write_text(manifest.to_json() + "\n", encoding="utf-8")
        atomic_commit_staged(
            staged_commits, manifest_pair=(staged_manifest, manifest_path)
        )

    found, verdict_path = _verdict_beside(
        specs, prepared, manifest, out_dir, wanted=verdict, main=driver_source
    )
    return AOTBuildArtifact(
        name=raw_name,
        target="c",
        kind="binary",
        output_dir=out_dir,
        manifest=manifest,
        manifest_path=manifest_path,
        header_path=kept_header,
        source_path=kept_source,
        binary_path=exe_path,
        execution_verified=exec_verified,
        execution_output=exec_output,
        verdict=found,
        verdict_path=verdict_path,
    )

