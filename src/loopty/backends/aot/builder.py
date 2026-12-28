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
) -> AOTBuildArtifact:
    """Build checked Loopty kernels and optional external C99 helpers into one library.

    Emits a clean C99 header (``<name>.h``), a translation unit (``<name>.c``)
    with an optional zero-``malloc`` fixed-capacity arena helper
    (``loopty_arena_t``) and ``loopty_aot_manifest_json()``, compiles to
    ``lib<name>.so`` (``.dylib``/``.dll``) and/or ``lib<name>.a`` with zero
    Python / ``loopy`` / ``islpy`` / OpenCL runtime dependencies, and writes
    a SHA-256-verified ``manifest.json``.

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

    if target == "wasm":
        wasm_c_path = out_dir / f"{name}.wasm.c"
        wasm_c_text = _emit_bundle_wasm_c(
            name,
            prepared,
            arena_bytes=arena_bytes,
            external_modules=ext_mods,
        )
        wasm_c_path.write_text(wasm_c_text, encoding="utf-8")

        wat_path: Path | None = None
        if not ext_mods and prepared:
            wat_text = _merge_wat_modules(name, prepared, arena_bytes=arena_bytes)
            if wat_text is not None:
                wat_path = out_dir / f"{name}.wat"
                wat_path.write_text(wat_text, encoding="utf-8")

        wasm_extra_flags = list(extra_flags)
        for mod in ext_mods:
            wasm_extra_flags.extend(mod.extra_cflags)

        wasm_candidate = out_dir / f"{name}.wasm"
        compiled, compiler_name, note = _compile_wasm_binary(
            wasm_c_path=wasm_c_path,
            wat_path=wat_path,
            wasm_out_path=wasm_candidate,
            simd128=simd128,
            opt_level=opt_level,
            extra_flags=wasm_extra_flags,
        )
        wasm_path: Path | None = wasm_candidate if compiled else None
        if require_wasm_binary and not compiled:
            raise AOTCompilationError(note)

        artifacts: dict[str, str] = {
            wasm_c_path.name: _sha256_file(wasm_c_path),
        }
        if wat_path is not None:
            artifacts[wat_path.name] = _sha256_file(wat_path)
        if wasm_path is not None:
            artifacts[wasm_path.name] = _sha256_file(wasm_path)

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
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")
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
    header_path.write_text(header_text, encoding="utf-8")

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
    source_path.write_text(source_text, encoding="utf-8")

    separate_ext_paths: list[tuple[AOTExternalCModule, Path]] = []
    for mod in separate_ext_mods:
        mod_c_path = out_dir / f"{name}_ext_{mod.name}.c"
        mod_c_path.write_text(
            _emit_external_module_c_unit(header_path.name, mod),
            encoding="utf-8",
        )
        separate_ext_paths.append((mod, mod_c_path))

    link_lib_flags: list[str] = []
    seen_libs: set[str] = {"-lm"}
    for mod in ext_mods:
        for lib in mod.link_libs:
            norm_lib = _normalize_link_lib(lib)
            if norm_lib not in seen_libs:
                seen_libs.add(norm_lib)
                link_lib_flags.append(norm_lib)

    shared_lib_path: Path | None = None
    static_lib_path: Path | None = None
    if build_shared or build_static:
        with tempfile.TemporaryDirectory(prefix="loopty_aot_obj_") as tmpdir:
            obj_paths: list[Path] = []
            obj_path = Path(tmpdir) / f"{name}.o"
            compile_cmd = [
                cc,
                *c_flags,
                "-fPIC",
                f"-I{out_dir}",
                "-c",
                str(source_path),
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

            for mod, mod_c_path in separate_ext_paths:
                mod_obj = Path(tmpdir) / f"{name}_ext_{mod.name}.o"
                mod_cmd = [
                    cc,
                    *c_flags,
                    *mod.extra_cflags,
                    "-fPIC",
                    f"-I{out_dir}",
                    "-c",
                    str(mod_c_path),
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

            if build_shared:
                shared_lib_path = out_dir / f"lib{name}{_SHARED_LIB_SUFFIX}"
                link_cmd = [
                    cc,
                    "-shared",
                    "-fPIC",
                    *(["-fopenmp"] if omp_enabled else []),
                    *(str(p) for p in obj_paths),
                    "-o",
                    str(shared_lib_path),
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

            if build_static:
                ar_bin = shutil.which("ar")
                if ar_bin is None:
                    raise AOTCompilationError(
                        "Static archive requested (build_static=True), "
                        "but 'ar' was not found on PATH"
                    )
                static_lib_path = out_dir / f"lib{name}.a"
                if static_lib_path.exists():
                    static_lib_path.unlink()
                ar_res = subprocess.run(
                    [
                        ar_bin,
                        "rcs",
                        str(static_lib_path),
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
        header_path.name: _sha256_file(header_path),
        source_path.name: _sha256_file(source_path),
    }
    for _mod, mod_c_path in separate_ext_paths:
        artifacts[mod_c_path.name] = _sha256_file(mod_c_path)
    if shared_lib_path is not None:
        artifacts[shared_lib_path.name] = _sha256_file(shared_lib_path)
    if static_lib_path is not None:
        artifacts[static_lib_path.name] = _sha256_file(static_lib_path)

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
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")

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

    kept_ext_paths: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="loopty_aot_bin_") as tmpdir:
        build_dir = out_dir if keep_sources else Path(tmpdir)
        hdr_path = build_dir / header_filename
        kern_c_path = build_dir / f"{raw_name}.c"
        driver_c_path = build_dir / f"{raw_name}_main.c"
        hdr_path.write_text(header_text, encoding="utf-8")
        kern_c_path.write_text(kernels_c_text, encoding="utf-8")
        driver_c_path.write_text(driver_source, encoding="utf-8")

        extra_objs: list[Path] = []
        for mod in separate_ext_mods:
            mod_c_path = build_dir / f"{raw_name}_ext_{mod.name}.c"
            mod_c_path.write_text(
                _emit_external_module_c_unit(header_filename, mod),
                encoding="utf-8",
            )
            if keep_sources:
                kept_ext_paths.append(mod_c_path)
            mod_obj = Path(tmpdir) / f"{raw_name}_ext_{mod.name}.o"
            mod_cmd = [
                cc,
                *c_flags,
                *mod.extra_cflags,
                f"-I{build_dir}",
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
            f"-I{build_dir}",
            str(kern_c_path),
            *(str(o) for o in extra_objs),
            str(driver_c_path),
            "-o",
            str(exe_path),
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

    exec_verified = False
    exec_output = ""
    if verify_execution:
        run_res = subprocess.run(
            [str(exe_path), *(str(a) for a in verify_args)],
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

    artifacts: dict[str, str] = {exe_path.name: _sha256_file(exe_path)}
    kept_header: Path | None = None
    kept_source: Path | None = None
    if keep_sources:
        kept_header = out_dir / header_filename
        kept_source = out_dir / f"{raw_name}.c"
        artifacts[kept_header.name] = _sha256_file(kept_header)
        artifacts[kept_source.name] = _sha256_file(kept_source)
        for mod_c_path in kept_ext_paths:
            artifacts[mod_c_path.name] = _sha256_file(mod_c_path)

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
    manifest_path = out_dir / f"{raw_name}.manifest.json"
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")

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
    )

