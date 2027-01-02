# SPDX-License-Identifier: MIT
"""Native-C compilation, persistent disk caching, and checked-kernel storage."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import inspect
import json
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.backends.hooks import cross_check_asked

from .binding import _build_schedule_binding_metadata
from .compiler import (
    _DTYPE_NAME_TO_CTYPES,
    _SHARED_LIB_SUFFIX,
    CompilerCapabilities,
    CParamSpec,
    NativeCUnavailableError,
    NotKept,
    _array_arg_ndim,
    _build_complex_scalar_shim,
    _ephemeral_build_dir,
    _pkg,
)
from .kernel import NativeCKernel

if TYPE_CHECKING:
    from loopty.backends.device_contract import CallContract
    from loopty.schedule import Schedule
    from loopty.verify.decided import Basis

_LOADED_LIB_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Path, tuple[str, ...]]] = {}
_LOADED_DIAG_META: dict[tuple[Any, ...], tuple[Path | None, str, float, str]] = {}
_SCHEDULE_KERNEL_CACHE: dict[tuple[Any, ...], NativeCKernel] = {}


# {{{ Compilation & persistent disk caching


def _emit_schedule_c_source(
    sched: Schedule,
    *,
    strided: bool | Sequence[str] = False,
) -> str:
    """Emit C99 source for *sched*, optionally promoting selected args to strided."""
    if not strided:
        from loopty.backends.executor import emit_code

        return emit_code(sched)

    import loopy as lp

    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.verify.isl_reading import declining
    from loopty.verify.refusal import naming_the_fix

    sched.require_buildable()
    term, kernel, lowering, _target = _resolve(sched, "c", running=False)
    kernel, _heap = _off_the_stack(kernel, term)

    ragged_names = set(getattr(lowering, "ragged", {}) or {})
    if strided is True:
        target_names: set[str] | None = None
    elif isinstance(strided, str):
        target_names = {strided}
    else:
        target_names = set(strided)

    entry = kernel.default_entrypoint
    new_args = []
    for arg in entry.args:
        if (
            isinstance(arg, lp.ArrayArg)
            and arg.name not in ragged_names
            and (target_names is None or arg.name in target_names)
        ):
            ndim = _array_arg_ndim(arg)
            if ndim >= 1:
                arg = arg.copy(dim_tags=tuple("stride:auto" for _ in range(ndim)))
        new_args.append(arg)
    kernel = kernel.with_kernel(entry.copy(args=new_args))
    with declining(), naming_the_fix(lowering):
        return lp.generate_code_v2(kernel).device_code()


def _resolve_compile_flags(
    sched: Schedule,
    c_source: str,
    caps: CompilerCapabilities,
    *,
    native: bool | None,
    openmp: bool,
    contract: bool | None,
    opt_level: int,
    fast_math: bool | None,
    math_policy: Any,
    extra_flags: Sequence[str],
    diagnostics: Any = None,
) -> tuple[str, ...]:
    """Compute validated C99 compiler flags honoring exactness and host capabilities."""
    from loopty.backends.fast_math import (
        MathPolicy,
        c_compiler_flags,
        math_policy_for,
        refuse_fast_math,
    )
    from loopty.backends.lower import allows_contraction
    from loopty.backends.toolchain import build_flags

    entry = getattr(getattr(sched, "kernel", None), "default_entrypoint", None)
    sched_opts = tuple(
        getattr(getattr(entry, "options", None), "build_options", ()) or ()
    )
    is_exact = ("-ffp-contract=off" in sched_opts) or (
        not allows_contraction(sched.term)
    )

    if math_policy is not None and not isinstance(math_policy, MathPolicy):
        raise TypeError(
            "math_policy must be a MathPolicy or None, "
            f"got {type(math_policy).__name__}"
        )

    want_native = ("-march=native" in sched_opts) if native is None else bool(native)
    flags: list[str] = [
        "-std=c99",
        f"-O{int(opt_level)}",
        *build_flags(caps.compiler),
        "-fno-trapping-math",
        "-shared",
        "-fPIC",
    ]
    if want_native and caps.supports_march_native:
        flags.append("-march=native")

    if openmp:
        has_parallel_omp = any(
            tok in c_source
            for tok in (
                "#pragma omp parallel",
                "#pragma omp for",
                "#pragma omp atomic",
            )
        )
        if has_parallel_omp and caps.supports_openmp:
            flags.append("-fopenmp")
        elif "#pragma omp simd" in c_source:
            if caps.supports_openmp_simd:
                flags.append("-fopenmp-simd")
            elif caps.supports_openmp:
                flags.append("-fopenmp")
        elif "#pragma omp" in c_source and caps.supports_openmp:
            flags.append("-fopenmp")

    if math_policy is not None:
        eff_policy = math_policy_for(
            sched, target="c", exactness=math_policy.exactness
        )
        for flag in c_compiler_flags(eff_policy):
            if flag not in flags:
                flags.append(flag)
    elif fast_math is True:
        eff_policy = math_policy_for(sched, target="c", exactness="approx")
        for flag in c_compiler_flags(eff_policy):
            if flag not in flags:
                flags.append(flag)
        if contract is False and caps.supports_fp_contract:
            flags.append("-ffp-contract=off")
    else:
        if contract is True and is_exact:
            raise ValueError("an exact output forbids floating-point contraction")
        allow_contract = (not is_exact) if contract is None else bool(contract)
        if is_exact and "-fno-fast-math" not in flags:
            flags.append("-fno-fast-math")
        if caps.supports_fp_contract:
            flags.append(
                "-ffp-contract=fast" if allow_contract else "-ffp-contract=off"
            )

    if caps.supports_cx_limited_range and not is_exact:
        if "-fcx-limited-range" not in flags:
            flags.append("-fcx-limited-range")

    for flag in extra_flags:
        s = str(flag)
        if s and s not in flags:
            flags.append(s)
    from loopty.diagnostics import apply_c_diagnostic_flags, resolve_diagnostics

    diag_cfg = resolve_diagnostics(diagnostics)
    resolved_flags = apply_c_diagnostic_flags(flags, caps.compiler, diag_cfg)
    refuse_fast_math(sched, sched.term.name, resolved_flags)

    return resolved_flags


def _constants_of(sched: Schedule) -> dict[str, Any]:
    """The values of the kernel's ``Const`` parameters in this schedule."""
    values = getattr(sched._source, "_effective_const_values", None)
    return {} if values is None else values()


def _build_contract(
    sched: Schedule,
    *,
    checking_once: Any,
    check_contract: bool,
) -> CallContract | None:
    if not check_contract:
        return None
    from loopty.backends.compiled import _normalize_checking_once
    from loopty.backends.device_contract import CallContract

    term_types = dict(sched.term.params)
    written = frozenset(getattr(sched.lowering, "results", ()) or ())
    base = CallContract(term_types, queue=None)
    once_key = _normalize_checking_once(checking_once)
    if once_key is True:
        ro_checked = tuple(
            name for name in term_types if name not in written and base.properties(name)
        )
        return base.checking_once(ro_checked) if ro_checked else base
    if once_key:
        return base.checking_once(once_key)
    return base


# {{{ from a schedule to a handle: its C, a library that holds it, and the call


@dataclass(frozen=True)
class _Unit:
    """The C of one schedule, and all that decides what a compiler makes of it."""

    schedule: Schedule
    compiler: CompilerCapabilities
    #: What ``emit_code`` gives, which the handle shows.
    c_source: str
    c_params: tuple[CParamSpec, ...]
    #: The kernel's name, and the function that is called: the kernel itself, or
    #: what puts its complex scalars together.
    name: str
    symbol: str
    compiled_source: str
    argtypes: tuple[Any, ...]
    flags: tuple[str, ...]
    #: Of the text, the flags, the compiler and the processor.
    key: str
    #: Companion compiled entry-check + uniform-ABI trampoline artifact (optional).
    entry_check_artifact: Any = None
    #: Resolved unified diagnostics configuration for this build.
    diagnostics_config: Any = None


#: A loaded library, its function, its file, and the flags it was built with.
_Loaded = tuple[Any, Any, Path, tuple[str, ...]]


def _unit_of(
    sched: Schedule,
    *,
    native: bool | None = True,
    openmp: bool = True,
    contract: bool | None = None,
    opt_level: int = 3,
    fast_math: bool | None = None,
    math_policy: Any = None,
    strided: bool | Sequence[str] = False,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
    backend: str = "loopy",
    diagnostics: Any = None,
) -> _Unit:
    """Check and print a schedule, and choose its flags."""
    pkg = _pkg()
    if backend not in ("loopy", "lir"):
        raise ValueError(
            f"compile_native_c(backend={backend!r}): expected 'loopy' or 'lir'"
        )
    if sched.target != "c":
        sched = sched.retarget("c")
    if backend == "loopy":
        ok, reason = sched.buildable
        if not ok:
            raise RuntimeError(f"Loopty C schedule is not buildable: {reason}")
    elif strided:
        raise NotImplementedError(
            "compile_native_c(backend='lir') does not support strided views yet; "
            "pass strided=False"
        )

    caps = pkg.probe_c_compiler(explicit_cc, env_vars=env_vars)
    if caps is None:
        if explicit_cc is not None:
            raise NativeCUnavailableError(
                f"Requested C99 compiler explicit_cc={explicit_cc!r} was not found "
                "or failed probing."
            )
        raise NativeCUnavailableError(
            "No working C99 compiler found for native C execution; "
            "install gcc or clang, or set LOOPTY_CC/CC."
        )

    if backend == "lir":
        from loopty.backends.lir_lower import lower_schedule_to_lir
        from loopty.ir.lir import emit_c

        lir_kernel = lower_schedule_to_lir(sched, checked_by_calls=False)
        c_source = emit_c(lir_kernel, openmp=openmp)
    else:
        from loopty.verify.decided import check_basis, refuse_refuted_basis

        basis = check_basis(sched, checked_by_calls=False)
        refuse_refuted_basis(basis, context="C compilation")
        c_source = pkg._emit_schedule_c_source(sched, strided=strided)
    ftz_enabled = bool(getattr(sched, "ftz_enabled", False))
    if ftz_enabled:
        from loopty.ir.lir._ftz_c import wrap_c_ftz_daz

        c_source = wrap_c_ftz_daz(c_source)
    sched_quirks = tuple(getattr(sched, "_quirks", ()))
    quirk_tags: tuple[str, ...] = ()
    if sched_quirks:
        from loopty.ir.compiler_hints import (
            apply_compiler_hints_to_source,
            collect_compiler_hint_cflags,
            compiler_hint_provenance,
        )

        if backend == "lir" or strided:
            c_source = apply_compiler_hints_to_source(
                c_source, sched_quirks, target="c"
            )
        hint_flags = collect_compiler_hint_cflags(sched_quirks, target="c")
        if hint_flags:
            extra_flags = (*extra_flags, *hint_flags)
        quirk_tags = compiler_hint_provenance(sched_quirks)
    from loopty.diagnostics import resolve_diagnostics

    diag_cfg = resolve_diagnostics(diagnostics)
    name, c_params = pkg.parse_c_entrypoint(c_source)
    flags = pkg._resolve_compile_flags(
        sched,
        c_source,
        caps,
        native=native,
        openmp=openmp,
        contract=contract,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        extra_flags=extra_flags,
        diagnostics=diag_cfg,
    )
    symbol, shim, argtypes = pkg._called(name, c_params)

    from loopty.backends.disk_cache import native_lib_key
    from loopty.backends.entry_check import build_entry_check_from_c_params
    from loopty.ir.size_conditions import assumed as _assumed_size_conds

    written_names = frozenset(getattr(sched.lowering, "results", ()) or ())
    ec_artifact = build_entry_check_from_c_params(
        name,
        c_params,
        term_params=dict(sched.term.params),
        written_names=written_names,
        size_conditions=_assumed_size_conds(sched.term, sched.assumptions),
        call_symbol=symbol,
        emit_trampoline=True,
    )
    compiled_source = c_source + shim + "\n" + ec_artifact.c_source

    key_extra: dict[str, Any] = {
        "cpu": (
            pkg.host_cpu_fingerprint()
            if "-march=native" in flags
            else "generic"
        ),
        "backend": backend,
        "ftz": ftz_enabled,
        "quirks": quirk_tags,
    }
    diag_key = diag_cfg.cache_key()
    if diag_key != "off":
        key_extra["diagnostics"] = diag_key

    return _Unit(
        schedule=sched,
        compiler=caps,
        c_source=c_source,
        c_params=c_params,
        name=name,
        symbol=symbol,
        compiled_source=compiled_source,
        argtypes=argtypes,
        flags=flags,
        key=native_lib_key(
            cc=caps.compiler,
            c_source=compiled_source,
            cflags=flags,
            libraries=("m",),
            fn_name=symbol,
            kind="native_c_so",
            extra=key_extra,
        ),
        entry_check_artifact=ec_artifact,
        diagnostics_config=diag_cfg,
    )


def _called(
    name: str, c_params: Sequence[CParamSpec]
) -> tuple[str, str, tuple[Any, ...]]:
    """The function a call uses, the C to add for it, and its argument types."""
    shim = _build_complex_scalar_shim(name, c_params)
    if shim is not None:
        symbol, code, argtypes = shim
        return symbol, code, tuple(argtypes)
    return name, "", tuple(
        ctypes.c_void_p if p.is_pointer else _DTYPE_NAME_TO_CTYPES[p.dtype.name]
        for p in c_params
    )


def _place(unit: _Unit) -> tuple[Any, ...]:
    from loopty.backends.disk_cache import cache_root

    root = cache_root()
    return (str(root) if root is not None else None, unit.key, unit.symbol)


def _in_this_process(unit: _Unit) -> _Loaded | None:
    pkg = _pkg()
    with pkg._CACHE_LOCK:
        return pkg._LOADED_LIB_CACHE.get(_place(unit))


def _hold(
    unit: _Unit, lib: Any, symbol: str, path: Path, flags: tuple[str, ...]
) -> _Loaded:
    """Take the function of ``unit`` out of ``lib``, for this process."""
    pkg = _pkg()
    c_fn = getattr(lib, symbol)
    c_fn.restype = None
    c_fn.argtypes = list(unit.argtypes)
    loaded = (lib, c_fn, path, flags)
    with pkg._CACHE_LOCK:
        pkg._LOADED_LIB_CACHE[_place(unit)] = loaded
    return loaded


def _from_disk(unit: _Unit) -> _Loaded | None:
    """The library an earlier process built for ``unit`` alone."""
    from loopty.backends.disk_cache import cache_root, get_native_lib
    from loopty.diagnostics import (
        ensure_sanitizer_loadable,
        read_cached_diag_meta,
        resolve_diagnostics,
    )

    t0 = time.perf_counter()
    if cache_root() is None:
        return None
    path = get_native_lib(unit.key, suffix=_SHARED_LIB_SUFFIX)
    if path is None:
        return None
    flags = unit.flags
    diag_cfg = unit.diagnostics_config or resolve_diagnostics(None)
    meta_path = path.with_suffix(".meta.json")
    try:
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("effective_flags"), list):
                flags = tuple(str(f) for f in meta["effective_flags"])
        ensure_sanitizer_loadable(flags, unit.compiler.compiler, so_path=path)
        lib = ctypes.CDLL(str(path))
    except OSError:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        return None
    src_p, c_stderr = read_cached_diag_meta(meta_path, diag_cfg)
    if diag_cfg.keep_source and src_p is None:
        cand = path.with_suffix(".c")
        with contextlib.suppress(OSError):
            cand.write_text(unit.compiled_source, encoding="utf-8")
            src_p = cand
    with _pkg()._CACHE_LOCK:
        _LOADED_DIAG_META[_place(unit)] = (
            src_p,
            c_stderr,
            (time.perf_counter() - t0) * 1000.0,
            "disk",
        )
    return _pkg()._hold(unit, lib, unit.symbol, path, flags)


def _run_compiler(
    unit: _Unit, command: Callable[[tuple[str, ...]], list[str]], cwd: Path
) -> tuple[subprocess.CompletedProcess[str], tuple[str, ...]]:
    """Compile with the unit's flags; the result, and the flags it was made with."""
    pkg = _pkg()

    def run(flags: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        return pkg.subprocess.run(
            command(flags), cwd=cwd, capture_output=True, text=True, check=False,
            timeout=120,
        )

    flags = unit.flags
    done = run(flags)
    if (
        done.returncode != 0
        and "-fopenmp-simd" in flags
        and unit.compiler.supports_openmp
    ):
        other = tuple("-fopenmp" if f == "-fopenmp-simd" else f for f in flags)
        again = run(other)
        if again.returncode == 0:
            return again, other
        done = again
    return done, flags


def _file_name(unit: _Unit) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", unit.name)[:48] or "kernel"


def _stored(
    key: str, built: Path, name: str, meta: dict[str, Any]
) -> tuple[ctypes.CDLL, Path]:
    """Load a built library from where later processes find it, or this one alone."""
    from loopty.backends.disk_cache import cache_root, put_native_lib

    if cache_root() is not None:
        kept = put_native_lib(key, built, suffix=_SHARED_LIB_SUFFIX, meta=meta)
        if kept is not None:
            # A small cache may have dropped it again, and another process may.
            with contextlib.suppress(OSError):
                return ctypes.CDLL(str(kept)), kept
    ephemeral_dir = _ephemeral_build_dir()
    path = ephemeral_dir / f"{name}_{key[:16]}{_SHARED_LIB_SUFFIX}"
    if not path.exists():
        tmp = ephemeral_dir / (
            f".{name}_{key[:16]}_{os.getpid()}_{threading.get_ident()}"
            f"{_SHARED_LIB_SUFFIX}"
        )
        shutil.copy2(built, tmp)
        os.replace(tmp, path)
    return ctypes.CDLL(str(path)), path


def _build_alone(unit: _Unit) -> _Loaded:
    """Compile ``unit`` into a library of its own."""
    from loopty.backends.disk_cache import cache_root
    from loopty.diagnostics import ensure_sanitizer_loadable, resolve_diagnostics

    t0 = time.perf_counter()
    pkg = _pkg()
    name = _file_name(unit)
    diag_cfg = unit.diagnostics_config or resolve_diagnostics(None)
    kept_src: Path | None = None
    if diag_cfg.keep_source:
        root = cache_root()
        if root is not None:
            cand_dir = root / "native_libs"
            with contextlib.suppress(OSError):
                cand_dir.mkdir(parents=True, exist_ok=True)
                kept_src = cand_dir / f"{unit.key}.c"
        if kept_src is None:
            kept_src = _ephemeral_build_dir() / f"{name}_{unit.key[:16]}.c"
        kept_src.write_text(unit.compiled_source, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="loopty_native_c_") as build_dir:
        if kept_src is not None:
            source = kept_src
        else:
            source = Path(build_dir) / f"{name}.c"
            source.write_text(unit.compiled_source, encoding="utf-8")
        built = Path(build_dir) / f"{name}{_SHARED_LIB_SUFFIX}"
        done, flags = pkg._run_compiler(
            unit,
            lambda flags: [
                unit.compiler.compiler, *flags, str(source), "-o", str(built), "-lm",
            ],
            Path(build_dir),
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"Native-C compilation failed for {unit.name!r} "
                f"with {' '.join(done.args)}:\n{done.stderr}"
            )
        ensure_sanitizer_loadable(flags, unit.compiler.compiler, so_path=built)
        meta: dict[str, Any] = {
            "fn_name": unit.symbol,
            "cc": unit.compiler.compiler,
            "effective_flags": list(flags),
        }
        if kept_src is not None:
            meta["source_path"] = str(kept_src)
        if done.stderr:
            meta["compiler_stderr"] = done.stderr
        lib, path = pkg._stored(unit.key, built, name, meta)
    with pkg._CACHE_LOCK:
        _LOADED_DIAG_META[_place(unit)] = (
            kept_src,
            done.stderr,
            (time.perf_counter() - t0) * 1000.0,
            "miss",
        )
    return pkg._hold(unit, lib, unit.symbol, path, flags)


def _handle(
    unit: _Unit,
    loaded: _Loaded,
    *,
    checking_once: Any,
    check_contract: bool,
    contract_override: CallContract | None = None,
    wide_indices: frozenset[str] = frozenset(),
) -> NativeCKernel:
    """What a call needs beside the compiled function: sizes, checks and facts."""
    sched = unit.schedule
    lib, c_fn, so_path, eff_flags = loaded
    (
        size_sources,
        size_checks,
        affine_extents,
        size_expr_refs,
        offset_to_ragged,
        term_param_names,
        heap_temps,
        written_names,
    ) = _build_schedule_binding_metadata(sched, unit.c_params)

    call_contract = (
        contract_override
        if contract_override is not None
        else _build_contract(
            sched,
            checking_once=checking_once,
            check_contract=check_contract,
        )
    )

    from loopty.backends._runtime_bounds import build_runtime_bounds_checker
    from loopty.ir.size_conditions import assumed
    from loopty.verify.decided import basis_of

    sched_basis = basis_of(sched)
    bounds_checker = build_runtime_bounds_checker(sched, sched_basis)

    made = NativeCKernel(
        name=unit.name,
        c_source=unit.c_source,
        so_path=so_path,
        compile_flags=eff_flags,
        c_params=unit.c_params,
        size_sources=size_sources,
        size_checks=size_checks,
        offset_to_ragged_param=offset_to_ragged,
        term_param_names=term_param_names,
        term_params=dict(sched.term.params),
        ragged_map=dict(getattr(sched.lowering, "ragged", {}) or {}),
        written_names=written_names,
        heap_temps=heap_temps,
        lib=lib,
        c_fn=c_fn,
        contract=call_contract,
        check_contract=check_contract,
        size_conditions=assumed(sched.term, sched.assumptions),
        affine_extents=affine_extents,
        size_expr_refs=size_expr_refs,
        const_values=_constants_of(sched),
        unused_names=(*sched.term.sizes, *(name for name, _ in sched.term.temporaries)),
        wide_indices=wide_indices,
        entry_check_artifact=unit.entry_check_artifact,
        bounds_checker=bounds_checker,
    )
    made.basis = sched_basis
    if getattr(sched, "ftz_enabled", False):
        made.evidence = (*made.evidence, "fp_relaxed")
    made._unit = unit
    from loopty.diagnostics import (
        build_kernel_diagnostics,
        extract_schedule_precision_floor,
        resolve_diagnostics,
    )

    diag_cfg = unit.diagnostics_config or resolve_diagnostics(None)
    with _pkg()._CACHE_LOCK:
        diag_meta = _LOADED_DIAG_META.get(_place(unit))
    src_p, c_stderr, c_ms, tier = (
        diag_meta if diag_meta is not None else (None, "", 0.0, "memory")
    )
    made.diagnostics = build_kernel_diagnostics(
        kernel_name=unit.name,
        backend="native_c",
        compiler=unit.compiler.compiler,
        compile_flags=eff_flags,
        compile_time_ms=c_ms,
        config=diag_cfg,
        source_path=src_p,
        binary_path=so_path,
        compiler_stderr=c_stderr,
        evidence=made.evidence or ("ISL-decided",),
        precision_floor=extract_schedule_precision_floor(sched),
        cache_hit=(tier != "miss"),
        cache_tier=tier,
    )
    made._record_telemetry = (
        made.diagnostics.telemetry if made.diagnostics.telemetry.enabled else None
    )
    if cross_check_asked():
        from loopty.backends.cross_check import InUse, at_first_call

        flags = tuple(flag for flag in eff_flags if flag != "-shared")
        made._before_first = at_first_call(
            sched, InUse("c", unit.compiler.compiler, flags)
        )
    return made


# }}}


def compile_native_c(
    sched: Schedule,
    *,
    native: bool | None = True,
    openmp: bool = True,
    contract: bool | None = None,
    opt_level: int = 3,
    fast_math: bool | None = None,
    math_policy: Any = None,
    checking_once: Any = True,
    check_contract: bool = True,
    strided: bool | Sequence[str] = False,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
    backend: str = "loopy",
    diagnostics: Any = None,
) -> NativeCKernel:
    """Compile a checked Loopty ``target='c'`` :class:`~loopty.Schedule` to native C.

    Reuses :mod:`loopty.backends.disk_cache` (Tier 1 ``native_libs/``) for instant
    cross-process cold starts and invokes compiled kernels zero-copy via
    :mod:`ctypes`.

    Parameters
    ----------
    sched:
        A buildable :class:`~loopty.Schedule` targeting ``'c'`` (retargeted
        automatically if currently on another target).
    native:
        Pass ``-march=native`` when supported by the host compiler (default
        ``True``). Pass ``False`` for a portable binary, or ``None`` to inherit
        from :meth:`~loopty.Schedule.with_host_isa`.
    openmp:
        Pass ``-fopenmp`` / ``-fopenmp-simd`` when emitted C contains OpenMP
        pragmas and the compiler supports them (default ``True``).
    contract:
        Floating-point FMA contraction override (``True`` / ``False`` / ``None``).
        Refused if ``True`` on an ``exact`` kernel.
    opt_level:
        C compiler optimization level (default ``3`` for ``-O3``).
    fast_math:
        Optional fast-math override (refused on ``exact`` kernels).
    math_policy:
        Optional :class:`~loopty.backends.fast_math.MathPolicy`.
    checking_once:
        Controls weakref-backed once-per-buffer contract validation: ``True``
        (default) automatically checks read-only checked inputs once per live
        buffer; ``False`` re-checks on every call; a parameter name or sequence
        of names checks those specific parameters once.
    check_contract:
        When ``True`` (default), enforce Loopty runtime contracts (index bounds,
        CSR offset monotonicity) on checked parameters.
    strided:
        ``False`` (default) compiles with the schedule's native layouts. Pass
        ``True`` or a sequence of array parameter names to emit runtime
        ``<arr>_stride<ax>`` parameters for zero-copy strided NumPy views.
    extra_flags:
        Additional C compiler flags appended to the compile command.
    explicit_cc:
        Optional explicit C compiler executable path.
    env_vars:
        Environment variable names checked for compiler discovery.
    """
    pkg = _pkg()
    unit = pkg._unit_of(
        sched,
        native=native,
        openmp=openmp,
        contract=contract,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        strided=strided,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        env_vars=env_vars,
        backend=backend,
        diagnostics=diagnostics,
    )
    loaded = (
        pkg._in_this_process(unit)
        or pkg._from_disk(unit)
        or pkg._build_alone(unit)
    )
    from loopty.backends.verdict.gather import remember

    return remember(
        pkg._handle(
            unit, loaded, checking_once=checking_once, check_contract=check_contract
        ),
        unit.schedule,
    )


def cached_native_c_kernel(
    cache_key: tuple[Any, ...],
    schedule_builder: Callable[[], Schedule],
    *,
    native: bool | None = True,
    openmp: bool = True,
    contract: bool | None = None,
    opt_level: int = 3,
    fast_math: bool | None = None,
    math_policy: Any = None,
    checking_once: Any = True,
    check_contract: bool = True,
    strided: bool | Sequence[str] = False,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    env_vars: Sequence[str] = ("LOOPTY_CC", "CC"),
    diagnostics: Any = None,
) -> NativeCKernel:
    """Look up or compile a :class:`NativeCKernel` keyed by *cache_key*."""
    from loopty.diagnostics import resolve_diagnostics

    pkg = _pkg()
    diag_cfg = resolve_diagnostics(diagnostics)
    eff_key = (
        (*cache_key, ("_diag", diag_cfg.cache_key()))
        if diag_cfg.cache_key() != "off"
        else cache_key
    )
    with pkg._CACHE_LOCK:
        existing = pkg._SCHEDULE_KERNEL_CACHE.get(eff_key)
    if existing is not None:
        _check_basis_again(existing)
        return existing
    sched = schedule_builder()
    compiled = pkg.compile_native_c(
        sched,
        native=native,
        openmp=openmp,
        contract=contract,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        checking_once=checking_once,
        check_contract=check_contract,
        strided=strided,
        extra_flags=extra_flags,
        explicit_cc=explicit_cc,
        env_vars=env_vars,
        diagnostics=diag_cfg,
    )
    with pkg._CACHE_LOCK:
        pkg._SCHEDULE_KERNEL_CACHE[eff_key] = compiled
    return compiled


# {{{ one kernel, checked once for every process


def compile_kernel(
    kernel: Any,
    schedule: Any,
    options: Mapping[str, Any],
    *,
    kept_only: bool = False,
) -> NativeCKernel:
    """:meth:`loopty.Kernel.compile_c`: the kept kernel, or a new check and build."""
    from loopty.backends.disk_cache import cache_root
    from loopty.backends.kernel_key import NoKey, kernel_key

    pkg = _pkg()
    if schedule is not None and not callable(schedule):
        raise TypeError(
            f"compile_c takes a function that is given the schedule and returns the "
            f"one to build, as in compile_c(lambda s: s.tile(...)), and was given "
            f"{schedule!r}. A schedule that is already made has its own "
            "compile_c(): my_schedule.compile_c()"
        )
    cc = pkg.find_c_compiler(
        options.get("explicit_cc"),
        env_vars=options.get("env_vars", ("LOOPTY_CC", "CC")),
    )

    from loopty.diagnostics import resolve_diagnostics

    diag_cfg = resolve_diagnostics(options.get("diagnostics"))
    key_opts = dict(options)
    if diag_cfg.cache_key() != "off":
        key_opts["_diagnostics"] = diag_cfg.cache_key()

    def key() -> str:
        if cache_root() is None:
            raise NoKey("the disk cache is off")
        if cc is None:
            raise NoKey("there is no C compiler")
        return kernel_key(kernel, schedule, key_opts, cc)

    why = "nothing was kept for it yet"
    entry: str | None = None
    try:
        entry = key()
    except NoKey as exc:
        why = f"its check cannot be kept: {exc}"
    # The cross-check needs the schedule, which a kept kernel has not.
    if entry is not None and (kept_only or not cross_check_asked()):
        kept = pkg._load_kept(entry)
        if kept is not None:
            kept.basis = _check_basis_again(kept)
            from loopty.backends.verdict.gather import remember

            def scheduled() -> Any:
                from loopty.schedule import Schedule

                made = Schedule(kernel, target="c")
                return made if schedule is None else schedule(made)

            return remember(kept, later=scheduled)
    if kept_only:
        raise NotKept(why)

    from loopty.schedule import Schedule

    made = Schedule(kernel, target="c")
    if schedule is not None:
        made = schedule(made)
        if not isinstance(made, Schedule):
            raise TypeError(
                "the function given to compile_c returns the schedule to build, and "
                f"returned {made!r}. End it with the schedule, as in "
                "lambda s: s.tile(...)"
            )
    compiled = pkg.compile_native_c(made, **options)
    if entry is not None:
        # Read again: a check that changed what it was made from is not kept.
        try:
            if key() != entry:
                why = (
                    "its check cannot be kept: something the kernel uses changed "
                    "while it was checked"
                )
            elif not pkg._keep(entry, compiled):
                why = "its check could not be written to the disk cache"
        except NoKey as exc:
            why = f"its check cannot be kept: {exc}"
    compiled.startup = f"checked and compiled by this process: {why}"
    return compiled


#: What a later process finds for itself: the library, its function, and the
#: contract, which is kept by its types.
_FOUND_AGAIN = frozenset(
    {"so_path", "lib", "c_fn", "contract", "scratch_pool", "bounds_checker"}
)


def _part(kernel: NativeCKernel, name: str) -> Any:
    """What ``kernel`` was made with as its argument ``name``.

    An argument that is not found raises, so that a kernel is not kept without it.
    """
    if name == "offset_to_ragged_param":
        return kernel._offset_to_ragged
    if name == "size_checks":
        return dict(kernel._size_checks)
    held = f"_{name}"
    return getattr(kernel, held if hasattr(kernel, held) else name)


def _check_basis_again(kernel: NativeCKernel) -> Basis | None:
    """What a kernel checked earlier rests on, said or refused as a build would."""
    if kernel.basis is None:
        return None
    from loopty.verify.decided import check_kept_basis, refuse_refuted_basis

    basis = check_kept_basis(kernel.basis)
    refuse_refuted_basis(basis, context="C compilation")
    return basis


def _keep(entry: str, kernel: NativeCKernel) -> bool:
    """Keep what a later process needs to call ``kernel``; whether it was kept."""
    bc = getattr(kernel, "_bounds_checker", None)
    serialized_bc: Any = None
    if bc is not None:
        serialized_bc = bc.serialize_fast()
        if serialized_bc is None:
            return False
    from loopty.backends import build_cache
    from loopty.backends.disk_cache import get_native_lib, put_checked_kernel
    from loopty.verify.decided import kept_basis

    library = kernel.so_path
    contract = kernel._contract
    try:
        if get_native_lib(library.stem, suffix=_SHARED_LIB_SUFFIX) != library:
            return False  # built in a directory that goes with the process
        values = {
            name: _part(kernel, name)
            for name in inspect.signature(NativeCKernel).parameters
            if name not in _FOUND_AGAIN
        }
        values |= {
            "contract": None
            if contract is None
            else (contract.types, tuple(sorted(contract.once))),
            "library": (library.stem, _digest_of(library)),
            "symbol": kernel._c_fn.__name__,
            "basis": None if kernel.basis is None else kept_basis(kernel.basis),
            "fast_bounds_checks": serialized_bc,
        }
        data = _pickled(values)
        # A type that does not come back as it was is not kept.
        before = build_cache.digest(values)
        if before is None or build_cache.digest(pickle.loads(data)) != before:
            return False
    except Exception:  # noqa: BLE001 - what cannot be kept is checked next time
        return False
    return put_checked_kernel(entry, data)


def _pickled(values: Any) -> bytes:
    """``values`` pickled, with expressions by their fields.

    pymbolic's own reduction of an expression warns that it is deprecated.
    """
    import io

    from loopty.ir.expr import EXPR_NODE_TYPES

    class Pickler(pickle.Pickler):
        def reducer_override(self, obj: Any) -> Any:
            if isinstance(obj, EXPR_NODE_TYPES) and is_dataclass(obj):
                return type(obj), tuple(getattr(obj, f.name) for f in fields(obj))
            return NotImplemented

    out = io.BytesIO()
    Pickler(out, protocol=pickle.HIGHEST_PROTOCOL).dump(values)
    return out.getvalue()


def _load_kept(entry: str) -> NativeCKernel | None:
    """The kernel kept under ``entry``, or ``None`` when any part of it is not whole."""
    from loopty.backends.disk_cache import get_checked_kernel, get_native_lib

    data = get_checked_kernel(entry)
    if data is None:
        return None
    try:
        values = pickle.loads(data)
        stem, digest = values.pop("library")
        types_and_once = values.pop("contract")
        basis = values.pop("basis")
        serialized_bc = values.pop("fast_bounds_checks", None)
        bounds_checker = None
        if serialized_bc is not None:
            from loopty.backends._runtime_bounds import RuntimeBoundsChecker

            bounds_checker = RuntimeBoundsChecker.from_serialized_fast(serialized_bc)
        library = get_native_lib(stem, suffix=_SHARED_LIB_SUFFIX)
        if library is None:
            return None
        if _digest_of(library) != digest:
            library.unlink(missing_ok=True)  # damaged, and no use to a build either
            return None
        # A library made for several kernels has names of its own for them.
        symbol = values.pop("symbol")
        _name, _shim, argtypes = _called(values["name"], values["c_params"])
        lib = ctypes.CDLL(str(library))
        c_fn = getattr(lib, symbol)
        c_fn.restype = None
        c_fn.argtypes = argtypes
        contract = None
        if types_and_once is not None:
            from loopty.backends.device_contract import CallContract

            contract = CallContract(types_and_once[0], once=types_and_once[1])
        kernel = NativeCKernel(
            **values,
            so_path=library,
            lib=lib,
            c_fn=c_fn,
            contract=contract,
            bounds_checker=bounds_checker,
        )
    except Exception:  # noqa: BLE001 - an entry not read back is checked again
        return None
    kernel.startup = "loaded: an earlier process checked and compiled it"
    kernel.basis = basis
    from loopty.diagnostics import build_kernel_diagnostics, resolve_diagnostics

    cfg = resolve_diagnostics(None)
    kernel.diagnostics = build_kernel_diagnostics(
        kernel_name=kernel.name,
        backend="native_c",
        compiler="cc",
        compile_flags=kernel.compile_flags,
        compile_time_ms=0.0,
        config=cfg,
        binary_path=kernel.so_path,
        evidence=kernel.evidence or ("ISL-decided",),
        cache_hit=True,
        cache_tier="disk",
    )
    kernel._record_telemetry = (
        kernel.diagnostics.telemetry if kernel.diagnostics.telemetry.enabled else None
    )
    return kernel


def _digest_of(path: Path) -> str:
    return hashlib.blake2b(path.read_bytes(), digest_size=24).hexdigest()


# }}}
# }}}
