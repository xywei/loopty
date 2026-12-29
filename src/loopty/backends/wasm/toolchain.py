"""WebAssembly toolchain discovery, probing, and C-to-Wasm compilation."""

from __future__ import annotations

import base64
import functools
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .types import WasmToolchain, _pkg_attr


def _find_zig_binary() -> str | None:
    for candidate in (shutil.which("zig"), shutil.which("python-zig")):
        if candidate:
            return candidate
    venv_zig = Path(sys.executable).parent / "python-zig"
    if venv_zig.exists():
        return str(venv_zig)
    spec = importlib.util.find_spec("ziglang")
    if spec is not None and spec.origin is not None:
        candidate = Path(spec.origin).parent / "zig"
        if candidate.exists():
            return str(candidate)
    return None


def detect_wasm_toolchain() -> WasmToolchain | None:
    """Auto-detect an installed C-to-wasm32 freestanding toolchain."""
    search_dirs: list[str] = []
    for env_var in ("LLVM_PATH", "LLVM_BIN"):
        if val := os.environ.get(env_var):
            search_dirs.append(val)
            if os.path.isdir(bin_sub := os.path.join(val, "bin")):
                search_dirs.append(bin_sub)
    path_str = os.pathsep.join([*search_dirs, os.environ.get("PATH", "")])
    clang, wasm_ld = (
        shutil.which("clang", path=path_str),
        shutil.which("wasm-ld", path=path_str),
    )
    if clang and wasm_ld:
        return WasmToolchain(kind="clang+wasm-ld", compiler=clang, linker=wasm_ld)
    if zig := _find_zig_binary():
        return WasmToolchain(kind="zig", compiler=zig)
    if emcc := shutil.which("emcc"):
        return WasmToolchain(kind="emcc", compiler=emcc)
    return None


def detect_wasm_runtime(preferred: str | None = None) -> str | None:
    """Auto-detect a WebAssembly + SIMD128 execution runtime (wasmtime / node / bun)."""
    for candidate in (
        (preferred,) if preferred is not None else ("wasmtime", "node", "bun")
    ):
        if candidate == "wasmtime":
            if importlib.util.find_spec("wasmtime") is not None:
                return "wasmtime"
        elif candidate in ("node", "bun"):
            if shutil.which(candidate):
                return candidate
        else:
            raise ValueError(
                f"unknown wasm runtime {candidate!r}; "
                "expected 'wasmtime', 'node', or 'bun'"
            )
    return None



_CHECK_BUILD_LIMIT = 120.0


def _contraction_flags(toolchain: WasmToolchain) -> tuple[str, ...]:
    """The flags that keep a relaxed module with fast math from known faults.

    clang 21 makes ``relaxed_madd(acc, x, w)``, which is ``acc * x + w``, of
    ``acc + x * w`` there (:mod:`loopty.backends.known_faults`).
    """
    from loopty.backends.known_faults import flags_that_avoid

    name, found = _pkg_attr("examine_wasm_toolchain", examine_wasm_toolchain)(toolchain)
    return flags_that_avoid(found, name)


def examine_wasm_toolchain(
    toolchain: WasmToolchain, *, again: bool = False
) -> tuple[str, tuple[Any, ...]]:
    """What a message calls ``toolchain``, and the known faults tried on it."""
    from loopty.backends import known_faults as known
    from loopty.backends.disk_cache import compiler_identity
    from loopty.backends.toolchain import compiler_kind

    path, version, *stat = compiler_identity(toolchain.compiler)

    def run(fault: known.KnownFault, flags: tuple[str, ...]) -> known.Outcome:
        def limited(command: Sequence[str], **_: Any) -> Any:
            return known.limited_run(command, timeout=_CHECK_BUILD_LIMIT)

        try:
            wasm, _ = _compile_c_to_wasm(
                fault.code,
                relaxed_simd=True,
                fast_math=True,
                toolchain=toolchain,
                check_flags=flags,
                run=limited,
            )
        except subprocess.TimeoutExpired:
            return known.Outcome("timed out")
        except RuntimeError:
            return known.Outcome("not built")
        outcome = _run_check(wasm, fault)
        if outcome is None:
            assert fault.reads_right is not None
            outcome = known.Outcome("right" if fault.reads_right(wasm) else "wrong")
        return outcome

    if toolchain.kind == "zig":
        name, kind = "zig", "clang"
    else:
        name = f"{path} ({version})" if version else path
        kind = compiler_kind(version)
    identity = (toolchain.kind, toolchain.linker, path, version, *stat)
    return name, known.examine("wasm", name, kind, identity, run, again=again)


_EXPORT_MJS = """
const [bytes, name, count] = [Buffer.from(process.argv[1], "base64"),
  process.argv[2], +process.argv[3]];
const { instance } = await WebAssembly.instantiate(bytes);
for (let i = 0; i < count; ++i) console.log(String(instance.exports[name](i)));
"""


def run_export(wasm: bytes, name: str, count: int) -> tuple[str, list[int]]:
    """How the calls ``name(0)`` to ``name(count - 1)`` ended, and their numbers.

    The state is ``"done"``, ``"crashed"``, ``"timed out"``, or ``"not run"`` where
    nothing here runs such a module.
    """
    from loopty.backends import known_faults as known

    runtime = _pkg_attr("detect_wasm_runtime", detect_wasm_runtime)()
    if runtime == "wasmtime":
        import wasmtime

        config = wasmtime.Config()
        config.consume_fuel = True
        try:
            store = wasmtime.Store(wasmtime.Engine(config))
            store.set_fuel(10**8)
            module = wasmtime.Module(store.engine, wasm)
            exports = wasmtime.Instance(store, module, []).exports(store)
        except wasmtime.WasmtimeError:
            return "not run", []  # a runtime without the relaxed operations
        function: Any = exports[name]
        try:
            return "done", [function(store, i) for i in range(count)]
        except (wasmtime.Trap, wasmtime.WasmtimeError):
            return "crashed", []
    if runtime is None:
        return "not run", []
    program = shutil.which(runtime) or runtime
    text = base64.b64encode(wasm).decode()
    kind = ["--input-type=module"] if runtime == "node" else []
    try:
        done = known.limited_run(
            [program, *kind, "-e", _EXPORT_MJS, text, name, str(count)],
            timeout=known.RUN_LIMIT,
        )
    except subprocess.TimeoutExpired:
        return "timed out", []
    if done.returncode != 0:
        return "not run", []
    return "done", [int(line) for line in done.stdout.split()]


def _run_check(wasm: bytes, fault: Any) -> Any:
    """What ``check`` of a known fault gives, or ``None`` with nothing to run it."""
    from loopty.backends import known_faults as known

    state, numbers = run_export(wasm, "check", len(fault.terms))
    if state == "not run":
        return None
    return known.judged(numbers, fault) if state == "done" else known.Outcome(state)


def _compile_c_to_wasm(
    c_source: str,
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    opt_level: int = 3,
    fast_math: bool = False,
    stack_size: int = 65536,
    toolchain: WasmToolchain | None = None,
    check_flags: Sequence[str] | None = None,
    run: Callable[..., Any] | None = None,
) -> tuple[bytes, str]:
    """The module of ``c_source`` and the kind of the toolchain that made it.

    ``check_flags`` and ``run`` are for a check of the toolchain itself: its flags
    in place of the workarounds, and what runs a command.
    """
    run = run or subprocess.run
    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")
    tc = toolchain or _pkg_attr("detect_wasm_toolchain", detect_wasm_toolchain)()
    if tc is None:
        raise RuntimeError(
            "no WebAssembly C toolchain found; install 'ziglang' "
            "(pip install 'loopty[wasm]'), 'clang' + 'wasm-ld', or 'emcc'"
        )
    if opt_level not in (0, 1, 2, 3):
        raise ValueError(f"opt_level must be 0, 1, 2, or 3, got {opt_level!r}")

    from loopty.backends.fast_math import MathPolicy, c_compiler_flags
    from loopty.backends.toolchain import C_FLAGS

    math_flags = [
        *C_FLAGS,
        *c_compiler_flags(
            MathPolicy(
                exactness="approx" if fast_math else "exact",
                target="wasm",
                allow_fma=fast_math,
                fast_transcendentals=fast_math,
                max_ulp_bound=4.0 if fast_math else 0.5,
            )
        ),
    ]
    if check_flags is not None:
        math_flags.extend(check_flags)
    elif relaxed_simd and fast_math:
        # After -ffast-math, which they override.  The relaxed operations that
        # loopty writes itself stay as they are.
        math_flags.extend(_pkg_attr("_contraction_flags", _contraction_flags)(tc))
    clang_feats = (
        [
            "-msimd128",
            *(["-mrelaxed-simd"] if relaxed_simd else []),
            "-mnontrapping-fptoint",
            "-mbulk-memory",
            "-msign-ext",
        ]
        if simd128
        else ["-mno-simd128", "-mnontrapping-fptoint", "-mbulk-memory", "-msign-ext"]
    )

    from loopty.backends.disk_cache import (
        cache_root,
        get_wasm_bytes,
        native_lib_key,
        put_wasm_bytes,
    )

    wasm_cache_key: str | None = None
    if cache_root() is not None:
        wasm_cache_key = native_lib_key(
            cc=tc.compiler,
            c_source=c_source,
            cflags=(f"-O{opt_level}", *clang_feats, *math_flags),
            extra={
                "tc_kind": tc.kind,
                "linker": tc.linker,
                "stack_size": stack_size,
                "simd128": simd128,
                "relaxed_simd": relaxed_simd,
            },
            kind="wasm_bin",
        )
        cached_wasm = get_wasm_bytes(wasm_cache_key)
        if cached_wasm is not None:
            return cached_wasm

    with tempfile.TemporaryDirectory(prefix="loopty_wasm_") as tmpdir:
        tmp = Path(tmpdir)
        src_path, wasm_path = tmp / "kernels.c", tmp / "kernels.wasm"
        src_path.write_text(c_source)
        if tc.kind == "clang+wasm-ld":
            assert tc.linker is not None
            obj_path = tmp / "kernels.o"
            r1 = run(
                [
                    tc.compiler,
                    "--target=wasm32",
                    f"-O{opt_level}",
                    *clang_feats,
                    "-ffreestanding",
                    *math_flags,
                    "-c",
                    "-o",
                    str(obj_path),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
            )
            if r1.returncode != 0:
                raise RuntimeError(
                    f"clang wasm32 compilation failed:\n{r1.stderr}\n"
                    f"--- C source ---\n{c_source}"
                )
            r2 = run(
                [
                    tc.linker,
                    "--no-entry",
                    "--export-dynamic",
                    "--export=__heap_base",
                    "--strip-all",
                    "-z",
                    f"stack-size={stack_size}",
                    "-o",
                    str(wasm_path),
                    str(obj_path),
                ],
                capture_output=True,
                text=True,
            )
            if r2.returncode != 0:
                raise RuntimeError(f"wasm-ld linking failed:\n{r2.stderr}")
        elif tc.kind == "zig":
            rel = "+relaxed_simd" if relaxed_simd else ""
            tail = "+nontrapping_fptoint+bulk_memory+sign_ext"
            mcpu = (
                f"generic+simd128{rel}{tail}"
                if simd128
                else f"generic-simd128{tail}"
            )
            r = run(
                [
                    tc.compiler,
                    "cc",
                    "-target",
                    "wasm32-freestanding",
                    f"-mcpu={mcpu}",
                    f"-O{opt_level}",
                    *math_flags,
                    "-Wl,--no-entry",
                    "-Wl,--export-dynamic",
                    "-Wl,--export=__heap_base",
                    "-Wl,--strip-all",
                    f"-Wl,-z,stack-size={stack_size}",
                    "-o",
                    str(wasm_path),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(
                    f"zig cc wasm32 compilation failed:\n{r.stderr}\n"
                    f"--- C source ---\n{c_source}"
                )
        elif tc.kind == "emcc":
            r = run(
                [
                    tc.compiler,
                    f"-O{opt_level}",
                    *clang_feats,
                    *math_flags,
                    "-sSTANDALONE_WASM=1",
                    "--no-entry",
                    "-Wl,--export-dynamic",
                    "-Wl,--export=__heap_base",
                    "-o",
                    str(wasm_path),
                    str(src_path),
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"emcc wasm32 compilation failed:\n{r.stderr}")
        else:
            raise RuntimeError(f"unsupported toolchain kind: {tc.kind!r}")
        wasm_bytes = wasm_path.read_bytes()
        if wasm_cache_key is not None:
            put_wasm_bytes(wasm_cache_key, wasm_bytes, tc.kind)
        return wasm_bytes, tc.kind



@functools.lru_cache(maxsize=64)
def _compile_cached_c(c_source: str, simd128: bool) -> bytes:
    return _compile_c_to_wasm(c_source, simd128=simd128)[0]


