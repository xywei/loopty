"""Backend capability descriptors, protocol, and extensible target registry.

This module defines the lightweight, dependency-free contract between Loopty's
core subsystems (``cli``, ``perf``, ``pipeline``, ``schedule``, ``stdlib``) and
compilation targets. It deliberately imports **no** ``loopy``, ``islpy``,
``pyopencl``, ``cuda``, or ``wasmtime`` at module import time so ``import
loopty.backends.protocol`` stays fast and cycle-free.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

TargetKind = Literal["cpu", "gpu", "wasm"]

#: Entry-point group scanned lazily for third-party Loopty backends.
ENTRY_POINT_GROUP = "loopty.backends"

__all__ = [
    "BUILTIN_CAPS",
    "C_CAPS",
    "C_SOURCE_CAPS",
    "CUDA_CAPS",
    "DEFAULT_REGISTRY",
    "ENTRY_POINT_GROUP",
    "OPENCL_CAPS",
    "WASM_CAPS",
    "Backend",
    "BackendRegistry",
    "LIRBackend",
    "LoopyBackend",
    "LoweringBackend",
    "TargetCaps",
    "TargetKind",
    "get_backend",
    "get_lowering_backend",
    "get_target_caps",
    "is_target_available",
    "list_lowering_backends",
    "list_targets",
    "register_backend",
    "register_lowering_backend",
]


@dataclass(frozen=True)
class TargetCaps:
    """Immutable capability descriptor for a Loopty compilation target."""

    name: str
    kind: TargetKind
    host_callable: bool
    requires_queue: bool
    address_spaces: frozenset[str]
    supports_shared_mem: bool
    supports_subgroups: bool
    supports_simd: bool
    simd_widths: tuple[int, ...]
    supports_relaxed_simd: bool
    supports_fp64: bool
    supports_fp16: bool
    supports_bf16: bool
    supports_tensor_cores: bool
    supports_openmp: bool
    supports_mpi: bool
    c_flags_applicable: bool
    needs_constant_local_bounds: bool
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TargetCaps.name must be a non-empty string")
        if self.kind not in ("cpu", "gpu", "wasm"):
            raise ValueError(
                f"TargetCaps.kind must be 'cpu', 'gpu', or 'wasm'; got {self.kind!r}"
            )
        if not isinstance(self.address_spaces, frozenset):
            object.__setattr__(self, "address_spaces", frozenset(self.address_spaces))
        if not isinstance(self.simd_widths, tuple):
            object.__setattr__(self, "simd_widths", tuple(self.simd_widths))
        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(self.aliases))

    @property
    def is_cpu(self) -> bool:
        """Return True when this target executes on a host CPU."""
        return self.kind == "cpu"

    @property
    def is_gpu(self) -> bool:
        """Return True when this target executes on a GPU accelerator."""
        return self.kind == "gpu"

    @property
    def is_wasm(self) -> bool:
        """Return True when this target compiles to WebAssembly."""
        return self.kind == "wasm"


@runtime_checkable
class Backend(Protocol):
    """Protocol implemented by Loopty compilation backends.

    Required members:
    - ``name``: canonical target identifier (e.g. ``"c"``, ``"opencl"``).
    - ``caps``: immutable :class:`TargetCaps` describing target capabilities.
    - ``is_available()``: returns ``(available, reason)`` without importing
      heavy optional toolchains unnecessarily.

    Optional hooks:
    - ``compile_schedule(schedule, *args, **kwargs)``: compile a schedule for
      this backend.
    - ``hardware_profile(device=None)``: resolve or probe a hardware profile.
    """

    @property
    def name(self) -> str: ...

    @property
    def caps(self) -> TargetCaps: ...

    def is_available(self) -> tuple[bool, str]:
        """Return ``(available, reason)`` for this backend on the current host."""
        ...

    def compile_schedule(self, schedule: Any, *args: Any, **kwargs: Any) -> Any:
        """Optional hook: compile ``schedule`` for this backend."""
        ...

    def hardware_profile(self, device: Any = None) -> Any:
        """Optional hook: resolve or probe a hardware profile for this backend."""
        ...


@runtime_checkable
class LoweringBackend(Protocol):
    """Protocol for peer lowering/codegen backends (e.g. ``"lir"`` and ``"loopy"``).

    Loopty cleanly separates *hardware compilation targets* (``"c"``,
    ``"c-source"``, ``"opencl"``, ``"cuda"``, ``"wasm"``) from *lowering
    backends* that translate a checked :class:`~loopty.schedule.Schedule` into
    target source code:

    - ``"lir"`` (:class:`LIRBackend`): zero-``loopy`` structured LIR backend for
      C99, WebAssembly, AOT libraries/binaries, and direct GPU source emission.
    - ``"loopy"`` (:class:`LoopyBackend`): peer ``loopy`` backend for OpenCL,
      CUDA, GPU prefetching/tiling, and legacy ecosystem transforms.
    """

    @property
    def name(self) -> str: ...

    @property
    def supported_targets(self) -> frozenset[str]: ...

    @property
    def zero_loopy(self) -> bool: ...

    @property
    def supports_aot(self) -> bool: ...

    @property
    def description(self) -> str: ...

    def is_available(self) -> tuple[bool, str]:
        """Return ``(available, reason)`` without eagerly importing heavy deps."""
        ...

    def emit(self, schedule: Any, *, target: str = "c", **kwargs: Any) -> str:
        """Lower and emit target source code for ``schedule``."""
        ...


class LIRBackend:
    """Zero-``loopy`` peer lowering backend for C99, WASM, AOT, and direct LIR."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return "lir"

    @property
    def supported_targets(self) -> frozenset[str]:
        return frozenset({"c", "c-source", "wasm", "opencl", "cuda"})

    @property
    def zero_loopy(self) -> bool:
        return True

    @property
    def supports_aot(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return (
            "Zero-loopy structured LIR backend for C99, WebAssembly, "
            "self-contained AOT libraries/binaries, and direct GPU source emission."
        )

    def is_available(self) -> tuple[bool, str]:
        return True, "zero-loopy LIR backend is built in"

    def emit(self, schedule: Any, *, target: str = "c", **kwargs: Any) -> str:
        from loopty.backends.lir_emitters import LIRTargetAdapter

        return LIRTargetAdapter(target).compile_schedule(schedule, **kwargs)

    def __repr__(self) -> str:
        return "LIRBackend(name='lir', zero_loopy=True, supports_aot=True)"


class LoopyBackend:
    """Peer ``loopy`` lowering backend for OpenCL/CUDA GPU and legacy transforms."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return "loopy"

    @property
    def supported_targets(self) -> frozenset[str]:
        return frozenset({"c", "c-source", "opencl", "cuda", "wasm"})

    @property
    def zero_loopy(self) -> bool:
        return False

    @property
    def supports_aot(self) -> bool:
        return False

    @property
    def description(self) -> str:
        return (
            "Peer loopy backend for OpenCL/CUDA GPU transforms, prefetching, "
            "and legacy ecosystem lowering."
        )

    def is_available(self) -> tuple[bool, str]:
        if importlib.util.find_spec("loopy") is not None:
            return True, "loopy package is installed"
        return False, "loopy package is not installed"

    def emit(self, schedule: Any, *, target: str = "opencl", **kwargs: Any) -> str:
        from loopty.backends.executor import emit_code

        return emit_code(schedule, target)

    def __repr__(self) -> str:
        return "LoopyBackend(name='loopy', zero_loopy=False, supports_aot=False)"


# ---------------------------------------------------------------------------
# Built-in target capability descriptors
# ---------------------------------------------------------------------------

C_CAPS = TargetCaps(
    name="c",
    kind="cpu",
    host_callable=True,
    requires_queue=False,
    address_spaces=frozenset({"global", "private"}),
    supports_shared_mem=False,
    supports_subgroups=False,
    supports_simd=True,
    simd_widths=(2, 4, 8, 16),
    supports_relaxed_simd=False,
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=False,
    supports_tensor_cores=False,
    supports_openmp=True,
    supports_mpi=True,
    c_flags_applicable=True,
    needs_constant_local_bounds=False,
    aliases=(),
)

C_SOURCE_CAPS = TargetCaps(
    name="c-source",
    kind="cpu",
    host_callable=False,
    requires_queue=False,
    address_spaces=frozenset({"global", "private"}),
    supports_shared_mem=False,
    supports_subgroups=False,
    supports_simd=True,
    simd_widths=(2, 4, 8, 16),
    supports_relaxed_simd=False,
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=False,
    supports_tensor_cores=False,
    supports_openmp=True,
    supports_mpi=False,
    c_flags_applicable=True,
    needs_constant_local_bounds=False,
    aliases=(),
)

OPENCL_CAPS = TargetCaps(
    name="opencl",
    kind="gpu",
    host_callable=False,
    requires_queue=True,
    address_spaces=frozenset({"global", "local", "private", "constant"}),
    supports_shared_mem=True,
    supports_subgroups=True,
    supports_simd=True,
    simd_widths=(2, 4, 8, 16),
    supports_relaxed_simd=False,
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=False,
    supports_tensor_cores=False,
    supports_openmp=False,
    supports_mpi=False,
    c_flags_applicable=False,
    needs_constant_local_bounds=True,
    aliases=(),
)

CUDA_CAPS = TargetCaps(
    name="cuda",
    kind="gpu",
    host_callable=False,
    requires_queue=False,
    address_spaces=frozenset({"global", "shared", "private", "constant"}),
    supports_shared_mem=True,
    supports_subgroups=True,
    supports_simd=False,
    simd_widths=(),
    supports_relaxed_simd=False,
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=True,
    supports_tensor_cores=True,
    supports_openmp=False,
    supports_mpi=False,
    c_flags_applicable=False,
    needs_constant_local_bounds=True,
    aliases=(),
)

WASM_CAPS = TargetCaps(
    name="wasm",
    kind="wasm",
    host_callable=False,
    requires_queue=False,
    address_spaces=frozenset({"global", "private"}),
    supports_shared_mem=False,
    supports_subgroups=False,
    supports_simd=True,
    simd_widths=(2, 4, 8, 16),
    supports_relaxed_simd=True,
    supports_fp64=True,
    supports_fp16=False,
    supports_bf16=False,
    supports_tensor_cores=False,
    supports_openmp=False,
    supports_mpi=False,
    c_flags_applicable=False,
    needs_constant_local_bounds=False,
    aliases=("wasm32", "wasm_simd128", "wasm_relaxed", "wasm_relaxed_simd"),
)

BUILTIN_CAPS: dict[str, TargetCaps] = {
    C_CAPS.name: C_CAPS,
    C_SOURCE_CAPS.name: C_SOURCE_CAPS,
    OPENCL_CAPS.name: OPENCL_CAPS,
    CUDA_CAPS.name: CUDA_CAPS,
    WASM_CAPS.name: WASM_CAPS,
}


# ---------------------------------------------------------------------------
# Lightweight built-in availability & adapter helpers
# ---------------------------------------------------------------------------


def _c_available() -> tuple[bool, str]:
    cc = os.environ.get("CC", "").strip()
    if cc and shutil.which(cc):
        return True, f"C compiler available ({cc})"
    for cand in ("cc", "gcc", "clang"):
        if shutil.which(cand):
            return True, f"C compiler available ({cand})"
    return False, "no C compiler (cc/gcc/clang) found on PATH"


def _c_source_available() -> tuple[bool, str]:
    return True, "C source emission is always available"


def _opencl_available() -> tuple[bool, str]:
    # Respect runtime monkeypatches of loopty.backends.lower.pyopencl_installed
    # without eagerly importing loopty.backends.lower (which pulls in loopy/islpy).
    lower_mod = sys.modules.get("loopty.backends.lower")
    if lower_mod is not None and hasattr(lower_mod, "pyopencl_installed"):
        installed = bool(lower_mod.pyopencl_installed())
    else:
        installed = importlib.util.find_spec("pyopencl") is not None
    if installed:
        return True, "pyopencl is installed"
    return False, "running on a device needs pyopencl, which is not installed"


def _cuda_available() -> tuple[bool, str]:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return False, "nvcc not found on PATH"
    if importlib.util.find_spec("cuda") is None:
        return False, "cuda-core is not installed (install loopty[cuda])"
    return True, f"nvcc ({nvcc}) and cuda bindings available"


def _wasm_available() -> tuple[bool, str]:
    if shutil.which("clang") and shutil.which("wasm-ld"):
        return True, "wasm toolchain available (clang+wasm-ld)"
    if shutil.which("zig") or importlib.util.find_spec("ziglang") is not None:
        return True, "wasm toolchain available (zig)"
    if shutil.which("emcc"):
        return True, "wasm toolchain available (emcc)"
    return (
        False,
        "no wasm32 toolchain (clang+wasm-ld, zig/ziglang, or emcc) found",
    )


def _compile_via_schedule(schedule: Any, *args: Any, **kwargs: Any) -> Any:
    return schedule.compiled(*args, **kwargs)


def _compile_c_source(schedule: Any, *args: Any, **kwargs: Any) -> Any:
    from loopty.backends.executor import emit_code

    return emit_code(schedule)


def _compile_wasm_schedule(schedule: Any, *args: Any, **kwargs: Any) -> Any:
    from loopty.backends.wasm import compile_wasm

    return compile_wasm(schedule, *args, **kwargs)


def _default_hw_profile(profile_key: str) -> Callable[[Any], Any]:
    def _resolve(device: Any = None) -> Any:
        from loopty.perf.roofline import HARDWARE_PROFILES, resolve_hardware_profile

        if device is None:
            return HARDWARE_PROFILES[profile_key]
        if isinstance(device, str):
            return resolve_hardware_profile(device)
        return device

    return _resolve


class _BuiltinBackend:
    """Lightweight built-in :class:`Backend` descriptor with lazy hooks."""

    __slots__ = (
        "_avail_fn",
        "_caps",
        "_compile_fn",
        "_hw_fn",
    )

    def __init__(
        self,
        caps: TargetCaps,
        *,
        avail_fn: Callable[[], tuple[bool, str]],
        compile_fn: Callable[..., Any] | None = None,
        hw_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self._caps = caps
        self._avail_fn = avail_fn
        self._compile_fn = compile_fn
        self._hw_fn = hw_fn

    @property
    def name(self) -> str:
        return self._caps.name

    @property
    def caps(self) -> TargetCaps:
        return self._caps

    def is_available(self) -> tuple[bool, str]:
        return self._avail_fn()

    def compile_schedule(self, schedule: Any, *args: Any, **kwargs: Any) -> Any:
        if self._compile_fn is None:
            raise NotImplementedError(
                f"backend {self.name!r} does not implement compile_schedule()"
            )
        return self._compile_fn(schedule, *args, **kwargs)

    def hardware_profile(self, device: Any = None) -> Any:
        if self._hw_fn is None:
            return None
        return self._hw_fn(device)

    def __repr__(self) -> str:
        return f"BuiltinBackend(name={self.name!r}, kind={self._caps.kind!r})"


class _CapsBackendAdapter:
    """Wrap a bare :class:`TargetCaps` or partial backend as a :class:`Backend`."""

    __slots__ = ("_caps", "_inner")

    def __init__(self, caps: TargetCaps, inner: Any = None) -> None:
        self._caps = caps
        self._inner = inner

    @property
    def name(self) -> str:
        return self._caps.name

    @property
    def caps(self) -> TargetCaps:
        return self._caps

    def is_available(self) -> tuple[bool, str]:
        if self._inner is not None and callable(
            getattr(self._inner, "is_available", None)
        ):
            return self._inner.is_available()
        return True, f"target {self._caps.name!r} registered via TargetCaps"

    def compile_schedule(self, schedule: Any, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(self._inner, "compile_schedule", None)
        if callable(fn):
            return fn(schedule, *args, **kwargs)
        raise NotImplementedError(
            f"backend {self.name!r} does not implement compile_schedule()"
        )

    def hardware_profile(self, device: Any = None) -> Any:
        fn = getattr(self._inner, "hardware_profile", None)
        if callable(fn):
            return fn(device)
        return None

    def __repr__(self) -> str:
        return f"BackendAdapter(name={self.name!r}, kind={self._caps.kind!r})"


def _coerce_backend(backend_or_caps: Backend | TargetCaps | Any) -> Backend:
    """Coerce a :class:`TargetCaps`, :class:`Backend`, or partial backend object."""
    if isinstance(backend_or_caps, TargetCaps):
        return _CapsBackendAdapter(backend_or_caps)
    if isinstance(backend_or_caps, Backend):
        if not isinstance(backend_or_caps.caps, TargetCaps):
            raise TypeError(
                "backend.caps must be a TargetCaps instance; "
                f"got {type(backend_or_caps.caps).__name__}"
            )
        return backend_or_caps
    caps = getattr(backend_or_caps, "caps", None)
    avail = getattr(backend_or_caps, "is_available", None)
    if isinstance(caps, TargetCaps) and callable(avail):
        return _CapsBackendAdapter(caps, inner=backend_or_caps)
    raise TypeError(
        "expected a Backend implementation or TargetCaps instance; "
        f"got {type(backend_or_caps).__name__}"
    )


def _normalize_key(target: str) -> str:
    if not isinstance(target, str) or not target.strip():
        raise KeyError(f"target must be a non-empty string, got {target!r}")
    return target.strip().lower()


def _builtin_backends() -> tuple[Backend, ...]:
    return (
        _BuiltinBackend(
            C_CAPS,
            avail_fn=_c_available,
            compile_fn=_compile_via_schedule,
            hw_fn=_default_hw_profile("cpu"),
        ),
        _BuiltinBackend(
            C_SOURCE_CAPS,
            avail_fn=_c_source_available,
            compile_fn=_compile_c_source,
            hw_fn=_default_hw_profile("cpu"),
        ),
        _BuiltinBackend(
            OPENCL_CAPS,
            avail_fn=_opencl_available,
            compile_fn=_compile_via_schedule,
            hw_fn=_default_hw_profile("generic_gpu"),
        ),
        _BuiltinBackend(
            CUDA_CAPS,
            avail_fn=_cuda_available,
            compile_fn=_compile_via_schedule,
            hw_fn=_default_hw_profile("hopper_gpu"),
        ),
        _BuiltinBackend(
            WASM_CAPS,
            avail_fn=_wasm_available,
            compile_fn=_compile_wasm_schedule,
            hw_fn=_default_hw_profile("wasm_simd128"),
        ),
    )


# ---------------------------------------------------------------------------
# BackendRegistry
# ---------------------------------------------------------------------------


class BackendRegistry:
    """Thread-safe registry of compilation backends and target capabilities.

    Supports canonical target names, target aliases (e.g. ``"wasm32"`` ->
    ``"wasm"``), parameterized target specs (e.g. ``"cuda:sm_90a"`` ->
    ``"cuda"``), runtime registration of custom targets, and lazy discovery
    of third-party backends via the ``loopty.backends`` entry-point group.
    """

    def __init__(
        self,
        *,
        load_builtins: bool = True,
        entry_point_group: str | None = ENTRY_POINT_GROUP,
    ) -> None:
        self._lock = threading.RLock()
        self._backends: dict[str, Backend] = {}
        self._aliases: dict[str, str] = {}
        self._lowering_backends: dict[str, LoweringBackend] = {}
        self._entry_point_group = entry_point_group
        self._entry_points_loaded = False
        if load_builtins:
            for backend in _builtin_backends():
                self.register(backend)
            self.register_lowering_backend(LIRBackend())
            self.register_lowering_backend(LoopyBackend())

    def register(
        self,
        backend_or_caps: Backend | TargetCaps | Any,
        *,
        replace: bool = False,
    ) -> Backend:
        """Register a :class:`Backend` or :class:`TargetCaps` and its aliases."""
        backend = _coerce_backend(backend_or_caps)
        canonical = _normalize_key(backend.name)
        caps_name = _normalize_key(backend.caps.name)
        if canonical != caps_name:
            raise ValueError(
                f"backend name {backend.name!r} does not match "
                f"caps.name {backend.caps.name!r}"
            )
        alias_keys = tuple(
            _normalize_key(a)
            for a in backend.caps.aliases
            if _normalize_key(a) != canonical
        )
        with self._lock:
            if not replace:
                if canonical in self._backends or canonical in self._aliases:
                    raise ValueError(f"target {canonical!r} is already registered")
                for alias in alias_keys:
                    if alias in self._backends or alias in self._aliases:
                        raise ValueError(
                            f"alias {alias!r} for target {canonical!r} is "
                            "already registered"
                        )
            else:
                # Clear stale aliases owned by the previous registration.
                for stale in [
                    a for a, owner in self._aliases.items() if owner == canonical
                ]:
                    del self._aliases[stale]
            self._backends[canonical] = backend
            for alias in alias_keys:
                self._aliases[alias] = canonical
        return backend

    def unregister(self, target: str) -> None:
        """Remove a registered target (and its aliases) by canonical name or alias."""
        key = _normalize_key(target)
        with self._lock:
            canonical = self._aliases.get(key, key)
            if canonical not in self._backends:
                raise KeyError(
                    f"unknown target {target!r}; registered: {', '.join(self.names())}"
                )
            del self._backends[canonical]
            for alias in [
                a for a, owner in self._aliases.items() if owner == canonical
            ]:
                del self._aliases[alias]

    def discover_entry_points(
        self,
        group: str | None = None,
        *,
        replace: bool = False,
    ) -> tuple[str, ...]:
        """Load backends advertised under Python entry-point ``group``."""
        ep_group = self._entry_point_group if group is None else group
        if not ep_group:
            self._entry_points_loaded = True
            return ()
        added: list[str] = []
        with self._lock:
            self._entry_points_loaded = True
            eps = importlib.metadata.entry_points(group=ep_group)
            for ep in eps:
                loaded = ep.load()
                if isinstance(loaded, type) or (
                    callable(loaded)
                    and not isinstance(loaded, TargetCaps)
                    and not isinstance(getattr(loaded, "caps", None), TargetCaps)
                ):
                    obj = loaded()
                else:
                    obj = loaded
                backend = self.register(obj, replace=replace)
                added.append(_normalize_key(backend.name))
        return tuple(sorted(added))

    def _ensure_entry_points(self) -> None:
        if not self._entry_points_loaded and self._entry_point_group:
            self.discover_entry_points()

    def _resolve_locked(self, key: str) -> Backend | None:
        canonical = self._aliases.get(key, key)
        backend = self._backends.get(canonical)
        if backend is not None:
            return backend
        # Parameterized target spec, e.g. "cuda:sm_90a" -> "cuda".
        if ":" in key:
            base = key.split(":", 1)[0].strip()
            base_canonical = self._aliases.get(base, base)
            return self._backends.get(base_canonical)
        return None

    def get(self, target: str) -> Backend:
        """Return the :class:`Backend` for ``target`` (name, alias, or spec)."""
        key = _normalize_key(target)
        with self._lock:
            backend = self._resolve_locked(key)
            if backend is None and not self._entry_points_loaded:
                self._ensure_entry_points()
                backend = self._resolve_locked(key)
            if backend is None:
                known = ", ".join(sorted(self._backends))
                raise KeyError(
                    f"unknown target {target!r}; registered targets: {known}"
                )
            return backend

    def caps(self, target: str) -> TargetCaps:
        """Return the :class:`TargetCaps` for ``target``."""
        return self.get(target).caps

    def is_available(self, target: str) -> tuple[bool, str]:
        """Return ``(available, reason)`` for ``target``."""
        return self.get(target).is_available()

    def names(self) -> tuple[str, ...]:
        """Return all registered canonical target names in sorted order."""
        with self._lock:
            self._ensure_entry_points()
            return tuple(sorted(self._backends))

    def available(self) -> tuple[str, ...]:
        """Return canonical names of registered targets available on this host."""
        with self._lock:
            self._ensure_entry_points()
            return tuple(
                name
                for name in sorted(self._backends)
                if self._backends[name].is_available()[0]
            )

    def register_lowering_backend(
        self,
        backend: LoweringBackend,
        *,
        replace: bool = False,
    ) -> LoweringBackend:
        """Register a peer lowering backend (e.g. ``"lir"`` or ``"loopy"``)."""
        if not isinstance(backend, LoweringBackend):
            raise TypeError(
                "expected a LoweringBackend implementation; "
                f"got {type(backend).__name__}"
            )
        canonical = _normalize_key(backend.name)
        with self._lock:
            if not replace and canonical in self._lowering_backends:
                raise ValueError(
                    f"lowering backend {canonical!r} is already registered"
                )
            self._lowering_backends[canonical] = backend
        return backend

    def get_lowering_backend(self, name: str) -> LoweringBackend:
        """Return a registered peer lowering backend (e.g. ``"lir"``/``"loopy"``)."""
        key = _normalize_key(name)
        with self._lock:
            backend = self._lowering_backends.get(key)
            if backend is None:
                known = ", ".join(sorted(self._lowering_backends))
                raise KeyError(
                    f"unknown lowering backend {name!r}; registered: {known}"
                )
            return backend

    def lowering_backends(self) -> tuple[str, ...]:
        """Return all registered peer lowering backend names in sorted order."""
        with self._lock:
            return tuple(sorted(self._lowering_backends))

    def has_lowering_backend(self, name: str) -> bool:
        if not isinstance(name, str) or not name.strip():
            return False
        key = name.strip().lower()
        with self._lock:
            return key in self._lowering_backends

    def __contains__(self, target: object) -> bool:
        if not isinstance(target, str) or not target.strip():
            return False
        key = target.strip().lower()
        with self._lock:
            if self._resolve_locked(key) is not None:
                return True
            if not self._entry_points_loaded:
                self._ensure_entry_points()
                return self._resolve_locked(key) is not None
            return False


#: Process-wide default backend registry pre-populated with Loopty's built-ins.
DEFAULT_REGISTRY = BackendRegistry()


def get_target_caps(target: str) -> TargetCaps:
    """Return the :class:`TargetCaps` for ``target`` from ``DEFAULT_REGISTRY``."""
    return DEFAULT_REGISTRY.caps(target)


def get_backend(target: str) -> Backend:
    """Return the :class:`Backend` for ``target`` from ``DEFAULT_REGISTRY``."""
    return DEFAULT_REGISTRY.get(target)


def register_backend(
    backend_or_caps: Backend | TargetCaps | Any,
    *,
    replace: bool = False,
) -> Backend:
    """Register a custom :class:`Backend` or :class:`TargetCaps` globally."""
    return DEFAULT_REGISTRY.register(backend_or_caps, replace=replace)


def list_targets() -> tuple[str, ...]:
    """Return all registered canonical target names in sorted order."""
    return DEFAULT_REGISTRY.names()


def is_target_available(target: str) -> tuple[bool, str]:
    """Return ``(available, reason)`` for ``target`` on the current host."""
    return DEFAULT_REGISTRY.is_available(target)


def get_lowering_backend(name: str) -> LoweringBackend:
    """Return peer lowering backend ``name`` (``"lir"`` or ``"loopy"``)."""
    return DEFAULT_REGISTRY.get_lowering_backend(name)


def list_lowering_backends() -> tuple[str, ...]:
    """Return registered peer lowering backend names (e.g. ``('lir', 'loopy')``)."""
    return DEFAULT_REGISTRY.lowering_backends()


def register_lowering_backend(
    backend: LoweringBackend,
    *,
    replace: bool = False,
) -> LoweringBackend:
    """Register a custom peer :class:`LoweringBackend` globally."""
    return DEFAULT_REGISTRY.register_lowering_backend(backend, replace=replace)
