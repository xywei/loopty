# SPDX-License-Identifier: MIT
"""Zero-copy native host C execution runtime for Loopty ``target="c"`` schedules.

Compiles verified Loopty :class:`~loopty.schedule.Schedule` objects into
content-addressed native shared libraries cached via :mod:`loopty.backends.disk_cache`
and invokes them directly over host NumPy buffers with zero-copy :mod:`ctypes`
pointer passing — eliminating Python/C-extension marshaling and device copy
overhead.

Design invariants:
- Imports only the Python standard library at module load time (preserving
  Loopty's zero-heavy-import startup boundary).
- Reuses :mod:`loopty.backends.disk_cache` (Tier 1 ``native_libs/``) and
  :mod:`loopty.backends.toolchain` for cross-process persistent caching and compiler
  fingerprinting.
- Supports real, integer, boolean, and complex (``complex64``/``complex128``)
  arrays and scalars (via an ISO C99 complex-scalar ABI shim when needed),
  strided NumPy views (``<arr>_stride<ax>``), ragged CSR :class:`~loopty.Rows`
  buffers, zero-length safe dummy pointers, promoted body-local heap
  temporaries backed by :class:`HostScratchPool`, automatic
  :meth:`~NativeCKernel.checking_once`, and shape-binding fast paths.
"""

from __future__ import annotations

import atexit as atexit
import contextlib as contextlib
import ctypes as ctypes
import hashlib as hashlib
import importlib as importlib
import inspect as inspect
import json as json
import math as math
import os as os
import pickle as pickle
import platform as platform
import re as re
import shutil as shutil
import subprocess as subprocess
import sys as sys
import tempfile as tempfile
import threading as threading
from collections.abc import (
    Callable as Callable,
)
from collections.abc import (
    Mapping as Mapping,
)
from collections.abc import (
    Sequence as Sequence,
)
from dataclasses import (
    dataclass as dataclass,
)
from dataclasses import (
    fields as fields,
)
from dataclasses import (
    is_dataclass as is_dataclass,
)
from functools import (
    lru_cache as lru_cache,
)
from functools import (
    partial as partial,
)
from pathlib import Path as Path
from typing import (
    TYPE_CHECKING as TYPE_CHECKING,
)
from typing import (
    Any as Any,
)

from loopty.backends.hooks import cross_check_asked as cross_check_asked

from .binding import (
    BoundNativeCKernel,
    HostScratchPool,
)
from .binding import (
    _build_schedule_binding_metadata as _build_schedule_binding_metadata,
)
from .binding import (
    _eval_axis_extent as _eval_axis_extent,
)
from .binding import (
    _extent_free_names as _extent_free_names,
)
from .binding import (
    _parse_affine_extent as _parse_affine_extent,
)
from .binding import (
    _render_extent as _render_extent,
)
from .binding import (
    _strides_compatible as _strides_compatible,
)
from .binding import (
    _unwrap_host_array as _unwrap_host_array,
)
from .build import (
    _FOUND_AGAIN as _FOUND_AGAIN,
)
from .build import (
    _LOADED_DIAG_META as _LOADED_DIAG_META,
)
from .build import (
    _LOADED_LIB_CACHE as _LOADED_LIB_CACHE,
)
from .build import (
    _SCHEDULE_KERNEL_CACHE as _SCHEDULE_KERNEL_CACHE,
)
from .build import (
    _build_alone as _build_alone,
)
from .build import (
    _build_contract as _build_contract,
)
from .build import (
    _called as _called,
)
from .build import (
    _check_basis_again as _check_basis_again,
)
from .build import (
    _constants_of as _constants_of,
)
from .build import (
    _digest_of as _digest_of,
)
from .build import (
    _emit_schedule_c_source as _emit_schedule_c_source,
)
from .build import (
    _file_name as _file_name,
)
from .build import (
    _from_disk as _from_disk,
)
from .build import (
    _handle as _handle,
)
from .build import (
    _hold as _hold,
)
from .build import (
    _in_this_process as _in_this_process,
)
from .build import (
    _keep as _keep,
)
from .build import (
    _load_kept as _load_kept,
)
from .build import (
    _Loaded as _Loaded,
)
from .build import (
    _part as _part,
)
from .build import (
    _pickled as _pickled,
)
from .build import (
    _place as _place,
)
from .build import (
    _resolve_compile_flags as _resolve_compile_flags,
)
from .build import (
    _run_compiler as _run_compiler,
)
from .build import (
    _stored as _stored,
)
from .build import (
    _Unit as _Unit,
)
from .build import (
    _unit_of as _unit_of,
)
from .build import (
    cached_native_c_kernel,
    compile_kernel,
    compile_native_c,
)
from .compiler import (
    _C_ENTRY_RE as _C_ENTRY_RE,
)
from .compiler import (
    _C_TYPE_TO_DTYPE_NAME as _C_TYPE_TO_DTYPE_NAME,
)
from .compiler import (
    _CACHE_LOCK as _CACHE_LOCK,
)
from .compiler import (
    _COMPILER_PROBE_CACHE as _COMPILER_PROBE_CACHE,
)
from .compiler import (
    _DTYPE_NAME_TO_CTYPES as _DTYPE_NAME_TO_CTYPES,
)
from .compiler import (
    _DUMMY_BUF_LOCK as _DUMMY_BUF_LOCK,
)
from .compiler import (
    _DUMMY_BUFS as _DUMMY_BUFS,
)
from .compiler import (
    _EPHEMERAL_DIR as _EPHEMERAL_DIR,
)
from .compiler import (
    _SHARED_LIB_SUFFIX as _SHARED_LIB_SUFFIX,
)
from .compiler import (
    _STRIDE_PARAM_RE as _STRIDE_PARAM_RE,
)
from .compiler import (
    CompilerCapabilities,
    CParamSpec,
    NativeCUnavailableError,
    NotKept,
    clear_native_c_cache,
    find_c_compiler,
    host_cpu_fingerprint,
    native_c_available,
    parse_c_entrypoint,
    probe_c_compiler,
)
from .compiler import (
    _array_arg_ndim as _array_arg_ndim,
)
from .compiler import (
    _build_complex_scalar_shim as _build_complex_scalar_shim,
)
from .compiler import (
    _dtype_to_c_decl as _dtype_to_c_decl,
)
from .compiler import (
    _dummy_ptr as _dummy_ptr,
)
from .compiler import (
    _ephemeral_build_dir as _ephemeral_build_dir,
)
from .compiler import (
    _parse_c_param as _parse_c_param,
)
from .compiler import (
    _run_probe_compile as _run_probe_compile,
)
from .kernel import NativeCKernel

if TYPE_CHECKING:
    from loopty.backends.c_isa_simd import (
        HostCIsa as HostCIsa,
    )
    from loopty.backends.c_isa_simd import (
        detect_host_c_isa as detect_host_c_isa,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "HostCIsa": "loopty.backends.c_isa_simd",
    "detect_host_c_isa": "loopty.backends.c_isa_simd",
}

__all__ = [
    "BoundNativeCKernel",
    "CParamSpec",
    "CompilerCapabilities",
    "HostCIsa",
    "HostScratchPool",
    "NativeCKernel",
    "NativeCUnavailableError",
    "NotKept",
    "cached_native_c_kernel",
    "clear_native_c_cache",
    "compile_kernel",
    "compile_native_c",
    "detect_host_c_isa",
    "find_c_compiler",
    "host_cpu_fingerprint",
    "native_c_available",
    "parse_c_entrypoint",
    "probe_c_compiler",
]


def __getattr__(name: str) -> Any:
    modname = _LAZY_EXPORTS.get(name)
    if modname is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(modname)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})
