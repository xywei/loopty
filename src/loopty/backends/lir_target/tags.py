# SPDX-License-Identifier: MIT
"""Custom ``pytools.tag.Tag`` subclasses and mangled intrinsics for ``LIRTarget``.

All tags subclass :class:`pytools.tag.Tag` (NOT ``InameImplementationTag``), so
``loopy`` preserves them untouched through polyhedral scheduling, tiling,
fusing, and ISL AST generation while :class:`~loopty.backends.lir_target.LIRASTBuilder`
forwards them onto :class:`~loopty.ir.lir.LIRFor`, :class:`~loopty.ir.lir.LIRParam`,
and :class:`~loopty.ir.lir.LIRStore` metadata.

Hardware intrinsics (``fma``, ``rsqrt``, ``sincos``, AVX-512 BF16/VNNI,
CUDA ``mma.sync`` / ``dmma`` / ``wgmma`` / ``mbarrier``, WASM SIMD128, and
arbitrary user-supplied ``static inline`` helpers) register cleanly through
``loopy``'s official :class:`loopy.CallMangleInfo` / :class:`loopy.ScalarCallable`
and preamble generator extension hooks without forking ``loopy``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from constantdict import constantdict
from pytools.tag import Tag

from loopty.ir.lir import LIRType

if TYPE_CHECKING:
    import loopy as lp

__all__ = [
    "BUILTIN_INTRINSICS",
    "IntrinsicSpec",
    "LooptyIntrinsicCallable",
    "LooptyIntrinsicTag",
    "LooptyNoAliasTag",
    "LooptyOmpSimdTag",
    "LooptyOmpTag",
    "LooptyPrefetchTag",
    "LooptySimdTag",
    "LooptyUnrollTag",
    "make_mangle_info",
    "register_loopty_intrinsics",
]


# ---------------------------------------------------------------------------
# Custom pytools.tag.Tag Subclasses (Preserved Through loopy Scheduling)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LooptySimdTag(Tag):
    """Marks a loop iname for SIMD vectorization with ``width`` lanes."""

    width: int = 4

    def __post_init__(self) -> None:
        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or self.width < 1
        ):
            raise ValueError(
                f"LooptySimdTag width must be a positive int, got {self.width!r}"
            )


@dataclass(frozen=True)
class LooptyOmpSimdTag(LooptySimdTag):
    """Marks a loop iname for OpenMP SIMD vectorization (``#pragma omp simd``)."""

    safelen: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.safelen is not None and (
            not isinstance(self.safelen, int)
            or isinstance(self.safelen, bool)
            or self.safelen < 1
        ):
            raise ValueError(
                f"LooptyOmpSimdTag safelen must be a positive int or None, "
                f"got {self.safelen!r}"
            )


@dataclass(frozen=True)
class LooptyOmpTag(Tag):
    """Marks a loop iname for OpenMP parallel execution."""

    schedule: str = "static"
    chunk: int | None = None

    def __post_init__(self) -> None:
        valid = ("static", "dynamic", "guided", "auto", "runtime", "worksteal")
        if self.schedule not in valid:
            raise ValueError(
                f"LooptyOmpTag schedule must be one of {valid}, got {self.schedule!r}"
            )
        if self.chunk is not None and (
            not isinstance(self.chunk, int)
            or isinstance(self.chunk, bool)
            or self.chunk < 1
        ):
            raise ValueError(
                f"LooptyOmpTag chunk must be a positive int or None, got {self.chunk!r}"
            )


@dataclass(frozen=True)
class LooptyUnrollTag(Tag):
    """Marks a loop iname for compiler unroll pragma emission."""

    factor: int = 4

    def __post_init__(self) -> None:
        if (
            not isinstance(self.factor, int)
            or isinstance(self.factor, bool)
            or self.factor < 1
        ):
            raise ValueError(
                f"LooptyUnrollTag factor must be a positive int, got {self.factor!r}"
            )


@dataclass(frozen=True)
class LooptyPrefetchTag(Tag):
    """Marks a loop or instruction with software prefetch hints."""

    locality: int = 3
    rw: int = 0
    distance: int = 0

    def __post_init__(self) -> None:
        if self.locality not in (0, 1, 2, 3):
            raise ValueError(
                f"LooptyPrefetchTag locality must be in 0..3, got {self.locality!r}"
            )
        if self.rw not in (0, 1):
            raise ValueError(
                f"LooptyPrefetchTag rw must be 0 (read) or 1 (write), got {self.rw!r}"
            )


@dataclass(frozen=True)
class LooptyNoAliasTag(Tag):
    """Marks an argument or store as strictly non-aliasing (``__restrict__``)."""


@dataclass(frozen=True)
class LooptyIntrinsicTag(Tag):
    """Associates an instruction or callable with a named target intrinsic."""

    name: str
    preamble: str = ""
    target_name: str | None = None


# ---------------------------------------------------------------------------
# Intrinsic Specification & CallMangleInfo Helpers
# ---------------------------------------------------------------------------


def _dtype_to_np(dtype: Any) -> np.dtype[Any]:
    """Normalize a Loopty/LIR/NumPy/loopy dtype into :class:`numpy.dtype`."""
    if isinstance(dtype, np.dtype):
        return dtype
    if isinstance(dtype, LIRType):
        mapping = {
            "f32": np.float32,
            "f64": np.float64,
            "i8": np.int8,
            "i16": np.int16,
            "i32": np.int32,
            "i64": np.int64,
            "u8": np.uint8,
            "u16": np.uint16,
            "u32": np.uint32,
            "u64": np.uint64,
            "bool": np.bool_,
            "complex64": np.complex64,
            "complex128": np.complex128,
        }
        return np.dtype(mapping[dtype.scalar])
    if hasattr(dtype, "numpy_dtype"):
        return np.dtype(dtype.numpy_dtype)
    if isinstance(dtype, str):
        lir_ty = LIRType.from_dtype(dtype)
        return _dtype_to_np(lir_ty)
    return np.dtype(dtype)


def make_mangle_info(
    target_name: str,
    result_dtypes: Sequence[Any],
    arg_dtypes: Sequence[Any],
) -> Any:
    """Build a :class:`loopy.CallMangleInfo` from Loopty/LIR/NumPy dtypes."""
    import loopy as lp
    from loopy.types import to_loopy_type

    res = tuple(to_loopy_type(_dtype_to_np(dt)) for dt in result_dtypes)
    args = tuple(to_loopy_type(_dtype_to_np(dt)) for dt in arg_dtypes)
    return lp.CallMangleInfo(
        target_name=target_name,
        result_dtypes=res,
        arg_dtypes=args,
    )


@dataclass(frozen=True)
class IntrinsicSpec:
    """Picklable specification of a mangled intrinsic + optional C/GPU preamble.

    Attributes
    ----------
    name:
        Logical name called inside ``loopy`` expressions (e.g. ``"fma"``,
        ``"rsqrt"``, ``"my_fast_step"``).
    target_name:
        Emitted target symbol name (defaults to ``name`` when omitted, or
        suffixed for f32 when ``f32_target_name`` is set).
    n_args:
        Expected number of positional arguments (or ``None`` to accept any).
    arg_dtypes:
        Optional fixed tuple of argument dtype names (e.g. ``("f64", "f64")``).
        When ``None``, the intrinsic is polymorphic over floating/integer inputs.
    result_dtype:
        Optional fixed result dtype name (e.g. ``"f64"``). When ``None``,
        inferred via ``np.result_type`` of the argument dtypes.
    f32_target_name:
        Optional alternate C symbol used when specialized on ``float32``
        (e.g. ``"fmaf"`` for ``"fma"``).
    preamble:
        Optional C99/CUDA/WASM preamble snippet (``#include ...`` or
        ``static inline ...``) emitted once in the translation unit.
    preamble_key:
        Sort/deduplication key for ``loopy`` preamble emission.
    isa_family:
        Informational tag (``"c99"``, ``"avx512_bf16"``, ``"avx512_vnni"``,
        ``"cuda"``, ``"wasm_simd128"``, ``"custom"``).
    """

    name: str
    target_name: str | None = None
    n_args: int | None = None
    arg_dtypes: tuple[str, ...] | None = None
    result_dtype: str | None = None
    f32_target_name: str | None = None
    preamble: str = ""
    preamble_key: str | None = None
    isa_family: str = "c99"

    def resolve_mangle_info(
        self,
        observed_arg_dtypes: Sequence[Any],
    ) -> Any:
        """Resolve a :class:`loopy.CallMangleInfo` for ``observed_arg_dtypes``."""
        if self.n_args is not None and len(observed_arg_dtypes) != self.n_args:
            raise ValueError(
                f"Intrinsic {self.name!r} expects {self.n_args} arguments, "
                f"got {len(observed_arg_dtypes)}"
            )

        if self.arg_dtypes is not None:
            resolved_args = tuple(_dtype_to_np(dt) for dt in self.arg_dtypes)
        else:
            resolved_args = tuple(_dtype_to_np(dt) for dt in observed_arg_dtypes)

        if self.result_dtype is not None:
            resolved_res = (_dtype_to_np(self.result_dtype),)
        elif resolved_args:
            resolved_res = (np.result_type(*resolved_args),)
        else:
            resolved_res = (np.dtype(np.float64),)

        tgt = self.target_name or self.name
        if self.f32_target_name is not None and resolved_res[0] == np.dtype(np.float32):
            tgt = self.f32_target_name

        return make_mangle_info(tgt, resolved_res, resolved_args)

    def to_callable(self) -> LooptyIntrinsicCallable:
        """Construct a picklable :class:`LooptyIntrinsicCallable` for ``loopy``."""
        return LooptyIntrinsicCallable(spec=self)


# ---------------------------------------------------------------------------
# Built-in Hardware Intrinsic Catalog
# ---------------------------------------------------------------------------

_RSQRT_PREAMBLE = """\
static inline double loopty_rsqrt_f64(double x) {
    return 1.0 / sqrt(x);
}
static inline float loopty_rsqrt_f32(float x) {
    return 1.0f / sqrtf(x);
}"""

_SINCOS_SIN_PREAMBLE = """\
static inline double loopty_sincos_sum_f64(double x) {
    return sin(x) + cos(x);
}"""

_AVX512_BF16_PREAMBLE = """\
/* AVX-512 BF16 dot-product hook (_mm512_dpbf16_ps) */
#if defined(__AVX512BF16__)
#include <immintrin.h>
#endif"""

_AVX512_VNNI_PREAMBLE = """\
/* AVX-512 VNNI int8 dot-product hook (_mm512_dpbusd_epi32) */
#if defined(__AVX512VNNI__)
#include <immintrin.h>
#endif"""

_CUDA_MMA_PREAMBLE = """\
/* CUDA Tensor Core mma.sync / dmma / wgmma / mbarrier intrinsic hooks */
#if defined(__CUDA_ARCH__)
#include <cuda_fp16.h>
#endif"""

_WASM_SIMD128_PREAMBLE = """\
/* WebAssembly SIMD128 intrinsic hook */
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif"""


BUILTIN_INTRINSICS: Mapping[str, IntrinsicSpec] = {
    "fma": IntrinsicSpec(
        name="fma",
        target_name="fma",
        f32_target_name="fmaf",
        n_args=3,
        preamble="#include <math.h>",
        preamble_key="10_loopty_fma",
        isa_family="c99",
    ),
    "rsqrt": IntrinsicSpec(
        name="rsqrt",
        target_name="loopty_rsqrt_f64",
        f32_target_name="loopty_rsqrt_f32",
        n_args=1,
        preamble=_RSQRT_PREAMBLE,
        preamble_key="35_loopty_rsqrt",
        isa_family="c99",
    ),
    "sincos_sum": IntrinsicSpec(
        name="sincos_sum",
        target_name="loopty_sincos_sum_f64",
        n_args=1,
        arg_dtypes=("f64",),
        result_dtype="f64",
        preamble=_SINCOS_SIN_PREAMBLE,
        preamble_key="35_loopty_sincos",
        isa_family="c99",
    ),
    "avx512_dpbf16_ps": IntrinsicSpec(
        name="avx512_dpbf16_ps",
        target_name="_mm512_dpbf16_ps",
        n_args=3,
        preamble=_AVX512_BF16_PREAMBLE,
        preamble_key="36_loopty_avx512_bf16",
        isa_family="avx512_bf16",
    ),
    "avx512_dpbusd_epi32": IntrinsicSpec(
        name="avx512_dpbusd_epi32",
        target_name="_mm512_dpbusd_epi32",
        n_args=3,
        preamble=_AVX512_VNNI_PREAMBLE,
        preamble_key="36_loopty_avx512_vnni",
        isa_family="avx512_vnni",
    ),
    "cuda_mma_sync": IntrinsicSpec(
        name="cuda_mma_sync",
        target_name="loopty_cuda_mma_sync",
        n_args=3,
        preamble=_CUDA_MMA_PREAMBLE,
        preamble_key="37_loopty_cuda_mma",
        isa_family="cuda",
    ),
    "cuda_dmma_sync": IntrinsicSpec(
        name="cuda_dmma_sync",
        target_name="loopty_cuda_dmma_sync",
        n_args=3,
        arg_dtypes=("f64", "f64", "f64"),
        result_dtype="f64",
        preamble=_CUDA_MMA_PREAMBLE,
        preamble_key="37_loopty_cuda_dmma",
        isa_family="cuda",
    ),
    "cuda_wgmma_mma_async": IntrinsicSpec(
        name="cuda_wgmma_mma_async",
        target_name="loopty_cuda_wgmma_mma_async",
        n_args=3,
        preamble=_CUDA_MMA_PREAMBLE,
        preamble_key="37_loopty_cuda_wgmma",
        isa_family="cuda",
    ),
    "cuda_mbarrier_arrive": IntrinsicSpec(
        name="cuda_mbarrier_arrive",
        target_name="loopty_cuda_mbarrier_arrive",
        n_args=1,
        arg_dtypes=("i64",),
        result_dtype="i64",
        preamble=_CUDA_MMA_PREAMBLE,
        preamble_key="37_loopty_cuda_mbarrier",
        isa_family="cuda",
    ),
    "wasm_f64x2_fma": IntrinsicSpec(
        name="wasm_f64x2_fma",
        target_name="loopty_wasm_f64x2_fma",
        n_args=3,
        arg_dtypes=("f64", "f64", "f64"),
        result_dtype="f64",
        preamble=_WASM_SIMD128_PREAMBLE,
        preamble_key="38_loopty_wasm_simd128",
        isa_family="wasm_simd128",
    ),
}


# ---------------------------------------------------------------------------
# Picklable loopy.ScalarCallable Adapter for Mangled Intrinsics
# ---------------------------------------------------------------------------


def _make_intrinsic_callable_class() -> type:
    """Create the ``ScalarCallable`` subclass lazily so ``loopy`` stays lazy."""
    from loopy.kernel.function_interface import ScalarCallable, ValueArgDescriptor

    @dataclass(frozen=True, init=False)
    class _LooptyIntrinsicCallable(ScalarCallable):
        spec: IntrinsicSpec

        def __init__(
            self,
            spec: IntrinsicSpec,
            arg_id_to_dtype: Mapping[int | str, Any] | None = None,
            arg_id_to_descr: Mapping[int | str, Any] | None = None,
            name_in_target: str | None = None,
            name: str | None = None,
        ) -> None:
            super().__init__(
                name=name or spec.name,
                arg_id_to_dtype=arg_id_to_dtype,
                arg_id_to_descr=arg_id_to_descr,
                name_in_target=name_in_target or spec.target_name or spec.name,
            )
            object.__setattr__(self, "spec", spec)

        def copy(self, **kwargs: Any) -> _LooptyIntrinsicCallable:
            return replace(self, **kwargs)

        def with_types(
            self,
            arg_id_to_dtype: Mapping[int | str, Any],
            clbl_inf_ctx: Any,
        ) -> tuple[_LooptyIntrinsicCallable, Any]:
            pos_dtypes = {
                int(k): v
                for k, v in arg_id_to_dtype.items()
                if isinstance(k, int) and k >= 0 and v is not None
            }
            expected_n = self.spec.n_args
            if expected_n is None and self.spec.arg_dtypes is not None:
                expected_n = len(self.spec.arg_dtypes)
            if expected_n is not None and len(pos_dtypes) < expected_n:
                return (
                    self.copy(arg_id_to_dtype=constantdict(arg_id_to_dtype)),
                    clbl_inf_ctx,
                )
            if not pos_dtypes:
                return (
                    self.copy(arg_id_to_dtype=constantdict(arg_id_to_dtype)),
                    clbl_inf_ctx,
                )

            ordered_args = [pos_dtypes[i] for i in sorted(pos_dtypes)]
            mangle = self.spec.resolve_mangle_info(ordered_args)
            new_map: dict[int | str, Any] = {
                i: dt for i, dt in enumerate(mangle.arg_dtypes)
            }
            for r_idx, r_dt in enumerate(mangle.result_dtypes):
                new_map[-(r_idx + 1)] = r_dt

            return (
                self.copy(
                    name_in_target=mangle.target_name,
                    arg_id_to_dtype=constantdict(new_map),
                ),
                clbl_inf_ctx,
            )

        def with_descrs(
            self,
            arg_id_to_descr: Mapping[int, Any],
            clbl_inf_ctx: Any,
        ) -> tuple[_LooptyIntrinsicCallable, Any]:
            descrs = dict(arg_id_to_descr)
            descrs[-1] = ValueArgDescriptor()
            return self.copy(arg_id_to_descr=constantdict(descrs)), clbl_inf_ctx

        def generate_preambles(self, target: Any) -> Iterator[tuple[str, str]]:
            if self.spec.preamble:
                key = self.spec.preamble_key or f"45_loopty_intrinsic_{self.spec.name}"
                yield (key, self.spec.preamble)

        def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
            return (
                LooptyIntrinsicCallable,
                (
                    self.spec,
                    (
                        dict(self.arg_id_to_dtype)
                        if self.arg_id_to_dtype is not None
                        else None
                    ),
                    (
                        dict(self.arg_id_to_descr)
                        if self.arg_id_to_descr is not None
                        else None
                    ),
                    self.name_in_target,
                ),
            )

    return _LooptyIntrinsicCallable


class _LazyIntrinsicCallableFactory:
    """Picklable constructor forwarding to the cached ``ScalarCallable`` subclass."""

    _cls: type | None = None

    @classmethod
    def get_cls(cls) -> type:
        if cls._cls is None:
            cls._cls = _make_intrinsic_callable_class()
        return cls._cls

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.get_cls()(*args, **kwargs)


def LooptyIntrinsicCallable(
    spec: IntrinsicSpec,
    arg_id_to_dtype: Mapping[int | str, Any] | None = None,
    arg_id_to_descr: Mapping[int | str, Any] | None = None,
    name_in_target: str | None = None,
) -> Any:
    """Create a ``loopy.ScalarCallable`` backed by :class:`IntrinsicSpec`."""
    cd_dtypes = constantdict(arg_id_to_dtype) if arg_id_to_dtype is not None else None
    cd_descrs = constantdict(arg_id_to_descr) if arg_id_to_descr is not None else None
    return _LazyIntrinsicCallableFactory.get_cls()(
        spec=spec,
        arg_id_to_dtype=cd_dtypes,
        arg_id_to_descr=cd_descrs,
        name_in_target=name_in_target,
    )


_BUILTIN_INTRINSICS_TUPLE: tuple[IntrinsicSpec, ...] = tuple(
    BUILTIN_INTRINSICS[k] for k in sorted(BUILTIN_INTRINSICS)
)


def normalize_intrinsics(
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    *,
    include_builtins: bool = False,
) -> tuple[IntrinsicSpec, ...]:
    """Normalize intrinsic names/specs into a deduplicated tuple."""
    if not intrinsics:
        return _BUILTIN_INTRINSICS_TUPLE if include_builtins else ()
    by_name: dict[str, IntrinsicSpec] = {}
    if include_builtins:
        by_name.update(BUILTIN_INTRINSICS)

    items: Iterable[IntrinsicSpec | str]
    if isinstance(intrinsics, Mapping):
        items = intrinsics.values()
    else:
        items = intrinsics

    for item in items:
        if isinstance(item, str):
            if item not in BUILTIN_INTRINSICS:
                raise KeyError(
                    f"Unknown built-in Loopty intrinsic {item!r}; "
                    f"available: {sorted(BUILTIN_INTRINSICS)}"
                )
            spec = BUILTIN_INTRINSICS[item]
        elif isinstance(item, IntrinsicSpec):
            spec = item
        else:
            raise TypeError(
                f"Expected IntrinsicSpec or built-in name, got {type(item).__name__}"
            )
        by_name[spec.name] = spec

    return tuple(by_name[k] for k in sorted(by_name))


def register_loopty_intrinsics(
    t_unit: lp.TranslationUnit,
    intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
    *,
    include_builtins: bool = True,
    redefining_not_ok: bool = False,
) -> lp.TranslationUnit:
    """Register Loopty mangled intrinsics and their preambles on ``t_unit``.

    Accepts built-in names (``"fma"``, ``"rsqrt"``, ``"avx512_dpbf16_ps"``,
    ``"cuda_mma_sync"``, ``"wasm_f64x2_fma"``, ...) and custom
    :class:`IntrinsicSpec` instances.
    """
    import loopy as lp

    specs = normalize_intrinsics(intrinsics, include_builtins=include_builtins)
    out = t_unit
    for spec in specs:
        out = lp.register_callable(
            out,
            spec.name,
            LooptyIntrinsicCallable(spec),
            redefining_not_ok=redefining_not_ok,
        )
    return out
