"""Pure-NumPy exact quantizers (BF16, TF32, FP8 E4M3FN, NVFP4) and per-box rescaling.

Zero heavy top-level imports (preserves Loopty's lazy import boundary).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .spec import (
    PrecisionPlan,
    PrecisionSpec,
    _check_pos_finite,
    get_precision_spec,
)


def _build_e4m3fn_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 256-entry decode LUT and positive RNE midpoint table for E4M3FN."""
    pos_vals = np.empty(127, dtype=np.float64)
    for code in range(127):
        exp, mant = (code >> 3) & 0xF, code & 0x7
        pos_vals[code] = (
            (mant / 8.0) * (2.0**-6)
            if exp == 0
            else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        )
    lut = np.empty(256, dtype=np.float32)
    lut[:127] = pos_vals.astype(np.float32)
    lut[127] = lut[255] = np.float32(np.nan)
    lut[128:255] = (-pos_vals).astype(np.float32)
    return lut, pos_vals, 0.5 * (pos_vals[:-1] + pos_vals[1:])


_E4M3_DECODE_LUT, _E4M3_POS_VALS, _E4M3_POS_MIDPOINTS = _build_e4m3fn_tables()


_E2M1_POS_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


_E2M1_POS_MIDPOINTS = 0.5 * (_E2M1_POS_VALS[:-1] + _E2M1_POS_VALS[1:])


_E2M1_DECODE_LUT = np.concatenate([_E2M1_POS_VALS, -_E2M1_POS_VALS]).astype(np.float32)


def _rne_lut_encode(
    x: np.ndarray,
    midpoints: np.ndarray,
    max_val: float,
    sign_bit: int,
    nan_code: int | None = None,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    sign = np.where(np.signbit(arr), np.uint8(sign_bit), np.uint8(0))
    is_nan = np.isnan(arr)
    ax = np.where(is_nan, 0.0, np.minimum(np.abs(arr), max_val))
    idx = np.searchsorted(midpoints, ax, side="left")
    safe_idx = np.minimum(idx, len(midpoints) - 1)
    is_tie = (idx < len(midpoints)) & (ax == midpoints[safe_idx])
    code = np.where(is_tie & ((idx & 1) == 1), idx + 1, idx).astype(np.uint8)
    out = sign | code
    return np.where(is_nan, sign | np.uint8(nan_code), out) if nan_code else out


def _encode_e4m3fn_raw(x: np.ndarray) -> np.ndarray:
    return _rne_lut_encode(x, _E4M3_POS_MIDPOINTS, 448.0, 0x80, nan_code=0x7F)


def _decode_e4m3fn_raw(codes: np.ndarray) -> np.ndarray:
    return _E4M3_DECODE_LUT[np.asarray(codes, dtype=np.uint8)]


def _encode_e2m1_nibbles(x: np.ndarray) -> np.ndarray:
    return _rne_lut_encode(x, _E2M1_POS_MIDPOINTS, 6.0, 0x08)


def _round_truncated_f32(x: np.ndarray, shift: int, bias: int, mask: int) -> np.ndarray:
    from loopty.backends.c_isa_simd import as_float32

    f32 = np.ascontiguousarray(as_float32(x))
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(shift)) & np.uint32(1)
    rounded = (u32 + np.uint32(bias) + lsb) & np.uint32(mask)
    qnan = (u32 | np.uint32(0x00400000)) & np.uint32(mask)
    return np.where(is_nan, qnan, rounded).astype(np.uint32).view(np.float32)


def _round_bf16_f32(x: np.ndarray) -> np.ndarray:
    return _round_truncated_f32(x, 16, 0x7FFF, 0xFFFF0000)


def _round_tf32_f32(x: np.ndarray) -> np.ndarray:
    return _round_truncated_f32(x, 13, 0x0FFF, 0xFFFFE000)


def _pad_and_block(
    x: Any, block_size: int
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], int]:
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    if arr.ndim == 0:
        arr = arr.reshape(1)
    pad = (-arr.shape[-1]) % block_size
    if pad:
        padded = np.pad(
            arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)],
            mode="constant", constant_values=0.0,
        )
    else:
        padded = arr
    n_blocks = padded.shape[-1] // block_size
    prefix = padded.shape[:-1]
    return padded.reshape(*prefix, n_blocks, block_size), orig_shape, prefix, n_blocks


def _unblock_and_trim(restored: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    reshaped = restored.reshape(
        *restored.shape[:-2], restored.shape[-2] * restored.shape[-1]
    )
    if not orig_shape:
        return reshaped.reshape(()).astype(np.float32)
    trimmed = reshaped[..., : orig_shape[-1]]
    return np.ascontiguousarray(trimmed.reshape(orig_shape), dtype=np.float32)


@dataclass(frozen=True)
class FP8ScaledBlock:
    """Micro-scaled OCP FP8 E4M3FN quantized tensor."""

    codes: np.ndarray  # uint8, padded shape (..., n_blocks, block_size)
    scales: np.ndarray  # float32, shape (..., n_blocks)
    orig_shape: tuple[int, ...]
    block_size: int = 32

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes)

    def decode(self) -> np.ndarray:
        return decode_fp8_e4m3(self)


def encode_fp8_e4m3(x: Any, *, block_size: int = 32) -> FP8ScaledBlock:
    """Encode an array into micro-scaled FP8 E4M3FN (pure NumPy, exact RNE)."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    blocked, orig_shape, _, _ = _pad_and_block(x, block_size)
    finite_abs = np.where(np.isfinite(blocked), np.abs(blocked), 0.0)
    block_amax = np.max(finite_abs, axis=-1)
    scales = np.where(block_amax > 0.0, block_amax / 448.0, 1.0).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled = blocked / scales.astype(np.float64)[..., None]
    return FP8ScaledBlock(
        codes=_encode_e4m3fn_raw(scaled), scales=scales,
        orig_shape=orig_shape, block_size=block_size,
    )


def decode_fp8_e4m3(block: FP8ScaledBlock) -> np.ndarray:
    """Decode an :class:`FP8ScaledBlock` back to ``float32``."""
    return _unblock_and_trim(
        _decode_e4m3fn_raw(block.codes) * block.scales[..., None], block.orig_shape
    )


@dataclass(frozen=True)
class NVFP4Block:
    """Blackwell NVFP4 quantized tensor: block-16 E2M1 + E4M3FN block scales."""

    packed_data: np.ndarray  # uint8, shape (..., n_blocks, block_size // 2)
    block_scales_e4m3: np.ndarray  # uint8, shape (..., n_blocks)
    tensor_scale: float  # FP32 global tensor scale
    orig_shape: tuple[int, ...]
    block_size: int = 16

    @property
    def nbytes(self) -> int:
        return int(self.packed_data.nbytes + self.block_scales_e4m3.nbytes + 4)

    def decode(self) -> np.ndarray:
        return decode_nvfp4(self)


def encode_nvfp4(x: Any, *, block_size: int = 16) -> NVFP4Block:
    """Encode an array into Blackwell NVFP4 (block-16 E2M1 + E4M3FN scales)."""
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError(
            f"NVFP4 block_size must be a positive even integer, got {block_size}"
        )
    blocked, orig_shape, prefix, n_blocks = _pad_and_block(x, block_size)
    finite_abs = np.where(np.isfinite(blocked), np.abs(blocked), 0.0)
    global_amax = float(np.max(finite_abs)) if finite_abs.size else 0.0
    if global_amax == 0.0:
        return NVFP4Block(
            packed_data=np.zeros((*prefix, n_blocks, block_size // 2), dtype=np.uint8),
            block_scales_e4m3=np.zeros((*prefix, n_blocks), dtype=np.uint8),
            tensor_scale=1.0, orig_shape=orig_shape, block_size=block_size,
        )

    tensor_scale = float(np.float32(global_amax / (6.0 * 448.0)))
    if tensor_scale == 0.0:
        tensor_scale = float(np.finfo(np.float32).tiny)
    bscales_e4m3 = _encode_e4m3fn_raw(
        np.max(finite_abs, axis=-1) / (6.0 * float(tensor_scale))
    )
    eff_scale = float(tensor_scale) * _decode_e4m3fn_raw(bscales_e4m3).astype(
        np.float64
    )
    safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        normalized = np.where(
            eff_scale[..., None] > 0.0, blocked / safe_scale[..., None], 0.0
        )
    nibbles = _encode_e2m1_nibbles(normalized)
    packed = (
        (nibbles[..., 0::2] & np.uint8(0x0F))
        | ((nibbles[..., 1::2] & np.uint8(0x0F)) << np.uint8(4))
    ).astype(np.uint8)
    return NVFP4Block(
        packed_data=packed, block_scales_e4m3=bscales_e4m3,
        tensor_scale=tensor_scale, orig_shape=orig_shape, block_size=block_size,
    )


def decode_nvfp4(block: NVFP4Block) -> np.ndarray:
    """Decode an :class:`NVFP4Block` back to ``float32``."""
    packed = block.packed_data
    nibbles = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    nibbles[..., 0::2] = packed & np.uint8(0x0F)
    nibbles[..., 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    eff_scale = np.float32(block.tensor_scale) * _decode_e4m3fn_raw(
        block.block_scales_e4m3
    )
    return _unblock_and_trim(
        _E2M1_DECODE_LUT[nibbles] * eff_scale[..., None], block.orig_shape
    )


def _normalize_rescale_axes(
    axis: int | tuple[int, ...] | None, ndim: int
) -> tuple[int, ...] | None:
    if axis is None:
        return None
    raw = (axis,) if isinstance(axis, int) else tuple(axis)
    norm: list[int] = []
    for ax in raw:
        if isinstance(ax, bool) or not isinstance(ax, int):
            raise TypeError(f"axis entries must be ints, got {ax!r}")
        idx = ax + ndim if ax < 0 else ax
        if idx < 0 or idx >= ndim:
            raise ValueError(
                f"axis {ax} is out of bounds for array of dimension {ndim}"
            )
        if idx in norm:
            raise ValueError(f"duplicate axis {ax} in axis={axis!r}")
        norm.append(idx)
    return tuple(sorted(norm))


def per_box_rescale(
    x: Any,
    axis: int | tuple[int, ...] | None = -1,
    target_fmt: str | PrecisionSpec = "fp16",
    *,
    target_peak: float = 1.0,
    keepdims: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Rescale each box/slice of ``x`` along ``axis`` to fit ``target_fmt``."""
    _check_pos_finite(target_peak, "target_peak")
    spec = get_precision_spec(target_fmt)
    arr = np.asarray(x)
    is_complex = np.iscomplexobj(arr)
    work = arr.astype(np.complex128 if is_complex else np.float64, copy=False)
    if arr.ndim == 0:
        amax = np.abs(work)
        scale_val = (
            float(amax / target_peak) if (np.isfinite(amax) and amax > 0) else 1.0
        )
        scales_keep = scales_out = np.asarray(scale_val, dtype=np.float64)
    else:
        norm_axes = _normalize_rescale_axes(axis, arr.ndim)
        if arr.size == 0:
            scale_shape = (
                (1,) * arr.ndim
                if norm_axes is None
                else tuple(
                    1 if i in norm_axes else dim for i, dim in enumerate(arr.shape)
                )
            )
            scales_keep = np.ones(scale_shape, dtype=np.float64)
        else:
            finite_abs = np.where(np.isfinite(work), np.abs(work), 0.0)
            amax = np.max(finite_abs, axis=norm_axes, keepdims=True)
            scales_keep = np.where(amax > 0.0, amax / target_peak, 1.0).astype(
                np.float64
            )
        if keepdims:
            scales_out = scales_keep
        elif norm_axes is None:
            scales_out = np.asarray(scales_keep.reshape(()), dtype=np.float64)
        else:
            scales_out = np.squeeze(scales_keep, axis=norm_axes)
    normalized = work / scales_keep
    if is_complex:
        re = quantize_tensor(normalized.real, spec, preserve_storage_dtype=True)
        im = quantize_tensor(normalized.imag, spec, preserve_storage_dtype=True)
        out_dt = np.complex64 if spec.storage_bits <= 32 else np.complex128
        x_scaled = (re.astype(np.float64) + 1j * im.astype(np.float64)).astype(out_dt)
    else:
        x_scaled = quantize_tensor(normalized, spec, preserve_storage_dtype=True)
    return x_scaled, scales_out


def per_box_unscale(
    x_scaled: Any,
    scales: Any,
    axis: int | tuple[int, ...] | None = -1,
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Restore a tensor rescaled by :func:`per_box_rescale` to original units."""
    xs, sc = np.asarray(x_scaled), np.asarray(scales)
    if xs.ndim > 0 and axis is not None:
        norm_axes = _normalize_rescale_axes(axis, xs.ndim)
        if (
            norm_axes is not None
            and 0 < sc.ndim < xs.ndim
            and sc.ndim + len(norm_axes) == xs.ndim
        ):
            sc = np.expand_dims(sc, axis=norm_axes)
    if np.iscomplexobj(xs):
        out_dt = (
            np.complex128
            if np.dtype(dtype) == np.dtype(np.float64)
            else np.dtype(dtype)
        )
        return np.asarray(xs.astype(out_dt) * sc, dtype=out_dt)
    out_dt = np.dtype(dtype)
    return np.asarray(xs.astype(out_dt) * sc.astype(out_dt), dtype=out_dt)


def quantize_tensor(
    x: Any,
    fmt: str | PrecisionSpec | PrecisionPlan,
    *,
    per_box_scale: bool = False,
    axis: int | tuple[int, ...] | None = -1,
    preserve_storage_dtype: bool = False,
    unscaled_fp8: bool = False,
) -> np.ndarray:
    """Quantize a NumPy array to ``fmt`` (exact pure-NumPy emulation)."""
    spec = get_precision_spec(fmt)
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        kw = dict(
            per_box_scale=per_box_scale, axis=axis,
            preserve_storage_dtype=False, unscaled_fp8=unscaled_fp8,
        )
        re, im = quantize_tensor(arr.real, spec, **kw), quantize_tensor(
            arr.imag, spec, **kw
        )
        out_dt = np.complex128 if spec.name == "fp64" else np.complex64
        return (re.astype(np.float64) + 1j * im.astype(np.float64)).astype(out_dt)

    cfmt = spec.compute_fmt
    if per_box_scale and cfmt not in ("fp64", "fp32", "tf32", "nvfp4"):
        if cfmt == "fp8_e4m3" and not unscaled_fp8:
            blk = encode_fp8_e4m3(arr, block_size=spec.block_size or 32)
            return decode_fp8_e4m3(blk)
        x_s, scales = per_box_rescale(arr, axis=axis, target_fmt=spec)
        out_dt = np.float64 if spec.accum_fmt == "fp64" else np.float32
        return per_box_unscale(x_s, scales, axis=axis, dtype=out_dt)

    if cfmt == "fp64":
        return np.asarray(arr, dtype=np.float64)
    if cfmt == "fp32":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.asarray(arr, dtype=np.float32)
    if cfmt == "tf32":
        return _round_tf32_f32(arr)
    if cfmt == "fp16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            f16 = np.asarray(arr, dtype=np.float16)
        if preserve_storage_dtype:
            return f16
        return f16.astype(np.float64 if spec.accum_fmt == "fp64" else np.float32)
    if cfmt == "bf16":
        return _round_bf16_f32(arr)
    if cfmt == "fp8_e4m3":
        if unscaled_fp8:
            return _decode_e4m3fn_raw(_encode_e4m3fn_raw(arr))
        return decode_fp8_e4m3(encode_fp8_e4m3(arr, block_size=spec.block_size or 32))
    if cfmt == "nvfp4":
        return decode_nvfp4(encode_nvfp4(arr, block_size=spec.block_size or 16))
    raise ValueError(f"unsupported precision format {spec.name!r}")
