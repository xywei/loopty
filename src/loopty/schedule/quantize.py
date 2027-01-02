"""Schedule-level block quantization and mixed-precision lowering (Pass #2).

Imports no ``loopy``, ``islpy``, or ``pyopencl`` at module import time so
``import loopty`` remains lazy.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, ClassVar, Literal

import numpy as np

from loopty.schedule.quantize_facts import (
    NotSo,
    Rounding,
    check_kernel,
    check_packed,
    half_step,
    rounded_up,
)

__all__ = [
    "BlockQuant",
    "PackedWeights",
    "QuantizedActivations",
    "QuantizedSchedule",
    "pack_w7a8_r4k16",
    "pack_weights",
    "quantize_activations_q8",
    "quantize_kernel",
    "quantize_layer_map",
    "unpack_w7a8_r4k16",
]

QuantSchemeName = Literal["Q8_0", "Q4_0", "Q4_0_64", "W7A8"]
# scheme -> (weight_bits, zero_point_shift, qmin, qmax, default_group_size)
_SCHEME_INFO: dict[str, tuple[int, int, int, int, int | None]] = {
    "Q8_0": (8, 0, -127, 127, 32),
    "Q4_0": (4, 8, -8, 7, 32),
    "Q4_0_64": (4, 8, -8, 7, 64),
    "W7A8": (7, 64, -64, 63, None),
}
_VALID_SCHEMES = frozenset(_SCHEME_INFO)
#: How activations are rounded.
_ACTIVATION = Rounding(127, -127, 127)


@dataclass(frozen=True)
class BlockQuant:
    """Declarative quantization specification for :meth:`Schedule.quantize`."""

    Q8_0: ClassVar[BlockQuant]
    Q4_0: ClassVar[BlockQuant]
    Q4_0_64: ClassVar[BlockQuant]
    W7A8: ClassVar[BlockQuant]

    scheme: QuantSchemeName = "Q8_0"
    group_size: int | None = None
    row_tile: int = 4
    symmetric: bool = True

    def __post_init__(self) -> None:
        if self.scheme not in _VALID_SCHEMES:
            valid = ", ".join(sorted(_VALID_SCHEMES))
            raise ValueError(
                f"unknown quantization scheme {self.scheme!r}; expected one of: {valid}"
            )
        default_g = _SCHEME_INFO[self.scheme][4]
        resolved_g = default_g if self.group_size is None else int(self.group_size)
        if resolved_g is not None and (resolved_g <= 0 or resolved_g % 2 != 0):
            raise ValueError(
                f"group_size must be a positive even integer, got {resolved_g}"
            )
        if self.row_tile <= 0:
            raise ValueError(f"row_tile must be positive, got {self.row_tile}")
        object.__setattr__(self, "group_size", resolved_g)

    @classmethod
    def from_spec(cls, spec: BlockQuant | str) -> BlockQuant:
        if isinstance(spec, cls):
            return spec
        if isinstance(spec, str):
            norm = spec.strip().upper()
            if norm not in _VALID_SCHEMES:
                raise ValueError(f"unknown quantization scheme {spec!r}")
            return cls(scheme=norm)  # type: ignore[arg-type]
        raise TypeError(f"expected BlockQuant or scheme string, got {spec!r}")

    @property
    def is_q4(self) -> bool:
        return self.scheme in ("Q4_0", "Q4_0_64")

    @property
    def is_w7a8(self) -> bool:
        return self.scheme == "W7A8"

    @property
    def weight_bits(self) -> int:
        return _SCHEME_INFO[self.scheme][0]

    @property
    def zero_point_shift(self) -> int:
        return _SCHEME_INFO[self.scheme][1]

    @property
    def bits_per_weight(self) -> float:
        if self.is_w7a8:
            return (
                8.0
                if self.group_size is None
                else 8.0 + 32.0 / float(self.group_size)
            )
        assert self.group_size is not None
        return float(self.weight_bits) + 32.0 / float(self.group_size)

    @property
    def bytes_per_elem(self) -> float:
        return self.bits_per_weight / 8.0

    @property
    def qmin(self) -> int:
        return _SCHEME_INFO[self.scheme][2]

    @property
    def qmax(self) -> int:
        return _SCHEME_INFO[self.scheme][3]

    @property
    def rounding(self) -> Rounding:
        """How :func:`pack_weights` rounds a row or a block."""
        return Rounding(self.qmax, self.qmin, self.qmax)

    @property
    def packed_k_inner(self) -> int | None:
        if self.group_size is None:
            return None
        return self.group_size // 2 if self.is_q4 else self.group_size

    @property
    def max_rel_step(self) -> float:
        return 0.5 / float(self.qmax)


BlockQuant.Q8_0 = BlockQuant(scheme="Q8_0")
BlockQuant.Q4_0 = BlockQuant(scheme="Q4_0")
BlockQuant.Q4_0_64 = BlockQuant(scheme="Q4_0_64")
BlockQuant.W7A8 = BlockQuant(scheme="W7A8")


@dataclass(frozen=True)
class PackedWeights:
    """Offline-packed quantized weight matrix with scales and ISL layout."""

    w_q: np.ndarray
    w_scale: np.ndarray
    layout: Any
    scheme: BlockQuant
    orig_shape: tuple[int, int]
    row_bias_sum: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        return int(self.w_q.nbytes + self.w_scale.nbytes)

    def dequantize(self) -> np.ndarray:
        """Dequantize packed weights back to a 2D ``(M, K)`` ``float32`` matrix."""
        m, k = self.orig_shape
        if self.scheme.is_w7a8:
            w_s7 = (
                self.layout.unpack(self.w_q).astype(np.int32)
                - self.scheme.zero_point_shift
            ).astype(np.float32)
            scales_1d = self.w_scale.reshape(m).astype(np.float32)
            return np.ascontiguousarray(w_s7 * scales_1d[:, None], dtype=np.float32)
        assert self.scheme.group_size is not None
        g = self.scheme.group_size
        unpacked = self.layout.unpack(self.w_q).astype(np.float32)
        scales_2d = (
            self.w_scale.transpose(0, 2, 1).reshape(m, k // g).astype(np.float32)
        )
        deq = unpacked.reshape(m, k // g, g) * scales_2d[:, :, None]
        return np.ascontiguousarray(deq.reshape(m, k), dtype=np.float32)

    def max_quant_error(self, w_fp32: np.ndarray) -> float:
        w = np.asarray(w_fp32, dtype=np.float32)
        return float(np.max(np.abs(w - self.dequantize())))


@dataclass(frozen=True)
class QuantizedActivations:
    """Dynamically Q8-quantized activations with exact ``int32`` sums."""

    x_q: np.ndarray
    x_scale: np.ndarray
    x_sum: np.ndarray
    group_size: int | None
    orig_shape: tuple[int, ...]
    batched_layout: str = "nb_nt"
    sum_x_i32: np.ndarray | None = None

    def dequantize(self) -> np.ndarray:
        """Dequantize activations back to original FP32 shape."""
        if self.batched_layout == "per_row_1d":
            deq = self.x_q.astype(np.float32) * self.x_scale[0]
        elif self.batched_layout == "per_row" or len(self.orig_shape) == 1:
            deq = self.x_q.astype(np.float32) * self.x_scale[:, None]
        else:
            is_nb = self.batched_layout == "nb_nt"
            xq = self.x_q.transpose(1, 0, 2) if is_nb else self.x_q
            xs = self.x_scale.transpose(1, 0) if is_nb else self.x_scale
            deq = xq.astype(np.float32) * xs[:, :, None]
        return np.ascontiguousarray(deq.reshape(self.orig_shape), dtype=np.float32)


def _peaks(arr: np.ndarray, caller: str, *parts: str) -> np.ndarray:
    """The largest size in each block of ``arr``, whose place ``parts`` names.

    An infinity or a nan would leave the whole block without a scale, so it is refused.
    """
    peak = (
        np.max(np.abs(arr), axis=-1)
        if arr.shape[-1] > 0
        else np.zeros(arr.shape[:-1], dtype=np.float32)
    )
    if not np.isfinite(peak).all():
        at = tuple(int(i) for i in np.argwhere(~np.isfinite(peak))[0])
        k = int(np.argmax(~np.isfinite(arr[at])))
        place = ", ".join(
            f"{part} {i}" for part, i in zip(parts, at, strict=True)
        ) or "the row"
        raise ValueError(
            f"{caller} cannot store {place}, because number {k} in it is "
            f"{arr[at][k]} in fp32"
        )
    return peak


def _q8_quantize_blocks(
    arr: np.ndarray, *parts: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_scale = _ACTIVATION.scale(_peaks(arr, "quantize_activations_q8", *parts))
    x_q = _ACTIVATION.stored(arr, x_scale[..., None])
    x_sum = x_q.sum(axis=-1, dtype=np.int64)
    if np.abs(x_sum).max(initial=0) > np.iinfo(np.int32).max:
        raise ValueError(
            "quantize_activations_q8 keeps the sum of a block in int32, and "
            f"{arr.shape[-1]} activations are too many for it"
        )
    return x_q, x_scale, x_sum.astype(np.int32)


def quantize_activations_q8(
    x_fp32: Any,
    *,
    group_size: int | None = 32,
    batched_layout: Literal["nb_nt", "nt_nb"] = "nb_nt",
) -> QuantizedActivations:
    """Dynamically quantize 1D ``(K,)`` or 2D ``(T, K)`` activations to ``Q8``."""
    arr = np.asarray(x_fp32, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"quantize_activations_q8 expects a 1D or 2D array, got shape {arr.shape}"
        )

    if group_size is None:
        if arr.ndim == 1:
            x_q, s_val, s_sum = _q8_quantize_blocks(arr)
            sum_x = np.array([int(s_sum)], dtype=np.int32)
            return QuantizedActivations(
                x_q=np.ascontiguousarray(x_q),
                x_scale=np.array([float(s_val)], dtype=np.float32),
                x_sum=sum_x, group_size=None, orig_shape=arr.shape,
                batched_layout="per_row_1d", sum_x_i32=sum_x,
            )
        t_dim, k_dim = arr.shape
        if t_dim == 0:
            empty_sum = np.zeros((0,), dtype=np.int32)
            return QuantizedActivations(
                x_q=np.zeros((0, k_dim), dtype=np.int8),
                x_scale=np.zeros((0,), dtype=np.float32),
                x_sum=empty_sum, group_size=None, orig_shape=arr.shape,
                batched_layout="per_row", sum_x_i32=empty_sum,
            )
        x_q, x_scale, sum_x = _q8_quantize_blocks(arr, "row")
        sum_c = np.ascontiguousarray(sum_x)
        return QuantizedActivations(
            x_q=np.ascontiguousarray(x_q), x_scale=np.ascontiguousarray(x_scale),
            x_sum=sum_c, group_size=None, orig_shape=arr.shape,
            batched_layout="per_row", sum_x_i32=sum_c,
        )

    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    k = arr.shape[-1]
    if k % group_size != 0:
        raise ValueError(
            f"activation inner dimension {k} is not divisible by "
            f"group_size={group_size}"
        )
    nb = k // group_size
    if arr.ndim == 1:
        x_q, x_scale, x_sum = _q8_quantize_blocks(
            arr.reshape(nb, group_size), "block"
        )
        return QuantizedActivations(
            x_q=np.ascontiguousarray(x_q), x_scale=np.ascontiguousarray(x_scale),
            x_sum=np.ascontiguousarray(x_sum), group_size=group_size,
            orig_shape=arr.shape, batched_layout="1d",
            sum_x_i32=np.array([int(x_sum.sum(dtype=np.int32))], dtype=np.int32),
        )

    if batched_layout not in ("nb_nt", "nt_nb"):
        raise ValueError(
            f"batched_layout must be 'nb_nt' or 'nt_nb', got {batched_layout!r}"
        )
    t_dim = arr.shape[0]
    if t_dim == 0:
        q_shape = (
            (nb, 0, group_size) if batched_layout == "nb_nt" else (0, nb, group_size)
        )
        s_shape = (nb, 0) if batched_layout == "nb_nt" else (0, nb)
        return QuantizedActivations(
            x_q=np.zeros(q_shape, dtype=np.int8),
            x_scale=np.zeros(s_shape, dtype=np.float32),
            x_sum=np.zeros(s_shape, dtype=np.int32), group_size=group_size,
            orig_shape=arr.shape, batched_layout=batched_layout,
            sum_x_i32=np.zeros((0,), dtype=np.int32),
        )

    x_q, x_scale, x_sum = _q8_quantize_blocks(
        arr.reshape(t_dim, nb, group_size), "row", "block"
    )
    sum_x_i32 = np.ascontiguousarray(x_sum.sum(axis=-1, dtype=np.int32))
    if batched_layout == "nb_nt":
        x_q = x_q.transpose(1, 0, 2)
        x_scale = x_scale.transpose(1, 0)
        x_sum = x_sum.transpose(1, 0)
    return QuantizedActivations(
        x_q=np.ascontiguousarray(x_q), x_scale=np.ascontiguousarray(x_scale),
        x_sum=np.ascontiguousarray(x_sum), group_size=group_size,
        orig_shape=arr.shape, batched_layout=batched_layout, sum_x_i32=sum_x_i32,
    )


def _per_row_tile_layout(tile_r: int, tile_k: int | None = None) -> Any:
    """ISL-proved W7A8 layout: ``(M//rt, rt, K)`` or ``(M//rt, K//tk, rt, tk)``."""
    from loopty.ir.layout import LayoutTransform

    class _PerRowTileLayout(LayoutTransform):
        def __init__(self, rt: int, tk: int | None = None) -> None:
            self.tile_r = int(rt)
            self.tile_k = None if tk is None else int(tk)
            if self.tile_k is None:
                isl_map = (
                    f"[M_t, K] -> {{ [r, k] -> [rt, ri, k] : "
                    f"0 <= r < {self.tile_r} * M_t and 0 <= k < K and "
                    f"rt = floor(r / {self.tile_r}) and ri = r mod {self.tile_r} }}"
                )
                packed_dom = (
                    f"[M_t, K] -> {{ [rt, ri, k] : "
                    f"0 <= rt < M_t and 0 <= ri < {self.tile_r} and 0 <= k < K }}"
                )
                name = f"PerRowTileLayout(tile_r={self.tile_r})"
            else:
                isl_map = (
                    f"[M_t, K_t] -> {{ [r, k] -> [rt, kt, ri, ki] : "
                    f"0 <= r < {self.tile_r} * M_t and "
                    f"0 <= k < {self.tile_k} * K_t and "
                    f"rt = floor(r / {self.tile_r}) and ri = r mod {self.tile_r} and "
                    f"kt = floor(k / {self.tile_k}) and ki = k mod {self.tile_k} }}"
                )
                packed_dom = (
                    f"[M_t, K_t] -> {{ [rt, kt, ri, ki] : "
                    f"0 <= rt < M_t and 0 <= kt < K_t and "
                    f"0 <= ri < {self.tile_r} and 0 <= ki < {self.tile_k} }}"
                )
                name = f"PerRowTileLayout(tile_r={self.tile_r}, tile_k={self.tile_k})"
            super().__init__(name=name, isl_map=isl_map, packed_domain=packed_dom)

        def pack(self, host_array: Any) -> np.ndarray:
            arr = np.asarray(host_array)
            if arr.ndim != 2:
                raise ValueError(f"expected 2D array, got shape {arr.shape}")
            m, k = arr.shape
            if m % self.tile_r != 0:
                raise ValueError(
                    f"row count {m} is not divisible by tile_r={self.tile_r}"
                )
            if self.tile_k is None:
                return np.ascontiguousarray(
                    arr.reshape(m // self.tile_r, self.tile_r, k)
                )
            if k % self.tile_k != 0:
                raise ValueError(
                    f"column count {k} is not divisible by tile_k={self.tile_k}"
                )
            return np.ascontiguousarray(
                arr.reshape(
                    m // self.tile_r, self.tile_r, k // self.tile_k, self.tile_k
                ).transpose(0, 2, 1, 3)
            )

        def unpack(self, packed_array: Any) -> np.ndarray:
            arr = np.asarray(packed_array)
            if self.tile_k is None:
                if arr.ndim != 3 or arr.shape[1] != self.tile_r:
                    raise ValueError(
                        f"expected 3D packed array (*, {self.tile_r}, K), "
                        f"got shape {arr.shape}"
                    )
                m_t, rt, k = arr.shape
                return np.ascontiguousarray(arr.reshape(m_t * rt, k))
            if (
                arr.ndim != 4
                or arr.shape[2] != self.tile_r
                or arr.shape[3] != self.tile_k
            ):
                raise ValueError(
                    f"expected 4D packed array (*, *, {self.tile_r}, {self.tile_k}), "
                    f"got shape {arr.shape}"
                )
            m_t, k_t, rt, tk = arr.shape
            return np.ascontiguousarray(
                arr.transpose(0, 2, 1, 3).reshape(m_t * rt, k_t * tk)
            )

    return _PerRowTileLayout(tile_r, tile_k)


def _layout_for_scheme(scheme: BlockQuant, *, k_tile: int | None = None) -> Any:
    from loopty.ir.layout import Int4, QuantBlockLayout, RowBlockLayout

    if scheme.is_w7a8:
        return _per_row_tile_layout(scheme.row_tile, tile_k=k_tile)
    assert scheme.group_size is not None
    if scheme.is_q4:
        return QuantBlockLayout(
            tile_r=scheme.row_tile, block_k=scheme.group_size,
            element_type=Int4, pack_mode="split_half",
        )
    return RowBlockLayout(
        tile_r=scheme.row_tile, block_k=scheme.group_size, order="rt_kb_ri_ki"
    )


def _quantize_w7a8_2d(
    w_fp32: Any, *, row_tile: int = 4, k_tile: int | None = None,
    caller: str = "pack_weights",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    arr = np.asarray(w_fp32, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{caller} expects a 2D array, got shape {arr.shape}")
    m, k = arr.shape
    if (
        m <= 0
        or m % row_tile != 0
        or k <= 0
        or (k_tile is not None and k % k_tile != 0)
    ):
        k_req = f"divisible by {k_tile}" if k_tile is not None else "> 0"
        raise ValueError(
            f"{caller} requires M > 0 divisible by {row_tile} and K {k_req}, "
            f"got shape {arr.shape}"
        )
    if k > (longest := _longest_row()):
        raise ValueError(
            f"{caller} stores W7A8 rows of at most {longest} weights, since the int32 "
            f"sum of a longer row can overflow, and these have {k}"
        )
    scheme = BlockQuant.W7A8
    scales_1d = scheme.rounding.scale(_peaks(arr, caller, "row"))
    w_s7 = scheme.rounding.stored(arr, scales_1d[:, None])
    shift = np.int16(scheme.zero_point_shift)
    w_u7_2d = (w_s7.astype(np.int16) + shift).astype(np.uint8)
    w_scale = np.ascontiguousarray(
        scales_1d.reshape(m // row_tile, row_tile), dtype=np.float32
    )
    return w_u7_2d, w_s7, w_scale, (m, k)


def pack_w7a8_r4k16(w_fp32: Any) -> tuple[np.ndarray, np.ndarray]:
    """Quantize and pack a 2D FP32 weight matrix ``(M, K)`` for W7A8 Relaxed-SIMD."""
    w_u7_2d, _w_s7, w_scale, (m, k) = _quantize_w7a8_2d(
        w_fp32, row_tile=4, k_tile=16, caller="pack_w7a8_r4k16"
    )
    w_u7 = np.ascontiguousarray(
        w_u7_2d.reshape(m // 4, 4, k // 16, 16).transpose(0, 2, 1, 3), dtype=np.uint8
    )
    return w_u7, w_scale


def unpack_w7a8_r4k16(w_u7: Any, w_scale: Any) -> np.ndarray:
    """Dequantize cache-line packed W7A8 ``(w_u7, w_scale)`` back to 2D FP32."""
    q, s = np.asarray(w_u7, dtype=np.uint8), np.asarray(w_scale, dtype=np.float32)
    if q.ndim != 4 or q.shape[2] != 4 or q.shape[3] != 16:
        raise ValueError(f"expected w_u7 shape (m4, nk, 4, 16), got {q.shape}")
    m4, nk, _, _ = q.shape
    if s.shape != (m4, 4):
        raise ValueError(f"expected w_scale shape {(m4, 4)}, got {s.shape}")
    w_s7 = q.transpose(0, 2, 1, 3).reshape(m4 * 4, nk * 16).astype(np.int32) - 64
    return (w_s7.astype(np.float32) * s.reshape(m4 * 4, 1)).astype(np.float32)


def pack_weights(
    w_fp32: Any, scheme: BlockQuant | str = "Q8_0", *, k_tile: int | None = None
) -> PackedWeights:
    """Offline-quantize and pack a 2D FP32 weight matrix ``(M, K)``."""
    bq = BlockQuant.from_spec(scheme)
    rt = bq.row_tile
    if bq.is_w7a8:
        w_u7_2d, w_s7, w_scale, (m, k) = _quantize_w7a8_2d(
            w_fp32, row_tile=rt, k_tile=k_tile, caller="pack_weights"
        )
        if bq.group_size is not None and k % bq.group_size != 0:
            raise ValueError(
                f"weight K={k} must be divisible by group_size={bq.group_size}"
            )
        layout = _layout_for_scheme(bq, k_tile=k_tile)
        row_bias_sum = np.ascontiguousarray(
            w_s7.astype(np.int32).sum(axis=-1, dtype=np.int32).reshape(m // rt, rt),
            dtype=np.int32,
        )
        return PackedWeights(
            w_q=layout.pack(w_u7_2d), w_scale=w_scale, layout=layout,
            scheme=bq, orig_shape=(m, k), row_bias_sum=row_bias_sum,
        )

    arr = np.asarray(w_fp32, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"pack_weights expects a 2D array, got shape {arr.shape}")
    m, k = arr.shape
    assert bq.group_size is not None
    g = bq.group_size
    if m % rt != 0 or k % g != 0:
        raise ValueError(
            f"weight shape {arr.shape} must be divisible by "
            f"(row_tile={rt}, group_size={g})"
        )
    nb, m_tiles = k // g, m // rt
    blks = arr.reshape(m, nb, g)
    scales_2d = bq.rounding.scale(_peaks(blks, "pack_weights", "row", "block"))
    q_int = bq.rounding.stored(blks, scales_2d[:, :, None])
    layout = _layout_for_scheme(bq)
    w_scale = np.ascontiguousarray(
        scales_2d.reshape(m_tiles, rt, nb).transpose(0, 2, 1), dtype=np.float32
    )
    return PackedWeights(
        w_q=layout.pack(q_int.reshape(m, k)), w_scale=w_scale,
        layout=layout, scheme=bq, orig_shape=(m, k),
    )


# ---------------------------------------------------------------------------
# Pure FP32 matvec / GEMM IR pattern recognizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearPattern:
    weight_name: str
    act_name: str
    out_name: str
    bias_name: str | None
    is_batched: bool
    m_size: str
    k_size: str
    t_size: str | None
    weight_transposed: bool = False


def _subscript_indices(node: Any) -> tuple[Any, ...]:
    idx = node.index
    return idx if isinstance(idx, tuple) else (idx,)


def _find_reduction_and_bias(expr: Any) -> tuple[Any | None, Any | None]:
    from loopty.ir.expr import (
        ADD_TYPES,
        SUBSCRIPT_TYPES,
    )
    from loopty.ir.term import Reduction

    if isinstance(expr, Reduction):
        return expr, None
    if isinstance(expr, ADD_TYPES) and len(expr.children) == 2:
        c0, c1 = expr.children
        if isinstance(c0, Reduction) and isinstance(c1, SUBSCRIPT_TYPES):
            return c0, c1
        if isinstance(c1, Reduction) and isinstance(c0, SUBSCRIPT_TYPES):
            return c1, c0
    return None, None


def _analyze_linear_kernel(term: Any, weight_arg: str) -> _LinearPattern:
    from loopty.ir.expr import (
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import ArrType
    from loopty.schedule.helpers import runs_over

    params = dict(term.params)
    if weight_arg not in params or not isinstance(params[weight_arg], ArrType):
        raise ValueError(
            f"{weight_arg!r} is not an array parameter of kernel {term.name!r}"
        )
    w_type = params[weight_arg]
    if w_type.ndim != 2:
        raise ValueError(
            f"Schedule.quantize requires a 2D weight matrix, "
            f"but {weight_arg!r} is {w_type.ndim}D"
        )
    if len(term.stmts) != 1:
        raise ValueError(
            f"Schedule.quantize currently expects a single linear/GEMV/GEMM "
            f"statement, got {len(term.stmts)} statements in {term.name!r}"
        )
    stmt = term.stmts[0]
    red, bias_sub = _find_reduction_and_bias(stmt.expr)
    if red is None or red.op != "sum" or len(red.inames) != 1:
        raise ValueError(
            f"could not detect a reduce_sum dot-product over {weight_arg!r} "
            f"in {term.name!r}"
        )
    red_iname = red.inames[0]
    if not isinstance(red.body, PRODUCT_TYPES) or len(red.body.children) != 2:
        raise ValueError(
            f"expected binary product W[...] * X[...] inside reduce_sum "
            f"in {term.name!r}"
        )
    lhs, rhs = red.body.children
    if not (isinstance(lhs, SUBSCRIPT_TYPES) and isinstance(rhs, SUBSCRIPT_TYPES)):
        raise ValueError(
            f"expected array subscript product inside reduce_sum in {term.name!r}"
        )
    lhs_name = lhs.aggregate.name if isinstance(lhs.aggregate, VAR_TYPES) else None
    rhs_name = rhs.aggregate.name if isinstance(rhs.aggregate, VAR_TYPES) else None
    if lhs_name == weight_arg:
        w_sub, x_sub, act_name = lhs, rhs, rhs_name
    elif rhs_name == weight_arg:
        w_sub, x_sub, act_name = rhs, lhs, lhs_name
    else:
        raise ValueError(
            f"reduce_sum in {term.name!r} does not multiply weight {weight_arg!r}"
        )
    if act_name is None or act_name not in params:
        raise ValueError(
            f"could not identify activation array parameter paired with "
            f"{weight_arg!r} in {term.name!r}"
        )

    out_name = stmt.assignee.array
    if stmt.kind != "assign" or stmt.guard is not None or red.clause is not None:
        raise ValueError(
            f"{term.name!r} is not a plain product: Schedule.quantize expects "
            f"{out_name}[r] = reduce_sum(...), without a condition and without "
            f"adding to {out_name}"
        )
    bias_name: str | None = None
    if bias_sub is not None:
        if not isinstance(bias_sub.aggregate, VAR_TYPES):
            raise ValueError(f"the bias of {term.name!r} is not an array")
        bias_name = bias_sub.aggregate.name
    for name in filter(None, (out_name, bias_name)):
        if not isinstance(params.get(name), ArrType):
            raise ValueError(f"{name!r} is not an array parameter of {term.name!r}")
    names = [name for name in (weight_arg, act_name, bias_name, out_name) if name]
    if len(set(names)) != len(names):
        raise ValueError(
            f"Schedule.quantize expects the weight, the activation, the bias and "
            f"the output of {term.name!r} to be different arrays, got {names}"
        )

    w_idx, x_idx = _subscript_indices(w_sub), _subscript_indices(x_sub)
    out_idx = stmt.assignee.indices
    if len(w_idx) != 2:
        raise ValueError(f"expected 2D subscript on {weight_arg!r}")
    w0_k = isinstance(w_idx[0], VAR_TYPES) and w_idx[0].name == red_iname
    w1_k = isinstance(w_idx[1], VAR_TYPES) and w_idx[1].name == red_iname
    if w1_k == w0_k:
        raise ValueError(
            f"reduction variable {red_iname!r} must index one axis of {weight_arg!r}"
        )
    weight_transposed = w0_k
    row_axis, k_axis = (1, 0) if weight_transposed else (0, 1)
    m_size, k_size = str(w_type.axes[row_axis]), str(w_type.axes[k_axis])

    out_type, x_type = params[out_name], params[act_name]
    if (x_type.ndim, out_type.ndim) not in ((1, 1), (2, 2)):
        raise ValueError(
            f"Schedule.quantize supports 1D GEMV and 2D batched GEMM, got "
            f"{act_name}:{x_type.ndim}D -> {out_name}:{out_type.ndim}D"
        )
    is_batched = x_type.ndim == 2

    # The kernel synthesized below is the plain product, so every index has to
    # be the loop it is taken for, and every loop has to run over the whole axis
    if len(stmt.inames) != x_type.ndim or not (
        isinstance(out_idx[-1], VAR_TYPES) and out_idx[-1].name in stmt.inames
    ):
        raise ValueError(
            f"{out_name!r} must be indexed by the {x_type.ndim} loop(s) of "
            f"{term.name!r}, got {_access_text(out_name, out_idx)} in loops "
            f"{stmt.inames}"
        )
    row = out_idx[-1].name
    batch = tuple(name for name in stmt.inames if name != row)
    wanted = [
        ("output", out_name, out_idx, (*batch, row)),
        ("activation", act_name, x_idx, (*batch, red_iname)),
        (
            "weight",
            weight_arg,
            w_idx,
            (red_iname, row) if weight_transposed else (row, red_iname),
        ),
    ]
    if bias_name is not None:
        wanted.append(("bias", bias_name, _subscript_indices(bias_sub), (row,)))
    for role, name, indices, loops in wanted:
        plain = tuple(
            index.name if isinstance(index, VAR_TYPES) else None
            for index in indices
        )
        if plain != loops:
            raise ValueError(
                f"{role} {name!r} must be indexed as {name}[{', '.join(loops)}] in "
                f"{term.name!r}, got {_access_text(name, indices)}"
            )
    extents: dict[str, Any] = {}
    for role, name, _indices, loops in wanted:
        typ = params[name]
        axes = dict(zip(loops, typ.axes, strict=True))
        extents = {**axes, **extents}
        if any(typ.ragged) or typ.domain is not None or not all(
            runs_over(term, domain, names, {**extents, **axes})
            for domain, names in (
                (stmt.domain, stmt.inames),
                (red.domain, (*stmt.inames, *red.inames)),
            )
            if set(names) <= {*extents, *axes}
        ):
            raise ValueError(
                f"the loops of {term.name!r} do not run over exactly the cells of "
                f"{role} {name!r}"
            )
    return _LinearPattern(
        weight_arg, act_name, out_name, bias_name, is_batched, m_size, k_size,
        str(out_type.axes[0]) if is_batched else None, weight_transposed,
    )


def _access_text(name: str, indices: Sequence[Any]) -> str:
    from loopty.schedule.fusion import _render_expr

    return f"{name}[{', '.join(_render_expr(index) for index in indices)}]"


# ---------------------------------------------------------------------------
# Quantized @kernel synthesis (exact SIMD128 / Relaxed-SIMD dot idioms)
# ---------------------------------------------------------------------------


def _synthesize_quantized_source(
    pattern: _LinearPattern,
    scheme: BlockQuant,
    fn_name: str,
    *,
    k_tile: int | None = None,
) -> str:
    """Emit a verified 4-row-packed quantized Loopty ``@kernel`` source."""
    rt, out, batched = scheme.row_tile, pattern.out_name, pattern.is_batched
    has_bias = pattern.bias_name is not None
    bias_dim = "m4" if (scheme.is_w7a8 and k_tile is not None) else "m_t"
    bias_param = (
        f"    {pattern.bias_name}: Arr[Fin[{bias_dim}], Fin[{rt}], np.float32],\n"
        if has_bias
        else ""
    )

    if scheme.is_w7a8 and k_tile is not None:
        shift = scheme.zero_point_shift
        bias_prefix = f"{pattern.bias_name}[t, r] + " if has_bias else ""
        nt_p = "Fin[nt], " if batched else ""
        xs_t = "Arr[Fin[nt], np.float32]" if batched else "np.float32"
        sx_t = "Arr[Fin[nt], np.int32]" if batched else "np.int32"
        p_idx, p_sub = ("p, ", "[p]") if batched else ("", "")
        loops = (
            "    for t in w_scale.dom:\n        for p in x_scale.dom:\n"
            "            for r in w_scale.dom[t]:\n"
            if batched
            else "    for t in w_scale.dom:\n        for r in w_scale.dom[t]:\n"
        )
        ind = "                " if batched else "            "
        return (
            f"@kernel\ndef {fn_name}(\n"
            f"    w_u7: Arr[Fin[m4], Fin[nk], Fin[{rt}], Fin[{k_tile}], np.uint8],\n"
            f"    w_scale: Arr[Fin[m4], Fin[{rt}], np.float32],\n"
            f"{bias_param}"
            f"    x_q: Arr[{nt_p}Fin[nk], Fin[{k_tile}], np.int8],\n"
            f"    x_scale: {xs_t},\n    x_sum: {sx_t},\n"
            f"    {out}: Arr[{nt_p}Fin[m4], Fin[{rt}], np.float32],\n):\n"
            f"{loops}{ind}{out}[{p_idx}t, r] = {bias_prefix}(\n"
            f"{ind}    w_scale[t, r] * x_scale{p_sub} * (\n"
            f"{ind}        reduce_sum(\n"
            f"{ind}            cast(w_u7[t, kb, r, j], np.int32)\n"
            f"{ind}            * cast(x_q[{p_idx}kb, j], np.int32)\n"
            f"{ind}            for kb in w_u7.dom[t]\n"
            f"{ind}            for j in w_u7.dom[t, kb, r]\n"
            f"{ind}        )\n"
            f"{ind}        - np.int32({shift}) * x_sum{p_sub}\n"
            f"{ind}    )\n{ind})"
        )

    if scheme.is_w7a8:
        shift = scheme.zero_point_shift
        mt = "mt" if batched else "t"
        bias_prefix = f"{pattern.bias_name}[{mt}, r] + " if has_bias else ""
        nt_p = "Fin[nt], " if batched else ""
        xs_t = "Arr[Fin[nt], np.float32]" if batched else "np.float32"
        sx_t = "Arr[Fin[nt], np.int32]" if batched else "np.int32"
        out_idx = "t, mt, r" if batched else "t, r"
        xq_idx = "t, j" if batched else "j"
        xs_ref = "x_scale[t]" if batched else "x_scale"
        sx_ref = "sum_x_i32[t]" if batched else "sum_x_i32"
        loops = (
            f"    for t in {out}.dom:\n        for mt in {out}.dom[t]:\n"
            f"            for r in {out}.dom[t, mt]:\n"
            if batched
            else f"    for t in {out}.dom:\n        for r in {out}.dom[t]:\n"
        )
        ind = "                " if batched else "            "
        return (
            f"@kernel\ndef {fn_name}(\n"
            f"    w_u7: Arr[Fin[m_t], Fin[{rt}], Fin[k], np.uint8],\n"
            f"    w_scale: Arr[Fin[m_t], Fin[{rt}], np.float32],\n"
            f"{bias_param}"
            f"    x_q: Arr[{nt_p}Fin[k], np.int8],\n"
            f"    x_scale: {xs_t},\n    sum_x_i32: {sx_t},\n"
            f"    {out}: Arr[{nt_p}Fin[m_t], Fin[{rt}], np.float32],\n):\n"
            f"{loops}{ind}{out}[{out_idx}] = {bias_prefix}(\n"
            f"{ind}    w_scale[{mt}, r] * {xs_ref} * (\n"
            f"{ind}        reduce_sum(\n"
            f"{ind}            cast(w_u7[{mt}, r, j], np.int32)\n"
            f"{ind}            * cast(x_q[{xq_idx}], np.int32)\n"
            f"{ind}            for j in w_u7.dom[{mt}, r]\n"
            f"{ind}        )\n"
            f"{ind}        - np.int32({shift}) * {sx_ref}\n"
            f"{ind}    )\n{ind})"
        )

    assert scheme.group_size is not None
    g, is_q4 = scheme.group_size, scheme.is_q4
    half = g // 2
    wq_name, wq_dtype, wq_inner = (
        ("w_q4", "np.uint8", half) if is_q4 else ("w_q", "np.int8", g)
    )
    blk = "kb" if pattern.bias_name == "b" else "b"
    mt, b_t, out_idx = (
        ("mt", f"{blk}, t", "t, mt, r") if batched else ("t", blk, "t, r")
    )
    nt_p = "Fin[nt], " if batched else ""
    init_rhs = f"{pattern.bias_name}[{mt}, r]" if has_bias else "np.float32(0.0)"
    x_sum_param = f"    x_sum: Arr[Fin[nb], {nt_p}np.int32],\n" if is_q4 else ""
    ind = "                    " if batched else "                "
    if is_q4:
        lo_n = f"bit_and({wq_name}[{mt}, {blk}, r, j], np.uint8(15))"
        hi_n = f"rshift({wq_name}[{mt}, {blk}, r, j], np.uint8(4))"
        dot_expr = (
            f"(\n{ind}    reduce_sum(\n"
            f"{ind}        (np.int32(0) + {lo_n}) * (np.int32(0) + x_q[{b_t}, j])\n"
            f"{ind}        + (np.int32(0) + {hi_n})\n"
            f"{ind}        * (np.int32(0) + x_q[{b_t}, j + {half}])\n"
            f"{ind}        for j in {wq_name}.dom[{mt}, {blk}, r]\n"
            f"{ind}    ) - np.int32(8) * x_sum[{b_t}]\n{ind})"
        )
    else:
        dot_expr = (
            f"reduce_sum(\n{ind}    (np.int32(0) + {wq_name}[{mt}, {blk}, r, j])\n"
            f"{ind}    * (np.int32(0) + x_q[{b_t}, j])\n"
            f"{ind}    for j in {wq_name}.dom[{mt}, {blk}, r]\n{ind})"
        )
    if batched:
        body = (
            f"    for mt in w_scale.dom:\n        for t in {out}.dom:\n"
            f"            for r in {out}.dom[t, mt]:\n"
            f"                {out}[t, mt, r] = {init_rhs}\n"
            f"        for {blk} in w_scale.dom[mt]:\n"
            f"            for t in x_scale.dom[{blk}]:\n"
            f"                for r in w_scale.dom[mt, {blk}]:\n"
        )
    else:
        body = (
            f"    for t in {out}.dom:\n        for r in {out}.dom[t]:\n"
            f"            {out}[t, r] = {init_rhs}\n"
            f"        for {blk} in w_scale.dom[t]:\n"
            f"            for r in w_scale.dom[t, {blk}]:\n"
        )
    return (
        f"@kernel\ndef {fn_name}(\n"
        f"    {wq_name}: Arr[Fin[m_t], Fin[nb], Fin[{rt}], Fin[{wq_inner}], "
        f"{wq_dtype}],\n"
        f"    w_scale: Arr[Fin[m_t], Fin[nb], Fin[{rt}], np.float32],\n"
        f"{bias_param}"
        f"    x_q: Arr[Fin[nb], {nt_p}Fin[{g}], np.int8],\n"
        f"    x_scale: Arr[Fin[nb], {nt_p}np.float32],\n"
        f"{x_sum_param}"
        f"    {out}: Arr[{nt_p}Fin[m_t], Fin[{rt}], np.float32],\n):\n"
        f"{body}"
        f"{ind}{out}[{out_idx}] += "
        f"w_scale[{mt}, {blk}, r] * x_scale[{b_t}] * {dot_expr}"
    )


def _compile_quantized_kernel(source: str, fn_name: str) -> Any:
    from loopty import Arr, Fin, kernel, reduce_sum
    from loopty.math import bit_and, cast, rshift

    ns: dict[str, Any] = {
        "__builtins__": __builtins__, "np": np, "Arr": Arr, "Fin": Fin,
        "kernel": kernel, "reduce_sum": reduce_sum,
        "bit_and": bit_and, "cast": cast, "rshift": rshift,
    }
    exec(
        compile(f"from __future__ import annotations\n\n{source}\n",
                f"<loopty:quantize:{fn_name}>", "exec"),
        ns,
    )  # noqa: S102
    k = ns[fn_name]
    k._synthesized_source = source
    return k


def _reshape_xq_k_tile(x_q: np.ndarray, k_tile: int, batched: bool) -> np.ndarray:
    k_x = x_q.shape[-1]
    if k_x % k_tile != 0:
        raise ValueError(f"activation K={k_x} must be divisible by k_tile={k_tile}")
    nk = k_x // k_tile
    shape = (x_q.shape[0], nk, k_tile) if batched else (nk, k_tile)
    return np.ascontiguousarray(x_q.reshape(shape))


def _activations_for(
    scheme: BlockQuant, k_tile: int | None, x: Any,
    *, batched_layout: Literal["nb_nt", "nt_nb"] = "nb_nt",
) -> QuantizedActivations:
    """``x`` as the quantized kernel of ``scheme`` reads it."""
    made = quantize_activations_q8(
        x, group_size=scheme.group_size if not scheme.is_w7a8 else None,
        batched_layout=batched_layout,
    )
    if not scheme.is_w7a8 or k_tile is None:
        return made
    return replace(
        made, x_q=_reshape_xq_k_tile(made.x_q, k_tile, len(made.orig_shape) == 2),
        group_size=k_tile,
    )


@dataclass(frozen=True)
class QuantizedSchedule:
    """Result of :meth:`Schedule.quantize` / :func:`quantize_kernel`."""

    kernel: Any
    schedule: Any
    source: str
    orig_kernel: Any
    arg: str
    scheme: BlockQuant
    layout: Any
    obligations: tuple[Any, ...]
    dot_facts: tuple[Any, ...]
    error_bound_fact: Any
    dot_spec: Any
    is_batched: bool
    has_bias: bool
    bias_name: str | None
    act_name: str
    out_name: str
    target: str = "c"
    k_tile: int | None = None
    equivalence_fact: Any = None

    def facts(self) -> tuple[Any, ...]:
        extra = (self.equivalence_fact,) if self.equivalence_fact is not None else ()
        return (
            *self.obligations, *self.dot_facts,
            self.error_bound_fact, *extra, *self.layout.facts,
        )

    def pack_weights(self, w_fp32: Any) -> PackedWeights:
        return pack_weights(w_fp32, self.scheme, k_tile=self.k_tile)

    def quantize_activations(
        self, x_fp32: Any, *, batched_layout: Literal["nb_nt", "nt_nb"] = "nb_nt"
    ) -> QuantizedActivations:
        return _activations_for(
            self.scheme, self.k_tile, x_fp32, batched_layout=batched_layout
        )

    def _build_call_kwargs(
        self, packed: PackedWeights, x: Any, *, bias: Any = None
    ) -> tuple[dict[str, Any], tuple[int, ...], int]:
        qact = (
            x
            if isinstance(x, QuantizedActivations)
            else self.quantize_activations(x, batched_layout="nb_nt")
        )
        m, _k = packed.orig_shape
        rt = self.scheme.row_tile
        m_t = m // rt
        if self.scheme.is_w7a8:
            sum_x = qact.sum_x_i32 if qact.sum_x_i32 is not None else qact.x_sum
            sum_key = "x_sum" if self.k_tile is not None else "sum_x_i32"
            x_q_arg = qact.x_q
            if self.k_tile is not None and (
                (self.is_batched and x_q_arg.ndim == 2)
                or (not self.is_batched and x_q_arg.ndim == 1)
            ):
                x_q_arg = _reshape_xq_k_tile(x_q_arg, self.k_tile, self.is_batched)
            kwargs: dict[str, Any] = {
                "w_u7": packed.w_q, "w_scale": packed.w_scale, "x_q": x_q_arg,
                "x_scale": (
                    qact.x_scale
                    if self.is_batched
                    else np.float32(qact.x_scale.reshape(-1)[0])
                ),
                sum_key: (
                    sum_x if self.is_batched else np.int32(sum_x.reshape(-1)[0])
                ),
            }
        else:
            kwargs = {
                ("w_q4" if self.scheme.is_q4 else "w_q"): packed.w_q,
                "w_scale": packed.w_scale,
                "x_q": qact.x_q,
                "x_scale": qact.x_scale,
            }
            if self.scheme.is_q4:
                kwargs["x_sum"] = qact.x_sum
        if self.has_bias:
            assert self.bias_name is not None
            kwargs[self.bias_name] = (
                np.zeros((m_t, rt), dtype=np.float32)
                if bias is None
                else np.ascontiguousarray(bias, dtype=np.float32).reshape(m_t, rt)
            )
        if self.is_batched:
            nt = qact.orig_shape[0]
            kwargs[self.out_name] = np.zeros((nt, m_t, rt), dtype=np.float32)
            return kwargs, (nt, m), nt
        kwargs[self.out_name] = np.zeros((m_t, rt), dtype=np.float32)
        return kwargs, (m,), 1

    def run(
        self, packed: PackedWeights, x: Any, *, bias: Any = None, executor: Any = None
    ) -> np.ndarray:
        """Execute the quantized kernel natively or on a compiled target."""
        kwargs, out_shape, nt = self._build_call_kwargs(packed, x, bias=bias)
        if self.is_batched and nt == 0:
            return np.zeros(out_shape, dtype=np.float32)
        if executor is None or executor == "native":
            self.kernel(**kwargs)
        elif executor == "c":
            from loopty.backends.c_isa_simd import supports_c_quantized_simd

            if supports_c_quantized_simd(self):
                return self.compile_c().run_raw(kwargs, out_shape=out_shape, nt=nt)
            from loopty.backends.executor import LoopyExecutor

            sched = (
                self.schedule
                if self.schedule.target == "c"
                else self.schedule.retarget("c")
            )
            LoopyExecutor(target="c").run(sched, **kwargs)
        elif isinstance(executor, str):
            from loopty.backends.executor import LoopyExecutor

            sched = (
                self.schedule
                if self.schedule.target == executor
                else self.schedule.retarget(executor)
            )
            LoopyExecutor(target=executor).run(sched, **kwargs)
        else:
            executor.run(self.schedule, **kwargs)
        return np.ascontiguousarray(kwargs[self.out_name].reshape(out_shape))

    def compile_c(
        self,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> Any:
        """Compile native-C AVX-512 VNNI / ARM64 SDOT / AVX2 / portable kernel."""
        from loopty.backends.c_isa_simd import compile_c_quantized

        return compile_c_quantized(
            self, native=native, openmp=openmp, extra_flags=extra_flags
        )

    def emit_code(
        self,
        *,
        simd128: bool = True,
        relaxed_simd: bool = False,
        fast_math: bool = False,
    ) -> str:
        if self.target == "wasm":
            from loopty.backends.wasm import emit_wasm_c

            return emit_wasm_c(
                self.schedule,
                simd128=simd128, relaxed_simd=relaxed_simd, fast_math=fast_math,
            )
        if self.target in ("c", "c-source"):
            from loopty.backends.c_isa_simd import (
                emit_c_quantized_source,
                supports_c_quantized_simd,
            )

            if supports_c_quantized_simd(self):
                return emit_c_quantized_source(self)
        from loopty.backends.executor import emit_code

        return emit_code(self.schedule)

    def compile_wasm(
        self,
        *,
        simd128: bool = True,
        relaxed_simd: bool = True,
        opt_level: int = 3,
        fast_math: bool | None = None,
    ) -> Any:
        from loopty.backends.wasm import compile_wasm

        sched = (
            self.schedule
            if self.schedule.target == "wasm"
            else self.schedule.retarget("wasm")
        )
        return compile_wasm(
            sched, simd128=simd128, relaxed_simd=relaxed_simd,
            opt_level=opt_level, fast_math=fast_math,
        )

    def tile_waterfall(
        self,
        loop: Any = "t",
        widths: Sequence[int] = (8, 4, 1),
        *,
        hoist: str | Sequence[str] | None = None,
    ) -> Any:
        from loopty.schedule.waterfall import tile_waterfall

        return tile_waterfall(self, loop, widths=widths, hoist=hoist)


def _dot_spec(bq: BlockQuant, name: str) -> Any:
    """The integer sum of the kernel, for the facts about ``int32``."""
    from loopty.backends.dot_isa import DotSpec, longest_sum

    activation = (_ACTIVATION.low, _ACTIVATION.high)
    if bq.is_q4:
        assert bq.group_size is not None
        return DotSpec(
            lhs_range=activation, rhs_range=(0, 15), block_len=bq.group_size,
            acc_bits=32, isa="wasm_relaxed_simd", packed_nibble=True,
            nibble_bias=8, batch_rows=bq.row_tile, name=name,
        )
    if bq.is_w7a8:
        # the kernel adds up a whole row, also where there is a group_size
        return DotSpec(
            lhs_range=activation, rhs_range=(0, 127),
            block_len=longest_sum(activation, (0, 127), 32),
            acc_bits=32, isa="wasm_relaxed_simd", relaxed_dot_mode="i32x4",
            packed_nibble=False, nibble_bias=bq.zero_point_shift,
            batch_rows=bq.row_tile, name=name,
        )
    assert bq.group_size is not None
    return DotSpec(
        lhs_range=activation, rhs_range=(-127, 127), block_len=bq.group_size,
        acc_bits=32, isa="wasm_simd128", packed_nibble=False,
        nibble_bias=0, batch_rows=bq.row_tile, name=name,
    )


@cache
def _longest_row() -> int:
    """How many weights of a W7A8 row the fact about ``int32`` covers."""
    from lanky.ledger import Status

    from loopty.backends.dot_isa import check_dot_obligations

    (fact,) = [
        fact for fact in check_dot_obligations(_dot_spec(BlockQuant.W7A8, "w7a8"))
        if fact.kind == "dot-overflow"
    ]
    return fact.provenance["block_len"] if fact.status is Status.DECIDED else 0


def _error_bound_fact(
    q_name: str, arg: str, bq: BlockQuant, k_tile: int | None
) -> Any:
    """How far a weight is from the number stored for it, worked out from the code."""
    from lanky.ledger import Fact, Status, fact_id

    provenance: dict[str, Any] = {
        "arg": arg, "scheme": bq.scheme, "group_size": bq.group_size,
        "row_tile": bq.row_tile, "k_tile": k_tile, "symmetric": bq.symmetric,
        "bits_per_weight": bq.bits_per_weight, "qmin": bq.qmin, "qmax": bq.qmax,
        "zero_point_shift": bq.zero_point_shift, "max_rel_step": bq.max_rel_step,
    }
    rounding = bq.rounding
    per = "row" if bq.group_size is None or bq.is_w7a8 else f"block of {bq.group_size}"
    try:
        _step, text = rounded_up(half_step(rounding))
    except NotSo as found:
        status = Status.REFUTED
        statement = f"the rounding of {arg} under {bq.scheme} has no bound: {found}"
    else:
        status = Status.DECIDED
        provenance["max_step_error"] = f"{text} * scale"
        statement = (
            f"every finite fp32 {arg} is stored under {bq.scheme} as a whole number q "
            f"with |{arg} - w_scale * q| <= {text} * w_scale, the product taken "
            f"exactly. w_scale is the largest |{arg}| of the {per} / "
            f"{rounding.divisor} in fp32, at least {rounding.least}, and one number "
            f"less if {rounding.divisor} * w_scale would overflow. Half a step "
            f"is the rounding, the rest that of {arg} / w_scale in fp32"
        )
    return Fact(
        id=fact_id("quant-error-bound", q_name, detail=f"{arg}:{bq.scheme}"),
        kind="quant-error-bound", statement=statement, status=status,
        decided_by="interval-arithmetic", owner=q_name, provenance=provenance,
    )


def _equivalence_fact(
    term: Any, q_name: str, arg: str, bq: BlockQuant, pattern: _LinearPattern,
    layout: Any, k_tile: int | None, dot_spec: Any, dot_facts: tuple[Any, ...],
) -> Any:
    """What the kernel ``term`` computes, checked on the kernel and on the packers."""
    from lanky.ledger import Fact, Status, fact_id

    known = {
        "w_u7": "weight", "w_q4": "weight", "w_q": "weight", "w_scale": "w_scale",
        "x_q": "x", "x_scale": "x_scale", "x_sum": "x_sum", "sum_x_i32": "x_sum",
        pattern.out_name: "out",
    }
    if pattern.bias_name is not None:
        known[pattern.bias_name] = "bias"
    names = {name: known[name] for name, _type in term.params if name in known}
    weight, total = (
        next((name for name, role in names.items() if role == wanted), "")
        for wanted in ("weight", "x_sum")
    )
    shift = bq.zero_point_shift
    provenance: dict[str, Any] = {
        "arg": arg, "scheme": bq.scheme, "row_tile": bq.row_tile, "k_tile": k_tile,
        "zero_point_shift": shift,
        "layout": getattr(layout, "name", type(layout).__name__),
    }
    batched = pattern.is_batched
    try:
        low, high = dot_spec.rhs_range
        if not (low <= bq.qmin + shift and bq.qmax + shift <= high):
            raise NotSo(f"stored weights leave {low}..{high}, which the dot facts take")
        provenance |= check_kernel(
            term, bq, layout, k_tile=k_tile, batched=batched, names=names,
            words=dot_spec.block_len,
        )
        step, x_step = (
            rounded_up(half_step(how))[0] for how in (bq.rounding, _ACTIVATION)
        )
        m, wide = check_packed(
            bq, k_tile=k_tile, step=step, x_step=x_step,
            pack=lambda w: pack_weights(w, bq, k_tile=k_tile),
            quantize=lambda x: _activations_for(bq, k_tile, x),
        )
    except NotSo as found:
        status = Status.REFUTED
        statement = f"{q_name} does not compute the product of {arg}: {found}"
    else:
        status = Status.DECIDED
        provenance["packed"] = [m, wide]
        p, stored = ("[p]" if batched else ""), f"{weight} - {shift}" if shift else ""
        begin = f"{pattern.bias_name}[row] + " if pattern.bias_name else ""
        where = "[p, row]" if batched else "[row]"
        statement = (
            f"in exact arithmetic {q_name} stores {pattern.out_name}{where} = {begin}"
            f"the sum over k of w_scale * {f'({stored})' if shift else weight} * "
            f"x_scale * x_q, each of cell (row, k) of {arg} or {p and 'p, '}k of "
            f"{pattern.act_name}"
            + (f", if {total} is the sum of its x_q" if shift else "")
            + ". The int32 sums do not wrap "
            + (f"up to k = {dot_spec.block_len}" if bq.is_w7a8 else "in a block")
            + f". pack_weights and quantize_activations_q8 stored arrays of {m} x "
            f"{wide} and 3 x {wide} numbers where the kernel reads them"
        )
    return Fact(
        id=fact_id("quant-equivalence", q_name, detail=f"{arg}:{bq.scheme}"),
        kind="quant-equivalence", statement=statement, status=status,
        decided_by="isl+polynomial-identity", owner=q_name,
        rests_on=tuple(f.id for f in (*layout.facts, *dot_facts)),
        provenance=provenance,
    )


def quantize_kernel(
    kernel_or_sched: Any,
    arg: str,
    scheme: BlockQuant | str = "Q8_0",
    *,
    target: str | None = None,
    k_tile: int | None = None,
    name: str | None = None,
) -> QuantizedSchedule:
    """Lower a pure FP32 Loopty ``@kernel``/``Schedule`` to a quantized schedule."""
    from lanky.ledger import Status

    from loopty.backends.dot_isa import check_dot_obligations
    from loopty.schedule import IllegalCast, Schedule
    from loopty.schedule.fusion import _discharge_obligations
    from loopty.schedule.rewrites import derived
    from loopty.verify.tcb_gate import verify_template_domain_contract
    from loopty.verify.tolerance_claim import refuse_unfollowed

    bq = BlockQuant.from_spec(scheme)
    refuse_unfollowed(kernel_or_sched, f"quantize({arg!r}, {scheme!r})")
    if k_tile is not None:
        if not bq.is_w7a8:
            raise ValueError(
                f"k_tile is only supported for W7A8 quantization, not {bq.scheme!r}"
            )
        if not isinstance(k_tile, int) or isinstance(k_tile, bool) or k_tile <= 0:
            raise ValueError(f"k_tile must be a positive integer, got {k_tile!r}")

    if isinstance(kernel_or_sched, Schedule):
        orig_kernel = getattr(kernel_or_sched, "_source", kernel_or_sched)
        term = kernel_or_sched.term
        resolved_target = target or kernel_or_sched.target
    else:
        orig_kernel, term, resolved_target = (
            kernel_or_sched, kernel_or_sched.term, target or "c"
        )

    # 0. Permanent TCB domain-contract gate: refuse masked/guarded linear kernels
    verify_template_domain_contract(
        term, template_name=f"quantize:{bq.scheme}:{term.name}",
        supported_masks=("dense",), allow_guards=False,
    )

    pattern = _analyze_linear_kernel(term, arg)
    if pattern.weight_transposed:
        raise ValueError(
            f"transposed weight access {arg}[k, r] in {term.name!r} is not "
            f"yet supported; write {arg}[r, k] with shape (M, K)"
        )

    layout = _layout_for_scheme(bq, k_tile=k_tile)
    dot_name = f"{term.name}_{bq.scheme.lower()}"
    dot_spec = _dot_spec(bq, dot_name)

    dot_facts = tuple(check_dot_obligations(dot_spec))
    refuted_dot = [f for f in dot_facts if f.status == Status.REFUTED]
    if refuted_dot:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted_dot)
        raise IllegalCast(
            f"quantization {bq.scheme} on {term.name!r} failed dot_isa "
            f"overflow/range proof: {details}"
        )

    q_name = name or dot_name
    source = _synthesize_quantized_source(pattern, bq, q_name, k_tile=k_tile)
    q_kernel = _compile_quantized_kernel(source, q_name)
    obligations = _discharge_obligations(q_kernel.term)
    refuted_isl = [f for f in obligations if f.status == Status.REFUTED]
    if refuted_isl:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted_isl)
        raise IllegalCast(
            f"synthesized quantized kernel {q_name!r} failed ISL obligations: {details}"
        )
    derived(q_kernel.term, term, by=f"quantize({arg!r}, {bq.scheme!r})")

    error_bound_fact = _error_bound_fact(q_name, arg, bq, k_tile)
    equivalence_fact = _equivalence_fact(
        q_kernel.term, q_name, arg, bq, pattern, layout, k_tile, dot_spec, dot_facts
    )
    for fact in (error_bound_fact, equivalence_fact):
        if fact.status == Status.REFUTED:
            raise IllegalCast(f"quantized kernel {q_name!r}: {fact.statement}")

    return QuantizedSchedule(
        kernel=q_kernel, schedule=Schedule(q_kernel, target=resolved_target),
        source=source, orig_kernel=orig_kernel, arg=arg, scheme=bq, layout=layout,
        obligations=obligations, dot_facts=dot_facts,
        error_bound_fact=error_bound_fact, dot_spec=dot_spec,
        is_batched=pattern.is_batched, has_bias=pattern.bias_name is not None,
        bias_name=pattern.bias_name, act_name=pattern.act_name,
        out_name=pattern.out_name, target=resolved_target, k_tile=k_tile,
        equivalence_fact=equivalence_fact,
    )


def _match_precision(
    layer_name: str,
    precision_map: Mapping[str, BlockQuant | str],
    default: BlockQuant | str | None,
) -> BlockQuant:
    if layer_name in precision_map:
        return BlockQuant.from_spec(precision_map[layer_name])
    for pat, spec in precision_map.items():
        if fnmatch.fnmatchcase(layer_name, pat):
            return BlockQuant.from_spec(spec)
    for pat, spec in precision_map.items():
        if not any(ch in pat for ch in "*?[") and layer_name.startswith(f"{pat}."):
            return BlockQuant.from_spec(spec)
    if default is not None:
        return BlockQuant.from_spec(default)
    raise KeyError(
        f"layer {layer_name!r} matched no pattern in precision_map "
        f"{list(precision_map)} and no default scheme was provided"
    )


def quantize_layer_map(
    kernels: Mapping[str, Any],
    precision_map: Mapping[str, BlockQuant | str],
    *,
    arg: str | Mapping[str, str] = "W",
    default: BlockQuant | str | None = None,
    target: str = "c",
) -> dict[str, QuantizedSchedule]:
    """Apply a mixed-precision quantization policy across a dict of layer kernels."""
    out: dict[str, QuantizedSchedule] = {}
    for layer_name, k_or_s in kernels.items():
        scheme = _match_precision(layer_name, precision_map, default)
        w_arg = arg[layer_name] if isinstance(arg, Mapping) else arg
        safe_name = layer_name.replace(".", "_").replace("-", "_")
        out[layer_name] = quantize_kernel(
            k_or_s, w_arg, scheme, target=target,
            name=f"{safe_name}_{scheme.scheme.lower()}",
        )
    return out
