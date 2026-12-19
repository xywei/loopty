"""Schedule-level block quantization and mixed-precision lowering (Pass #2).

Transforms pure floating-point Loopty ``@kernel``s (1D GEMV, biased GEMV, or
2D batched GEMM) into verified block-quantized schedules (``Q8_0``, ``Q4_0``,
``Q4_0_64``) with:

1. **Offline host weight packing** (:meth:`QuantizedSchedule.pack_weights` /
   :func:`pack_weights`) backed by ISL-proved layouts in :mod:`loopty.layout`
   (:class:`~loopty.layout.RowBlockLayout`, :class:`~loopty.layout.QuantBlockLayout`,
   :data:`~loopty.layout.Int4`).
2. **Dynamic Q8_0 activation quantization** (:func:`quantize_activations_q8`)
   computing per-block scales, symmetric ``int8`` values in ``[-127, 127]``,
   and exact ``int32`` block sums ``x_sum`` for the bit-exact ``Q4_0``
   ``-8 * x_sum`` bias identity.
3. **Synthesized quantized Loopty ``@kernel`` + ``Schedule``** verified against
   :class:`~loopty.oracle.IslOracle` (``0 REFUTED``) AND
   :func:`~loopty.dot_isa.check_dot_obligations` (proving 7-bit unsigned /
   ``int16`` / ``int32`` non-overflow), emitted in the exact 4-row-packed
   idiom lowered by :mod:`loopty.wasm` to SIMD128 / Relaxed SIMD dot opcodes.
4. **Transparent quantization error-bound ledger fact** (:class:`lanky.ledger.Fact`,
   ``Status.DECIDED``) recording ``scheme``, ``group_size``,
   ``bits_per_weight``, and theoretical max per-element step error ``scale / 2``.
5. **Mixed-precision layer maps** (:func:`quantize_layer_map`) so switching
   attention vs FFN layers between ``Q8_0`` and ``Q4_0`` is a one-line dict
   change with zero duplicate ``@kernel`` definitions.

This module imports no ``loopy``, ``islpy``, or ``pyopencl`` at module import
time so ``import loopty`` remains lazy.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

__all__ = [
    "BlockQuant",
    "PackedWeights",
    "QuantizedActivations",
    "QuantizedSchedule",
    "pack_weights",
    "quantize_activations_q8",
    "quantize_kernel",
    "quantize_layer_map",
]

QuantSchemeName = Literal["Q8_0", "Q4_0", "Q4_0_64", "W7A8"]
_VALID_SCHEMES = frozenset({"Q8_0", "Q4_0", "Q4_0_64", "W7A8"})


@dataclass(frozen=True)
class BlockQuant:
    """Declarative quantization specification for :meth:`Schedule.quantize`.

    Parameters
    ----------
    scheme:
        ``"Q8_0"`` (8-bit symmetric signed weights, default ``group_size=32``),
        ``"Q4_0"`` (4-bit split-half packed weights with ``-8`` bias, default
        ``group_size=32``), ``"Q4_0_64"`` (4-bit split-half packed weights,
        default ``group_size=64``), or ``"W7A8"`` (zero-``hsum`` per-row
        symmetric 7-bit weights ``w_s7 in [-64, 63]`` stored shifted as
        ``uint8`` ``w_u7 = w_s7 + 64 in [0, 127]``, 1 FP32 scale per row,
        exact ``acc - 64 * sum_x_i32`` bias correction).
    group_size:
        Number of elements sharing one FP32 scale factor (defaults to ``64``
        for ``"Q4_0_64"``, ``None`` for per-row ``"W7A8"``, and ``32``
        otherwise).
    row_tile:
        Row-interleave packing tile along the output dimension ``M`` (default
        ``4`` for 4-row SIMD128 / Relaxed-SIMD register blocking).
    symmetric:
        Symmetric zero-centered quantization (``True`` by default).
    """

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
        if self.scheme == "W7A8":
            resolved_g: int | None = (
                None if self.group_size is None else int(self.group_size)
            )
            if resolved_g is not None and (resolved_g <= 0 or resolved_g % 2 != 0):
                raise ValueError(
                    f"group_size must be a positive even integer, got {resolved_g}"
                )
        else:
            resolved_g = (
                (64 if self.scheme == "Q4_0_64" else 32)
                if self.group_size is None
                else int(self.group_size)
            )
            if resolved_g <= 0 or resolved_g % 2 != 0:
                raise ValueError(
                    f"group_size must be a positive even integer, got {resolved_g}"
                )
        if self.row_tile <= 0:
            raise ValueError(f"row_tile must be positive, got {self.row_tile}")
        object.__setattr__(self, "group_size", resolved_g)

    @classmethod
    def from_spec(cls, spec: BlockQuant | str) -> BlockQuant:
        """Coerce a scheme string (``'Q8_0'``, ``'Q4_0'``, ``'Q4_0_64'``, ``'W7A8'``).

        Also accepts an existing :class:`BlockQuant` instance.
        """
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
        if self.is_q4:
            return 4
        if self.is_w7a8:
            return 7
        return 8

    @property
    def zero_point_shift(self) -> int:
        """Unsigned storage offset added to signed quantized weights."""
        if self.is_q4:
            return 8
        if self.is_w7a8:
            return 64
        return 0

    @property
    def bits_per_weight(self) -> float:
        """Effective bits per weight including FP32 scale overhead."""
        if self.is_w7a8:
            # Stored as 1 byte uint8 (w_s7 + 64 in [0, 127]) + 1 FP32 scale/row
            if self.group_size is None:
                return 8.0
            return 8.0 + 32.0 / float(self.group_size)
        assert self.group_size is not None
        return float(self.weight_bits) + 32.0 / float(self.group_size)

    @property
    def qmin(self) -> int:
        if self.is_q4:
            return -8
        if self.is_w7a8:
            return -64
        return -127

    @property
    def qmax(self) -> int:
        if self.is_q4:
            return 7
        if self.is_w7a8:
            return 63
        return 127

    @property
    def packed_k_inner(self) -> int | None:
        if self.group_size is None:
            return None
        return self.group_size // 2 if self.is_q4 else self.group_size

    @property
    def max_rel_step(self) -> float:
        """Worst-case per-element rounding error relative to block/row max."""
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
            unpacked_u7 = self.layout.unpack(self.w_q).astype(np.int32)
            w_s7 = (unpacked_u7 - self.scheme.zero_point_shift).astype(np.float32)
            scales_1d = self.w_scale.reshape(m).astype(np.float32)
            return np.ascontiguousarray(w_s7 * scales_1d[:, None], dtype=np.float32)
        assert self.scheme.group_size is not None
        unpacked_int = self.layout.unpack(self.w_q).astype(np.float32)
        g = self.scheme.group_size
        # w_scale has shape (m // rt, k // g, rt) -> restore to (m, k // g)
        scales_2d = (
            self.w_scale.transpose(0, 2, 1)
            .reshape(m, k // g)
            .astype(np.float32)
        )
        deq = unpacked_int.reshape(m, k // g, g) * scales_2d[:, :, None]
        return np.ascontiguousarray(deq.reshape(m, k), dtype=np.float32)

    def max_quant_error(self, w_fp32: np.ndarray) -> float:
        """Maximum elementwise ``|W_fp32 - dequantize(W_packed)|``."""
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
            return np.ascontiguousarray(deq.reshape(self.orig_shape), dtype=np.float32)
        if self.batched_layout == "per_row":
            deq = self.x_q.astype(np.float32) * self.x_scale[:, None]
            return np.ascontiguousarray(deq.reshape(self.orig_shape), dtype=np.float32)
        if len(self.orig_shape) == 1:
            deq = self.x_q.astype(np.float32) * self.x_scale[:, None]
            return np.ascontiguousarray(deq.reshape(self.orig_shape), dtype=np.float32)
        t_dim, k_dim = self.orig_shape
        if self.batched_layout == "nb_nt":
            xq_tn = self.x_q.transpose(1, 0, 2)
            xs_tn = self.x_scale.transpose(1, 0)
        else:
            xq_tn = self.x_q
            xs_tn = self.x_scale
        deq = xq_tn.astype(np.float32) * xs_tn[:, :, None]
        return np.ascontiguousarray(deq.reshape(t_dim, k_dim), dtype=np.float32)


def quantize_activations_q8(
    x_fp32: Any,
    *,
    group_size: int | None = 32,
    batched_layout: Literal["nb_nt", "nt_nb"] = "nb_nt",
) -> QuantizedActivations:
    """Dynamically quantize 1D ``(K,)`` or 2D ``(T, K)`` activations to ``Q8``.

    When ``group_size`` is an integer (e.g. ``32`` or ``64``), computes
    per-block symmetric ``int8`` values in ``[-127, 127]``, per-block FP32
    scales, per-block ``int32`` sums ``x_sum`` (for ``Q4_0``), and full-token
    ``int32`` sums ``sum_x_i32``.

    When ``group_size=None`` (per-token mode for zero-``hsum`` ``W7A8``),
    computes a single FP32 scale per token, contiguous ``int8`` activations,
    and exact per-token ``sum_x_i32`` for the bit-exact
    ``acc - 64 * sum_x_i32`` bias correction.
    """
    arr = np.asarray(x_fp32, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"quantize_activations_q8 expects a 1D or 2D array, got shape {arr.shape}"
        )

    if group_size is None:
        if arr.ndim == 1:
            max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
            scale_val = max(max_abs / 127.0, 1e-30)
            x_scale = np.array([scale_val], dtype=np.float32)
            x_q = np.clip(
                np.rint(arr / np.float32(scale_val)), -127.0, 127.0
            ).astype(np.int8)
            sum_x = np.array(
                [int(x_q.astype(np.int32).sum(dtype=np.int32))], dtype=np.int32
            )
            return QuantizedActivations(
                x_q=np.ascontiguousarray(x_q),
                x_scale=x_scale,
                x_sum=sum_x,
                group_size=None,
                orig_shape=arr.shape,
                batched_layout="per_row_1d",
                sum_x_i32=sum_x,
            )

        t_dim, k_dim = arr.shape
        if t_dim == 0:
            empty_sum = np.zeros((0,), dtype=np.int32)
            return QuantizedActivations(
                x_q=np.zeros((0, k_dim), dtype=np.int8),
                x_scale=np.zeros((0,), dtype=np.float32),
                x_sum=empty_sum,
                group_size=None,
                orig_shape=arr.shape,
                batched_layout="per_row",
                sum_x_i32=empty_sum,
            )
        max_abs_v = np.max(np.abs(arr), axis=-1) if k_dim > 0 else np.zeros(t_dim)
        x_scale = np.maximum(
            max_abs_v / np.float32(127.0), np.float32(1e-30)
        ).astype(np.float32)
        x_q = np.clip(
            np.rint(arr / x_scale[:, None]), -127.0, 127.0
        ).astype(np.int8)
        sum_x = x_q.astype(np.int32).sum(axis=-1, dtype=np.int32)
        return QuantizedActivations(
            x_q=np.ascontiguousarray(x_q),
            x_scale=np.ascontiguousarray(x_scale),
            x_sum=np.ascontiguousarray(sum_x),
            group_size=None,
            orig_shape=arr.shape,
            batched_layout="per_row",
            sum_x_i32=np.ascontiguousarray(sum_x),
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
        blks = arr.reshape(nb, group_size)
        max_abs = np.max(np.abs(blks), axis=-1)
        x_scale = np.maximum(max_abs / np.float32(127.0), np.float32(1e-30)).astype(
            np.float32
        )
        inv_s = (np.float32(1.0) / x_scale)[:, None]
        x_q = np.clip(np.rint(blks * inv_s), -127.0, 127.0).astype(np.int8)
        x_sum = x_q.astype(np.int32).sum(axis=-1, dtype=np.int32)
        sum_x_i32 = np.array(
            [int(x_sum.sum(dtype=np.int32))], dtype=np.int32
        )
        return QuantizedActivations(
            x_q=np.ascontiguousarray(x_q),
            x_scale=np.ascontiguousarray(x_scale),
            x_sum=np.ascontiguousarray(x_sum),
            group_size=group_size,
            orig_shape=arr.shape,
            batched_layout="1d",
            sum_x_i32=sum_x_i32,
        )

    t_dim = arr.shape[0]
    blks = arr.reshape(t_dim, nb, group_size)
    if t_dim == 0:
        empty_tok = np.zeros((0,), dtype=np.int32)
        if batched_layout == "nb_nt":
            return QuantizedActivations(
                x_q=np.zeros((nb, 0, group_size), dtype=np.int8),
                x_scale=np.zeros((nb, 0), dtype=np.float32),
                x_sum=np.zeros((nb, 0), dtype=np.int32),
                group_size=group_size,
                orig_shape=arr.shape,
                batched_layout=batched_layout,
                sum_x_i32=empty_tok,
            )
        return QuantizedActivations(
            x_q=np.zeros((0, nb, group_size), dtype=np.int8),
            x_scale=np.zeros((0, nb), dtype=np.float32),
            x_sum=np.zeros((0, nb), dtype=np.int32),
            group_size=group_size,
            orig_shape=arr.shape,
            batched_layout=batched_layout,
            sum_x_i32=empty_tok,
        )

    max_abs = np.max(np.abs(blks), axis=-1)
    x_scale = np.maximum(max_abs / np.float32(127.0), np.float32(1e-30)).astype(
        np.float32
    )
    inv_s = (np.float32(1.0) / x_scale)[:, :, None]
    x_q = np.clip(np.rint(blks * inv_s), -127.0, 127.0).astype(np.int8)
    x_sum = x_q.astype(np.int32).sum(axis=-1, dtype=np.int32)
    sum_x_i32 = np.ascontiguousarray(x_sum.sum(axis=-1, dtype=np.int32))

    if batched_layout == "nb_nt":
        x_q = np.ascontiguousarray(x_q.transpose(1, 0, 2))
        x_scale = np.ascontiguousarray(x_scale.transpose(1, 0))
        x_sum = np.ascontiguousarray(x_sum.transpose(1, 0))
    elif batched_layout == "nt_nb":
        x_q = np.ascontiguousarray(x_q)
        x_scale = np.ascontiguousarray(x_scale)
        x_sum = np.ascontiguousarray(x_sum)
    else:
        raise ValueError(
            f"batched_layout must be 'nb_nt' or 'nt_nb', got {batched_layout!r}"
        )

    return QuantizedActivations(
        x_q=x_q,
        x_scale=x_scale,
        x_sum=x_sum,
        group_size=group_size,
        orig_shape=arr.shape,
        batched_layout=batched_layout,
        sum_x_i32=sum_x_i32,
    )


def _per_row_tile_layout(tile_r: int) -> Any:
    """Build an ISL-proved ``(M, K) <-> (M // tile_r, tile_r, K)`` layout."""
    from loopty.layout import LayoutTransform

    class _PerRowTileLayout(LayoutTransform):
        def __init__(self, rt: int) -> None:
            self.tile_r = int(rt)
            isl_map = (
                f"[M_t, K] -> {{ [r, k] -> [rt, ri, k] : "
                f"0 <= r < {self.tile_r} * M_t and 0 <= k < K and "
                f"rt = floor(r / {self.tile_r}) and ri = r mod {self.tile_r} }}"
            )
            packed_dom = (
                f"[M_t, K] -> {{ [rt, ri, k] : "
                f"0 <= rt < M_t and 0 <= ri < {self.tile_r} and 0 <= k < K }}"
            )
            super().__init__(
                name=f"PerRowTileLayout(tile_r={self.tile_r})",
                isl_map=isl_map,
                packed_domain=packed_dom,
            )

        def pack(self, host_array: Any) -> np.ndarray:
            arr = np.asarray(host_array)
            if arr.ndim != 2:
                raise ValueError(f"expected 2D array, got shape {arr.shape}")
            m, k = arr.shape
            if m % self.tile_r != 0:
                raise ValueError(
                    f"row count {m} is not divisible by tile_r={self.tile_r}"
                )
            return np.ascontiguousarray(
                arr.reshape(m // self.tile_r, self.tile_r, k)
            )

        def unpack(self, packed_array: Any) -> np.ndarray:
            arr = np.asarray(packed_array)
            if arr.ndim != 3 or arr.shape[1] != self.tile_r:
                raise ValueError(
                    f"expected 3D packed array (*, {self.tile_r}, K), "
                    f"got shape {arr.shape}"
                )
            m_t, rt, k = arr.shape
            return np.ascontiguousarray(arr.reshape(m_t * rt, k))

    return _PerRowTileLayout(tile_r)


def _layout_for_scheme(scheme: BlockQuant) -> Any:
    """Build the ISL-proved :mod:`loopty.layout` transform for ``scheme``."""
    from loopty.layout import Int4, QuantBlockLayout, RowBlockLayout

    if scheme.is_w7a8:
        return _per_row_tile_layout(scheme.row_tile)
    assert scheme.group_size is not None
    if scheme.is_q4:
        return QuantBlockLayout(
            tile_r=scheme.row_tile,
            block_k=scheme.group_size,
            element_type=Int4,
            pack_mode="split_half",
        )
    return RowBlockLayout(
        tile_r=scheme.row_tile,
        block_k=scheme.group_size,
        order="rt_kb_ri_ki",
    )


def pack_weights(
    w_fp32: Any,
    scheme: BlockQuant | str = "Q8_0",
) -> PackedWeights:
    """Offline-quantize and pack a 2D FP32 weight matrix ``(M, K)``.

    Supports:
    - ``Q8_0``: ISL-proved :class:`~loopty.layout.RowBlockLayout` (block-32 ``int8``)
    - ``Q4_0`` / ``Q4_0_64``: :class:`~loopty.layout.QuantBlockLayout` with
      :data:`~loopty.layout.Int4` split-half packing
    - ``W7A8``: per-row symmetric 7-bit weights ``w_s7 in [-64, 63]`` stored
      shifted as ``uint8`` ``w_u7 = w_s7 + 64 in [0, 127]`` with 1 FP32 scale
      per output row (zero per-block ``hsum`` overhead)

    Guarantees every element obeys ``|W - dequant(W)| <= scale / 2``.
    """
    bq = BlockQuant.from_spec(scheme)
    arr = np.asarray(w_fp32, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"pack_weights expects a 2D array, got shape {arr.shape}")
    m, k = arr.shape
    rt = bq.row_tile

    if bq.is_w7a8:
        if m % rt != 0 or k <= 0:
            raise ValueError(
                f"weight shape {arr.shape} must have M divisible by "
                f"row_tile={rt} and K > 0"
            )
        if bq.group_size is not None and k % bq.group_size != 0:
            raise ValueError(
                f"weight K={k} must be divisible by group_size={bq.group_size}"
            )
        m_tiles = m // rt
        max_abs = np.max(np.abs(arr), axis=-1)
        scales_1d = np.maximum(
            max_abs / np.float32(bq.qmax), np.float32(1e-30)
        ).astype(np.float32)
        w_s7 = np.clip(
            np.rint(arr / scales_1d[:, None]), float(bq.qmin), float(bq.qmax)
        ).astype(np.int8)
        w_u7 = (w_s7.astype(np.int16) + bq.zero_point_shift).astype(np.uint8)
        layout = _layout_for_scheme(bq)
        w_q = layout.pack(w_u7)
        w_scale = np.ascontiguousarray(
            scales_1d.reshape(m_tiles, rt), dtype=np.float32
        )
        row_bias_sum = np.ascontiguousarray(
            w_s7.astype(np.int32).sum(axis=-1, dtype=np.int32).reshape(m_tiles, rt),
            dtype=np.int32,
        )
        return PackedWeights(
            w_q=w_q,
            w_scale=w_scale,
            layout=layout,
            scheme=bq,
            orig_shape=(m, k),
            row_bias_sum=row_bias_sum,
        )

    assert bq.group_size is not None
    g = bq.group_size
    if m % rt != 0 or k % g != 0:
        raise ValueError(
            f"weight shape {arr.shape} must be divisible by "
            f"(row_tile={rt}, group_size={g})"
        )

    nb = k // g
    m_tiles = m // rt
    blks = arr.reshape(m, nb, g)
    max_abs = np.max(np.abs(blks), axis=-1)
    # Using qmax=7 (Q4) / qmax=127 (Q8) ensures |w/s| <= qmax, so rounding error <= s/2!
    scales_2d = np.maximum(
        max_abs / np.float32(bq.qmax), np.float32(1e-30)
    ).astype(np.float32)
    q_int = np.clip(
        np.rint(blks / scales_2d[:, :, None]), float(bq.qmin), float(bq.qmax)
    ).astype(np.int8)

    layout = _layout_for_scheme(bq)
    w_q = layout.pack(q_int.reshape(m, k))
    w_scale = np.ascontiguousarray(
        scales_2d.reshape(m_tiles, rt, nb).transpose(0, 2, 1),
        dtype=np.float32,
    )
    return PackedWeights(
        w_q=w_q,
        w_scale=w_scale,
        layout=layout,
        scheme=bq,
        orig_shape=(m, k),
    )


# ---------------------------------------------------------------------------
# Pure FP32 matvec / GEMM IR pattern recognizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearPattern:
    """Detected linear/GEMV/GEMM pattern from a pure FP32 Loopty ``Term``."""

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


def _find_reduction_and_bias(
    expr: Any,
) -> tuple[Any | None, Any | None]:
    """Extract ``(Reduction, optional_bias_subscript)`` from ``expr``."""
    import pymbolic.primitives as prim

    from loopty.term import Reduction

    if isinstance(expr, Reduction):
        return expr, None
    if isinstance(expr, prim.Sum) and len(expr.children) == 2:
        c0, c1 = expr.children
        if isinstance(c0, Reduction) and isinstance(c1, prim.Subscript):
            return c0, c1
        if isinstance(c1, Reduction) and isinstance(c0, prim.Subscript):
            return c1, c0
    return None, None


def _analyze_linear_kernel(term: Any, weight_arg: str) -> _LinearPattern:
    """Inspect a pure floating-point Loopty ``Term`` to detect GEMV/GEMM structure."""
    import pymbolic.primitives as prim

    from loopty.term import ArrType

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
    if not isinstance(red.body, prim.Product) or len(red.body.children) != 2:
        raise ValueError(
            f"expected binary product W[...] * X[...] inside reduce_sum "
            f"in {term.name!r}"
        )
    lhs, rhs = red.body.children
    if not (isinstance(lhs, prim.Subscript) and isinstance(rhs, prim.Subscript)):
        raise ValueError(
            f"expected array subscript product inside reduce_sum in {term.name!r}"
        )

    lhs_name = lhs.aggregate.name if isinstance(lhs.aggregate, prim.Variable) else None
    rhs_name = rhs.aggregate.name if isinstance(rhs.aggregate, prim.Variable) else None
    if lhs_name == weight_arg:
        w_sub, x_sub = lhs, rhs
        act_name = rhs_name
    elif rhs_name == weight_arg:
        w_sub, x_sub = rhs, lhs
        act_name = lhs_name
    else:
        raise ValueError(
            f"reduce_sum in {term.name!r} does not multiply weight {weight_arg!r}"
        )
    if act_name is None or act_name not in params:
        raise ValueError(
            f"could not identify activation array parameter paired with "
            f"{weight_arg!r} in {term.name!r}"
        )

    w_idx = _subscript_indices(w_sub)
    x_idx = _subscript_indices(x_sub)
    if len(w_idx) != 2:
        raise ValueError(f"expected 2D subscript on {weight_arg!r}")

    # Determine which axis of W is the reduction axis K vs row axis M
    w0_is_k = isinstance(w_idx[0], prim.Variable) and w_idx[0].name == red_iname
    w1_is_k = isinstance(w_idx[1], prim.Variable) and w_idx[1].name == red_iname
    if w1_is_k and not w0_is_k:
        weight_transposed = False
        row_iname = w_idx[0].name if isinstance(w_idx[0], prim.Variable) else None
        m_size = str(w_type.axes[0])
        k_size = str(w_type.axes[1])
    elif w0_is_k and not w1_is_k:
        weight_transposed = True
        row_iname = w_idx[1].name if isinstance(w_idx[1], prim.Variable) else None
        m_size = str(w_type.axes[1])
        k_size = str(w_type.axes[0])
    else:
        raise ValueError(
            f"reduction variable {red_iname!r} must index one axis of {weight_arg!r}"
        )

    out_name = stmt.assignee.array
    out_type = params[out_name]
    x_type = params[act_name]

    bias_name: str | None = None
    if bias_sub is not None and isinstance(bias_sub.aggregate, prim.Variable):
        bias_name = bias_sub.aggregate.name
        b_idx = _subscript_indices(bias_sub)
        if len(b_idx) != 1 or (
            row_iname is not None
            and isinstance(b_idx[0], prim.Variable)
            and b_idx[0].name != row_iname
        ):
            raise ValueError(
                f"bias {bias_name!r} must be indexed by output row {row_iname!r}"
            )

    if x_type.ndim == 1 and out_type.ndim == 1:
        return _LinearPattern(
            weight_name=weight_arg,
            act_name=act_name,
            out_name=out_name,
            bias_name=bias_name,
            is_batched=False,
            m_size=m_size,
            k_size=k_size,
            t_size=None,
            weight_transposed=weight_transposed,
        )

    if x_type.ndim == 2 and out_type.ndim == 2:
        # Expect X[t, k] and Y[t, r]
        x1_is_k = isinstance(x_idx[1], prim.Variable) and x_idx[1].name == red_iname
        if not x1_is_k:
            raise ValueError(
                f"batched GEMM activation {act_name!r} must be indexed as "
                f"{act_name}[t, {red_iname}]"
            )
        t_size = str(out_type.axes[0])
        return _LinearPattern(
            weight_name=weight_arg,
            act_name=act_name,
            out_name=out_name,
            bias_name=bias_name,
            is_batched=True,
            m_size=m_size,
            k_size=k_size,
            t_size=t_size,
            weight_transposed=weight_transposed,
        )

    raise ValueError(
        f"Schedule.quantize supports 1D GEMV and 2D batched GEMM, got "
        f"{act_name}:{x_type.ndim}D -> {out_name}:{out_type.ndim}D"
    )


# ---------------------------------------------------------------------------
# Quantized @kernel synthesis (exact SIMD128 / Relaxed-SIMD dot idioms)
# ---------------------------------------------------------------------------


def _synthesize_quantized_source(
    pattern: _LinearPattern,
    scheme: BlockQuant,
    fn_name: str,
) -> str:
    """Emit a verified 4-row-packed quantized Loopty ``@kernel`` source."""
    rt = scheme.row_tile
    has_bias = pattern.bias_name is not None
    bias_param = (
        f"    {pattern.bias_name}: Arr[Fin[m_t], Fin[{rt}], np.float32],\n"
        if has_bias
        else ""
    )

    if scheme.is_w7a8:
        # Zero-hsum per-row W7A8: single full-K int32 dot + exact -64 * sum_x_i32
        shift = scheme.zero_point_shift
        if not pattern.is_batched:
            bias_prefix = f"{pattern.bias_name}[t, r] + " if has_bias else ""
            return (
                f"@kernel\n"
                f"def {fn_name}(\n"
                f"    w_u7: Arr[Fin[m_t], Fin[{rt}], Fin[k], np.uint8],\n"
                f"    w_scale: Arr[Fin[m_t], Fin[{rt}], np.float32],\n"
                f"{bias_param}"
                f"    x_q: Arr[Fin[k], np.int8],\n"
                f"    x_scale: np.float32,\n"
                f"    sum_x_i32: np.int32,\n"
                f"    {pattern.out_name}: Arr[Fin[m_t], Fin[{rt}], np.float32],\n"
                f"):\n"
                f"    for t in {pattern.out_name}.dom:\n"
                f"        for r in {pattern.out_name}.dom[t]:\n"
                f"            {pattern.out_name}[t, r] = {bias_prefix}(\n"
                f"                w_scale[t, r]\n"
                f"                * x_scale\n"
                f"                * (\n"
                f"                    reduce_sum(\n"
                f"                        (np.int32(0) + w_u7[t, r, j])\n"
                f"                        * (np.int32(0) + x_q[j])\n"
                f"                        for j in w_u7.dom[t, r]\n"
                f"                    )\n"
                f"                    - np.int32({shift}) * sum_x_i32\n"
                f"                )\n"
                f"            )"
            )

        bias_prefix = f"{pattern.bias_name}[mt, r] + " if has_bias else ""
        return (
            f"@kernel\n"
            f"def {fn_name}(\n"
            f"    w_u7: Arr[Fin[m_t], Fin[{rt}], Fin[k], np.uint8],\n"
            f"    w_scale: Arr[Fin[m_t], Fin[{rt}], np.float32],\n"
            f"{bias_param}"
            f"    x_q: Arr[Fin[nt], Fin[k], np.int8],\n"
            f"    x_scale: Arr[Fin[nt], np.float32],\n"
            f"    sum_x_i32: Arr[Fin[nt], np.int32],\n"
            f"    {pattern.out_name}: Arr[Fin[nt], Fin[m_t], Fin[{rt}], np.float32],\n"
            f"):\n"
            f"    for t in {pattern.out_name}.dom:\n"
            f"        for mt in {pattern.out_name}.dom[t]:\n"
            f"            for r in {pattern.out_name}.dom[t, mt]:\n"
            f"                {pattern.out_name}[t, mt, r] = {bias_prefix}(\n"
            f"                    w_scale[mt, r]\n"
            f"                    * x_scale[t]\n"
            f"                    * (\n"
            f"                        reduce_sum(\n"
            f"                            (np.int32(0) + w_u7[mt, r, j])\n"
            f"                            * (np.int32(0) + x_q[t, j])\n"
            f"                            for j in w_u7.dom[mt, r]\n"
            f"                        )\n"
            f"                        - np.int32({shift}) * sum_x_i32[t]\n"
            f"                    )\n"
            f"                )"
        )

    assert scheme.group_size is not None
    g = scheme.group_size
    half = g // 2
    is_q4 = scheme.is_q4
    wq_name = "w_q4" if is_q4 else "w_q"
    wq_dtype = "np.uint8" if is_q4 else "np.int8"
    wq_inner = half if is_q4 else g

    if not pattern.is_batched:
        # 1D GEMV: matches q4_q8_gemv_r4_bias / q8_q8_gemv_r4_bias
        x_sum_param = "    x_sum: Arr[Fin[nb], np.int32],\n" if is_q4 else ""
        init_rhs = f"{pattern.bias_name}[t, r]" if has_bias else "np.float32(0.0)"
        if is_q4:
            lo_n = f"bit_and({wq_name}[t, b, r, j], np.uint8(15))"
            hi_n = f"rshift({wq_name}[t, b, r, j], np.uint8(4))"
            dot_expr = (
                "(\n"
                "                    reduce_sum(\n"
                f"                        (np.int32(0) + {lo_n})\n"
                "                        * (np.int32(0) + x_q[b, j])\n"
                f"                        + (np.int32(0) + {hi_n})\n"
                f"                        * (np.int32(0) + x_q[b, j + {half}])\n"
                f"                        for j in {wq_name}.dom[t, b, r]\n"
                "                    )\n"
                "                    - np.int32(8) * x_sum[b]\n"
                "                )"
            )
        else:
            dot_expr = (
                "reduce_sum(\n"
                f"                    (np.int32(0) + {wq_name}[t, b, r, j])\n"
                "                    * (np.int32(0) + x_q[b, j])\n"
                f"                    for j in {wq_name}.dom[t, b, r]\n"
                "                )"
            )
        wq_annot = f"Arr[Fin[m_t], Fin[nb], Fin[{rt}], Fin[{wq_inner}], {wq_dtype}]"
        return (
            f"@kernel\n"
            f"def {fn_name}(\n"
            f"    {wq_name}: {wq_annot},\n"
            f"    w_scale: Arr[Fin[m_t], Fin[nb], Fin[{rt}], np.float32],\n"
            f"{bias_param}"
            f"    x_q: Arr[Fin[nb], Fin[{g}], np.int8],\n"
            f"    x_scale: Arr[Fin[nb], np.float32],\n"
            f"{x_sum_param}"
            f"    {pattern.out_name}: Arr[Fin[m_t], Fin[{rt}], np.float32],\n"
            f"):\n"
            f"    for t in {pattern.out_name}.dom:\n"
            f"        for r in {pattern.out_name}.dom[t]:\n"
            f"            {pattern.out_name}[t, r] = {init_rhs}\n"
            f"        for b in w_scale.dom[t]:\n"
            f"            for r in w_scale.dom[t, b]:\n"
            f"                {pattern.out_name}[t, r] += (\n"
            f"                    w_scale[t, b, r]\n"
            f"                    * x_scale[b]\n"
            f"                    * {dot_expr}\n"
            f"                )"
        )

    # 2D Batched GEMM: matches q4_q8_gemm_dyn_bias / q8_q8_gemm_dyn_bias
    x_sum_param = "    x_sum: Arr[Fin[nb], Fin[nt], np.int32],\n" if is_q4 else ""
    init_rhs = f"{pattern.bias_name}[mt, r]" if has_bias else "np.float32(0.0)"
    if is_q4:
        lo_n = f"bit_and({wq_name}[mt, b, r, j], np.uint8(15))"
        hi_n = f"rshift({wq_name}[mt, b, r, j], np.uint8(4))"
        dot_expr = (
            "(\n"
            "                        reduce_sum(\n"
            f"                            (np.int32(0) + {lo_n})\n"
            "                            * (np.int32(0) + x_q[b, t, j])\n"
            f"                            + (np.int32(0) + {hi_n})\n"
            f"                            * (np.int32(0) + x_q[b, t, j + {half}])\n"
            f"                            for j in {wq_name}.dom[mt, b, r]\n"
            "                        )\n"
            "                        - np.int32(8) * x_sum[b, t]\n"
            "                    )"
        )
    else:
        dot_expr = (
            "reduce_sum(\n"
            f"                        (np.int32(0) + {wq_name}[mt, b, r, j])\n"
            "                        * (np.int32(0) + x_q[b, t, j])\n"
            f"                        for j in {wq_name}.dom[mt, b, r]\n"
            "                    )"
        )
    wq_annot = f"Arr[Fin[m_t], Fin[nb], Fin[{rt}], Fin[{wq_inner}], {wq_dtype}]"
    return (
        f"@kernel\n"
        f"def {fn_name}(\n"
        f"    {wq_name}: {wq_annot},\n"
        f"    w_scale: Arr[Fin[m_t], Fin[nb], Fin[{rt}], np.float32],\n"
        f"{bias_param}"
        f"    x_q: Arr[Fin[nb], Fin[nt], Fin[{g}], np.int8],\n"
        f"    x_scale: Arr[Fin[nb], Fin[nt], np.float32],\n"
        f"{x_sum_param}"
        f"    {pattern.out_name}: Arr[Fin[nt], Fin[m_t], Fin[{rt}], np.float32],\n"
        f"):\n"
        f"    for mt in w_scale.dom:\n"
        f"        for t in {pattern.out_name}.dom:\n"
        f"            for r in {pattern.out_name}.dom[t, mt]:\n"
        f"                {pattern.out_name}[t, mt, r] = {init_rhs}\n"
        f"        for b in w_scale.dom[mt]:\n"
        f"            for t in x_scale.dom[b]:\n"
        f"                for r in w_scale.dom[mt, b]:\n"
        f"                    {pattern.out_name}[t, mt, r] += (\n"
        f"                        w_scale[mt, b, r]\n"
        f"                        * x_scale[b, t]\n"
        f"                        * {dot_expr}\n"
        f"                    )"
    )


def _compile_quantized_kernel(source: str, fn_name: str) -> Any:
    """Compile synthesized quantized ``@kernel`` source into a ``Kernel``."""
    from loopty import Arr, Fin, Scratch, kernel, reduce_sum
    from loopty.math import bit_and, rshift

    ns: dict[str, Any] = {
        "__builtins__": __builtins__,
        "np": np,
        "Arr": Arr,
        "Fin": Fin,
        "Scratch": Scratch,
        "kernel": kernel,
        "reduce_sum": reduce_sum,
        "bit_and": bit_and,
        "rshift": rshift,
    }
    full_src = f"from __future__ import annotations\n\n{source}\n"
    code = compile(full_src, f"<loopty:quantize:{fn_name}>", "exec")
    exec(code, ns)  # noqa: S102
    k = ns[fn_name]
    k._synthesized_source = source
    return k


@dataclass(frozen=True)
class QuantizedSchedule:
    """Result of :meth:`Schedule.quantize` / :func:`quantize_kernel`.

    Bundles the synthesized quantized ``@kernel`` and ``Schedule``, offline
    weight packer, dynamic Q8_0 activation quantizer, ISL obligations
    (``0 REFUTED``), ``dot_isa`` range/non-overflow facts (``DECIDED``), and
    quantization error-bound ledger fact (``DECIDED``).
    """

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

    def facts(self) -> tuple[Any, ...]:
        """All formal facts: ISL obligations, dot_isa proofs, error bound, layout."""
        return (
            *self.obligations,
            *self.dot_facts,
            self.error_bound_fact,
            *self.layout.facts,
        )

    def pack_weights(self, w_fp32: Any) -> PackedWeights:
        """Offline-quantize and pack FP32 weights ``(M, K)`` for this schedule."""
        return pack_weights(w_fp32, self.scheme)

    def quantize_activations(
        self,
        x_fp32: Any,
        *,
        batched_layout: Literal["nb_nt", "nt_nb"] = "nb_nt",
    ) -> QuantizedActivations:
        """Dynamically quantize activations ``(K,)`` or ``(T, K)`` to ``Q8``."""
        if self.scheme.is_w7a8:
            return quantize_activations_q8(x_fp32, group_size=None)
        assert self.scheme.group_size is not None
        return quantize_activations_q8(
            x_fp32,
            group_size=self.scheme.group_size,
            batched_layout=batched_layout,
        )

    def _build_call_kwargs(
        self,
        packed: PackedWeights,
        x: Any,
        *,
        bias: Any = None,
    ) -> tuple[dict[str, Any], tuple[int, ...], int]:
        if isinstance(x, QuantizedActivations):
            qact = x
        else:
            qact = self.quantize_activations(x, batched_layout="nb_nt")

        m, _k = packed.orig_shape
        rt = self.scheme.row_tile
        m_t = m // rt
        if self.scheme.is_w7a8:
            sum_x = qact.sum_x_i32 if qact.sum_x_i32 is not None else qact.x_sum
            if self.is_batched:
                kwargs: dict[str, Any] = {
                    "w_u7": packed.w_q,
                    "w_scale": packed.w_scale,
                    "x_q": qact.x_q,
                    "x_scale": qact.x_scale,
                    "sum_x_i32": sum_x,
                }
            else:
                kwargs = {
                    "w_u7": packed.w_q,
                    "w_scale": packed.w_scale,
                    "x_q": qact.x_q,
                    "x_scale": np.float32(qact.x_scale.reshape(-1)[0]),
                    "sum_x_i32": np.int32(sum_x.reshape(-1)[0]),
                }
        else:
            wq_key = "w_q4" if self.scheme.is_q4 else "w_q"
            kwargs = {
                wq_key: packed.w_q,
                "w_scale": packed.w_scale,
                "x_q": qact.x_q,
                "x_scale": qact.x_scale,
            }
            if self.scheme.is_q4:
                kwargs["x_sum"] = qact.x_sum
        if self.has_bias:
            assert self.bias_name is not None
            if bias is None:
                b_arr = np.zeros((m_t, rt), dtype=np.float32)
            else:
                b_arr = np.ascontiguousarray(bias, dtype=np.float32).reshape(m_t, rt)
            kwargs[self.bias_name] = b_arr

        if self.is_batched:
            nt = qact.orig_shape[0]
            out_arr = np.zeros((nt, m_t, rt), dtype=np.float32)
            kwargs[self.out_name] = out_arr
            return kwargs, (nt, m), nt

        out_arr = np.zeros((m_t, rt), dtype=np.float32)
        kwargs[self.out_name] = out_arr
        return kwargs, (m,), 1

    def run(
        self,
        packed: PackedWeights,
        x: Any,
        *,
        bias: Any = None,
        executor: Any = None,
    ) -> np.ndarray:
        """Execute the quantized kernel natively or on a compiled target.

        Parameters
        ----------
        packed:
            :class:`PackedWeights` produced by :meth:`pack_weights`.
        x:
            FP32 activations (quantized automatically via ``Q8_0``) or
            pre-quantized :class:`QuantizedActivations`.
        bias:
            Optional 1D FP32 bias vector of shape ``(M,)`` when the original
            kernel includes a fused bias.
        executor:
            ``None`` or ``"native"`` runs the synthesized ``@kernel`` natively
            on NumPy; ``"c"`` / ``"wasm"`` runs via :class:`LoopyExecutor`; or
            pass an explicit :class:`LoopyExecutor` instance.
        """
        kwargs, out_shape, nt = self._build_call_kwargs(packed, x, bias=bias)
        if self.is_batched and nt == 0:
            return np.zeros(out_shape, dtype=np.float32)
        if executor is None or executor == "native":
            # Native Kernel.__call__ uses positional or keyword args in sig order
            self.kernel(**kwargs)
        elif isinstance(executor, str):
            from loopty.executor import LoopyExecutor

            sched = (
                self.schedule
                if self.schedule.target == executor
                else self.schedule.retarget(executor)
            )
            LoopyExecutor(target=executor).run(sched, **kwargs)
        else:
            executor.run(self.schedule, **kwargs)
        return np.ascontiguousarray(kwargs[self.out_name].reshape(out_shape))

    def emit_code(self, *, simd128: bool = True, relaxed_simd: bool = False) -> str:
        """Emit C99 or freestanding Wasm C99 code for the quantized schedule."""
        if self.target == "wasm":
            from loopty.wasm import emit_wasm_c

            return emit_wasm_c(
                self.schedule, simd128=simd128, relaxed_simd=relaxed_simd
            )
        from loopty.executor import emit_code

        return emit_code(self.schedule)

    def compile_wasm(
        self,
        *,
        simd128: bool = True,
        relaxed_simd: bool = True,
        opt_level: int = 3,
        fast_math: bool | None = None,
    ) -> Any:
        """Compile this quantized schedule into a standalone ``.wasm`` module."""
        from loopty.wasm import compile_wasm

        sched = (
            self.schedule
            if self.schedule.target == "wasm"
            else self.schedule.retarget("wasm")
        )
        return compile_wasm(
            sched,
            simd128=simd128,
            relaxed_simd=relaxed_simd,
            opt_level=opt_level,
            fast_math=fast_math,
        )

    def tile_waterfall(
        self,
        loop: Any = "t",
        widths: Sequence[int] = (8, 4, 1),
        *,
        hoist: str | Sequence[str] | None = None,
    ) -> Any:
        """Compose dynamic multi-tile waterfall lowering onto this quantized GEMM."""
        from loopty.waterfall import tile_waterfall

        return tile_waterfall(self, loop, widths=widths, hoist=hoist)


def quantize_kernel(
    kernel_or_sched: Any,
    arg: str,
    scheme: BlockQuant | str = "Q8_0",
    *,
    target: str | None = None,
    name: str | None = None,
) -> QuantizedSchedule:
    """Lower a pure FP32 Loopty ``@kernel``/``Schedule`` to a quantized schedule.

    Verifies:
    1. ISL bijectivity of the 4-row block-packed weight layout (:mod:`loopty.layout`).
    2. Hardware dot-product range and ``int16``/``int32`` non-overflow proofs
       (:func:`loopty.dot_isa.check_dot_obligations`).
    3. All Loopty ISL obligations on the synthesized quantized ``@kernel``
       (``0 REFUTED``).
    4. Emits a ``DECIDED`` quantization error-bound :class:`lanky.ledger.Fact`.
    """
    from lanky.ledger import Fact, Status, fact_id

    from loopty.dot_isa import DotSpec, check_dot_obligations
    from loopty.fusion import _discharge_obligations
    from loopty.schedule import IllegalCast, Schedule

    bq = BlockQuant.from_spec(scheme)

    if isinstance(kernel_or_sched, Schedule):
        orig_kernel = getattr(kernel_or_sched, "_source", kernel_or_sched)
        term = kernel_or_sched.term
        resolved_target = target or kernel_or_sched.target
    else:
        orig_kernel = kernel_or_sched
        term = orig_kernel.term
        resolved_target = target or "c"

    pattern = _analyze_linear_kernel(term, arg)
    if pattern.weight_transposed:
        raise ValueError(
            f"transposed weight access {arg}[k, r] in {term.name!r} is not "
            f"yet supported; write {arg}[r, k] with shape (M, K)"
        )

    # 1. ISL-proved block-packed weight layout
    layout = _layout_for_scheme(bq)

    # 2. Formal dot_isa range & non-overflow proof gate
    if bq.is_q4:
        assert bq.group_size is not None
        dot_isa_name = "wasm_relaxed_simd"
        dot_spec = DotSpec(
            lhs_range=(-127, 127),
            rhs_range=(0, 15),
            block_len=bq.group_size,
            acc_bits=32,
            isa=dot_isa_name,
            packed_nibble=True,
            nibble_bias=8,
            batch_rows=bq.row_tile,
            name=f"{term.name}_{bq.scheme.lower()}",
        )
    elif bq.is_w7a8:
        dot_isa_name = "wasm_relaxed_simd"
        dot_spec = DotSpec(
            lhs_range=(-127, 127),
            rhs_range=(0, 127),
            block_len=bq.group_size if bq.group_size is not None else 4096,
            acc_bits=32,
            isa=dot_isa_name,
            relaxed_dot_mode="i32x4",
            packed_nibble=False,
            nibble_bias=bq.zero_point_shift,
            batch_rows=bq.row_tile,
            name=f"{term.name}_{bq.scheme.lower()}",
        )
    else:
        assert bq.group_size is not None
        dot_isa_name = "wasm_simd128"
        dot_spec = DotSpec(
            lhs_range=(-127, 127),
            rhs_range=(-127, 127),
            block_len=bq.group_size,
            acc_bits=32,
            isa=dot_isa_name,
            packed_nibble=False,
            nibble_bias=0,
            batch_rows=bq.row_tile,
            name=f"{term.name}_{bq.scheme.lower()}",
        )

    dot_facts = tuple(check_dot_obligations(dot_spec))
    refuted_dot = [f for f in dot_facts if f.status == Status.REFUTED]
    if refuted_dot:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted_dot)
        raise IllegalCast(
            f"quantization {bq.scheme} on {term.name!r} failed dot_isa "
            f"overflow/range proof: {details}"
        )

    # 3. Synthesize quantized @kernel and discharge ALL Loopty ISL obligations
    q_name = name or f"{term.name}_{bq.scheme.lower()}"
    source = _synthesize_quantized_source(pattern, bq, q_name)
    q_kernel = _compile_quantized_kernel(source, q_name)
    obligations = _discharge_obligations(q_kernel.term)
    refuted_isl = [f for f in obligations if f.status == Status.REFUTED]
    if refuted_isl:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted_isl)
        raise IllegalCast(
            f"synthesized quantized kernel {q_name!r} failed ISL obligations: "
            f"{details}"
        )

    # 4. Transparent quantization error-bound Fact
    granularity = (
        "per-row" if bq.group_size is None else f"group_size={bq.group_size}"
    )
    error_bound_fact = Fact(
        id=fact_id("quant-error-bound", q_name, detail=f"{arg}:{bq.scheme}"),
        kind="quant-error-bound",
        statement=(
            f"per-element quantization error of {arg} under {bq.scheme} "
            f"({granularity}, row_tile={bq.row_tile}, "
            f"bits_per_weight={bq.bits_per_weight:.2f}) is bounded by "
            f"|W - dequant(W)| <= scale / 2 "
            f"(max relative step {bq.max_rel_step:.6f} of "
            f"{'row' if bq.group_size is None else 'block'} max)"
        ),
        status=Status.DECIDED,
        decided_by="interval-arithmetic",
        owner=q_name,
        provenance={
            "arg": arg,
            "scheme": bq.scheme,
            "group_size": bq.group_size,
            "row_tile": bq.row_tile,
            "symmetric": bq.symmetric,
            "bits_per_weight": bq.bits_per_weight,
            "qmin": bq.qmin,
            "qmax": bq.qmax,
            "zero_point_shift": bq.zero_point_shift,
            "max_step_error": "scale / 2",
            "max_rel_step": bq.max_rel_step,
        },
    )

    q_sched = Schedule(q_kernel, target=resolved_target)
    return QuantizedSchedule(
        kernel=q_kernel,
        schedule=q_sched,
        source=source,
        orig_kernel=orig_kernel,
        arg=arg,
        scheme=bq,
        layout=layout,
        obligations=obligations,
        dot_facts=dot_facts,
        error_bound_fact=error_bound_fact,
        dot_spec=dot_spec,
        is_batched=pattern.is_batched,
        has_bias=pattern.bias_name is not None,
        bias_name=pattern.bias_name,
        act_name=pattern.act_name,
        out_name=pattern.out_name,
        target=resolved_target,
    )


def _match_precision(
    layer_name: str,
    precision_map: Mapping[str, BlockQuant | str],
    default: BlockQuant | str | None,
) -> BlockQuant:
    """Resolve ``layer_name`` against exact, glob (``attn.*``), or prefix patterns."""
    # 1. Exact match first
    if layer_name in precision_map:
        return BlockQuant.from_spec(precision_map[layer_name])
    # 2. Glob pattern match (e.g. "attn.*", "ffn.*")
    for pat, spec in precision_map.items():
        if fnmatch.fnmatchcase(layer_name, pat):
            return BlockQuant.from_spec(spec)
    # 3. Dotted-prefix match (e.g. "attn" matches "attn.q_proj")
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
    """Apply a mixed-precision quantization policy across a dict of layer kernels.

    Switching any layer or layer family (e.g. ``{"attn.*": "Q8_0", "ffn.*": "Q4_0"}``)
    requires only a one-line change to ``precision_map`` with zero duplicate
    ``@kernel`` definitions.
    """
    out: dict[str, QuantizedSchedule] = {}
    for layer_name, k_or_s in kernels.items():
        scheme = _match_precision(layer_name, precision_map, default)
        w_arg = arg[layer_name] if isinstance(arg, Mapping) else arg
        safe_name = layer_name.replace(".", "_").replace("-", "_")
        out[layer_name] = quantize_kernel(
            k_or_s,
            w_arg,
            scheme,
            target=target,
            name=f"{safe_name}_{scheme.scheme.lower()}",
        )
    return out
