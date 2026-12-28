"""Native-C AVX-512 BF16 FlashAttention-2 config, certificate gate, and runner."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .common import _compile_shared_c, c_isa_compile_flags, detect_host_c_isa
from .flash_attention_c_src import emit_c_bf16_flash_attention_source

# ---------------------------------------------------------------------------
# Native-C AVX-512 BF16 FlashAttention-2 (vdpbf16ps + Vectorized Online Softmax)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CBF16FlashAttentionConfig:
    """Configuration descriptor for compiled native-C BF16 FlashAttention-2."""

    fn_name: str = "loopty_c_bf16_flash_attention"
    block_r: int = 32
    block_c: int = 128
    is_causal: bool = False
    window_size: int | tuple[int, int] | None = None
    out_dtype: str = "fp32"
    certificate: Any = None


def _resolve_flash_attention_windows(
    *,
    is_causal: bool,
    window_size: int | tuple[int, int] | None,
) -> tuple[int, int]:
    """Resolve ``(left_window, right_window)`` integers for the C microkernel.

    Negative values denote unbounded directions:
    * ``(-1, -1)``: dense attention (all ``0 <= j < M``)
    * ``(-1, 0)``: causal attention (``0 <= j <= i``)
    * ``(W - 1, 0)``: causal sliding window (``i - W < j <= i``)
    * ``(L, R)``: general banded window (``i - L <= j <= i + R``)
    """
    if window_size is None:
        return (-1, 0) if is_causal else (-1, -1)
    if isinstance(window_size, bool):
        raise ValueError(
            f"window_size must be an int or (left, right) pair, got {window_size!r}"
        )
    if isinstance(window_size, int):
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        # Matches Loopty's sliding_window convention: i - window_size < j <= i
        return (window_size - 1, 0)
    if isinstance(window_size, Sequence) and len(window_size) == 2:
        left, right = window_size
        if (
            isinstance(left, bool)
            or isinstance(right, bool)
            or not isinstance(left, int)
            or not isinstance(right, int)
        ):
            raise ValueError(f"window_size pair must hold ints, got {window_size!r}")
        if is_causal:
            right = 0 if right < 0 else min(right, 0)
        return (int(left), int(right))
    raise ValueError(
        "window_size must be None, positive int, or (left, right) int pair; "
        f"got {window_size!r}"
    )


class CCompiledBF16FlashAttention:
    """Compiled native-C AVX-512 BF16 / AVX2 / portable FlashAttention-2 callable.

    Accepts ``Q [B, H, N, D]``, ``K [B, H_kv, M, D]``, ``V [B, H_kv, M, D]``
    (or unbatched 3D ``[H, N, D]``) in BF16 ``uint16`` (zero-copy) or
    ``float32`` (auto-encoded via AVX-512 ``_mm512_cvtne2ps_pbh``). Reuses
    persistent workspace buffers across calls for zero heap allocations per call.
    """

    def __init__(
        self,
        *,
        block_r: int = 32,
        block_c: int = 128,
        is_causal: bool = False,
        window_size: int | tuple[int, int] | None = None,
        out_dtype: str = "fp32",
        fn_name: str = "loopty_c_bf16_flash_attention",
        certificate: Any = None,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        if out_dtype not in ("fp32", "bf16"):
            raise ValueError(f"out_dtype must be 'fp32' or 'bf16', got {out_dtype!r}")
        _resolve_flash_attention_windows(is_causal=is_causal, window_size=window_size)
        self.block_r = int(block_r)
        self.block_c = int(block_c)
        self.is_causal = bool(is_causal)
        self.window_size = window_size
        self.out_dtype = out_dtype
        self.fn_name = f"{fn_name}_r{self.block_r}_c{self.block_c}"
        self.certificate = certificate
        self.config = CBF16FlashAttentionConfig(
            fn_name=self.fn_name,
            block_r=self.block_r,
            block_c=self.block_c,
            is_causal=self.is_causal,
            window_size=self.window_size,
            out_dtype=self.out_dtype,
            certificate=self.certificate,
        )
        self.c_source = emit_c_bf16_flash_attention_source(
            self.fn_name, block_r=self.block_r, block_c=self.block_c
        )
        flags = c_isa_compile_flags(
            native=native, openmp=openmp, extra_flags=extra_flags
        )
        lib, used_flags, so_path = _compile_shared_c(
            self.c_source, self.fn_name, flags
        )
        self._lib = lib
        self.compile_flags = used_flags
        self.so_path = so_path
        self.native = native
        host_isa = detect_host_c_isa()
        if not native:
            self.isa_label = "portable"
        elif host_isa.avx512f and host_isa.avx512bf16:
            self.isa_label = "avx512_bf16"
        elif host_isa.avx2 and host_isa.fma:
            self.isa_label = "avx2_fma"
        else:
            self.isa_label = "portable"

        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        f32 = ctypes.c_float

        fn = getattr(lib, self.fn_name)
        fn.argtypes = [
            i64, i64, i64, i64, i64, i64,
            f32, i64, i64,
            vp, vp, vp, vp, vp, vp, vp,
        ]
        fn.restype = None
        self._fn = fn

        enc = getattr(lib, f"{self.fn_name}_encode_bf16")
        enc.argtypes = [i64, vp, vp]
        enc.restype = None
        self._fn_encode = enc

        self._ws_lock = threading.Lock()
        self._k_pack_ws = np.empty(0, dtype=np.uint16)
        self._v_pack_ws = np.empty(0, dtype=np.uint16)
        self._q_u16_ws = np.empty(0, dtype=np.uint16)
        self._k_u16_ws = np.empty(0, dtype=np.uint16)
        self._v_u16_ws = np.empty(0, dtype=np.uint16)

    def encode_bf16(self, x: Any) -> np.ndarray:
        """Encode float array to BF16 ``uint16`` using native AVX-512 / scalar RNE."""
        arr = np.asarray(x)
        if arr.dtype == np.uint16:
            return np.ascontiguousarray(arr, dtype=np.uint16)
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        out = np.empty(f32.shape, dtype=np.uint16)
        if f32.size > 0:
            self._fn_encode(
                int(f32.size),
                ctypes.c_void_p(f32.ctypes.data),
                ctypes.c_void_p(out.ctypes.data),
            )
        return out

    def _ensure_pack_workspace(
        self, b: int, h_kv: int, m: int, d: int
    ) -> tuple[np.ndarray, np.ndarray]:
        d2 = (d + 1) // 2
        d_blocks = (d + 31) // 32
        n_kv_blocks = (m + self.block_c - 1) // self.block_c
        bc_sub32 = self.block_c // 32
        bc2 = self.block_c // 2
        k_len = b * h_kv * n_kv_blocks * bc_sub32 * d2 * 64
        v_len = b * h_kv * n_kv_blocks * d_blocks * bc2 * 64
        if self._k_pack_ws.size < k_len:
            self._k_pack_ws = np.empty(max(k_len, 1), dtype=np.uint16)
        if self._v_pack_ws.size < v_len:
            self._v_pack_ws = np.empty(max(v_len, 1), dtype=np.uint16)
        return self._k_pack_ws, self._v_pack_ws

    def _to_u16_with_ws(
        self, arr: np.ndarray, ws_attr: str
    ) -> np.ndarray:
        if arr.dtype == np.uint16:
            return np.ascontiguousarray(arr, dtype=np.uint16)
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        ws: np.ndarray = getattr(self, ws_attr)
        if ws.size < f32.size:
            ws = np.empty(max(f32.size, 1), dtype=np.uint16)
            setattr(self, ws_attr, ws)
        if f32.size > 0:
            self._fn_encode(
                int(f32.size),
                ctypes.c_void_p(f32.ctypes.data),
                ctypes.c_void_p(ws.ctypes.data),
            )
        return ws[: f32.size]

    def run(
        self,
        q: Any,
        k: Any,
        v: Any,
        *,
        scale: float | None = None,
        is_causal: bool | None = None,
        window_size: int | tuple[int, int] | None = None,
        out_dtype: str | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Execute fused BF16 FlashAttention-2 on ``(Q, K, V)``."""
        if hasattr(q, "numpy"):
            q = q.numpy()
        if hasattr(k, "numpy"):
            k = k.numpy()
        if hasattr(v, "numpy"):
            v = v.numpy()
        q_arr = np.asarray(q)
        k_arr = np.asarray(k)
        v_arr = np.asarray(v)

        squeeze_batch = False
        if q_arr.ndim == 3 and k_arr.ndim == 3 and v_arr.ndim == 3:
            q_arr = q_arr[None, ...]
            k_arr = k_arr[None, ...]
            v_arr = v_arr[None, ...]
            squeeze_batch = True
        elif q_arr.ndim != 4 or k_arr.ndim != 4 or v_arr.ndim != 4:
            raise ValueError(
                f"expected 4D [B, H, N, D] (or 3D [H, N, D]) Q, K, V; "
                f"got shapes Q={q_arr.shape}, K={k_arr.shape}, V={v_arr.shape}"
            )

        b, h, n, d = (int(x) for x in q_arr.shape)
        bk, h_kv, m, dk = (int(x) for x in k_arr.shape)
        bv, h_v, mv, dv = (int(x) for x in v_arr.shape)
        if bk != b or bv != b or mv != m or dk != d or dv != d or h_v != h_kv:
            raise ValueError(
                f"incompatible Q/K/V shapes: Q={q_arr.shape}, "
                f"K={k_arr.shape}, V={v_arr.shape}"
            )
        if h_kv == 0 and h != 0:
            raise ValueError(f"H_kv cannot be 0 when H={h}")
        if h_kv > 0 and h % h_kv != 0:
            raise ValueError(f"H ({h}) must be divisible by H_kv ({h_kv}) for GQA")

        eff_causal = self.is_causal if is_causal is None else bool(is_causal)
        eff_win = self.window_size if window_size is None else window_size
        if self.certificate is not None and (
            is_causal is not None or window_size is not None
        ):
            eff_causal, eff_win = _validate_flash_attention_mask_against_cert(
                self.certificate,
                is_causal=eff_causal,
                window_size=eff_win,
                explicit_is_causal=is_causal is not None,
            )
        left_win, right_win = _resolve_flash_attention_windows(
            is_causal=eff_causal, window_size=eff_win
        )
        eff_out_dtype = self.out_dtype if out_dtype is None else out_dtype
        if eff_out_dtype not in ("fp32", "bf16"):
            raise ValueError(
                f"out_dtype must be 'fp32' or 'bf16', got {eff_out_dtype!r}"
            )
        eff_scale = (
            float(scale)
            if scale is not None
            else (1.0 / float(np.sqrt(d)) if d > 0 else 1.0)
        )

        out_shape = (h, n, d) if squeeze_batch else (b, h, n, d)
        np_out_dtype = np.float32 if eff_out_dtype == "fp32" else np.uint16
        if out is None:
            out_arr = np.empty(out_shape, dtype=np_out_dtype)
        else:
            if out.shape != out_shape:
                raise ValueError(
                    f"out shape {out.shape} does not match expected {out_shape}"
                )
            out_arr = out

        if b == 0 or h == 0 or n == 0 or d == 0:
            return out_arr

        need_f32_out = eff_out_dtype == "fp32"
        work_out = (
            out_arr
            if (out_arr.dtype == np_out_dtype and out_arr.flags.c_contiguous)
            else np.empty(out_shape, dtype=np_out_dtype)
        )

        vp = ctypes.c_void_p
        with self._ws_lock:
            q_u16 = self._to_u16_with_ws(q_arr, "_q_u16_ws")
            k_u16 = self._to_u16_with_ws(k_arr, "_k_u16_ws")
            v_u16 = self._to_u16_with_ws(v_arr, "_v_u16_ws")
            if m > 0:
                k_ws, v_ws = self._ensure_pack_workspace(b, h_kv, m, d)
                k_ws_ptr = vp(k_ws.ctypes.data)
                v_ws_ptr = vp(v_ws.ctypes.data)
            else:
                k_ws_ptr = vp(0)
                v_ws_ptr = vp(0)
            o_f32_ptr = vp(work_out.ctypes.data) if need_f32_out else vp(0)
            o_bf16_ptr = vp(0) if need_f32_out else vp(work_out.ctypes.data)
            self._fn(
                b, h, h_kv, n, m, d,
                eff_scale, left_win, right_win,
                vp(q_u16.ctypes.data),
                vp(k_u16.ctypes.data),
                vp(v_u16.ctypes.data),
                o_f32_ptr,
                o_bf16_ptr,
                k_ws_ptr,
                v_ws_ptr,
            )

        if work_out is not out_arr:
            out_arr[...] = work_out.astype(out_arr.dtype, copy=False)
        return out_arr

    def __call__(
        self,
        q: Any,
        k: Any,
        v: Any,
        *,
        scale: float | None = None,
        is_causal: bool | None = None,
        window_size: int | tuple[int, int] | None = None,
        out_dtype: str | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.run(
            q,
            k,
            v,
            scale=scale,
            is_causal=is_causal,
            window_size=window_size,
            out_dtype=out_dtype,
            out=out,
        )


def _validate_flash_attention_mask_against_cert(
    cert: Any,
    *,
    is_causal: bool,
    window_size: int | tuple[int, int] | None,
    explicit_is_causal: bool = False,
) -> tuple[bool, int | tuple[int, int] | None]:
    """Verify caller mask/window arguments against a TCB attention certificate.

    Returns ``(eff_causal, eff_win)`` when the caller's mask/window agrees with
    ``cert`` (inferring constant parameters when omitted), and refuses any
    mismatch with :class:`~loopty.verify.tcb_gate.UnsupportedTemplateLowering`.
    """
    from loopty.verify.tcb_gate import UnsupportedTemplateLowering

    matched = cert.matched_mask
    tname = cert.template_name
    stmt_ref = cert.checked_stmts[0] if cert.checked_stmts else tname

    if matched == "sliding_window":
        win_val = cert.mask_params.get("window")
        if isinstance(win_val, int) and win_val >= 1:
            expected = (win_val - 1, 0)
            if window_size is None:
                if explicit_is_causal and not is_causal:
                    raise UnsupportedTemplateLowering(
                        f"TCB template gate for {tname!r} matched a sliding_window "
                        f"mask with window={win_val} (left={expected[0]}, right=0), "
                        "refusing is_causal=False with window_size=None",
                        template_name=tname,
                        stmt_id=stmt_ref,
                        constraint=f"sliding_window window={win_val}",
                    )
                return True, win_val
            caller_win = _resolve_flash_attention_windows(
                is_causal=bool(is_causal), window_size=window_size
            )
            if caller_win != expected:
                raise UnsupportedTemplateLowering(
                    f"TCB template gate for {tname!r} matched sliding_window "
                    f"window={win_val} (left={expected[0]}, right={expected[1]}), "
                    f"refusing mismatched caller window_size={window_size!r} "
                    f"(resolved left={caller_win[0]}, right={caller_win[1]})",
                    template_name=tname,
                    stmt_id=stmt_ref,
                    constraint=(
                        f"kernel window={win_val} != caller window_size={window_size!r}"
                    ),
                )
            return True, window_size
        if window_size is None:
            raise UnsupportedTemplateLowering(
                f"TCB template gate for {tname!r} matched a sliding_window "
                f"mask with non-constant window {win_val!r}; pass explicit "
                "window_size=<int> to compile_c_bf16_flash_attention(...)",
                template_name=tname,
                stmt_id=stmt_ref,
                constraint=f"sliding_window window={win_val!r}",
            )
        caller_win = _resolve_flash_attention_windows(
            is_causal=bool(is_causal), window_size=window_size
        )
        if caller_win[0] < 0 or caller_win[1] != 0:
            raise UnsupportedTemplateLowering(
                f"TCB template gate for {tname!r} matched a causal sliding_window "
                f"mask (window={win_val!r}), refusing incompatible "
                f"window_size={window_size!r} (resolved left={caller_win[0]}, "
                f"right={caller_win[1]})",
                template_name=tname,
                stmt_id=stmt_ref,
                constraint=f"sliding_window window={win_val!r} vs {window_size!r}",
            )
        return True, window_size

    if matched == "causal":
        if window_size is not None:
            caller_win = _resolve_flash_attention_windows(
                is_causal=True if not explicit_is_causal else bool(is_causal),
                window_size=window_size,
            )
            if caller_win != (-1, 0):
                raise UnsupportedTemplateLowering(
                    f"TCB template gate for {tname!r} matched causal mask "
                    "(left=-1, right=0), refusing mismatched caller "
                    f"window_size={window_size!r} (resolved left={caller_win[0]}, "
                    f"right={caller_win[1]})",
                    template_name=tname,
                    stmt_id=stmt_ref,
                    constraint=f"causal mask != caller window_size={window_size!r}",
                )
        elif explicit_is_causal and not is_causal:
            raise UnsupportedTemplateLowering(
                f"TCB template gate for {tname!r} matched causal mask "
                "(left=-1, right=0), refusing is_causal=False",
                template_name=tname,
                stmt_id=stmt_ref,
                constraint="causal mask != is_causal=False",
            )
        return True, None

    if matched == "dense":
        caller_win = _resolve_flash_attention_windows(
            is_causal=bool(is_causal), window_size=window_size
        )
        if caller_win != (-1, -1):
            raise UnsupportedTemplateLowering(
                f"TCB template gate for {tname!r} matched dense mask "
                "(left=-1, right=-1), refusing mismatched caller "
                f"is_causal={is_causal!r}, window_size={window_size!r} "
                f"(resolved left={caller_win[0]}, right={caller_win[1]})",
                template_name=tname,
                stmt_id=stmt_ref,
                constraint=(
                    f"dense mask != (is_causal={is_causal!r}, "
                    f"window_size={window_size!r})"
                ),
            )
        return False, None

    return bool(is_causal), window_size


def compile_c_bf16_flash_attention(
    *,
    block_r: int = 32,
    block_c: int = 128,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
    out_dtype: str = "fp32",
    kernel: Any = None,
    schedule: Any = None,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledBF16FlashAttention:
    """Compile a native-C AVX-512 BF16 FlashAttention-2 callable.

    Supports dense, causal (``is_causal=True``), GQA (``H != H_kv``), and
    sliding-window (``window_size``) attention with AVX-512 BF16
    (``_mm512_dpbf16_ps`` + ``_mm512_cvtne2ps_pbh`` + vectorized minimax
    ``exp2``), AVX2/FMA, and portable C99 fallbacks.

    When ``schedule`` or ``kernel`` is provided, verifies both the permanent TCB
    attention domain contract (``dense``, ``causal``, or ``sliding_window``) and
    the FlashAttention body structure (Q·K dot product, ``exp``/softmax
    normalization, and V aggregation) before lowering, refusing non-attention
    kernels or mismatched caller ``window_size``/``is_causal`` overrides with
    :class:`~loopty.verify.tcb_gate.UnsupportedTemplateLowering` and inferring
    constant mask parameters if not explicitly supplied. When neither
    ``schedule`` nor ``kernel`` is provided, compiles the standalone BF16
    FlashAttention-2 template directly with ``certificate=None``.
    """
    cert = None
    eff_causal = bool(is_causal)
    eff_win = window_size
    target_obj = schedule if schedule is not None else kernel
    if target_obj is not None:
        from loopty.verify.tcb_gate import (
            verify_template_domain_contract,
        )

        knl_name = getattr(
            getattr(target_obj, "term", getattr(target_obj, "_origin", target_obj)),
            "name",
            "attn",
        )
        tname = f"c_avx512_bf16_flash_attention:{knl_name}"
        cert = verify_template_domain_contract(
            target_obj,
            template_name=tname,
            supported_masks=("dense", "causal", "sliding_window"),
            allow_guards=False,
            template_kind="flash_attention",
        )
        eff_causal, eff_win = _validate_flash_attention_mask_against_cert(
            cert,
            is_causal=bool(is_causal),
            window_size=window_size,
            explicit_is_causal=False,
        )
    return CCompiledBF16FlashAttention(
        block_r=block_r,
        block_c=block_c,
        is_causal=eff_causal,
        window_size=eff_win,
        out_dtype=out_dtype,
        certificate=cert,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )
