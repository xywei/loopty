"""Verified ML & attention catalogue entries wrapping :mod:`loopty.stdlib`.

Wraps :mod:`loopty.stdlib.attention`, :mod:`loopty.stdlib.activations`, and
:mod:`loopty.stdlib.ml` without modifying ``src/loopty/stdlib/``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    gelu: Any
    layernorm: Any
    relu: Any

__all__ = [
    "METHODS",
    "flash_attention",
    "gelu",
    "layernorm",
    "make_flash_attention_kernel",
    "make_gelu_kernel",
    "make_layernorm_kernel",
    "make_relu_kernel",
    "register_methods",
    "relu",
]


@lru_cache(maxsize=1)
def make_relu_kernel() -> Any:
    """Lazily define and cache a 1D ``relu`` ``@kernel`` over stdlib activations."""
    from loopty import Arr, Fin, Real, dims, kernel
    from loopty.stdlib.activations import relu as _scalar_relu

    (n,) = dims("n")

    @kernel
    def relu_vec(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        """Elementwise ReLU ``out[i] = max(0, x[i])`` preserving NaN."""
        for i in out.dom:
            out[i] = _scalar_relu(x[i])

    return relu_vec


def make_flash_attention_kernel() -> Any:
    """Return the multi-head attention ``@kernel`` from :mod:`loopty.stdlib.ml`."""
    from loopty.stdlib.ml import multi_head_attention

    return multi_head_attention


def make_gelu_kernel() -> Any:
    """Return the tanh-GELU ``@kernel`` from :mod:`loopty.stdlib.ml`."""
    from loopty.stdlib.ml import gelu as _stdlib_gelu

    return _stdlib_gelu


def make_layernorm_kernel() -> Any:
    """Return the row-wise LayerNorm ``@kernel`` from :mod:`loopty.stdlib.ml`."""
    from loopty.stdlib.ml import layernorm as _stdlib_layernorm

    return _stdlib_layernorm


def flash_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
    target: str = "c",
    **kwargs: Any,
) -> Any:
    """Execute FlashAttention-2 wrapped from :mod:`loopty.stdlib.attention`."""
    if target not in ("c", "native"):
        raise ValueError(
            f"flash_attention wrapper supports target='c' or 'native', got {target!r}"
        )
    if target == "native":
        return _ref_flash_attention(
            q, k, v, scale=scale, is_causal=is_causal, window_size=window_size
        )
    from loopty.stdlib.attention import flash_attention_bf16_c

    return flash_attention_bf16_c(
        q,
        k,
        v,
        scale=scale,
        is_causal=is_causal,
        window_size=window_size,
        **kwargs,
    )


def _ref_flash_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
) -> Any:
    import math

    import numpy as np

    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    squeezed = q_arr.ndim == 3
    if squeezed:
        q_arr = q_arr[np.newaxis, ...]
        k_arr = k_arr[np.newaxis, ...]
        v_arr = v_arr[np.newaxis, ...]
    _B, H, N, D = q_arr.shape
    H_kv = k_arr.shape[1]
    M = k_arr.shape[2]
    if H != H_kv:
        reps = H // H_kv
        k_arr = np.repeat(k_arr, reps, axis=1)
        v_arr = np.repeat(v_arr, reps, axis=1)
    inv_sqrt_d = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    scores = np.einsum("bhnd,bhmd->bhnm", q_arr, k_arr) * inv_sqrt_d
    if is_causal:
        mask = np.triu(np.ones((N, M), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    if window_size is not None:
        left, right = (
            (window_size, window_size)
            if isinstance(window_size, int)
            else window_size
        )
        rows = np.arange(N)[:, None]
        cols = np.arange(M)[None, :]
        win_mask = (cols < rows - left) | (cols > rows + right)
        scores = np.where(win_mask, -np.inf, scores)
    peak = np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores - peak)
    probs = weights / np.sum(weights, axis=-1, keepdims=True)
    out = np.einsum("bhnm,bhmd->bhnd", probs, v_arr).astype(np.float32)
    return out[0] if squeezed else out


def _schedule_relu(target: str = "c", **opts: Any) -> Any:
    from loopty import Schedule

    return Schedule(make_relu_kernel(), target=target, **opts)


def _schedule_flash_attention(target: str = "c", **opts: Any) -> Any:
    from loopty import Schedule

    return Schedule(make_flash_attention_kernel(), target=target, **opts)


@lru_cache(maxsize=8)
def _compiled_relu(target: str = "c") -> Any:
    return METHODS["relu"].compile(target=target)


def _run_relu(x: Any, *, target: str = "c") -> Any:
    import numpy as np

    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr)
    _compiled_relu(target)(x=x_arr, out=out)
    return out


def _ref_relu(x: Any) -> Any:
    import numpy as np

    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(x_arr < 0.0, 0.0, x_arr)


METHODS: dict[str, Method] = {
    "flash_attention": Method(
        name="flash_attention",
        domain="ml",
        summary="Online-softmax FlashAttention-2 wrapping loopty.stdlib.attention.",
        kernel=make_flash_attention_kernel,
        spec=MethodSpec(
            lanky_ref="loopty.stdlib.attention.online_softmax",
            lanky_fallbacks=("lanky.known.one_more_block",),
            preconditions=(
                "q has shape (B, H, N, D) or (H, N, D); k, v match (B, H_kv, M, D)",
                "H is a positive multiple of H_kv",
            ),
            invariants=(
                "online tiled rescaling O / l equals exact softmax(Q K^T * scale) V",
                "split-K merge state (m, l, O) is associative and commutative",
            ),
        ),
        reference=_ref_flash_attention,
        schedule_builder=_schedule_flash_attention,
        complexity="O(2 B H N M D) flops, O(B H (N + M) D) HBM bytes",
        runner=flash_attention,
    ),
    "relu": Method(
        name="relu",
        domain="ml",
        summary="Elementwise ReLU activation wrapping loopty.stdlib.activations.relu.",
        kernel=make_relu_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.abs_of_positive",
            preconditions=("x is a 1D real array",),
            invariants=(
                "out[i] == 0 for x[i] < 0 and out[i] == x[i] for x[i] >= 0",
                "preserves NaN values via loopty.math.where",
            ),
        ),
        reference=_ref_relu,
        schedule_builder=_schedule_relu,
        complexity="O(n) comparisons, O(2 n) bytes",
        runner=_run_relu,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all ML and attention catalogue methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name == "relu":
        knl = make_relu_kernel()
        globals()[name] = knl
        return knl
    if name == "gelu":
        knl = make_gelu_kernel()
        globals()[name] = knl
        return knl
    if name == "layernorm":
        knl = make_layernorm_kernel()
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
