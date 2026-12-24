"""FlashAttention online-softmax and split-K merge claims for schedule rewrites.

Provides ``online_loop``, ``online_softmax``, and split-K merge claims proved
in Lean with Mathlib. Needs ``lanky.known.one_more_block``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from lanky import by, claim, condition, exp, sum
from lanky.prelude import Fin, Fn, Int, Nat, Real

try:
    from lanky.known import one_more_block
except ImportError as error:
    raise ImportError(
        "loopty.stdlib.attention needs lanky.known.one_more_block, "
        "which lanky 0.6.0 lacks. Install a newer lanky."
    ) from error

__all__ = [
    "compile_c_bf16_flash_attention",
    "flash_attention_bf16_c",
    "merge_is_associative",
    "merge_is_commutative",
    "merge_with_nothing",
    "merged_parts",
    "merged_state",
    "online_loop",
    "online_softmax",
    "sink_merge",
]


def softmax_with_sink_after(s, v, a, n, z):
    """Attention over the n keys after a, with sink z in the normalizer only."""
    return sum(exp(s[a + j]) * v[a + j] for j in Fin[n]) / (
        exp(z) + sum(exp(s[a + j]) for j in Fin[n])
    )


def weights_after(s, a, n, m):
    """l of the n keys after a, shifted by offset m."""
    return sum(exp(s[a + j] - m) for j in Fin[n])


def outputs_after(s, v, a, n, m):
    """O of the n keys after a, shifted by offset m."""
    return sum(exp(s[a + j] - m) * v[a + j] for j in Fin[n])


@claim
def offset_comes_out(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], c: Real
) -> (
    outputs_after(s, v, a, n, c)
    == exp(-c) * sum(exp(s[a + j]) * v[a + j] for j in Fin[n])
):
    """The offset c comes out of O as the factor exp(-c)."""


@claim
def offset_comes_out_of_l(a: Nat, n: Nat, s: Fn[Nat, Real], c: Real) -> (
    weights_after(s, a, n, c) == exp(-c) * sum(exp(s[a + j]) for j in Fin[n])
):
    """And out of l, as the same factor."""


@claim
def move_the_offset(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], m: Real, m_new: Real
) -> exp(m - m_new) * outputs_after(s, v, a, n, m) == outputs_after(s, v, a, n, m_new):
    """Moving the offset from m to m_new rescales O by exp(m - m_new)."""


@claim
def move_the_offset_of_l(a: Nat, n: Nat, s: Fn[Nat, Real], m: Real, m_new: Real) -> (
    exp(m - m_new) * weights_after(s, a, n, m) == weights_after(s, a, n, m_new)
):
    """And l, by the same factor."""


@claim
def sink_any_offset(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], z: Real, c: Real
) -> (
    outputs_after(s, v, a, n, c) / (exp(z - c) + weights_after(s, a, n, c))
    == softmax_with_sink_after(s, v, a, n, z)
):
    """With a sink, softmax is invariant to the score offset c."""
    assert (
        outputs_after(s, v, a, n, c) / (exp(z - c) + weights_after(s, a, n, c))
        == exp(-c)
        * sum(exp(s[a + j]) * v[a + j] for j in Fin[n])
        / (exp(z - c) + exp(-c) * sum(exp(s[a + j]) for j in Fin[n]))
        == softmax_with_sink_after(s, v, a, n, z)
    ), by(offset_comes_out, offset_comes_out_of_l)
    return by()


@condition
def state_with_sink(
    a: Nat, n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real],
    z: Real, m: Real, l: Real, O: Real,
    sum_of_weights: l == exp(z - m) + weights_after(s, a, n, m),
    weighted_values: O == outputs_after(s, v, a, n, m),
):
    """(m, l, O) is the state of sink z and the n keys after a."""


@claim
def sink_step(
    a: Nat, n: Nat, B: Nat, n_new: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real],
    z: Real, m: Real, l: Real, O: Real, m_new: Real, l_new: Real, O_new: Real,
    grows: n_new == n + B,
    before: state_with_sink(a, n, s, v, z, m, l, O),
    rescale_l: l_new == exp(m - m_new) * l + weights_after(s, a + n, B, m_new),
    rescale_O: O_new == exp(m - m_new) * O + outputs_after(s, v, a + n, B, m_new),
) -> state_with_sink(a, n_new, s, v, z, m_new, l_new, O_new):
    """Rescale the state of n keys to m_new and add the next B keys."""
    assert (
        l_new
        == exp(m - m_new) * (exp(z - m) + weights_after(s, a, n, m))
        + weights_after(s, a + n, B, m_new)
        == exp(z - m_new)
        + exp(m - m_new) * weights_after(s, a, n, m)
        + weights_after(s, a + n, B, m_new)
        == exp(z - m_new)
        + weights_after(s, a, n, m_new)
        + weights_after(s, a + n, B, m_new)
        == exp(z - m_new) + weights_after(s, a, n + B, m_new)
        == exp(z - m_new) + weights_after(s, a, n_new, m_new)
    ), by(
        rescale_l, before, move_the_offset_of_l(a, n, s, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new), n, B), grows,
    )
    assert (
        O_new
        == exp(m - m_new) * outputs_after(s, v, a, n, m)
        + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n, m_new) + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n + B, m_new)
        == outputs_after(s, v, a, n_new, m_new)
    ), by(
        rescale_O, before, move_the_offset(a, n, s, v, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new) * v[a + j], n, B), grows,
    )
    return by()


@condition
def online_loop(
    T: Nat, first: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], z: Real,
    width: Fn[Fin[T], Nat], seen: Fn[Fin[T + 1], Nat],
    m: Fn[Fin[T + 1], Real], l: Fn[Fin[T + 1], Real], O: Fn[Fin[T + 1], Real],
    start_with_the_sink: (seen[0] == 0) & (l[0] == exp(z - m[0])) & (O[0] == 0),
    keys_seen: all(seen[t + 1] == seen[t] + width[t] for t in Fin[T]),
    rescale_l: all(
        l[t + 1]
        == exp(m[t] - m[t + 1]) * l[t]
        + weights_after(s, first + seen[t], width[t], m[t + 1])
        for t in Fin[T]
    ),
    rescale_O: all(
        O[t + 1]
        == exp(m[t] - m[t + 1]) * O[t]
        + outputs_after(s, v, first + seen[t], width[t], m[t + 1])
        for t in Fin[T]
    ),
):
    """Online FlashAttention loop over T variable-width key blocks with sink z."""


with online_loop as (
    T, first, s, v, z, width, seen, m, l, O,
    start_with_the_sink, keys_seen, rescale_l, rescale_O,
):

    @claim
    def every_key_seen() -> all(
        state_with_sink(first, seen[t], s, v, z, m[t], l[t], O[t]) for t in Fin[T + 1]
    ):
        """After t blocks, the state holds the sink and the seen[t] keys from first."""
        for t in every_key_seen.conclusion.domain:
            if t == 0:
                yield by(start_with_the_sink)
            else:
                assert seen[t] == seen[t - 1] + width[t - 1], by(keys_seen[t - 1])
                yield by(
                    every_key_seen.conclusion[t - 1],
                    rescale_l[t - 1],
                    rescale_O[t - 1],
                    sink_step(
                        first, seen[t - 1], width[t - 1], seen[t], s, v, z,
                        m[t - 1], l[t - 1], O[t - 1], m[t], l[t], O[t],
                    ),
                )

    @claim
    def online_softmax() -> (
        O[T] / l[T] == softmax_with_sink_after(s, v, first, seen[T], z)
    ):
        """After T blocks, O / l equals attention with sink over all seen[T] keys."""
        assert O[T] / l[T] == outputs_after(s, v, first, seen[T], m[T]) / (
            exp(z - m[T]) + weights_after(s, first, seen[T], m[T])
        ), by(every_key_seen.conclusion[T])
        return by(sink_any_offset)


# {{{ split-K online-softmax merge claims


def _merged(x: Any, y: Any, m: Any) -> tuple[Any, Any, Any]:
    """Two partial states ``(peak, mass, numerator)`` merged at peak ``m``."""
    m1, l1, O1 = x
    m2, l2, O2 = y
    return (
        m,
        exp(m1 - m) * l1 + exp(m2 - m) * l2,
        exp(m1 - m) * O1 + exp(m2 - m) * O2,
    )


def _same_state(x: Any, y: Any) -> Any:
    return (x[0] == y[0]) & (x[1] == y[1]) & (x[2] == y[2])


@claim
def merged_state(
    n: Nat, s: Fn[Int, Real], v: Fn[Int, Real], start: Int, middle: Int, end: Int,
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real, m: Real,
    ordered: (start <= middle) & (middle <= end),
    first_mass: l1
    == sum(exp(s[j] - m1) for j in Fin[n] if (start <= j) & (j < middle)),
    first_numerator: O1
    == sum(exp(s[j] - m1) * v[j] for j in Fin[n] if (start <= j) & (j < middle)),
    second_mass: l2
    == sum(exp(s[j] - m2) for j in Fin[n] if (middle <= j) & (j < end)),
    second_numerator: O2
    == sum(exp(s[j] - m2) * v[j] for j in Fin[n] if (middle <= j) & (j < end)),
) -> (
    exp(m1 - m) * l1 + exp(m2 - m) * l2
    == sum(exp(s[j] - m) for j in Fin[n] if (start <= j) & (j < end))
) & (
    exp(m1 - m) * O1 + exp(m2 - m) * O2
    == sum(exp(s[j] - m) * v[j] for j in Fin[n] if (start <= j) & (j < end))
):
    """Merge two adjacent partial softmax states at any peak m (split-K decode)."""


@claim
def merge_is_associative(
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real,
    m3: Real, l3: Real, O3: Real, m12: Real, m23: Real, m: Real,
) -> _same_state(
    _merged(_merged((m1, l1, O1), (m2, l2, O2), m12), (m3, l3, O3), m),
    _merged((m1, l1, O1), _merged((m2, l2, O2), (m3, l3, O3), m23), m),
):
    """Three partial states merged in either grouping are equal (tree reduction)."""


@claim
def merge_is_commutative(
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real, m: Real
) -> _same_state(
    _merged((m1, l1, O1), (m2, l2, O2), m),
    _merged((m2, l2, O2), (m1, l1, O1), m),
):
    """Two partial states merged in either order are equal."""


@claim
def merge_with_nothing(m1: Real, l1: Real, O1: Real, m0: Real) -> _same_state(
    _merged((m1, l1, O1), (m0, 0, 0), m1), (m1, l1, O1)
):
    """Merging with an empty state (m0, 0, 0) is an identity."""


@claim
def merged_parts(
    K: Nat, top: Real, peak: Fn[Int, Real], kept: Fn[Int, Real], total: Fn[Int, Real],
    scaled: all(kept[k] == exp(-peak[k]) * total[k] for k in Fin[K]),
) -> sum(exp(peak[k] - top) * kept[k] for k in Fin[K]) == exp(-top) * sum(
    total[k] for k in Fin[K]
):
    """Merge K rescaled parts at any common peak top."""


@claim
def sink_merge(
    n: Nat, s: Fn[Int, Real], v: Fn[Int, Real], z: Real,
    start: Int, middle: Int, end: Int,
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real, m: Real,
    ordered: (start <= middle) & (middle <= end),
    first_mass: l1
    == exp(z - m1)
    + sum(exp(s[j] - m1) for j in Fin[n] if (start <= j) & (j < middle)),
    first_numerator: O1
    == sum(exp(s[j] - m1) * v[j] for j in Fin[n] if (start <= j) & (j < middle)),
    second_mass: l2
    == sum(exp(s[j] - m2) for j in Fin[n] if (middle <= j) & (j < end)),
    second_numerator: O2
    == sum(exp(s[j] - m2) * v[j] for j in Fin[n] if (middle <= j) & (j < end)),
) -> (
    exp(m1 - m) * l1 + exp(m2 - m) * l2
    == exp(z - m) + sum(exp(s[j] - m) for j in Fin[n] if (start <= j) & (j < end))
) & (
    exp(m1 - m) * O1 + exp(m2 - m) * O2
    == sum(exp(s[j] - m) * v[j] for j in Fin[n] if (start <= j) & (j < end))
):
    """Merge a partial softmax state carrying sink z with a following partial state."""


# }}}


# {{{ native-C AVX-512 BF16 FlashAttention-2 high-level entrypoints


@lru_cache(maxsize=16)
def _cached_c_bf16_flash_attention(
    block_r: int,
    block_c: int,
    native: bool,
    openmp: bool,
    extra_flags: tuple[str, ...],
) -> Any:
    from loopty.backends.c_isa_simd import compile_c_bf16_flash_attention as _compile

    return _compile(
        block_r=block_r,
        block_c=block_c,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )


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
) -> Any:
    """Compile a fused native-C AVX-512 BF16 FlashAttention-2 callable.

    Supports dense, causal (``is_causal=True``), grouped-query attention
    (``H != H_kv``), and sliding-window (``window_size``) masks, with
    AVX-512 BF16 (``_mm512_dpbf16_ps`` + ``_mm512_cvtne2ps_pbh`` + vectorized
    minimax ``exp2``), AVX2/FMA, and portable C99 fallbacks.

    Optionally accepts a Loopty ``schedule`` or ``kernel`` for verified TCB
    domain-contract dispatch (automatically inferring causal / sliding-window
    masks from the proved attention domain).
    """
    from loopty.backends.c_isa_simd import compile_c_bf16_flash_attention as _compile

    return _compile(
        block_r=block_r,
        block_c=block_c,
        is_causal=is_causal,
        window_size=window_size,
        out_dtype=out_dtype,
        kernel=kernel,
        schedule=schedule,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )


def flash_attention_bf16_c(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
    out_dtype: str = "fp32",
    out: Any = None,
    block_r: int = 32,
    block_c: int = 128,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> Any:
    """Execute fused native-C AVX-512 BF16 FlashAttention-2 with cached compile.

    ``q`` has shape ``[B, H, N, D]`` (or ``[H, N, D]``), ``k`` and ``v`` have
    shape ``[B, H_kv, M, D]`` (or ``[H_kv, M, D]``) in BF16 ``uint16`` or
    ``float32``. Returns ``O`` in ``float32`` (``out_dtype="fp32"``) or BF16
    ``uint16`` (``out_dtype="bf16"``).
    """
    compiled = _cached_c_bf16_flash_attention(
        int(block_r),
        int(block_c),
        bool(native),
        bool(openmp),
        tuple(extra_flags),
    )
    return compiled(
        q,
        k,
        v,
        scale=scale,
        is_causal=is_causal,
        window_size=window_size,
        out_dtype=out_dtype,
        out=out,
    )


# }}}
