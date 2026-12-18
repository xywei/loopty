"""The online softmax of FlashAttention, as claims a schedule cites by name.

Attention for one query weights each key's value by the softmax of its score,
and a per-head attention sink ``z`` joins the normalizer only. FlashAttention
walks the keys a block at a time and keeps a state, ``(m, l, O)``: an offset
``m``, the sum ``l`` of ``exp(s[j] - m)`` over the keys seen, with the sink's
``exp(z - m)`` in it, and the sum ``O`` of ``exp(s[j] - m) * v[j]``. A block
moves the offset to ``m_new``, rescales what came before by ``exp(m - m_new)``
and adds its own keys. This module says what that leaves: ``online_loop`` is
the loop, over blocks of any width starting at any key, and ``online_softmax``
is its result, that ``O / l`` is attention with the sink over every key the
blocks held, at any offsets, so the running maximum, a stale one and a fixed
shift are all exact over the reals. A schedule can cite it when it streams a
kernel into a program written by hand::

    from loopty.stdlib.attention import online_softmax

    streamed = Schedule(window).rewrite(window.o, by=online_softmax, into=stream)

and the row then says the claim is not checked against the program. A schedule
that derives the loop instead, ``split``, ``running`` and ``offset`` of
:mod:`loopty.streaming`, writes no program and needs no claim about one: each
of its steps is an instance of a general library fact.

The claims are lanky's ``examples/online_softmax.py`` (its sink part), stated
again here so that a kernel's file can cite them by name. Lean proves them
with Mathlib, ``lanky check src/loopty/stdlib/attention.py``.

A block holds any number of keys: a sliding window starts at the key
``i - WINDOW + 1``, inside a block, and a row ends inside one. The loop is
described by ``first``, the key it starts at, ``width[t]``, the number of keys
block ``t`` holds, and ``seen[t]``, the number of keys before block ``t``.

Needs ``lanky.known.one_more_block``, which lanky 0.6.0 does not have.
Importing the other standard library modules leaves these claims unloaded.
"""

from __future__ import annotations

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
    """Attention over the n keys after the first a, with a sink z: exp(z) joins the
    normalizer only."""
    return sum(exp(s[a + j]) * v[a + j] for j in Fin[n]) / (
        exp(z) + sum(exp(s[a + j]) for j in Fin[n])
    )


def weights_after(s, a, n, m):
    """l of the n keys after the first a: keys a, a + 1, ..., a + n - 1, their scores
    less the offset m, exponentiated and summed."""
    return sum(exp(s[a + j] - m) for j in Fin[n])


def outputs_after(s, v, a, n, m):
    """O of the n keys after the first a: the same weights times each key's value."""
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
    """Moving the offset from m to m_new rescales O by exp(m - m_new): the rescale of a
    step."""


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
    """With a sink, softmax does not care which number is subtracted from the scores."""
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
    a: Nat,
    n: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    sum_of_weights: l == exp(z - m) + weights_after(s, a, n, m),
    weighted_values: O == outputs_after(s, v, a, n, m),
):
    """(m, l, O) is the state of the sink z and the n keys after the first a: the sink
    is in l, not in O."""


@claim
def sink_step(
    a: Nat,
    n: Nat,
    B: Nat,
    n_new: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    m_new: Real,
    l_new: Real,
    O_new: Real,
    grows: n_new == n + B,
    before: state_with_sink(a, n, s, v, z, m, l, O),
    rescale_l: l_new == exp(m - m_new) * l + weights_after(s, a + n, B, m_new),
    rescale_O: O_new == exp(m - m_new) * O + outputs_after(s, v, a + n, B, m_new),
) -> state_with_sink(a, n_new, s, v, z, m_new, l_new, O_new):
    """Rescale the state of n keys to the new offset and add the next B keys: the state
    of n_new = n + B keys, with the sink rescaled with l and never added again."""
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
        rescale_l,
        before,
        move_the_offset_of_l(a, n, s, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new), n, B),
        grows,
    )
    assert (
        O_new
        == exp(m - m_new) * outputs_after(s, v, a, n, m)
        + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n, m_new) + outputs_after(s, v, a + n, B, m_new)
        == outputs_after(s, v, a, n + B, m_new)
        == outputs_after(s, v, a, n_new, m_new)
    ), by(
        rescale_O,
        before,
        move_the_offset(a, n, s, v, m, m_new),
        one_more_block(lambda j: exp(s[a + j] - m_new) * v[a + j], n, B),
        grows,
    )
    return by()


@condition
def online_loop(
    T: Nat,
    first: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    width: Fn[Fin[T], Nat],
    seen: Fn[Fin[T + 1], Nat],
    m: Fn[Fin[T + 1], Real],
    l: Fn[Fin[T + 1], Real],
    O: Fn[Fin[T + 1], Real],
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
    """The online loop of FlashAttention over T blocks of keys, with a sink z, its state
    (m[t], l[t], O[t]) after each block t = 0 .. T: start from the sink, which at the
    offset m[0] = z is (m, l, O) = (z, 1, 0), at the key ``first``, and at block t move
    to the offset m[t + 1] (any number: the running maximum, a stale one, a fixed
    shift) and add the block's width[t] keys, the ones after the first
    ``first + seen[t]``. A block holds any number of keys, the partial first block of
    a window and the partial last block of a row included: seen[t] counts the keys
    before block t, so seen[t + 1] = seen[t] + width[t]."""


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
                        first,
                        seen[t - 1],
                        width[t - 1],
                        seen[t],
                        s,
                        v,
                        z,
                        m[t - 1],
                        l[t - 1],
                        O[t - 1],
                        m[t],
                        l[t],
                        O[t],
                    ),
                )

    @claim
    def online_softmax() -> (
        O[T] / l[T] == softmax_with_sink_after(s, v, first, seen[T], z)
    ):
        """After the T blocks, O / l is attention with the sink over every key the
        blocks held."""
        assert O[T] / l[T] == outputs_after(s, v, first, seen[T], m[T]) / (
            exp(z - m[T]) + weights_after(s, first, seen[T], m[T])
        ), by(every_key_seen.conclusion[T])
        return by(sink_any_offset)


# {{{ split-K online-softmax merge claims


def _merged(x: Any, y: Any, m: Any) -> tuple[Any, Any, Any]:
    """Two partial states ``(peak, mass, numerator)`` merged at the peak ``m``."""
    m1, l1, O1 = x
    m2, l2, O2 = y
    return (
        m,
        exp(m1 - m) * l1 + exp(m2 - m) * l2,
        exp(m1 - m) * O1 + exp(m2 - m) * O2,
    )


def _same_state(x: Any, y: Any) -> Any:
    """Two states are one: the same peak, mass and numerator."""
    return (x[0] == y[0]) & (x[1] == y[1]) & (x[2] == y[2])


@claim
def merged_state(
    n: Nat,
    s: Fn[Int, Real],
    v: Fn[Int, Real],
    start: Int,
    middle: Int,
    end: Int,
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m: Real,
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
    """Two partial states of a softmax, merged: each a peak m, a mass l and a weighted
    numerator O over its keys, the keys from start to middle and from middle to end;
    rescale each by exp(its peak - m) and add, and the merge is the state of all the
    keys at the peak m, any m (Mathlib: Finset.sum_union, Real.exp_add).

    Split-K decode merges the parts of a long key axis this way. A part's keys past
    n are not there, so a part may end in a masked tail; a part of no keys is the
    state (any peak, 0, 0), merge_with_nothing.
    """


@claim
def merge_is_associative(
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m3: Real,
    l3: Real,
    O3: Real,
    m12: Real,
    m23: Real,
    m: Real,
) -> _same_state(
    _merged(_merged((m1, l1, O1), (m2, l2, O2), m12), (m3, l3, O3), m),
    _merged((m1, l1, O1), _merged((m2, l2, O2), (m3, l3, O3), m23), m),
):
    """Three partial states merged in either grouping, at any peaks in between, are one
    state (Mathlib: Real.exp_add, ring): the parts of split-K merge in a tree."""


@claim
def merge_is_commutative(
    m1: Real, l1: Real, O1: Real, m2: Real, l2: Real, O2: Real, m: Real
) -> _same_state(
    _merged((m1, l1, O1), (m2, l2, O2), m),
    _merged((m2, l2, O2), (m1, l1, O1), m),
):
    """Two partial states merged in either order are one state (Mathlib: add_comm)."""


@claim
def merge_with_nothing(m1: Real, l1: Real, O1: Real, m0: Real) -> _same_state(
    _merged((m1, l1, O1), (m0, 0, 0), m1), (m1, l1, O1)
):
    """A state of no keys, mass and numerator 0 at any peak m0, changes nothing it is
    merged with (Mathlib: Real.exp_zero): the empty start of a merge."""


@claim
def merged_parts(
    K: Nat,
    top: Real,
    peak: Fn[Int, Real],
    kept: Fn[Int, Real],
    total: Fn[Int, Real],
    scaled: all(kept[k] == exp(-peak[k]) * total[k] for k in Fin[K]),
) -> sum(exp(peak[k] - top) * kept[k] for k in Fin[K]) == exp(-top) * sum(
    total[k] for k in Fin[K]
):
    """K parts, each kept at its own peak, merged at any top: rescale each by
    exp(peak - top) and add, and the merge is the total kept at the top
    (Mathlib: Finset.mul_sum, Real.exp_add). merged_state over any number of parts."""


@claim
def sink_merge(
    n: Nat,
    s: Fn[Int, Real],
    v: Fn[Int, Real],
    z: Real,
    start: Int,
    middle: Int,
    end: Int,
    m1: Real,
    l1: Real,
    O1: Real,
    m2: Real,
    l2: Real,
    O2: Real,
    m: Real,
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
    """A partial softmax state carrying an attention sink z, merged with a second
    partial state over the following keys: exp(z - m1) is rescaled into exp(z - m)
    alongside the first part's keys and never added a second time
    (Mathlib: Finset.sum_union, Real.exp_add).

    Split-K decode with attention sinks places the sink in the first split only;
    merging it with the remaining splits leaves the sink counted once at the
    merged peak m.
    """


# }}}
