"""What loopty knows: identities a schedule's math step cites, with plain names.

``from loopty.known import exp_as_exp2`` reads "from what loopty knows". Each
entry is a lanky claim, a statement in Python under a plain name, with a
docstring that says it in words, and each is about :mod:`loopty.math`'s
functions, which a kernel computes; lanky's own library facts are in
:mod:`lanky.known`. A schedule cites one to rewrite what a statement
computes::

    from loopty.known import exp_as_exp2

    fast = Schedule(softmax).rewrite(softmax.p, by=exp_as_exp2)

and its ledger row says what changed and that the statement is unchanged
over the real numbers (:mod:`loopty.rewriting`). Lean proves the claim itself
where Mathlib is installed, and the property tester tests it without.

The online softmax of FlashAttention is here too, with a per-head attention
sink, as the loop a streaming kernel runs (``online_loop``) and what it leaves
(``online_softmax``): after the blocks, ``O / l`` is attention over every key
seen, with the sink in the normalizer, at any offsets, so the running maximum,
a stale one and a fixed shift are all exact over the reals. A schedule cites
it when it streams a kernel into a program::

    rewrite(window.o, by=online_softmax, into=streaming)

The claims are lanky's ``examples/online_softmax.py`` (its sink part), stated
again here so that a kernel's file can cite them by name.

Importing this module builds the claims below and nothing more.
"""

from __future__ import annotations

from lanky import by, claim, condition, exp, sum
from lanky.known import one_more_block
from lanky.prelude import Fin, Fn, Nat, Real

from loopty.math import exp2, log2

__all__ = ["exp_as_exp2", "online_loop", "online_softmax"]


@claim
def exp_as_exp2(x: Real) -> exp(x) == exp2(x * log2(exp(1))):  # noqa: F821
    """exp(x) is exp2(x * log2(e)): the exponential a GPU computes, in base two.

    Over the real numbers ``2 ** (x * log2(e))`` is ``e ** x``; ``exp(1)`` is
    ``e`` here, and not the float nearest it. A kernel computes ``log2(e)``
    once, a constant in the statement's precision.
    """


# {{{ the online softmax, with an attention sink


def softmax_with_sink(s, v, n, z):
    """Attention over the first n keys with a sink z: exp(z) joins the normalizer
    only."""
    return sum(exp(s[j]) * v[j] for j in Fin[n]) / (
        exp(z) + sum(exp(s[j]) for j in Fin[n])
    )


def weights(s, n, m):
    """l of the first n keys: their scores, less the offset m, exponentiated and
    summed."""
    return sum(exp(s[j] - m) for j in Fin[n])


def outputs(s, v, n, m):
    """O of the first n keys: the same weights times each key's value, summed."""
    return sum(exp(s[j] - m) * v[j] for j in Fin[n])


def weights_after(s, a, n, m):
    """l of the n keys after the first a: keys a, a + 1, ..., a + n - 1."""
    return sum(exp(s[a + j] - m) for j in Fin[n])


def outputs_after(s, v, a, n, m):
    """O of the n keys after the first a."""
    return sum(exp(s[a + j] - m) * v[a + j] for j in Fin[n])


@claim
def offset_comes_out(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], c: Real) -> (
    outputs(s, v, n, c) == exp(-c) * sum(exp(s[j]) * v[j] for j in Fin[n])
):
    """The offset c comes out of O as the factor exp(-c)."""


@claim
def offset_comes_out_of_l(n: Nat, s: Fn[Nat, Real], c: Real) -> (
    weights(s, n, c) == exp(-c) * sum(exp(s[j]) for j in Fin[n])
):
    """And out of l, as the same factor."""


@claim
def move_the_offset(
    n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], m: Real, m_new: Real
) -> (
    exp(m - m_new) * outputs(s, v, n, m) == outputs(s, v, n, m_new)
):
    """Moving the offset from m to m_new rescales O by exp(m - m_new): the
    rescale of a step."""


@claim
def move_the_offset_of_l(n: Nat, s: Fn[Nat, Real], m: Real, m_new: Real) -> (
    exp(m - m_new) * weights(s, n, m) == weights(s, n, m_new)
):
    """And l, by the same factor."""


@claim
def sink_any_offset(n: Nat, s: Fn[Nat, Real], v: Fn[Nat, Real], z: Real, c: Real) -> (
    outputs(s, v, n, c) / (exp(z - c) + weights(s, n, c))
    == softmax_with_sink(s, v, n, z)
):
    """With a sink, softmax does not care which number is subtracted from the scores."""
    assert (
        outputs(s, v, n, c) / (exp(z - c) + weights(s, n, c))
        == exp(-c)
        * sum(exp(s[j]) * v[j] for j in Fin[n])
        / (exp(z - c) + exp(-c) * sum(exp(s[j]) for j in Fin[n]))
        == softmax_with_sink(s, v, n, z)
    ), by(offset_comes_out, offset_comes_out_of_l)
    return by()


@condition
def state_with_sink(
    n: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    sum_of_weights: l == exp(z - m) + weights(s, n, m),
    weighted_values: O == outputs(s, v, n, m),
):
    """(m, l, O) is the state of the sink z and the first n keys: the sink is in
    l, not in O."""


@claim
def sink_step(
    n: Nat,
    B: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Real,
    l: Real,
    O: Real,
    m_new: Real,
    l_new: Real,
    O_new: Real,
    before: state_with_sink(n, s, v, z, m, l, O),
    rescale_l: l_new == exp(m - m_new) * l + weights_after(s, n, B, m_new),
    rescale_O: O_new == exp(m - m_new) * O + outputs_after(s, v, n, B, m_new),
) -> state_with_sink(n + B, s, v, z, m_new, l_new, O_new):
    """Rescale the state to the new offset and add the next B keys: the state of the
    first n + B keys, with the sink rescaled with l and never added again."""
    assert (
        l_new
        == exp(m - m_new) * (exp(z - m) + weights(s, n, m))
        + weights_after(s, n, B, m_new)
        == exp(z - m_new) + exp(m - m_new) * weights(s, n, m)
        + weights_after(s, n, B, m_new)
        == exp(z - m_new) + weights(s, n, m_new) + weights_after(s, n, B, m_new)
        == exp(z - m_new) + weights(s, n + B, m_new)
    ), by(
        rescale_l,
        before,
        move_the_offset_of_l,
        one_more_block(lambda j: exp(s[j] - m_new), n, B),
    )
    assert (
        O_new
        == exp(m - m_new) * outputs(s, v, n, m) + outputs_after(s, v, n, B, m_new)
        == outputs(s, v, n, m_new) + outputs_after(s, v, n, B, m_new)
        == outputs(s, v, n + B, m_new)
    ), by(
        rescale_O,
        before,
        move_the_offset,
        one_more_block(lambda j: exp(s[j] - m_new) * v[j], n, B),
    )
    return by()


@condition
def online_loop(
    T: Nat,
    B: Nat,
    s: Fn[Nat, Real],
    v: Fn[Nat, Real],
    z: Real,
    m: Fn[Fin[T + 1], Real],
    l: Fn[Fin[T + 1], Real],
    O: Fn[Fin[T + 1], Real],
    start_with_the_sink: (l[0] == exp(z - m[0])) & (O[0] == 0),
    rescale_l: all(
        l[t + 1] == exp(m[t] - m[t + 1]) * l[t] + weights_after(s, B * t, B, m[t + 1])
        for t in Fin[T]
    ),
    rescale_O: all(
        O[t + 1]
        == exp(m[t] - m[t + 1]) * O[t] + outputs_after(s, v, B * t, B, m[t + 1])
        for t in Fin[T]
    ),
):
    """The online loop of FlashAttention over T blocks of B keys, with a sink z,
    its state (m[t], l[t], O[t]) after each block t = 0 .. T: start from the
    sink, which at the offset m[0] = z is (m, l, O) = (z, 1, 0), and at block t
    move to the offset m[t + 1] (any number: the running maximum, a stale one,
    a fixed shift) and add the block's keys B * t .. B * t + B - 1."""


with online_loop as (T, B, s, v, z, m, l, O, start_with_the_sink, rescale_l, rescale_O):

    @claim
    def every_key_seen() -> all(
        state_with_sink(B * t, s, v, z, m[t], l[t], O[t]) for t in Fin[T + 1]
    ):
        """After t blocks, the state holds the sink and the first B * t keys."""
        for t in every_key_seen.conclusion.domain:
            if t == 0:
                yield by(start_with_the_sink)
            else:
                yield by(
                    every_key_seen.conclusion[t - 1],
                    rescale_l[t - 1],
                    rescale_O[t - 1],
                    sink_step(
                        B * (t - 1), B, s, v, z,
                        m[t - 1], l[t - 1], O[t - 1], m[t], l[t], O[t],
                    ),
                )

    @claim
    def online_softmax() -> O[T] / l[T] == softmax_with_sink(s, v, B * T, z):
        """After the T blocks, O / l is attention with the sink over the first
        B * T keys."""
        assert O[T] / l[T] == outputs(s, v, B * T, m[T]) / (
            exp(z - m[T]) + weights(s, B * T, m[T])
        ), by(every_key_seen.conclusion[T])
        return by(sink_any_offset)


# }}}
