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

The online softmax of FlashAttention, with a per-head attention sink, is
here too, as ``online_softmax`` and the loop it is about, ``online_loop``;
:mod:`loopty.known_attention` states them. They are read from there when
asked for, ``from loopty.known import online_softmax``, so that this module
imports with the lanky release that has the library fact they rest on,
``lanky.known.one_more_block``, and without it.

Importing this module builds the claims below and nothing more.
"""

from __future__ import annotations

from typing import Any

from lanky import claim, exp
from lanky.prelude import Real

from loopty.math import exp2, log2

__all__ = ["exp_as_exp2"]

#: The claims of :mod:`loopty.known_attention`, read from there when asked for.
_ONLINE_SOFTMAX = ("online_loop", "online_softmax")


@claim
def exp_as_exp2(x: Real) -> exp(x) == exp2(x * log2(exp(1))):  # noqa: F821
    """exp(x) is exp2(x * log2(e)): the exponential a GPU computes, in base two.

    Over the real numbers ``2 ** (x * log2(e))`` is ``e ** x``; ``exp(1)`` is
    ``e`` here, and not the float nearest it. A kernel computes ``log2(e)``
    once, a constant in the statement's precision.
    """


def __getattr__(name: str) -> Any:
    """``online_softmax`` and ``online_loop``, from :mod:`loopty.known_attention`."""
    if name in _ONLINE_SOFTMAX:
        try:
            from loopty import known_attention
        except ImportError as error:
            raise ImportError(
                f"loopty.known.{name} needs a lanky that has "
                "lanky.known.one_more_block, which lanky 0.6.0 does not: "
                "install a newer lanky"
            ) from error
        return getattr(known_attention, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
