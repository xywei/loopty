"""Reusable mathematical claims for rewriting Loopty expressions.

Each identity is a Lanky claim about :mod:`loopty.math` functions. To cite
one in a schedule, write::

    from loopty.stdlib.identities import exp_as_exp2

    fast = Schedule(softmax).rewrite(softmax.p, by=exp_as_exp2)

The ledger records what changed and what the statement means over the
reals (:mod:`loopty.verify.rewriting`). Lean proves the claim where Mathlib is
installed, and the property tester tests it without.
"""

from __future__ import annotations

from lanky import claim, exp
from lanky.prelude import Real

from loopty.math import exp2, log2

__all__ = ["exp_as_exp2"]


@claim
def exp_as_exp2(x: Real) -> exp(x) == exp2(x * log2(exp(1))):  # noqa: F821
    """exp(x) is exp2(x * log2(e)): the exponential a GPU computes, in base two.

    Over the real numbers ``2 ** (x * log2(e))`` is ``e ** x``; ``exp(1)`` is
    ``e`` here, and not the float nearest it. A kernel computes ``log2(e)``
    once, a constant in the statement's precision.
    """
