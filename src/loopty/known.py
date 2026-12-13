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

Importing this module builds the claims below and nothing more.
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
