"""Optional equality saturation experiment for one real-valued statement."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel


@claim
def factor(
    x: Real, a: Real, b: Real
) -> (  # noqa: F821
    x * a + x * b == x * (a + b)  # noqa: F821
):
    """Distributivity over the reals."""


@kernel
def pair(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = a[i] * x[i] + b[i] * x[i]


@claim
def swap(x: Real, a: Real) -> x * a == a * x:  # noqa: F821
    """Commutativity over the reals."""


def propose():
    """Search the fixed pair kernel, then reconstruct a short schedule."""
    from benchmarks.experiments.egraphs import RewriteSearch
    from benchmarks.experiments.egraphs import propose as replay

    base = Schedule(pair, target="c")
    return replay(base, RewriteSearch(pair.y, (swap, factor))) or base


if __name__ == "__main__":
    import numpy as np
    from benchmarks.experiments.search import accuracy

    from loopty.verify.proof_gate import proof_gate
    from loopty.verify.reference import reference

    proposed = propose()
    print(proposed.history)
    if not proposed.history:
        raise RuntimeError("no replayable optimization found")
    rng = np.random.default_rng(17)
    args = {name: rng.normal(size=16) for name in ("x", "a", "b")}
    args["y"] = np.zeros(16)
    base = Schedule(pair, target="c").example(**args)
    schedule = proposed.example(**args)
    reason, strength, facts = proof_gate(schedule, base.facts(), minimum="tested")
    print("effective rewrite evidence", strength)
    for fact in facts:
        if "rewrite" in fact.kind:
            print(fact.kind, fact.status, fact.statement)
    rewrites = [fact for fact in facts if fact.kind == "rewrite"]
    for fact, theorem in zip(rewrites, (swap, factor), strict=True):
        obligation = fact.term.lean_obligation()
        assert not obligation.declined and obligation.rests_on == (theorem.fact_id,)
        (part,) = obligation.parts
        (hint,) = part.hints.rewrites
        print("Lean proposal", obligation.rests_on, hint)
    if reason:
        raise ValueError(reason)
    ref = reference(base.traced, args)
    error = accuracy(schedule, args, ref)
    print("sample relative error", error["max"])
    assert error["compared"] == 16 and error["max"] <= 1e-14

    # The same real identity can overflow in binary64. Reject it here.
    extreme = dict(
        x=np.array([0.25]), a=np.array([1e308]), b=np.array([1e308]), y=np.zeros(1)
    )
    ref = reference(base.traced, extreme)
    before = accuracy(base, extreme, ref)["max"]
    after = accuracy(schedule, extreme, ref)["max"]
    print("overflow case, source and candidate errors", before, after)
    assert before <= 1e-14 and not after <= 1e-14
