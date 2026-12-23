"""Wrong results the tools have found and that are not fixed yet.

Each is the shrunk kernel, the step and the issue. ``test_random_kernels`` runs
every one as a strict expected failure, so the fix of an issue fails until its
entry here is removed. ``step`` is also a pattern: a random kernel that goes
wrong under a step it matches, and whose text matches ``text``, is counted as this
failure and not as a new one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pytest

__all__ = ["KNOWN", "Known", "expected_failures", "known"]


@dataclass(frozen=True)
class Known:
    issue: int
    #: Matched against the step of a random kernel that went wrong.
    pattern: str
    step: str
    source: str
    #: Which test runs it: on compiled C, on a device, or with a tolerance.
    run: str = "c"
    #: Matched against the text of the kernel.
    text: str = ""


KNOWN: tuple[Known, ...] = (
    Known(808, r"^(?!.*split_reduce).*\.running\(", "s.running(k.y.j, keep='R')", """\
@kernel
def f(y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    u: Arr[Fin[n], Fin[n], Real]
    for i in Fin[n]:
        t[0] = 1.0
        for r in Fin[n]:
            u[i, r] = 2.0
        y[i] = reduce_sum(u[i, j] for j in Fin[n])
""", text=r"\n        \w.* = .*\n        for .*(\n         .*)+"
           r"\n        \w.*reduce_sum"),
    Known(778, r"\.split_reduce\(",
          "s.split(k.y.j, 2).running(k.y.j.outer, keep='R')"
          ".split_reduce(k.y.j.outer, parts=2)", """\
@kernel
def f(W: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])
        x[i] = 0.5
"""),
)


def expected_failures(run: str) -> list:
    """The entries as parameters of a test, each a strict expected failure."""
    return [
        pytest.param(bug, id=f"issue {bug.issue}", marks=pytest.mark.xfail(
            strict=True, reason=f"issue {bug.issue}"))
        for bug in KNOWN if bug.run == run
    ]


def known(step: str, source: str) -> Known | None:
    """The open issue a wrong result of ``step`` belongs to, if there is one."""
    return next((
        bug for bug in KNOWN
        if re.search(bug.pattern, step) and re.search(bug.text, source)
    ), None)
