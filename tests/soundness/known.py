"""Wrong results the tools have found and that are not fixed yet.

Each is the shrunk kernel, the step and the issue. ``test_random_kernels`` runs
every one as a strict expected failure, so the fix of an issue fails until its
entry here is removed. ``step`` is also a pattern: a random kernel that goes
wrong under a step it matches is counted as this failure and not as a new one.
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


KNOWN: tuple[Known, ...] = (
    Known(758, r"\.batch\(.*leading", "s.batch('copy', 3, layout='leading')", """\
@kernel
def f(y: Arr[Fin[n], np.int64]):
    for p in Fin[n]:
        y[n - 1 - p] = 1
        y[p] = p
"""),
    Known(758, r"\.split\(.*\.running\(",
          "s.split(k.y.j, 2).running(k.y.j.outer, keep='R')", """\
@kernel
def f(a: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    s: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            s[i, j] = a[i, j]
        y[i] = reduce_sum(s[i, j] for j in Fin[m])
"""),
    Known(761, r"\.tile_waterfall\(", "s.tile_waterfall('i', widths=(4, 2, 1))", """\
@kernel
def f(b: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = b[i]
        y[i] = t[0]
"""),
    Known(762, r"\.ring_buffer\(.*registers",
          "s.ring_buffer('u', 'j', mode='registers')", """\
@kernel
def f(c: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    u: Arr[Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            if j == 0:
                u[j] = 1.0
            else:
                u[j] = u[j - 1] + c[j]
        if m > 0:
            y[i] = u[m - 1]
"""),
    Known(768, r"\.quantize\(", "s.quantize('W', 'Q8_0')", """\
@kernel
def f(
    W: Arr[Fin[n], Fin[m], np.float32], x: Arr[Fin[m], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for r in Fin[n]:
        y[r] = reduce_sum(W[r, j] * x[m - 1 - j] for j in Fin[m])
""", "approximate"),
    Known(772, r"\.alias_scratchpads\(",
          "s.contract(k.s, lambda i, j: (0, 0), memory='local')"
          ".contract(k.t, lambda i, j: (0, 0), memory='local')"
          ".alias_scratchpads(k.s, k.t).on_groups(k.i)", """\
@kernel
def f(a: Arr[Fin[n], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    s: Arr[Fin[n], Fin[1], Real]
    t: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        s[i, 0] = a[i]
        for j in Fin[m]:
            y[i] += s[i, 0] * b[j]
            t[i, j] = y[i] + 1.0
            y[i] = t[i, j]
""", "opencl"),
)


def expected_failures(run: str) -> list:
    """The entries as parameters of a test, each a strict expected failure."""
    return [
        pytest.param(bug, id=f"issue {bug.issue}", marks=pytest.mark.xfail(
            strict=True, reason=f"issue {bug.issue}"))
        for bug in KNOWN if bug.run == run
    ]


def known(step: str) -> Known | None:
    """The open issue a wrong result of ``step`` belongs to, if there is one."""
    return next((bug for bug in KNOWN if re.search(bug.pattern, step)), None)
