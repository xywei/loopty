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


KNOWN: tuple[Known, ...] = ()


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
