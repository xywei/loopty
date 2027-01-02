"""What a compiled result assumes, trusts and has checked, in one file beside it.

``verdict_of(built)`` gives the verdict of a kernel, a schedule, or anything
compiled from them. ``verdict.save(folder)`` writes ``NAME.verdict.json``, which
the builds that write files do by themselves. ``loopty verdict NAME`` prints it,
assumptions first, and ``--against`` compares it with one that was committed.

::

    from loopty.backends.verdict import verdict_of

    fast = Schedule(gather).compile()
    print(verdict_of(fast))
"""

from loopty.backends.verdict.compare import (
    Change,
    VerdictWeaker,
    compare,
    require_no_weaker,
)
from loopty.backends.verdict.gather import verdict_of
from loopty.backends.verdict.record import SUFFIX, Verdict, VerdictError, read

__all__ = [
    "SUFFIX",
    "Change",
    "Verdict",
    "VerdictError",
    "VerdictWeaker",
    "compare",
    "read",
    "require_no_weaker",
    "verdict_of",
]
