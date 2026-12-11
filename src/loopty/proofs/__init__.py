"""Theorems loopty cites, written in lanky and checked by ``lanky check``.

Each module here is a lanky file: claims about a protocol or a pattern that
loopty's checkers rely on and that no isl question can settle, because they
are about every interleaving of a program rather than about one schedule.
A schedule's ledger cites them by fact id; ``lanky check`` on the module is
what proves them, and loopty's test suite runs it where Lean is installed.
"""
