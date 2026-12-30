# SPDX-License-Identifier: MIT
"""Structured diagnostic and mismatch reporting for C99 readback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MismatchEntry:
    """One structured semantic or structural discrepancy found by readback."""

    kind: str
    message: str
    line: int | None = None

    def format(self) -> str:
        """Render in the canonical ``[kind] [line N: ]message`` format."""
        prefix = f"line {self.line}: " if self.line is not None else ""
        return f"[{self.kind}] {prefix}{self.message}"


class MismatchCollector:
    """Single-responsibility accumulator for C99 readback diagnostics.

    Stores both structured :class:`MismatchEntry` records and their rendered
    string diagnostics so callers can inspect mismatch categories or display
    human-readable failure reports without coupling formatting to matching.
    """

    def __init__(self) -> None:
        self._entries: list[MismatchEntry] = []
        self._rendered: list[str] = []

    @property
    def entries(self) -> tuple[MismatchEntry, ...]:
        """All recorded mismatch entries in discovery order."""
        return tuple(self._entries)

    @property
    def messages(self) -> list[str]:
        """Rendered diagnostic strings in discovery order."""
        return self._rendered

    @property
    def has_mismatches(self) -> bool:
        """Return ``True`` if at least one mismatch has been recorded."""
        return bool(self._entries)

    def add(self, kind: str, message: str, line: int | None = None) -> None:
        """Record one mismatch of category ``kind``."""
        entry = MismatchEntry(kind=kind, message=message, line=line)
        self._entries.append(entry)
        self._rendered.append(entry.format())

    def fail_stmt_kind(
        self,
        *,
        kind: str,
        context: str,
        expected: str,
        actual: object,
        line: int | None = None,
    ) -> None:
        """Record a structural statement-kind mismatch."""
        self.add(
            kind,
            f"in {context}: expected {expected}, got {type(actual).__name__}",
            line,
        )

    def fail_dtype(
        self,
        *,
        kind: str,
        subject: str,
        spec_dtype: str,
        parsed_dtype: str,
        line: int | None = None,
    ) -> None:
        """Record a scalar dtype mismatch."""
        self.add(
            kind,
            f"{subject} dtype mismatch: spec={spec_dtype}, parsed={parsed_dtype}",
            line,
        )

    def fail_name(
        self,
        *,
        kind: str,
        subject: str,
        spec_name: str,
        parsed_name: str,
        line: int | None = None,
    ) -> None:
        """Record an identifier mismatch."""
        self.add(
            kind,
            f"{subject} mismatch: spec={spec_name!r}, parsed={parsed_name!r}",
            line,
        )
