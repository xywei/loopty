"""What ``lanky check`` finds in a file, read from its ledger.

The text ``lanky check`` prints is lanky's to change, and it differs between
releases. Tests ask for the ledger as JSON and read the facts.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from lanky.ledger import Fact, Status


def check(path: Any, main: Any = None) -> tuple[int, list[dict]]:
    """The exit code of ``lanky check`` on ``path``, and the facts of its ledger.

    ``main`` is the entry point to call, lanky's by default.
    """
    if main is None:
        from lanky.cli import main
    with tempfile.TemporaryDirectory() as directory:
        ledger = Path(directory) / "ledger.json"
        code = main(["check", str(path), "--json", str(ledger)])
        return code, json.loads(ledger.read_text(encoding="utf-8"))


def refuted(facts: list[dict], owner: str) -> tuple[dict, list[str]]:
    """The one refuted fact of ``owner``, and the lines that say what refutes it."""
    (fact,) = [
        fact
        for fact in facts
        if fact["status"] == "refuted" and fact["owner"] == owner
    ]
    return fact, reasons(fact)


def reasons(row: dict) -> list[str]:
    """What lanky says refutes a fact, for a row of the JSON ledger."""
    from lanky.cli import refutation_lines

    fact = Fact(
        id=row["id"],
        kind=row["kind"],
        statement=row["statement"],
        status=Status(row["status"]),
        provenance=row["provenance"],
    )
    return refutation_lines(fact)
