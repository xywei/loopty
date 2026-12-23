"""loopty's plugin surface: the objects lanky discovers by entry point."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from loopty.backends.executor import LoopyExecutor
from loopty.cli import RunVerb
from loopty.ir.kernel import KernelTheory
from loopty.verify.oracle import IslOracle
from loopty.verify.storage_evidence import StorageOracle

__all__ = [
    "AttentionLemmaLibrary",
    "IslOracle",
    "KernelTheory",
    "LoopyExecutor",
    "RunVerb",
    "StorageOracle",
]


class AttentionLemmaLibrary:
    """Pre-proved Lean 4 + Mathlib lemma library for :mod:`loopty.stdlib.attention`."""

    name: str = "loopty-attention"
    module: str = "loopty.stdlib.attention"

    def __init__(self) -> None:
        self._proofs: Mapping[str, str] | None = None
        self._table: Any | None = None

    def _load(self) -> Mapping[str, str]:
        if self._proofs is None:
            proofs_mod = importlib.import_module("loopty.stdlib.attention_proofs")
            self._proofs = proofs_mod.PROOFS
            try:
                from lanky.oracles.known import TableLemmaLibrary
            except ImportError:
                self._table = None
            else:
                self._table = TableLemmaLibrary(
                    self.module, self._proofs, name=self.name
                )
        return self._proofs

    @property
    def proofs(self) -> Mapping[str, str]:
        """The audited Lean tactic proof table, loaded lazily on first access."""
        return self._load()

    def entry_name(self, fact: Any) -> str | None:
        """The Python name of the ``loopty.stdlib.attention`` claim, or ``None``."""
        if getattr(fact, "kind", None) != "claim":
            return None
        owner = getattr(fact, "owner", None)
        identifier = getattr(fact, "id", None)
        if not isinstance(owner, str) or not isinstance(identifier, str):
            return None
        if not identifier.startswith(f"claim:{self.module}.{owner}@"):
            return None
        proofs = self._load()
        if self._table is not None:
            return self._table.entry_name(fact)
        return owner if owner in proofs else None

    def proof_of(self, fact: Any, /) -> str | None:
        """Return the Lean tactic script for ``fact``, or ``None`` if not covered."""
        owner = self.entry_name(fact)
        if owner is None:
            return None
        if self._table is not None:
            return self._table.proof_of(fact)
        return self._load()[owner]
