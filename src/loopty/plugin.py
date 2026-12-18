"""loopty's plugin surface: the objects lanky discovers by entry point.

lanky never imports loopty. It reads the entry-point groups ``lanky.theories``,
``lanky.oracles``, ``lanky.executors``, ``lanky.verbs``, and
``lanky.lemma_libraries``, and every one of loopty's entries points into this
module. Keeping them here, rather than at the class definitions, means the
import path in ``pyproject.toml`` does not move when a class does.

* :class:`KernelTheory` turns decorated kernels into facts.
* :class:`IslOracle` decides the Presburger ones, with witnesses.
* :class:`StorageOracle` rechecks retained storage-phase evidence.
* :class:`LoopyExecutor` runs kernels and schedules through loopy.
* :class:`RunVerb` is the ``run`` subcommand of both commands.
* :class:`AttentionLemmaLibrary` supplies audited Lean proofs for
  :mod:`loopty.stdlib.attention`.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from loopty.cli import RunVerb
from loopty.executor import LoopyExecutor
from loopty.kernel import KernelTheory
from loopty.oracle import IslOracle
from loopty.storage_evidence import StorageOracle

__all__ = [
    "AttentionLemmaLibrary",
    "IslOracle",
    "KernelTheory",
    "LoopyExecutor",
    "RunVerb",
    "StorageOracle",
]


class AttentionLemmaLibrary:
    """Pre-proved Lean 4 + Mathlib lemma library for :mod:`loopty.stdlib.attention`.

    Implements ``lanky``'s ``LemmaLibrary`` protocol structurally (``name``,
    ``module``, and ``proof_of``) so it works cleanly with both ``lanky 0.9.0``
    and newer ``lanky`` versions providing ``TableLemmaLibrary`` and the
    ``lanky.lemma_libraries`` entry-point group.

    Proofs are loaded lazily from ``loopty.stdlib.attention_proofs`` only when
    a claim from ``loopty.stdlib.attention`` is queried, keeping core imports
    one-way and avoiding eager imports of ``loopty.stdlib``.
    """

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
