"""Shared validation and ledger fact helpers for GPU hardware layout proofs."""

from __future__ import annotations

from typing import Any

from lanky.ledger import Fact, Status, fact_id

DECIDED_BY = "hw-layout"


def _validate_int(value: int, *, name: str, min_val: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_val:
        kind = "positive" if min_val == 1 else "non-negative"
        raise ValueError(f"{name} must be {kind}, got {value}")
    return value


def _validate_nonneg_int(value: int, *, name: str) -> int:
    return _validate_int(value, name=name, min_val=0)


def _validate_pos_int(value: int, *, name: str) -> int:
    return _validate_int(value, name=name, min_val=1)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _log2_exact(n: int, *, name: str) -> int:
    _validate_pos_int(n, name=name)
    if not _is_power_of_two(n):
        raise ValueError(f"{name} must be a positive power of two, got {n}")
    return n.bit_length() - 1


def _make_fact(
    kind: str,
    owner: str,
    detail: str,
    statement: str,
    ok: bool,
    provenance: dict[str, Any],
    *,
    label: str = "",
    refuted_extra: dict[str, Any] | None = None,
) -> Fact:
    prov = {"trust_class": "decision-procedure", **provenance}
    if label:
        prov["label"] = label
    if not ok and refuted_extra:
        prov.update(refuted_extra)
    return Fact(
        id=fact_id(kind, owner, detail=detail),
        kind=kind,
        statement=statement,
        term=None,
        status=Status.DECIDED if ok else Status.REFUTED,
        decided_by=DECIDED_BY,
        provenance=prov,
        owner=owner,
    )


