"""Explicit sync edits for ExecutionPlan.transform. No search or target policy."""

from __future__ import annotations

from dataclasses import replace

from loopty.effects import Sync
from loopty.execution import ExecutionPlan


def substitute(old: tuple[Sync, ...], new: tuple[Sync, ...] = ()):
    """Replace a set of guarantees together. With no replacements, remove them."""
    old, new = tuple(old), tuple(new)
    if not old:
        raise ValueError("select at least one synchronization edge")

    def apply(plan: ExecutionPlan) -> ExecutionPlan:
        remaining = list(plan.syncs)
        for edge in old:
            if edge not in remaining:
                raise ValueError(f"stale edge {edge.before} -> {edge.after}")
            remaining.remove(edge)
        return replace(plan, syncs=(*remaining, *new))

    return apply


def narrow(edge: Sync, *, resources=None, participants=None):
    """Restrict visibility or participation. Recheck the whole path on application."""
    smaller = replace(
        edge,
        resources=edge.resources if resources is None else resources,
        participants=edge.participants if participants is None else participants,
    )
    if not set(smaller.participants) <= set(edge.participants) or (
        edge.resources is not None and not set(smaller.resources) <= set(edge.resources)
    ):
        raise ValueError("narrow cannot introduce resources or participants")
    return substitute((edge,), (smaller,))


def coalesce(first: Sync, *others: Sync):
    """Unite memory guarantees between identical endpoints and participants."""
    edges = (first, *others)
    for edge in others:
        if replace(edge, resources=first.resources) != first:
            raise ValueError("coalescing requires matching endpoints and participants")
    resources = None
    if all(e.resources is not None for e in edges):
        resources = tuple(dict.fromkeys(r for e in edges for r in e.resources))
    return substitute(edges, (replace(first, resources=resources),))
