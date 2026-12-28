# SPDX-License-Identifier: MIT
"""First-class region addressing and immutable Region Lineage DAG.

Provides three stable addressing modes for affine and non-affine regions across
``Schedule`` and ``LIRSchedule`` (never brittle numeric indices):

1. **Explicit anchor**: ``with region("m2l_core"):``, ``# @label: scatter``,
   or called sub-``@kernel`` name.
2. **Deterministic auto-derived semantic path**: enclosing non-affine loops +
   outermost affine loop(s) + target output array(s), e.g. ``"row/p/j:out"``.
3. **Structural selector**: ``sched.region(writes="out")`` or
   ``sched.region(loop="j")``, raising :class:`AmbiguousRegionError` when more
   than one region matches.

Tracks a deterministic Region Lineage DAG (:class:`RegionLineage`) across every
boundary-changing transform (``stage_gather``, ``chunk_ragged``, ``fission``,
``fuse``, ``on_region``):

- ``stage_gather``: ``r -> (r.gather, r.compute)``
- ``chunk_ragged``: ``r -> (r.main_tile, r.tail)``
- ``fission``: ``r -> (r.0, r.1)`` (or explicit ``names=(a, b)``)
- ``fuse``: ``(a, b) -> a+b``
- ``on_region``: ``r -> (r,)`` (or updated classification)

Every piece is classified as ``"affine (ISL-ready)"`` or ``"non-affine"``, and
referring to a superseded handle raises :class:`StaleRegionError` naming the
exact active descendant handles and their classifications.

Design invariants:
- Layer L0 (``loopty.ir``): zero ``loopy``, ``islpy``, ``numpy``, or
  higher-layer ``loopty`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "AFFINE_STATUS",
    "NON_AFFINE_STATUS",
    "AmbiguousRegionError",
    "RegionHandle",
    "RegionLineage",
    "RegionLineageEdge",
    "RegionNotFoundError",
    "StaleRegionError",
    "build_semantic_path",
    "format_region_table",
    "resolve_region_selector",
]

AFFINE_STATUS: Literal["affine (ISL-ready)"] = "affine (ISL-ready)"
NON_AFFINE_STATUS: Literal["non-affine"] = "non-affine"


class AmbiguousRegionError(LookupError, ValueError):
    """Raised when a structural region selector matches more than one region."""

    def __init__(
        self,
        message: str,
        *,
        matches: Sequence[RegionHandle] = (),
        selector: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.matches: tuple[RegionHandle, ...] = tuple(matches)
        self.selector: dict[str, Any] = dict(selector or {})


class StaleRegionError(LookupError, ValueError):
    """Raised when addressing a region handle superseded by a transform."""

    def __init__(
        self,
        message: str,
        *,
        stale_id: str,
        transform: str,
        children: Sequence[str] = (),
        active_descendants: Sequence[RegionHandle] = (),
    ) -> None:
        super().__init__(message)
        self.stale_id = stale_id
        self.transform = transform
        self.children: tuple[str, ...] = tuple(children)
        self.active_descendants: tuple[RegionHandle, ...] = tuple(active_descendants)


class RegionNotFoundError(LookupError, ValueError):
    """Raised when a requested region handle or selector matches no region."""

    def __init__(
        self,
        message: str,
        *,
        requested: str | Mapping[str, Any] = "",
        available: Sequence[RegionHandle] = (),
    ) -> None:
        super().__init__(message)
        self.requested = requested
        self.available: tuple[RegionHandle, ...] = tuple(available)


def build_semantic_path(
    enclosing_loops: Sequence[str],
    own_loops: Sequence[str],
    outputs: Sequence[str],
    *,
    fallback: str = "region",
) -> str:
    """Build a deterministic semantic region path such as ``"row/p/j:out"``."""
    loop_chain: list[str] = []
    for lv in (*enclosing_loops, *own_loops):
        if lv and (not loop_chain or loop_chain[-1] != lv):
            loop_chain.append(lv)
    clean_outs = [o for o in outputs if o]
    loop_part = "/".join(loop_chain)
    out_part = ",".join(clean_outs)
    if loop_part and out_part:
        return f"{loop_part}:{out_part}"
    if loop_part:
        return loop_part
    if out_part:
        return f":{out_part}"
    return fallback


@dataclass(frozen=True)
class RegionHandle:
    """First-class immutable handle describing one active region in a schedule."""

    id: str
    semantic_path: str
    is_affine: bool
    liftable: bool = False
    anchor: str | None = None
    anchor_kind: Literal["region", "label", "callee", "transform", "auto"] = "auto"
    enclosing_loops: tuple[str, ...] = ()
    loops: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    read_write: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    path: tuple[int | str, ...] = ()
    stmt_slice: tuple[int, int] = (0, 0)
    hierarchical_path: str = ""
    parent_region: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "enclosing_loops", tuple(self.enclosing_loops))
        object.__setattr__(self, "loops", tuple(self.loops))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "read_write", tuple(self.read_write))
        object.__setattr__(self, "params", tuple(self.params))
        object.__setattr__(self, "labels", tuple(self.labels))
        object.__setattr__(self, "path", tuple(self.path))

    @property
    def name(self) -> str:
        """Canonical region identifier (alias of :attr:`id`)."""
        return self.id

    @property
    def status(self) -> str:
        """Classification string: ``'affine (ISL-ready)'`` or ``'non-affine'``."""
        return AFFINE_STATUS if self.is_affine else NON_AFFINE_STATUS

    @property
    def explicit(self) -> bool:
        """Whether this handle carries an explicit user or transform-derived name."""
        return self.anchor is not None or self.anchor_kind in (
            "region",
            "label",
            "callee",
            "transform",
        )

    @property
    def writes(self) -> tuple[str, ...]:
        """Buffers written inside this region."""
        return self.outputs

    @property
    def reads(self) -> tuple[str, ...]:
        """Buffers read inside this region (including read-write buffers)."""
        seen: dict[str, None] = {}
        for name in (*self.inputs, *self.read_write):
            seen.setdefault(name, None)
        return tuple(seen)

    @property
    def loop_vars(self) -> tuple[str, ...]:
        """Loop variables owned by this region."""
        return self.loops

    def all_loops(self) -> tuple[str, ...]:
        """Enclosing plus owned loop variables in outermost-to-innermost order."""
        out: list[str] = []
        for lv in (*self.enclosing_loops, *self.loops):
            if lv not in out:
                out.append(lv)
        return tuple(out)

    def matches_name(self, query: str) -> bool:
        """Whether ``query`` addresses this region directly or via nested path."""
        if (
            query == self.id
            or query == self.semantic_path
            or (self.anchor is not None and query == self.anchor)
            or query in self.labels
        ):
            return True
        if self.hierarchical_path:
            if query == self.hierarchical_path:
                return True
            if "/" in query:
                if self.hierarchical_path.endswith(f"/{query}"):
                    return True
            else:
                leaf = self.hierarchical_path.rsplit("/", 1)[-1]
                if query == leaf:
                    return True
        return False

    def summary_line(self) -> str:
        """Concise one-line description for diagnostics and ``show_regions()``."""
        display_id = self.hierarchical_path or self.id
        sem = (
            f" [{self.semantic_path}]"
            if self.semantic_path and self.semantic_path != display_id
            else ""
        )
        writes = ", ".join(self.outputs) if self.outputs else "-"
        loops = ", ".join(self.loops) if self.loops else "-"
        return (
            f"{display_id}{sem} ({self.status}) "
            f"loops=({loops}) writes=({writes})"
        )


@dataclass(frozen=True)
class RegionLineageEdge:
    """Directed lineage edge recording how a transform transformed region(s)."""

    transform: str
    parents: tuple[str, ...]
    children: tuple[str, ...]
    child_statuses: tuple[tuple[str, str], ...] = ()
    details: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "parents", tuple(self.parents))
        object.__setattr__(self, "children", tuple(self.children))
        object.__setattr__(self, "child_statuses", tuple(self.child_statuses))

    def format_edge(self) -> str:
        lhs = (
            self.parents[0]
            if len(self.parents) == 1
            else "(" + ", ".join(self.parents) + ")"
        )
        status_map = dict(self.child_statuses)
        rhs_items = [
            f"{c} [{status_map[c]}]" if c in status_map else c for c in self.children
        ]
        rhs = (
            rhs_items[0]
            if len(rhs_items) == 1
            else "(" + ", ".join(rhs_items) + ")"
        )
        return f"{lhs} --[{self.transform}]--> {rhs}"


@dataclass(frozen=True)
class RegionLineage:
    """Immutable Region Lineage DAG tracking all region splits, merges, and rewrites."""

    edges: tuple[RegionLineageEdge, ...] = ()
    active: tuple[RegionHandle, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", tuple(self.edges))
        object.__setattr__(self, "active", tuple(self.active))

    def active_map(self) -> dict[str, RegionHandle]:
        out: dict[str, RegionHandle] = {}
        for h in self.active:
            out[h.id] = h
            if h.hierarchical_path:
                out.setdefault(h.hierarchical_path, h)
        return out

    def _parent_matches(self, parent_id: str, query: str) -> bool:
        if parent_id == query:
            return True
        if "/" in parent_id and "/" not in query:
            return parent_id.rsplit("/", 1)[-1] == query
        if "/" in parent_id and "/" in query:
            return parent_id.endswith(f"/{query}")
        return False

    def edge_for_parent(self, region_id: str) -> RegionLineageEdge | None:
        """Return the most recent edge that replaced ``region_id``, if any."""
        for edge in reversed(self.edges):
            if region_id in edge.parents and region_id not in edge.children:
                return edge
        # Also match hierarchical parent paths (e.g. `"outer/inner"` vs `"inner"`).
        for edge in reversed(self.edges):
            if any(
                self._parent_matches(p, region_id) for p in edge.parents
            ) and not any(self._parent_matches(c, region_id) for c in edge.children):
                return edge
        return None

    def is_stale(self, region_id: str) -> bool:
        """Whether ``region_id`` was replaced by a boundary-changing transform."""
        if any(h.matches_name(region_id) for h in self.active):
            return False
        return self.edge_for_parent(region_id) is not None

    def active_descendants(self, region_id: str) -> tuple[RegionHandle, ...]:
        """Follow lineage edges transitively from ``region_id`` to live handles."""
        active_by_id = self.active_map()
        visited: set[str] = set()
        queue: list[str] = [region_id]
        found: list[RegionHandle] = []
        found_ids: set[str] = set()

        while queue:
            cur = queue.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            if cur in active_by_id and cur not in found_ids:
                found.append(active_by_id[cur])
                found_ids.add(cur)
                continue
            for edge in self.edges:
                if cur in edge.parents or any(
                    self._parent_matches(p, cur) for p in edge.parents
                ):
                    for ch in edge.children:
                        if ch not in visited:
                            queue.append(ch)
        return tuple(found)

    def ancestors(self, region_id: str) -> tuple[str, ...]:
        """Return parent IDs that produced ``region_id`` (nearest first)."""
        visited: set[str] = set()
        queue: list[str] = [region_id]
        out: list[str] = []
        while queue:
            cur = queue.pop(0)
            for edge in reversed(self.edges):
                if cur in edge.children:
                    for p in edge.parents:
                        if p != cur and p not in visited:
                            visited.add(p)
                            out.append(p)
                            queue.append(p)
        return tuple(out)

    def children_of(self, region_id: str) -> tuple[str, ...]:
        """Return immediate child IDs produced from ``region_id``."""
        edge = self.edge_for_parent(region_id)
        return () if edge is None else edge.children

    def make_stale_error(self, region_id: str) -> StaleRegionError:
        """Construct an actionable :class:`StaleRegionError` for ``region_id``."""
        edge = self.edge_for_parent(region_id)
        transform = edge.transform if edge is not None else "transform"
        direct_children = edge.children if edge is not None else ()
        descendants = self.active_descendants(region_id)
        status_map = dict(edge.child_statuses) if edge is not None else {}

        if descendants:
            desc_parts = [f"{h.id!r} ({h.status})" for h in descendants]
        else:
            desc_parts = [
                f"{c!r} ({status_map.get(c, 'unknown')})" for c in direct_children
            ]
        immediate_parts = [
            f"{c!r} ({status_map.get(c, 'unknown')})" for c in direct_children
        ]

        if descendants and tuple(h.id for h in descendants) != direct_children:
            msg = (
                f"Region handle {region_id!r} is stale: replaced by {transform} "
                f"into {', '.join(immediate_parts)}; current active descendant "
                f"handles are: {', '.join(desc_parts)}."
            )
        else:
            msg = (
                f"Region handle {region_id!r} is stale: replaced by {transform} "
                f"into {', '.join(desc_parts)}."
            )
        return StaleRegionError(
            msg,
            stale_id=region_id,
            transform=transform,
            children=direct_children,
            active_descendants=descendants,
        )

    def with_update(
        self,
        *,
        active: Sequence[RegionHandle],
        edge: RegionLineageEdge | None = None,
    ) -> RegionLineage:
        new_edges = (*self.edges, edge) if edge is not None else self.edges
        return RegionLineage(edges=new_edges, active=tuple(active))

    def format_dag(self) -> str:
        """Render a crisp multi-line representation of active regions and lineage."""
        lines: list[str] = []
        lines.append("Active regions:")
        if self.active:
            for h in self.active:
                lines.append(f"  - {h.summary_line()}")
        else:
            lines.append("  (none)")
        if self.edges:
            lines.append("Region lineage DAG:")
            for edge in self.edges:
                lines.append(f"  - {edge.format_edge()}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_dag()


def format_region_table(
    handles: Sequence[RegionHandle],
    *,
    lineage: RegionLineage | None = None,
    title: str = "Regions",
) -> str:
    """Format a human-readable summary table for ``sched.show_regions()``."""
    lines = [f"{title} ({len(handles)} active):"]
    if not handles:
        lines.append("  (none)")
    else:
        for h in handles:
            lines.append(f"  - {h.summary_line()}")
    if lineage is not None and lineage.edges:
        lines.append("Lineage:")
        for edge in lineage.edges:
            lines.append(f"  - {edge.format_edge()}")
    return "\n".join(lines)


def resolve_region_selector(
    handles: Sequence[RegionHandle],
    lineage: RegionLineage | None = None,
    *,
    name: str | RegionHandle | None = None,
    writes: str | None = None,
    reads: str | None = None,
    loop: str | None = None,
    affine: bool | None = None,
) -> RegionHandle:
    """Resolve one region by explicit handle, semantic path, or structural selector.

    Raises:
    - :class:`StaleRegionError` if ``name`` was superseded in ``lineage``.
    - :class:`AmbiguousRegionError` if >1 active handle matches.
    - :class:`RegionNotFoundError` if 0 active handles match.
    """
    if isinstance(name, RegionHandle):
        name = name.id

    if (
        name is None
        and writes is None
        and reads is None
        and loop is None
        and affine is None
    ):
        if len(handles) == 1:
            return handles[0]
        if not handles:
            raise RegionNotFoundError(
                "No active regions available to select.",
                requested={},
                available=(),
            )
        raise AmbiguousRegionError(
            "Multiple regions exist; specify a name, semantic path, or structural "
            "selector (writes=..., loop=..., reads=...):\n  "
            + "\n  ".join(h.summary_line() for h in handles),
            matches=handles,
            selector={},
        )

    # Mode 1 & 2: Explicit anchor / hierarchical path / lineage ID / semantic path.
    if name is not None:
        exact = [
            h
            for h in handles
            if (h.id == name or (h.hierarchical_path and h.hierarchical_path == name))
            and _matches_filters(
                h, writes=writes, reads=reads, loop=loop, affine=affine
            )
        ]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise AmbiguousRegionError(
                f"Region query {name!r} matched {len(exact)} regions:\n  "
                + "\n  ".join(h.summary_line() for h in exact),
                matches=exact,
                selector={"name": name, "writes": writes, "reads": reads, "loop": loop},
            )
        matches = [
            h
            for h in handles
            if h.matches_name(name)
            and _matches_filters(
                h, writes=writes, reads=reads, loop=loop, affine=affine
            )
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise AmbiguousRegionError(
                f"Region query {name!r} matched {len(matches)} regions:\n  "
                + "\n  ".join(h.summary_line() for h in matches),
                matches=matches,
                selector={"name": name, "writes": writes, "reads": reads, "loop": loop},
            )
        # Check if stale in lineage DAG!
        if lineage is not None and lineage.is_stale(name):
            raise lineage.make_stale_error(name)
        avail = [h.hierarchical_path or h.id for h in handles]
        raise RegionNotFoundError(
            f"Region {name!r} not found; active regions: {avail}",
            requested=name,
            available=handles,
        )

    # Mode 3: Structural selector (`writes=...`, `reads=...`, `loop=...`, `affine=...`).
    selector_dict = {
        k: v
        for k, v in (
            ("writes", writes),
            ("reads", reads),
            ("loop", loop),
            ("affine", affine),
        )
        if v is not None
    }
    matches = [
        h
        for h in handles
        if _matches_filters(h, writes=writes, reads=reads, loop=loop, affine=affine)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        sel_text = ", ".join(f"{k}={v!r}" for k, v in selector_dict.items())
        raise AmbiguousRegionError(
            f"Selector region({sel_text}) matched {len(matches)} regions:\n  "
            + "\n  ".join(h.summary_line() for h in matches),
            matches=matches,
            selector=selector_dict,
        )
    sel_text = ", ".join(f"{k}={v!r}" for k, v in selector_dict.items())
    avail = [h.summary_line() for h in handles]
    raise RegionNotFoundError(
        f"Selector region({sel_text}) matched no active regions; active regions: "
        + ("; ".join(avail) if avail else "(none)"),
        requested=selector_dict,
        available=handles,
    )


def _matches_filters(
    handle: RegionHandle,
    *,
    writes: str | None,
    reads: str | None,
    loop: str | None,
    affine: bool | None,
) -> bool:
    if writes is not None and writes not in handle.outputs:
        return False
    if reads is not None and reads not in handle.reads:
        return False
    if loop is not None and loop not in handle.all_loops():
        return False
    if affine is not None and handle.is_affine is not bool(affine):
        return False
    return True
