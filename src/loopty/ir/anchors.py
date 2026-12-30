# SPDX-License-Identifier: MIT
"""Math-body anchors for ``@kernel``: ``with region("name"):`` and ``# @label: name``.

Provides:
- :func:`region`: a zero-overhead no-op Python context manager at native NumPy
  runtime that preserves explicit named blocks in AST/IR lowering.
- :func:`extract_source_anchors`: parses both ``with region("...")`` scoped
  blocks and Fortran-77–style ``# @label: <name>`` structured comments (via
  :func:`tokenize.generate_tokens` over source captured by
  :func:`inspect.getsourcelines`). Ordinary prose ``# comments`` without
  ``@label:`` are strictly ignored so documentation comments never alter
  region handles.

Design invariants:
- Layer L0 (``loopty.ir``): stdlib-only imports (zero ``loopy``, ``islpy``,
  ``numpy``, or higher-layer ``loopty`` imports).
"""

from __future__ import annotations

import ast
import inspect
import io
import re
import textwrap
import tokenize
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "LabelAnchor",
    "RegionAnchor",
    "SourceAnchors",
    "extract_source_anchors",
    "is_region_with_stmt",
    "parse_label_comments",
    "region",
]

_ANCHOR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LABEL_COMMENT_RE = re.compile(r"^#\s*@label\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


class _RegionContext:
    """Zero-overhead no-op context manager marking a named math-body region."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not _ANCHOR_NAME_RE.match(name):
            raise ValueError(
                f"region() name must be a valid identifier, got {name!r}"
            )
        self.name = name

    def __enter__(self) -> str:
        return self.name

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return f"region({self.name!r})"


def region(name: str) -> _RegionContext:
    """Mark a scoped region in a ``@kernel`` body for first-class addressing.

    At native Python/NumPy runtime, ``with region("m2l_core"):`` is a
    zero-overhead no-op context manager. During AST/IR lowering it attaches the
    explicit handle ``"m2l_core"`` to the enclosed statements/loops so
    ``Schedule`` transforms and lineage queries can address the region by name
    rather than by brittle numeric index.
    """
    return _RegionContext(name)


@dataclass(frozen=True)
class RegionAnchor:
    """Explicit ``with region("name"):`` block parsed from a kernel source."""

    name: str
    lineno: int
    end_lineno: int
    parent_region: str | None = None


@dataclass(frozen=True)
class LabelAnchor:
    """Explicit ``# @label: name`` point anchor attached to a statement."""

    name: str
    comment_lineno: int
    target_lineno: int


@dataclass(frozen=True)
class SourceAnchors:
    """All explicit ``with region(...)`` and ``# @label:`` anchors in a function."""

    regions: tuple[RegionAnchor, ...] = ()
    labels: tuple[LabelAnchor, ...] = ()
    #: Mapping from 1-based dedented AST statement line -> tuple of label names.
    stmt_labels: Mapping[int, tuple[str, ...]] = ()  # type: ignore[assignment]
    #: Mapping from ``(lineno, end_lineno)`` of ``with region(...)`` -> name.
    region_spans: Mapping[tuple[int, int], str] = ()  # type: ignore[assignment]
    #: 1-based starting line number of the function in its original source file.
    source_start_lineno: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "regions", tuple(self.regions))
        object.__setattr__(self, "labels", tuple(self.labels))
        object.__setattr__(
            self,
            "stmt_labels",
            dict(self.stmt_labels) if isinstance(self.stmt_labels, Mapping) else {},
        )
        object.__setattr__(
            self,
            "region_spans",
            dict(self.region_spans) if isinstance(self.region_spans, Mapping) else {},
        )

    def labels_for_stmt(self, stmt: ast.AST) -> tuple[str, ...]:
        """Return ``# @label:`` anchor names attached to AST statement ``stmt``."""
        lineno = getattr(stmt, "lineno", None)
        if lineno is None:
            return ()
        return tuple(self.stmt_labels.get(int(lineno), ()))

    def region_for_line(self, lineno: int, *, file_lineno: bool = False) -> str | None:
        """Return the innermost ``with region(...)`` name enclosing ``lineno``."""
        rel = lineno - self.source_start_lineno + 1 if file_lineno else lineno
        best: RegionAnchor | None = None
        best_span: int | None = None
        for r in self.regions:
            if r.lineno <= rel <= r.end_lineno:
                span = r.end_lineno - r.lineno
                if best_span is None or span < best_span:
                    best = r
                    best_span = span
        return None if best is None else best.name

    def region_chain_for_line(
        self, lineno: int, *, file_lineno: bool = False
    ) -> tuple[str, ...]:
        """Return enclosing ``with region(...)`` names outermost-to-innermost."""
        rel = lineno - self.source_start_lineno + 1 if file_lineno else lineno
        enclosing = [r for r in self.regions if r.lineno <= rel <= r.end_lineno]
        enclosing.sort(key=lambda r: (-(r.end_lineno - r.lineno), r.lineno))
        return tuple(r.name for r in enclosing)

    def region_path_for_line(
        self, lineno: int, *, file_lineno: bool = False
    ) -> str | None:
        """Return hierarchical ``'outer/inner'`` path enclosing ``lineno``."""
        chain = self.region_chain_for_line(lineno, file_lineno=file_lineno)
        return "/".join(chain) if chain else None

    @property
    def hierarchical_paths(self) -> tuple[str, ...]:
        """All hierarchical ``'outer/inner'`` region paths in source order."""
        out: list[str] = []
        for r in self.regions:
            chain = self.region_chain_for_line(r.lineno, file_lineno=False)
            path = "/".join(chain) if chain else r.name
            if path not in out:
                out.append(path)
        return tuple(out)

    def labels_for_line(
        self, lineno: int, *, file_lineno: bool = False
    ) -> tuple[str, ...]:
        """Return ``# @label:`` names attached to the statement at ``lineno``."""
        rel = lineno - self.source_start_lineno + 1 if file_lineno else lineno
        return tuple(self.stmt_labels.get(rel, ()))

    @property
    def all_names(self) -> tuple[str, ...]:
        """All explicit anchor names (regions then labels), preserving order."""
        seen: dict[str, None] = {}
        for r in self.regions:
            seen.setdefault(r.name, None)
        for lb in self.labels:
            seen.setdefault(lb.name, None)
        return tuple(seen)


def is_region_with_stmt(node: ast.AST) -> str | None:
    """If ``node`` is ``with region("name"):`` (single item), return ``name``."""
    if not isinstance(node, ast.With) or len(node.items) != 1:
        return None
    ctx = node.items[0].context_expr
    if not isinstance(ctx, ast.Call):
        return None
    func = ctx.func
    is_region_call = (isinstance(func, ast.Name) and func.id == "region") or (
        isinstance(func, ast.Attribute) and func.attr == "region"
    )
    if not is_region_call:
        return None
    name_node: ast.AST | None = None
    if len(ctx.args) == 1 and not ctx.keywords:
        name_node = ctx.args[0]
    elif not ctx.args and len(ctx.keywords) == 1 and ctx.keywords[0].arg == "name":
        name_node = ctx.keywords[0].value
    if not isinstance(name_node, ast.Constant) or not isinstance(name_node.value, str):
        raise ValueError(
            "with region(...) requires a string literal region name "
            f"(line {getattr(node, 'lineno', '?')})"
        )
    rname = name_node.value
    if not _ANCHOR_NAME_RE.match(rname):
        raise ValueError(
            f"region() name must be a valid identifier, got {rname!r} "
            f"(line {getattr(node, 'lineno', '?')})"
        )
    return rname


def parse_label_comments(source: str) -> list[tuple[int, int, str]]:
    """Parse ``# @label: name`` comments via :func:`tokenize.generate_tokens`.

    Returns ``[(lineno, col_offset, label_name), ...]`` in source order.
    Ordinary ``# prose comments`` without ``@label:`` are strictly ignored.
    """
    out: list[tuple[int, int, str]] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            m = _LABEL_COMMENT_RE.match(tok.string.strip())
            if m is not None:
                out.append((tok.start[0], tok.start[1], m.group(1)))
    except tokenize.TokenError:
        return out
    return out


def _attach_labels_in_block(
    stmts: Sequence[ast.stmt],
    comments_by_line: Mapping[int, list[tuple[int, str]]],
    consumed_lines: set[int],
    stmt_labels: dict[int, list[str]],
    label_records: list[LabelAnchor],
    block_start_line: int,
) -> None:
    """Attach preceding and inline ``# @label:`` comments to statements in ``stmts``."""
    prev_end = block_start_line
    for stmt in stmts:
        s_start = int(getattr(stmt, "lineno", 0) or 0)
        s_end = int(getattr(stmt, "end_lineno", s_start) or s_start)
        s_col = int(getattr(stmt, "col_offset", 0) or 0)

        # 1. Preceding standalone `# @label:` lines between prev_end and s_start.
        for ln in range(prev_end, s_start):
            if ln in consumed_lines or ln not in comments_by_line:
                continue
            for c_col, label_name in comments_by_line[ln]:
                if c_col <= s_col:
                    stmt_labels.setdefault(s_start, []).append(label_name)
                    label_records.append(
                        LabelAnchor(
                            name=label_name,
                            comment_lineno=ln,
                            target_lineno=s_start,
                        )
                    )
                    consumed_lines.add(ln)

        # 2. Inline `# @label:` on the exact starting line of this statement.
        if s_start not in consumed_lines and s_start in comments_by_line:
            for _c_col, label_name in comments_by_line[s_start]:
                stmt_labels.setdefault(s_start, []).append(label_name)
                label_records.append(
                    LabelAnchor(
                        name=label_name,
                        comment_lineno=s_start,
                        target_lineno=s_start,
                    )
                )
                consumed_lines.add(s_start)

        # Recurse into child statement blocks.
        for child_block in _child_stmt_blocks(stmt):
            if child_block:
                first_child_line = int(getattr(child_block[0], "lineno", s_start))
                _attach_labels_in_block(
                    child_block,
                    comments_by_line,
                    consumed_lines,
                    stmt_labels,
                    label_records,
                    block_start_line=s_start + 1
                    if first_child_line > s_start
                    else s_start,
                )

        prev_end = s_end + 1


def _child_stmt_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Return nested statement-list attributes of compound AST statements."""
    blocks: list[list[ast.stmt]] = []
    for attr in ("body", "orelse", "finalbody"):
        val = getattr(stmt, attr, None)
        if isinstance(val, list) and val:
            blocks.append(val)
    if isinstance(stmt, ast.Try):
        for handler in stmt.handlers:
            if handler.body:
                blocks.append(handler.body)
    return blocks


def extract_source_anchors(
    fn_or_source: Any, *, start_lineno: int | None = None
) -> SourceAnchors:
    """Extract all ``with region(...)`` and ``# @label:`` anchors from a kernel.

    Accepts a Python function, a ``Kernel`` object (via ``.fn``), or raw source
    text ``str``. Returns an empty :class:`SourceAnchors` when source is
    unavailable (e.g. dynamically synthesized functions).
    """
    resolved_start = 1 if start_lineno is None else start_lineno
    if isinstance(fn_or_source, str):
        dedented = textwrap.dedent(fn_or_source)
    else:
        target_fn = getattr(fn_or_source, "fn", fn_or_source)
        try:
            lines, resolved_start = inspect.getsourcelines(target_fn)
        except (OSError, TypeError):
            return SourceAnchors()
        dedented = textwrap.dedent("".join(lines))

    start_lineno = resolved_start

    try:
        tree = ast.parse(dedented)
    except (SyntaxError, IndentationError):
        return SourceAnchors(source_start_lineno=start_lineno)

    regions: list[RegionAnchor] = []
    region_spans: dict[tuple[int, int], str] = {}

    def _walk_regions(stmts: Sequence[ast.stmt], parent: str | None) -> None:
        for stmt in stmts:
            rname = is_region_with_stmt(stmt)
            if rname is not None:
                ln = int(getattr(stmt, "lineno", 1) or 1)
                end_ln = int(getattr(stmt, "end_lineno", ln) or ln)
                regions.append(
                    RegionAnchor(
                        name=rname,
                        lineno=ln,
                        end_lineno=end_ln,
                        parent_region=parent,
                    )
                )
                region_spans[(ln, end_ln)] = rname
                assert isinstance(stmt, ast.With)
                _walk_regions(stmt.body, rname)
            else:
                for block in _child_stmt_blocks(stmt):
                    _walk_regions(block, parent)

    root_stmts: Sequence[ast.stmt] = tree.body
    block_start = 1
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
        fn_node = tree.body[0]
        root_stmts = fn_node.body
        block_start = int(fn_node.lineno) + 1

    _walk_regions(root_stmts, None)

    raw_comments = parse_label_comments(dedented)
    comments_by_line: dict[int, list[tuple[int, str]]] = {}
    for ln, col, name in raw_comments:
        comments_by_line.setdefault(ln, []).append((col, name))

    stmt_labels_mut: dict[int, list[str]] = {}
    label_records: list[LabelAnchor] = []
    if comments_by_line:
        _attach_labels_in_block(
            root_stmts,
            comments_by_line,
            set(),
            stmt_labels_mut,
            label_records,
            block_start_line=block_start,
        )

    stmt_labels = {ln: tuple(names) for ln, names in stmt_labels_mut.items()}
    return SourceAnchors(
        regions=tuple(regions),
        labels=tuple(label_records),
        stmt_labels=stmt_labels,
        region_spans=region_spans,
        source_start_lineno=start_lineno,
    )
