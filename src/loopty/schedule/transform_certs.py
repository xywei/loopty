"""All-size Lean certificates for storage remapping and batching (#752).

Extends :mod:`loopty.schedule.certificate` with certificates backed by:
- ``verified/Remap.lean`` (``RemapCert``): contracting a scratch array
  (``Schedule.contract``) and renaming/privatizing storage (``Schedule.rename``);
- ``verified/Batch.lean`` (``BatchCert``): batching a kernel along a new axis
  (``Schedule.batch``), for both symbolic and literal batch sizes and both
  trailing and leading layouts.

isl proposes the value-flow witnesses, inverse maps, and in-lane order levels;
Lean's ``omega`` and kernel check every obligation for all sizes.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.terms import Extremum

from loopty.ir.lean_program import (
    LeanProgram,
    Placed,
    _constraints,
    _Export,
    _ix,
    _joined,
    _membership,
    _of_aff,
    _quoted,
    export,
)
from loopty.ir.promotion import _integer_literal
from loopty.schedule.certificate import (
    _ALWAYS,
    Image,
    NoRule,
    Reason,
    _all,
    _any,
    _earlier,
    _lines,
    _name,
    _Node,
    _pieces,
    _read,
    _said,
    _Site,
    _sites,
    _text,
)
from loopty.schedule.certificate.types import HEARTBEATS
from loopty.schedule.rewrites import Added, Rewrite

if TYPE_CHECKING:
    from loopty.ir.term import Term
from loopty.ir.expr import (
    ADD_TYPES,
    FLOORDIV_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)

__all__ = [
    "BatchCertificate",
    "BatchOrigin",
    "Overwrite",
    "RemapCertificate",
    "RemapRead",
    "apply_windows_to_program",
    "written_batch",
    "written_contract",
    "written_rename",
]


# {{{ Lean code AST rendering (for contracting accesses on an exported program)


def _render_ix(node: _Node) -> str:
    return _text(node)


def _render_cond(node: _Node) -> str:
    return _text(node)


def _render_access(node: _Node) -> str:
    array, indices = node
    return f"⟨{array}, [{', '.join(_render_ix(x) for x in indices)}]⟩"


def _render_expr(node: _Node) -> str:
    kind = node[0]
    if kind == "read":
        return f"(.read {_render_access(node[1])})"
    if kind == "index":
        return f"(.index {_render_ix(node[1])})"
    if kind == "lit":
        return f"(.lit {node[1]})"
    if kind == "un":
        return f"(.un {node[1]} {_render_expr(node[2])})"
    if kind == "bin":
        return f"(.bin {node[1]} {_render_expr(node[2])} {_render_expr(node[3])})"
    if kind == "tern":
        return (
            f"(.tern {node[1]} {_render_expr(node[2])} "
            f"{_render_expr(node[3])} {_render_expr(node[4])})"
        )
    raise NoRule(f"cannot render Lean expression kind {kind!r}")


def _render_code(node: _Node, indent: int = 1) -> str:
    pad = "  " * (indent + 1)
    if node == "skip":
        return f"{pad}.skip"
    kind = node[0]
    if kind == "seq":
        return (
            f"{pad}(.seq\n"
            f"{_render_code(node[1], indent)}\n"
            f"{_render_code(node[2], indent)})"
        )
    if kind == "loop":
        _, parallel, lo, hi, body = node
        said = "true" if parallel else "false"
        return (
            f"{pad}(.loop {said} {_render_ix(lo)} {_render_ix(hi)}\n"
            f"{_render_code(body, indent + 1)})"
        )
    if kind == "guard":
        _, cond, body = node
        return (
            f"{pad}(.guard {_render_cond(cond)}\n"
            f"{_render_code(body, indent + 1)})"
        )
    if kind == "assign":
        label, point, value, write = node[1]
        pts = ", ".join(_render_ix(x) for x in point)
        return (
            f"{pad}(.assign ⟨{label}, [{pts}],\n"
            f"{pad}  {_render_expr(value)},\n"
            f"{pad}  {_render_access(write)}⟩)"
        )
    raise NoRule(f"cannot render Lean code kind {kind!r}")


def _slot_to_node(expr: Any, env: Mapping[str, _Node]) -> _Node:
    """Translate a window placement slot expression into a Lean ``Ix`` AST node."""
    if _integer_literal(expr):
        return ("const", int(expr))
    if isinstance(expr, VAR_TYPES):
        if expr.name not in env:
            raise NoRule(
                f"window slot uses {expr.name}, which is not an index or size"
            )
        return env[expr.name]
    if isinstance(expr, ADD_TYPES):
        nodes = [_slot_to_node(c, env) for c in expr.children]
        out = nodes[0]
        for child in nodes[1:]:
            out = ("add", out, child)
        return out
    if isinstance(expr, PRODUCT_TYPES):
        coeff = 1
        rest: list[_Node] = []
        for c in expr.children:
            if _integer_literal(c):
                coeff *= int(c)
            else:
                rest.append(_slot_to_node(c, env))
        if not rest:
            return ("const", coeff)
        if len(rest) > 1:
            raise NoRule(f"window slot multiplies non-constants: {expr}")
        return rest[0] if coeff == 1 else ("mul", coeff, rest[0])
    if isinstance(expr, FLOORDIV_TYPES | REMAINDER_TYPES):
        denom = expr.denominator
        if not (_integer_literal(denom) and int(denom) > 0):
            raise NoRule(f"window slot divides by non-positive-literal {denom}")
        op = "div" if isinstance(expr, FLOORDIV_TYPES) else "mod"
        return (op, _slot_to_node(expr.numerator, env), int(denom))
    if isinstance(expr, Extremum | prim.Min | prim.Max):
        if isinstance(expr, Extremum):
            op, args = expr.function, expr.arguments
        else:
            op = "min" if isinstance(expr, prim.Min) else "max"
            args = expr.children
        nodes = [_slot_to_node(c, env) for c in args]
        out = nodes[0]
        for child in nodes[1:]:
            out = (op, out, child)
        return out
    raise NoRule(f"window slot expression {expr!r} is not affine")


def apply_windows_to_program(
    program: LeanProgram, windows: Mapping[str, Any]
) -> LeanProgram:
    """Return ``program`` with every access to each windowed array remapped."""
    size_env: dict[str, _Node] = {
        name: ("var", k) for k, name in enumerate(program.sizes)
    }

    def remap_access(acc: _Node) -> _Node:
        arr_quoted, idx_list = acc
        arr = _name(arr_quoted)
        if arr not in windows:
            return acc
        placement = windows[arr].placement
        if len(placement.names) != len(idx_list):
            raise NoRule(
                f"window for {arr} expects {len(placement.names)} indices, "
                f"found {len(idx_list)}"
            )
        env = {
            **size_env,
            **dict(zip(placement.names, idx_list, strict=True)),
        }
        new_indices = [_slot_to_node(slot, env) for slot in placement.slots]
        return [arr_quoted, new_indices]

    def remap_expr(node: _Node) -> _Node:
        kind = node[0]
        if kind == "read":
            return ("read", remap_access(node[1]))
        if kind in ("index", "lit"):
            return node
        if kind == "un":
            return ("un", node[1], remap_expr(node[2]))
        if kind == "bin":
            return ("bin", node[1], remap_expr(node[2]), remap_expr(node[3]))
        if kind == "tern":
            return (
                "tern",
                node[1],
                remap_expr(node[2]),
                remap_expr(node[3]),
                remap_expr(node[4]),
            )
        return node

    def remap_code(node: _Node) -> _Node:
        if node == "skip":
            return node
        kind = node[0]
        if kind == "seq":
            return ("seq", remap_code(node[1]), remap_code(node[2]))
        if kind == "loop":
            return ("loop", node[1], node[2], node[3], remap_code(node[4]))
        if kind == "guard":
            return ("guard", node[1], remap_code(node[2]))
        if kind == "assign":
            label, point, value, write = node[1]
            return ("assign", [label, point, remap_expr(value), remap_access(write)])
        return node

    code_node = remap_code(_read(program.code))
    code_text = _render_code(code_node)
    scratch = ", ".join(map(_quoted, program.scratch))
    text = f"  {{ scratch := [{scratch}], code :=\n{code_text} }}"
    return LeanProgram(
        text=text,
        sizes=program.sizes,
        scratch=program.scratch,
        statements=program.statements,
        code=code_text,
        loops=program.loops,
        accumulators=program.accumulators,
    )


# }}}


# {{{ storage-remapping certificates (contract & rename)


@dataclass(frozen=True)
class RemapRead:
    """Witness earlier writes (or initial-memory guard) for one remapped read."""

    site: int
    read: int
    images: tuple[Image, ...]
    initial_when: str = "(.le (.const 1) (.const 0))"


@dataclass(frozen=True)
class Overwrite:
    """Witness later unmoved writes for a write moved out of a non-scratch array."""

    site: int
    images: tuple[Image, ...]


@dataclass(frozen=True)
class RemapCertificate:
    """All-size storage-remapping certificate checked by ``verified/Remap.lean``."""

    step: str
    source: LeanProgram
    target: LeanProgram
    given: str
    scratch: tuple[str, ...]
    alike: tuple[tuple[str, str], ...]
    affected: tuple[str, ...]
    reads: tuple[RemapRead, ...]
    overwrites: tuple[Overwrite, ...] = ()

    @property
    def exact(self) -> tuple[str, ...]:
        """Storage remapping preserves bit-for-bit values without regrouping."""
        return ()

    @property
    def moves(self) -> tuple[Any, ...]:
        return ()

    def lean(self) -> str:
        """Emit the Lean file checking this storage-remapping certificate."""

        def cases(images: Sequence[Image]) -> str:
            return (
                "["
                + ", ".join(
                    f"⟨{x.when}, {x.site}, [{', '.join(x.loops)}]⟩" for x in images
                )
                + "]"
            )

        reads = [
            f"⟨{r.site}, {r.read}, {cases(r.images)}, {r.initial_when}⟩"
            for r in self.reads
        ]
        overwrites = [
            f"⟨{ov.site}, {cases(ov.images)}⟩" for ov in self.overwrites
        ]
        alike_pairs = [
            f"({_quoted(a)}, {_quoted(b)})" for a, b in self.alike
        ]
        n = len(self.source.sizes)
        lines = [
            "import Certify",
            "import Remap",
            "open Loopty",
            f"set_option maxHeartbeats {HEARTBEATS}",
            f"/-- Sizes: {', '.join(self.source.sizes)}. -/",
            f"def source : Code :=\n{self.source.code}",
            f"def target : Code :=\n{self.target.code}",
            "def certificate : RemapCert where",
            f"  sizes := {n}",
            f"  given := {self.given}",
            f"  scratch := [{', '.join(map(_quoted, self.scratch))}]",
            *(
                [f"  alike := [{', '.join(alike_pairs)}]"]
                if alike_pairs
                else []
            ),
            f"  affected := [{', '.join(map(_quoted, self.affected))}]",
            f"  reads := [{_lines(reads)}]",
            *(
                [f"  overwrites := [{_lines(overwrites)}]"]
                if overwrites
                else []
            ),
            "theorem proved : AllOpen (certificate.obligations source target) := by",
            "  certify",
            "theorem same_memory {e : Env} (sizes : e.length = certificate.sizes)",
            "    (given : certificate.given.eval e = true) {V : Type} (I : Interp V)",
            "    (alike : certificate.Alike I) (m : Mem V) :",
            "    Mem.Same certificate.scratch",
            "      (target.exec I e m) (source.exec I e m) :=",
            "  certificate.same_memory (holds_of_open proved) sizes given I alike m",
            "#print axioms same_memory",
            "",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        said = [self.step]
        said.append(
            f"  remapped arrays: {', '.join(self.affected)} "
            f"(scratch: {', '.join(self.scratch) or 'none'})"
        )
        for r in self.reads:
            stmt = (
                self.source.statements[r.site][0]
                if r.site < len(self.source.statements)
                else f"S{r.site}"
            )
            writers = sorted({x.site for x in r.images})
            src_text = f"writes {writers}" if writers else "initial memory"
            said.append(f"  read #{r.read} of {stmt}: {src_text}")
        for ov in self.overwrites:
            stmt = (
                self.source.statements[ov.site][0]
                if ov.site < len(self.source.statements)
                else f"S{ov.site}"
            )
            said.append(f"  moved write of {stmt}: later overwritten")
        return "\n".join(said)


class _RemapWriter:
    """Use isl to propose value-flow witnesses for a lockstep storage remapping."""

    def __init__(
        self,
        step: str,
        source: LeanProgram,
        target: LeanProgram,
        given: str,
        scratch: Sequence[str],
        alike: Sequence[tuple[str, str]],
        affected: Sequence[str],
    ) -> None:
        self.step = step
        self.source = source
        self.target = target
        self.given = given
        self.scratch = tuple(scratch)
        self.alike = tuple(alike)
        self.affected = tuple(affected)
        self.old = _sites(source)
        self.new = _sites(target)
        if len(self.old) != len(self.new):
            raise NoRule("source and target have different numbers of statements")
        for s, t in zip(self.old, self.new, strict=True):
            if s.depth != t.depth or s.conds != t.conds or s.time != t.time:
                raise NoRule("source and target do not share the same control flow")
        self.sizes = [f"n{k}" for k in range(len(source.sizes))]

    def names(self, letter: str, site: _Site) -> list[str]:
        return [f"{letter}{k}" for k in range(site.depth)]

    def conds(self, site: _Site, loops: Sequence[str]) -> list[str]:
        names = [*self.sizes, *loops]
        return [_said(cond, names) for cond in (_read(self.given), *site.conds)]

    def map(
        self, before: Sequence[str], after: Sequence[str], conds: Sequence[str]
    ) -> isl.Map:
        return isl.Map(
            f"[{', '.join(self.sizes)}] -> {{ [{', '.join(before)}] -> "
            f"[{', '.join(after)}] : {_all(conds)} }}"
        )

    def set(self, names: Sequence[str], conds: Sequence[str]) -> isl.Set:
        return isl.Set(
            f"[{', '.join(self.sizes)}] -> {{ [{', '.join(names)}] : {_all(conds)} }}"
        )

    def later(
        self,
        first: _Site,
        second: _Site,
        cell: Sequence[_Node] = (),
        other: Sequence[_Node] = (),
    ) -> isl.Map:
        x, y = self.names("a", first), self.names("b", second)
        before, after = [*self.sizes, *x], [*self.sizes, *y]
        return self.map(
            x,
            y,
            [
                *self.conds(first, x),
                *self.conds(second, y),
                *(
                    f"{_said(p, before)} = {_said(q, after)}"
                    for p, q in zip(cell, other, strict=True)
                ),
                _any(
                    _earlier(
                        [_said(val, before) for _, val in first.time],
                        [_said(val, after) for _, val in second.time],
                    )
                ),
            ],
        )

    def cases(
        self, found: isl.Map, loops: Sequence[str], known: isl.Set, site: int
    ) -> Iterator[Image]:
        scope = {name: n for n, name in enumerate([*self.sizes, *loops])}
        for piece, values in _pieces(found):
            pieces = _constraints(
                piece.intersect(known).gist(known), scope, "a piece of the map"
            )
            at = tuple(
                _ix(_of_aff(values.get_aff(n), scope, "the map"))
                for n in range(values.dim(isl.dim_type.out))
            )
            yield Image(_membership(pieces, frozenset()) or _ALWAYS, site, at)

    def run(self) -> RemapCertificate:
        affected_quoted = set(map(_quoted, self.affected))
        scratch_quoted = set(map(_quoted, self.scratch))
        reads: list[RemapRead] = []
        overwrites: list[Overwrite] = []

        for k, (s, t) in enumerate(zip(self.old, self.new, strict=True)):
            for n, ((a1_arr, a1_idx), (a2_arr, a2_idx)) in enumerate(
                zip(s.reads, t.reads, strict=True)
            ):
                if (
                    (a1_arr, a1_idx) == (a2_arr, a2_idx)
                    and a1_arr not in affected_quoted
                    and a2_arr not in affected_quoted
                ):
                    continue
                reads.append(self._read_witness(k, n, a1_arr, a1_idx, a2_arr, a2_idx))

            if s.write != t.write and s.write[0] not in scratch_quoted:
                overwrites.append(self._overwrite_witness(k))

        return RemapCertificate(
            step=self.step,
            source=self.source,
            target=self.target,
            given=self.given,
            scratch=self.scratch,
            alike=self.alike,
            affected=self.affected,
            reads=tuple(reads),
            overwrites=tuple(overwrites),
        )

    def _read_witness(
        self,
        k: int,
        n: int,
        a1_arr: str,
        a1_idx: Sequence[_Node],
        a2_arr: str,
        a2_idx: Sequence[_Node],
    ) -> RemapRead:
        s = self.old[k]
        loops = self.names("b", s)
        domain_k = self.set(loops, self.conds(s, loops))
        if domain_k.is_empty():
            return RemapRead(k, n, ())

        # Candidate writers in source matching a1_arr and rank.
        src_writers = {
            j: self.later(self.old[j], s, self.old[j].write[1], a1_idx).reverse()
            for j in range(len(self.old))
            if self.old[j].write[0] == a1_arr
            and len(self.old[j].write[1]) == len(a1_idx)
        }
        # Subtract any (read -> writer) pair overwritten later in source.
        last_src: dict[int, isl.Map] = {}
        for j, m_j in src_writers.items():
            if m_j.is_empty():
                continue
            cand = m_j
            for u, m_u in src_writers.items():
                if m_u.is_empty():
                    continue
                # u runs after j and before k, hitting cell a1(v).
                after_j = self.later(self.old[j], self.old[u]).reverse()
                clob = m_u.apply_range(after_j)
                cand = cand.subtract(clob)
            cand = cand.intersect_domain(domain_k)
            if not cand.is_empty():
                if not cand.is_single_valued():
                    cand = cand.lexmax()
                last_src[j] = cand

        images: list[Image] = []
        left = domain_k
        for j, cand in last_src.items():
            # Verify target writer j writes a2_arr with matching cell a2_idx.
            if (
                self.new[j].write[0] != a2_arr
                or len(self.new[j].write[1]) != len(a2_idx)
            ):
                raise NoRule(
                    f"remapped read #{n} of statement {k} does not match "
                    f"writer {j} ({_name(a1_arr)} -> {_name(a2_arr)})"
                )
            same_new = self.later(
                self.new[j], self.new[k], self.new[j].write[1], a2_idx
            ).reverse()
            usable = cand.intersect(same_new).intersect_domain(left)
            if usable.is_empty():
                continue
            if not usable.is_single_valued():
                usable = usable.lexmax()
            images.extend(self.cases(usable, loops, left, j))
            left = left.subtract(usable.domain())

        initial_when = "(.le (.const 1) (.const 0))"
        if not left.is_empty():
            if a1_arr != a2_arr or len(a1_idx) != len(a2_idx):
                raise NoRule(
                    f"read #{n} of {_name(a1_arr)} -> {_name(a2_arr)} "
                    "may read initial memory"
                )
            scope = {name: i for i, name in enumerate([*self.sizes, *loops])}
            pieces = _constraints(
                left.intersect(domain_k).gist(domain_k), scope, "initial read"
            )
            initial_when = _membership(pieces, frozenset()) or _ALWAYS
        return RemapRead(k, n, tuple(images), initial_when)

    def _overwrite_witness(self, k: int) -> Overwrite:
        s = self.old[k]
        arr, idx = s.write
        loops = self.names("a", s)
        left = self.set(loops, self.conds(s, loops))
        images: list[Image] = []
        for j in range(len(self.old)):
            if (
                self.old[j].write == self.new[j].write
                and self.old[j].write[0] == arr
                and len(self.old[j].write[1]) == len(idx)
            ):
                found = self.later(s, self.old[j], idx, self.old[j].write[1])
                found = found.intersect_domain(left)
                if found.is_empty():
                    continue
                if not found.is_single_valued():
                    found = found.lexmin()
                images.extend(self.cases(found, loops, left, j))
                left = left.subtract(found.domain())
        if not left.is_empty():
            raise NoRule(
                f"moved write to {_name(arr)} at statement {k} "
                "is not always overwritten"
            )
        return Overwrite(k, tuple(images))


def _given_cond(term: Term, assumptions: Sequence[Any] = ()) -> str:
    sizes = {name: k for k, name in enumerate(term.sizes)}
    given = [f"(.le (.const 0) (.var {k}))" for k in sizes.values()]
    writer = _Export(term)
    given += [
        writer.condition(condition, sizes, term.stmts[0])
        for condition in dict.fromkeys((*term.size_conditions, *assumptions))
    ]
    return _joined("and", given or [_ALWAYS])


def written_rename(
    old: Term,
    new: Term,
    record: Rewrite,
    *,
    assumptions: Sequence[Any] = (),
) -> RemapCertificate:
    """Write a :class:`RemapCertificate` for a ``Schedule.rename`` rewrite."""
    for field, what in (
        ("arrays", "makes the array"),
        ("split", "splits the array"),
        ("contracted", "contracts the array"),
        ("lanes", "batches"),
        ("retyped", "changes the type of"),
        ("laid", "lays out in another way"),
    ):
        for entry in getattr(record, field):
            name = entry if isinstance(entry, str) else entry[0]
            raise NoRule(f"it {what} {name}")
    if record.removed:
        raise NoRule("rename removes statements")
    if old.sizes != new.sizes:
        raise NoRule("rename changes kernel sizes")
    if not record.renamed:
        raise NoRule("record has no renamed arrays")
    for name, said in record.stmts:
        if isinstance(said, Added):
            raise NoRule(f"it adds {name}: {said.why}")
        if len(said) != 1 or said[0].part != "whole" or said[0].law.kind != "same":
            raise NoRule(f"rename changes statement {name}")

    source = export(old)
    target = export(new)
    own_old = {name for name, _ in old.temporaries} - {old.result}
    own_new = {name for name, _ in new.temporaries} - {new.result}

    scratch_list: list[str] = []
    alike_list: list[tuple[str, str]] = []
    affected_list: list[str] = []
    for old_arr, made in record.renamed:
        affected_list.append(old_arr)
        if old_arr in own_old:
            scratch_list.append(old_arr)
        for new_arr in made:
            affected_list.append(new_arr)
            if new_arr in own_new:
                scratch_list.append(new_arr)
            if new_arr != old_arr:
                alike_list.append((old_arr, new_arr))

    given = _given_cond(old, assumptions)
    return _RemapWriter(
        step=record.step,
        source=source,
        target=target,
        given=given,
        scratch=tuple(dict.fromkeys(scratch_list)),
        alike=tuple(dict.fromkeys(alike_list)),
        affected=tuple(dict.fromkeys(affected_list)),
    ).run()


def written_contract(
    base: LeanProgram,
    windows: Mapping[str, Any],
    term: Term,
    step: str,
    *,
    assumptions: Sequence[Any] = (),
) -> RemapCertificate:
    """Write a :class:`RemapCertificate` for ``Schedule.contract`` windows."""
    if not windows:
        raise NoRule("no contracted windows")
    own = {name for name, _ in term.temporaries} - {term.result}
    for arr in windows:
        if arr not in own:
            raise NoRule(f"contracted array {arr} is not a scratch array")
    target = apply_windows_to_program(base, windows)
    given = _given_cond(term, assumptions)
    arrays = tuple(sorted(windows))
    return _RemapWriter(
        step=step,
        source=base,
        target=target,
        given=given,
        scratch=arrays,
        alike=(),
        affected=arrays,
    ).run()


# }}}


# {{{ batching certificates (batch)


@dataclass(frozen=True)
class BatchOrigin:
    """Old statement, lane expression, and old loops for one batched statement."""

    site: int
    lane: str
    loops: tuple[str, ...]


@dataclass(frozen=True)
class BatchCertificate:
    """All-size batching certificate checked by ``verified/Batch.lean``."""

    step: str
    source: LeanProgram
    target: LeanProgram
    old_size_exprs: tuple[str, ...]
    lane_count: str
    given: str
    widened: tuple[tuple[str, bool], ...]
    origins: tuple[BatchOrigin, ...]
    images: tuple[tuple[Image, ...], ...]
    reasons: tuple[Reason, ...]

    @property
    def exact(self) -> tuple[str, ...]:
        """Batching regroups nothing; every lane runs the exact unbatched kernel."""
        return ()

    @property
    def moves(self) -> tuple[Any, ...]:
        return ()

    def lean(self) -> str:
        """Emit the Lean file checking this batching certificate."""

        def cases(images: Sequence[Image]) -> str:
            return (
                "["
                + ", ".join(
                    f"⟨{x.when}, {x.site}, [{', '.join(x.loops)}]⟩" for x in images
                )
                + "]"
            )

        origins = [
            f"⟨{o.site}, {o.lane}, [{', '.join(o.loops)}]⟩" for o in self.origins
        ]
        images = [cases(each) for each in self.images]
        reasons = [
            f"⟨{r.first}, {r.second}, {_quoted(r.array)}, {list(r.levels)}⟩"
            for r in self.reasons
        ]
        widened = [
            f"({_quoted(arr)}, {str(trailing).lower()})"
            for arr, trailing in self.widened
        ]
        n = len(self.target.sizes)
        return "\n".join(
            [
                "import Certify",
                "import Batch",
                "open Loopty",
                f"set_option maxHeartbeats {HEARTBEATS}",
                f"/-- Old sizes: {', '.join(self.source.sizes)}; "
                f"new sizes: {', '.join(self.target.sizes)}. -/",
                f"def source : Code :=\n{self.source.code}",
                f"def target : Code :=\n{self.target.code}",
                "def certificate : BatchCert where",
                f"  newSizes := {n}",
                f"  oldSizeExprs := [{', '.join(self.old_size_exprs)}]",
                f"  laneCount := {self.lane_count}",
                f"  given := {self.given}",
                f"  widened := [{', '.join(widened)}]",
                f"  origins := [{_lines(origins)}]",
                f"  images := [{_lines(images)}]",
                f"  reasons := [{_lines(reasons)}]",
                "theorem proved :",
                "    AllOpen (certificate.obligations source target) := by",
                "  certify",
                "theorem same_memory {e : Env}",
                "    (sizes : e.length = certificate.newSizes)",
                "    (given : certificate.given.eval e = true)",
                "    {V : Type} (I : Interp V)",
                "    {l : List (Time × Event)} (runs : Linearisation target e l)",
                "    (m : Mem V) :",
                "    (∀ b : Int, 0 ≤ b → b < certificate.laneCount.eval e →",
                "      Mem.slice certificate.widened b (runAll I l m) =",
                "        source.exec I (certificate.oldEnv e)",
                "          (Mem.slice certificate.widened b m)) ∧",
                "    (∀ cell : Cell,",
                "      (certificate.widened.lookup cell.array = none ∨",
                "        ∃ trailing lane,",
                "          certificate.widened.lookup cell.array = some trailing ∧",
                "          (if trailing then cell.index.getLast?",
                "           else cell.index.head?) = some lane ∧",
                "          (lane < 0 ∨ certificate.laneCount.eval e ≤ lane)) →",
                "      runAll I l m cell = m cell) :=",
                "  BatchCert.same_memory (holds_of_open proved) sizes given I runs m",
                "#print axioms same_memory",
                "",
            ]
        )

    def __str__(self) -> str:
        arrs = ", ".join(arr for arr, _ in self.widened)
        return "\n".join(
            [
                self.step,
                f"  widened arrays: {arrs}",
                f"  batch extent: {_said(_read(self.lane_count), self.target.sizes)}",
            ]
        )


class _BatchWriter:
    """Use isl to propose inverse maps and in-lane order reasons for ``batch``."""

    def __init__(
        self,
        step: str,
        source: LeanProgram,
        target: LeanProgram,
        old_size_exprs: Sequence[str],
        lane_count: str,
        given: str,
        widened: Sequence[tuple[str, bool]],
    ) -> None:
        self.step = step
        self.source = source
        self.target = target
        self.old_size_exprs = tuple(old_size_exprs)
        self.lane_count = lane_count
        self.given = given
        self.widened = tuple(widened)
        self.old = _sites(source)
        self.new = _sites(target)
        self.sizes = [f"n{k}" for k in range(len(target.sizes))]
        self.old_size_nodes = [_read(expr) for expr in old_size_exprs]
        labels = {site.label: k for k, site in enumerate(self.old)}
        self.places = [labels[site.label] for site in self.new]

    def names(self, letter: str, site: _Site) -> list[str]:
        return [f"{letter}{k}" for k in range(site.depth)]

    def old_conds(self, site: _Site, loops: Sequence[str]) -> list[str]:
        old_sizes_said = [
            f"({_said(node, self.sizes)})" for node in self.old_size_nodes
        ]
        names = [*old_sizes_said, *loops]
        return [_said(_read(self.given), self.sizes)] + [
            _said(cond, names) for cond in site.conds
        ]

    def new_conds(self, site: _Site, loops: Sequence[str]) -> list[str]:
        names = [*self.sizes, *loops]
        return [_said(cond, names) for cond in (_read(self.given), *site.conds)]

    def map(
        self, before: Sequence[str], after: Sequence[str], conds: Sequence[str]
    ) -> isl.Map:
        return isl.Map(
            f"[{', '.join(self.sizes)}] -> {{ [{', '.join(before)}] -> "
            f"[{', '.join(after)}] : {_all(conds)} }}"
        )

    def set(self, names: Sequence[str], conds: Sequence[str]) -> isl.Set:
        return isl.Set(
            f"[{', '.join(self.sizes)}] -> {{ [{', '.join(names)}] : {_all(conds)} }}"
        )

    def cases(
        self, found: isl.Map, loops: Sequence[str], known: isl.Set, site: int
    ) -> Iterator[Image]:
        scope = {name: n for n, name in enumerate([*self.sizes, *loops])}
        for piece, values in _pieces(found):
            pieces = _constraints(
                piece.intersect(known).gist(known), scope, "a piece of the map"
            )
            at = tuple(
                _ix(_of_aff(values.get_aff(n), scope, "the map"))
                for n in range(values.dim(isl.dim_type.out))
            )
            yield Image(_membership(pieces, frozenset()) or _ALWAYS, site, at)

    def run(self) -> BatchCertificate:
        # Each target site has point = [lane, *old_loops].
        origins = tuple(
            BatchOrigin(
                self.places[i],
                _text(site.point[0]),
                tuple(_text(x) for x in site.point[1:]),
            )
            for i, site in enumerate(self.new)
        )
        images = tuple(self._images(k) for k in range(len(self.old)))
        reasons = tuple(self._reasons())
        return BatchCertificate(
            step=self.step,
            source=self.source,
            target=self.target,
            old_size_exprs=self.old_size_exprs,
            lane_count=self.lane_count,
            given=self.given,
            widened=self.widened,
            origins=origins,
            images=images,
            reasons=reasons,
        )

    def _images(self, k: int) -> tuple[Image, ...]:
        old = self.old[k]
        v = ["lane", *self.names("v", old)]
        lane_bound = _said(_read(self.lane_count), self.sizes)
        runs = self.set(
            v,
            [
                *self.old_conds(old, v[1:]),
                "0 <= lane",
                f"lane < ({lane_bound})",
            ],
        )
        own = [i for i, place in enumerate(self.places) if place == k]
        out: list[Image] = []
        for i in own:
            new = self.new[i]
            w = self.names("w", new)
            at = [
                f"{name} = {_said(val, [*self.sizes, *w])}"
                for name, val in zip(v, new.point, strict=True)
            ]
            inverse = self.map(v, w, [*at, *self.new_conds(new, w)])
            inverse = inverse.intersect_domain(runs)
            if inverse.is_empty():
                continue
            if not inverse.is_single_valued():
                raise NoRule("a batched instance runs more than once")
            out.extend(self.cases(inverse, v, runs, i))
        return tuple(out)

    def _reasons(self) -> Iterator[Reason]:
        for i, first in enumerate(self.new):
            old_i = self.old[self.places[i]]
            for j, second in enumerate(self.new):
                old_j = self.old[self.places[j]]
                a, b = self.names("a", first), self.names("b", second)
                before, after = [*self.sizes, *a], [*self.sizes, *b]
                old_sizes_said = [
                    f"({_said(node, self.sizes)})" for node in self.old_size_nodes
                ]
                back_i = [
                    *old_sizes_said,
                    *(f"({_said(val, before)})" for val in first.point[1:]),
                ]
                back_j = [
                    *old_sizes_said,
                    *(f"({_said(val, after)})" for val in second.point[1:]),
                ]
                shared: dict[str, list[str]] = {}
                pairs = [(old_i.write, old_j.write)]
                pairs += [(old_i.write, read) for read in old_j.reads]
                pairs += [(read, old_j.write) for read in old_i.reads]
                for (arr, left), (other, right) in dict.fromkeys(pairs):
                    if arr == other and len(left) == len(right):
                        shared.setdefault(arr, []).append(
                            _all(
                                [
                                    f"{_said(x, back_i)} = {_said(y, back_j)}"
                                    for x, y in zip(left, right, strict=True)
                                ]
                            )
                        )
                for arr, cells in shared.items():
                    levels = self._levels(i, j, arr, cells, back_i, back_j)
                    yield Reason(i, j, _name(arr), levels)

    def _levels(
        self,
        i: int,
        j: int,
        array: str,
        cells: Sequence[str],
        back_i: Sequence[str],
        back_j: Sequence[str],
    ) -> tuple[int, ...]:
        first, second = self.new[i], self.new[j]
        old_i, old_j = self.old[self.places[i]], self.old[self.places[j]]
        a, b = self.names("a", first), self.names("b", second)
        before, after = [*self.sizes, *a], [*self.sizes, *b]
        same_lane = (
            f"{_said(first.point[0], before)} = {_said(second.point[0], after)}"
        )
        left = [_said(val, back_i) for _, val in old_i.time]
        right = [_said(val, back_j) for _, val in old_j.time]
        rest = self.set(
            [*a, *b],
            [
                *self.new_conds(first, a),
                *self.new_conds(second, b),
                same_lane,
                _any(cells),
                _any(_earlier(left, right)),
            ],
        )
        levels: list[int] = []
        for k, ((parallel, x), (other, y)) in enumerate(
            zip(first.time, second.time, strict=False)
        ):
            if rest.is_empty():
                break
            xs, ys = _said(x, before), _said(y, after)
            lost = f"{xs} != {ys}" if parallel or other else f"{xs} > {ys}"
            if not rest.intersect(self.set([*a, *b], [lost])).is_empty():
                break
            if not parallel and not rest.intersect(
                self.set([*a, *b], [f"{xs} < {ys}"])
            ).is_empty():
                levels.append(k)
            rest = rest.intersect(self.set([*a, *b], [f"{xs} = {ys}"]))
        if not rest.is_empty():
            raise NoRule(
                f"in-lane order of {_name(array)} is not preserved by batch"
            )
        return tuple(levels)


def written_batch(
    old: Term,
    new: Term,
    record: Rewrite,
    *,
    parallel: frozenset[str] = frozenset(),
    assumptions: Sequence[Any] = (),
) -> BatchCertificate:
    """Write a :class:`BatchCertificate` for a ``Schedule.batch`` rewrite."""
    if not record.lanes or record.lane_count is None:
        raise NoRule("record is not a batch rewrite")
    for field, what in (
        ("arrays", "makes the array"),
        ("dropped", "drops the array"),
        ("split", "splits the array"),
        ("contracted", "contracts the array"),
        ("renamed", "renames the array"),
        ("retyped", "changes the type of"),
        ("laid", "lays out in another way"),
    ):
        for entry in getattr(record, field):
            name = entry if isinstance(entry, str) else entry[0]
            raise NoRule(f"it {what} {name}")
    if record.removed:
        raise NoRule("batch removes statements")
    trailing = record.lane_axis == -1
    if record.lane_axis not in (-1, 0):
        raise NoRule(f"unsupported batch lane_axis {record.lane_axis}")

    lanes = dict(record.lanes)
    placed: dict[str, Placed] = {}
    for name, said in record.stmts:
        if isinstance(said, Added):
            raise NoRule(f"it adds {name}: {said.why}")
        if len(said) != 1 or said[0].part != "whole" or said[0].law.kind != "same":
            raise NoRule(f"batch changes statement {name}")
        if name not in lanes:
            raise NoRule(f"statement {name} has no batch lane loop")
        lane_iname = lanes[name]
        src_stmt = next(stmt for stmt in old.stmts if stmt.id == said[0].stmt)
        at_map = dict(said[0].at)
        missing = [i for i in src_stmt.inames if i not in at_map]
        if missing:
            raise NoRule(f"the record leaves out {', '.join(missing)} of {name}")
        # Prepend the batch lane variable so exported point is [lane, *old_loops].
        placed[name] = Placed(
            src_stmt.id,
            (
                (lane_iname, prim.Variable(lane_iname)),
                *((i, at_map[i]) for i in src_stmt.inames),
            ),
            unchanged=False,
            part="whole",
        )

    source = export(old)
    target = export(new, source, placed, parallel)

    new_size_scope = {name: k for k, name in enumerate(new.sizes)}
    old_size_exprs = []
    for sz in old.sizes:
        if sz not in new_size_scope:
            raise NoRule(f"old size {sz} is missing in batched kernel")
        old_size_exprs.append(f"(.var {new_size_scope[sz]})")

    writer = _Export(new)
    lane_count_ix = _ix(
        writer.integer(record.lane_count, new_size_scope, "the batch extent")
    )
    given = _given_cond(new, assumptions)

    # User arrays use `trailing`; accumulators use leading point [lane, *old_loops].
    widened: list[tuple[str, bool]] = [(arr, trailing) for arr in record.widened]
    for _stmt_id, accs in source.accumulators:
        for acc in accs:
            widened.append((acc, False))

    return _BatchWriter(
        step=record.step,
        source=source,
        target=target,
        old_size_exprs=tuple(old_size_exprs),
        lane_count=lane_count_ix,
        given=given,
        widened=tuple(dict.fromkeys(widened)),
    ).run()


# }}}
