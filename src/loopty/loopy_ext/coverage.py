"""Replay the index checks on an extension GEMM's unscheduled Loopy unit.

Checks cover logical access maps over integer domains. They exclude opaque
C/PTX instructions, scheduling, machine overflow and floating-point semantics.
Pass the exact unit about to be lowered, or omit it to replay the builder.
"""

from __future__ import annotations

import islpy as isl
import loopy as lp
import pymbolic.primitives as p
from loopy.symbolic import get_access_map

from loopty.named import as_isl, guarded_domain


def _entry(unit, m, n, k, transpose_a, transpose_b):
    if any(type(size) is not int or size <= 0 for size in (m, n, k)):
        raise ValueError("m, n and k must be positive integers")
    entry = unit.default_entrypoint
    if {arg.name: arg.shape for arg in entry.args} != {
        "A": (k, m) if transpose_a else (m, k),
        "B": (n, k) if transpose_b else (k, n),
        "C": (m, n),
    }:
        raise ValueError("array shapes disagree with the requested product layout")
    return entry


def _access(entry, insn, array, expr, axes, *guards):
    if not isinstance(expr, p.Subscript) or expr.aggregate != p.Variable(array):
        raise ValueError(f"{insn.id} must access {array}")
    if insn.within_inames != set(axes):
        raise ValueError(f"{insn.id} must run over {axes}")
    domain = guarded_domain(entry, axes, (*insn.predicates, *guards))
    if domain is None:
        raise ValueError(f"{insn.id} has a non-affine guard")
    access = as_isl(get_access_map(domain, expr.index_tuple))
    # Loopy returns entire domain-tree nodes, including loops the instruction
    # does not run inside (e.g. reduction steps on final output stores).
    dim = isl.dim_type.in_
    for pos in reversed(range(access.dim(dim))):
        if access.get_dim_name(dim, pos) not in axes:
            access = access.project_out(dim, pos, 1)
    # namedisl may sort the inames alphabetically.
    names = tuple(access.get_var_names(dim))
    if set(names) != set(axes):
        raise ValueError(f"{insn.id} is missing an axis")
    order = isl.Map(f"{{[{','.join(axes)}] -> [{','.join(names)}]}}")
    return order.apply_range(access)


def _expect(actual, expected, label):
    if not actual.is_equal(expected):
        witness = actual.subtract(expected)
        if witness.is_empty():
            witness = expected.subtract(actual)
            label += " missing"
        raise ValueError(f"{label} access mismatch at {witness.wrap().sample_point()}")


def _unconditional(entry, name, axes):
    insn = entry.id_to_insn.get(name)
    if (
        not isinstance(insn, lp.CInstruction)
        or insn.within_inames != axes
        or insn.predicates
    ):
        raise ValueError(f"{name} must run unconditionally over {sorted(axes)}")


def _stores(entry):
    for insn in entry.instructions:
        if isinstance(insn, lp.Assignment) and "C" in insn.assignee_var_names():
            yield insn


def _panel(entry, n, k, width, transpose_b):
    fill = entry.id_to_insn.get("fill")
    if (
        fill is None
        or not isinstance(fill.expression, p.If)
        or fill.expression.else_ != 0
    ):
        raise ValueError("expected a zero-padded panel fill")
    axes = ("tile_c", "s", "lane")
    src = "j,s" if transpose_b else "s,j"
    tiles = (n + width - 1) // width
    domain = f"0<=c<{tiles} and 0<=s<{k} and 0<=l<{width}"
    _expect(
        _access(entry, fill, "panel", fill.assignee, axes),
        isl.Map(f"{{[c,s,l] -> [s,l] : {domain}}}"),
        "panel fill",
    )
    _expect(
        _access(
            entry, fill, "B", fill.expression.then, axes, fill.expression.condition
        ),
        isl.Map(f"{{[c,s,l] -> [{src}] : {domain} and j={width}c+l and j<{n}}}"),
        "B panel source",
    )


def check_cpu(
    m: int,
    n: int,
    k: int,
    *,
    rows: int,
    width: int,
    pack: bool = False,
    transpose_a: bool = False,
    transpose_b: bool = False,
    unit: lp.TranslationUnit | None = None,
) -> tuple[str, ...]:
    """Check every scalar output slot and, when enabled, the panel producer."""
    if unit is None:
        from .cpu import gemm

        unit = gemm(
            m,
            n,
            k,
            rows=rows,
            width=width,
            pack=pack,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
        )
    entry = _entry(unit, m, n, k, transpose_a, transpose_b)
    if (
        type(rows) is not int
        or not 1 <= rows <= 16
        or type(width) is not int
        or width not in (2, 4, 8)
    ):
        raise ValueError("expected 1 to 16 rows and width of 2, 4 or 8")
    if type(pack) is not bool or pack != ("panel" in entry.temporary_variables):
        raise ValueError("packing request disagrees with the kernel")
    _unconditional(entry, "accumulate", {"tile_c", "tile_r"})
    # Each valid (i,j) has unique quotients (r,c) and residues (x,y).
    # Match the actual guard and destination for each accumulator residue.
    slots = {f"out_{x}_{y}": (x, y) for x in range(rows) for y in range(width)}
    for insn in _stores(entry):
        slot = slots.pop(str(insn.expression), None)
        if slot is None:
            raise ValueError(f"duplicate or unexpected output slot {insn.expression}")
        x, y = slot
        _expect(
            _access(entry, insn, "C", insn.assignee, ("tile_c", "tile_r")),
            isl.Map(
                f"{{[c,r] -> [i,j] : i={rows}r+{x} and j={width}c+{y} "
                f"and 0<=i<{m} and 0<=j<{n}}}"
            ),
            f"C slot {insn.expression}",
        )
    if slots:
        raise ValueError(f"missing C store for {next(iter(slots))}")
    facts = ("guarded CPU stores cover each C cell once",)
    if pack:
        _panel(entry, n, k, width, transpose_b)
        facts += ("panel fill matches B and zero-pads the tail",)
    return facts


def check_cuda(
    m: int,
    n: int,
    k: int,
    *,
    warps: int = 1,
    transpose_a: bool = False,
    transpose_b: bool = False,
    unit: lp.TranslationUnit | None = None,
) -> tuple[str, ...]:
    """Check actual A/B fragments for all K slices and both output registers."""
    from .cuda import gemm, launch

    if unit is None:
        unit = gemm(
            m, n, k, warps=warps, transpose_a=transpose_a, transpose_b=transpose_b
        )
    grid, threads = launch(m, n, warps=warps)
    if type(k) is not int or k < 1 or k % 4:
        raise ValueError("k must be a positive multiple of 4")
    entry = _entry(unit, m, n, k, transpose_a, transpose_b)
    _unconditional(entry, "mma", {"block", "tid", "step"})
    # Describe the PTX layout in reverse. Each 4-lane group shares one A
    # row and one B column. Each thread owns two consecutive output cells.
    panels = n // (8 * warps)
    domain = f"0<=b<{grid} and 0<=t<{threads}"
    row = f"floor(i/8)=floor(b/{panels}) and i%8=floor(t/4)%8"
    tile = f"floor(j/8)={warps}*(b%{panels})+floor(t/32)"
    steps = f"{domain} and 0<=s<{k // 4} and h=4s+(t%4)"
    for array, indices, layout in [
        ("A", "h,i" if transpose_a else "i,h", row),
        ("B", "j,h" if transpose_b else "h,j", f"{tile} and j%8=floor(t/4)%8"),
    ]:
        insn = entry.id_to_insn.get(f"load_{array.lower()}")
        if insn is None or str(insn.assignee) != array.lower():
            raise ValueError(f"missing {array} fragment load")
        _expect(
            _access(entry, insn, array, insn.expression, ("block", "tid", "step")),
            isl.Map(f"{{[b,t,s] -> [{indices}] : {steps} and {layout}}}"),
            f"{array} fragment",
        )
    slots = {"c0": 0, "c1": 1}
    for insn in _stores(entry):
        reg = slots.pop(str(insn.expression), None)
        if reg is None:
            raise ValueError(f"duplicate or unexpected register {insn.expression}")
        _expect(
            _access(entry, insn, "C", insn.assignee, ("block", "tid")),
            isl.Map(
                f"{{[b,t] -> [i,j] : {domain} and {row} and {tile} "
                f"and j%8=2*(t%4)+{reg}}}"
            ),
            f"C register {insn.expression}",
        )
    if slots:
        raise ValueError(f"missing C store for {next(iter(slots))}")
    return (
        "A and B fragments match all K slices",
        "warp stores cover each C cell once",
    )
