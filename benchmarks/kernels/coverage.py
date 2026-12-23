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

from loopty.verify.named import as_isl, guarded_domain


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


def _panel(entry, n, k, width, transpose_b, block_k):
    fill = entry.id_to_insn.get("fill")
    if (
        fill is None
        or not isinstance(fill.expression, p.If)
        or fill.expression.else_ != 0
    ):
        raise ValueError("expected a zero-padded panel fill")
    bk = block_k or k
    panel = entry.temporary_variables["panel"]
    if (
        panel.shape != (bk, width)
        or panel.address_space != lp.AddressSpace.PRIVATE
        or entry.writer_map().get("panel") != {"fill"}
        or "fill" not in entry.id_to_insn["accumulate"].depends_on
    ):
        raise ValueError("expected a private B panel filled before accumulation")
    axes = ("tile_c", "s", "lane")
    src = "j,h" if transpose_b else "h,j"
    tiles = (n + width - 1) // width
    domain = f"0<=c<{tiles} and 0<=s<{bk} and 0<=l<{width}"
    coords, inner = "c,s,l", "s"
    if block_k is not None:
        axes += ("tile_k",)
        coords, inner = "c,s,l,q", f"{bk}q+s"
        domain += f" and 0<=q<{(k + bk - 1) // bk}"
    _expect(
        _access(entry, fill, "panel", fill.assignee, axes),
        isl.Map(f"{{[{coords}] -> [s,l] : {domain}}}"),
        "panel fill",
    )
    _expect(
        _access(
            entry, fill, "B", fill.expression.then, axes, fill.expression.condition
        ),
        isl.Map(
            f"{{[{coords}] -> [{src}] : {domain} and j={width}c+l and j<{n} "
            f"and h={inner} and h<{k}}}"
        ),
        "B panel source",
    )


def check_cpu(
    m: int,
    n: int,
    k: int,
    *,
    rows: int,
    width: int,
    vectors: int = 1,
    pack: bool = False,
    block_k: int | None = None,
    contract: bool = False,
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
            vectors=vectors,
            pack=pack,
            block_k=block_k,
            contract=contract,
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
    if type(vectors) is not int or vectors not in (1, 2, 4):
        raise ValueError("vectors must be 1, 2 or 4")
    if vectors > 1 and not pack:
        raise ValueError("multiple vectors require pack=True")
    cols = width * vectors
    if type(pack) is not bool or pack != ("panel" in entry.temporary_variables):
        raise ValueError("packing request disagrees with the kernel")
    axes = ("tile_c", "tile_r")
    coords, bounds = "c,r", ""
    if block_k is not None:
        if type(block_k) is not int or block_k < 1 or not pack:
            raise ValueError("block_k requires a positive size and pack=True")
        block_k = min(k, block_k)
        axes += ("tile_k",)
        coords = "c,r,q"
        bounds = f" and 0<=q<{(k + block_k - 1) // block_k}"
        if "tile_k" not in entry.inames or entry.inames["tile_k"].tags:
            raise ValueError("expected a sequential tile_k loop")
    _unconditional(entry, "accumulate", set(axes))
    # Each valid (i,j) has unique quotients (r,c) and residues (x,y).
    # Match the actual guard and destination for each accumulator residue.
    slots = {f"out_{x}_{y}": (x, y) for x in range(rows) for y in range(cols)}
    for insn in _stores(entry):
        slot = slots.pop(str(insn.expression), None)
        if slot is None:
            raise ValueError(f"duplicate or unexpected output slot {insn.expression}")
        x, y = slot
        _expect(
            _access(entry, insn, "C", insn.assignee, axes),
            isl.Map(
                f"{{[{coords}] -> [i,j] : i={rows}r+{x} and j={cols}c+{y} "
                f"and 0<=i<{m} and 0<=j<{n}{bounds}}}"
            ),
            f"C slot {insn.expression}",
        )
    if slots:
        raise ValueError(f"missing C store for {next(iter(slots))}")
    facts = ("guarded CPU stores cover each C cell once",)
    if block_k is not None:
        facts = ("guarded CPU stores cover each C cell once per K block",)
    if pack:
        _panel(entry, n, k, cols, transpose_b, block_k)
        facts += ("panel fill matches B and zero-pads the tail",)
    return facts


_WARP_AXES = ("block", "tid", "step")


def _staged_a(entry, load, expected):
    """Check the single writer warp and the two block-wide barrier edges."""
    panel = entry.temporary_variables.get("panel")
    if (
        panel is None
        or panel.shape != (32,)
        or panel.address_space != lp.AddressSpace.LOCAL
        or entry.writer_map().get("panel") != {"fill_a"}
    ):
        raise ValueError("expected a single shared A panel producer")
    insns = entry.id_to_insn
    for name in ("ready_a", "release_a"):
        barrier = insns.get(name)
        if (
            not isinstance(barrier, lp.BarrierInstruction)
            or barrier.synchronization_kind != "local"
            or barrier.mem_kind != "local"
            or barrier.predicates
            or barrier.within_inames != set(_WARP_AXES)
        ):
            raise ValueError(f"expected unconditional local barrier {name}")
    chain = ("fill_a", "ready_a", "load_a", "mma", "release_a")
    for before, after in zip(chain, chain[1:], strict=False):
        if before not in insns[after].depends_on:
            raise ValueError(f"{after} must depend on {before}")

    # Restrict producers to warp zero and match every consumer's lane to
    # the corresponding slot at this same block and K step.
    fill = insns["fill_a"]
    producer = expected.intersect_domain(isl.Set("{[b,t,s]: t<32}"))
    _expect(
        _access(entry, fill, "A", fill.expression, _WARP_AXES),
        producer,
        "A panel source",
    )
    slot = isl.Map("{[b,t,s] -> [t%32]}")
    _expect(
        _access(entry, fill, "panel", fill.assignee, _WARP_AXES),
        slot.intersect_domain(producer.domain()),
        "A panel fill",
    )
    _expect(
        _access(entry, load, "panel", load.expression, _WARP_AXES),
        slot.intersect_domain(expected.domain()),
        "A panel read",
    )


def check_cuda(
    m: int,
    n: int,
    k: int,
    *,
    warps: int = 1,
    stage_a: bool = False,
    transpose_a: bool = False,
    transpose_b: bool = False,
    unit: lp.TranslationUnit | None = None,
) -> tuple[str, ...]:
    """Check actual A/B fragments for all K slices and both output registers."""
    from .cuda import gemm, launch

    if unit is None:
        unit = gemm(
            m,
            n,
            k,
            warps=warps,
            stage_a=stage_a,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
        )
    grid, threads = launch(m, n, warps=warps)
    if type(k) is not int or k < 1 or k % 4:
        raise ValueError("k must be a positive multiple of 4")
    entry = _entry(unit, m, n, k, transpose_a, transpose_b)
    if type(stage_a) is not bool or stage_a != ("panel" in entry.temporary_variables):
        raise ValueError("A staging request disagrees with the kernel")
    _unconditional(entry, "mma", set(_WARP_AXES))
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
        expected = isl.Map(f"{{[b,t,s] -> [{indices}] : {steps} and {layout}}}")
        if array == "A" and stage_a:
            _staged_a(entry, insn, expected)
        else:
            _expect(
                _access(entry, insn, array, insn.expression, _WARP_AXES),
                expected,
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
    facts = (
        "A and B fragments match all K slices",
        "warp stores cover each C cell once",
    )
    if stage_a:
        facts += ("warp zero fills A with ready and release barrier dependencies",)
    return facts
