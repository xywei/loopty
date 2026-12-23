"""FP64 row sums on one full CUDA warp per row."""

from __future__ import annotations

from dataclasses import dataclass, field

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as p
from loopy.kernel.data import GroupInameTag, LocalInameTag
from loopy.library.reduction import SumReductionOperation

from loopty.verify.named import as_isl

from .coverage import _access, _expect, _unconditional


@dataclass(frozen=True)
class WarpSum:
    """Sum dense FP64 rows using a warp shuffle tree.

    Each lane adds columns 32 apart before exchanging partials. Pass
    allow_reassociation=True only if this order and adding +0 to pad the
    last group of 32 are permitted by your floating-point contract.
    """

    rows: int
    cols: int
    allow_reassociation: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.rows, self.cols)):
            raise ValueError("rows and cols must be positive integers")
        if self.rows >= 2**31 or self.rows * self.cols * 8 >= 2**64:
            raise ValueError("shape exceeds the CUDA grid or address limit")
        if type(self.allow_reassociation) is not bool:
            raise ValueError("allow_reassociation must be boolean")

    def build(self) -> WarpKernel:
        """Lower to CUDA and check the logical warp and memory layout."""
        if not self.allow_reassociation:
            raise ValueError(
                "warp sums reorder additions. "
                "Set allow_reassociation=True to permit this"
            )
        unit = _unit(self.rows, self.cols)
        return WarpKernel(self, unit, (self.rows, 32), self.check(unit))

    def check(self, unit: lp.TranslationUnit) -> tuple[str, ...]:
        """Replay structural checks before lowering, excluding arithmetic proofs."""
        entry = unit.default_entrypoint
        axes = ("row", "lane", "step")
        if [(a.name, a.shape, a.dtype.numpy_dtype) for a in entry.args] != [
            ("A", (self.rows, self.cols), np.float64),
            ("out", (self.rows,), np.float64),
        ]:
            raise ValueError("expected the requested FP64 input and output shapes")
        if {n: x.tags for n, x in entry.inames.items()} != {
            "row": {GroupInameTag(0)},
            "lane": {LocalInameTag(0)},
            "step": set(),
        }:
            raise ValueError("expected one block per row and local lane axis")
        domain = as_isl(entry.get_inames_domain(frozenset(axes)))
        if isinstance(domain, isl.BasicSet):
            domain = domain.to_set()
        names = ",".join(domain.get_var_names(isl.dim_type.set))
        expected = isl.Set(
            f"{{[{names}]: 0<=row<{self.rows} and 0<=lane<32 "
            f"and 0<=step<{(self.cols + 31) // 32}}}"
        )
        if not domain.is_equal(expected):
            raise ValueError("expected full 32-lane warps across all steps")

        for delta in (32, 16, 8, 4, 2, 1):
            value = entry.temporary_variables.get(f"v{delta}")
            if (
                value is None
                or value.address_space != lp.AddressSpace.PRIVATE
                or value.shape != ()
                or value.dtype.numpy_dtype != np.float64
            ):
                raise ValueError("each lane needs private FP64 accumulators")

        insns = entry.id_to_insn
        partial = insns.get("partial")
        if not (
            isinstance(partial, lp.Assignment)
            and not partial.predicates
            and partial.within_inames == {"row", "lane"}
            and str(partial.assignee) == "v32"
            and isinstance(partial.expression, lp.Reduction)
            and isinstance(partial.expression.operation, SumReductionOperation)
            and partial.expression.inames == ("step",)
        ):
            raise ValueError("expected one unconditional per-lane sum")
        term = partial.expression.expr
        if not isinstance(term, p.If) or term.else_ != 0:
            raise ValueError("the partial sum needs a zero-padded tail")
        # Include the reduction binder when inspecting the summand's reads.
        read = partial.copy(within_inames=frozenset(axes))
        _expect(
            _access(entry, read, "A", term.then, axes, term.condition),
            isl.Map(
                f"{{[r,l,s]->[r,c]: 0<=r<{self.rows} and 0<=l<32 "
                f"and c=32s+l and 0<=c<{self.cols}}}"
            ),
            "warp input",
        )
        prev = "partial"
        for delta in (16, 8, 4, 2, 1):
            name = f"shuffle{delta}"
            _unconditional(entry, name, {"row", "lane"})
            step = insns[name]
            if (
                step.depends_on != {prev}
                or step.code != _shuffle(delta)
                or step.read_variables != {f"v{2 * delta}"}
                or set(step.assignee_var_names()) != {f"v{delta}"}
            ):
                raise ValueError(f"{name} breaks the full-mask shuffle tree")
            prev = name
        store = insns.get("store")
        if not (
            len(insns) == 7
            and isinstance(store, lp.Assignment)
            and store.depends_on == {prev}
            and str(store.expression) == "v1"
        ):
            raise ValueError("expected a single store of the final warp sum")
        _expect(
            _access(entry, store, "out", store.assignee, ("row", "lane")),
            isl.Map(f"{{[r,0]->[r]: 0<=r<{self.rows}}}"),
            "warp leader",
        )
        return (
            "every input is read once with zero padding",
            "all lanes participate in five full-mask shuffles",
            "lane zero alone stores each row",
        )


@dataclass(frozen=True)
class WarpKernel:
    """Launch warp_sum(A, out) on disjoint dense FP64 arrays [rows,cols] and [rows]."""

    problem: WarpSum
    unit: lp.TranslationUnit = field(repr=False)
    launch: tuple[int, int]
    checks: tuple[str, ...]

    shared_bytes = 0

    @property
    def entrypoint(self) -> str:
        return self.unit.default_entrypoint.name

    def prepare(self, a, *, out=None):
        """Bind dense CuPy arrays once on the active device."""
        from .runtime import _cuda_call, _cupy, _destination

        xp = _cupy()
        rows, cols = self.problem.rows, self.problem.cols
        out = _destination(xp, (("A", a, (rows, cols)),), ("out", out, (rows,)))
        return _cuda_call(xp, self, (a, out))

    def run(self, a, *, out=None):
        """Enqueue a row sum, returning the result on the current stream."""
        return self.prepare(a, out=out)()

    def source(self) -> str:
        """Return CUDA source. The launch tuple gives grid_x and block_x."""
        return lp.generate_code_v2(self.unit).device_code()


def _shuffle(delta):
    src = f"v{2 * delta}"
    return f"v{delta} = {src} + __shfl_down_sync(0xffffffffu, {src}, {delta});"


def _unit(rows, cols):
    insns = [
        f"v32 = sum(step, A[row,32*step+lane] if 32*step+lane < {cols} else 0.0) "
        "{id=partial,inames=row:lane}"
    ]
    args = [
        lp.GlobalArg("A", np.float64, shape=(rows, cols), order="C"),
        lp.GlobalArg("out", np.float64, shape=(rows,), order="C"),
    ]
    for delta in (32, 16, 8, 4, 2, 1):
        name = f"v{delta}"
        args.append(
            lp.TemporaryVariable(
                name, np.float64, shape=(), address_space=lp.AddressSpace.PRIVATE
            )
        )
        if delta < 32:
            src = f"v{2 * delta}"
            insns.append(
                lp.CInstruction(
                    (),
                    _shuffle(delta),
                    read_variables=frozenset([src]),
                    assignees=(name,),
                    within_inames=frozenset(["row", "lane"]),
                    id=f"shuffle{delta}",
                )
            )
    insns.append("out[row] = v1 {id=store,if=lane==0,inames=row:lane}")
    steps = (cols + 31) // 32
    unit = lp.make_kernel(
        f"{{[row,lane,step]:0<=row<{rows} and 0<=lane<32 and 0<=step<{steps}}}",
        insns,
        args,
        target=lp.CudaTarget(),
        index_dtype=np.int64,
        # Loopy's race warning misses the predicate. check() verifies the
        # store domain has exactly one writer at lane zero for each row.
        silenced_warnings=["write_race(store)"],
        name="warp_sum",
        lang_version=(2018, 2),
    )
    return lp.tag_inames(unit, {"row": "g.0", "lane": "l.0"})
