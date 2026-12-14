"""FP64 CUDA lowering pieces for complete tiles of a partitioned sum.

A target recipe supplies the per-chunk operation. Its inputs are the first
term k and the lane id, and it updates acc[tile0][tile1][slot]. The output
is a dense, row-major rectangle. No particular arithmetic instruction is
assumed. Source snippets and their operand semantics are trusted inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import islpy as isl

from loopty.effects import Event, barrier
from loopty.execution import ExecutionPlan
from loopty.stdlib.fragments import _Fragment, _Split

__all__ = ["WarpSum", "address", "exchange"]


def _indices(layout: _Fragment):
    domain = layout.accesses.source
    count = domain.dim(isl.dim_type.set)
    if count != 4 or len(layout.shape) != 2:
        raise ValueError("repeat the fragment on a two-dimensional grid")
    param = isl.dim_type.param
    context = domain.move_dims(param, 0, isl.dim_type.set, 0, count)
    builder = isl.AstBuild.from_context(context)
    row, col = (
        builder.expr_from_pw_aff(
            e.move_dims(param, 0, isl.dim_type.in_, 0, count)
        ).to_C_str()
        for e in layout.indices
    )
    # Parenthesize arguments, including expressions substituted into isl's
    # output. Only the index expressions, never the CUDA source, come from isl.
    for variable in domain.get_var_names(isl.dim_type.set):
        row = row.replace(variable, f"({variable})")
        col = col.replace(variable, f"({variable})")
    return f"({row})", f"({col})"


def address(name: str, layout: _Fragment) -> str:
    """Emit a CUDA macro for a 2D fragment in a row-major array of pitch N."""
    row, col = _indices(layout)
    return (
        f"#define {name}(base_i,base_j,lane,slot,tile0,tile1) "
        f"(((base_i)+{row})*N+(base_j)+{col})"
    )


def exchange(name: str, readers: tuple[tuple[int, ...], ...]) -> ExecutionPlan:
    """One publication per warp, then a block barrier and the named reads.

    readers[w] gives the indices of the publications consumed by warp w.
    Each publication is a distinct region. A region can have many readers.
    """
    if not 1 <= len(readers) <= 32:
        raise ValueError("a block needs one to 32 whole warps")
    warps = tuple(f"warp{i}" for i in range(len(readers)))
    slots = tuple(f"{name}/{w}" for w in warps)
    stores, loads = [], []
    for i, w in enumerate(warps):
        if any(type(j) is not int or not 0 <= j < len(warps) for j in readers[i]):
            raise ValueError("reader outside the block")
        stores.append(Event(f"{name}/publish/{w}", w, writes=(slots[i],)))
        loads.append(
            Event(f"{name}/use/{w}", w, reads=tuple(slots[j] for j in readers[i]))
        )
    return ExecutionPlan(
        tuple(stores + loads),
        barrier(stores, loads, participants=warps, resources=slots),
    )


@dataclass(frozen=True)
class WarpSum:
    """Lower a split sum whose warps accumulate pairs of adjacent FP64 values.

    Each warp owns one part of the reduction. Each lane computes an even
    number of sums per instruction tile. One or more warps complete the
    addition in part order after a checked handoff. The CUDA caller supplies
    a 16-byte aligned output base at an even column and an even pitch.
    """

    split: _Split
    output: _Fragment

    def __post_init__(self):
        d = self.split
        if d.parts * d.chunk * d.rounds != d.extent or not 1 <= d.parts <= 32:
            raise ValueError("expected complete chunks on one to 32 warps")
        layout = self.output
        dom = layout.accesses.source
        if len(layout.shape) != 2 or dom.dim(isl.dim_type.set) != 4:
            raise ValueError("expected a 2D output repeated on a 2D grid")
        lanes, slots, _, _ = self.extents
        if lanes != 32 or slots % 2 or not layout.accesses.bijective:
            raise ValueError("need 32 lanes with unique ownership of paired slots")
        # Transport the consecutive-register relation through the checked
        # layout. Each resulting pair must fit a single aligned double2.
        pairs = isl.Map("{ [l,s,x,y] -> [l,s+1,x,y] : s%2 = 0 }")
        adjacent = isl.Map("{ [i,j] -> [i,j+1] : j%2 = 0 }")
        m = layout.accesses.relation
        if not pairs.apply_domain(m).apply_range(m).is_subset(adjacent):
            raise ValueError("paired stores need adjacent columns at even offsets")
        if self.scratch_bytes > 48 * 1024:
            raise ValueError("static shared allocation exceeds 48 KiB")

    @property
    def extents(self):
        dom = self.output.accesses.source
        return tuple(dom.dim_max_val(i).to_python() + 1 for i in range(4))

    @property
    def threads(self):
        return 32 * self.split.parts

    @property
    def scratch_bytes(self):
        rows, cols = self.output.shape
        return 0 if self.split.parts == 1 else rows * cols * self.split.parts * 8

    @property
    def pairs(self):
        _, slots, h, w = self.extents
        return h * w * (slots // 2)

    def stores(self, warp: int, lane: int):
        """Coordinates stored by a lane after the final addition, in pairs."""
        if not 0 <= warp < self.split.parts or not 0 <= lane < 32:
            raise ValueError("outside the contributing warps")
        _, slots, _, w = self.extents
        for pair in range(warp, self.pairs, self.split.parts):
            tile, r = divmod(pair, slots // 2)
            x, y = divmod(tile, w)
            yield tuple(self.output.at(lane, 2 * r + t, x, y) for t in range(2))

    def handoff(self):
        """All contributing warps publish. Only warps owning pairs read."""
        p = self.split.parts
        if p == 1:
            return ExecutionPlan(())
        all_parts = tuple(range(p))
        return exchange(
            "sums", tuple(all_parts if i < self.pairs else () for i in all_parts)
        )

    def header(self):
        """Definitions for a target recipe. Supply N separately."""
        d = self.split
        _, slots, h, w = self.extents
        return "\n".join(
            (
                f"#define P {d.parts}",
                f"#define PART_STRIDE {d.part_stride}",
                f"#define STEP {d.step}",
                f"#define ROUNDS {d.rounds}",
                f"#define H {h}",
                f"#define W {w}",
                f"#define SLOTS {slots}",
                address("OUT", self.output),
            )
        )

    def emit_registers(
        self,
        *inputs: tuple[_Fragment, Callable[[str, str], str]],
        update: Callable[..., str],
    ) -> str:
        """Bind a register instruction to the input and output fragment maps.

        Each input pairs a 2D repeated fragment with a function from two
        relative CUDA coordinate expressions to a load expression. All
        operands must use the same lanes and instruction grid. The target
        receives tuples of register names, accumulator first, and returns
        a statement updating the accumulator in place. As with emit(), its
        arithmetic, load bounds and agreement with the ISA are trusted.
        """
        lanes, slots, h, w = self.extents
        if not inputs:
            raise ValueError("supply at least one input fragment")
        code = [
            "        #pragma unroll",
            "        for (int tile0=0;tile0<H;++tile0) {",
            "            #pragma unroll",
            "            for (int tile1=0;tile1<W;++tile1) {",
        ]
        args = [tuple(f"acc[tile0][tile1][{r}]" for r in range(slots))]
        for n, (operand, load) in enumerate(inputs):
            coords = _indices(operand)
            domain = operand.accesses.source
            workers, count, x, y = (
                domain.dim_max_val(i).to_python() + 1 for i in range(4)
            )
            if (workers, x, y) != (lanes, h, w):
                raise ValueError("input lanes and grid must match the output")
            expr = load(*coords)
            if not isinstance(expr, str) or not expr.strip():
                raise ValueError("expected a CUDA load expression")
            code.extend(
                (
                    f"                double src{n}[{count}];",
                    "                #pragma unroll",
                    f"                for (int slot=0;slot<{count};++slot)",
                    f"                    src{n}[slot]={expr};",
                )
            )
            args.append(tuple(f"src{n}[{r}]" for r in range(count)))
        statement = update(*args)
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("expected a CUDA update statement")
        code.extend((statement, "            }", "        }"))
        return self.emit("\n".join(code))

    def emit(self, update: str):
        """Accumulate and store to C at tile origin (i,j) in the caller.

        The trusted update must run on every lane, preserve control flow,
        consume exactly one chunk starting at k, and add to each slot of
        acc. Use self.threads per block, or for a single part call one
        independent instance per warp on disjoint output tiles.
        """
        self.handoff().check().require()
        # All warps visit the same number of chunks. Lane, slot and the
        # instruction grid indices are those of the fragment maps.
        # A one-part sum is warp-local. A larger fused launch may run
        # independent copies of it, so its *part* number is always zero.
        location = (
            "const int warp=0; int lane=threadIdx.x%32;"
            if self.split.parts == 1
            else "unsigned warp=threadIdx.x/32, lane=threadIdx.x%32;"
        )
        start = (
            location
            + """
    double acc[H][W][SLOTS] = {};
    #pragma unroll
    for(int z=0;z<ROUNDS;z++) {
        int k=warp*PART_STRIDE + z*STEP;
"""
            + update
            + "\n    }\n"
        )
        if self.split.parts == 1:
            return (
                start
                + """
    #pragma unroll
    for(int x=0;x<H;x++)
        for(int y=0;y<W;y++)
            for(int r=0;r<SLOTS;r++)
                C[OUT(i,j,lane,r,x,y)] = acc[x][y][r];
"""
            )
        # Store each register plane contiguously across lanes. The final
        # reduction assigns a pair numbered t to warp t % P. Unflatten t
        # in the order tile row, tile column, register pair.
        return (
            start
            + """
    __shared__ double sums[H][W][SLOTS][P][32];
    #pragma unroll
    for(int x=0;x<H;x++)
        for(int y=0;y<W;y++)
            for(int r=0;r<SLOTS;r++)
                sums[x][y][r][warp][lane]=acc[x][y][r];
    __syncthreads();
    constexpr int pairs=SLOTS/2;
    for(unsigned pair=warp;pair<H*W*pairs;pair+=P) {
        int x=pair/(pairs*W), y=(pair/pairs)%W, r=(pair%pairs)*2;
        double left=0, right=0;
        #pragma unroll
        for(int w=0;w<P;w++) {
            left+=sums[x][y][r][w][lane];
            right+=sums[x][y][r+1][w][lane];
        }
        unsigned pos=OUT(i,j,lane,r,x,y);
        *reinterpret_cast<double2 *>(C+pos)=make_double2(left,right);
    }
"""
        )
