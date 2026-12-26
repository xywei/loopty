"""FP64 CUDA lowering pieces for complete tiles of a partitioned sum."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import islpy as isl

from loopty.schedule.recipes._common import check_name
from loopty.schedule.recipes.fragments import _Fragment, _Split

if TYPE_CHECKING:
    from loopty.pipeline.execution import ExecutionPlan

__all__ = ["WarpSum", "address", "exchange"]


def _indices(layout: _Fragment):
    domain = layout.accesses.source
    count = domain.dim(isl.dim_type.set)
    if count != 4 or len(layout.shape) != 2:
        raise ValueError("repeat the fragment on a two-dimensional grid")
    param = isl.dim_type.param
    builder = isl.AstBuild.from_context(
        domain.move_dims(param, 0, isl.dim_type.set, 0, count)
    )
    row, col = (
        builder.expr_from_pw_aff(
            e.move_dims(param, 0, isl.dim_type.in_, 0, count)
        ).to_C_str()
        for e in layout.indices
    )
    for var in domain.get_var_names(isl.dim_type.set):
        row, col = row.replace(var, f"({var})"), col.replace(var, f"({var})")
    return f"({row})", f"({col})"


def address(name: str, layout: _Fragment) -> str:
    """Emit a CUDA macro for a 2D fragment in a row-major array of pitch N."""
    row, col = _indices(layout)
    return (
        f"#define {name}(base_i,base_j,lane,slot,tile0,tile1) "
        f"(((base_i)+{row})*N+(base_j)+{col})"
    )


def exchange(name: str, readers: tuple[tuple[int, ...], ...]) -> ExecutionPlan:
    """One publication per warp, then a block barrier and the named reads."""
    from loopty.pipeline.effects import Event, barrier
    from loopty.pipeline.execution import ExecutionPlan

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
    """Lower a split sum whose warps accumulate pairs of adjacent FP64 values."""

    split: _Split
    output: _Fragment

    def __post_init__(self):
        d, layout = self.split, self.output
        if d.parts * d.chunk * d.rounds != d.extent or not 1 <= d.parts <= 32:
            raise ValueError("expected complete chunks on one to 32 warps")
        dom = layout.accesses.source
        if len(layout.shape) != 2 or dom.dim(isl.dim_type.set) != 4:
            raise ValueError("expected a 2D output repeated on a 2D grid")
        lanes, slots, _, _ = self.extents
        if lanes != 32 or slots % 2 or not layout.accesses.bijective:
            raise ValueError("need 32 lanes with unique ownership of paired slots")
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
        from loopty.pipeline.execution import ExecutionPlan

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
        """Bind a register instruction to the input and output fragment maps."""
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
            expr = check_name(load(*coords), "expected a CUDA load expression")
            code.extend(
                (
                    f"                double src{n}[{count}];",
                    "                #pragma unroll",
                    f"                for (int slot=0;slot<{count};++slot)",
                    f"                    src{n}[slot]={expr};",
                )
            )
            args.append(tuple(f"src{n}[{r}]" for r in range(count)))
        statement = check_name(update(*args), "expected a CUDA update statement")
        code.extend((statement, "            }", "        }"))
        return self.emit("\n".join(code))

    def emit(self, update: str):
        """Accumulate and store to C at tile origin (i,j) in the caller."""
        self.handoff().check().require()
        location = (
            "const int warp=0; int lane=threadIdx.x%32;"
            if self.split.parts == 1
            else "unsigned warp=threadIdx.x/32, lane=threadIdx.x%32;"
        )
        start = (
            location
            + "\n    double acc[H][W][SLOTS] = {};\n"
            "    #pragma unroll\n"
            "    for(int z=0;z<ROUNDS;z++) {\n"
            "        int k=warp*PART_STRIDE + z*STEP;\n"
            + update
            + "\n    }\n"
        )
        if self.split.parts == 1:
            return (
                start
                + "\n    #pragma unroll\n"
                "    for(int x=0;x<H;x++)\n"
                "        for(int y=0;y<W;y++)\n"
                "            for(int r=0;r<SLOTS;r++)\n"
                "                C[OUT(i,j,lane,r,x,y)] = acc[x][y][r];\n"
            )
        return (
            start
            + "\n    __shared__ double sums[H][W][SLOTS][P][32];\n"
            "    #pragma unroll\n"
            "    for(int x=0;x<H;x++)\n"
            "        for(int y=0;y<W;y++)\n"
            "            for(int r=0;r<SLOTS;r++)\n"
            "                sums[x][y][r][warp][lane]=acc[x][y][r];\n"
            "    __syncthreads();\n"
            "    constexpr int pairs=SLOTS/2;\n"
            "    for(unsigned pair=warp;pair<H*W*pairs;pair+=P) {\n"
            "        int x=pair/(pairs*W), y=(pair/pairs)%W, r=(pair%pairs)*2;\n"
            "        double left=0, right=0;\n"
            "        #pragma unroll\n"
            "        for(int w=0;w<P;w++) {\n"
            "            left+=sums[x][y][r][w][lane];\n"
            "            right+=sums[x][y][r+1][w][lane];\n"
            "        }\n"
            "        unsigned pos=OUT(i,j,lane,r,x,y);\n"
            "        *reinterpret_cast<double2 *>(C+pos)=make_double2(left,right);\n"
            "    }\n"
        )
