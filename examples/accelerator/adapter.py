"""A two-slot DMA simulator for one Loopty kernel. No device driver required."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty import pipeline as pl
from loopty.pipeline.transfers import Space, Transfer, transfers

LANES = 8
SLOTS = 2
DTYPE = np.dtype(np.float64)


@kernel
def square(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        y[i] = x[i] * x[i]


def slot(tile):
    return tile % SLOTS


def full(tile):
    return tile // SLOTS % 2


def empty(tile):
    return (tile // SLOTS + 1) % 2


def protocol() -> pl.Protocol:
    """The same slot and generation bits used by the simulated instructions."""
    return pl.Protocol(
        "tile",
        "tiles",
        (pl.buffer("x", bytes=LANES * DTYPE.itemsize, stages=SLOTS),),
        producer=(pl.acquire("x", stage=slot, phase=empty), pl.copy("x", stage=slot)),
        consumer=(
            pl.wait("x", stage=slot, phase=full),
            pl.read("x"),
            pl.retire("x"),
            pl.release("x", stage=slot),
        ),
        warpgroups=1,
        threads=LANES,
    )


@dataclass(frozen=True)
class Instruction:
    opcode: str
    tile: int
    reads: tuple[int, ...] = ()
    writes: tuple[int, ...] = ()


@dataclass(frozen=True)
class Program:
    size: int
    code: tuple[Instruction, ...]
    report: pl.PipelineReport
    # The two storage edges per logical tile, before instruction scheduling.
    moves: tuple[tuple[Transfer, Transfer], ...] = field(
        default=(), repr=False, compare=False
    )

    @property
    def tiles(self):
        return (self.size + LANES - 1) // LANES


def swap_pairs(lane: int) -> int:
    return lane ^ 1


def lower(size: int, *, layout: Callable[[int], int] = swap_pairs) -> Program:
    """Lower square for a fixed input length. The host pads the final DMA burst."""
    if type(size) is not int or size < 0:
        raise ValueError("expected a nonnegative vector size")
    report = pl.require(protocol())
    count = (size + LANES - 1) // LANES
    if not count:
        return Program(0, (), report)
    s = Schedule(square)
    plan = s.storage(s.part(square.y.read(square.x), over=square.i))
    dram = plan.stage(name="input", memory=Space("dram", "device", count * LANES))
    sram = plan.stage(
        name="cache",
        memory=Space("sram", "cluster", SLOTS * LANES),
        at=(square.i,),
        source=dram,
        placement=lambda i: (i // LANES % SLOTS, i % LANES),
    )
    rf = plan.stage(
        name="vector", memory=Space("registers", "group", LANES), source=sram
    )
    layouts = {
        dram: lambda i: i,
        sram: lambda bank, lane: bank * LANES + layout(lane),
        rf: lambda i: (i + 1) % LANES,
    }
    code = []
    moves = []
    previous = ()
    for t in range(count):
        cells = [(t * LANES + lane,) for lane in range(LANES)]
        dma, load = transfers(plan, cells, layouts=layouts)
        moves.append((dma, load))
        # An injective layout can still reach into another live tile's bank.
        if any(offset // LANES != slot(t) for offset in dma.writes):
            raise ValueError("DMA crosses the selected bank")
        code.append(Instruction("dma", t, dma.reads, dma.writes))
        code.extend(previous)
        previous = (
            Instruction("wait", t),
            Instruction("load_release", t, load.reads, load.writes),
            Instruction("square_store", t, load.writes, dma.reads),
        )
    code.extend(previous)
    return Program(size, tuple(code), report, tuple(moves))


def execute(program: Program, x: np.ndarray) -> np.ndarray:
    """Simulate completion at wait, keeping prefetched copies in flight."""
    if x.dtype != DTYPE or x.shape != (program.size,):
        raise ValueError("expected the compiled length and FP64 vector type")
    dram = np.pad(x, (0, program.tiles * LANES - program.size))
    out = np.empty_like(dram)
    sram = np.empty(SLOTS * LANES, dtype=DTYPE)
    rf = np.empty(LANES, dtype=DTYPE)
    available = [1] * SLOTS
    pending = {}
    ready = None
    register_order = None
    producer = consumer = 0
    for op in program.code:
        t = op.tile
        if type(t) is not int or not 0 <= t < program.tiles:
            raise ValueError("invalid tile number")
        if any(type(i) is not int for i in (*op.reads, *op.writes)):
            raise ValueError("addresses must be integer element offsets")
        bank = slot(t)
        burst = tuple(range(t * LANES, (t + 1) * LANES))
        if op.opcode == "dma":
            if t != producer or bank in pending or available[bank] != empty(t):
                raise ValueError("DMA issued out of order or before release")
            if op.reads != burst or sorted(op.writes) != list(
                range(bank * LANES, (bank + 1) * LANES)
            ):
                raise ValueError("DMA requires an aligned burst into one full bank")
            pending[bank] = op
            producer += 1
            continue
        if t != consumer:
            raise ValueError("out-of-order consumer")
        if op.opcode == "wait":
            if op.reads or op.writes:
                raise ValueError("wait takes only a tile number")
            dma = pending.get(bank)
            if ready is not None or dma is None or dma.tile != t:
                raise ValueError("wait requires a pending copy of this tile")
            sram[list(dma.writes)] = dram[list(dma.reads)]
            ready = full(t)
        elif op.opcode == "load_release":
            if ready != full(t):
                raise ValueError("load requires a completed wait")
            if op.reads != pending[bank].writes or sorted(op.writes) != list(
                range(LANES)
            ):
                raise ValueError("load must preserve the DMA lanes and fill the vector")
            rf[list(op.writes)] = sram[list(op.reads)]
            register_order = op.writes
            del pending[bank]
            available[bank] = ready
            ready = None
        elif op.opcode == "square_store":
            if register_order != op.reads or op.writes != burst:
                raise ValueError("store requires a loaded vector in logical lane order")
            out[list(op.writes)] = np.square(rf[list(op.reads)])
            register_order = None
            consumer += 1
        else:
            raise ValueError(f"unknown instruction {op.opcode}")
    if consumer != program.tiles:
        raise ValueError("incomplete program")
    return out[: program.size]


if __name__ == "__main__":
    x = np.arange(19, dtype=DTYPE) - 9
    y = Arr.zeros(x.shape)
    square(Arr.from_numpy(x), y)
    program = lower(len(x))
    print(program.report.ledger())
    for command in program.code:
        print(command)
    np.testing.assert_array_equal(execute(program, x), np.asarray(y))
    print("All 19 values match the kernel")
