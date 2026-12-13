# Simulate a device with two DMA buffers

The [example adapter](../examples/accelerator/adapter.py) runs a single
FP64 computation on a simulated device with eight lanes, two scratchpad
slots and a vector register. Run it in a checkout with
`uv run python -m examples.accelerator.adapter`. No accelerator or device
driver is required.

## From the kernel to instructions

The kernel supplies the reference result.

```python
@kernel
def square(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = x[i] * x[i]
```

The adapter selects the read of `x` in `square.y`, then builds a
[storage plan](hardware.md) from device DRAM through cluster SRAM to
the register file. It uses Loopty's transfer records to generate addresses.
The adapter supplies the instruction for squaring a vector. This example
handles this specific kernel. It does not translate arbitrary arithmetic.

For 19 values, the host pads the input with five zeros to make three
aligned bursts. It discards the extra output lanes after execution.
The adapter issues the second copy before waiting for the first.

| Tile | Input offsets | SRAM slot | When a new copy can use the slot |
| --- | --- | --- | --- |
| 0 | 0–7 | 0 | After loading tile 0 into registers |
| 1 | 8–15 | 1 | After loading tile 1 into registers |
| 2 | 16–23 | 0 | After loading tile 2 into registers |

Inspect the program or replace the SRAM layout with another permutation.

```python
import numpy as np
from examples.accelerator import adapter

x = np.arange(19, dtype=np.float64) - 9
program = adapter.lower(len(x))
linear = adapter.lower(len(x), layout=lambda lane: lane)

print(program.code[0].writes)  # (1, 0, 3, 2, 5, 4, 7, 6)
print(linear.code[0].writes)   # (0, 1, 2, 3, 4, 5, 6, 7)
np.testing.assert_array_equal(
    adapter.execute(program, x), adapter.execute(linear, x)
)
```

## Instruction contracts

Each command carries a tile number. Address operands give one element
offset per lane. The simulator checks the following conditions.

| Instruction | Required state and effect |
| --- | --- |
| `dma` | Acquire the empty slot for this round. Queue a 64-byte aligned burst to a permutation of its eight locations. |
| `wait` | Complete the pending copy for the requested tile and make its bytes visible. |
| `load_release` | Read the completed tile in logical lane order, fill the register vector, then release the slot. |
| `square_store` | Square the loaded values, undo the register permutation and write the corresponding output burst. |

## Scope of the checks

`program.report.ledger()` shows [the pipeline checker’s](../src/loopty/pipeline.py)
results. It checks the abstract producer and consumer for arbitrary tile
counts, including the slot and phase formulas used by the adapter. The
ledger retains the model's assumptions about completion and visibility.
Those assumptions are part of the execution rules for this simulator.

Address checks apply to the tiles of the requested length.
[Tests](../tests/test_adapter.py) compare simulated outputs with the
Python kernel and exercise bad layouts, a wrong phase, premature reuse
and missing waits. This leaves the translation from the model to the
instruction stream covered by tests and runtime checks. The simulator
has no timing model and makes no claim about physical overlap or speed.
