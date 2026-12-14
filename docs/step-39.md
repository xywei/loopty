# Step 39 · Resume a simulation

[All walkthroughs](showcases.md) · [Previous · Stream a recording from disk](step-38.md) · [Next · Tune a lab workload](step-40.md)

A simulation runs on a spare laptop that might go to sleep. How much
work would you lose if it disconnected just after step 6 of 10?

Run `python step_39.py` with a C compiler. It uses two successive
processes on one computer. With [a configured worker](step-25.md),
use `python step_39.py --ssh lab` instead. The program deliberately
discards one connection to reproduce a lost reply. Both attempts use
the same script.

## What a checkpoint contains

A drop of dye spreads through nine compartments. At each step, an
interior compartment keeps half its dye and receives a quarter of
each neighbor's dye. The ends drain away. Knowing all nine amounts at
step 4 is enough to calculate step 5.

Every four steps the coordinator requests the whole row from its
[resident worker](step-27.md). It saves the completed step number
and the row together in one file, called a checkpoint.

```text
Coordinator     save 0            save 4             save 8      save 10
                   │                 ↑ │                 ↑           ↑
First session      └→ 1 → 2 → 3 → 4 ┘ │  5 → 6   lost   │           │
New session                            └→ 5 → 6 → 7 → 8 ┘   9 → 10 ┘
```

The first process may have finished steps 5 and 6. The coordinator
has only published step 4. It creates a new session, uploads the row
for step 4 and repeats those two updates. A handle from the old session
cannot be reused.

## Try saving a row

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from examples.steps.step_39 import snapshot, start

initial = start()
with TemporaryDirectory() as folder:
    saved = snapshot(Path(folder) / "dye", initial)
    saved.save(0, initial)
    step, restored = saved.restore(like=initial)
    assert step == 0 and (restored == initial).all()
```

The example binds the file to a digest of the script and initial
values. The checker verifies the key, dtype, shape, payload size and
checksum before returning the row. A replacement is written to a
temporary file in the same directory, then published with an atomic
rename. Use a trusted local directory, a single writer and a filesystem
that supports atomic replacement.

## Why replay works

Follow compartment 4 through one update. It reads only the previous
row and writes a different array, so neighboring writes can proceed in
groups of four.

<div id="trace"></div>

Restore an identical row and the deterministic update gives the same
next row. Repeat that argument through the remaining steps. In this
example every value is a small integer divided by a power of two, so
all ten steps fit exactly in double precision. The script checks the
final row against an uninterrupted NumPy computation.

A longer or more complicated simulation may have additional state.
Include every parameter that affects replay in the checkpoint key,
and save any random generator state needed to continue. For reductions
whose order matters, see [Step 31](step-31.md). Publishing a checkpoint
does not make external side effects safe to repeat. This example handles
one worker loss while the coordinator and its files survive.
