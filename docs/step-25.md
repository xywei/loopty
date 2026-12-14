# Step 25 · Run on another machine

[All walkthroughs](showcases.md) · [Previous · Replay a filter schedule](step-24.md) · [Next · Estimate when to offload](step-26.md)

## Hardware is expensive. Use what you have.

A desktop, a spare laptop and a lab workstation can share work. One
machine coordinates the others. It needs SSH access to each worker.
The workers never need to log in to one another.

```text
                 Coordinator
                /           \
             SSH             SSH
              /               \
        Lab machine        Home laptop
        native code        native code
```

Start with one thermometer and one worker. Run `python step_25.py`
in a [development checkout](setup.md) with a C compiler. Without an
SSH alias, the worker runs in a separate process on your own machine.
It receives two sets of Celsius readings and replies in Fahrenheit.

```text
  Celsius      -40      0     20     37    100
  Fahrenheit   -40     32     68   98.6    212
```

## What goes over the connection?

```python
import numpy as np
from examples.steps import step_25
from loopty.stdlib.workers import Worker

with Worker(step_25.__file__).connect() as w:
    print(w.machine)
    print(w.call("degrees", np.array([0., 100.])))
    assert w.sent_bytes == w.received_bytes == 16
```

An operation name selects a function in the worker's own script.
The two numbers occupy 16 bytes in each direction, excluding headers and
SSH framing. The process stays alive for more calls inside the `with`
block. Only trusted, preinstalled operations can run.

The worker groups four readings together. Follow the fifth reading at
`i=4`. It is the only member of the last group. A shorter final group
still produces exactly one output for every input.

<div id="trace"></div>

The worker builds its own native code. Arm and x86 machines can use
different instructions. Both ends encode arrays as little-endian
double-precision numbers. The example checks the answers with a small
tolerance because different compilers may round intermediate values
differently. The SSH smoke test used two x86 machines. An Arm worker
still needs a compatible local installation and verification.

## Connect a trusted worker

These examples assume an existing SSH alias such as `lab` with
noninteractive authentication and a known host key. An alias for a
machine on your tailnet works the same way. This example assumes a prepared worker. For an explicit
installation from the coordinator see [Step 33](step-33.md).

Use the same trusted revisions of Loopty and Lanky on both computers.
On the worker, starting in a Loopty checkout next to `../lanky`,
set up a fresh directory with [uv](https://docs.astral.sh/uv/).
These commands install the worker scripts for this series.

```sh
mkdir "$HOME/loopty-worker" &&
uv venv --python 3.13 "$HOME/loopty-worker/.venv" &&
uv pip install --python "$HOME/loopty-worker/.venv/bin/python" ../lanky . &&
cp examples/steps/step_22.py examples/steps/step_2[5-9].py examples/steps/step_3[0-2].py "$HOME/loopty-worker/"
```

On the coordinator, from the Loopty checkout with its development
environment installed, run

```sh
uv run python examples/steps/step_25.py --ssh lab
```

For multiple workers try [Step 22](step-22.md) with `--ssh lab --ssh home`.
Only select machines you trust with the data. The matching script digest
catches a stale file. It does not check library versions or authenticate
results. SSH uses the existing host verification settings with strict
host key checking. Keep worker stdout clear for the protocol.

## Choose a next experiment

| Question | Try |
| --- | --- |
| When is sending data worthwhile? | [26 · Measure the link and the computation](step-26.md) |
| Can the state stay there? | [27 · Run 100 updates after one upload](step-27.md) |
| Can I hide an incoming transfer? | [28 · Stream image strips](step-28.md) |
| Can the desktop also use a GPU? | [29 · Nest two placements](step-29.md) |
| What if a laptop leaves? | [30 · Recover a lost batch](step-30.md) |
| Does arrival order affect the answer? | [31 · Sum opposing forces](step-31.md) |
| Should an agent change the formula or the placement? | [32 · Compare both together](step-32.md) |

## Worker contract

The `call` and `apply` shortcuts preserve a nonempty FP64 vector's
shape and type. For multiple numeric arrays, other types and different
output shapes use [`invoke`](step-34.md). To retain several intermediate
values see [Step 36](step-36.md). Each connection serializes requests. Use
separate workers for concurrent calls and [bounded prefetch](step-28.md)
to overlap work on the coordinator.

The default deadline is 120 seconds per exchange. A disconnect invalidates
all handles from that session. A reported kernel error stops the session
and is surfaced separately from a lost connection. If a reply disappears,
the coordinator cannot tell whether the worker finished. Retry only
independent work that is safe to repeat.
