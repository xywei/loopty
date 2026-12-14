# Step 29 · Place work on devices

[All walkthroughs](showcases.md) · [Previous · Stream satellite strips](step-28.md) · [Next · Recover a lost batch](step-30.md)

Solar panels report average power every 15 minutes. We want the
energy delivered in each interval. A lab computer can help the desk
computer. The desk itself has two ways to compute, a CPU and an
accelerator. How can we describe both decisions?

Run `python step_29.py` with a C compiler. The default uses local C
calls for all three jobs. You can try the device and network paths
separately or together.

## Start with one reading

Energy in watt-hours is power in watts times the duration in hours.
An interval lasts a quarter of an hour, so 80 watts gives 20 watt-hours.
Each output depends only on its corresponding input. Any consecutive
intervals can be computed independently and concatenated in order.

## Nest two partitions

The example uses 17 readings, numbered 0 through 16. Each cut gives
the first index of the next interval. The final cut gives the number
of readings.

```text
Global numbers     [0, 5)      [5, 8)     [8, 17)
Machine              lab       └────── desk ──────┘
Device               CPU         CPU     accelerator
Desk numbering                 [0, 3)     [3, 12)
```

The desk sees only 12 readings. Its device boundaries start at zero.
Add the desk's starting index, 5, to convert the second boundary, 3,
to the global boundary, 8.

```python
import numpy as np
from examples.steps.step_29 import cpu, devices, machines

desk = devices().bind({"cpu": cpu(), "accelerator": cpu()})
team = machines().bind({"lab": cpu(), "desk": desk})
print(team.leaves)
watts = np.arange(17.0) * 20
np.testing.assert_array_equal(team(watts), watts / 4)
```

`bind` makes an ordinary callable from a batch and its workers. A
nested batch must cover its assigned interval exactly. `team.leaves`
shows the full path to every active worker and its global slice.
The separate calls to `cpu()` create independent adapters so the
runtime can run them concurrently.

## Within the accelerator

The accelerator handles nine readings. Group them in fours. The
last group has only one active position. `on_groups` places each
group on an OpenCL work group. `on_items` gives each position within
a group to a work item. The C schedule uses the same grouping and
requests vectorization of the inner loop.

<div id="trace"></div>

Inspect **Machines** and **Inside the desk** separately. Each diagram
models the send, call and reply for one partition. In the first diagram
the desk call includes all work in the second. The child indices are
local to the desk.

With PyOpenCL and an FP64-capable device, select the device via
`PYOPENCL_CTX`. Use [Step 25](step-25.md) to set up a trusted lab
worker with this file. The coordinator contacts the lab directly.
The lab needs no connection to the desk's accelerator.

```sh
python step_29.py --opencl
python step_29.py --ssh lab
python step_29.py --ssh lab --opencl
```

The fixed cuts make placement easy to inspect. Seventeen readings
are too few to expect a speedup from offloading. To choose the cuts
from measurements see [Step 26](step-26.md).
