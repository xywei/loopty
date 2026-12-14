# Step 43 · Choose a device

[All walkthroughs](showcases.md) · [Previous · Place data](step-42.md) · [Next · Partition a dataset](step-44.md)

How much light reaches the sea floor? Each ray travels through a
different depth of water. Red, green and other bands of light fade at
different rates. For each ray, add the surviving fractions from 64 bands.
At depth zero the answer is exactly 64.

Run `python step_43.py`. It gives 64 rays to one CPU task and 65 to
another. Both tasks use native C. We can replace the second task with a
GPU on this computer or on a [prepared worker](step-33.md) with `--opencl`.

## Choose where the second slice runs

A device key belongs to one machine. Run `--list` on the machine that
will do the work. This optional probe needs PyOpenCL and a working OpenCL
driver there. The native CPU path needs neither.

```sh
python step_43.py --list
python step_43.py --ssh lab --list
```

Check `kind` for GPU. Some OpenCL devices are CPUs. Look for
`fp64=True` (double precision) and `max_group` of at least 64.
Substitute the key you found for `opencl:0:0`, which means the first
platform and its first device.

```sh
python step_43.py --rows 129 --cpu-rows 64 --device opencl:0:0
python step_43.py --rows 129 --cpu-rows 64 --device opencl:0:0 --ssh lab
```

```text
ray numbers     0 … 63            64 … 127       128
                └ CPU ┘           └ group 0 ┘    └ group 1 ┘
helper indices                    0 … 63         64
```

Both tasks start counting at zero. This works because ray 64 needs
only its depth and the table of band rates. The coordinator puts
each answer back in input order.

## Read the schedule

Each OpenCL work item handles one ray. Consecutive items form groups
of 64. Follow helper index 64 below. Dividing by 64 gives group 1
and remainder 0. Only item 0 in that group has a real ray. A bounds
check keeps the other 63 items from reading past the slice.

<div id="trace"></div>

Every ray has one writer and every writer sums all 64 terms in order.
These facts establish the coverage and independence of the slices.
Different exponential implementations can still round differently.
The example compares every output with NumPy at a relative tolerance
of one part in a trillion.

## Build once and reuse

In a checkout, try the worker protocol with a local subprocess.

```python
import numpy as np
from examples.steps import step_43
from loopty.stdlib import devices
from loopty.stdlib.workers import Worker

with Worker(step_43.__file__).connect() as peer:
    cpu, = devices.discover(peer=peer)
    helper = devices.bind(cpu, step_43.build, peer=peer)
    assert helper(np.array([0.0]))[0] == 64
    light = helper(np.array([0.5, 2.0]))
    assert 64 > light[0] > light[1] > 0
```

With a local device, `bind` calls the supplied builder directly.
With a peer, the script on the worker registers its own builder
using `serve(__file__, devices.operations(build))`. Only the selection
and numeric arrays travel. Each selected device compiles on first
use and reuses its implementation during the session. The OpenCL
implementation keeps the band table on the device between calls.

## Find a useful split

Try `--rows 524288 --bench` with different values of `--cpu-rows`.
Zero sends every ray to the helper. The full row count keeps the
computation on the local CPU. In between, both tasks run concurrently.
The helper takes up to 524,288 rays per request. Large inputs still
need space for the full scan and reference on the coordinator.

The reported median covers seven warm runs including transfers and
gathering. Setup, compilation and result checks are outside the timer.
A fast device can spend most of its time waiting for the link. Compare
end-to-end times before assigning it more work.

We checked a split of 71 local rays and 442 remote GPU rays over SSH.
All 513 agreed with NumPy at the stated tolerance. For a larger
measurement with separate setup and warm timings see [Step 49](step-49.md).
