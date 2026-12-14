# Step 22 · Simulate light absorption

[All walkthroughs](showcases.md) · [Previous · Match signal templates](step-21.md) · [Next · Measure a pipe wall](step-23.md)

Suppose you have a desktop, a nearby machine and a faster computer
across town. A lab needs the fraction of light absorbed by material of
different thicknesses. Which computers should help?

Run `python step_22.py` with Loopty, NumPy, Lanky and a C compiler.
By default all three workers run locally. The performance numbers
below are **predictions using invented profiles**. The calculation
itself runs and is checked against NumPy.

## Try changing the network

Each ray travels through one thickness. Each worker receives one number
per ray, simulates 64 wavelengths and returns one number per ray.
Increase the batch size, then try a longer round trip to the far worker.

<div id="fleet"></div>

| Worker | Rays per second | Round trip | Upload / download |
| --- | ---: | ---: | ---: |
| Desktop | 1,000 | local | local |
| Nearby | 2,000 | 2 ms | 10 / 5 MB/s |
| Far | 8,000 | 60 ms | 1 / 2 MB/s |

The far machine can process four times as many rays per second as the
nearby one. With 120 rays the first two machines can finish before
its first reply could arrive. With 1,200 rays it gets the largest share.

| Rays | Desktop | Nearby | Far | Predicted completion |
| ---: | ---: | ---: | ---: | ---: |
| 120 | 41 | 79 | 0 | 41.69 ms |
| 1,200 | 159 | 313 | 728 | 159.74 ms |

## What the schedule decides

```python
from examples.steps.step_22 import choose, scenario, validate

profiles = scenario()
batch = choose(1200, profiles)
print(batch.active)
validate(batch)
print(batch.seconds(profiles, sent=8, received=8))
```

The example asks how many rows each worker could finish by a given
deadline. It tries earlier or later deadlines until the combined capacity
just covers the input. A worker with a memory limit can accept fewer
rows. An idle worker costs nothing.

```text
time on one worker = startup + upload + compute + download
one transfer       = latency + bytes / bandwidth
completion time    = largest worker time
```

The policy lives in `choose` in this file. The [batch adapter](../src/loopty/stdlib/batches.py)
accepts any ordered cuts, including ones you choose by hand. These
estimates assume independent links and concurrent workers. Shared Wi-Fi,
an overloaded uplink, device contention or a long pause can change the
result. For a shared bottleneck, time the whole batch before accepting a
schedule.

## Why the split is legal

For each wavelength with absorption rate `r` and thickness `x`, the
transmitted fraction is `exp(-r*x)`. The first kernel adds these
fractions. The second subtracts their average from one. Workers build
the same 64 rates, so only the thicknesses and final answers travel.

Each ray has its own output. The [strip analysis](step-18.md) checks
both kernels for reads outside each worker's share of distributed data.
The worker can number its rays from zero because neither formula uses
the absolute ray number. Concatenating the results in input order
recovers the original indexing. The program also checks every output
within specified floating-point tolerances.

Choose **120 rays** or **1200 rays** to follow the send, computation
and reply for each active worker. The diagram models a whole worker
call as one event between transfers.

<div id="trace"></div>

## Use a device or a trusted remote worker

With PyOpenCL and a selected FP64-capable device, try
`python step_22.py --opencl --rows 50000`. The intermediate light
array stays on the device between kernels. Set `PYOPENCL_CTX`
to select the intended platform and device.

For a machine you already reach over SSH, including a machine on
your private network, use an existing trusted SSH alias. The example
uses noninteractive authentication and checks known host keys.
It never discovers hosts or installs software. On each worker, use
the same Loopty and Lanky revisions as on the coordinator, with a
native Python environment and C compiler for that architecture.
Place the downloaded file and interpreter here in the remote home directory.

```text
loopty-worker/
    step_22.py
    .venv/bin/python
```

For example, from the root of a trusted Loopty checkout on each remote
machine, with the matching Lanky checkout in `../lanky` and uv installed,
create a new worker directory once.

```sh
mkdir "$HOME/loopty-worker" &&
uv venv --python 3.13 "$HOME/loopty-worker/.venv" &&
uv pip install --python "$HOME/loopty-worker/.venv/bin/python" ../lanky . &&
cp examples/steps/step_22.py "$HOME/loopty-worker/"
```

From the coordinator, using your configured aliases, run for example

```sh
python step_22.py --ssh office --ssh home --rows 50000
```

See [Step 25](step-25.md) for the shared worker adapter. Only use workers you trust with the data. Each starts a persistent
process for this invocation, checks the script version by digest and
compiles locally. An Arm worker and an x86 worker can use different
machine instructions. The wire format is a count followed by little-endian
64-bit floats. No compiled objects or Python pickles cross the connection.

With live workers the program measures small and large requests after
warmup and fits a fixed cost plus time per ray. These measurements
already include transfers. Calibration and connection setup can dominate
a short run. Each exchange has a 120-second deadline. A failed worker
aborts this batch. There is no automatic retry or reassignment.
For neighbor-dependent work use [halo transfers](step-07.md) instead.
