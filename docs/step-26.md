# Step 26 · Estimate when to offload

[All walkthroughs](showcases.md) · [Previous · Run on another machine](step-25.md) · [Next · Keep data on workers](step-27.md)

A laboratory needs to predict the signal at many frequencies. A second
computer can calculate each value faster, but sending a request takes time.
How many frequencies make the trip worthwhile?

Run `python step_26.py` with Loopty, Lanky, NumPy and a C compiler.
The small calculation runs on your computer. Its timing data is
illustrative, so you can reproduce the decisions without a network.

## Read the clock on one machine

Each input is a frequency. Each output is the combined signal from 48
overlapping peaks. The worker knows the peak positions. A frequency and
its answer each occupy eight bytes.

```text
Coordinator                       Worker
    put    ─── frequencies ──────▶ stores input
           ◀── handle ────────────
    apply  ─── handle + name ────▶ runs the kernel
           ◀── done ──────────────
    get    ─── handle ───────────▶
           ◀── signal ────────────
    release ── handle ───────────▶ frees storage
           ◀── done ──────────────
```

The coordinator times each stage from request through reply, including
any packing and waiting. Download includes releasing the buffer.
Both clocks can disagree about the time of day without affecting these
measurements. A different protocol, such as a single call or keeping
the result on the worker, needs its own measurements.

## Fit a fixed cost and a price per frequency

| Frequencies | Local calculation | Upload | Remote calculation | Download | Remote total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 4 ms | 2 ms | 2 ms | 1.9 ms | 5.9 ms |
| 5,000 | 20 ms | 6 ms | 6 ms | 3.9 ms | 15.9 ms |

Sending 4,000 extra frequencies takes four extra milliseconds.
That gives one microsecond per frequency, or eight million bytes
per second. Receiving those extra answers takes just two milliseconds.
The two directions can differ even when the arrays are the same size.

```python
from loopty.stdlib.calibration import Sample, fit
from examples.steps.step_26 import first_win, seconds

here = fit([Sample(1000, .004), Sample(5000, .020)], limit=5000)
there = fit([
    Sample(1000, compute=.002, upload=.002, download=.0019),
    Sample(5000, compute=.006, upload=.006, download=.0039),
], limit=5000)
n = first_win(here, there)
assert n == 2267
assert seconds(there, n) < seconds(here, n)
```

For a nonempty scan the local model predicts four microseconds per
frequency. The other machine takes 3,400 microseconds of fixed time
plus 2.5 microseconds per frequency. Dividing 3,400 by the saving of
1.5 gives just over 2,266. The first predicted win is **2,267 frequencies**.

Here we send the whole scan to one machine. [Step 22](step-22.md)
uses these same kinds of profiles to split work among machines.

## Inside a worker

Each frequency can be evaluated independently. The schedule groups
16 adjacent frequencies together. Follow position 34. It lands in
group 2 at position 2, in a group of only three real values.
No group changes the order of the 48 terms in a sum.

<div id="trace"></div>

## Measure a real connection

Use `python step_26.py --local` for a subprocess on this machine, or set
up the same file on a trusted machine as in [Step 25](step-25.md) and run
`python step_26.py --ssh office` with your configured alias. Only the
coordinator initiates a connection.

The live run warms each size, then checks and times three more runs.
`measure` returns both the stage timings and the answer for verification.
`fit` takes a median at each size, estimates the slope from the median of
the slopes between all pairs of sizes, and clips negative fixed costs
to zero. A flat or negative slope cannot supply a positive rate. Try
larger batches or more repeats if network jitter hides the difference.

The reported rates describe this workload, connection and protocol.
Compilation and opening the session are outside the model. Test a
representative size near the predicted crossing before using it in
production. For repeated operations on the same input, try
[keeping data on workers](step-27.md).
