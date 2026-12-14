# Step 38 · Stream a recording from disk

[All walkthroughs](showcases.md) · [Previous · Exchange boundary temperatures](step-37.md) · [Next · Resume a simulation](step-39.md)

A microphone records continuously. An hour of data may fit on your
computer while a year of recordings only fits on disk. To measure
signal energy, subtract two counts of microphone offset and square each
sample. Write the resulting sequence to a second file.

Run `python step_38.py` with a C compiler. The example uses 17 samples
and tiny buffers so you can see every split. Add `--ssh lab` to send
each small piece to a [configured worker](step-25.md).

## Two decisions about size

How much should the reader fetch from disk? How much can the next
operation process in one call? The answers depend on which arrays
need to be present together. Each reading takes eight bytes.

| Storage | Budget | Bytes per sample | Maximum samples |
| --- | ---: | ---: | ---: |
| Disk read buffer | 56 B | 8 | 7 |
| Packet payload | 32 B | 8 | 4 |
| Worker input and output | 48 B | 16 | 3 |

Read seven samples at a time. For each read, the packet and the worker
both limit the size of a call. The worker sets the tighter bound of three.
Here is the whole plan. A vertical bar separates calls.

```text
Read 1   [ 0  1  2 |  3  4  5 |  6 ]
Read 2   [ 7  8  9 | 10 11 12 | 13 ]
Read 3   [14 15 16 ]
```

```python
from loopty.stdlib.resources import ByteBudget, chunks

reader = ByteBudget("disk read buffer", capacity=56, per_record=8)
packet = ByteBudget("packet payload", capacity=32, per_record=8)
worker = ByteBudget("worker arrays", capacity=48, per_record=16)

for window in chunks(17, reader):
    print(list(chunks(window, packet, worker)))
```

The slice `[7, 10)` starts at sample 7 and stops just before sample 10.
The inner slices keep the original file positions. Inside read 2,
subtract 7 to find the same samples at positions 0, 1 and 2.

## Check the last sample

In the first call, the schedule visits samples in pairs. Sample 2
occupies the first position of the last pair. The missing second
position never accesses memory. Try the two other positions too.

<div id="trace"></div>

The slices are consecutive and disjoint and cover the recording.
Every output depends only on its own sample. Processing in slice order
and appending the results therefore gives the same answer as processing
the complete array. The file compares the tiny run against NumPy.
For filters that read neighboring samples see [Step 18](step-18.md).

## Use a real recording

The downloaded `stream` function accepts input and destination paths
and a callable. It expects a file of little-endian 64-bit floats and
creates a new output file. The example creates the complete test input
and reference answer only for the small check. The streaming loop
holds one read window at a time. An interrupted run may leave a partial
output file.

Choose budgets for the arrays you own. Set `reserved=` for a fixed
allocation at that level. The model limits declared payload bytes.
Account separately for transport copies, headers, runtime storage and
any overlapping stages that keep several buffers alive.
