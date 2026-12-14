# Step 34 · Process color images

[All walkthroughs](showcases.md) · [Previous · Prepare a worker](step-33.md) · [Next · Distribute a kernel](step-35.md)

An inspection camera delivers two photos. For every pixel we want a
brightness and a color balance. Send the original bytes to the worker,
along with three weights, and receive both maps in a single call.

Run `python step_34.py` to use a child process. Add `--ssh lab` for a
[configured worker](step-33.md) with this file installed.

## Follow the first pixel

The first pixel has red, green and blue readings of 0, 1 and 2.
Give green twice the weight of either other channel. Positive balance
means more red than blue.

```text
brightness = (0 + 2 × 1 + 2) / 4 = 1
balance    =  0 − 2              = −2
```

The camera records unsigned bytes, which cannot represent −2.
The worker converts them to double precision **before** subtracting.

```python
import numpy as np
from examples.steps import step_34
from loopty.stdlib.workers import Worker

raw = np.arange(180, dtype=np.uint8).reshape(2, 3, 10, 3)
rgb = raw[:, :, ::2, :]
weights = np.array([0.25, 0.5, 0.25])
with Worker(step_34.__file__).connect() as worker:
    brightness, balance = worker.invoke("process", rgb, weights)

assert brightness[0, 0, 0] == 1
assert balance[0, 0, 0] == -2
```

The camera has ten columns. `::2` picks columns 0, 2, 4, 6 and 8.
The worker receives five consecutive columns in the same order.

| Direction | Array | Shape | Numeric payload |
| --- | --- | --- | ---: |
| Upload | RGB bytes | 2 frames × 3 rows × 5 columns × 3 channels | 90 B |
| Upload | Weights | 3 doubles | 24 B |
| Download | Brightness | 2 × 3 × 5 doubles | 240 B |
| Download | Balance | 2 × 3 × 5 doubles | 240 B |

This sends 114 bytes and returns 480 bytes, excluding control messages
and transport overhead. Expanding the image to doubles before sending
would make the upload 744 bytes. If another kernel consumes these
maps, [keep them on the worker](step-36.md) to avoid downloading both.

## Group adjacent pixels

The schedule splits the five columns into groups of four. Follow
column 4, the only column in the second group. Each pixel reads its
own colors and the same three weights. The order of visits cannot
affect another pixel's answer. The program checks both complete maps
against independent NumPy expressions.

<div id="trace"></div>

## Wire format and limits

`invoke` accepts positional array arguments. The worker's registered
operation returns one array or a tuple. Every array carries a shape
and a fixed-width type. The wire uses little-endian bytes in row-major
order. Each side reconstructs local, native-endian arrays. Strides,
views and shared storage do not cross the link.

The transport accepts nonempty NumPy arrays of rank 0 through 8 with
boolean, 8/16/32/64-bit integer, 16/32/64-bit floating-point or
64/128-bit complex elements. Object arrays and dtype expressions
are excluded. Individual kernels can have narrower requirements.

A call accepts up to 16 inputs and 16 results. Each side of the call
is bounded to one million elements in total. Resident arrays count
against capacity for new uploads and retained outputs. A session holds
at most 256 handles. Allow extra memory on the worker for local copies
and kernel temporaries. Use matching Loopty revisions on both ends.
The typed protocol rejects workers using the earlier wire format.
