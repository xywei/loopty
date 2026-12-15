"""image stream. Correct one image strip while copying the next one.

Run python image_stream.py with Loopty, Lanky, NumPy and a C compiler.
The background copy uses a worker thread, so a GPU is optional.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.progress import Protocol
from loopty.stdlib.staging import Rotation


# 1. Dark frames measure a camera's sensor offset in the absence of
# light. Subtract one offset per column from every incoming strip.
@kernel
def correct(
    raw: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    bias: Arr[Fin[n], Real],  # noqa: F821
    image: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in image.dom:
        image[i, j] = raw[i, j] - bias[j]


def plan():
    # Make groups of four columns and allow the compiler to process
    # their elements together. A final group can have fewer columns.
    return Schedule(correct).split(correct.j, 4).simd(correct.j.inner)


def stream(raw, bias, height=2, stages=2):
    # 2. One buffer per stage. Panel p lives in slot p % stages until
    # we finish reading it. When stages=2 the slots go 0, 1, 0, 1...
    # These are host copies modeling e.g. a strip delivered by a camera.
    if type(height) is not int or height <= 0:
        raise ValueError("expected positive strip height")
    ring = Rotation(stages=stages, slots=stages)
    panel_count = (len(raw) + height - 1) // height
    buffers = np.empty((ring.slots, height, raw.shape[1]), dtype=raw.dtype)
    output = np.empty_like(raw)
    update = plan().compiled()

    def rows(panel):
        return slice(panel * height, (panel + 1) * height)

    with ThreadPoolExecutor(max_workers=1) as worker:

        def issue(panel, slot):
            # Return a handle to the copy so the rotation can wait for
            # exactly this one. A short final strip leaves unused space.
            src = raw[rows(panel)]
            return worker.submit(np.copyto, buffers[slot, : len(src)], src)

        def consume(panel, slot):
            # 3. The copy into slot has finished. Read just the active
            # rows. The next panel might still be copying elsewhere.
            dest = output[rows(panel)]
            update(raw=buffers[slot, : len(dest)], bias=bias, image=dest)

        ring.run(panel_count, issue=issue, consume=consume)
    return output


def walkthrough():
    for j in (3, 4, 5):
        yield plan().explain(point={"i": 0, "j": j}, sizes={"m": 2, "n": 6})


def timelines():
    for count in (1, 2):
        # Check the handoffs for a five-panel run before displaying it.
        events = Rotation(count, count).plan(5)
        requests = tuple(e.name for e in events.events if e.asynchronous)
        yield (
            f"{count} {'slot' if count == 1 else 'slots'}",
            Protocol(events, local=requests),
        )


def check():
    raw = np.arange(54.0).reshape(9, 6)
    bias = np.arange(6.0) / 4
    for name, protocol in timelines():
        protocol.check().require()
        print(name, "first events", [e.name for e in protocol.plan.events[:3]])
    for stages in (1, 2):
        actual = stream(raw, bias, stages=stages)
        np.testing.assert_array_equal(actual, raw - bias)
    print("Last row", actual[-1])


if __name__ == "__main__":
    check()
