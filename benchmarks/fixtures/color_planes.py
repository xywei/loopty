"""Process two color images with a worker. Run python color_planes.py.

Install Loopty, Lanky, NumPy and a C compiler. For a configured worker
with this file installed, add --ssh lab. Otherwise use a local subprocess.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.workers import Worker, serve


# 1. Read three colors per pixel. Produce two maps, each with one
# number per pixel. Positive balance means more red than blue.
@kernel
def analyze(
    rgb: Arr[Fin[n], Fin[h], Fin[w], Fin[3], Real],
    weights: Arr[Fin[3], Real],
    brightness: Arr[Fin[n], Fin[h], Fin[w], Real],
    balance: Arr[Fin[n], Fin[h], Fin[w], Real],
):
    for frame, row, col in brightness.dom:
        r = rgb[frame, row, col, 0]
        g = rgb[frame, row, col, 1]
        b = rgb[frame, row, col, 2]
        brightness[frame, row, col] = r * weights[0] + g * weights[1] + b * weights[2]
        balance[frame, row, col] = r - b


def plan():
    # 2. Visit groups of four columns. Each output depends only on
    # its own pixel and the shared weights. Independent columns can
    # run together, including the partial group at the right edge.
    col = analyze.col
    return Schedule(analyze).split(col, 4).simd(col.inner)


def native():
    call = plan().compiled()

    def process(rgb, weights):
        # 3. Transmit bytes for the camera samples. Convert them on the
        # worker to exact FP64 integers, so 2 - 5 is -3, never 253.
        if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
            raise ValueError("expected a stack of RGB byte images")
        brightness = np.empty(rgb.shape[:-1])
        balance = np.empty_like(brightness)
        call(
            rgb=rgb.astype(np.float64),
            weights=weights,
            brightness=brightness,
            balance=balance,
        )
        return brightness, balance

    return process


def walkthrough():
    for col in (4, 0, 3):
        yield plan().explain(
            of=analyze.brightness,
            point={"frame": 1, "row": 0, "col": col},
            sizes={"n": 2, "h": 3, "w": 5},
        )


def check(host=None):
    # 4. The camera stores ten columns. Analyze every other column of
    # two images. The worker sees a dense five-column view in that order.
    raw = np.arange(2 * 3 * 10 * 3, dtype=np.uint8).reshape(2, 3, 10, 3)
    rgb = raw[:, :, ::2, :]
    weights = np.array([0.25, 0.5, 0.25])
    with Worker(__file__, host=host).connect() as w:
        brightness, balance = w.invoke("process", rgb, weights)
        assert w.sent_bytes == rgb.nbytes + weights.nbytes
        assert w.received_bytes == brightness.nbytes + balance.nbytes
        print("Bytes sent and received", w.sent_bytes, w.received_bytes)

    # Whole and quarter counts are exactly representable at these sizes.
    x = rgb.astype(np.float64)
    np.testing.assert_array_equal(brightness, x @ weights)
    np.testing.assert_array_equal(balance, x[..., 0] - x[..., 2])
    print("First row", brightness[0, 0], balance[0, 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        serve(__file__, {"process": native()})
    else:
        check(args.ssh)
