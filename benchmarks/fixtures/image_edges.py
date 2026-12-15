"""image edges. Run python image_edges.py with Loopty, Lanky, NumPy and a C compiler."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import evaluate


# 1. Find vertical edges in a grayscale image. Compare each pixel to its
# neighbor on the left. A brightening edge gives a positive difference.
# Output column 0 describes the edge between input columns 0 and 1.
@kernel
def edges(
    image: Arr[Fin[h], Fin[w + 1], Real],
    change: Arr[Fin[h], Fin[w], Real],
):
    for i, j in change.dom:
        change[i, j] = image[i, j + 1] - image[i, j]


def image():
    return np.array([[1.0, 1.0, 1.0, 9.0, 9.0, 9.0], [3.0, 3.0, 8.0, 8.0, 2.0, 2.0]])


# 2. Start here. The input has six columns, so w + 1 = 6. Loopty
# allocates a result with five columns. No schedule is required.
def check():
    pixels = image()
    answer = evaluate(edges, image=pixels)
    print(answer)
    np.testing.assert_array_equal(answer, np.diff(pixels, axis=1))

    # The schedule below changes only how we visit the differences.
    np.testing.assert_array_equal(evaluate(blocks(), image=pixels), answer)


# 3. Optional. Work on up to two rows and four differences at once.
# Column j becomes a group j // 4 and a position j % 4. Multiplying
# the group by four and adding the position recovers j. The same holds
# for rows with two instead of four. No cell is lost or visited twice.
# Neighboring differences can read the same input but write distinct
# outputs. This is why changing the order cannot change the answer.
def blocks():
    return Schedule(edges).tile(edges.i, edges.j, 2, 4)


def walkthrough():
    for j in (4, 2):
        yield blocks().explain(point={"i": 0, "j": j}, sizes={"h": 2, "w": 5})


if __name__ == "__main__":
    check()
