"""symbolic strip. Divide a satellite image without loading it.

Run python symbolic_strip.py with Loopty, Lanky, NumPy and a C compiler.
Only the 11 by 7 correctness check allocates image buffers. The million
by million case inspects a plan. It does not execute a trillion updates.
"""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.placement import regions, strips


# 1. A sensor records one scan line at a time. Suppress horizontal bands
# by mixing the neighboring lines into each pixel. Leave the two edges
# unchanged by initializing the result from the original image.
@kernel
def blur(
    photo: Arr[Fin[h], Fin[w], Real],  # noqa: F821
    clean: Arr[Fin[h], Fin[w], Real],  # noqa: F821
):
    for row, col in clean.dom:
        if row > 0 and row + 1 < clean.dom.size:
            clean[row, col] = (
                photo[row - 1, col] + 2 * photo[row, col] + photo[row + 1, col]
            ) / 4


# 2. Visit four columns at a time. The final group may be short.
# Rows are still rows. We can distribute them independently of this
# local choice because the original image is read-only.
def plan():
    return Schedule(blur).split(blur.col, 4)


def divide(h, w, cuts):
    # 3. The three workers receive intervals [cuts[j], cuts[j+1]).
    # The photo starts out divided by dimension 0 (rows) at the same
    # boundaries. Omit owners to model an already replicated input.
    return strips(
        plan(),
        at=blur.row,
        group=Group("scanners", ("a", "b", "c")),
        cuts=cuts,
        sizes={"h": h, "w": w},
        owners={blur.photo: 0},
    )


def large():
    return divide(1_000_000, 1_000_000, (0, 500_000, 800_000, 1_000_000))


def implementation():
    # The plan contains sets of indices. Count just the rows that move.
    placed = large()
    return {
        f"Pixels to {item.worker.name}": f"{sum(c.count for c in item.copies):,}"
        for item in placed.work
    }


def walkthrough():
    # Rows 4 and 5 lie on opposite sides of the first cut in check().
    for row, col in [(4, 3), (5, 3), (8, 6)]:
        yield plan().explain(point={"row": row, "col": col}, sizes={"h": 11, "w": 7})


def check():
    # 4. Keep h and w unknown and inspect all pixels read by one row.
    maps = regions(plan(), at=(blur.row,))
    print("Row to input pixels", maps.reads["photo"])
    print("Row to output pixels", maps.writes["clean"])
    print(implementation())
    assert sum(c.count for job in large().work for c in job.copies) == 4_000_000

    # 5. Exercise the actual copies on a tiny image. The workers here are
    # simulated with slices of a local array. Each owns only its own rows.
    image = np.arange(11 * 7, dtype=np.float64).reshape(11, 7) ** 2
    output = image.copy()
    placed = divide(*image.shape, (0, 5, 8, 11))
    run = placed.schedule.compiled()
    for job in placed.work:
        # For this filter, producing rows a..b needs exactly a-1..b+1.
        # Translating all row numbers by -(a-1) preserves every neighbor.
        # Check that the set is a rectangle with the full row width before
        # using a row slice. A general adapter must handle nonrectangular sets.
        cells = job.reads["photo"]
        first = cells.dim_min_val(0).to_python()
        stop = cells.dim_max_val(0).to_python() + 1
        assert cells.count_val().to_python() == (stop - first) * image.shape[1]
        local = np.full((stop - first, image.shape[1]), np.nan)
        local[job.start - first : job.stop - first] = image[job.start : job.stop]
        for move in job.copies:
            row = move.cells.dim_min_val(0).to_python()
            src = placed.work[move.source.index]
            assert src.start <= row < src.stop
            assert move.cells.dim_max_val(0).to_python() == row
            assert move.count == image.shape[1]
            local[row - first] = image[row]
        assert np.isfinite(local).all()
        clean = local.copy()
        run(photo=local, clean=clean)
        output[first + 1 : stop - 1] = clean[1:-1]

    expected = image.copy()
    expected[1:-1] = (image[:-2] + 2 * image[1:-1] + image[2:]) / 4
    np.testing.assert_array_equal(output, expected)
    print("Center column", output[:, 3])


if __name__ == "__main__":
    check()
