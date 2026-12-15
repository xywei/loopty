# Step 2. Detecting scratches under uneven lighting

A camera inspects a moving sheet for thin horizontal scratches. One
side of the sheet is brighter than the other. A single threshold on
pixel brightness would miss faint scratches in bright areas and flag
intact material in the shade.

Instead, measure how dark each pixel is relative to the rows above and
below it. Then require the contrast to persist over a minimum length.
The sample contains two scratches and a speck of dust. Adjust the two
thresholds to isolate both scratches.

<div id="inspection"></div>

**Show faint scratch** lowers the contrast threshold. **Include dust**
reduces the minimum length to four pixels. To test another frame,
open a grayscale PGM file in the browser. The JavaScript preview runs
locally. The Python implementation below checks the Loopty kernel
against an independent NumPy calculation.

## 1. Build a frame with a known defect

After [installing Loopty and a C compiler](setup.md), create
`solver_2.py`. Append the Python blocks in order and run
`python solver_2.py` at each check. We'll start with a frame small
enough to inspect by hand and finish with the image from the preview.

Let the brightness increase by one gray level per row. Darken the
last five pixels on row 2 by 42 levels. The mark reaches the right
edge, where a detector can easily miss the end of a scratch.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

small = np.repeat(np.arange(148, 153, dtype=np.uint8)[:, None], 19, axis=1)
small[2, 14:19] -= 42
print(small[:, 13:16])
```

The last unmarked column is 13. Compare it with the next two columns.

```text
               column 13   column 14   column 15
row 0             148         148         148
row 1             149         149         149    above
row 2             150         108         108    center
row 3             151         151         151    below
row 4             152         152         152
                    ↓           ↓           ↓
score on row 2      0          42          42
```

## 2. Derive the score and write the kernel

Estimate the brightness at a pixel from the mean of its two vertical
neighbors. Subtract the center brightness to score its darkness. At
`(2, 14)` this gives `(149 + 151) / 2 - 108 = 42`.

Why does this ignore uneven illumination? In a column with local
brightness `b` and a constant change `d` per row, the two neighbors
have values `b - d` and `b + d`. Their mean is exactly `b`. Subtracting
the observed center value isolates the drop at that pixel. The slope
can differ from one column to the next.

<!-- include: contrast -->
```python
@kernel
def contrast(
    raw: Arr[Fin[h], Fin[w], Real],
    score: Arr[Fin[h], Fin[w], Real],
):
    for row, col in score.dom:
        if row > 0 and row + 1 < score.dom.size:
            score[row, col] = (raw[row - 1, col] + raw[row + 1, col]) / 2 - raw[
                row, col
            ]
```

`@kernel` tells Loopty to read this function as a computation. Each
`Arr` has `h` rows and `w` columns. `Fin[h]` gives row indices from
0 through `h - 1`. Both arrays use the same symbolic sizes, so a
single definition covers the small frame and the larger sample. The first import in the
file defers evaluation of the type annotations, allowing Loopty to read
`h` and `w` as symbolic names.

The loop visits the coordinates of the output `score`. The guard checks
that both neighbors exist. Here `score.dom.size` is the size of the
first dimension, the number of rows. The kernel leaves the first and
last rows untouched. The caller must initialize them to zero.

## 3. Compile and check every pixel

The input consists of unsigned bytes. Adding 149 and 151 in a byte
would wrap around to 44. Convert to double precision before performing
the addition. Keep input and output in separate arrays so a newly
written score cannot affect a later read of the original image.

```python
raw = small.astype(np.float64)
score = np.zeros_like(raw)
baseline = Schedule(contrast).compiled()
baseline(raw=raw, score=score)
assert score[2, 13] == 0
assert score[2, 14] == 42
```

`Schedule(contrast)` uses the loop order in the definition.
`compiled()` builds a callable that fills the supplied score array.
Check it against three overlapping NumPy slices. They line up on
different rows of the input.

```text
slice              rows in the 5-row example
raw[:-2]            0   1   2       above
raw[1:-1]           1   2   3       center
raw[2:]             2   3   4       below
                        ↑
                 score for row 2
```

```python
expected = (raw[:-2] + raw[2:]) / 2 - raw[1:-1]
np.testing.assert_array_equal(score[1:-1], expected)
np.testing.assert_array_equal(score[[0, -1]], 0)
```

Exact equality is justified here. Sums are integers between 0 and 510.
Dividing by two gives an integer or a half-integer. Subtracting another
byte leaves a value of the same form, exactly representable in double
precision. A camera with floating-point calibration might need an
error tolerance.

## 4. Split the columns into groups of eight

The kernel reads three pixels from one column and writes one score.
Columns are independent. We can reorganize their traversal without
changing which pixels contribute to each score.

<!-- include: plan -->
```python
def plan():
    # Split columns into groups of eight. Inside each group the pixels
    # are independent. Column c has one address (c//8,c%8) and we can
    # recover c as 8*group+lane. A short final group stays in bounds.
    return Schedule(contrast).split(contrast.col, 8)
```

`contrast.col` names the column loop in the kernel. `split` replaces
the single index `c` with a group number `c // 8` and a position
`c % 8` within that group. For a width of 19, the third group contains
only three valid positions.

```text
group                 0          1          2
column              0 … 7      8 … 15     16 … 18
position            0 … 7      0 …  7      0 …  2
mark on row 2      ........ | ......## | ###·····
                                           ↑
                               last valid position
```

Each valid pair maps back to one column via `c = 8 × group + position`.
The guard `c < 19` excludes the last five positions. The input reads
are unchanged and each interior output still has exactly one writer.
The split makes these groups explicit. It leaves the choice of
machine instructions to the compiler.

Follow columns 15, 16 and 18 in the diagram. The same scratch spans
two groups. This is why we finish the score array before looking for
consecutive pixels.

<div id="trace"></div>

```python
run = plan().compiled()
grouped = np.zeros_like(raw)
run(raw=raw, score=grouped)
np.testing.assert_array_equal(grouped, score)
```

## 5. Recover a complete scratch from the score row

Mark each pixel that reaches the contrast threshold. A scratch begins
where the mask changes from false to true and ends at the next change.
A false value at each end also catches runs touching either edge.

```python
mask = grouped[2] >= 25
changes = np.flatnonzero(np.diff(mask, prepend=False, append=False))
runs = changes.reshape(-1, 2)
np.testing.assert_array_equal(runs, [[14, 19]])
```

For a Boolean array, `np.diff` reports where adjacent values differ.
`flatnonzero` extracts those positions. Pairing consecutive changes
gives the start and the exclusive stop of each run. The run on row 2
covers `19 - 14 = 5` pixels. At a minimum length of five it qualifies.
At six it must disappear.

Combine the score calculation and row scan in a function. The argument
`run` lets us reuse the compiled schedule across a batch of frames.
Record the peak score as well as the endpoints so a reviewer can
prioritize the darkest marks.

<!-- include: inspect -->
```python
def inspect(image, *, threshold=25, length=12, run=None):
    """Return all sufficiently dark, uninterrupted runs of at least length."""
    if image.ndim != 2 or image.dtype != np.uint8 or len(image) < 3 or not image.size:
        raise ValueError("expected a nonempty grayscale byte image with >= 3 rows")
    if not 1 <= threshold <= 255 or length < 1:
        raise ValueError("contrast must be 1..255 and length positive")
    if run is None:
        run = plan().compiled()
    # Convert before adding. Two readings of 200 would overflow one byte.
    raw = image.astype(np.float64, order="C")
    score = np.zeros_like(raw)
    run(raw=raw, score=score)
    # Every sum is an integer in 0..510. Halves and differences here are
    # exact in binary floating point. Check each score against NumPy.
    expected = (raw[:-2] + raw[2:]) / 2 - raw[1:-1]
    np.testing.assert_array_equal(score[1:-1], expected)
    np.testing.assert_array_equal(score[[0, -1]], 0)

    marks = []
    for row, line in enumerate(score):
        # A false sentinel at each end closes runs touching either edge.
        changes = np.flatnonzero(
            np.diff(line >= threshold, prepend=False, append=False)
        )
        for start, stop in changes.reshape(-1, 2).tolist():
            if stop - start >= length:
                marks.append(
                    dict(
                        row=row,
                        start=start,
                        stop=stop,
                        length=stop - start,
                        peak=float(line[start:stop].max()),
                    )
                )
    return {
        "decision": "REVIEW" if marks else "CLEAR",
        "contrast": threshold,
        "minimum_length": length,
        "marks": marks,
    }
```

```python
edge = inspect(small, threshold=42, length=5, run=run)
assert edge["marks"] == [
    {"row": 2, "start": 14, "stop": 19, "length": 5, "peak": 42.0}
]
assert inspect(small, threshold=42, length=6, run=run)["decision"] == "CLEAR"
```

The first test also checks that a score exactly equal to the threshold
is included. The second checks that one extra required pixel changes
the decision.

## 6. Separate scratches from dust

The preview uses a larger frame with a horizontal brightness gradient,
a small variation between columns and a linear change down each column.
Use the same compiled kernel with the new shape.

<!-- include: sample -->
```python
def sample():
    y, x = np.indices((80, 160))
    image = (96 + x // 3 + y + (13 * x) % 7).astype(np.uint8)
    # Two test scratches and one dust speck. The stop column is excluded.
    image[17, 19:109] -= 42
    image[45, 75:143] -= 17
    image[61, 39:43] -= 65
    return image
```

```python
frame = sample()
initial = inspect(frame, threshold=25, length=12, run=run)
assert [m["row"] for m in initial["marks"]] == [17]
```

The dust particle has the highest score in the sample. A length
threshold distinguishes it from a scratch. A mark qualifies when
enough consecutive pixels on one row reach the contrast threshold.

| Sample mark | Row | Length | Score | Passes 25 levels and 12 pixels? |
| --- | ---: | ---: | ---: | --- |
| Deep scratch | 17 | 90 | 42 | Yes |
| Faint scratch | 45 | 68 | 17 | No |
| Dust | 61 | 4 | 65 | No |

Reducing the threshold to 15 while retaining the 12-pixel minimum
detects both scratches and excludes the dust.
At 20 pixels per millimeter, 12 pixels correspond to 0.6 mm. Measure the
scale on your camera before using a length in physical units.

```python
report = inspect(frame, threshold=15, length=12, run=run)
assert report["decision"] == "REVIEW"
assert [mark["length"] for mark in report["marks"]] == [90, 68]
mark = report["marks"][0]
r = mark["row"]
crop = frame[r-1:r+2, mark["start"]:mark["stop"]]
assert crop.shape == (3, 90)
print(report)
```

The first scratch occupies columns 19 through 108 on row 17. The crop
includes the two neighboring rows used to compute its score. To mark
every detected run in red, make a three-channel copy of the grayscale
image and color the slices in the report.

<!-- include: overlay -->
```python
def overlay(image, report):
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    for mark in report["marks"]:
        rgb[mark["row"], mark["start"] : mark["stop"]] = [255, 55, 35]
    return rgb
```

```python
marked = overlay(frame, report)
np.testing.assert_array_equal(marked[17, 19], [255, 55, 35])
np.testing.assert_array_equal(marked[61, 39], [frame[61, 39]] * 3)
```

The second check confirms that the dust remains uncolored. The array
`marked` is ready to pass to a viewer that accepts RGB images.

## 7. Inspect a batch of frames

The downloadable `step_2.py` adds file handling around this detector.
The first command generates the sample and its report. The second
processes the same frame with the lower contrast threshold. Run both in a
directory without an existing `demo` or `review` folder.

```sh
python step_2.py --out demo
python step_2.py demo/sample.pgm --contrast 15 --length 12 --out review
```

For a batch, place binary PGM files in `frames`. Each image needs
one byte per pixel, a maximum gray level of 255 and at least three rows.

```sh
python step_2.py frames/*.pgm --contrast 15 --length 12 --out shift --fail-on-review
```

The program writes a numbered JSON report and a PPM image with detected
pixels in red for each frame. It also prints one JSON record per frame.
With `--fail-on-review`, exit status 1 means at least one frame needs
review. A malformed image stops the batch with status 2. Completed
reports remain in the output folder.

## 8. Validate the inspection rule

A `CLEAR` result means no run met both thresholds. The detector skips
the first and last rows, can miss wide or diagonal scratches, and may
flag printed lines. For vertical scratches, rotate the image a quarter
turn before inspection.

Use labeled frames from the production line to choose thresholds.
For each pair of settings, count missed defects and unnecessary reviews
separately. A threshold that works on the example may perform differently
after a change in camera scale, lighting or surface texture.
