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

## Measure local contrast

At each interior pixel the detector computes the mean of its two vertical
neighbors and subtracts the center value. A linear increase in brightness
down a column cancels in this difference.

| Pixel above | Center | Pixel below | Darkness score |
| ---: | ---: | ---: | ---: |
| 149 | 150 | 151 | 0 |
| 149 | 108 | 151 | 42 |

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

## Inspect a batch of frames

The first command generates the sample and its report. The second
processes the same frame with the lower contrast threshold. With
[Loopty and a C compiler](setup.md) installed, run both in a directory
that has no existing `demo` or `review` folder.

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

The first scratch occupies columns 19 through 108 on row 17. The report
uses zero-based coordinates and excludes the stop column, as in a Python
slice. From a checkout, extract the scratch and its two neighboring rows
for a second inspection.

```python
from examples.steps.step_2 import inspect, sample

frame = sample()
report = inspect(frame, threshold=15, length=12)
assert report["decision"] == "REVIEW"
assert [mark["length"] for mark in report["marks"]] == [90, 68]
mark = report["marks"][0]
r = mark["row"]
crop = frame[r-1:r+2, mark["start"]:mark["stop"]]
assert crop.shape == (3, 90)
```

## Group columns without changing the detector

The kernel reads three pixels and writes one score. A separate pass
finds runs of high scores across each full row. Keeping these operations
separate lets the kernel process columns in groups of eight without
splitting a scratch that crosses a group boundary.

The schedule `Schedule(contrast).split(contrast.col, 8)` replaces each
column index `c` with the pair `(c // 8, c % 8)`. For a 19-column crop,
column 16 starts the third group and column 18 occupies its third
position. A guard skips the five remaining positions.

<div id="trace"></div>

The inverse formula `c = 8 × group + position` gives each output exactly
one writer. Each read still uses the same column and the same three rows.
The program converts bytes to double precision before adding, since two
bright pixels can overflow one byte. Sums up to 510, their halves and
the resulting differences are exact in double precision. This permits
an exact comparison against NumPy, including a check that the first
and last rows retain zero scores.

## Validate the inspection rule

A `CLEAR` result means no run met both thresholds. The detector skips
the first and last rows, can miss wide or diagonal scratches, and may
flag printed lines. For vertical scratches, rotate the image a quarter
turn before inspection.

Use labeled frames from the production line to choose thresholds.
For each pair of settings, count missed defects and unnecessary reviews
separately. A threshold that works on the example may perform differently
after a change in camera scale, lighting or surface texture.
