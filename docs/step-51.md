# Inspect a production line

A camera watches a strip of material move past a roller. It sees a dark
line on the sheet. Is it a scratch worth stopping to inspect, or a speck
of dust? Try setting an inspection rule before reading the code.

<div id="inspection"></div>

The sample contains two scratches and a dust speck. **Show faint scratch**
lowers the contrast threshold enough to catch the second scratch.
**Include dust** accepts marks as short as four pixels. Try to catch both
scratches while ignoring the speck. Save the input and marked image to
compare them at full resolution.

You can open your own grayscale frame here. The browser reads it locally
and applies the same rule in JavaScript. The Python program below runs a
Loopty kernel and compares every pixel against a separate NumPy calculation.

## Decide what counts as a scratch

Measure the gray level immediately above and below a pixel. Average those
two numbers, then subtract the pixel itself. On a smoothly lit surface
this estimates how dark the pixel is relative to its surroundings.

| Pixel above | Center | Pixel below | Darkness score |
| ---: | ---: | ---: | ---: |
| 149 | 150 | 151 | 0 |
| 149 | 108 | 151 | 42 |

A steady increase in brightness from top to bottom cancels. A scratch
stands out even where the sheet is brighter. But the dust particle is
darker still. Require an uninterrupted stretch of high scores on one row.

| Sample mark | Row | Length | Score | Passes 25 levels and 12 pixels? |
| --- | ---: | ---: | ---: | --- |
| Deep scratch | 17 | 90 | 42 | Yes |
| Faint scratch | 45 | 68 | 17 | No |
| Dust | 61 | 4 | 65 | No |

For this sample a contrast threshold of 15 and a length of 12 work well.
At 20 pixels per millimeter, 12 pixels correspond to 0.6 mm. Measure the
scale on your camera before using a length in physical units.

## Run on a folder of frames

Save the Python file from the walkthrough. Run it with Loopty, Lanky,
NumPy and a C compiler. The first command writes the sample and a report.
The second checks the same image at the more sensitive setting. Use a new
output folder each time to keep earlier inspections intact.

```sh
python step_51.py --out demo
python step_51.py demo/sample.pgm --contrast 15 --length 12 --out review
python step_51.py frames/*.pgm --contrast 15 --length 12 --out shift --fail-on-review
```

Use binary PGM files with one gray byte per pixel and a maximum value of
255. Each frame gets a numbered JSON report and a PPM overlay with matching
pixels in red. The script also prints one JSON record per frame. When
`--fail-on-review` is set, exit status 1 means at least one frame needs a
look. A malformed image stops the batch with status 2. Reports already
written stay in the folder.

For example, the first scratch is on row 17, starting at column 19 and
ending just before 109. Rows and columns start at zero. In a checkout
you can use the same positions to isolate a suspect region for another
inspection.

```python
from examples.steps.step_51 import inspect, sample

frame = sample()
report = inspect(frame, threshold=15, length=12)
assert report["decision"] == "REVIEW"
assert [mark["length"] for mark in report["marks"]] == [90, 68]
mark = report["marks"][0]
r = mark["row"]
crop = frame[r-1:r+2, mark["start"]:mark["stop"]]
assert crop.shape == (3, 90)
```

## Follow one pixel through the kernel

The kernel computes one score per interior pixel. The schedule groups
columns in eights. Select column 16 below. It is the first pixel of the
third group. Column 18 lands in the same group, but that group has just
three pixels in this 19-column crop. No padding is needed.

<div id="trace"></div>

The original column equals eight times its group number plus its position
in the group. Every output therefore has one writer. Every read still
uses that column and the same three rows. The program converts bytes to
double precision before adding, since two bright pixels can overflow a
byte. Sums up to 510 and their halves are exact in this representation.

## Where this rule fails

A **CLEAR** frame has no matching run. This detector looks for thin,
horizontal, dark marks. It skips the first and last row, can miss wide
or diagonal scratches, and may flag printed lines. Before relying on it,
run a labeled set of good and scratched sheets through several thresholds.
Count missed scratches and unnecessary reviews separately. If a scratch
runs vertically, rotate the frame by a quarter turn before inspection.
