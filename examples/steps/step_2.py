"""Find dark horizontal scratches on a smoothly lit surface.

python step_2.py --out demo
python step_2.py demo/sample.pgm --contrast 15 --length 8 --out review
python step_2.py *.pgm --fail-on-review

Requires Loopty, Lanky, NumPy and a C compiler. The script reads 8-bit
binary PGM images directly. With no input files it generates a sample.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel


# A dark horizontal mark makes a pixel dimmer than the rows above and
# below. Subtracting the center from their average cancels a constant
# background and any linear change in lighting down the image.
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


def plan():
    # Split columns into groups of eight. Inside each group the pixels
    # are independent. Column c has one address (c//8,c%8) and we can
    # recover c as 8*group+lane. A short final group stays in bounds.
    return Schedule(contrast).split(contrast.col, 8)


def walkthrough():
    # Try the last two columns of a 19-column crop. There are only
    # three valid positions in group 2. The top and bottom rows are
    # deliberately excluded because one neighbor would be missing.
    for col in (15, 16, 18):
        yield plan().explain(point={"row": 2, "col": col}, sizes={"h": 5, "w": 19})


def sample():
    y, x = np.indices((80, 160))
    image = (96 + x // 3 + y + (13 * x) % 7).astype(np.uint8)
    # Two test scratches and one dust speck. The stop column is excluded.
    image[17, 19:109] -= 42
    image[45, 75:143] -= 17
    image[61, 39:43] -= 65
    return image


def read_pgm(path):
    """Read a single binary P5 image, including comments between header fields."""
    data = Path(path).read_bytes()
    pos = 0
    space = b" \t\r\n\v\f"

    def token():
        nonlocal pos
        while pos < len(data):
            if data[pos] in space:
                pos += 1
            elif data[pos] == 35:
                pos = data.index(b"\n", pos) + 1
            else:
                break
        start = pos
        while pos < len(data) and data[pos] not in space and data[pos] != 35:
            pos += 1
        return data[start:pos]

    if token() != b"P5":
        raise ValueError("expected a binary P5 image")
    fields = token(), token(), token()
    if not all(v.isdigit() for v in fields):
        raise ValueError("invalid PGM header")
    w, h, maximum = map(int, fields)
    if w < 1 or h < 3 or maximum != 255:
        raise ValueError("expected width >= 1, height >= 3, maximum 255")
    # Skip exactly one separator. Pixel zero might be a newline or '#'.
    if data[pos : pos + 2] == b"\r\n" and len(data) - pos == 2 + w * h:
        pos += 1
    if pos >= len(data) or data[pos] not in space or len(data) - pos - 1 != w * h:
        raise ValueError("image byte count differs from header")
    return np.frombuffer(data, dtype=np.uint8, offset=pos + 1).reshape(h, w)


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


def overlay(image, report):
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    for mark in report["marks"]:
        rgb[mark["row"], mark["start"] : mark["stop"]] = [255, 55, 35]
    return rgb


def save(path, image):
    h, w = image.shape[:2]
    magic = "P5" if image.ndim == 2 else "P6"
    with path.open("xb") as out:
        out.write(f"{magic}\n{w} {h}\n255\n".encode())
        out.write(image.tobytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("images", nargs="*", type=Path, help="8-bit binary PGM files")
    cli.add_argument(
        "--contrast", type=int, default=25, help="minimum drop in gray levels"
    )
    cli.add_argument(
        "--length", type=int, default=12, help="minimum run length in pixels"
    )
    cli.add_argument(
        "--out", type=Path, help="new directory for PPM overlays and JSON reports"
    )
    cli.add_argument("--fail-on-review", action="store_true", help="exit 1 on a match")
    args = cli.parse_args()
    found = False
    run = plan().compiled()
    try:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
        for i, path in enumerate(args.images or [None], start=1):
            image = read_pgm(path) if path else sample()
            report = inspect(
                image, threshold=args.contrast, length=args.length, run=run
            )
            report["file"] = str(path) if path else "sample.pgm"
            found |= bool(report["marks"])
            print(json.dumps(report))
            if args.out:
                if not path:
                    save(args.out / "sample.pgm", image)
                stem = f"{i:04d}"
                save(args.out / f"{stem}.ppm", overlay(image, report))
                (args.out / f"{stem}.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
    except (ValueError, OSError) as error:
        cli.error(str(error))
    return int(found and args.fail_on_review)


if __name__ == "__main__":
    raise SystemExit(main())
