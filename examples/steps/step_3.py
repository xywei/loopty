"""Simulate plate cooling and check the peak temperature at regular intervals.

python step_3.py
python step_3.py --example plate.csv
python step_3.py --input plate.csv --steps 20 --checkpoint plate.chk
python step_3.py --input plate.csv --steps 200 --checkpoint plate.chk --split

Requires Loopty, Lanky, NumPy and a C compiler. The optional --ssh HOST
runs the second strip on a configured worker with the same file installed.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.checkpoints import Checkpoint
from loopty.stdlib.distributed import advance, serve_kernel
from loopty.stdlib.workers import Worker


# 1. Model one tick on a grid of square cells. Values are degrees above
# the bath. The bath holds the outer rim at zero. Start each output at
# zero so leaving the rim unwritten implements this boundary condition.
@kernel
def cool(old: Arr[Fin[h], Fin[w], Real], new: Arr[Fin[h], Fin[w], Real]):
    for i, j in new.dom:
        if i > 0 and i + 1 < new.dom.size and j > 0 and j + 1 < new.dom[i].size:
            # A balanced tree of pair averages preserves a flat field
            # exactly. Left-to-right weighted addition can raise its peak.
            new[i, j] = (
                old[i, j]
                + (
                    (old[i - 1, j] + old[i + 1, j]) * 0.5
                    + (old[i, j - 1] + old[i, j + 1]) * 0.5
                )
                * 0.5
            ) * 0.5


def plan():
    # 2. Visit a rectangle two rows high and four columns wide, then
    # move on. Loopty checks that changing the order is legal. Reading
    # only old and writing each new cell once means no cell can see
    # another cell's result early. The guard clips incomplete tiles.
    return Schedule(cool).tile(cool.i, cool.j, 2, 4)


def walkthrough():
    for i, j in ((7, 14), (8, 14), (15, 27)):
        yield plan().explain(point={"i": i, "j": j}, sizes={"h": 17, "w": 29})


def sample():
    field = np.zeros((17, 29))
    field[7:10, 13:16] = 80
    return field


def reference(field, ticks):
    # Independent NumPy calculation over the whole grid. Slice assignment evaluates
    # the right side completely before changing any input cell.
    a = field.copy()
    for _ in range(ticks):
        vertical = (a[:-2, 1:-1] + a[2:, 1:-1]) * 0.5
        horizontal = (a[1:-1, :-2] + a[1:-1, 2:]) * 0.5
        a[1:-1, 1:-1] = (a[1:-1, 1:-1] + (vertical + horizontal) * 0.5) * 0.5
    return a


def simulate(
    initial, *, threshold=12.0, steps=200, every=5, checkpoint=None, peer=None
):
    # 3. The mathematical problem is the same after a restart or when
    # switching execution modes. Bind snapshots to this program and the
    # initial numbers. Checkpoint also verifies shape, dtype and digest.
    field = np.array(initial, dtype=np.float64, order="C", copy=True)
    if field.ndim != 2 or min(field.shape) < 3:
        raise ValueError("need a rectangular grid with at least three rows and columns")
    if not np.isfinite(field).all() or field.min() < 0:
        raise ValueError("use finite nonnegative degrees above the bath")
    if field.max() > np.finfo(np.float64).max / 2:
        raise ValueError("pair averages require headroom for two temperatures")
    if field[[0, -1]].any() or field[:, [0, -1]].any():
        raise ValueError("the outer rim must be zero")
    if not np.isfinite(threshold) or threshold < 0 or steps < 0 or every < 1:
        raise ValueError(
            "use a nonnegative threshold and step limit and a positive interval"
        )
    done = 0
    if checkpoint is not None:
        digest = sha256(Path(__file__).read_bytes())
        digest.update(field.tobytes())
        saved = Checkpoint(Path(checkpoint), digest.hexdigest())
        if saved.path.exists():
            done, field = saved.restore(like=field)
            if done > steps:
                raise ValueError("the checkpoint is past the requested step limit")
        else:
            saved.save(0, field)
    local = plan().compiled() if peer is None else None

    while True:
        peak = field.max()
        print(
            f"Tick {done:4d}   peak +{peak:.4f} degrees   "
            f"{np.count_nonzero(field > threshold)} cells above target"
        )
        if peak <= threshold or done == steps:
            return done, field
        count = min(every, steps - done)
        expected = reference(field, count)
        if local is not None:
            for _ in range(count):
                result = np.zeros_like(field)
                local(old=field, new=result)
                field = result
        else:
            # 4. The two strips keep their own rows. To update its last
            # row, the upper strip needs the first row of the lower one.
            # Both borrow the previous tick's boundary before replacing
            # their values. Send whole rows including the two cold ends.
            # Every owned point therefore has the same five inputs as
            # the unsplit computation. Induction gives equality each tick.
            field = advance(
                cool, field, workers=(None, peer), steps=count, whole_rows=True
            )

        # 5. Verify before publishing. A crash leaves a complete earlier
        # checkpoint, so the only lost work is the unfinished interval.
        if not np.isfinite(field).all():
            raise ArithmeticError("temperature overflow")
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        done += count
        if checkpoint is not None:
            saved.save(done, field)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--example", type=Path, help="write a sample CSV and exit")
    parser.add_argument(
        "--input", type=Path, help="CSV of degrees above the bath with a zero rim"
    )
    parser.add_argument(
        "--output", type=Path, help="write final temperatures to a new CSV"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=12.0,
        help="maximum allowed excess in degrees",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="absolute tick limit including prior work",
    )
    parser.add_argument(
        "--every", type=int, default=5, help="check and save every N ticks"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="save here and resume if present"
    )
    parser.add_argument(
        "--split", action="store_true", help="run a second local process"
    )
    parser.add_argument("--ssh", help="run a second process on a trusted SSH host")
    args = parser.parse_args()
    if args.worker:
        serve_kernel(__file__, cool)
        return
    if args.example:
        with args.example.open("x") as f:
            np.savetxt(f, sample(), delimiter=",", fmt="%g")
        return
    if args.output and (
        args.output.exists()
        or (args.checkpoint and args.output.resolve() == args.checkpoint.resolve())
    ):
        parser.error("choose a new output file separate from the checkpoint")
    data = np.loadtxt(args.input, delimiter=",", ndmin=2) if args.input else sample()
    options = dict(
        threshold=args.threshold,
        steps=args.steps,
        every=args.every,
        checkpoint=args.checkpoint,
    )
    if args.split or args.ssh:
        with Worker(__file__, host=args.ssh).connect() as peer:
            done, result = simulate(data, peer=peer, **options)
            print(
                "Worker payload bytes sent and received",
                peer.sent_bytes,
                peer.received_bytes,
            )
    else:
        done, result = simulate(data, **options)
    if args.output:
        with args.output.open("x") as f:
            np.savetxt(f, result, delimiter=",")
    print(
        "Target met" if result.max() <= args.threshold else "Target exceeded",
        f"at the check on tick {done} (limit +{args.threshold:g} degrees)",
    )


if __name__ == "__main__":
    main()
