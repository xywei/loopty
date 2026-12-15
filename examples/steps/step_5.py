"""Locate repeated sounds in a mono PCM16 WAV file and export Audacity labels.

python step_5.py --demo demo --labels clicks.txt
python step_5.py --recording demo/line.wav --template demo/click.wav --threshold .8
Requires Loopty, NumPy and a C compiler. No audio library or GPU required.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum


# 1. A bottle capper makes a short chirp. Compare every possible start
# i against template j. The input includes k-1 extra samples on the
# right so even the last dot product fits, without zero padding.
@kernel
def correlate(
    audio: Arr[Fin[n + k - 1], Real],
    clips: Arr[Fin[m], Fin[k], Real],
    scores: Arr[Fin[n], Fin[m], Real],
):
    for i, j in scores.dom:
        scores[i, j] = reduce_sum(audio[i + t] * clips[j, t] for t in clips.dom[j])


def plan():
    # Group nearby starts and templates to reuse a small span of audio.
    # Neither split changes the order of the samples inside a dot product.
    return Schedule(correlate).tile(correlate.i, correlate.j, 32, 4)


def walkthrough():
    for i, j in [(31, 3), (32, 3), (32, 4)]:
        yield plan().explain(point={"i": i, "j": j}, sizes={"n": 33, "m": 5, "k": 16})


def mono(path):
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2 or f.getnchannels() != 1 or f.getcomptype() != "NONE":
            raise ValueError("expected mono signed 16-bit PCM WAV")
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        if len(x) != f.getnframes() or not len(x):
            raise ValueError("empty or truncated WAV")
        return f.getframerate(), x.astype(float)


def demo():
    # Synthetic fixture with known starts, different gains and background.
    rate = 8000
    t = np.arange(240) / rate
    click = np.rint(
        12000 * np.hanning(len(t)) * np.sin(2 * np.pi * (500 * t + 26000 * t * t))
    )
    x = np.random.default_rng(87).integers(-1500, 1501, size=rate * 3).astype(float)
    for i, gain in zip((2400, 8170, 18560), (0.9, 0.25, 0.6), strict=True):
        x[i : i + len(click)] += np.rint(click * gain)
    return rate, x, click[None, :]


def save_wav(path, rate, x):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, len(x), "NONE", ""))
        f.writeframes(x.astype("<i2").tobytes())


def scan(x, clips, *, block=8192, verify=False):
    # 2. Subtract each template mean once. Its zero sum cancels the
    # window mean in the numerator. Divide by both centered lengths,
    # so doubling the volume leaves the score unchanged.
    m, k = clips.shape
    n = len(x) - k + 1
    if n < 1 or k < 2 or m < 1 or block < 1:
        raise ValueError("need nonempty blocks and templates that fit")
    clips = clips - clips.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(clips, axis=1)
    if np.any(norms == 0):
        raise ValueError("a constant template has no identifiable shape")
    clips = np.ascontiguousarray(clips / norms[:, None])
    run = plan().compiled()
    result = np.empty((n, m))
    for a in range(0, n, block):
        b = min(a + block, n)
        # Adjacent blocks overlap in input by k-1 frames, never in output.
        samples = np.ascontiguousarray(x[a : b + k - 1], dtype=float)
        out = result[a:b]
        run(audio=samples, clips=clips, scores=out)

        def rolling(v):
            prefix = np.cumsum(np.r_[0.0, v])
            return prefix[k:] - prefix[:-k]

        length = np.sqrt(np.maximum(0, rolling(samples**2) - rolling(samples) ** 2 / k))
        out[length == 0] = 0
        out /= np.where(length > 0, length, 1)[:, None]
        if verify:
            # Slow, independent check for the small fixture. Explicit
            # centering here also tests the prefix-sum shortcut above.
            windows = np.lib.stride_tricks.sliding_window_view(samples, k)
            centered = windows - windows.mean(axis=1, keepdims=True)
            den = np.linalg.norm(centered, axis=1)
            np.testing.assert_allclose(
                out,
                (centered @ clips.T) / np.where(den > 0, den, 1)[:, None],
                rtol=1e-9,
                atol=1e-10,
            )
    return result


def peaks(scores, threshold, separation):
    # 3. Keep the best template per start. Let a stronger match suppress
    # weaker neighbors. Sort back into recording order for a label track.
    if not 0 < threshold <= 1 or separation < 1:
        raise ValueError("expected threshold in (0,1] and positive separation")
    best = scores.max(axis=1)
    candidates = np.flatnonzero(best >= threshold)
    taken = np.zeros(len(best), bool)
    hits = []
    for i in candidates[np.argsort(-best[candidates], kind="stable")]:
        if not taken[i]:
            taken[max(0, i - separation + 1) : i + separation] = True
            hits.append((int(i), int(scores[i].argmax()), float(best[i])))
    return sorted(hits)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--demo", type=Path, help="write synthetic WAV files to a new directory"
    )
    cli.add_argument("--recording", type=Path, help="mono PCM16 WAV recording")
    cli.add_argument(
        "--template",
        action="append",
        type=Path,
        help="mono PCM16 WAV clip, repeat for equal-length templates",
    )
    cli.add_argument(
        "--labels", type=Path, help="write a tab-separated Audacity label track"
    )
    cli.add_argument(
        "--threshold", type=float, default=0.8, help="minimum correlation in (0, 1]"
    )
    cli.add_argument(
        "--gap-ms",
        type=float,
        default=100,
        help="minimum separation between starts in milliseconds",
    )
    cli.add_argument(
        "--block", type=int, default=8192, help="number of candidate starts per block"
    )
    args = cli.parse_args()
    if args.recording or args.template:
        if not args.recording or not args.template or args.demo:
            cli.error("provide a recording and one or more templates, or use the demo")
        rate, x = mono(args.recording)
        bank = [mono(p) for p in args.template]
        if any(hz != rate or len(clip) != len(bank[0][1]) for hz, clip in bank):
            cli.error("match sample rates and template lengths")
        clips = np.stack([clip for _, clip in bank])
    else:
        rate, x, clips = demo()
        if args.demo:
            args.demo.mkdir()
            save_wav(args.demo / "line.wav", rate, x)
            save_wav(args.demo / "click.wav", rate, clips[0])
    scores = scan(x, clips, block=args.block, verify=not args.recording)
    hits = peaks(scores, args.threshold, round(rate * args.gap_ms / 1000))
    lines = [
        f"{i / rate:.8f}\t{(i + clips.shape[1]) / rate:.8f}\tclip-{j + 1} {score:.3f}\n"
        for i, j, score in hits
    ]
    print("".join(lines) or "No matches")
    if args.labels:
        args.labels.write_text("".join(lines))


if __name__ == "__main__":
    main()
