# Step 5. Locating repeated sounds in a recording

A bottle capper emits a short chirp on each cycle. To check the machine's
cycle log, use a clean recording of one chirp as a *template*. Search
the longer recording for similar waveforms and export their times as
labels for review.

The three-second recording below contains three chirps at different
volumes. The graph shows the match score at each possible start time.
Raising the cutoff removes the quietest chirp first. Lowering it too
far admits matches to background noise.

<div class="application" id="listen"></div>

## 1. Define the search problem

Start a new file `solver_5.py` with [Loopty, NumPy and a C compiler](setup.md)
installed. Append the Python blocks in order. Run `python solver_5.py` at
each check. The final output will be three lines suitable for an
Audacity label track.

Use a signal with known events so you can check the positions. Each
sample is a microphone reading. At 8,000 samples per second a 240-sample
chirp lasts 0.03 seconds. The function below adds three copies to a
noisy recording, scaling each copy to a different volume.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
```

<!-- include: demo -->
```python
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
```

```python
rate, recording, templates = demo()
sounds, width = templates.shape
starts = len(recording) - width + 1
assert (starts, sounds, width) == (23761, 1, 240)
```

The template array has one row per sound. In the kernel below, `m`
stands for `sounds`, `k` for `width` and `n` for `starts`. Keep those
three short names free at module scope. Defining `n = 23761` there
would fix the kernel to that length and prevent the short check below.
The last possible start is `len(recording) - k`. Include position zero
when counting starts.

## 2. Turn a sliding dot product into a kernel

Start with a short recording and a three-sample template. At each start
position multiply corresponding samples and add the products. A
positive result indicates alignment with the template. Dividing by
the signal strengths later will let us compare different volumes.

```text
sample number       0   1   2   3   4
recording           2   5   3   1   7

start 0            -1   0  +1            3 − 2 =  1
start 1                -1   0  +1        1 − 5 = −4
start 2                    -1   0  +1    7 − 3 =  4
```

Describe the output first. `scores[i, j]` is the dot product for
start `i` and template `j`. The two dimensions of `scores.dom`
therefore give the outer loops. A third index `t` runs along row `j`
of the template array. `reduce_sum` collapses those `k` products into
one number.

<!-- include: correlate -->
```python
@kernel
def correlate(
    audio: Arr[Fin[n + k - 1], Real],
    clips: Arr[Fin[m], Fin[k], Real],
    scores: Arr[Fin[n], Fin[m], Real],
):
    for i, j in scores.dom:
        scores[i, j] = reduce_sum(audio[i + t] * clips[j, t] for t in clips.dom[j])
```

`Fin[n]` describes indices from `0` through `n - 1`. The first import
defers the annotations so Loopty can interpret `n`, `m` and `k` as
symbolic sizes. `Real` uses double precision here. The largest audio
index is `(n - 1) + (k - 1)`, which explains the `n + k - 1` length
in its type. This relation also determines which samples two adjacent
blocks of starts must share.

## 3. Run the kernel before changing the loop order

`@kernel` gives Loopty the computation. `Schedule(correlate)` starts
with its original loops. Compile that schedule for the CPU, allocate
the output, and pass the arrays by their kernel argument names.

```python
audio = np.array([2., 5., 3., 1., 7.])
clip = np.array([[-1., 0., 1.]])
dots = np.empty((3, 1))
direct = Schedule(correlate).compiled()
direct(audio=audio, clips=clip, scores=dots)
np.testing.assert_array_equal(dots[:, 0], [1, -4, 4])
```

The shape `(3, 1)` keeps the template dimension even for one sound.
Try replacing `clip` with its negative and predict the result before
changing the assertion.

## 4. Group nearby output positions

Starts 0 and 1 share all but one audio sample. At a fixed start, every
template uses the same window. A **tile** groups nearby values on both
axes to give the processor a chance to reuse that data.

<!-- include: plan -->
```python
def plan():
    # Group nearby starts and templates to reuse a small span of audio.
    # Neither split changes the order of the samples inside a dot product.
    return Schedule(correlate).tile(correlate.i, correlate.j, 32, 4)
```

`correlate.i` identifies the start loop and `correlate.j` identifies
the template loop. The two sizes split each start into a group number
and an offset within 32 positions, and each template into a group number
and an offset within four templates. Loopty visits a group on each axis
before visiting the offsets.

```text
                             templates
                           0  1  2  3   4
       starts  0 … 31    ┌────────────┬───┐
                         │   32 × 4   │32 │
                         │            │× 1│
                         ├────────────┼───┤
              32         │    1 × 4   │ X │
                         └────────────┴───┘
```

Select `(32, 4)` in the trace. It occupies the only position in
the lower-right tile. Use the trace to compare it with `(31, 3)`.

<div id="trace"></div>

**Why the order may change.** Each pair `(i, j)` writes a distinct
output and reads only input arrays. Overlapping windows share reads.
No output depends on another output. The reduction over `t` retains
its order. Loopty checks the tile transformation. Test the partial tiles
against a separate calculation using NumPy's sliding windows.

```python
run = plan().compiled()
probe = np.arange(48, dtype=float)
bank = np.arange(80, dtype=float).reshape(5, 16)
result = np.empty((33, 5))
run(audio=probe, clips=bank, scores=result)
windows = np.lib.stride_tricks.sliding_window_view(probe, 16)
np.testing.assert_array_equal(result, windows @ bank.T)
```

## 5. Make the score independent of volume

For each waveform, subtract its mean and divide by its Euclidean
length. The dot product of the resulting unit vectors is the
**normalized cross-correlation**. Identical shapes score 1 and inverted
shapes score −1. A constant template has no variation to match.

```python
def normalize(clips):
    centered = clips - clips.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=1)
    if np.any(lengths == 0):
        raise ValueError("constant template")
    return np.ascontiguousarray(centered / lengths[:, None])

unit = normalize(templates)
np.testing.assert_allclose(normalize(2 * templates + 50), unit, atol=1e-14)
```

Centering every overlapping window is expensive. For a centered
template `c` of unit length, `sum(c) = 0` in exact arithmetic. Let
`x` denote a window and `u` its mean. Expand the two terms of the score.

```text
numerator       sum((x − u) × c) = sum(x × c) − u × sum(c)
                                  = sum(x × c)

length²         sum((x − u)²)    = sum(x²) − 2u × sum(x) + k × u²
                                  = sum(x²) − sum(x)² / k
```

The numerator is exactly the operation in `correlate`. For the length,
store cumulative sums of the samples and their squares. Subtract two
entries `k` positions apart to sum a window. In the hand example,
`prefix[4] - prefix[1]` gives `11 - 2 = 9` for the window `[5, 3, 1]`.

```python
def rolling(v, k):
    prefix = np.cumsum(np.r_[0.0, v])
    return prefix[k:] - prefix[:-k]

np.testing.assert_array_equal(rolling(audio, 3), [10, 9, 11])

def score_block(samples, bank, out):
    k = bank.shape[1]
    run(audio=samples, clips=bank, scores=out)
    energy = rolling(samples**2, k) - rolling(samples, k)**2 / k
    length = np.sqrt(np.maximum(0, energy))
    out[length == 0] = 0
    out /= np.where(length > 0, length, 1)[:, None]

test = np.empty((1, 1))
score_block(templates[0], unit, test)
np.testing.assert_allclose(test, [[1.]])
```

The code assigns zero to flat windows and clips slightly negative
energies before taking a square root. Subtracting nearly equal numbers
can lose precision for quiet signals with a large offset. We will check
the shortcut against explicitly centered windows.

## 6. Preserve matches across block boundaries

The quiet chirp begins at sample 8,170 and ends just before 8,410.
Cutting the audio at 8,192 would leave both halves with an incomplete
chirp. Partition the **start positions** instead. For starts in `[a,b)`
the last one reads through `b + k - 2`, so the Python slice ends at
`b + k - 1`. The resulting overlap is `k - 1` samples.

```text
                                   8192       8410   8431
block 1 starts      [0, 8192)        │          │      │
block 1 audio       [0, 8431) ───────┼──────────┼──────┤
quiet chirp                8170 ├────┼──────────┤      │
block 2 audio                        ├─────────────────────►
```

```python
def scan(x, clips, block=8192):
    m, k = clips.shape
    n = len(x) - k + 1
    if n < 1 or m < 1 or k < 2 or block < 1:
        raise ValueError("need nonempty blocks and templates that fit")
    bank = normalize(clips)
    scores = np.empty((n, m))
    for a in range(0, n, block):
        b = min(a + block, n)
        samples = np.ascontiguousarray(x[a:b + k - 1], dtype=float)
        score_block(samples, bank, scores[a:b])
    return scores

scores = scan(recording, templates)
```

The Python loop bounds the workspace for the cumulative sums. Inside
each block Loopty uses the 32 × 4 tile. Writing to the slice `scores[a:b]`
puts the results directly in recording order.

Check the starts on both sides of the first block boundary, including
the quiet event. A 300-sample excerpt contains 61 complete windows.

```python
excerpt = recording[8160:8460]
windows = np.lib.stride_tricks.sliding_window_view(excerpt, width)
centered = windows - windows.mean(axis=1, keepdims=True)
expected = (centered @ unit.T) / np.linalg.norm(centered, axis=1)[:, None]
np.testing.assert_allclose(scores[8160:8221], expected, rtol=1e-9, atol=1e-10)
```

## 7. Convert high scores into events

One chirp can produce several neighboring peaks. Keep the strongest
template per start, then visit candidates in descending score order.
Accepting a candidate excludes nearby starts, even across a block
boundary. A final sort restores time order.

<!-- include: peaks -->
```python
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
```

```python
hits = peaks(scores, threshold=0.8, separation=rate // 10)
assert [i for i, j, score in hits] == [2400, 8170, 18560]
for i, j, score in hits:
    print(f"{i/rate:.8f}\t{(i+width)/rate:.8f}\tclip-{j+1} {score:.3f}")
```

Run `python solver_5.py > cycles.txt` to save the tab-separated labels.
At 8,000 samples per second, `rate // 10` enforces a minimum spacing
of 100 milliseconds. A quieter event mixed with fixed background noise
has a lower score even after normalization. Predict which event will
disappear if you change the threshold to 0.9, then adjust the assertion
and repeat the search.

## 8. Process WAV files

The full example `step_5.py` adds WAV input and label files. Use it to
generate a test recording and template in a new directory named `trial`.
The second command repeats the search with a higher cutoff.

```bash
python step_5.py --demo trial --labels cycles.txt
python step_5.py --recording trial/line.wav --template trial/click.wav --threshold .9
```

The default cutoff of 0.8 detects all three chirps. At 0.9 the middle
chirp falls below the cutoff because noise accounts for a larger share
of its waveform. The browser and Python examples generate different
noise sequences. The table gives the Python results.

| Start | Match score | What to check |
| --- | ---: | --- |
| 0.300 s | 0.983 | Strong first chirp |
| 1.02125 s | 0.826 | Quiet chirp across a block boundary |
| 2.320 s | 0.960 | Third chirp after a longer pause |

Open the recording in Audacity and import `cycles.txt` as a label track.
Each line gives start time, end time, template number and score. Listen
to the intervals and compare them with the cycle log.

To process the exact recording from the browser, download both WAV
files and use the command below. The same command accepts your own
**mono 16-bit PCM WAV** files at matching sample rates.

```bash
python step_5.py --recording line.wav --template click.wav --labels matches.txt
```

For multiple sounds, repeat `--template` with clips of the same length.
Template numbers follow command order. Set `--gap-ms` below the shortest
expected interval between real events. The program processes candidates
in descending score order. Each accepted match suppresses nearby matches
within that gap, including matches to other templates.

## 9. Adapt the search to longer recordings

Choose a cutoff and minimum separation on hand-labeled clips. Check
missed cycles and false detections separately, especially after changes
in machine speed, microphone placement or room acoustics.

The direct search takes work proportional to the number of starts
times the template length times the number of templates. For long
templates, compare it with FFT correlation. The current implementation
holds the recording and score matrix in memory. A streaming version
would need to preserve both the input overlap and the competition
between candidate peaks across block boundaries.
